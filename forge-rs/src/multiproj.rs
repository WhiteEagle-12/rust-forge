//! Native parallel Rust Multi-Angle AI Texture Projection & Perception Baker.
//!
//! Reads `rig.json`, `mesh_cache.bin` (MPM1), and `views/*_depth.bin` (MPD1) exported by
//! `tools/multiproj.py capture`, then runs 2x2 RGSS UV rasterization, 5-tap Soft-PCF cross-object
//! self-occlusion, clamped 16-tap Catmull-Rom sampling, Cosine or Sequential Porter-Duff UNDER
//! compositing, zero-macro-tilt 16-bit MikkTSpace normal transfer, and parallel UV seam dilation
//! across all CPU cores with Rayon.

use anyhow::{Context, Result, bail};
use glam::{Mat3, Vec2, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor};
use std::path::{Path, PathBuf};
use std::time::Instant;

const RGSS_OFFSETS: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (0.375, 0.125),
    (-0.125, 0.375),
];

const PCF_OFFSETS: [(f32, f32); 5] = [
    (0.0, 0.0),
    (-0.85, -0.35),
    (0.35, -0.85),
    (0.85, 0.35),
    (-0.35, 0.85),
];

const BAND_ROWS: usize = 64;

#[derive(Clone, Debug)]
pub struct BakeConfig {
    pub rig_dir: PathBuf,
    pub albedo: PathBuf,
    pub normal: Option<PathBuf>,
    pub roughness: Option<PathBuf>,
    pub metallic: Option<PathBuf>,
    pub height: Option<PathBuf>,
    pub emission: Option<PathBuf>,
    pub mode: String,
    pub view_order: Option<String>,
    pub sharpness: f32,
    pub tex: usize,
    pub ssaa: usize,
    pub pcf_radius: f32,
    pub depth_bias: f32,
    pub normal_mode: String,
    pub normal_detail_sigma: f32,
    pub rough_range: Option<(f32, f32)>,
    pub align: String,
    pub atlas: String,
    pub dilate: usize,
    pub out_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
struct RigJson {
    #[serde(default)]
    mesh_cache: Option<String>,
    uv_mode: String,
    objects: Vec<String>,
    bounds_diag: f32,
    cameras: Vec<CameraRec>,
}

#[derive(Clone, Deserialize)]
struct CameraRec {
    name: String,
    #[serde(rename = "type")]
    cam_type: String,
    matrix_world: [[f32; 4]; 4],
    matrix_world_inv: [[f32; 4]; 4],
    ortho_scale: f32,
    lens: f32,
    sensor_width: f32,
    sensor_height: f32,
    sensor_fit: String,
    grid_rect: [f32; 4],
    depth_path: String,
}

#[derive(Serialize)]
struct BakeManifest {
    rig_dir: String,
    mode: String,
    tex: usize,
    ssaa: usize,
    atlas: String,
    maps: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Clone, Copy)]
struct Tri {
    uv: [Vec2; 3],
    pos: [Vec3; 3],
    nor: [Vec3; 3],
    tan: [Vec3; 3],
    bit: [Vec3; 3],
}

struct MeshObject {
    name: String,
    tris: Vec<Tri>,
}

struct ImgF32 {
    w: usize,
    h: usize,
    c: usize,
    data: Vec<f32>,
}

impl ImgF32 {
    fn crop(&self, rect: [f32; 4]) -> Self {
        let x0 = ((rect[0] * self.w as f32).round() as isize).clamp(0, self.w as isize) as usize;
        let y0 = ((rect[1] * self.h as f32).round() as isize).clamp(0, self.h as isize) as usize;
        let x1 = ((rect[2] * self.w as f32).round() as isize).clamp(x0 as isize + 1, self.w as isize) as usize;
        let y1 = ((rect[3] * self.h as f32).round() as isize).clamp(y0 as isize + 1, self.h as isize) as usize;
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut data = vec![0.0f32; cw * ch * self.c];
        for y in 0..ch {
            let src_row = ((y0 + y) * self.w + x0) * self.c;
            let dst_row = y * cw * self.c;
            data[dst_row..dst_row + cw * self.c].copy_from_slice(&self.data[src_row..src_row + cw * self.c]);
        }
        Self { w: cw, h: ch, c: self.c, data }
    }

    #[inline]
    fn sample_catmull_rom_3(&self, u: f32, v: f32) -> [f32; 3] {
        let w = self.w as i32;
        let h = self.h as i32;
        let x = u * w as f32 - 0.5;
        let y = v * h as f32 - 0.5;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let wx = cr_weights(x - ix as f32);
        let wy = cr_weights(y - iy as f32);
        let xs = [
            (ix - 1).clamp(0, w - 1) as usize,
            ix.clamp(0, w - 1) as usize,
            (ix + 1).clamp(0, w - 1) as usize,
            (ix + 2).clamp(0, w - 1) as usize,
        ];
        let ys = [
            (iy - 1).clamp(0, h - 1) as usize,
            iy.clamp(0, h - 1) as usize,
            (iy + 1).clamp(0, h - 1) as usize,
            (iy + 2).clamp(0, h - 1) as usize,
        ];
        let mut out = [0.0f32; 3];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for j in 0..4 {
            let row = ys[j] * self.w;
            let mut racc = [0.0f32; 3];
            for i in 0..4 {
                let idx = (row + xs[i]) * 3;
                let s0 = self.data[idx];
                let s1 = self.data[idx + 1];
                let s2 = self.data[idx + 2];
                let wi = wx[i];
                racc[0] += wi * s0;
                racc[1] += wi * s1;
                racc[2] += wi * s2;
                if (j == 1 || j == 2) && (i == 1 || i == 2) {
                    lo[0] = lo[0].min(s0);
                    lo[1] = lo[1].min(s1);
                    lo[2] = lo[2].min(s2);
                    hi[0] = hi[0].max(s0);
                    hi[1] = hi[1].max(s1);
                    hi[2] = hi[2].max(s2);
                }
            }
            let wj = wy[j];
            out[0] += wj * racc[0];
            out[1] += wj * racc[1];
            out[2] += wj * racc[2];
        }
        [
            out[0].clamp(lo[0], hi[0]),
            out[1].clamp(lo[1], hi[1]),
            out[2].clamp(lo[2], hi[2]),
        ]
    }

    #[inline]
    fn sample_catmull_rom_2(&self, u: f32, v: f32) -> [f32; 2] {
        let w = self.w as i32;
        let h = self.h as i32;
        let x = u * w as f32 - 0.5;
        let y = v * h as f32 - 0.5;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let wx = cr_weights(x - ix as f32);
        let wy = cr_weights(y - iy as f32);
        let xs = [
            (ix - 1).clamp(0, w - 1) as usize,
            ix.clamp(0, w - 1) as usize,
            (ix + 1).clamp(0, w - 1) as usize,
            (ix + 2).clamp(0, w - 1) as usize,
        ];
        let ys = [
            (iy - 1).clamp(0, h - 1) as usize,
            iy.clamp(0, h - 1) as usize,
            (iy + 1).clamp(0, h - 1) as usize,
            (iy + 2).clamp(0, h - 1) as usize,
        ];
        let mut out = [0.0f32; 2];
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for j in 0..4 {
            let row = ys[j] * self.w;
            let mut racc = [0.0f32; 2];
            for i in 0..4 {
                let idx = (row + xs[i]) * 2;
                let s0 = self.data[idx];
                let s1 = self.data[idx + 1];
                let wi = wx[i];
                racc[0] += wi * s0;
                racc[1] += wi * s1;
                if (j == 1 || j == 2) && (i == 1 || i == 2) {
                    lo[0] = lo[0].min(s0);
                    lo[1] = lo[1].min(s1);
                    hi[0] = hi[0].max(s0);
                    hi[1] = hi[1].max(s1);
                }
            }
            let wj = wy[j];
            out[0] += wj * racc[0];
            out[1] += wj * racc[1];
        }
        [out[0].clamp(lo[0], hi[0]), out[1].clamp(lo[1], hi[1])]
    }

    #[inline]
    fn sample_catmull_rom_1(&self, u: f32, v: f32) -> f32 {
        let w = self.w as i32;
        let h = self.h as i32;
        let x = u * w as f32 - 0.5;
        let y = v * h as f32 - 0.5;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let wx = cr_weights(x - ix as f32);
        let wy = cr_weights(y - iy as f32);
        let xs = [
            (ix - 1).clamp(0, w - 1) as usize,
            ix.clamp(0, w - 1) as usize,
            (ix + 1).clamp(0, w - 1) as usize,
            (ix + 2).clamp(0, w - 1) as usize,
        ];
        let ys = [
            (iy - 1).clamp(0, h - 1) as usize,
            iy.clamp(0, h - 1) as usize,
            (iy + 1).clamp(0, h - 1) as usize,
            (iy + 2).clamp(0, h - 1) as usize,
        ];
        let mut out = 0.0f32;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for j in 0..4 {
            let row = ys[j] * self.w;
            let mut racc = 0.0f32;
            for i in 0..4 {
                let s = self.data[row + xs[i]];
                racc += wx[i] * s;
                if (j == 1 || j == 2) && (i == 1 || i == 2) {
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
            }
            out += wy[j] * racc;
        }
        out.clamp(lo, hi)
    }

    #[inline]
    fn sample_bilinear_1(&self, u: f32, v: f32) -> f32 {
        let x = (u * self.w as f32 - 0.5).clamp(0.0, self.w as f32 - 1.001);
        let y = (v * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.001);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let top = self.data[y0 * self.w + x0] * (1.0 - fx) + self.data[y0 * self.w + x1] * fx;
        let bot = self.data[y1 * self.w + x0] * (1.0 - fx) + self.data[y1 * self.w + x1] * fx;
        top * (1.0 - fy) + bot * fy
    }
}

#[inline]
fn cr_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (-t2 + t3),
    ]
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn load_image_file(path: &Path, is_gray: bool) -> Result<ImgF32> {
    let bytes = fs::read(path).with_context(|| format!("Failed to read image {}", path.display()))?;
    let (w, h, rgb): (usize, usize, Vec<f32>) = if bytes.starts_with(b"\x89PNG") {
        let mut dec = png::Decoder::new(Cursor::new(&bytes));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().context("PNG header")?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).context("PNG frame")?;
        let raw = &buf[..info.buffer_size()];
        let w = info.width as usize;
        let h = info.height as usize;
        let mut out = Vec::with_capacity(w * h * 3);
        match info.color_type {
            png::ColorType::Rgb => {
                for p in raw.chunks_exact(3) {
                    out.extend_from_slice(&[p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
                }
            }
            png::ColorType::Rgba => {
                for p in raw.chunks_exact(4) {
                    out.extend_from_slice(&[p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
                }
            }
            png::ColorType::Grayscale => {
                for &v in raw {
                    let f = v as f32 / 255.0;
                    out.extend_from_slice(&[f, f, f]);
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for p in raw.chunks_exact(2) {
                    let f = p[0] as f32 / 255.0;
                    out.extend_from_slice(&[f, f, f]);
                }
            }
            other => bail!("Unsupported PNG color type {other:?} in {}", path.display()),
        }
        (w, h, out)
    } else {
        let mut dec = jpeg_decoder::Decoder::new(Cursor::new(&bytes));
        let raw = dec.decode().with_context(|| format!("JPEG decode failed: {}", path.display()))?;
        let info = dec.info().context("JPEG info")?;
        let w = info.width as usize;
        let h = info.height as usize;
        let mut out = Vec::with_capacity(w * h * 3);
        match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => {
                for p in raw.chunks_exact(3) {
                    out.extend_from_slice(&[p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
                }
            }
            jpeg_decoder::PixelFormat::L8 => {
                for &v in &raw {
                    let f = v as f32 / 255.0;
                    out.extend_from_slice(&[f, f, f]);
                }
            }
            jpeg_decoder::PixelFormat::CMYK32 => {
                for p in raw.chunks_exact(4) {
                    let k = p[3] as f32 / 255.0;
                    out.push((p[0] as f32 / 255.0) * k);
                    out.push((p[1] as f32 / 255.0) * k);
                    out.push((p[2] as f32 / 255.0) * k);
                }
            }
            other => bail!("Unsupported JPEG format {other:?}"),
        }
        (w, h, out)
    };

    if is_gray {
        let mut gray = Vec::with_capacity(w * h);
        for p in rgb.chunks_exact(3) {
            gray.push(0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]);
        }
        Ok(ImgF32 { w, h, c: 1, data: gray })
    } else {
        Ok(ImgF32 { w, h, c: 3, data: rgb })
    }
}

fn load_channel_views(src: &Path, cams: &[CameraRec], channel: &str, is_gray: bool) -> Result<Vec<ImgF32>> {
    if src.is_dir() {
        cams.iter()
            .map(|cam| {
                let candidates = [
                    src.join(format!("{}_{channel}.png", cam.name)),
                    src.join(format!("{}_{channel}.jpg", cam.name)),
                    src.join(format!("{}.png", cam.name)),
                    src.join(format!("{}.jpg", cam.name)),
                ];
                let found = candidates
                    .into_iter()
                    .find(|p| p.exists())
                    .with_context(|| format!("Missing {channel} view for camera '{}' in {}", cam.name, src.display()))?;
                load_image_file(&found, is_gray)
            })
            .collect()
    } else {
        let full = load_image_file(src, is_gray)?;
        Ok(cams.iter().map(|c| full.crop(c.grid_rect)).collect())
    }
}

fn load_mesh_cache(path: &Path) -> Result<Vec<MeshObject>> {
    let bytes = fs::read(path).with_context(|| format!("Read mesh cache {}", path.display()))?;
    if bytes.len() < 8 || &bytes[0..4] != b"MPM1" {
        bail!("Invalid mesh cache header in {}", path.display());
    }
    let read_u32 = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let read_f32 = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let n_objs = read_u32(4) as usize;
    let mut at = 8usize;
    let mut objs = Vec::with_capacity(n_objs);
    for _ in 0..n_objs {
        let name_len = read_u32(at) as usize;
        let n_tris = read_u32(at + 4) as usize;
        at += 8;
        let name = std::str::from_utf8(&bytes[at..at + name_len])?.to_string();
        at += name_len;
        let mut tris = Vec::with_capacity(n_tris);
        for _ in 0..n_tris {
            let mut f = [0.0f32; 42];
            for k in 0..42 {
                f[k] = read_f32(at + k * 4);
            }
            at += 42 * 4;
            tris.push(Tri {
                uv: [Vec2::new(f[0], f[1]), Vec2::new(f[2], f[3]), Vec2::new(f[4], f[5])],
                pos: [
                    Vec3::new(f[6], f[7], f[8]),
                    Vec3::new(f[9], f[10], f[11]),
                    Vec3::new(f[12], f[13], f[14]),
                ],
                nor: [
                    Vec3::new(f[15], f[16], f[17]),
                    Vec3::new(f[18], f[19], f[20]),
                    Vec3::new(f[21], f[22], f[23]),
                ],
                tan: [
                    Vec3::new(f[24], f[25], f[26]),
                    Vec3::new(f[27], f[28], f[29]),
                    Vec3::new(f[30], f[31], f[32]),
                ],
                bit: [
                    Vec3::new(f[33], f[34], f[35]),
                    Vec3::new(f[36], f[37], f[38]),
                    Vec3::new(f[39], f[40], f[41]),
                ],
            });
        }
        objs.push(MeshObject { name, tris });
    }
    Ok(objs)
}

fn load_depth_bin(path: &Path) -> Result<(ImgF32, Vec<u8>)> {
    let bytes = fs::read(path).with_context(|| format!("Read depth map {}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"MPD1" {
        bail!("Expected MPD1 depth binary at {} (re-run `forge project-capture`)", path.display());
    }
    let w = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let n = w * h;
    let mut depth = vec![0.0f32; n];
    for (i, d) in depth.iter_mut().enumerate() {
        let at = 12 + i * 4;
        *d = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    }
    let mask = bytes[12 + n * 4..12 + n * 4 + n].to_vec();
    Ok((ImgF32 { w, h, c: 1, data: depth }, mask))
}

fn gaussian_blur_1ch(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 2.5).ceil().max(1.0) as isize;
    let klen = (2 * r + 1) as usize;
    let mut k = vec![0.0f32; klen];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma).max(1e-6);
    let mut sum = 0.0f32;
    for i in -r..=r {
        let v = (-(i * i) as f32 * inv2s2).exp();
        k[(i + r) as usize] = v;
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }

    // Horizontal pass
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for d in -r..=r {
                let sx = (x as isize + d).clamp(0, w as isize - 1) as usize;
                acc += src[base + sx] * k[(d + r) as usize];
            }
            row[x] = acc;
        }
    });

    // Vertical pass
    let mut dst = vec![0.0f32; w * h];
    dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for d in -r..=r {
                let sy = (y as isize + d).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * k[(d + r) as usize];
            }
            row[x] = acc;
        }
    });
    dst
}

fn compute_silhouette_fade(mask: &[u8], w: usize, h: usize) -> ImgF32 {
    // 3x3 erosion + soft Gaussian falloff inside silhouette.
    let mut eroded = vec![0.0f32; w * h];
    eroded.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut ok = true;
            for dy in -1isize..=1 {
                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -1isize..=1 {
                    let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    if mask[sy * w + sx] == 0 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            row[x] = if ok { 1.0 } else { 0.0 };
        }
    });
    let mut blurred = gaussian_blur_1ch(&eroded, w, h, 1.8);
    for (b, &m) in blurred.iter_mut().zip(mask) {
        if m == 0 {
            *b = 0.0;
        }
    }
    ImgF32 { w, h, c: 1, data: blurred }
}

fn compute_auto_align(rgb: &ImgF32, gt_mask: &[u8], mw: usize, mh: usize) -> [f32; 4] {
    let w = rgb.w;
    let h = rgb.h;
    let mut cr = Vec::with_capacity(256);
    let mut cg = Vec::with_capacity(256);
    let mut cb = Vec::with_capacity(256);
    let cw = 8.min(w);
    let ch = 8.min(h);
    for &(ox, oy) in &[(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)] {
        for y in oy..oy + ch {
            for x in ox..ox + cw {
                let i = (y * w + x) * 3;
                cr.push(rgb.data[i]);
                cg.push(rgb.data[i + 1]);
                cb.push(rgb.data[i + 2]);
            }
        }
    }
    cr.sort_by(f32::total_cmp);
    cg.sort_by(f32::total_cmp);
    cb.sort_by(f32::total_cmp);
    let bg = Vec3::new(cr[cr.len() / 2], cg[cg.len() / 2], cb[cb.len() / 2]);

    let (mut px0, mut py0, mut px1, mut py1) = (w, h, 0usize, 0usize);
    let mut fg_cnt = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let c = Vec3::new(rgb.data[i], rgb.data[i + 1], rgb.data[i + 2]);
            if (c - bg).length_squared() > 0.08 * 0.08 {
                fg_cnt += 1;
                px0 = px0.min(x);
                py0 = py0.min(y);
                px1 = px1.max(x + 1);
                py1 = py1.max(y + 1);
            }
        }
    }
    if fg_cnt < (w * h) / 100 || px1 <= px0 || py1 <= py0 {
        return [1.0, 1.0, 0.0, 0.0];
    }

    let (mut gx0, mut gy0, mut gx1, mut gy1) = (mw, mh, 0usize, 0usize);
    let mut gt_cnt = 0usize;
    for y in 0..mh {
        for x in 0..mw {
            if gt_mask[y * mw + x] != 0 {
                gt_cnt += 1;
                gx0 = gx0.min(x);
                gy0 = gy0.min(y);
                gx1 = gx1.max(x + 1);
                gy1 = gy1.max(y + 1);
            }
        }
    }
    if gt_cnt < 16 || gx1 <= gx0 || gy1 <= gy0 {
        return [1.0, 1.0, 0.0, 0.0];
    }

    let (fx0, fx1) = (px0 as f32 / w as f32, px1 as f32 / w as f32);
    let (fy0, fy1) = (py0 as f32 / h as f32, py1 as f32 / h as f32);
    let (mx0, mx1) = (gx0 as f32 / mw as f32, gx1 as f32 / mw as f32);
    let (my0, my1) = (gy0 as f32 / mh as f32, gy1 as f32 / mh as f32);

    let sx = (fx1 - fx0).max(1e-4) / (mx1 - mx0).max(1e-4);
    let sy = (fy1 - fy0).max(1e-4) / (my1 - my0).max(1e-4);
    if !(0.88..=1.12).contains(&sx) || !(0.88..=1.12).contains(&sy) {
        return [1.0, 1.0, 0.0, 0.0];
    }
    let tx = (fx0 + fx1) * 0.5 - sx * (mx0 + mx1) * 0.5;
    let ty = (fy0 + fy1) * 0.5 - sy * (my0 + my1) * 0.5;
    if tx.abs() > 0.08 || ty.abs() > 0.08 {
        return [1.0, 1.0, 0.0, 0.0];
    }
    [sx, sy, tx, ty]
}

fn extract_normal_detail_xy(normal_rgb: &ImgF32, mask: &[u8], mw: usize, mh: usize, sigma: f32) -> ImgF32 {
    let w = normal_rgb.w;
    let h = normal_rgb.h;
    let n = w * h;
    let mut nx = vec![0.0f32; n];
    let mut ny = vec![0.0f32; n];
    let mut m_f = vec![0.0f32; n];

    for y in 0..h {
        let my = ((y * mh) / h).min(mh - 1);
        for x in 0..w {
            let mx = ((x * mw) / w).min(mw - 1);
            let m = if mask[my * mw + mx] != 0 { 1.0 } else { 0.0 };
            let i = y * w + x;
            m_f[i] = m;
            let v = Vec3::new(
                normal_rgb.data[i * 3] * 2.0 - 1.0,
                normal_rgb.data[i * 3 + 1] * 2.0 - 1.0,
                normal_rgb.data[i * 3 + 2] * 2.0 - 1.0,
            )
            .normalize_or(Vec3::Z);
            nx[i] = v.x * m;
            ny[i] = v.y * m;
        }
    }

    let m_blur = gaussian_blur_1ch(&m_f, w, h, sigma);
    let nx_blur = gaussian_blur_1ch(&nx, w, h, sigma);
    let ny_blur = gaussian_blur_1ch(&ny, w, h, sigma);

    let mut data = vec![0.0f32; n * 2];
    for i in 0..n {
        let m = m_f[i];
        if m > 0.0 {
            let mb = m_blur[i].max(1e-4);
            data[i * 2] = (nx[i] - nx_blur[i] / mb) * m;
            data[i * 2 + 1] = (ny[i] - ny_blur[i] / mb) * m;
        }
    }
    ImgF32 { w, h, c: 2, data }
}

struct PreparedView {
    is_ortho: bool,
    r_cam: Mat3,
    r_cam_t: Mat3,
    cam_pos: Vec3,
    inv_rot: Mat3,
    inv_tr: Vec3,
    ortho_w: f32,
    ortho_h: f32,
    fx: f32,
    fy: f32,
    cam_dir: Vec3,
    align: [f32; 4],
    depth: ImgF32,
    sil_fade: ImgF32,
    albedo: ImgF32,
    normal: Option<ImgF32>,
    normal_detail: Option<ImgF32>,
    roughness: Option<ImgF32>,
    metallic: Option<ImgF32>,
    height: Option<ImgF32>,
    emission: Option<ImgF32>,
}

impl PreparedView {
    #[inline]
    fn project(&self, p: Vec3, n: Vec3, pcf_radius: f32, depth_bias_abs: f32) -> (f32, f32, f32, f32) {
        let p_cam = self.inv_rot * p + self.inv_tr;
        let z = -p_cam.z;
        if z <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let (u_raw, v_raw, ndotv) = if self.is_ortho {
            (
                p_cam.x / self.ortho_w + 0.5,
                0.5 - p_cam.y / self.ortho_h,
                n.dot(self.cam_dir).clamp(0.0, 1.0),
            )
        } else {
            let to_cam = (self.cam_pos - p).normalize_or_zero();
            (
                (p_cam.x / z) * self.fx + 0.5,
                0.5 - (p_cam.y / z) * self.fy,
                n.dot(to_cam).clamp(0.0, 1.0),
            )
        };
        if u_raw < 0.002 || u_raw > 0.998 || v_raw < 0.002 || v_raw > 0.998 || ndotv <= 0.02 {
            return (0.0, 0.0, 0.0, 0.0);
        }

        let inv_dw = pcf_radius / self.depth.w as f32;
        let inv_dh = pcf_radius / self.depth.h as f32;
        let bias = depth_bias_abs / ndotv.max(0.22);
        let mut hits = 0.0f32;
        for &(ox, oy) in &PCF_OFFSETS {
            let uu = (u_raw + ox * inv_dw).clamp(0.0, 1.0);
            let vv = (v_raw + oy * inv_dh).clamp(0.0, 1.0);
            let ds = self.depth.sample_bilinear_1(uu, vv);
            if ds > 0.0 && z <= ds + bias {
                hits += 1.0;
            }
        }
        let fade = self.sil_fade.sample_bilinear_1(u_raw, v_raw);
        let vis = (hits / PCF_OFFSETS.len() as f32) * fade;
        let u_img = (u_raw * self.align[0] + self.align[2]).clamp(0.0, 1.0);
        let v_img = (v_raw * self.align[1] + self.align[3]).clamp(0.0, 1.0);
        (u_img, v_img, vis, ndotv)
    }
}

fn mat3_from_rows(m: &[[f32; 4]; 4]) -> Mat3 {
    // Row-major JSON matrix -> glam column-major Mat3.
    Mat3::from_cols(
        Vec3::new(m[0][0], m[1][0], m[2][0]),
        Vec3::new(m[0][1], m[1][1], m[2][1]),
        Vec3::new(m[0][2], m[1][2], m[2][2]),
    )
}

fn uvs_overlap(objs: &[MeshObject]) -> bool {
    if objs.len() <= 1 {
        return false;
    }
    let grid = 128usize;
    let mut seen = vec![0u32; grid * grid];
    let mut overlap = 0usize;
    let mut total = 0usize;
    for obj in objs {
        let mut occ = vec![false; grid * grid];
        for t in &obj.tris {
            for uv in &t.uv {
                let ux = ((uv.x * grid as f32) as isize).clamp(0, grid as isize - 1) as usize;
                let uy = ((uv.y * grid as f32) as isize).clamp(0, grid as isize - 1) as usize;
                occ[uy * grid + ux] = true;
            }
        }
        for i in 0..grid * grid {
            if occ[i] {
                total += 1;
                if seen[i] > 0 {
                    overlap += 1;
                }
                seen[i] += 1;
            }
        }
    }
    overlap > 12.max((total as f32 * 0.03) as usize)
}

fn dilate_parallel(buf: &mut [f32], valid: &[bool], w: usize, h: usize, ch: usize, iters: usize) {
    let mut cur_mask = valid.to_vec();
    let mut next_mask = cur_mask.clone();
    let mut next_buf = buf.to_vec();
    let shifts: [(isize, isize); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)];

    for _ in 0..iters {
        let changed = std::sync::atomic::AtomicBool::new(false);
        next_buf
            .par_chunks_mut(w * ch)
            .zip(next_mask.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (row_out, mask_out))| {
                let mut row_changed = false;
                for x in 0..w {
                    let idx = y * w + x;
                    if cur_mask[idx] {
                        mask_out[x] = true;
                        row_out[x * ch..(x + 1) * ch].copy_from_slice(&buf[idx * ch..(idx + 1) * ch]);
                        continue;
                    }
                    let mut acc = [0.0f32; 3];
                    let mut cnt = 0.0f32;
                    for &(dy, dx) in &shifts {
                        let ny = y as isize + dy;
                        let nx = x as isize + dx;
                        if ny < 0 || ny >= h as isize || nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let ni = ny as usize * w + nx as usize;
                        if cur_mask[ni] {
                            for k in 0..ch {
                                acc[k] += buf[ni * ch + k];
                            }
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let inv = 1.0 / cnt;
                        for k in 0..ch {
                            row_out[x * ch + k] = acc[k] * inv;
                        }
                        mask_out[x] = true;
                        row_changed = true;
                    } else {
                        mask_out[x] = false;
                        row_out[x * ch..(x + 1) * ch].copy_from_slice(&buf[idx * ch..(idx + 1) * ch]);
                    }
                }
                if row_changed {
                    changed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        buf.copy_from_slice(&next_buf);
        cur_mask.copy_from_slice(&next_mask);
        if !changed.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
    }
}

fn write_png_8(path: &Path, data: &[f32], w: usize, h: usize, is_gray: bool) -> Result<()> {
    let f = File::create(path)?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    enc.set_color(if is_gray { png::ColorType::Grayscale } else { png::ColorType::Rgb });
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header()?;
    let bytes: Vec<u8> = data.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    writer.write_image_data(&bytes)?;
    Ok(())
}

fn write_png_16(path: &Path, data: &[f32], w: usize, h: usize, is_gray: bool) -> Result<()> {
    let f = File::create(path)?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    enc.set_color(if is_gray { png::ColorType::Grayscale } else { png::ColorType::Rgb });
    enc.set_depth(png::BitDepth::Sixteen);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header()?;
    let mut bytes = vec![0u8; data.len() * 2];
    bytes.par_chunks_mut(2).zip(data.par_iter()).for_each(|(dst, &v)| {
        let u = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let be = u.to_be_bytes();
        dst[0] = be[0];
        dst[1] = be[1];
    });
    writer.write_image_data(&bytes)?;
    Ok(())
}

fn bake_group(
    tris: &[Tri],
    views: &[PreparedView],
    cfg: &BakeConfig,
    bbox_diag: f32,
    out_dir: &Path,
    prefix: &str,
    label: &str,
) -> Result<BTreeMap<String, String>> {
    let tex = cfg.tex;
    let n_px = tex * tex;
    let ssaa_offsets: &[(f32, f32)] = if cfg.ssaa == 2 { &RGSS_OFFSETS } else { &[(0.0, 0.0)] };
    let is_cosine = cfg.mode == "cosine";
    let has_normal = cfg.normal.is_some();
    let normal_detail = cfg.normal_mode == "detail";
    let has_rough = cfg.roughness.is_some();
    let has_metal = cfg.metallic.is_some();
    let has_height = cfg.height.is_some();
    let has_emit = cfg.emission.is_some();
    let depth_bias_abs = cfg.depth_bias * bbox_diag;

    println!(
        "  [Rust] Baking '{}' ({} tris) at {}x{}, {}x RGSS, mode={}...",
        label,
        tris.len(),
        tex,
        tex,
        ssaa_offsets.len(),
        cfg.mode
    );

    // Bin triangles into horizontal 64-row UV bands for lock-free parallel rasterization.
    let n_bands = tex.div_ceil(BAND_ROWS);
    let mut band_tris: Vec<Vec<usize>> = vec![Vec::new(); n_bands];
    for (ti, t) in tris.iter().enumerate() {
        let y0_f = ((1.0 - t.uv[0].y).min(1.0 - t.uv[1].y).min(1.0 - t.uv[2].y)) * tex as f32;
        let y1_f = ((1.0 - t.uv[0].y).max(1.0 - t.uv[1].y).max(1.0 - t.uv[2].y)) * tex as f32;
        let b0 = ((y0_f.floor() as isize).clamp(0, tex as isize - 1) as usize) / BAND_ROWS;
        let b1 = ((y1_f.ceil() as isize).clamp(0, tex as isize - 1) as usize) / BAND_ROWS;
        for b in b0..=b1 {
            band_tris[b].push(ti);
        }
    }

    // Per-band parallel rasterization + projection.
    struct BandResult {
        y0: usize,
        bh: usize,
        albedo: Vec<f32>,
        normal: Vec<f32>,
        rough: Vec<f32>,
        metal: Vec<f32>,
        height: Vec<f32>,
        emit: Vec<f32>,
        valid: Vec<bool>,
        covered_cnt: usize,
        valid_cnt: usize,
    }

    let bands: Vec<BandResult> = (0..n_bands)
        .into_par_iter()
        .map(|bi| {
            let y0 = bi * BAND_ROWS;
            let y1 = (y0 + BAND_ROWS).min(tex);
            let bh = y1 - y0;
            let bpx = bh * tex;

            let mut alb_acc = vec![0.0f32; bpx * 3];
            let mut nor_acc = if has_normal { vec![0.0f32; bpx * 3] } else { Vec::new() };
            let mut rgh_acc = if has_rough { vec![0.0f32; bpx] } else { Vec::new() };
            let mut met_acc = if has_metal { vec![0.0f32; bpx] } else { Vec::new() };
            let mut hgt_acc = if has_height { vec![0.0f32; bpx] } else { Vec::new() };
            let mut emi_acc = if has_emit { vec![0.0f32; bpx * 3] } else { Vec::new() };
            let mut hits = vec![0u8; bpx];
            let mut uv_cov = vec![false; bpx];

            // Reusable band-local G-buffer (fits in cache).
            let mut s_valid = vec![false; bpx];
            let mut s_pos = vec![Vec3::ZERO; bpx];
            let mut s_nor = vec![Vec3::Z; bpx];
            let mut s_tan = vec![Vec3::X; bpx];
            let mut s_bit = vec![Vec3::Y; bpx];

            for &(ox, oy) in ssaa_offsets {
                s_valid.fill(false);

                // Rasterize triangles in this band.
                for &ti in &band_tris[bi] {
                    let t = &tris[ti];
                    let ax = t.uv[0].x * tex as f32;
                    let ay = (1.0 - t.uv[0].y) * tex as f32;
                    let bx = t.uv[1].x * tex as f32;
                    let by = (1.0 - t.uv[1].y) * tex as f32;
                    let cx = t.uv[2].x * tex as f32;
                    let cy = (1.0 - t.uv[2].y) * tex as f32;

                    let denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
                    if denom.abs() < 1e-9 {
                        continue;
                    }
                    let inv_d = 1.0 / denom;

                    let xmin = (ax.min(bx).min(cx).floor() as isize).max(0) as usize;
                    let xmax = (ax.max(bx).max(cx).ceil() as isize).min(tex as isize - 1) as usize;
                    let ymin = (ay.min(by).min(cy).floor() as isize).max(y0 as isize) as usize;
                    let ymax = (ay.max(by).max(cy).ceil() as isize).min(y1 as isize - 1) as usize;
                    if xmin > xmax || ymin > ymax {
                        continue;
                    }

                    for py in ymin..=ymax {
                        let gy = py as f32 + 0.5 + oy;
                        let row_off = (py - y0) * tex;
                        for px in xmin..=xmax {
                            let gx = px as f32 + 0.5 + ox;
                            let w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) * inv_d;
                            if w0 < -1e-4 {
                                continue;
                            }
                            let w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) * inv_d;
                            if w1 < -1e-4 {
                                continue;
                            }
                            let w2 = 1.0 - w0 - w1;
                            if w2 < -1e-4 {
                                continue;
                            }
                            let idx = row_off + px;
                            s_valid[idx] = true;
                            uv_cov[idx] = true;
                            s_pos[idx] = t.pos[0] * w0 + t.pos[1] * w1 + t.pos[2] * w2;
                            let n = (t.nor[0] * w0 + t.nor[1] * w1 + t.nor[2] * w2).normalize_or(Vec3::Z);
                            let mut tg = t.tan[0] * w0 + t.tan[1] * w1 + t.tan[2] * w2;
                            tg = (tg - n * tg.dot(n)).normalize_or(Vec3::X);
                            let bt = (t.bit[0] * w0 + t.bit[1] * w1 + t.bit[2] * w2).normalize_or(Vec3::Y);
                            s_nor[idx] = n;
                            s_tan[idx] = tg;
                            s_bit[idx] = bt;
                        }
                    }
                }

                // Project every covered sub-sample in this band across all cameras.
                for idx in 0..bpx {
                    if !s_valid[idx] {
                        continue;
                    }
                    let p = s_pos[idx];
                    let n = s_nor[idx];
                    let tg = s_tan[idx];
                    let bt = s_bit[idx];

                    let mut c_alb = [0.0f32; 3];
                    let mut c_nor = Vec3::ZERO;
                    let mut c_rgh = 0.0f32;
                    let mut c_met = 0.0f32;
                    let mut c_hgt = 0.0f32;
                    let mut c_emi = [0.0f32; 3];
                    let mut w_tot = 0.0f32;

                    for vd in views {
                        let (u_img, v_img, vis, ndotv) = vd.project(p, n, cfg.pcf_radius, depth_bias_abs);
                        if vis <= 1e-5 {
                            continue;
                        }
                        let eff_w = if is_cosine {
                            vis * ndotv.powf(cfg.sharpness)
                        } else {
                            let alpha_c = vis * smoothstep(0.16, 0.52, ndotv);
                            (1.0 - w_tot).clamp(0.0, 1.0) * alpha_c
                        };
                        if eff_w <= 1e-5 {
                            continue;
                        }
                        w_tot += eff_w;

                        let sa = vd.albedo.sample_catmull_rom_3(u_img, v_img);
                        c_alb[0] += eff_w * sa[0];
                        c_alb[1] += eff_w * sa[1];
                        c_alb[2] += eff_w * sa[2];

                        if let Some(ref r_img) = vd.roughness {
                            c_rgh += eff_w * r_img.sample_catmull_rom_1(u_img, v_img);
                        }
                        if let Some(ref m_img) = vd.metallic {
                            c_met += eff_w * m_img.sample_catmull_rom_1(u_img, v_img);
                        }
                        if let Some(ref h_img) = vd.height {
                            c_hgt += eff_w * h_img.sample_catmull_rom_1(u_img, v_img);
                        }
                        if let Some(ref e_img) = vd.emission {
                            let se = e_img.sample_catmull_rom_3(u_img, v_img);
                            c_emi[0] += eff_w * se[0];
                            c_emi[1] += eff_w * se[1];
                            c_emi[2] += eff_w * se[2];
                        }
                        if has_normal {
                            let n_cam = if normal_detail {
                                let dxy = vd.normal_detail.as_ref().unwrap().sample_catmull_rom_2(u_img, v_img);
                                let ngc = vd.r_cam_t * n;
                                let nxc = (ngc.x + dxy[0]).clamp(-0.96, 0.96);
                                let nyc = (ngc.y + dxy[1]).clamp(-0.96, 0.96);
                                let nzc = (1.0 - nxc * nxc - nyc * nyc).max(0.05).sqrt();
                                Vec3::new(nxc, nyc, nzc)
                            } else {
                                let sn = vd.normal.as_ref().unwrap().sample_catmull_rom_3(u_img, v_img);
                                Vec3::new(sn[0] * 2.0 - 1.0, sn[1] * 2.0 - 1.0, sn[2] * 2.0 - 1.0).normalize_or(Vec3::Z)
                            };
                            let n_world = vd.r_cam * n_cam;
                            let n_tan = Vec3::new(
                                n_world.dot(tg),
                                n_world.dot(bt),
                                n_world.dot(n).max(0.05),
                            )
                            .normalize_or(Vec3::Z);
                            c_nor += n_tan * eff_w;
                        }
                    }

                    if w_tot > 1e-5 {
                        let inv_w = 1.0 / w_tot;
                        hits[idx] += 1;
                        alb_acc[idx * 3] += c_alb[0] * inv_w;
                        alb_acc[idx * 3 + 1] += c_alb[1] * inv_w;
                        alb_acc[idx * 3 + 2] += c_alb[2] * inv_w;
                        if has_normal {
                            let nn = c_nor * inv_w;
                            nor_acc[idx * 3] += nn.x;
                            nor_acc[idx * 3 + 1] += nn.y;
                            nor_acc[idx * 3 + 2] += nn.z;
                        }
                        if has_rough {
                            rgh_acc[idx] += c_rgh * inv_w;
                        }
                        if has_metal {
                            met_acc[idx] += c_met * inv_w;
                        }
                        if has_height {
                            hgt_acc[idx] += c_hgt * inv_w;
                        }
                        if has_emit {
                            emi_acc[idx * 3] += c_emi[0] * inv_w;
                            emi_acc[idx * 3 + 1] += c_emi[1] * inv_w;
                            emi_acc[idx * 3 + 2] += c_emi[2] * inv_w;
                        }
                    }
                }
            }

            // Average across RGSS hits.
            let mut valid = vec![false; bpx];
            let mut valid_cnt = 0usize;
            let mut covered_cnt = 0usize;
            for i in 0..bpx {
                if uv_cov[i] {
                    covered_cnt += 1;
                }
                if hits[i] > 0 {
                    valid[i] = true;
                    valid_cnt += 1;
                    let inv = 1.0 / hits[i] as f32;
                    alb_acc[i * 3] *= inv;
                    alb_acc[i * 3 + 1] *= inv;
                    alb_acc[i * 3 + 2] *= inv;
                    if has_normal {
                        nor_acc[i * 3] *= inv;
                        nor_acc[i * 3 + 1] *= inv;
                        nor_acc[i * 3 + 2] *= inv;
                    }
                    if has_rough {
                        rgh_acc[i] *= inv;
                    }
                    if has_metal {
                        met_acc[i] *= inv;
                    }
                    if has_height {
                        hgt_acc[i] *= inv;
                    }
                    if has_emit {
                        emi_acc[i * 3] *= inv;
                        emi_acc[i * 3 + 1] *= inv;
                        emi_acc[i * 3 + 2] *= inv;
                    }
                }
            }

            BandResult {
                y0,
                bh,
                albedo: alb_acc,
                normal: nor_acc,
                rough: rgh_acc,
                metal: met_acc,
                height: hgt_acc,
                emit: emi_acc,
                valid,
                covered_cnt,
                valid_cnt,
            }
        })
        .collect();

    // Stitch bands into full atlas buffers.
    let mut albedo = vec![0.0f32; n_px * 3];
    let mut normal = if has_normal { vec![0.0f32; n_px * 3] } else { Vec::new() };
    let mut rough = if has_rough { vec![0.0f32; n_px] } else { Vec::new() };
    let mut metal = if has_metal { vec![0.0f32; n_px] } else { Vec::new() };
    let mut height = if has_height { vec![0.0f32; n_px] } else { Vec::new() };
    let mut emit = if has_emit { vec![0.0f32; n_px * 3] } else { Vec::new() };
    let mut valid = vec![false; n_px];
    let mut total_cov = 0usize;
    let mut total_val = 0usize;

    for b in bands {
        let off = b.y0 * tex;
        let len = b.bh * tex;
        albedo[off * 3..(off + len) * 3].copy_from_slice(&b.albedo);
        if has_normal {
            normal[off * 3..(off + len) * 3].copy_from_slice(&b.normal);
        }
        if has_rough {
            rough[off..off + len].copy_from_slice(&b.rough);
        }
        if has_metal {
            metal[off..off + len].copy_from_slice(&b.metal);
        }
        if has_height {
            height[off..off + len].copy_from_slice(&b.height);
        }
        if has_emit {
            emit[off * 3..(off + len) * 3].copy_from_slice(&b.emit);
        }
        valid[off..off + len].copy_from_slice(&b.valid);
        total_cov += b.covered_cnt;
        total_val += b.valid_cnt;
    }

    let cov_pct = 100.0 * total_val as f64 / total_cov.max(1) as f64;
    println!("    Projection coverage: {cov_pct:.1}% of UV texels ({total_val} / {total_cov})");

    let dilate_iters = cfg.dilate.max(24);
    let stem = if prefix.is_empty() { String::new() } else { format!("{prefix}_") };
    let mut out_maps = BTreeMap::new();

    // Compute median valid albedo before dilation for occluded interior fallback.
    let mut med = [0.5f32; 3];
    if total_val > 0 {
        let stride = (total_val / 50_000).max(1);
        let (mut rs, mut gs, mut bs) = (Vec::new(), Vec::new(), Vec::new());
        let mut seen = 0usize;
        for i in 0..n_px {
            if valid[i] {
                if seen % stride == 0 {
                    rs.push(albedo[i * 3]);
                    gs.push(albedo[i * 3 + 1]);
                    bs.push(albedo[i * 3 + 2]);
                }
                seen += 1;
            }
        }
        rs.sort_by(f32::total_cmp);
        gs.sort_by(f32::total_cmp);
        bs.sort_by(f32::total_cmp);
        med = [rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]];
    }

    dilate_parallel(&mut albedo, &valid, tex, tex, 3, dilate_iters);
    if total_val > 0 {
        albedo.par_chunks_mut(3).zip(valid.par_iter()).for_each(|(px, &v)| {
            if !v && (px[0] + px[1] + px[2]) < 1e-6 {
                px[0] = med[0];
                px[1] = med[1];
                px[2] = med[2];
            }
        });
    }
    let p_alb = out_dir.join(format!("{stem}base_color.png"));
    write_png_8(&p_alb, &albedo, tex, tex, false)?;
    out_maps.insert("base_color".into(), p_alb.display().to_string());

    if has_normal {
        for i in 0..n_px {
            if !valid[i] {
                normal[i * 3] = 0.0;
                normal[i * 3 + 1] = 0.0;
                normal[i * 3 + 2] = 1.0;
            }
        }
        dilate_parallel(&mut normal, &valid, tex, tex, 3, dilate_iters);
        normal.par_chunks_mut(3).for_each(|px| {
            let n = Vec3::new(px[0], px[1], px[2]).normalize_or(Vec3::Z);
            px[0] = (n.x * 0.5 + 0.5).clamp(0.0, 1.0);
            px[1] = (n.y * 0.5 + 0.5).clamp(0.0, 1.0);
            px[2] = (n.z * 0.5 + 0.5).clamp(0.0, 1.0);
        });
        let p_nor = out_dir.join(format!("{stem}normal.png"));
        write_png_16(&p_nor, &normal, tex, tex, false)?;
        out_maps.insert("normal".into(), p_nor.display().to_string());
    }

    if has_rough {
        if let Some((rlo, rhi)) = cfg.rough_range
            && total_val > 0
        {
            let stride = (total_val / 50_000).max(1);
            let mut vals = Vec::new();
            let mut seen = 0usize;
            for i in 0..n_px {
                if valid[i] {
                    if seen % stride == 0 {
                        vals.push(rough[i]);
                    }
                    seen += 1;
                }
            }
            vals.sort_by(f32::total_cmp);
            let lo = vals[(vals.len() as f32 * 0.01) as usize];
            let hi = vals[((vals.len() as f32 * 0.99) as usize).min(vals.len() - 1)];
            let inv_span = 1.0 / (hi - lo).max(1e-4);
            rough.par_iter_mut().for_each(|v| {
                let norm = ((*v - lo) * inv_span).clamp(0.0, 1.0);
                *v = (rlo + (rhi - rlo) * norm).clamp(0.04, 0.99);
            });
        }
        dilate_parallel(&mut rough, &valid, tex, tex, 1, dilate_iters);
        let p_rgh = out_dir.join(format!("{stem}roughness.png"));
        write_png_8(&p_rgh, &rough, tex, tex, true)?;
        out_maps.insert("roughness".into(), p_rgh.display().to_string());
    }

    if has_metal {
        dilate_parallel(&mut metal, &valid, tex, tex, 1, dilate_iters);
        let p_met = out_dir.join(format!("{stem}metallic.png"));
        write_png_8(&p_met, &metal, tex, tex, true)?;
        out_maps.insert("metallic".into(), p_met.display().to_string());
    }

    if has_rough || has_metal {
        let mut orm = vec![1.0f32; n_px * 3];
        orm.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            px[0] = 1.0;
            px[1] = if has_rough { rough[i] } else { 0.55 };
            px[2] = if has_metal { metal[i] } else { 0.0 };
        });
        let p_orm = out_dir.join(format!("{stem}orm.png"));
        write_png_8(&p_orm, &orm, tex, tex, false)?;
        out_maps.insert("orm".into(), p_orm.display().to_string());
    }

    if has_height {
        dilate_parallel(&mut height, &valid, tex, tex, 1, dilate_iters);
        let p_hgt = out_dir.join(format!("{stem}height.png"));
        write_png_16(&p_hgt, &height, tex, tex, true)?;
        out_maps.insert("height".into(), p_hgt.display().to_string());
    }

    if has_emit {
        dilate_parallel(&mut emit, &valid, tex, tex, 3, dilate_iters);
        let p_emi = out_dir.join(format!("{stem}emission.png"));
        write_png_8(&p_emi, &emit, tex, tex, false)?;
        out_maps.insert("emission".into(), p_emi.display().to_string());
    }

    Ok(out_maps)
}

/// Run the native Rust multi-angle projection baker and return the path to `bake_manifest.json`.
pub fn run_bake(cfg: &BakeConfig) -> Result<PathBuf> {
    let t0 = Instant::now();
    let rig_path = cfg.rig_dir.join("rig.json");
    let rig: RigJson = serde_json::from_slice(
        &fs::read(&rig_path).with_context(|| format!("Missing rig.json in {}", cfg.rig_dir.display()))?,
    )?;
    let mesh_cache_path = rig
        .mesh_cache
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| cfg.rig_dir.join("mesh_cache.bin"));
    if !mesh_cache_path.exists() {
        bail!("Missing mesh_cache.bin at {} (re-run `forge project-capture`)", mesh_cache_path.display());
    }
    let mesh_objs = load_mesh_cache(&mesh_cache_path)?;

    let out_dir = cfg.out_dir.clone().unwrap_or_else(|| cfg.rig_dir.join("baked"));
    fs::create_dir_all(&out_dir)?;

    let mut cams = rig.cameras;
    if let Some(ref vo) = cfg.view_order {
        let order: Vec<&str> = vo.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        let mut reordered = Vec::with_capacity(cams.len());
        for name in &order {
            if let Some(c) = cams.iter().find(|c| c.name == *name) {
                reordered.push(c.clone());
            }
        }
        for c in &cams {
            if !order.contains(&c.name.as_str()) {
                reordered.push(c.clone());
            }
        }
        cams = reordered;
    }

    // Load all channel views once (grid PNG/JPEG decoded once per channel).
    let alb_views = load_channel_views(&cfg.albedo, &cams, "albedo", false)?;
    let nor_views = cfg
        .normal
        .as_deref()
        .map(|p| load_channel_views(p, &cams, "normal", false))
        .transpose()?;
    let rgh_views = cfg
        .roughness
        .as_deref()
        .map(|p| load_channel_views(p, &cams, "roughness", true))
        .transpose()?;
    let met_views = cfg
        .metallic
        .as_deref()
        .map(|p| load_channel_views(p, &cams, "metallic", true))
        .transpose()?;
    let hgt_views = cfg
        .height
        .as_deref()
        .map(|p| load_channel_views(p, &cams, "height", true))
        .transpose()?;
    let emi_views = cfg
        .emission
        .as_deref()
        .map(|p| load_channel_views(p, &cams, "emission", false))
        .transpose()?;

    // Prepare depth maps, silhouette fades, auto-alignment, and normal detail maps in parallel.
    let mut views = Vec::with_capacity(cams.len());
    for (i, cam) in cams.iter().enumerate() {
        let (depth, mask) = load_depth_bin(Path::new(&cam.depth_path))?;
        let sil_fade = compute_silhouette_fade(&mask, depth.w, depth.h);
        let alb = &alb_views[i];
        let align = if cfg.align == "auto" {
            let a = compute_auto_align(alb, &mask, depth.w, depth.h);
            if a != [1.0, 1.0, 0.0, 0.0] {
                println!(
                    "  [{}] auto-align: scale=({:.3},{:.3}) shift=({:+.3},{:+.3})",
                    cam.name, a[0], a[1], a[2], a[3]
                );
            }
            a
        } else {
            [1.0, 1.0, 0.0, 0.0]
        };

        let r_cam = mat3_from_rows(&cam.matrix_world);
        let r_cam_t = r_cam.transpose();
        let cam_pos = Vec3::new(cam.matrix_world[0][3], cam.matrix_world[1][3], cam.matrix_world[2][3]);
        let inv_rot = mat3_from_rows(&cam.matrix_world_inv);
        let inv_tr = Vec3::new(
            cam.matrix_world_inv[0][3],
            cam.matrix_world_inv[1][3],
            cam.matrix_world_inv[2][3],
        );

        let aspect = depth.w as f32 / depth.h as f32;
        let (ortho_w, ortho_h) = if aspect >= 1.0 {
            (cam.ortho_scale, cam.ortho_scale / aspect)
        } else {
            (cam.ortho_scale * aspect, cam.ortho_scale)
        };
        let (fx, fy) = if cam.sensor_fit == "VERTICAL" || (cam.sensor_fit == "AUTO" && aspect < 1.0) {
            let fy = cam.lens / cam.sensor_height;
            (fy / aspect, fy)
        } else {
            let fx = cam.lens / cam.sensor_width;
            (fx, fx * aspect)
        };

        let normal_detail = if cfg.normal_mode == "detail" {
            nor_views
                .as_ref()
                .map(|nv| extract_normal_detail_xy(&nv[i], &mask, depth.w, depth.h, cfg.normal_detail_sigma))
        } else {
            None
        };

        views.push(PreparedView {
            is_ortho: cam.cam_type == "ORTHO",
            r_cam,
            r_cam_t,
            cam_pos,
            inv_rot,
            inv_tr,
            ortho_w,
            ortho_h,
            fx,
            fy,
            cam_dir: r_cam.z_axis,
            align,
            depth,
            sil_fade,
            albedo: ImgF32 { w: alb.w, h: alb.h, c: alb.c, data: alb.data.clone() },
            normal: nor_views.as_ref().map(|v| ImgF32 {
                w: v[i].w,
                h: v[i].h,
                c: v[i].c,
                data: v[i].data.clone(),
            }),
            normal_detail,
            roughness: rgh_views.as_ref().map(|v| ImgF32 {
                w: v[i].w,
                h: v[i].h,
                c: v[i].c,
                data: v[i].data.clone(),
            }),
            metallic: met_views.as_ref().map(|v| ImgF32 {
                w: v[i].w,
                h: v[i].h,
                c: v[i].c,
                data: v[i].data.clone(),
            }),
            height: hgt_views.as_ref().map(|v| ImgF32 {
                w: v[i].w,
                h: v[i].h,
                c: v[i].c,
                data: v[i].data.clone(),
            }),
            emission: emi_views.as_ref().map(|v| ImgF32 {
                w: v[i].w,
                h: v[i].h,
                c: v[i].c,
                data: v[i].data.clone(),
            }),
        });
    }

    // Filter to rig objects order.
    let target_objs: Vec<&MeshObject> = rig
        .objects
        .iter()
        .filter_map(|name| mesh_objs.iter().find(|o| o.name == *name))
        .collect();
    if target_objs.is_empty() {
        bail!("No target objects matched in mesh_cache.bin");
    }

    let atlas_mode = match cfg.atlas.as_str() {
        "shared" => "shared",
        "per-object" => "per-object",
        _ => {
            if target_objs.len() <= 1 || rig.uv_mode == "shared" || !uvs_overlap(&mesh_objs) {
                "shared"
            } else {
                "per-object"
            }
        }
    };

    let mut all_maps = BTreeMap::new();
    if atlas_mode == "shared" {
        let flat: Vec<Tri> = target_objs.iter().flat_map(|o| o.tris.iter().copied()).collect();
        let maps = bake_group(&flat, &views, cfg, rig.bounds_diag, &out_dir, "", "shared")?;
        all_maps.insert("shared".into(), maps);
    } else {
        for obj in &target_objs {
            let safe: String = obj
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            let maps = bake_group(&obj.tris, &views, cfg, rig.bounds_diag, &out_dir, &safe, &obj.name)?;
            all_maps.insert(obj.name.clone(), maps);
        }
    }

    let manifest_path = out_dir.join("bake_manifest.json");
    let manifest = BakeManifest {
        rig_dir: cfg.rig_dir.display().to_string(),
        mode: cfg.mode.clone(),
        tex: cfg.tex,
        ssaa: cfg.ssaa,
        atlas: atlas_mode.into(),
        maps: all_maps,
    };
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "[MultiProj Rust bake] Done in {:.2}s -> {}",
        t0.elapsed().as_secs_f32(),
        out_dir.display()
    );
    Ok(manifest_path)
}
