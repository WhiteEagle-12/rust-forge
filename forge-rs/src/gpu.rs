//! High-level GPU engine managing the EGL OpenGL 4.6 context, precompiled shaders,
//! 3D noise LUT, coarse SDF acceleration texture, LRU compiled shader cache, and scratch SSBOs.

use crate::gl_raw::*;
use crate::shaders::*;
use anyhow::{anyhow, Context, Result};
use glam::Vec3;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::path::Path;

pub const MODE_BEAUTY: i32 = 0;
pub const MODE_CLAY: i32 = 1;
pub const MODE_ALBEDO: i32 = 2;
pub const MODE_NORMALS: i32 = 3;
pub const MODE_STEPS: i32 = 4;
pub const MODE_PARTS: i32 = 5;
pub const MODE_SLICE: i32 = 6;

pub fn mode_from_str(s: &str) -> Result<i32> {
    Ok(match s {
        "beauty" => MODE_BEAUTY,
        "clay" => MODE_CLAY,
        "albedo" => MODE_ALBEDO,
        "normals" => MODE_NORMALS,
        "steps" => MODE_STEPS,
        "parts" => MODE_PARTS,
        "slice" => MODE_SLICE,
        _ => anyhow::bail!("Unknown view mode: {s}"),
    })
}

pub struct ViewParams {
    pub cam: Vec3,
    pub target: Vec3,
    pub width: u32,
    pub height: u32,
    pub mode: i32,
    pub fov_deg: f32,
    pub samples: u32,
    pub ground: bool,
    pub exposure: f32,
    pub slice_n: [f32; 3],
    pub slice_o: f32,
    pub light_mode: i32,
    pub sun_dir: Vec3,
    pub ground_y: f32,
    pub ground_color: [f32; 3],
    pub tonemap: i32,
}

pub struct LoadedModel {
    pub hash: u64,
    pub dist_prog: GLuint,
    pub mat_prog: GLuint,
    pub bmin: Vec3,
    pub bmax: Vec3,
    pub scale: f32,
    pub relax: f32,
    pub part_names: BTreeMap<i32, String>,
    pub has_glass_hint: bool,
}

pub struct BakedPoints {
    pub pos: Vec<[f32; 3]>,
    pub geom_n: Vec<[f32; 3]>,
    pub shade_n: Vec<[f32; 3]>,
    pub color: Vec<[f32; 3]>,
    pub rough: Vec<f32>,
    pub metal: Vec<f32>,
    pub ao: Vec<f32>,
    pub sss: Vec<f32>,
    pub emit: Vec<f32>,
    pub emit_rgb: Vec<[f32; 3]>,
    pub bump_h: Vec<f32>,
    pub trans: Vec<f32>,
    pub part: Vec<i32>,
    pub coat: Vec<f32>,
    pub coat_rough: Vec<f32>,
    pub sheen: Vec<f32>,
    pub aniso: Vec<f32>,
}

struct CachedProgs {
    dist_prog: GLuint,
    mat_prog: GLuint, // 0 if not compiled yet
    last_used: u64,
}

struct GrowBuf {
    id: GLuint,
    cap: usize,
}

impl GrowBuf {
    fn new() -> Self {
        Self { id: 0, cap: 0 }
    }
    fn ensure(&mut self, gl: &Gl, bytes: usize) -> GLuint {
        let need = bytes.max(64);
        if self.id == 0 || self.cap < need {
            gl.delete_buffer(self.id);
            let alloc = need.next_power_of_two().max(need);
            self.id = gl.new_buffer(alloc, None);
            self.cap = alloc;
        }
        self.id
    }
    fn destroy(&mut self, gl: &Gl) {
        gl.delete_buffer(self.id);
        self.id = 0;
        self.cap = 0;
    }
}

pub struct GpuEngine {
    pub egl: EglContext,
    noise_tex: GLuint,
    decal_tex: [GLuint; 12],
    dummy_decal: GLuint,
    coarse_tex: GLuint,
    coarse_dim: [usize; 3],
    coarse_min: Vec3,
    coarse_inv_span: Vec3,
    coarse_safe: f32,

    scatter_min: Vec3,
    scatter_inv_span: Vec3,
    scatter_dim: [i32; 3],
    scatter_count: i32,
    b_inst_cell: GrowBuf,
    b_inst_data: GrowBuf,

    pub studio_prog: GLuint,
    pub glass_prep_prog: GLuint,
    pub resolve_prog: GLuint,
    pub uv_raster_prog: GLuint,
    pub jfa_seed_prog: GLuint,
    pub jfa_step_prog: GLuint,

    cache: HashMap<u64, CachedProgs>,
    use_tick: u64,

    // Reusable scratch SSBOs (zero alloc per view!)
    b_dist: GrowBuf,
    b_hit: GrowBuf,
    b_geom: GrowBuf,
    b_surf: GrowBuf,
    b_shad: GrowBuf,
    b_mat_c: GrowBuf,
    b_mat_n: GrowBuf,
    b_mat_m: GrowBuf,
    b_mat_e: GrowBuf,
    b_mat_emit: GrowBuf,
    b_accum: GrowBuf,
    b_rgba: GrowBuf,
    b_extra: GrowBuf,
    b_glass: GrowBuf,
    b_stats: GrowBuf,
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        let gl = &self.egl.gl;
        for (_, p) in self.cache.drain() {
            gl.delete_program(p.dist_prog);
            gl.delete_program(p.mat_prog);
        }
        gl.delete_program(self.studio_prog);
        gl.delete_program(self.glass_prep_prog);
        gl.delete_program(self.resolve_prog);
        gl.delete_program(self.uv_raster_prog);
        gl.delete_program(self.jfa_seed_prog);
        gl.delete_program(self.jfa_step_prog);
        gl.delete_texture(self.noise_tex);
        for &t in &self.decal_tex {
            if t != 0 && t != self.dummy_decal {
                gl.delete_texture(t);
            }
        }
        gl.delete_texture(self.dummy_decal);
        gl.delete_texture(self.coarse_tex);
        self.b_inst_cell.destroy(gl);
        self.b_inst_data.destroy(gl);
        self.b_dist.destroy(gl);
        self.b_hit.destroy(gl);
        self.b_geom.destroy(gl);
        self.b_surf.destroy(gl);
        self.b_shad.destroy(gl);
        self.b_mat_c.destroy(gl);
        self.b_mat_n.destroy(gl);
        self.b_mat_m.destroy(gl);
        self.b_mat_e.destroy(gl);
        self.b_mat_emit.destroy(gl);
        self.b_accum.destroy(gl);
        self.b_rgba.destroy(gl);
        self.b_extra.destroy(gl);
        self.b_glass.destroy(gl);
        self.b_stats.destroy(gl);
    }
}

fn hash_str(a: &str, b: &str, c: &str) -> u64 {
    let mut h = DefaultHasher::new();
    a.hash(&mut h);
    b.hash(&mut h);
    c.hash(&mut h);
    h.finish()
}

impl GpuEngine {
    pub fn new(forced_device: Option<usize>) -> Result<Self> {
        let egl = EglContext::new(forced_device)?;
        let gl = &egl.gl;

        // Compile all model-independent static shaders ONCE!
        let noise_prog = gl
            .compile_compute(NOISE_GEN_COMP)
            .map_err(|e| anyhow!("noise_gen compile failed:\n{e}"))?;
        let studio_prog = gl
            .compile_compute(STUDIO_PASS_COMP)
            .map_err(|e| anyhow!("studio_pass compile failed:\n{e}"))?;
        let glass_prep_prog = gl
            .compile_compute(GLASS_PREP_COMP)
            .map_err(|e| anyhow!("glass_prep compile failed:\n{e}"))?;
        let resolve_prog = gl
            .compile_compute(RESOLVE_COMP)
            .map_err(|e| anyhow!("resolve compile failed:\n{e}"))?;
        let uv_raster_prog = gl
            .compile_graphics(UV_RASTER_VERT, UV_RASTER_FRAG)
            .map_err(|e| anyhow!("uv_raster compile failed:\n{e}"))?;
        let jfa_seed_prog = gl
            .compile_compute(JFA_SEED_COMP)
            .map_err(|e| anyhow!("jfa_seed compile failed:\n{e}"))?;
        let jfa_step_prog = gl
            .compile_compute(JFA_STEP_COMP)
            .map_err(|e| anyhow!("jfa_step compile failed:\n{e}"))?;

        // Bake 64^3 RGBA16F seamless 3D noise/fBm/Voronoi LUT on GPU (~2 ms)
        let mut noise_tex = 0;
        unsafe {
            (gl.CreateTextures)(GL_TEXTURE_3D, 1, &mut noise_tex);
            (gl.TextureStorage3D)(noise_tex, 1, GL_RGBA16F, 64, 64, 64);
            (gl.TextureParameteri)(noise_tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (gl.TextureParameteri)(noise_tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (gl.TextureParameteri)(noise_tex, GL_TEXTURE_WRAP_S, GL_REPEAT);
            (gl.TextureParameteri)(noise_tex, GL_TEXTURE_WRAP_T, GL_REPEAT);
            (gl.TextureParameteri)(noise_tex, GL_TEXTURE_WRAP_R, GL_REPEAT);

            (gl.UseProgram)(noise_prog);
            (gl.BindImageTexture)(0, noise_tex, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
            (gl.DispatchCompute)(16, 16, 16);
            (gl.MemoryBarrier)(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            (gl.BindTextureUnit)(7, noise_tex);
        }
        gl.delete_program(noise_prog);

        // 1x1 transparent dummy decal texture bound to units 2..5 and 8..15 by default (12 slots)
        let mut dummy_decal = 0u32;
        let zero_px = [0u8; 4];
        unsafe {
            (gl.CreateTextures)(GL_TEXTURE_2D, 1, &mut dummy_decal);
            (gl.TextureStorage2D)(dummy_decal, 1, GL_RGBA8, 1, 1);
            (gl.TextureSubImage2D)(dummy_decal, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, zero_px.as_ptr() as *const _);
            (gl.TextureParameteri)(dummy_decal, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (gl.TextureParameteri)(dummy_decal, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (gl.TextureParameteri)(dummy_decal, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (gl.TextureParameteri)(dummy_decal, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            for slot in 0..12 {
                (gl.BindTextureUnit)(Self::decal_unit(slot), dummy_decal);
            }
        }

        let mut b_inst_cell = GrowBuf::new();
        let mut b_inst_data = GrowBuf::new();
        let c0 = b_inst_cell.ensure(gl, 64);
        let d0 = b_inst_data.ensure(gl, 64);
        unsafe {
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 10, c0);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 11, d0);
        }

        Ok(Self {
            egl,
            noise_tex,
            decal_tex: [dummy_decal; 12],
            dummy_decal,
            coarse_tex: 0,
            coarse_dim: [0; 3],
            coarse_min: Vec3::ZERO,
            coarse_inv_span: Vec3::ZERO,
            coarse_safe: 0.0,
            scatter_min: Vec3::ZERO,
            scatter_inv_span: Vec3::ONE,
            scatter_dim: [1, 1, 1],
            scatter_count: 0,
            b_inst_cell,
            b_inst_data,
            studio_prog,
            glass_prep_prog,
            resolve_prog,
            uv_raster_prog,
            jfa_seed_prog,
            jfa_step_prog,
            cache: HashMap::new(),
            use_tick: 0,
            b_dist: GrowBuf::new(),
            b_hit: GrowBuf::new(),
            b_geom: GrowBuf::new(),
            b_surf: GrowBuf::new(),
            b_shad: GrowBuf::new(),
            b_mat_c: GrowBuf::new(),
            b_mat_n: GrowBuf::new(),
            b_mat_m: GrowBuf::new(),
            b_mat_e: GrowBuf::new(),
            b_mat_emit: GrowBuf::new(),
            b_accum: GrowBuf::new(),
            b_rgba: GrowBuf::new(),
            b_extra: GrowBuf::new(),
            b_glass: GrowBuf::new(),
            b_stats: GrowBuf::new(),
        })
    }

    #[inline]
    fn decal_unit(slot: usize) -> u32 {
        if slot < 4 { 2 + slot as u32 } else { 4 + slot as u32 }
    }

    /// Load an external PNG decal/heightmap into slot 0..11 (clamped).
    pub fn load_decal_png(&mut self, slot: usize, path: &Path) -> Result<()> {
        self.load_decal_png_opts(slot, path, false)
    }

    /// Load an external PNG into slot 0..11 (GL units 2..5, 8..15), clamped or repeating.
    pub fn load_decal_png_opts(&mut self, slot: usize, path: &Path, repeat: bool) -> Result<()> {
        if slot >= 12 {
            anyhow::bail!("Texture/decal slot {slot} out of range (0..11)");
        }
        let bytes = std::fs::read(path)
            .with_context(|| format!("Cannot open image {}", path.display()))?;
        let (w, h, rgba) = if bytes.starts_with(&[0xFF, 0xD8]) {
            let mut dec = jpeg_decoder::Decoder::new(&bytes[..]);
            let raw = dec.decode().with_context(|| format!("Failed to decode JPEG {}", path.display()))?;
            let info = dec.info().ok_or_else(|| anyhow!("Missing JPEG info for {}", path.display()))?;
            let (w, h) = (info.width as i32, info.height as i32);
            let mut rgba = vec![255u8; (w as usize) * (h as usize) * 4];
            match info.pixel_format {
                jpeg_decoder::PixelFormat::RGB24 => {
                    for (i, ch) in raw.chunks_exact(3).enumerate() {
                        rgba[i * 4] = ch[0];
                        rgba[i * 4 + 1] = ch[1];
                        rgba[i * 4 + 2] = ch[2];
                    }
                }
                jpeg_decoder::PixelFormat::L8 => {
                    for (i, &g) in raw.iter().enumerate() {
                        rgba[i * 4] = g;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = g;
                    }
                }
                jpeg_decoder::PixelFormat::CMYK32 => {
                    for (i, ch) in raw.chunks_exact(4).enumerate() {
                        let k = ch[3] as u16;
                        rgba[i * 4] = ((ch[0] as u16 * k) / 255) as u8;
                        rgba[i * 4 + 1] = ((ch[1] as u16 * k) / 255) as u8;
                        rgba[i * 4 + 2] = ((ch[2] as u16 * k) / 255) as u8;
                    }
                }
                other => anyhow::bail!("Unsupported JPEG pixel format: {other:?}"),
            }
            (w, h, rgba)
        } else {
            let mut decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
            decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = decoder.read_info()?;
            let mut raw = vec![0u8; reader.output_buffer_size()];
            let info = reader.next_frame(&mut raw)?;
            let (w, h) = (info.width as i32, info.height as i32);
            let mut rgba = vec![255u8; (w as usize) * (h as usize) * 4];
            match info.color_type {
                png::ColorType::Rgba => {
                    let n = rgba.len();
                    rgba.copy_from_slice(&raw[..n]);
                }
                png::ColorType::Rgb => {
                    for (i, ch) in raw[..(w as usize * h as usize * 3)].chunks_exact(3).enumerate() {
                        rgba[i * 4] = ch[0];
                        rgba[i * 4 + 1] = ch[1];
                        rgba[i * 4 + 2] = ch[2];
                    }
                }
                png::ColorType::Grayscale => {
                    for (i, &g) in raw[..(w as usize * h as usize)].iter().enumerate() {
                        rgba[i * 4] = g;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = g;
                    }
                }
                png::ColorType::GrayscaleAlpha => {
                    for (i, ch) in raw[..(w as usize * h as usize * 2)].chunks_exact(2).enumerate() {
                        rgba[i * 4] = ch[0];
                        rgba[i * 4 + 1] = ch[0];
                        rgba[i * 4 + 2] = ch[0];
                        rgba[i * 4 + 3] = ch[1];
                    }
                }
                other => anyhow::bail!("Unsupported PNG color type: {other:?}"),
            }
            (w, h, rgba)
        };
        let gl = &self.egl.gl;
        if self.decal_tex[slot] != 0 && self.decal_tex[slot] != self.dummy_decal {
            gl.delete_texture(self.decal_tex[slot]);
        }
        let mut tex = 0u32;
        unsafe {
            (gl.CreateTextures)(GL_TEXTURE_2D, 1, &mut tex);
            (gl.TextureStorage2D)(tex, 1, GL_RGBA8, w, h);
            (gl.TextureSubImage2D)(tex, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.as_ptr() as *const _);
            (gl.TextureParameteri)(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (gl.TextureParameteri)(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            let wrap = if repeat { GL_REPEAT } else { GL_CLAMP_TO_EDGE };
            (gl.TextureParameteri)(tex, GL_TEXTURE_WRAP_S, wrap);
            (gl.TextureParameteri)(tex, GL_TEXTURE_WRAP_T, wrap);
            (gl.BindTextureUnit)(Self::decal_unit(slot), tex);
        }
        self.decal_tex[slot] = tex;
        Ok(())
    }

    fn bind_scatter_uniforms(&self, prog: GLuint) {
        if prog == 0 { return; }
        let gl = &self.egl.gl;
        gl.set_3f(prog, "uScatterMin", self.scatter_min.x, self.scatter_min.y, self.scatter_min.z);
        gl.set_3f(prog, "uScatterInvSpan", self.scatter_inv_span.x, self.scatter_inv_span.y, self.scatter_inv_span.z);
        gl.set_3i(prog, "uScatterDim", self.scatter_dim[0], self.scatter_dim[1], self.scatter_dim[2]);
        gl.set_i(prog, "uScatterCount", self.scatter_count);
    }

    /// Populate the O(1) 32x32x32 GPU spatial scatter grid from `// @scatter` directives!
    pub fn build_scatter_grid(&mut self, model: &LoadedModel, specs: &[ScatterSpec]) {
        self.scatter_count = 0;
        if specs.is_empty() {
            self.bind_scatter_uniforms(model.dist_prog);
            self.bind_scatter_uniforms(model.mat_prog);
            return;
        }
        // Disable scatter while probing base surface so instances land on base geometry
        self.bind_scatter_uniforms(model.dist_prog);
        self.bind_scatter_uniforms(model.mat_prog);

        fn halton(mut i: usize, base: usize) -> f32 {
            let mut f = 1.0f32;
            let mut r = 0.0f32;
            while i > 0 {
                f /= base as f32;
                r += f * (i % base) as f32;
                i /= base;
            }
            r
        }

        let mut insts: Vec<([f32; 4], [f32; 4])> = Vec::new();
        for sp in specs {
            let mut placed = 0usize;
            let max_tries = sp.count * 6;
            for k in 0..max_tries {
                if placed >= sp.count { break; }
                let idx = (sp.seed as usize).wrapping_add(k + 1);
                let ux = halton(idx, 2);
                let uz = halton(idx, 3);
                let ur = halton(idx, 5);
                let us = halton(idx, 7);
                let x = model.bmin.x + ux * (model.bmax.x - model.bmin.x);
                let z = model.bmin.z + uz * (model.bmax.z - model.bmin.z);
                let ro = Vec3::new(x, model.bmax.y + 0.05 * model.scale, z);
                if let Some((hit, _t, n, pid)) = self.ray_probe(model, ro, Vec3::new(0.0, -1.0, 0.0)) {
                    if n.y < sp.min_normal_y { continue; }
                    if let Some(tp) = sp.target_part {
                        if pid != tp { continue; }
                    }
                    let rad = sp.r_min + (sp.r_max - sp.r_min) * ur;
                    let group_seed = (sp.group as f32) + us.clamp(0.0, 0.999);
                    insts.push(([hit.x, hit.y, hit.z, rad], [n.x, n.y, n.z, group_seed]));
                    placed += 1;
                }
            }
        }

        if insts.is_empty() {
            return;
        }

        // Size the uniform spatial grid dynamically from max instance radius so cell >= max_r / 0.70,
        // preventing large scattered instances from clipping across 3x3x3 cell boundaries!
        let max_r = insts.iter().map(|i| i.0[3]).fold(1e-4f32, f32::max);
        let pad = Vec3::splat((0.04 * model.scale).max(max_r * 1.5));
        let lo = model.bmin - pad;
        let hi = model.bmax + pad;
        let span = (hi - lo).max(Vec3::splat(1e-4));
        let min_cell = max_r / 0.70;
        let gx = ((span.x / min_cell).floor() as usize).clamp(4, 32);
        let gy = ((span.y / min_cell).floor() as usize).clamp(4, 32);
        let gz = ((span.z / min_cell).floor() as usize).clamp(4, 32);
        let inv_span = Vec3::ONE / span;

        let mut buckets: Vec<Vec<([f32; 4], [f32; 4])>> = vec![Vec::new(); gx * gy * gz];
        for item in insts {
            let p = Vec3::new(item.0[0], item.0[1], item.0[2]);
            let u = ((p - lo) * inv_span).clamp(Vec3::ZERO, Vec3::splat(0.9999));
            let cx = (u.x * gx as f32) as usize;
            let cy = (u.y * gy as f32) as usize;
            let cz = (u.z * gz as f32) as usize;
            buckets[cz * gx * gy + cy * gx + cx].push(item);
        }

        let mut cells = vec![[0u32; 2]; gx * gy * gz];
        let mut flat_data: Vec<[f32; 4]> = Vec::new();
        for (ci, b) in buckets.into_iter().enumerate() {
            let start = (flat_data.len() / 2) as u32;
            let cnt = b.len() as u32;
            cells[ci] = [start, cnt];
            for (a, bn) in b {
                flat_data.push(a);
                flat_data.push(bn);
            }
        }

        let gl = &self.egl.gl;
        let bc = self.b_inst_cell.ensure(gl, cells.len() * 8);
        let bd = self.b_inst_data.ensure(gl, flat_data.len() * 16);
        gl.write_buffer(bc, &cells);
        gl.write_buffer(bd, &flat_data);
        unsafe {
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 10, bc);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 11, bd);
        }

        self.scatter_min = lo;
        self.scatter_inv_span = inv_span;
        self.scatter_dim = [gx as i32, gy as i32, gz as i32];
        self.scatter_count = (flat_data.len() / 2) as i32;
        self.bind_scatter_uniforms(model.dist_prog);
        self.bind_scatter_uniforms(model.mat_prog);
    }

    /// Compile or fetch cached GPU programs for `model_path`.
    pub fn load_model(&mut self, model_path: &Path, lib_dir: &Path, need_mat: bool) -> Result<LoadedModel> {
        let model_src = std::fs::read_to_string(model_path)
            .with_context(|| format!("Failed to read {}", model_path.display()))?;
        let model_name = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.glsl");
        let (bmin_a, bmax_a) = parse_bounds(&model_src)?;
        let bmin = Vec3::from(bmin_a);
        let bmax = Vec3::from(bmax_a);
        let scale = (bmax - bmin).length();
        let part_names = parse_part_names(&model_src);
        let has_glass_hint = model_src.contains("mGlass") || model_src.contains(".trans");

        let crane_raw = std::fs::read_to_string(lib_dir.join("crane_sdf.glsl"))
            .with_context(|| format!("Missing crane_sdf.glsl in {}", lib_dir.display()))?;
        let forge_raw = std::fs::read_to_string(lib_dir.join("forge.glsl"))
            .with_context(|| format!("Missing forge.glsl in {}", lib_dir.display()))?;

        let hash = hash_str(&crane_raw, &forge_raw, &model_src);
        self.use_tick += 1;

        let t_comp0 = std::time::Instant::now();
        let prof = std::env::var("FORGE_PROFILE").is_ok();
        let gl = &self.egl.gl;
        let (dist_prog, mat_prog) = if let Some(entry) = self.cache.get_mut(&hash) {
            entry.last_used = self.use_tick;
            if need_mat && entry.mat_prog == 0 {
                let crane_p = patch_crane_for_lut(&crane_raw);
                let forge_p = patch_forge_lib(&forge_raw);
                let msrc = build_mat_shader(&crane_p, &forge_p, &model_src);
                entry.mat_prog = gl
                    .compile_compute(&msrc)
                    .map_err(|e| anyhow!("{}", format_glsl_error(&e, model_name)))?;
                if prof { eprintln!("[prof] mat_compile={:.3}s (dist cached)", t_comp0.elapsed().as_secs_f64()); }
            }
            (entry.dist_prog, entry.mat_prog)
        } else {
            // Evict oldest if cache > 16 models
            if self.cache.len() >= 16 {
                if let Some((&old_k, _)) = self.cache.iter().min_by_key(|(_, v)| v.last_used) {
                    if let Some(old) = self.cache.remove(&old_k) {
                        gl.delete_program(old.dist_prog);
                        gl.delete_program(old.mat_prog);
                    }
                }
            }
            let crane_p = patch_crane_for_lut(&crane_raw);
            let forge_p = patch_forge_lib(&forge_raw);
            let dsrc = build_dist_shader(&crane_p, &forge_p, &model_src);
            let dp = gl
                .compile_compute(&dsrc)
                .map_err(|e| anyhow!("{}", format_glsl_error(&e, model_name)))?;
            let t_d = t_comp0.elapsed().as_secs_f64();
            let mp = if need_mat {
                let msrc = build_mat_shader(&crane_p, &forge_p, &model_src);
                match gl.compile_compute(&msrc) {
                    Ok(p) => p,
                    Err(e) => {
                        gl.delete_program(dp);
                        return Err(anyhow!("{}", format_glsl_error(&e, model_name)));
                    }
                }
            } else {
                0
            };
            if prof {
                eprintln!("[prof] dist_compile={:.3}s mat_compile={:.3}s", t_d, t_comp0.elapsed().as_secs_f64() - t_d);
            }
            self.cache.insert(
                hash,
                CachedProgs {
                    dist_prog: dp,
                    mat_prog: mp,
                    last_used: self.use_tick,
                },
            );
            (dp, mp)
        };

        // Ensure noise LUT (unit 7) and decals/textures (units 2..5, 8..15) are bound
        unsafe { (self.egl.gl.BindTextureUnit)(7, self.noise_tex) };
        let parent_dir = model_path.parent().unwrap_or_else(|| Path::new("."));
        for (slot, rel, repeat) in parse_decal_directives(&model_src) {
            let p = Path::new(&rel);
            let full = if p.is_absolute() { p.to_path_buf() } else { parent_dir.join(p) };
            self.load_decal_png_opts(slot, &full, repeat)?;
        }

        let loaded = LoadedModel {
            hash,
            dist_prog,
            mat_prog,
            bmin,
            bmax,
            scale,
            relax: 1.0,
            part_names,
            has_glass_hint,
        };

        let scatters = parse_scatter_directives(&model_src);
        self.build_scatter_grid(&loaded, &scatters);

        Ok(loaded)
    }

    /// Evaluate a 3D distance grid on the GPU. Returns `(dist[z,y,x], [nx, ny, nz], cell)`.
    pub fn eval_grid(
        &mut self,
        model: &LoadedModel,
        lo: Vec3,
        hi: Vec3,
        res: usize,
    ) -> (Vec<f32>, [usize; 3], f32) {
        let span = hi - lo;
        let max_span = span.x.max(span.y).max(span.z);
        let cell = max_span / (res.saturating_sub(1).max(1) as f32);
        let nx = ((span.x / cell).ceil() as usize + 1).max(2);
        let ny = ((span.y / cell).ceil() as usize + 1).max(2);
        let nz = ((span.z / cell).ceil() as usize + 1).max(2);

        let total = nx * ny * nz;
        let mut out = vec![0.0f32; total];
        let slab = ((1usize << 25) / (nx * ny)).max(1).min(nz);

        let gl = &self.egl.gl;
        let b_dist = self.b_dist.ensure(gl, nx * ny * slab * 4);
        let prog = model.dist_prog;

        unsafe {
            (gl.UseProgram)(prog);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_dist);
            (gl.BindTextureUnit)(7, self.noise_tex);
        }
        gl.set_i(prog, "uZero", 0);
        gl.set_i(prog, "uPass", DPASS_GRID);
        gl.set_f(prog, "uScale", model.scale);
        gl.set_3f(prog, "uCell", cell, cell, cell);

        for z0 in (0..nz).step_by(slab) {
            let dz = slab.min(nz - z0);
            let n = nx * ny * dz;
            gl.set_3f(prog, "uOrigin", lo.x, lo.y, lo.z + z0 as f32 * cell);
            gl.set_3i(prog, "uDim", nx as i32, ny as i32, dz as i32);
            gl.set_i(prog, "uCount", n as i32);
            unsafe {
                (gl.DispatchCompute)(((n + 63) / 64) as u32, 1, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }
            let slice = &mut out[z0 * nx * ny..(z0 + dz) * nx * ny];
            gl.read_buffer(b_dist, slice);
        }

        (out, [nx, ny, nz], cell)
    }

    /// Upload a coarse 3D SDF grid as a `sampler3D` (unit 6) for exact empty-space jumping!
    pub fn upload_coarse_sdf(&mut self, dist: &[f32], dim: [usize; 3], lo: Vec3, cell: f32) {
        let gl = &self.egl.gl;
        if self.coarse_tex == 0 || self.coarse_dim != dim {
            gl.delete_texture(self.coarse_tex);
            let mut tex = 0;
            unsafe {
                (gl.CreateTextures)(GL_TEXTURE_3D, 1, &mut tex);
                (gl.TextureStorage3D)(tex, 1, GL_R32F, dim[0] as i32, dim[1] as i32, dim[2] as i32);
                (gl.TextureParameteri)(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                (gl.TextureParameteri)(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                (gl.TextureParameteri)(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                (gl.TextureParameteri)(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                (gl.TextureParameteri)(tex, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
            }
            self.coarse_tex = tex;
            self.coarse_dim = dim;
        }
        unsafe {
            (gl.TextureSubImage3D)(
                self.coarse_tex,
                0,
                0,
                0,
                0,
                dim[0] as i32,
                dim[1] as i32,
                dim[2] as i32,
                GL_RED,
                GL_FLOAT,
                dist.as_ptr() as *const _,
            );
            (gl.BindTextureUnit)(6, self.coarse_tex);
        }
        // Texel centers sit at lo + (i + 0.5) in normalized [0..1] when using (p - lo) / ((dim - 1)*cell)
        // More accurately for GL_LINEAR: u = (x_grid + 0.5) / dim => maps x_grid=0 to 0.5/dim!
        // Keep a conservative margin of 1.25 * sqrt(3) * cell so half-texel offset is always safe.
        let span = Vec3::new(
            (dim[0] as f32) * cell,
            (dim[1] as f32) * cell,
            (dim[2] as f32) * cell,
        );
        self.coarse_min = lo - Vec3::splat(0.5 * cell);
        self.coarse_inv_span = Vec3::ONE / span;
        self.coarse_safe = 1.35 * 1.7320508 * cell;
    }

    pub fn disable_coarse_sdf(&mut self) {
        self.coarse_safe = 0.0;
    }

    /// Evaluate sparse bricks of `brick_side^3` points each on GPU (for ultra-fast Dual Contouring).
    pub fn eval_bricks(
        &mut self,
        model: &LoadedModel,
        origin: Vec3,
        cell: f32,
        brick_side: usize,
        bricks: &[[i32; 4]],
    ) -> Vec<f32> {
        let pts_per_brick = brick_side * brick_side * brick_side;
        let total = bricks.len() * pts_per_brick;
        let mut out = vec![0.0f32; total];
        if bricks.is_empty() {
            return out;
        }

        let max_pts_chunk = 1usize << 24; // 16M floats = 64 MB
        let bricks_per_chunk = (max_pts_chunk / pts_per_brick).max(1);
        let gl = &self.egl.gl;
        let prog = model.dist_prog;

        let b_dist = self.b_dist.ensure(gl, bricks_per_chunk.min(bricks.len()) * pts_per_brick * 4);
        let b_extra = self.b_extra.ensure(gl, bricks_per_chunk.min(bricks.len()) * 16);

        unsafe {
            (gl.UseProgram)(prog);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_dist);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_extra);
            (gl.BindTextureUnit)(7, self.noise_tex);
        }
        gl.set_i(prog, "uZero", 0);
        gl.set_i(prog, "uPass", DPASS_BRICK_GRID);
        gl.set_f(prog, "uScale", model.scale);
        gl.set_3f(prog, "uOrigin", origin.x, origin.y, origin.z);
        gl.set_3f(prog, "uCell", cell, cell, cell);
        gl.set_3i(prog, "uDim", brick_side as i32, 0, 0);

        for start in (0..bricks.len()).step_by(bricks_per_chunk) {
            let cnt_b = bricks_per_chunk.min(bricks.len() - start);
            let n = cnt_b * pts_per_brick;
            gl.write_buffer(b_extra, &bricks[start..start + cnt_b]);
            gl.set_i(prog, "uCount", n as i32);
            unsafe {
                (gl.DispatchCompute)(((n + 63) / 64) as u32, 1, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }
            gl.read_buffer(b_dist, &mut out[start * pts_per_brick..(start + cnt_b) * pts_per_brick]);
        }
        out
    }

    /// Project points onto `map(p).d = 0` and compute exact geometric normals on GPU.
    pub fn project_points(
        &mut self,
        model: &LoadedModel,
        pts: &[[f32; 3]],
        eps: f32,
        max_move: f32,
        do_project: bool,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let n_all = pts.len();
        let mut out_p = vec![[0.0f32; 3]; n_all];
        let mut out_n = vec![[0.0f32; 3]; n_all];
        if n_all == 0 {
            return (out_p, out_n);
        }

        let chunk = 1usize << 20; // 1M points per chunk
        let gl = &self.egl.gl;
        let prog = model.dist_prog;
        let cmax = chunk.min(n_all);
        let b_hit = self.b_hit.ensure(gl, cmax * 16);
        let b_geom = self.b_geom.ensure(gl, cmax * 16);

        let mut in4 = vec![[0.0f32; 4]; cmax];
        let mut tmp_p = vec![[0.0f32; 4]; cmax];
        let mut tmp_g = vec![[0.0f32; 4]; cmax];

        unsafe {
            (gl.UseProgram)(prog);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
            (gl.BindTextureUnit)(7, self.noise_tex);
        }
        gl.set_i(prog, "uZero", 0);
        gl.set_i(prog, "uPass", DPASS_PROJECT);
        gl.set_f(prog, "uScale", model.scale);
        gl.set_f(prog, "uEps", eps);
        gl.set_f(prog, "uMaxMove", max_move);
        gl.set_i(prog, "uDoProject", if do_project { 1 } else { 0 });

        for s in (0..n_all).step_by(chunk) {
            let c = chunk.min(n_all - s);
            for i in 0..c {
                let p = pts[s + i];
                in4[i] = [p[0], p[1], p[2], 1.0];
            }
            gl.write_buffer(b_hit, &in4[..c]);
            gl.set_i(prog, "uCount", c as i32);
            unsafe {
                (gl.DispatchCompute)(((c + 63) / 64) as u32, 1, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }
            gl.read_buffer(b_hit, &mut tmp_p[..c]);
            gl.read_buffer(b_geom, &mut tmp_g[..c]);
            for i in 0..c {
                out_p[s + i] = [tmp_p[i][0], tmp_p[i][1], tmp_p[i][2]];
                out_n[s + i] = [tmp_g[i][0], tmp_g[i][1], tmp_g[i][2]];
            }
        }
        (out_p, out_n)
    }

    /// Evaluate full analytic surface properties (project + normal + curvature + AO + finish + bump)
    /// for an arbitrary batch of 3D points (used by `forge mesh` and `forge game` texture baking).
    pub fn bake_points(
        &mut self,
        model: &LoadedModel,
        pts: &[[f32; 3]],
        eps: f32,
        max_move: f32,
        do_project: bool,
        do_finish: bool,
    ) -> BakedPoints {
        let n_all = pts.len();
        let mut res = BakedPoints {
            pos: vec![[0.0; 3]; n_all],
            geom_n: vec![[0.0; 3]; n_all],
            shade_n: vec![[0.0; 3]; n_all],
            color: vec![[0.0; 3]; n_all],
            rough: vec![0.5; n_all],
            metal: vec![0.0; n_all],
            ao: vec![1.0; n_all],
            sss: vec![0.0; n_all],
            emit: vec![0.0; n_all],
            emit_rgb: vec![[0.0; 3]; n_all],
            bump_h: vec![0.0; n_all],
            trans: vec![0.0; n_all],
            part: vec![0; n_all],
            coat: vec![0.0; n_all],
            coat_rough: vec![0.05; n_all],
            sheen: vec![0.0; n_all],
            aniso: vec![0.0; n_all],
        };
        if n_all == 0 {
            return res;
        }
        assert!(model.mat_prog != 0, "bake_points requires mat_prog");

        let chunk = 1usize << 19; // 512k points per chunk (fast, fits comfortably in VRAM)
        let cmax = chunk.min(n_all);
        let gl = &self.egl.gl;

        let b_hit = self.b_hit.ensure(gl, cmax * 16);
        let b_geom = self.b_geom.ensure(gl, cmax * 16);
        let b_surf = self.b_surf.ensure(gl, cmax * 16);
        let b_mat_c = self.b_mat_c.ensure(gl, cmax * 16);
        let b_mat_n = self.b_mat_n.ensure(gl, cmax * 16);
        let b_mat_m = self.b_mat_m.ensure(gl, cmax * 16);
        let b_mat_e = self.b_mat_e.ensure(gl, cmax * 16);
        let b_mat_emit = self.b_mat_emit.ensure(gl, cmax * 16);

        let mut in4 = vec![[0.0f32; 4]; cmax];
        let mut rp = vec![[0.0f32; 4]; cmax];
        let mut rg = vec![[0.0f32; 4]; cmax];
        let mut rc = vec![[0.0f32; 4]; cmax];
        let mut rn = vec![[0.0f32; 4]; cmax];
        let mut rm = vec![[0.0f32; 4]; cmax];
        let mut re = vec![[0.0f32; 4]; cmax];
        let mut rem = vec![[0.0f32; 4]; cmax];

        for s in (0..n_all).step_by(chunk) {
            let c = chunk.min(n_all - s);
            for i in 0..c {
                let p = pts[s + i];
                in4[i] = [p[0], p[1], p[2], 1.0];
            }
            gl.write_buffer(b_hit, &in4[..c]);

            unsafe {
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_mat_c);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_n);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_m);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
                (gl.BindTextureUnit)(7, self.noise_tex);
            }

            let dp = model.dist_prog;
            if do_project {
                unsafe { (gl.UseProgram)(dp) };
                gl.set_i(dp, "uZero", 0);
                gl.set_i(dp, "uPass", DPASS_PROJECT);
                gl.set_i(dp, "uCount", c as i32);
                gl.set_f(dp, "uScale", model.scale);
                gl.set_f(dp, "uEps", eps);
                gl.set_f(dp, "uMaxMove", max_move);
                gl.set_i(dp, "uDoProject", 1);
                unsafe {
                    (gl.DispatchCompute)(((c + 63) / 64) as u32, 1, 1);
                    (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                }
            }

            // Probes: normal + curvature + AO
            unsafe { (gl.UseProgram)(dp) };
            gl.set_i(dp, "uZero", 0);
            gl.set_i(dp, "uPass", DPASS_PROBES);
            gl.set_i(dp, "uCount", c as i32);
            gl.set_f(dp, "uScale", model.scale);
            gl.set_f(dp, "uEps", eps);
            gl.set_i(dp, "uViewMode", if do_finish { MODE_BEAUTY } else { MODE_PARTS });
            gl.set_2f(dp, "uRes", 1.0, 1.0);
            gl.set_f(dp, "uTanHalfFov", 0.0);
            unsafe {
                (gl.DispatchCompute)(((c + 63) / 64) as u32, 1, 1);
                (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
            }

            // Material + finish + bump
            let mp = model.mat_prog;
            unsafe { (gl.UseProgram)(mp) };
            gl.set_i(mp, "uZero", 0);
            gl.set_i(mp, "uCount", c as i32);
            gl.set_f(mp, "uScale", model.scale);
            gl.set_f(mp, "uBumpEps", eps);
            gl.set_i(mp, "uDoFinish", if do_finish { 1 } else { 0 });
            gl.set_i(mp, "uRecordGlass", 0);
            gl.set_i(mp, "uIndirect", 0);
            unsafe {
                (gl.DispatchCompute)(((c + 63) / 64) as u32, 1, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }

            gl.read_buffer(b_hit, &mut rp[..c]);
            gl.read_buffer(b_geom, &mut rg[..c]);
            gl.read_buffer(b_mat_c, &mut rc[..c]);
            gl.read_buffer(b_mat_n, &mut rn[..c]);
            gl.read_buffer(b_mat_m, &mut rm[..c]);
            gl.read_buffer(b_mat_e, &mut re[..c]);
            gl.read_buffer(b_mat_emit, &mut rem[..c]);

            for i in 0..c {
                res.pos[s + i] = [rp[i][0], rp[i][1], rp[i][2]];
                res.geom_n[s + i] = [rg[i][0], rg[i][1], rg[i][2]];
                res.ao[s + i] = rg[i][3];
                res.shade_n[s + i] = [rn[i][0], rn[i][1], rn[i][2]];
                res.rough[s + i] = rn[i][3];
                res.color[s + i] = [rc[i][0], rc[i][1], rc[i][2]];
                res.metal[s + i] = rc[i][3];
                res.sss[s + i] = rm[i][0];
                res.emit[s + i] = rm[i][1];
                res.emit_rgb[s + i] = [rem[i][0], rem[i][1], rem[i][2]];
                res.bump_h[s + i] = rem[i][3];
                res.trans[s + i] = rm[i][2];
                res.part[s + i] = rm[i][3].round() as i32;
                res.coat[s + i] = re[i][0];
                res.coat_rough[s + i] = re[i][1];
                res.sheen[s + i] = re[i][2];
                res.aniso[s + i] = re[i][3];
            }
        }
        res
    }

    /// Render one view completely on the GPU (zero per-sample CPU readback!).
    /// Returns `(rgba8_bytes_top_down, bad_step_fraction)`.
    pub fn render_view(&mut self, model: &LoadedModel, v: &ViewParams) -> (Vec<u8>, f32) {
        let w = v.width as usize;
        let h = v.height as usize;
        let npix = w * h;
        let samples = if v.mode == MODE_SLICE {
            1
        } else if v.mode >= MODE_ALBEDO {
            v.samples.clamp(1, 2)
        } else {
            v.samples.max(1)
        };
        let tan_half_fov = (v.fov_deg.to_radians() * 0.5).tan();

        let gl = &self.egl.gl;
        let b_accum = self.b_accum.ensure(gl, npix * 16);
        let b_hit = self.b_hit.ensure(gl, npix * 16);
        let b_geom = self.b_geom.ensure(gl, npix * 16);
        let b_surf = self.b_surf.ensure(gl, npix * 16);
        let b_shad = self.b_shad.ensure(gl, npix * 16);
        let b_mat_c = self.b_mat_c.ensure(gl, npix * 16);
        let b_mat_n = self.b_mat_n.ensure(gl, npix * 16);
        let b_mat_m = self.b_mat_m.ensure(gl, npix * 16);
        let b_mat_e = self.b_mat_e.ensure(gl, npix * 16);
        let b_mat_emit = self.b_mat_emit.ensure(gl, npix * 16);
        let b_glass = self.b_glass.ensure(gl, (npix + 4) * 4);
        let b_rgba = self.b_rgba.ensure(gl, npix * 4);
        let b_stats = self.b_stats.ensure(gl, 16);

        let dp = model.dist_prog;
        let mp = model.mat_prog;
        let sp = self.studio_prog;
        let gp = self.glass_prep_prog;
        let rp = self.resolve_prog;

        let groups_1d = ((npix + 63) / 64) as u32;
        let gx = ((w + 15) / 16) as u32;
        let gy = ((h + 15) / 16) as u32;

        unsafe {
            (gl.BindTextureUnit)(7, self.noise_tex);
            if self.coarse_tex != 0 {
                (gl.BindTextureUnit)(6, self.coarse_tex);
            }
        }

        // Static per-view uniforms on dist_prog
        gl.set_i(dp, "uZero", 0);
        gl.set_i(dp, "uCount", npix as i32);
        gl.set_f(dp, "uScale", model.scale);
        gl.set_f(dp, "uRelax", model.relax);
        gl.set_2f(dp, "uRes", w as f32, h as f32);
        gl.set_3f(dp, "uCam", v.cam.x, v.cam.y, v.cam.z);
        gl.set_3f(dp, "uTarget", v.target.x, v.target.y, v.target.z);
        gl.set_f(dp, "uTanHalfFov", tan_half_fov);
        gl.set_i(dp, "uViewMode", v.mode);
        gl.set_i(dp, "uGround", if v.ground { 1 } else { 0 });
        gl.set_3f(dp, "uSliceN", v.slice_n[0], v.slice_n[1], v.slice_n[2]);
        gl.set_f(dp, "uSliceO", v.slice_o);
        gl.set_f(dp, "uEps", 0.0);
        gl.set_3f(dp, "uCoarseMin", self.coarse_min.x, self.coarse_min.y, self.coarse_min.z);
        gl.set_3f(
            dp,
            "uCoarseInvSpan",
            self.coarse_inv_span.x,
            self.coarse_inv_span.y,
            self.coarse_inv_span.z,
        );
        gl.set_f(dp, "uCoarseSafe", self.coarse_safe);
        gl.set_i(dp, "uLightMode", v.light_mode);
        let sun = v.sun_dir.normalize_or_zero();
        gl.set_3f(dp, "uSunDir", sun.x, sun.y, sun.z);
        gl.set_f(dp, "uGroundY", v.ground_y);

        // Static per-view uniforms on studio_prog
        gl.set_3f(sp, "uCam", v.cam.x, v.cam.y, v.cam.z);
        gl.set_3f(sp, "uTarget", v.target.x, v.target.y, v.target.z);
        gl.set_f(sp, "uTanHalfFov", tan_half_fov);
        gl.set_i(sp, "uViewMode", v.mode);
        gl.set_i(sp, "uGround", if v.ground { 1 } else { 0 });
        gl.set_f(sp, "uExposure", v.exposure);
        gl.set_f(sp, "uScale", model.scale);
        gl.set_2i(sp, "uRes", w as i32, h as i32);
        gl.set_i(sp, "uLightMode", v.light_mode);
        gl.set_3f(sp, "uSunDir", sun.x, sun.y, sun.z);
        gl.set_3f(sp, "uGroundColor", v.ground_color[0], v.ground_color[1], v.ground_color[2]);

        for f in 0..samples {
            let (jx, jy) = if samples == 1 {
                (0.0f32, 0.0f32)
            } else {
                let ff = f as f32;
                ((ff * 0.754877666).fract() - 0.5, (ff * 0.569840291).fract() - 0.5)
            };

            // 1. Primary Trace
            unsafe {
                (gl.UseProgram)(dp);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_shad);
            }
            gl.set_i(dp, "uPass", DPASS_TRACE);
            gl.set_i(dp, "uCount", npix as i32);
            gl.set_2f(dp, "uJitter", jx, jy);
            unsafe {
                (gl.DispatchCompute)(groups_1d, 1, 1);
                (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
            }

            if v.mode != MODE_SLICE && v.mode != MODE_STEPS {
                // 2. Geometric probes (normal, curvature, AO)
                gl.set_i(dp, "uPass", DPASS_PROBES);
                unsafe {
                    (gl.DispatchCompute)(groups_1d, 1, 1);
                    (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                }

                // 3. Soft shadows (beauty & clay only)
                if v.mode == MODE_BEAUTY || v.mode == MODE_CLAY {
                    gl.set_i(dp, "uPass", DPASS_SHADOWS);
                    unsafe {
                        (gl.DispatchCompute)(groups_1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }
                }

                // 4. Material + finish + bump (beauty, albedo, parts)
                if v.mode == MODE_BEAUTY || v.mode == MODE_ALBEDO || v.mode == MODE_PARTS {
                    let record_glass = v.mode == MODE_BEAUTY && model.has_glass_hint;
                    if record_glass {
                        gl.write_buffer(b_glass, &[0u32]);
                    }
                    unsafe {
                        (gl.UseProgram)(mp);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_mat_c);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_n);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_m);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 8, b_glass);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
                    }
                    gl.set_i(mp, "uZero", 0);
                    gl.set_i(mp, "uCount", npix as i32);
                    gl.set_f(mp, "uScale", model.scale);
                    gl.set_f(mp, "uBumpEps", 0.0);
                    gl.set_i(mp, "uDoFinish", if v.mode == MODE_PARTS { 0 } else { 1 });
                    gl.set_i(mp, "uRecordGlass", if record_glass { 1 } else { 0 });
                    gl.set_i(mp, "uIndirect", 0);
                    unsafe {
                        (gl.DispatchCompute)(groups_1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
                    }
                }
            }

            // 5. Studio lighting + linear sample accumulation
            unsafe {
                (gl.UseProgram)(sp);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_accum);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_shad);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_c);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_n);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 7, b_mat_m);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
            }
            gl.set_2f(sp, "uJitter", jx, jy);
            gl.set_i(sp, "uFrame", f as i32);
            gl.set_i(sp, "uGlassPass", 0);
            unsafe {
                (gl.DispatchCompute)(gx, gy, 1);
                (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
            }

            // 6. Optional Glass interior pass (ONLY if model uses glass and glass pixels were hit!)
            if v.mode == MODE_BEAUTY && model.has_glass_hint {
                let mut gcount = [0u32; 1];
                gl.read_buffer(b_glass, &mut gcount);
                let ng = (gcount[0] as usize).min(npix);
                if ng > 0 {
                    let g1d = ((ng + 63) / 64) as u32;
                    // 6a. Save glass Fresnel factor into gShad[px] (with w = 2.0 marker)
                    unsafe {
                        (gl.UseProgram)(gp);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_shad);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_c);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_n);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 7, b_mat_m);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 8, b_glass);
                    }
                    gl.set_2i(gp, "uRes", w as i32, h as i32);
                    gl.set_3f(gp, "uCam", v.cam.x, v.cam.y, v.cam.z);
                    gl.set_3f(gp, "uTarget", v.target.x, v.target.y, v.target.z);
                    gl.set_f(gp, "uTanHalfFov", tan_half_fov);
                    gl.set_2f(gp, "uJitter", jx, jy);
                    gl.set_i(gp, "uCount", ng as i32);
                    unsafe {
                        (gl.DispatchCompute)(g1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }

                    // 6b. Walk through glass pane & re-trace interior hit (only on `ng` glass pixels!)
                    // Copy gGlass[1..1+ng] indices as gExtra[0..ng].x? Better: read/bind b_glass at offset 4?
                    // Note: glBindBufferRange requires GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT (typically 32B)!
                    // Even simpler: PASS_GLASS_EXIT reads gGlass[1 + id] directly? Let's bind b_glass at binding 5
                    // Wait: gExtra is ivec4[], so let's pass pixel indices cleanly via b_glass!
                    // Actually let's check: in shaders.rs, PASS_GLASS_EXIT did `px = gExtra[id].x;`!
                    // We can change `gExtra` or copy on GPU, OR simpler: in shaders.rs use binding 8 `uint gGlass[]` for PASS_GLASS_EXIT!
                    // Let's use binding 8 in PASS_GLASS_EXIT (1 line edit in shaders.rs)!
                    unsafe {
                        (gl.UseProgram)(dp);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 8, b_glass);
                    }
                    gl.set_i(dp, "uPass", DPASS_GLASS_EXIT);
                    gl.set_i(dp, "uCount", ng as i32);
                    unsafe {
                        (gl.DispatchCompute)(g1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }

                    // 6c. Probes for interior hits (only on `ng` pixels via indirect? Or fast full probes? Wait: probes skips hit.w<=0,
                    //     and non-glass pixels still have front hit.w>0! So we MUST run probes only on glass pixels!
                    //     Let's support `uIndirect == 1` in DPASS_PROBES too — 1 line in shaders.rs!)
                    gl.set_i(dp, "uPass", DPASS_PROBES);
                    gl.set_i(dp, "uIndirect", 1);
                    gl.set_i(dp, "uCount", ng as i32);
                    unsafe {
                        (gl.DispatchCompute)(g1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }
                    gl.set_i(dp, "uIndirect", 0);

                    // 6d. Material for interior hits (indirect on `ng` glass pixels)
                    // IMPORTANT: re-bind slots 4,5,6 so MAT_PASS writes to b_mat_* instead of b_shad!
                    unsafe {
                        (gl.UseProgram)(mp);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_mat_c);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_n);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_m);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 8, b_glass);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
                    }
                    gl.set_i(mp, "uCount", ng as i32);
                    gl.set_i(mp, "uDoFinish", 1);
                    gl.set_i(mp, "uRecordGlass", 0);
                    gl.set_i(mp, "uIndirect", 1);
                    unsafe {
                        (gl.DispatchCompute)(g1d, 1, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }

                    // 6e. Composite interior behind glass into gAccum
                    unsafe {
                        (gl.UseProgram)(sp);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_accum);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_shad);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_c);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_n);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 7, b_mat_m);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                        (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
                    }
                    gl.set_i(sp, "uGlassPass", 1);
                    unsafe {
                        (gl.DispatchCompute)(gx, gy, 1);
                        (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
                    }
                }
            }
        }

        // 7. Resolve accumulated linear HDR -> top-down RGBA8 + hit/bad stats
        gl.write_buffer(b_stats, &[0u32, 0u32]);
        unsafe {
            (gl.UseProgram)(rp);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_accum);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_rgba);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_stats);
        }
        gl.set_2i(rp, "uRes", w as i32, h as i32);
        gl.set_f(rp, "uInvSamples", 1.0 / (samples as f32));
        gl.set_f(rp, "uExposure", v.exposure);
        gl.set_i(rp, "uViewMode", v.mode);
        gl.set_i(rp, "uTonemap", v.tonemap);
        unsafe {
            (gl.DispatchCompute)(gx, gy, 1);
            (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        }

        let mut rgba = vec![0u8; npix * 4];
        let mut stats = [0u32; 2];
        gl.read_buffer(b_rgba, &mut rgba);
        gl.read_buffer(b_stats, &mut stats);

        let bad_frac = if stats[0] > 0 {
            stats[1] as f32 / stats[0] as f32
        } else {
            0.0
        };
        (rgba, bad_frac)
    }

    /// Exact single-ray SDF hit probe (`ro`, `rd` unit vector). Returns `Some((hit_pos, t, normal, part_id))` or `None` on miss.
    pub fn ray_probe(&mut self, model: &LoadedModel, ro: Vec3, rd: Vec3) -> Option<(Vec3, f32, Vec3, i32)> {
        let dir = rd.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let gl = &self.egl.gl;
        let b_hit = self.b_hit.ensure(gl, 64);
        let b_geom = self.b_geom.ensure(gl, 64);
        let b_surf = self.b_surf.ensure(gl, 64);
        let b_mat_c = self.b_mat_c.ensure(gl, 64);
        let b_mat_n = self.b_mat_n.ensure(gl, 64);
        let b_mat_m = self.b_mat_m.ensure(gl, 64);

        let dp = model.dist_prog;
        let mp = model.mat_prog;
        unsafe {
            (gl.UseProgram)(dp);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
            (gl.BindTextureUnit)(7, self.noise_tex);
        }
        gl.set_i(dp, "uZero", 0);
        gl.set_i(dp, "uPass", DPASS_TRACE);
        gl.set_i(dp, "uCount", 1);
        gl.set_i(dp, "uIndirect", 0);
        gl.set_f(dp, "uScale", model.scale);
        gl.set_f(dp, "uRelax", model.relax);
        gl.set_2f(dp, "uRes", 1.0, 1.0);
        gl.set_3f(dp, "uCam", ro.x, ro.y, ro.z);
        gl.set_3f(dp, "uTarget", ro.x + dir.x, ro.y + dir.y, ro.z + dir.z);
        gl.set_f(dp, "uTanHalfFov", 0.0);
        gl.set_2f(dp, "uJitter", 0.0, 0.0);
        gl.set_i(dp, "uViewMode", MODE_NORMALS);
        gl.set_i(dp, "uGround", 0);
        gl.set_f(dp, "uEps", 1e-4 * model.scale);
        gl.set_f(dp, "uCoarseSafe", 0.0);

        unsafe {
            (gl.DispatchCompute)(1, 1, 1);
            (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        let mut hit = [[0.0f32; 4]; 1];
        gl.read_buffer(b_hit, &mut hit);
        if hit[0][3] <= 0.0 {
            return None;
        }
        let pos = Vec3::new(hit[0][0], hit[0][1], hit[0][2]);
        let t = hit[0][3];

        // Normal probe
        gl.set_i(dp, "uPass", DPASS_PROBES);
        unsafe {
            (gl.DispatchCompute)(1, 1, 1);
            (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        let mut geom = [[0.0f32; 4]; 1];
        gl.read_buffer(b_geom, &mut geom);
        let nrm = Vec3::new(geom[0][0], geom[0][1], geom[0][2]);

        let mut part = 0i32;
        if mp != 0 {
            let b_mat_e = self.b_mat_e.ensure(gl, 64);
            let b_mat_emit = self.b_mat_emit.ensure(gl, 64);
            unsafe {
                (gl.UseProgram)(mp);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, b_hit);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 2, b_geom);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 3, b_surf);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 4, b_mat_c);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 5, b_mat_n);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 6, b_mat_m);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 9, b_mat_e);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 12, b_mat_emit);
            }
            gl.set_i(mp, "uZero", 0);
            gl.set_i(mp, "uCount", 1);
            gl.set_f(mp, "uScale", model.scale);
            gl.set_f(mp, "uBumpEps", 1e-4 * model.scale);
            gl.set_i(mp, "uDoFinish", 0);
            gl.set_i(mp, "uRecordGlass", 0);
            gl.set_i(mp, "uIndirect", 0);
            unsafe {
                (gl.DispatchCompute)(1, 1, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }
            let mut mat_m = [[0.0f32; 4]; 1];
            gl.read_buffer(b_mat_m, &mut mat_m);
            part = mat_m[0][3].round() as i32;
        }
        Some((pos, t, nrm, part))
    }
}
