//! Preview sheet composition, single-view rendering, crisp built-in bitmap labels,
//! fast PNG encoding, and round archive logging.

use crate::check::run_check;
use crate::gpu::{
    mode_from_str, GpuEngine, ViewParams, MODE_BEAUTY, MODE_CLAY, MODE_PARTS, MODE_SLICE,
};
use anyhow::{anyhow, Context, Result};
use chrono::Local;
use glam::Vec3;
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn orbit(center: Vec3, radius: f32, az_deg: f32, el_deg: f32, fov_deg: f32, margin: f32) -> Vec3 {
    let dist = radius * margin / (fov_deg.to_radians() * 0.5).sin();
    let a = az_deg.to_radians();
    let e = el_deg.to_radians();
    center + dist * Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
}

/// Fast RGB8 PNG writer (converts RGBA8 -> RGB8 and encodes with Compression::Fast in ~15 ms).
pub fn save_rgba_as_png(path: &Path, rgba: &[u8], width: u32, height: u32) -> Result<()> {
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    save_rgb_as_png(path, &rgb, width, height)
}

pub fn save_rgb_as_png(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    let file = fs::File::create(path).with_context(|| format!("Cannot create {}", path.display()))?;
    let w = BufWriter::new(file);
    let mut enc = png::Encoder::new(w, width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.set_filter(png::FilterType::Sub);
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgb)?;
    Ok(())
}

/// Minimal 5x7 crisp bitmap font (ASCII 32..126), scaled 2x -> 12x14 px per char.
fn glyph_5x7(c: u8) -> [u8; 7] {
    match c {
        b'A' | b'a' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' | b'b' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' | b'c' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' | b'd' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' | b'e' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' | b'f' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' | b'g' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        b'H' | b'h' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' | b'i' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' | b'j' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        b'K' | b'k' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' | b'l' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' | b'm' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' | b'n' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        b'O' | b'o' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' | b'p' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' | b'q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' | b'r' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' | b's' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' | b't' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' | b'u' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' | b'v' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' | b'w' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' | b'x' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' | b'y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' | b'z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        b':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        b'.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100],
        b',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        b'-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        b'=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        _ => [0; 7],
    }
}

/// Stamp a high-contrast black-box white label onto top-left of an RGBA8 image.
pub fn stamp_label(rgba: &mut [u8], w: usize, h: usize, text: &str) {
    let scale = 2usize;
    let cw = 6 * scale;
    let pad_x = 8usize;
    let pad_y = 6usize;
    let box_w = (text.len() * cw + pad_x * 2).min(w);
    let box_h = (7 * scale + pad_y * 2).min(h);
    for y in 0..box_h {
        let row = y * w * 4;
        for x in 0..box_w {
            let i = row + x * 4;
            rgba[i] = 0;
            rgba[i + 1] = 0;
            rgba[i + 2] = 0;
            rgba[i + 3] = 255;
        }
    }
    for (ci, b) in text.bytes().enumerate() {
        let g = glyph_5x7(b);
        let ox = pad_x + ci * cw;
        for gy in 0..7 {
            for gx in 0..5 {
                if (g[gy] & (1 << (4 - gx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = ox + gx * scale + sx;
                            let py = pad_y + gy * scale + sy;
                            if px < w && py < h {
                                let i = (py * w + px) * 4;
                                rgba[i] = 255;
                                rgba[i + 1] = 255;
                                rgba[i + 2] = 255;
                                rgba[i + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn blit_rgba_to_rgb(dst: &mut [u8], dst_w: usize, src: &[u8], src_w: usize, src_h: usize, dx: usize, dy: usize) {
    for y in 0..src_h {
        let drow = ((dy + y) * dst_w + dx) * 3;
        let srow = y * src_w * 4;
        for x in 0..src_w {
            let si = srow + x * 4;
            let di = drow + x * 3;
            dst[di] = src[si];
            dst[di + 1] = src[si + 1];
            dst[di + 2] = src[si + 2];
        }
    }
}

pub fn next_round_dir(model_path: &Path) -> Result<(u32, PathBuf)> {
    let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
    let rdir = parent.join("rounds");
    fs::create_dir_all(&rdir)?;
    let mut max_n = 0u32;
    for entry in fs::read_dir(&rdir)? {
        let e = entry?;
        if e.file_type()?.is_dir() {
            if let Some(name) = e.file_name().to_str() {
                if let Ok(n) = name.parse::<u32>() {
                    if n > max_n {
                        max_n = n;
                    }
                }
            }
        }
    }
    let n = max_n + 1;
    let d = rdir.join(format!("{n:03}"));
    fs::create_dir_all(&d)?;
    Ok((n, d))
}

#[derive(Serialize)]
struct RoundLog {
    round: u32,
    time: String,
    ok: bool,
    seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    errors: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warnings: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    view: Option<bool>,
}

fn append_log(model_path: &Path, entry: &RoundLog) -> Result<()> {
    let log_path = model_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("rounds")
        .join("log.jsonl");
    let mut f = OpenOptions::new().create(true).append(true).open(log_path)?;
    writeln!(f, "{}", serde_json::to_string(entry)?)?;
    Ok(())
}

pub fn parse_close_spec(spec: &str) -> Result<(Vec3, f32, f32, f32)> {
    let vals: Vec<f32> = spec
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| anyhow!("Invalid close-up spec `{spec}`: expected X,Y,Z,RADIUS[,AZ,EL]"))?;
    if vals.len() < 4 {
        anyhow::bail!("Close-up spec `{spec}` needs at least 4 numbers: X,Y,Z,RADIUS[,AZ,EL]");
    }
    let c = Vec3::new(vals[0], vals[1], vals[2]);
    let r = vals[3];
    let az = vals.get(4).copied().unwrap_or(35.0);
    let el = vals.get(5).copied().unwrap_or(18.0);
    Ok((c, r, az, el))
}

pub fn run_preview(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    size: u32,
    samples: u32,
    close_specs: &[String],
) -> Result<(i32, String)> {
    let t0 = Instant::now();
    let model_abs = crate::canonical(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let (round_n, rdir) = next_round_dir(&model_abs)?;
    let model_name = model_abs.file_name().unwrap_or_default();
    fs::copy(&model_abs, rdir.join(model_name))?;

    let mut out_text = String::new();
    let mut outs: Vec<PathBuf> = Vec::new();

    let result: Result<(crate::check::CheckReport, Vec<PathBuf>)> = (|| {
        let mut model = eng.load_model(&model_abs, lib_dir, true)?;
        let (mut rep, tight) = run_check(eng, &mut model, 160, true);
        let (tlo, thi) = match tight {
            Some(t) => t,
            None => anyhow::bail!("{}", rep.errors.first().cloned().unwrap_or_else(|| "Empty model".into())),
        };
        let c = 0.5 * (tlo + thi);
        let r = 0.5 * (thi - tlo).length();

        let s = size as usize;
        let h = s / 2;

        let shot = |eng: &mut GpuEngine, az: f32, el: f32, px: u32, mode: i32, lbl: &str| -> (Vec<u8>, f32) {
            let sm = if mode == MODE_BEAUTY { samples } else { 2.min(samples) };
            let (mut img, bad) = eng.render_view(
                &model,
                &ViewParams {
                    cam: orbit(c, r, az, el, 30.0, 1.12),
                    target: c,
                    width: px,
                    height: px,
                    mode,
                    fov_deg: 30.0,
                    samples: sm,
                    ground: true,
                    exposure: 1.0,
                    slice_n: [0.0, 0.0, 1.0],
                    slice_o: 0.0,
                    light_mode: 0,
                    sun_dir: Vec3::new(0.74, 0.643, 0.198),
                    ground_y: tlo.y,
                    ground_color: [0.07, 0.075, 0.065],
                    tonemap: 0,
                },
            );
            stamp_label(&mut img, px as usize, px as usize, lbl);
            (img, bad)
        };

        let (hero, bad) = shot(eng, 35.0, 18.0, size, MODE_BEAUTY, "front right");
        if bad > 0.01 {
            rep.warnings.push(format!(
                "{:.1}% of the visible pixels did not reach the surface (too many steps). The distance is scaled too low or badly behaved there.",
                100.0 * bad
            ));
        }

        let s_front = shot(eng, 0.0, 5.0, h as u32, MODE_BEAUTY, "front").0;
        let s_right = shot(eng, 90.0, 5.0, h as u32, MODE_BEAUTY, "right side").0;
        let s_back = shot(eng, 215.0, 22.0, h as u32, MODE_BEAUTY, "back left").0;
        let s_top = shot(eng, 0.0, 80.0, h as u32, MODE_BEAUTY, "top").0;

        let c_fr = shot(eng, 35.0, 18.0, h as u32, MODE_CLAY, "clay: front right").0;
        let c_bl = shot(eng, 215.0, 22.0, h as u32, MODE_CLAY, "clay: back left").0;
        let s_left = shot(eng, -55.0, 10.0, h as u32, MODE_BEAUTY, "front left").0;
        let s_parts = shot(eng, 35.0, 18.0, h as u32, MODE_PARTS, "parts").0;

        // Compose 1600x1200 (2S x 1.5S) RGB8 sheet in ~1 ms
        let sw = 2 * s;
        let sh = s + h;
        let mut sheet = vec![0u8; sw * sh * 3];
        blit_rgba_to_rgb(&mut sheet, sw, &hero, s, s, 0, 0);
        blit_rgba_to_rgb(&mut sheet, sw, &s_front, h, h, s, 0);
        blit_rgba_to_rgb(&mut sheet, sw, &s_right, h, h, s + h, 0);
        blit_rgba_to_rgb(&mut sheet, sw, &s_back, h, h, s, h);
        blit_rgba_to_rgb(&mut sheet, sw, &s_top, h, h, s + h, h);

        blit_rgba_to_rgb(&mut sheet, sw, &c_fr, h, h, 0, s);
        blit_rgba_to_rgb(&mut sheet, sw, &c_bl, h, h, h, s);
        blit_rgba_to_rgb(&mut sheet, sw, &s_left, h, h, 2 * h, s);
        blit_rgba_to_rgb(&mut sheet, sw, &s_parts, h, h, 3 * h, s);

        let sheet_path = rdir.join("sheet.png");
        save_rgb_as_png(&sheet_path, &sheet, sw as u32, sh as u32)?;
        let mut local_outs = vec![sheet_path];

        for (i, spec) in close_specs.iter().enumerate() {
            let (cc, rr, az, el) = parse_close_spec(spec)?;
            let (mut img, _) = eng.render_view(
                &model,
                &ViewParams {
                    cam: orbit(cc, rr, az, el, 30.0, 1.12),
                    target: cc,
                    width: size,
                    height: size,
                    mode: MODE_BEAUTY,
                    fov_deg: 30.0,
                    samples,
                    ground: true,
                    exposure: 1.0,
                    slice_n: [0.0, 0.0, 1.0],
                    slice_o: 0.0,
                    light_mode: 0,
                    sun_dir: Vec3::new(0.74, 0.643, 0.198),
                    ground_y: tlo.y,
                    ground_color: [0.07, 0.075, 0.065],
                    tonemap: 0,
                },
            );
            let lbl = format!("close {}: ({}, {}, {}) r={}", i + 1, cc.x, cc.y, cc.z, rr);
            stamp_label(&mut img, s, s, &lbl);
            let p = rdir.join(format!("close_{}.png", i + 1));
            save_rgba_as_png(&p, &img, size, size)?;
            local_outs.push(p);
        }

        Ok((rep, local_outs))
    })();

    let secs = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let (ok, rep) = match result {
        Ok((r, o)) => {
            outs = o;
            (true, r)
        }
        Err(e) => (
            false,
            crate::check::CheckReport {
                errors: vec![e.to_string()],
                warnings: Vec::new(),
                info: Vec::new(),
                tight_min: None,
                tight_max: None,
                gradient: None,
            },
        ),
    };

    fs::write(rdir.join("report.json"), serde_json::to_string_pretty(&rep)?)?;
    append_log(
        &model_abs,
        &RoundLog {
            round: round_n,
            time: Local::now().format("%Y-%m-%dT%H:%M:%S%:z").to_string(),
            ok,
            seconds: secs,
            errors: Some(rep.errors.len()),
            warnings: Some(rep.warnings.len()),
            view: None,
        },
    )?;

    use std::fmt::Write as _;
    let _ = writeln!(out_text, "Round {round_n} ({secs:.2} s)");
    for m in &rep.errors { let _ = writeln!(out_text, "[ERROR] {m}"); }
    for m in &rep.warnings { let _ = writeln!(out_text, "[WARN] {m}"); }
    for m in &rep.info { let _ = writeln!(out_text, "[INFO] {m}"); }
    if rep.errors.is_empty() && rep.warnings.is_empty() {
        let _ = writeln!(out_text, "[OK] No problems found.");
    }
    for p in &outs {
        let _ = writeln!(out_text, "Image: {}", p.display());
    }
    Ok((if ok { 0 } else { 1 }, out_text))
}

pub struct ViewOptions {
    pub out_path: Option<PathBuf>,
    pub az: f32,
    pub el: f32,
    pub at: Option<String>,
    pub mode: String,
    pub width: u32,
    pub height: u32,
    pub fov_deg: f32,
    pub lens_mm: Option<f32>,
    pub margin: f32,
    pub samples: u32,
    pub axis: String,
    pub offset: f32,
    pub light: String,
    pub sun: Option<String>,
    pub ground_color: Option<String>,
    pub tonemap: Option<String>,
    pub compare: Option<PathBuf>,
}

fn load_png_rgb_resized(path: &Path, dst_w: usize, dst_h: usize) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("Cannot open compare image {}", path.display()))?;
    let (sw, sh, src) = if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut dec = jpeg_decoder::Decoder::new(&bytes[..]);
        let raw = dec.decode().with_context(|| format!("Failed to decode JPEG {}", path.display()))?;
        let info = dec.info().ok_or_else(|| anyhow!("Missing JPEG info"))?;
        let (sw, sh) = (info.width as usize, info.height as usize);
        let mut src = vec![0u8; sw * sh * 3];
        match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => src.copy_from_slice(&raw[..sw * sh * 3]),
            jpeg_decoder::PixelFormat::L8 => {
                for i in 0..sw * sh {
                    src[i * 3..i * 3 + 3].fill(raw[i]);
                }
            }
            other => anyhow::bail!("Unsupported compare JPEG format: {other:?}"),
        }
        (sw, sh, src)
    } else {
        let mut dec = png::Decoder::new(std::io::Cursor::new(&bytes));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info()?;
        let mut raw = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut raw)?;
        let (sw, sh) = (info.width as usize, info.height as usize);
        let mut src = vec![0u8; sw * sh * 3];
        match info.color_type {
            png::ColorType::Rgb => src.copy_from_slice(&raw[..sw * sh * 3]),
            png::ColorType::Rgba => {
                for i in 0..sw * sh {
                    src[i * 3] = raw[i * 4];
                    src[i * 3 + 1] = raw[i * 4 + 1];
                    src[i * 3 + 2] = raw[i * 4 + 2];
                }
            }
            png::ColorType::Grayscale => {
                for i in 0..sw * sh {
                    src[i * 3..i * 3 + 3].fill(raw[i]);
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for i in 0..sw * sh {
                    src[i * 3..i * 3 + 3].fill(raw[i * 2]);
                }
            }
            other => anyhow::bail!("Unsupported compare PNG color type: {other:?}"),
        }
        (sw, sh, src)
    };
    if sw == dst_w && sh == dst_h {
        return Ok(src);
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let sy = (y * sh) / dst_h.max(1);
        for x in 0..dst_w {
            let sx = (x * sw) / dst_w.max(1);
            let si = (sy * sw + sx) * 3;
            let di = (y * dst_w + x) * 3;
            out[di..di + 3].copy_from_slice(&src[si..si + 3]);
        }
    }
    Ok(out)
}

pub fn run_view(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    opts: &ViewOptions,
) -> Result<(i32, String)> {
    let t0 = Instant::now();
    let model_abs = crate::canonical(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let mode = mode_from_str(&opts.mode)?;

    let (round_n, out_file) = if let Some(ref explicit) = opts.out_path {
        if let Some(parent) = explicit.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        (0u32, explicit.clone())
    } else {
        let (rn, rdir) = next_round_dir(&model_abs)?;
        let model_name = model_abs.file_name().unwrap_or_default();
        fs::copy(&model_abs, rdir.join(model_name))?;
        (rn, rdir.join("view.png"))
    };

    let mut model = eng.load_model(&model_abs, lib_dir, mode != MODE_SLICE)?;
    let (rep, tight) = run_check(eng, &mut model, 96, true);
    let (tlo, thi) = match tight {
        Some(t) => t,
        None => anyhow::bail!("{}", rep.errors.first().cloned().unwrap_or_else(|| "Empty model".into())),
    };
    let (mut c, mut r) = (0.5 * (tlo + thi), 0.5 * (thi - tlo).length());
    if let Some(ref spec) = opts.at {
        let (cc, rr, _, _) = parse_close_spec(spec)?;
        c = cc;
        r = rr;
    }
    let slice_n = match opts.axis.as_str() {
        "x" => [1.0, 0.0, 0.0],
        "y" => [0.0, 1.0, 0.0],
        _ => [0.0, 0.0, 1.0],
    };

    let w = opts.width.max(16);
    let h = opts.height.max(16);
    let fov_deg = if let Some(lens) = opts.lens_mm {
        let sensor_h = if w >= h { 36.0 * (h as f32 / w as f32) } else { 36.0 };
        2.0 * (0.5 * sensor_h / lens.max(1.0)).atan().to_degrees()
    } else {
        opts.fov_deg
    };
    let light_mode = match opts.light.as_str() {
        "outdoor" | "sun" | "day" => 1,
        "studio" => 0,
        other => anyhow::bail!("Unknown --light `{other}` (expected studio or outdoor)"),
    };
    let sun_dir = if let Some(ref spec) = opts.sun {
        let vals: Vec<f32> = spec
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("Invalid --sun `{spec}` (expected AZ,EL in degrees)"))?;
        if vals.len() != 2 {
            anyhow::bail!("--sun `{spec}` needs 2 numbers: AZ,EL");
        }
        let (a, e) = (vals[0].to_radians(), vals[1].to_radians());
        Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
    } else {
        // Default outdoor sun: azimuth 75 deg, elevation 40 deg (warm sun from front-right-above)
        Vec3::new(0.740, 0.643, 0.198).normalize()
    };
    let ground_color = if let Some(ref spec) = opts.ground_color {
        let vals: Vec<f32> = spec
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("Invalid --ground-color `{spec}` (expected R,G,B in 0..1)"))?;
        if vals.len() != 3 {
            anyhow::bail!("--ground-color `{spec}` needs 3 numbers: R,G,B");
        }
        [vals[0], vals[1], vals[2]]
    } else {
        [0.07, 0.075, 0.065]
    };
    let tonemap = match opts.tonemap.as_deref() {
        Some("standard") => 0,
        Some("filmic") => 1,
        Some("agx") => 2,
        Some(other) => anyhow::bail!("Unknown --tonemap `{other}` (expected standard, filmic, or agx)"),
        None => if light_mode == 1 { 2 } else { 0 },
    };

    let (img, _) = eng.render_view(
        &model,
        &ViewParams {
            cam: orbit(c, r, opts.az, opts.el, fov_deg, opts.margin),
            target: c,
            width: w,
            height: h,
            mode,
            fov_deg,
            samples: opts.samples,
            ground: true,
            exposure: 1.0,
            slice_n,
            slice_o: opts.offset,
            light_mode,
            sun_dir,
            ground_y: tlo.y.max(0.0).min(tlo.y + 0.01),
            ground_color,
            tonemap,
        },
    );
    save_rgba_as_png(&out_file, &img, w, h)?;

    let mut extra_msg = String::new();
    if let Some(ref ref_path) = opts.compare {
        let ref_rgb = load_png_rgb_resized(ref_path, w as usize, h as usize)?;
        let (wu, hu) = (w as usize, h as usize);
        let mut ref_rgba = vec![255u8; wu * hu * 4];
        for i in 0..wu * hu {
            ref_rgba[i * 4] = ref_rgb[i * 3];
            ref_rgba[i * 4 + 1] = ref_rgb[i * 3 + 1];
            ref_rgba[i * 4 + 2] = ref_rgb[i * 3 + 2];
        }
        let mut ren_rgba = img;
        stamp_label(&mut ref_rgba, wu, hu, "target");
        stamp_label(&mut ren_rgba, wu, hu, "forge");
        let mut cmp = vec![0u8; 2 * wu * hu * 3];
        blit_rgba_to_rgb(&mut cmp, 2 * wu, &ref_rgba, wu, hu, 0, 0);
        blit_rgba_to_rgb(&mut cmp, 2 * wu, &ren_rgba, wu, hu, wu, 0);
        let stem = out_file.file_stem().and_then(|s| s.to_str()).unwrap_or("view");
        let cmp_path = out_file.with_file_name(format!("{stem}_cmp.png"));
        save_rgb_as_png(&cmp_path, &cmp, 2 * w, h)?;
        let cmp_abs = crate::canonical(&cmp_path).unwrap_or(cmp_path);
        extra_msg = format!("Compare: {}\n", cmp_abs.display());
    }

    let secs = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    if round_n > 0 {
        append_log(
            &model_abs,
            &RoundLog {
                round: round_n,
                time: Local::now().format("%Y-%m-%dT%H:%M:%S%:z").to_string(),
                ok: true,
                seconds: secs,
                errors: None,
                warnings: None,
                view: Some(true),
            },
        )?;
    }

    let out_abs = crate::canonical(&out_file).unwrap_or(out_file);
    let hdr = if round_n > 0 {
        format!("Round {round_n} (single view, {secs:.2} s)")
    } else {
        format!("View ({w}x{h}, {secs:.2} s)")
    };
    Ok((0, format!("{hdr}\nImage: {}\n{extra_msg}", out_abs.display())))
}
