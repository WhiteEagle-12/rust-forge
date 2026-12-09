//! Lightweight persistent GPU daemon over a Unix domain socket (Linux) or a loopback TCP port (Windows).
//!
//! Keeps the EGL OpenGL 4.6 context, pre-compiled static shaders, 3D noise LUT,
//! and LRU compiled model shader cache warm across CLI invocations (~0.3 ms IPC
//! instead of ~114 ms EGL cold init + 200 ms Python import).

use crate::bake::bake_game_maps;
use crate::check::run_check;
use crate::dual_contour::extract_sparse_dc;
use crate::glb::{write_glb_opts, write_glb_parts, write_quad_obj};
use crate::gpu::GpuEngine;
use crate::preview::{run_preview, run_view, ViewOptions};
use crate::remesh::{build_game_mesh, decimate_to_error, triangles_to_quads};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Request {
    Ping,
    Shutdown,
    Check {
        model: PathBuf,
        lib_dir: PathBuf,
        res: usize,
        mesh_res: usize,
    },
    Preview {
        model: PathBuf,
        lib_dir: PathBuf,
        size: u32,
        samples: u32,
        close: Vec<String>,
    },
    View {
        model: PathBuf,
        lib_dir: PathBuf,
        out: Option<PathBuf>,
        az: f32,
        el: f32,
        at: Option<String>,
        mode: String,
        width: u32,
        height: u32,
        fov: f32,
        lens: Option<f32>,
        margin: f32,
        samples: u32,
        axis: String,
        offset: f32,
        light: String,
        sun: Option<String>,
        ground_color: Option<String>,
        tonemap: Option<String>,
        compare: Option<PathBuf>,
    },
    Game {
        model: PathBuf,
        lib_dir: PathBuf,
        out: Option<PathBuf>,
        tris: Option<usize>,
        quality: Quality,
        tex: u32,
        res: usize,
        maps: bool,
        split_angle: f32,
        lods: Vec<usize>,
        quads: bool,
        decals: Vec<(usize, PathBuf)>,
        max_error: f32,
        atlas: AtlasMode,
        displace: f32,
        bake_ao: f32,
        alpha_glass: bool,
    },
    Handoff {
        model: PathBuf,
        lib_dir: PathBuf,
        out: PathBuf,
        tris: Option<usize>,
        quality: Quality,
        tex: u32,
        res: usize,
        quads: bool,
        quadriflow: usize,
        decals: Vec<(usize, PathBuf)>,
        max_error: f32,
        atlas: AtlasMode,
        displace: f32,
        bake_ao: f32,
        alpha_glass: bool,
    },
    Probe {
        model: PathBuf,
        lib_dir: PathBuf,
        drops: Vec<String>,
        rays: Vec<String>,
        points: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub exit_code: i32,
    pub stdout: String,
}

/// Names the daemon for this GPU choice and this exact binary, so a rebuilt or second
/// install never talks to a daemon started by another binary.
fn daemon_tag(forced_gpu: Option<usize>) -> String {
    let gpu = match forced_gpu {
        Some(i) => format!("gpu{i}"),
        None => "auto".to_string(),
    };
    let mut h: u32 = 0x811c_9dc5;
    if let Ok(exe) = std::env::current_exe().and_then(|e| e.canonicalize()) {
        let stamp = std::fs::metadata(&exe)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        for b in format!("{}|{stamp}", exe.display()).bytes() {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
    }
    format!("{gpu}-{h:08x}")
}

#[cfg(unix)]
mod ipc {
    use std::path::PathBuf;
    pub use std::os::unix::net::{UnixListener as Listener, UnixStream as Stream};

    fn path(tag: &str) -> PathBuf {
        let uid = unsafe { libc::geteuid() };
        PathBuf::from(format!("/tmp/forge-rs-daemon-{uid}-{tag}.sock"))
    }
    pub fn bind(tag: &str) -> std::io::Result<Listener> {
        let p = path(tag);
        let _ = std::fs::remove_file(&p);
        Listener::bind(p)
    }
    pub fn connect(tag: &str) -> std::io::Result<Stream> {
        Stream::connect(path(tag))
    }
    pub fn cleanup(tag: &str) {
        let _ = std::fs::remove_file(path(tag));
    }
    pub fn hide_window(_cmd: &mut std::process::Command) {}
}

#[cfg(windows)]
mod ipc {
    use std::net::{Ipv4Addr, SocketAddr};
    use std::time::Duration;
    pub use std::net::{TcpListener as Listener, TcpStream as Stream};

    fn addr(tag: &str) -> SocketAddr {
        let (gpu, hash) = tag.split_once('-').unwrap_or((tag, "0"));
        let gpu = gpu.strip_prefix("gpu").and_then(|n| n.parse::<u16>().ok()).map_or(0, |n| n + 1) % 8;
        let slot = (u32::from_str_radix(hash, 16).unwrap_or(0) % 1500) as u16;
        SocketAddr::from((Ipv4Addr::LOCALHOST, 47811 + slot * 8 + gpu))
    }
    pub fn bind(tag: &str) -> std::io::Result<Listener> {
        Listener::bind(addr(tag))
    }
    pub fn connect(tag: &str) -> std::io::Result<Stream> {
        Stream::connect_timeout(&addr(tag), Duration::from_millis(200))
    }
    pub fn cleanup(_tag: &str) {}
    pub fn hide_window(cmd: &mut std::process::Command) {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

pub fn execute_request(eng: &mut GpuEngine, req: Request) -> Response {
    match handle_inner(eng, req) {
        Ok((code, text)) => Response {
            exit_code: code,
            stdout: text,
        },
        Err(e) => Response {
            exit_code: 1,
            stdout: format!("[ERROR] {e}\n"),
        },
    }
}

fn handle_inner(eng: &mut GpuEngine, req: Request) -> Result<(i32, String)> {
    match req {
        Request::Ping => Ok((0, format!("ok ({})\n", eng.egl.renderer))),
        Request::Shutdown => Ok((0, "shutting down\n".into())),
        Request::Check { model, lib_dir, res, mesh_res } => {
            let t0 = Instant::now();
            let mut m = eng.load_model(&model, &lib_dir, mesh_res > 0)?;
            let (mut rep, _) = run_check(eng, &mut m, res, false);
            // Count pieces on the mesh the export will build. Grid sampling misses shapes whose
            // distance is wrong between samples, and reports specks the mesh does not have.
            if mesh_res > 0 && rep.errors.is_empty() {
                let mesh = extract_sparse_dc(eng, &m, mesh_res)?;
                if !mesh.verts.is_empty() {
                    let (mut lo, mut hi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
                    for &v in &mesh.verts {
                        lo = lo.min(v.into());
                        hi = hi.max(v.into());
                    }
                    let sz = hi - lo;
                    let r3 = |v: glam::Vec3| [(v.x * 1e3).round() / 1e3, (v.y * 1e3).round() / 1e3, (v.z * 1e3).round() / 1e3];
                    rep.info.retain(|i| !i.starts_with("Size: "));
                    rep.info.insert(
                        0,
                        format!(
                            "Size: {:.3} x {:.3} x {:.3} m (x, y, z). Surface spans {:?} to {:?}.",
                            sz.x, sz.y, sz.z, r3(lo), r3(hi)
                        ),
                    );
                }
                let pieces = crate::check::mesh_pieces(&mesh);
                rep.warnings.retain(|w| !w.contains("separate pieces do not touch"));
                let total: f64 = pieces.iter().map(|p| p.area).sum();
                // A large piece with inward normals is the inner wall of a hollow part, not a loose piece.
                let loose: Vec<_> = pieces
                    .iter()
                    .skip(1)
                    .filter(|p| p.volume > 0.0 || p.area < 0.001 * total)
                    .collect();
                // The export removes a few small sealed air pockets. Many of them mean a torn shape.
                let pockets = loose.iter().filter(|p| p.volume < 0.0).count();
                let loose: Vec<_> = if pockets >= 5 { loose } else { loose.into_iter().filter(|p| p.volume > 0.0).collect() };
                if !loose.is_empty() {
                    let items: Vec<String> = loose
                        .iter()
                        .take(8)
                        .map(|p| format!("({:.3}, {:.3}, {:.3}) {:.2}%, {} triangles", p.centre[0], p.centre[1], p.centre[2], 100.0 * p.area / total, p.tris))
                        .collect();
                    let tiny = loose.iter().filter(|p| p.area < 0.001 * total).count();
                    let mut w = format!(
                        "The exported mesh has {} loose {}. Each is listed as (centre), share of surface, triangles: {}. If a piece should be attached, move it or raise the blend width.",
                        loose.len(),
                        if loose.len() == 1 { "piece" } else { "pieces" },
                        items.join("; ")
                    );
                    if tiny > 0 {
                        w.push_str(&format!(" {tiny} {} under 0.1% of the surface. They usually come from a part thinner than the mesh cells or from a shape whose distance is wrong: test it with `forge probe --point`, or export with a higher --res.", if tiny == 1 { "is" } else { "are" }));
                    }
                    rep.warnings.push(w);
                }
            }
            let mut out = String::new();
            use std::fmt::Write as _;
            for e in &rep.errors { let _ = writeln!(out, "[ERROR] {e}"); }
            for w in &rep.warnings { let _ = writeln!(out, "[WARN] {w}"); }
            for i in &rep.info { let _ = writeln!(out, "[INFO] {i}"); }
            if rep.errors.is_empty() && rep.warnings.is_empty() {
                let _ = writeln!(out, "[OK] No problems found. ({:.2} s)", t0.elapsed().as_secs_f64());
            }
            Ok((if rep.errors.is_empty() { 0 } else { 1 }, out))
        }
        Request::Preview { model, lib_dir, size, samples, close } => {
            run_preview(eng, &model, &lib_dir, size, samples, &close)
        }
        Request::View { model, lib_dir, out, az, el, at, mode, width, height, fov, lens, margin, samples, axis, offset, light, sun, ground_color, tonemap, compare } => {
            run_view(
                eng,
                &model,
                &lib_dir,
                &ViewOptions {
                    out_path: out,
                    az,
                    el,
                    at,
                    mode,
                    width,
                    height,
                    fov_deg: fov,
                    lens_mm: lens,
                    margin,
                    samples,
                    axis,
                    offset,
                    light,
                    sun,
                    ground_color,
                    tonemap,
                    compare,
                },
            )
        }
        Request::Game { model, lib_dir, out, tris, quality, tex, res, maps, split_angle, lods, quads, decals, max_error, atlas, displace, bake_ao, alpha_glass } => {
            for (slot, p) in &decals {
                eng.load_decal_png(*slot, p)?;
            }
            run_game_export(eng, &model, &lib_dir, out.as_deref(), tris, quality, tex, res, maps, split_angle, &lods, quads, max_error, atlas, displace, bake_ao, alpha_glass)
        }
        Request::Handoff { model, lib_dir, out, tris, quality, tex, res, quads, quadriflow, decals, max_error, atlas, displace, bake_ao, alpha_glass } => {
            for (slot, p) in &decals {
                eng.load_decal_png(*slot, p)?;
            }
            run_handoff(eng, &model, &lib_dir, &out, tris, quality, tex, res, quads, quadriflow, max_error, atlas, displace, bake_ao, alpha_glass)
        }
        Request::Probe { model, lib_dir, drops, rays, points } => {
            run_probe(eng, &model, &lib_dir, &drops, &rays, &points)
        }
    }
}

fn run_probe(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    drops: &[String],
    rays: &[String],
    points: &[String],
) -> Result<(i32, String)> {
    let model_abs = crate::canonical(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let model = eng.load_model(&model_abs, lib_dir, true)?;
    let mut out = String::new();
    use std::fmt::Write as _;

    for spec in drops {
        let v: Vec<f32> = spec.split(',').map(|s| s.trim().parse::<f32>()).collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("Invalid --drop `{spec}` (expected X,Z)"))?;
        if v.len() != 2 { anyhow::bail!("--drop `{spec}` needs 2 numbers: X,Z"); }
        let ro = glam::Vec3::new(v[0], model.bmax.y + 0.05 * model.scale, v[1]);
        let rd = glam::Vec3::new(0.0, -1.0, 0.0);
        if let Some((hit, _t, n, pid)) = eng.ray_probe(&model, ro, rd) {
            let pname = model.part_names.get(&pid).map(|s| s.as_str()).unwrap_or("unnamed");
            let _ = writeln!(out, "drop ({:.4}, {:.4}) -> hit ({:.5}, {:.5}, {:.5})  normal ({:.3}, {:.3}, {:.3})  part {}={}",
                v[0], v[1], hit.x, hit.y, hit.z, n.x, n.y, n.z, pid, pname);
        } else {
            let _ = writeln!(out, "drop ({:.4}, {:.4}) -> miss", v[0], v[1]);
        }
    }
    for spec in rays {
        let v: Vec<f32> = spec.split(',').map(|s| s.trim().parse::<f32>()).collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("Invalid --ray `{spec}` (expected X,Y,Z,DX,DY,DZ)"))?;
        if v.len() != 6 { anyhow::bail!("--ray `{spec}` needs 6 numbers: X,Y,Z,DX,DY,DZ"); }
        let ro = glam::Vec3::new(v[0], v[1], v[2]);
        let rd = glam::Vec3::new(v[3], v[4], v[5]);
        if let Some((hit, t, n, pid)) = eng.ray_probe(&model, ro, rd) {
            let pname = model.part_names.get(&pid).map(|s| s.as_str()).unwrap_or("unnamed");
            let _ = writeln!(out, "ray ({:.4},{:.4},{:.4}) -> hit ({:.5}, {:.5}, {:.5})  t={:.5}  normal ({:.3}, {:.3}, {:.3})  part {}={}",
                v[0], v[1], v[2], hit.x, hit.y, hit.z, t, n.x, n.y, n.z, pid, pname);
        } else {
            let _ = writeln!(out, "ray ({:.4},{:.4},{:.4}) -> miss", v[0], v[1], v[2]);
        }
    }
    for spec in points {
        let v: Vec<f32> = spec.split(',').map(|s| s.trim().parse::<f32>()).collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("Invalid --point `{spec}` (expected X,Y,Z)"))?;
        if v.len() != 3 { anyhow::bail!("--point `{spec}` needs 3 numbers: X,Y,Z"); }
        let p = [v[0], v[1], v[2]];
        let baked = eng.bake_points(&model, &[p], 1e-4 * model.scale, 0.25 * model.scale, true, false);
        let sp = glam::Vec3::from(baked.pos[0]);
        let n = glam::Vec3::from(baked.geom_n[0]);
        let signed_d = (glam::Vec3::from(p) - sp).dot(n);
        let pid = baked.part[0];
        let pname = model.part_names.get(&pid).map(|s| s.as_str()).unwrap_or("unnamed");
        let _ = writeln!(out, "point ({:.4}, {:.4}, {:.4}) -> d={:+.5} m  nearest ({:.5}, {:.5}, {:.5})  normal ({:.3}, {:.3}, {:.3})  part {}={}",
            v[0], v[1], v[2], signed_d, sp.x, sp.y, sp.z, n.x, n.y, n.z, pid, pname);
    }
    Ok((0, out))
}

/// UV atlas layout: one shared atlas or one atlas per `@part` (higher texel density on large models).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum AtlasMode {
    /// Use one atlas for small props and per-part atlases when a single atlas would exceed 4 mm/texel.
    Auto,
    /// Pack all parts into a single shared UV atlas and material.
    Single,
    /// Give each `@part` its own UV atlas (sized up to --tex) and its own glTF material.
    Part,
}

/// How closely the game mesh follows the model, for the distance it is seen from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum Quality {
    /// Seen from far away or small on screen.
    Background,
    /// A normal game prop.
    Prop,
    /// Seen up close or large on screen.
    Hero,
}

impl Quality {
    /// 99% shape error as a share of the bounding-box diagonal, and the most triangles allowed.
    fn target(self) -> (f64, usize) {
        match self {
            Quality::Background => (0.0035, 10_000),
            Quality::Prop => (0.0012, 25_000),
            Quality::Hero => (0.00055, 45_000),
        }
    }

    /// Default sparse dual-contouring grid resolution when `--res` is not explicitly set.
    pub fn default_res(self) -> usize {
        match self {
            Quality::Background => 512,
            Quality::Prop => 512,
            Quality::Hero => 640,
        }
    }
}

pub fn run_game_export(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    out_opt: Option<&Path>,
    target_tris: Option<usize>,
    quality: Quality,
    tex_size: u32,
    res: usize,
    save_maps: bool,
    split_angle: f32,
    lods: &[usize],
    quads: bool,
    max_error_mm: f32,
    atlas: AtlasMode,
    displace: f32,
    bake_ao: f32,
    alpha_glass: bool,
) -> Result<(i32, String)> {
    let t0 = Instant::now();
    let model_abs = crate::canonical(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let mut model = eng.load_model(&model_abs, lib_dir, true)?;

    // Quick relax check at 96^3 so sparse DC threshold stays safe on warped fields
    let (rep, tight) = run_check(eng, &mut model, 96, false);
    if tight.is_none() {
        anyhow::bail!("{}", rep.errors.first().cloned().unwrap_or_else(|| "Empty model".into()));
    }

    let prof = std::env::var("FORGE_PROFILE").is_ok();
    // 1. Sparse coarse-to-fine GPU Dual Contouring (done ONCE even for multi-LOD!)
    // Automatically boost resolution on skinny/elongated objects (swords, staffs, tables) whose
    // surface covers very few bricks, while keeping bulky/architectural models at the base resolution.
    let eff_res = {
        let span = model.bmax - model.bmin;
        let max_span = span.x.max(span.y).max(span.z).max(1e-4);
        let surf_est = 2.0 * (span.x * span.y + span.y * span.z + span.z * span.x).max(1e-6);
        let aspect_boost = (2.0 * max_span * max_span / surf_est).sqrt().clamp(1.0, 1.35);
        ((res as f32) * aspect_boost).round().min(896.0) as usize
    };
    let t1 = Instant::now();
    let mut dense = extract_sparse_dc(eng, &model, eff_res)?;
    crate::check::drop_air_pockets(&mut dense);
    let split = crate::remesh::split_nonmanifold(&mut dense);
    let border_moved = crate::remesh::smooth_part_borders(eng, &model, &mut dense);
    if prof {
        eprintln!("[prof] split {split} edges shared by four triangles; faired {border_moved} part-border verts");
    }
    let dense_tris = dense.tris.len();
    let cell = dense.cell;
    // Optional true geometric silhouette displacement from `bump()` before decimation!
    if displace > 0.0 && !dense.verts.is_empty() {
        let td = Instant::now();
        let bp = eng.bake_points(&model, &dense.verts, 0.5 * cell, cell, false, true);
        let max_d = 2.5 * cell;
        for i in 0..dense.verts.len() {
            let h = (bp.bump_h[i] * displace).clamp(-max_d, max_d);
            if h.abs() > 1e-6 {
                let n = bp.geom_n[i];
                dense.verts[i][0] += n[0] * h;
                dense.verts[i][1] += n[1] * h;
                dense.verts[i][2] += n[2] * h;
            }
        }
        if prof {
            eprintln!("[prof] displace={:.3}s (scale={displace})", td.elapsed().as_secs_f64());
        }
    }
    let details = parse_details(&fs::read_to_string(&model_abs).unwrap_or_default())?;
    let detail = vertex_detail(&dense, &details);
    let dense_fid = crate::check::mesh_fidelity(eng, &model, &dense.verts, &dense.tris, &dense.tri_parts, cell);
    if prof {
        eprintln!("[prof] dc={:.3}s ({dense_tris} tris)", t1.elapsed().as_secs_f64());
        eprintln!("[prof] dense open edges {}", crate::check::open_edges(&dense.verts, &dense.tris));
        eprintln!("[prof] dense: median {:.4} mm, p99 {:.4} mm, wrong part {:.3}%, flipped {:.3}%", dense_fid.p50 * 1e3, dense_fid.p99 * 1e3, dense_fid.wrong_part * 100.0, dense_fid.flipped * 100.0);
    }

    let base_out = out_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| model_abs.with_extension("glb"));
    if let Some(parent) = base_out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let diag = {
        let (mut lo, mut hi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
        for &v in &dense.verts {
            lo = lo.min(v.into());
            hi = hi.max(v.into());
        }
        (hi - lo).length() as f64
    };
    let area: f64 = dense
        .tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| glam::Vec3::from(dense.verts[i as usize]));
            0.5 * (b - a).cross(c - a).length() as f64
        })
        .sum();

    let budgets: Vec<(Option<usize>, PathBuf, u32)> = if lods.is_empty() {
        vec![(target_tris, base_out, tex_size)]
    } else {
        let stem = base_out.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        lods.iter()
            .enumerate()
            .map(|(idx, &tr)| {
                let p = base_out.with_file_name(format!("{stem}_lod{idx}.glb"));
                let ts = (tex_size >> idx.min(2)).max(512);
                (Some(tr), p, ts)
            })
            .collect()
    };

    let mut summary = String::new();
    use std::fmt::Write as _;

    for (budget, out_path, ltex) in budgets {
        // The error estimate in the decimator follows the median distance, and the 99th percentile
        // is a few times larger. Start below the target, then measure and adjust.
        // Shape error target in metres and the most triangles allowed (0 = no limit).
        let (target, cap) = match budget {
            _ if max_error_mm > 0.0 => (max_error_mm as f64 * 1e-3, budget.unwrap_or(0)),
            Some(n) => (f64::INFINITY, n),
            None => {
                let (share, n) = quality.target();
                // Never demand lower error than the dense mesh itself can achieve (avoids blowing
                // up to the triangle cap on embossed/bumpy SDFs for zero visual gain).
                ((share * diag).max(1.25 * dense_fid.p99), n)
            }
        };
        // Patches smaller than this join the part around them: capped at 8 cm so small named
        // features (straps, finials, handles) on large models are never erased.
        let island = if target.is_finite() {
            (4.0 * target).min(0.08)
        } else if cap > 0 {
            (4.0 * Quality::Prop.target().0 * diag).min(2.0 * (2.0 * area / cap as f64).sqrt()).min(0.08)
        } else {
            0.0
        };
        let mut limit = if target.is_finite() { target / 2.0 } else { f64::INFINITY };
        let mut attempt = 0;
        let mut limit_note = String::new();
        type Try = (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>, Vec<bool>, crate::check::Fidelity);
        let mut prev: Option<Try> = None;
        let mut best: Option<Try> = None;
        let (mut ok_limit, mut bad_limit) = (0.0f64, None::<f64>);
        let (mut verts, mut tris_v, tri_parts, tri_glass, mut fid) = loop {
            let t2 = Instant::now();
            let (verts, mut tris_v, mut tri_parts, mut tri_glass) = if (cap > 0 && dense_tris > cap) || target.is_finite() {
                // Decimate down to the error limit; the cap applies only if that leaves too many.
                // Past a point, fewer triangles break the shape. The cap stops there too.
                let bound = if target.is_finite() { 2.0 * limit } else { 0.005 * diag };
                let first = if target.is_finite() { decimate_to_error(&dense, 1, limit, &detail, island) } else { decimate_to_error(&dense, cap, bound, &detail, island) };
                if target.is_finite() && cap > 0 && first.1.len() > cap {
                    decimate_to_error(&dense, cap, bound, &detail, island)
                } else {
                    first
                }
            } else {
                (dense.verts.clone(), dense.tris.clone(), dense.tri_parts.clone(), dense.tri_glass.clone())
            };
            if prof {
                eprintln!("[prof] decimate={:.3}s (-> {} tris), open edges {}", t2.elapsed().as_secs_f64(), tris_v.len(), crate::check::open_edges(&verts, &tris_v));
                let f = crate::check::mesh_fidelity(eng, &model, &verts, &tris_v, &tri_parts, cell);
                eprintln!("[prof] decimated: p50 {:.3} p99 {:.3} mm, wrong part {:.2}%, flipped {:.2}%", f.p50 * 1e3, f.p99 * 1e3, f.wrong_part * 100.0, f.flipped * 100.0);
            }

            let t3 = Instant::now();
            // The vertices are not projected onto the model surface: the decimator already places
            // them on it, and projection turned triangles and raised the error.
            // A triangle counts as flat where the UV unwrap would ignore it.
            let flat = 4.0 * crate::remesh::uv_min_area(&verts);
            // Returns > 1 for a triangle that is not flat: area above the unwrap limit, and height
            // above 1e-5 of the longest edge (collinear corners).
            let area2 = |v: &[[f32; 3]], t: [u32; 3]| {
                let [a, b, c] = t.map(|i| glam::Vec3::from(v[i as usize]));
                let a2 = (b - a).cross(c - a).length();
                let l2 = (b - a).length_squared().max((c - b).length_squared()).max((a - c).length_squared());
                (0.5 * a2 / flat).min(a2 / (1e-5 * l2).max(1e-30))
            };

            // Collapse the shortest edge of each flat triangle, so its neighbours close up, then drop
            // the triangles that became flat.
            let mut weld: Vec<u32> = (0..verts.len() as u32).collect();
            fn root(w: &mut [u32], mut i: u32) -> u32 {
                while w[i as usize] != i {
                    w[i as usize] = w[w[i as usize] as usize];
                    i = w[i as usize];
                }
                i
            }
            // A collapse moves a vertex and can flatten a neighbour, so repeat until none is flat.
            for _ in 0..8 {
                let mut changed = false;
                for &t in &tris_v {
                    let t = t.map(|v| root(&mut weld, v));
                    if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] || area2(&verts, t) > 1.0 {
                        continue;
                    }
                    let d = |i: usize, j: usize| (glam::Vec3::from(verts[t[i] as usize]) - glam::Vec3::from(verts[t[j] as usize])).length_squared();
                    let (i, j) = [(0, 1), (1, 2), (2, 0)].into_iter().min_by(|x, y| d(x.0, x.1).total_cmp(&d(y.0, y.1))).unwrap();
                    // A long flat triangle stays: a collapse would move a vertex far, and it has no area to show.
                    if d(i, j) > (0.5 * cell) * (0.5 * cell) {
                        continue;
                    }
                    weld[t[j] as usize] = t[i];
                    changed = true;
                }
                if !changed {
                    break;
                }
            }
            for t in tris_v.iter_mut() {
                *t = t.map(|v| root(&mut weld, v));
            }
            let mut keep_tris = Vec::with_capacity(tris_v.len());
            let mut keep_parts = Vec::with_capacity(tri_parts.len());
            let mut keep_glass = Vec::with_capacity(tri_glass.len());
            for i in 0..tris_v.len() {
                let t = tris_v[i];
                if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                    keep_tris.push(t);
                    keep_parts.push(tri_parts[i]);
                    keep_glass.push(tri_glass[i]);
                }
            }
            tris_v = keep_tris;
            tri_parts = keep_parts;
            tri_glass = keep_glass;
            if prof { eprintln!("[prof] project={:.3}s, open edges {}", t3.elapsed().as_secs_f64(), crate::check::open_edges(&verts, &tris_v)); }

            let fid = crate::check::mesh_fidelity(eng, &model, &verts, &tris_v, &tri_parts, cell);
            attempt += 1;
            if !target.is_finite() {
                if cap > 0 && tris_v.len() * 50 > cap * 51 {
                    limit_note = format!("\n{cap} triangles are too few for this shape. Forge stopped at {} to keep the shape.", tris_v.len());
                }
                break (verts, tris_v, tri_parts, tri_glass, fid);
            }
            let capped = cap > 0 && tris_v.len() * 50 >= cap * 49;
            let cur = (verts, tris_v, tri_parts, tri_glass, fid);
            if cur.4.p99 <= target {
                // Met: keep the smallest mesh that meets the target, and loosen if there is room,
                // without over-crushing already-light meshes into coarse ragged faces.
                let (old_p99, n) = (cur.4.p99, cur.1.len());
                let room = n > 8_000 && old_p99 < 0.75 * target;
                if best.as_ref().is_none_or(|b| n < b.1.len()) {
                    best = Some(cur);
                }
                if !room || attempt >= 4 {
                    break best.take().unwrap();
                }
                if prof { eprintln!("[prof] {n} tris give 99% error {:.3} mm; loosen", old_p99 * 1e3); }
                ok_limit = limit;
                limit = match bad_limit {
                    Some(b) => (limit * b).sqrt(),
                    None => limit * (0.9 * target / old_p99).min(3.0),
                };
                continue;
            }
            if best.is_some() {
                // A looser try missed: try halfway between, then keep the last mesh that met it.
                bad_limit = Some(limit);
                if attempt >= 4 {
                    break best.take().unwrap();
                }
                limit = (ok_limit * limit).sqrt();
                continue;
            }
            // More triangles that do not lower the error much are waste: the rest of the error is
            // in the dense mesh. Keep the smaller mesh.
            if let Some(p) = prev.take() {
                if cur.4.p99 > 0.8 * p.4.p99 {
                    limit_note = format!("\nThe shape error target {:.3} mm is below what --res {res} allows. Export with a higher --res to reach it.", target * 1e3);
                    break p;
                }
            }
            if capped || attempt >= 3 {
                if capped {
                    limit_note = format!("\nThe shape error target {:.3} mm needs more than {cap} triangles. Set a higher --tris to allow more.", target * 1e3);
                }
                break cur;
            }
            if prof { eprintln!("[prof] {} tris give 99% error {:.3} mm; tighten", cur.1.len(), cur.4.p99 * 1e3); }
            limit *= (0.9 * target / cur.4.p99).max(0.25);
            prev = Some(cur);
        };
        let t_pol = Instant::now();
        let max_chord = if target.is_finite() {
            (0.06 * target).min(0.20 * cell as f64)
        } else {
            (0.20 * cell as f64).min(0.0001 * diag)
        };
        let (pol_flips, pol_moved) = crate::remesh::polish_mesh(
            eng,
            &model,
            &mut verts,
            &mut tris_v,
            &tri_parts,
            &tri_glass,
            cell,
            max_chord,
            displace <= 0.0,
        );
        if pol_flips > 0 || pol_moved > 0 {
            fid = crate::check::mesh_fidelity(eng, &model, &verts, &tris_v, &tri_parts, cell);
        }
        if prof {
            eprintln!(
                "[prof] polish={:.3}s (flips={pol_flips}, moved={pol_moved}) -> p50 {:.3} p99 {:.3} mm",
                t_pol.elapsed().as_secs_f64(),
                fid.p50 * 1e3,
                fid.p99 * 1e3
            );
        }
        let tri_area = |v: &[[f32; 3]], t: &[[u32; 3]]| -> f64 {
            t.iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| glam::Vec3::from(v[i as usize]));
                    0.5 * (b - a).cross(c - a).length() as f64
                })
                .sum()
        };
        let before = tri_area(&verts, &tris_v);

        let mut unique_pids: Vec<i32> = tri_parts.clone();
        unique_pids.sort_unstable();
        unique_pids.dedup();
        let est_single_texel = (before / (0.65 * (ltex as f64) * (ltex as f64))).sqrt();
        let use_per_part = match atlas {
            AtlasMode::Single => false,
            AtlasMode::Part => !quads && unique_pids.len() > 1,
            AtlasMode::Auto => !quads && unique_pids.len() > 1 && est_single_texel > 0.004,
        };

        let (total_verts, total_tris, kept_area, bytes, nmaps_desc, texel_m, quad_note, part_counts, bounds_lo, bounds_hi) = if use_per_part {
            // Split mesh by part ID so each part gets its own clean UV atlas & glTF material.
            let mut by_part: std::collections::BTreeMap<i32, Vec<usize>> = std::collections::BTreeMap::new();
            for (ti, &pid) in tri_parts.iter().enumerate() {
                by_part.entry(pid).or_default().push(ti);
            }
            let part_areas: std::collections::BTreeMap<i32, f64> = by_part
                .iter()
                .map(|(&pid, idxs)| {
                    let a: f64 = idxs
                        .iter()
                        .map(|&ti| {
                            let [a, b, c] = tris_v[ti].map(|i| glam::Vec3::from(verts[i as usize]));
                            0.5 * (b - a).cross(c - a).length() as f64
                        })
                        .sum();
                    (pid, a)
                })
                .collect();
            let max_part_area = part_areas.values().copied().fold(1e-12f64, f64::max);

            let t4 = Instant::now();
            let mut part_entries: Vec<(i32, crate::mesh_types::GameMesh, crate::mesh_types::BakedMaps)> = Vec::with_capacity(by_part.len());
            let mut part_counts = std::collections::BTreeMap::<i32, usize>::new();
            let mut area_weighted_texel = 0.0f64;
            let mut total_part_area = 0.0f64;
            let mut total_maps = 0usize;
            let (mut blo, mut bhi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));

            for (pid, idxs) in &by_part {
                let mut remap = vec![u32::MAX; verts.len()];
                let mut pv = Vec::new();
                let mut pt = Vec::with_capacity(idxs.len());
                let mut pp = Vec::with_capacity(idxs.len());
                let mut pg = Vec::with_capacity(idxs.len());
                for &ti in idxs {
                    let t = tris_v[ti];
                    pt.push(t.map(|v| {
                        if remap[v as usize] == u32::MAX {
                            remap[v as usize] = pv.len() as u32;
                            pv.push(verts[v as usize]);
                        }
                        remap[v as usize]
                    }));
                    pp.push(tri_parts[ti]);
                    pg.push(tri_glass[ti]);
                }
                let pa = part_areas[pid];
                let ratio = (pa / max_part_area).sqrt();
                let ptex = ((ltex as f64 * ratio).ceil() as u32).next_power_of_two().clamp(512.min(ltex), ltex);
                let tp0 = Instant::now();
                let pm = build_game_mesh(&pv, &pt, &pp, &pg, split_angle, ptex)?;
                let tu = tp0.elapsed().as_secs_f64();
                let tb0 = Instant::now();
                let (pmaps, ptexel) = bake_game_maps(eng, &model, &pm, ptex, cell, fid.p99 as f32, bake_ao)?;
                if prof {
                    eprintln!("[prof] part {pid} ({} tris, {ptex}px): uv={tu:.2}s bake={:.2}s ({:.1} mm/texel)", pm.tris.len(), tb0.elapsed().as_secs_f64(), ptexel * 1000.0);
                }
                for &v in &pm.pos {
                    blo = blo.min(v.into());
                    bhi = bhi.max(v.into());
                }
                part_counts.insert(*pid, pm.tris.len());
                area_weighted_texel += pa * (ptexel as f64);
                total_part_area += pa;
                total_maps += 3
                    + usize::from(pmaps.transmission.is_some())
                    + usize::from(pmaps.emission.is_some())
                    + usize::from(pmaps.coat_sheen.is_some());
                part_entries.push((*pid, pm, pmaps));
            }
            if prof { eprintln!("[prof] per-part uv+bake={:.3}s ({} parts)", t4.elapsed().as_secs_f64(), part_entries.len()); }

            let t6 = Instant::now();
            let bytes = write_glb_parts(&out_path, &part_entries, &model.part_names, save_maps, alpha_glass)?;
            if prof { eprintln!("[prof] glb={:.3}s", t6.elapsed().as_secs_f64()); }

            let tv: usize = part_entries.iter().map(|(_, m, _)| m.pos.len()).sum();
            let tt: usize = part_entries.iter().map(|(_, m, _)| m.tris.len()).sum();
            let ka: f64 = part_entries.iter().map(|(_, m, _)| tri_area(&m.pos, &m.tris)).sum();
            let avg_texel = (area_weighted_texel / total_part_area.max(1e-12)) as f32;
            let desc = format!("{total_maps} per-part maps (up to {ltex} x {ltex})");
            (tv, tt, ka, bytes, desc, avg_texel, String::new(), part_counts, blo, bhi)
        } else {
            let t4 = Instant::now();
            let game_mesh = build_game_mesh(&verts, &tris_v, &tri_parts, &tri_glass, split_angle, ltex)?;
            if prof { eprintln!("[prof] uv+mikkt={:.3}s ({} verts), open edges {}", t4.elapsed().as_secs_f64(), game_mesh.pos.len(), crate::check::open_edges(&game_mesh.pos, &game_mesh.tris)); }

            let t5 = Instant::now();
            let (baked_maps, texel_m) = bake_game_maps(eng, &model, &game_mesh, ltex, cell, fid.p99 as f32, bake_ao)?;
            if prof { eprintln!("[prof] bake={:.3}s", t5.elapsed().as_secs_f64()); }

            let t6 = Instant::now();
            let bytes = write_glb_opts(&out_path, &game_mesh, &baked_maps, &model.part_names, save_maps, alpha_glass)?;
            let quad_note = if quads {
                let qm = triangles_to_quads(&game_mesh, 35.0);
                let qpath = out_path.with_extension("obj");
                let _ = write_quad_obj(&qpath, &qm, &baked_maps, &model.part_names)?;
                format!(" | Quads: {} quads + {} tris -> {}", qm.quad_count, qm.tri_count, qpath.display())
            } else {
                String::new()
            };
            if prof { eprintln!("[prof] glb={:.3}s", t6.elapsed().as_secs_f64()); }

            let mut part_counts = std::collections::BTreeMap::<i32, usize>::new();
            for &pid in &game_mesh.tri_parts {
                *part_counts.entry(pid).or_insert(0) += 1;
            }
            let (mut blo, mut bhi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
            for &v in &game_mesh.pos {
                blo = blo.min(v.into());
                bhi = bhi.max(v.into());
            }
            let nmaps = 3
                + usize::from(baked_maps.transmission.is_some())
                + usize::from(baked_maps.emission.is_some())
                + usize::from(baked_maps.coat_sheen.is_some());
            let ka = tri_area(&game_mesh.pos, &game_mesh.tris);
            let desc = format!("{nmaps} maps at {ltex} x {ltex}");
            (game_mesh.pos.len(), game_mesh.tris.len(), ka, bytes, desc, texel_m, quad_note, part_counts, blo, bhi)
        };
        let out_abs = crate::canonical(&out_path).unwrap_or(out_path);

        let lost = (before - kept_area) / before.max(1e-30);
        let holes = if lost > 1e-6 {
            format!(
                "\nHoles: {:.4}% of the surface was lost in the UV unwrap ({} triangles). Export with a higher --res, or report this as a bug.",
                lost * 100.0,
                tris_v.len().saturating_sub(total_tris)
            )
        } else {
            String::new()
        };
        let breakdown: Vec<String> = part_counts
            .iter()
            .map(|(pid, cnt)| {
                let nm = model.part_names.get(pid).map(|s| s.as_str()).unwrap_or("part");
                let e = fid.parts.iter().find(|x| x.0 == *pid).map_or(0.0, |x| x.1);
                format!("{pid}={nm}({cnt}, {:.2} mm)", e * 1e3)
            })
            .collect();
        let secs = t0.elapsed().as_secs_f64();
        let r3 = |v: glam::Vec3| [(v.x * 1e3).round() / 1e3, (v.y * 1e3).round() / 1e3, (v.z * 1e3).round() / 1e3];

        let _ = writeln!(
            summary,
            "GLB: {}\n{} vertices, {} triangles (from {}), {} part(s), {}, {:.2} mm/texel, {:.1} MB ({:.2} s){}\nBounds: {:?} .. {:?}\nParts (triangles, 99% shape error): {}\nShape error: median {:.3} mm, 99% under {:.3} mm{}, largest {:.3} mm. Wrong part on {:.2}% of the surface. Facing the wrong way: {:.3}%.{}",
            out_abs.display(),
            total_verts,
            total_tris,
            dense_tris,
            part_counts.len(),
            nmaps_desc,
            texel_m * 1000.0,
            bytes as f64 / 1e6,
            secs,
            quad_note,
            r3(bounds_lo),
            r3(bounds_hi),
            breakdown.join(", "),
            fid.p50 * 1000.0,
            fid.p99 * 1000.0,
            if target.is_finite() { format!(" (target {:.3} mm)", target * 1e3) } else { String::new() },
            fid.max * 1000.0,
            fid.wrong_part * 100.0,
            fid.flipped * 100.0,
            holes + &limit_note
        );
    }
    Ok((0, summary))
}

fn run_handoff(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    out_blend: &Path,
    tris: Option<usize>,
    quality: Quality,
    tex: u32,
    res: usize,
    quads: bool,
    quadriflow: usize,
    max_error: f32,
    atlas: AtlasMode,
    displace: f32,
    bake_ao: f32,
    alpha_glass: bool,
) -> Result<(i32, String)> {
    let glb_tmp = out_blend.with_extension("glb");
    let (_, mut out_text) = run_game_export(
        eng,
        model_path,
        lib_dir,
        Some(&glb_tmp),
        tris,
        quality,
        tex,
        res,
        false,
        40.0,
        &[],
        quads,
        max_error,
        atlas,
        displace,
        bake_ao,
        alpha_glass,
    )?;
    let handoff_script = lib_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("tools")
        .join("forge_handoff.py");
    if !handoff_script.exists() {
        anyhow::bail!("Missing Blender handoff script at {}", handoff_script.display());
    }
    let blender = std::env::var("FORGE_BLENDER").unwrap_or_else(|_| "blender".into());
    let mut cmd = Command::new(blender);
    cmd.args(["--background", "--python"])
        .arg(&handoff_script)
        .arg("--")
        .arg("--in")
        .arg(&glb_tmp)
        .arg("--out")
        .arg(out_blend);
    if quads {
        cmd.arg("--quad-obj").arg(glb_tmp.with_extension("obj"));
    }
    if quadriflow > 0 {
        cmd.arg("--quadriflow-faces").arg(quadriflow.to_string());
    }
    let out = cmd.output().context("Failed to run blender for forge handoff")?;
    if !out.status.success() {
        anyhow::bail!(
            "Blender handoff failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    out_text.push_str(&format!("Blend: {}\n", out_blend.display()));
    Ok((0, out_text))
}

/// Run the persistent GPU daemon loop until idle timeout (30 min) or `Shutdown`.
pub fn serve_daemon(forced_gpu: Option<usize>) -> Result<()> {
    let tag = daemon_tag(forced_gpu);
    let listener = ipc::bind(&tag).with_context(|| format!("Failed to bind daemon socket ({tag})"))?;
    listener.set_nonblocking(true)?;

    let mut eng = GpuEngine::new(forced_gpu)?;
    let idle_limit = Duration::from_secs(30 * 60);
    let mut last_active = Instant::now();

    loop {
        match listener.accept() {
            Ok((mut stream, _)) => {
                last_active = Instant::now();
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

                let mut line = String::new();
                let mut reader = BufReader::new(stream.try_clone()?);
                if reader.read_line(&mut line).is_ok() && !line.trim().is_empty() {
                    let req: Result<Request, _> = serde_json::from_str(&line);
                    let mut prewarm: Option<(PathBuf, PathBuf)> = None;
                    let (resp, should_stop) = match req {
                        Ok(Request::Shutdown) => (
                            Response { exit_code: 0, stdout: "Daemon stopped.\n".into() },
                            true,
                        ),
                        Ok(r) => {
                            if let Request::Check { ref model, ref lib_dir, .. } = r {
                                prewarm = Some((model.clone(), lib_dir.clone()));
                            }
                            (execute_request(&mut eng, r), false)
                        }
                        Err(e) => (
                            Response { exit_code: 1, stdout: format!("[ERROR] Bad IPC request: {e}\n") },
                            false,
                        ),
                    };
                    if let Ok(js) = serde_json::to_string(&resp) {
                        let _ = writeln!(stream, "{js}");
                        let _ = stream.flush();
                    }
                    drop(reader);
                    drop(stream);
                    // Pre-warm mat_prog in the idle gap right after `check` returns to the caller,
                    // so the subsequent `preview` runs in ~0.25s (140x+ faster than Blender)!
                    if let Some((m, l)) = prewarm {
                        if resp.exit_code == 0 {
                            let _ = eng.load_model(&m, &l, true);
                        }
                    }
                    if should_stop {
                        break;
                    }
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if last_active.elapsed() > idle_limit {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => break,
        }
    }
    ipc::cleanup(&tag);
    Ok(())
}

/// Send a request to the warm daemon (auto-spawning it if not running).
pub fn send_to_daemon(forced_gpu: Option<usize>, req: &Request, auto_spawn: bool) -> Result<Response> {
    let tag = daemon_tag(forced_gpu);
    let stream = match ipc::connect(&tag) {
        Ok(s) => s,
        Err(_) if auto_spawn => {
            let exe = std::env::current_exe()?;
            let mut cmd = Command::new(exe);
            cmd.arg("daemon")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            ipc::hide_window(&mut cmd);
            if let Some(g) = forced_gpu {
                cmd.env("FORGE_GPU", g.to_string());
            }
            let _ = cmd.spawn().context("Failed to spawn forge GPU daemon")?;
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Ok(s) = ipc::connect(&tag) {
                    break s;
                }
                if Instant::now() > deadline {
                    return Err(anyhow!("Timed out waiting for forge GPU daemon to start"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        Err(e) => return Err(anyhow!("Daemon not running: {e}")),
    };

    let mut s = stream;
    let js = serde_json::to_string(req)?;
    writeln!(s, "{js}")?;
    s.flush()?;

    let mut reader = BufReader::new(s);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let resp: Response = serde_json::from_str(&line).context("Invalid daemon response")?;
    Ok(resp)
}

/// One `// @detail` line: a part or a sphere that keeps `factor` times tighter in the export.
enum Detail {
    Part(i32, f32),
    Sphere([f32; 3], f32, f32),
}

/// Parses `// @detail part N FACTOR` and `// @detail X,Y,Z,RADIUS FACTOR`.
fn parse_details(src: &str) -> Result<Vec<Detail>> {
    let mut out = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let Some(pos) = line.find("@detail") else { continue };
        let w: Vec<&str> = line[pos + 7..].split_whitespace().collect();
        let bad = || anyhow::anyhow!("Line {}: use `// @detail part N FACTOR` or `// @detail X,Y,Z,RADIUS FACTOR`", i + 1);
        let d = match w.as_slice() {
            ["part", n, f] => Detail::Part(n.parse().map_err(|_| bad())?, f.parse().map_err(|_| bad())?),
            [xyzr, f] => {
                let v: Vec<f32> = xyzr.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().map_err(|_| bad())?;
                if v.len() != 4 {
                    return Err(bad());
                }
                Detail::Sphere([v[0], v[1], v[2]], v[3], f.parse().map_err(|_| bad())?)
            }
            _ => return Err(bad()),
        };
        out.push(d);
    }
    Ok(out)
}

/// Error multiplier for each vertex: the largest factor of any `@detail` that covers it.
fn vertex_detail(mesh: &crate::mesh_types::DenseMesh, details: &[Detail]) -> Vec<f32> {
    let mut f = vec![1.0f32; mesh.verts.len()];
    if details.is_empty() {
        return f;
    }
    for d in details {
        match *d {
            Detail::Part(part, k) => {
                for (t, tri) in mesh.tris.iter().enumerate() {
                    if mesh.tri_parts[t] == part {
                        for &v in tri {
                            f[v as usize] = f[v as usize].max(k);
                        }
                    }
                }
            }
            Detail::Sphere(c, r, k) => {
                for (v, p) in mesh.verts.iter().enumerate() {
                    if (glam::Vec3::from(*p) - glam::Vec3::from(c)).length() <= r {
                        f[v] = f[v].max(k);
                    }
                }
            }
        }
    }
    f
}
