//! Lightweight persistent GPU daemon over a Unix domain socket (Linux) or a loopback TCP port (Windows).
//!
//! Keeps the EGL OpenGL 4.6 context, pre-compiled static shaders, 3D noise LUT,
//! and LRU compiled model shader cache warm across CLI invocations (~0.3 ms IPC
//! instead of ~114 ms EGL cold init + 200 ms Python import).

use crate::bake::bake_game_maps;
use crate::check::run_check;
use crate::dual_contour::extract_sparse_dc;
use crate::glb::{write_glb, write_quad_obj};
use crate::gpu::GpuEngine;
use crate::preview::{run_preview, run_view};
use crate::remesh::{build_game_mesh, decimate_part_preserving, triangles_to_quads};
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
        out: String,
        az: f32,
        el: f32,
        at: Option<String>,
        mode: String,
        size: u32,
        samples: u32,
        axis: String,
        offset: f32,
    },
    Game {
        model: PathBuf,
        lib_dir: PathBuf,
        out: Option<PathBuf>,
        tris: usize,
        tex: u32,
        res: usize,
        maps: bool,
        split_angle: f32,
        lods: Vec<usize>,
        quads: bool,
        decals: Vec<(usize, PathBuf)>,
    },
    Handoff {
        model: PathBuf,
        lib_dir: PathBuf,
        out: PathBuf,
        tris: usize,
        tex: u32,
        res: usize,
        quads: bool,
        quadriflow: usize,
        decals: Vec<(usize, PathBuf)>,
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
        Request::View { model, lib_dir, out, az, el, at, mode, size, samples, axis, offset } => {
            run_view(eng, &model, &lib_dir, &out, az, el, at.as_deref(), &mode, size, samples, &axis, offset)
        }
        Request::Game { model, lib_dir, out, tris, tex, res, maps, split_angle, lods, quads, decals } => {
            for (slot, p) in &decals {
                eng.load_decal_png(*slot, p)?;
            }
            run_game_export(eng, &model, &lib_dir, out.as_deref(), tris, tex, res, maps, split_angle, &lods, quads)
        }
        Request::Handoff { model, lib_dir, out, tris, tex, res, quads, quadriflow, decals } => {
            for (slot, p) in &decals {
                eng.load_decal_png(*slot, p)?;
            }
            run_handoff(eng, &model, &lib_dir, &out, tris, tex, res, quads, quadriflow)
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

pub fn run_game_export(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    out_opt: Option<&Path>,
    target_tris: usize,
    tex_size: u32,
    res: usize,
    save_maps: bool,
    split_angle: f32,
    lods: &[usize],
    quads: bool,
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
    let t1 = Instant::now();
    let mut dense = extract_sparse_dc(eng, &model, res)?;
    crate::check::drop_air_pockets(&mut dense);
    let dense_tris = dense.tris.len();
    let cell = dense.cell;
    if prof {
        eprintln!("[prof] dc={:.3}s ({dense_tris} tris)", t1.elapsed().as_secs_f64());
        let f = crate::check::mesh_fidelity(eng, &model, &dense.verts, &dense.tris, &dense.tri_parts, cell);
        eprintln!("[prof] dense open edges {}", crate::check::open_edges(&dense.verts, &dense.tris));
        eprintln!("[prof] dense: median {:.4} mm, p99 {:.4} mm, wrong part {:.3}%, flipped {:.3}%", f.p50 * 1e3, f.p99 * 1e3, f.wrong_part * 100.0, f.flipped * 100.0);
    }

    let base_out = out_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| model_abs.with_extension("glb"));
    if let Some(parent) = base_out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let budgets: Vec<(usize, PathBuf, u32)> = if lods.is_empty() {
        vec![(target_tris, base_out, tex_size)]
    } else {
        let stem = base_out.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        lods.iter()
            .enumerate()
            .map(|(idx, &tr)| {
                let p = base_out.with_file_name(format!("{stem}_lod{idx}.glb"));
                let ts = (tex_size >> idx.min(2)).max(512);
                (tr, p, ts)
            })
            .collect()
    };

    let mut summary = String::new();
    use std::fmt::Write as _;

    for (budget, out_path, ltex) in budgets {
        let t2 = Instant::now();
        let (mut verts, mut tris_v, mut tri_parts, mut tri_glass) = if budget > 0 && dense_tris > budget {
            decimate_part_preserving(&dense, budget)
        } else {
            (dense.verts.clone(), dense.tris.clone(), dense.tri_parts.clone(), dense.tri_glass.clone())
        };
        if prof { eprintln!("[prof] decimate={:.3}s (-> {} tris), open edges {}", t2.elapsed().as_secs_f64(), tris_v.len(), crate::check::open_edges(&verts, &tris_v)); }

        let t3 = Instant::now();
        let (mut proj_v, _) = eng.project_points(&model, &verts, 0.25 * cell, 0.45 * cell, true);
        // Where projection collapses a triangle, keep its corners where they were. Dropping the
        // triangle would leave a crack.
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
        for &t in &tris_v {
            if area2(&proj_v, t) <= 1.0 && area2(&verts, t) > 1.0 {
                for i in t {
                    proj_v[i as usize] = verts[i as usize];
                }
            }
        }
        verts = proj_v;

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
        let t4 = Instant::now();
        let game_mesh = build_game_mesh(&verts, &tris_v, &tri_parts, &tri_glass, split_angle, ltex)?;
        if prof { eprintln!("[prof] uv+mikkt={:.3}s ({} verts), open edges {}", t4.elapsed().as_secs_f64(), game_mesh.pos.len(), crate::check::open_edges(&game_mesh.pos, &game_mesh.tris)); }

        let t5 = Instant::now();
        let (baked_maps, texel_m) = bake_game_maps(eng, &model, &game_mesh, ltex, cell)?;
        if prof { eprintln!("[prof] bake={:.3}s", t5.elapsed().as_secs_f64()); }

        let t6 = Instant::now();
        let bytes = write_glb(&out_path, &game_mesh, &baked_maps, &model.part_names, save_maps)?;
        let quad_note = if quads {
            let qm = triangles_to_quads(&game_mesh, 35.0);
            let qpath = out_path.with_extension("obj");
            let _ = write_quad_obj(&qpath, &qm, &baked_maps, &model.part_names)?;
            format!(" | Quads: {} quads + {} tris -> {}", qm.quad_count, qm.tri_count, qpath.display())
        } else {
            String::new()
        };
        if prof { eprintln!("[prof] glb={:.3}s", t6.elapsed().as_secs_f64()); }
        let out_abs = crate::canonical(&out_path).unwrap_or(out_path);

        // Flat triangles have no area, so losing them in the unwrap leaves no visible hole.
        let area = |v: &[[f32; 3]], t: &[[u32; 3]]| -> f64 {
            t.iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| glam::Vec3::from(v[i as usize]));
                    0.5 * (b - a).cross(c - a).length() as f64
                })
                .sum()
        };
        let before = area(&verts, &tris_v);
        let lost = (before - area(&game_mesh.pos, &game_mesh.tris)) / before.max(1e-30);
        let holes = if lost > 1e-6 {
            format!(
                "\nHoles: {:.4}% of the surface was lost in the UV unwrap ({} triangles). Export with a higher --res, or report this as a bug.",
                lost * 100.0,
                tris_v.len().saturating_sub(game_mesh.tris.len())
            )
        } else {
            String::new()
        };
        let mut part_counts = std::collections::BTreeMap::<i32, usize>::new();
        for &pid in &game_mesh.tri_parts {
            *part_counts.entry(pid).or_insert(0) += 1;
        }
        let breakdown: Vec<String> = part_counts
            .iter()
            .map(|(pid, cnt)| {
                let nm = model.part_names.get(pid).map(|s| s.as_str()).unwrap_or("part");
                format!("{pid}={nm}({cnt})")
            })
            .collect();
        let nmaps = 3
            + usize::from(baked_maps.transmission.is_some())
            + usize::from(baked_maps.emission.is_some())
            + usize::from(baked_maps.coat_sheen.is_some());
        let secs = t0.elapsed().as_secs_f64();

        let _ = writeln!(
            summary,
            "GLB: {}\n{} vertices, {} triangles (from {}), {} part(s), {} maps at {} x {}, {:.2} mm/texel, {:.1} MB ({:.2} s){}\nParts: {}\nShape error: median {:.3} mm, 99% under {:.3} mm, largest {:.3} mm. Wrong part on {:.2}% of the surface. Facing the wrong way: {:.3}%.{}",
            out_abs.display(),
            game_mesh.pos.len(),
            game_mesh.tris.len(),
            dense_tris,
            part_counts.len(),
            nmaps,
            ltex,
            ltex,
            texel_m * 1000.0,
            bytes as f64 / 1e6,
            secs,
            quad_note,
            breakdown.join(", "),
            fid.p50 * 1000.0,
            fid.p99 * 1000.0,
            fid.max * 1000.0,
            fid.wrong_part * 100.0,
            fid.flipped * 100.0,
            holes
        );
    }
    Ok((0, summary))
}

fn run_handoff(
    eng: &mut GpuEngine,
    model_path: &Path,
    lib_dir: &Path,
    out_blend: &Path,
    tris: usize,
    tex: u32,
    res: usize,
    quads: bool,
    quadriflow: usize,
) -> Result<(i32, String)> {
    let glb_tmp = out_blend.with_extension("glb");
    let (_, mut out_text) = run_game_export(
        eng,
        model_path,
        lib_dir,
        Some(&glb_tmp),
        tris,
        tex,
        res,
        false,
        40.0,
        &[],
        quads,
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
