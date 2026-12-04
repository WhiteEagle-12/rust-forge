//! Fast parallel Rust model verification (bounds, cuts, floating components, SDF gradient health).
//! Also uploads the evaluated 3D SDF grid to GPU as a coarse empty-space acceleration texture!

use crate::gpu::{GpuEngine, LoadedModel};
use glam::Vec3;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct GradientStats {
    pub median: f32,
    pub p99: f32,
    pub max: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckReport {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub info: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tight_min: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tight_max: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gradient: Option<GradientStats>,
}

impl CheckReport {
    pub fn print(&self) {
        for msg in &self.errors {
            println!("[ERROR] {msg}");
        }
        for msg in &self.warnings {
            println!("[WARN] {msg}");
        }
        for msg in &self.info {
            println!("[INFO] {msg}");
        }
        if self.errors.is_empty() && self.warnings.is_empty() {
            println!("[OK] No problems found.");
        }
    }
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new() -> Self {
        Self { parent: vec![0] } // 0 = outside/background
    }
    fn make(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        id
    }
    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }
    #[inline]
    fn union(&mut self, a: u32, b: u32) -> u32 {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            ra
        } else if ra < rb {
            self.parent[rb as usize] = ra;
            ra
        } else {
            self.parent[ra as usize] = rb;
            rb
        }
    }
}

pub fn run_check(
    eng: &mut GpuEngine,
    model: &mut LoadedModel,
    res: usize,
    upload_coarse: bool,
) -> (CheckReport, Option<(Vec3, Vec3)>) {
    let mut rep = CheckReport {
        errors: Vec::new(),
        warnings: Vec::new(),
        info: Vec::new(),
        tight_min: None,
        tight_max: None,
        gradient: None,
    };

    let (mut d, dim, cell) = eng.eval_grid(model, model.bmin, model.bmax, res);
    let [nx, ny, nz] = dim;
    let slice_xy = nx * ny;

    // 1. Check NaN/Inf and sanitize
    let bad_nan: usize = d.par_iter().filter(|v| !v.is_finite()).count();
    if bad_nan > 0 {
        rep.errors.push(format!(
            "{bad_nan} grid points are NaN or infinite. Look for division by zero, sqrt or pow of a negative value."
        ));
        d.par_iter_mut().for_each(|v| {
            if v.is_nan() {
                *v = 1.0;
            } else if *v == f32::INFINITY {
                *v = 1e3;
            } else if *v == f32::NEG_INFINITY {
                *v = -1e3;
            }
        });
    }

    // Upload coarse SDF texture for instant raymarch empty-space skipping!
    if upload_coarse {
        eng.upload_coarse_sdf(&d, dim, model.bmin, cell);
    }

    // 2. Tight bounds & 6 boundary face cuts (parallel over Z slices)
    let (xmin, ymin, zmin, xmax, ymax, zmax, any_in, cut_mask) = (0..nz)
        .into_par_iter()
        .map(|z| {
            let mut x0 = nx;
            let mut y0 = ny;
            let mut z0 = nz;
            let mut x1 = 0usize;
            let mut y1 = 0usize;
            let mut z1 = 0usize;
            let mut has = false;
            let mut cm = 0u8;
            let zoff = z * slice_xy;
            for y in 0..ny {
                let yoff = zoff + y * nx;
                for x in 0..nx {
                    if d[yoff + x] < 0.0 {
                        has = true;
                        if x < x0 { x0 = x; }
                        if x > x1 { x1 = x; }
                        if y < y0 { y0 = y; }
                        if y > y1 { y1 = y; }
                        if z < z0 { z0 = z; }
                        if z > z1 { z1 = z; }
                        if x == 0 { cm |= 1; }
                        if x == nx - 1 { cm |= 2; }
                        if y == 0 { cm |= 4; }
                        if y == ny - 1 { cm |= 8; }
                        if z == 0 { cm |= 16; }
                        if z == nz - 1 { cm |= 32; }
                    }
                }
            }
            (x0, y0, z0, x1, y1, z1, has, cm)
        })
        .reduce(
            || (nx, ny, nz, 0, 0, 0, false, 0u8),
            |a, b| {
                (
                    a.0.min(b.0),
                    a.1.min(b.1),
                    a.2.min(b.2),
                    a.3.max(b.3),
                    a.4.max(b.4),
                    a.5.max(b.5),
                    a.6 || b.6,
                    a.7 | b.7,
                )
            },
        );

    if !any_in {
        rep.errors.push("The model is empty inside the bounds: no point has a negative distance.".into());
        return (rep, None);
    }

    let tlo = model.bmin + Vec3::new(xmin as f32, ymin as f32, zmin as f32) * cell - Vec3::splat(cell);
    let thi = model.bmin + Vec3::new(xmax as f32, ymax as f32, zmax as f32) * cell + Vec3::splat(cell);
    let r4 = |v: Vec3| [(v.x * 1e4).round() / 1e4, (v.y * 1e4).round() / 1e4, (v.z * 1e4).round() / 1e4];
    let r3 = |v: Vec3| [(v.x * 1e3).round() / 1e3, (v.y * 1e3).round() / 1e3, (v.z * 1e3).round() / 1e3];
    rep.tight_min = Some(r4(tlo));
    rep.tight_max = Some(r4(thi));
    let size = thi - tlo;
    rep.info.push(format!(
        "Size: {:.3} x {:.3} x {:.3} m (x, y, z). Surface spans {:?} to {:?}.",
        size.x, size.y, size.z, r3(tlo), r3(thi)
    ));

    let face_names = ["-x", "+x", "-y", "+y", "-z", "+z"];
    let cut: Vec<&str> = face_names
        .iter()
        .enumerate()
        .filter(|(i, _)| (cut_mask & (1 << i)) != 0)
        .map(|(_, &s)| s)
        .collect();
    if !cut.is_empty() {
        rep.errors.push(format!(
            "The model is cut off by the bounds on: {}. Make BOUNDS larger on those sides.",
            cut.join(", ")
        ));
    }

    let bspan = model.bmax - model.bmin;
    let vol_b = bspan.x * bspan.y * bspan.z;
    let vol_t = (size.x * size.y * size.z).max(1e-12);
    if vol_b > 6.0 * vol_t {
        let sug_lo = r3(tlo - 0.03 * size);
        let sug_hi = r3(thi + 0.03 * size);
        rep.warnings.push(format!(
            "BOUNDS are {:.0}x larger than the model. Tighten them to about {:?} .. {:?} for sharper previews and meshes.",
            vol_b / vol_t,
            sug_lo,
            sug_hi
        ));
    }

    // 3. Fast 6-connected components via streaming 2-slice Union-Find (zero full 3D label array!)
    let mut uf = UnionFind::new();
    let mut prev_z = vec![0u32; slice_xy];
    let mut curr_z = vec![0u32; slice_xy];
    // Per raw label stats: (count, sum_x, sum_y, sum_z)
    let mut raw_stats: Vec<(u64, f64, f64, f64)> = vec![(0, 0.0, 0.0, 0.0)];

    for z in zmin..=zmax {
        curr_z.fill(0);
        let zoff = z * slice_xy;
        for y in ymin..=ymax {
            let yoff = y * nx;
            let doff = zoff + yoff;
            for x in xmin..=xmax {
                if d[doff + x] >= 0.0 {
                    continue;
                }
                let mut lab = 0u32;
                if x > xmin {
                    let lx = curr_z[yoff + x - 1];
                    if lx != 0 {
                        lab = lx;
                    }
                }
                if y > ymin {
                    let ly = curr_z[yoff - nx + x];
                    if ly != 0 {
                        lab = if lab == 0 { ly } else { uf.union(lab, ly) };
                    }
                }
                if z > zmin {
                    let lz = prev_z[yoff + x];
                    if lz != 0 {
                        lab = if lab == 0 { lz } else { uf.union(lab, lz) };
                    }
                }
                if lab == 0 {
                    lab = uf.make();
                    raw_stats.push((0, 0.0, 0.0, 0.0));
                }
                curr_z[yoff + x] = lab;
                let st = &mut raw_stats[lab as usize];
                st.0 += 1;
                st.1 += x as f64;
                st.2 += y as f64;
                st.3 += z as f64;
            }
        }
        std::mem::swap(&mut prev_z, &mut curr_z);
    }

    // Merge stats by root
    let mut root_map = std::collections::HashMap::<u32, (u64, f64, f64, f64)>::new();
    for id in 1..raw_stats.len() {
        if raw_stats[id].0 == 0 {
            continue;
        }
        let r = uf.find(id as u32);
        let e = root_map.entry(r).or_insert((0, 0.0, 0.0, 0.0));
        e.0 += raw_stats[id].0;
        e.1 += raw_stats[id].1;
        e.2 += raw_stats[id].2;
        e.3 += raw_stats[id].3;
    }
    if root_map.len() > 1 {
        let mut comps: Vec<(u64, f64, f64, f64)> = root_map.into_values().collect();
        comps.sort_by(|a, b| b.0.cmp(&a.0));
        let total: f64 = comps.iter().map(|c| c.0 as f64).sum();
        let items: Vec<String> = comps
            .iter()
            .skip(1)
            .take(8)
            .map(|&(cnt, sx, sy, sz)| {
                let n = cnt as f64;
                let cx = model.bmin.x as f64 + (sx / n) * cell as f64;
                let cy = model.bmin.y as f64 + (sy / n) * cell as f64;
                let cz = model.bmin.z as f64 + (sz / n) * cell as f64;
                format!("({cx:.3}, {cy:.3}, {cz:.3}) {:.2}%", 100.0 * n / total)
            })
            .collect();
        rep.warnings.push(format!(
            "{} separate pieces do not touch each other. Pieces besides the largest, as (centre) share of volume: {}. If a piece should be attached, move it or raise the blend width.",
            comps.len(),
            items.join("; ")
        ));
    }

    // 4. Gradient magnitude near the surface (|d| < 2.5 * cell), computed in parallel!
    let band = 2.5 * cell;
    let inv2c = 0.5 / cell;
    let mut gvals: Vec<f32> = (1..nz.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|z| {
            let mut local = Vec::new();
            let zoff = z * slice_xy;
            for y in 1..ny.saturating_sub(1) {
                let off = zoff + y * nx;
                for x in 1..nx.saturating_sub(1) {
                    let i = off + x;
                    if d[i].abs() < band {
                        let gx = (d[i + 1] - d[i - 1]) * inv2c;
                        let gy = (d[i + nx] - d[i - nx]) * inv2c;
                        let gz = (d[i + slice_xy] - d[i - slice_xy]) * inv2c;
                        local.push((gx * gx + gy * gy + gz * gz).sqrt());
                    }
                }
            }
            local
        })
        .collect();

    if gvals.len() > 100 {
        gvals.par_sort_unstable_by(|a, b| a.total_cmp(b));
        let n = gvals.len();
        let p50 = gvals[n / 2];
        let p99 = gvals[((n as f64) * 0.99) as usize];
        let mx = *gvals.last().unwrap();
        let rd3 = |x: f32| (x * 1000.0).round() / 1000.0;
        rep.gradient = Some(GradientStats {
            median: rd3(p50),
            p99: rd3(p99),
            max: rd3(mx),
        });
        if p99 > 1.2 {
            rep.warnings.push(format!(
                "The distance grows too fast near the surface (gradient p99 = {p99:.2}, max = {mx:.2}). Previews may show holes or noise there. Multiply the distance of the warped or displaced part by {:.2}.",
                1.0 / p99
            ));
            model.relax = model.relax.min((0.9 / p99).max(0.3));
        }
        if p50 < 0.45 {
            rep.warnings.push(format!(
                "The distance is scaled down a lot (median gradient {p50:.2}). It is still correct, but slow. Remove any safety factor you do not need."
            ));
        }
    }

    (rep, Some((tlo, thi)))
}

/// Connected pieces of an extracted mesh, largest first, as (surface area, area-weighted centre).
pub struct MeshPiece {
    pub area: f64,
    pub centre: [f64; 3],
    /// Signed volume. A negative value means the normals point inward: the inner wall of a hollow part.
    pub volume: f64,
    pub tris: usize,
}

/// Connected pieces of a triangle mesh: the piece index of each triangle, and the pieces.
pub fn tri_pieces(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> (Vec<u32>, Vec<MeshPiece>) {
    let mut parent: Vec<u32> = (0..verts.len() as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for t in tris {
        let a = find(&mut parent, t[0]);
        for &v in &t[1..] {
            let b = find(&mut parent, v);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut index = std::collections::HashMap::<u32, u32>::new();
    let mut pieces = Vec::<MeshPiece>::new();
    let mut labels = Vec::with_capacity(tris.len());
    for t in tris {
        let root = find(&mut parent, t[0]);
        let id = *index.entry(root).or_insert_with(|| {
            pieces.push(MeshPiece { area: 0.0, centre: [0.0; 3], volume: 0.0, tris: 0 });
            pieces.len() as u32 - 1
        });
        labels.push(id);
        let [a, b, c] = t.map(|i| Vec3::from(verts[i as usize]));
        let area = 0.5 * (b - a).cross(c - a).length() as f64;
        let ctr = (a + b + c) / 3.0;
        let e = &mut pieces[id as usize];
        e.area += area;
        e.centre[0] += area * ctr.x as f64;
        e.centre[1] += area * ctr.y as f64;
        e.centre[2] += area * ctr.z as f64;
        e.volume += a.dot(b.cross(c)) as f64 / 6.0;
        e.tris += 1;
    }
    for p in &mut pieces {
        if p.area > 0.0 {
            p.centre = p.centre.map(|v| v / p.area);
        }
    }
    (labels, pieces)
}

/// Connected pieces of a mesh, largest surface first.
pub fn mesh_pieces(mesh: &crate::mesh_types::DenseMesh) -> Vec<MeshPiece> {
    let mut out = tri_pieces(&mesh.verts, &mesh.tris).1;
    out.sort_by(|x, y| y.area.total_cmp(&x.area));
    out
}

/// Removes small sealed air pockets: pieces with inward normals, no glass, and under 0.1% of the surface.
/// They form where two shapes almost touch inside a solid. Nobody can see them.
pub fn drop_air_pockets(mesh: &mut crate::mesh_types::DenseMesh) -> usize {
    let (labels, pieces) = tri_pieces(&mesh.verts, &mesh.tris);
    let total: f64 = pieces.iter().map(|p| p.area).sum();
    let mut drop: Vec<bool> = pieces.iter().map(|p| p.volume < 0.0 && p.area < 0.001 * total).collect();
    for (t, &l) in labels.iter().enumerate() {
        if mesh.tri_glass[t] {
            drop[l as usize] = false;
        }
    }
    let dropped = drop.iter().filter(|&&d| d).count();
    if dropped == 0 {
        return 0;
    }
    let mut remap = vec![u32::MAX; mesh.verts.len()];
    let mut verts = Vec::with_capacity(mesh.verts.len());
    let (mut tris, mut parts, mut glass) = (Vec::new(), Vec::new(), Vec::new());
    for (t, &l) in labels.iter().enumerate() {
        if drop[l as usize] {
            continue;
        }
        tris.push(mesh.tris[t].map(|i| {
            if remap[i as usize] == u32::MAX {
                remap[i as usize] = verts.len() as u32;
                verts.push(mesh.verts[i as usize]);
            }
            remap[i as usize]
        }));
        parts.push(mesh.tri_parts[t]);
        glass.push(mesh.tri_glass[t]);
    }
    mesh.verts = verts;
    mesh.tris = tris;
    mesh.tri_parts = parts;
    mesh.tri_glass = glass;
    dropped
}

/// How closely an exported mesh follows the model, measured on the mesh surface.
pub struct Fidelity {
    /// Distance from the mesh to the model surface, in metres: median, 99th percentile and largest (by area).
    pub p50: f64,
    pub p99: f64,
    pub max: f64,
    /// Share of the mesh area whose part is not the model's part at that place.
    pub wrong_part: f64,
    /// Share of the mesh area that faces the other way from the model surface.
    pub flipped: f64,
    /// For each part: part ID, 99th percentile and largest distance in metres.
    pub parts: Vec<(i32, f64, f64)>,
}

pub fn mesh_fidelity(
    eng: &mut GpuEngine,
    model: &LoadedModel,
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    tri_parts: &[i32],
    cell: f32,
) -> Fidelity {
    // Four points inside each triangle, each standing for a quarter of its area.
    const BARY: [[f32; 3]; 4] = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]];
    let mut pts = Vec::with_capacity(tris.len() * 4);
    let mut weight = Vec::with_capacity(tris.len() * 4);
    let mut face_n = Vec::with_capacity(tris.len());
    for t in tris {
        let [a, b, c] = t.map(|i| Vec3::from(verts[i as usize]));
        let w = 0.125 * (b - a).cross(c - a).length() as f64;
        face_n.push((b - a).cross(c - a).normalize_or_zero());
        for k in BARY {
            pts.push((a * k[0] + b * k[1] + c * k[2]).to_array());
            weight.push(w);
        }
    }
    let mut baked = eng.bake_points(model, &pts, 0.25 * cell, 8.0 * cell, true, false);
    // Inside a thin wall, the nearest surface can be the far side. Search again from outside the
    // mesh there, as the bake does, and keep the hit that faces the same way as the mesh.
    let wrong_side: Vec<usize> = (0..pts.len()).filter(|&i| face_n[i / 4].dot(Vec3::from(baked.geom_n[i])) < 0.0).collect();
    if !wrong_side.is_empty() {
        let starts: Vec<[f32; 3]> = wrong_side
            .iter()
            .map(|&i| {
                let p = Vec3::from(pts[i]);
                let moved = (Vec3::from(baked.pos[i]) - p).length();
                (p + face_n[i / 4] * (2.0 * moved + 0.5 * cell)).to_array()
            })
            .collect();
        let again = eng.bake_points(model, &starts, 0.25 * cell, 8.0 * cell, true, false);
        for (j, &i) in wrong_side.iter().enumerate() {
            if face_n[i / 4].dot(Vec3::from(again.geom_n[j])) > 0.0 {
                baked.pos[i] = again.pos[j];
                baked.geom_n[i] = again.geom_n[j];
                baked.part[i] = again.part[j];
            }
        }
    }
    let mut errs: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    let (mut total, mut wrong, mut flipped) = (0.0, 0.0, 0.0);
    for i in 0..pts.len() {
        let d = (Vec3::from(baked.pos[i]) - Vec3::from(pts[i])).length() as f64;
        errs.push((d, weight[i]));
        total += weight[i];
        if baked.part[i] != tri_parts[i / 4] {
            wrong += weight[i];
        }
        if face_n[i / 4].dot(Vec3::from(baked.geom_n[i])) < 0.0 {
            flipped += weight[i];
        }
    }
    let pct = |errs: &[(f64, f64)], q: f64| {
        let total: f64 = errs.iter().map(|e| e.1).sum();
        let mut acc = 0.0;
        for &(d, w) in errs {
            acc += w;
            if acc >= q * total {
                return d;
            }
        }
        errs.last().map_or(0.0, |e| e.0)
    };
    let mut ids: Vec<i32> = tri_parts.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let parts = ids
        .iter()
        .map(|&p| {
            let mut e: Vec<(f64, f64)> = (0..pts.len()).filter(|&i| tri_parts[i / 4] == p).map(|i| errs[i]).collect();
            e.sort_by(|x, y| x.0.total_cmp(&y.0));
            (p, pct(&e, 0.99), e.last().map_or(0.0, |x| x.0))
        })
        .collect();
    errs.sort_by(|x, y| x.0.total_cmp(&y.0));
    Fidelity {
        p50: pct(&errs, 0.5),
        p99: pct(&errs, 0.99),
        max: errs.last().map_or(0.0, |e| e.0),
        wrong_part: wrong / total.max(1e-30),
        flipped: flipped / total.max(1e-30),
        parts,
    }
}

/// Number of open edges (used by one triangle only), after welding equal positions.
pub fn open_edges(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> usize {
    let mut weld = std::collections::HashMap::<[u32; 3], u32>::new();
    let id: Vec<u32> = verts
        .iter()
        .map(|v| {
            let n = weld.len() as u32;
            *weld.entry(v.map(f32::to_bits)).or_insert(n)
        })
        .collect();
    let mut edges = std::collections::HashMap::<(u32, u32), u32>::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (id[t[k] as usize], id[t[(k + 1) % 3] as usize]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    edges.values().filter(|&&c| c == 1).count()
}
