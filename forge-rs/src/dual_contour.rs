//! Sparse Coarse-to-Fine GPU Dual Contouring with sharp-edge QEF Jacobi solver.
//!
//! Instead of evaluating all 768^3 = 453M points densely, we evaluate a coarse grid
//! at 8x8x8 brick corners (~3 ms), find ONLY active bricks near the surface (~3-5% of volume),
//! evaluate fine 9x9x9 bricks on the GPU (~30-60 ms), project crossings onto exact map(p)=0,
//! solve 3x3 QEFs in parallel with Rayon, and tag every triangle with its exact (part, glass).

use crate::gpu::{GpuEngine, LoadedModel};
use crate::mesh_types::DenseMesh;
use anyhow::{bail, Result};
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

const BRICK_CELLS: usize = 8;
const BRICK_PTS: usize = BRICK_CELLS + 1; // 9x9x9 = 729 points per brick
const BRICK_VOL: usize = BRICK_PTS * BRICK_PTS * BRICK_PTS;

#[derive(Clone, Copy)]
struct Crossing {
    pos: [f32; 3],
    axis: u8,
    cx: u32,
    cy: u32,
    cz: u32,
    lower_inside: bool,
}

/// Exact 3x3 symmetric eigensolver (cyclic Jacobi) returning `(eigenvalues_asc, eigenvectors_cols)`.
fn jacobi_eigh_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        // Find largest off-diagonal
        let (mut p, mut q) = (0usize, 1usize);
        let mut mx = a[0][1].abs();
        if a[0][2].abs() > mx {
            mx = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > mx {
            mx = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if mx < 1e-13 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];

        for k in 0..3 {
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    let w = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    if w[order[0]] > w[order[1]] { order.swap(0, 1); }
    if w[order[1]] > w[order[2]] { order.swap(1, 2); }
    if w[order[0]] > w[order[1]] { order.swap(0, 1); }
    let w_sorted = [w[order[0]], w[order[1]], w[order[2]]];
    let mut v_sorted = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            v_sorted[r][c] = v[r][order[c]];
        }
    }
    (w_sorted, v_sorted)
}

/// Extract a sharp-edge Dual Contouring mesh with per-triangle `(part, glass)` tags.
pub fn extract_sparse_dc(eng: &mut GpuEngine, model: &LoadedModel, res: usize) -> Result<DenseMesh> {
    let span = model.bmax - model.bmin;
    let max_span = span.x.max(span.y).max(span.z);
    let cell0 = max_span / (res.saturating_sub(1).max(1) as f32);
    let lo = model.bmin - Vec3::splat(2.0 * cell0);
    let hi = model.bmax + Vec3::splat(2.0 * cell0);
    let fspan = hi - lo;
    let fmax = fspan.x.max(fspan.y).max(fspan.z);
    let cell = fmax / ((res + 3) as f32);

    let nx = ((fspan.x / cell).ceil() as usize + 1).max(4);
    let ny = ((fspan.y / cell).ceil() as usize + 1).max(4);
    let nz = ((fspan.z / cell).ceil() as usize + 1).max(4);

    let bx_cnt = (nx - 1 + BRICK_CELLS - 1) / BRICK_CELLS;
    let by_cnt = (ny - 1 + BRICK_CELLS - 1) / BRICK_CELLS;
    let bz_cnt = (nz - 1 + BRICK_CELLS - 1) / BRICK_CELLS;

    // Stage 1: Coarse grid at brick corners (spacing = BRICK_CELLS * cell)
    let coarse_cell = (BRICK_CELLS as f32) * cell;
    let cnx = bx_cnt + 1;
    let cny = by_cnt + 1;
    let cnz = bz_cnt + 1;
    let c_hi = lo + Vec3::new((cnx - 1) as f32, (cny - 1) as f32, (cnz - 1) as f32) * coarse_cell;
    let c_res = cnx.max(cny).max(cnz);
    let (cdist, cdim, _ccell) = eng.eval_grid(model, lo, c_hi, c_res);
    let [cdx, cdy, cdz] = cdim;

    // Conservative threshold: brick diagonal * 1.45 / min(relax, 1.0) so even slightly non-unit SDFs never miss a brick
    let brick_diag = (3.0f32).sqrt() * coarse_cell;
    let thresh = brick_diag * 1.45 / model.relax.clamp(0.3, 1.0);

    let mut active_bricks: Vec<[i32; 4]> = Vec::new();
    for bz in 0..bz_cnt.min(cdz.saturating_sub(1)) {
        for by in 0..by_cnt.min(cdy.saturating_sub(1)) {
            for bx in 0..bx_cnt.min(cdx.saturating_sub(1)) {
                let mut min_abs = f32::INFINITY;
                let mut any_neg = false;
                let mut any_pos = false;
                for dz in 0..=1 {
                    for dy in 0..=1 {
                        for dx in 0..=1 {
                            let v = cdist[(bz + dz) * cdx * cdy + (by + dy) * cdx + (bx + dx)];
                            let v = if v.is_finite() { v } else { 1.0 };
                            if v < 0.0 { any_neg = true; } else { any_pos = true; }
                            let av = v.abs();
                            if av < min_abs { min_abs = av; }
                        }
                    }
                }
                if (any_neg && any_pos) || min_abs <= thresh {
                    active_bricks.push([
                        (bx * BRICK_CELLS) as i32,
                        (by * BRICK_CELLS) as i32,
                        (bz * BRICK_CELLS) as i32,
                        0,
                    ]);
                }
            }
        }
    }

    if active_bricks.is_empty() {
        bail!("The model has no surface inside the bounds.");
    }

    // Stage 2: Sparse fine GPU SDF evaluation ONLY on active 9x9x9 bricks!
    let brick_d = eng.eval_bricks(model, lo, cell, BRICK_PTS, &active_bricks);

    // Stage 3: Extract all sign-changing edges in parallel across bricks (each edge owned by its start cell)
    let dims = [nx as u32, ny as u32, nz as u32];
    let crossings: Vec<Crossing> = (0..active_bricks.len())
        .into_par_iter()
        .flat_map_iter(|bi| {
            let mut local = Vec::new();
            let bo = active_bricks[bi];
            let ox = bo[0] as u32;
            let oy = bo[1] as u32;
            let oz = bo[2] as u32;
            let base = bi * BRICK_VOL;
            let val = |lx: usize, ly: usize, lz: usize| -> f32 {
                let v = brick_d[base + lz * (BRICK_PTS * BRICK_PTS) + ly * BRICK_PTS + lx];
                if v.is_finite() { v } else { 1.0 }
            };

            let x_end = BRICK_CELLS.min((nx - 1).saturating_sub(ox as usize));
            let y_end = BRICK_CELLS.min((ny - 1).saturating_sub(oy as usize));
            let z_end = BRICK_CELLS.min((nz - 1).saturating_sub(oz as usize));

            for lz in 0..z_end {
                let gz = oz + lz as u32;
                for ly in 0..y_end {
                    let gy = oy + ly as u32;
                    for lx in 0..x_end {
                        let gx = ox + lx as u32;
                        let d0 = val(lx, ly, lz);
                        let s0 = d0 < 0.0;

                        // X edge: needs gy in [1..ny-2], gz in [1..nz-2]
                        if gy >= 1 && gz >= 1 && gy <= dims[1] - 2 && gz <= dims[2] - 2 {
                            let d1 = val(lx + 1, ly, lz);
                            if (d1 < 0.0) != s0 {
                                let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
                                local.push(Crossing {
                                    pos: [
                                        lo.x + (gx as f32 + t) * cell,
                                        lo.y + (gy as f32) * cell,
                                        lo.z + (gz as f32) * cell,
                                    ],
                                    axis: 0,
                                    cx: gx,
                                    cy: gy,
                                    cz: gz,
                                    lower_inside: s0,
                                });
                            }
                        }
                        // Y edge: needs gx in [1..nx-2], gz in [1..nz-2]
                        if gx >= 1 && gz >= 1 && gx <= dims[0] - 2 && gz <= dims[2] - 2 {
                            let d1 = val(lx, ly + 1, lz);
                            if (d1 < 0.0) != s0 {
                                let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
                                local.push(Crossing {
                                    pos: [
                                        lo.x + (gx as f32) * cell,
                                        lo.y + (gy as f32 + t) * cell,
                                        lo.z + (gz as f32) * cell,
                                    ],
                                    axis: 1,
                                    cx: gx,
                                    cy: gy,
                                    cz: gz,
                                    lower_inside: s0,
                                });
                            }
                        }
                        // Z edge: needs gx in [1..nx-2], gy in [1..ny-2]
                        if gx >= 1 && gy >= 1 && gx <= dims[0] - 2 && gy <= dims[1] - 2 {
                            let d1 = val(lx, ly, lz + 1);
                            if (d1 < 0.0) != s0 {
                                let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
                                local.push(Crossing {
                                    pos: [
                                        lo.x + (gx as f32) * cell,
                                        lo.y + (gy as f32) * cell,
                                        lo.z + (gz as f32 + t) * cell,
                                    ],
                                    axis: 2,
                                    cx: gx,
                                    cy: gy,
                                    cz: gz,
                                    lower_inside: s0,
                                });
                            }
                        }
                    }
                }
            }
            local
        })
        .collect();

    if crossings.is_empty() {
        bail!("The model has no surface inside the bounds.");
    }

    // Stage 4: Project all edge crossings onto exact map(p) = 0 and compute analytic geometric normals on GPU
    let raw_pts: Vec<[f32; 3]> = crossings.iter().map(|c| c.pos).collect();
    let (hp, hn) = eng.project_points(model, &raw_pts, 0.05 * cell, 0.6 * cell, true);

    // Stage 5: Map unique active cells and build QEFs + quads
    let cdim_x = (nx - 1) as u64;
    let cdim_y = (ny - 1) as u64;
    let mut cell_to_vid = HashMap::<u64, u32>::with_capacity(crossings.len());
    let mut cell_coords: Vec<[u32; 3]> = Vec::with_capacity(crossings.len());
    let mut cell_edges: Vec<Vec<u32>> = Vec::with_capacity(crossings.len());
    let mut quads: Vec<([u32; 4], bool)> = Vec::with_capacity(crossings.len());

    let get_vid = |x: u32, y: u32, z: u32, ei: u32, map: &mut HashMap<u64, u32>, coords: &mut Vec<[u32; 3]>, edges: &mut Vec<Vec<u32>>| -> u32 {
        let key = (x as u64) + cdim_x * ((y as u64) + cdim_y * (z as u64));
        if let Some(&vid) = map.get(&key) {
            edges[vid as usize].push(ei);
            vid
        } else {
            let vid = coords.len() as u32;
            map.insert(key, vid);
            coords.push([x, y, z]);
            edges.push(vec![ei]);
            vid
        }
    };

    const OFFSETS: [(i32, i32); 4] = [(-1, -1), (0, -1), (0, 0), (-1, 0)];
    for (ei, cr) in crossings.iter().enumerate() {
        let idx = [cr.cx as i32, cr.cy as i32, cr.cz as i32];
        let u = ((cr.axis + 1) % 3) as usize;
        let v = ((cr.axis + 2) % 3) as usize;
        let mut q = [0u32; 4];
        for (k, &(du, dv)) in OFFSETS.iter().enumerate() {
            let mut c = idx;
            c[u] += du;
            c[v] += dv;
            q[k] = get_vid(
                c[0] as u32,
                c[1] as u32,
                c[2] as u32,
                ei as u32,
                &mut cell_to_vid,
                &mut cell_coords,
                &mut cell_edges,
            );
        }
        quads.push((q, !cr.lower_inside));
    }

    // Stage 6: Solve 3x3 QEFs in parallel with Rayon (and keep compact cell QEFs for ridge-aligned quad splitting)!
    #[derive(Clone, Copy)]
    struct CellQef {
        mass: Vec3,
        a: [f32; 6], // a00, a01, a02, a11, a12, a22 (normalized by count)
        b: [f32; 3], // rhs (normalized by count)
        c: f32,      // sum(nr^2) (normalized by count)
    }
    #[inline]
    fn qef_err(q: &CellQef, p: Vec3) -> f32 {
        let d = p - q.mass;
        let (x, y, z) = (d.x, d.y, d.z);
        let quad = q.a[0] * x * x
            + q.a[3] * y * y
            + q.a[5] * z * z
            + 2.0 * (q.a[1] * x * y + q.a[2] * x * z + q.a[4] * y * z);
        let lin = 2.0 * (q.b[0] * x + q.b[1] * y + q.b[2] * z);
        (quad - lin + q.c).max(0.0)
    }

    let lo_d = DVec3::new(lo.x as f64, lo.y as f64, lo.z as f64);
    let cell_d = cell as f64;
    let (verts, cell_qefs): (Vec<[f32; 3]>, Vec<CellQef>) = (0..cell_coords.len())
        .into_par_iter()
        .map(|vid| {
            let es = &cell_edges[vid];
            let cnt = es.len() as f64;
            let mut mass = DVec3::ZERO;
            for &ei in es {
                let p = hp[ei as usize];
                mass += DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            }
            mass /= cnt;

            let mut a = [[0.0f64; 3]; 3];
            let mut rhs = [0.0f64; 3];
            let mut c_sum = 0.0f64;
            for &ei in es {
                let pf = hp[ei as usize];
                let nf = hn[ei as usize];
                let p = DVec3::new(pf[0] as f64, pf[1] as f64, pf[2] as f64);
                let n = DVec3::new(nf[0] as f64, nf[1] as f64, nf[2] as f64);
                let nr = n.dot(p - mass);
                c_sum += nr * nr;
                let nv = [n.x, n.y, n.z];
                for i in 0..3 {
                    rhs[i] += nv[i] * nr;
                    for j in i..3 {
                        a[i][j] += nv[i] * nv[j];
                    }
                }
            }
            a[1][0] = a[0][1];
            a[2][0] = a[0][2];
            a[2][1] = a[1][2];

            let inv_cnt = (1.0 / cnt.max(1.0)) as f32;
            let cq = CellQef {
                mass: Vec3::new(mass.x as f32, mass.y as f32, mass.z as f32),
                a: [
                    a[0][0] as f32 * inv_cnt,
                    a[0][1] as f32 * inv_cnt,
                    a[0][2] as f32 * inv_cnt,
                    a[1][1] as f32 * inv_cnt,
                    a[1][2] as f32 * inv_cnt,
                    a[2][2] as f32 * inv_cnt,
                ],
                b: [
                    rhs[0] as f32 * inv_cnt,
                    rhs[1] as f32 * inv_cnt,
                    rhs[2] as f32 * inv_cnt,
                ],
                c: c_sum as f32 * inv_cnt,
            };

            let (w, eig_v) = jacobi_eigh_3x3(a);
            let wmax = w[2];
            let mut winv = [0.0f64; 3];
            for k in 0..3 {
                // Tighter singular-value threshold preserves shallow chamfers and bevels (~10 deg+).
                if w[k] > 0.015 * wmax && w[k] > 1e-12 {
                    winv[k] = 1.0 / w[k];
                }
            }
            // x = V * diag(winv) * V^T * rhs
            let mut vt_rhs = [0.0f64; 3];
            for k in 0..3 {
                vt_rhs[k] = eig_v[0][k] * rhs[0] + eig_v[1][k] * rhs[1] + eig_v[2][k] * rhs[2];
            }
            let mut x = [0.0f64; 3];
            for i in 0..3 {
                x[i] = eig_v[i][0] * winv[0] * vt_rhs[0]
                    + eig_v[i][1] * winv[1] * vt_rhs[1]
                    + eig_v[i][2] * winv[2] * vt_rhs[2];
            }

            let cc = cell_coords[vid];
            let cmin = lo_d + DVec3::new(cc[0] as f64, cc[1] as f64, cc[2] as f64) * cell_d;
            let lo_c = cmin - DVec3::splat(0.08 * cell_d);
            let hi_c = cmin + DVec3::splat(1.08 * cell_d);
            // Directional ray-clamp preserves true QEF crease direction instead of distorting onto voxel faces.
            let m0 = mass.clamp(lo_c, hi_c);
            let dx = DVec3::new(x[0], x[1], x[2]) + (mass - m0);
            let mut t_max = 1.0f64;
            for axis in 0..3 {
                let d = dx[axis];
                if d > 1e-12 {
                    t_max = t_max.min((hi_c[axis] - m0[axis]) / d);
                } else if d < -1e-12 {
                    t_max = t_max.min((lo_c[axis] - m0[axis]) / d);
                }
            }
            let out = (m0 + dx * t_max.clamp(0.0, 1.0)).clamp(lo_c, hi_c);
            ([out.x as f32, out.y as f32, out.z as f32], cq)
        })
        .unzip();

    // Stage 7: Split each quad along the exact QEF-minimum diagonal (follows oblique sharp ridges & grooves
    // without chopping them into voxel staircases!), breaking planar ties by triangle compactness.
    let tri_comp = |p0: Vec3, p1: Vec3, p2: Vec3| -> f32 {
        let e0 = p1 - p0;
        let e1 = p2 - p0;
        let e2 = p2 - p1;
        let a2 = e0.cross(e1).length();
        let sum_l2 = e0.length_squared() + e1.length_squared() + e2.length_squared();
        if a2 <= 1e-12 || sum_l2 <= 1e-12 {
            return -1.0;
        }
        (1.7320508 * 2.0 * a2 / sum_l2).clamp(0.0, 1.0)
    };
    let qef_tie_eps = (0.015 * cell) * (0.015 * cell);
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(quads.len() * 2);
    for (mut q, flip) in quads {
        if flip {
            q.reverse();
        }
        let v0 = Vec3::from(verts[q[0] as usize]);
        let v1 = Vec3::from(verts[q[1] as usize]);
        let v2 = Vec3::from(verts[q[2] as usize]);
        let v3 = Vec3::from(verts[q[3] as usize]);

        let ca = tri_comp(v0, v1, v2).min(tri_comp(v0, v2, v3));
        let cb = tri_comp(v0, v1, v3).min(tri_comp(v1, v2, v3));

        let use_b = if ca < 0.0 && cb >= 0.0 {
            true
        } else if cb < 0.0 && ca >= 0.0 {
            false
        } else {
            let ma = 0.5 * (v0 + v2);
            let mb = 0.5 * (v1 + v3);
            let ea = qef_err(&cell_qefs[q[0] as usize], ma) + qef_err(&cell_qefs[q[2] as usize], ma);
            let eb = qef_err(&cell_qefs[q[1] as usize], mb) + qef_err(&cell_qefs[q[3] as usize], mb);
            if (ea - eb).abs() > qef_tie_eps {
                eb < ea
            } else {
                cb > ca
            }
        };
        let (t1, t2) = if use_b {
            ([q[0], q[1], q[3]], [q[1], q[2], q[3]])
        } else {
            ([q[0], q[1], q[2]], [q[0], q[2], q[3]])
        };
        if t1[0] != t1[1] && t1[1] != t1[2] && t1[0] != t1[2] {
            tris.push(t1);
        }
        if t2[0] != t2[1] && t2[1] != t2[2] && t2[0] != t2[2] {
            tris.push(t2);
        }
    }

    if tris.is_empty() {
        bail!("Dual contouring produced 0 triangles.");
    }

    // Stage 8: Tag every triangle with its exact (part, is_glass) on GPU (fast base material only, no finish/bump!)
    let centroids: Vec<[f32; 3]> = tris
        .par_iter()
        .map(|t| {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]
        })
        .collect();
    let baked = eng.bake_points(model, &centroids, 0.25 * cell, 0.0, false, false);
    let tri_parts = baked.part;
    let tri_glass: Vec<bool> = baked.trans.into_iter().map(|t| t > 0.5).collect();

    Ok(DenseMesh {
        verts,
        tris,
        tri_parts,
        tri_glass,
        cell,
    })
}
