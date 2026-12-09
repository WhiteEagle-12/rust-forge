//! Curvature- and part-preserving QEM decimation, exact hard-edge normal splitting,
//! xatlas UV unwrapping and MikkTSpace tangents.
//!
//! # UV and tangent convention (shared with `bake.rs` and `glb.rs`)
//!
//! * `GameMesh::uv` is OpenGL style: `u` grows to the right of the image and `v` grows
//!   toward the **top** of the image (`v = 0` is the bottom row). `BakedMaps` stores row 0
//!   as the top of the image, so texel row `y` holds `v = 1 - (y + 0.5) / size`.
//! * `glb.rs` writes `TEXCOORD_0 = (u, 1 - v)`, which is the glTF convention
//!   (`v_gltf = 0` is the top row). Both describe the same texel for every vertex.
//! * MikkTSpace runs on the OpenGL UVs `(u, v)`. So, per vertex:
//!   `T = tan.xyz` points along `+u` (image right), and
//!   `B = cross(N, T) * tan.w` points along `+v` (image **up**).
//!   This is the glTF 2.0 tangent basis: glTF normal maps are "+X right, +Y up" in the
//!   image, and its spec defines `bitangent = cross(normal, tangent.xyz) * tangent.w`.
//!   It is also Blender Cycles' basis (Blender UVs are OpenGL style).
//!   Feeding MikkTSpace the flipped `(u, 1 - v)` would negate `w` and invert the green channel.
//! * The baker must encode a world-space normal `n` as
//!   `ts = (dot(n, T), dot(n, B), dot(n, N))`, with `N` and `T` interpolated across the
//!   triangle, then re-normalized, `T` re-orthogonalized against `N`
//!   (`T = normalize(T - N * dot(N, T))`), and `B = cross(N, T) * sign(tan.w)`.
//!   This is the "per-pixel" MikkTSpace variant that Blender and glTF viewers decode.

use crate::mesh_types::{DenseMesh, GameMesh, PolyFace, QuadMesh};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;

// ---------------------------------------------------------------------------------------------
// Small f64 vector helpers
// ---------------------------------------------------------------------------------------------

type V3 = [f64; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 { scale(a, 1.0 / l) } else { [0.0; 3] }
}
#[inline]
fn to64(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

// ---------------------------------------------------------------------------------------------
// Quadrics
// ---------------------------------------------------------------------------------------------

/// Symmetric 4x4 quadric, upper triangle: a2 ab ac ad b2 bc bd c2 cd d2.
type Quadric = [f64; 10];

#[inline]
fn plane_quadric(n: V3, d: f64, w: f64) -> Quadric {
    let [a, b, c] = n;
    [
        w * a * a,
        w * a * b,
        w * a * c,
        w * a * d,
        w * b * b,
        w * b * c,
        w * b * d,
        w * c * c,
        w * c * d,
        w * d * d,
    ]
}

#[inline]
fn q_add(a: &mut Quadric, b: &Quadric) {
    for i in 0..10 {
        a[i] += b[i];
    }
}

#[inline]
fn q_sum(a: &Quadric, b: &Quadric) -> Quadric {
    let mut r = *a;
    q_add(&mut r, b);
    r
}

#[inline]
fn q_eval(q: &Quadric, p: V3) -> f64 {
    let [x, y, z] = p;
    q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
}

/// Triangle compactness in `[0, 1]` (1 = equilateral, 0 = degenerate sliver).
#[inline]
fn tri_compactness(a: V3, b: V3, c: V3) -> f64 {
    let e0 = sub(b, a);
    let e1 = sub(c, a);
    let e2 = sub(c, b);
    let sum_l2 = dot(e0, e0) + dot(e1, e1) + dot(e2, e2);
    if sum_l2 <= 1e-30 {
        return 0.0;
    }
    let a2 = len(cross(e0, e1));
    // 4 * sqrt(3) * area / sum(l^2) = 2 * sqrt(3) * (2 * area) / sum(l^2)
    (3.464_101_615_137_754_4 * a2 / sum_l2).clamp(0.0, 1.0)
}

/// Exact 3x3 symmetric eigensolver (cyclic Jacobi) returning `(eigenvalues_asc, eigenvectors_cols)`.
fn jacobi_eigh_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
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

/// Rank-revealing QEF minimiser anchored at `anchor` (handles rank-3 corners, rank-2 straight
/// crease intersection lines, and rank-1 flat planes cleanly).
fn q_optimal_anchored(q: &Quadric, anchor: V3) -> Option<V3> {
    let a = [
        [q[0], q[1], q[2]],
        [q[1], q[4], q[5]],
        [q[2], q[5], q[7]],
    ];
    let (w, eig_v) = jacobi_eigh_3x3(a);
    let wmax = w[2];
    if !(wmax > 1e-14 && wmax.is_finite()) {
        return None;
    }
    // Gradient at anchor: g = A * anchor + [q3, q6, q8]
    let g = [
        a[0][0] * anchor[0] + a[0][1] * anchor[1] + a[0][2] * anchor[2] + q[3],
        a[1][0] * anchor[0] + a[1][1] * anchor[1] + a[1][2] * anchor[2] + q[6],
        a[2][0] * anchor[0] + a[2][1] * anchor[1] + a[2][2] * anchor[2] + q[8],
    ];
    let mut winv = [0.0f64; 3];
    for k in 0..3 {
        if w[k] > 1e-4 * wmax && w[k] > 1e-14 {
            winv[k] = 1.0 / w[k];
        }
    }
    let mut vt_g = [0.0f64; 3];
    for k in 0..3 {
        vt_g[k] = eig_v[0][k] * g[0] + eig_v[1][k] * g[1] + eig_v[2][k] * g[2];
    }
    let mut p = anchor;
    for i in 0..3 {
        let dx = -(eig_v[i][0] * winv[0] * vt_g[0]
            + eig_v[i][1] * winv[1] * vt_g[1]
            + eig_v[i][2] * winv[2] * vt_g[2]);
        p[i] += dx;
    }
    p.iter().all(|v| v.is_finite()).then_some(p)
}

// ---------------------------------------------------------------------------------------------
// Decimation
// ---------------------------------------------------------------------------------------------

/// Weight of the planes that hold glass and open borders in place.
const BOUNDARY_WEIGHT: f64 = 120.0;
/// Weight of the planes along part borders so material seams stay straight and smooth.
const PART_BORDER_WEIGHT: f64 = 16.0;
/// Gentle crease reinforcement: rank-revealing `q_optimal_anchored` already solves sharp plane
/// intersection lines cleanly, while a light weight prevents bevel erosion without freezing voxel staircases.
const CREASE_WEIGHT: f64 = 4.0;
/// Dihedral angle above which an edge receives crease reinforcement.
const CREASE_ANGLE_DEG: f64 = 35.0;
/// A collapse is rejected when a triangle normal turns further than this (cosine).
const MIN_NORMAL_DOT: f64 = 0.30;
/// A collapse is rejected when a triangle turns further than this from its first normal (cosine).
const MIN_ORIG_DOT: f64 = 0.65;

/// Vertex flags.
const F_BOUNDARY: u8 = 1;
const F_PINNED: u8 = 2;

/// Planned collapse: `rem` merges into `keep`, and `keep` moves to `p`.
struct Plan {
    cost: f64,
    keep: u32,
    rem: u32,
    p: V3,
}

struct Decimator {
    pos: Vec<V3>,
    q: Vec<Quadric>,
    /// Surface planes only (no border or crease planes) and the sum of their weights, so
    /// `sqrt(qf(p) / wsum)` is the distance in metres from the original surface.
    qf: Vec<Quadric>,
    wsum: Vec<f64>,
    /// Error multiplier for each vertex from `@detail` (1 = normal).
    detail: Vec<f32>,
    /// Unit normal of each triangle in the input mesh.
    n_orig: Vec<V3>,
    flags: Vec<u8>,
    v_alive: Vec<bool>,
    tris: Vec<[u32; 3]>,
    t_alive: Vec<bool>,
    label: Vec<u32>,
    // Vertex -> triangle adjacency stored in one pool. Lists may hold dead triangles.
    adj_start: Vec<u32>,
    adj_len: Vec<u32>,
    adj_cap: Vec<u32>,
    pool: Vec<u32>,
    live_tris: usize,
    // Scratch buffers reused for every collapse.
    s_tris: Vec<u32>,
    s_na: Vec<u32>,
    s_nb: Vec<u32>,
}

impl Decimator {
    /// Estimated surface error in metres of moving a-b to `p`, scaled by `@detail`.
    fn error(&self, a: u32, b: u32, p: V3) -> f64 {
        let (a, b) = (a as usize, b as usize);
        let e = q_eval(&q_sum(&self.qf[a], &self.qf[b]), p).max(0.0);
        (e / (self.wsum[a] + self.wsum[b]).max(1e-30)).sqrt() * self.detail[a].max(self.detail[b]) as f64
    }

    /// Sort key: the full cost (with border and crease planes) as a distance in metres, raised
    /// by `@detail`, with a Lindstrom-Turk/CGAL short-edge tie-breaker so flat regions collapse
    /// short edges first into regular, balanced triangles instead of chaotic spiderweb fans.
    fn order(&self, a: u32, b: u32, cost: f64) -> f64 {
        let (ai, bi) = (a as usize, b as usize);
        let geom = (cost / (self.wsum[ai] + self.wsum[bi]).max(1e-30)).sqrt();
        let edge_len = len(sub(self.pos[ai], self.pos[bi]));
        (geom + 1e-6 * edge_len) * self.detail[ai].max(self.detail[bi]) as f64
    }

    fn adj(&self, v: u32) -> &[u32] {
        let s = self.adj_start[v as usize] as usize;
        &self.pool[s..s + self.adj_len[v as usize] as usize]
    }

    /// Chooses which vertex survives and where it goes. Pure: reads only flags and quadrics.
    fn plan(&self, a: u32, b: u32) -> Option<Plan> {
        let (fa, fb) = (self.flags[a as usize], self.flags[b as usize]);
        let (pa, pb) = (self.pos[a as usize], self.pos[b as usize]);
        let q = q_sum(&self.q[a as usize], &self.q[b as usize]);
        let fixed = |keep: u32, rem: u32, p: V3| Some(Plan { cost: q_eval(&q, p).max(0.0), keep, rem, p });
        if fa & F_PINNED != 0 && fb & F_PINNED != 0 {
            return None;
        }
        if fa & F_PINNED != 0 || (fa & F_BOUNDARY != 0 && fb & F_BOUNDARY == 0) {
            return fixed(a, b, pa);
        }
        if fb & F_PINNED != 0 || (fb & F_BOUNDARY != 0 && fa & F_BOUNDARY == 0) {
            return fixed(b, a, pb);
        }
        // Free placement: rank-revealing QEF optimum anchored at midpoint solves corners, straight creases,
        // and flat planes cleanly; fall back to best of a, b, midpoint if outside edge pad.
        let mid = scale(add(pa, pb), 0.5);
        let mut best = (q_eval(&q, pa), pa);
        for p in [pb, mid] {
            let c = q_eval(&q, p);
            if c < best.0 {
                best = (c, p);
            }
        }
        if let Some(p) = q_optimal_anchored(&q, mid) {
            let pad = 0.35 * len(sub(pa, pb)) + 1e-12;
            let inside = (0..3).all(|k| p[k] >= pa[k].min(pb[k]) - pad && p[k] <= pa[k].max(pb[k]) + pad);
            let c = q_eval(&q, p);
            if inside && c <= best.0 + 1e-15 {
                best = (c, p);
            }
        }
        Some(Plan { cost: best.0.max(0.0), keep: a, rem: b, p: best.1 })
    }

    /// Writes the list `items` as the adjacency of `v`, reusing `v`'s or `spare`'s slot when it fits.
    fn set_adj(&mut self, v: u32, spare: u32, items: &[u32]) {
        let n = items.len() as u32;
        let (vi, si) = (v as usize, spare as usize);
        if n <= self.adj_cap[vi] {
        } else if n <= self.adj_cap[si] {
            self.adj_start[vi] = self.adj_start[si];
            self.adj_cap[vi] = self.adj_cap[si];
            self.adj_cap[si] = 0;
            self.adj_len[si] = 0;
        } else {
            let cap = n + n / 2 + 2;
            self.adj_start[vi] = self.pool.len() as u32;
            self.adj_cap[vi] = cap;
            self.pool.resize(self.pool.len() + cap as usize, 0);
        }
        let s = self.adj_start[vi] as usize;
        self.pool[s..s + n as usize].copy_from_slice(items);
        self.adj_len[vi] = n;
    }

    /// Tries the collapse of edge (a, b). If it was applied, returns the surviving vertex.
    fn collapse(&mut self, a: u32, b: u32) -> Option<u32> {
        let Plan { keep, rem, p, .. } = self.plan(a, b)?;

        // Live triangles around the edge; shared ones contain both a and b.
        let mut tris = std::mem::take(&mut self.s_tris);
        tris.clear();
        let mut shared = [u32::MAX; 2];
        let mut n_shared = 0usize;
        let mut shared_labels_differ = false;
        for &v in &[keep, rem] {
            for &t in self.adj(v) {
                if !self.t_alive[t as usize] {
                    continue;
                }
                let tri = self.tris[t as usize];
                let has_keep = tri.contains(&keep);
                let has_rem = tri.contains(&rem);
                if has_keep && has_rem {
                    if v == keep {
                        if n_shared < 2 {
                            shared[n_shared] = t;
                        }
                        n_shared += 1;
                    }
                } else {
                    tris.push(t);
                }
            }
        }
        let fail = |s: &mut Self, tris: Vec<u32>| {
            s.s_tris = tris;
            None
        };
        if n_shared == 0 || n_shared > 2 {
            return fail(self, tris);
        }
        if n_shared == 2 {
            shared_labels_differ = self.label[shared[0] as usize] != self.label[shared[1] as usize];
        }
        let edge_is_boundary = n_shared == 1 || shared_labels_differ;
        let both_boundary =
            self.flags[keep as usize] & F_BOUNDARY != 0 && self.flags[rem as usize] & F_BOUNDARY != 0;
        if both_boundary && !edge_is_boundary {
            return fail(self, tris);
        }

        // Link condition: the only common neighbours are the apexes of the shared triangles.
        let mut na = std::mem::take(&mut self.s_na);
        let mut nb = std::mem::take(&mut self.s_nb);
        for (v, out) in [(keep, &mut na), (rem, &mut nb)] {
            out.clear();
            for &t in self.adj(v) {
                if self.t_alive[t as usize] {
                    out.extend(self.tris[t as usize].iter().copied().filter(|&x| x != keep && x != rem));
                }
            }
            out.sort_unstable();
            out.dedup();
        }
        let common = {
            let (mut i, mut j, mut c) = (0, 0, 0);
            while i < na.len() && j < nb.len() {
                match na[i].cmp(&nb[j]) {
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
                        c += 1;
                        i += 1;
                        j += 1;
                    }
                }
            }
            c
        };
        self.s_na = na;
        self.s_nb = nb;
        if common != n_shared {
            return fail(self, tris);
        }
        // An apex with three triangles or fewer would fold into a doubled triangle.
        for &t in &shared[..n_shared] {
            let apex = self.tris[t as usize].iter().copied().find(|&x| x != keep && x != rem).unwrap();
            let live = self.adj(apex).iter().filter(|&&f| self.t_alive[f as usize]).count();
            if live <= 3 {
                return fail(self, tris);
            }
        }

        // Geometry: no flipped, collapsed, or needle-sliver triangles.
        let mut old_min_c = 1.0f64;
        let mut new_min_c = 1.0f64;
        for &t in &tris {
            let tri = self.tris[t as usize];
            let old = [self.pos[tri[0] as usize], self.pos[tri[1] as usize], self.pos[tri[2] as usize]];
            let mut new = old;
            for k in 0..3 {
                if tri[k] == keep || tri[k] == rem {
                    new[k] = p;
                }
            }
            let n0 = cross(sub(old[1], old[0]), sub(old[2], old[0]));
            let n1 = cross(sub(new[1], new[0]), sub(new[2], new[0]));
            let e2 = dot(sub(new[1], new[0]), sub(new[1], new[0]))
                .max(dot(sub(new[2], new[1]), sub(new[2], new[1])))
                .max(dot(sub(new[0], new[2]), sub(new[0], new[2])));
            let l1 = len(n1);
            if !(l1 > 1e-6 * e2) {
                return fail(self, tris);
            }
            let l0 = len(n0);
            if l0 > 0.0 && dot(n0, n1) < MIN_NORMAL_DOT * l0 * l1 {
                return fail(self, tris);
            }
            let no = self.n_orig[t as usize];
            if no != [0.0; 3] && dot(no, n1) < MIN_ORIG_DOT * l1 {
                return fail(self, tris);
            }
            old_min_c = old_min_c.min(tri_compactness(old[0], old[1], old[2]));
            new_min_c = new_min_c.min(tri_compactness(new[0], new[1], new[2]));
        }
        // Reject collapses that turn regular triangles into ugly needle slivers.
        if new_min_c < 0.06 && new_min_c < old_min_c * 0.85 {
            return fail(self, tris);
        }

        // Apply.
        let (ki, ri) = (keep as usize, rem as usize);
        self.pos[ki] = p;
        let qr = self.q[ri];
        q_add(&mut self.q[ki], &qr);
        let qfr = self.qf[ri];
        q_add(&mut self.qf[ki], &qfr);
        self.wsum[ki] += self.wsum[ri];
        self.detail[ki] = self.detail[ki].max(self.detail[ri]);
        self.flags[ki] |= self.flags[ri] & F_BOUNDARY;
        for &t in &shared[..n_shared] {
            self.t_alive[t as usize] = false;
            // Keep the apex's list free of dead triangles.
            let apex = self.tris[t as usize].iter().copied().find(|&x| x != keep && x != rem).unwrap();
            let (s0, n) = (self.adj_start[apex as usize] as usize, self.adj_len[apex as usize] as usize);
            if let Some(i) = self.pool[s0..s0 + n].iter().position(|&f| f == t) {
                self.pool.swap(s0 + i, s0 + n - 1);
                self.adj_len[apex as usize] -= 1;
            }
        }
        self.live_tris -= n_shared;
        for &t in &tris {
            for x in self.tris[t as usize].iter_mut() {
                if *x == rem {
                    *x = keep;
                }
            }
        }
        tris.sort_unstable();
        tris.dedup();
        self.set_adj(keep, rem, &tris);
        self.adj_len[ri] = 0;
        self.v_alive[ri] = false;
        self.s_tris = tris;
        Some(keep)
    }

    /// All live, unique edges.
    fn live_edges(&self) -> Vec<(u32, u32)> {
        let mut e: Vec<u64> = Vec::with_capacity(self.live_tris * 3);
        for (t, tri) in self.tris.iter().enumerate() {
            if self.t_alive[t] {
                for k in 0..3 {
                    let (i, j) = (tri[k], tri[(k + 1) % 3]);
                    e.push(((i.min(j) as u64) << 32) | i.max(j) as u64);
                }
            }
        }
        e.par_sort_unstable();
        e.dedup();
        e.into_iter().map(|k| ((k >> 32) as u32, k as u32)).collect()
    }

}

/// Splits edges shared by four triangles, where two surfaces of the dual contouring touch in one
/// cell, into two separate sheets. Each solid keeps its own copy of the touching vertices, so
/// the decimator can move them. Returns the number of split edges.
pub fn split_nonmanifold(mesh: &mut DenseMesh) -> usize {
    use glam::Vec3;
    let nt = mesh.tris.len();
    let mut ek: Vec<(u64, u32)> = mesh
        .tris
        .iter()
        .enumerate()
        .flat_map(|(t, tri)| {
            (0..3).map(move |k| {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                (((i.min(j) as u64) << 32) | i.max(j) as u64, t as u32)
            })
        })
        .collect();
    ek.par_sort_unstable();
    // Union-find over triangle corners (3 * t + k).
    let mut uf: Vec<u32> = (0..3 * nt as u32).collect();
    fn find(uf: &mut [u32], mut i: u32) -> u32 {
        while uf[i as usize] != i {
            uf[i as usize] = uf[uf[i as usize] as usize];
            i = uf[i as usize];
        }
        i
    }
    let corner = |t: u32, v: u32| -> u32 { 3 * t + mesh.tris[t as usize].iter().position(|&x| x == v).unwrap() as u32 };
    let join = |uf: &mut Vec<u32>, t0: u32, t1: u32, i: u32, j: u32| {
        for v in [i, j] {
            let (a, b) = (find(uf, corner(t0, v)), find(uf, corner(t1, v)));
            uf[a as usize] = b;
        }
    };
    let mut split = 0;
    for run in ek.chunk_by(|a, b| a.0 == b.0) {
        let (i, j) = ((run[0].0 >> 32) as u32, run[0].0 as u32);
        match run.len() {
            2 => join(&mut uf, run[0].1, run[1].1, i, j),
            4 => {
                // Order the four faces around the edge, then pair each face with its neighbour
                // across a solid wedge.
                let (pi, pj) = (Vec3::from(mesh.verts[i as usize]), Vec3::from(mesh.verts[j as usize]));
                let u = (pj - pi).normalize_or_zero();
                let e1 = u.any_orthonormal_vector();
                let e2 = u.cross(e1);
                let mut f: Vec<(f32, u32, Vec3)> = run
                    .iter()
                    .map(|&(_, t)| {
                        let tri = mesh.tris[t as usize];
                        let c = tri.iter().copied().find(|&x| x != i && x != j).unwrap();
                        let w = Vec3::from(mesh.verts[c as usize]) - pi;
                        let [a, b, cc] = tri.map(|x| Vec3::from(mesh.verts[x as usize]));
                        ((w.dot(e2)).atan2(w.dot(e1)), t, (b - a).cross(cc - a))
                    })
                    .collect();
                f.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mid = 0.5 * (f[0].0 + f[1].0);
                let d = e1 * mid.cos() + e2 * mid.sin();
                let pairs = if f[0].2.dot(d) < 0.0 { [(0, 1), (2, 3)] } else { [(1, 2), (3, 0)] };
                for (a, b) in pairs {
                    join(&mut uf, f[a].1, f[b].1, i, j);
                }
                split += 1;
            }
            _ => {}
        }
    }
    if split == 0 {
        return 0;
    }
    // Each class of corners at a vertex gets its own vertex; the first keeps the index.
    let mut first: HashMap<u32, u32> = HashMap::new();
    let mut owner = vec![u32::MAX; mesh.verts.len()];
    for t in 0..nt {
        for k in 0..3 {
            let v = mesh.tris[t][k];
            let r = find(&mut uf, (3 * t + k) as u32);
            let nv = *first.entry(r).or_insert_with(|| {
                if owner[v as usize] == u32::MAX {
                    owner[v as usize] = r;
                    v
                } else {
                    mesh.verts.push(mesh.verts[v as usize]);
                    mesh.verts.len() as u32 - 1
                }
            });
            mesh.tris[t][k] = nv;
        }
    }
    split
}

/// Decimates `mesh` to about `target_tris` triangles with a Garland-Heckbert quadric simplifier
/// tuned for hard-surface models made of many parts.
///
/// * Face planes have unit normals and a weight of `sqrt(area) / mean(sqrt(area))` clamped to
///   `[0.35, 3.0]`, so tiny triangles on thin bars still count.
/// * Glass and open borders get perpendicular planes (weight 100), part borders weight 4. A border
///   vertex never moves onto an interior position, and two border vertices only merge along a
///   border edge. Junctions of three or more borders and non-manifold vertices never move.
/// * Edges with a dihedral angle over 35° get crease planes (weight 4).
/// * A connected patch of one part smaller than `island` across (a rivet on a shell) joins the part
///   around it, so it costs no triangles. The baked maps still show it.
/// * Edges are taken in order of their error in metres, so every part loses detail at the same
///   error. A 60° limit on how far a triangle may turn keeps thin bars from folding flat.
/// * Collapses that flip a triangle (it turns more than ~75° in one step or 60° from its input
///   normal), make a zero-area triangle, or pinch the surface (link condition) are rejected.
///
/// Returns compacted `(verts, tris, tri_parts, tri_glass)`.
pub fn decimate_part_preserving(
    mesh: &DenseMesh,
    target_tris: usize,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>, Vec<bool>) {
    decimate_impl(mesh, target_tris, f64::INFINITY, None, 0.0)
}

/// Like `decimate_part_preserving`, but also stops before any collapse whose estimated error is
/// over `max_error` metres. `detail` multiplies the error of each vertex (from `@detail`), so a
/// region with detail 4 keeps 4 times tighter.
pub fn decimate_to_error(
    mesh: &DenseMesh,
    target_tris: usize,
    max_error: f64,
    detail: &[f32],
    island: f64,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>, Vec<bool>) {
    decimate_impl(mesh, target_tris, max_error, Some(detail), island)
}

fn decimate_impl(
    mesh: &DenseMesh,
    target_tris: usize,
    max_error: f64,
    detail: Option<&[f32]>,
    island: f64,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>, Vec<bool>) {
    let nv = mesh.verts.len();
    let nt = mesh.tris.len();
    assert_eq!(mesh.tri_parts.len(), nt, "tri_parts length must match tris");
    assert_eq!(mesh.tri_glass.len(), nt, "tri_glass length must match tris");

    let pos: Vec<V3> = mesh.verts.par_iter().map(|&p| to64(p)).collect();
    let t_alive: Vec<bool> = mesh
        .tris
        .iter()
        .map(|t| {
            t.iter().all(|&i| (i as usize) < nv) && t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
        })
        .collect();

    // Face normals (unit) and areas.
    let (fnrm, farea): (Vec<V3>, Vec<f64>) = mesh
        .tris
        .par_iter()
        .zip(t_alive.par_iter())
        .map(|(t, &alive)| {
            if !alive {
                return ([0.0; 3], 0.0);
            }
            let c = cross(sub(pos[t[1] as usize], pos[t[0] as usize]), sub(pos[t[2] as usize], pos[t[0] as usize]));
            let l = len(c);
            if l > 0.0 && l.is_finite() { (scale(c, 1.0 / l), 0.5 * l) } else { ([0.0; 3], 0.0) }
        })
        .unzip();

    // Edge -> faces, sorted by edge key.
    let mut ek: Vec<(u64, u32)> = mesh
        .tris
        .par_iter()
        .enumerate()
        .filter(|(t, _)| t_alive[*t])
        .flat_map_iter(|(t, tri)| {
            (0..3).map(move |k| {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                (((i.min(j) as u64) << 32) | i.max(j) as u64, t as u32)
            })
        })
        .collect();
    ek.par_sort_unstable_by_key(|e| e.0);
    let runs: Vec<(usize, usize)> = {
        let mut r = Vec::with_capacity(ek.len() / 2 + 1);
        let mut s = 0;
        for i in 1..=ek.len() {
            if i == ek.len() || ek[i].0 != ek[s].0 {
                r.push((s, i));
                s = i;
            }
        }
        r
    };
    let edge_ends = |key: u64| ((key >> 32) as usize, (key & 0xffff_ffff) as usize);

    // Small patches of one part (rivets, bolt heads) join the part around them.
    let mut tri_parts = mesh.tri_parts.clone();
    if island > 0.0 {
        let mut uf: Vec<u32> = (0..nt as u32).collect();
        fn find(uf: &mut [u32], mut i: u32) -> u32 {
            while uf[i as usize] != i {
                uf[i as usize] = uf[uf[i as usize] as usize];
                i = uf[i as usize];
            }
            i
        }
        let same = |t0: usize, t1: usize| mesh.tri_parts[t0] == mesh.tri_parts[t1] && mesh.tri_glass[t0] == mesh.tri_glass[t1];
        for &(s, e) in &runs {
            if e - s == 2 {
                let (t0, t1) = (ek[s].1, ek[s + 1].1);
                if same(t0 as usize, t1 as usize) {
                    let (r0, r1) = (find(&mut uf, t0), find(&mut uf, t1));
                    uf[r0 as usize] = r1;
                }
            }
        }
        let root: Vec<u32> = (0..nt as u32).map(|t| find(&mut uf, t)).collect();
        let mut lo = vec![[f64::MAX; 3]; nt];
        let mut hi = vec![[f64::MIN; 3]; nt];
        for t in 0..nt {
            if t_alive[t] {
                let r = root[t] as usize;
                for &v in &mesh.tris[t] {
                    for k in 0..3 {
                        lo[r][k] = lo[r][k].min(pos[v as usize][k]);
                        hi[r][k] = hi[r][k].max(pos[v as usize][k]);
                    }
                }
            }
        }
        // (patch, part across the border) for each border edge, then the most common part.
        let mut across: Vec<(u32, i32)> = Vec::new();
        for &(s, e) in &runs {
            if e - s == 2 {
                let (t0, t1) = (ek[s].1 as usize, ek[s + 1].1 as usize);
                if !same(t0, t1) && !mesh.tri_glass[t0] && !mesh.tri_glass[t1] {
                    across.push((root[t0], mesh.tri_parts[t1]));
                    across.push((root[t1], mesh.tri_parts[t0]));
                }
            }
        }
        across.par_sort_unstable();
        let mut new_part: HashMap<u32, (i32, usize)> = HashMap::new();
        for run in across.chunk_by(|x, y| x == y) {
            let (r, p) = run[0];
            let small = (0..3).map(|k| (hi[r as usize][k] - lo[r as usize][k]).powi(2)).sum::<f64>().sqrt() < island;
            let e = new_part.entry(r).or_insert((p, 0));
            if small && run.len() > e.1 {
                *e = (p, run.len());
            }
        }
        for t in 0..nt {
            if let Some(&(p, n)) = new_part.get(&root[t]) {
                if n > 0 && !mesh.tri_glass[t] {
                    tri_parts[t] = p;
                }
            }
        }
    }
    // Labels (part, glass) and part indices.
    let mut part_ids: Vec<i32> = tri_parts.clone();
    part_ids.par_sort_unstable();
    part_ids.dedup();
    let part_index = |p: i32| part_ids.binary_search(&p).unwrap();
    let tri_part_idx: Vec<u32> = tri_parts.par_iter().map(|&p| part_index(p) as u32).collect();
    let label: Vec<u32> =
        (0..nt).map(|t| tri_part_idx[t] * 2 + mesh.tri_glass[t] as u32).collect();


    if std::env::var("FORGE_PROFILE").is_ok() {
        let moved = (0..nt).filter(|&t| tri_parts[t] != mesh.tri_parts[t]).count();
        eprintln!("[prof] islands joined: {moved} tris");
    }

    // Vertex -> triangle adjacency (CSR in one pool).
    let mut adj_len = vec![0u32; nv];
    for (t, tri) in mesh.tris.iter().enumerate() {
        if t_alive[t] {
            for &v in tri {
                adj_len[v as usize] += 1;
            }
        }
    }
    let mut adj_start = vec![0u32; nv];
    let mut acc = 0u32;
    for v in 0..nv {
        adj_start[v] = acc;
        acc += adj_len[v];
    }
    let mut pool = vec![0u32; acc as usize];
    let mut fill = adj_start.clone();
    for (t, tri) in mesh.tris.iter().enumerate() {
        if t_alive[t] {
            for &v in tri {
                pool[fill[v as usize] as usize] = t as u32;
                fill[v as usize] += 1;
            }
        }
    }
    // Face quadrics, gathered per vertex in parallel.
    let n_faces = farea.iter().filter(|&&a| a > 0.0).count().max(1);
    let mean_sqrt_area = farea.par_iter().map(|a| a.sqrt()).sum::<f64>() / n_faces as f64;
    let (mut q, wsum): (Vec<Quadric>, Vec<f64>) = (0..nv)
        .into_par_iter()
        .map(|v| {
            let s = adj_start[v] as usize;
            let mut acc = [0.0f64; 10];
            let mut ws = 0.0;
            for &t in &pool[s..s + adj_len[v] as usize] {
                let t = t as usize;
                if farea[t] > 0.0 {
                    let n = fnrm[t];
                    let w = (farea[t].sqrt() / mean_sqrt_area).clamp(0.35, 3.0);
                    q_add(&mut acc, &plane_quadric(n, -dot(n, pos[mesh.tris[t][0] as usize]), w));
                    ws += w;
                }
            }
            (acc, ws)
        })
        .unzip();
    let qf = q.clone();

    // Border, crease and non-manifold handling.
    let mut flags = vec![0u8; nv];
    let mut bcount = vec![0u8; nv];
    let mut nonmanifold = vec![false; nv];
    // First two border neighbours of each vertex.
    let mut bnb = vec![[u32::MAX; 2]; nv];
    let note = |bnb: &mut Vec<[u32; 2]>, bcount: &mut Vec<u8>, i: usize, j: usize| {
        for (a, b) in [(i, j), (j, i)] {
            if (bcount[a] as usize) < 2 {
                bnb[a][bcount[a] as usize] = b as u32;
            }
            bcount[a] = bcount[a].saturating_add(1);
        }
    };
    let crease_cos = CREASE_ANGLE_DEG.to_radians().cos();
    let edge_plane = |q: &mut Vec<Quadric>, i: usize, j: usize, t: usize, w: f64| {
        if farea[t] <= 0.0 {
            return;
        }
        let n = unit(cross(sub(pos[j], pos[i]), fnrm[t]));
        if len(n) == 0.0 {
            return;
        }
        let pq = plane_quadric(n, -dot(n, pos[i]), w);
        q_add(&mut q[i], &pq);
        q_add(&mut q[j], &pq);
    };
    for &(s, e) in &runs {
        let (i, j) = edge_ends(ek[s].0);
        match e - s {
            1 => {
                edge_plane(&mut q, i, j, ek[s].1 as usize, BOUNDARY_WEIGHT);
                flags[i] |= F_BOUNDARY;
                flags[j] |= F_BOUNDARY;
                note(&mut bnb, &mut bcount, i, j);
            }
            2 => {
                let (t0, t1) = (ek[s].1 as usize, ek[s + 1].1 as usize);
                if label[t0] != label[t1] {
                    let w = if mesh.tri_glass[t0] != mesh.tri_glass[t1] { BOUNDARY_WEIGHT } else { PART_BORDER_WEIGHT };
                    edge_plane(&mut q, i, j, t0, w);
                    edge_plane(&mut q, i, j, t1, w);
                    flags[i] |= F_BOUNDARY;
                    flags[j] |= F_BOUNDARY;
                    note(&mut bnb, &mut bcount, i, j);
                } else if farea[t0] > 0.0 && farea[t1] > 0.0 && dot(fnrm[t0], fnrm[t1]) < crease_cos {
                    edge_plane(&mut q, i, j, t0, CREASE_WEIGHT);
                    edge_plane(&mut q, i, j, t1, CREASE_WEIGHT);
                }
            }
            _ => {
                flags[i] |= F_BOUNDARY | F_PINNED;
                flags[j] |= F_BOUNDARY | F_PINNED;
                nonmanifold[i] = true;
                nonmanifold[j] = true;
            }
        }
    }
    // Junctions of three or more borders stay where they are. Corners along one border are held
    // by the two border planes that meet there.
    // A border that touches itself at a vertex (four border edges, two labels) is not a junction.
    for v in 0..nv {
        if bcount[v] != 0 && bcount[v] != 2 {
            let s = adj_start[v] as usize;
            let mut labels = [u32::MAX; 3];
            let mut n = 0;
            for &t in &pool[s..s + adj_len[v] as usize] {
                let l = label[t as usize];
                if !labels[..n].contains(&l) && n < 3 {
                    labels[n] = l;
                    n += 1;
                }
            }
            if n >= 3 || bcount[v] % 2 == 1 || nonmanifold[v] {
                flags[v] |= F_PINNED | F_BOUNDARY;
            }
        }
    }

    let live_tris = t_alive.iter().filter(|&&a| a).count();

    let mut d = Decimator {
        pos,
        q,
        qf,
        wsum,
        detail: detail.map_or_else(|| vec![1.0; nv], |d| d.to_vec()),
        n_orig: fnrm,
        flags,
        v_alive: vec![true; nv],
        tris: mesh.tris.clone(),
        t_alive,
        label,
        adj_cap: adj_len.clone(),
        adj_start,
        adj_len,
        pool,
        live_tris,
        s_tris: Vec::new(),
        s_na: Vec::new(),
        s_nb: Vec::new(),
    };

    // Greedy passes (as in meshoptimizer): score every live edge in parallel, sort, then collapse
    // the cheapest edges in order. An edge's cost depends only on its two endpoints, so after a
    // collapse only edges at the surviving vertex have a stale cost; they wait for the next pass.
    // `collapse` re-checks the current geometry, so the other edges stay safe to try. Each pass
    // looks at no more edges than it needs, which keeps the order close to one global queue.
    let mut lock = vec![0u32; nv];
    let mut pass = 0u32;
    while d.live_tris > target_tris {
        pass += 1;
        let need = (d.live_tris - target_tris).div_ceil(2);
        let edges = d.live_edges();
        // Ordered by error, raised where `@detail` asks for more triangles; edges over the error
        // limit are left out.
        let mut cands: Vec<(f64, u32, u32)> = edges
            .par_iter()
            .filter_map(|&(a, b)| {
                let pl = d.plan(a, b)?;
                if max_error.is_finite() && d.error(a, b, pl.p) > max_error {
                    return None;
                }
                Some((d.order(a, b, pl.cost), a, b))
            })
            .collect();
        drop(edges);
        if cands.is_empty() {
            break;
        }
        let by_cost = |x: &(f64, u32, u32), y: &(f64, u32, u32)| x.0.total_cmp(&y.0);
        let k = need.min(cands.len());
        if k < cands.len() {
            cands.select_nth_unstable_by(k, by_cost);
        }
        cands[..k].par_sort_unstable_by(by_cost);
        let mut done = 0usize;
        // If every cheap edge is blocked, the rest of the list is tried before giving up.
        for range in [0..k, k..cands.len()] {
            if range.start == k && (done > 0 || k == cands.len()) {
                break;
            }
            if range.start == k {
                cands[k..].par_sort_unstable_by(by_cost);
            }
            for &(_, a, b) in &cands[range] {
                if d.live_tris <= target_tris {
                    break;
                }
                let (ai, bi) = (a as usize, b as usize);
                if lock[ai] == pass || lock[bi] == pass || !d.v_alive[ai] || !d.v_alive[bi] {
                    continue;
                }
                // The cost may have changed since the edge was scored.
                if max_error.is_finite() && d.plan(a, b).is_some_and(|pl| d.error(a, b, pl.p) > max_error) {
                    continue;
                }
                if let Some(keep) = d.collapse(a, b) {
                    done += 1;
                    lock[keep as usize] = pass;
                }
            }
        }
        if done == 0 {
            break;
        }
    }

    if std::env::var("FORGE_PROFILE").is_ok() {
        let alive: Vec<usize> = (0..nv).filter(|&v| d.v_alive[v]).collect();
        let pinned = alive.iter().filter(|&&v| d.flags[v] & F_PINNED != 0).count();
        let border = alive.iter().filter(|&&v| d.flags[v] & F_BOUNDARY != 0).count();
        let edges = d.live_edges();
        let planned = edges.iter().filter(|&&(a, b)| d.plan(a, b).is_some()).count();
        eprintln!(
            "[prof] decimate stop: {} tris, {} verts ({} border, {} pinned), {} edges, {} with a plan, {} passes",
            d.live_tris, alive.len(), border, pinned, edges.len(), planned, pass
        );
    }
    // Compact: drop dead and degenerate triangles, then unused vertices.
    let mut remap = vec![u32::MAX; nv];
    let mut out_v = Vec::new();
    let mut out_t = Vec::with_capacity(d.live_tris);
    let mut out_p = Vec::with_capacity(d.live_tris);
    let mut out_g = Vec::with_capacity(d.live_tris);
    for t in 0..nt {
        if !d.t_alive[t] {
            continue;
        }
        let tri = d.tris[t];
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            continue;
        }
        let c = cross(sub(d.pos[tri[1] as usize], d.pos[tri[0] as usize]), sub(d.pos[tri[2] as usize], d.pos[tri[0] as usize]));
        if !(len(c) > 0.0) {
            continue;
        }
        let mut o = [0u32; 3];
        for k in 0..3 {
            let v = tri[k] as usize;
            if remap[v] == u32::MAX {
                remap[v] = out_v.len() as u32;
                let p = d.pos[v];
                out_v.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            }
            o[k] = remap[v];
        }
        out_t.push(o);
        out_p.push(tri_parts[t]);
        out_g.push(mesh.tri_glass[t]);
    }
    (out_v, out_t, out_p, out_g)
}

// ---------------------------------------------------------------------------------------------
// Dense part-boundary staircase fairing & post-decimation topology polish
// ---------------------------------------------------------------------------------------------

/// Cleans 1-triangle sawtooth teeth along dense `(part, glass)` borders, then fairs the border
/// chains with shrinkage-free Taubin 1D smoothing + 1-ring relaxation and GPU projection onto
/// exact `map(p) = 0`. Runs before QEM decimation so material borders become crisp lines/curves.
pub fn smooth_part_borders(
    eng: &mut crate::gpu::GpuEngine,
    model: &crate::gpu::LoadedModel,
    mesh: &mut DenseMesh,
) -> usize {
    let nv = mesh.verts.len();
    let nt = mesh.tris.len();
    if nv == 0 || nt == 0 {
        return 0;
    }

    // Collect undirected edges -> incident triangles.
    let mut ek: Vec<(u64, u32)> = mesh
        .tris
        .par_iter()
        .enumerate()
        .flat_map_iter(|(t, tri)| {
            (0..3).map(move |k| {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                (((i.min(j) as u64) << 32) | i.max(j) as u64, t as u32)
            })
        })
        .collect();
    ek.par_sort_unstable_by_key(|e| e.0);

    // Step 1: 2 passes of majority relabeling for single-triangle sawtooth teeth on smooth surfaces.
    let mut tri_nbs: Vec<[u32; 3]> = vec![[u32::MAX; 3]; nt];
    let mut tri_nb_cnt = vec![0u8; nt];
    {
        let mut i = 0usize;
        while i < ek.len() {
            let mut j = i + 1;
            while j < ek.len() && ek[j].0 == ek[i].0 {
                j += 1;
            }
            if j - i == 2 {
                let (t0, t1) = (ek[i].1, ek[i + 1].1);
                for (u, v) in [(t0 as usize, t1), (t1 as usize, t0)] {
                    let c = tri_nb_cnt[u] as usize;
                    if c < 3 {
                        tri_nbs[u][c] = v;
                        tri_nb_cnt[u] += 1;
                    }
                }
            }
            i = j;
        }
    }
    let fnrm: Vec<V3> = mesh
        .tris
        .par_iter()
        .map(|t| {
            let [a, b, c] = t.map(|idx| to64(mesh.verts[idx as usize]));
            unit(cross(sub(b, a), sub(c, a)))
        })
        .collect();
    let smooth_tooth_cos = 0.85f64;
    for _ in 0..2 {
        let cur_parts = mesh.tri_parts.clone();
        let mut changed = 0usize;
        for t in 0..nt {
            if mesh.tri_glass[t] || tri_nb_cnt[t] < 2 {
                continue;
            }
            let p_self = cur_parts[t];
            let n_self = fnrm[t];
            if len(n_self) == 0.0 {
                continue;
            }
            let mut other_p = [0i32; 3];
            let mut other_cnt = 0usize;
            for k in 0..tri_nb_cnt[t] as usize {
                let nb = tri_nbs[t][k] as usize;
                if mesh.tri_glass[nb] {
                    continue;
                }
                if cur_parts[nb] != p_self && dot(n_self, fnrm[nb]) >= smooth_tooth_cos {
                    other_p[other_cnt] = cur_parts[nb];
                    other_cnt += 1;
                }
            }
            if other_cnt >= 2 {
                let cand = if other_p[0] == other_p[1] {
                    Some(other_p[0])
                } else if other_cnt == 3 && (other_p[0] == other_p[2] || other_p[1] == other_p[2]) {
                    Some(other_p[2])
                } else {
                    None
                };
                if let Some(p_new) = cand {
                    mesh.tri_parts[t] = p_new;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }

    // Step 2: Find vertices belonging to `(part, glass)` border chains (exact degree 2 on border).
    let mut bdeg = vec![0u8; nv];
    let mut bnb = vec![[u32::MAX; 2]; nv];
    let mut i = 0usize;
    while i < ek.len() {
        let mut j = i + 1;
        while j < ek.len() && ek[j].0 == ek[i].0 {
            j += 1;
        }
        let is_border = if j - i == 2 {
            let (t0, t1) = (ek[i].1 as usize, ek[i + 1].1 as usize);
            mesh.tri_parts[t0] != mesh.tri_parts[t1] || mesh.tri_glass[t0] != mesh.tri_glass[t1]
        } else {
            false
        };
        if is_border {
            let a = (ek[i].0 >> 32) as usize;
            let b = (ek[i].0 & 0xffff_ffff) as usize;
            for (u, v) in [(a, b as u32), (b, a as u32)] {
                if (bdeg[u] as usize) < 2 {
                    bnb[u][bdeg[u] as usize] = v;
                }
                bdeg[u] = bdeg[u].saturating_add(1);
            }
        }
        i = j;
    }

    // Walk up to 2 hops along each side of degree-2 border vertices to detect genuine macro corners
    // while allowing curved small features (pegs, rivets, fillets) to fair smoothly.
    let walk_n = |start: u32, first: u32, steps: usize| -> u32 {
        let mut prev = start;
        let mut cur = first;
        for _ in 1..steps {
            if bdeg[cur as usize] != 2 {
                break;
            }
            let nb = bnb[cur as usize];
            let next = if nb[0] == prev { nb[1] } else { nb[0] };
            if next == u32::MAX || next == start {
                break;
            }
            prev = cur;
            cur = next;
        }
        cur
    };

    let corner_cos = 55.0f64.to_radians().cos();
    let mut movable: Vec<u32> = Vec::new();
    let mut is_border_mov = vec![false; nv];
    for v in 0..nv {
        if bdeg[v] != 2 {
            continue;
        }
        let n0 = walk_n(v as u32, bnb[v][0], 2);
        let n1 = walk_n(v as u32, bnb[v][1], 2);
        let p = to64(mesh.verts[v]);
        let d0 = unit(sub(p, to64(mesh.verts[n0 as usize])));
        let d1 = unit(sub(to64(mesh.verts[n1 as usize]), p));
        if len(d0) > 0.0 && len(d1) > 0.0 && dot(d0, d1) >= corner_cos {
            movable.push(v as u32);
            is_border_mov[v] = true;
        }
    }
    if movable.is_empty() {
        return 0;
    }

    // 4 passes of shrinkage-free Taubin 1D fairing along border chains.
    let mut pos64: Vec<V3> = mesh.verts.iter().map(|&p| to64(p)).collect();
    let mut tmp = vec![[0.0f64; 3]; movable.len()];
    for _ in 0..4 {
        for &w in &[0.45f64, -0.46f64] {
            for (idx, &v) in movable.iter().enumerate() {
                let nb = bnb[v as usize];
                let avg = scale(add(pos64[nb[0] as usize], pos64[nb[1] as usize]), 0.5);
                let p = pos64[v as usize];
                tmp[idx] = add(p, scale(sub(avg, p), w));
            }
            for (idx, &v) in movable.iter().enumerate() {
                pos64[v as usize] = tmp[idx];
            }
        }
    }

    // Also gently relax immediate non-border 1-ring neighbors of moved border vertices so dense
    // triangles adjacent to a straightened border never pinch and trip the flip guard.
    let mut ring_flag = vec![false; nv];
    for tri in &mesh.tris {
        if is_border_mov[tri[0] as usize] || is_border_mov[tri[1] as usize] || is_border_mov[tri[2] as usize] {
            for &v in tri {
                if bdeg[v as usize] == 0 {
                    ring_flag[v as usize] = true;
                }
            }
        }
    }
    let mut all_mov: Vec<u32> = movable.clone();
    let mut ring_verts: Vec<u32> = Vec::new();
    for v in 0..nv {
        if ring_flag[v] {
            ring_verts.push(v as u32);
            all_mov.push(v as u32);
        }
    }

    // Build incident triangle lookup only for moved + 1-ring vertices.
    let mut mov_slot = vec![u32::MAX; nv];
    for (idx, &v) in all_mov.iter().enumerate() {
        mov_slot[v as usize] = idx as u32;
    }
    let mut vtris: Vec<Vec<u32>> = vec![Vec::new(); all_mov.len()];
    for (t, tri) in mesh.tris.iter().enumerate() {
        for &v in tri {
            let slot = mov_slot[v as usize];
            if slot != u32::MAX {
                vtris[slot as usize].push(t as u32);
            }
        }
    }

    // Gentle 1-pass tangent relaxation on smooth 1-ring neighbors using updated border positions.
    let ring_flat_cos = 14.0f64.to_radians().cos();
    for &v in &ring_verts {
        let slot = mov_slot[v as usize] as usize;
        let mut n_acc = [0.0; 3];
        for &t in &vtris[slot] {
            n_acc = add(n_acc, fnrm[t as usize]);
        }
        let n = unit(n_acc);
        if len(n) == 0.0 || vtris[slot].iter().any(|&t| dot(fnrm[t as usize], n) < ring_flat_cos) {
            continue;
        }
        let mut sum = [0.0; 3];
        let mut cnt = 0.0;
        for &t in &vtris[slot] {
            for &u in &mesh.tris[t as usize] {
                if u != v {
                    sum = add(sum, pos64[u as usize]);
                    cnt += 1.0;
                }
            }
        }
        if cnt > 0.0 {
            let p = pos64[v as usize];
            let disp = sub(scale(sum, 1.0 / cnt), p);
            let tang = sub(disp, scale(n, dot(disp, n)));
            pos64[v as usize] = add(p, scale(tang, 0.35));
        }
    }

    // Project smoothed border + 1-ring vertices back onto exact map(p) = 0 in one GPU batch.
    let cand_f32: Vec<[f32; 3]> = all_mov
        .iter()
        .map(|&v| {
            let p = pos64[v as usize];
            [p[0] as f32, p[1] as f32, p[2] as f32]
        })
        .collect();
    let (proj, _) = eng.project_points(model, &cand_f32, 0.05 * mesh.cell, 0.70 * mesh.cell, true);

    let max_step = (1.35 * mesh.cell) as f64;
    let mut moved = 0usize;
    for (idx, &v) in all_mov.iter().enumerate() {
        let old_p = to64(mesh.verts[v as usize]);
        let new_p = to64(proj[idx]);
        if !new_p.iter().all(|x| x.is_finite()) || len(sub(new_p, old_p)) > max_step {
            continue;
        }
        let mut ok = true;
        for &t in &vtris[idx] {
            let tri = mesh.tris[t as usize];
            let p0 = [to64(mesh.verts[tri[0] as usize]), to64(mesh.verts[tri[1] as usize]), to64(mesh.verts[tri[2] as usize])];
            let mut p1 = p0;
            for k in 0..3 {
                if tri[k] == v {
                    p1[k] = new_p;
                }
            }
            let n0 = cross(sub(p0[1], p0[0]), sub(p0[2], p0[0]));
            let n1 = cross(sub(p1[1], p1[0]), sub(p1[2], p1[0]));
            let l0 = len(n0);
            let l1 = len(n1);
            if l1 <= 1e-12 || (l0 > 0.0 && (l1 < 0.25 * l0 || dot(n0, n1) < 0.60 * l0 * l1)) {
                ok = false;
                break;
            }
            let c0 = tri_compactness(p0[0], p0[1], p0[2]);
            let c1 = tri_compactness(p1[0], p1[1], p1[2]);
            if c1 < 0.08 && c1 < c0 * 0.70 {
                ok = false;
                break;
            }
        }
        if ok {
            mesh.verts[v as usize] = proj[idx];
            moved += 1;
        }
    }
    moved
}

/// Quality & sliver-rescue edge flipping strictly on nearly planar regions (never dents curves or bevels).
fn flip_edges_quality(
    verts: &[[f32; 3]],
    tris: &mut [[u32; 3]],
    tri_parts: &[i32],
    tri_glass: &[bool],
    max_chord: f64,
    sweeps: usize,
) -> usize {
    use std::collections::HashSet;
    let nt = tris.len();
    if nt < 2 {
        return 0;
    }
    let pos: Vec<V3> = verts.iter().map(|&p| to64(p)).collect();
    let cos_flat = 4.0f64.to_radians().cos();
    let cos_sliver = 10.0f64.to_radians().cos();
    let mut total_flips = 0usize;

    for _ in 0..sweeps {
        let mut emap: HashMap<u64, Vec<(u32, u8)>> = HashMap::with_capacity(nt * 3 / 2);
        let mut edge_set: HashSet<u64> = HashSet::with_capacity(nt * 3 / 2);
        for (t, tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let key = ((a.min(b) as u64) << 32) | (a.max(b) as u64);
                edge_set.insert(key);
                emap.entry(key).or_default().push((t as u32, k as u8));
            }
        }

        let mut touched = vec![false; nt];
        let mut flipped = 0usize;
        for (key, inc) in &emap {
            if inc.len() != 2 {
                continue;
            }
            let (t0, k0) = inc[0];
            let (t1, k1) = inc[1];
            let (i0, i1) = (t0 as usize, t1 as usize);
            if touched[i0] || touched[i1] {
                continue;
            }
            if tri_parts[i0] != tri_parts[i1] || tri_glass[i0] != tri_glass[i1] {
                continue;
            }
            let a0 = tris[i0];
            let a1 = tris[i1];
            let (p, q, c) = (a0[k0 as usize], a0[(k0 as usize + 1) % 3], a0[(k0 as usize + 2) % 3]);
            if a1[k1 as usize] != q || a1[(k1 as usize + 1) % 3] != p {
                continue;
            }
            let d = a1[(k1 as usize + 2) % 3];
            if c == d || c == p || c == q || d == p || d == q {
                continue;
            }
            let new_key = ((c.min(d) as u64) << 32) | (c.max(d) as u64);
            if edge_set.contains(&new_key) {
                continue;
            }

            let (pp, pq, pc, pd) = (pos[p as usize], pos[q as usize], pos[c as usize], pos[d as usize]);
            let n0_raw = cross(sub(pq, pp), sub(pc, pp));
            let n1_raw = cross(sub(pp, pq), sub(pd, pq));
            let (l0, l1) = (len(n0_raw), len(n1_raw));
            let c_old = tri_compactness(pp, pq, pc).min(tri_compactness(pq, pp, pd));
            let sliver_rescue = c_old < 0.05;

            let n_ref = if l0 > 1e-12 && l1 > 1e-12 {
                let n0 = scale(n0_raw, 1.0 / l0);
                let n1 = scale(n1_raw, 1.0 / l1);
                let min_dot = if sliver_rescue { cos_sliver } else { cos_flat };
                if dot(n0, n1) < min_dot {
                    continue;
                }
                unit(add(n0, n1))
            } else if sliver_rescue && (l0 > 1e-12 || l1 > 1e-12) {
                if l0 >= l1 { scale(n0_raw, 1.0 / l0) } else { scale(n1_raw, 1.0 / l1) }
            } else {
                continue;
            };
            if len(n_ref) == 0.0 {
                continue;
            }

            let mid_old = scale(add(pp, pq), 0.5);
            let mid_new = scale(add(pc, pd), 0.5);
            if dot(sub(mid_new, mid_old), n_ref).abs() > max_chord {
                continue;
            }

            let nn0_raw = cross(sub(pp, pc), sub(pd, pc));
            let nn1_raw = cross(sub(pq, pd), sub(pc, pd));
            let (nl0, nl1) = (len(nn0_raw), len(nn1_raw));
            if nl0 <= 1e-12 || nl1 <= 1e-12 {
                continue;
            }
            let nn0 = scale(nn0_raw, 1.0 / nl0);
            let nn1 = scale(nn1_raw, 1.0 / nl1);
            let req_dot = if sliver_rescue { 0.96 } else { 0.995 };
            if dot(nn0, n_ref) < req_dot || dot(nn1, n_ref) < req_dot {
                continue;
            }

            let c_new = tri_compactness(pc, pp, pd).min(tri_compactness(pd, pq, pc));
            if c_new <= c_old + 0.03 {
                continue;
            }

            tris[i0] = [c, p, d];
            tris[i1] = [d, q, c];
            touched[i0] = true;
            touched[i1] = true;
            edge_set.remove(key);
            edge_set.insert(new_key);
            flipped += 1;
        }
        total_flips += flipped;
        if flipped == 0 {
            break;
        }
    }
    total_flips
}

/// Post-decimation topology polish (strictly error-preserving):
/// 1. Planar quality & sliver-rescue edge flips (never dents curved faces or bevels).
/// 2. Uniform tangent-plane relaxation ONLY on flat interior vertices (`<= 6 deg` normal spread)
///    and flat smooth part borders; pure normal projection onto exact `map(p) = 0` on curved smooth
///    interiors (zero tangential drift off curvature ridges!); micro-straightening on straight sharp creases.
/// 3. Final planar quality edge flips.
pub fn polish_mesh(
    eng: &mut crate::gpu::GpuEngine,
    model: &crate::gpu::LoadedModel,
    verts: &mut Vec<[f32; 3]>,
    tris: &mut Vec<[u32; 3]>,
    tri_parts: &[i32],
    tri_glass: &[bool],
    cell: f32,
    max_chord: f64,
    project_to_sdf: bool,
) -> (usize, usize) {
    let nv = verts.len();
    let nt = tris.len();
    if nv == 0 || nt == 0 {
        return (0, 0);
    }

    let mut flips = flip_edges_quality(verts, tris, tri_parts, tri_glass, max_chord, 4);
    let mut moved_total = 0usize;

    let crease_cos = 22.0f64.to_radians().cos();
    let flat_ring_cos = 2.5f64.to_radians().cos();
    let border_flat_cos = 4.0f64.to_radians().cos();
    let corner_cos = 30.0f64.to_radians().cos();
    let straight_cos = 5.0f64.to_radians().cos();
    let max_step = (0.50 * cell) as f64;

    for _pass in 0..2 {
        let pos64: Vec<V3> = verts.iter().map(|&p| to64(p)).collect();
        let fnrm: Vec<V3> = tris
            .iter()
            .map(|t| unit(cross(sub(pos64[t[1] as usize], pos64[t[0] as usize]), sub(pos64[t[2] as usize], pos64[t[0] as usize]))))
            .collect();

        let mut vtris: Vec<Vec<u32>> = vec![Vec::new(); nv];
        let mut ek: Vec<(u64, u32)> = Vec::with_capacity(nt * 3);
        for (t, tri) in tris.iter().enumerate() {
            for k in 0..3 {
                vtris[tri[k] as usize].push(t as u32);
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                ek.push((((a.min(b) as u64) << 32) | (a.max(b) as u64), t as u32));
            }
        }
        ek.par_sort_unstable_by_key(|e| e.0);

        let mut fdeg = vec![0u8; nv];
        let mut fnb = vec![[u32::MAX; 2]; nv];
        let mut sharp_v = vec![false; nv];
        let mut pinned = vec![false; nv];
        let mut i = 0usize;
        while i < ek.len() {
            let mut j = i + 1;
            while j < ek.len() && ek[j].0 == ek[i].0 {
                j += 1;
            }
            let a = (ek[i].0 >> 32) as usize;
            let b = (ek[i].0 & 0xffff_ffff) as usize;
            let (is_feature, is_sharp) = match j - i {
                1 => (true, true),
                2 => {
                    let (t0, t1) = (ek[i].1 as usize, ek[i + 1].1 as usize);
                    let border = tri_parts[t0] != tri_parts[t1] || tri_glass[t0] != tri_glass[t1];
                    let crease = dot(fnrm[t0], fnrm[t1]) < crease_cos;
                    (border || crease, crease)
                }
                _ => {
                    pinned[a] = true;
                    pinned[b] = true;
                    (true, true)
                }
            };
            if is_feature {
                if is_sharp {
                    sharp_v[a] = true;
                    sharp_v[b] = true;
                }
                for (u, v) in [(a, b as u32), (b, a as u32)] {
                    if (fdeg[u] as usize) < 2 {
                        fnb[u][fdeg[u] as usize] = v;
                    }
                    fdeg[u] = fdeg[u].saturating_add(1);
                }
            }
            i = j;
        }

        let mut proj_v: Vec<u32> = Vec::new();
        let mut proj_p: Vec<[f32; 3]> = Vec::new();
        let mut direct_v: Vec<(u32, [f32; 3])> = Vec::new();
        let mut strict_dot: Vec<f64> = Vec::new();

        for v in 0..nv {
            if pinned[v] || vtris[v].is_empty() {
                continue;
            }
            let p = pos64[v];
            let mut n_acc = [0.0; 3];
            for &t in &vtris[v] {
                n_acc = add(n_acc, fnrm[t as usize]);
            }
            let n_avg = unit(n_acc);
            if len(n_avg) == 0.0 {
                continue;
            }
            let min_ndot = vtris[v]
                .iter()
                .map(|&t| dot(fnrm[t as usize], n_avg))
                .fold(1.0f64, f64::min);

            if fdeg[v] == 2 {
                let u = fnb[v][0] as usize;
                let w = fnb[v][1] as usize;
                let d0 = unit(sub(p, pos64[u]));
                let d1 = unit(sub(pos64[w], p));
                if len(d0) == 0.0 || len(d1) == 0.0 {
                    continue;
                }
                if sharp_v[v] {
                    // Straight sharp crease: gently snap micro-jitter onto the exact line u..w.
                    if dot(d0, d1) >= straight_cos {
                        let t_dir = unit(sub(pos64[w], pos64[u]));
                        let rel = sub(p, pos64[u]);
                        let on_line = add(pos64[u], scale(t_dir, dot(rel, t_dir)));
                        let lat = len(sub(on_line, p));
                        if lat > 1e-6 && lat <= (0.25 * cell) as f64 {
                            let np = add(p, scale(sub(on_line, p), 0.45));
                            direct_v.push((v as u32, [np[0] as f32, np[1] as f32, np[2] as f32]));
                        }
                    }
                } else if min_ndot >= border_flat_cos && dot(d0, d1) >= corner_cos {
                    // Smooth part border lying on a flat region: gentle 1D fairing.
                    let mid = scale(add(pos64[u], pos64[w]), 0.5);
                    let np = add(p, scale(sub(mid, p), 0.28));
                    if project_to_sdf {
                        proj_v.push(v as u32);
                        proj_p.push([np[0] as f32, np[1] as f32, np[2] as f32]);
                        strict_dot.push(0.96);
                    } else {
                        direct_v.push((v as u32, [np[0] as f32, np[1] as f32, np[2] as f32]));
                    }
                }
            } else if fdeg[v] == 0 {
                if min_ndot >= flat_ring_cos {
                    // Locally flat interior: uniform neighbor midpoint in tangent plane (zero shape error!).
                    let mut sum = [0.0; 3];
                    let mut cnt = 0.0;
                    for &t in &vtris[v] {
                        for &u in &tris[t as usize] {
                            if u as usize != v {
                                sum = add(sum, pos64[u as usize]);
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        let disp = sub(scale(sum, 1.0 / cnt), p);
                        let tang = sub(disp, scale(n_avg, dot(disp, n_avg)));
                        let np = add(p, scale(tang, 0.25));
                        // Stay strictly inside the flat tangent plane so curved domes never lose
                        // QEM's optimal half-sagitta surface offset.
                        direct_v.push((v as u32, [np[0] as f32, np[1] as f32, np[2] as f32]));
                    }
                }
            }
        }
        if proj_v.is_empty() && direct_v.is_empty() {
            break;
        }

        let mut candidates: Vec<(u32, [f32; 3], f64)> = direct_v
            .into_iter()
            .map(|(v, p)| (v, p, 0.96))
            .collect();
        if !proj_v.is_empty() {
            let (proj, _) = eng.project_points(model, &proj_p, 0.03 * cell, 0.35 * cell, true);
            for (idx, &v) in proj_v.iter().enumerate() {
                candidates.push((v, proj[idx], strict_dot[idx]));
            }
        }

        let mut accepted = 0usize;
        for (v, cand, min_dot) in candidates {
            let old_p = to64(verts[v as usize]);
            let new_p = to64(cand);
            if !new_p.iter().all(|x| x.is_finite()) || len(sub(new_p, old_p)) > max_step {
                continue;
            }
            let mut ok = true;
            for &t in &vtris[v as usize] {
                let tri = tris[t as usize];
                let p0 = [to64(verts[tri[0] as usize]), to64(verts[tri[1] as usize]), to64(verts[tri[2] as usize])];
                let mut p1 = p0;
                for k in 0..3 {
                    if tri[k] == v {
                        p1[k] = new_p;
                    }
                }
                let n0 = cross(sub(p0[1], p0[0]), sub(p0[2], p0[0]));
                let n1 = cross(sub(p1[1], p1[0]), sub(p1[2], p1[0]));
                let l0 = len(n0);
                let l1 = len(n1);
                if l1 <= 1e-12 || (l0 > 0.0 && dot(n0, n1) < min_dot * l0 * l1) {
                    ok = false;
                    break;
                }
                let c0 = tri_compactness(p0[0], p0[1], p0[2]);
                let c1 = tri_compactness(p1[0], p1[1], p1[2]);
                if c1 < 0.04 && c1 < c0 * 0.95 {
                    ok = false;
                    break;
                }
            }
            if ok {
                verts[v as usize] = cand;
                accepted += 1;
            }
        }
        moved_total += accepted;
        flips += flip_edges_quality(verts, tris, tri_parts, tri_glass, max_chord, 2);
    }

    (flips, moved_total)
}

// ---------------------------------------------------------------------------------------------
// Game mesh: normals, UVs, tangents
// ---------------------------------------------------------------------------------------------

struct MikkGeo<'a> {
    pos: &'a [[f32; 3]],
    nrm: &'a [[f32; 3]],
    uv: &'a [[f32; 2]],
    tris: &'a [[u32; 3]],
    out: Vec<[f32; 4]>,
}

impl mikktspace::Geometry for MikkGeo<'_> {
    fn num_faces(&self) -> usize {
        self.tris.len()
    }
    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }
    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.pos[self.tris[face][vert] as usize]
    }
    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.nrm[self.tris[face][vert] as usize]
    }
    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        // OpenGL UVs (v up). See the module docs for why this is the glTF-correct choice.
        self.uv[self.tris[face][vert] as usize]
    }
    fn set_tangent_encoded(&mut self, tangent: [f32; 4], face: usize, vert: usize) {
        self.out[face * 3 + vert] = tangent;
    }
}

/// A unit tangent perpendicular to `n`, for vertices where MikkTSpace gives no direction.
fn fallback_tangent(n: [f32; 3]) -> [f32; 4] {
    let n = to64(n);
    let axis = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = unit(sub(axis, scale(n, dot(axis, n))));
    [t[0] as f32, t[1] as f32, t[2] as f32, 1.0]
}

/// Builds the game mesh: exact hard-edge normal splitting, xatlas UVs, MikkTSpace tangents.
///
/// * Faces around a vertex share one smooth normal when they connect through shared edges whose
///   faces differ by at most `split_angle_deg` and have the same `(part, glass)`. Normals are the
///   area-weighted average of each smooth group; nothing is quantized.
/// * xatlas packs one atlas of `tex_size` texels with `max(tex_size / 256, 12)` texels of padding.
///   Hard edges and `(part, glass)` changes are chart borders.
/// * UVs and tangents follow the convention in the module docs.
/// Scale that makes a mesh about 100 units across for xatlas.
fn uv_scale(pos: &[[f32; 3]]) -> f32 {
    let (lo, hi) = pos.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
        ([lo[0].min(p[0]), lo[1].min(p[1]), lo[2].min(p[2])], [hi[0].max(p[0]), hi[1].max(p[1]), hi[2].max(p[2])])
    });
    100.0 / (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-9)
}

/// Smallest triangle area, in model units, that the UV unwrap keeps.
pub fn uv_min_area(pos: &[[f32; 3]]) -> f32 {
    f32::EPSILON / uv_scale(pos).powi(2)
}

pub fn build_game_mesh(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    tri_parts: &[i32],
    tri_glass: &[bool],
    split_angle_deg: f32,
    tex_size: u32,
) -> Result<GameMesh> {
    ensure!(tri_parts.len() == tris.len(), "tri_parts has {} entries for {} triangles", tri_parts.len(), tris.len());
    ensure!(tri_glass.len() == tris.len(), "tri_glass has {} entries for {} triangles", tri_glass.len(), tris.len());
    ensure!(tex_size >= 16, "texture size {tex_size} is too small");
    let nv = verts.len();
    let mut labels: Vec<(i32, bool)> = tri_parts.iter().copied().zip(tri_glass.iter().copied()).collect();
    labels.sort_unstable();
    labels.dedup();

    // Drop triangles with bad indices or zero area.
    let pos64: Vec<V3> = verts.iter().map(|&p| to64(p)).collect();
    let mut src_tris = Vec::with_capacity(tris.len());
    let mut src_label = Vec::with_capacity(tris.len());
    let mut fn_raw: Vec<V3> = Vec::with_capacity(tris.len());
    for (t, tri) in tris.iter().enumerate() {
        ensure!(tri.iter().all(|&i| (i as usize) < nv), "triangle {t} has a vertex index out of range");
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            continue;
        }
        let c = cross(sub(pos64[tri[1] as usize], pos64[tri[0] as usize]), sub(pos64[tri[2] as usize], pos64[tri[0] as usize]));
        if !(len(c) > 0.0 && len(c).is_finite()) {
            continue;
        }
        src_tris.push(*tri);
        src_label.push(labels.binary_search(&(tri_parts[t], tri_glass[t])).unwrap() as u32);
        fn_raw.push(c);
    }
    ensure!(!src_tris.is_empty(), "the mesh has no triangles with area");
    let nt = src_tris.len();

    // ---- Step 1: hard-edge normal splitting --------------------------------------------------
    let mut vstart = vec![0u32; nv + 1];
    for tri in &src_tris {
        for &v in tri {
            vstart[v as usize + 1] += 1;
        }
    }
    for v in 0..nv {
        vstart[v + 1] += vstart[v];
    }
    let mut vfaces = vec![0u32; vstart[nv] as usize];
    let mut fill = vstart.clone();
    for (t, tri) in src_tris.iter().enumerate() {
        for &v in tri {
            vfaces[fill[v as usize] as usize] = t as u32;
            fill[v as usize] += 1;
        }
    }
    let cos_split = (split_angle_deg as f64).to_radians().cos();
    let fu: Vec<V3> = fn_raw.iter().map(|&c| unit(c)).collect();
    let mut s_pos: Vec<[f32; 3]> = Vec::with_capacity(nv);
    let mut s_nrm: Vec<[f32; 3]> = Vec::with_capacity(nv);
    let mut corner = vec![0u32; nt * 3];
    let mut parent: Vec<usize> = Vec::new();
    let mut group_of: Vec<u32> = Vec::new();
    let mut acc: Vec<V3> = Vec::new();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for v in 0..nv {
        let fan = &vfaces[vstart[v] as usize..vstart[v + 1] as usize];
        if fan.is_empty() {
            continue;
        }
        let k = fan.len();
        parent.clear();
        parent.extend(0..k);
        for i in 0..k {
            let fi = fan[i] as usize;
            for j in i + 1..k {
                let fj = fan[j] as usize;
                if src_label[fi] != src_label[fj] || dot(fu[fi], fu[fj]) < cos_split {
                    continue;
                }
                let ti = src_tris[fi];
                let shares_edge = src_tris[fj].iter().any(|&x| x as usize != v && ti.contains(&x));
                if shares_edge {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[ri] = rj;
                    }
                }
            }
        }
        group_of.clear();
        group_of.resize(k, u32::MAX);
        acc.clear();
        for i in 0..k {
            let r = find(&mut parent, i);
            if group_of[r] == u32::MAX {
                group_of[r] = acc.len() as u32;
                acc.push([0.0; 3]);
            }
            let g = group_of[r] as usize;
            acc[g] = add(acc[g], fn_raw[fan[i] as usize]);
        }
        let base = s_pos.len() as u32;
        for (g, n) in acc.iter().enumerate() {
            let mut n = unit(*n);
            if len(n) == 0.0 {
                // Opposite faces cancelled out; use the first face of the group.
                let i = (0..k).find(|&i| group_of[find(&mut parent, i)] == g as u32).unwrap();
                n = fu[fan[i] as usize];
            }
            s_pos.push(verts[v]);
            s_nrm.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
        for i in 0..k {
            let f = fan[i] as usize;
            let slot = src_tris[f].iter().position(|&x| x as usize == v).unwrap();
            corner[f * 3 + slot] = base + group_of[find(&mut parent, i)];
        }
    }
    let s_tris: Vec<[u32; 3]> = corner.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

    // ---- Step 2: xatlas UV unwrap ------------------------------------------------------------
    // xatlas ignores faces with an area under FLT_EPSILON in its own units. Models are in metres,
    // so scale them to about 100 units across, or every triangle under ~0.5 mm would be dropped.
    let k = uv_scale(&s_pos);
    let flat_pos: Vec<f32> = s_pos.iter().flatten().map(|v| v * k).collect();
    let flat_nrm: Vec<f32> = s_nrm.iter().flatten().copied().collect();
    let flat_idx: Vec<u32> = s_tris.iter().flatten().copied().collect();
    let decl = xatlas_rs_v2::MeshDecl {
        vertex_position_data: xatlas_rs_v2::MeshData::Contiguous(&flat_pos),
        vertex_normal_data: Some(xatlas_rs_v2::MeshData::Contiguous(&flat_nrm)),
        index_data: Some(xatlas_rs_v2::IndexData::U32(&flat_idx)),
        face_material_data: Some(&src_label),
        face_count: nt as u32,
        ..Default::default()
    };
    let mut atlas = xatlas_rs_v2::Xatlas::new();
    if let Err(e) = atlas.add_mesh(&decl) {
        bail!("xatlas rejected the mesh: {e:?}");
    }
    let chart_opts = xatlas_rs_v2::ChartOptions { normal_seam_weight: 2000.0, ..Default::default() };
    let pad_px = (tex_size / 256).clamp(2, 16);
    let pack = |tpu: f32| xatlas_rs_v2::PackOptions {
        padding: pad_px,
        texels_per_unit: tpu,
        resolution: tex_size,
        bilinear: true,
        ..Default::default()
    };
    // Single-pass chart generation + pack (fast!). Only repack once if xatlas returned >1 atlas.
    let tg = std::time::Instant::now();
    atlas.compute_charts(&chart_opts);
    let prof = std::env::var("FORGE_PROFILE").is_ok();
    if prof { eprintln!("[prof] xatlas charts {:.2}s", tg.elapsed().as_secs_f64()); }
    let tg = std::time::Instant::now();
    atlas.pack_charts(&pack(0.0));
    if prof { eprintln!("[prof] xatlas pack {:.2}s, {} atlases", tg.elapsed().as_secs_f64(), atlas.atlas_count()); }
    if atlas.atlas_count() > 1 {
        let mut tpu = atlas.texels_per_unit();
        for _ in 0..8 {
            tpu *= 0.85 / (atlas.atlas_count() as f32).sqrt();
            let tp = std::time::Instant::now();
            atlas.pack_charts(&pack(tpu));
            if prof { eprintln!("[prof] xatlas repack {:.2}s, {} atlases", tp.elapsed().as_secs_f64(), atlas.atlas_count()); }
            if atlas.atlas_count() <= 1 {
                break;
            }
        }
    }
    ensure!(atlas.atlas_count() == 1, "xatlas did not pack into 1 atlas (got {})", atlas.atlas_count());
    let (aw, ah) = (atlas.width().max(1) as f32, atlas.height().max(1) as f32);
    let meshes = atlas.meshes();
    let om = &meshes[0];
    ensure!(om.index_array.len() == nt * 3, "xatlas returned {} indices for {} triangles", om.index_array.len(), nt);
    let mut u_pos = Vec::with_capacity(om.vertex_array.len());
    let mut u_nrm = Vec::with_capacity(om.vertex_array.len());
    let mut u_uv = Vec::with_capacity(om.vertex_array.len());
    let mut u_ok = Vec::with_capacity(om.vertex_array.len());
    for v in &om.vertex_array {
        let x = v.xref as usize;
        u_pos.push(s_pos[x]);
        u_nrm.push(s_nrm[x]);
        u_uv.push([(v.uv[0] / aw).clamp(0.0, 1.0), (v.uv[1] / ah).clamp(0.0, 1.0)]);
        u_ok.push(v.atlas_index >= 0);
    }
    let mut u_tris = Vec::with_capacity(nt);
    let mut u_label = Vec::with_capacity(nt);
    for (f, c) in om.index_array.chunks_exact(3).enumerate() {
        if c.iter().all(|&i| u_ok[i as usize]) {
            u_tris.push([c[0], c[1], c[2]]);
            u_label.push(src_label[f]);
        }
    }
    if std::env::var("FORGE_PROFILE").is_ok() {
        let bad_v = u_ok.iter().filter(|&&o| !o).count();
        eprintln!("[prof] xatlas: {} of {} triangles kept, {} vertices without an atlas, {} charts", u_tris.len(), nt, bad_v, om.chart_array.len());
    }
    drop(meshes);
    drop(atlas);
    ensure!(!u_tris.is_empty(), "xatlas could not unwrap any triangle");

    // ---- Step 3: MikkTSpace tangents ---------------------------------------------------------
    let mut geo = MikkGeo { pos: &u_pos, nrm: &u_nrm, uv: &u_uv, tris: &u_tris, out: vec![[0.0; 4]; u_tris.len() * 3] };
    ensure!(mikktspace::generate_tangents(&mut geo), "MikkTSpace could not generate tangents");
    let corner_tan = geo.out;

    // Split a vertex only where its corners got different tangents.
    let mut out = GameMesh {
        pos: Vec::with_capacity(u_pos.len()),
        nrm: Vec::with_capacity(u_pos.len()),
        tan: Vec::with_capacity(u_pos.len()),
        uv: Vec::with_capacity(u_pos.len()),
        tris: Vec::with_capacity(u_tris.len()),
        tri_parts: Vec::with_capacity(u_tris.len()),
        tri_glass: Vec::with_capacity(u_tris.len()),
    };
    let mut first: Vec<u32> = vec![u32::MAX; u_pos.len()];
    let mut extra: HashMap<(u32, [u32; 4]), u32> = HashMap::new();
    for (f, tri) in u_tris.iter().enumerate() {
        let mut o = [0u32; 3];
        for k in 0..3 {
            let v = tri[k] as usize;
            let mut t = corner_tan[f * 3 + k];
            let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            t = if l > 1e-6 && t.iter().all(|x| x.is_finite()) {
                [t[0] / l, t[1] / l, t[2] / l, if t[3] < 0.0 { -1.0 } else { 1.0 }]
            } else {
                fallback_tangent(u_nrm[v])
            };
            let fv = first[v];
            o[k] = if fv == u32::MAX {
                first[v] = out.pos.len() as u32;
                out.pos.push(u_pos[v]);
                out.nrm.push(u_nrm[v]);
                out.uv.push(u_uv[v]);
                out.tan.push(t);
                first[v]
            } else if out.tan[fv as usize] == t {
                fv
            } else {
                *extra.entry((v as u32, t.map(f32::to_bits))).or_insert_with(|| {
                    out.pos.push(u_pos[v]);
                    out.nrm.push(u_nrm[v]);
                    out.uv.push(u_uv[v]);
                    out.tan.push(t);
                    (out.pos.len() - 1) as u32
                })
            };
        }
        out.tris.push(o);
        let (p, g) = labels[u_label[f] as usize];
        out.tri_parts.push(p);
        out.tri_glass.push(g);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Quad-dominant conversion
// ---------------------------------------------------------------------------------------------

/// Pairs triangles of `mesh` into convex quads for a clean Blender handoff.
///
/// Vertices that are bit-identical in position, normal and UV are welded first (`GameMesh` also
/// splits vertices where only the MikkTSpace tangent differs, and quads do not carry tangents).
/// Two triangles merge only when they:
/// * share an edge with the same two welded vertices, used in opposite directions, by no other
///   triangle (so UV seams and hard edges, which have split vertices, never merge),
/// * have the same `(part, glass)`,
/// * have face normals within `max_dihedral_deg`,
/// * form a strictly convex quad with every corner between 15° and 165°.
///
/// Candidates are taken greedily by a regularity score (planarity, right corners, equal
/// opposite edges). Quads keep the winding of their source triangles.
pub fn triangles_to_quads(mesh: &GameMesh, max_dihedral_deg: f32) -> QuadMesh {
    // Weld tangent-only splits.
    let mut weld: HashMap<([u32; 3], [u32; 3], [u32; 2]), u32> = HashMap::with_capacity(mesh.pos.len());
    let (mut pos, mut nrm, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    let map: Vec<u32> = (0..mesh.pos.len())
        .map(|v| {
            let key = (mesh.pos[v].map(f32::to_bits), mesh.nrm[v].map(f32::to_bits), mesh.uv[v].map(f32::to_bits));
            *weld.entry(key).or_insert_with(|| {
                pos.push(mesh.pos[v]);
                nrm.push(mesh.nrm[v]);
                uv.push(mesh.uv[v]);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    drop(weld);
    let tris: Vec<[u32; 3]> = mesh.tris.iter().map(|t| t.map(|v| map[v as usize])).collect();
    let nt = tris.len();
    let p64: Vec<V3> = pos.iter().map(|&p| to64(p)).collect();
    let fnrm: Vec<V3> = tris
        .iter()
        .map(|t| unit(cross(sub(p64[t[1] as usize], p64[t[0] as usize]), sub(p64[t[2] as usize], p64[t[0] as usize]))))
        .collect();

    // Undirected edge -> (triangle, slot of the edge start); sorted so equal edges are adjacent.
    let mut edges: Vec<(u32, u32, u32, u8)> = Vec::with_capacity(nt * 3);
    for (t, tri) in tris.iter().enumerate() {
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] || len(fnrm[t]) == 0.0 {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            edges.push((a.min(b), a.max(b), t as u32, k as u8));
        }
    }
    edges.par_sort_unstable();

    let cos_max = (max_dihedral_deg as f64).to_radians().cos();
    let (cos_lo, cos_hi) = (165f64.to_radians().cos(), 15f64.to_radians().cos());
    let mut cands: Vec<(f64, u32, u32, [u32; 4])> = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 && edges[j].1 == edges[i].1 {
            j += 1;
        }
        if j - i == 2 {
            let (_, _, t0, k0) = edges[i];
            let (_, _, t1, k1) = edges[i + 1];
            let (a0, a1) = (&tris[t0 as usize], &tris[t1 as usize]);
            let (p, q, r0) = (a0[k0 as usize], a0[(k0 as usize + 1) % 3], a0[(k0 as usize + 2) % 3]);
            let opposite = a1[k1 as usize] == q && a1[(k1 as usize + 1) % 3] == p;
            let same_label = mesh.tri_parts[t0 as usize] == mesh.tri_parts[t1 as usize]
                && mesh.tri_glass[t0 as usize] == mesh.tri_glass[t1 as usize];
            let (n0, n1) = (fnrm[t0 as usize], fnrm[t1 as usize]);
            let planar = dot(n0, n1);
            if opposite && same_label && planar >= cos_max {
                let r1 = a1[(k1 as usize + 2) % 3];
                // Boundary after removing p-q: p -> r1 -> q -> r0 (winding of t0 and t1).
                let quad = [p, r1, q, r0];
                let n = unit(add(n0, n1));
                let c: Vec<V3> = quad
                    .iter()
                    .map(|&v| {
                        let x = p64[v as usize];
                        sub(x, scale(n, dot(x, n)))
                    })
                    .collect();
                let mut ok = len(n) > 0.0;
                let mut ortho = 0.0;
                for k in 0..4 {
                    let (prev, cur, next) = (c[(k + 3) % 4], c[k], c[(k + 1) % 4]);
                    let (ea, eb) = (sub(prev, cur), sub(next, cur));
                    let (la, lb) = (len(ea), len(eb));
                    if la == 0.0 || lb == 0.0 || dot(cross(sub(cur, prev), eb), n) <= 0.0 {
                        ok = false;
                        break;
                    }
                    let cs = dot(ea, eb) / (la * lb);
                    if !(cos_lo..=cos_hi).contains(&cs) {
                        ok = false;
                        break;
                    }
                    ortho += cs.abs();
                }
                if ok {
                    let e: Vec<f64> = (0..4).map(|k| len(sub(c[(k + 1) % 4], c[k]))).collect();
                    let aspect = 0.5 * (e[0].min(e[2]) / e[0].max(e[2]) + e[1].min(e[3]) / e[1].max(e[3]));
                    let score = 0.3 * planar + 0.4 * (1.0 - ortho / 4.0) + 0.3 * aspect;
                    cands.push((score, t0.min(t1), t0.max(t1), quad));
                }
            }
        }
        i = j;
    }
    cands.par_sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then((a.1, a.2).cmp(&(b.1, b.2))));

    // Greedy pairing; a quad is emitted at the slot of its lower triangle.
    let mut quad_at: Vec<Option<[u32; 4]>> = vec![None; nt];
    let mut used = vec![false; nt];
    for &(_, ta, tb, quad) in &cands {
        if used[ta as usize] || used[tb as usize] {
            continue;
        }
        used[ta as usize] = true;
        used[tb as usize] = true;
        quad_at[ta as usize] = Some(quad);
    }
    let mut out = QuadMesh {
        pos,
        nrm,
        uv,
        faces: Vec::with_capacity(nt),
        face_parts: Vec::with_capacity(nt),
        face_glass: Vec::with_capacity(nt),
        quad_count: 0,
        tri_count: 0,
    };
    for t in 0..nt {
        let face = match quad_at[t] {
            Some(q) => {
                out.quad_count += 1;
                PolyFace::Quad(q)
            }
            None if used[t] => continue,
            None => {
                out.tri_count += 1;
                PolyFace::Tri(tris[t])
            }
        };
        out.faces.push(face);
        out.face_parts.push(mesh.tri_parts[t]);
        out.face_glass.push(mesh.tri_glass[t]);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::time::Instant;

    pub(crate) struct Builder {
        pub verts: Vec<[f32; 3]>,
        pub tris: Vec<[u32; 3]>,
        pub parts: Vec<i32>,
        pub glass: Vec<bool>,
    }

    impl Builder {
        pub fn new() -> Self {
            Self { verts: vec![], tris: vec![], parts: vec![], glass: vec![] }
        }

        /// UV sphere of radius `r`; triangles wholly above z = `glass_z` are glass.
        pub fn sphere(&mut self, r: f32, rings: u32, segs: u32, part: i32, glass_z: f32) {
            let base = self.verts.len() as u32;
            self.verts.push([0.0, 0.0, r]);
            for i in 1..rings {
                let th = std::f32::consts::PI * i as f32 / rings as f32;
                for j in 0..segs {
                    let ph = std::f32::consts::TAU * j as f32 / segs as f32;
                    self.verts.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
                }
            }
            self.verts.push([0.0, 0.0, -r]);
            let south = self.verts.len() as u32 - 1;
            let ring = |i: u32, j: u32| base + 1 + (i - 1) * segs + (j % segs);
            let push = |s: &mut Self, t: [u32; 3]| {
                let zmin = t.iter().map(|&v| s.verts[v as usize][2]).fold(f32::MAX, f32::min);
                s.tris.push(t);
                s.parts.push(part);
                s.glass.push(zmin > glass_z);
            };
            for j in 0..segs {
                push(self, [base, ring(1, j), ring(1, j + 1)]);
                push(self, [south, ring(rings - 1, j + 1), ring(rings - 1, j)]);
            }
            for i in 1..rings - 1 {
                for j in 0..segs {
                    let (a, b, c, d) = (ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1));
                    push(self, [a, c, b]);
                    push(self, [b, c, d]);
                }
            }
        }

        /// Capped cylinder along x from x0 to x1, radius r, centred at (y, z) = c.
        pub fn bar(&mut self, r: f32, x0: f32, x1: f32, c: [f32; 2], sides: u32, rings: u32, part: i32) {
            let base = self.verts.len() as u32;
            for i in 0..=rings {
                let x = x0 + (x1 - x0) * i as f32 / rings as f32;
                for j in 0..sides {
                    let a = std::f32::consts::TAU * j as f32 / sides as f32;
                    self.verts.push([x, c[0] + r * a.cos(), c[1] + r * a.sin()]);
                }
            }
            let v = |i: u32, j: u32| base + i * sides + (j % sides);
            let c0 = self.verts.len() as u32;
            self.verts.push([x0, c[0], c[1]]);
            let c1 = self.verts.len() as u32;
            self.verts.push([x1, c[0], c[1]]);
            let push = |s: &mut Self, t: [u32; 3]| {
                s.tris.push(t);
                s.parts.push(part);
                s.glass.push(false);
            };
            for i in 0..rings {
                for j in 0..sides {
                    push(self, [v(i, j), v(i, j + 1), v(i + 1, j)]);
                    push(self, [v(i, j + 1), v(i + 1, j + 1), v(i + 1, j)]);
                }
            }
            for j in 0..sides {
                push(self, [c0, v(0, j + 1), v(0, j)]);
                push(self, [c1, v(rings, j), v(rings, j + 1)]);
            }
        }

        pub fn dense(self) -> DenseMesh {
            DenseMesh { verts: self.verts, tris: self.tris, tri_parts: self.parts, tri_glass: self.glass, cell: 0.004 }
        }
    }

    const R: f32 = 0.5;
    const BAR_R: f32 = 0.002;
    const GLASS_Z: f32 = 0.3;

    /// Big sphere (part 0, glass cap above z = 0.3) plus a 4 mm guard bar (part 1).
    pub(crate) fn scene(rings: u32, segs: u32) -> DenseMesh {
        let mut b = Builder::new();
        b.sphere(R, rings, segs, 0, GLASS_Z);
        b.bar(BAR_R, -0.15, 0.15, [0.0, 0.6], 16, 120, 1);
        b.dense()
    }

    fn edge_counts(tris: &[[u32; 3]]) -> HashMap<(u32, u32), u32> {
        let mut m = HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (i, j) = (t[k], t[(k + 1) % 3]);
                *m.entry((i.min(j), i.max(j))).or_insert(0) += 1;
            }
        }
        m
    }

    fn bar_min_centroid_radius(v: &[[f32; 3]], t: &[[u32; 3]], p: &[i32]) -> (f32, f32, f32, usize) {
        let mut min_r = f32::MAX;
        let (mut xmin, mut xmax) = (f32::MAX, f32::MIN);
        let mut n = 0;
        for (tri, &part) in t.iter().zip(p) {
            if part != 1 {
                continue;
            }
            n += 1;
            let c: Vec<f32> = (0..3).map(|k| tri.iter().map(|&i| v[i as usize][k]).sum::<f32>() / 3.0).collect();
            for &i in tri {
                xmin = xmin.min(v[i as usize][0]);
                xmax = xmax.max(v[i as usize][0]);
            }
            // Skip cap triangles (they touch the axis).
            if (c[0].abs() - 0.15).abs() < 1e-4 {
                continue;
            }
            min_r = min_r.min(((c[1] - 0.0).powi(2) + (c[2] - 0.6).powi(2)).sqrt());
        }
        (min_r, xmin, xmax, n)
    }

    #[test]
    fn decimation_keeps_bar_shape_and_borders() {
        let mesh = scene(120, 160);
        let dense_tris = mesh.tris.len();
        let target = 1500;
        let (v, t, p, g) = decimate_part_preserving(&mesh, target);
        assert!(t.len() <= target, "{} triangles for target {target}", t.len());
        assert!(t.len() > target * 9 / 10, "stopped early at {} triangles", t.len());
        assert_eq!(t.len(), p.len());
        assert_eq!(t.len(), g.len());
        assert!(dense_tris > 10 * t.len());

        // Closed, manifold output.
        for (_, c) in edge_counts(&t) {
            assert_eq!(c, 2, "edge is not shared by exactly two triangles");
        }
        // No degenerate triangles; every vertex used.
        let mut used = vec![false; v.len()];
        for tri in &t {
            let a = to64(v[tri[0] as usize]);
            let c = cross(sub(to64(v[tri[1] as usize]), a), sub(to64(v[tri[2] as usize]), a));
            assert!(len(c) > 0.0);
            for &i in tri {
                used[i as usize] = true;
            }
        }
        assert!(used.iter().all(|&u| u));

        // Sphere stays on its surface.
        for (tri, &part) in t.iter().zip(&p) {
            if part == 0 {
                for &i in tri {
                    let r = len(to64(v[i as usize]));
                    assert!((r - R as f64).abs() < 0.01 * R as f64, "sphere vertex at radius {r}");
                }
            }
        }

        // Guard bar keeps its round cross-section along its whole length.
        let (min_r, xmin, xmax, n) = bar_min_centroid_radius(&v, &t, &p);
        assert!(n >= 40, "bar has only {n} triangles");
        assert!(min_r > 0.95 * BAR_R, "bar cross-section collapsed: centroid radius {min_r}");
        assert!(xmin < -0.149 && xmax > 0.149, "bar length lost: {xmin}..{xmax}");

        // Glass border stays on its original latitude ring.
        let ring_z = {
            // The dense ring between glass and non-glass triangles.
            let mut zs: Vec<f32> = Vec::new();
            let mut lab: HashMap<u32, (bool, bool)> = HashMap::new();
            for (tri, &gl) in mesh.tris.iter().zip(&mesh.tri_glass) {
                for &i in tri {
                    let e = lab.entry(i).or_insert((false, false));
                    if gl { e.0 = true } else { e.1 = true }
                }
            }
            for (i, (a, b)) in lab {
                if a && b {
                    zs.push(mesh.verts[i as usize][2]);
                }
            }
            let z0 = zs[0];
            assert!(zs.iter().all(|z| (z - z0).abs() < 1e-5));
            z0
        };
        let mut lab = vec![(false, false); v.len()];
        for (tri, &gl) in t.iter().zip(&g) {
            for &i in tri {
                if gl { lab[i as usize].0 = true } else { lab[i as usize].1 = true }
            }
        }
        let mut n_border = 0;
        for (i, &(a, b)) in lab.iter().enumerate() {
            if a && b {
                n_border += 1;
                let z = v[i][2];
                assert!((z - ring_z).abs() < 0.002, "glass border vertex moved off its ring: z = {z}, ring {ring_z}");
            }
        }
        assert!(n_border >= 12, "glass border has only {n_border} vertices");
        assert!(g.iter().any(|&x| x) && g.iter().any(|&x| !x));
    }

    #[test]
    fn open_border_and_non_manifold_edge_hold() {
        // Curved open patch z = 0.2 (x^2 + y^2) over [-1, 1]^2, plus a fin on one interior edge.
        let mut b = Builder::new();
        let n = 60u32;
        let surf = |x: f32, y: f32| 0.2 * (x * x + y * y);
        for i in 0..=n {
            for j in 0..=n {
                let (x, y) = (2.0 * i as f32 / n as f32 - 1.0, 2.0 * j as f32 / n as f32 - 1.0);
                b.verts.push([x, y, surf(x, y)]);
            }
        }
        let id = |i: u32, j: u32| i * (n + 1) + j;
        for i in 0..n {
            for j in 0..n {
                for t in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                    b.tris.push(t);
                    b.parts.push(0);
                    b.glass.push(false);
                }
            }
        }
        let (fa, fb) = (id(20, 20), id(21, 21));
        let apex = b.verts.len() as u32;
        b.verts.push([-0.3, -0.3, 0.5]);
        b.tris.push([fa, fb, apex]);
        b.parts.push(0);
        b.glass.push(false);
        let (pa, pb) = (b.verts[fa as usize], b.verts[fb as usize]);
        let mesh = b.dense();

        let (v, t, _, _) = decimate_part_preserving(&mesh, 200);
        assert!(t.len() <= 200, "{} triangles", t.len());
        assert!(v.iter().flatten().all(|x| x.is_finite()));
        assert!(v.contains(&pa) && v.contains(&pb), "non-manifold edge vertices moved");
        for p in &v {
            assert!(p[0].abs() <= 1.0 + 1e-5 && p[1].abs() <= 1.0 + 1e-5, "vertex left the outline: {p:?}");
        }
        let mut rim = 0;
        for (&(i, j), &c) in edge_counts(&t).iter() {
            if c != 1 {
                continue;
            }
            for k in [i, j] {
                let p = v[k as usize];
                if p == [-0.3, -0.3, 0.5] || p == pa || p == pb {
                    continue;
                }
                rim += 1;
                assert!((p[0].abs().max(p[1].abs()) - 1.0).abs() < 1e-4, "rim vertex moved inside: {p:?}");
                assert!((p[2] - surf(p[0], p[1])).abs() < 5e-3, "rim vertex left the surface: {p:?}");
            }
        }
        assert!(rim >= 8);
        for c in [[-1.0f32, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]] {
            assert!(v.iter().any(|p| (p[0] - c[0]).abs() < 1e-5 && (p[1] - c[1]).abs() < 1e-5), "corner {c:?} lost");
        }
    }

    #[test]
    fn crease_edges_stay_sharp() {
        // A finely tessellated cube decimated hard must keep its 8 corners and flat faces.
        let mut b = Builder::new();
        let n = 24u32;
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        let mut index: HashMap<[i32; 3], u32> = HashMap::new();
        for (nrm, u, w) in faces {
            let mut id = |i: u32, j: u32, b: &mut Builder| {
                let s = |k: usize| nrm[k] * n as f32 + (2.0 * i as f32 - n as f32) * u[k] + (2.0 * j as f32 - n as f32) * w[k];
                let key = [s(0) as i32, s(1) as i32, s(2) as i32];
                *index.entry(key).or_insert_with(|| {
                    b.verts.push([key[0] as f32 / n as f32 * 0.01, key[1] as f32 / n as f32 * 0.01, key[2] as f32 / n as f32 * 0.01]);
                    b.verts.len() as u32 - 1
                })
            };
            for i in 0..n {
                for j in 0..n {
                    let (a, c, d, e) = (id(i, j, &mut b), id(i + 1, j, &mut b), id(i, j + 1, &mut b), id(i + 1, j + 1, &mut b));
                    for t in [[a, c, e], [a, e, d]] {
                        b.tris.push(t);
                        b.parts.push(0);
                        b.glass.push(false);
                    }
                }
            }
        }
        let mesh = b.dense();
        let (v, t, _, _) = decimate_part_preserving(&mesh, 12);
        assert!(t.len() <= 40, "cube kept {} triangles", t.len());
        for p in &v {
            for k in 0..3 {
                let on_face = (0..3).any(|a| (p[a].abs() - 0.01).abs() < 1e-6);
                assert!(on_face && p[k].abs() <= 0.01 + 1e-6, "cube vertex moved off the surface: {p:?}");
            }
        }
        let corners = v.iter().filter(|p| p.iter().all(|c| (c.abs() - 0.01).abs() < 1e-6)).count();
        assert_eq!(corners, 8);
    }

    #[test]
    fn game_mesh_normals_uvs_and_tangents() {
        let mesh = scene(40, 48);
        let (v, t, p, g) = decimate_part_preserving(&mesh, 2500);
        let gm = build_game_mesh(&v, &t, &p, &g, 40.0, 1024).unwrap();
        assert_eq!(gm.tris.len(), gm.tri_parts.len());
        assert_eq!(gm.tris.len(), gm.tri_glass.len());
        assert!(gm.tris.len() >= t.len() * 99 / 100, "lost triangles in unwrap: {} of {}", gm.tris.len(), t.len());
        let n = gm.pos.len();
        assert!(gm.nrm.len() == n && gm.tan.len() == n && gm.uv.len() == n);
        assert!(gm.tri_glass.iter().any(|&x| x) && gm.tri_parts.contains(&1));

        let mut agree = 0usize;
        let mut total = 0usize;
        for i in 0..n {
            let nn = to64(gm.nrm[i]);
            assert!((len(nn) - 1.0).abs() < 1e-4);
            let tt = [gm.tan[i][0] as f64, gm.tan[i][1] as f64, gm.tan[i][2] as f64];
            assert!(gm.tan[i].iter().all(|x| x.is_finite()));
            assert!((len(tt) - 1.0).abs() < 1e-4);
            assert!(gm.tan[i][3] == 1.0 || gm.tan[i][3] == -1.0);
            assert!(dot(nn, tt).abs() < 1e-2, "tangent not perpendicular to normal");
            assert!(gm.uv[i].iter().all(|&x| (0.0..=1.0).contains(&x)));
        }
        // Convention: T follows +u, and cross(N, T) * w follows +v (OpenGL v, image up).
        for tri in &gm.tris {
            let [a, b, c] = tri.map(|i| i as usize);
            let (p0, p1, p2) = (to64(gm.pos[a]), to64(gm.pos[b]), to64(gm.pos[c]));
            let (e1, e2) = (sub(p1, p0), sub(p2, p0));
            let (du1, dv1) = ((gm.uv[b][0] - gm.uv[a][0]) as f64, (gm.uv[b][1] - gm.uv[a][1]) as f64);
            let (du2, dv2) = ((gm.uv[c][0] - gm.uv[a][0]) as f64, (gm.uv[c][1] - gm.uv[a][1]) as f64);
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-12 {
                continue;
            }
            let dpdu = scale(sub(scale(e1, dv2), scale(e2, dv1)), 1.0 / det);
            let dpdv = scale(sub(scale(e2, du1), scale(e1, du2)), 1.0 / det);
            for &i in &[a, b, c] {
                let nn = to64(gm.nrm[i]);
                let tt = [gm.tan[i][0] as f64, gm.tan[i][1] as f64, gm.tan[i][2] as f64];
                let bb = scale(cross(nn, tt), gm.tan[i][3] as f64);
                total += 1;
                if dot(tt, dpdu) > 0.0 && dot(bb, dpdv) > 0.0 {
                    agree += 1;
                }
            }
        }
        assert!(agree as f64 > 0.99 * total as f64, "tangent basis disagrees with UV gradients: {agree} / {total}");
    }

    #[test]
    fn hard_edges_split_exactly() {
        // Unit cube, 12 triangles: every corner splits into 3 exact axis normals.
        let p: Vec<[f32; 3]> = (0..8).map(|i| [(i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32]).collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut t = Vec::new();
        for q in quads {
            t.push([q[0], q[1], q[2]]);
            t.push([q[0], q[2], q[3]]);
        }
        let gm = build_game_mesh(&p, &t, &[3; 12], &[false; 12], 40.0, 256).unwrap();
        assert!(gm.pos.len() >= 24);
        for (tri, _) in gm.tris.iter().zip(0..) {
            let n0 = gm.nrm[tri[0] as usize];
            for &i in tri {
                assert_eq!(gm.nrm[i as usize], n0);
            }
            assert_eq!(n0.iter().filter(|c| c.abs() == 1.0).count(), 1, "normal {n0:?} is not an exact axis");
        }
        assert!(gm.tri_parts.iter().all(|&x| x == 3));
    }

    /// Cube-sphere with `n` x `n` quads per face: valence 4-6, like a dual-contoured surface.
    fn cube_sphere(b: &mut Builder, r: f32, n: u32, part: i32) {
        let mut index: HashMap<[i32; 3], u32> = HashMap::new();
        let faces: [([i32; 3], [i32; 3], [i32; 3]); 6] = [
            ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
            ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
            ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
            ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
            ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
            ([0, 0, -1], [0, 1, 0], [1, 0, 0]),
        ];
        let m = n as i32;
        for (nn, u, w) in faces {
            let mut id = |i: i32, j: i32, b: &mut Builder| {
                let key: [i32; 3] = std::array::from_fn(|k| nn[k] * m + (2 * i - m) * u[k] + (2 * j - m) * w[k]);
                *index.entry(key).or_insert_with(|| {
                    let p = unit(key.map(|x| x as f64));
                    b.verts.push([r * p[0] as f32, r * p[1] as f32, r * p[2] as f32]);
                    b.verts.len() as u32 - 1
                })
            };
            for i in 0..m {
                for j in 0..m {
                    let (a, c, d, e) = (id(i, j, b), id(i + 1, j, b), id(i, j + 1, b), id(i + 1, j + 1, b));
                    for t in [[a, c, e], [a, e, d]] {
                        b.tris.push(t);
                        b.parts.push(part);
                        b.glass.push(false);
                    }
                }
            }
        }
    }

    fn time_decimation(n: u32) {
        let mut b = Builder::new();
        cube_sphere(&mut b, 0.5, n, 0);
        b.bar(0.002, -0.15, 0.15, [0.0, 0.6], 16, 120, 1);
        let mesh = b.dense();
        let n = mesh.tris.len();
        let t0 = Instant::now();
        let (_, t, _, _) = decimate_part_preserving(&mesh, 40_000);
        let dt = t0.elapsed().as_secs_f64();
        println!("decimated {n} -> {} triangles in {dt:.3} s", t.len());
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn decimation_speed_2m() {
        time_decimation(408);
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn decimation_speed_4m() {
        time_decimation(577);
    }

    #[test]
    #[ignore = "timing; run with --release -- --ignored --nocapture"]
    fn decimation_speed_8m() {
        time_decimation(816);
    }
}
