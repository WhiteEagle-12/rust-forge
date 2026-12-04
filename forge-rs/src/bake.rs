//! GPU UV Rasterization + Analytic SDF PBR Texture Baking + GPU Jump-Flooding Dilation.
//!
//! Bakes directly from the analytic SDF (not from the dense mesh), preserving micro-detail
//! finer than any mesh cell. Uses MikkTSpace tangents, and fills texels around each chart from the chart itself.

use crate::gl_raw::*;
use crate::gpu::{GpuEngine, LoadedModel};
use crate::mesh_types::{BakedMaps, GameMesh};
use anyhow::{bail, Result};
use glam::Vec3;
use rayon::prelude::*;
use std::ffi::c_void;

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn norm_u8(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Rasterize `mesh` into UV space and bake PBR maps from the SDF.
pub fn bake_game_maps(
    eng: &mut GpuEngine,
    model: &LoadedModel,
    mesh: &GameMesh,
    tex_size: u32,
    cell: f32,
    mesh_err: f32,
    bake_ao: f32,
) -> Result<(BakedMaps, f32)> {
    let s = tex_size as usize;
    let npix = s * s;

    // 1. Strict interior triangle UV rasterization on GPU (no broken wireframe pass!)
    let (mut tp, mut tn, mut tt, mask) = {
        let gl = &eng.egl.gl;
        let nv = mesh.pos.len();
        let mut vdata = Vec::<f32>::with_capacity(nv * 12);
        for i in 0..nv {
            vdata.extend_from_slice(&mesh.uv[i]);
            vdata.extend_from_slice(&mesh.pos[i]);
            vdata.extend_from_slice(&mesh.nrm[i]);
            vdata.extend_from_slice(&mesh.tan[i]);
        }
        let idata: Vec<u32> = mesh.tris.iter().flat_map(|t| t.iter().copied()).collect();

        let vbo = gl.new_buffer(vdata.len() * 4, Some(bytemuck::cast_slice(&vdata)));
        let ibo = gl.new_buffer(idata.len() * 4, Some(bytemuck::cast_slice(&idata)));
        let mut vao = 0u32;
        let mut fbo = 0u32;
        let mut tex = [0u32; 3];
        unsafe {
            (gl.CreateVertexArrays)(1, &mut vao);
            (gl.BindVertexArray)(vao);
            (gl.BindBuffer)(GL_ARRAY_BUFFER, vbo);
            (gl.BindBuffer)(GL_ELEMENT_ARRAY_BUFFER, ibo);
            let stride = 12 * 4;
            (gl.EnableVertexAttribArray)(0);
            (gl.VertexAttribPointer)(0, 2, GL_FLOAT, GL_FALSE, stride, 0 as *const c_void);
            (gl.EnableVertexAttribArray)(1);
            (gl.VertexAttribPointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (2 * 4) as *const c_void);
            (gl.EnableVertexAttribArray)(2);
            (gl.VertexAttribPointer)(2, 3, GL_FLOAT, GL_FALSE, stride, (5 * 4) as *const c_void);
            (gl.EnableVertexAttribArray)(3);
            (gl.VertexAttribPointer)(3, 4, GL_FLOAT, GL_FALSE, stride, (8 * 4) as *const c_void);

            (gl.CreateTextures)(GL_TEXTURE_2D, 3, tex.as_mut_ptr());
            for &t in &tex {
                (gl.TextureStorage2D)(t, 1, GL_RGBA32F, tex_size as i32, tex_size as i32);
                (gl.TextureParameteri)(t, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                (gl.TextureParameteri)(t, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            }
            (gl.CreateFramebuffers)(1, &mut fbo);
            (gl.NamedFramebufferTexture)(fbo, GL_COLOR_ATTACHMENT0, tex[0], 0);
            (gl.NamedFramebufferTexture)(fbo, GL_COLOR_ATTACHMENT1, tex[1], 0);
            (gl.NamedFramebufferTexture)(fbo, GL_COLOR_ATTACHMENT2, tex[2], 0);
            let bufs = [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2];
            (gl.NamedFramebufferDrawBuffers)(fbo, 3, bufs.as_ptr());
            let status = (gl.CheckNamedFramebufferStatus)(fbo, GL_FRAMEBUFFER);
            if status != GL_FRAMEBUFFER_COMPLETE {
                bail!("UV raster FBO incomplete: 0x{status:x}");
            }

            (gl.BindFramebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.Viewport)(0, 0, tex_size as i32, tex_size as i32);
            (gl.Disable)(GL_CULL_FACE);
            (gl.Disable)(GL_DEPTH_TEST);
            (gl.Disable)(GL_BLEND);
            (gl.Disable)(GL_SCISSOR_TEST);
            (gl.ClearColor)(0.0, 0.0, 0.0, 0.0);
            (gl.Clear)(GL_COLOR_BUFFER_BIT);

            (gl.UseProgram)(eng.uv_raster_prog);
            (gl.DrawElements)(GL_TRIANGLES, idata.len() as i32, GL_UNSIGNED_INT, std::ptr::null());
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
            (gl.BindVertexArray)(0);
            (gl.MemoryBarrier)(GL_TEXTURE_FETCH_BARRIER_BIT | GL_ALL_BARRIER_BITS);
        }

        let mut tp = vec![[0.0f32; 4]; npix];
        let mut tn = vec![[0.0f32; 4]; npix];
        let mut tt = vec![[0.0f32; 4]; npix];
        unsafe {
            (gl.GetTextureImage)(tex[0], 0, GL_RGBA, GL_FLOAT, (npix * 16) as i32, tp.as_mut_ptr() as *mut c_void);
            (gl.GetTextureImage)(tex[1], 0, GL_RGBA, GL_FLOAT, (npix * 16) as i32, tn.as_mut_ptr() as *mut c_void);
            (gl.GetTextureImage)(tex[2], 0, GL_RGBA, GL_FLOAT, (npix * 16) as i32, tt.as_mut_ptr() as *mut c_void);
            (gl.DeleteFramebuffers)(1, &fbo);
            (gl.DeleteVertexArrays)(1, &vao);
            (gl.DeleteTextures)(3, tex.as_ptr());
        }
        gl.delete_buffer(vbo);
        gl.delete_buffer(ibo);

        let mask: Vec<bool> = tp.iter().map(|v| v[3] > 0.5).collect();
        (tp, tn, tt, mask)
    };

    // 2. Also bake texels that a triangle touches but whose centre lies outside it. Bilinear
    // filtering reads them, and a thin chart may have no texel centre inside at all; without this
    // its colour would come from a neighbouring chart. Each such texel takes the closest point of
    // the closest triangle.
    let mut best = vec![f32::INFINITY; npix];
    for tri in &mesh.tris {
        let q = tri.map(|i| glam::Vec2::from(mesh.uv[i as usize]) * s as f32);
        let lo = q[0].min(q[1]).min(q[2]) - 1.5;
        let hi = q[0].max(q[1]).max(q[2]) + 1.5;
        let (x0, y0) = (lo.x.floor().max(0.0) as usize, lo.y.floor().max(0.0) as usize);
        let (x1, y1) = ((hi.x.ceil() as usize).min(s - 1), (hi.y.ceil() as usize).min(s - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let px = y * s + x;
                if mask[px] {
                    continue;
                }
                let c = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w = closest_bary(c, q);
                let d = (q[0] * w[0] + q[1] * w[1] + q[2] * w[2] - c).length();
                if d < 1.5 && d < best[px] {
                    best[px] = d;
                    let lerp = |a: [f32; 3], b: [f32; 3], cc: [f32; 3]| {
                        Vec3::from(a) * w[0] + Vec3::from(b) * w[1] + Vec3::from(cc) * w[2]
                    };
                    let [i, j, k] = tri.map(|v| v as usize);
                    tp[px] = lerp(mesh.pos[i], mesh.pos[j], mesh.pos[k]).extend(1.0).to_array();
                    tn[px] = lerp(mesh.nrm[i], mesh.nrm[j], mesh.nrm[k]).extend(0.0).to_array();
                    let t3 = lerp(
                        [mesh.tan[i][0], mesh.tan[i][1], mesh.tan[i][2]],
                        [mesh.tan[j][0], mesh.tan[j][1], mesh.tan[j][2]],
                        [mesh.tan[k][0], mesh.tan[k][1], mesh.tan[k][2]],
                    );
                    tt[px] = t3.extend(mesh.tan[i][3]).to_array();
                }
            }
        }
    }
    let mask: Vec<bool> = (0..npix).map(|i| mask[i] || best[i].is_finite()).collect();

    // 3. Fill the empty texels from the nearest baked texel (breadth-first), so mipmaps and
    // filtering at chart borders read the chart's own colours.
    let mut nearest = vec![u32::MAX; npix];
    let mut queue = std::collections::VecDeque::with_capacity(npix);
    for i in 0..npix {
        if mask[i] {
            nearest[i] = i as u32;
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % s, i / s);
        for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
            if nx < s && ny < s && nearest[ny * s + nx] == u32::MAX {
                nearest[ny * s + nx] = nearest[i];
                queue.push_back(ny * s + nx);
            }
        }
    }

    // 4. Gather covered texels only, estimate world-space texel size, and bake on GPU
    let covered_idx: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| if m { Some(i) } else { None })
        .collect();
    if covered_idx.is_empty() {
        bail!("UV rasterization produced 0 covered texels.");
    }

    let surf_area: f32 = mesh
        .tris
        .par_iter()
        .map(|t| {
            let a = Vec3::from(mesh.pos[t[0] as usize]);
            let b = Vec3::from(mesh.pos[t[1] as usize]);
            let c = Vec3::from(mesh.pos[t[2] as usize]);
            0.5 * (b - a).cross(c - a).length()
        })
        .sum();
    let texel_m = (surf_area / (covered_idx.len().max(1) as f32)).sqrt();

    let pts: Vec<[f32; 3]> = covered_idx
        .par_iter()
        .map(|&i| [tp[i][0], tp[i][1], tp[i][2]])
        .collect();

    // Conservative max_move so thin shells (e.g. helmet wall / guard bars) never project onto the far side
    let eps = (0.5 * texel_m).max(2e-5 * model.scale);
    // A coarse mesh sits off the surface by up to its shape error, so the search reaches that far.
    let max_move = (0.65 * cell).max(1.5 * texel_m).max(mesh_err / 3.0);
    let mut baked = eng.bake_points(model, &pts, eps, max_move, true, true);
    // Inside a thin wall, the nearest surface can be the far side. Where the surface found faces
    // against the mesh, search again from outside the mesh and keep the hit that agrees better.
    let nrm = |k: usize| Vec3::new(tn[covered_idx[k]][0], tn[covered_idx[k]][1], tn[covered_idx[k]][2]).normalize_or_zero();
    let wrong: Vec<usize> = (0..pts.len()).filter(|&k| Vec3::from(baked.geom_n[k]).dot(nrm(k)) < 0.0).collect();
    if !wrong.is_empty() {
        let starts: Vec<[f32; 3]> = wrong
            .iter()
            .map(|&k| {
                let p = Vec3::from(pts[k]);
                let moved = (Vec3::from(baked.pos[k]) - p).length();
                (p + nrm(k) * (2.0 * moved + texel_m)).into()
            })
            .collect();
        let again = eng.bake_points(model, &starts, eps, max_move, true, true);
        for (j, &k) in wrong.iter().enumerate() {
            if Vec3::from(again.geom_n[j]).dot(nrm(k)) > Vec3::from(baked.geom_n[k]).dot(nrm(k)) {
                macro_rules! take { ($($f:ident),*) => { $( baked.$f[k] = again.$f[j]; )* } }
                take!(pos, geom_n, shade_n, color, rough, metal, ao, sss, emit, emit_rgb, bump_h, trans, part, coat, coat_rough, sheen, aniso);
            }
        }
        if std::env::var("FORGE_PROFILE").is_ok() {
            eprintln!("[prof] bake: {} of {} texels searched again from outside", wrong.len(), pts.len());
        }
    }

    // 5. Convert covered texels to RGB8 values in parallel (with exact MikkTSpace tangent-space normals!)
    let ncov = covered_idx.len();
    let mut cov_col = vec![[0u8; 3]; ncov];
    let mut cov_orm = vec![[0u8; 3]; ncov];
    let mut cov_nrm = vec![[128u8, 128u8, 255u8]; ncov];
    let mut cov_trn = vec![[0u8; 3]; ncov];

    let has_glass = mesh.tri_glass.iter().any(|&g| g) || baked.trans.iter().any(|&t| t > 0.05);
    let emax: f32 = baked
        .emit_rgb
        .iter()
        .fold(0.0f32, |m, e| m.max(e[0]).max(e[1]).max(e[2]));
    let has_emit = emax > 1e-3;
    let has_coat_sheen = baked.coat.iter().any(|&c| c > 0.01) || baked.sheen.iter().any(|&s| s > 0.01);
    let mut cov_emi = if has_emit { vec![[0u8; 3]; ncov] } else { Vec::new() };
    let mut cov_cs = if has_coat_sheen { vec![[0u8; 3]; ncov] } else { Vec::new() };

    cov_col
        .par_iter_mut()
        .zip(cov_orm.par_iter_mut())
        .zip(cov_nrm.par_iter_mut())
        .zip(cov_trn.par_iter_mut())
        .enumerate()
        .for_each(|(k, (((oc, oo), on), ot))| {
            let px = covered_idx[k];
            let c = baked.color[k];
            let ao_mul = 1.0 - bake_ao.clamp(0.0, 1.0) * (1.0 - baked.ao[k]);
            *oc = [
                linear_to_srgb_u8(c[0] * ao_mul),
                linear_to_srgb_u8(c[1] * ao_mul),
                linear_to_srgb_u8(c[2] * ao_mul),
            ];

            // ORM: R = AO, G = Roughness, B = Metallic (standard glTF 2.0 packing!)
            *oo = [norm_u8(baked.ao[k]), norm_u8(baked.rough[k]), norm_u8(baked.metal[k])];

            // Tangent-space normal in MikkTSpace: B = cross(N, T) * T.w
            let n_raw = Vec3::new(tn[px][0], tn[px][1], tn[px][2]);
            let n_v = n_raw.normalize_or_zero();
            let t_raw = tt[px];
            let t3 = Vec3::new(t_raw[0], t_raw[1], t_raw[2]);
            let tx = (t3 - n_v * n_v.dot(t3)).normalize_or_zero();
            let w_sign = if t_raw[3] < 0.0 { -1.0 } else { 1.0 };
            let b_v = n_v.cross(tx) * w_sign;

            let sn = Vec3::from(baked.shade_n[k]).normalize_or_zero();
            let ts = Vec3::new(sn.dot(tx), sn.dot(b_v), sn.dot(n_v).max(0.08)).normalize_or_zero();
            *on = [
                norm_u8(ts.x * 0.5 + 0.5),
                norm_u8(ts.y * 0.5 + 0.5),
                norm_u8(ts.z * 0.5 + 0.5),
            ];

            let tv = norm_u8(baked.trans[k]);
            *ot = [tv, tv, tv];
        });

    if has_emit {
        let inv_emax = 1.0 / emax;
        cov_emi.par_iter_mut().enumerate().for_each(|(k, oe)| {
            let e = baked.emit_rgb[k];
            *oe = [
                linear_to_srgb_u8(e[0] * inv_emax),
                linear_to_srgb_u8(e[1] * inv_emax),
                linear_to_srgb_u8(e[2] * inv_emax),
            ];
        });
    }
    if has_coat_sheen {
        cov_cs.par_iter_mut().enumerate().for_each(|(k, ocs)| {
            *ocs = [
                norm_u8(baked.coat[k]),
                norm_u8(baked.coat_rough[k]),
                norm_u8(baked.sheen[k]),
            ];
        });
    }

    // Pixel -> covered index for the fill
    let mut px_to_cov = vec![u32::MAX; npix];
    for (k, &px) in covered_idx.iter().enumerate() {
        px_to_cov[px] = k as u32;
    }

    // Dilate and flip vertically (row 0 = top of PNG / glTF) in parallel!
    let dilate = |src: &[[u8; 3]], fallback: [u8; 3]| -> Vec<u8> {
        let mut out = vec![0u8; npix * 3];
        out.par_chunks_mut(s * 3).enumerate().for_each(|(out_y, row)| {
            let gl_y = s - 1 - out_y;
            let base = gl_y * s;
            for x in 0..s {
                let near = nearest[base + x];
                let ci = if near == u32::MAX { u32::MAX } else { px_to_cov[near as usize] };
                let rgb = if ci != u32::MAX { src[ci as usize] } else { fallback };
                row[x * 3] = rgb[0];
                row[x * 3 + 1] = rgb[1];
                row[x * 3 + 2] = rgb[2];
            }
        });
        out
    };

    let base_color = dilate(&cov_col, [128, 128, 128]);
    let orm = dilate(&cov_orm, [255, 128, 0]);
    let normal = dilate(&cov_nrm, [128, 128, 255]);
    let transmission = if has_glass { Some(dilate(&cov_trn, [0, 0, 0])) } else { None };
    let emission = if has_emit { Some((dilate(&cov_emi, [0, 0, 0]), emax.max(1.0))) } else { None };
    let coat_sheen = if has_coat_sheen { Some(dilate(&cov_cs, [0, 0, 0])) } else { None };

    Ok((
        BakedMaps {
            size: tex_size,
            base_color,
            orm,
            normal,
            transmission,
            emission,
            coat_sheen,
        },
        texel_m,
    ))
}

/// Barycentric weights of the point of triangle `t` closest to `p` (2D).
fn closest_bary(p: glam::Vec2, t: [glam::Vec2; 3]) -> [f32; 3] {
    let [a, b, c] = t;
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    [1.0 - v - w, v, w]
}
