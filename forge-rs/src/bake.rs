//! GPU UV Rasterization + Analytic SDF PBR Texture Baking + GPU Jump-Flooding Dilation.
//!
//! Bakes directly from the analytic SDF (not from the dense mesh), preserving micro-detail
//! finer than any mesh cell. Uses MikkTSpace tangents and GPU JFA dilation for zero UV seams.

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

/// Rasterize `mesh` into UV space, run GPU Jump-Flooding dilation, and bake PBR maps from the SDF.
pub fn bake_game_maps(
    eng: &mut GpuEngine,
    model: &LoadedModel,
    mesh: &GameMesh,
    tex_size: u32,
    cell: f32,
) -> Result<(BakedMaps, f32)> {
    let s = tex_size as usize;
    let npix = s * s;

    // 1. Strict interior triangle UV rasterization on GPU (no broken wireframe pass!)
    let (tp, tn, tt, mask, jfa_nearest) = {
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

        // 2. GPU Jump-Flooding Algorithm (JFA) for exact nearest-valid-texel dilation (~3 ms at 4K!)
        let b_jfa0 = gl.new_buffer(npix * 8, None);
        let b_jfa1 = gl.new_buffer(npix * 8, None);
        let g2d = ((s + 15) / 16) as u32;
        unsafe {
            (gl.UseProgram)(eng.jfa_seed_prog);
            (gl.BindTextureUnit)(0, tex[0]);
            (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, b_jfa0);
        }
        gl.set_i(eng.jfa_seed_prog, "uSize", tex_size as i32);
        unsafe {
            (gl.DispatchCompute)(g2d, g2d, 1);
            (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
        }

        let mut step = (tex_size.next_power_of_two() / 2).max(1) as i32;
        let mut ping = true;
        unsafe { (gl.UseProgram)(eng.jfa_step_prog) };
        gl.set_i(eng.jfa_step_prog, "uSize", tex_size as i32);
        while step >= 1 {
            let (src_b, dst_b) = if ping { (b_jfa0, b_jfa1) } else { (b_jfa1, b_jfa0) };
            unsafe {
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, src_b);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, dst_b);
            }
            gl.set_i(eng.jfa_step_prog, "uStep", step);
            unsafe {
                (gl.DispatchCompute)(g2d, g2d, 1);
                (gl.MemoryBarrier)(GL_SHADER_STORAGE_BARRIER_BIT);
            }
            ping = !ping;
            step /= 2;
        }
        // Extra 1-px refinement pass (JFA+1 eliminates rare 1px Voronoi errors)
        {
            let (src_b, dst_b) = if ping { (b_jfa0, b_jfa1) } else { (b_jfa1, b_jfa0) };
            unsafe {
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 0, src_b);
                (gl.BindBufferBase)(GL_SHADER_STORAGE_BUFFER, 1, dst_b);
            }
            gl.set_i(eng.jfa_step_prog, "uStep", 1);
            unsafe {
                (gl.DispatchCompute)(g2d, g2d, 1);
                (gl.MemoryBarrier)(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            }
            ping = !ping;
        }
        let final_jfa_buf = if ping { b_jfa0 } else { b_jfa1 };
        let mut jfa_nearest = vec![[0i32; 2]; npix];
        gl.read_buffer(final_jfa_buf, &mut jfa_nearest);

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
        gl.delete_buffer(b_jfa0);
        gl.delete_buffer(b_jfa1);

        let mask: Vec<bool> = tp.iter().map(|v| v[3] > 0.5).collect();
        (tp, tn, tt, mask, jfa_nearest)
    };

    // 3. Gather covered texels only, estimate world-space texel size, and bake on GPU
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
    let max_move = (0.65 * cell).max(1.5 * texel_m);
    let baked = eng.bake_points(model, &pts, eps, max_move, true, true);

    // 4. Convert covered texels to RGB8 values in parallel (with exact MikkTSpace tangent-space normals!)
    let ncov = covered_idx.len();
    let mut cov_col = vec![[0u8; 3]; ncov];
    let mut cov_orm = vec![[0u8; 3]; ncov];
    let mut cov_nrm = vec![[128u8, 128u8, 255u8]; ncov];
    let mut cov_trn = vec![[0u8; 3]; ncov];

    let has_glass = mesh.tri_glass.iter().any(|&g| g) || baked.trans.iter().any(|&t| t > 0.05);
    let emax: f32 = baked.emit.iter().copied().fold(0.0f32, f32::max);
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
            *oc = [linear_to_srgb_u8(c[0]), linear_to_srgb_u8(c[1]), linear_to_srgb_u8(c[2])];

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
        cov_emi.par_iter_mut().enumerate().for_each(|(k, oe)| {
            let c = baked.color[k];
            let sc = baked.emit[k] / emax;
            *oe = [
                linear_to_srgb_u8(c[0] * sc),
                linear_to_srgb_u8(c[1] * sc),
                linear_to_srgb_u8(c[2] * sc),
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

    // Build lookup index from pixel -> covered index for O(1) JFA dilation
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
                let near = jfa_nearest[base + x];
                let rgb = if near[0] >= 0 && near[1] >= 0 {
                    let nidx = (near[1] as usize) * s + (near[0] as usize);
                    let ci = px_to_cov[nidx];
                    if ci != u32::MAX { src[ci as usize] } else { fallback }
                } else {
                    fallback
                };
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
