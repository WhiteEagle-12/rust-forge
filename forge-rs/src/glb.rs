//! glTF 2.0 binary (`.glb`) writer for a baked `GameMesh`.
//!
//! Layout: one node and one mesh per part, each with up to two primitives
//! (material 0 `surface`, material 1 `glass`). `TEXCOORD_0` is written as `(u, 1 - v)`;
//! see `remesh.rs` for the full UV and tangent convention.

use crate::mesh_types::{BakedMaps, GameMesh, PartNames, PolyFace, QuadMesh};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

const FLOAT: u32 = 5126;
const UINT: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

fn encode_png(rgb: &[u8], size: u32) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(rgb.len() / 3);
    let mut enc = png::Encoder::new(&mut out, size, size);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.set_filter(png::FilterType::Sub);
    let mut w = enc.write_header()?;
    w.write_image_data(rgb)?;
    w.finish()?;
    Ok(out)
}

fn encode_png_rgba(rgba: &[u8], size: u32) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(rgba.len() / 3);
    let mut enc = png::Encoder::new(&mut out, size, size);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.set_filter(png::FilterType::Sub);
    let mut w = enc.write_header()?;
    w.write_image_data(rgba)?;
    w.finish()?;
    Ok(out)
}

fn glass_base_rgba(base_rgb: &[u8], trans_rgb: Option<&[u8]>) -> Vec<u8> {
    let npix = base_rgb.len() / 3;
    let mut out = Vec::with_capacity(npix * 4);
    for i in 0..npix {
        let a = match trans_rgb {
            Some(t) => (255u8.saturating_sub(t[i * 3])).max(40),
            None => 64,
        };
        out.push(base_rgb[i * 3]);
        out.push(base_rgb[i * 3 + 1]);
        out.push(base_rgb[i * 3 + 2]);
        out.push(a);
    }
    out
}

struct Blob {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Blob {
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        let mut v = json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": data.len() });
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.bin.extend_from_slice(data);
        self.views.push(v);
        self.views.len() - 1
    }

    fn floats<const N: usize>(&mut self, data: &[[f32; N]], kind: &str, minmax: bool) -> usize {
        let view = self.view(bytemuck::cast_slice(data.as_flattened()), Some(ARRAY_BUFFER));
        let mut a = json!({ "bufferView": view, "componentType": FLOAT, "count": data.len(), "type": kind });
        if minmax {
            let mut lo = [f32::MAX; N];
            let mut hi = [f32::MIN; N];
            for v in data {
                for k in 0..N {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            a["min"] = json!(lo.to_vec());
            a["max"] = json!(hi.to_vec());
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }

    fn indices(&mut self, data: &[u32]) -> usize {
        let view = self.view(bytemuck::cast_slice(data), Some(ELEMENT_ARRAY_BUFFER));
        self.accessors.push(json!({ "bufferView": view, "componentType": UINT, "count": data.len(), "type": "SCALAR" }));
        self.accessors.len() - 1
    }
}

/// Writes `mesh` and `maps` as a glTF 2.0 binary file and returns its size in bytes.
///
/// Textures, in order: `base_color`, `orm`, `normal`, then `transmission` and `emission` when present.
/// Material 0 (`surface`) uses all of them except transmission. glTF reads `orm` as
/// R = occlusion, G = roughness, B = metallic. Material 1 (`glass`) exists when any triangle is
/// glass: it adds `KHR_materials_transmission` (factor 1, textured by `transmission` when that map
/// exists) and `KHR_materials_ior` 1.5.
///
/// When `coat_sheen` is present, its R channel above 2 adds `KHR_materials_clearcoat` (the same
/// texture feeds `clearcoatTexture` from R and `clearcoatRoughnessTexture` from G), and its B
/// channel above 2 adds `KHR_materials_sheen` with a gray `sheen` texture (B converted to sRGB,
/// as glTF reads `sheenColorTexture` as sRGB). Both go on every material, after the maps above.
///
/// If `save_maps` is true, each map is also saved as `<stem>_<name>.png` next to `path`
/// (`coat_sheen` is saved whenever it is present).
pub fn write_glb(path: &Path, mesh: &GameMesh, maps: &BakedMaps, names: &PartNames, save_maps: bool) -> Result<u64> {
    write_glb_opts(path, mesh, maps, names, save_maps, false)
}

pub fn write_glb_opts(
    path: &Path,
    mesh: &GameMesh,
    maps: &BakedMaps,
    names: &PartNames,
    save_maps: bool,
    alpha_glass: bool,
) -> Result<u64> {
    let n = mesh.pos.len();
    ensure!(mesh.nrm.len() == n && mesh.tan.len() == n && mesh.uv.len() == n, "mesh vertex arrays differ in length");
    ensure!(mesh.tri_parts.len() == mesh.tris.len() && mesh.tri_glass.len() == mesh.tris.len(), "mesh triangle arrays differ in length");
    ensure!(mesh.tris.iter().flatten().all(|&i| (i as usize) < n), "a triangle has a vertex index out of range");
    let px = maps.size as usize * maps.size as usize * 3;
    ensure!(maps.size > 0, "texture size is 0");

    // Images to encode: (name, data).
    let mut images: Vec<(&str, &[u8])> = vec![("base_color", &maps.base_color), ("orm", &maps.orm), ("normal", &maps.normal)];
    let trans_tex = maps.transmission.as_ref().map(|t| {
        images.push(("transmission", t));
        images.len() - 1
    });
    let emit_tex = maps.emission.as_ref().map(|(e, s)| {
        images.push(("emission", e));
        (images.len() - 1, *s)
    });
    if let Some(cs) = &maps.coat_sheen {
        ensure!(cs.len() == px, "coat_sheen map has {} bytes, expected {px}", cs.len());
    }
    let (max_coat, max_sheen) = maps
        .coat_sheen
        .as_ref()
        .map(|cs| cs.chunks_exact(3).fold((0u8, 0u8), |(c, s), p| (c.max(p[0]), s.max(p[2]))))
        .unwrap_or((0, 0));
    let coat_tex = (max_coat > 2).then(|| {
        images.push(("coat_sheen", maps.coat_sheen.as_deref().unwrap()));
        images.len() - 1
    });
    let sheen_rgb: Option<Vec<u8>> = (max_sheen > 2).then(|| {
        let lut: Vec<u8> = (0..=255u32)
            .map(|b| {
                let l = b as f32 / 255.0;
                let s = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
                (s * 255.0).round() as u8
            })
            .collect();
        maps.coat_sheen.as_ref().unwrap().chunks_exact(3).flat_map(|p| [lut[p[2] as usize]; 3]).collect()
    });
    let sheen_tex = sheen_rgb.as_ref().map(|s| {
        images.push(("sheen", s));
        images.len() - 1
    });
    // Saved for the OBJ handoff even when no channel is used in the GLB.
    if save_maps && coat_tex.is_none() {
        if let Some(cs) = &maps.coat_sheen {
            images.push(("coat_sheen", cs));
        }
    }
    let n_tex = if save_maps && coat_tex.is_none() && maps.coat_sheen.is_some() { images.len() - 1 } else { images.len() };
    for (name, data) in &images {
        ensure!(data.len() == px, "{name} map has {} bytes, expected {px}", data.len());
    }
    let pngs: Vec<Vec<u8>> = images
        .par_iter()
        .map(|(name, data)| encode_png(data, maps.size).with_context(|| format!("could not encode the {name} map")))
        .collect::<Result<_>>()?;

    if save_maps {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        for ((name, _), png) in images.iter().zip(&pngs) {
            let p = path.with_file_name(format!("{stem}_{name}.png"));
            std::fs::write(&p, png).with_context(|| format!("could not write {}", p.display()))?;
        }
    }

    // Geometry: one mesh per part, one primitive per material.
    let any_glass = mesh.tri_glass.iter().any(|&g| g);
    let mut by_part: BTreeMap<i32, [Vec<u32>; 2]> = BTreeMap::new();
    for (t, &p) in mesh.tri_parts.iter().enumerate() {
        by_part.entry(p).or_default()[mesh.tri_glass[t] as usize].push(t as u32);
    }
    let mut blob = Blob { bin: Vec::new(), views: Vec::new(), accessors: Vec::new() };
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut remap = vec![u32::MAX; n];
    for (pid, groups) in &by_part {
        let mut prims = Vec::new();
        for (mat, sel) in groups.iter().enumerate() {
            if sel.is_empty() {
                continue;
            }
            let mut used: Vec<u32> = Vec::new();
            let mut idx = Vec::with_capacity(sel.len() * 3);
            for &t in sel {
                for &v in &mesh.tris[t as usize] {
                    if remap[v as usize] == u32::MAX {
                        remap[v as usize] = used.len() as u32;
                        used.push(v);
                    }
                    idx.push(remap[v as usize]);
                }
            }
            let pos: Vec<[f32; 3]> = used.iter().map(|&v| mesh.pos[v as usize]).collect();
            let nrm: Vec<[f32; 3]> = used.iter().map(|&v| mesh.nrm[v as usize]).collect();
            let tan: Vec<[f32; 4]> = used.iter().map(|&v| mesh.tan[v as usize]).collect();
            let uv: Vec<[f32; 2]> = used.iter().map(|&v| [mesh.uv[v as usize][0], 1.0 - mesh.uv[v as usize][1]]).collect();
            for &v in &used {
                remap[v as usize] = u32::MAX;
            }
            let attrs = json!({
                "POSITION": blob.floats(&pos, "VEC3", true),
                "NORMAL": blob.floats(&nrm, "VEC3", false),
                "TANGENT": blob.floats(&tan, "VEC4", false),
                "TEXCOORD_0": blob.floats(&uv, "VEC2", false),
            });
            prims.push(json!({ "attributes": attrs, "indices": blob.indices(&idx), "material": mat }));
        }
        let name = names.get(pid).cloned().unwrap_or_else(|| format!("part{pid}"));
        meshes.push(json!({ "name": name, "primitives": prims }));
        nodes.push(json!({ "name": name, "mesh": meshes.len() - 1 }));
    }

    // Images live in the binary buffer after the geometry.
    let mut image_json: Vec<Value> = images
        .iter()
        .zip(&pngs)
        .take(n_tex)
        .map(|((name, _), png)| json!({ "name": name, "mimeType": "image/png", "bufferView": blob.view(png, None) }))
        .collect();
    let alpha_glass_tex = if any_glass && alpha_glass {
        let rgba = glass_base_rgba(&maps.base_color, maps.transmission.as_deref());
        let png = encode_png_rgba(&rgba, maps.size).context("could not encode alpha glass map")?;
        let idx = image_json.len();
        image_json.push(json!({ "name": "glass_alpha", "mimeType": "image/png", "bufferView": blob.view(&png, None) }));
        Some(idx)
    } else {
        None
    };
    let textures: Vec<Value> = (0..image_json.len()).map(|i| json!({ "source": i, "sampler": 0 })).collect();

    // Materials.
    let mut ext_used: Vec<&str> = Vec::new();
    let mut surface = json!({
        "name": "surface",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": 0 },
            "metallicRoughnessTexture": { "index": 1 },
        },
        "occlusionTexture": { "index": 1, "strength": 1.0 },
        "normalTexture": { "index": 2 },
    });
    if let Some((i, strength)) = emit_tex {
        surface["emissiveTexture"] = json!({ "index": i });
        surface["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
        surface["extensions"]["KHR_materials_emissive_strength"] = json!({ "emissiveStrength": strength });
        ext_used.push("KHR_materials_emissive_strength");
    }
    if let Some(i) = coat_tex {
        surface["extensions"]["KHR_materials_clearcoat"] = json!({
            "clearcoatFactor": 1.0,
            "clearcoatTexture": { "index": i },
            "clearcoatRoughnessFactor": 1.0,
            "clearcoatRoughnessTexture": { "index": i },
        });
        ext_used.push("KHR_materials_clearcoat");
    }
    if let Some(i) = sheen_tex {
        surface["extensions"]["KHR_materials_sheen"] = json!({
            "sheenColorFactor": [0.85, 0.85, 0.85],
            "sheenColorTexture": { "index": i },
            "sheenRoughnessFactor": 0.55,
        });
        ext_used.push("KHR_materials_sheen");
    }
    let mut materials = vec![surface.clone()];
    if any_glass {
        let mut glass = surface;
        glass["name"] = json!("glass");
        if let Some(ai) = alpha_glass_tex {
            glass["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": ai });
            glass["alphaMode"] = json!("BLEND");
        } else {
            let mut trans = json!({ "transmissionFactor": 1.0 });
            if let Some(i) = trans_tex {
                trans["transmissionTexture"] = json!({ "index": i });
            }
            glass["extensions"]["KHR_materials_transmission"] = trans;
            glass["extensions"]["KHR_materials_ior"] = json!({ "ior": 1.5 });
            ext_used.extend(["KHR_materials_transmission", "KHR_materials_ior"]);
        }
        materials.push(glass);
    }
    ext_used.sort_unstable();

    while blob.bin.len() % 4 != 0 {
        blob.bin.push(0);
    }
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "Forge" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": textures,
        "images": image_json,
        "samplers": [{ "magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071 }],
        "accessors": blob.accessors,
        "bufferViews": blob.views,
        "buffers": [{ "byteLength": blob.bin.len() }],
    });
    if !ext_used.is_empty() {
        doc["extensionsUsed"] = json!(ext_used);
    }
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }

    let total = 12 + 8 + js.len() + 8 + blob.bin.len();
    ensure!(total <= u32::MAX as usize, "the GLB would be {total} bytes, over the 4 GB format limit");
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(blob.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&blob.bin);
    std::fs::write(path, &out).with_context(|| format!("could not write {}", path.display()))?;
    Ok(total as u64)
}

/// Writes multiple per-part meshes, each with its own UV atlas and baked PBR map set, into one
/// glTF 2.0 `.glb`. Each part gets its own named glTF material (`<name>`, plus `<name>_glass` if
/// transmissive) and only includes optional maps (emission, transmission, coat/sheen) used by that part.
pub fn write_glb_parts(
    path: &Path,
    parts: &[(i32, GameMesh, BakedMaps)],
    names: &PartNames,
    save_maps: bool,
    alpha_glass: bool,
) -> Result<u64> {
    ensure!(!parts.is_empty(), "no parts to export");

    struct PartPlan<'a> {
        pid: i32,
        name: String,
        mesh: &'a GameMesh,
        size: u32,
        images: Vec<(&'a str, Vec<u8>, bool)>, // (name, bytes, is_rgba)
        trans_idx: Option<usize>,
        alpha_glass_idx: Option<usize>,
        emit_idx: Option<(usize, f32)>,
        coat_idx: Option<usize>,
        sheen_idx: Option<usize>,
    }

    let srgb_lut: Vec<u8> = (0..=255u32)
        .map(|b| {
            let l = b as f32 / 255.0;
            let s = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0).round() as u8
        })
        .collect();

    let mut plans: Vec<PartPlan<'_>> = Vec::with_capacity(parts.len());
    for (pid, mesh, maps) in parts {
        let n = mesh.pos.len();
        ensure!(mesh.nrm.len() == n && mesh.tan.len() == n && mesh.uv.len() == n, "part {pid} mesh vertex arrays differ in length");
        ensure!(mesh.tri_parts.len() == mesh.tris.len() && mesh.tri_glass.len() == mesh.tris.len(), "part {pid} triangle arrays differ in length");
        ensure!(maps.size > 0, "part {pid} texture size is 0");
        let px = maps.size as usize * maps.size as usize * 3;
        ensure!(maps.base_color.len() == px && maps.orm.len() == px && maps.normal.len() == px, "part {pid} map size mismatch");

        let pname = names.get(pid).cloned().unwrap_or_else(|| format!("part{pid}"));
        let any_glass = mesh.tri_glass.iter().any(|&g| g);
        let mut images: Vec<(&str, Vec<u8>, bool)> = vec![
            ("base_color", maps.base_color.clone(), false),
            ("orm", maps.orm.clone(), false),
            ("normal", maps.normal.clone(), false),
        ];
        let trans_idx = (!alpha_glass)
            .then(|| maps.transmission.as_ref())
            .flatten()
            .map(|t| {
                images.push(("transmission", t.clone(), false));
                images.len() - 1
            });
        let alpha_glass_idx = (any_glass && alpha_glass).then(|| {
            let rgba = glass_base_rgba(&maps.base_color, maps.transmission.as_deref());
            images.push(("glass_alpha", rgba, true));
            images.len() - 1
        });
        let emit_idx = maps.emission.as_ref().map(|(e, s)| {
            images.push(("emission", e.clone(), false));
            (images.len() - 1, *s)
        });
        let (max_coat, max_sheen) = maps
            .coat_sheen
            .as_ref()
            .map(|cs| cs.chunks_exact(3).fold((0u8, 0u8), |(c, s), p| (c.max(p[0]), s.max(p[2]))))
            .unwrap_or((0, 0));
        let coat_idx = (max_coat > 2).then(|| {
            images.push(("coat_sheen", maps.coat_sheen.as_ref().unwrap().clone(), false));
            images.len() - 1
        });
        let sheen_idx = (max_sheen > 2).then(|| {
            let sheen_rgb: Vec<u8> = maps
                .coat_sheen
                .as_ref()
                .unwrap()
                .chunks_exact(3)
                .flat_map(|p| [srgb_lut[p[2] as usize]; 3])
                .collect();
            images.push(("sheen", sheen_rgb, false));
            images.len() - 1
        });

        plans.push(PartPlan {
            pid: *pid,
            name: pname,
            mesh,
            size: maps.size,
            images,
            trans_idx,
            alpha_glass_idx,
            emit_idx,
            coat_idx,
            sheen_idx,
        });
    }

    // Encode all PNGs across all parts in parallel.
    let flat_jobs: Vec<(usize, usize)> = plans
        .iter()
        .enumerate()
        .flat_map(|(pi, pl)| (0..pl.images.len()).map(move |ii| (pi, ii)))
        .collect();
    let encoded_flat: Vec<Vec<u8>> = flat_jobs
        .par_iter()
        .map(|&(pi, ii)| {
            let (nm, ref data, is_rgba) = plans[pi].images[ii];
            let res = if is_rgba {
                encode_png_rgba(data, plans[pi].size)
            } else {
                encode_png(data, plans[pi].size)
            };
            res.with_context(|| format!("could not encode {} for part {}", nm, plans[pi].name))
        })
        .collect::<Result<_>>()?;

    let mut blob = Blob { bin: Vec::new(), views: Vec::new(), accessors: Vec::new() };
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut materials = Vec::new();
    let mut image_json = Vec::new();
    let mut textures = Vec::new();
    let mut ext_used: Vec<&str> = Vec::new();

    // First emit all geometry so binary layout matches write_glb.
    let mut part_mat_bases: Vec<(usize, Option<usize>)> = Vec::with_capacity(plans.len());
    let mut next_tex = 0usize;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");

    for pl in &plans {
        let base_tex = next_tex;
        next_tex += pl.images.len();

        let mut surface = json!({
            "name": pl.name,
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": base_tex },
                "metallicRoughnessTexture": { "index": base_tex + 1 },
            },
            "occlusionTexture": { "index": base_tex + 1, "strength": 1.0 },
            "normalTexture": { "index": base_tex + 2 },
        });
        if let Some((i, strength)) = pl.emit_idx {
            surface["emissiveTexture"] = json!({ "index": base_tex + i });
            surface["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
            surface["extensions"]["KHR_materials_emissive_strength"] = json!({ "emissiveStrength": strength });
            ext_used.push("KHR_materials_emissive_strength");
        }
        if let Some(i) = pl.coat_idx {
            surface["extensions"]["KHR_materials_clearcoat"] = json!({
                "clearcoatFactor": 1.0,
                "clearcoatTexture": { "index": base_tex + i },
                "clearcoatRoughnessFactor": 1.0,
                "clearcoatRoughnessTexture": { "index": base_tex + i },
            });
            ext_used.push("KHR_materials_clearcoat");
        }
        if let Some(i) = pl.sheen_idx {
            surface["extensions"]["KHR_materials_sheen"] = json!({
                "sheenColorFactor": [0.85, 0.85, 0.85],
                "sheenColorTexture": { "index": base_tex + i },
                "sheenRoughnessFactor": 0.55,
            });
            ext_used.push("KHR_materials_sheen");
        }
        let opaque_mat = materials.len();
        materials.push(surface.clone());

        let any_glass = pl.mesh.tri_glass.iter().any(|&g| g);
        let glass_mat = if any_glass {
            let mut glass = surface;
            glass["name"] = json!(format!("{}_glass", pl.name));
            if let Some(ai) = pl.alpha_glass_idx {
                glass["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": base_tex + ai });
                glass["alphaMode"] = json!("BLEND");
            } else {
                let mut trans = json!({ "transmissionFactor": 1.0 });
                if let Some(i) = pl.trans_idx {
                    trans["transmissionTexture"] = json!({ "index": base_tex + i });
                }
                glass["extensions"]["KHR_materials_transmission"] = trans;
                glass["extensions"]["KHR_materials_ior"] = json!({ "ior": 1.5 });
                ext_used.extend(["KHR_materials_transmission", "KHR_materials_ior"]);
            }
            let gm = materials.len();
            materials.push(glass);
            Some(gm)
        } else {
            None
        };
        part_mat_bases.push((opaque_mat, glass_mat));
    }

    for (pi, pl) in plans.iter().enumerate() {
        let mesh = pl.mesh;
        let (opaque_mat, glass_mat) = part_mat_bases[pi];
        let mut groups: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for (t, &g) in mesh.tri_glass.iter().enumerate() {
            groups[g as usize].push(t as u32);
        }
        let mut prims = Vec::new();
        let mut remap = vec![u32::MAX; mesh.pos.len()];
        for (gi, sel) in groups.iter().enumerate() {
            if sel.is_empty() {
                continue;
            }
            let mat_idx = if gi == 1 { glass_mat.unwrap_or(opaque_mat) } else { opaque_mat };
            let mut used: Vec<u32> = Vec::new();
            let mut idx = Vec::with_capacity(sel.len() * 3);
            for &t in sel {
                for &v in &mesh.tris[t as usize] {
                    if remap[v as usize] == u32::MAX {
                        remap[v as usize] = used.len() as u32;
                        used.push(v);
                    }
                    idx.push(remap[v as usize]);
                }
            }
            let pos: Vec<[f32; 3]> = used.iter().map(|&v| mesh.pos[v as usize]).collect();
            let nrm: Vec<[f32; 3]> = used.iter().map(|&v| mesh.nrm[v as usize]).collect();
            let tan: Vec<[f32; 4]> = used.iter().map(|&v| mesh.tan[v as usize]).collect();
            let uv: Vec<[f32; 2]> = used.iter().map(|&v| [mesh.uv[v as usize][0], 1.0 - mesh.uv[v as usize][1]]).collect();
            for &v in &used {
                remap[v as usize] = u32::MAX;
            }
            let attrs = json!({
                "POSITION": blob.floats(&pos, "VEC3", true),
                "NORMAL": blob.floats(&nrm, "VEC3", false),
                "TANGENT": blob.floats(&tan, "VEC4", false),
                "TEXCOORD_0": blob.floats(&uv, "VEC2", false),
            });
            prims.push(json!({ "attributes": attrs, "indices": blob.indices(&idx), "material": mat_idx }));
        }
        let _ = pl.pid;
        meshes.push(json!({ "name": pl.name, "primitives": prims }));
        nodes.push(json!({ "name": pl.name, "mesh": meshes.len() - 1 }));
    }

    for (job_idx, &(pi, ii)) in flat_jobs.iter().enumerate() {
        let png = &encoded_flat[job_idx];
        let (img_name, _, _) = &plans[pi].images[ii];
        let full_name = format!("{}_{}", plans[pi].name, img_name);
        if save_maps {
            let p = path.with_file_name(format!("{stem}_{full_name}.png"));
            std::fs::write(&p, png).with_context(|| format!("could not write {}", p.display()))?;
        }
        let src_idx = image_json.len();
        image_json.push(json!({ "name": full_name, "mimeType": "image/png", "bufferView": blob.view(png, None) }));
        textures.push(json!({ "source": src_idx, "sampler": 0 }));
    }

    ext_used.sort_unstable();
    ext_used.dedup();
    while blob.bin.len() % 4 != 0 {
        blob.bin.push(0);
    }
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "Forge" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": textures,
        "images": image_json,
        "samplers": [{ "magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071 }],
        "accessors": blob.accessors,
        "bufferViews": blob.views,
        "buffers": [{ "byteLength": blob.bin.len() }],
    });
    if !ext_used.is_empty() {
        doc["extensionsUsed"] = json!(ext_used);
    }
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + blob.bin.len();
    ensure!(total <= u32::MAX as usize, "the GLB would be {total} bytes, over the 4 GB format limit");
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(blob.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&blob.bin);
    std::fs::write(path, &out).with_context(|| format!("could not write {}", path.display()))?;
    Ok(total as u64)
}

/// Writes `quads` as a Wavefront `.obj` at `path` with a `.mtl` and PNG maps beside it, and
/// returns the `.obj` size in bytes.
///
/// One `o` object per part (named from `names`, else `part<N>`), with `usemtl surface` or
/// `usemtl glass` faces. UVs are OpenGL style (`v = 0` at the bottom), which OBJ expects.
/// Maps are saved as `<stem>_<name>.png`: `base_color`, `orm`, `normal`, and `coat_sheen`,
/// `transmission`, `emission` when present. The `.mtl` links `map_Kd` (base color), `map_Bump`
/// (normal) and `map_Ke` (emission); the other maps are for tools that read them by name.
/// The `glass` material has the same maps: OBJ has no transmission, so glass imports opaque.
pub fn write_quad_obj(path: &Path, quads: &QuadMesh, maps: &BakedMaps, names: &PartNames) -> Result<u64> {
    let n = quads.pos.len();
    ensure!(quads.nrm.len() == n && quads.uv.len() == n, "quad mesh vertex arrays differ in length");
    let nf = quads.faces.len();
    ensure!(quads.face_parts.len() == nf && quads.face_glass.len() == nf, "quad mesh face arrays differ in length");
    ensure!(maps.size > 0, "texture size is 0");
    let px = maps.size as usize * maps.size as usize * 3;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");

    let mut images: Vec<(&str, &[u8])> = vec![("base_color", &maps.base_color), ("orm", &maps.orm), ("normal", &maps.normal)];
    if let Some(cs) = &maps.coat_sheen {
        images.push(("coat_sheen", cs));
    }
    if let Some(t) = &maps.transmission {
        images.push(("transmission", t));
    }
    if let Some((e, _)) = &maps.emission {
        images.push(("emission", e));
    }
    for (name, data) in &images {
        ensure!(data.len() == px, "{name} map has {} bytes, expected {px}", data.len());
    }
    images.par_iter().try_for_each(|(name, data)| -> Result<()> {
        let png = encode_png(data, maps.size).with_context(|| format!("could not encode the {name} map"))?;
        let p = path.with_file_name(format!("{stem}_{name}.png"));
        std::fs::write(&p, png).with_context(|| format!("could not write {}", p.display()))
    })?;

    // Material library.
    let any_glass = quads.face_glass.iter().any(|&g| g);
    let mut mtl = String::new();
    for (mat, glass) in [("surface", false), ("glass", true)] {
        if glass && !any_glass {
            continue;
        }
        mtl += &format!("newmtl {mat}\nKd 1 1 1\nKs 0.5 0.5 0.5\nNs 250\n");
        mtl += &format!("map_Kd {stem}_base_color.png\nmap_Bump -bm 1 {stem}_normal.png\n");
        if let Some((_, strength)) = &maps.emission {
            mtl += &format!("Ke {strength} {strength} {strength}\nmap_Ke {stem}_emission.png\n");
        }
        mtl += "\n";
    }
    let mtl_path = path.with_extension("mtl");
    std::fs::write(&mtl_path, mtl).with_context(|| format!("could not write {}", mtl_path.display()))?;

    // Geometry. Every face corner uses the same index for v, vt and vn.
    let mut out = std::io::BufWriter::new(Vec::with_capacity(n * 90 + nf * 40));
    let mtl_name = mtl_path.file_name().and_then(|s| s.to_str()).unwrap_or("model.mtl");
    writeln!(out, "mtllib {mtl_name}")?;
    for p in &quads.pos {
        writeln!(out, "v {} {} {}", p[0], p[1], p[2])?;
    }
    for t in &quads.uv {
        writeln!(out, "vt {} {}", t[0], t[1])?;
    }
    for v in &quads.nrm {
        writeln!(out, "vn {} {} {}", v[0], v[1], v[2])?;
    }
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by_key(|&f| (quads.face_parts[f], quads.face_glass[f]));
    let mut cur: Option<(i32, bool)> = None;
    for f in order {
        let (part, glass) = (quads.face_parts[f], quads.face_glass[f]);
        if cur.map(|c| c.0) != Some(part) {
            let name = names.get(&part).cloned().unwrap_or_else(|| format!("part{part}"));
            writeln!(out, "o {name}")?;
        }
        if cur != Some((part, glass)) {
            writeln!(out, "usemtl {}", if glass { "glass" } else { "surface" })?;
            cur = Some((part, glass));
        }
        let idx: &[u32] = match &quads.faces[f] {
            PolyFace::Tri(t) => t,
            PolyFace::Quad(q) => q,
        };
        ensure!(idx.iter().all(|&i| (i as usize) < n), "face {f} has a vertex index out of range");
        write!(out, "f")?;
        for &i in idx {
            let i = i + 1;
            write!(out, " {i}/{i}/{i}")?;
        }
        writeln!(out)?;
    }
    let obj = out.into_inner().map_err(|e| e.into_error())?;
    std::fs::write(path, &obj).with_context(|| format!("could not write {}", path.display()))?;
    Ok(obj.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remesh::{build_game_mesh, decimate_part_preserving, tests::scene};

    fn maps(size: u32, trans: bool, emit: bool) -> BakedMaps {
        let px = (size * size * 3) as usize;
        let ramp = |s: u8| (0..px).map(|i| (i as u8).wrapping_mul(s)).collect::<Vec<u8>>();
        BakedMaps {
            size,
            base_color: ramp(3),
            orm: ramp(5),
            normal: vec![128; px],
            transmission: trans.then(|| ramp(7)),
            emission: emit.then(|| (ramp(11), 4.0)),
            coat_sheen: None,
        }
    }

    struct Parsed {
        json: Value,
        bin: Vec<u8>,
    }

    fn parse(path: &Path, written: u64) -> Parsed {
        let b = std::fs::read(path).unwrap();
        assert_eq!(b.len() as u64, written);
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        assert_eq!(&b[0..4], b"glTF");
        assert_eq!(u(4), 2);
        assert_eq!(u(8), b.len());
        let jl = u(12);
        assert_eq!(&b[16..20], b"JSON");
        assert_eq!(jl % 4, 0);
        let js = &b[20..20 + jl];
        let bo = 20 + jl;
        let bl = u(bo);
        assert_eq!(&b[bo + 4..bo + 8], b"BIN\0");
        assert_eq!(bl % 4, 0);
        assert_eq!(bo + 8 + bl, b.len());
        let json: Value = serde_json::from_slice(js).unwrap();
        assert_eq!(json["buffers"][0]["byteLength"].as_u64().unwrap() as usize, bl);
        Parsed { json, bin: b[bo + 8..].to_vec() }
    }

    fn accessor_f32(p: &Parsed, idx: u64) -> (Vec<f32>, usize) {
        let a = &p.json["accessors"][idx as usize];
        let v = &p.json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
        assert_eq!(o % 4, 0);
        let data: Vec<f32> = p.bin[o..o + l].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        (data, a["count"].as_u64().unwrap() as usize)
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("forge_glb_test_{}_{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join("model.glb")
    }

    #[test]
    fn writes_valid_glb_with_parts_and_glass() {
        let mesh = scene(30, 36);
        let (v, t, p, g) = decimate_part_preserving(&mesh, 1500);
        let gm = build_game_mesh(&v, &t, &p, &g, 40.0, 256).unwrap();
        let mut names = PartNames::new();
        names.insert(1, "guard_bar".into());
        let path = tmp("full");
        let size = write_glb(&path, &gm, &maps(64, true, true), &names, true).unwrap();
        let p = parse(&path, size);
        let j = &p.json;

        let mesh_names: Vec<&str> = j["meshes"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
        assert_eq!(mesh_names, ["part0", "guard_bar"]);
        assert_eq!(j["nodes"].as_array().unwrap().len(), 2);
        // Sphere has opaque + glass primitives, the bar only opaque.
        let mats = |m: usize| -> Vec<u64> {
            j["meshes"][m]["primitives"].as_array().unwrap().iter().map(|p| p["material"].as_u64().unwrap()).collect()
        };
        assert_eq!(mats(0), [0, 1]);
        assert_eq!(mats(1), [0]);

        let mut tri_total = 0;
        for m in j["meshes"].as_array().unwrap() {
            for prim in m["primitives"].as_array().unwrap() {
                let a = &prim["attributes"];
                let (pos, count) = accessor_f32(&p, a["POSITION"].as_u64().unwrap());
                let acc = &j["accessors"][a["POSITION"].as_u64().unwrap() as usize];
                for k in 0..3 {
                    let lo = pos.iter().skip(k).step_by(3).copied().fold(f32::MAX, f32::min);
                    let hi = pos.iter().skip(k).step_by(3).copied().fold(f32::MIN, f32::max);
                    assert_eq!(acc["min"][k].as_f64().unwrap() as f32, lo);
                    assert_eq!(acc["max"][k].as_f64().unwrap() as f32, hi);
                }
                let (tan, tc) = accessor_f32(&p, a["TANGENT"].as_u64().unwrap());
                assert_eq!(tc, count);
                assert!(tan.chunks_exact(4).all(|t| t[3].abs() == 1.0 && t.iter().all(|x| x.is_finite())));
                let (uv, uc) = accessor_f32(&p, a["TEXCOORD_0"].as_u64().unwrap());
                assert_eq!(uc, count);
                assert!(uv.iter().all(|x| (0.0..=1.0).contains(x)));
                let ia = &j["accessors"][prim["indices"].as_u64().unwrap() as usize];
                assert_eq!(ia["componentType"].as_u64().unwrap(), UINT as u64);
                tri_total += ia["count"].as_u64().unwrap() as usize / 3;
            }
        }
        assert_eq!(tri_total, gm.tris.len());

        // Materials and extensions.
        let m0 = &j["materials"][0];
        assert_eq!(m0["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"], 1);
        assert_eq!(m0["occlusionTexture"]["index"], 1);
        assert_eq!(m0["normalTexture"]["index"], 2);
        assert_eq!(m0["emissiveTexture"]["index"], 4);
        assert_eq!(m0["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"], 4.0);
        let m1 = &j["materials"][1];
        assert_eq!(m1["extensions"]["KHR_materials_transmission"]["transmissionTexture"]["index"], 3);
        assert_eq!(m1["extensions"]["KHR_materials_ior"]["ior"], 1.5);
        let ext: Vec<&str> = j["extensionsUsed"].as_array().unwrap().iter().map(|e| e.as_str().unwrap()).collect();
        assert_eq!(ext, ["KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_transmission"]);

        // Embedded PNGs decode to the input pixels.
        let src = maps(64, true, true);
        let expect: [&[u8]; 5] = [&src.base_color, &src.orm, &src.normal, src.transmission.as_ref().unwrap(), &src.emission.as_ref().unwrap().0];
        for (i, img) in j["images"].as_array().unwrap().iter().enumerate() {
            let v = &j["bufferViews"][img["bufferView"].as_u64().unwrap() as usize];
            let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
            let mut r = png::Decoder::new(&p.bin[o..o + l]).read_info().unwrap();
            let mut buf = vec![0; r.output_buffer_size()];
            let info = r.next_frame(&mut buf).unwrap();
            assert_eq!((info.width, info.height, info.color_type), (64, 64, png::ColorType::Rgb));
            assert_eq!(&buf[..info.buffer_size()], expect[i]);
        }
        for name in ["base_color", "orm", "normal", "transmission", "emission"] {
            assert!(path.with_file_name(format!("model_{name}.png")).exists());
        }
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn glass_without_transmission_map_has_no_dangling_material() {
        let mesh = scene(20, 24);
        let (v, t, p, g) = decimate_part_preserving(&mesh, 800);
        let gm = build_game_mesh(&v, &t, &p, &g, 40.0, 128).unwrap();
        let path = tmp("notrans");
        let size = write_glb(&path, &gm, &maps(16, false, false), &PartNames::new(), false).unwrap();
        let j = parse(&path, size).json;
        let n_mat = j["materials"].as_array().unwrap().len() as u64;
        assert_eq!(n_mat, 2);
        for m in j["meshes"].as_array().unwrap() {
            for prim in m["primitives"].as_array().unwrap() {
                assert!(prim["material"].as_u64().unwrap() < n_mat);
            }
        }
        let tr = &j["materials"][1]["extensions"]["KHR_materials_transmission"];
        assert_eq!(tr["transmissionFactor"], 1.0);
        assert!(tr.get("transmissionTexture").is_none());
        assert_eq!(j["textures"].as_array().unwrap().len(), 3);
        assert!(!path.with_file_name("model_base_color.png").exists());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn opaque_only_mesh_has_one_material() {
        let mut gm = build_game_mesh(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            &[0; 4],
            &[false; 4],
            40.0,
            64,
        )
        .unwrap();
        gm.tri_parts.iter_mut().for_each(|p| *p = 7);
        let path = tmp("opaque");
        let size = write_glb(&path, &gm, &maps(8, true, false), &PartNames::new(), false).unwrap();
        let j = parse(&path, size).json;
        assert_eq!(j["materials"].as_array().unwrap().len(), 1);
        assert!(j.get("extensionsUsed").is_none());
        assert_eq!(j["meshes"][0]["name"], "part7");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn rejects_wrong_map_size() {
        let gm = build_game_mesh(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            &[0; 4],
            &[false; 4],
            40.0,
            64,
        )
        .unwrap();
        let mut m = maps(8, false, false);
        m.orm.pop();
        let path = tmp("badmap");
        assert!(write_glb(&path, &gm, &m, &PartNames::new(), false).is_err());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
