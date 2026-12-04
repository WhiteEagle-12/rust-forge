//! Shared mesh, UV, quad-remesh, and material data structures between the GPU engine,
//! curvature-aware QEM remesher, texture baker, and GLB/OBJ exporters.

use std::collections::BTreeMap;

/// Raw high-resolution mesh produced by sparse GPU Dual Contouring.
#[derive(Debug, Clone)]
pub struct DenseMesh {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    /// Categorical part ID for each triangle (from `@part N name`).
    pub tri_parts: Vec<i32>,
    /// Whether each triangle belongs to a transmissive (glass) surface.
    pub tri_glass: Vec<bool>,
    /// Cell size in metres of the dual contouring grid.
    pub cell: f32,
}

/// Low-poly remeshed, normal-split, UV-unwrapped, MikkTSpace-tangent mesh ready for baking & GLB export.
#[derive(Debug, Clone)]
pub struct GameMesh {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    /// MikkTSpace tangent (xyz) + bitangent sign (w = +1 or -1).
    pub tan: Vec<[f32; 4]>,
    /// UV coordinates in [0, 1] with V = 0 at bottom (OpenGL convention); flipped to V = 0 at top for glTF.
    pub uv: Vec<[f32; 2]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_parts: Vec<i32>,
    pub tri_glass: Vec<bool>,
}

/// Face in a quad-dominant mesh (either a 4-vertex quad or remaining 3-vertex triangle).
#[derive(Debug, Clone, Copy)]
pub enum PolyFace {
    Tri([u32; 3]),
    Quad([u32; 4]),
}

/// Quad-dominant mesh converted from a decimated `GameMesh` (preserving exact UVs, normals, and parts)
/// for clean downstream sculpting, subdivision, and rigging handoff in Blender.
#[derive(Debug, Clone)]
pub struct QuadMesh {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub faces: Vec<PolyFace>,
    pub face_parts: Vec<i32>,
    pub face_glass: Vec<bool>,
    pub quad_count: usize,
    pub tri_count: usize,
}

/// Baked 8-bit RGB texture maps (row 0 = top of image, standard PNG / glTF layout).
#[derive(Debug, Clone)]
pub struct BakedMaps {
    pub size: u32,
    /// sRGB base color (RGB8).
    pub base_color: Vec<u8>,
    /// Linear ORM: R = ambient occlusion, G = roughness, B = metallic (RGB8).
    pub orm: Vec<u8>,
    /// Tangent-space normal map in MikkTSpace (RGB8, [0..255] mapped from [-1..1]).
    pub normal: Vec<u8>,
    /// Optional linear transmission map (RGB8, R = transmission) when glass is present.
    pub transmission: Option<Vec<u8>>,
    /// Optional sRGB emission map (RGB8) and peak emission strength when emissive > 0.
    pub emission: Option<(Vec<u8>, f32)>,
    /// Optional linear clearcoat & sheen map (RGB8: R = coat, G = coatRough, B = sheen).
    pub coat_sheen: Option<Vec<u8>>,
}

/// Part name table parsed from `// @part N name` comments.
pub type PartNames = BTreeMap<i32, String>;
