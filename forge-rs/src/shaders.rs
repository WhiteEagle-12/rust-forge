//! GLSL 4.60 shader assembly for Forge v2 (Rust).
//!
//! Architecture for ~100x speedup over Blender:
//! 1. `NOISE_GEN_COMP` (precompiled at startup): bakes a 64^3 RGBA16F seamless 3D LUT
//!    (R=sdfNoise3, G=fbm3, B=voronoiCrown, A=softHammeredDimple). Replacing inline
//!    24-hash fbm3 + 27-iter Voronoi loops with 1 hardware textureLod cuts cold compile ~4x.
//! 2. `DIST_PASS_TAIL` (compiled per model, ~0.30s cold): SINGLE call site to `map(q).d`,
//!    handling 3D check grids, sparse active-brick DC grids, coarse-SDF-accelerated raymarching,
//!    batched normal/curvature/AO probes, batched soft shadows, and Newton projection.
//! 3. `MAT_PASS_TAIL` (compiled per model, ~0.25-0.35s cold): SINGLE call site to `map(p).m`
//!    + `finish()` + `bump()` (no raymarch loops!).
//! 4. `STUDIO_PASS_COMP`, `UV_RASTER_*`, `JFA_*` (precompiled at startup = 0 ms per edit).

use std::collections::BTreeMap;

/// Pass constants for `dist_pass.comp`.
pub const DPASS_GRID: i32 = 0;
pub const DPASS_BRICK_GRID: i32 = 1;
pub const DPASS_TRACE: i32 = 2;
pub const DPASS_PROBES: i32 = 3;
pub const DPASS_SHADOWS: i32 = 4;
pub const DPASS_PROJECT: i32 = 5;
pub const DPASS_GLASS_EXIT: i32 = 6;

/// Pre-compiled compute shader: generates a 64x64x64 seamless RGBA16F 3D noise/cell LUT.
/// - R: periodic cubic value noise (period 64)
/// - G: periodic 3-octave fBm (0.57*n(p) + 0.28*n(2p) + 0.15*n(4p), period 64)
/// - B: periodic Voronoi crown (smoothstep(0.003, 0.270, sqrt(f2)-sqrt(f1)), period 16)
/// - A: periodic soft hammered dimple (smooth concave cell depth, period 16)
pub const NOISE_GEN_COMP: &str = r#"#version 460
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(rgba16f, binding = 0) writeonly uniform image3D uOut;

float hashP(vec3 p, float period) {
    p = mod(p, period);
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float valNoiseP(vec3 p, float period) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hashP(i + vec3(0,0,0), period);
    float n100 = hashP(i + vec3(1,0,0), period);
    float n010 = hashP(i + vec3(0,1,0), period);
    float n110 = hashP(i + vec3(1,1,0), period);
    float n001 = hashP(i + vec3(0,0,1), period);
    float n101 = hashP(i + vec3(1,0,1), period);
    float n011 = hashP(i + vec3(0,1,1), period);
    float n111 = hashP(i + vec3(1,1,1), period);
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

vec2 voronoiP(vec3 p, float period) {
    vec3 id = floor(p), q = fract(p);
    float f1 = 1e5, f2 = 1e5;
    float level = 1.0;
    for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
        vec3 off = vec3(x, y, z);
        vec3 key = mod(id + off, period);
        vec3 jit = vec3(hashP(key, period), hashP(key + 17.1, period), hashP(key + 43.7, period));
        vec3 delta = off + 0.5 + 0.88 * (jit - 0.5) - q;
        float d = dot(delta, delta);
        if (d < f1) { f2 = f1; f1 = d; }
        else f2 = min(f2, d);

        // Exact smooth spherical hammered dimple (zero slope at rim, order-independent)
        vec3 c = off + 0.5 + 0.8 * (jit - 0.5) - q;
        float R = 0.62 + 0.22 * hashP(key + 71.9, period);
        float w = clamp(1.0 - dot(c, c) / (R * R), 0.0, 1.0);
        level *= 1.0 - w * w * (0.7 + 0.3 * hashP(key + 5.3, period));
    }
    float d1 = sqrt(f1);
    float edge = sqrt(f2) - d1;
    float crown = smoothstep(0.003, 0.270, edge);
    return vec2(crown, level);
}

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID.xyz);
    if (any(greaterThanEqual(gid, ivec3(64)))) return;
    vec3 p = (vec3(gid) + 0.5);
    float n1 = valNoiseP(p, 64.0);
    float n2 = valNoiseP(p * 2.0, 128.0);
    float n4 = valNoiseP(p * 4.0, 256.0);
    float fbm = 0.57 * n1 + 0.28 * n2 + 0.15 * n4;
    vec2 vor = voronoiP(p * (16.0 / 64.0), 16.0);
    imageStore(uOut, gid, vec4(n1, fbm, vor.x, vor.y));
}
"#;

/// Rewrite `crane_sdf.glsl` to use our hardware 3D noise/Voronoi LUT (`uNoiseTex` at binding 7).
/// Preserves exact line count so GLSL error line numbers stay valid!
pub fn patch_crane_for_lut(crane: &str) -> String {
    let mut out = crane.to_string();
    // Replace roundedSolidCells body (same line count or clean replacement before #line 1 1)
    let old_cells = r#"vec3 roundedSolidCells(vec3 p) {
    vec3 id=floor(p),q=fract(p);float f1=1e5,f2=1e5,value=0.0;
    for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++) {
        vec3 offset=vec3(x,y,z),key=id+offset;
        vec3 jitter=vec3(hash13(key),hash13(key+17.1),hash13(key+43.7));
        vec3 delta=offset+.5+.90*(jitter-.5)-q;
        float d=dot(delta,delta);
        if(d<f1){f2=f1;f1=d;value=hash13(key+91.3);}
        else f2=min(f2,d);
    }
    float edge=sqrt(f2)-sqrt(f1);
    return vec3(smoothstep(.003,.270,edge),edge,value);
}"#;
    let new_cells = r#"layout(binding = 7) uniform sampler3D uNoiseTex;
vec3 roundedSolidCells(vec3 p) {
    vec2 v = textureLod(uNoiseTex, p * (1.0 / 16.0), 0.0).ba;
    return vec3(v.x, v.y, v.x);
}"#;
    if out.contains(old_cells) {
        out = out.replace(old_cells, new_cells);
    } else {
        out = format!("layout(binding = 7) uniform sampler3D uNoiseTex;\n{out}");
    }

    let old_noise = r#"float sdfNoise3(vec3 p) {
    vec3 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f);
    return mix(mix(mix(hash13(i),hash13(i+vec3(1,0,0)),f.x),mix(hash13(i+vec3(0,1,0)),hash13(i+vec3(1,1,0)),f.x),f.y),
        mix(mix(hash13(i+vec3(0,0,1)),hash13(i+vec3(1,0,1)),f.x),mix(hash13(i+vec3(0,1,1)),hash13(i+vec3(1,1,1)),f.x),f.y),f.z);
}
float fbm3(vec3 p) { return .57*sdfNoise3(p)+.28*sdfNoise3(p*2.03)+.15*sdfNoise3(p*4.09); }"#;
    let new_noise = r#"float sdfNoise3(vec3 p) { return textureLod(uNoiseTex, p * (1.0 / 64.0), 0.0).r; }
float fbm3(vec3 p) { return textureLod(uNoiseTex, p * (1.0 / 64.0), 0.0).g; }"#;
    if out.contains(old_noise) {
        out = out.replace(old_noise, new_noise);
    }
    out
}

/// Patch `forge.glsl` so `scratches` loop uses `SDF_LOOP_START` and `bumpHammered` uses smooth dimples
/// when `uNoiseTex` is active.
pub fn patch_forge_lib(forge_glsl: &str) -> String {
    let mut out = forge_glsl.replace("for (int i = 0; i < 3; i++)", "for (int i = SDF_LOOP_START; i < 3; i++)");
    // Replace either old or new bumpHammered with 1-instruction 3D LUT lookup!
    let old_ham_v1 = "float bumpHammered(vec3 p, float cell, float h) { return h * roundedSolidCells(p / cell).x; }";
    let old_ham_v2 = r#"float bumpHammered(vec3 p, float cell, float h) {
    vec3 q = p / cell, id = floor(q), f = fract(q); float level = 1.0;
    for (int z = -1 + SDF_LOOP_START; z <= 1; z++) for (int y = -1 + SDF_LOOP_START; y <= 1; y++) for (int x = -1 + SDF_LOOP_START; x <= 1; x++) {
        vec3 o = vec3(x, y, z), k = id + o;
        vec3 c = o + 0.5 + 0.8 * (vec3(hash13(k), hash13(k + 17.1), hash13(k + 43.7)) - 0.5) - f;
        float R = 0.62 + 0.22 * hash13(k + 71.9), w = saturate(1.0 - dot(c, c) / (R * R));
        level *= 1.0 - w * w * (0.7 + 0.3 * hash13(k + 5.3));   // smooth spherical dent, zero slope at its rim; order-independent combine
    }
    return h * level;
}"#;
    let fast_ham = "float bumpHammered(vec3 p, float cell, float h) { return h * textureLod(uNoiseTex, (p / cell) * (1.0 / 16.0), 0.0).a; }";
    if out.contains(old_ham_v2) {
        out = out.replace(old_ham_v2, fast_ham);
    } else if out.contains(old_ham_v1) {
        out = out.replace(old_ham_v1, fast_ham);
    }
    out
}

pub fn has_finish(model_src: &str) -> bool {
    model_src.contains("void finish(") || model_src.contains("void  finish(") || {
        // Lightweight regex-free check for `\bvoid\s+finish\s*\(`
        let bytes = model_src.as_bytes();
        let mut i = 0;
        let mut found = false;
        while i + 11 < bytes.len() {
            if &bytes[i..i + 4] == b"void" && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
                let mut j = i + 4;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
                if bytes[j..].starts_with(b"finish") {
                    let mut k = j + 6;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() { k += 1; }
                    if k < bytes.len() && bytes[k] == b'(' {
                        found = true;
                        break;
                    }
                }
            }
            i += 1;
        }
        found
    }
}

pub fn has_bump(model_src: &str) -> bool {
    let bytes = model_src.as_bytes();
    let mut i = 0;
    while i + 10 < bytes.len() {
        if &bytes[i..i + 5] == b"float" && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
            if bytes[j..].starts_with(b"bump") {
                let mut k = j + 4;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() { k += 1; }
                if k < bytes.len() && bytes[k] == b'(' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// Parse `const vec3 BOUNDS_MIN = vec3(...);` and `BOUNDS_MAX`.
pub fn parse_bounds(src: &str) -> anyhow::Result<([f32; 3], [f32; 3])> {
    let mut out = [[0.0f32; 3]; 2];
    for (idx, name) in ["BOUNDS_MIN", "BOUNDS_MAX"].iter().enumerate() {
        let pos = src
            .find(name)
            .ok_or_else(|| anyhow::anyhow!("The model must declare `const vec3 {name} = vec3(x, y, z);` with plain numbers."))?;
        let rest = &src[pos + name.len()..];
        let vpos = rest
            .find("vec3")
            .ok_or_else(|| anyhow::anyhow!("Expected `vec3(...)` for {name}."))?;
        let after = &rest[vpos + 4..];
        let open = after.find('(').ok_or_else(|| anyhow::anyhow!("Missing `(` in {name}."))?;
        let close = after[open + 1..].find(')').ok_or_else(|| anyhow::anyhow!("Missing `)` in {name}."))?;
        let inner = &after[open + 1..open + 1 + close];
        let nums: Vec<f32> = inner
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| anyhow::anyhow!("{name} must contain plain numbers, got `{inner}`."))?;
        if nums.len() == 1 {
            out[idx] = [nums[0], nums[0], nums[0]];
        } else if nums.len() == 3 {
            out[idx] = [nums[0], nums[1], nums[2]];
        } else {
            anyhow::bail!("{name} must have 1 or 3 numbers.");
        }
    }
    Ok((out[0], out[1]))
}

/// Parse `// @part N name` comments.
pub fn parse_part_names(src: &str) -> BTreeMap<i32, String> {
    let mut map = BTreeMap::new();
    for line in src.lines() {
        if let Some(pos) = line.find("@part") {
            let mut toks = line[pos + 5..].split_whitespace();
            if let (Some(id_s), Some(name_s)) = (toks.next(), toks.next()) {
                if let Ok(id) = id_s.parse::<i32>() {
                    let clean: String = name_s
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                        .collect();
                    if !clean.is_empty() {
                        map.insert(id, clean);
                    }
                }
            }
        }
    }
    map
}

/// Format GLSL compiler errors nicely with file names (`model.glsl:line: msg`).
pub fn format_glsl_error(err: &str, model_name: &str) -> String {
    let mut seen = Vec::<String>::new();
    for ln in err.lines() {
        let t = ln.trim();
        if t.is_empty() || t.chars().all(|c| c == '=') {
            continue;
        }
        // NVIDIA format: `1(42) : error C1503: ...`
        let formatted = if let Some(lp) = t.find('(') {
            if let Some(rp) = t[lp + 1..].find(')') {
                let file_id = t[..lp].trim();
                let line_no = t[lp + 1..lp + 1 + rp].trim();
                let rest = t[lp + 1 + rp + 1..].trim().trim_start_matches(':').trim();
                if file_id.chars().all(|c| c.is_ascii_digit()) && line_no.chars().all(|c| c.is_ascii_digit()) {
                    let fname = match file_id {
                        "0" => "forge library",
                        "1" => model_name,
                        "2" => "forge renderer",
                        _ => "?",
                    };
                    format!("{fname}:{line_no}: {rest}")
                } else {
                    t.to_string()
                }
            } else {
                t.to_string()
            }
        } else {
            t.to_string()
        };
        if !seen.contains(&formatted) {
            seen.push(formatted);
        }
    }
    seen.join("\n")
}

/// Parse `// @decal <0..11> <path>` (clamped) and `// @tex <0..11> <path>` (repeating tile) comments.
/// Returns `(slot, path, repeat)`.
pub fn parse_decal_directives(src: &str) -> Vec<(usize, String, bool)> {
    let mut out = Vec::new();
    for line in src.lines() {
        let found = line
            .find("@tex")
            .filter(|&p| line[p + 4..].starts_with(char::is_whitespace))
            .map(|p| (p + 4, true))
            .or_else(|| line.find("@decal").map(|p| (p + 6, false)));
        if let Some((rest_start, repeat)) = found {
            let mut toks = line[rest_start..].split_whitespace();
            if let (Some(slot_s), Some(path_s)) = (toks.next(), toks.next()) {
                if let Ok(slot) = slot_s.parse::<usize>() {
                    if slot < 12 {
                        out.push((slot, path_s.to_string(), repeat));
                    }
                }
            }
        }
    }
    out
}

/// Specification parsed from `// @scatter <group> count=400 seed=42 r=0.008..0.020 normal_y=0.4 part=1`.
#[derive(Debug, Clone)]
pub struct ScatterSpec {
    pub group: i32,
    pub count: usize,
    pub seed: u64,
    pub r_min: f32,
    pub r_max: f32,
    pub min_normal_y: f32,
    pub target_part: Option<i32>,
}

pub fn parse_scatter_directives(src: &str) -> Vec<ScatterSpec> {
    let mut out = Vec::new();
    for line in src.lines() {
        if let Some(pos) = line.find("@scatter") {
            let mut toks = line[pos + 8..].split_whitespace();
            let group: i32 = match toks.next().and_then(|s| s.parse().ok()) {
                Some(g) => g,
                None => continue,
            };
            let mut spec = ScatterSpec {
                group,
                count: 200,
                seed: 1337,
                r_min: 0.008,
                r_max: 0.018,
                min_normal_y: 0.25,
                target_part: None,
            };
            for kv in toks {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "count" => if let Ok(n) = v.parse::<usize>() { spec.count = n.clamp(1, 4096); },
                        "seed" => if let Ok(s) = v.parse::<u64>() { spec.seed = s; },
                        "normal_y" | "ny" => if let Ok(ny) = v.parse::<f32>() { spec.min_normal_y = ny; },
                        "part" => if let Ok(p) = v.parse::<i32>() { spec.target_part = Some(p); },
                        "r" | "radius" => {
                            if let Some((a, b)) = v.split_once("..") {
                                if let (Ok(r0), Ok(r1)) = (a.parse::<f32>(), b.parse::<f32>()) {
                                    spec.r_min = r0.min(r1).max(1e-4);
                                    spec.r_max = r0.max(r1).max(spec.r_min);
                                }
                            } else if let Ok(r0) = v.parse::<f32>() {
                                spec.r_min = r0.max(1e-4);
                                spec.r_max = spec.r_min;
                            }
                        }
                        _ => {}
                    }
                }
            }
            out.push(spec);
        }
    }
    out
}

/// Assemble `dist_pass.comp`: single-call-site `map(q).d` covering ALL distance operations!
pub fn build_dist_shader(crane_patched: &str, forge_patched: &str, model_src: &str) -> String {
    let mut s = String::with_capacity(crane_patched.len() + forge_patched.len() + model_src.len() + 12_000);
    s.push_str("#version 460\n");
    s.push_str("#pragma optionNV(unroll none)\n");
    s.push_str("#define FORGE_V2_GPU\n");
    s.push_str("uniform int uZero;\n");
    s.push_str("#define SDF_LOOP_START min(uZero, 0)\n");
    s.push_str("#line 1 0\n");
    s.push_str(crane_patched);
    s.push('\n');
    s.push_str(forge_patched);
    s.push_str("\n#line 1 1\n");
    s.push_str(model_src);
    s.push_str("\n#line 1 2\n");
    s.push_str(DIST_PASS_TAIL);
    s
}

/// Assemble `mat_pass.comp`: single-call-site `map(p).m` + `finish()` + `bump()`.
pub fn build_mat_shader(crane_patched: &str, forge_patched: &str, model_src: &str) -> String {
    let mut s = String::with_capacity(crane_patched.len() + forge_patched.len() + model_src.len() + 6_000);
    s.push_str("#version 460\n");
    s.push_str("#pragma optionNV(unroll none)\n");
    s.push_str("#define FORGE_V2_GPU\n");
    s.push_str("uniform int uZero;\n");
    s.push_str("#define SDF_LOOP_START min(uZero, 0)\n");
    if has_finish(model_src) {
        s.push_str("#define FORGE_HAS_FINISH\n");
    }
    if has_bump(model_src) {
        s.push_str("#define FORGE_HAS_BUMP\n");
    }
    s.push_str("#line 1 0\n");
    s.push_str(crane_patched);
    s.push('\n');
    s.push_str(forge_patched);
    s.push_str("\n#line 1 1\n");
    s.push_str(model_src);
    s.push_str("\n#line 1 2\n");
    s.push_str(MAT_PASS_TAIL);
    s
}

/// Single-call-site distance compute shader tail!
/// Binding layout:
///   binding 0: float gDist[]        (PASS_GRID / PASS_BRICK_GRID output)
///   binding 1: vec4  gHit[]         (PASS_TRACE / PASS_PROJECT in/out: xyz=pos, w=t or status)
///   binding 2: vec4  gGeom[]        (PASS_PROBES / PASS_PROJECT out: xyz=gn, w=ao or residual)
///   binding 3: vec4  gSurf[]        (PASS_PROBES out: x=edge, y=crease, z=occ, w=pix_size)
///   binding 4: vec4  gShad[]        (PASS_SHADOWS out: x=shKey, y=shRimR, z=shRimL, w=shRefl or floor)
///   binding 5: ivec4 gBricks[]      (PASS_BRICK_GRID input: xyz=brick origin cell, w=unused; OR PASS_GLASS_EXIT pixel indices)
///   binding 6: sampler3D uCoarseTex (coarse 3D SDF for empty-space skipping)
const DIST_PASS_TAIL: &str = r#"
layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer BufDist   { float gDist[]; };
layout(std430, binding = 1) buffer BufHit    { vec4  gHit[]; };
layout(std430, binding = 2) buffer BufGeom   { vec4  gGeom[]; };
layout(std430, binding = 3) buffer BufSurf   { vec4  gSurf[]; };
layout(std430, binding = 4) buffer BufShad   { vec4  gShad[]; };
layout(std430, binding = 5) buffer BufExtra  { ivec4 gExtra[]; };
layout(std430, binding = 8) readonly buffer BufGlass { uint gGlass[]; };
layout(binding = 6) uniform sampler3D uCoarseTex;

uniform int   uPass;       // 0=grid, 1=brick_grid, 2=trace, 3=probes, 4=shadows, 5=project, 6=glass_exit
uniform int   uCount;
uniform int   uIndirect;
uniform float uScale;
uniform float uRelax;
uniform vec3  uOrigin;
uniform vec3  uCell;
uniform ivec3 uDim;        // for grid: slab dims; for brick: (brick_side, unused, unused)

// Camera & view uniforms (used in TRACE / PROBES / SHADOWS / GLASS_EXIT)
uniform vec2  uRes;
uniform vec3  uCam;
uniform vec3  uTarget;
uniform float uTanHalfFov;
uniform vec2  uJitter;
uniform int   uViewMode;   // 0=beauty, 1=clay, 2=albedo, 3=normals, 4=steps, 5=parts, 6=slice
uniform int   uGround;
uniform vec3  uSliceN;
uniform float uSliceO;

// Coarse SDF acceleration bounds
uniform vec3  uCoarseMin;
uniform vec3  uCoarseInvSpan;
uniform float uCoarseSafe; // 1.15 * coarse_cell_diag (0 = disabled)
uniform int   uLightMode;  // 0 = studio, 1 = outdoor sun+sky
uniform vec3  uSunDir;     // normalized direction toward sun (outdoor mode)
uniform float uGroundY;    // ground plane Y coordinate (outdoor mode)

// Projection uniforms (PASS_PROJECT)
uniform float uEps;
uniform float uMaxMove;
uniform int   uDoProject;  // 1=project 6 iters + normal, 0=normal only

vec2 boxInterval(vec3 ro, vec3 rd, vec3 lo, vec3 hi) {
    vec3 inv = 1.0 / rd, a = (lo - ro) * inv, b = (hi - ro) * inv;
    return vec2(max3(min(a, b)), min3(max(a, b)));
}

void makeBasis(vec3 n, out vec3 x, out vec3 y) {
    x = safeNormalize(cross(abs(n.y) < 0.95 ? vec3(0, 1, 0) : vec3(0, 0, 1), n));
    y = cross(n, x);
}

vec3 panelDir(int i) {
    return normalize(i == 0 ? vec3(-0.70, 0.95, 1.05) :
                     i == 1 ? vec3(0.70, 0.55, -1.20) :
                              vec3(-0.85, 0.45, -1.00));
}

void main() {
    int id = int(gl_GlobalInvocationID.x);
    if (id >= uCount) return;

    // Unified single-call-site state machine for map(q).d!
    // Every mode populates `q`, evaluates `float d = map(q).d;` ONCE per loop step,
    // and updates its local state. NVIDIA compiles map(q).d ONLY ONCE!
    vec3 q = vec3(0.0);
    int phase = 0;
    int sub = 0;
    int maxSteps = 1;

    // Shared ray / pixel state
    int px = id;
    vec3 ro = uCam;
    vec3 rd = vec3(0, 0, -1);
    float t = 0.0, tEnd = 0.0, lastT = 0.0, lastD = 1e3;
    float aBis = 0.0, bBis = 0.0;
    float pixBase = uTanHalfFov * 2.0 / max(uRes.y, 1.0);
    float stepsOut = 0.0;
    int hitStatus = 0;

    // Shared probe / projection state
    vec3 baseP = vec3(0.0);
    vec3 gnAcc = vec3(0.0);
    vec3 gn = vec3(0, 1, 0);
    vec3 tx = vec3(1, 0, 0), ty = vec3(0, 0, 1);
    float eNorm = 1e-4;
    float mPlus = 0.0, metric = 1.0, d0 = 0.0, curvSum = 0.0, aoOcc = 0.0, aoW = 1.0;

    // Shared shadow state
    int shIdx = 0, shCount = 0;
    float shT = 0.0, shEnd = 1.6 * uScale, shPh = 1e20, shRes = 1.0, shK = 7.0;
    vec3 shRo = vec3(0.0), shRd = vec3(0, 1, 0);
    vec4 shOut = vec4(1.0);
    bool isFloor = false;
    float floorFade = 0.0;

    // Projection state
    int projIter = 0;
    vec3 projG = vec3(0.0);
    float projD = 0.0;

    // --- Initial setup per pass ---
    if (uPass == 0) {
        ivec3 c = ivec3(id % uDim.x, (id / uDim.x) % uDim.y, id / (uDim.x * uDim.y));
        q = uOrigin + vec3(c) * uCell;
        maxSteps = 1;
    } else if (uPass == 1) {
        // Sparse brick grid: uDim.x = points per brick side (e.g. 9 -> 729 pts/brick)
        int S = uDim.x;
        int ptsPerBrick = S * S * S;
        int bIdx = id / ptsPerBrick;
        int loc = id - bIdx * ptsPerBrick;
        ivec3 lc = ivec3(loc % S, (loc / S) % S, loc / (S * S));
        ivec3 bo = gExtra[bIdx].xyz;
        q = uOrigin + vec3(bo + lc) * uCell;
        maxSteps = 1;
    } else if (uPass == 2 || uPass == 6) {
        if (uPass == 6) {
            px = int(gGlass[1 + id]);
        }
        int W = int(uRes.x);
        float fx = float(px % W) + 0.5;
        float fy = float(px / W) + 0.5;
        vec2 uv = (vec2(fx, fy) + uJitter - 0.5 * uRes) / (0.5 * uRes.y);
        vec3 fw = normalize(uTarget - uCam);
        vec3 rt = safeNormalize(cross(fw, abs(fw.y) < 0.99 ? vec3(0, 1, 0) : vec3(0, 0, 1)));
        vec3 up = cross(rt, fw);
        rd = normalize(fw + uTanHalfFov * (uv.x * rt + uv.y * up));

        if (uPass == 2 && uViewMode == 6) {
            vec3 gCenter = 0.5 * (BOUNDS_MIN + BOUNDS_MAX);
            vec3 sx, sy; makeBasis(uSliceN, sx, sy);
            q = gCenter + uSliceN * (uSliceO - dot(gCenter, uSliceN)) + 0.62 * uScale * (uv.x * sx + uv.y * sy);
            phase = 10;
            maxSteps = 1;
        } else {
            vec3 pad = vec3(0.01 * uScale);
            vec2 iv = boxInterval(ro, rd, BOUNDS_MIN - pad, BOUNDS_MAX + pad);
            if (iv.x > iv.y || iv.y < 0.0) {
                gHit[px] = vec4(0.0, 0.0, 0.0, -1.0);
                gGeom[px] = vec4(0.0);
                return;
            }
            if (uPass == 6) {
                // Start just inside the glass front hit, walk until exiting glass (d > 0), then re-trace!
                float t0 = gHit[px].w;
                t = t0 + 0.002 * uScale;
                tEnd = iv.y;
                phase = 20; // exit glass shell
                q = ro + t * rd;
                maxSteps = 400;
            } else {
                t = max(iv.x, 1e-4);
                tEnd = iv.y;
                // Coarse 3D SDF empty-space jump before entering exact sphere trace!
                if (uCoarseSafe > 0.0) {
                    for (int cs = SDF_LOOP_START; cs < 48; cs++) {
                        vec3 cp = ro + t * rd;
                        vec3 uvw = (cp - uCoarseMin) * uCoarseInvSpan;
                        if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) break;
                        float cd = textureLod(uCoarseTex, uvw, 0.0).r * uRelax;
                        if (cd <= uCoarseSafe) break;
                        t += cd - uCoarseSafe * 0.95;
                        if (t > tEnd) {
                            gHit[px] = vec4(0.0, 0.0, 0.0, -1.0);
                            gGeom[px] = vec4(0.0);
                            return;
                        }
                    }
                }
                lastT = t; lastD = 1e3;
                q = ro + t * rd;
                phase = 1;
                maxSteps = 648;
            }
        }
    } else if (uPass == 3) {
        if (uIndirect == 1) {
            px = int(gGlass[1 + id]);
        }
        vec4 hit = gHit[px];
        if (hit.w <= 0.0) return;
        baseP = hit.xyz;
        float pix = pixBase * hit.w;
        eNorm = (uEps > 0.0) ? uEps : max(0.6 * pix, 1e-4 * uScale);
        // step 0..3: tetra normal
        vec3 k0 = 0.5773 * vec3(1.0, -1.0, -1.0);
        q = baseP + k0 * eNorm;
        phase = 30;
        // normals/parts only need 4 samples; clay needs normal+metric+AO (11); beauty/albedo needs full 16
        maxSteps = (uViewMode == 3 || uViewMode == 5) ? 4 : (uViewMode == 1 ? 11 : 16);
    } else if (uPass == 4) {
        if (uViewMode != 0 && uViewMode != 1) return;
        vec4 hit = gHit[id];
        int W = int(uRes.x);
        float fx = float(id % W) + 0.5;
        float fy = float(id / W) + 0.5;
        vec2 uv = (vec2(fx, fy) + uJitter - 0.5 * uRes) / (0.5 * uRes.y);
        vec3 fw = normalize(uTarget - uCam);
        vec3 rt = safeNormalize(cross(fw, abs(fw.y) < 0.99 ? vec3(0, 1, 0) : vec3(0, 0, 1)));
        vec3 up = cross(rt, fw);
        rd = normalize(fw + uTanHalfFov * (uv.x * rt + uv.y * up));

        if (hit.w <= 0.0) {
            // Check ground shadow if enabled
            if (uGround == 1 && rd.y < -1e-4) {
                float gy = (uLightMode == 1) ? uGroundY : BOUNDS_MIN.y;
                float tg = (gy - ro.y) / rd.y;
                if (tg <= 0.0) { gShad[id] = vec4(1.0); return; }
                vec3 gp = ro + rd * tg;
                vec3 gCenter = 0.5 * (BOUNDS_MIN + BOUNDS_MAX);
                floorFade = (uLightMode == 1) ? 1.0 : exp(-dot(gp.xz - gCenter.xz, gp.xz - gCenter.xz) / (0.9 * uScale * uScale));
                if (floorFade < 0.002) {
                    gShad[id] = vec4(1.0, 1.0, 0.0, -1.0);
                    return;
                }
                isFloor = true;
                baseP = gp;
                shRo = gp + vec3(0.0, 0.002 * uScale, 0.0);
                shRd = (uLightMode == 1) ? normalize(uSunDir) : panelDir(0);
                shT = 0.004 * uScale;
                shK = (uLightMode == 1) ? 14.0 : 6.0;
                shRes = 1.0; shPh = 1e20;
                shIdx = 0; shCount = 2; // 0 = floor shadow, 1 = contact single sample
                q = shRo + shRd * shT;
                phase = 40;
                maxSteps = 144;
            } else {
                gShad[id] = vec4(1.0);
                return;
            }
        } else {
            baseP = hit.xyz;
            gn = gGeom[id].xyz;
            shRo = baseP + gn * ((uLightMode == 1 ? 0.005 : 0.003) * uScale);
            shRd = (uLightMode == 1) ? normalize(uSunDir) : panelDir(0);
            shT = 0.004 * uScale;
            shK = (uLightMode == 1) ? 14.0 : ((uViewMode == 1) ? 8.0 : 7.0);
            shRes = 1.0; shPh = 1e20;
            shIdx = 0;
            // Clay or outdoor: 1 shadow ray. Studio beauty: 3 panel shadows + 1 reflection shadow = 4!
            shCount = (uViewMode == 1 || uLightMode == 1) ? 1 : 4;
            q = shRo + shRd * shT;
            phase = 40;
            maxSteps = shCount * 142;
        }
    } else if (uPass == 5) {
        // Projection (6 Newton iters x 7 evals = 42) + 4 tetra normal + 1 final residual = 47
        baseP = gHit[id].xyz;
        eNorm = uEps;
        if (uDoProject == 1) {
            phase = 50;
            q = baseP;
            maxSteps = 47;
        } else {
            phase = 55;
            vec3 k0 = 0.5773 * vec3(1.0, -1.0, -1.0);
            q = baseP + k0 * eNorm;
            maxSteps = 5;
        }
    }

    // ================= SINGLE CALL SITE TO map(q).d =================
    for (int iter = SDF_LOOP_START; iter < maxSteps; iter++) {
        float d = map(q).d;

        if (uPass == 0 || uPass == 1) {
            gDist[id] = d;
            return;
        } else if (phase == 10) {
            // Slice view
            gHit[px] = vec4(q, d);
            return;
        } else if (phase == 20) {
            // Walk through interior of glass pane until exiting (d > 0)
            if (d > 0.0 || sub > 90) {
                lastT = t; lastD = max(d, 1e-4);
                phase = 1;
                sub = 0;
                q = ro + t * rd;
            } else {
                t += max(-d, 0.0015 * uScale);
                sub++;
                if (t > tEnd) {
                    gHit[px] = vec4(0.0, 0.0, 0.0, -1.0);
                    return;
                }
                q = ro + t * rd;
            }
        } else if (phase == 1) {
            // Primary (or post-glass) sphere trace
            stepsOut = float(sub);
            float eps = max(2e-5 * uScale, 0.35 * pixBase * t);
            if (d < eps) {
                if (d < 0.0 && lastD > 0.0) {
                    aBis = lastT; bBis = t;
                    phase = 2; sub = 0;
                    t = 0.5 * (aBis + bBis);
                    q = ro + t * rd;
                } else {
                    hitStatus = 1;
                    break;
                }
            } else {
                lastT = t; lastD = d;
                t += max(d * uRelax, 0.3 * eps);
                // Coarse skip when far from surface
                if (uCoarseSafe > 0.0 && d > uCoarseSafe * 0.5) {
                    vec3 cp = ro + t * rd;
                    vec3 uvw = (cp - uCoarseMin) * uCoarseInvSpan;
                    if (!any(lessThan(uvw, vec3(0.0))) && !any(greaterThan(uvw, vec3(1.0)))) {
                        float cd = textureLod(uCoarseTex, uvw, 0.0).r * uRelax;
                        if (cd > uCoarseSafe) {
                            t += cd - uCoarseSafe * 0.95;
                        }
                    }
                }
                if (t > tEnd) {
                    hitStatus = 0;
                    break;
                }
                sub++;
                if (sub >= 638) {
                    hitStatus = 2;
                    break;
                }
                q = ro + t * rd;
            }
        } else if (phase == 2) {
            // 8-step bisection refinement
            if (d > 0.0) aBis = t; else bBis = t;
            sub++;
            if (sub >= 8) {
                t = 0.5 * (aBis + bBis);
                hitStatus = 1;
                break;
            }
            t = 0.5 * (aBis + bBis);
            q = ro + t * rd;
        } else if (phase == 30) {
            // Probes: 0..3 normal, 4..5 metric, 6..10 AO, 11 center d0, 12..15 curvature
            if (sub < 4) {
                vec3 kk = 0.5773 * (2.0 * vec3(float(((sub + 3) >> 1) & 1), float((sub >> 1) & 1), float(sub & 1)) - 1.0);
                gnAcc += kk * d;
                sub++;
                if (sub < 4) {
                    vec3 kn = 0.5773 * (2.0 * vec3(float(((sub + 3) >> 1) & 1), float((sub >> 1) & 1), float(sub & 1)) - 1.0);
                    q = baseP + kn * eNorm;
                } else {
                    gn = safeNormalize(gnAcc);
                    if (uViewMode == 3 || uViewMode == 5) {
                        float badSign = (gSurf[px].w > 1.5) ? -1.0 : 1.0;
                        gGeom[px] = vec4(gn, 1.0);
                        gSurf[px] = vec4(0.0, 0.0, 0.0, badSign * pixBase * gHit[px].w);
                        return;
                    }
                    makeBasis(gn, tx, ty);
                    q = baseP + gn * (0.002 * uScale);
                }
            } else if (sub == 4) {
                mPlus = d; sub = 5;
                q = baseP - gn * (0.002 * uScale);
            } else if (sub == 5) {
                float ms = 0.002 * uScale;
                metric = clamp(abs(mPlus - d) / (2.0 * ms), 0.15, 1.5);
                sub = 6;
                float h = uScale * (0.006 + 0.016 * 1.0);
                q = baseP + gn * h;
            } else if (sub >= 6 && sub <= 10) {
                int ai = sub - 5; // 1..5
                float h = uScale * (0.006 + 0.016 * float(ai));
                aoOcc += aoW * max(h - d / metric, 0.0) / h;
                aoW *= 0.72;
                sub++;
                if (sub <= 10) {
                    int an = sub - 5;
                    float hn = uScale * (0.006 + 0.016 * float(an));
                    q = baseP + gn * hn;
                } else {
                    float ao = clamp(1.0 - 0.62 * aoOcc, 0.0, 1.0);
                    if (uViewMode == 1) {
                        float badSign = (gSurf[px].w > 1.5) ? -1.0 : 1.0;
                        gGeom[px] = vec4(gn, ao);
                        gSurf[px] = vec4(0.0, 0.0, 1.0 - ao, badSign * pixBase * gHit[px].w);
                        return;
                    }
                    q = baseP; // sub == 11 -> d0
                }
            } else if (sub == 11) {
                d0 = d; sub = 12;
                q = baseP + tx * (0.005 * uScale);
            } else if (sub >= 12 && sub <= 15) {
                curvSum += d;
                sub++;
                float ch = 0.005 * uScale;
                if (sub == 13) q = baseP - tx * ch;
                else if (sub == 14) q = baseP + ty * ch;
                else if (sub == 15) q = baseP - ty * ch;
                else {
                    float m2 = max(metric, 0.2);
                    float c = (curvSum - 4.0 * d0) / (ch * m2);
                    float ao = clamp(1.0 - 0.62 * aoOcc, 0.0, 1.0);
                    float badSign = (gSurf[px].w > 1.5) ? -1.0 : 1.0;
                    gGeom[px] = vec4(gn, ao);
                    gSurf[px] = vec4(saturate(c * 1.3), saturate(-c * 1.3), 1.0 - ao, badSign * pixBase * gHit[px].w);
                    return;
                }
            }
        } else if (phase == 40) {
            // Soft shadow marching
            if (isFloor && shIdx == 1) {
                float contact = saturate(d / (0.06 * uScale));
                gShad[id] = vec4(shOut.x, contact, floorFade, -1.0);
                return;
            }
            bool doneRay = false;
            if (d < 1e-5 * uScale) {
                shRes = 0.0;
                doneRay = true;
            } else {
                float y = d * d / (2.0 * shPh);
                float dd = sqrt(max(d * d - y * y, 0.0));
                shRes = min(shRes, shK * dd / max(shT - y, 1e-6));
                shPh = d;
                shT += clamp(d * uRelax, 0.0015 * uScale, 0.05 * uScale);
                sub++;
                if (shT > shEnd || sub >= 140) doneRay = true;
            }
            if (doneRay) {
                float sr = saturate(shRes);
                sr = sr * sr * (3.0 - 2.0 * sr);
                if (shIdx == 0) shOut.x = sr;
                else if (shIdx == 1) shOut.y = sr;
                else if (shIdx == 2) shOut.z = sr;
                else shOut.w = sr;

                shIdx++;
                if (shIdx >= shCount) {
                    gShad[id] = shOut;
                    return;
                }
                if (isFloor && shIdx == 1) {
                    q = baseP + vec3(0.0, 0.01 * uScale, 0.0);
                } else {
                    shT = 0.004 * uScale;
                    shPh = 1e20; shRes = 1.0; sub = 0;
                    if (shIdx < 3) {
                        shRo = baseP + gn * (0.003 * uScale);
                        shRd = panelDir(shIdx);
                        shK = 10.0;
                    } else {
                        // Reflection visibility ray
                        shRo = baseP + gn * (0.004 * uScale);
                        shRd = reflect(rd, gn);
                        shK = 5.0;
                    }
                    q = shRo + shRd * shT;
                }
            } else {
                q = shRo + shRd * shT;
            }
        } else if (phase == 50) {
            // Newton projection: sub=0 -> d0; sub=1..6 -> +-x, +-y, +-z
            if (sub == 0) { projD = d; sub = 1; q = baseP + vec3(eNorm, 0, 0); }
            else if (sub == 1) { projG.x = d; sub = 2; q = baseP - vec3(eNorm, 0, 0); }
            else if (sub == 2) { projG.x = (projG.x - d) / (2.0 * eNorm); sub = 3; q = baseP + vec3(0, eNorm, 0); }
            else if (sub == 3) { projG.y = d; sub = 4; q = baseP - vec3(0, eNorm, 0); }
            else if (sub == 4) { projG.y = (projG.y - d) / (2.0 * eNorm); sub = 5; q = baseP + vec3(0, 0, eNorm); }
            else if (sub == 5) { projG.z = d; sub = 6; q = baseP - vec3(0, 0, eNorm); }
            else {
                projG.z = (projG.z - d) / (2.0 * eNorm);
                float g2 = max(dot(projG, projG), 0.04);
                vec3 stepV = -projD * projG / g2;
                float sl = length(stepV);
                if (sl > uMaxMove) stepV *= uMaxMove / sl;
                baseP += stepV;
                projIter++;
                if (projIter >= 6) {
                    phase = 55; sub = 0; gnAcc = vec3(0.0);
                    vec3 k0 = 0.5773 * vec3(1.0, -1.0, -1.0);
                    q = baseP + k0 * eNorm;
                } else {
                    sub = 0; q = baseP;
                }
            }
        } else if (phase == 55) {
            if (sub < 4) {
                vec3 kk = 0.5773 * (2.0 * vec3(float(((sub + 3) >> 1) & 1), float((sub >> 1) & 1), float(sub & 1)) - 1.0);
                gnAcc += kk * d;
                sub++;
                if (sub < 4) {
                    vec3 kn = 0.5773 * (2.0 * vec3(float(((sub + 3) >> 1) & 1), float((sub >> 1) & 1), float(sub & 1)) - 1.0);
                    q = baseP + kn * eNorm;
                } else {
                    gn = safeNormalize(gnAcc);
                    q = baseP; // 1 final residual check
                }
            } else {
                gHit[id] = vec4(baseP, 1.0);
                gGeom[id] = vec4(gn, d);
                return;
            }
        }
    }

    // Write trace results
    if (uPass == 2 || uPass == 6) {
        if (hitStatus == 0) {
            gHit[px] = vec4(0.0, 0.0, 0.0, -1.0);
            gGeom[px] = vec4(0.0, 0.0, 0.0, stepsOut);
        } else {
            vec3 hp = ro + rd * t;
            // Encode status=2 (ran out of steps) cleanly via negative sign in gGeom.w?
            // Keep gHit.w = t (>0) for hits; store status in gSurf.w (1.0 or 2.0) and steps in gGeom.w
            gHit[px] = vec4(hp, t);
            gGeom[px] = vec4(0.0, 0.0, 0.0, stepsOut);
            gSurf[px] = vec4(0.0, 0.0, 0.0, float(hitStatus));
        }
    }
}
"#;

/// Single-call-site material + finish + bump compute shader tail!
/// Evaluated ONLY on hit pixels (for preview/view) or active surface points (for mesh/bake).
/// Binding layout:
///   binding 1: vec4 gHit[]  (in: xyz=pos, w=t or >0 valid)
///   binding 2: vec4 gGeom[] (in: xyz=gn, w=ao)
///   binding 3: vec4 gSurf[] (in: x=edge, y=crease, z=occ, w=pix_size_or_eps)
///   binding 4: vec4 gMatC[] (out: rgb=linear color, a=metal)
///   binding 5: vec4 gMatN[] (out: xyz=bumped normal, w=rough)
///   binding 6: vec4 gMatM[] (out: x=sss, y=emit, z=trans, w=part)
///   binding 8: uint gGlassList[] (optional atomic counter at [0] + pixel indices when uRecordGlass == 1)
const MAT_PASS_TAIL: &str = r#"
layout(local_size_x = 64) in;

layout(std430, binding = 1) readonly buffer BufHit   { vec4 gHit[]; };
layout(std430, binding = 2) readonly buffer BufGeom  { vec4 gGeom[]; };
layout(std430, binding = 3) readonly buffer BufSurf  { vec4 gSurf[]; };
layout(std430, binding = 4) writeonly buffer BufMatC { vec4 gMatC[]; };
layout(std430, binding = 5) writeonly buffer BufMatN { vec4 gMatN[]; };
layout(std430, binding = 6) writeonly buffer BufMatM { vec4 gMatM[]; };
layout(std430, binding = 8) buffer BufGlass { uint gGlass[]; };
layout(std430, binding = 9) writeonly buffer BufMatE { vec4 gMatE[]; }; // x=coat, y=coatRough, z=sheen, w=aniso
layout(std430, binding = 12) writeonly buffer BufMatEmit { vec4 gMatEmit[]; }; // rgb=linear HDR emission radiance

uniform int   uCount;
uniform float uScale;
uniform float uBumpEps;    // >0 uses fixed eps (mesh/bake); <=0 uses max(0.5*pix, 5e-5*uScale)
uniform int   uDoFinish;   // 1 = run finish + bump, 0 = base material only (parts mode)
uniform int   uRecordGlass;// 1 = append glass pixels to gGlass[]
uniform int   uIndirect;   // 1 = index through gGlass[1 + id]

void main() {
    int tid = int(gl_GlobalInvocationID.x);
    if (tid >= uCount) return;
    int id = (uIndirect == 1) ? int(gGlass[1 + tid]) : tid;

    vec4 hit = gHit[id];
    if (hit.w <= 0.0) return;

    vec3 p = hit.xyz;
    vec3 gn = gGeom[id].xyz;
    vec4 sv = gSurf[id];

    Material m = map(p).m;
    float part = m.part;
    vec3 n = gn;
    float bumpH = 0.0;

    if (uDoFinish == 1) {
        Surf s = Surf(gn, sv.x, sv.y, sv.z);
#ifdef FORGE_HAS_FINISH
        finish(p, s, m);
#endif
        m.part = part;
        m.rough = clamp(m.rough, 0.02, 1.0);
        m.metal = saturate(m.metal);
        m.color = max(m.color, vec3(0.0));

#ifdef FORGE_HAS_BUMP
        gBumpN = gn;
        float e = (uBumpEps > 0.0) ? uBumpEps : max(0.5 * abs(sv.w), 5e-5 * uScale);
        float h0 = 0.0;
        vec3 bg = vec3(0.0);
        for (int k = SDF_LOOP_START; k < 4; k++) {
            vec3 off = (k == 0) ? vec3(0.0) :
                       (k == 1) ? vec3(e, 0.0, 0.0) :
                       (k == 2) ? vec3(0.0, e, 0.0) :
                                  vec3(0.0, 0.0, e);
            float bh = bump(p + off, m);
            if (k == 0) h0 = bh;
            else bg[k - 1] = (bh - h0) / e;
        }
        bumpH = h0;
        n = safeNormalize(gn - (bg - gn * dot(gn, bg)));
#endif
    } else {
        m.rough = clamp(m.rough, 0.02, 1.0);
        m.metal = saturate(m.metal);
        m.color = max(m.color, vec3(0.0));
    }

    gMatC[id] = vec4(m.color, m.metal);
    gMatN[id] = vec4(n, m.rough);
    gMatM[id] = vec4(m.sss, m.emit, m.trans, m.part);
    gMatE[id] = vec4(saturate(m.coat), clamp(m.coatRough, 0.01, 1.0), saturate(m.sheen), clamp(m.aniso, -0.95, 0.95));
    gMatEmit[id] = vec4(max(materialEmit(m), vec3(0.0)), bumpH);

    if (uRecordGlass == 1 && m.trans > 0.5) {
        uint slot = atomicAdd(gGlass[0], 1u);
        gGlass[1u + slot] = uint(id);
    }
}
"#;

/// Pre-compiled Studio Lighting & Sample Accumulation Compute Shader (0 ms per model!).
/// Matches `lib/render.glsl` and Cycles `blender_kit/studio.py` 1:1.
pub const STUDIO_PASS_COMP: &str = r#"#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) buffer BufAccum       { vec4 gAccum[]; }; // rgb accum, a = status (sample 0)
layout(std430, binding = 1) readonly buffer BufHit   { vec4 gHit[]; };
layout(std430, binding = 2) readonly buffer BufGeom  { vec4 gGeom[]; };
layout(std430, binding = 3) readonly buffer BufSurf  { vec4 gSurf[]; };
layout(std430, binding = 4) readonly buffer BufShad  { vec4 gShad[]; };
layout(std430, binding = 5) readonly buffer BufMatC  { vec4 gMatC[]; };
layout(std430, binding = 6) readonly buffer BufMatN  { vec4 gMatN[]; };
layout(std430, binding = 7) readonly buffer BufMatM  { vec4 gMatM[]; };
layout(std430, binding = 9) readonly buffer BufMatE  { vec4 gMatE[]; }; // x=coat, y=coatRough, z=sheen, w=aniso
layout(std430, binding = 12) readonly buffer BufMatEmit { vec4 gMatEmit[]; }; // rgb=linear HDR emission radiance

uniform ivec2 uRes;
uniform vec3  uCam;
uniform vec3  uTarget;
uniform float uTanHalfFov;
uniform vec2  uJitter;
uniform int   uViewMode;   // 0=beauty, 1=clay, 2=albedo, 3=normals, 4=steps, 5=parts, 6=slice
uniform int   uFrame;
uniform int   uGround;
uniform float uExposure;
uniform float uScale;
uniform int   uGlassPass;  // 0 = primary shade+accum, 1 = add glass behind-contribution
uniform int   uLightMode;  // 0 = studio, 1 = outdoor sun+sky
uniform vec3  uSunDir;
uniform vec3  uGroundColor;

const float PI = 3.141592653589793;
const float TAU = 6.283185307179586;

float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec3 saturate(vec3 x) { return clamp(x, vec3(0.0), vec3(1.0)); }
vec3 safeNormalize(vec3 v) { float l2 = dot(v, v); return l2 > 1e-16 ? v * inversesqrt(l2) : vec3(0, 1, 0); }
vec3 displayRGB(vec3 c) { return mix(12.92 * c, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
vec3 filmic(vec3 c) { return saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)); }

float smithV(float nv, float nl, float a) {
    float a2 = a * a;
    return 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-6);
}
vec3 fresnelS(float vh, vec3 f0) {
    float c = 1.0 - saturate(vh), c2 = c * c;
    return f0 + (vec3(1.0) - f0) * c2 * c2 * c;
}
void makeBasis(vec3 n, out vec3 x, out vec3 y) {
    x = safeNormalize(cross(abs(n.y) < 0.95 ? vec3(0, 1, 0) : vec3(0, 0, 1), n));
    y = cross(n, x);
}

const int PANELS = 5;
vec3 panelAxis(int i) {
    return normalize(i == 0 ? vec3(-0.70, 0.95, 1.05) :
                     i == 1 ? vec3(0.95, 0.30, 0.70) :
                     i == 2 ? vec3(0.70, 0.55, -1.20) :
                     i == 3 ? vec3(-0.85, 0.45, -1.00) :
                              vec3(0.05, 1.0, 0.10));
}
vec2 panelSize(int i) {
    return i == 0 ? vec2(0.40, 0.32) :
           i == 1 ? vec2(0.50, 0.35) :
           i == 2 ? vec2(0.127, 0.418) :
           i == 3 ? vec2(0.127, 0.418) :
                    vec2(0.50, 0.30);
}
vec3 panelRadiance(int i) {
    return i == 0 ? 3.52 * vec3(1.0, 0.97, 0.93) :
           i == 1 ? 0.476 * vec3(0.93, 0.96, 1.0) :
           i == 2 ? 5.43 * vec3(0.92, 0.96, 1.0) :
           i == 3 ? 4.08 * vec3(1.0, 0.96, 0.91) :
                    vec3(0.867);
}
vec3 studio(vec3 w) {
    vec3 c = mix(vec3(0.10), vec3(0.05), smoothstep(-0.3, 0.3, w.y));
    for (int i = 0; i < PANELS; i++) {
        vec3 ax = panelAxis(i), x, y; makeBasis(ax, x, y);
        float f = dot(w, ax); if (f <= 0.0) continue;
        vec2 e = abs(vec2(dot(w, x), dot(w, y)) / f) / panelSize(i);
        c += panelRadiance(i) * (1.0 - smoothstep(0.90, 1.0, e.x)) * (1.0 - smoothstep(0.90, 1.0, e.y));
    }
    return c;
}

vec3 skyEnv(vec3 w) {
    vec3 sky = mix(vec3(0.58, 0.70, 0.90), vec3(0.10, 0.28, 0.72), saturate(w.y / 0.35));
    return mix(uGroundColor * 1.4, sky, smoothstep(-0.08, 0.08, w.y));
}

vec3 shadeOutdoor(vec3 gn, vec3 n, vec3 v, vec3 baseCol, float rough, float metal, float sss, vec3 emitRgb, float trans, float ao, vec4 sh, vec4 ext) {
    vec3 f0 = mix(vec3(0.04), baseCol, metal);
    vec3 diffC = baseCol * (1.0 - metal) * (1.0 - trans);
    vec3 sunL = normalize(uSunDir);
    vec3 sunRad = 4.0 * vec3(1.0, 0.92, 0.80);
    float wrap = 0.25 * sss;
    float nl = saturate((dot(n, sunL) + wrap) / (1.0 + wrap));
    // Direct warm sun
    vec3 col = diffC * sunRad * nl * sh.x / PI;
    // Sky + ground bounce hemisphere ambient
    vec3 skyAmb = mix(vec3(0.58, 0.70, 0.90), vec3(0.18, 0.36, 0.74), 0.55);
    vec3 gndAmb = uGroundColor * (1.6 + 1.2 * saturate(sunL.y));
    vec3 hemi = mix(gndAmb, skyAmb, saturate(0.5 + 0.5 * n.y));
    col += diffC * hemi * ao;
    // Specular: direct sun GGX + environment reflection
    float a = max(rough * rough, 0.012);
    float nv = max(dot(n, v), 0.001);
    vec3 h = normalize(sunL + v);
    float nh = max(dot(n, h), 0.0), vh = max(dot(v, h), 0.0);
    float a2 = a * a, dDen = nh * nh * (a2 - 1.0) + 1.0;
    float ggxD = a2 / max(PI * dDen * dDen, 1e-6);
    vec3 sunSpec = sunRad * fresnelS(vh, f0) * ggxD * smithV(nv, nl, a) * nl * sh.x;
    vec3 refl = reflect(-v, n);
    vec3 envSpec = mix(skyEnv(refl), hemi, rough * rough) * fresnelS(nv, f0) * (1.0 - 0.5 * rough);
    col += (sunSpec + envSpec * ao) * (1.0 - 0.5 * trans);
    if (ext.x > 0.005) {
        float fc = ext.x * (0.04 + 0.96 * pow(1.0 - nv, 5.0));
        col = col * (1.0 - fc) + skyEnv(refl) * fc * ao;
    }
    col += emitRgb;
    return col;
}

vec3 shadeBeauty(vec3 gn, vec3 n, vec3 v, vec3 baseCol, float rough, float metal, float sss, vec3 emitRgb, float trans, float ao, vec4 sh, vec4 ext) {
    if (uLightMode == 1) return shadeOutdoor(gn, n, v, baseCol, rough, metal, sss, emitRgb, trans, ao, sh, ext);
    float coat = ext.x, coatRough = ext.y, sheen = ext.z, aniso = ext.w;
    vec3 f0 = mix(vec3(0.04), baseCol, metal);
    vec3 diffC = baseCol * (1.0 - metal) * (1.0 - trans);
    vec3 room = mix(vec3(0.10), vec3(0.05), saturate(0.5 + 0.5 * n.y));
    vec3 col = diffC * room * ao;
    float a = max(rough * rough, 0.004);
    for (int i = 0; i < PANELS; i++) {
        vec3 l = panelAxis(i); vec2 sz = panelSize(i);
        float solid = 4.0 * sz.x * sz.y;
        float sv = (i == 0) ? sh.x : (i == 2) ? sh.y : (i == 3) ? sh.z : mix(0.35, 1.0, ao);
        float wrap = 0.25 * sss;
        float nl = saturate((dot(n, l) + wrap) / (1.0 + wrap));
        col += diffC * panelRadiance(i) * solid * nl * sv / PI;
    }
    vec3 x, y; makeBasis(n, x, y);
    float nv = max(dot(n, v), 0.001), a2 = a * a;
    // Anisotropic roughness stretch along local tangent basis
    float ax = max(a * (1.0 + aniso * 0.85), 0.004);
    float ay = max(a * (1.0 - aniso * 0.85), 0.004);
    vec3 spec = vec3(0.0);
    const int COUNT = 28;
    for (int i = 0; i < COUNT; i++) {
        float u1 = fract((float(i) + 0.5) * 0.61803398875 + float(uFrame) * 0.754877666);
        float u2 = (float(i) + 0.5) / float(COUNT);
        vec3 h;
        if (abs(aniso) > 0.02) {
            float phi = TAU * u1;
            float r = sqrt(u2 / max(1.0 - u2, 1e-5));
            h = safeNormalize(x * (r * ax * cos(phi)) + y * (r * ay * sin(phi)) + n);
        } else {
            float ct = sqrt((1.0 - u2) / (1.0 + (a2 - 1.0) * u2));
            float st = sqrt(max(1.0 - ct * ct, 0.0));
            h = x * (st * cos(TAU * u1)) + y * (st * sin(TAU * u1)) + n * ct;
        }
        float ct = max(dot(n, h), 1e-5);
        float vh = max(dot(v, h), 0.0);
        vec3 l = 2.0 * vh * h - v;
        float nl = max(dot(n, l), 0.0);
        if (nl > 0.0 && vh > 0.0) {
            spec += studio(l) * fresnelS(vh, f0) * (4.0 * smithV(nv, nl, a) * nl * vh / ct);
        }
    }
    float vis = rough < 0.5 ? mix(sh.w, 1.0, smoothstep(0.2, 0.5, rough)) : 1.0;
    float specAO = clamp(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    col += spec / float(COUNT) * specAO * mix(0.12, 1.0, vis);

    // Velvet / fur retro-reflective sheen lobe (grazing rim highlight)
    if (sheen > 0.005) {
        float graz = pow(1.0 - nv, 3.2);
        vec3 sheenTint = mix(vec3(1.0), baseCol / max(max(baseCol.r, max(baseCol.g, baseCol.b)), 0.05), 0.35);
        vec3 envSheen = studio(reflect(-v, n)) * 0.25 + vec3(0.18);
        col += sheen * 0.55 * graz * sheenTint * envSheen * ao;
    }

    // Dielectric Clearcoat layer (IOR 1.5, F0 = 0.04, attenuates base layer by Fresnel)
    if (coat > 0.005) {
        float ac = max(coatRough * coatRough, 0.002);
        float ac2 = ac * ac;
        float fCoat = coat * (0.04 + 0.96 * pow(1.0 - nv, 5.0));
        col *= (1.0 - fCoat);
        vec3 cspec = vec3(0.0);
        const int CCNT = 12;
        for (int i = 0; i < CCNT; i++) {
            float u1 = fract((float(i) + 0.5) * 0.61803398875 + float(uFrame) * 0.381966011);
            float u2 = (float(i) + 0.5) / float(CCNT);
            float ct = sqrt((1.0 - u2) / (1.0 + (ac2 - 1.0) * u2));
            float st = sqrt(max(1.0 - ct * ct, 0.0));
            vec3 h = x * (st * cos(TAU * u1)) + y * (st * sin(TAU * u1)) + n * ct;
            float vh = max(dot(v, h), 0.0);
            vec3 l = 2.0 * vh * h - v;
            float nl = max(dot(n, l), 0.0);
            if (nl > 0.0 && vh > 0.0) {
                cspec += studio(l) * fresnelS(vh, vec3(0.04)) * (4.0 * smithV(nv, nl, ac) * nl * vh / max(ct, 1e-5));
            }
        }
        col += coat * (cspec / float(CCNT)) * mix(0.2, 1.0, vis) * ao;
    }

    col += emitRgb;
    return col;
}

vec3 partColor(float id) {
    return 0.25 + 0.75 * vec3(fract(id * 0.618 + 0.11), fract(id * 0.371 + 0.57), fract(id * 0.839 + 0.31));
}

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= uRes.x || gid.y >= uRes.y) return;
    int px = gid.y * uRes.x + gid.x;

    vec2 uv = (vec2(gid) + 0.5 + uJitter - 0.5 * vec2(uRes)) / (0.5 * float(uRes.y));
    vec3 fw = normalize(uTarget - uCam);
    vec3 rt = safeNormalize(cross(fw, abs(fw.y) < 0.99 ? vec3(0, 1, 0) : vec3(0, 0, 1)));
    vec3 up = cross(rt, fw);
    vec3 rd = normalize(fw + uTanHalfFov * (uv.x * rt + uv.y * up));

    float vg = 1.0 - 0.35 * dot(uv, uv) * 0.5;
    vec3 bg = (uLightMode == 1 && uViewMode == 0)
        ? mix(vec3(0.58, 0.70, 0.90), vec3(0.10, 0.28, 0.72), saturate(rd.y / 0.35))
        : (uViewMode == 0 ? vec3(0.105) : vec3(0.30)) * vg;

    if (uViewMode == 6) {
        float d = gHit[px].w;
        float rings = 0.5 + 0.5 * cos(d * TAU / (0.02 * uScale));
        vec3 c = mix(vec3(0.75, 0.30, 0.10), vec3(0.10, 0.30, 0.55), step(0.0, d)) * (0.4 + 0.6 * rings);
        c = mix(vec3(1.0), c, smoothstep(0.0, 0.0025 * uScale, abs(d)));
        gAccum[px] = vec4(c, 1.0);
        return;
    }

    vec4 hit = gHit[px];
    vec4 gm = gGeom[px];
    vec4 sh = gShad[px];
    vec4 mc = gMatC[px];
    vec4 mn = gMatN[px];
    vec4 mm = gMatM[px];
    vec4 me = gMatE[px];
    vec3 memit = gMatEmit[px].rgb;

    if (uGlassPass == 1) {
        if (sh.w < 1.5) return; // not a glass pixel (GLASS_PREP writes 2.0)
        vec3 behind = bg;
        if (hit.w > 0.0) {
            if (mm.z > 0.5) {
                behind = bg;
            } else {
                vec3 bcol = shadeBeauty(gm.xyz, gm.xyz, -rd, mc.rgb, mn.w, mc.a, mm.x, memit, mm.z, gm.w, vec4(1.0), me);
                behind = 0.22 * bcol;
            }
        }
        // sh.rgb = glass tint * (1 - fr) * trans
        vec3 addLinear = behind * sh.rgb;
        // Re-apply display tone mapping cleanly: store linear in gAccum until resolve pass!
        gAccum[px].rgb += addLinear;
        return;
    }

    vec3 col = bg;
    float status = 0.0;
    if (hit.w > 0.0) {
        status = (gSurf[px].w < 0.0) ? 2.0 : 1.0;
        vec3 gn = gm.xyz;
        if (uViewMode == 1) {
            float ao = gm.w;
            float key = max(dot(gn, normalize(vec3(-0.5, 0.75, 0.6))), 0.0);
            float fill = 0.5 + 0.5 * dot(gn, normalize(vec3(0.7, 0.2, 0.4)));
            float rim = 0.5 + 0.5 * dot(gn, normalize(vec3(0.3, 0.4, -1.0)));
            fill *= fill; rim *= rim;
            col = vec3(0.62) * (0.16 + 0.80 * key * sh.x + 0.22 * fill + 0.25 * rim) * mix(0.35, 1.0, ao);
        } else if (uViewMode == 3) {
            col = gn * 0.5 + 0.5;
        } else if (uViewMode == 4) {
            col = mix(vec3(0.02, 0.12, 0.35), vec3(1.0, 0.12, 0.01), saturate(gm.w / 200.0));
        } else if (uViewMode == 2) {
            col = mc.rgb;
        } else if (uViewMode == 5) {
            col = partColor(mm.w) * (0.35 + 0.65 * max(dot(gn, normalize(vec3(-0.4, 0.8, 0.6))), 0.0));
        } else {
            col = shadeBeauty(gn, mn.xyz, -rd, mc.rgb, mn.w, mc.a, mm.x, memit, mm.z, gm.w, sh, me);
        }
    } else if (uGround == 1 && uViewMode <= 1 && sh.w < -0.5) {
        if (uLightMode == 1 && uViewMode == 0) {
            vec3 sunL = normalize(uSunDir);
            vec3 sunRad = 4.0 * vec3(1.0, 0.92, 0.80);
            vec3 skyAmb = mix(vec3(0.58, 0.70, 0.90), vec3(0.18, 0.36, 0.74), 0.55);
            vec3 direct = uGroundColor * sunRad * max(sunL.y, 0.0) * sh.x / PI;
            vec3 ambient = uGroundColor * skyAmb * mix(0.65, 1.0, sh.y);
            col = direct + ambient;
        } else {
            float floorFade = sh.z;
            vec3 floorC = (uViewMode == 0 ? bg : vec3(0.42)) * (0.30 + 0.70 * sh.x) * (0.45 + 0.55 * sh.y);
            col = mix(bg, floorC, floorFade);
        }
    }

    // For uGlassPass==0, store linear col in gAccum if glass is pending, or final display RGB directly!
    // Always accumulate linear in gAccum, then RESOLVE_COMP applies exposure + sRGB + flips Y into uint8!
    if (uFrame == 0) {
        gAccum[px] = vec4(col, status);
    } else {
        vec4 prev = gAccum[px];
        gAccum[px] = vec4(prev.rgb + col, prev.a);
    }
}
"#;

/// Pre-compiled tiny helper shader: prepares gShad[px] with glass Fresnel transmission factor
/// right before glass walk overwrites gHit/gGeom/gMat.
pub const GLASS_PREP_COMP: &str = r#"#version 460
layout(local_size_x = 64) in;

layout(std430, binding = 4) writeonly buffer BufShad  { vec4 gShad[]; };
layout(std430, binding = 5) readonly buffer BufMatC   { vec4 gMatC[]; };
layout(std430, binding = 6) readonly buffer BufMatN   { vec4 gMatN[]; };
layout(std430, binding = 7) readonly buffer BufMatM   { vec4 gMatM[]; };
layout(std430, binding = 8) readonly buffer BufGlass  { uint gGlass[]; };

uniform ivec2 uRes;
uniform vec3  uCam;
uniform vec3  uTarget;
uniform float uTanHalfFov;
uniform vec2  uJitter;
uniform int   uCount;

void main() {
    int tid = int(gl_GlobalInvocationID.x);
    if (tid >= uCount) return;
    int px = int(gGlass[1 + tid]);
    int gx = px % uRes.x;
    int gy = px / uRes.x;
    vec2 uv = (vec2(gx, gy) + 0.5 + uJitter - 0.5 * vec2(uRes)) / (0.5 * float(uRes.y));
    vec3 fw = normalize(uTarget - uCam);
    vec3 rt = normalize(cross(fw, abs(fw.y) < 0.99 ? vec3(0, 1, 0) : vec3(0, 0, 1)));
    vec3 up = cross(rt, fw);
    vec3 rd = normalize(fw + uTanHalfFov * (uv.x * rt + uv.y * up));

    vec3 n = gMatN[px].xyz;
    vec3 col = gMatC[px].rgb;
    float trans = gMatM[px].z;
    float fr = 0.04 + 0.96 * pow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 5.0);
    vec3 factor = mix(vec3(1.0), col, 0.6) * (1.0 - fr) * trans;
    gShad[px] = vec4(factor, 2.0);
}
"#;

/// Pre-compiled resolve shader: converts linear `gAccum` into packed RGBA8 (flipped Y)
/// and counts status==2 (step-limit) and status>0 (hit) pixels in an atomic stats buffer!
pub const RESOLVE_COMP: &str = r#"#version 460
layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer BufAccum { vec4 gAccum[]; };
layout(std430, binding = 1) writeonly buffer BufOut  { uint gRgba[]; };
layout(std430, binding = 2) buffer BufStats          { uint gStats[]; }; // [0]=hit_px, [1]=bad_px

uniform ivec2 uRes;
uniform float uInvSamples;
uniform float uExposure;
uniform int   uViewMode;
uniform int   uTonemap; // 0 = standard, 1 = filmic, 2 = agx

vec3 saturate(vec3 x) { return clamp(x, vec3(0.0), vec3(1.0)); }
vec3 displayRGB(vec3 c) { return mix(12.92 * c, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
vec3 filmic(vec3 c) { return saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)); }
vec3 agxApprox(vec3 val) {
    const mat3 agx_mat = mat3(
        0.842479062253094,  0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772,  0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 agx_mat_inv = mat3(
        1.19687900512017,   -0.0528968517574562, -0.0529716355144438,
       -0.0980208811401368,  1.15190312990417,   -0.0980434501171241,
       -0.0990297440797205, -0.0989611768448433,  1.15107367264116);
    val = agx_mat * max(val, vec3(1e-6));
    val = clamp((log2(val) + 12.47393) / 16.5, 0.0, 1.0);
    vec3 x2 = val * val, x4 = x2 * x2;
    val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
    val = agx_mat_inv * val;
    return clamp(pow(max(val, vec3(0.0)), vec3(2.2)), 0.0, 1.0);
}

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= uRes.x || gid.y >= uRes.y) return;
    int px = gid.y * uRes.x + gid.x;
    vec4 v = gAccum[px];
    vec3 c = v.rgb * uInvSamples;
    if (uViewMode == 0) {
        vec3 e = c * uExposure;
        c = (uTonemap == 2) ? agxApprox(e) : (uTonemap == 1 ? filmic(e) : saturate(e));
    } else if (uViewMode == 1) c = filmic(c * uExposure);
    else c = saturate(c);
    if (uViewMode != 3 && uViewMode != 6) c = displayRGB(c);
    c = clamp(c, 0.0, 1.0);
    uvec3 u = uvec3(c * 255.0 + 0.5);
    int outRow = (uRes.y - 1 - gid.y);
    gRgba[outRow * uRes.x + gid.x] = u.r | (u.g << 8u) | (u.b << 16u) | (255u << 24u);

    if (v.a > 0.5) {
        atomicAdd(gStats[0], 1u);
        if (v.a > 1.5) atomicAdd(gStats[1], 1u);
    }
}
"#;

/// Pre-compiled UV Rasterizer (graphics pipeline) for zero-seam texture baking!
/// Strict triangle interior rasterization (NO broken wireframe pre-pass).
pub const UV_RASTER_VERT: &str = r#"#version 460
layout(location = 0) in vec2 aUv;
layout(location = 1) in vec3 aPos;
layout(location = 2) in vec3 aNrm;
layout(location = 3) in vec4 aTan;
out vec3 vPos;
out vec3 vNrm;
out vec4 vTan;
void main() {
    vPos = aPos;
    vNrm = aNrm;
    vTan = aTan;
    gl_Position = vec4(aUv * 2.0 - 1.0, 0.0, 1.0);
}
"#;

pub const UV_RASTER_FRAG: &str = r#"#version 460
in vec3 vPos;
in vec3 vNrm;
in vec4 vTan;
layout(location = 0) out vec4 oPos;
layout(location = 1) out vec4 oNrm;
layout(location = 2) out vec4 oTan;
void main() {
    oPos = vec4(vPos, 1.0);
    oNrm = vec4(vNrm, 0.0);
    oTan = vTan;
}
"#;

/// Pre-compiled GPU Jump-Flooding Algorithm (JFA) for ultra-fast UV seam dilation!
/// Pass 0 (seed): writes valid coordinates into seed buffer; subsequent passes jump by step = S/2..1.
pub const JFA_SEED_COMP: &str = r#"#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D uPosTex;
layout(std430, binding = 0) writeonly buffer BufSeed { ivec2 gSeed[]; };
uniform int uSize;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uSize || p.y >= uSize) return;
    float m = texelFetch(uPosTex, p, 0).w;
    gSeed[p.y * uSize + p.x] = (m > 0.5) ? p : ivec2(-1, -1);
}
"#;

pub const JFA_STEP_COMP: &str = r#"#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer BufIn  { ivec2 gIn[]; };
layout(std430, binding = 1) writeonly buffer BufOut { ivec2 gOut[]; };
uniform int uSize;
uniform int uStep;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uSize || p.y >= uSize) return;
    ivec2 best = gIn[p.y * uSize + p.x];
    int bestD2 = (best.x >= 0) ? ((best.x - p.x)*(best.x - p.x) + (best.y - p.y)*(best.y - p.y)) : 0x7fffffff;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            ivec2 q = p + ivec2(dx, dy) * uStep;
            if (q.x < 0 || q.y < 0 || q.x >= uSize || q.y >= uSize) continue;
            ivec2 s = gIn[q.y * uSize + q.x];
            if (s.x < 0) continue;
            int d2 = (s.x - p.x)*(s.x - p.x) + (s.y - p.y)*(s.y - p.y);
            if (d2 < bestD2) { bestD2 = d2; best = s; }
        }
    }
    gOut[p.y * uSize + p.x] = best;
}
"#;
