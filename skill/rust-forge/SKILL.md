---
name: rust-forge
description: Build, sculpt, and export 3D models in code using Rust Forge (GPU SDF engine, ~100x-300x faster per preview than Blender) with adaptive low-poly GLB/LOD/quad export and one-command Blender handoff. Use for creating or roughing out 3D props, weapons, armor, relics, architecture, hard-surface assets, statues, or organic creature/character base meshes, or whenever asked for Rust Forge or SDF modeling. Hand off to Blender via `forge handoff` once Forge finishes what it can do if the task needs rigging, animation, hair/fur strands, cloth/physics simulation, or paper-thin sheets.
---

# Rust Forge

Rust Forge turns one GLSL SDF file (`model.glsl`) into a 3D model on the GPU with sub-second 9-view previews (~0.25–0.75 s on an RTX 5070), automated geometry checks, exact millimeter surface probing, and clean game-ready `.glb` / `.obj` / `.blend` exports.

## Binary & library

- **Binary:** `FORGE_ROOT/forge-rs/target/release/forge`
- **Library:** `FORGE_ROOT/lib` (pass `--lib FORGE_ROOT/lib` or set `FORGE_LIB`)
- Run `forge --help` or `forge <cmd> --help` for full flags.

## Core workflow

1. **Write `model.glsl`** (Y-up, +Z front, units in metres, base at `y = 0`).
   - Declare `const vec3 BOUNDS_MIN = vec3(...);`, `const vec3 BOUNDS_MAX = vec3(...);`, and `Field map(vec3 p)` (optional `void finish(vec3 p, Surf s, inout Material m)` and `float bump(vec3 p, Material m)`).
   - Tag distinct parts with `// @part N name` and `withPart(m, float(N))`. **Always give thin or intricate features (bars, straps, rings, teeth, claws, rivets) their own `@part`** so curvature-aware QEM remeshing preserves their sharpness.
2. **Check & probe (free, ~0.01–2 s):**
   - `forge check model.glsl` — compiles, checks bounds, floating pieces, and distance gradient health, and pre-warms the preview shader in the background daemon.
   - `forge probe model.glsl --drop X,Z` / `--ray X,Y,Z,DX,DY,DZ` / `--point X,Y,Z` — returns exact millimeter surface hit, normal, signed distance, and part ID. Use this instead of guessing coordinates to seat sub-parts flush with zero floating or intersection.
3. **Preview (~0.25–0.75 s after `check`):** A preview is fast, but each image you read costs tokens. Make all the edits you planned, then preview once to check them. Stop when the model meets the brief. Do not preview or polish more because previews are fast.
   - `forge preview model.glsl [--close X,Y,Z,R[,AZ,EL]]` — renders a labelled 9-view Cycles-matched sheet (hero, front, right, back left, top, two clay views, front left, parts) plus close-ups into `rounds/NNN/`. Negative coordinates work directly. Open every image with the Read tool before editing.
   - `forge view model.glsl -o v.png --mode beauty|clay|albedo|normals|parts|steps|slice [--axis x|y|z --offset 0.0]`
4. **Export game-ready assets or hand off to Blender:**
   - **Static game asset / LODs:** `forge game model.glsl -o model.glb [--quality background|prop|hero] [--tris N] [--lods 20000,8000,2000] [--quads]` — sparse GPU dual contouring, part-preserving QEM remesh, MikkTSpace UVs, baked PBR + AO + Clearcoat/Sheen/Transmission/Emission maps. The shape sets the triangle count; use `--quality hero --tex 4096` for close-ups.
   - **Blender handoff:** `forge handoff model.glsl -o model.blend --quads [--quadriflow 15000]` — exports clean quad-dominant mesh + baked PBR maps and saves a Blender `.blend` with named objects, base at `z = 0`, and wired Principled BSDF materials.

## What Rust Forge cannot do — hand off to Blender

**Rule:** Do all static modeling, roughout, proportions, anatomy, hard-surface detail, booleans, fillets, decals, scatter, and procedural materials in Rust Forge first, because each check is 100×+ faster than in Blender. **As soon as you finish what Forge can do, run `forge handoff` and move into Blender** if the task requires any of the following:

- **Rigging, skinning, weight painting, shape keys, and skeletal animation** (armatures, IK, walk/combat cycles, `.canim`, `motion-loop`).
  - *Prep before handoff:* sculpt characters/creatures in a clean neutral **A-pose or T-pose** with separated limbs and fingers so volumetric meshing does not fuse them, and put rigid attachments (weapons, pauldrons, eyes, armor plates) in separate `@part`s.
- **Animation-ready quad edge loops** around deforming joints, eyes, and mouths (use `--quads` / `--quadriflow` as a starting mesh, then refine topology in Blender if needed).
- **Geometric hair, fur strands, or particle grooming** (Forge excels at sculpted fur clumps, sheen, and directional fur bump; real fluffy strand hair or fur cards belong in Blender).
- **Physics & simulation** (cloth draping for capes/banners/robes, rigid-body piles, soft bodies, fluids, smoke).
- **Paper-thin / zero-thickness open sheets** (thin cloth, capes, feathers, leaves, flower petals thinner than ~2 mesh cells, ~1.5 mm at `--res 512`).
- **Interactive viewport sculpting, hand-painted UV textures, or multi-bounce path-traced caustics/volumetrics.**

## Full references (read when needed)

- Modeling guide, directives (`// @part`, `// @decal`, `// @scatter`), and pitfalls: `FORGE_ROOT/docs/GUIDE.md`
- Complete SDF primitives, organic sculpting, shrinkwrap/loft/lattice/sweep/glyphs, materials, and bump functions: `FORGE_ROOT/docs/REFERENCE.md`
- What Blender can do that Forge cannot: `FORGE_ROOT/docs/BLENDER_GAPS.md`
- Worked example: `FORGE_ROOT/examples/raygun/model.glsl`
