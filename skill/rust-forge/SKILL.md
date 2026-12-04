---
name: rust-forge
description: Build, texture, and export static 3D models in GLSL SDF with Rust Forge (GPU preview, low-poly GLB/LOD/quad export, Blender handoff). Use for 3D props, weapons, armor, relics, architecture, statues, or organic base meshes, or when asked for Rust Forge or SDF modeling.
---

# Rust Forge

- **Binary:** `FORGE_ROOT/forge-rs/target/release/forge`
- **Library:** `FORGE_ROOT/lib` (`--lib` or `FORGE_LIB` if running outside the repo)
- Run `forge <cmd> --help` for exact flags.

## Workflow

1. **Author `model.glsl`** (Y-up, +Z front, metres, base at `y = 0`).
   - Define `const vec3 BOUNDS_MIN`, `const vec3 BOUNDS_MAX`, and `Field map(vec3 p)` (optional `finish(vec3 p, Surf s, inout Material m)` and `bump(vec3 p, Material m)`).
   - Tag every distinct material or thin/intricate feature (straps, bars, rings, finials, rivets) with `// @part N name` and `withPart(m, float(N))` so QEM remeshing preserves it and per-part atlases give it dedicated texels.
   - **Textures over hand-coded noise:** Bind up to 12 PNG/JPEG images with `// @tex 0..11 path` (seamless repeating) or `// @decal 0..11 path` (clamped sticker). Sample with `sampleTexTriplanar`, `sampleTexBox`, `applyPbrTriplanar`, and 1-line `bumpTexTriplanar`, then layer analytic `s.edge`, `s.crease`, `s.occ`, and `moss` on top.
   - **Daylight-safe glow:** Use `mGlow(srgb, strength)` or `withEmit(m, srgb, strength)` (independent `emitColor`) so emissive surfaces stay saturated under bright sun/sky instead of washing out.

2. **Check and probe before rendering.**
   - `forge check model.glsl` verifies compile, bounds, gradient health, loose pieces, and exact mesh span.
   - `forge probe model.glsl --drop|--ray|--point` returns exact surface hits, normals, and part IDs — use it to seat sub-parts flush instead of guessing coordinates.

3. **Preview fast — never export in an edit loop.**
   - Batch planned edits, then preview once; stop once the model meets the brief. Every image read costs tokens, so don't over-polish just because previews are sub-second.
   - Use `forge preview model.glsl` for a 9-view studio sheet (add `--close` for details), or `forge view model.glsl -o out.png` for a single shot (writes directly to `-o`).
   - When matching a target image or outdoor/custom rig, iterate with `forge view --light outdoor --res WxH --lens MM --margin F --compare target.png` instead of running full GLB exports and Blender renders.

4. **Export (`forge game` / `forge mesh`).**
   - `--atlas auto` (default) uses one atlas for small props and per-part atlases + named glTF materials whenever a single atlas would exceed 4 mm/texel.
   - Add `--displace <scale>` when `bump()` should shape the real silhouette, `--bake-ao <0..1>` for renderers like Cycles that ignore glTF `occlusionTexture`, and `--alpha-glass` for engines that ignore `KHR_materials_transmission`.

## Hand off to Blender

Finish static forms, booleans, fillets, scatter, and textures in Forge, then run `forge handoff model.glsl -o model.blend` (with `--quads` / `--quadriflow` as needed) when the task needs:
- Rigging, skinning, shape keys, skeletal animation, or animation-ready quad edge loops (sculpt characters in neutral A/T-pose with separated limbs and rigid attachments in separate `@part`s).
- Strand hair/fur grooming, cloth/rigid/fluid physics, paper-thin open sheets (< 2 mesh cells), or interactive sculpting/caustics.

## Look up the rest

- Modeling workflow, directives (`@part`, `@tex`, `@decal`, `@scatter`, `@detail`), pitfalls → `FORGE_ROOT/docs/GUIDE.md`
- SDF primitives, warps, materials, texture & bump helpers → `FORGE_ROOT/docs/REFERENCE.md`
- Remaining Forge vs. Blender limits → `FORGE_ROOT/docs/BLENDER_GAPS.md`
- Worked example → `FORGE_ROOT/examples/raygun/model.glsl`
