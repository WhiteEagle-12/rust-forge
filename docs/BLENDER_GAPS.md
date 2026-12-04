# What Blender can do that Rust Forge cannot

Rust Forge's goal: let AI agents make static models and their textures as well as Blender, or better, and iterate on them much faster.

This document lists where Forge falls short of that goal today. It also lists the quality problems we expect.

## Evidence labels

Each item has one of these labels:

- **Measured:** a scored test or a command we ran on the current engine.
- **Seen once:** one render that we looked at, with no scoring.
- **Expected:** our judgement, not tested.

The tests are small. The helmet test and the fox test had one run per tool, and judges from the same model family as the builders. Do not read them as a benchmark.

## Where Forge is already ahead

| Area | Forge | Blender | Label |
|---|---|---|---|
| Preview speed | 0.25 to 0.75 s for a 9-view sheet with a warm daemon | 33 to 41 s per round (helmet), 214 s per round (fox) | Measured |
| Total time | Helmet: about 15 min. Fox: 13 rounds in a short session | Helmet: about 20 min. Fox: 8 rounds, stopped at 72 min | Measured |
| Booleans, fillets, chamfers, smooth blends | Exact and watertight in every case | Boolean modifier can fail on coplanar faces or leave bad n-gons | Expected |
| Placing parts | `forge probe` returns the exact surface point, normal and part in about 10 ms | The agent guesses, renders, then corrects | Measured |
| Wear, grime, edge masks | Analytic curvature and occlusion are available in `finish()` | Needs baking or the Pointiness node | Expected |
| Non-destructive edits | The whole model is one source file | Modifier stacks help, but most edits change the scene state | Expected |

Quality on the hard-surface helmet test was a tie: Forge 32.0 and Blender 31.5 out of 45. Forge was better at small detail and glass. Blender was better at metal and surface quality. Label: measured.

![Helmet: Forge (left) and Blender (right)](images/helmet_vs_blender.png)

## Gaps in static modeling

These are listed by priority.

### 0. Some library shapes tore when exported, and `forge check` did not see it (fixed)

`sdPipe`, `sdCubicTube` and `sdEasedCubicTube` refine the nearest point on the curve with Newton steps. On curved tubes, the last step could climb away from the nearest point. The distance was then wrong, and parts of the inside of the tube read as outside. The preview and the old `forge check` sampled too sparsely to show it.

The game props below found the same fault on several models: the lantern cage, prism prongs, chalice handles, vat pipes and pylon wire.

**Fixed:**
- The tube code now keeps the lowest distance it finds, and steps down the slope where the curve bends away.
- `forge check` now builds the export mesh (`--mesh-res`, default 384) and counts its loose pieces. It no longer gives false alarms from grid sampling.
- The export removes small sealed air pockets. These form inside a solid where two shapes almost touch.
- `sdLathe` treated the profile edge on the axis as surface. This made a hidden sheet inside every lathed solid. The new check found it on the game's perk altar.

Test: six curved 6 mm wires.

| Built with | `forge check` | Exported mesh | Label |
|---|---|---|---|
| `sdPipe`, before | No problems found | 226 separate pieces | Measured |
| `sdPipe`, after | No problems found | 1 piece | Measured |
| Old library, new check | Warns: 72 loose pieces | — | Measured |

Previews of the ray gun, fox and helmet are pixel-identical before and after. `forge check` now takes 0.3 to 1.7 s instead of 0.02 to 0.4 s.

### 1. Exported meshes lose quality in close-up

The live preview ray-marches the exact model. The export turns it into triangles and baked maps. In close-up, the export does not match the preview:

- Thin rings and bars get jagged edges.
- Dark specks appear on the rims of small metal discs.

Label: seen once, on the ray gun at 60,000 triangles with 2048 maps.

![Ray gun GLB close-up: jagged chrome rings](images/raygun_glb_close2.png)

The older audit said this was fixed. It is better, but it is not fixed.

Blender has no such step: its preview and its delivered model are the same mesh.

**Fix:** Keep sharp features in the mesh extraction step for each part. Find the specks: check for bake rays that start inside thin parts. Add a test that compares the preview with a render of the exported model, so a mismatch fails.

### 2. Fine detail changes shading only, not the outline

`bump()` changes the normals and the normal map. It does not move the surface. Bark, brick, stone chips and fur clumps look flat at the outline.

Blender can use a Displace modifier or true displacement.

The only workaround in Forge is to put the noise in `map()`. That is slow, and the distance can become wrong, which can cause holes.

Label: measured (in the shader code).

**Fix:** Add an export option that moves the mesh vertices by `bump()` before decimation. Optionally, export a displacement map too.

### 3. Thin sheets, cards and strands

Volumetric meshing needs walls at least about 2 grid cells thick. The grid cell is the largest side of the model divided by `--res - 1`.

| Model | `--res` | Cell | Export time |
|---|---|---|---|
| 0.4 m ray gun | 512 | 0.8 mm | 3.6 s |
| 0.4 m ray gun | 2048 | 0.2 mm | 16 s |
| 10 m building | 2048 | about 5 mm | Expected |

The ray gun rows are measured.

This affects the following:

- Leaves, paper, cloth, feathers and thin wires.
- Grass and fur cards: the flat textured strips that games use for grass and fur.

Blender models these as single faces or as curves.

Fur shows the cost clearly. Forge's fox has fur color and fur bump, but its outline is smooth, like clay or a soft toy. Blender's fox used hair particles and looks like real fur.

Label: seen once. The fox renders were not scored.

![Fox: Forge (left) and Blender (right)](images/fox_vs_blender.png)

**Fix:** Add a part type that exports as explicit geometry, not as a volume: ribbons, cards and curves placed on the SDF surface. Export a model's thin parts on their own finer grid.

### 4. No mesh import

Forge cannot load an existing `.glb`, `.obj` or scan. This rules out:

- Kitbashing.
- Fixing a downloaded asset.
- Starting from a base mesh.

Blender imports almost every format.

Label: measured (there is no import command).

**Fix:** Convert an imported mesh to a distance field on the GPU, as a 3D texture. Then use it as a part, with booleans and blends.

### 5. Authored low-poly and exact topology

In Forge, the triangle count is a budget, and edges are wherever the remesher puts them. Some work needs every vertex placed by hand:

- A deliberate 300-triangle stylised prop.
- Flat-shaded low-poly art.
- Supporting edge loops for subdivision.

Blender gives full control of each vertex and edge. `--quads` and `--quadriflow` produce acceptable base meshes, not authored ones.

Label: expected.

**Fix:** Add a low-poly mode. It exports analytic primitives (boxes, cylinders, lathes) as exact meshes with a set number of segments, and remeshes only the blended areas.

### 6. Scenes, scale and instancing

Forge makes one model in one bounded grid, and the export writes one model. Scatter allows at most 4,096 instances per group, and it merges every instance into the mesh. Blender handles many objects, linked duplicates and collection instances.

Label: measured (the scatter limit is in the code; the export has no instancing).

**Fix:** Support many objects in one file. Export repeated parts with glTF instancing (`EXT_mesh_gpu_instancing`).

### 7. Text

`sdGlyph` draws a 14-segment font: capitals, digits, `-`, `.` and `/`. It looks like a segment display. Blender can extrude and bevel any font and any language.

Label: measured.

**Fix:** Add a font converter that turns TTF outlines into a distance-field atlas or into `sdSpline2` curves.

### 8. Curve and profile sizes

Lathes, splines and extruded polygons accept at most 16 points. Blender curves have no fixed limit.

Label: measured.

**Fix:** Pass profiles in a storage buffer, not a fixed array.

## Gaps in texturing

### 9. One automatic UV atlas for the whole model

`forge game` unwraps the whole model into one atlas with xatlas. Texel density therefore drops as the model grows:

| Model | Maps | Texel size | Label |
|---|---|---|---|
| 0.4 m ray gun | 2048 | 0.55 mm | Measured |
| 2 m character | 4096 | about 1.4 mm | Expected |
| 10 m building | 4096 | about 7 mm | Expected |

At about 7 mm per texel, the building is blurry in close-up.

Forge also has none of these:

- Control over where UV seams go.
- A second UV set.
- Tiling materials.
- Trim sheets.
- UDIMs.

Blender textures large surfaces with tiling materials, so the detail does not depend on the model's size.

**Fix:** Bake one atlas per part, or support UDIMs. Bake procedural materials into tileable maps and use them with UV scale. Add a second UV set for lightmaps.

### 10. Procedural detail is fixed at the bake size

In the preview, `finish()` and `bump()` are analytic, so they are sharp at any zoom. The export bakes them to fixed maps, so detail finer than one texel is lost.

Blender keeps the node graph live at render time.

This gives a risk: an agent judges the preview, but the export looks softer.

Label: expected. Gap 1 shows that a similar mismatch happens.

**Fix:** Same as gap 9. Also add an option for the preview to show the exported texel density.

### 11. Image textures and texture libraries

Forge has 4 PNG slots for decals, triplanar projection and heightmaps. It cannot use a full PBR texture set (color, roughness, normal, height) from a library such as Poly Haven, and it has no texture painting.

Blender takes any number of images, painting and vertex colors.

Label: measured (4 slots in the code; no vertex color export).

**Fix:** Add more slots, using texture arrays. Add a helper that loads a texture set as one material. Add vertex color export.

### 12. Material model

Forge has the following:

- Base color, metal, roughness and normal.
- Emission and transmission with IOR.
- Wrap-diffuse subsurface.
- Clearcoat, sheen and anisotropy.

Blender also has these:

- True random-walk subsurface scattering.
- Thin film.
- Volume absorption.
- Layered and mixed shaders.

Skin, wax, jade and liquids are affected most.

Label: measured (in the code).

**Fix:** Add subsurface radius and color to the material and to the glTF export (`KHR_materials_volume`, `KHR_materials_diffuse_transmission`). Add a layered material helper.

### 13a. Glass in game engines

Forge writes glass with `KHR_materials_transmission`. Many game renderers do not read that extension, and they only make a material see-through when it has `alphaMode: BLEND`. Glass then draws opaque. That happened in the game below.

Blender's glTF exporter has the same limit, but in Blender the user picks the blend mode for each material.

Label: seen once, in the game.

**Fix:** Add an export option that writes glass as alpha-blended base color, as a fallback.

## Field report: game assets

An agent made 19 static game assets with Forge for a 3D game: wands, a flask and props from 0.4 m to 4.8 m. Each was about 10,000 to 14,000 triangles. Rigged creatures were also made in Forge and then rigged in Blender. Every final GLB rendered with no holes in Blender. The agent reported these problems:

- **Tubes tore apart** in the export, as in gap 0. The agent changed every tube to `sdBezierSweep`. (Fixed.)
- **Thin rings and pins** needed `--res 384`, not 320.
- **The decimator has a floor.** Stave grooves as geometry held a keg at 10,700 triangles, whatever the budget was. A deep liquid volume gave 72,000 triangles against a 10,000 budget. The agent moved the grooves into the normal map and made the liquid a thin disc.
- **`forge check` gave a false alarm:** 0.02% "separate pieces" on a wand that exports as one piece. (Fixed: the check now uses the real mesh.)
- **Glass drew opaque** in the game, as in gap 13a. The agent painted the liquid onto the glass surface.

**Fixed (decimator floor):** the export now picks the triangle count from the shape. `--quality background|prop|hero` keeps the 99% shape error within 0.6%, 0.25% or 0.1% of the model's size, and the normal map carries the rest. `--tris N` is met exactly unless that breaks the shape; then Forge says where it stopped. Small patches such as rivets join the part around them, and edges where two surfaces touch no longer pin the mesh.

| Model | background | prop | hero |
|---|---|---|---|
| Diving helmet (0.8 m, many brass fittings) | 7.6k | 11.5k | 22.8k |
| Raygun | 0.7k | 1.7k | 3.8k |
| Oil lantern | 0.9k | 2.0k | 5.7k |
| Mine cart | 1.9k | 3.1k | 7.7k |
| Tesla pylon | 1.5k | 3.4k | 8.3k |
| Chalice | 0.8k | 1.7k | 4.1k |
| Statue | 1.2k | 1.8k | 4.1k |

All 21 exports are closed (no open edges). Thin parts such as the lantern cage, the pylon wire and the chalice handles keep their shape at `prop`. The output lists the 99% error of each part, so an agent can see which part needs `@detail`.

Before, the helmet could not go under 15,700 triangles, and at 20,000 it had 10% of its faces turned the wrong way. Now `--tris 20000` gives a 1.7 mm 99% error and 0.4% wrong-way faces.

## Rendering and platform

### 13. The preview is not a path tracer

The preview is a fast ray marcher with 4 samples. It is matched to the Cycles studio for lighting and exposure. It does not have multi-bounce light, caustics or volumes.

Glass and subsurface can therefore look different in the final render. Blender agents check the final renderer every round.

Label: expected. The match was checked on the helmet only.

**Fix:** Add an optional slow, high-quality preview mode, and render a Cycles check every few rounds.

### 14. Platforms

Forge needs OpenGL 4.6 with compute shaders, so it cannot run on macOS. Apple's OpenGL stops at version 4.1. The Windows build has been tested only under Wine.

Long shaders can also run into Windows' 2-second GPU timeout (TDR) on large models. Label: expected.

Blender runs on all three systems.

**Fix:** Port the GPU layer to wgpu (Vulkan, Metal and DX12). Test on a real Windows PC.

### 15. Shader size and compile time

Every model compiles into one shader. Cost grows with the model's complexity:

| Model | Time per round | Label |
|---|---|---|
| Ray gun | 0.25 s | Measured |
| Fox | 0.73 s | Measured |
| Very large model | Shader compiles could take seconds | Expected |

**Fix:** Compile each part on its own and cache it. Put the parts in bounding volumes, so the GPU skips empty space.

## Out of scope: use Blender

`forge handoff` writes a `.blend` file for this work:

- Rigging, skinning, shape keys and animation.
- Cloth, rigid body, fluid and smoke simulation.
- Strand hair and grooming. Static fur cards are in scope: see gap 3.
- Compositing, video and interactive sculpting.

## Priority order

These are the steps to reach "Blender or better" for agents making static models and textures:

1. Export correctness: ~~fix the tube distance and make `forge check` test the real mesh (gap 0)~~ done. Then close-up export quality (gap 1), with an automatic test that compares the preview and the export. ~~Make the triangle budget a hard limit~~ done: the shape sets the count.
2. Texel density: per-part atlases or UDIMs, and tiling materials (gaps 9 and 10).
3. Displacement into the geometry (gap 2).
4. Thin parts and cards (gap 3).
5. Mesh import (gap 4).
6. Image texture sets and vertex colors (gap 11).
7. Low-poly mode, instancing, fonts and profile sizes (gaps 5 to 8).
8. Platforms: a wgpu port and a real Windows test (gap 14).
9. A second test with more runs and different judges, on organic and architectural subjects, before any claim that Forge is "better than Blender".
