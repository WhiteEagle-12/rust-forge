# Forge guide

Forge turns one GLSL file into a 3D model. You write a function that gives the distance from any point to the surface, plus the material there. Forge renders previews, checks the model and exports a mesh with materials.

## Commands

Run the `forge` binary in `forge-rs/target/release/`. It finds `lib/` next to the repo by itself; pass `--lib` or set `FORGE_LIB` to use another library. `forge --help` lists every flag. Times below are for an RTX 5070 with the daemon warm.

| Command | Cost | What it does |
|---|---|---|
| `forge check model.glsl` | free | Compiles the model, runs the checks and builds the export mesh to find loose pieces. Prints text only. Under 2 s. |
| `forge preview model.glsl` | 1 round | Runs the checks, renders a labelled sheet of 9 views, saves the round in `rounds/NNN/` next to the model. Under 1 s. |
| `forge preview model.glsl --close X,Y,Z,R` | same round | Also renders a close-up centred on a point, framing radius R. Add `,AZ,EL` to set the camera angle. Repeat `--close` for more. |
| `forge view model.glsl -o a.png --az 35 --el 14 --res 1024x768 --lens 50 --margin 0.80 --light outdoor` | 1 round | One image written directly to `-o`. Modes: `beauty`, `clay`, `albedo`, `normals`, `parts`, `steps`, `slice`. Supports `--light studio\|outdoor`, `--sun AZ,EL`, `--tonemap standard\|filmic\|agx`, and `--compare target.png` side-by-side output. |
| `forge game model.glsl` | free | Exports `model.glb` for game engines and other 3D tools: a low-poly mesh with UV maps and baked maps (base colour, metal-rough, normal, emission). One named node for each part. The shape sets the triangle count (see below). About 2–15 s. |
| `forge mesh model.glsl` | free | Same as `game`, with `--quality hero` and 4096 maps. |

`check` is cheap: use it to catch errors before you preview. Preview when you have changes to check, not after each small edit. The preview uses the same lights, background and exposure as the final studio render. Read the sheet image after each preview. The sheet has: front right (large), front, right side, back left, top, two clay views (form only, no colour), front left, and a parts view (one flat colour for each part).

Compile errors name the line in your file. The checks report: parts cut off by the bounds, pieces that float, bad distances, and the real size.

## The model file

```glsl
// @part 1 body
// @part 2 lens
const vec3 BOUNDS_MIN = vec3(-0.2, 0.0, -0.2);   // plain numbers; the model must fit inside with a small margin
const vec3 BOUNDS_MAX = vec3( 0.2, 0.5,  0.2);

Field map(vec3 p) {                               // required
    Field f = F(sdSphere(p - vec3(0, 0.2, 0), 0.15), withPart(mCopper(), 1.0));
    f = fFillet(f, F(sdCylinder(p - vec3(0, 0.05, 0), 0.1, 0.05), withPart(mBrass(), 1.0)), 0.01);
    return f;
}
void finish(vec3 p, Surf s, inout Material m) {   // optional: colour and roughness detail
    patina(m, s, p, 0.3); grime(m, s, p, vec3(0.05, 0.04, 0.03), 0.5);
}
float bump(vec3 p, Material m) {                  // optional: fine relief, in metres
    return bumpHammered(p, 0.03, 0.00004) + bumpGrain(p, 260.0, 0.00002);
}
```

- **Axes and units:** Y is up. +Z is the front. Units are metres. Use real sizes. Put the base of the object at y = 0.
- **`map`** returns a `Field`: distance `d` (negative inside) and a `Material`.
- **`Material`** fields: `color` (linear RGB), `rough`, `metal`, `sss`, `emit`, `emitColor` (linear RGB, independent of `color`), `trans` (glass), `part`, `coat`, `coatRough`, `sheen`, `aniso`. Make one with `mat(srgb, rough, metal)` or a preset such as `mBrass()`, then change fields. Use `mGlow(srgb, strength)` or `withEmit(m, srgb, strength)` so emissive surfaces stay saturated in bright daylight.
- **Parts:** `withPart(m, 3.0)` tags a material. Each part number becomes one named mesh object (`// @part 3 name`). Use `m.part` in `finish` and `bump` to treat each part differently.
- **`finish`** gets `Surf s`: `s.n` normal, `s.edge` (1 on convex edges), `s.crease` (1 in concave corners), `s.occ` (1 where occluded). Use them to put wear on edges and dirt in corners.
- **Part axes:** parts with an axis point along +Y. For other axes, swizzle the point: `sdCylinder(p.yxz, ...)` lies along X, `p.xzy` along Z. `aimY(p, at, dir)` aims any +Y part along a direction.

The full list of shapes, operators, parts and finishes is in `docs/REFERENCE.md`. The source with comments is `lib/forge.glsl` and `lib/crane_sdf.glsl`. `examples/raygun/model.glsl` is a complete model.

## How to get a good model

1. **Plan real dimensions first.** Write the main sizes as constants. Wrong proportions are the most visible fault.
2. **Build the large forms, then the medium parts, then the small detail.** Real objects have detail at three scales.
3. **Join parts as they are made in life.** Use `fFillet` or `fBlend` for cast, welded and soldered joins. Use `fUnion` for bolted parts, and add the bolt. Round every edge a little (`- 0.001` on a distance, or the `Round` operators): a perfectly sharp edge looks fake.
4. **Use lathes and sweeps for the main shapes.** `sdLatheSmooth` gives spun and turned forms. `sdPipe` and `sdCubicTube` give tubes, handles and hoses. `sdSpline2` with `sdExtrusion` gives flat cut shapes.
5. **Repeat with the domain tools**, not with loops: `pModPolar` for parts around an axis, `pModLimited1` for rows, `abs(p.x)` for mirror symmetry. One evaluation then draws every copy.
6. **Give each material a finish.** Flat, even colour looks like plastic. Add `mottle` to large surfaces, wear on edges, grime in corners, and a small `bump`.
7. **Look at every view of the sheet** and at close-ups of the detailed areas. Check the back and the top.

## Organic forms

Animals, plants and rock need soft forms with no visible seams.

- **Join with C2 blends.** `fBlendC2(a, b, k)` joins two forms with no crease line in reflections. Use it for head to neck, limb to body and muscle to muscle. `fBlendHardC2` keeps a hard material line (an eye in its socket, a claw in a toe). `fCutSmooth` cuts a soft hollow (an ear, a nostril, an eye socket).
- **Build bodies from tapered parts.** `sdTaperedCapsule` gives a limb segment that thins along its length. `sdLimb(p, a, b, c, ra, rb, rc)` gives a bent leg, neck or tail through three points. `sdEllipsoidApprox` gives skulls, ribcages and haunches. `sdHorn` gives curved horns, claws and fangs. `sdLeaf` gives leaves and petals.
- **Warp for gesture.** `pTaperY` narrows a part as it rises. `pShearXY` leans it. `pBendXY` curves it. Scale the warped distance by about 0.7.
- **Use the organic materials.** `mFur`, `mStone`, `mMoss`, `mBark`, `mEye`, `mWetNose`, `mIvory` and `mPorcelain`. Use `fPaint` with a soft edge (`w` of 1 to 3 cm) for coat colour changes, such as a cream chest on a russet coat.
- **Finish fur, rock and moss.** In `finish`, `furTint` adds strand colour and `moss` grows moss on upward faces and in creases. In `bump`, `bumpFur` gives strand relief along a direction, `bumpStone` gives weathered rock and `bumpBark` gives furrowed bark. Keep fur relief below 1 mm: real fur reads from colour more than from relief.
- **Shape rock with noise.** Subtract a little `sdRidgeNoise` from an ellipsoid (about 2 to 6 mm), then scale the distance by about 0.8.

## More features

### Materials

- **Clearcoat:** `withCoat(m, coat, coatRough)` adds a clear lacquer layer (car paint, lacquered wood, wet eyes). `mEye`, `mWetNose`, `mEnamel`, `mCeramic` and `mPorcelain` already have a coat.
- **Sheen:** `withSheen(m, 0.5)` adds a soft rim on cloth, velvet and fur. `mFur`, `mFabric` and `mMoss` already have sheen.
- **Anisotropy:** `withAniso(m, 0.6)` stretches the highlight on brushed metal.
- The game export writes coat and sheen as `KHR_materials_clearcoat` and `KHR_materials_sheen`.

### Shapes and warps

- **Lattice:** `pLattice(p, lo, hi, c000, c100, c010, c110, c001, c101, c011, c111)` bends a part with a 2x2x2 cage, like the Blender Lattice modifier. Each `c` is the offset of one corner (`c100` is the corner at `hi.x, lo.y, lo.z`). All zero is no change. Multiply the distance by about 0.7.
- **Profile sweep:** `evalCubicFrame(p, a, b, c, d, twistRad)` gives a cross-section point `sf.uv` along a cubic Bezier. Give `sf.uv` to any 2D shape, then close the ends with `sdSweepCap`:
  ```glsl
  SweepFrame sf = evalCubicFrame(p, A, B, C, D, 0.0);
  float d = sdSweepCap(sdBox2(sf.uv, vec2(0.012, 0.004)), sf, 0.0);   // flat strap
  ```
  Use it for moulding, rails, blades, picture frames and twisted bars (`twistRad` turns the section along the curve).
- **Surface wrap:** `opSurfaceWrap(baseD, maskD, thickness, offset)` lays a plate or strap of `thickness` on top of a part, trimmed where `maskD < 0` (Blender Shrinkwrap plus Solidify).
- **Lettering:** `sdGlyph(uv, ch, stroke)` gives one character (`0-9`, `A-Z`, `-`, `.`, `/`) in a unit cell. Use `opEngrave` or `sdExtrusion` to cut or raise it on a plate.

### Images: repeating textures, decals and PBR sets

Bind up to **12 PNG images** to slots `0..11`:
- `// @tex 0 stone.png` — seamless repeating texture (`GL_REPEAT`) for tiled materials, walls, roofs, terrain, and PBR maps.
- `// @decal 1 crest.png` (or `--decal 1=crest.png`) — clamped sticker (`GL_CLAMP_TO_EDGE`).

Helpers:
- `sampleTexTriplanar(slot, p, s.n, repeatsPerMetre)` / `sampleTexBox(slot, p, s.n, repeatsPerMetre)` — seamless repeating projection with upright +Y orientation (`sampleTexBox` keeps sharp corners).
- `applyTex(m, rgba, rough)` / `applyPbrTriplanar(m, p, s.n, scale, albedoSlot, roughSlot, metalSlot)` — paint color (converting sRGB to linear) and optional linear roughness/metallic maps (`-1` to skip).
- `bumpTexTriplanar(slot, p, repeatsPerMetre, heightMeters)` in `bump()` — automatic luminance relief using the surface normal `gBumpN`.
- `sampleDecalPlanar(slot, p, origin, right, up, size)` — projects a clamped sticker onto a region.
- `bumpHeightmap(slot, uv, metres)` in `bump()` — relief from the red channel.

```glsl
// @tex 0 stone.png
void finish(vec3 p, Surf s, inout Material m) {
    if (m.part == 1.0) {
        applyTex(m, sampleTexTriplanar(0, p, s.n, 0.25), 0.82);
        m.color *= mix(0.65, 1.0, 1.0 - s.occ); // layer analytic AO on top
    }
}
float bump(vec3 p, Material m) {
    return (m.part == 1.0) ? bumpTexTriplanar(0, p, 0.25, 0.035) : 0.0;
}
```

### Scatter

`// @detail part 3 4` keeps part 3 four times closer to the model than the rest. `// @detail 0.1,0.5,0,0.05 3` does the same for a sphere at (0.1, 0.5, 0) with radius 0.05. Use it for a face, a logo or a grip that is seen up close.

`// @scatter 0 count=300 r=0.006..0.014 normal_y=0.5 part=1 seed=7` drops instances of group 0 onto the upward faces of part 1. Draw them in `map`:

- `sdScatterPebbles(p, 0)` gives half-sunk pebbles. `sdScatterRivets(p, 1)` gives dome rivets.
- For your own shape, call `ScatterHit h = scatterQuery(p, group)`. Draw the shape at `h.localP` (+Y is the surface normal) with size `h.radius`, and vary it with `h.seed`. Always take `min(shapeDistance, h.dBound)`, and use `h.dBound` alone when `h.found == 0`.

### Commands

| Command | What it does |
|---|---|
| `forge probe model.glsl --drop X,Z` | Drops a ray from above and prints the surface point, normal and part. Also `--ray X,Y,Z,DX,DY,DZ` and `--point X,Y,Z`. Use it to place one part on another. |
| `forge game model.glsl --quality hero` | Sets how close the model is seen: `background`, `prop` (default) or `hero`. Forge uses as few triangles as keep the shape within 0.6%, 0.25% or 0.1% of the model's size. The normal map carries the smaller detail. |
| `forge game model.glsl --max-error 0.5` | Keeps the shape within 0.5 mm instead, with as few triangles as that allows. |
| `forge game model.glsl --tris 8000` | Uses exactly 8,000 triangles. If that breaks the shape, Forge stops above it and says so. |
| `forge game model.glsl --atlas auto\|single\|part` | UV layout: `auto` (default) uses one atlas on small props and per-part atlases (up to `--tex` each, one glTF material per `@part`) whenever a single atlas would exceed 4 mm/texel. |
| `forge game model.glsl --displace 1.0` | Displaces the dense mesh along surface normals by `bump()` before decimation, giving true silhouette relief (stone blocks, shingles, bark). |
| `forge game model.glsl --bake-ao 0.35` | Multiplies analytic ambient occlusion into `base_color` for renderers (such as Cycles glTF import) that ignore glTF `occlusionTexture`. |
| `forge game model.glsl --alpha-glass` | Exports glass with `alphaMode: BLEND` RGBA instead of `KHR_materials_transmission` for game engines that ignore transmission. |
| `forge game model.glsl --lods 20000,8000,2000` | Writes `_lod0`, `_lod1` and `_lod2` GLB files with those triangle counts, and prints the triangles of each part. |
| `forge game model.glsl --quads` | Also writes a quad-dominant `.obj` with `.mtl` and PBR maps. |
| `forge handoff model.glsl -o rig_ready.blend` | Exports the model and builds a Blender file ready for rigging: one object per part, origins at the world origin, base at z = 0, full Principled materials, images packed. Add `--quads` for quad topology, or `--quadriflow N` for about N QuadriFlow quads per part. |

Use Forge for the fast static roughout. Use `forge handoff` when the model needs bones, weights, shape keys or cloth: rig and animate it in Blender.

## Limits and pitfalls

- **Loose pieces.** `check` builds the export mesh and lists each loose piece with its centre. If a piece should be attached, move it or raise the blend width. If many tiny pieces follow one shape, its distance is wrong there: test it with `forge probe --point`.
- GLSL has no recursion and no dynamic arrays. Write float literals with a decimal point (`1.0`, not `1`).
- **Warps stretch distance.** After a twist, bend, noise displacement or non-uniform scale, multiply that part's distance by about 0.6 to 0.8. The check reports this as "distance grows too fast".
- **Smooth joins add volume** where three or more parts meet. Use a smaller width or `fFillet`.
- **Cuts:** the cutter must reach past the surface it cuts. Make cutters a little longer than the hole.
- **Mesh detail:** the mesh cell size is the longest side of the bounds divided by `--res`. A feature thinner than about 2 cells is lost in the mesh. Keep geometric detail above that size, and put finer detail in `bump` and `finish`. Bump finer than a cell also blurs in the mesh.
- **Glass** (`trans = 1`) must be a closed solid with real thickness, with open space behind it. A window into a body needs three steps: make the body hollow (`opOnion(d, 0.006)` gives a shell 6 mm thick, centred on the old surface), cut the hole through the shell, and put a glass disc in the hole. Glass over solid material shows as a dark pane.
- **Thin walls:** keep shells and plates at least 4 mesh cells thick.
- Tight bounds give sharper previews and a finer mesh.
