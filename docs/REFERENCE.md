# Forge library reference

Generated from `lib/forge.glsl` and `lib/crane_sdf.glsl`. Read those files for the code.

## Forge library


### Materials

- `struct Material { vec3 color; float rough; float metal; float sss; float emit; float trans; float part; float coat; float coatRough; float sheen; float aniso; vec3 emitColor; };`: color is LINEAR rgb. part is a categorical index: each part becomes one named mesh object. coat and coatRough: clear lacquer layer (wet eyes, enamel, car paint). sheen: soft rim on cloth and fur. aniso: stretched highlight along the brush direction (brushed metal), 0 to 1.
- `struct Field { float d; Material m; };`
- `struct Surf { vec3 n; float edge; float crease; float occ; };  // convex edge, concave crease, occlusion: all 0..1`
- `Material mat(vec3 srgb, float rough, float metal)`
- `Material withPart(Material m, float part)`
- `Material withCoat(Material m, float coat, float coatRough)`: Clear lacquer layer: coat 0 to 1, coatRough is the roughness of the lacquer itself.
- `Material withSheen(Material m, float sheen)`: Soft velvet rim light: 0 to 1. Use about 0.5 for cloth, fur and moss.
- `Material withAniso(Material m, float aniso)`: Anisotropic (brushed) highlight: 0 to 1.
- `Material withEmit(Material m, vec3 srgb, float strength)`: Independent emission colour (sRGB) and strength, separate from diffuse base color so glow does not wash out in daylight.
- `vec3 materialEmit(Material m)`: Linear HDR emission radiance for a material. Falls back to m.color * m.emit when emitColor is unset.
- `Material mixMat(Material a, Material b, float t)`
- `Material mSteel()`: Presets. Change any field after the call: Material m = mSteel(); m.rough = 0.2;
- `Material mSteelDark()`
- `Material mChrome()`
- `Material mIron()`
- `Material mAluminium()`
- `Material mBrass()`
- `Material mBronze()`
- `Material mCopper()`
- `Material mGold()`
- `Material mPlastic(vec3 srgb)`
- `Material mPlasticMatte(vec3 srgb)`
- `Material mPaint(vec3 srgb)`
- `Material mEnamel(vec3 srgb)`
- `Material mRubber()`
- `Material mWood(vec3 srgb)`
- `Material mLeather(vec3 srgb)`
- `Material mFabric(vec3 srgb)`
- `Material mCeramic(vec3 srgb)`
- `Material mBone()`
- `Material mSkin(vec3 srgb)`
- `Material mGlass(vec3 srgb)`
- `Material mGlow(vec3 srgb, float strength)`
- `Material mStone(vec3 srgb)`: Weathered stone, matte.
- `Material mMoss()`: Velvety moss as a solid material. For moss that grows on another surface, use moss() in finish().
- `Material mBark(vec3 srgb)`
- `Material mFur(vec3 srgb)`: Fur seen as a surface: matte with a little light bleed. Add bumpFur and furTint for strands.
- `Material mEye(vec3 irisSrgb)`: Glossy wet eye. Model the pupil and iris as painted regions (fPaint) on top of it.
- `Material mWetNose()`: Glossy dark nose leather.
- `Material mIvory()`
- `Material mPorcelain(vec3 srgb)`

### Fields (distance + material)

- `Field F(float d, Material m)`
- `Field fUnion(Field a, Field b)`
- `Field fBlend(Field a, Field b, float k)`: Smooth join. Geometry and material blend over width k.
- `Field fBlendHard(Field a, Field b, float k)`: Smooth join of the geometry, hard boundary between the two materials (a weld, a fitted part).
- `Field fBlendC2(Field a, Field b, float k)`: Organic smooth join (C2: no visible crease line in reflections). k is the full blend width. Geometry and material blend together. Use it for muscles, limbs, heads and necks.
- `Field fBlendHardC2(Field a, Field b, float k)`: C2 smooth join of the geometry, hard boundary between the two materials (an eye in its socket, a claw in a toe).
- `Field fCutSmooth(Field a, float cutter, float k)`: Soft cut with a smooth rim of width k (an ear hollow, a nostril, an eye socket). The cut keeps a's material.
- `Field fFillet(Field a, Field b, float r)`: Round fillet of radius r between two parts, hard material boundary.
- `Field fCut(Field a, float cutter)`: Cut `cutter` out of a. The cut surface keeps a's material.
- `Field fCutRound(Field a, float cutter, float r)`: Cut with a rounded rim of radius r.
- `Field fCutMat(Field a, float cutter, Material inner)`: Cut, and give the cut surface its own material (a painted recess, a bored hole in bare metal).
- `Field fIntersect(Field a, float keep)`
- `Field fPaint(Field a, float region, Material m, float w)`: Repaint the surface of a where region < 0. w is the softness of the paint edge (0 = hard).

### Distance operators

- `float opUnionRound(float a, float b, float r)`: Round fillet (true circular arc of radius r), chamfer (45 degree flat of size r).
- `float opIntRound(float a, float b, float r)`
- `float opSubRound(float a, float b, float r)`
- `float opUnionChamfer(float a, float b, float r)`
- `float opIntChamfer(float a, float b, float r)`
- `float opSubChamfer(float a, float b, float r)`
- `float opPipe(float a, float b, float r)`: A tube of radius r along the line where two surfaces meet (a weld bead, a gasket, piping).
- `float opEngrave(float a, float b, float r)`: V groove of depth r cut into a along the surface b = 0 (a panel line, a seam).
- `float opGroove(float a, float b, float ra, float rb)`: Square groove (depth ra, half width rb) cut into a along b = 0; opTongue raises a ridge.
- `float opTongue(float a, float b, float ra, float rb)`
- `float opOnion(float d, float t)`: Hollow shell with wall thickness t, centred on the old surface.

### Transforms (apply to the point)

- `vec3 rotX(vec3 p, float a)`
- `vec3 rotY(vec3 p, float a)`
- `vec3 rotZ(vec3 p, float a)`
- `vec3 aimY(vec3 p, vec3 at, vec3 dir)`: Rotate p into a frame whose +Y axis is `dir` and whose origin is `at`. Use it to aim any +Y part.
- `float pMod1(inout float p, float size)`: Repeat along one axis. Returns the cell index. Limited form keeps cells lo..hi only.
- `float pModLimited1(inout float p, float size, float lo, float hi)`
- `float pModPolar(inout vec2 p, float n)`: Repeat n times around the Y axis. Pass p.xz. The first copy sits on +X. Returns the copy index.
- `vec3 pReflect(vec3 p, vec3 n)`: Mirror across a plane through the origin with unit normal n.
- `vec3 pTwistY(vec3 p, float k)`: Twist around Y (radians per metre) and bend in the XY plane. Both stretch space: multiply the distance of the warped part by about 0.6 to 0.8.
- `vec3 pBendXY(vec3 p, float k)`
- `vec3 pTaperY(vec3 p, float k)`: Taper: the part gets narrower as y rises when k > 0 (k = 2 halves the width at y = 0.5 m). Scale the distance by about 0.7.
- `vec3 pShearXY(vec3 p, float k)`: Shear: the part leans toward +X as y rises (k = dx/dy). Scale the distance by about 1 / sqrt(1 + k * k).

### More primitives

- `float sdCapsuleY(vec3 p, float halfH, float r)`
- `float sdRoundCylinder(vec3 p, float radius, float halfH, float rounding)`
- `float sdCappedCone(vec3 p, float halfH, float r0, float r1)`: Cone frustum on Y: radius r0 at y = -halfH, r1 at y = +halfH. Exact.
- `float sdTube(vec3 p, float rOuter, float rInner, float halfH)`: Tube (hollow cylinder) on Y.
- `float sdHexPrism(vec3 p, float apothem, float halfH)`
- `float sdBoxFrame(vec3 p, vec3 b, float e)`: Wire frame of a box: e is the bar half thickness.
- `float sdLink(vec3 p, float le, float r1, float r2)`: Chain link in the XY plane: straight half length le, bend radius r1, wire radius r2.
- `float sdTorusArc(vec3 p, vec2 sc, float ra, float rb)`: Part of a torus around Y: sc = (sin, cos) of the half opening angle, centred on +Z.
- `float sdOctahedron(vec3 p, float s)`
- `float sdPyramid(vec3 p, float b, float h)`: Square pyramid: base half width b at y = 0, apex at y = h. Bound, not exact.

### 2d shapes -> extrude or revolve

- `float sdCircle2(vec2 p, float r)`
- `float sdNgon2(vec2 p, float apothem, float n)`
- `float sdTrapezoid2(vec2 p, float r1, float r2, float he)`
- `float sdArc2(vec2 p, vec2 sc, float ra, float rb)`: Ring segment: sc = (sin, cos) of the half angle, centred on +Y; ra = radius, rb = half width.
- `float sdStar2(vec2 p, float r, float n, float m)`: Five-point star style shape: n points, outer radius r, inner ratio m in (2, n).
- `float sdGear2(vec2 p, float r, float n, float depth)`: Involute-like gear outline: pitch radius r, n teeth, tooth depth (root to tip).
- `float sdPointedArch2(vec2 uv, float halfW, float yBot, float ySpring)`: Pointed (equilateral Gothic) arch in 2D: half width halfW, bottom yBot, springing ySpring.
- `vec3 voronoi2(vec2 x)`: 2D Voronoi cellular pattern: returns (distance to nearest cell edge, cell hash 0..1, distance to cell center).
- `float sdGableRoof(vec3 p, float halfW, float halfL, float height, float thick)`: Pitched gable roof slab along Z: half width halfW (X), half length halfL (Z), peak height above y=0, slab thickness thick.
- `float sdSpire(vec3 p, float baseApothem, float height, float sides, float flare)`: Polygonal spire with optional concave bell-cast flare (flare = 0..0.35). Base at y = 0, apex at y = height.
- `vec4 ashlarPattern(vec2 uv, float courseH, float blockL)`: Stylized ashlar stone masonry pattern in 2D (metres). Returns (distToMortar, blockHash 0..1, localV 0..1, localU 0..1).
- `vec3 shinglePattern(vec2 uv, float rowH, float tileW, float scalloped)`: Overlapping roof shingle pattern in 2D (metres). scalloped in 0..1 rounds the bottom edge (fish-scale). Returns (distToEdge, tileHash 0..1, rowFrac 0..1 where 0 = bottom lip).
- `vec2 lathe(vec3 p)`: Revolve a 2D shape around Y: evaluate the 2D shape at lathe(p). x = radius, y = height.
- `float sdLathe(vec3 p, vec2 prof[16], int n)`: Lathe a profile. prof[i] = (radius, height) from the bottom to the top, up to 16 points. The outline closes on the axis. Subtract a small value from the result to round all corners.

### Smooth curves (quadratic b-splines; exact distance, after inigo quilez's sdbezier)

- `float cross2(vec2 a, vec2 b)`
- `vec2 sdBezierSide2(vec2 pos, vec2 A, vec2 B, vec2 C)`: Returns (distance, side). side > 0 on the right of the direction of travel.
- `float sdLatheSmooth(vec3 p, vec2 prof[16], int n)`: Smooth lathe. prof[i] = (radius, height) control points from the bottom to the top, 3 to 16 points. The curve starts at the first point, ends at the last, and is pulled toward the points between them (corners become round). Repeat a point twice for a sharp corner. Ends that are off the axis get flat caps.
- `float sdSpline2(vec2 p, vec2 pts[16], int n)`: Smooth closed outline in 2D through up to 16 control points (either winding). Extrude it with sdExtrusion.
- `float sdExtrudePoly(vec3 p, vec2 pts[16], int n, float halfThickness)`: Extrude a profile outline along Z. pts = up to 16 points, counter-clockwise or clockwise.

### Mechanical parts (axis +y)

- `float sdThread(vec3 p, float r, float pitch, float halfLen)`: External thread: major radius r, pitch, on -halfLen..halfLen. Use it in place of a plain cylinder.
- `float sdKnurl(vec3 p, float r, float halfLen, float n, float depth)`: Diamond knurl on a cylinder of radius r: n diamonds around, relief depth. Returns the knurled cylinder.
- `float sdRibbed(vec3 p, float r, float halfLen, float n, float depth)`: Straight grip ribs on a cylinder: n ribs, relief depth.
- `float sdHelix(vec3 p, float R, float r, float pitch, float halfLen)`: Coil spring / helix: coil radius R, wire radius r, pitch, on -halfLen..halfLen.
- `float sdHexBolt(vec3 p, float af, float headH, float shankR, float shankLen)`: Hex bolt: head sits on the plane y = 0 and rises to headH; shank goes down to -shankLen. af = distance across the flats. The head has a chamfered top.
- `float sdHexNut(vec3 p, float af, float h, float bore)`: Hex nut on the plane y = 0, with a bore.
- `float sdScrewHead(vec3 p, float r, float h, int slot)`: Screw heads on the plane y = 0. slot = 0 none, 1 slotted, 2 cross (Phillips), 3 hex socket.
- `float sdRivet(vec3 p, float r)`: Dome rivet on the plane y = 0.
- `float sdWasher(vec3 p, float rOuter, float rInner, float h)`: Washer or flange ring on the plane y = 0.
- `float sdSlots(vec3 p, float n, float pitch, vec3 halfSize)`: Row of slots (vents): n slots spaced `pitch` along X, each halfSize, cut along Y. Returns the cutter.
- `float sdPipe(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, float r)`: Round tube along a cubic Bezier (pipe, hose, cable, handle, horn). Thin wrapper on Crane's sweep.
- `float sdRope(vec3 p, float r, float n, float twist, float halfLen)`: Twisted rope or braided cable along Y: n strands.

### Organic shapes

- `float sdTaperedCapsule(vec3 p, vec3 a, vec3 b, float ra, float rb)`: Capsule whose radius changes from ra at a to rb at b. Exact (a round cone).
- `float sdLimb(vec3 p, vec3 a, vec3 b, vec3 c, float ra, float rb, float rc)`: Bent organic limb, neck or tail: from a through the joint b to c, radius ra, rb, rc at those points. The joint is a soft C2 blend, so it reads as one smooth form with a slight bulge at b.
- `float sdHorn(vec3 p, float len, float rBase, float rTip, float curve)`: Horn, claw, tusk or fang: base on the plane y = 0, grows along +Y for length len and curls toward +Z by `curve` radians in total (negative curls toward -Z). The radius goes from rBase to rTip.
- `float sdLeaf(vec3 p, float len, float width, float thickness)`: Leaf or petal: stem end at the origin, tip at y = len, flat in the XY plane, slightly cupped toward +Z. width is the widest point; thickness is the blade thickness with a fully rounded edge.
- `float sdRidgeNoise(vec3 p, float freq)`: Ridged fractal noise, 0..1, with sharp crests and soft valleys (rock strata, bark ridges, fur clumps).

### Surface finish helpers (use inside finish())

- `float triplanarNoise(vec3 p, float freq)`
- `void wearEdges(inout Material m, Surf s, vec3 p, Material bare, float amount)`: Bare material shows through on worn convex edges.
- `void grime(inout Material m, Surf s, vec3 p, vec3 srgb, float amount)`: Dark, rough grime collects in creases and occluded corners.
- `void patina(inout Material m, Surf s, vec3 p, float amount)`: Green-blue verdigris on copper, brass and bronze: gathers in creases and runs downward.
- `void rust(inout Material m, Surf s, vec3 p, float amount)`: Orange-brown rust on iron and steel.
- `void mottle(inout Material m, vec3 p, float freq, float amount)`: Fine tonal variation so large surfaces are not one flat value. amount about 0.1 to 0.3.
- `void scratches(inout Material m, vec3 p, float density, float amount)`: Sparse fine scratches that change roughness (polished metal, painted panels).
- `void woodGrain(inout Material m, vec3 p, float scale)`: Wood: ring and streak colour from a point in the wood's own frame (grain runs along Y).
- `void moss(inout Material m, Surf s, vec3 p, float amount)`: Velvety green moss: gathers on upward-facing surfaces (s.n.y) and in creases, in soft clumps.
- `void furTint(inout Material m, vec3 p, vec3 tipSrgb, vec3 rootSrgb, float freq)`: Fur strand colour: darker toward rootSrgb in the gaps between clumps, lighter toward tipSrgb on the tips. It keeps the coat colour of each region. freq sets the strand clump size (about 150 to 400).

### Bump helpers (use inside bump(); return metres)

- `float bumpGrain(vec3 p, float freq, float h)`
- `float bumpCast(vec3 p, float h)`: Cast or forged metal: a soft, fine orange-peel surface with no cell edges.
- `float bumpHammered(vec3 p, float cell, float h)`: Hammered sheet metal: overlapping round dimples about `cell` wide, with soft rounded ridges between them. Returns h on the flat surface and close to 0 at the bottom of the deepest dimples.
- `float bumpLeather(vec3 p, float h)`: Leather: fine wrinkle cells.
- `float bumpBrushed(vec3 p, vec3 dir, float h)`: Brushed metal: fine lines along dir.
- `float bumpWeave(vec3 p, float threads, float h)`: Woven cloth.
- `float bumpFur(vec3 p, vec3 dir, float freq, float h)`: Fur: fine strands that run along dir, grouped in soft clumps. freq about 300 to 900.
- `float bumpBark(vec3 p, float h)`: Bark: deep furrows and ridges that run along Y.
- `float bumpStone(vec3 p, float h)`: Stone: weathered facets and pits at two scales.

### Blender-parity audit helpers (shrinkwrap, loft, bend, glyphs)

- `vec3 opElongate(vec3 p, vec3 halfSpan)`: Exact non-distorting stretch (Inigo Quilez opElongate): pass the returned point to any SDF.
- `vec3 pBendY(vec3 p, float k)`: Bend along Y in the XY plane (spines, tails, handles, bows). Multiply warped distance by ~0.75.
- `float opSurfaceWrap(float baseD, float maskD, float thickness, float offset)`: Exact SDF Shrinkwrap: wraps a plate, strap, brail or patch of `thickness` sitting `offset` outside `baseD`, trimmed to `maskD < 0`. Replaces Blender's Shrinkwrap + Solidify in one exact operation.
- `float sdLoft(float dBottom, float dTop, float y, float halfH)`: Smooth 2D-to-2D loft along Y from -halfH (dBottom) to +halfH (dTop), e.g. square base to round neck.
- `float sdHollowBox(vec3 p, vec3 halfSize, float wall)`: Open-top hollow box (crate, tray, frame housing) with wall thickness `wall`.
- `float sdSquarePipe(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, vec2 halfSection)`: Flat strap / rectangular ribbon swept along a 3D cubic Bezier (a, b, c, d), half cross-section (w, h).
- `float sdSeg2(vec2 p, vec2 a, vec2 b)`: 2D line segment distance (helper for engraved/embossed glyphs and panel markings).
- `float sdGlyph(vec2 p, int ch, float stroke)`: Crisp vector-stroke 2D glyph in unit cell [-0.5, 0.5] x [-0.5, 0.5] for maker's plates and dials. ch: ASCII code for 0-9 (48..57), A-Z (65..90), '-' (45), '.' (46), '/' (47). Returns signed distance.

### Lattice and profile sweeps

- `vec3 pLattice(vec3 p, vec3 lo, vec3 hi, vec3 c000, vec3 c100, vec3 c010, vec3 c110, vec3 c001, vec3 c101, vec3 c011, vec3 c111)`: Free-form lattice (Blender Lattice modifier with 2x2x2 points). The cage is the box lo..hi. Each c is the OFFSET of one corner (c100 = corner at hi.x, lo.y, lo.z); all zero is no change. The shape moves with the offsets. Outside the cage the offset of the nearest cage point holds, so far distances stay sensible. Evaluate the SDF at the returned point and multiply its distance by about 0.7.
- `struct SweepFrame { vec2 uv; float t; float scale; float dBound; };`: Local frame of a sweep. uv = point in the cross-section plane; t = 0..1 along the curve; scale = distance correction for twist (sdSweepCap applies it); dBound < 0 between the two ends of the curve.
- `SweepFrame evalCubicFrame(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, float twistRad)`: Closest point on the cubic Bezier (a, b, c, d), with a cross-section frame carried smoothly along the curve (no flips, no jumps at segment joins) and turned by twistRad * t. At t = 0, uv.y points toward world +Y (toward +X if the curve starts vertical). Pass sf.uv to any 2D shape, then close it with sdSweepCap.
- `float sdSweepCap(float profile2d, SweepFrame sf, float halfCap)`: Close a sweep: profile2d is any 2D distance at sf.uv (sdBox2, sdStar2, sdGear2, sdSpline2, a blade outline). halfCap extends the solid past each end of the curve (0 = flat cut exactly at the end points).

### Image textures, decals and heightmaps (gpu)

- `vec4 sampleTex(int slot, vec2 uv)`: Sample image slot 0..11 directly (wraps seamlessly when loaded with // @tex).
- `vec4 sampleDecal(int slot, vec2 uv)`: RGBA of image slot 0..11 at uv (0..1). Returns vec4(0) outside the image (for planar stickers).
- `vec4 sampleDecalPlanar(int slot, vec3 p, vec3 origin, vec3 right, vec3 up, vec2 size)`: Project an image straight onto the model, like a sticker seen from the front. origin is the image centre; right and up are its directions; size is its width and height in metres. It goes through the model, so mask it by part.
- `vec4 sampleTexTriplanar(int slot, vec3 p, vec3 n, float scale)`: Seamless triplanar projection for a repeating texture (// @tex N path). scale = repeats per metre. Keeps PNG top oriented toward +Y on vertical walls.
- `vec4 sampleTexBox(int slot, vec3 p, vec3 n, float scale)`: Sharp box-projected repeating texture (no blurry triplanar blend on corners). scale = repeats per metre.
- `void applyPbrTriplanar(inout Material m, vec3 p, vec3 n, float scale, int albedoSlot, int roughSlot, int metalSlot)`: Apply a full PBR image texture set via triplanar projection. Pass -1 to skip roughSlot or metalSlot.
- `vec4 sampleDecalTriplanar(int slot, vec3 p, vec3 n, float scale)`: Tile an image over the model from three sides and blend by the normal n. scale = repeats per metre.
- `void applyDecal(inout Material m, vec4 rgba, float roughOverride)`: Paint a decal or texture sample over m by its alpha (converting sRGB to linear). roughOverride < 0 keeps roughness.
- `void applyTex(inout Material m, vec4 rgba, float roughOverride)`
- `float bumpHeightmap(int slot, vec2 uv, float heightMeters)`: Relief from the red channel of an image slot, in metres (use inside bump()). 0 outside the image.
- `float bumpTexTriplanar(int slot, vec3 p, vec3 n, float scale, float heightMeters)`: Triplanar luminance relief from a repeating texture slot (// @tex N path), in metres (use inside bump()).
- `float bumpTexTriplanar(int slot, vec3 p, float scale, float heightMeters)`

### Scattered instances (dev tree gpu only)

- `struct ScatterHit { vec3 localP; float radius; float seed; float dBound; int found; };`: localP = point in the instance frame (+Y = surface normal, random turn about Y); seed = 0..1 per instance. dBound is a safe distance to every instance not returned: always take min(shape distance, dBound).
- `ScatterHit scatterQuery(vec3 p, int group)`: Nearest instance of one scatter group around p.
- `float sdScatterPebbles(vec3 p, int group)`: Pebbles half sunk into the surface: flattened, randomly sized and turned stones.
- `float sdScatterRivets(vec3 p, int group)`: Dome rivets on the surface; radius is the rivet head radius.

## Core shapes, operators, noise and cell patterns (Keenan Crane, CC0)

- `float saturate(float x)`
- `vec3 saturate(vec3 x)`
- `float sq(float x)`
- `float max3(vec3 v)`
- `float min3(vec3 v)`
- `vec3 safeNormalize(vec3 v)`
- `float safeAtan(float y,float x)`
- `mat2 rotate2(float a)`
- `vec3 linearRGB(vec3 c)`
- `vec3 displayRGB(vec3 c)`
- `float sdSphere(vec3 p, float r)`
- `float sdPlane(vec3 p, vec3 unitNormal, float offset)`
- `float sdBox(vec3 p, vec3 halfSize)`
- `float sdRoundBox(vec3 p, vec3 halfSize, float radius)`
- `float sdBox2(vec2 p,vec2 halfSize)`
- `float sdRoundBox2(vec2 p,vec2 halfSize,float radius)`
- `float sdCapsule(vec3 p, vec3 a, vec3 b, float r)`
- `float sdCylinder(vec3 p, float radius, float halfHeight)`
- `float sdTorus(vec3 p, vec2 radii)`
- `float sdEllipsoidBound(vec3 p, vec3 r)`: Conservative, globally 1-Lipschitz ellipsoid field, not exact Euclidean distance. The radial sphere lower bound improves far-field stepping without changing zeros.
- `float sdEllipsoidApprox(vec3 p, vec3 r)`: Quilez-style local distance approximation. Fast and accurate near regular points, but NOT a certified distance bound. Useful for sculpting: its near-surface gradients blend more evenly than the conservative ellipsoid bound.
- `float sdEllipsoid(vec3 p, vec3 r)`
- `float sdEllipseApprox(vec2 p,vec2 r)`: Near-boundary distance approximation to an ellipse, with a finite center. Nonlinear warps of its input require their own tracing allowance.
- `float sdRoundCone(vec3 p, vec3 a, vec3 b, float r0, float r1)`: Exact distance to the convex hull of two spheres (requires |r0-r1|<|b-a|). This is a round cone, unlike a projection followed by a linearly varying radius.
- `float sdExtrusion(float planarDistance,float z,float halfThickness)`
- `float sdSegment2(vec2 p,vec2 a,vec2 b)`
- `float sdPolygon2(vec2 p,vec2 vertices[32],int count)`: Exact signed distance to a simple planar polygon, up to 32 vertices.
- `float sdSeed2(vec2 p,vec2 radii)`: Rounded seed with a pointed -Y end and a broad, smooth +Y end. Continuous cubic outline: closest-chord initialization followed by Newton refinement removes polygon facets from the cavity normals. The mirrored curve is convex, so its outward tangent normal also supplies the sign. This is a numerical distance approximation; radii must be positive.
- `float sdRoundedFin(vec3 p,float rootLength,float height,float rootThickness,float sweep,float rounding)`: Rounded, swept shark-fin profile. Local X is lateral thickness, Y is the direction along the root, and Z points out from the supporting surface. Curved leading/trailing edges are sampled cubic outlines, not round cones. Lenticular cross-sections give the faces a convex volume. The rootThickness / height ratio must stay <= .30. A smooth tapered ellipse supplies the face curvature, avoiding polygon-distance medial ridges across the broad face. The return uses a 1.65 allowance for its deformation; this is a distance bound approximation rather than an exact Euclidean SDF.
- `float sdHexagon2(vec2 p,float apothem)`
- `vec3 cubicBezier(vec3 a,vec3 b,vec3 c,vec3 d,float t)`
- `vec3 cubicTangent(vec3 a,vec3 b,vec3 c,vec3 d,float t)`
- `struct CurveHit { float d; float t; vec3 center; vec3 tangent; };`
- `CurveHit sdBezierSweep(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1,int segments)`: A finite union of exact rounded-cone segments approximates the sweep. The returned t/center/tangent provide a procedural material frame.
- `CurveHit sdCubicTubeProfile(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1,float easeRadius,float radiusStart)`: Smooth cubic tube with a linear radius profile. The segmented sweep supplies a robust initial guess; Newton refinement minimizes length(p-C(t))-r(t). This is a modeling distance approximation, not a certified distance bound. easeRadius=0: linear taper; =1: a C2 quintic radius transition. radiusStart delays that transition, preserving a uniform opening or lip along a curve.
- `CurveHit sdCubicTube(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1)`
- `CurveHit sdEasedCubicTube(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1)`
- `float opUnion(float a,float b)`
- `float opIntersection(float a,float b)`
- `float opSubtract(float object,float cutter)`
- `float opSmoothUnion(float a,float b,float k)`
- `float opSmoothIntersection(float a,float b,float k)`
- `float opSmoothSubtract(float object,float cutter,float k)`
- `float opSmoothUnionC2(float a,float b,float k)`: Compact cubic blend. Value and its first TWO derivatives match min outside the blend band. k is the full transition width, not the fillet radius.
- `float opSmoothUnionWeightC2(float a,float b,float k)`: Derivative weight of operand A in the cubic smooth union. Reuse this continuous weight for auxiliary texture coordinates or anatomical masks; Material.id is categorical and must never be used as a blend factor.
- `float opSmoothIntersectionC2(float a,float b,float k)`
- `float opSmoothSubtractC2(float a,float b,float k)`
- `float opShell(float d,float thickness)`
- `float opRound(float d,float r)`
- `vec3 repeat3(vec3 p,vec3 period)`
- `vec3 repeatLimited3(vec3 p,vec3 period,vec3 repetitions)`
- `float radiusWeightedCoordinate(float t,float r0,float r1)`: Integral_0^t 1/r(s) ds for a linear positive radius profile. Multiplying by arc length / angular pitch keeps repeated scales proportional as a tube tapers. The constant-radius limit is handled without cancellation.
- `float hash13(vec3 p)`
- `vec3 roundedSolidCells(vec3 p)`: Repeating solid cellular texture. Return (soft crown, F2-F1, cell value). 3D cells avoid UV poles or stretched finger charts; use in filtered bump/color.
- `float sdfNoise3(vec3 p)`: Prefixed scalar value noise: desktop GLSL reserves noise3 for a vec3 result.
- `float fbm3(vec3 p)`
- `float filteredNoise3(vec3 p,float frequency,float footprint)`: Band-limited solid grain. The footprint is world-space pixel width. Noise is evaluated in 3D so the pattern survives every camera and chart seam.
- `float skinGrain(vec3 p,float footprint)`
- `vec3 scaleCells(vec2 uv)`: Repeating hexagonal solid columns; two staggered sublattices suffice. uv may be any analytic function of a 3D point: no mesh UVs or texture assets. Return (raised relief [0,1], boundary distance, stable cell variation).
- `vec3 scuteCells(vec2 uv,vec2 repeatCells,float rooted)`: Overlapping rounded scutes: the height of the exposed lower lip competes with adjoining shingles. Borders are curved arcs, rather than Voronoi lines. The fixed neighborhood is independent of the model's total scale count. Return (soft relief, distance inside the winning scute, cell variation).
- `vec3 scuteCells(vec2 uv,vec2 repeatCells)`: Rooted=1 keeps a full rounded attachment and varies individual scales; rooted=0 retains the larger overlapping shields used on thighs and tails.
- `vec3 scuteCells(vec2 uv)`
- `vec3 fusedScaleCells(vec2 uv,vec2 period)`: Integrated skin scales: a jittered periodic cellular partition with broad rounded shoulders. Unlike overlapping scutes, the roots fill their cells and have no lifted free edge. Use shallow relief on necks, arms and faces. The chart remains regular; variation is confined to individual cell seeds.
- `vec3 pebbleCells(vec2 uv,vec2 repeatCells)`: Rounded, irregular solid scale cells for softer facial regions. Periodic hashing preserves wrapped seams; a fixed 3x3 neighborhood bounds cost.
- `vec3 roundedPlateCells(vec2 uv,vec2 repeatCells)`: Rounded plateau scales with gently irregular edges and soft beveled margins.
- `vec2 plateSeed(vec2 id,vec2 period)`: Periodic jittered Voronoi plates. Distance to bisectors supplies rounded bevels; no individual scales or texture image assets are instantiated.
- `vec3 organicPlateCells(vec2 uv,vec2 period)`
- `vec3 softFacePlateCells(vec2 uv,vec2 repeatCells)`: Independent fleshy facial scales: convex caps with rounded asymmetric margins. Shared bisector walls are absent; neighboring caps overlap softly.
