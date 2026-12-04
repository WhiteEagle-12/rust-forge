// Forge modeling library. Loaded after crane_sdf.glsl.
// Convention: Y is up, +Z is front, units are metres. Axis-aligned parts point along +Y;
// swizzle the point for other axes (p.yxz = along X, p.xzy = along Z).

// ---------------------------------------------------------------- materials
// color is LINEAR rgb. part is a categorical index: each part becomes one named mesh object.
// coat and coatRough: clear lacquer layer (wet eyes, enamel, car paint). sheen: soft rim on cloth and fur.
// aniso: stretched highlight along the brush direction (brushed metal), 0 to 1.
struct Material { vec3 color; float rough; float metal; float sss; float emit; float trans; float part; float coat; float coatRough; float sheen; float aniso; vec3 emitColor; };
struct Field { float d; Material m; };
struct Surf { vec3 n; float edge; float crease; float occ; };  // convex edge, concave crease, occlusion: all 0..1

Material mat(vec3 srgb, float rough, float metal) { return Material(linearRGB(srgb), rough, metal, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, vec3(0.0)); }
Material withPart(Material m, float part) { m.part = part; return m; }
// Clear lacquer layer: coat 0 to 1, coatRough is the roughness of the lacquer itself.
Material withCoat(Material m, float coat, float coatRough) { m.coat = coat; m.coatRough = coatRough; return m; }
// Soft velvet rim light: 0 to 1. Use about 0.5 for cloth, fur and moss.
Material withSheen(Material m, float sheen) { m.sheen = sheen; return m; }
// Anisotropic (brushed) highlight: 0 to 1.
Material withAniso(Material m, float aniso) { m.aniso = aniso; return m; }
// Independent emission colour (sRGB) and strength, separate from diffuse base color so glow does not wash out in daylight.
Material withEmit(Material m, vec3 srgb, float strength) { m.emitColor = linearRGB(srgb); m.emit = strength; return m; }
// Linear HDR emission radiance for a material. Falls back to m.color * m.emit when emitColor is unset.
vec3 materialEmit(Material m) {
    if (m.emit <= 0.0) return vec3(0.0);
    return (dot(m.emitColor, m.emitColor) > 1e-8) ? (m.emitColor * m.emit) : (m.color * m.emit);
}
Material mixMat(Material a, Material b, float t) {
    return Material(mix(a.color, b.color, t), mix(a.rough, b.rough, t), mix(a.metal, b.metal, t),
        mix(a.sss, b.sss, t), mix(a.emit, b.emit, t), mix(a.trans, b.trans, t), t < 0.5 ? a.part : b.part,
        mix(a.coat, b.coat, t), mix(a.coatRough, b.coatRough, t), mix(a.sheen, b.sheen, t), mix(a.aniso, b.aniso, t),
        mix(a.emitColor, b.emitColor, t));
}
// Presets. Change any field after the call: Material m = mSteel(); m.rough = 0.2;
Material mSteel()        { return mat(vec3(0.62, 0.63, 0.65), 0.35, 1.0); }
Material mSteelDark()    { return mat(vec3(0.20, 0.21, 0.23), 0.45, 1.0); }
Material mChrome()       { return mat(vec3(0.90, 0.91, 0.92), 0.06, 1.0); }
Material mIron()         { return mat(vec3(0.27, 0.26, 0.25), 0.70, 1.0); }
Material mAluminium()    { return mat(vec3(0.82, 0.83, 0.84), 0.30, 1.0); }
Material mBrass()        { return mat(vec3(0.83, 0.65, 0.29), 0.28, 1.0); }
Material mBronze()       { return mat(vec3(0.62, 0.42, 0.22), 0.40, 1.0); }
Material mCopper()       { return mat(vec3(0.86, 0.48, 0.33), 0.25, 1.0); }
Material mGold()         { return mat(vec3(0.95, 0.74, 0.30), 0.18, 1.0); }
Material mPlastic(vec3 srgb) { return mat(srgb, 0.38, 0.0); }
Material mPlasticMatte(vec3 srgb) { return mat(srgb, 0.65, 0.0); }
Material mPaint(vec3 srgb)   { return mat(srgb, 0.30, 0.0); }
Material mEnamel(vec3 srgb)  { return withCoat(mat(srgb, 0.12, 0.0), 0.8, 0.05); }
Material mRubber()       { return mat(vec3(0.045, 0.045, 0.05), 0.85, 0.0); }
Material mWood(vec3 srgb){ return mat(srgb, 0.55, 0.0); }
Material mLeather(vec3 srgb) { return mat(srgb, 0.60, 0.0); }
Material mFabric(vec3 srgb)  { return withSheen(mat(srgb, 0.90, 0.0), 0.55); }
Material mCeramic(vec3 srgb) { return withCoat(mat(srgb, 0.10, 0.0), 0.8, 0.05); }
Material mBone()         { Material m = mat(vec3(0.89, 0.85, 0.74), 0.50, 0.0); m.sss = 0.3; return m; }
Material mSkin(vec3 srgb){ Material m = mat(srgb, 0.55, 0.0); m.sss = 0.4; return m; }
Material mGlass(vec3 srgb)   { Material m = mat(srgb, 0.02, 0.0); m.trans = 1.0; return m; }
Material mGlow(vec3 srgb, float strength) { vec3 lin = linearRGB(srgb); Material m = mat(srgb, 0.45, 0.0); m.color = lin * 0.04; m.emitColor = lin; m.emit = strength; return m; }
// Weathered stone, matte.
Material mStone(vec3 srgb)   { return mat(srgb, 0.86, 0.0); }
// Velvety moss as a solid material. For moss that grows on another surface, use moss() in finish().
Material mMoss()         { Material m = mat(vec3(0.27, 0.40, 0.11), 0.96, 0.0); m.sss = 0.2; return withSheen(m, 0.55); }
Material mBark(vec3 srgb)    { return mat(srgb, 0.90, 0.0); }
// Fur seen as a surface: matte with a little light bleed. Add bumpFur and furTint for strands.
Material mFur(vec3 srgb)     { Material m = mat(srgb, 0.82, 0.0); m.sss = 0.15; return withSheen(m, 0.55); }
// Glossy wet eye. Model the pupil and iris as painted regions (fPaint) on top of it.
Material mEye(vec3 irisSrgb) { return withCoat(mat(irisSrgb, 0.03, 0.0), 1.0, 0.03); }
// Glossy dark nose leather.
Material mWetNose()      { Material m = mat(vec3(0.05, 0.04, 0.04), 0.20, 0.0); m.sss = 0.1; return withCoat(m, 1.0, 0.03); }
Material mIvory()        { Material m = mat(vec3(0.93, 0.89, 0.80), 0.32, 0.0); m.sss = 0.25; return m; }
Material mPorcelain(vec3 srgb) { Material m = mat(srgb, 0.06, 0.0); m.sss = 0.15; return withCoat(m, 0.8, 0.05); }

// ---------------------------------------------------------------- fields (distance + material)
Field F(float d, Material m) { return Field(d, m); }
Field fUnion(Field a, Field b) { return a.d < b.d ? a : b; }
// Smooth join. Geometry and material blend over width k.
Field fBlend(Field a, Field b, float k) {
    float h = saturate(0.5 + 0.5 * (b.d - a.d) / k);
    return Field(mix(b.d, a.d, h) - k * h * (1.0 - h), mixMat(b.m, a.m, h));
}
// Smooth join of the geometry, hard boundary between the two materials (a weld, a fitted part).
Field fBlendHard(Field a, Field b, float k) {
    float h = saturate(0.5 + 0.5 * (b.d - a.d) / k);
    return Field(mix(b.d, a.d, h) - k * h * (1.0 - h), a.d < b.d ? a.m : b.m);
}
// Organic smooth join (C2: no visible crease line in reflections). k is the full blend width.
// Geometry and material blend together. Use it for muscles, limbs, heads and necks.
Field fBlendC2(Field a, Field b, float k) {
    return Field(opSmoothUnionC2(a.d, b.d, k), mixMat(b.m, a.m, opSmoothUnionWeightC2(a.d, b.d, k)));
}
// C2 smooth join of the geometry, hard boundary between the two materials (an eye in its socket, a claw in a toe).
Field fBlendHardC2(Field a, Field b, float k) { return Field(opSmoothUnionC2(a.d, b.d, k), a.d < b.d ? a.m : b.m); }
// Soft cut with a smooth rim of width k (an ear hollow, a nostril, an eye socket). The cut keeps a's material.
Field fCutSmooth(Field a, float cutter, float k) { return Field(opSmoothSubtractC2(a.d, cutter, k), a.m); }
// Round fillet of radius r between two parts, hard material boundary.
Field fFillet(Field a, Field b, float r) {
    vec2 u = max(vec2(r - a.d, r - b.d), vec2(0));
    return Field(max(r, min(a.d, b.d)) - length(u), a.d < b.d ? a.m : b.m);
}
// Cut `cutter` out of a. The cut surface keeps a's material.
Field fCut(Field a, float cutter) { return Field(max(a.d, -cutter), a.m); }
// Cut with a rounded rim of radius r.
Field fCutRound(Field a, float cutter, float r) {
    vec2 u = max(vec2(r + a.d, r - cutter), vec2(0));
    return Field(min(-r, max(a.d, -cutter)) + length(u), a.m);
}
// Cut, and give the cut surface its own material (a painted recess, a bored hole in bare metal).
Field fCutMat(Field a, float cutter, Material inner) {
    return Field(max(a.d, -cutter), -cutter > a.d ? inner : a.m);
}
Field fIntersect(Field a, float keep) { return Field(max(a.d, keep), a.m); }
// Repaint the surface of a where region < 0. w is the softness of the paint edge (0 = hard).
Field fPaint(Field a, float region, Material m, float w) {
    a.m = mixMat(a.m, m, 1.0 - smoothstep(-w, w, region)); return a;
}

// ---------------------------------------------------------------- distance operators
// Round fillet (true circular arc of radius r), chamfer (45 degree flat of size r).
float opUnionRound(float a, float b, float r) { vec2 u = max(vec2(r - a, r - b), vec2(0)); return max(r, min(a, b)) - length(u); }
float opIntRound(float a, float b, float r)   { vec2 u = max(vec2(r + a, r + b), vec2(0)); return min(-r, max(a, b)) + length(u); }
float opSubRound(float a, float b, float r)   { return opIntRound(a, -b, r); }
float opUnionChamfer(float a, float b, float r) { return min(min(a, b), (a - r + b) * 0.70710678); }
float opIntChamfer(float a, float b, float r)   { return max(max(a, b), (a + r + b) * 0.70710678); }
float opSubChamfer(float a, float b, float r)   { return opIntChamfer(a, -b, r); }
// A tube of radius r along the line where two surfaces meet (a weld bead, a gasket, piping).
float opPipe(float a, float b, float r) { return length(vec2(a, b)) - r; }
// V groove of depth r cut into a along the surface b = 0 (a panel line, a seam).
float opEngrave(float a, float b, float r) { return max(a, (a + r - abs(b)) * 0.70710678); }
// Square groove (depth ra, half width rb) cut into a along b = 0; opTongue raises a ridge.
float opGroove(float a, float b, float ra, float rb) { return max(a, min(a + ra, rb - abs(b))); }
float opTongue(float a, float b, float ra, float rb) { return min(a, max(a - ra, abs(b) - rb)); }
// Hollow shell with wall thickness t, centred on the old surface.
float opOnion(float d, float t) { return abs(d) - 0.5 * t; }

// ---------------------------------------------------------------- transforms (apply to the point)
vec3 rotX(vec3 p, float a) { float s = sin(a), c = cos(a); return vec3(p.x, c * p.y + s * p.z, -s * p.y + c * p.z); }
vec3 rotY(vec3 p, float a) { float s = sin(a), c = cos(a); return vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z); }
vec3 rotZ(vec3 p, float a) { float s = sin(a), c = cos(a); return vec3(c * p.x + s * p.y, -s * p.x + c * p.y, p.z); }
// Rotate p into a frame whose +Y axis is `dir` and whose origin is `at`. Use it to aim any +Y part.
vec3 aimY(vec3 p, vec3 at, vec3 dir) {
    vec3 y = normalize(dir), x = safeNormalize(cross(abs(y.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), y)), z = cross(x, y);
    p -= at; return vec3(dot(p, x), dot(p, y), dot(p, z));
}
// Repeat along one axis. Returns the cell index. Limited form keeps cells lo..hi only.
float pMod1(inout float p, float size) { float c = floor((p + 0.5 * size) / size); p = mod(p + 0.5 * size, size) - 0.5 * size; return c; }
float pModLimited1(inout float p, float size, float lo, float hi) { float c = clamp(round(p / size), lo, hi); p -= size * c; return c; }
// Repeat n times around the Y axis. Pass p.xz. The first copy sits on +X. Returns the copy index.
float pModPolar(inout vec2 p, float n) {
    float an = TAU / n, a = atan(p.y, p.x) + 0.5 * an, c = floor(a / an);
    a = mod(a, an) - 0.5 * an; p = vec2(cos(a), sin(a)) * length(p); return mod(c, n);
}
// Mirror across a plane through the origin with unit normal n.
vec3 pReflect(vec3 p, vec3 n) { return p - 2.0 * min(dot(p, n), 0.0) * n; }
// Twist around Y (radians per metre) and bend in the XY plane. Both stretch space:
// multiply the distance of the warped part by about 0.6 to 0.8.
vec3 pTwistY(vec3 p, float k) { float a = k * p.y; return rotY(p, a); }
vec3 pBendXY(vec3 p, float k) { float a = k * p.x; float s = sin(a), c = cos(a); return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z); }
// Taper: the part gets narrower as y rises when k > 0 (k = 2 halves the width at y = 0.5 m). Scale the distance by about 0.7.
vec3 pTaperY(vec3 p, float k) { return vec3(p.xz / max(1.0 - k * p.y, 0.05), p.y).xzy; }
// Shear: the part leans toward +X as y rises (k = dx/dy). Scale the distance by about 1 / sqrt(1 + k * k).
vec3 pShearXY(vec3 p, float k) { return vec3(p.x - k * p.y, p.y, p.z); }

// ---------------------------------------------------------------- more primitives
float sdCapsuleY(vec3 p, float halfH, float r) { p.y -= clamp(p.y, -halfH, halfH); return length(p) - r; }
float sdRoundCylinder(vec3 p, float radius, float halfH, float rounding) {
    vec2 d = vec2(length(p.xz) - radius + rounding, abs(p.y) - halfH + rounding);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0))) - rounding;
}
// Cone frustum on Y: radius r0 at y = -halfH, r1 at y = +halfH. Exact.
float sdCappedCone(vec3 p, float halfH, float r0, float r1) {
    vec2 q = vec2(length(p.xz), p.y), k1 = vec2(r1, halfH), k2 = vec2(r1 - r0, 2.0 * halfH);
    vec2 ca = vec2(q.x - min(q.x, q.y < 0.0 ? r0 : r1), abs(q.y) - halfH);
    vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}
// Tube (hollow cylinder) on Y.
float sdTube(vec3 p, float rOuter, float rInner, float halfH) {
    vec2 d = vec2(abs(length(p.xz) - 0.5 * (rOuter + rInner)) - 0.5 * (rOuter - rInner), abs(p.y) - halfH);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0)));
}
float sdHexPrism(vec3 p, float apothem, float halfH) {
    vec2 w = vec2(sdHexagon2(p.xz, apothem), abs(p.y) - halfH);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0)));
}
// Wire frame of a box: e is the bar half thickness.
float sdBoxFrame(vec3 p, vec3 b, float e) {
    p = abs(p) - b; vec3 q = abs(p + e) - e;
    return min(min(length(max(vec3(p.x, q.y, q.z), 0.0)) + min(max(p.x, max(q.y, q.z)), 0.0),
        length(max(vec3(q.x, p.y, q.z), 0.0)) + min(max(q.x, max(p.y, q.z)), 0.0)),
        length(max(vec3(q.x, q.y, p.z), 0.0)) + min(max(q.x, max(q.y, p.z)), 0.0));
}
// Chain link in the XY plane: straight half length le, bend radius r1, wire radius r2.
float sdLink(vec3 p, float le, float r1, float r2) {
    vec3 q = vec3(p.x, max(abs(p.y) - le, 0.0), p.z);
    return length(vec2(length(q.xy) - r1, q.z)) - r2;
}
// Part of a torus around Y: sc = (sin, cos) of the half opening angle, centred on +Z.
float sdTorusArc(vec3 p, vec2 sc, float ra, float rb) {
    p.x = abs(p.x); float k = (sc.y * p.x > sc.x * p.z) ? dot(p.xz, sc) : length(p.xz);
    return sqrt(dot(p, p) + ra * ra - 2.0 * ra * k) - rb;
}
float sdOctahedron(vec3 p, float s) { p = abs(p); return (p.x + p.y + p.z - s) * 0.57735027; }
// Square pyramid: base half width b at y = 0, apex at y = h. Bound, not exact.
float sdPyramid(vec3 p, float b, float h) {
    vec2 n = normalize(vec2(h, b)); p.xz = abs(p.xz);
    return max(max(dot(vec2(p.x, p.y), n), dot(vec2(p.z, p.y), n)) - b * n.x, -p.y);
}

// ---------------------------------------------------------------- 2D shapes -> extrude or revolve
float sdCircle2(vec2 p, float r) { return length(p) - r; }
float sdNgon2(vec2 p, float apothem, float n) {
    float an = TAU / n, a = mod(atan(p.y, p.x) + 0.5 * an, an) - 0.5 * an; vec2 q = length(p) * vec2(cos(a), sin(a));
    float half_side = apothem * tan(0.5 * an);
    return length(vec2(q.x - apothem, q.y - clamp(q.y, -half_side, half_side))) * sign(q.x - apothem);
}
float sdTrapezoid2(vec2 p, float r1, float r2, float he) {
    vec2 k1 = vec2(r2, he), k2 = vec2(r2 - r1, 2.0 * he); p.x = abs(p.x);
    vec2 ca = vec2(p.x - min(p.x, (p.y < 0.0) ? r1 : r2), abs(p.y) - he);
    vec2 cb = p - k1 + k2 * clamp(dot(k1 - p, k2) / dot(k2, k2), 0.0, 1.0);
    float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}
// Ring segment: sc = (sin, cos) of the half angle, centred on +Y; ra = radius, rb = half width.
float sdArc2(vec2 p, vec2 sc, float ra, float rb) {
    p.x = abs(p.x);
    return ((sc.y * p.x > sc.x * p.y) ? length(p - sc * ra) : abs(length(p) - ra)) - rb;
}
// Five-point star style shape: n points, outer radius r, inner ratio m in (2, n).
float sdStar2(vec2 p, float r, float n, float m) {
    float an = PI / n, en = PI / m; vec2 acs = vec2(cos(an), sin(an)), ecs = vec2(cos(en), sin(en));
    float bn = mod(atan(p.x, p.y), 2.0 * an) - an; p = length(p) * vec2(cos(bn), abs(sin(bn)));
    p -= r * acs; p += ecs * clamp(-dot(p, ecs), 0.0, r * acs.y / ecs.y);
    return length(p) * sign(p.x);
}
// Involute-like gear outline: pitch radius r, n teeth, tooth depth (root to tip).
float sdGear2(vec2 p, float r, float n, float depth) {
    float a = atan(p.y, p.x), l = length(p), s = TAU / n;
    float t = abs(mod(a + 0.5 * s, s) - 0.5 * s) / (0.5 * s);          // 0 at tooth centre, 1 between teeth
    float tooth = smoothstep(0.62, 0.38, t);                           // flank
    float rr = r - 0.5 * depth + depth * tooth;
    return (l - rr) * 0.55;
}
// Pointed (equilateral Gothic) arch in 2D: half width halfW, bottom yBot, springing ySpring.
float sdPointedArch2(vec2 uv, float halfW, float yBot, float ySpring) {
    float box = sdBox2(uv - vec2(0.0, 0.5 * (yBot + ySpring)), vec2(halfW, 0.5 * (ySpring - yBot)));
    float c = max(length(uv - vec2(-halfW, ySpring)) - 2.0 * halfW, length(uv - vec2(halfW, ySpring)) - 2.0 * halfW);
    return min(box, max(c, ySpring - uv.y));
}
// 2D Voronoi cellular pattern: returns (distance to nearest cell edge, cell hash 0..1, distance to cell center).
vec3 voronoi2(vec2 x) {
    vec2 n = floor(x), f = fract(x), mg = vec2(0.0), mr = vec2(0.0);
    float md = 8.0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 g = vec2(float(i), float(j));
        vec2 h = fract(sin(vec2(dot(n + g, vec2(127.1, 311.7)), dot(n + g, vec2(269.5, 183.3)))) * 43758.5453);
        vec2 r = g + 0.15 + 0.7 * h - f;
        float d = dot(r, r);
        if (d < md) { md = d; mr = r; mg = g; }
    }
    float ed = 8.0;
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
        vec2 g = mg + vec2(float(i), float(j));
        vec2 h = fract(sin(vec2(dot(n + g, vec2(127.1, 311.7)), dot(n + g, vec2(269.5, 183.3)))) * 43758.5453);
        vec2 r = g + 0.15 + 0.7 * h - f;
        if (dot(mr - r, mr - r) > 1e-5) ed = min(ed, dot(0.5 * (mr + r), normalize(r - mr)));
    }
    vec2 ch = fract(sin(vec2(dot(n + mg, vec2(127.1, 311.7)), dot(n + mg, vec2(269.5, 183.3)))) * 43758.5453);
    return vec3(ed, ch.x, sqrt(md));
}
// Pitched gable roof slab along Z: half width halfW (X), half length halfL (Z), peak height above y=0, slab thickness thick.
float sdGableRoof(vec3 p, float halfW, float halfL, float height, float thick) {
    vec2 n = normalize(vec2(height, halfW));
    float dTop = dot(vec2(abs(p.x), p.y) - vec2(0.0, height), n);
    float slab = max(dTop, -(dTop + thick));
    return max(slab, max(abs(p.x) - halfW, abs(p.z) - halfL));
}
// Polygonal spire with optional concave bell-cast flare (flare = 0..0.35). Base at y = 0, apex at y = height.
float sdSpire(vec3 p, float baseApothem, float height, float sides, float flare) {
    float t = clamp(p.y / max(height, 1e-4), 0.0, 1.0);
    float a = baseApothem * (1.0 - t) * (1.0 + flare * (1.0 - t) * (1.0 - t));
    float d2 = sdNgon2(p.xz, max(a, 1e-4), sides);
    float slope = height / sqrt(height * height + baseApothem * baseApothem * (1.0 + flare) * (1.0 + flare));
    return max(d2 * slope, max(-p.y, p.y - height));
}
// Stylized ashlar stone masonry pattern in 2D (metres). Returns (distToMortar, blockHash 0..1, localV 0..1, localU 0..1).
vec4 ashlarPattern(vec2 uv, float courseH, float blockL) {
    float row = floor(uv.y / courseH);
    float hr = fract(sin(row * 17.31 + 1.7) * 43758.5453);
    float uu = uv.x / blockL + 0.5 * mod(row, 2.0) + 0.35 * hr;
    float cell = floor(uu), fu = fract(uu), fv = fract(uv.y / courseH);
    bool mergeL = fract(sin((cell - 1.0) * 5.31 + row * 13.1) * 43758.5453) > 0.72;
    bool mergeR = fract(sin(cell * 5.31 + row * 13.1) * 43758.5453) > 0.72;
    float dl = mergeL ? (fu + 1.0) * blockL : fu * blockL;
    float dr = mergeR ? (2.0 - fu) * blockL : (1.0 - fu) * blockL;
    float id = mergeL ? cell - 1.0 : cell;
    float dj = min(min(dl, dr), min(fv, 1.0 - fv) * courseH);
    float h = fract(sin(id * 7.13 + row * 31.7) * 43758.5453);
    return vec4(dj, h, fv, fu);
}
// Overlapping roof shingle pattern in 2D (metres). scalloped in 0..1 rounds the bottom edge (fish-scale).
// Returns (distToEdge, tileHash 0..1, rowFrac 0..1 where 0 = bottom lip).
vec3 shinglePattern(vec2 uv, float rowH, float tileW, float scalloped) {
    float row = floor(uv.y / rowH);
    float fv = fract(uv.y / rowH);
    float uu = uv.x / tileW + 0.5 * mod(row, 2.0);
    float cell = floor(uu), fu = fract(uu);
    float curve = scalloped * 0.25 * (1.0 - 4.0 * (fu - 0.5) * (fu - 0.5));
    float dBot = (fv - curve) * rowH;
    float dSide = min(fu, 1.0 - fu) * tileW;
    float h = fract(sin(cell * 11.7 + row * 29.3) * 43758.5453);
    return vec3(min(dBot, dSide), h, fv);
}
// Revolve a 2D shape around Y: evaluate the 2D shape at lathe(p). x = radius, y = height.
vec2 lathe(vec3 p) { return vec2(length(p.xz), p.y); }
// Lathe a profile. prof[i] = (radius, height) from the bottom to the top, up to 16 points.
// The outline closes on the axis. Subtract a small value from the result to round all corners.
float sdLathe(vec3 p, vec2 prof[16], int n) {
    vec2 v[32]; int c = 0;
    v[c++] = vec2(0.0, prof[0].y);
    for (int i = SDF_LOOP_START; i < 16; i++) { if (i >= n) break; v[c++] = prof[i]; }
    v[c++] = vec2(0.0, prof[n - 1].y);
    // Like sdPolygon2, but edges on the axis are not surface: they are inside the solid.
    vec2 q = lathe(p); float d2 = 1e10; bool inside = false; int j = c - 1;
    for (int i = SDF_LOOP_START; i < 32; i++) {
        if (i >= c) break;
        vec2 a = v[i], b = v[j], e = b - a, w = q - a;
        if (a.x > 1e-6 || b.x > 1e-6) {
            vec2 r = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
            d2 = min(d2, dot(r, r));
        }
        if ((a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) * e.x / e.y) inside = !inside;
        j = i;
    }
    return (inside ? -1.0 : 1.0) * sqrt(d2);
}
// ---- smooth curves (quadratic B-splines; exact distance, after Inigo Quilez's sdBezier) ----
float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }
// Returns (distance, side). side > 0 on the right of the direction of travel.
vec2 sdBezierSide2(vec2 pos, vec2 A, vec2 B, vec2 C) {
    vec2 a = B - A, b = A - 2.0 * B + C, c = a * 2.0, d = A - pos;
    if (dot(b, b) < 1e-9 * dot(a, a)) {
        vec2 v = C - A; float t = clamp(dot(pos - A, v) / max(dot(v, v), 1e-12), 0.0, 1.0); vec2 q = A + t * v - pos;
        return vec2(length(q), cross2(v, q));
    }
    float kk = 1.0 / dot(b, b), kx = kk * dot(a, b), ky = kk * (2.0 * dot(a, a) + dot(d, b)) / 3.0, kz = kk * dot(d, a);
    float p = ky - kx * kx, p3 = p * p * p, q = kx * (2.0 * kx * kx - 3.0 * ky) + kz, h = q * q + 4.0 * p3;
    if (h >= 0.0) {
        h = sqrt(h); vec2 x = (vec2(h, -h) - q) / 2.0, uv = sign(x) * pow(abs(x), vec2(1.0 / 3.0));
        float t = clamp(uv.x + uv.y - kx, 0.0, 1.0); vec2 qq = d + (c + b * t) * t;
        return vec2(length(qq), cross2(c + 2.0 * b * t, qq));
    }
    float z = sqrt(-p), v = acos(clamp(q / (p * z * 2.0), -1.0, 1.0)) / 3.0, m = cos(v), n = sin(v) * 1.732050808;
    vec2 t = clamp(vec2(m + m, -n - m) * z - kx, 0.0, 1.0);
    vec2 qx = d + (c + b * t.x) * t.x, qy = d + (c + b * t.y) * t.y;
    return dot(qx, qx) < dot(qy, qy) ? vec2(length(qx), cross2(c + 2.0 * b * t.x, qx)) : vec2(length(qy), cross2(c + 2.0 * b * t.y, qy));
}
// Smooth lathe. prof[i] = (radius, height) control points from the bottom to the top, 3 to 16 points.
// The curve starts at the first point, ends at the last, and is pulled toward the points between them
// (corners become round). Repeat a point twice for a sharp corner. Ends that are off the axis get flat caps.
float sdLatheSmooth(vec3 p, vec2 prof[16], int n) {
    vec2 q = lathe(p), best = vec2(1e9, 1.0);
    for (int i = 1 + SDF_LOOP_START; i < 15; i++) {
        if (i >= n - 1) break;
        vec2 A = i == 1 ? prof[0] : 0.5 * (prof[i - 1] + prof[i]), C = i == n - 2 ? prof[n - 1] : 0.5 * (prof[i] + prof[i + 1]);
        vec2 r = sdBezierSide2(q, A, prof[i], C);
        if (r.x < best.x) best = r;
    }
    float d = best.x * (best.y > 0.0 ? 1.0 : -1.0);
    return max(d, max(prof[0].y - p.y, p.y - prof[n - 1].y));
}
// Smooth closed outline in 2D through up to 16 control points (either winding). Extrude it with sdExtrusion.
float sdSpline2(vec2 p, vec2 pts[16], int n) {
    vec2 best = vec2(1e9, 1.0); float area = 0.0;
    for (int i = SDF_LOOP_START; i < 16; i++) {
        if (i >= n) break;
        vec2 P0 = pts[(i + n - 1) % n], P1 = pts[i], P2 = pts[(i + 1) % n];
        area += cross2(P1, P2);
        vec2 r = sdBezierSide2(p, 0.5 * (P0 + P1), P1, 0.5 * (P1 + P2));
        if (r.x < best.x) best = r;
    }
    return best.x * (best.y * area > 0.0 ? -1.0 : 1.0) * -1.0;
}
// Extrude a profile outline along Z. pts = up to 16 points, counter-clockwise or clockwise.
float sdExtrudePoly(vec3 p, vec2 pts[16], int n, float halfThickness) {
    vec2 v[32]; for (int i = SDF_LOOP_START; i < 16; i++) { if (i >= n) break; v[i] = pts[i]; }
    return sdExtrusion(sdPolygon2(p.xy, v, n), p.z, halfThickness);
}

// ---------------------------------------------------------------- mechanical parts (axis +Y)
// External thread: major radius r, pitch, on -halfLen..halfLen. Use it in place of a plain cylinder.
float sdThread(vec3 p, float r, float pitch, float halfLen) {
    float a = atan(p.z, p.x), q = length(p.xz);
    float h = abs(mod(p.y - a / TAU * pitch + 0.5 * pitch, pitch) - 0.5 * pitch) / (0.5 * pitch);  // 0 crest .. 1 root
    float depth = 0.54 * pitch;
    return max((q - (r - depth * h)) * 0.6, abs(p.y) - halfLen);
}
// Diamond knurl on a cylinder of radius r: n diamonds around, relief depth. Returns the knurled cylinder.
float sdKnurl(vec3 p, float r, float halfLen, float n, float depth) {
    float a = atan(p.z, p.x) * n / TAU, y = p.y * n / (TAU * r);
    float u = abs(fract(a + y) - 0.5), v = abs(fract(a - y) - 0.5);
    float pyr = 1.0 - 2.0 * max(u, v);                                  // 1 at diamond tip, 0 in the grooves
    float d = length(p.xz) - (r - depth * (1.0 - pyr));
    return max(d * 0.6, abs(p.y) - halfLen);
}
// Straight grip ribs on a cylinder: n ribs, relief depth.
float sdRibbed(vec3 p, float r, float halfLen, float n, float depth) {
    float a = atan(p.z, p.x), rib = 0.5 + 0.5 * cos(a * n);
    return max((length(p.xz) - (r - depth * (1.0 - rib))) * 0.7, abs(p.y) - halfLen);
}
// Coil spring / helix: coil radius R, wire radius r, pitch, on -halfLen..halfLen.
float sdHelix(vec3 p, float R, float r, float pitch, float halfLen) {
    float a = atan(p.z, p.x);
    float y = mod(p.y - a / TAU * pitch + 0.5 * pitch, pitch) - 0.5 * pitch;
    float d = length(vec2(length(p.xz) - R, y)) - r;
    return max(d * 0.8, abs(p.y) - halfLen - r);
}
// Hex bolt: head sits on the plane y = 0 and rises to headH; shank goes down to -shankLen.
// af = distance across the flats. The head has a chamfered top.
float sdHexBolt(vec3 p, float af, float headH, float shankR, float shankLen) {
    vec3 q = p - vec3(0, 0.5 * headH, 0);
    float head = sdHexPrism(q, 0.5 * af, 0.5 * headH);
    head = max(head, (length(p.xz) + (p.y - headH)) * 0.70710678 - 0.5 * af * 0.82);   // top chamfer
    float shank = sdCylinder(p + vec3(0, 0.5 * shankLen, 0), shankR, 0.5 * shankLen);
    return min(head, shank);
}
// Hex nut on the plane y = 0, with a bore.
float sdHexNut(vec3 p, float af, float h, float bore) {
    float d = sdHexPrism(p - vec3(0, 0.5 * h, 0), 0.5 * af, 0.5 * h);
    d = max(d, (length(p.xz) + abs(p.y - 0.5 * h) - 0.5 * h) * 0.70710678 - 0.5 * af * 0.80);
    return max(d, -(length(p.xz) - bore));
}
// Screw heads on the plane y = 0. slot = 0 none, 1 slotted, 2 cross (Phillips), 3 hex socket.
float sdScrewHead(vec3 p, float r, float h, int slot) {
    float dome = max(length(p - vec3(0, h - 1.6 * r, 0)) - 1.6 * r, -p.y);
    float d = max(dome, length(p.xz) - r);
    float cut = 1e5; vec3 q = p - vec3(0, h, 0);
    if (slot == 1) cut = sdBox(q, vec3(1.2 * r, 0.45 * h, 0.14 * r));
    if (slot == 2) cut = min(sdBox(q, vec3(0.62 * r, 0.5 * h, 0.12 * r)), sdBox(q, vec3(0.12 * r, 0.5 * h, 0.62 * r)));
    if (slot == 3) cut = sdHexPrism(q, 0.45 * r, 0.6 * h);
    return max(d, -cut);
}
// Dome rivet on the plane y = 0.
float sdRivet(vec3 p, float r) { return max(length(p + vec3(0, 0.35 * r, 0)) - 1.06 * r, -p.y); }
// Washer or flange ring on the plane y = 0.
float sdWasher(vec3 p, float rOuter, float rInner, float h) { return sdTube(p - vec3(0, 0.5 * h, 0), rOuter, rInner, 0.5 * h); }
// Row of slots (vents): n slots spaced `pitch` along X, each halfSize, cut along Y. Returns the cutter.
float sdSlots(vec3 p, float n, float pitch, vec3 halfSize) {
    p.x -= pitch * clamp(round(p.x / pitch), -0.5 * (n - 1.0), 0.5 * (n - 1.0));
    return sdRoundBox(p, halfSize - min3(halfSize) * 0.9, min3(halfSize) * 0.9);
}
// Round tube along a cubic Bezier (pipe, hose, cable, handle, horn). Thin wrapper on Crane's sweep.
float sdPipe(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, float r) { return sdCubicTube(p, a, b, c, d, r, r).d; }
// Twisted rope or braided cable along Y: n strands.
float sdRope(vec3 p, float r, float n, float twist, float halfLen) {
    vec3 q = rotY(p, p.y * twist); vec2 s = q.xz; pModPolar(s, n);
    float d = length(s - vec2(0.55 * r, 0.0)) - 0.5 * r;
    return max(d * 0.7, abs(p.y) - halfLen);
}

// ---------------------------------------------------------------- organic shapes
// Capsule whose radius changes from ra at a to rb at b. Exact (a round cone).
float sdTaperedCapsule(vec3 p, vec3 a, vec3 b, float ra, float rb) {
    if (abs(ra - rb) >= length(b - a) - 1e-6) return min(length(p - a) - ra, length(p - b) - rb);
    return sdRoundCone(p, a, b, ra, rb);
}
// Bent organic limb, neck or tail: from a through the joint b to c, radius ra, rb, rc at those points.
// The joint is a soft C2 blend, so it reads as one smooth form with a slight bulge at b.
float sdLimb(vec3 p, vec3 a, vec3 b, vec3 c, float ra, float rb, float rc) {
    return opSmoothUnionC2(sdTaperedCapsule(p, a, b, ra, rb), sdTaperedCapsule(p, b, c, rb, rc), 0.7 * rb);
}
// Horn, claw, tusk or fang: base on the plane y = 0, grows along +Y for length len and curls toward +Z
// by `curve` radians in total (negative curls toward -Z). The radius goes from rBase to rTip.
float sdHorn(vec3 p, float len, float rBase, float rTip, float curve) {
    float d = 1e9; vec3 prev = vec3(0);
    for (int i = 1 + SDF_LOOP_START; i <= 10; i++) {
        float t = float(i) / 10.0, th = curve * t;
        vec3 cur = abs(curve) < 1e-4 ? vec3(0, len * t, 0) : (len / curve) * vec3(0, sin(th), 1.0 - cos(th));
        d = min(d, sdTaperedCapsule(p, prev, cur, mix(rBase, rTip, t - 0.1), mix(rBase, rTip, t)));
        prev = cur;
    }
    return d;
}
// Leaf or petal: stem end at the origin, tip at y = len, flat in the XY plane, slightly cupped toward +Z.
// width is the widest point; thickness is the blade thickness with a fully rounded edge.
float sdLeaf(vec3 p, float len, float width, float thickness) {
    float L = 0.5 * len, w = 0.5 * width, r = 0.5 * (L * L / w + w), dd = r - w, hT = 0.5 * thickness;
    vec2 q = abs(vec2(p.x, p.y - L));
    float d2 = ((q.y - L) * dd > q.x * L) ? length(q - vec2(0.0, L)) : length(q + vec2(dd, 0.0)) - r;  // pointed oval outline
    float z = p.z - 0.3 * p.x * p.x / max(w, 1e-4);
    vec2 u = vec2(d2 + hT, abs(z));
    return min(max(u.x, u.y), 0.0) + length(max(u, vec2(0))) - hT;
}
// Ridged fractal noise, 0..1, with sharp crests and soft valleys (rock strata, bark ridges, fur clumps).
float sdRidgeNoise(vec3 p, float freq) {
    float s = 0.0, a = 0.5, w = 0.0; vec3 q = p * freq;
    for (int i = SDF_LOOP_START; i < 4; i++) {
        float n = 1.0 - abs(2.0 * sdfNoise3(q) - 1.0);
        s += a * n * n; w += a; a *= 0.5; q = q * 2.07 + 1.7;
    }
    return s / w;
}

// ---------------------------------------------------------------- surface finish helpers (use inside finish())
float triplanarNoise(vec3 p, float freq) { return fbm3(p * freq); }
// Bare material shows through on worn convex edges.
void wearEdges(inout Material m, Surf s, vec3 p, Material bare, float amount) {
    float n = fbm3(p * 60.0) * 0.7 + fbm3(p * 240.0) * 0.3;
    float w = smoothstep(1.0 - amount, 1.0 - amount + 0.3, s.edge * (0.45 + 0.8 * n) + 0.25 * fbm3(p * 17.0));   // broken, not an outline
    m = mixMat(m, bare, w);
}
// Dark, rough grime collects in creases and occluded corners.
void grime(inout Material m, Surf s, vec3 p, vec3 srgb, float amount) {
    float n = fbm3(p * 35.0);
    float w = saturate(amount * (1.6 * s.crease + 1.2 * smoothstep(0.25, 0.9, s.occ)) * (0.55 + 0.9 * n));
    m.color = mix(m.color, linearRGB(srgb), w); m.rough = mix(m.rough, 0.9, w); m.metal *= 1.0 - 0.8 * w;
}
// Green-blue verdigris on copper, brass and bronze: gathers in creases and runs downward.
void patina(inout Material m, Surf s, vec3 p, float amount) {
    float n = fbm3(p * 22.0) * 0.6 + fbm3(p * vec3(70.0, 14.0, 70.0)) * 0.4;
    float w = smoothstep(1.0 - amount, 1.25 - amount, 0.55 * n + 0.6 * s.crease + 0.35 * s.occ - 0.35 * s.edge);
    vec3 green = linearRGB(mix(vec3(0.25, 0.55, 0.47), vec3(0.42, 0.68, 0.60), fbm3(p * 90.0)));
    m.color = mix(m.color, green, w); m.rough = mix(m.rough, 0.85, w); m.metal *= 1.0 - w;
}
// Orange-brown rust on iron and steel.
void rust(inout Material m, Surf s, vec3 p, float amount) {
    float n = fbm3(p * 28.0) * 0.65 + fbm3(p * 110.0) * 0.35;
    float w = smoothstep(1.0 - amount, 1.2 - amount, 0.6 * n + 0.5 * s.crease + 0.25 * s.edge);
    vec3 c = linearRGB(mix(vec3(0.35, 0.15, 0.07), vec3(0.62, 0.30, 0.12), fbm3(p * 160.0)));
    m.color = mix(m.color, c, w); m.rough = mix(m.rough, 0.92, w); m.metal *= 1.0 - w;
}
// Fine tonal variation so large surfaces are not one flat value. amount about 0.1 to 0.3.
void mottle(inout Material m, vec3 p, float freq, float amount) {
    float n = fbm3(p * freq) - 0.5;
    m.color *= 1.0 + amount * 1.6 * n; m.rough = saturate(m.rough + amount * 0.8 * (fbm3(p * freq * 3.1 + 7.0) - 0.5));
}
// Sparse fine scratches that change roughness (polished metal, painted panels).
void scratches(inout Material m, vec3 p, float density, float amount) {
    vec3 q = p * density; float s = 0.0;
    for (int i = SDF_LOOP_START; i < 3; i++) {
        q = rotY(rotX(q, 1.3), 2.1) * 1.7;
        float l = abs(fract(q.x + 0.35 * sdfNoise3(q * 0.15)) - 0.5);
        s = max(s, (1.0 - smoothstep(0.0, 0.012, l)) * step(0.72, sdfNoise3(floor(q.xxx) + q * 0.02)));
    }
    m.rough = saturate(m.rough + amount * s * 0.5); m.color *= 1.0 + 0.25 * amount * s;
}
// Wood: ring and streak colour from a point in the wood's own frame (grain runs along Y).
void woodGrain(inout Material m, vec3 p, float scale) {
    vec3 q = p * scale; q.xz += 0.35 * vec2(sdfNoise3(q * vec3(1, 0.15, 1)), sdfNoise3(q * vec3(1, 0.15, 1) + 9.0));
    float ring = 0.5 + 0.5 * sin(length(q.xz) * 26.0 + 2.5 * sdfNoise3(q * vec3(2, 0.3, 2)));
    float streak = sdfNoise3(q * vec3(40.0, 1.2, 40.0));
    m.color *= mix(0.62, 1.12, 0.65 * ring + 0.35 * streak); m.rough = saturate(m.rough + 0.15 * (ring - 0.5));
}

// Velvety green moss: gathers on upward-facing surfaces (s.n.y) and in creases, in soft clumps.
void moss(inout Material m, Surf s, vec3 p, float amount) {
    float n = fbm3(p * 30.0) * 0.6 + fbm3(p * 120.0) * 0.4;
    float w = smoothstep(1.0 - amount, 1.2 - amount, 0.55 * smoothstep(0.1, 0.85, s.n.y) + 0.45 * s.crease + 0.2 * s.occ + 0.45 * (n - 0.5));
    vec3 c = linearRGB(mix(vec3(0.20, 0.33, 0.08), vec3(0.42, 0.55, 0.16), fbm3(p * 75.0 + 4.0)));
    m.color = mix(m.color, c, w); m.rough = mix(m.rough, 0.96, w); m.metal *= 1.0 - w; m.sss = mix(m.sss, 0.2, w);
}
// Fur strand colour: darker toward rootSrgb in the gaps between clumps, lighter toward tipSrgb on the tips.
// It keeps the coat colour of each region. freq sets the strand clump size (about 150 to 400).
void furTint(inout Material m, vec3 p, vec3 tipSrgb, vec3 rootSrgb, float freq) {
    float t = 0.6 * fbm3(p * freq) + 0.4 * fbm3(p * freq * 2.7 + 9.1);
    t = smoothstep(0.25, 0.8, t);
    m.color = mix(mix(m.color, linearRGB(rootSrgb), 0.5 * (1.0 - t)), linearRGB(tipSrgb), 0.3 * t * t);
    m.rough = saturate(m.rough + 0.08 * (0.5 - t));
}
// ---------------------------------------------------------------- bump helpers (use inside bump(); return metres)
float bumpGrain(vec3 p, float freq, float h) { return h * (fbm3(p * freq) - 0.5); }
// Cast or forged metal: a soft, fine orange-peel surface with no cell edges.
float bumpCast(vec3 p, float h) { return h * (0.55 * fbm3(p * 420.0) + 0.30 * fbm3(p * 950.0 + 3.7) + 0.15 * sdfNoise3(p * 2100.0)); }
// Hammered sheet metal: overlapping round dimples about `cell` wide, with soft rounded ridges between them.
// Returns h on the flat surface and close to 0 at the bottom of the deepest dimples.
float bumpHammered(vec3 p, float cell, float h) {
    vec3 q = p / cell, id = floor(q), f = fract(q); float level = 1.0;
    for (int z = -1 + SDF_LOOP_START; z <= 1; z++) for (int y = -1 + SDF_LOOP_START; y <= 1; y++) for (int x = -1 + SDF_LOOP_START; x <= 1; x++) {
        vec3 o = vec3(x, y, z), k = id + o;
        vec3 c = o + 0.5 + 0.8 * (vec3(hash13(k), hash13(k + 17.1), hash13(k + 43.7)) - 0.5) - f;
        float R = 0.62 + 0.22 * hash13(k + 71.9), w = saturate(1.0 - dot(c, c) / (R * R));
        level *= 1.0 - w * w * (0.7 + 0.3 * hash13(k + 5.3));   // smooth spherical dent, zero slope at its rim; order-independent combine
    }
    return h * level;
}
// Leather: fine wrinkle cells.
float bumpLeather(vec3 p, float h) { vec3 c = roundedSolidCells(p * 420.0 + 0.4 * fbm3(p * 90.0)); return h * (c.x + 0.3 * fbm3(p * 1400.0)); }
// Brushed metal: fine lines along dir.
float bumpBrushed(vec3 p, vec3 dir, float h) { vec3 q = p - dir * dot(p, dir) * 0.985; return h * sdfNoise3(q * 2600.0); }
// Woven cloth.
float bumpWeave(vec3 p, float threads, float h) { vec3 q = p * threads; return h * (0.5 + 0.25 * (sin(q.x * TAU) * sin(q.y * TAU) + sin(q.y * TAU) * sin(q.z * TAU))); }
// Fur: fine strands that run along dir, grouped in soft clumps. freq about 300 to 900.
float bumpFur(vec3 p, vec3 dir, float freq, float h) {
    vec3 d = safeNormalize(dir), q = p - d * dot(p, d) * 0.92;              // stretch the noise along the strands
    return h * (0.6 * fbm3(q * freq) + 0.4 * sdRidgeNoise(q, 0.3 * freq));
}
// Bark: deep furrows and ridges that run along Y.
float bumpBark(vec3 p, float h) {
    float r = sdRidgeNoise(p * vec3(1.0, 0.12, 1.0), 55.0);
    return h * (0.75 * r + 0.25 * fbm3(p * 240.0));
}
// Stone: weathered facets and pits at two scales.
float bumpStone(vec3 p, float h) { return h * (0.55 * sdRidgeNoise(p, 14.0) + 0.3 * fbm3(p * 90.0) + 0.15 * fbm3(p * 420.0)); }

// ---------------------------------------------------------------- Blender-parity audit helpers (shrinkwrap, loft, bend, glyphs)
// Exact non-distorting stretch (Inigo Quilez opElongate): pass the returned point to any SDF.
vec3 opElongate(vec3 p, vec3 halfSpan) { return p - clamp(p, -halfSpan, halfSpan); }
// Bend along Y in the XY plane (spines, tails, handles, bows). Multiply warped distance by ~0.75.
vec3 pBendY(vec3 p, float k) { float a = k * p.y; float s = sin(a), c = cos(a); return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z); }
// Exact SDF Shrinkwrap: wraps a plate, strap, brail or patch of `thickness` sitting `offset` outside `baseD`,
// trimmed to `maskD < 0`. Replaces Blender's Shrinkwrap + Solidify in one exact operation.
float opSurfaceWrap(float baseD, float maskD, float thickness, float offset) {
    float shell = abs(baseD - (offset + 0.5 * thickness)) - 0.5 * thickness;
    return max(shell, maskD);
}
// Smooth 2D-to-2D loft along Y from -halfH (dBottom) to +halfH (dTop), e.g. square base to round neck.
float sdLoft(float dBottom, float dTop, float y, float halfH) {
    float t = saturate(0.5 + 0.5 * y / max(halfH, 1e-6));
    float d2 = mix(dBottom, dTop, t);
    vec2 w = vec2(d2, abs(y) - halfH);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0.0)));
}
// Open-top hollow box (crate, tray, frame housing) with wall thickness `wall`.
float sdHollowBox(vec3 p, vec3 halfSize, float wall) {
    float outer = sdBox(p, halfSize);
    float inner = sdBox(p - vec3(0.0, wall, 0.0), max(halfSize - vec3(wall, 0.0, wall), vec3(1e-4)));
    return max(outer, -inner);
}
// Flat strap / rectangular ribbon swept along a 3D cubic Bezier (a, b, c, d), half cross-section (w, h).
float sdSquarePipe(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, vec2 halfSection) {
    float best = 1e9;
    vec3 prev = a;
    for (int i = 1 + SDF_LOOP_START; i <= 12; i++) {
        float t = float(i) / 12.0, u = 1.0 - t;
        vec3 cur = u*u*u*a + 3.0*u*u*t*b + 3.0*u*t*t*c + t*t*t*d;
        vec3 seg = cur - prev;
        float sl = length(seg);
        if (sl > 1e-6) {
            vec3 y = seg / sl;
            vec3 x = safeNormalize(cross(abs(y.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), y));
            vec3 z = cross(x, y);
            vec3 q = p - 0.5 * (prev + cur);
            vec3 lp = vec3(dot(q, x), dot(q, y), dot(q, z));
            best = min(best, sdBox(lp, vec3(halfSection.x, 0.5 * sl + 0.5 * min(halfSection.x, halfSection.y), halfSection.y)));
        }
        prev = cur;
    }
    return best;
}
// 2D line segment distance (helper for engraved/embossed glyphs and panel markings).
float sdSeg2(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0));
}
// Crisp vector-stroke 2D glyph in unit cell [-0.5, 0.5] x [-0.5, 0.5] for maker's plates and dials.
// ch: ASCII code for 0-9 (48..57), A-Z (65..90), '-' (45), '.' (46), '/' (47). Returns signed distance.
float sdGlyph(vec2 p, int ch, float stroke) {
    // 7-segment / 14-segment compact stroke basis on [-0.32..0.32] x [-0.45..0.45]
    vec2 TL = vec2(-0.30,  0.44), TC = vec2(0.0,  0.44), TR = vec2(0.30,  0.44);
    vec2 ML = vec2(-0.30,  0.00), MC = vec2(0.0,  0.00), MR = vec2(0.30,  0.00);
    vec2 BL = vec2(-0.30, -0.44), BC = vec2(0.0, -0.44), BR = vec2(0.30, -0.44);
    // Bitmask over 14 segments:
    // 0:TL-TR 1:ML-MR 2:BL-BR 3:TL-ML 4:ML-BL 5:TR-MR 6:MR-BR
    // 7:TC-BC 8:TL-MC 9:TR-MC 10:BL-MC 11:BR-MC 12:TC-BL 13:TC-BR
    int m = 0;
    if (ch == 48) m = 0x007D; // 0
    else if (ch == 49) m = 0x0080; // 1
    else if (ch == 50) m = 0x0037; // 2
    else if (ch == 51) m = 0x0067; // 3
    else if (ch == 52) m = 0x006A; // 4
    else if (ch == 53) m = 0x004F; // 5
    else if (ch == 54) m = 0x005F; // 6
    else if (ch == 55) m = 0x0061; // 7
    else if (ch == 56) m = 0x007F; // 8
    else if (ch == 57) m = 0x006F; // 9
    else if (ch == 65) m = 0x007B; // A
    else if (ch == 66) m = 0x007F; // B
    else if (ch == 67) m = 0x001D; // C
    else if (ch == 68) m = 0x007D; // D
    else if (ch == 69) m = 0x001F; // E
    else if (ch == 70) m = 0x001B; // F
    else if (ch == 71) m = 0x005D; // G
    else if (ch == 72) m = 0x007A; // H
    else if (ch == 73) m = 0x0085; // I
    else if (ch == 74) m = 0x0074; // J
    else if (ch == 75) m = 0x0A18; // K
    else if (ch == 76) m = 0x001C; // L
    else if (ch == 77) m = 0x0378; // M
    else if (ch == 78) m = 0x0978; // N
    else if (ch == 79) m = 0x007D; // O
    else if (ch == 80) m = 0x003B; // P
    else if (ch == 81) m = 0x087D; // Q
    else if (ch == 82) m = 0x083B; // R
    else if (ch == 83) m = 0x004F; // S
    else if (ch == 84) m = 0x0081; // T
    else if (ch == 85) m = 0x007C; // U
    else if (ch == 86) m = 0x0618; // V
    else if (ch == 87) m = 0x0C78; // W
    else if (ch == 88) m = 0x0F00; // X
    else if (ch == 89) m = 0x0380; // Y
    else if (ch == 90) m = 0x0605; // Z
    else if (ch == 45) m = 0x0002; // -
    else if (ch == 47) m = 0x0600; // /
    else if (ch == 46) return length(p - vec2(0.0, -0.40)) - stroke;
    float d = 1e5;
    if ((m & 0x0001) != 0) d = min(d, sdSeg2(p, TL, TR));
    if ((m & 0x0002) != 0) d = min(d, sdSeg2(p, ML, MR));
    if ((m & 0x0004) != 0) d = min(d, sdSeg2(p, BL, BR));
    if ((m & 0x0008) != 0) d = min(d, sdSeg2(p, TL, ML));
    if ((m & 0x0010) != 0) d = min(d, sdSeg2(p, ML, BL));
    if ((m & 0x0020) != 0) d = min(d, sdSeg2(p, TR, MR));
    if ((m & 0x0040) != 0) d = min(d, sdSeg2(p, MR, BR));
    if ((m & 0x0080) != 0) d = min(d, sdSeg2(p, TC, BC));
    if ((m & 0x0100) != 0) d = min(d, sdSeg2(p, TL, MC));
    if ((m & 0x0200) != 0) d = min(d, sdSeg2(p, TR, MC));
    if ((m & 0x0400) != 0) d = min(d, sdSeg2(p, BL, MC));
    if ((m & 0x0800) != 0) d = min(d, sdSeg2(p, BR, MC));
    return d - stroke;
}

// ---------------------------------------------------------------- lattice and profile sweeps
// Free-form lattice (Blender Lattice modifier with 2x2x2 points). The cage is the box lo..hi. Each c is the OFFSET
// of one corner (c100 = corner at hi.x, lo.y, lo.z); all zero is no change. The shape moves with the offsets.
// Outside the cage the offset of the nearest cage point holds, so far distances stay sensible.
// Evaluate the SDF at the returned point and multiply its distance by about 0.7.
vec3 pLattice(vec3 p, vec3 lo, vec3 hi, vec3 c000, vec3 c100, vec3 c010, vec3 c110, vec3 c001, vec3 c101, vec3 c011, vec3 c111) {
    vec3 u = clamp((p - lo) / max(hi - lo, vec3(1e-5)), 0.0, 1.0);
    vec3 x00 = mix(c000, c100, u.x), x10 = mix(c010, c110, u.x), x01 = mix(c001, c101, u.x), x11 = mix(c011, c111, u.x);
    return p - mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}
// Local frame of a sweep. uv = point in the cross-section plane; t = 0..1 along the curve;
// scale = distance correction for twist (sdSweepCap applies it); dBound < 0 between the two ends of the curve.
struct SweepFrame { vec2 uv; float t; float scale; float dBound; };
// Closest point on the cubic Bezier (a, b, c, d), with a cross-section frame carried smoothly along the curve
// (no flips, no jumps at segment joins) and turned by twistRad * t. At t = 0, uv.y points toward world +Y
// (toward +X if the curve starts vertical). Pass sf.uv to any 2D shape, then close it with sdSweepCap.
SweepFrame evalCubicFrame(vec3 p, vec3 a, vec3 b, vec3 c, vec3 d, float twistRad) {
    vec3 T0 = safeNormalize(3.0 * (b - a));
    if (dot(T0, T0) < 0.5) T0 = safeNormalize(d - a);
    vec3 prevP = a, prevT = T0, prevN = safeNormalize(cross(abs(T0.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0), T0));
    float bestD = 1e9, bestT = 0.0, bestS = 0.0, arc = 0.0;
    vec3 bestC = a, bestTan = T0, bestN = prevN;
    for (int i = 1 + SDF_LOOP_START; i <= 16; i++) {
        float t = float(i) / 16.0, u = 1.0 - t;
        vec3 cur = u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d;
        vec3 tg = safeNormalize(3.0 * u * u * (b - a) + 6.0 * u * t * (c - b) + 3.0 * t * t * (d - c));
        if (dot(tg, tg) < 0.5) tg = prevT;
        vec3 N = safeNormalize(prevN - dot(prevN, tg) * tg);      // parallel transport
        vec3 seg = cur - prevP; float sl2 = max(dot(seg, seg), 1e-12), sl = sqrt(sl2);
        float hu = dot(p - prevP, seg) / sl2, h = clamp(hu, 0.0, 1.0);
        float dist = length(p - prevP - seg * h);
        if (dist < bestD) {
            bestD = dist; bestT = (float(i) - 1.0 + h) / 16.0; bestS = arc + hu * sl;
            bestC = prevP + seg * h; bestTan = safeNormalize(mix(prevT, tg, h)); bestN = mix(prevN, N, h);
        }
        arc += sl; prevP = cur; prevT = tg; prevN = N;
    }
    vec3 X = safeNormalize(bestN - dot(bestN, bestTan) * bestTan), Y = cross(bestTan, X);
    float tw = twistRad * bestT, cs = cos(tw), sn = sin(tw);
    vec3 X2 = cs * X + sn * Y, Y2 = -sn * X + cs * Y, q = p - bestC;
    SweepFrame sf;
    sf.uv = vec2(dot(q, X2), dot(q, Y2));
    sf.t = bestT;
    float k = twistRad * length(sf.uv) / max(arc, 1e-6);
    sf.scale = inversesqrt(1.0 + k * k);
    sf.dBound = max(-bestS, bestS - arc);
    return sf;
}
// Close a sweep: profile2d is any 2D distance at sf.uv (sdBox2, sdStar2, sdGear2, sdSpline2, a blade outline).
// halfCap extends the solid past each end of the curve (0 = flat cut exactly at the end points).
float sdSweepCap(float profile2d, SweepFrame sf, float halfCap) {
    vec2 w = vec2(profile2d * sf.scale, sf.dBound - halfCap);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0)));
}

// ---------------------------------------------------------------- image textures, decals and heightmaps (GPU)
// Twelve image slots (0..11), filled from // @tex (seamless repeating), // @decal (clamped sticker), or --decal.
#ifdef FORGE_V2_GPU
layout(binding = 2)  uniform sampler2D uDecalTex0;
layout(binding = 3)  uniform sampler2D uDecalTex1;
layout(binding = 4)  uniform sampler2D uDecalTex2;
layout(binding = 5)  uniform sampler2D uDecalTex3;
layout(binding = 8)  uniform sampler2D uDecalTex4;
layout(binding = 9)  uniform sampler2D uDecalTex5;
layout(binding = 10) uniform sampler2D uDecalTex6;
layout(binding = 11) uniform sampler2D uDecalTex7;
layout(binding = 12) uniform sampler2D uDecalTex8;
layout(binding = 13) uniform sampler2D uDecalTex9;
layout(binding = 14) uniform sampler2D uDecalTex10;
layout(binding = 15) uniform sampler2D uDecalTex11;
#endif
// Sample image slot 0..11 directly (wraps seamlessly when loaded with // @tex).
vec4 sampleTex(int slot, vec2 uv) {
#ifdef FORGE_V2_GPU
    if (slot == 0)  return textureLod(uDecalTex0,  uv, 0.0);
    if (slot == 1)  return textureLod(uDecalTex1,  uv, 0.0);
    if (slot == 2)  return textureLod(uDecalTex2,  uv, 0.0);
    if (slot == 3)  return textureLod(uDecalTex3,  uv, 0.0);
    if (slot == 4)  return textureLod(uDecalTex4,  uv, 0.0);
    if (slot == 5)  return textureLod(uDecalTex5,  uv, 0.0);
    if (slot == 6)  return textureLod(uDecalTex6,  uv, 0.0);
    if (slot == 7)  return textureLod(uDecalTex7,  uv, 0.0);
    if (slot == 8)  return textureLod(uDecalTex8,  uv, 0.0);
    if (slot == 9)  return textureLod(uDecalTex9,  uv, 0.0);
    if (slot == 10) return textureLod(uDecalTex10, uv, 0.0);
    if (slot == 11) return textureLod(uDecalTex11, uv, 0.0);
#endif
    return vec4(0.0);
}
// RGBA of image slot 0..11 at uv (0..1). Returns vec4(0) outside the image (for planar stickers).
vec4 sampleDecal(int slot, vec2 uv) {
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec4(0.0);
    return sampleTex(slot, uv);
}
// Project an image straight onto the model, like a sticker seen from the front. origin is the image centre;
// right and up are its directions; size is its width and height in metres. It goes through the model, so mask it by part.
vec4 sampleDecalPlanar(int slot, vec3 p, vec3 origin, vec3 right, vec3 up, vec2 size) {
    vec3 q = p - origin;
    return sampleDecal(slot, vec2(dot(q, safeNormalize(right)), dot(q, safeNormalize(up))) / size + 0.5);
}
// Seamless triplanar projection for a repeating texture (// @tex N path). scale = repeats per metre.
// Keeps PNG top oriented toward +Y on vertical walls.
vec4 sampleTexTriplanar(int slot, vec3 p, vec3 n, float scale) {
    vec3 w = pow(abs(n), vec3(4.0)); w /= max(w.x + w.y + w.z, 1e-6);
    return w.x * sampleTex(slot, vec2(p.z, -p.y) * scale)
         + w.y * sampleTex(slot, vec2(p.x,  p.z) * scale)
         + w.z * sampleTex(slot, vec2(p.x, -p.y) * scale);
}
// Sharp box-projected repeating texture (no blurry triplanar blend on corners). scale = repeats per metre.
vec4 sampleTexBox(int slot, vec3 p, vec3 n, float scale) {
    vec3 an = abs(n);
    if (an.y >= an.x && an.y >= an.z) return sampleTex(slot, vec2(p.x, p.z) * scale);
    if (an.x >= an.z) return sampleTex(slot, vec2(p.z, -p.y) * scale);
    return sampleTex(slot, vec2(p.x, -p.y) * scale);
}
// Apply a full PBR image texture set via triplanar projection. Pass -1 to skip roughSlot or metalSlot.
void applyPbrTriplanar(inout Material m, vec3 p, vec3 n, float scale, int albedoSlot, int roughSlot, int metalSlot) {
    if (albedoSlot >= 0) {
        vec4 a = sampleTexTriplanar(albedoSlot, p, n, scale);
        m.color = mix(m.color, linearRGB(a.rgb), a.a);
    }
    if (roughSlot >= 0) {
        vec4 r = sampleTexTriplanar(roughSlot, p, n, scale);
        m.rough = mix(m.rough, r.r, r.a);
    }
    if (metalSlot >= 0) {
        vec4 mt = sampleTexTriplanar(metalSlot, p, n, scale);
        m.metal = mix(m.metal, mt.r, mt.a);
    }
}
// Tile an image over the model from three sides and blend by the normal n. scale = repeats per metre.
vec4 sampleDecalTriplanar(int slot, vec3 p, vec3 n, float scale) {
    return sampleTexTriplanar(slot, p, n, scale);
}
// Paint a decal or texture sample over m by its alpha (converting sRGB to linear). roughOverride < 0 keeps roughness.
void applyDecal(inout Material m, vec4 rgba, float roughOverride) {
    m.color = mix(m.color, linearRGB(rgba.rgb), rgba.a);
    if (roughOverride >= 0.0) m.rough = mix(m.rough, roughOverride, rgba.a);
}
void applyTex(inout Material m, vec4 rgba, float roughOverride) {
    applyDecal(m, rgba, roughOverride);
}
// Relief from the red channel of an image slot, in metres (use inside bump()). 0 outside the image.
float bumpHeightmap(int slot, vec2 uv, float heightMeters) { return heightMeters * sampleDecal(slot, uv).r; }
// Set by the engine to the geometric surface normal right before calling bump().
vec3 gBumpN = vec3(0.0, 1.0, 0.0);
// Triplanar luminance relief from a repeating texture slot (// @tex N path), in metres (use inside bump()).
float bumpTexTriplanar(int slot, vec3 p, vec3 n, float scale, float heightMeters) {
    vec4 c = sampleTexTriplanar(slot, p, n, scale);
    return heightMeters * dot(c.rgb, vec3(0.299, 0.587, 0.114)) * c.a;
}
float bumpTexTriplanar(int slot, vec3 p, float scale, float heightMeters) {
    return bumpTexTriplanar(slot, p, gBumpN, scale, heightMeters);
}

// ---------------------------------------------------------------- scattered instances (dev tree GPU only)
// Instances come from // @scatter. Grid layout (the host must match it):
//   cell (x, y, z) = floor((p - uScatterMin) * uScatterInvSpan * uScatterDim), index = x + dimX * (y + dimY * z).
//   gInstCell[index] = (first, count): instances sorted by cell, each stored once in the cell that holds its centre.
//   gInstData[2k] = (pos, radius); gInstData[2k + 1] = (normal, group + seed). Each sphere lies inside the grid box,
//   radius < 0.75 of the smallest cell side, and at most 32 instances per cell.
#ifdef FORGE_V2_GPU
layout(std430, binding = 10) readonly buffer BufInstCell { uvec2 gInstCell[]; };
layout(std430, binding = 11) readonly buffer BufInstData { vec4 gInstData[]; };
uniform vec3 uScatterMin;
uniform vec3 uScatterInvSpan;
uniform ivec3 uScatterDim;
uniform int uScatterCount;
#endif
// localP = point in the instance frame (+Y = surface normal, random turn about Y); seed = 0..1 per instance.
// dBound is a safe distance to every instance not returned: always take min(shape distance, dBound).
struct ScatterHit { vec3 localP; float radius; float seed; float dBound; int found; };
// Nearest instance of one scatter group around p.
ScatterHit scatterQuery(vec3 p, int group) {
    ScatterHit h; h.localP = p; h.radius = 0.0; h.seed = 0.0; h.dBound = 1e6; h.found = 0;
#ifdef FORGE_V2_GPU
    if (uScatterCount <= 0) return h;
    vec3 dimF = vec3(uScatterDim), cellSize = 1.0 / (uScatterInvSpan * dimF);
    float halfCell = 0.5 * min3(cellSize);
    vec3 boxHalf = 0.5 / uScatterInvSpan, outside = abs(p - uScatterMin - boxHalf) - boxHalf;
    float boxD = length(max(outside, vec3(0.0)));
    if (boxD > halfCell) { h.dBound = boxD; return h; }
    ivec3 c0 = clamp(ivec3(floor((p - uScatterMin) * uScatterInvSpan * dimF)), ivec3(0), uScatterDim - 1);
    float best = 1e9, rMax = halfCell; int bestK = -1;
    for (int z = -1 + SDF_LOOP_START; z <= 1; z++) for (int y = -1 + SDF_LOOP_START; y <= 1; y++) for (int x = -1 + SDF_LOOP_START; x <= 1; x++) {
        ivec3 c = c0 + ivec3(x, y, z);
        if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, uScatterDim))) continue;
        uvec2 fc = gInstCell[c.x + uScatterDim.x * (c.y + uScatterDim.y * c.z)];
        for (int j = SDF_LOOP_START; j < 32; j++) {
            if (uint(j) >= fc.y) break;
            int k = int(fc.x) + j;
            vec4 pr = gInstData[2 * k]; rMax = max(rMax, pr.w);
            if (int(floor(gInstData[2 * k + 1].w)) != group) continue;
            float dk = length(p - pr.xyz) - pr.w;
            if (dk < best) { best = dk; bestK = k; }
        }
    }
    h.dBound = max(2.0 * halfCell - rMax, 0.25 * min3(cellSize));   // instances outside the 3x3x3 cells are at least this far
    if (bestK < 0) return h;
    vec4 pr = gInstData[2 * bestK], nw = gInstData[2 * bestK + 1];
    h.seed = fract(nw.w); h.radius = pr.w; h.found = 1;
    h.localP = rotY(aimY(p, pr.xyz, nw.xyz), h.seed * TAU);
#endif
    return h;
}
// Pebbles half sunk into the surface: flattened, randomly sized and turned stones.
float sdScatterPebbles(vec3 p, int group) {
    ScatterHit h = scatterQuery(p, group);
    if (h.found == 0) return h.dBound;
    vec3 r = h.radius * vec3(0.85 + 0.3 * h.seed, 0.45 + 0.2 * fract(h.seed * 7.13), 0.7 + 0.25 * fract(h.seed * 3.71));
    float d = (length(h.localP / r) - 1.0) * min3(r);
    return min(d, h.dBound);
}
// Dome rivets on the surface; radius is the rivet head radius.
float sdScatterRivets(vec3 p, int group) {
    ScatterHit h = scatterQuery(p, group);
    if (h.found == 0) return h.dBound;
    return min(sdRivet(h.localP, h.radius), h.dBound);
}
