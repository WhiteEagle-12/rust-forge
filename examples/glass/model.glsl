// Hollow copper shell with one glass port: tests glass from preview to Cycles.
// @part 1 shell
// @part 2 frame
// @part 3 glass
const vec3 BOUNDS_MIN = vec3(-0.22, -0.01, -0.22);
const vec3 BOUNDS_MAX = vec3(0.22, 0.42, 0.24);
Field map(vec3 p) {
    vec3 c = p - vec3(0, 0.2, 0);
    float shell = opOnion(sdSphere(c, 0.19), 0.006);                 // hollow: 6 mm wall
    Field f = F(shell, withPart(mCopper(), 1.0));
    vec3 q = (c - vec3(0, 0, 0.19)).xzy;                              // port axis along +Z
    f = fCut(f, sdCylinder(q, 0.07, 0.05));                          // hole through the wall
    f = fUnion(f, F(sdTube(q, 0.085, 0.068, 0.012) - 0.002, withPart(mBrass(), 2.0)));
    f = fUnion(f, F(sdCylinder(q, 0.069, 0.004), withPart(mGlass(vec3(0.85, 0.95, 0.92)), 3.0)));
    vec2 b = q.xz; pModPolar(b, 8.0);
    f = fUnion(f, F(sdHexBolt(vec3(b.x - 0.0765, q.y - 0.013, b.y), 0.011, 0.005, 0.003, 0.01), withPart(mBrass(), 2.0)));
    f = fUnion(f, F(sdCylinder(c - vec3(0, -0.19, 0), 0.1, 0.01), withPart(mCopper(), 1.0)));
    f = fUnion(f, F(sdSphere(c - vec3(0.02, -0.05, -0.02), 0.05), withPart(mPaint(vec3(0.8, 0.15, 0.1)), 1.0)));   // object inside
    return f;
}
void finish(vec3 p, Surf s, inout Material m) {
    if (m.trans < 0.5 && m.metal > 0.5) { patina(m, s, p, 0.35); mottle(m, p, 25.0, 0.2); wearEdges(m, s, p, mBrass(), 0.3); }
}
float bump(vec3 p, Material m) { return m.part == 1.0 ? bumpHammered(p, 0.014, 0.0004) : 0.0; }
