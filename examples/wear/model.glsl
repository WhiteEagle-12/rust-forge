// Finish test: painted iron block with a boss, a slot and a brass strap. Wear on edges, grime and patina in corners.
// @part 1 block
// @part 2 strap
const vec3 BOUNDS_MIN = vec3(-0.09, -0.004, -0.07);
const vec3 BOUNDS_MAX = vec3( 0.09,  0.105,  0.07);

Field map(vec3 p) {
    Material paint = withPart(mPaint(vec3(0.10, 0.25, 0.48)), 1.0);
    Material brass = withPart(mBrass(), 2.0);
    float block = sdRoundBox(p - vec3(0, 0.035, 0), vec3(0.075, 0.035, 0.055), 0.002);
    float boss = sdRoundCylinder(p - vec3(-0.03, 0.08, 0.0), 0.022, 0.012, 0.0015);
    float d = opUnionChamfer(block, boss, 0.002);
    d = opSubRound(d, sdBox(p - vec3(0.035, 0.07, 0.0), vec3(0.012, 0.012, 0.08)), 0.001);
    Field f = F(d, paint);
    float strap = sdRoundBox(p - vec3(0.0, 0.035, 0.0), vec3(0.008, 0.0375, 0.0575), 0.0008);
    strap = max(strap, -sdRoundBox(p - vec3(0.0, 0.03, 0.0), vec3(0.02, 0.0345, 0.0545), 0.0005));
    f = fUnion(f, F(strap, brass));
    vec3 q = p - vec3(0.0, 0.0725, 0.0); q.z = abs(q.z) - 0.035;
    f = fUnion(f, F(sdRivet(q, 0.004), brass));
    return f;
}
void finish(vec3 p, Surf s, inout Material m) {
    if (m.part < 1.5) { wearEdges(m, s, p, mIron(), 0.45); grime(m, s, p, vec3(0.05, 0.04, 0.03), 0.7); }
    else { patina(m, s, p, 0.45); }
}
