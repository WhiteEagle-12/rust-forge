// Retro ray gun. Barrel points along +X. Y up. Units: metres.
// @part 1 body
// @part 2 chrome
// @part 3 brass
// @part 4 grip
// @part 5 glow
// @part 6 dark_steel
const vec3 BOUNDS_MIN = vec3(-0.17, -0.155, -0.055);
const vec3 BOUNDS_MAX = vec3(0.235, 0.085, 0.055);

Field map(vec3 p) {
    Material red = withPart(mEnamel(vec3(0.72, 0.08, 0.06)), 1.0);
    Material chrome = withPart(mChrome(), 2.0);
    Material brass = withPart(mBrass(), 3.0);
    Material grip = withPart(mWood(vec3(0.36, 0.19, 0.09)), 4.0);
    Material glow = withPart(mGlow(vec3(0.35, 0.95, 1.0), 4.0), 5.0);
    Material dark = withPart(mSteelDark(), 6.0);

    vec3 b = p.yxz;                                  // barrel frame: +Y runs along the gun's X axis
    // Body: lathed teardrop shell.
    vec2 pr[16];
    pr[0] = vec2(0.000, -0.150); pr[1] = vec2(0.024, -0.146); pr[2] = vec2(0.040, -0.120); pr[3] = vec2(0.047, -0.070);
    pr[4] = vec2(0.045, -0.020); pr[5] = vec2(0.036, 0.030);  pr[6] = vec2(0.026, 0.070);  pr[7] = vec2(0.022, 0.085);
    float body = sdLatheSmooth(b, pr, 8) - 0.004;
    // Panel lines around the body, and a flat rail on top.
    body = opEngrave(body, b.y + 0.045, 0.0018);
    body = opEngrave(body, b.y - 0.012, 0.0018);
    Field f = F(body, red);
    float rail = sdRoundBox(p - vec3(-0.035, 0.047, 0.0), vec3(0.055, 0.006, 0.007), 0.002);
    f = fFillet(f, F(rail, dark), 0.003);

    // Rear cap: chrome dome with a knurled brass dial.
    float cap = sdRoundCylinder(b - vec3(0, -0.150, 0), 0.027, 0.006, 0.003);
    f = fFillet(f, F(cap, chrome), 0.002);
    float dial = sdKnurl(b - vec3(0, -0.162, 0), 0.017, 0.006, 26.0, 0.0012);
    f = fUnion(f, F(dial, brass));

    // Barrel: chrome tube with three cooling fins, then the emitter.
    float tube = sdCylinder(b - vec3(0, 0.125, 0), 0.0125, 0.045);
    f = fFillet(f, F(tube, chrome), 0.004);
    vec3 fb = b - vec3(0, 0.118, 0);
    pModLimited1(fb.y, 0.016, -1.0, 1.0);
    float fins = sdRoundCylinder(fb, 0.030, 0.0022, 0.0012);
    f = fUnion(f, F(fins, brass));
    vec2 er[16];
    er[0] = vec2(0.000, 0.168); er[1] = vec2(0.014, 0.168); er[2] = vec2(0.030, 0.190); er[3] = vec2(0.033, 0.200); er[4] = vec2(0.024, 0.204); er[5] = vec2(0.010, 0.186);
    float emitter = sdLathe(b, er, 6) - 0.0015;
    f = fUnion(f, F(emitter, chrome));
    float orb = sdSphere(b - vec3(0, 0.200, 0), 0.0105);
    f = fUnion(f, F(sdCylinder(b - vec3(0, 0.187, 0), 0.004, 0.006), chrome));   // post that holds the orb: nothing floats
    f = fUnion(f, F(orb, glow));
    float needle = sdCappedCone(b - vec3(0, 0.220, 0), 0.012, 0.0028, 0.0006);
    f = fUnion(f, F(needle, brass));

    // Side windows with glowing coils, mirrored in Z.
    vec3 w = vec3(p.x + 0.045, p.y - 0.004, abs(p.z));
    float port = sdCylinder((w - vec3(0, 0, 0.043)).xzy, 0.017, 0.012);
    f = fCutRound(f, port, 0.0015);
    float bezel = sdTorus((w - vec3(0, 0, 0.0445)).xzy, vec2(0.0185, 0.0026));
    f = fUnion(f, F(bezel, brass));
    float lens = sdSphere(w - vec3(0, 0, 0.022), 0.024);
    f = fUnion(f, F(max(lens, port - 0.001), glow));
    vec3 rv = w - vec3(0, 0, 0.0455); vec2 rq = rv.xy; pModPolar(rq, 6.0);
    float rivets = sdRivet(vec3(rq.x - 0.0185, rv.z, rq.y), 0.0019);
    f = fUnion(f, F(rivets, chrome));

    // Grip: wood, leaned back, with finger ribs and a brass butt plate.
    vec3 g = rotZ(p - vec3(-0.055, -0.040, 0.0), -0.30);
    float gd = sdRoundBox(g - vec3(0, -0.045, 0), vec3(0.017, 0.050, 0.0125), 0.008);
    gd += 0.0016 * sin(g.y * 150.0) * smoothstep(0.004, 0.012, g.x + 0.006);
    f = fFillet(f, F(gd * 0.85, grip), 0.006);
    float butt = sdRoundBox(g - vec3(0, -0.104, 0), vec3(0.021, 0.004, 0.016), 0.003);
    f = fUnion(f, F(butt, brass));
    vec3 sc = vec3(g.x, g.y + 0.045, abs(g.z) - 0.0205);
    f = fUnion(f, F(sdScrewHead(sc.xzy, 0.0042, 0.0016, 1), brass));

    // Trigger guard and trigger.
    vec3 tg = p - vec3(-0.012, -0.052, 0.0);
    float guard = sdLink(tg.yxz, 0.012, 0.018, 0.0028);
    guard = max(guard, -(tg.y - 0.012));
    f = fFillet(f, F(guard, chrome), 0.003);
    float trig = sdPipe(p, vec3(-0.018, -0.040, 0), vec3(-0.012, -0.050, 0), vec3(-0.010, -0.058, 0), vec3(-0.016, -0.066, 0), 0.0032);
    f = fUnion(f, F(trig, brass));
    return f;
}

void finish(vec3 p, Surf s, inout Material m) {
    if (m.part == 1.0) { wearEdges(m, s, p, mSteel(), 0.42); mottle(m, p, 30.0, 0.12); }
    if (m.part == 3.0) { patina(m, s, p, 0.30); mottle(m, p, 60.0, 0.15); }
    if (m.part == 4.0) { woodGrain(m, rotZ(p, -0.30), 14.0); }
    if (m.part == 2.0) scratches(m, p, 900.0, 0.5);
    if (m.emit == 0.0) grime(m, s, p, vec3(0.05, 0.04, 0.03), 0.55);
}

float bump(vec3 p, Material m) {
    if (m.part == 4.0) return bumpGrain(rotZ(p, -0.30) * vec3(6.0, 0.4, 6.0), 900.0, 0.0002);
    if (m.part == 3.0) return bumpCast(p, 0.00005);
    return 0.0;
}
