// Library parts on a 4 x 4 grid, 0.1 m spacing.
const vec3 BOUNDS_MIN = vec3(-0.06, -0.06, -0.06);
const vec3 BOUNDS_MAX = vec3(0.36, 0.07, 0.36);
Field map(vec3 p) {
    Material a = withPart(mSteel(), 1.0), b = withPart(mBrass(), 2.0), c = withPart(mPaint(vec3(0.15, 0.35, 0.7)), 3.0);
    Field f = F(sdRoundBox(p - vec3(0.15, -0.05, 0.15), vec3(0.2, 0.004, 0.2), 0.002), withPart(mPlasticMatte(vec3(0.5)), 4.0));
    vec3 q;
    q = p - vec3(0.0, 0.0, 0.0);  f = fUnion(f, F(sdThread(q, 0.02, 0.006, 0.04), a));
    q = p - vec3(0.1, 0.0, 0.0);  f = fUnion(f, F(sdKnurl(q, 0.02, 0.03, 24.0, 0.0015), b));
    q = p - vec3(0.2, 0.0, 0.0);  f = fUnion(f, F(sdHelix(q, 0.02, 0.003, 0.012, 0.04), a));
    q = p - vec3(0.3, 0.0, 0.0);  f = fUnion(f, F(sdRibbed(q, 0.02, 0.03, 16.0, 0.002), c));
    q = p - vec3(0.0, 0.0, 0.1);  f = fUnion(f, F(sdHexBolt(q, 0.03, 0.012, 0.009, 0.04), a));
    q = p - vec3(0.1, 0.0, 0.1);  f = fUnion(f, F(sdHexNut(q, 0.03, 0.014, 0.009), b));
    q = p - vec3(0.2, 0.0, 0.1);  f = fUnion(f, F(sdScrewHead(q, 0.02, 0.008, 2), a));
    q = p - vec3(0.3, 0.0, 0.1);  f = fUnion(f, F(sdScrewHead(q, 0.02, 0.008, 3), a));
    q = p - vec3(0.0, 0.0, 0.2);  f = fUnion(f, F(sdExtrusion(sdGear2(q.xz, 0.03, 14.0, 0.008), q.y, 0.006), b));
    q = p - vec3(0.1, 0.0, 0.2);  f = fUnion(f, F(sdRope(q, 0.012, 3.0, 60.0, 0.04), c));
    q = p - vec3(0.2, 0.0, 0.2);  f = fUnion(f, F(sdRivet(q + vec3(0, 0.04, 0), 0.012), a));
    f = fUnion(f, F(sdWasher(q + vec3(0, 0.044, 0), 0.03, 0.014, 0.003), b));
    q = p - vec3(0.3, 0.0, 0.2);  f = fUnion(f, F(sdExtrusion(sdStar2(q.xz, 0.035, 5.0, 3.0), q.y, 0.006), b));
    q = p - vec3(0.0, 0.0, 0.3);
    vec2 pr[16]; pr[0] = vec2(0.0, -0.04); pr[1] = vec2(0.03, -0.04); pr[2] = vec2(0.035, -0.01); pr[3] = vec2(0.012, 0.01); pr[4] = vec2(0.012, 0.03); pr[5] = vec2(0.022, 0.045); pr[6] = vec2(0.0, 0.05);
    f = fUnion(f, F(sdLatheSmooth(q, pr, 7), c));
    q = p - vec3(0.1, 0.0, 0.3);
    vec2 sp[16]; sp[0] = vec2(-0.03, -0.02); sp[1] = vec2(0.03, -0.03); sp[2] = vec2(0.035, 0.02); sp[3] = vec2(0.0, 0.035); sp[4] = vec2(-0.035, 0.015);
    f = fUnion(f, F(sdExtrusion(sdSpline2(q.xz, sp, 5), q.y, 0.008) - 0.002, a));
    q = p - vec3(0.2, 0.0, 0.3);  f = fUnion(f, F(sdExtrusion(sdNgon2(q.xz, 0.025, 5.0), q.y, 0.01), c));
    f = fUnion(f, F(sdTorusArc(q - vec3(0, 0.03, 0), vec2(sin(2.2), cos(2.2)), 0.02, 0.004), b));
    q = p - vec3(0.3, 0.0, 0.3);  f = fUnion(f, F(sdCappedCone(q, 0.03, 0.03, 0.012), a));
    f = fCut(f, sdSlots((q - vec3(0, 0, 0.02)).xzy, 3.0, 0.012, vec3(0.003, 0.02, 0.012)));
    f = fUnion(f, F(sdBoxFrame(q - vec3(0, 0.045, 0), vec3(0.02, 0.012, 0.02), 0.002), b));
    return f;
}
