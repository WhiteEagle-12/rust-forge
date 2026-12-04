// Red fox curled on a mossy woodland boulder. Museum figurine. Y up, +Z front, metres.
// The fox is authored in its own frame (fp) and mirrored in X so the face turns to the front right.
// @part 1 fur
// @part 2 eyes
// @part 3 nose
// @part 4 claws
// @part 5 stone
// @part 6 moss
// @part 7 mushrooms
const vec3 BOUNDS_MIN = vec3(-0.222, -0.002, -0.192);
const vec3 BOUNDS_MAX = vec3( 0.222,  0.290,  0.190);

const float Y0 = 0.150;                         // top of the boulder ledge where the fox lies
const vec3 HC = vec3(0.068, 0.198, 0.060);      // skull centre, fox frame
const float FS = 0.88;                          // fox scale
const vec3 FOX_OFF = vec3(-0.028, 0.166, -0.014); // world position of the fox seat

// ---------------------------------------------------------------- colours (sRGB)
const vec3 C_RUSSET = vec3(0.78, 0.35, 0.11);
const vec3 C_CREAM  = vec3(0.93, 0.86, 0.72);
const vec3 C_DARK   = vec3(0.10, 0.07, 0.055);
const vec3 C_WHITE  = vec3(0.96, 0.95, 0.92);

// tail control points (fox frame)
const vec3 T1A = vec3(-0.122, Y0 + 0.040, -0.048);
const vec3 T1B = vec3(-0.160, Y0 + 0.041, -0.012);
const vec3 T1C = vec3(-0.158, Y0 + 0.042,  0.055);
const vec3 T1D = vec3(-0.118, Y0 + 0.041,  0.086);
const vec3 T2B = vec3(-0.078, Y0 + 0.037,  0.112);
const vec3 T2C = vec3(-0.032, Y0 + 0.031,  0.112);
const vec3 T2D = vec3(-0.006, Y0 + 0.027,  0.093);

// legs (fox frame)
const vec3 LA_S = vec3(0.080, Y0 + 0.040, -0.010);
const vec3 LA_E = vec3(0.066, Y0 + 0.019,  0.014);
const vec3 LA_W = vec3(0.038, Y0 + 0.012,  0.073);
const vec3 LA_P = vec3(0.027, Y0 + 0.0085, 0.097);
const vec3 LB_S = vec3(0.105, Y0 + 0.040, -0.010);
const vec3 LB_E = vec3(0.112, Y0 + 0.019,  0.020);
const vec3 LB_W = vec3(0.093, Y0 + 0.012,  0.081);
const vec3 LB_P = vec3(0.085, Y0 + 0.0085, 0.105);
const vec3 LH_S = vec3(-0.078, Y0 + 0.032, -0.004);
const vec3 LH_K = vec3(-0.060, Y0 + 0.013,  0.022);
const vec3 LH_P = vec3(-0.020, Y0 + 0.0085, 0.046);

// mushrooms (world frame)
const vec3 M1A = vec3(0.100, 0.080, 0.158); const vec3 M1N = vec3(0.10, 0.0, 1.0);
const vec3 M2A = vec3(0.126, 0.056, 0.140); const vec3 M2N = vec3(0.35, 0.0, 1.0);
const vec3 M3A = vec3(0.176, 0.086, -0.030); const vec3 M3N = vec3(1.0, 0.0, -0.12);

void headFrame(out vec3 hr, out vec3 hu, out vec3 hf) {
    hf = normalize(vec3(-0.55, -0.14, 0.83));
    vec3 u0 = normalize(vec3(0.0, 1.0, 0.0) - hf * hf.y);
    vec3 r0 = normalize(cross(u0, hf));
    float a = 0.20;                                  // head tilt (roll)
    hu = u0 * cos(a) + r0 * sin(a);
    hr = cross(hu, hf);
}

// One paw: pad, four toes and claws. P = paw centre, fw = toe direction (horizontal).
float paw(vec3 p, vec3 P, vec3 fw, float s, out float claw) {
    vec3 Z = normalize(vec3(fw.x, 0.0, fw.z)), X = vec3(Z.z, 0.0, -Z.x);
    vec3 w = p - P; vec3 l = vec3(dot(w, X), w.y, dot(w, Z)) / s;
    float pad = sdEllipsoidApprox(l - vec3(0.0, 0.0, -0.002), vec3(0.0105, 0.0072, 0.0145));
    vec3 la = vec3(abs(l.x), l.y, l.z);
    float t1 = length(la - vec3(0.0042, -0.0005, 0.0125)) - 0.0050;
    float t2 = length(la - vec3(0.0108, -0.0012, 0.0070)) - 0.0044;
    float toes = min(t1, t2);
    float d = opSmoothUnionC2(pad, toes, 0.004);
    // separations between the toes
    d = opSmoothSubtractC2(d, max(abs(abs(l.x) - 0.0080) - 0.0006, -(l.z - 0.006)), 0.0016);
    d = opSmoothSubtractC2(d, max(abs(l.x) - 0.0005, -(l.z - 0.010)), 0.0014);
    float c1 = sdTaperedCapsule(la, vec3(0.0042, -0.0025, 0.0150), vec3(0.0045, -0.0062, 0.0215), 0.0019, 0.0005);
    float c2 = sdTaperedCapsule(la, vec3(0.0110, -0.0030, 0.0092), vec3(0.0124, -0.0062, 0.0148), 0.0017, 0.0005);
    claw = min(c1, c2) * s;
    return d * s;
}

// Shelf fungus: half-disc bracket grown from the stone at A, facing N.
float shelf(vec3 p, vec3 A, vec3 N, float s) {
    vec3 Z = normalize(N), X = normalize(cross(vec3(0.0, 1.0, 0.0), Z)), Y = cross(Z, X);
    vec3 w = p - A; vec3 l = vec3(dot(w, X), dot(w, Y), dot(w, Z)) / s;
    float r = length(vec2(l.x, l.z + 0.004));
    l.y += 5.0 * max(l.z, 0.0) * max(l.z, 0.0) - 0.0015;   // droop at the outer rim
    float cap = sdEllipsoidApprox(l - vec3(0.0, 0.0, -0.004), vec3(0.025, 0.0078, 0.021));
    cap = opSmoothIntersectionC2(cap, -(l.y + 0.0030), 0.004);  // flat underside
    cap -= 0.00055 * smoothstep(0.004, 0.012, r) * sin(r * 820.0);  // growth rings
    cap += 0.0011 * smoothstep(0.012, 0.022, r) * (sdfNoise3(vec3(atan(l.x, l.z + 0.004) * 2.2, A.x * 50.0, 0.0)) - 0.5) * 2.0;  // uneven rim
    return cap * s * 0.8;
}

float ell(vec3 p, vec3 c, vec3 r, float ry) { return sdEllipsoidApprox(rotY(p - c, ry), r); }

float plane(vec3 p, vec3 n, float o) { return dot(p, normalize(n)) - o; }

float boulderD(vec3 p) {
    p *= vec3(1.06, 1.0, 1.07);
    // eroded block: a cluster of fracture planes with worn, rounded edges
    vec3 c = p - vec3(0.0, 0.078, 0.0);
    float d = plane(c, vec3( 0.06, 1.00,  0.03), 0.077);              // top ledge under the fox
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.98, 0.12,  0.10), 0.188), 0.040);
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.96, 0.18,  0.22), 0.184), 0.040);
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.12, 0.10,  0.99), 0.150), 0.040);
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.08, 0.16, -0.99), 0.150), 0.040);
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.66, 0.30,  0.69), 0.196), 0.036);
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.70, 0.40,  0.59), 0.188), 0.036);
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.62, 0.36, -0.70), 0.190), 0.036);
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.72, 0.34, -0.60), 0.198), 0.036);
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.40, 0.88,  0.25), 0.115), 0.030);
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.45, 0.85, -0.28), 0.112), 0.030);
    d = opSmoothIntersectionC2(d, plane(c, vec3( 0.30,-0.60,  0.74), 0.160), 0.040);   // undercut at the front foot
    d = opSmoothIntersectionC2(d, plane(c, vec3(-0.50,-0.55, -0.67), 0.172), 0.040);
    // a lower stepped block on the front right, and a split slab on the back left
    vec3 c2 = p - vec3(0.112, 0.040, 0.100);
    float b = plane(c2, vec3(0.10, 1.00, 0.05), 0.035);
    b = opSmoothIntersectionC2(b, plane(c2, vec3( 0.92, 0.10,  0.38), 0.070), 0.026);
    b = opSmoothIntersectionC2(b, plane(c2, vec3( 0.25, 0.15,  0.96), 0.058), 0.026);
    b = opSmoothIntersectionC2(b, plane(c2, vec3(-0.80, 0.10,  0.50), 0.075), 0.026);
    b = opSmoothIntersectionC2(b, plane(c2, vec3( 0.00, 0.00, -1.00), 0.060), 0.026);
    b = opSmoothIntersectionC2(b, plane(c2, vec3(-0.40, 0.00, -0.90), 0.070), 0.026);
    d = opSmoothUnionC2(d, b, 0.020);
    vec3 c3 = p - vec3(-0.092, 0.110, -0.112);
    float s3 = plane(c3, vec3(-0.25, 1.00, 0.10), 0.040);
    s3 = opSmoothIntersectionC2(s3, plane(c3, vec3(-0.55, 0.20, -0.81), 0.040), 0.020);
    s3 = opSmoothIntersectionC2(s3, plane(c3, vec3(-0.95, 0.15,  0.25), 0.062), 0.020);
    s3 = opSmoothIntersectionC2(s3, plane(c3, vec3( 0.90, 0.10, -0.30), 0.080), 0.020);
    s3 = opSmoothIntersectionC2(s3, plane(c3, vec3( 0.20, -0.20,  0.96), 0.040), 0.020);
    s3 = opSmoothIntersectionC2(s3, -(p.y - 0.06), 0.02);
    s3 = opSmoothIntersectionC2(s3, length(c3 * vec3(0.9, 1.0, 1.2)) - 0.10, 0.02);
    d = opSmoothUnionC2(d, s3, 0.012);
    // low-frequency lumps (single octave: keeps the distance honest)
    float top = smoothstep(0.135, 0.150, p.y) * (1.0 - smoothstep(0.12, 0.17, length(p.xz * vec2(0.85, 1.0))));
    d += (0.010 * (sdfNoise3(p * 9.0 + 1.3) - 0.5) + 0.005 * (sdfNoise3(p * 21.0 + 7.1) - 0.5)) * (1.0 - 0.8 * top);
    // weathered relief
    d -= 0.0075 * sdRidgeNoise(p, 13.0) * (1.0 - 0.6 * top);
    d -= 0.0022 * sdRidgeNoise(p + 3.1, 40.0);
    // grooves along the strata and down the front
    float side = 1.0 - smoothstep(0.120, 0.140, p.y);
    float g1 = p.y - 0.082 - 0.10 * p.x + 0.04 * p.z + 0.005 * sin(p.z * 31.0 + 1.0) + 0.003 * sin(p.x * 47.0);
    float g2 = p.y - 0.034 + 0.06 * p.x - 0.05 * p.z + 0.004 * sin(p.x * 37.0 + 2.0);
    float g3 = p.x + 0.040 + 0.12 * p.z - 0.10 * p.y + 0.005 * sin(p.y * 42.0);
    d = opEngrave(d, g1, 0.0046 * side * smoothstep(0.30, 0.55, fbm3(p * 6.0 + 2.0)));
    d = opEngrave(d, g2, 0.0036 * side * smoothstep(0.32, 0.55, fbm3(p * 6.0 + 9.0)));
    d = opEngrave(d, g3, 0.0040 * side * smoothstep(0.03, 0.06, p.y) * smoothstep(-0.02, 0.06, p.z));
    d = max(d, -p.y);                                  // flat bottom on the ground
    return d * 0.76;
}

// Moss layer: a thick cushion on the top ledge under the fox, thin patches on lower ledges.
float mossThick(vec3 p) {
    vec2 c = p.xz - vec2(-0.010, -0.008);
    float n = fbm3(vec3(p.xz * 6.0, 4.0));
    float bedMask = (1.0 - smoothstep(0.80, 1.05, length(c / vec2(0.188, 0.152)) + 0.50 * (n - 0.5))) * smoothstep(0.090, 0.130, p.y + 0.05 * (fbm3(p * 11.0) - 0.5));
    vec3 pb = p * vec3(1.06, 1.0, 1.07);
    float g1 = pb.y - 0.082 - 0.10 * pb.x + 0.04 * pb.z + 0.005 * sin(pb.z * 31.0 + 1.0) + 0.003 * sin(pb.x * 47.0);
    float g2 = pb.y - 0.034 + 0.06 * pb.x - 0.05 * pb.z + 0.004 * sin(pb.x * 37.0 + 2.0);
    float crev = (1.0 - smoothstep(0.001, 0.0055, min(abs(g1), abs(g2)))) * smoothstep(0.56, 0.66, fbm3(p * 11.0 + 3.0));
    float spots = smoothstep(0.60, 0.68, fbm3(p * 7.0 + 12.0)) * smoothstep(0.03, 0.07, p.y);
    float cushion = 0.0024 * fbm3(p * 30.0 + 2.0) + 0.0018 * sdRidgeNoise(p, 85.0);
    float centre = 1.0 - smoothstep(0.35, 0.95, length(c / vec2(0.150, 0.120)));
    return max(max(bedMask * bedMask * (0.0035 + 0.0095 * centre + cushion), spots * (0.0018 + cushion)), crev * (0.0022 + 1.4 * cushion));
}

vec3 foxLocal(vec3 p) {
    vec3 q = (p - FOX_OFF) / FS;
    return vec3(-q.x, q.y + Y0, q.z);
}

Field foxField(vec3 p) {
    Material fur   = withPart(mFur(C_RUSSET), 1.0);
    Material cream = withPart(mFur(C_CREAM), 1.0);
    Material dark  = withPart(mFur(C_DARK), 1.0);
    Material white = withPart(mFur(C_WHITE), 1.0);

    float bb = sdBox(p - vec3(-0.020, 0.215, 0.005), vec3(0.205, 0.075, 0.150));
    if (bb > 0.02) return F(bb, fur);

    // ------------------------------------------------ torso: ribcage, haunch, thigh, chest, shoulder
    float rib    = sdEllipsoidApprox(rotY(p - vec3(0.015, Y0 + 0.048, -0.062), 0.10), vec3(0.084, 0.052, 0.056));
    float haunch = sdEllipsoidApprox(rotY(p - vec3(-0.086, Y0 + 0.046, -0.036), 0.65), vec3(0.058, 0.049, 0.062));
    float thigh  = sdEllipsoidApprox(rotY(p - vec3(-0.076, Y0 + 0.052, 0.002), 0.95), vec3(0.054, 0.044, 0.036));
    float belly  = sdEllipsoidApprox(p - vec3(-0.015, Y0 + 0.026, -0.012), vec3(0.075, 0.030, 0.050));
    float chest  = sdEllipsoidApprox(rotY(p - vec3(0.086, Y0 + 0.044, -0.028), -0.5), vec3(0.050, 0.048, 0.054));
    float scap   = sdEllipsoidApprox(rotY(p - vec3(0.074, Y0 + 0.074, -0.056), -0.4), vec3(0.036, 0.024, 0.028));
    float loin   = sdEllipsoidApprox(rotY(p - vec3(-0.040, Y0 + 0.060, -0.066), 0.3), vec3(0.040, 0.026, 0.028));
    vec3 hr, hu, hf; headFrame(hr, hu, hf);
    float neck = sdTaperedCapsule(p, vec3(0.094, Y0 + 0.052, -0.020), HC - hf * 0.020 - hu * 0.004, 0.040, 0.029);
    float ruff = sdEllipsoidApprox(p - vec3(0.086, Y0 + 0.046, 0.016), vec3(0.046, 0.040, 0.038));
    ruff -= 0.0016 * sdRidgeNoise(p * vec3(1.0, 0.6, 1.0), 55.0);

    float d = opSmoothUnionC2(rib, haunch, 0.024);
    d = opSmoothUnionC2(d, loin, 0.020);
    d = opSmoothUnionC2(d, belly, 0.026);
    d = opSmoothUnionC2(d, thigh, 0.024);
    d = opSmoothUnionC2(d, chest, 0.026);
    d = opSmoothUnionC2(d, scap, 0.016);
    d = opSmoothUnionC2(d, neck, 0.030);
    d = opSmoothUnionC2(d, ruff, 0.022);
    // soft hollows: flank in front of the haunch, behind the shoulder blade, above the elbow
    vec3 h1 = p - vec3(-0.036, Y0 + 0.066, -0.106); d += 0.0110 * exp(-dot(h1, h1) / (0.026 * 0.026));
    float hip = sdEllipsoidApprox(rotY(p - vec3(-0.080, Y0 + 0.084, -0.044), 0.6), vec3(0.030, 0.016, 0.024));
    d = opSmoothUnionC2(d, hip, 0.022);
    vec3 h2 = p - vec3( 0.052, Y0 + 0.088, -0.080); d += 0.0065 * exp(-dot(h2, h2) / (0.018 * 0.018));
    vec3 h3 = p - vec3(-0.112, Y0 + 0.078, -0.010); d += 0.0060 * exp(-dot(h3, h3) / (0.018 * 0.018));

    // ------------------------------------------------ legs and paws
    float clawA, clawB, clawH;
    float legA = sdLimb(p, LA_S, LA_E, LA_W, 0.019, 0.0150, 0.0100);
    legA = opSmoothUnionC2(legA, sdTaperedCapsule(p, LA_W, LA_P, 0.0100, 0.0090), 0.008);
    legA = opSmoothUnionC2(legA, paw(p, LA_P, LA_P - LA_W, 1.0, clawA), 0.008);
    float legB = sdLimb(p, LB_S, LB_E, LB_W, 0.019, 0.0150, 0.0100);
    legB = opSmoothUnionC2(legB, sdTaperedCapsule(p, LB_W, LB_P, 0.0100, 0.0090), 0.008);
    legB = opSmoothUnionC2(legB, paw(p, LB_P, LB_P - LB_W, 1.0, clawB), 0.008);
    float legH = sdLimb(p, LH_S, LH_K, LH_P, 0.024, 0.0120, 0.0085);
    legH = opSmoothUnionC2(legH, paw(p + vec3(0.0, 0.0, 0.0), LH_P, vec3(1.0, 0.0, 0.25), 0.95, clawH), 0.008);
    d = opSmoothUnionC2(d, legA, 0.016);
    d = opSmoothUnionC2(d, legB, 0.016);
    d = opSmoothUnionC2(d, legH, 0.014);

    // fur clumps over the body
    vec3 pr = p - (HC + hf * 0.08);                       // hair grows away from the nose
    vec3 bq = normalize(pr) * 0.06 + pr * 0.45;           // stable strand frame: slow along, fast across
    d -= 0.0035 * sdRidgeNoise(bq, 60.0) + 0.0010 * sdRidgeNoise(bq + 2.0, 190.0);

    Field f = F(d, fur);
    // cream chest and throat, dark stockings
    float chestR = min(length(p - vec3(0.080, Y0 + 0.026, 0.030)) - 0.030,
                       sdCapsule(p, vec3(0.084, Y0 + 0.022, 0.014), vec3(0.062, Y0 + 0.026, 0.068), 0.016));
    f = fPaint(f, chestR, cream, 0.010);
    float stock = min(min(sdCapsule(p, mix(LA_E, LA_W, 0.45), LA_P + normalize(LA_P - LA_W) * 0.02, 0.019),
                          sdCapsule(p, mix(LB_E, LB_W, 0.45), LB_P + normalize(LB_P - LB_W) * 0.02, 0.019)),
                      sdCapsule(p, mix(LH_K, LH_P, 0.45), LH_P + vec3(0.02, 0.0, 0.005), 0.013));
    f = fPaint(f, stock, dark, 0.006);

    // ------------------------------------------------ tail
    CurveHit t1 = sdCubicTube(p, T1A, T1B, T1C, T1D, 0.018, 0.044);
    CurveHit t2 = sdCubicTube(p, T1D, T2B, T2C, T2D, 0.044, 0.0125);
    float td = opSmoothUnionC2(t1.d, t2.d, 0.012);
    vec3 tt = normalize(mix(t1.tangent, t2.tangent, smoothstep(-0.012, 0.012, t1.d - t2.d)));
    vec3 tq = p - tt * dot(p, tt) * 0.85;                 // clumps stretched along the hair
    td -= 0.0070 * sdRidgeNoise(tq, 30.0) + 0.0020 * sdRidgeNoise(tq + 5.0, 100.0);
    Field tail = F(td, fur);
    float tipT = t2.d < t1.d ? t2.t : 0.0;
    tail = fPaint(tail, 0.70 - tipT - 0.06 * (fbm3(p * 90.0) - 0.5), white, 0.035);
    f = fBlendC2(f, tail, 0.022);

    // ------------------------------------------------ head
    vec3 w = p - HC;
    vec3 q = vec3(dot(w, hr), dot(w, hu), dot(w, hf));
    vec3 qa = vec3(abs(q.x), q.y, q.z);
    float skull  = sdEllipsoidApprox(q - vec3(0.0, 0.002, -0.004), vec3(0.036, 0.031, 0.038));
    float brow   = sdEllipsoidApprox(q - vec3(0.0, 0.011, 0.017), vec3(0.023, 0.015, 0.022));
    float cheek  = sdEllipsoidApprox(qa - vec3(0.022, -0.011, 0.004), vec3(0.021, 0.019, 0.024));
    float ctuft  = sdTaperedCapsule(qa, vec3(0.028, -0.013, 0.000), vec3(0.047, -0.025, -0.022), 0.0120, 0.0022);
    float muzzle = sdTaperedCapsule(q, vec3(0.0, -0.004, 0.020), vec3(0.0, -0.010, 0.073), 0.0175, 0.0074);
    float jaw    = sdTaperedCapsule(q, vec3(0.0, -0.021, 0.008), vec3(0.0, -0.0180, 0.064), 0.0122, 0.0050);
    float hd = opSmoothUnionC2(skull, brow, 0.014);
    hd = opSmoothUnionC2(hd, cheek, 0.016);
    hd = opSmoothUnionC2(hd, muzzle, 0.016);
    hd = opSmoothUnionC2(hd, jaw, 0.010);
    hd = opSmoothUnionC2(hd, ctuft, 0.012);
    hd -= 0.0011 * sdRidgeNoise(q * vec3(1.0, 1.0, 0.45), 120.0) * smoothstep(0.012, 0.030, qa.x - 0.25 * q.z) * (1.0 - smoothstep(0.040, 0.050, length(q)));
    // mouth line
    float mouth = sdCapsule(qa, vec3(0.0036, -0.0165, 0.072), vec3(0.0160, -0.0195, 0.036), 0.0010);
    hd = opSmoothSubtractC2(hd, mouth, 0.002);

    // eyes: frame along the eye axis, almond opening slanted up at the outer corner
    vec3 E = vec3(0.0185, 0.0065, 0.027);
    vec3 nE = normalize(vec3(0.60, 0.12, 0.79));
    vec3 eX = normalize(cross(vec3(0.0, 1.0, 0.0), nE)), eY = cross(nE, eX);
    vec3 we = qa - E;
    vec3 le = vec3(dot(we, eX), dot(we, eY), dot(we, nE));
    le.xy = vec2(cos(0.38) * le.x + sin(0.38) * le.y, -sin(0.38) * le.x + cos(0.38) * le.y);
    hd = opSmoothSubtractC2(hd, sdEllipsoidApprox(le - vec3(0.0, 0.0, 0.001), vec3(0.0082, 0.0056, 0.0072)), 0.003);
    float lid = sdTorus(vec3(le.x, le.z - 0.0024, le.y * 2.1), vec2(0.0066, 0.0017)) * 0.48;
    hd = opSmoothUnionC2(hd, lid, 0.003);

    // ears: cupped triangles with hollows and inner tufts
    const float EL = 0.053;
    vec3 eD = normalize(vec3(0.36, 1.0, -0.22));
    vec3 eZ = normalize(vec3(0.30, 0.0, 1.0) - eD * dot(vec3(0.30, 0.0, 1.0), eD));
    vec3 eXe = cross(eD, eZ);
    vec3 ve = qa - vec3(0.020, 0.020, -0.010);
    vec3 e = vec3(dot(ve, eXe), dot(ve, eD), dot(ve, eZ));
    float cup = e.z - 15.0 * e.x * e.x;
    float tri = sdTrapezoid2(vec2(e.x, e.y - 0.5 * EL), 0.0215, 0.0012, 0.5 * EL);
    float ht = (0.0020 + 0.0030 * saturate(1.0 - e.y / EL)) * (0.55 + 0.45 * smoothstep(0.0, 0.006, -tri));
    float ear = (sdExtrusion(tri + 0.0010, cup, ht) - 0.0010) * 0.8;
    float tri2 = sdTrapezoid2(vec2(e.x, e.y - 0.006 - 0.018), 0.0148, 0.0008, 0.018);
    ear = opSmoothSubtractC2(ear, max(tri2, -(cup - 0.25 * ht)), 0.0024);
    hd = opSmoothUnionC2(hd, ear, 0.012);
    vec3 ea = vec3(abs(e.x), e.y, cup);
    vec3 tf = vec3(e.x, e.y * 0.35, cup) + 0.3;
    float etuft = sdEllipsoidApprox(vec3(e.x, e.y - 0.011, cup - 0.0004), vec3(0.0115, 0.0130, 0.0034));
    etuft -= 0.0022 * sdRidgeNoise(tf, 260.0) - 0.0008;
    etuft = max(etuft, -(cup + 0.002));
hd = opSmoothUnionC2(hd, etuft * 0.8, 0.003);

    Field h = F(hd, fur);
    // cream lips, cheeks and chin
    float lowFace = q.y - (-0.004 - 0.105 * clamp(q.z, 0.0, 0.080));
    lowFace = max(lowFace, -(q.z + 0.030));
    h = fPaint(h, lowFace, cream, 0.004);
    // dark tear line from the inner eye corner toward the mouth
    float tear = sdCapsule(qa, vec3(0.0145, 0.0020, 0.033), vec3(0.0105, -0.0130, 0.054), 0.0018);
    h = fPaint(h, tear, mixMat(fur, dark, 0.65), 0.0025);
    // dark eyelid rims
    h = fPaint(h, lid - 0.0006, dark, 0.0006);
    // ears: black backs and tips, pale hollows
    float inner = max(tri2 + 0.0015, -(cup - 0.0005));
    h = fPaint(h, max(inner, ear - 0.002), cream, 0.002);
    h = fPaint(h, etuft - 0.0006, mixMat(cream, white, 0.6), 0.0012);
    float earBack = max(min(max(cup + 0.0006, 0.010 - e.y), 0.036 - e.y), ear - 0.0025);
    h = fPaint(h, earBack, dark, 0.003);
    // dark muzzle sides by the nose
    h = fPaint(h, max(length(qa - vec3(0.005, -0.006, 0.073)) - 0.0045, -lowFace), mixMat(fur, dark, 0.35), 0.003);

    f = fBlendC2(f, h, 0.020);
    f = fPaint(f, max(lowFace, hd - 0.003), cream, 0.004);

    // eyeballs with a slit pupil
    Material eyeM = withPart(mEye(vec3(0.24, 0.11, 0.035)), 2.0);
    Material pupil = withPart(mEye(vec3(0.012, 0.010, 0.010)), 2.0);
    Field eye = F(sdEllipsoidApprox(le - vec3(0.0, 0.0, -0.0012), vec3(0.0068, 0.0041, 0.0054)), eyeM);
    eye = fPaint(eye, abs(le.x + 0.0006) - 0.0013, pupil, 0.0004);
    f = fUnion(f, eye);

    // nose leather with nostrils
    Material noseM = withPart(mWetNose(), 3.0);
    float nose = sdEllipsoidApprox(q - vec3(0.0, -0.0082, 0.0795), vec3(0.0064, 0.0047, 0.0056));
    nose = opSmoothIntersectionC2(nose, q.y + 0.0045, 0.003);
    f = fBlendHardC2(f, F(nose, noseM), 0.003);
    f = fCutSmooth(f, sdEllipsoidApprox(qa - vec3(0.0034, -0.0096, 0.0850), vec3(0.0019, 0.0013, 0.0030)), 0.0012);

    // claws
    Material clawM = withPart(mat(vec3(0.16, 0.13, 0.11), 0.35, 0.0), 4.0);
    f = fBlendHard(f, F(min(min(clawA, clawB), clawH), clawM), 0.0016);

    f.d *= 0.85;
    return f;
}

Field map(vec3 p) {
    float db = boulderD(p);
    Field f = F(db, withPart(mStone(vec3(0.45, 0.42, 0.37)), 5.0));
    Material mossM = withPart(mMoss(), 6.0);
    float th = mossThick(p);
    f = fUnion(f, F((db - th + 0.0012) * 0.8, mossM));

    Material shroom = withPart(mPorcelain(vec3(0.90, 0.84, 0.72)), 7.0);
    shroom.rough = 0.62; shroom.sss = 0.35;
    float sh = min(min(shelf(p, M1A, M1N, 1.35), shelf(p, M2A, M2N, 1.0)), shelf(p, M3A, M3N, 1.2));
    f = fBlendHard(f, F(sh, shroom), 0.003);

    Field fx = foxField(foxLocal(p));
    fx.d *= FS;
    f = fUnion(f, fx);
    return f;
}

void finish(vec3 p, Surf s, inout Material m) {
    vec3 fp = foxLocal(p);
    if (m.part == 1.0) {
        // grizzled, slightly darker back away from the head
        float back = smoothstep(Y0 + 0.055, Y0 + 0.095, fp.y) * smoothstep(0.055, 0.080, length(fp - HC));
        float g = smoothstep(0.45, 0.75, fbm3(p * 140.0 + 3.0));
        m.color = mix(m.color, m.color * vec3(0.78, 0.70, 0.66), back * (0.5 + 0.5 * g));
        float flank = smoothstep(Y0 + 0.020, Y0 + 0.050, fp.y) * (1.0 - back);
        m.color = mix(m.color, m.color * vec3(1.10, 1.06, 1.0), 0.6 * flank);
        float t = 0.6 * fbm3(p * 280.0) + 0.4 * fbm3(p * 760.0 + 9.1);
        t = smoothstep(0.25, 0.80, t);
        m.color *= mix(0.72, 1.12, t);
        mottle(m, p, 22.0, 0.10);
        m.color *= 1.0 - 0.28 * s.crease - 0.16 * s.occ;
    }
    if (m.part == 5.0) {
        m.color = mix(m.color, linearRGB(vec3(0.50, 0.45, 0.38)), smoothstep(0.35, 0.7, fbm3(p * 8.0 + 2.0)));
        m.color = mix(m.color, linearRGB(vec3(0.38, 0.38, 0.37)), 0.6 * smoothstep(0.45, 0.75, fbm3(p * 5.0 + 9.0)));
        mottle(m, p, 30.0, 0.22);
        mottle(m, p, 140.0, 0.14);
        float lz = smoothstep(0.50, 0.62, fbm3(p * 16.0 + 5.0));
        float l1 = lz * smoothstep(0.52, 0.60, fbm3(p * 160.0 + 3.0));
        m.color = mix(m.color, linearRGB(vec3(0.68, 0.72, 0.60)), 0.7 * l1);
        float l2 = smoothstep(0.70, 0.76, fbm3(p * 200.0 + 11.0)) * smoothstep(0.55, 0.65, fbm3(p * 12.0 + 1.0));
        m.color = mix(m.color, linearRGB(vec3(0.82, 0.62, 0.22)), 0.55 * l2);
        moss(m, s, p, 0.22);
        grime(m, s, p, vec3(0.10, 0.09, 0.07), 0.45);
        m.color *= mix(0.62, 1.0, smoothstep(0.0, 0.035, p.y));
    }
    if (m.part == 6.0) {
        float v = fbm3(p * 60.0 + 4.0);
        vec3 c = mix(vec3(0.15, 0.25, 0.06), vec3(0.42, 0.55, 0.13), smoothstep(0.30, 0.75, v));
        c = mix(c, vec3(0.30, 0.36, 0.10), 0.5 * smoothstep(0.5, 0.7, fbm3(p * 25.0 + 7.0)));
        c = mix(c, vec3(0.50, 0.40, 0.18), 0.5 * smoothstep(0.70, 0.78, fbm3(p * 140.0 + 1.0)));
        m.color = linearRGB(c) * mix(0.55, 1.05, saturate(s.n.y)) * (1.0 - 0.45 * s.occ);
    }
    if (m.part == 7.0) {
        float r = min(min(length(p - M1A) / 1.35, length(p - M2A)), length(p - M3A) / 1.2);
        float band = 0.5 + 0.5 * sin(r * 820.0);
        vec3 c = mix(vec3(0.93, 0.89, 0.80), vec3(0.76, 0.62, 0.45), 0.45 * band * smoothstep(0.004, 0.010, r) * (1.0 - smoothstep(0.018, 0.026, r)));
        c = mix(c, vec3(0.62, 0.47, 0.30), 0.6 * (1.0 - smoothstep(0.003, 0.012, r)));
        c = mix(c, vec3(0.95, 0.92, 0.85), saturate(-s.n.y * 1.5));
        m.color = linearRGB(c) * (1.0 - 0.35 * s.occ);
    }
    if (m.part == 3.0) mottle(m, p, 400.0, 0.2);
}

float bump(vec3 p, Material m) {
    vec3 fp = foxLocal(p);
    if (m.part == 1.0) {
        vec3 nose = HC + normalize(vec3(-0.55, -0.14, 0.83)) * 0.08;
        vec3 pr = fp - nose;
        vec3 qb = normalize(pr) * 0.10 + pr * 0.10;
        float body = 0.00045 * (0.6 * fbm3(qb * 650.0) + 0.4 * sdRidgeNoise(qb, 195.0))
                   + 0.0008 * (0.6 * fbm3(qb * 210.0 + 3.0) + 0.4 * sdRidgeNoise(qb + 3.0, 63.0));
        vec2 rc = fp.xz - vec2(-0.075, 0.040);
        vec3 qt = vec3(atan(rc.y, rc.x) * 0.012, fp.y, length(rc));   // strands run around the curl
        float tail = 0.00045 * (0.6 * fbm3(qt * 650.0) + 0.4 * sdRidgeNoise(qt, 195.0))
                   + 0.0008 * (0.6 * fbm3(qt * 210.0 + 3.0) + 0.4 * sdRidgeNoise(qt + 3.0, 63.0));
        float tailW = smoothstep(0.02, 0.0, min(length(fp - T1C) - 0.06, length(fp - T2B) - 0.06));
        return mix(body, tail, tailW);
    }
    if (m.part == 5.0) return 0.0012 * sdRidgeNoise(p, 22.0) + 0.0005 * fbm3(p * 70.0) + 0.00025 * fbm3(p * 170.0);
    if (m.part == 6.0) return 0.0007 * fbm3(p * 900.0) + 0.0006 * sdRidgeNoise(p, 320.0);
    if (m.part == 7.0) return bumpGrain(p, 1500.0, 0.00008);
    if (m.part == 3.0) return bumpGrain(p, 2600.0, 0.00004);
    return 0.0;
}
