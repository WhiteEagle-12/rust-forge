// Antique standard-dress diving helmet (Mark V style). Y up, +Z front, metres.
// @part 1 bonnet
// @part 2 corselet
// @part 3 brass_fittings
// @part 4 glass
// @part 5 wing_nuts
// @part 6 maker_plate
// @part 7 brails
const vec3 BOUNDS_MIN = vec3(-0.232, -0.004, -0.245);
const vec3 BOUNDS_MAX = vec3( 0.232,  0.462,  0.235);

const vec3  HC  = vec3(0.0, 0.297, 0.0);   // bonnet sphere centre
const float HR  = 0.152;                   // bonnet sphere radius
const float SEAM_Y = 0.352;

// ---------------------------------------------------------------- corselet frame
float rimY(float x) { return 0.040 * sq(x / 0.204); }          // lower edge rises over the shoulders
float zStretch(float y) { return mix(1.25, 1.0, smoothstep(0.06, 0.155, y)); }

float corseletSolid(vec3 p) {
    vec2 pr[16];
    pr[0] = vec2(0.204, -0.010); pr[1] = vec2(0.204, 0.030); pr[2] = vec2(0.204, 0.055);
    pr[3] = vec2(0.193, 0.098);  pr[4] = vec2(0.162, 0.138); pr[5] = vec2(0.133, 0.156);
    pr[6] = vec2(0.120, 0.160);
    // lift the lower edge over the shoulders, keep the neck level
    float ly = p.y - rimY(p.x) * (1.0 - smoothstep(0.07, 0.15, p.y));
    vec3 q = vec3(p.x, ly, p.z * zStretch(p.y));
    return sdLatheSmooth(q, pr, 7) * 0.68;
}

// ---------------------------------------------------------------- maker plate lettering (3x5 bitmap)
const int TX0[13] = int[13](23407,2,31183,2,0,27501,11245,23402,23186,0,0,0,0);
const int TX1[13] = int[13](27502,29847,23402,29847,27501,14699,0,23533,31143,18727,24429,31143,29842);
const int TX2[13] = int[13](24429,11245,27565,23469,0,23402,0,0,11415,31695,23497,29391,0);
const float PX = 0.00105;                  // one font pixel
const vec2  PLATE_C = vec2(0.0, 0.098);

float textPix(int ix, int iy) {
    int line = iy / 7; int row = iy - line * 7;
    if (iy < 0 || line > 2 || row > 4) return 0.0;
    int n = line == 0 ? 9 : (line == 1 ? 13 : 12);
    int x0 = (13 - n) * 2;                 // centre the line on a 13-char grid
    int cx = ix - x0; if (cx < 0) return 0.0;
    int ch = cx / 4; int col = cx - ch * 4;
    if (ch >= n || col > 2) return 0.0;
    int g = line == 0 ? TX0[ch] : (line == 1 ? TX1[ch] : TX2[ch]);
    return float((g >> ((4 - row) * 3 + (2 - col))) & 1);
}
float textMask(vec3 p) {
    // grid: 13 chars * 4 px wide, 3 lines of 5 px with 2 px gaps; origin at top-left
    vec2 o = PLATE_C + vec2(-25.5 * PX, 9.5 * PX);
    vec2 g = vec2(p.x - o.x, o.y - p.y) / PX - 0.5;
    vec2 i = floor(g), f = g - i;
    int ix = int(i.x), iy = int(i.y);
    float a = textPix(ix, iy), b = textPix(ix + 1, iy), c = textPix(ix, iy + 1), d = textPix(ix + 1, iy + 1);
    float v = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    return smoothstep(0.3, 0.6, v);
}

// ---------------------------------------------------------------- helpers
float wingNut(vec3 w) {                    // stud axis +Y, sits on y = 0, wings along X
    float stud = sdThread(w - vec3(0, 0.007, 0), 0.0032, 0.0011, 0.0075);
    float washer = sdWasher(w, 0.0082, 0.003, 0.0013) - 0.0003;
    float hub = sdCappedCone(w - vec3(0, 0.0055, 0), 0.0042, 0.0068, 0.0052) - 0.0005;
    vec2 q = vec2(abs(w.x), w.y);
    float lobe = length(q - vec2(0.0115, 0.0105)) - 0.0058;
    float neck = sdBox2(q - vec2(0.006, 0.0058), vec2(0.0055, 0.0042));
    float wing = sdExtrusion(opSmoothUnion(lobe, neck, 0.004), w.z, 0.00135) - 0.0004;
    float nut = opSmoothUnion(hub, wing, 0.0015);
    return min(min(stud, washer), nut);
}

Field map(vec3 p) {
    Material cu1 = withPart(mCopper(), 1.0);
    Material cu2 = withPart(mCopper(), 2.0);
    Material br  = withPart(mBrass(), 3.0);
    Material gl  = withPart(mGlass(vec3(0.90, 0.95, 0.93)), 4.0);
    Material nutM = withPart(mBronze(), 5.0);
    Material plM = withPart(mBrass(), 6.0);
    Material brl = withPart(mBrass(), 7.0);

    vec3 TOPD = normalize(vec3(0.0, 0.80, 0.60));
    vec2 lp = vec2(length(p.xz), p.y);

    // ======================= corselet (breastplate)
    float dC = corseletSolid(p);
    float cors = max(dC, -(dC + 0.004));
    cors = max(cors, rimY(p.x) - p.y);
    cors = max(cors, -(lp.x - 0.119));
    Field f = F(cors, cu2);

    // brass collar band riveted round the neck flange
    float skirt = max(abs(dC - 0.0014) - 0.0012, max(0.128 - lp.x, 0.127 - p.y));
    f = fUnion(f, F(skirt - 0.0002, br));
    {
        vec2 u = p.xz; pModPolar(u, 18.0);
        float rv = length(vec3(u.x - 0.1615, p.y - 0.1380, u.y)) - 0.0034;
        f = fUnion(f, F(rv, br));
    }

    // neck rings: corselet flange + bonnet ring, an engraved joint between them
    float rings = min(sdRoundBox2(lp - vec2(0.1385, 0.1612), vec2(0.0165, 0.0107), 0.0025),
                      sdRoundBox2(lp - vec2(0.1370, 0.1860), vec2(0.0135, 0.0140), 0.0025));
    rings = max(rings, -(length(vec2(lp.x - 0.1515, p.y - 0.1722)) - 0.0018));
    rings = max(rings, -(lp.x - 0.1215));
    // interrupted-thread lugs on the corselet flange (6 short tabs)
    {
        vec2 u = p.xz; pModPolar(u, 6.0);
        float lug = sdRoundBox(vec3(u.x - 0.153, p.y - 0.1655, u.y), vec3(0.004, 0.0055, 0.016), 0.0015);
        rings = min(rings, lug);
    }
    f = fFillet(f, F(rings, br), 0.003);

    // safety lock at the back of the neck rings
    {
        vec3 s = p - vec3(0.0, 0.180, -0.150);
        float blk = sdRoundBox(s, vec3(0.011, 0.016, 0.006), 0.002);
        float pin = sdCylinder(s - vec3(0.0, 0.0, -0.007), 0.0032, 0.022);
        float knob = sdSphere(s - vec3(0.0, 0.024, -0.007), 0.0048);
        f = fFillet(f, F(min(blk, min(pin, knob)), br), 0.002);
    }

    // brails: four brass straps round the lower edge, slight gaps between them
    vec3 qs = vec3(p.x, p.y, p.z * 1.25);
    float rl = length(qs.xz), ang = atan(qs.z, qs.x);
    float yb = p.y - rimY(p.x) - 0.0125;
    float brail = sdRoundBox2(vec2(rl - 0.2063, yb), vec2(0.0028, 0.0125), 0.0016) * 0.74;
    float gap = (abs(mod(ang, 1.5707963) - 0.7853982) * rl - 0.0022) * 0.78;
    brail = max(brail, -gap);
    brail = opEngrave(brail, yb - 0.0085, 0.0006);
    brail = opEngrave(brail, yb + 0.0085, 0.0006);
    f = fUnion(f, F(brail, brl));

    // twelve studs with wing nuts, on the brails
    {
        float stepA = 0.5235988;
        float k0 = floor(ang / stepA + 0.5);
        float best = 1e9;
        for (int j = 0; j < 2; j++) {
            float k = k0 + (j == 0 ? 0.0 : (ang / stepA + 0.5 - k0 > 0.5 ? 1.0 : -1.0));
            float a = k * stepA;
            vec3 c = vec3(0.2088 * cos(a), 0.0, 0.2088 * sin(a) / 1.25);
            c.y = rimY(c.x) + 0.0125;
            vec3 n = normalize(vec3(cos(a), 0.0, sin(a) * 1.25));
            best = min(best, wingNut(aimY(p, c, n)));
        }
        f = fUnion(f, F(best, nutM));
    }

    // lanyard eyes: two at the front, two at the back
    {
        vec3 m = vec3(abs(p.x), p.y, abs(p.z));
        vec3 c = vec3(0.078, 0.096, 0.1515);
        vec3 n = normalize(vec3(0.078, 0.08, 0.205));
        vec3 w = aimY(m, c, n);
        float pad = sdRoundCylinder(w - vec3(0, -0.001, 0), 0.0135, 0.0025, 0.0015);
        float eye = sdTorus(vec3(w.y - 0.0125, w.x, w.z), vec2(0.0085, 0.0028));
        float post = sdCapsuleY(w - vec3(0, 0.004, 0), 0.003, 0.0042);
        f = fFillet(f, F(min(pad, post), br), 0.002);
        f = fUnion(f, F(eye, br));
    }

    // maker's plate on the chest, conformed to the corselet
    {
        float pl = max(abs(dC - 0.0016) - 0.0011, sdRoundBox2(p.xy - PLATE_C, vec2(0.038, 0.020), 0.005));
        pl = max(pl, 0.1 - p.z);
        pl = opEngrave(pl, sdRoundBox2(p.xy - PLATE_C, vec2(0.0345, 0.0165), 0.003), 0.0005);
        f = fUnion(f, F(pl, plM));
        vec2 r = vec2(abs(p.x), abs(p.y - PLATE_C.y)) - vec2(0.0335, 0.0);
        float rv = max(length(vec3(r, (dC - 0.0027) * 1.3)) - 0.0026, 0.1 - p.z);
        f = fUnion(f, F(rv, br));
    }

    // ======================= bonnet: spun copper sphere on a neck, hollow
    float sph = length(p - HC) - HR;
    float neck = sdCylinder(p - vec3(0, 0.232, 0), 0.1335, 0.032);
    float dB = opSmoothUnion(sph, neck, 0.03);
    float bon = max(dB, -(dB + 0.0035));
    bon = max(bon, -max(lp.x - 0.119, p.y - 0.25));
    bon = max(bon, 0.199 - p.y);
    // port holes
    vec3 fp = p - HC;                                   // front port frame: axis +Z
    float rhoF = length(fp.xy);
    bon = max(bon, -max(rhoF - 0.0655, 0.05 - fp.z));
    vec3 sp = vec3(abs(fp.x), fp.y, fp.z);              // side ports: axis +-X
    float rhoS = length(sp.yz);
    bon = max(bon, -max(rhoS - 0.0435, 0.05 - sp.x));
    vec3 tp = aimY(p, HC, TOPD);                        // top port: axis TOPD
    float rhoT = length(tp.xz);
    bon = max(bon, -max(rhoT - 0.0335, 0.05 - tp.y));
    // spun seam: lapped joint with a solder bead
    bon = opTongue(bon, p.y - SEAM_Y, 0.0005, 0.0016);
    bon = opEngrave(bon, p.y - SEAM_Y - 0.0022, 0.0006);
    f = fFillet(f, F(bon, cu1), 0.004);

    // ---- front faceplate: soldered collar, hinged window frame, glass
    {
        float collar = sdTube(vec3(fp.x, fp.z - 0.1435, fp.y), 0.080, 0.064, 0.0245);
        f = fFillet(f, F(collar, br), 0.007);
        float frame = sdRoundBox2(vec2(rhoF - 0.0765, fp.z - 0.1795), vec2(0.0125, 0.0100), 0.0035);
        frame = min(frame, sdTorus(vec3(fp.x, fp.z - 0.1885, fp.y), vec2(0.0645, 0.0040)));
        frame = opEngrave(frame, rhoF - 0.0875, 0.0008);
        frame = max(frame, -(rhoF - 0.0605));
        f = fUnion(f, F(frame, br));
        float glass = max(rhoF - 0.0645, abs(fp.z - 0.1800) - 0.0045);
        f = fUnion(f, F(glass, gl));
        // screws round the frame
        vec2 u = fp.xy; pModPolar(u, 10.0);
        float sc = sdScrewHead(vec3(u.x - 0.0800, fp.z - 0.1888, u.y), 0.0036, 0.0016, 1);
        f = fUnion(f, F(sc, nutM));
        // hinge on +X
        vec3 h = fp - vec3(0.094, 0.0, 0.176);
        float knuck = sdCylinder(h, 0.0072, 0.024);
        knuck = opEngrave(knuck, h.y - 0.008, 0.0012);
        knuck = opEngrave(knuck, h.y + 0.008, 0.0012);
        float pinH = sdCylinder(h, 0.0030, 0.0275);
        float leaf = sdRoundBox(h - vec3(-0.010, 0.0, 0.002), vec3(0.010, 0.020, 0.0045), 0.0015);
        float leafC = sdRoundBox(h - vec3(-0.008, 0.0, -0.016), vec3(0.009, 0.022, 0.012), 0.002);
        f = fUnion(f, F(min(min(knuck, pinH), min(leaf, leafC)), br));
        // latch on -X: lug, swing bolt and wing nut
        vec3 l = fp - vec3(-0.094, 0.0, 0.176);
        float lug = sdRoundBox(l - vec3(0.008, 0.0, 0.002), vec3(0.011, 0.012, 0.0045), 0.0015);
        float lugC = sdRoundBox(l - vec3(0.006, 0.0, -0.016), vec3(0.009, 0.013, 0.012), 0.002);
        f = fUnion(f, F(min(lug, lugC), br));
        f = fUnion(f, F(wingNut(vec3(l.x - 0.002, l.z - 0.0065, -l.y)), nutM));
    }

    // ---- side ports: collar, glass, guard ring with three bars
    {
        vec3 s = vec3(sp.y, sp.x, sp.z);                // axis to +Y
        float collar = sdTube(s - vec3(0, 0.1465, 0), 0.057, 0.042, 0.0185);
        collar = min(collar, sdRoundBox2(vec2(rhoS - 0.0545, sp.x - 0.1610), vec2(0.0075, 0.0045), 0.002));
        collar = max(collar, -(rhoS - 0.0420));
        f = fFillet(f, F(collar, br), 0.006);
        float glass = max(rhoS - 0.0430, abs(sp.x - 0.1555) - 0.0040);
        f = fUnion(f, F(glass, gl));
        float ring = sdTorus(s - vec3(0, 0.1745, 0), vec2(0.0500, 0.0034));
        vec2 u = s.xz; pModPolar(u, 4.0);
        float post = sdCylinder(vec3(u.x - 0.050, s.y - 0.1695, u.y), 0.0030, 0.0055);
        float zb = sp.z; float cell = clamp(floor(zb / 0.0185 + 0.5), -1.0, 1.0); zb -= cell * 0.0185;
        float L = sqrt(max(0.0500 * 0.0500 - sq(cell * 0.0185), 0.0));
        float bow = 0.0035 * (1.0 - sq(clamp(sp.y / L, -1.0, 1.0)));
        float bar = sdCapsule(vec3(sp.x - 0.1750 - bow, sp.y, zb), vec3(0, -L, 0), vec3(0, L, 0), 0.0032);
        f = fUnion(f, F(min(min(ring, post), bar), br));
        vec2 v = s.xz; pModPolar(v, 8.0);
        float rv = sdRivet(vec3(v.x - 0.0545, s.y - 0.1655, v.y), 0.0019);
        f = fUnion(f, F(rv, nutM));
    }

    // ---- top port
    {
        float collar = sdTube(tp - vec3(0, 0.1440, 0), 0.046, 0.032, 0.0190);
        collar = min(collar, sdRoundBox2(vec2(rhoT - 0.0435, tp.y - 0.1595), vec2(0.0065, 0.0040), 0.0018));
        collar = max(collar, -(rhoT - 0.0320));
        f = fFillet(f, F(collar, br), 0.006);
        float glass = max(rhoT - 0.0330, abs(tp.y - 0.1550) - 0.0038);
        f = fUnion(f, F(glass, gl));
        float ring = sdTorus(tp - vec3(0, 0.1725, 0), vec2(0.0400, 0.0031));
        vec2 u = tp.xz; pModPolar(u, 4.0);
        float post = sdCylinder(vec3(u.x - 0.040, tp.y - 0.1680, u.y), 0.0028, 0.0050);
        float xb = tp.x; float cell = clamp(floor(xb / 0.016 + 0.5), -1.0, 1.0); xb -= cell * 0.016;
        float L = sqrt(max(0.040 * 0.040 - sq(cell * 0.016), 0.0));
        float bow = 0.003 * (1.0 - sq(clamp(tp.z / L, -1.0, 1.0)));
        float bar = sdCapsule(vec3(xb, tp.y - 0.1730 - bow, tp.z), vec3(0, 0, -L), vec3(0, 0, L), 0.0029);
        f = fUnion(f, F(min(min(ring, post), bar), br));
    }

    // ---- air inlet (diver's right) and communication elbow (diver's left) at the back
    for (int e = 0; e < 2; e++) {
        float sx = e == 0 ? -1.0 : 1.0;
        vec3 d = normalize(vec3(0.42 * sx, 0.17, -0.86));
        vec3 tE = normalize(vec3(0.15 * sx, -1.0, -0.45));
        float pr = e == 0 ? 0.0125 : 0.0105;
        vec3 w = aimY(p, HC, d);
        float boss = sdRoundCylinder(w - vec3(0, 0.150, 0), 0.0240, 0.012, 0.003);
        float nut = sdHexPrism(w - vec3(0, 0.1685, 0), 0.0185, 0.0065) - 0.0008;
        f = fFillet(f, F(min(boss, nut), br), 0.005);
        vec3 a = HC + d * 0.170, K = HC + d * 0.212, z = K + tE * 0.042;
        float tube = sdPipe(p, a, mix(a, K, 0.55), mix(z, K, 0.55), z, pr);
        f = fFillet(f, F(tube, br), 0.002);
        vec3 c = aimY(p, z, tE);
        float coup;
        if (e == 0) {
            coup = sdHexPrism(c - vec3(0, 0.010, 0), 0.0190, 0.010) - 0.0008;
        } else {
            coup = sdKnurl(c - vec3(0, 0.009, 0), 0.0165, 0.009, 28.0, 0.0008);
        }
        float thr = sdThread(c - vec3(0, 0.025, 0), pr + 0.0015, 0.0022, 0.0085);
        f = fUnion(f, F(min(coup, thr), br));
    }

    // ---- exhaust valve with hand wheel (diver's left, low on the side)
    {
        vec3 d = normalize(vec3(0.78, -0.30, 0.55));
        vec3 w = aimY(p, HC, d);
        float body = sdRoundCylinder(w - vec3(0, 0.160, 0), 0.0185, 0.022, 0.003);
        body = opEngrave(body, w.y - 0.168, 0.0009);
        body = opEngrave(body, w.y - 0.174, 0.0009);
        float cap = sdRoundCylinder(w - vec3(0, 0.1855, 0), 0.0210, 0.0045, 0.0018);
        float port = sdCylinder(vec3(w.x, w.z + 0.016, w.y - 0.158), 0.006, 0.010);
        body = max(body, -(length(vec2(w.x, w.y - 0.158)) - 0.0035));
        f = fFillet(f, F(min(min(body, cap), port), br), 0.005);
        float stem = sdCylinder(w - vec3(0, 0.196, 0), 0.0040, 0.008);
        float hub = sdRoundCylinder(w - vec3(0, 0.205, 0), 0.0072, 0.0045, 0.0015);
        float rim = sdTorus(w - vec3(0, 0.205, 0), vec2(0.0245, 0.0036));
        vec2 u = w.xz; pModPolar(u, 5.0);
        float spoke = sdCapsule(vec3(u.x, w.y - 0.205, u.y), vec3(0.006, 0, 0), vec3(0.023, 0, 0), 0.0024);
        f = fUnion(f, F(min(min(stem, hub), min(rim, spoke)), br));
    }

    // ---- spit cock at the front (diver's right, below the faceplate)
    {
        vec3 d = normalize(vec3(-0.60, -0.30, 0.74));
        vec3 w = aimY(p, HC, d);
        float base = sdHexPrism(w - vec3(0, 0.1535, 0), 0.0105, 0.0045) - 0.0006;
        float body = sdRoundCylinder(w - vec3(0, 0.166, 0), 0.0072, 0.010, 0.0015);
        float plug = sdRoundCylinder(vec3(w.x, w.z, w.y - 0.170), 0.0060, 0.010, 0.0015);
        float spout = sdRoundCylinder(w - vec3(0, 0.178, 0), 0.0050, 0.0055, 0.0012);
        spout = max(spout, -sdCylinder(w - vec3(0, 0.186, 0), 0.0022, 0.004));
        float lever = sdRoundBox(w - vec3(0.0, 0.170, 0.019), vec3(0.0026, 0.0030, 0.012), 0.0012);
        f = fFillet(f, F(min(base, body), br), 0.004);
        f = fUnion(f, F(min(min(plug, spout), lever), br));
    }

    return f;
}

void finish(vec3 p, Surf s, inout Material m) {
    if (m.trans > 0.5) return;
    if (m.part == 1.0 || m.part == 2.0) {
        // aged copper: dark brown tarnish, bright copper where hands and straps rubbed
        float t = fbm3(p * 9.0) * 0.6 + fbm3(p * 35.0) * 0.4;
        m.color = mix(linearRGB(vec3(0.62, 0.33, 0.21)), linearRGB(vec3(0.33, 0.17, 0.10)), smoothstep(0.30, 0.70, t));
        m.rough = mix(0.30, 0.52, t);
        mottle(m, p, 24.0, 0.22);
        if (m.part == 1.0) {
            float sd = abs(p.y - SEAM_Y) - 0.0025;
            float solder = 1.0 - smoothstep(0.0, 0.0012, sd + 0.0006 * fbm3(p * 400.0));
            m.color = mix(m.color, linearRGB(vec3(0.36, 0.35, 0.33)), solder * 0.9);
            m.rough = mix(m.rough, 0.7, solder);
        }
        // solder fillets where copper meets brass
        m.color = mix(m.color, linearRGB(vec3(0.48, 0.46, 0.42)), 0.55 * smoothstep(0.3, 0.8, s.crease));
        Material bare = mat(vec3(0.95, 0.58, 0.42), 0.18, 1.0);
        wearEdges(m, s, p, bare, 0.50);
        patina(m, s, p, 0.42);
        grime(m, s, p, vec3(0.08, 0.05, 0.03), 0.55);
    } else {
        float t = fbm3(p * 14.0) * 0.6 + fbm3(p * 50.0) * 0.4;
        vec3 base = m.part == 5.0 ? vec3(0.52, 0.38, 0.20) : vec3(0.68, 0.52, 0.26);
        m.color = mix(linearRGB(base), linearRGB(base * vec3(0.62, 0.58, 0.52)), smoothstep(0.4, 0.8, t));
        m.rough = mix(0.30, 0.48, t);
        mottle(m, p, 40.0, 0.18);
        if (m.part == 6.0) {
            float tx = textMask(p);
            m.color = mix(m.color * 0.45, linearRGB(vec3(0.88, 0.72, 0.40)), tx);
            m.rough = mix(0.6, 0.22, tx);
        }
        Material bare = mat(vec3(0.93, 0.78, 0.46), 0.16, 1.0);
        wearEdges(m, s, p, bare, m.part == 7.0 ? 0.6 : 0.5);
        patina(m, s, p, m.part == 7.0 ? 0.45 : 0.36);
        grime(m, s, p, vec3(0.07, 0.05, 0.03), 0.6);
    }
}

float bump(vec3 p, Material m) {
    if (m.part == 1.0 || m.part == 2.0) return bumpHammered(p, 0.035, 0.00004) + bumpGrain(p, 220.0, 0.00003);
    if (m.part == 6.0) return 0.00032 * textMask(p);
    if (m.part == 4.0) return 0.0;
    return bumpGrain(p, 500.0, 0.000012);
}
