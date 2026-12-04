// Shared surface evaluation: normal, edge/crease/occlusion, finish and bump hooks.
// Used by the preview renderer and by the mesh baker, so both show the same surface.
uniform float uScale;      // size of the model (length of the bounds diagonal)

float mapD(vec3 p) { return map(p).d; }

vec3 calcNormal(vec3 p, float e) {
    vec3 n = vec3(0);
    for (int i = SDF_LOOP_START; i < 4; i++) {
        vec3 k = 0.5773 * (2.0 * vec3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) - 1.0);
        n += k * mapD(p + k * e);
    }
    return safeNormalize(n);
}
// 1 = open, 0 = fully occluded. The field may be a scaled bound, so recover the local metric first.
float calcAO(vec3 p, vec3 n) {
    float ms = 0.002 * uScale;
    float metric = clamp(abs(mapD(p + n * ms) - mapD(p - n * ms)) / (2.0 * ms), 0.15, 1.5);
    float occ = 0.0, w = 1.0;
    for (int i = 1 + SDF_LOOP_START; i <= 5; i++) {
        float h = uScale * (0.006 + 0.016 * float(i));
        occ += w * max(h - mapD(p + n * h) / metric, 0.0) / h;
        w *= 0.72;
    }
    return clamp(1.0 - 0.62 * occ, 0.0, 1.0);
}
Surf calcSurf(vec3 p, vec3 n) {
    // Curvature from four samples in the tangent plane. Samples never go through the wall,
    // so thin shells do not read as edges.
    float h = 0.005 * uScale, d0 = mapD(p), sum = 0.0;
    vec3 x = safeNormalize(cross(abs(n.y) < 0.95 ? vec3(0, 1, 0) : vec3(0, 0, 1), n)), y = cross(n, x);
    float ms = 0.002 * uScale, metric = clamp(abs(mapD(p + n * ms) - mapD(p - n * ms)) / (2.0 * ms), 0.2, 1.5);
    for (int i = SDF_LOOP_START; i < 4; i++) {
        vec3 t = (i < 2 ? x : y) * ((i & 1) == 0 ? h : -h);
        sum += mapD(p + t);
    }
    float c = (sum - 4.0 * d0) / (h * metric);     // + on convex edges, - in creases
    return Surf(n, saturate(c * 1.3), saturate(-c * 1.3), 1.0 - calcAO(p, n));
}
Material surfaceMaterial(vec3 p, vec3 n, out Surf s) {
    Material m = map(p).m; float part = m.part;
    s = calcSurf(p, n);
#ifdef FORGE_HAS_FINISH
    finish(p, s, m);
#endif
    m.part = part;
    m.rough = clamp(m.rough, 0.02, 1.0); m.metal = saturate(m.metal); m.color = max(m.color, vec3(0));
    return m;
}
vec3 bumpNormal(vec3 p, vec3 n, Material m, float e) {
#ifdef FORGE_HAS_BUMP
    gBumpN = n;
    float h = bump(p, m);
    vec3 g = vec3(bump(p + vec3(e, 0, 0), m) - h, bump(p + vec3(0, e, 0), m) - h, bump(p + vec3(0, 0, e), m) - h) / e;
    return safeNormalize(n - (g - n * dot(n, g)));
#else
    return n;
#endif
}
