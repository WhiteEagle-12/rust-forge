// Preview renderer: sphere tracing, studio softboxes, GGX, soft shadows, AO.
// Lighting design follows Keenan Crane's "Inigo the Dragon" renderer (CC0).
uniform vec2 uRes;
uniform vec3 uCam;
uniform vec3 uTarget;
uniform float uTanHalfFov;
uniform vec2 uJitter;
uniform int uMode;        // 0 beauty, 1 clay, 2 albedo, 3 normals, 4 steps, 5 parts, 6 slice
uniform int uFrame;
uniform int uGround;
uniform float uExposure;
uniform float uRelax;     // step scale, 1.0 for exact fields
uniform vec3 uSliceN;
uniform float uSliceO;
out vec4 fragColor;

vec3 gCenter;
vec2 boxInterval(vec3 ro, vec3 rd, vec3 lo, vec3 hi) {
    vec3 inv = 1.0 / rd, a = (lo - ro) * inv, b = (hi - ro) * inv;
    return vec2(max3(min(a, b)), min3(max(a, b)));
}
// status: 0 miss, 1 hit, 2 ran out of steps
float trace(vec3 ro, vec3 rd, float tmin, out int status, out float steps) {
    vec3 pad = vec3(0.01 * uScale);
    vec2 iv = boxInterval(ro, rd, BOUNDS_MIN - pad, BOUNDS_MAX + pad);
    status = 0; steps = 0.0;
    if (iv.x > iv.y || iv.y < 0.0) return -1.0;
    float t = max(max(iv.x, 1e-4), tmin), lastT = t, lastD = 1e3, pix = uTanHalfFov * 2.0 / uRes.y;
    for (int i = SDF_LOOP_START; i < 640; i++) {
        float d = mapD(ro + t * rd); steps = float(i);
        float eps = max(2e-5 * uScale, 0.35 * pix * t);
        if (d < eps) {
            if (d < 0.0 && lastD > 0.0) {
                float a = lastT, b = t;
                for (int j = SDF_LOOP_START; j < 8; j++) { float m = 0.5 * (a + b); if (mapD(ro + m * rd) > 0.0) a = m; else b = m; }
                t = 0.5 * (a + b);
            }
            status = 1; return t;
        }
        lastT = t; lastD = d; t += max(d * uRelax, 0.3 * eps);
        if (t > iv.y) return -1.0;
    }
    status = 2; return t;
}
float softShadow(vec3 ro, vec3 rd, float k) {
    float t = 0.004 * uScale, res = 1.0, end = 1.6 * uScale, ph = 1e20;
    for (int i = SDF_LOOP_START; i < 140; i++) {
        float h = mapD(ro + rd * t);
        if (h < 1e-5 * uScale) return 0.0;
        float y = h * h / (2.0 * ph), d = sqrt(max(h * h - y * y, 0.0));
        res = min(res, k * d / max(t - y, 1e-6));
        ph = h;
        t += clamp(h * uRelax, 0.0015 * uScale, 0.05 * uScale);
        if (t > end) break;
    }
    res = saturate(res);
    return res * res * (3.0 - 2.0 * res);
}
float ggxD(float nh, float a) { float a2 = a * a, f = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * f * f); }
float smithV(float nv, float nl, float a) { float a2 = a * a; return 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-6); }
vec3 fresnelS(float vh, vec3 f0) { float c = 1.0 - saturate(vh), c2 = c * c; return f0 + (vec3(1) - f0) * c2 * c2 * c; }
void basis(vec3 n, out vec3 x, out vec3 y) { x = safeNormalize(cross(abs(n.y) < 0.95 ? vec3(0, 1, 0) : vec3(0, 0, 1), n)); y = cross(n, x); }

// Studio: five softboxes on a dim room. The same panels light the diffuse term and appear in reflections.
const int PANELS = 5;
vec3 panelAxis(int i) { return normalize(i == 0 ? vec3(-0.70, 0.95, 1.05) : i == 1 ? vec3(0.95, 0.30, 0.70) : i == 2 ? vec3(0.70, 0.55, -1.20) : i == 3 ? vec3(-0.85, 0.45, -1.00) : vec3(0.05, 1.0, 0.10)); }
vec2 panelSize(int i) { return i == 0 ? vec2(0.40, 0.32) : i == 1 ? vec2(0.50, 0.35) : i == 2 ? vec2(0.127, 0.418) : i == 3 ? vec2(0.127, 0.418) : vec2(0.50, 0.30); }
// Radiance and size match the Cycles studio in blender_kit/studio.py (radiance = power / (4 * area)).
vec3 panelRadiance(int i) { return i == 0 ? 3.52 * vec3(1.0, 0.97, 0.93) : i == 1 ? 0.476 * vec3(0.93, 0.96, 1.0) : i == 2 ? 5.43 * vec3(0.92, 0.96, 1.0) : i == 3 ? 4.08 * vec3(1.0, 0.96, 0.91) : vec3(0.867); }
vec3 studio(vec3 w) {
    vec3 c = mix(vec3(0.10), vec3(0.05), smoothstep(-0.3, 0.3, w.y));      // floor bounce below, dim room above
    for (int i = SDF_LOOP_START; i < PANELS; i++) {
        vec3 ax = panelAxis(i), x, y; basis(ax, x, y);
        float f = dot(w, ax); if (f <= 0.0) continue;
        vec2 e = abs(vec2(dot(w, x), dot(w, y)) / f) / panelSize(i);
        c += panelRadiance(i) * (1.0 - smoothstep(0.90, 1.0, e.x)) * (1.0 - smoothstep(0.90, 1.0, e.y));
    }
    return c;
}
vec3 shadeBeauty(vec3 p, vec3 gn, vec3 n, vec3 v, Material m, float ao) {
    vec3 f0 = mix(vec3(0.04), m.color, m.metal), diffC = m.color * (1.0 - m.metal) * (1.0 - m.trans);
    vec3 room = mix(vec3(0.10), vec3(0.05), saturate(0.5 + 0.5 * n.y));
    vec3 col = diffC * room * ao;
    float a = max(m.rough * m.rough, 0.004);
    for (int i = SDF_LOOP_START; i < PANELS; i++) {
        vec3 l = panelAxis(i); vec2 sz = panelSize(i);
        float solid = 4.0 * sz.x * sz.y;
        float sh = (i == 1 || i == 4) ? mix(0.35, 1.0, ao) : softShadow(p + gn * 0.003 * uScale, l, i == 0 ? 7.0 : 10.0);
        float wrap = 0.25 * m.sss, nl = saturate((dot(n, l) + wrap) / (1.0 + wrap));
        col += diffC * panelRadiance(i) * solid * nl * sh / PI;
    }
    // Specular: GGX importance sampling of the studio.
    vec3 x, y; basis(n, x, y); float nv = max(dot(n, v), 0.001), a2 = a * a; vec3 spec = vec3(0);
    const int COUNT = 28;
    for (int i = SDF_LOOP_START; i < COUNT; i++) {
        float u1 = fract((float(i) + 0.5) * 0.61803398875 + float(uFrame) * 0.754877666), u2 = (float(i) + 0.5) / float(COUNT);
        float ct = sqrt((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)), st = sqrt(max(1.0 - ct * ct, 0.0));
        vec3 h = x * (st * cos(TAU * u1)) + y * (st * sin(TAU * u1)) + n * ct;
        float vh = max(dot(v, h), 0.0); vec3 l = 2.0 * vh * h - v; float nl = max(dot(n, l), 0.0);
        if (nl > 0.0 && vh > 0.0) spec += studio(l) * fresnelS(vh, f0) * (4.0 * smithV(nv, nl, a) * nl * vh / max(ct, 1e-5));
    }
    // Self reflection: the model blocks the studio along the mirror direction.
    vec3 r = reflect(-v, n);
    float vis = m.rough < 0.5 ? mix(softShadow(p + gn * 0.004 * uScale, r, 5.0), 1.0, smoothstep(0.2, 0.5, m.rough)) : 1.0;
    float specAO = clamp(pow(nv + ao, exp2(-16.0 * m.rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    col += spec / float(COUNT) * specAO * mix(0.12, 1.0, vis);
    col += m.color * m.emit;
    return col;
}
vec3 partColor(float id) { return 0.25 + 0.75 * vec3(fract(id * 0.618 + 0.11), fract(id * 0.371 + 0.57), fract(id * 0.839 + 0.31)); }
vec3 filmic(vec3 c) { return saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)); }

void main() {
    gCenter = 0.5 * (BOUNDS_MIN + BOUNDS_MAX);
    vec2 uv = (gl_FragCoord.xy + uJitter - 0.5 * uRes) / (0.5 * uRes.y);
    vec3 fw = normalize(uTarget - uCam), rt = normalize(cross(fw, vec3(0, 1, 0))), up = cross(rt, fw);
    vec3 ro = uCam, rd = normalize(fw + uTanHalfFov * (uv.x * rt + uv.y * up));
    if (uMode == 6) {       // slice of the distance field on a plane
        vec3 sx, sy; basis(uSliceN, sx, sy);
        vec3 p = gCenter + uSliceN * (uSliceO - dot(gCenter, uSliceN)) + 0.62 * uScale * (uv.x * sx + uv.y * sy);
        float d = mapD(p), rings = 0.5 + 0.5 * cos(d * TAU / (0.02 * uScale));
        vec3 c = mix(vec3(0.75, 0.30, 0.10), vec3(0.10, 0.30, 0.55), step(0.0, d)) * (0.4 + 0.6 * rings);
        c = mix(vec3(1), c, smoothstep(0.0, 0.0025 * uScale, abs(d)));
        fragColor = vec4(c, 1); return;
    }
    int status; float steps; float t = trace(ro, rd, 0.0, status, steps);
    float vg = 1.0 - 0.35 * dot(uv, uv) * 0.5;
    vec3 bg = (uMode == 0 ? vec3(0.105) : vec3(0.30)) * vg;
    vec3 col = bg; float alpha = 0.0;
    if (status != 0) {
        vec3 p = ro + rd * t; alpha = float(status);
        float pix = uTanHalfFov * 2.0 / uRes.y * t;
        vec3 gn = calcNormal(p, max(0.6 * pix, 1e-4 * uScale));
        if (uMode == 1) {
            float ao = calcAO(p, gn);
            float key = max(dot(gn, normalize(vec3(-0.5, 0.75, 0.6))), 0.0), fill = 0.5 + 0.5 * dot(gn, normalize(vec3(0.7, 0.2, 0.4))), rim = 0.5 + 0.5 * dot(gn, normalize(vec3(0.3, 0.4, -1.0)));
            fill *= fill; rim *= rim;      // half-Lambert: no hard line where a light ends on a smooth form
            col = vec3(0.62) * (0.16 + 0.80 * key * softShadow(p + gn * 0.003 * uScale, normalize(vec3(-0.5, 0.75, 0.6)), 8.0) + 0.22 * fill + 0.25 * rim) * mix(0.35, 1.0, ao);
        } else if (uMode == 3) col = gn * 0.5 + 0.5;
        else if (uMode == 4) col = mix(vec3(0.02, 0.12, 0.35), vec3(1, 0.12, 0.01), saturate(steps / 200.0));
        else {
            Surf s; Material m = surfaceMaterial(p, gn, s);
            if (uMode == 2) col = m.color;
            else if (uMode == 5) col = partColor(m.part) * (0.35 + 0.65 * max(dot(gn, normalize(vec3(-0.4, 0.8, 0.6))), 0.0));
            else {
                vec3 n = bumpNormal(p, gn, m, max(0.5 * pix, 5e-5 * uScale));
                col = shadeBeauty(p, gn, n, -rd, m, 1.0 - s.occ);
                if (m.trans > 0.5) {
                    // Look through the glass: walk to the far side of the pane, then trace what is behind it.
                    float tt = t + 0.002 * uScale; bool blocked = false; vec3 behind = bg;
                    for (int i = SDF_LOOP_START; i < 96; i++) {
                        Field g = map(ro + rd * tt);
                        if (g.d > 0.0) break;
                        if (g.m.trans < 0.5) { blocked = true; behind = g.m.color * 0.2; break; }
                        tt += max(-g.d, 0.0015 * uScale);
                    }
                    if (!blocked) {
                        int st2; float steps2; float t2 = trace(ro, rd, tt, st2, steps2);
                        if (st2 != 0) {
                            vec3 p2 = ro + rd * t2, g2 = calcNormal(p2, max(0.6 * pix, 1e-4 * uScale));
                            Surf s2; Material m2 = surfaceMaterial(p2, g2, s2);
                            behind = m2.trans > 0.5 ? bg : 0.22 * shadeBeauty(p2, g2, g2, -rd, m2, 1.0 - s2.occ);   // an enclosed interior gets little light, as in the Cycles studio
                        }
                    }
                    float fr = 0.04 + 0.96 * pow(1.0 - saturate(dot(n, -rd)), 5.0);
                    col += behind * mix(vec3(1), m.color, 0.6) * (1.0 - fr) * m.trans;
                }
            }
        }
    } else if (uGround == 1 && rd.y < -1e-4 && uMode <= 1) {
        float tg = (BOUNDS_MIN.y - ro.y) / rd.y; vec3 p = ro + rd * tg;
        float fade = exp(-dot(p.xz - gCenter.xz, p.xz - gCenter.xz) / (0.9 * uScale * uScale));
        float sh = softShadow(p + vec3(0, 0.002 * uScale, 0), panelAxis(0), 6.0);
        float contact = saturate(mapD(p + vec3(0, 0.01 * uScale, 0)) / (0.06 * uScale));
        vec3 floorC = (uMode == 0 ? bg : vec3(0.42)) * (0.30 + 0.70 * sh) * (0.45 + 0.55 * contact);
        col = mix(bg, floorC, fade);
    }
    if (uMode == 0) col = saturate(col * uExposure);      // same as the Standard view transform in the Cycles studio
    else if (uMode == 1) col = filmic(col * uExposure);
    if (uMode != 3 && uMode != 6) col = displayRGB(col);
    fragColor = vec4(col, alpha);
}
