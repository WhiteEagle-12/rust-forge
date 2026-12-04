// Compute passes. FORGE_PASS selects one: 0 = distance grid, 1 = project points and bake the surface.
layout(local_size_x = 64) in;
uniform int uCount;
#if FORGE_PASS == 0
uniform vec3 uOrigin;
uniform vec3 uCell;
uniform ivec3 uDim;       // points along x, y and z in this slab
layout(std430, binding = 0) buffer Out { float dist[]; };
void main() {
    int i = int(gl_GlobalInvocationID.x); if (i >= uCount) return;
    ivec3 c = ivec3(i % uDim.x, (i / uDim.x) % uDim.y, i / (uDim.x * uDim.y));
    dist[i] = mapD(uOrigin + vec3(c) * uCell);
}
#else
uniform float uMaxMove;   // limit for the projection step
uniform float uEps;       // normal and bump sample distance
uniform int uProject;
layout(std430, binding = 0) buffer In { vec4 pin[]; };
layout(std430, binding = 1) buffer OutP { vec4 pout[]; };     // xyz position, w = part
layout(std430, binding = 2) buffer OutN { vec4 nout[]; };     // xyz shading normal (with bump), w = roughness
layout(std430, binding = 3) buffer OutC { vec4 cout[]; };     // rgb linear colour, a = metal
layout(std430, binding = 4) buffer OutM { vec4 mout[]; };     // sss, emit, trans, geometric-normal-vs-bump unused
layout(std430, binding = 5) buffer OutG { vec4 gout[]; };     // xyz geometric normal, w = residual distance
void main() {
    int i = int(gl_GlobalInvocationID.x); if (i >= uCount) return;
    vec3 p = pin[i].xyz;
    if (uProject == 1) {
        for (int k = SDF_LOOP_START; k < 6; k++) {
            float e = uEps, d = mapD(p);
            vec3 g = vec3(mapD(p + vec3(e, 0, 0)) - mapD(p - vec3(e, 0, 0)), mapD(p + vec3(0, e, 0)) - mapD(p - vec3(0, e, 0)), mapD(p + vec3(0, 0, e)) - mapD(p - vec3(0, 0, e))) / (2.0 * e);
            float g2 = max(dot(g, g), 0.04);
            vec3 s = -d * g / g2; float l = length(s);
            if (l > uMaxMove) s *= uMaxMove / l;
            p += s;
        }
    }
    vec3 gn = calcNormal(p, uEps);
    Surf s; Material m = surfaceMaterial(p, gn, s);
    vec3 n = bumpNormal(p, gn, m, uEps);
    pout[i] = vec4(p, m.part);
    nout[i] = vec4(n, m.rough);
    cout[i] = vec4(m.color, m.metal);
    mout[i] = vec4(m.sss, m.emit, m.trans, s.edge);
    gout[i] = vec4(gn, mapD(p));
}
#endif
