// From "Inigo the Dragon" by Keenan Crane, 2026 (CC0 1.0). Primitives, CSG, noise and cell patterns.
// Reusable analytic SDF / distance-bound library. Units are world-space units.
// Exactness is stated per primitive; nonlinear deformation is the caller's job.
#ifndef DRAGON_SDF_LIBRARY
#define DRAGON_SDF_LIBRARY
// Desktop/headless renders use constant loops. GPU browser builds override
// this with min(0,uFrame), preventing enormous unrolled dynamic-LOD shaders.
// The harness and ShaderToy supply nonnegative frame numbers, so it equals 0.
#ifndef SDF_LOOP_START
#define SDF_LOOP_START 0
#endif
const float PI = 3.141592653589793;
const float TAU = 6.283185307179586;
float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec3 saturate(vec3 x) { return clamp(x, vec3(0), vec3(1)); }
float sq(float x) { return x*x; }
float max3(vec3 v) { return max(v.x,max(v.y,v.z)); }
float min3(vec3 v) { return min(v.x,min(v.y,v.z)); }
vec3 safeNormalize(vec3 v) {
    float l2=dot(v,v);return l2>1e-16?v*inversesqrt(l2):vec3(0,1,0);
}
float safeAtan(float y,float x) { return abs(x)+abs(y)>1e-10?atan(y,x):0.0; }
mat2 rotate2(float a) { float s=sin(a),c=cos(a); return mat2(c,s,-s,c); }
vec3 linearRGB(vec3 c) { return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c)); }
vec3 displayRGB(vec3 c) { return mix(12.92*c,1.055*pow(max(c,vec3(0)),vec3(1.0/2.4))-.055,step(vec3(.0031308),c)); }

float sdSphere(vec3 p, float r) { return length(p)-r; }
float sdPlane(vec3 p, vec3 unitNormal, float offset) { return dot(p,unitNormal)+offset; }
float sdBox(vec3 p, vec3 halfSize) {
    vec3 q=abs(p)-halfSize;
    return length(max(q,vec3(0)))+min(max3(q),0.0);
}
float sdRoundBox(vec3 p, vec3 halfSize, float radius) { return sdBox(p,halfSize)-radius; }
float sdBox2(vec2 p,vec2 halfSize) {
    vec2 q=abs(p)-halfSize;
    return length(max(q,vec2(0)))+min(max(q.x,q.y),0.0);
}
float sdRoundBox2(vec2 p,vec2 halfSize,float radius) { return sdBox2(p,halfSize)-radius; }
float sdCapsule(vec3 p, vec3 a, vec3 b, float r) {
    vec3 v=b-a; float t=clamp(dot(p-a,v)/max(dot(v,v),1e-12),0.0,1.0);
    return length(p-a-t*v)-r;
}
float sdCylinder(vec3 p, float radius, float halfHeight) {
    vec2 d=abs(vec2(length(p.xz),p.y))-vec2(radius,halfHeight);
    return length(max(d,vec2(0)))+min(max(d.x,d.y),0.0);
}
float sdTorus(vec3 p, vec2 radii) { return length(vec2(length(p.xz)-radii.x,p.y))-radii.y; }

// Conservative, globally 1-Lipschitz ellipsoid field, not exact Euclidean distance.
// The radial sphere lower bound improves far-field stepping without changing zeros.
float sdEllipsoidBound(vec3 p, vec3 r) {
    return max(min3(r)*(length(p/r)-1.0),length(p)-max3(r));
}
// Quilez-style local distance approximation. Fast and accurate near regular points,
// but NOT a certified distance bound. Useful for sculpting: its near-surface
// gradients blend more evenly than the conservative ellipsoid bound.
float sdEllipsoidApprox(vec3 p, vec3 r) {
    float k0=length(p/r),k1=length(p/(r*r));
    return k1<1e-7?-min3(r):k0*(k0-1.0)/k1;
}
float sdEllipsoid(vec3 p, vec3 r) { return sdEllipsoidBound(p,r); }

// Near-boundary distance approximation to an ellipse, with a finite center.
// Nonlinear warps of its input require their own tracing allowance.
float sdEllipseApprox(vec2 p,vec2 r) {
    float k0=length(p/r),k1=length(p/(r*r));
    return k1<1e-7?-min(r.x,r.y):k0*(k0-1.0)/k1;
}

// Exact distance to the convex hull of two spheres (requires |r0-r1|<|b-a|).
// This is a round cone, unlike a projection followed by a linearly varying radius.
float sdRoundCone(vec3 p, vec3 a, vec3 b, float r0, float r1) {
    vec3 ba=b-a,pa=p-a;
    float l2=dot(ba,ba),rr=r0-r1,a2=l2-rr*rr,il2=1.0/l2;
    float y=dot(pa,ba),z=y-l2;
    vec3 xx=pa*l2-ba*y;
    float x2=dot(xx,xx),y2=y*y*l2,z2=z*z*l2;
    float k=sign(rr)*rr*rr*x2;
    if(sign(z)*a2*z2>k) return sqrt(x2+z2)*il2-r1;
    if(sign(y)*a2*y2<k) return sqrt(x2+y2)*il2-r0;
    return (sqrt(max(x2*a2*il2,0.0))+y*rr)*il2-r0;
}
float sdExtrusion(float planarDistance,float z,float halfThickness) {
    vec2 w=vec2(planarDistance,abs(z)-halfThickness);
    return length(max(w,vec2(0)))+min(max(w.x,w.y),0.0);
}
float sdSegment2(vec2 p,vec2 a,vec2 b) {
    vec2 v=b-a; return length(p-a-v*clamp(dot(p-a,v)/max(dot(v,v),1e-12),0.0,1.0));
}
// Exact signed distance to a simple planar polygon, up to 32 vertices.
float sdPolygon2(vec2 p,vec2 vertices[32],int count) {
    float d2=1e10; bool inside=false;
    int j=count-1;
    for(int i=SDF_LOOP_START;i<32;i++) {
        if(i>=count) break;
        vec2 a=vertices[i],b=vertices[j],v=b-a,w=p-a;
        vec2 q=w-v*clamp(dot(w,v)/max(dot(v,v),1e-12),0.0,1.0);
        d2=min(d2,dot(q,q));
        if((a.y>p.y)!=(b.y>p.y)) {
            float ix=a.x+(p.y-a.y)*(b.x-a.x)/(b.y-a.y);
            if(p.x<ix) inside=!inside;
        }
        j=i;
    }
    return (inside?-1.0:1.0)*sqrt(d2);
}
// Rounded seed with a pointed -Y end and a broad, smooth +Y end.
// Continuous cubic outline: closest-chord initialization followed by Newton
// refinement removes polygon facets from the cavity normals. The mirrored
// curve is convex, so its outward tangent normal also supplies the sign.
// This is a numerical distance approximation; radii must be positive.
float sdSeed2(vec2 p,vec2 radii) {
    p.x=abs(p.x);
    vec2 a=vec2(0,-1)*radii,b=vec2(.65,-.40)*radii;
    vec2 c=vec2(1.90,1)*radii,d=vec2(0,1)*radii;
    vec2 c1=3.0*(b-a),c2=3.0*(c-2.0*b+a),c3=d-3.0*c+3.0*b-a;
    float t=0.0,best=1e10;vec2 prev=a;
    for(int i=SDF_LOOP_START;i<8;i++) {
        float end=float(i+1)/8.0;
        vec2 next=a+end*(c1+end*(c2+end*c3)),v=next-prev;
        float u=clamp(dot(p-prev,v)/dot(v,v),0.0,1.0);
        vec2 delta=p-prev-u*v;float dist2=dot(delta,delta);
        if(dist2<best){best=dist2;t=(float(i)+u)/8.0;}
        prev=next;
    }
    for(int i=SDF_LOOP_START;i<6;i++) {
        vec2 delta=a+t*(c1+t*(c2+t*c3))-p;
        vec2 velocity=c1+t*(2.0*c2+3.0*t*c3);
        vec2 acceleration=2.0*c2+6.0*t*c3;
        float curvature=dot(velocity,velocity)+dot(delta,acceleration);
        t=clamp(t-clamp(dot(delta,velocity)/max(curvature,1e-8),-.10,.10),0.0,1.0);
    }
    vec2 delta=p-(a+t*(c1+t*(c2+t*c3)));
    vec2 velocity=c1+t*(2.0*c2+3.0*t*c3);
    return length(delta)*(dot(delta,vec2(velocity.y,-velocity.x))<0.0?-1.0:1.0);
}
// Rounded, swept shark-fin profile. Local X is lateral thickness, Y is the
// direction along the root, and Z points out from the supporting surface.
// Curved leading/trailing edges are sampled cubic outlines, not round cones.
// Lenticular cross-sections give the faces a convex volume. The rootThickness /
// height ratio must stay <= .30. A smooth tapered ellipse supplies the face
// curvature, avoiding polygon-distance medial ridges across the broad face.
// The return uses a 1.65 allowance for its deformation; this is a distance bound
// approximation rather than an exact Euclidean SDF.
float sdRoundedFin(vec3 p,float rootLength,float height,float rootThickness,float sweep,float rounding) {
    vec2 v[32];
    for(int i=SDF_LOOP_START;i<=12;i++) {
        float t=float(i)/12.0,s=1.0-t;
        vec2 c=s*s*s*vec2(-.53,-.10)+3.0*s*s*t*vec2(-.57,.53)
            +3.0*s*t*t*vec2(sweep-.29,1.02)+t*t*t*vec2(sweep,1.0);
        v[i]=c*vec2(rootLength,height);
    }
    for(int i=1+SDF_LOOP_START;i<=12;i++) {
        float t=float(i)/12.0,s=1.0-t;
        vec2 c=s*s*s*vec2(sweep,1.0)+3.0*s*s*t*vec2(sweep+.11,.93)
            +3.0*s*t*t*vec2(.23,.22)+t*t*t*vec2(.53,-.10);
        v[12+i]=c*vec2(rootLength,height);
    }
    v[25]=vec2(0,-.13*height);
    float planar=sdPolygon2(p.yz,v,26);
    float t=saturate(p.z/height);
    float thickness=rootThickness*(1.0-.78*t);
    float width=.57*rootLength*(1.0-.65*t);
    float center=rootLength*sweep*pow(t,1.6);
    float ellipse=(length(vec2(p.x/thickness,(p.y-center)/width))-1.0)*min(thickness,width);
    float k=max(rounding*.8,1e-5),h=max(1.0-abs(planar-ellipse)/k,0.0);
    float lens=max(planar,ellipse)+k*h*h*h/6.0;
    return (lens-rounding)/1.65;
}
float sdHexagon2(vec2 p,float apothem) {
    p=abs(p); const vec3 k=vec3(-.866025403784,.5,.57735026919);
    p-=2.0*min(dot(k.xy,p),0.0)*k.xy;
    p-=vec2(clamp(p.x,-k.z*apothem,k.z*apothem),apothem);
    return length(p)*sign(p.y);
}
vec3 cubicBezier(vec3 a,vec3 b,vec3 c,vec3 d,float t) {
    float s=1.0-t; return s*s*s*a+3.0*s*s*t*b+3.0*s*t*t*c+t*t*t*d;
}
vec3 cubicTangent(vec3 a,vec3 b,vec3 c,vec3 d,float t) {
    float s=1.0-t; return normalize(3.0*s*s*(b-a)+6.0*s*t*(c-b)+3.0*t*t*(d-c));
}
struct CurveHit { float d; float t; vec3 center; vec3 tangent; };
// A finite union of exact rounded-cone segments approximates the sweep.
// The returned t/center/tangent provide a procedural material frame.
CurveHit sdBezierSweep(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1,int segments) {
    CurveHit h=CurveHit(1e5,0.0,a,normalize(b-a)); vec3 prev=a;
    for(int i=SDF_LOOP_START;i<24;i++) {
        if(i>=segments) break;
        float t0=float(i)/float(segments),t1=float(i+1)/float(segments);
        vec3 next=cubicBezier(a,b,c,d,t1),v=next-prev;
        float rr0=mix(r0,r1,t0),rr1=mix(r0,r1,t1);
        float ds=sdRoundCone(p,prev,next,rr0,rr1);
        if(ds<h.d) {
            float u=clamp(dot(p-prev,v)/dot(v,v),0.0,1.0);
            h=CurveHit(ds,mix(t0,t1,u),mix(prev,next,u),normalize(v));
        }
        prev=next;
    }
    return h;
}
// Smooth cubic tube with a linear radius profile. The segmented sweep supplies
// a robust initial guess; Newton refinement minimizes length(p-C(t))-r(t).
// This is a modeling distance approximation, not a certified distance bound.
// easeRadius=0: linear taper; =1: a C2 quintic radius transition. radiusStart
// delays that transition, preserving a uniform opening or lip along a curve.
CurveHit sdCubicTubeProfile(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1,float easeRadius,float radiusStart) {
    // Every candidate t gives an upper bound on the true distance, so keep the lowest one seen.
    // Plain Newton can climb toward a maximum where the curvature term is negative, which
    // turned inside points into outside points and tore exported meshes.
    CurveHit h=sdBezierSweep(p,a,b,c,d,r0,r1,12);float t=h.t;
    float span=max(1.0-radiusStart,.001);
    float bestT=t,bestF=1e9;
    for(int i=SDF_LOOP_START;i<7;i++) {
        float s=1.0-t;vec3 center=cubicBezier(a,b,c,d,t),delta=center-p;
        float u=saturate((t-radiusStart)/span);
        float f=length(delta)-mix(r0,r1,mix(t,u*u*u*(u*(6.0*u-15.0)+10.0),easeRadius));
        if(f<bestF){bestF=f;bestT=t;}
        if(i==6) break;
        vec3 velocity=3.0*(s*s*(b-a)+2.0*s*t*(c-b)+t*t*(d-c));
        vec3 acceleration=6.0*(s*(c-2.0*b+a)+t*(d-2.0*c+b));
        float len=max(length(delta),1e-5),dv=dot(delta,velocity);
        float dr=(r1-r0)*mix(1.0,30.0*u*u*sq(u-1.0)/span,easeRadius);
        float ddr=(r1-r0)*60.0*u*(u-1.0)*(2.0*u-1.0)*easeRadius/(span*span);
        float gradient=dv/len-dr;
        float curvature=(dot(velocity,velocity)+dot(delta,acceleration))/len-dv*dv/(len*len*len)-ddr;
        // Negative curvature: Newton points uphill, so step down the gradient instead.
        float step=curvature>1e-3?gradient/curvature:sign(gradient)*0.02;
        t=clamp(t-clamp(step,-.10,.10),0.0,1.0);
    }
    t=bestT;
    h.center=cubicBezier(a,b,c,d,t);h.t=t;h.tangent=cubicTangent(a,b,c,d,t);
    h.d=bestF;return h;
}
CurveHit sdCubicTube(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1) {
    return sdCubicTubeProfile(p,a,b,c,d,r0,r1,0.0,0.0);
}
CurveHit sdEasedCubicTube(vec3 p,vec3 a,vec3 b,vec3 c,vec3 d,float r0,float r1) {
    return sdCubicTubeProfile(p,a,b,c,d,r0,r1,1.0,0.0);
}

float opUnion(float a,float b) { return min(a,b); }
float opIntersection(float a,float b) { return max(a,b); }
float opSubtract(float object,float cutter) { return max(object,-cutter); }
float opSmoothUnion(float a,float b,float k) {
    float h=saturate(.5+.5*(b-a)/k); return mix(b,a,h)-k*h*(1.0-h);
}
float opSmoothIntersection(float a,float b,float k) { return -opSmoothUnion(-a,-b,k); }
float opSmoothSubtract(float object,float cutter,float k) { return opSmoothIntersection(object,-cutter,k); }
// Compact cubic blend. Value and its first TWO derivatives match min outside
// the blend band. k is the full transition width, not the fillet radius.
float opSmoothUnionC2(float a,float b,float k) {
    float h=max(1.0-abs(a-b)/k,0.0);
    return min(a,b)-k*h*h*h/6.0;
}
// Derivative weight of operand A in the cubic smooth union. Reuse this
// continuous weight for auxiliary texture coordinates or anatomical masks;
// Material.id is categorical and must never be used as a blend factor.
float opSmoothUnionWeightC2(float a,float b,float k) {
    float h=max(1.0-abs(a-b)/k,0.0);
    return a<b?1.0-.5*h*h:.5*h*h;
}
float opSmoothIntersectionC2(float a,float b,float k) { return -opSmoothUnionC2(-a,-b,k); }
float opSmoothSubtractC2(float a,float b,float k) { return opSmoothIntersectionC2(a,-b,k); }
float opShell(float d,float thickness) { return abs(d)-thickness; }
float opRound(float d,float r) { return d-r; }
vec3 repeat3(vec3 p,vec3 period) { return mod(p+.5*period,period)-.5*period; }
vec3 repeatLimited3(vec3 p,vec3 period,vec3 repetitions) { return p-period*clamp(round(p/period),-repetitions,repetitions); }
// Integral_0^t 1/r(s) ds for a linear positive radius profile. Multiplying by
// arc length / angular pitch keeps repeated scales proportional as a tube
// tapers. The constant-radius limit is handled without cancellation.
float radiusWeightedCoordinate(float t,float r0,float r1) {
    float dr=r1-r0;
    return abs(dr)<1e-6?t/r0:log(max(mix(r0,r1,t),1e-6)/r0)/dr;
}

float hash13(vec3 p) { p=fract(p*.1031); p+=dot(p,p.yzx+33.33); return fract((p.x+p.y)*p.z); }
// Repeating solid cellular texture. Return (soft crown, F2-F1, cell value).
// 3D cells avoid UV poles or stretched finger charts; use in filtered bump/color.
vec3 roundedSolidCells(vec3 p) {
    vec3 id=floor(p),q=fract(p);float f1=1e5,f2=1e5,value=0.0;
    for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++) {
        vec3 offset=vec3(x,y,z),key=id+offset;
        vec3 jitter=vec3(hash13(key),hash13(key+17.1),hash13(key+43.7));
        vec3 delta=offset+.5+.90*(jitter-.5)-q;
        float d=dot(delta,delta);
        if(d<f1){f2=f1;f1=d;value=hash13(key+91.3);}
        else f2=min(f2,d);
    }
    float edge=sqrt(f2)-sqrt(f1);
    return vec3(smoothstep(.003,.270,edge),edge,value);
}
// Prefixed scalar value noise: desktop GLSL reserves noise3 for a vec3 result.
float sdfNoise3(vec3 p) {
    vec3 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f);
    return mix(mix(mix(hash13(i),hash13(i+vec3(1,0,0)),f.x),mix(hash13(i+vec3(0,1,0)),hash13(i+vec3(1,1,0)),f.x),f.y),
        mix(mix(hash13(i+vec3(0,0,1)),hash13(i+vec3(1,0,1)),f.x),mix(hash13(i+vec3(0,1,1)),hash13(i+vec3(1,1,1)),f.x),f.y),f.z);
}
float fbm3(vec3 p) { return .57*sdfNoise3(p)+.28*sdfNoise3(p*2.03)+.15*sdfNoise3(p*4.09); }

// Band-limited solid grain. The footprint is world-space pixel width.
// Noise is evaluated in 3D so the pattern survives every camera and chart seam.
float filteredNoise3(vec3 p,float frequency,float footprint) {
    float weight=1.0-smoothstep(.32,.85,frequency*footprint);
    return .5+weight*(sdfNoise3(p*frequency)-.5);
}
float skinGrain(vec3 p,float footprint) {
    vec3 q=p+.0028*vec3(sdfNoise3(p*9.1),sdfNoise3(p*9.1+13.4),sdfNoise3(p*9.1+37.1));
    // Fine pore grain resolves in close views and filters to roughness in
    // whole-body views. Low-frequency structure carries little bump energy.
    return .12*filteredNoise3(q,38.0,footprint)+.34*filteredNoise3(q,90.0,footprint)
        +.36*filteredNoise3(q,180.0,footprint)+.18*filteredNoise3(q,360.0,footprint);
}

// Repeating hexagonal solid columns; two staggered sublattices suffice.
// uv may be any analytic function of a 3D point: no mesh UVs or texture assets.
// Return (raised relief [0,1], boundary distance, stable cell variation).
vec3 scaleCells(vec2 uv) {
    vec2 period=vec2(1.732050807569,1.0);
    vec2 a=mod(uv,period)-.5*period;
    vec2 b=mod(uv-.5*period,period)-.5*period;
    vec2 q=dot(a,a)<dot(b,b)?a:b;
    float edge=max(-sdHexagon2(q,.5),0.0);
    float dome=smoothstep(.018,.22,edge);
    float variation=hash13(vec3(floor((uv-q)*50.0+.5),17));
    return vec3(dome,edge,variation);
}

// Overlapping rounded scutes: the height of the exposed lower lip competes
// with adjoining shingles. Borders are curved arcs, rather than Voronoi lines.
// The fixed neighborhood is independent of the model's total scale count.
// Return (soft relief, distance inside the winning scute, cell variation).
vec3 scuteCells(vec2 uv,vec2 repeatCells,float rooted) {
    vec2 cell=floor(uv);float height=0.0,edge=0.0,variation=0.0;
    for(int j=-1+SDF_LOOP_START;j<=1;j++) for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(float(i),float(j));
        vec2 center=id+vec2(.5+.5*mod(id.y,2.0),.5);
        vec2 seed=id;
        if(repeatCells.x>0.0) seed.x=mod(seed.x,repeatCells.x);
        if(repeatCells.y>0.0) seed.y=mod(seed.y,repeatCells.y);
        float h=hash13(vec3(seed,31));
        center+=mix(.20,.38,rooted)*vec2(h-.5,hash13(vec3(seed,59))-.5);
        vec2 q=rotate2(mix(.12,.38,rooted)*(hash13(vec3(seed,73))-.5))*(uv-center);
        vec2 radius=mix(vec2(.625+.060*h,.740+.055*hash13(vec3(seed,89))),
            vec2(.580+.130*h,.680+.130*hash13(vec3(seed,89))),rooted);
        // A rounded, pointed shield. The subquadratic norm narrows the tip;
        // regularized abs keeps its very end soft. The upper root is buried.
        vec2 shield=vec2(max(sqrt(q.x*q.x+.0009)-.030,0.0)/radius.x,
                         max(.115-q.y,0.0)/radius.y);
        float norm=pow(pow(shield.x,1.55)+pow(shield.y,1.55),1.0/1.55);
        float d=min((1.0-norm)*.55,.72-q.y);
        float root=mix(.12,.50,rooted);
        float lip=smoothstep(mix(-.055,-.070,rooted),mix(.160,.230,rooted),d)
            *(root+(1.0-root)*(1.0-smoothstep(-.60,.65,q.y)));
        if(lip>height) { edge=max(d,0.0);variation=h; }
        // Small rounded height union removes the knife-edge between overlaps.
        height=-opSmoothUnion(-height,-lip,.035);
    }
    return vec3(height,edge,variation);
}
// Rooted=1 keeps a full rounded attachment and varies individual scales;
// rooted=0 retains the larger overlapping shields used on thighs and tails.
vec3 scuteCells(vec2 uv,vec2 repeatCells) { return scuteCells(uv,repeatCells,0.0); }
vec3 scuteCells(vec2 uv) { return scuteCells(uv,vec2(0)); }
// Integrated skin scales: a jittered periodic cellular partition with broad
// rounded shoulders. Unlike overlapping scutes, the roots fill their cells
// and have no lifted free edge. Use shallow relief on necks, arms and faces.
// The chart remains regular; variation is confined to individual cell seeds.
vec3 fusedScaleCells(vec2 uv,vec2 period) {
    vec2 cell=floor(uv);float first=1e5,second=1e5,value=0.0;
    for(int j=-1+SDF_LOOP_START;j<=1;j++)for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(i,j),key=id;
        if(period.x>0.0)key.x=mod(key.x,period.x);
        if(period.y>0.0)key.y=mod(key.y,period.y);
        float h=hash13(vec3(key,31)),g=hash13(vec3(key,59));
        vec2 seed=id+vec2(.5+.5*mod(id.y,2.0),.5)+.58*vec2(h-.5,g-.5);
        float d=length(uv-seed);
        if(d<first){second=first;first=d;value=h;}
        else second=min(second,d);
    }
    float edge=.5*(second-first);
    float crown=.86*smoothstep(.003,.160,edge)*(.90+.10*exp(-2.0*first*first));
    return vec3(crown,edge,value);
}
// Rounded, irregular solid scale cells for softer facial regions. Periodic
// hashing preserves wrapped seams; a fixed 3x3 neighborhood bounds cost.
vec3 pebbleCells(vec2 uv,vec2 repeatCells) {
    vec2 cell=floor(uv);float height=0.0,edge=0.0,variation=0.0;
    for(int j=-1+SDF_LOOP_START;j<=1;j++) for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(float(i),float(j)),seed=id;
        if(repeatCells.x>0.0)seed.x=mod(seed.x,repeatCells.x);
        if(repeatCells.y>0.0)seed.y=mod(seed.y,repeatCells.y);
        float h=hash13(vec3(seed,31)),g=hash13(vec3(seed,59));
        vec2 center=id+vec2(.5+.5*mod(id.y,2.0),.5)+.42*vec2(h-.5,g-.5);
        vec2 q=rotate2(.55*(hash13(vec3(seed,73))-.5))*(uv-center);
        vec2 radius=vec2(.58+.14*h,.59+.14*g);
        float distance=length(q/radius);
        float lip=.72*(1.0-smoothstep(.35,1.08,distance));
        if(lip>height){edge=max((1.0-distance)*.55,0.0);variation=h;}
        height=-opSmoothUnion(-height,-lip,.045);
    }
    return vec3(height,edge,variation);
}
// Rounded plateau scales with gently irregular edges and soft beveled margins.
vec3 roundedPlateCells(vec2 uv,vec2 repeatCells) {
    vec2 cell=floor(uv);float height=0.0,edge=0.0,variation=0.0;
    for(int j=-1+SDF_LOOP_START;j<=1;j++) for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(float(i),float(j)),seed=id;
        if(repeatCells.x>0.0)seed.x=mod(seed.x,repeatCells.x);
        if(repeatCells.y>0.0)seed.y=mod(seed.y,repeatCells.y);
        float h=hash13(vec3(seed,31)),g=hash13(vec3(seed,59));
        vec2 center=id+vec2(.5+.5*mod(id.y,2.0),.5)+.42*vec2(h-.5,g-.5);
        vec2 q=rotate2(.55*(hash13(vec3(seed,73))-.5))*(uv-center);
        vec2 radius=vec2(.58+.14*h,.59+.14*g);
        float angle=safeAtan(q.y,q.x);
        float distance=length(q/radius)*(1.0+.048*sin(5.0*angle+TAU*h)+.022*sin(7.0*angle+TAU*g));
        float lip=.78*(1.0-smoothstep(.72,1.06,distance))*(.92+.08*exp(-sq(distance/.55)));
        if(lip>height){edge=max((1.0-distance)*.55,0.0);variation=h;}
        height=-opSmoothUnion(-height,-lip,.025);
    }
    return vec3(height,edge,variation);
}
// Periodic jittered Voronoi plates. Distance to bisectors supplies rounded
// bevels; no individual scales or texture image assets are instantiated.
vec2 plateSeed(vec2 id,vec2 period) {
    vec2 key=id;if(period.x>0.0)key.x=mod(key.x,period.x);
    if(period.y>0.0)key.y=mod(key.y,period.y);
    return id+vec2(.5+.5*mod(id.y,2.0),.5)+.62*vec2(hash13(vec3(key,31))-.5,hash13(vec3(key,59))-.5);
}
vec3 organicPlateCells(vec2 uv,vec2 period) {
    // Periodic chart warping bends borders into living skin-scale contours.
    // Repeat frequencies are integral around the wrapped cranial seam.
    float fx=period.x>0.0?TAU*5.0/period.x:1.37;
    float fy1=period.y>0.0?TAU*3.0/period.y:1.13;
    float fy2=period.y>0.0?TAU*7.0/period.y:2.71;
    float fy3=period.y>0.0?TAU*2.0/period.y:.71;
    vec2 original=uv;
    uv+=vec2(.140*sin(original.y*fy1)+.045*sin(original.y*fy2+original.x*fx),
             .125*sin(original.x*fx+original.y*fy3));
    vec2 cell=floor(uv),nearest=cell,a=vec2(0);float best=1e9;
    for(int j=-1+SDF_LOOP_START;j<=1;j++)for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(i,j),r=plateSeed(id,period)-uv;float d=dot(r,r);
        if(d<best){best=d;nearest=id;a=r;}
    }
    float edge=1e9;
    for(int j=-2+SDF_LOOP_START;j<=2;j++)for(int i=-2+SDF_LOOP_START;i<=2;i++) {
        vec2 b=plateSeed(nearest+vec2(i,j),period)-uv,delta=b-a;
        if(dot(delta,delta)>.0001) {
            float boundary=dot(.5*(a+b),normalize(delta));
            edge=opSmoothUnion(edge,boundary,.115);
        }
    }
    vec2 key=nearest;if(period.x>0.0)key.x=mod(key.x,period.x);
    if(period.y>0.0)key.y=mod(key.y,period.y);
    // Broad rounded shoulders and a modest central crown replace flat tiles.
    float height=.82*smoothstep(.004,.185,edge)*(.82+.18*exp(-1.7*best));
    return vec3(height,max(edge,0.0),hash13(vec3(key,31)));
}
// Independent fleshy facial scales: convex caps with rounded asymmetric margins.
// Shared bisector walls are absent; neighboring caps overlap softly.
vec3 softFacePlateCells(vec2 uv,vec2 repeatCells) {
    vec2 cell=floor(uv);float height=0.0,edge=0.0,variation=0.0;
    for(int j=-1+SDF_LOOP_START;j<=1;j++)for(int i=-1+SDF_LOOP_START;i<=1;i++) {
        vec2 id=cell+vec2(i,j),seed=id;
        if(repeatCells.x>0.0)seed.x=mod(seed.x,repeatCells.x);
        if(repeatCells.y>0.0)seed.y=mod(seed.y,repeatCells.y);
        float h=hash13(vec3(seed,31)),g=hash13(vec3(seed,59));
        vec2 center=id+vec2(.5+.5*mod(id.y,2.0),.5)+.38*vec2(h-.5,g-.5);
        vec2 q=rotate2(.72*(hash13(vec3(seed,73))-.5))*(uv-center);
        vec2 radii=vec2(.555+.100*h,.565+.120*g);
        float angle=safeAtan(q.y,q.x);
        float radial=length(q/radii)*(1.0+.045*sin(3.0*angle+TAU*h)+.024*sin(5.0*angle+TAU*g));
        // Broad living plate with a rounded bevel and a slight central crown.
        // The irregular caps overlap; no shared straight polygon walls.
        float lip=.86*(1.0-smoothstep(.52,1.075,radial))
            *(.90+.10*exp(-sq(radial/.55)));
        if(lip>height){edge=max((1.0-radial)*.55,0.0);variation=h;}
        height=-opSmoothUnion(-height,-lip,.045);
    }
    return vec3(height,edge,variation);
}
#endif
