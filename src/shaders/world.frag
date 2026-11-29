#version 300 es
precision highp float;

out vec4 fragColor;

uniform vec2  uRes;
uniform vec3  uCamPos;
uniform mat3  uCamBasis;   // columns: right, up, forward
uniform float uTanHalf;
uniform vec3  uBeta;       // v / c, world frame
uniform float uGamma;
uniform float uSR;         // 1 = special relativity enabled
uniform float uExposure;
uniform highp sampler2D uLut;
uniform vec2  uLutRange;   // (log dMin, log dMax)

#define CS 40.0            // world cell period (m)
#define HC 20.0
#define MAX_DIST 160.0

// ---------------------------------------------------------------- hashes
float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// ---------------------------------------------------------------- SDF prims
float sdSphere(vec3 p, float r) { return length(p) - r; }

float sdBox(vec3 p, vec3 b) {
  vec3 q = abs(p) - b;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdCylinder(vec3 p, float h, float r) {
  vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h);
  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float r) {
  vec3 pa = p - a;
  vec3 ba = b - a;
  float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h) - r;
}

float sdEllipsoid(vec3 p, vec3 r) {
  float k0 = length(p / r);
  float k1 = length(p / (r * r));
  return k0 * (k0 - 1.0) / max(k1, 1e-6);
}

float smin(float a, float b, float k) {
  float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

mat3 rotY(float a) {
  float c = cos(a), s = sin(a);
  return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

// ---------------------------------------------------------------- teapot
// Debug-teapot assembled from analytic primitives (spout + handle + body).
float teapotSDF(vec3 q) {
  float body = sdEllipsoid(q - vec3(0.0, 0.52, 0.0), vec3(0.62, 0.52, 0.62));
  float lid  = sdCylinder(q - vec3(0.0, 1.03, 0.0), 0.05, 0.40);
  float knob = sdSphere(q - vec3(0.0, 1.14, 0.0), 0.105);
  float d = smin(body, lid, 0.04);
  d = smin(d, knob, 0.03);

  float sp = sdCapsule(q, vec3(0.50, 0.62, 0.0), vec3(0.96, 0.94, 0.0), 0.088);
  sp = smin(sp, sdCapsule(q, vec3(0.96, 0.94, 0.0), vec3(1.14, 1.07, 0.0), 0.055), 0.05);
  d = smin(d, sp, 0.06);

  float hd = sdCapsule(q, vec3(-0.56, 0.86, 0.0), vec3(-0.93, 0.72, 0.0), 0.072);
  hd = smin(hd, sdCapsule(q, vec3(-0.93, 0.72, 0.0), vec3(-0.93, 0.40, 0.0), 0.072), 0.04);
  hd = smin(hd, sdCapsule(q, vec3(-0.93, 0.40, 0.0), vec3(-0.56, 0.28, 0.0), 0.072), 0.04);
  d = smin(d, hd, 0.06);

  // foot
  d = smin(d, sdCylinder(q - vec3(0.0, 0.03, 0.0), 0.035, 0.34), 0.03);
  return d;
}

// ---------------------------------------------------------------- scene
vec3 cellLocal(vec3 p) {
  vec2 q = mod(p.xz + HC, CS) - HC;
  return vec3(q.x, p.y, q.y);
}

vec2 mapProps(vec3 p) {
  vec3 lp = cellLocal(p);
  vec2 res = vec2(1e9, -1.0);

  // pedestal
  float ped = sdCylinder(lp - vec3(0.0, 0.21, 0.0), 0.21, 1.90);
  if (ped < res.x) res = vec2(ped, 2.0);

  // teapot (scaled 1.8x)
  float tea = teapotSDF((lp - vec3(0.0, 0.42, 0.0)) / 1.8) * 1.8;
  if (tea < res.x) res = vec2(tea, 3.0);

  // test cubes
  float c1 = sdBox(rotY(0.35) * (lp - vec3(-6.5, 0.90, 2.5)), vec3(0.90));
  if (c1 < res.x) res = vec2(c1, 4.0);
  float c2 = sdBox(rotY(-0.6) * (lp - vec3(5.8, 0.75, -1.5)), vec3(0.75));
  if (c2 < res.x) res = vec2(c2, 5.0);
  float c3 = sdBox(rotY(0.15) * (lp - vec3(-4.8, 1.10, -5.2)), vec3(1.10));
  if (c3 < res.x) res = vec2(c3, 6.0);

  // spheres
  float s1 = sdSphere(lp - vec3(4.3, 1.00, 4.6), 1.00);
  if (s1 < res.x) res = vec2(s1, 7.0);
  float s2 = sdSphere(lp - vec3(-7.6, 1.15, -2.6), 1.15);
  if (s2 < res.x) res = vec2(s2, 8.0);

  // reference poles at the cell corners
  float p1 = sdCylinder(lp - vec3(17.0, 3.0, 17.0), 3.0, 0.09);
  if (p1 < res.x) res = vec2(p1, 9.0);
  float p2 = sdCylinder(lp - vec3(-17.0, 3.0, -17.0), 3.0, 0.09);
  if (p2 < res.x) res = vec2(p2, 9.0);
  float p3 = sdCylinder(lp - vec3(17.0, 3.0, -17.0), 3.0, 0.09);
  if (p3 < res.x) res = vec2(p3, 9.0);
  float p4 = sdCylinder(lp - vec3(-17.0, 3.0, 17.0), 3.0, 0.09);
  if (p4 < res.x) res = vec2(p4, 9.0);

  return res;
}

vec3 calcNormal(vec3 p) {
  const float e = 0.0015;
  vec2 k = vec2(1.0, -1.0);
  return normalize(
    k.xyy * mapProps(p + k.xyy * e).x +
    k.yyx * mapProps(p + k.yyx * e).x +
    k.yxy * mapProps(p + k.yxy * e).x +
    k.xxx * mapProps(p + k.xxx * e).x);
}

vec3 matColor(float id) {
  if (id < 1.5) return vec3(0.052, 0.058, 0.068); // floor base
  if (id < 2.5) return vec3(0.145, 0.160, 0.185); // pedestal
  if (id < 3.5) return vec3(0.870, 0.845, 0.780); // teapot ceramic
  if (id < 4.5) return vec3(0.900, 0.055, 0.045); // cube R
  if (id < 5.5) return vec3(0.045, 0.780, 0.190); // cube G
  if (id < 6.5) return vec3(0.040, 0.240, 0.980); // cube B
  if (id < 7.5) return vec3(0.880, 0.880, 0.860); // sphere white
  if (id < 8.5) return vec3(0.480, 0.530, 0.600); // sphere chrome
  return vec3(0.950, 0.600, 0.090);               // poles / markers
}

// ---------------------------------------------------------------- grid
float lineMask(vec2 uv, float w) {
  vec2 d = abs(fract(uv - 0.5) - 0.5);
  vec2 fw = max(fwidth(uv), vec2(1e-6));
  vec2 s = smoothstep(vec2(0.0), fw * w, d);
  float m = 1.0 - min(s.x, s.y);
  // fade the grid out before its cells shrink below a couple of pixels
  return m * (1.0 - smoothstep(0.12, 0.45, max(fw.x, fw.y)));
}

float axisMask(float coord, float fw) {
  float m = 1.0 - smoothstep(0.0, 0.05 + fw * 1.4, abs(coord));
  return m * (1.0 - smoothstep(0.10, 0.30, fw));
}

vec3 shadeFloor(vec3 p, float t) {
  vec3 base = vec3(0.052, 0.058, 0.068);
  float minor = lineMask(p.xz / 2.0, 1.0);
  float major = lineMask(p.xz / 10.0, 1.5);

  vec3 col = base;
  col = mix(col, vec3(0.13, 0.33, 0.40), minor * 0.45);
  col = mix(col, vec3(0.60, 0.40, 0.12), major * 0.75);

  // engineering axes: red = world Z through x=0, blue = world X through z=0
  col = mix(col, vec3(0.62, 0.10, 0.08), axisMask(p.x, fwidth(p.x)) * 0.55);
  col = mix(col, vec3(0.10, 0.26, 0.72), axisMask(p.z, fwidth(p.z)) * 0.55);

  // distance falloff + fog toward the horizon
  float fog = 1.0 - exp(-t * 0.010);
  col = mix(col, vec3(0.012, 0.018, 0.028), fog);
  return col;
}

vec3 shadeProp(vec3 p, vec3 n, vec3 rd, float id) {
  vec3 albedo = matColor(id);
  if (id > 8.5) {
    // emissive reference pole
    float bands = smoothstep(0.45, 0.55, fract(p.y * 0.5));
    return albedo * (1.6 + bands * 1.4);
  }

  vec3 L = normalize(vec3(0.45, 0.82, 0.35));
  float ndl = max(dot(n, L), 0.0);
  float sky = 0.5 + 0.5 * n.y;
  vec3 col = albedo * (0.08 + 0.34 * sky + 0.85 * ndl);

  vec3 V = -rd;
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(n, H), 0.0), 48.0);
  col += vec3(1.0, 0.95, 0.86) * spec * (id > 7.5 && id < 8.5 ? 0.9 : 0.28);

  // faint grid etched on the top of the pedestal
  if (id > 1.5 && id < 2.5 && n.y > 0.5) {
    col = mix(col, vec3(0.35, 0.42, 0.50), lineMask(p.xz / 0.45, 1.0) * 0.35);
  }
  return col;
}

// ---------------------------------------------------------------- sky
vec3 stars(vec3 rd) {
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 3; i++) {
    float sc = 140.0 * pow(1.85, float(i));
    vec3 q = rd * sc;
    vec3 id = floor(q);
    vec3 f = fract(q) - 0.5;
    float h = hash13(id + float(i) * 31.7);
    float d = length(f);
    float on = step(0.90, h);
    float b = smoothstep(0.22, 0.0, d) * on;
    float mag = 0.30 + 0.70 * fract(h * 137.0);
    vec3 tint = mix(vec3(0.72, 0.83, 1.0), vec3(1.0, 0.87, 0.68), fract(h * 311.0));
    acc += b * mag * tint;
  }
  return acc * 0.55;
}

vec3 skyColor(vec3 rd) {
  float h = clamp(rd.y, -1.0, 1.0);
  vec3 col = mix(vec3(0.008, 0.011, 0.018), vec3(0.018, 0.030, 0.052), smoothstep(-0.05, 0.85, h));
  col += vec3(0.020, 0.030, 0.045) * exp(-abs(h) * 14.0);
  col += stars(rd);
  return col;
}

// ---------------------------------------------------------------- trace
// Returns (t, id). id < 0 means miss.
vec2 traceScene(vec3 ro, vec3 rd, out vec3 nor) {
  float t = 0.02;
  float tMax = MAX_DIST;
  float tFloor = 1e9;
  if (rd.y < -1e-4) tFloor = max(0.0, -ro.y / rd.y);
  tMax = min(tMax, tFloor);

  vec2 h = vec2(1e9, -1.0);
  for (int i = 0; i < 150; i++) {
    vec3 p = ro + rd * t;
    h = mapProps(p);
    float eps = 0.0011 * t + 0.0005;
    if (h.x < eps) {
      nor = calcNormal(p);
      return vec2(t, h.y);
    }
    t += max(h.x * 0.9, eps * 0.5);
    if (t > tMax) break;
  }

  if (rd.y < -1e-4 && tFloor < MAX_DIST) {
    vec3 p = ro + rd * tFloor;
    nor = vec3(0.0, 1.0, 0.0);
    return vec2(tFloor, 1.0);
  }
  nor = vec3(0.0, 1.0, 0.0);
  return vec2(0.0, -1.0);
}

// ---------------------------------------------------------------- doppler
vec3 dopplerMatrix(vec3 col, float D) {
  float u = clamp((log(D) - uLutRange.x) / (uLutRange.y - uLutRange.x), 0.0, 1.0);
  vec3 c0 = texture(uLut, vec2(u, 0.5 / 3.0)).rgb;
  vec3 c1 = texture(uLut, vec2(u, 1.5 / 3.0)).rgb;
  vec3 c2 = texture(uLut, vec2(u, 2.5 / 3.0)).rgb;
  mat3 M = mat3(c0, c1, c2);
  return M * col;
}

vec3 aces(vec3 x) {
  // clamp before the rational fit so huge D^4 gains cannot overflow to NaN
  x = clamp(x, 0.0, 1000.0);
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec2 uv = (2.0 * gl_FragCoord.xy - uRes) / uRes.y;
  vec3 dCam = normalize(uCamBasis * vec3(uv.x * uTanHalf, uv.y * uTanHalf, 1.0));

  vec3 beta = uBeta;
  float b = length(beta);
  vec3 rd = dCam;

  if (uSR > 0.5 && b > 1e-7) {
    vec3 bh = beta / b;
    float bn = dot(dCam, bh);
    float den = 1.0 - b * bn;
    vec3 par = bh * ((bn - b) / den);
    vec3 perp = (dCam - bh * bn) * (1.0 / (uGamma * den));
    rd = normalize(par + perp);
  }

  vec3 nor;
  vec2 hit = traceScene(uCamPos, rd, nor);
  vec3 col;
  if (hit.y < 0.0) {
    col = skyColor(rd);
  } else {
    vec3 p = uCamPos + rd * hit.x;
    col = hit.y < 1.5 ? shadeFloor(p, hit.x) : shadeProp(p, nor, rd, hit.y);
  }

  if (uSR > 0.5) {
    float D = uGamma * (1.0 + dot(beta, rd));
    col = dopplerMatrix(col, D) * pow(max(D, 0.0), 4.0);
  }

  col *= uExposure;
  col = aces(col);
  col = pow(col, vec3(1.0 / 2.2));

  // subtle CRT-free vignette to keep the engineering panel look
  vec2 q = gl_FragCoord.xy / uRes;
  float vig = smoothstep(0.0, 0.18, q.x) * smoothstep(1.0, 0.82, q.x)
            * smoothstep(0.0, 0.14, q.y) * smoothstep(1.0, 0.86, q.y);
  col *= mix(0.86, 1.0, vig);

  // 8-bit dither
  float n = hash13(vec3(gl_FragCoord.xy, 1.0));
  col += (n - 0.5) / 255.0;

  fragColor = vec4(col, 1.0);
}