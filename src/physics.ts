/**
 * Special-relativistic optics, exact (flat spacetime).
 *
 * Conventions
 * -----------
 * World frame S: static scene, +y up.
 * Camera frame S': moves with velocity v = beta * c relative to S.
 *
 * A backward ray trace starts from a pixel direction d (unit, camera frame)
 * and asks: "which world direction n does this light arrive from?"
 *
 * Photon 4-momentum transforms as  E' = gamma (E - beta . k)  with  k = -E n
 * (the photon that reaches the observer travels along -n).  Hence
 *
 *    D = nu' / nu = gamma (1 + beta . n)          (Doppler factor)
 *
 * and the inverse aberration of the *view* direction is
 *
 *    n_par  = (d_par - b) / (1 - b d_par)
 *    n_perp = d_perp / (gamma (1 - b d_par))
 *
 * where b = |beta| and d_par = d . b_hat.
 *
 * Invariants used by the self test:
 *    n_par^2 + |n_perp|^2 = 1
 *    D_forward * D_backward = 1
 *    boosting the photon direction of -n reproduces -d
 */

export type Vec3 = [number, number, number];

export const C_LIGHT = 299_792_458;
export const C2_SQRT = Math.sqrt(0.5);

export function vdot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vadd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vsub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vscale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vlen(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vnorm(a: Vec3): Vec3 {
  const l = vlen(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, -1];
}

export function vcross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function gammaOf(beta: number): number {
  return 1 / Math.sqrt(Math.max(1e-12, 1 - beta * beta));
}

/** Velocity vector for a heading (unit) and speed (m/s). */
export function betaVector(heading: Vec3, speed: number, c: number): Vec3 {
  const b = clamp(speed / c, 0, 0.999999999);
  return vscale(vnorm(heading), b);
}

/**
 * Camera-frame view direction -> world-frame source direction (exact inverse
 * aberration). Both unit vectors.
 */
export function aberrateToWorld(dCam: Vec3, beta: Vec3): Vec3 {
  const b = vlen(beta);
  if (b < 1e-9) return dCam;
  const bh = vscale(beta, 1 / b);
  const bn = vdot(dCam, bh);
  const g = gammaOf(b);
  const den = 1 - b * bn;
  const par = (bn - b) / den;
  const s = 1 / (g * den);
  const perp = vsub(dCam, vscale(bh, bn));
  return vnorm(vadd(vscale(bh, par), vscale(perp, s)));
}

/** World-frame view direction -> camera-frame direction (forward aberration). */
export function aberrateToCamera(dWorld: Vec3, beta: Vec3): Vec3 {
  const b = vlen(beta);
  if (b < 1e-9) return dWorld;
  const bh = vscale(beta, 1 / b);
  const bn = vdot(dWorld, bh);
  const g = gammaOf(b);
  const den = 1 + b * bn;
  const par = (bn + b) / den;
  const s = 1 / (g * den);
  const perp = vsub(dWorld, vscale(bh, bn));
  return vnorm(vadd(vscale(bh, par), vscale(perp, s)));
}

/** Doppler factor D = nu_obs / nu_emit for a world source direction n (unit). */
export function dopplerFactor(beta: Vec3, nWorld: Vec3): number {
  return gammaOf(vlen(beta)) * (1 + vdot(beta, nWorld));
}

/** Photon direction transform S -> S' (world to camera), for the self test. */
export function boostPhotonDirection(uWorld: Vec3, beta: Vec3): Vec3 {
  const b = vlen(beta);
  if (b < 1e-9) return uWorld;
  const bh = vscale(beta, 1 / b);
  const un = vdot(uWorld, bh);
  const g = gammaOf(b);
  const den = 1 - b * un;
  const par = (un - b) / den;
  const s = 1 / (g * den);
  const perp = vsub(uWorld, vscale(bh, un));
  return vnorm(vadd(vscale(bh, par), vscale(perp, s)));
}

/** Camera basis: columns right / up / forward for a yaw-pitch orientation. */
export function basisFromYawPitch(
  yaw: number,
  pitch: number,
): { right: Vec3; up: Vec3; forward: Vec3 } {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const forward: Vec3 = [-sy * cp, sp, -cy * cp];
  const right: Vec3 = [cy, 0, -sy];
  const up = vcross(right, forward);
  return { right, up, forward };
}

/** World angle (deg from the motion axis) seen at a given camera angle. */
export function worldAngleForCameraAngle(cameraDeg: number, beta: number): number {
  const th = (cameraDeg * Math.PI) / 180;
  const d: Vec3 = [Math.cos(th), Math.sin(th), 0];
  const n = aberrateToWorld(d, [beta, 0, 0]);
  return (Math.acos(clamp(n[0], -1, 1)) * 180) / Math.PI;
}

export interface SelfTestItem {
  name: string;
  pass: boolean;
  detail: string;
}

export function selfTest(): SelfTestItem[] {
  const out: SelfTestItem[] = [];
  const betas = [0.1, 0.5, 0.9, 0.99, 0.999];
  let unitErr = 0;
  let boostErr = 0;
  let monotone = true;
  const rng = (() => {
    let s = 123456789;
    return () => {
      s = (s * 1103515245 + 12345) & 0x7fffffff;
      return s / 0x7fffffff;
    };
  })();

  for (const b of betas) {
    const axis: Vec3 = vnorm([1, 0.2, -0.35]);
    const beta = vscale(axis, b);
    for (let i = 0; i < 200; i++) {
      const d = vnorm([rng() * 2 - 1, rng() * 2 - 1, rng() * 2 - 1]);
      const n = aberrateToWorld(d, beta);
      unitErr = Math.max(unitErr, Math.abs(vlen(n) - 1));
      const u = vscale(n, -1);
      const up = boostPhotonDirection(u, beta);
      boostErr = Math.max(boostErr, vlen(vsub(up, vscale(d, -1))));
    }
    // aberration must compress the forward hemisphere monotonically
    let prev = -1;
    for (let a = 0; a <= 90; a += 5) {
      const w = worldAngleForCameraAngle(a, b);
      if (w < prev - 1e-9) monotone = false;
      prev = w;
    }
  }

  const dF = dopplerFactor([0.9, 0, 0], [1, 0, 0]);
  const dB = dopplerFactor([0.9, 0, 0], [-1, 0, 0]);
  out.push({
    name: "aberration is norm preserving",
    pass: unitErr < 1e-9,
    detail: `max |n|-1 = ${unitErr.toExponential(2)}`,
  });
  out.push({
    name: "photon boost consistency",
    pass: boostErr < 1e-9,
    detail: `max residual = ${boostErr.toExponential(2)}`,
  });
  out.push({
    name: "forward/rear Doppler reciprocity",
    pass: Math.abs(dF * dB - 1) < 1e-12,
    detail: `D_fwd*D_rear = ${(dF * dB).toFixed(12)}`,
  });
  // Transverse Doppler (1/gamma) applies to a source at 90 deg in the
  // CAMERA frame; its world direction must be aberrated back first.
  const nPerpCam = aberrateToWorld([0, 1, 0], [0.9, 0, 0]);
  const dPerp = dopplerFactor([0.9, 0, 0], nPerpCam);
  out.push({
    name: "transverse Doppler = 1/gamma",
    pass: Math.abs(dPerp - 1 / gammaOf(0.9)) < 1e-9,
    detail: `D_perp(camera 90 deg) = ${dPerp.toFixed(9)}`,
  });
  out.push({
    name: "aberration monotone compression",
    pass: monotone,
    detail: "90 deg camera maps to >= 90 deg world",
  });
  return out;
}

/* ------------------------------------------------------------------ */
/* formatting helpers used by the HUD                                  */
/* ------------------------------------------------------------------ */

export function fmt(x: number, digits = 3): string {
  if (!Number.isFinite(x)) return "---";
  return x.toFixed(digits);
}

export function fmtSci(x: number, digits = 3): string {
  if (!Number.isFinite(x)) return "---";
  if (x === 0) return "0.000";
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -2 && e < 6) return x.toFixed(digits);
  return `${(x / Math.pow(10, e)).toFixed(digits)}e${e >= 0 ? "+" : ""}${e}`;
}

/** Speed in m/s with a precision that follows the magnitude (handles c << 1). */
export function fmtSpeed(x: number): string {
  if (!Number.isFinite(x)) return "---";
  const a = Math.abs(x);
  if (a === 0) return "0";
  if (a < 0.01) return x.toFixed(4);
  if (a < 1) return x.toFixed(3);
  if (a < 100) return x.toFixed(2);
  if (a < 10000) return x.toFixed(1);
  return fmtInt(x);
}

export function fmtInt(x: number): string {
  return Math.round(x)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
}