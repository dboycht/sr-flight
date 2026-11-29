import { C_LIGHT, clamp, gammaOf, vnorm, vscale, type Vec3 } from "./physics";

export const CELL_PERIOD = 40;
/**
 * World-transit scale (m/s). The camera moves through the periodic test range
 * at (v / v_max) * TRANSIT_MAX so motion is always visible and linear in the
 * throttle. beta, D, z, radiance and time dilation keep using the real v.
 */
export const TRANSIT_MAX = 40;
/** heading turn-rate limit (rad/s) so W+A / W+D curves instead of snapping */
export const TURN_RATE = 3.0;
/** altitude trim rate in m/s, independent of the relativistic cruise speed */
export const ALT_RATE = 12;
/** altitude trim: keeps vertical control sane when c is small */
export function altitudeRate(s: SimState): number {
  return clamp(0.05 * s.c, 0.5, ALT_RATE);
}

const HALF = CELL_PERIOD / 2;

export interface SimState {
  c: number;
  betaMax: number;
  tau: number;
  speed: number;
  heading: Vec3;
  pos: Vec3;
  yaw: number;
  pitch: number;
  zoom: number;
  zoomCurrent: number;
  telescope: boolean;
  sr: boolean;
  exposure: number;
  autoIris: boolean;
  iris: number;
  renderScale: number;
  coordTime: number;
  properTime: number;
  distance: number;
  /** smoothed world-transit speed used for the scale-model camera motion */
  transit: number;
  /** movement intent in camera space: x right, y up, z forward */
  keyDir: Vec3;
  thrust: number;
  wrapCount: number;
}

export function createState(): SimState {
  return {
    c: C_LIGHT,
    betaMax: 0.95,
    tau: 4,
    speed: 0,
    heading: [0, 0, -1],
    pos: [0, 1.85, 9.2],
    yaw: 0,
    pitch: -0.03,
    zoom: 4,
    zoomCurrent: 1,
    telescope: false,
    sr: true,
    exposure: 0.85,
    autoIris: true,
    iris: 1,
    renderScale: 1,
    coordTime: 0,
    properTime: 0,
    distance: 0,
    transit: 0,
    keyDir: [0, 0, 0],
    thrust: 0,
    wrapCount: 0,
  };
}

export function resetState(s: SimState): void {
  s.speed = 0;
  s.pos = [0, 1.85, 9.2];
  s.heading = [0, 0, -1];
  s.yaw = 0;
  s.pitch = -0.03;
  s.coordTime = 0;
  s.properTime = 0;
  s.distance = 0;
  s.transit = 0;
  s.wrapCount = 0;
}

function wrap(v: number): number {
  let x = (v + HALF) % CELL_PERIOD;
  if (x < 0) x += CELL_PERIOD;
  return x - HALF;
}

export function currentBeta(s: SimState): number {
  return clamp(s.speed / s.c, 0, 0.999999999);
}

export function step(s: SimState, dt: number): void {
  const vmax = Math.max(1e-6, s.betaMax * s.c);
  const accel = vmax / Math.max(0.1, s.tau);

  // Movement is horizontal (yaw only); altitude is a slow trim so that a
  // 0.9c cruise with a slightly downward pitch does not slam into the floor.
  const dirX = s.keyDir[0];
  const dirZ = s.keyDir[2];
  const dirY = s.keyDir[1];
  const steering = Math.abs(dirX) > 0 || Math.abs(dirZ) > 0;

  // One uniform rate for accel and decel: v_max / tau, always linear in time.
  // Holding a key accelerates, releasing decelerates, X brakes immediately.
  if (s.thrust < 0) s.speed -= accel * dt;
  else if (steering || s.thrust > 0) s.speed += accel * dt;
  else s.speed -= accel * dt;
  s.speed = clamp(s.speed, 0, vmax);

  if (steering) {
    const cy = Math.cos(s.yaw);
    const sy = Math.sin(s.yaw);
    const wx = cy * dirX - sy * dirZ;
    const wz = -sy * dirX - cy * dirZ;
    const desired = vnorm([wx, 0, wz]);

    // Rate-limited turn: the velocity vector (and therefore the aberration)
    // rotates continuously instead of jumping when a second key is pressed.
    const a0 = Math.atan2(s.heading[0], s.heading[2]);
    const a1 = Math.atan2(desired[0], desired[2]);
    let d = a1 - a0;
    while (d > Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    const step = clamp(d, -TURN_RATE * dt, TURN_RATE * dt);
    const a = a0 + step;
    s.heading = [Math.sin(a), 0, Math.cos(a)];
  }

  const zTarget = s.telescope ? s.zoom : 1;
  s.zoomCurrent += (zTarget - s.zoomCurrent) * Math.min(1, dt * 18);

  // The camera moves through the (periodic, 40 m) test range at a visible
  // scale-model speed. beta / D / z / radiance keep using the physical v.
  const wantTransit = (s.speed / vmax) * TRANSIT_MAX;
  s.transit += (wantTransit - s.transit) * Math.min(1, dt * 8);
  const transit = s.transit;
  const beta = currentBeta(s);
  const g = gammaOf(beta);
  s.properTime += dt / g;
  s.coordTime += dt;
  s.distance += transit * dt;

  const nx = s.pos[0] + s.heading[0] * transit * dt;
  const nz = s.pos[2] + s.heading[2] * transit * dt;
  const ny = clamp(s.pos[1] + dirY * altitudeRate(s) * dt, 0.6, 80);
  const wx = wrap(nx);
  const wz = wrap(nz);
  if (Math.abs(wx - nx) > 1e-6 || Math.abs(wz - nz) > 1e-6) s.wrapCount++;
  s.pos = [wx, ny, wz];
}

export function betaOf(s: SimState): Vec3 {
  const b = currentBeta(s);
  return vscale(vnorm(s.heading), b);
}