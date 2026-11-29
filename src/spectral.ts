/**
 * Spectral colour model for relativistic Doppler shift.
 *
 * Model
 * -----
 * Every surface is treated as a Lambertian reflector lit by a 5778 K blackbody.
 * Its reflectance is described by three narrow bands that coincide with the
 * sRGB primaries, plus a flat continuum (q = 0.35) outside the visible band
 * that stands in for the near-IR / near-UV reflectance real materials have.
 *
 * A photon emitted at wavelength lambda is observed at lambda_obs = lambda / D
 * (D = Doppler factor from physics.ts).  The observer therefore integrates
 *
 *     M[k][c](D) = ∮ r_c(lambda) B(lambda) S_k(lambda / D) dlambda
 *
 * where B is Planck's law and S_k the detector response of channel k.
 * Columns are normalised through M(1)^-1 so that D = 1 reproduces the input
 * colour exactly; total radiance is scaled separately by D^4
 * (I_nu / nu^3 is a Lorentz invariant, so bolometric intensity goes as D^4).
 *
 * The matrix is uploaded as a 3 x N RGBA32F texture; the fragment shader
 * fetches it per pixel.
 */

import { C_LIGHT, clamp } from "./physics";

const H_PLANCK = 6.62607015e-34;
const K_B = 1.380649e-23;
const T_ILLUMINANT = 5778;

const MU = [610, 545, 465];
const SIG_DET = [55, 55, 55];
const SIG_MAT = [55, 55, 55];
const CONTINUUM = 0.35;
const PARTIAL_INV = 0.95;

const LAM_MIN = 200;
const LAM_MAX = 3200;
const LAM_STEP = 4;

export const LUT_SIZE = 384;
export const LUT_D_MIN = 0.01;
export const LUT_D_MAX = 100;

function planck(lamNm: number, T: number): number {
  const l = lamNm * 1e-9;
  const x = (H_PLANCK * C_LIGHT) / (l * K_B * T);
  if (x > 700) return 0;
  return 1 / (Math.pow(l, 5) * Math.expm1(x));
}

function gauss(x: number, mu: number, sig: number): number {
  const z = (x - mu) / sig;
  return Math.exp(-0.5 * z * z);
}

function inv3(m: number[][]): number[][] {
  const a = m[0][0], b = m[0][1], c = m[0][2];
  const d = m[1][0], e = m[1][1], f = m[1][2];
  const g = m[2][0], h = m[2][1], i = m[2][2];
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const id = 1 / det;
  return [
    [A * id, (c * h - b * i) * id, (b * f - c * e) * id],
    [B * id, (a * i - c * g) * id, (c * d - a * f) * id],
    [C * id, (b * g - a * h) * id, (a * e - b * d) * id],
  ];
}

function matmul(a: number[][], b: number[][]): number[][] {
  const out = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let k = 0; k < 3; k++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let j = 0; j < 3; j++) s += a[k][j] * b[j][c];
      out[k][c] = s;
    }
  }
  return out;
}

export interface SpectralLut {
  data: Float32Array;
  size: number;
  height: number;
  dMin: number;
  dMax: number;
  logMin: number;
  logMax: number;
  /** visible-band radiance gain: D^4 times the band-integrated response */
  gain: Float32Array;
}

/**
 * Row c of the texture holds column c of the colour matrix, i.e.
 *   row_c = ( M[0][c], M[1][c], M[2][c], 1 )
 * so the shader can assemble mat3(row0, row1, row2) = M.
 */
export function buildSpectralLut(): SpectralLut {
  const nl = Math.floor((LAM_MAX - LAM_MIN) / LAM_STEP) + 1;
  const lam = new Float32Array(nl);
  const reflect = [new Float32Array(nl), new Float32Array(nl), new Float32Array(nl)];

  for (let i = 0; i < nl; i++) {
    const l = LAM_MIN + i * LAM_STEP;
    lam[i] = l;
    const B = planck(l, T_ILLUMINANT);
    for (let c = 0; c < 3; c++) {
      reflect[c][i] = (gauss(l, MU[c], SIG_MAT[c]) + CONTINUUM) * B;
    }
  }

  const nl_ = nl;
  const logMin = Math.log(LUT_D_MIN);
  const logMax = Math.log(LUT_D_MAX);

  const compute = (D: number): number[][] => {
    const M = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let k = 0; k < 3; k++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        const rc = reflect[c];
        for (let j = 0; j < nl_; j++) {
          const lo = lam[j] / D;
          const z = (lo - MU[k]) / SIG_DET[k];
          if (z > -6 && z < 6) sum += rc[j] * Math.exp(-0.5 * z * z);
        }
        M[k][c] = sum;
      }
    }
    return M;
  };

  // Normalise each column by its D = 1 diagonal, then apply a partial
  // inverse of the residual cross-talk (PARTIAL_INV).  Full inversion would
  // give exact colours at D = 1 but produces negative lobes at other D.
  const M1 = compute(1);
  const scale = [M1[0][0], M1[1][1], M1[2][2]];
  const scaled = (D: number): number[][] => {
    const m = compute(D);
    return m.map((row) => row.map((v, c) => v / scale[c]));
  };
  const inv = inv3(scaled(1));
  const Cm = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ].map((row, k) => row.map((v, j) => v + PARTIAL_INV * (inv[k][j] - v)));
  const data = new Float32Array(LUT_SIZE * 3 * 4);
  const gain = new Float32Array(LUT_SIZE);
  const sumAt = (m: number[][]): number => {
    let t = 0;
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) t += m[k][c];
    return t;
  };
  const sum1 = sumAt(compute(1));

  for (let i = 0; i < LUT_SIZE; i++) {
    const D = Math.exp(logMin + ((logMax - logMin) * i) / (LUT_SIZE - 1));
    // Physical in-band gain: bolometric D^4 times the band-integrated response.
    gain[i] = Math.pow(D, 4) * (sumAt(compute(D)) / sum1);
    const M = matmul(scaled(D), Cm);
    for (let c = 0; c < 3; c++) {
      const base = (c * LUT_SIZE + i) * 4;
      data[base + 0] = Math.max(0, M[0][c]);
      data[base + 1] = Math.max(0, M[1][c]);
      data[base + 2] = Math.max(0, M[2][c]);
      data[base + 3] = 1;
    }
  }

  return {
    data,
    size: LUT_SIZE,
    height: 3,
    dMin: LUT_D_MIN,
    dMax: LUT_D_MAX,
    logMin,
    logMax,
    gain,
  };
}

/** CPU-side matrix lookup (same rows as the texture), for HUD colour chips. */
export function matrixAt(lut: SpectralLut, D: number): number[][] {
  const u = clamp(Math.log(Math.max(D, 1e-9)), lut.logMin, lut.logMax);
  const i = Math.round(((u - lut.logMin) / (lut.logMax - lut.logMin)) * (lut.size - 1));
  const M = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let c = 0; c < 3; c++) {
    const base = (c * lut.size + i) * 4;
    M[0][c] = lut.data[base];
    M[1][c] = lut.data[base + 1];
    M[2][c] = lut.data[base + 2];
  }
  return M;
}

/** Visible-band radiance gain (D^4 x band response), interpolated in log D. */
export function visibleGainAt(lut: SpectralLut, D: number): number {
  const u = clamp(Math.log(Math.max(D, 1e-9)), lut.logMin, lut.logMax);
  const t = ((u - lut.logMin) / (lut.logMax - lut.logMin)) * (lut.size - 1);
  const i0 = Math.floor(t);
  const i1 = Math.min(lut.size - 1, i0 + 1);
  const f = t - i0;
  return lut.gain[i0] * (1 - f) + lut.gain[i1] * f;
}

export function applyMatrix(M: number[][], rgb: [number, number, number]): [number, number, number] {
  return [
    M[0][0] * rgb[0] + M[0][1] * rgb[1] + M[0][2] * rgb[2],
    M[1][0] * rgb[0] + M[1][1] * rgb[1] + M[1][2] * rgb[2],
    M[2][0] * rgb[0] + M[2][1] * rgb[1] + M[2][2] * rgb[2],
  ];
}

function aces(x: number): number {
  const v = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return clamp(v, 0, 1);
}

/** Predicted on-screen colour of a white patch at Doppler factor D. */
export function predictedWhiteCss(lut: SpectralLut, D: number, exposure: number): string {
  const M = matrixAt(lut, D);
  const lin = applyMatrix(M, [0.8, 0.8, 0.8]);
  const k = Math.pow(D, 4) * exposure;
  const enc = lin.map((v) => Math.round(255 * Math.pow(aces(Math.max(0, v * k)), 1 / 2.2)));
  return `rgb(${enc[0]},${enc[1]},${enc[2]})`;
}