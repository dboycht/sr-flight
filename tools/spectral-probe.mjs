// Sweep the broadband spectral model: smooth in D, monotone hue, no negatives.
// Usage: node tools/spectral-probe.mjs [sigmaMat] [sigmaDet] [continuum] [alpha]
const H = 6.62607015e-34;
const C = 299792458;
const KB = 1.380649e-23;
const MU = [610, 545, 465];

function planck(lamNm, T = 5778) {
  const l = lamNm * 1e-9;
  const x = (H * C) / (l * KB * T);
  return x > 700 ? 0 : 1 / (Math.pow(l, 5) * Math.expm1(x));
}
const gauss = (x, mu, s) => Math.exp(-0.5 * ((x - mu) / s) ** 2);

function inv3(m) {
  const [a, b, c] = m[0];
  const [d, e, f] = m[1];
  const [g, h, i] = m[2];
  const A = e * i - f * h;
  const Bv = -(d * i - f * g);
  const Cv = d * h - e * g;
  const det = a * A + b * Bv + c * Cv;
  const id = 1 / Math.max(Math.abs(det), 1e-9) * Math.sign(det);
  return [
    [A * id, (c * h - b * i) * id, (b * f - c * e) * id],
    [Bv * id, (a * i - c * g) * id, (c * d - a * f) * id],
    [Cv * id, (b * g - a * h) * id, (a * e - b * d) * id],
  ];
}
const mul = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));

const LAM0 = 200;
const LAM1 = 3200;
const DL = 2;
const N = Math.floor((LAM1 - LAM0) / DL) + 1;
const lam = new Float64Array(N);
const Bw = new Float64Array(N);
for (let i = 0; i < N; i++) {
  lam[i] = LAM0 + i * DL;
  Bw[i] = planck(lam[i]);
}

function build(sigM, sigD, cont, alpha) {
  const ref = [0, 1, 2].map(
    (c) => {
      const a = new Float64Array(N);
      for (let i = 0; i < N; i++) a[i] = (gauss(lam[i], MU[c], sigM) + cont) * Bw[i];
      return a;
    },
  );
  const mat = (D) => {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let k = 0; k < 3; k++)
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let j = 0; j < N; j++) {
          const z = (lam[j] / D - MU[k]) / sigD;
          if (z > -6 && z < 6) s += ref[c][j] * Math.exp(-0.5 * z * z);
        }
        M[k][c] = s;
      }
    return M;
  };
  const M1 = mat(1);
  const gain = (D) => {
    const M = mat(D);
    let a = 0, b = 0;
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) { a += M[k][c]; b += M1[k][c]; }
    return a / b;
  };
  const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  // scale each column by its D = 1 diagonal first, then (partially) invert
  const scale = [M1[0][0], M1[1][1], M1[2][2]];
  const scaled = (D) => {
    const M = mat(D);
    return M.map((row) => row.map((v, c) => v / scale[c]));
  };
  const inv = inv3(scaled(1));
  const Cm = I.map((row, k) => row.map((v, j) => v + alpha * (inv[k][j] - v)));
  const norm = (D) => mul(scaled(D), Cm);
  return { mat, norm, M1, gain };
}

function metrics(norm) {
  const apply = (M, v) => M.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const ds = [];
  for (let D = 0.35; D <= 3.51; D *= 1.12) ds.push(D);
  let prev = -Infinity, mono = true, neg = 0, minGain = Infinity;
  const w1 = apply(norm(1), [1, 1, 1]);
  for (const D of ds) {
    const w = apply(norm(D), [1, 1, 1]);
    const blue = w[2] - w[0];
    if (blue < prev - 0.01) mono = false;
    prev = blue;
    neg = Math.min(neg, ...w);
    minGain = Math.min(minGain, w[1] / w1[1]);
  }
  const M1n = norm(1);
  const satR = 1 - Math.max(M1n[1][0], M1n[2][0]);
  const satB = 1 - Math.max(M1n[0][2], M1n[1][2]);
  const off = Math.max(
    ...M1n.map((row, k) => Math.max(...row.filter((_, j) => j !== k).map(Math.abs))),
  );
  return { mono, neg, minGain, satR, satB, off };
}

const configs = [
  { sigM: 55, sigD: 55, cont: 0.35, alpha: 1 },
  { sigM: 45, sigD: 60, cont: 0.35, alpha: 1 },
  { sigM: 60, sigD: 70, cont: 0.5, alpha: 1 },
  { sigM: 45, sigD: 55, cont: 0.35, alpha: 0.85 },
];
const apply = (M, v) => M.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
for (const cfg of configs) {
  const { norm, gain } = build(cfg.sigM, cfg.sigD, cfg.cont, cfg.alpha);
  const fmt = (v) => v.map((x) => x.toFixed(2).padStart(5)).join(" ");
  console.log(`\n=== sigM=${cfg.sigM} sigD=${cfg.sigD} cont=${cfg.cont} alpha=${cfg.alpha}`);
  console.log("  D   white            red             green           blue");
  for (const D of [0.5, 0.7, 0.85, 1, 1.25, 1.5, 2.0, 2.5, 3.0]) {
    const M = norm(D);
    const w = apply(M, [1, 1, 1]);
    const r = apply(M, [1, 0, 0]);
    const g = apply(M, [0, 1, 0]);
    const b = apply(M, [0, 0, 1]);
    console.log(`${D.toFixed(2).padStart(5)} ${fmt(w)}  ${fmt(r)}  ${fmt(g)}  ${fmt(b)}`);
  }
  // monotonicity of white blueness for D >= 1
  let prev = -1e9, ok = true;
  for (let D = 1; D <= 3.01; D *= 1.05) {
    const w = apply(norm(D), [1, 1, 1]);
    const blue = w[2] - w[0];
    if (blue < prev - 1e-6) ok = false;
    prev = blue;
  }
  console.log(`monotone blueness for D>1: ${ok ? "YES" : "NO"}`);
  console.log("band gain: " + [0.3,0.5,0.8,1,1.3,1.7,2.3,3,4.3,6,10].map(D => `${D}:${gain(D).toFixed(3)}`).join("  "));
}
