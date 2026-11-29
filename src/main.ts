import pkg from "../package.json";
import { Input } from "./controls";
import {
  aberrateToWorld,
  basisFromYawPitch,
  betaVector,
  clamp,
  dopplerFactor,
  gammaOf,
  selfTest,
  vnorm,
} from "./physics";
import { Renderer } from "./renderer";
import { buildSpectralLut, visibleGainAt } from "./spectral";
import { createState, currentBeta, resetState, step } from "./state";
import { UI } from "./ui";

const VERSION = (pkg as { version: string }).version;
const BASE_FOV = (65 * Math.PI) / 180;

/** centre-weighted metering taps: tan offsets + weights */
const METER_TAPS: [number, number, number][] = [
  [0, 0, 0.36],
  [0.38, 0, 0.1],
  [-0.38, 0, 0.1],
  [0, 0.3, 0.07],
  [0, -0.3, 0.07],
  [0.38, 0.3, 0.05],
  [-0.38, 0.3, 0.05],
  [0.38, -0.3, 0.05],
  [-0.38, -0.3, 0.05],
];

function showFatal(err: unknown): void {
  const wrap = document.createElement("div");
  wrap.className = "fatal";
  const box = document.createElement("div");
  box.textContent =
    "RENDER INITIALISATION FAILED\n\n" +
    String(err) +
    "\n\n需要支持 WebGL2 的浏览器（Chrome / Edge / Safari 16+）。";
  wrap.appendChild(box);
  document.body.appendChild(wrap);
}

function boot(): void {
  const canvas = document.getElementById("gl") as HTMLCanvasElement | null;
  if (!canvas) throw new Error("#gl canvas missing");

  const t0 = performance.now();
  const lut = buildSpectralLut();
  const lutMs = performance.now() - t0;

  const state = createState();
  const renderer = new Renderer(canvas, lut);

  const ui = new UI(state, lut, {
    onEngage: () => {
      ui.hideBoot();
      void input.requestLock();
      ui.toast("POINTER LOCKED · ESC TO RELEASE");
    },
    onCloseHelp: () => {
      ui.toggleHelp(false);
    },
  });
  ui.setBuild(VERSION);

  const input = new Input(canvas, state, {
    onFirstInput: () => {
      ui.hideBoot();
      document.body.classList.remove("blurred");
    },
    onToggleSR: () => {
      state.sr = !state.sr;
      ui.toast(`SPECIAL RELATIVITY ${state.sr ? "ON" : "OFF"}`);
    },
    onReset: () => {
      resetState(state);
      ui.toast("STATE RESET");
    },
    onToggleHelp: () => {
      const shown = ui.toggleHelp();
      if (shown) document.exitPointerLock();
    },
    onLockChange: (locked) => {
      ui.setLocked(locked);
    },
    onZoom: () => {
      /* readout updates continuously through the panel */
    },
  });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Escape") ui.toggleHelp(false);
  });

  const syncFocus = (): void => {
    document.body.classList.toggle("blurred", !document.hasFocus());
  };
  window.addEventListener("blur", syncFocus);
  window.addEventListener("focus", syncFocus);
  window.addEventListener("pointerdown", syncFocus);
  syncFocus();

  const tests = selfTest();
  let allPass = true;
  for (const t of tests) {
    if (!t.pass) allPass = false;
    console.log(`[SELF-TEST] ${t.pass ? "PASS" : "FAIL"}  ${t.name}  —  ${t.detail}`);
  }
  console.log(`[SELF-TEST] ${allPass ? "ALL PASS" : "FAILURES PRESENT"} · spectral LUT ${lutMs.toFixed(0)} ms`);
  ui.toast(allPass ? "SELF-TEST PASS · SPECTRAL LUT READY" : "SELF-TEST FAILED");

  let lastFrame = performance.now();
  let fps = 60;
  let frameMs = 16.7;
  let frozen = false;
  let scopeOverride: boolean | null = null;

  function frame(now: number): void {
    const rawDt = (now - lastFrame) / 1000;
    lastFrame = now;
    const dt = Math.min(Math.max(rawDt, 1e-4), 0.05);
    const instFps = 1 / Math.max(rawDt, 1e-4);
    fps += (instFps - fps) * 0.08;
    frameMs += (rawDt * 1000 - frameMs) * 0.08;

    state.keyDir = input.moveLocal();
    state.thrust = input.thrustAxis();
    state.telescope = scopeOverride ?? input.telescope();
    const heldPos = state.pos;
    step(state, dt);
    if (frozen) state.pos = heldPos;

    const beta = betaVector(state.heading, state.speed, state.c);
    const basis = basisFromYawPitch(state.yaw, state.pitch);
    const tanHalf = Math.tan(BASE_FOV / 2) / Math.max(1, state.zoomCurrent);

    // Centre-weighted auto iris (9 taps). Normalising by the metered D^4
    // keeps the forward view legible at any beta; log-space smoothing
    // produces a visible adaptation transient.
    let meterSum = 0;
    let meterW = 0;
    for (const [mx, my, mw] of METER_TAPS) {
      const d = vnorm([
        basis.right[0] * mx + basis.up[0] * my + basis.forward[0],
        basis.right[1] * mx + basis.up[1] * my + basis.forward[1],
        basis.right[2] * mx + basis.up[2] * my + basis.forward[2],
      ]);
      const n = state.sr ? aberrateToWorld(d, beta) : d;
      const dm = state.sr ? dopplerFactor(beta, n) : 1;
      meterSum += mw * (state.sr ? visibleGainAt(lut, dm) : 1);
      meterW += mw;
    }
    const metered = meterSum / meterW;
    const irisTarget = state.autoIris ? 1 / Math.max(metered, 1e-7) : 1;
    const irisK = 1 - Math.exp(-dt / 0.55);
    state.iris *= Math.pow(irisTarget / Math.max(state.iris, 1e-9), irisK);
    state.iris = clamp(state.iris, 1e-7, 1e4);

    const buf = renderer.draw({
      camPos: state.pos,
      basis,
      tanHalf,
      beta,
      gamma: gammaOf(currentBeta(state)),
      sr: state.sr,
      exposure: state.exposure * state.iris,
      renderScale: state.renderScale,
    });

    ui.update(dt, fps, frameMs, buf.w, buf.h);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // Debug / verification hooks (used by the acceptance screenshots).
  (window as unknown as Record<string, unknown>).__sr = {
    version: VERSION,
    state,
    lut,
    renderer,
    selfTest,
    setBeta(beta: number) {
      state.betaMax = Math.max(state.betaMax, beta);
      state.speed = Math.min(beta, 0.999999) * state.c;
    },
    setYawPitch(yaw: number, pitch: number) {
      state.yaw = yaw;
      state.pitch = pitch;
    },
    setPosition(x: number, y: number, z: number) {
      state.pos = [x, y, z];
    },
    setZoom(z: number) {
      state.zoom = z;
    },
    setTelescope(on: boolean) {
      scopeOverride = on;
      state.telescope = on;
    },
    toggleSR() {
      state.sr = !state.sr;
    },
    reset() {
      resetState(state);
    },
    freeze(v: boolean) {
      frozen = v;
    },
  };
}

try {
  boot();
} catch (err) {
  console.error(err);
  showFatal(err);
}