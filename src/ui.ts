import {
  aberrateToCamera,
  aberrateToWorld,
  basisFromYawPitch,
  betaVector,
  clamp,
  dopplerFactor,
  fmt,
  fmtSpeed,
  gammaOf,
  worldAngleForCameraAngle,
  type Vec3,
} from "./physics";
import { predictedWhiteCss, type SpectralLut } from "./spectral";
import { currentBeta, type SimState } from "./state";

export interface UiHooks {
  onEngage: () => void;
  onCloseHelp: () => void;
}

type SliderKey = "c" | "betaMax" | "tau" | "zoom" | "exposure" | "renderScale";
const SLIDER_STEPS = 2000;

interface SliderSpec {
  key: SliderKey;
  label: string;
  min: number;
  max: number;
  log?: boolean;
  get: (s: SimState) => number;
  set: (s: SimState, v: number) => void;
  format: (s: SimState) => string;
}

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as T;
}

function apparentAngle(worldDeg: number, beta: number): number {
  const rad = (worldDeg * Math.PI) / 180;
  const n: Vec3 = [Math.cos(rad), Math.sin(rad), 0];
  const d = aberrateToCamera(n, [beta, 0, 0]);
  return (Math.acos(clamp(d[0], -1, 1)) * 180) / Math.PI;
}

class Telemetry {
  private samples: { t: number; b: number }[] = [];
  private readonly canvas: HTMLCanvasElement;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  push(t: number, b: number): void {
    this.samples.push({ t, b });
    const cutoff = t - 34;
    while (this.samples.length && this.samples[0].t < cutoff) this.samples.shift();
    if (this.samples.length > 6000) this.samples.splice(0, this.samples.length - 6000);
  }

  draw(now: number): void {
    const c = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(200, Math.floor(c.clientWidth * dpr));
    const h = Math.max(40, Math.floor(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    const padX = 8 * dpr;
    const padY = 6 * dpr;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;

    ctx.strokeStyle = "#131b24";
    ctx.lineWidth = 1;
    ctx.font = `${8 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = "#3f4d5e";
    for (let i = 0; i <= 4; i++) {
      const b = i / 4;
      const y = padY + plotH * (1 - b);
      ctx.beginPath();
      ctx.moveTo(padX, y + 0.5);
      ctx.lineTo(w - padX, y + 0.5);
      ctx.stroke();
      if (i % 2 === 0) ctx.fillText(b.toFixed(1), 1, y + 2.5 * dpr);
    }

    const t0 = now - 30;
    const span = 30;
    const pts: { x: number; y: number }[] = [];
    for (const s of this.samples) {
      if (s.t < t0) continue;
      pts.push({
        x: padX + ((s.t - t0) / span) * plotW,
        y: padY + plotH * (1 - clamp(s.b, 0, 1)),
      });
    }
    if (pts.length > 1) {
      const last = pts[pts.length - 1];
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.strokeStyle = "#f0a23a";
      ctx.lineWidth = 1.2 * dpr;
      ctx.stroke();

      ctx.lineTo(last.x, padY + plotH);
      ctx.lineTo(pts[0].x, padY + plotH);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padY, 0, h);
      grad.addColorStop(0, "rgba(240,162,58,0.18)");
      grad.addColorStop(1, "rgba(240,162,58,0)");
      ctx.fillStyle = grad;
      ctx.fill();
    }

    ctx.strokeStyle = "rgba(73,194,255,0.35)";
    ctx.beginPath();
    ctx.moveTo(w - padX + 0.5, padY);
    ctx.lineTo(w - padX + 0.5, h - padY);
    ctx.stroke();
  }
}

export class UI {
  private readonly el: Record<string, HTMLElement> = {};
  private readonly sliders: {
    spec: SliderSpec;
    input: HTMLInputElement;
    valueEl: HTMLElement;
  }[] = [];
  private readonly trace: Telemetry;
  private toastTimer = 0;
  private hudAccum = 0;

  constructor(
    private readonly state: SimState,
    private readonly lut: SpectralLut,
    private readonly hooks: UiHooks,
  ) {
    const ids = [
      "betaBig",
      "speedVal",
      "transitVal",
      "gammaVal",
      "vmaxVal",
      "tauVal",
      "inputVal",
      "thrVal",
      "thrBar",
      "dCenter",
      "zVal",
      "lamVal",
      "edgeVal",
      "coneVal",
      "whiteChip",
      "recipVal",
      "tbCoord",
      "tbProper",
      "tbDist",
      "fps",
      "ms",
      "res",
      "chipSR",
      "chipTel",
      "chipLock",
      "ledSR",
      "scope",
      "scopeMag",
      "axisArrow",
      "boot",
      "help",
      "toast",
      "trace",
    ];
    for (const id of ids) this.el[id] = $(id);
    this.trace = new Telemetry(this.el.trace as HTMLCanvasElement);

    this.buildSliders();

    $("engage").addEventListener("click", () => this.hooks.onEngage());
    $("boot").addEventListener("click", () => this.hooks.onEngage());
    $("helpClose").addEventListener("click", () => this.hooks.onCloseHelp());
  }

  private buildSliders(): void {
    const host = $("sliders");
    const specs: SliderSpec[] = [
      {
        key: "c",
        label: "LIGHT SPEED c",
        min: 1,
        max: 1e9,
        log: true,
        get: (s) => s.c,
        set: (s, v) => {
          s.c = v;
        },
        format: (s) => `${fmtSpeed(s.c)} m/s`,
      },
      {
        key: "betaMax",
        label: "MAX SPEED v_max",
        min: 0.01,
        max: 0.9999,
        get: (s) => s.betaMax,
        set: (s, v) => {
          s.betaMax = v;
        },
        format: (s) => `${s.betaMax.toFixed(4)} · ${fmtSpeed(s.betaMax * s.c)} m/s`,
      },
      {
        key: "tau",
        label: "ACCEL TIME τ",
        min: 0.5,
        max: 20,
        get: (s) => s.tau,
        set: (s, v) => {
          s.tau = v;
        },
        format: (s) => `${s.tau.toFixed(1)} s`,
      },
    ];

    for (const spec of specs) {
      const wrap = document.createElement("div");
      wrap.className = "ctl";
      const top = document.createElement("div");
      top.className = "ctl-top";
      const k = document.createElement("span");
      k.className = "k";
      k.textContent = spec.label;
      const v = document.createElement("span");
      v.className = "v";
      v.textContent = spec.format(this.state);
      top.append(k, v);

      const input = document.createElement("input");
      input.type = "range";
      input.min = "0";
      input.max = String(SLIDER_STEPS);
      input.step = "1";
      input.value = String(this.toSlider(spec, spec.get(this.state)));
      input.addEventListener("input", () => {
        const val = this.fromSlider(spec, Number(input.value));
        spec.set(this.state, val);
        v.textContent = spec.format(this.state);
        if (spec.key === "c" || spec.key === "betaMax") this.refreshSliderLabels();
      });

      wrap.append(top, input);
      host.appendChild(wrap);
      this.sliders.push({ spec, input, valueEl: v });
    }

  }

  private toSlider(spec: SliderSpec, value: number): number {
    const t = spec.log
      ? Math.log(value / spec.min) / Math.log(spec.max / spec.min)
      : (value - spec.min) / (spec.max - spec.min);
    return Math.round(clamp(t, 0, 1) * SLIDER_STEPS);
  }

  private fromSlider(spec: SliderSpec, slider: number): number {
    const t = clamp(slider / SLIDER_STEPS, 0, 1);
    return spec.log
      ? spec.min * Math.pow(spec.max / spec.min, t)
      : spec.min + (spec.max - spec.min) * t;
  }

  private refreshSliderLabels(): void {
    for (const s of this.sliders) s.valueEl.textContent = s.spec.format(this.state);
  }

  hideBoot(): void {
    this.el.boot.classList.add("hidden");
  }

  toggleHelp(force?: boolean): boolean {
    const hidden = this.el.help.classList.contains("hidden");
    const show = force ?? hidden;
    this.el.help.classList.toggle("hidden", !show);
    return show;
  }

  toast(msg: string): void {
    const t = this.el.toast;
    t.textContent = msg;
    t.classList.add("show");
    window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => t.classList.remove("show"), 1600);
  }

  setBuild(version: string): void {
    $("buildTag").textContent = `BUILD ${version}`;
    $("bootVer").textContent = `BUILD ${version}`;
  }

  update(dt: number, fps: number, frameMs: number, bufW: number, bufH: number): void {
    const s = this.state;
    this.trace.push(s.coordTime, currentBeta(s));

    this.hudAccum += dt;
    if (this.hudAccum < 0.08) return;
    this.hudAccum = 0;

    // keep sliders in sync with wheel / key changes (but never fight the user)
    for (const sl of this.sliders) {
      if (document.activeElement === sl.input) continue;
      const target = this.toSlider(sl.spec, sl.spec.get(this.state));
      if (Math.abs(Number(sl.input.value) - target) > 1) sl.input.value = String(target);
    }
    // c-dependent labels (e.g. beta_max in m/s) must refresh even if the
    // beta_max slider itself did not move
    this.refreshSliderLabels();

    const beta = currentBeta(s);
    const g = gammaOf(beta);
    const bvec = betaVector(s.heading, s.speed, s.c);
    const basis = basisFromYawPitch(s.yaw, s.pitch);
    const nWorld = s.sr ? aberrateToWorld(basis.forward, bvec) : basis.forward;
    const dCenter = s.sr ? dopplerFactor(bvec, nWorld) : 1;
    const edge = s.sr ? worldAngleForCameraAngle(90, beta) : 90;
    const cone = s.sr ? apparentAngle(90, beta) : 90;

    const setText = (id: string, txt: string): void => {
      this.el[id].textContent = txt;
    };

    const kd = s.keyDir;
    const parts: string[] = [];
    if (kd[2] > 0) parts.push("W");
    if (kd[2] < 0) parts.push("S");
    if (kd[0] > 0) parts.push("D");
    if (kd[0] < 0) parts.push("A");
    if (kd[1] > 0) parts.push("SPACE");
    if (kd[1] < 0) parts.push("SHIFT");
    if (s.thrust > 0) parts.push("T");
    if (s.thrust < 0) parts.push("X");
    setText("inputVal", parts.length ? parts.join(" ") : "IDLE");

    setText("betaBig", beta.toFixed(6));
    setText("speedVal", `${fmtSpeed(s.speed)} m/s`);
    setText("transitVal", `${fmtSpeed(s.transit)} m/s`);
    setText("gammaVal", fmt(g, 6));
    setText("vmaxVal", `${fmtSpeed(s.betaMax * s.c)} m/s`);
    setText("tauVal", `${s.tau.toFixed(1)} s`);
    const vmax = Math.max(1, s.betaMax * s.c);
    const throttle = (s.speed / vmax) * 100;
    setText("thrVal", `${throttle.toFixed(0)}%`);
    (this.el.thrBar as HTMLElement).style.width = `${clamp(throttle, 0, 100)}%`;

    setText("dCenter", fmt(dCenter, 6));
    setText("zVal", fmt(1 / dCenter - 1, 6));
    setText("lamVal", fmt(1 / dCenter, 6));
    setText("edgeVal", `${edge.toFixed(1)}°`);
    setText("coneVal", `${cone.toFixed(1)}°`);
    setText("recipVal", fmt(gammaOf(beta) * (1 + beta) * gammaOf(beta) * (1 - beta), 6));
    (this.el.whiteChip as HTMLElement).style.background = predictedWhiteCss(
      this.lut,
      dCenter,
      s.exposure,
    );

    setText("tbCoord", `${s.coordTime.toFixed(2)} s`);
    setText("tbProper", `${s.properTime.toFixed(3)} s`);
    const d = s.distance;
    setText(
      "tbDist",
      d < 1000
        ? `${d.toFixed(0)} m`
        : d < 1e6
          ? `${(d / 1000).toFixed(1)} km`
          : `${(d / 1e9).toFixed(3)}e6 km`,
    );

    setText("fps", fps.toFixed(0));
    setText("ms", frameMs.toFixed(1));
    setText("res", `${bufW}×${bufH}`);

    const chipSR = this.el.chipSR;
    chipSR.textContent = s.sr ? "SR ON" : "SR OFF";
    chipSR.classList.toggle("on", s.sr);
    chipSR.classList.toggle("off", !s.sr);

    const chipTel = this.el.chipTel;
    const telOn = s.zoomCurrent > 1.02;
    chipTel.textContent = telOn ? `TELESCOPE ${s.zoomCurrent.toFixed(1)}×` : "TELESCOPE OFF";
    chipTel.classList.toggle("on", telOn);
    chipTel.classList.toggle("off", !telOn);

    this.el.ledSR.classList.toggle("off", !s.sr);

    const scope = this.el.scope;
    scope.classList.toggle("active", telOn);
    setText("scopeMag", `${s.zoomCurrent.toFixed(1)}×`);

    const ang = (Math.atan2(s.heading[0], -s.heading[2]) * 180) / Math.PI;
    (this.el.axisArrow as HTMLElement).style.transform =
      `rotate(${ang.toFixed(1)}deg) translateY(-100%)`;

    this.trace.draw(s.coordTime);
  }

  setLocked(locked: boolean): void {
    const chip = this.el.chipLock;
    chip.textContent = locked ? "MOUSE LOCKED" : "MOUSE FREE";
    chip.classList.toggle("on", locked);
    chip.classList.toggle("off", !locked);
  }
}