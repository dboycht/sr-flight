import vertSrc from "./shaders/fullscreen.vert?raw";
import fragSrc from "./shaders/world.frag?raw";
import type { Vec3 } from "./physics";
import type { SpectralLut } from "./spectral";

export interface CameraBasis {
  right: Vec3;
  up: Vec3;
  forward: Vec3;
}

export interface RenderParams {
  camPos: Vec3;
  basis: CameraBasis;
  tanHalf: number;
  beta: Vec3;
  gamma: number;
  sr: boolean;
  exposure: number;
  renderScale: number;
  maxDpr?: number;
}

const UNIFORM_NAMES = [
  "uRes",
  "uCamPos",
  "uCamBasis",
  "uTanHalf",
  "uBeta",
  "uGamma",
  "uSR",
  "uExposure",
  "uLut",
  "uLutRange",
] as const;

type UniformName = (typeof UNIFORM_NAMES)[number];

export class Renderer {
  readonly gl: WebGL2RenderingContext;
  private readonly prog: WebGLProgram;
  private readonly u: Record<UniformName, WebGLUniformLocation | null>;
  private readonly vao: WebGLVertexArrayObject;
  private lutTex: WebGLTexture;
  private lut: SpectralLut;
  private bufW = 0;
  private bufH = 0;

  constructor(canvas: HTMLCanvasElement, lut: SpectralLut) {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    if (!gl) throw new Error("WebGL2 is not available in this browser.");
    this.gl = gl;
    this.lut = lut;

    this.prog = this.link(vertSrc, fragSrc);
    const u = {} as Record<UniformName, WebGLUniformLocation | null>;
    for (const n of UNIFORM_NAMES) u[n] = gl.getUniformLocation(this.prog, n);
    this.u = u;

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.lutTex = this.uploadLut(lut);

    gl.useProgram(this.prog);
    gl.uniform1i(u.uLut, 0);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 1);
  }

  private compile(type: number, src: string): WebGLShader {
    const gl = this.gl;
    const sh = gl.createShader(type);
    if (!sh) throw new Error("createShader failed");
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) ?? "";
      const numbered = src
        .split("\n")
        .map((l, i) => `${String(i + 1).padStart(4, " ")}| ${l}`)
        .join("\n");
      console.error(`[shader] ${log}\n${numbered}`);
      throw new Error(`Shader compile error: ${log}`);
    }
    return sh;
  }

  private link(vs: string, fs: string): WebGLProgram {
    const gl = this.gl;
    const p = gl.createProgram();
    if (!p) throw new Error("createProgram failed");
    const v = this.compile(gl.VERTEX_SHADER, vs);
    const f = this.compile(gl.FRAGMENT_SHADER, fs);
    gl.attachShader(p, v);
    gl.attachShader(p, f);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p) ?? "";
      console.error("[link]", log);
      throw new Error(`Program link error: ${log}`);
    }
    gl.deleteShader(v);
    gl.deleteShader(f);
    return p;
  }

  private uploadLut(lut: SpectralLut): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error("createTexture failed");
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      lut.size,
      lut.height,
      0,
      gl.RGBA,
      gl.FLOAT,
      lut.data,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private resize(scale: number, maxDpr: number): void {
    const gl = this.gl;
    const canvas = gl.canvas as HTMLCanvasElement;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr * scale));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr * scale));
    if (w === this.bufW && h === this.bufH) return;
    this.bufW = w;
    this.bufH = h;
    canvas.width = w;
    canvas.height = h;
  }

  /** Returns the actual drawing buffer size. */
  draw(p: RenderParams): { w: number; h: number } {
    const gl = this.gl;
    this.resize(p.renderScale, p.maxDpr ?? 1.75);
    gl.viewport(0, 0, this.bufW, this.bufH);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.prog);
    const u = this.u;
    gl.uniform2f(u.uRes, this.bufW, this.bufH);
    gl.uniform3f(u.uCamPos, p.camPos[0], p.camPos[1], p.camPos[2]);
    const b = p.basis;
    gl.uniformMatrix3fv(
      u.uCamBasis,
      false,
      new Float32Array([
        b.right[0], b.right[1], b.right[2],
        b.up[0], b.up[1], b.up[2],
        b.forward[0], b.forward[1], b.forward[2],
      ]),
    );
    gl.uniform1f(u.uTanHalf, p.tanHalf);
    gl.uniform3f(u.uBeta, p.beta[0], p.beta[1], p.beta[2]);
    gl.uniform1f(u.uGamma, p.gamma);
    gl.uniform1f(u.uSR, p.sr ? 1 : 0);
    gl.uniform1f(u.uExposure, p.exposure);
    gl.uniform2f(u.uLutRange, this.lut.logMin, this.lut.logMax);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return { w: this.bufW, h: this.bufH };
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteProgram(this.prog);
    gl.deleteTexture(this.lutTex);
    gl.deleteVertexArray(this.vao);
  }
}