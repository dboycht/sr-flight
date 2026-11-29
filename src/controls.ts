import { clamp, type Vec3 } from "./physics";
import type { SimState } from "./state";

export interface InputHooks {
  onFirstInput: () => void;
  onToggleSR: () => void;
  onReset: () => void;
  onToggleHelp: () => void;
  onLockChange: (locked: boolean) => void;
  onZoom: (zoom: number) => void;
}

const MOVE_KEYS = new Set([
  "KeyW",
  "KeyA",
  "KeyS",
  "KeyD",
  "ArrowUp",
  "ArrowLeft",
  "ArrowDown",
  "ArrowRight",
  "Space",
  "ShiftLeft",
  "ShiftRight",
]);

export class Input {
  private readonly keys = new Set<string>();
  private dragging = false;
  private pointerDown = false;
  private lastX = 0;
  private lastY = 0;
  locked = false;
  private firstInputDone = false;
  private readonly sens = 0.0024;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly state: SimState,
    private readonly hooks: InputHooks,
  ) {
    window.addEventListener("keydown", this.onKeyDown);
    window.addEventListener("keyup", this.onKeyUp);
    window.addEventListener("blur", this.onBlur);
    canvas.addEventListener("pointerdown", this.onPointerDown);
    window.addEventListener("pointerup", this.onPointerUp);
    window.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("wheel", this.onWheel, { passive: false });
    document.addEventListener("pointerlockchange", this.onLockChange);
    canvas.addEventListener("click", () => {
      if (!this.locked) void this.requestLock();
    });
  }

  async requestLock(): Promise<void> {
    try {
      await this.canvas.requestPointerLock();
    } catch {
      /* headless / unsupported: drag-to-look still works */
    }
  }

  private onLockChange = (): void => {
    this.locked = document.pointerLockElement === this.canvas;
    this.hooks.onLockChange(this.locked);
  };

  private fireFirstInput(): void {
    if (this.firstInputDone) return;
    this.firstInputDone = true;
    this.hooks.onFirstInput();
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    this.fireFirstInput();
    if (e.code === "KeyP" && !e.repeat) {
      this.hooks.onToggleSR();
      return;
    }
    if (e.code === "KeyR" && !e.repeat) {
      this.hooks.onReset();
      return;
    }
    if (e.code === "KeyH" && !e.repeat) {
      this.hooks.onToggleHelp();
      return;
    }
    if (e.code === "KeyF" && !e.repeat) {
      if (document.fullscreenElement) void document.exitFullscreen();
      else void document.documentElement.requestFullscreen();
      return;
    }
    this.keys.add(e.code);
    if (MOVE_KEYS.has(e.code) || e.code === "KeyT" || e.code === "KeyX" || e.code === "KeyC") {
      e.preventDefault();
    }
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
  };

  private onBlur = (): void => {
    this.keys.clear();
    this.dragging = false;
    this.pointerDown = false;
  };

  private onPointerDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    this.fireFirstInput();
    this.pointerDown = true;
    this.dragging = true;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    if (!this.locked) void this.requestLock();
  };

  private onPointerUp = (): void => {
    this.pointerDown = false;
    this.dragging = false;
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (this.locked) {
      this.look(e.movementX, e.movementY);
      return;
    }
    if (!this.dragging || !this.pointerDown) return;
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    this.look(dx, dy);
  };

  private look(dx: number, dy: number): void {
    const s = this.sens / Math.max(1, this.state.zoomCurrent);
    this.state.yaw -= dx * s;
    this.state.pitch = clamp(this.state.pitch - dy * s, -1.45, 1.45);
  }

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    const next = clamp(this.state.zoom * Math.exp(-e.deltaY * 0.0018), 2, 32);
    this.state.zoom = next;
    this.hooks.onZoom(next);
  };

  moveLocal(): Vec3 {
    const k = this.keys;
    const x =
      (k.has("KeyD") || k.has("ArrowRight") ? 1 : 0) -
      (k.has("KeyA") || k.has("ArrowLeft") ? 1 : 0);
    const y =
      (k.has("Space") ? 1 : 0) -
      (k.has("ShiftLeft") || k.has("ShiftRight") ? 1 : 0);
    const z =
      (k.has("KeyW") || k.has("ArrowUp") ? 1 : 0) -
      (k.has("KeyS") || k.has("ArrowDown") ? 1 : 0);
    return [x, y, z];
  }

  thrustAxis(): number {
    if (this.keys.has("KeyT")) return 1;
    if (this.keys.has("KeyX")) return -1;
    return 0;
  }

  telescope(): boolean {
    return this.keys.has("KeyC");
  }
}