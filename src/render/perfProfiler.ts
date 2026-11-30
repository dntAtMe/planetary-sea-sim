import * as THREE from 'three';

export type QualityPresetId = 'low' | 'medium' | 'high' | 'ultra' | 'custom';

export interface QualitySettings {
  preset: QualityPresetId;
  /** Main scene resolution multiplier relative to CSS viewport (0.5 .. 2.0) */
  renderScale: number;
  /** Volumetric atmosphere/cloud pass resolution multiplier relative to main buffer (0.25 .. 1.0) */
  cloudResScale: number;
  /** Pass 1A seabed refraction render target scale relative to main buffer (0.25 .. 1.0) */
  seabedResScale: number;
  /** Cloud raymarch steps (8 .. 48) */
  cloudSteps: number;
  /** Sun light self-shadowing taps per cloud step (1 .. 5) */
  sunSteps: number;
  /** Rayleigh/Mie atmosphere steps (4 .. 12) */
  atmoSteps: number;
  /** Near-surface sea-fog & rain curtain steps (4 .. 16) */
  nearSteps: number;
  /** High-frequency 3D cloud erosion detail + upward AO + entry midpoint refinement */
  cloudDetail: boolean;
  /** Skip 6-cyclone spiral trig loop inside shadow taps (huge GPU win, minimal visual diff) */
  fastCloudShadow: boolean;
  /** Enable Pass 1A seabed refraction pass */
  enableSeabedPass: boolean;
  /** Enable Pass 2 volumetric clouds */
  enableClouds: boolean;
  /** Enable Pass 2 near-surface fog & rain curtains */
  enableNearVolumetrics: boolean;
  /** Enable ping-pong GPU foam advection buffer */
  enableFoamPass: boolean;
  /** Run foam advection every N frames (1 = every frame, 2 = half-rate) */
  foamInterval: number;
  /** Enable underwater sunlight caustics & raindrop micro-rings in ocean shader */
  enableOceanCaustics: boolean;
  /** Enable live 2D minimap / spectrum canvas redraws */
  enableMinimap: boolean;
  /** Max HUD DOM/minimap refresh rate (Hz, 0 = uncapped every frame) */
  hudMaxHz: number;
}

export const QUALITY_STORAGE_KEY = 'baltic-sea-sim:quality-v1';

export function buildPresetSettings(preset: Exclude<QualityPresetId, 'custom'>): QualitySettings {
  const nativeDpr = Math.min(typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1, 2);

  if (preset === 'low') {
    return {
      preset: 'low',
      renderScale: 0.8,
      cloudResScale: 0.35,
      seabedResScale: 0.5,
      cloudSteps: 16,
      sunSteps: 2,
      atmoSteps: 6,
      nearSteps: 6,
      cloudDetail: false,
      fastCloudShadow: true,
      enableSeabedPass: false,
      enableClouds: true,
      enableNearVolumetrics: true,
      enableFoamPass: true,
      foamInterval: 2,
      enableOceanCaustics: false,
      enableMinimap: true,
      hudMaxHz: 15,
    };
  }
  if (preset === 'medium') {
    return {
      preset: 'medium',
      renderScale: 1.0,
      cloudResScale: 0.5,
      seabedResScale: 0.5,
      cloudSteps: 24,
      sunSteps: 3,
      atmoSteps: 8,
      nearSteps: 8,
      cloudDetail: true,
      fastCloudShadow: true,
      enableSeabedPass: true,
      enableClouds: true,
      enableNearVolumetrics: true,
      enableFoamPass: true,
      foamInterval: 1,
      enableOceanCaustics: true,
      enableMinimap: true,
      hudMaxHz: 20,
    };
  }
  if (preset === 'high') {
    return {
      preset: 'high',
      renderScale: Math.min(nativeDpr, 1.35),
      cloudResScale: 0.7,
      seabedResScale: 0.5,
      cloudSteps: 36,
      sunSteps: 4,
      atmoSteps: 10,
      nearSteps: 12,
      cloudDetail: true,
      fastCloudShadow: true,
      enableSeabedPass: true,
      enableClouds: true,
      enableNearVolumetrics: true,
      enableFoamPass: true,
      foamInterval: 1,
      enableOceanCaustics: true,
      enableMinimap: true,
      hudMaxHz: 30,
    };
  }
  // 'ultra': matches the original full-resolution, full-step settings
  return {
    preset: 'ultra',
    renderScale: nativeDpr,
    cloudResScale: 1.0,
    seabedResScale: 1.0,
    cloudSteps: 48,
    sunSteps: 5,
    atmoSteps: 12,
    nearSteps: 16,
    cloudDetail: true,
    fastCloudShadow: false,
    enableSeabedPass: true,
    enableClouds: true,
    enableNearVolumetrics: true,
    enableFoamPass: true,
    foamInterval: 1,
    enableOceanCaustics: true,
    enableMinimap: true,
    hudMaxHz: 0,
  };
}

export function loadSavedQualitySettings(): QualitySettings {
  const defaultPreset: Exclude<QualityPresetId, 'custom'> = 'medium';
  const fallback = buildPresetSettings(defaultPreset);
  if (typeof window === 'undefined' || !window.localStorage) return fallback;

  try {
    const raw = window.localStorage.getItem(QUALITY_STORAGE_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<QualitySettings>;
    const basePreset =
      parsed.preset && parsed.preset !== 'custom' ? parsed.preset : defaultPreset;
    const base = buildPresetSettings(basePreset);
    return {
      ...base,
      ...parsed,
      renderScale: clampNum(parsed.renderScale, 0.4, 2.0, base.renderScale),
      cloudResScale: clampNum(parsed.cloudResScale, 0.25, 1.0, base.cloudResScale),
      seabedResScale: clampNum(parsed.seabedResScale, 0.25, 1.0, base.seabedResScale),
      cloudSteps: Math.round(clampNum(parsed.cloudSteps, 8, 48, base.cloudSteps)),
      sunSteps: Math.round(clampNum(parsed.sunSteps, 1, 5, base.sunSteps)),
      atmoSteps: Math.round(clampNum(parsed.atmoSteps, 4, 12, base.atmoSteps)),
      nearSteps: Math.round(clampNum(parsed.nearSteps, 4, 16, base.nearSteps)),
      foamInterval: Math.round(clampNum(parsed.foamInterval, 1, 4, base.foamInterval)),
      hudMaxHz: Math.round(clampNum(parsed.hudMaxHz, 0, 60, base.hudMaxHz)),
    };
  } catch {
    return fallback;
  }
}

export function saveQualitySettings(settings: QualitySettings): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(QUALITY_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore private-mode / quota errors
  }
}

function clampNum(v: unknown, lo: number, hi: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return Math.max(lo, Math.min(hi, v));
}

export type CpuPhaseName =
  | 'sim'
  | 'foam'
  | 'seabed'
  | 'scene'
  | 'atmo'
  | 'composite'
  | 'hud'
  | 'frameCpu';

export type GpuPassName = 'foam' | 'seabed' | 'scene' | 'atmo' | 'composite';

interface PendingGpuQuery {
  pass: GpuPassName;
  query: WebGLQuery;
}

interface DisjointTimerExt {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

export interface PerfSnapshot {
  fps: number;
  onePercentLowFps: number;
  frameMs: number;
  p95FrameMs: number;
  cpuMs: Record<CpuPhaseName, number>;
  gpuSupported: boolean;
  gpuMs: Record<GpuPassName, number>;
  gpuTotalMs: number;
  drawCalls: number;
  triangles: number;
  textures: number;
  geometries: number;
  mainBufWidth: number;
  mainBufHeight: number;
  cloudBufWidth: number;
  cloudBufHeight: number;
  seabedBufWidth: number;
  seabedBufHeight: number;
  dpr: number;
  historyFrameMs: Float32Array;
  historyHead: number;
  historyCount: number;
  frameCounter: number;
}

const HISTORY_LEN = 120;
const EMA_ALPHA = 0.14;

/**
 * Lightweight frame, CPU-phase, and WebGL2 GPU-pass profiler using
 * EXT_disjoint_timer_query_webgl2 when exposed by the browser.
 */
export class PerfProfiler {
  private readonly gl: WebGL2RenderingContext | null;
  private readonly timerExt: DisjointTimerExt | null;
  private readonly pendingQueries: PendingGpuQuery[] = [];
  private activeGpuPass: GpuPassName | null = null;
  private activeGpuQuery: WebGLQuery | null = null;
  private gpuFrameAccum: Record<GpuPassName, number> = {
    foam: 0,
    seabed: 0,
    scene: 0,
    atmo: 0,
    composite: 0,
  };

  private readonly cpuStarts: Partial<Record<CpuPhaseName, number>> = {};
  private readonly cpuMs: Record<CpuPhaseName, number> = {
    sim: 0,
    foam: 0,
    seabed: 0,
    scene: 0,
    atmo: 0,
    composite: 0,
    hud: 0,
    frameCpu: 0,
  };
  private readonly gpuMs: Record<GpuPassName, number> = {
    foam: 0,
    seabed: 0,
    scene: 0,
    atmo: 0,
    composite: 0,
  };

  private readonly historyFrameMs = new Float32Array(HISTORY_LEN);
  private historyHead = 0;
  private historyCount = 0;
  private lastFrameTimestamp = 0;
  private emaFrameMs = 16.67;
  private frameCounter = 0;

  private mainBufW = 0;
  private mainBufH = 0;
  private cloudBufW = 0;
  private cloudBufH = 0;
  private seabedBufW = 0;
  private seabedBufH = 0;
  private lastRendererInfo = { calls: 0, triangles: 0, textures: 0, geometries: 0 };

  public visible = false;

  constructor(renderer: THREE.WebGLRenderer) {
    const rawGl = renderer.getContext();
    if (typeof WebGL2RenderingContext !== 'undefined' && rawGl instanceof WebGL2RenderingContext) {
      this.gl = rawGl;
      this.timerExt = rawGl.getExtension('EXT_disjoint_timer_query_webgl2') as DisjointTimerExt | null;
    } else {
      this.gl = null;
      this.timerExt = null;
    }
  }

  public get gpuTimerSupported(): boolean {
    return !!(this.gl && this.timerExt);
  }

  public beginFrame(nowMs: number): void {
    if (this.lastFrameTimestamp > 0) {
      const dtMs = Math.max(0.1, Math.min(500, nowMs - this.lastFrameTimestamp));
      this.emaFrameMs = this.emaFrameMs * (1 - EMA_ALPHA) + dtMs * EMA_ALPHA;
      this.historyFrameMs[this.historyHead] = dtMs;
      this.historyHead = (this.historyHead + 1) % HISTORY_LEN;
      if (this.historyCount < HISTORY_LEN) this.historyCount++;
    }
    this.lastFrameTimestamp = nowMs;
    this.frameCounter++;
    this.cpuStarts.frameCpu = performance.now();
    this.pollGpuQueries();
  }

  public endFrame(renderer: THREE.WebGLRenderer): void {
    const t0 = this.cpuStarts.frameCpu;
    if (t0 !== undefined) {
      const elapsed = performance.now() - t0;
      this.cpuMs.frameCpu = this.cpuMs.frameCpu * (1 - EMA_ALPHA) + elapsed * EMA_ALPHA;
    }
    this.lastRendererInfo.calls = renderer.info.render.calls;
    this.lastRendererInfo.triangles = renderer.info.render.triangles;
    this.lastRendererInfo.textures = renderer.info.memory.textures;
    this.lastRendererInfo.geometries = renderer.info.memory.geometries;
    renderer.info.reset();
  }

  public setBufferSizes(
    mainW: number,
    mainH: number,
    cloudW: number,
    cloudH: number,
    seabedW: number,
    seabedH: number
  ): void {
    this.mainBufW = mainW;
    this.mainBufH = mainH;
    this.cloudBufW = cloudW;
    this.cloudBufH = cloudH;
    this.seabedBufW = seabedW;
    this.seabedBufH = seabedH;
  }

  public beginCpu(phase: CpuPhaseName): void {
    this.cpuStarts[phase] = performance.now();
  }

  public endCpu(phase: CpuPhaseName): void {
    const start = this.cpuStarts[phase];
    if (start === undefined) return;
    const ms = performance.now() - start;
    this.cpuMs[phase] = this.cpuMs[phase] * (1 - EMA_ALPHA) + ms * EMA_ALPHA;
  }

  public recordZeroPass(pass: GpuPassName): void {
    this.cpuMs[pass] = this.cpuMs[pass] * (1 - EMA_ALPHA);
    this.gpuMs[pass] = this.gpuMs[pass] * (1 - EMA_ALPHA);
  }

  public beginGpuPass(pass: GpuPassName): void {
    this.beginCpu(pass);
    if (!this.gl || !this.timerExt || !this.visible) return;
    if (this.activeGpuQuery || this.pendingQueries.length > 40) return;

    const q = this.gl.createQuery();
    if (!q) return;
    this.activeGpuPass = pass;
    this.activeGpuQuery = q;
    this.gl.beginQuery(this.timerExt.TIME_ELAPSED_EXT, q);
  }

  public endGpuPass(pass: GpuPassName): void {
    this.endCpu(pass);
    if (!this.gl || !this.timerExt) return;
    if (!this.activeGpuQuery || this.activeGpuPass !== pass) return;

    this.gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
    this.pendingQueries.push({ pass, query: this.activeGpuQuery });
    this.activeGpuQuery = null;
    this.activeGpuPass = null;
  }

  private pollGpuQueries(): void {
    if (!this.gl || !this.timerExt || this.pendingQueries.length === 0) return;

    const disjoint = this.gl.getParameter(this.timerExt.GPU_DISJOINT_EXT);
    while (this.pendingQueries.length > 0) {
      const head = this.pendingQueries[0];
      const available = this.gl.getQueryParameter(head.query, this.gl.QUERY_RESULT_AVAILABLE);
      if (!available) break;

      this.pendingQueries.shift();
      if (!disjoint) {
        const ns = this.gl.getQueryParameter(head.query, this.gl.QUERY_RESULT) as number;
        const ms = ns / 1e6;
        this.gpuFrameAccum[head.pass] = ms;
        this.gpuMs[head.pass] = this.gpuMs[head.pass] * (1 - EMA_ALPHA) + ms * EMA_ALPHA;
      }
      this.gl.deleteQuery(head.query);
    }
  }

  public resetHistory(): void {
    this.historyFrameMs.fill(0);
    this.historyHead = 0;
    this.historyCount = 0;
  }

  public getSnapshot(): PerfSnapshot {
    const n = this.historyCount;
    let p95 = this.emaFrameMs;
    let onePctLowFps = this.emaFrameMs > 0 ? 1000 / this.emaFrameMs : 0;

    if (n >= 4) {
      const sorted = Array.from(this.historyFrameMs.subarray(0, n)).sort((a, b) => a - b);
      p95 = sorted[Math.min(n - 1, Math.floor(n * 0.95))];
      const p99 = sorted[Math.min(n - 1, Math.floor(n * 0.99))];
      onePctLowFps = p99 > 0.01 ? 1000 / p99 : 0;
    }

    const gpuTotalMs =
      this.gpuMs.foam +
      this.gpuMs.seabed +
      this.gpuMs.scene +
      this.gpuMs.atmo +
      this.gpuMs.composite;

    return {
      fps: this.emaFrameMs > 0.01 ? 1000 / this.emaFrameMs : 0,
      onePercentLowFps: onePctLowFps,
      frameMs: this.emaFrameMs,
      p95FrameMs: p95,
      cpuMs: { ...this.cpuMs },
      gpuSupported: this.gpuTimerSupported,
      gpuMs: { ...this.gpuMs },
      gpuTotalMs,
      drawCalls: this.lastRendererInfo.calls,
      triangles: this.lastRendererInfo.triangles,
      textures: this.lastRendererInfo.textures,
      geometries: this.lastRendererInfo.geometries,
      mainBufWidth: this.mainBufW,
      mainBufHeight: this.mainBufH,
      cloudBufWidth: this.cloudBufW,
      cloudBufHeight: this.cloudBufH,
      seabedBufWidth: this.seabedBufW,
      seabedBufHeight: this.seabedBufH,
      dpr: typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
      historyFrameMs: this.historyFrameMs,
      historyHead: this.historyHead,
      historyCount: this.historyCount,
      frameCounter: this.frameCounter,
    };
  }
}
