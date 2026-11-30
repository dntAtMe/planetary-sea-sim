import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { MotionReversalTracker } from '../sim/diagnostics/motionAnalyzer';
import { Vec3 } from '../sim/types';
import { PLANET_RADIUS, getTangentFrame, normalize3 } from '../sim/planetMath';
import { clamp } from '../sim/noise';

export type MotionDebugMode = 'off' | 'split' | 'exposure' | 'trails';
export type ExposureTintMode = 'natural' | 'chromatic';

export interface MotionDebugTelemetry {
  mode: MotionDebugMode;
  exposureSec: number;
  tintMode: ExposureTintMode;
  fps: number;
  activeReversalCount: number;
  totalReversalSamples: number;
  activeFlags: string[];
  sampleCount: number;
  simTimeSec: number;
}

const MAX_LINE_SEGS = 12000;
const LOCAL_FLOW_TRACERS = 42;
const LOCAL_FLOW_POINTS = 10;

const FULLSCREEN_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const ACCUM_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uPrevAccum;
  uniform sampler2D uCurrentFrame;
  uniform float uDt;
  uniform float uExposureSec;
  uniform float uClear;
  uniform float uTintMode; // 0 = natural long exposure, 1 = chromatic time-tint (cool old -> warm new)

  void main() {
    vec4 curr = texture2D(uCurrentFrame, vUv);
    if (uClear > 0.5) {
      gl_FragColor = vec4(curr.rgb, 1.0);
      return;
    }

    vec3 prev = texture2D(uPrevAccum, vUv).rgb;
    float expTime = max(0.08, uExposureSec);
    float alpha = clamp(1.0 - exp(-max(0.001, uDt) / expTime), 0.012, 1.0);

    if (uTintMode > 0.5) {
      // Shift aging frames gently toward cool cyan-blue so cloud/wave drift direction pops in one glance
      float coolStep = clamp(uDt * 0.85, 0.0, 0.14);
      prev = vec3(
        prev.r * (1.0 - coolStep * 0.95),
        prev.g * (1.0 - coolStep * 0.25),
        min(1.8, prev.b * (1.0 + coolStep * 0.35))
      );
      vec3 expBlend = mix(prev, curr.rgb * vec3(1.04, 1.01, 0.96), alpha);
      vec3 peakHold = max(prev * (1.0 - alpha * 0.55), curr.rgb);
      gl_FragColor = vec4(mix(expBlend, peakHold, 0.26), 1.0);
    } else {
      vec3 expBlend = mix(prev, curr.rgb, alpha);
      // Slight peak preservation keeps moving wave crests & cloud edges legible instead of muddy grey
      vec3 peakHold = max(prev * (1.0 - alpha * 0.75), curr.rgb);
      gl_FragColor = vec4(mix(expBlend, peakHold, 0.18), 1.0);
    }
  }
`;

const COMPOSITE_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uCurrentFrame;
  uniform sampler2D uAccumFrame;
  uniform sampler2D uTrailFrame;
  uniform float uMode; // 1 = split, 2 = exposure, 3 = trails

  void main() {
    vec3 curr = texture2D(uCurrentFrame, vUv).rgb;
    vec3 acc = texture2D(uAccumFrame, vUv).rgb;
    vec4 tr = texture2D(uTrailFrame, vUv);

    if (uMode < 1.5) {
      // Split view: Left = Game render + long exposure | Right = Motion trails + rapid reversals
      if (vUv.x < 0.4992) {
        gl_FragColor = vec4(acc, 1.0);
      } else if (vUv.x > 0.5008) {
        vec3 dimmed = curr * 0.24;
        vec3 outRgb = dimmed + tr.rgb * 1.15;
        gl_FragColor = vec4(outRgb, 1.0);
      } else {
        // Crisp luminous vertical split divider
        gl_FragColor = vec4(0.32, 0.74, 0.96, 1.0);
      }
    } else if (uMode < 2.5) {
      // Full-screen Long Exposure
      gl_FragColor = vec4(acc, 1.0);
    } else {
      // Full-screen Motion Trails + Reversals over dimmed render
      vec3 dimmed = curr * 0.26;
      gl_FragColor = vec4(dimmed + tr.rgb * 1.15, 1.0);
    }
  }
`;

interface LocalFlowTracer {
  altM: number;
  isCloudLayer: boolean;
  points: Vec3[];
  reversals: boolean[];
  age: number;
  maxAge: number;
}

/**
 * Tier 2 In-Engine WebGL Long-Exposure + 3D Motion Trails + Rapid Reversals Debug Pass.
 * Mirrors the side-by-side split workflow:
 *   Left:  Game render + ping-pong exponential long exposure (Natural or Chromatic Time-Tint)
 *   Right: Dimmed scene + 3D semantic skeleton trails (Hull=Cyan, Rig=Gold, Water/Wind=Emerald)
 *          + bright red rapid-reversal / stall / water-desync markers.
 */
export class MotionDebugSystem {
  public mode: MotionDebugMode = 'off';
  public exposureSec = 1.2;
  public tintMode: ExposureTintMode = 'natural';

  public readonly tracker = new MotionReversalTracker(260, 1.2);

  public readonly liveFrameTarget: THREE.WebGLRenderTarget;
  private accumA: THREE.WebGLRenderTarget;
  private accumB: THREE.WebGLRenderTarget;
  private trailTarget: THREE.WebGLRenderTarget;

  private readonly quadGeo: THREE.PlaneGeometry;
  private readonly orthoCam: THREE.OrthographicCamera;

  private readonly accumScene: THREE.Scene;
  private readonly accumMat: THREE.ShaderMaterial;

  private readonly compScene: THREE.Scene;
  private readonly compMat: THREE.ShaderMaterial;

  private readonly trailScene: THREE.Scene;
  private readonly trailGeo: THREE.BufferGeometry;
  private readonly trailPositions: Float32Array;
  private readonly trailColors: Float32Array;
  private readonly trailLines: THREE.LineSegments;

  private readonly flowTracers: LocalFlowTracer[] = [];
  private needsClear = true;
  private smoothedFps = 60;
  private lastSimTime = -1;
  private sampleAccumDt = 0;

  constructor(bufW: number, bufH: number) {
    const rtOpts: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    };

    this.liveFrameTarget = new THREE.WebGLRenderTarget(bufW, bufH, rtOpts);
    this.accumA = new THREE.WebGLRenderTarget(bufW, bufH, rtOpts);
    this.accumB = new THREE.WebGLRenderTarget(bufW, bufH, rtOpts);
    this.trailTarget = new THREE.WebGLRenderTarget(bufW, bufH, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });

    this.quadGeo = new THREE.PlaneGeometry(2, 2);
    this.orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.accumMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: ACCUM_FRAG,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uPrevAccum: { value: this.accumA.texture },
        uCurrentFrame: { value: this.liveFrameTarget.texture },
        uDt: { value: 0.016 },
        uExposureSec: { value: this.exposureSec },
        uClear: { value: 1.0 },
        uTintMode: { value: 0.0 },
      },
    });
    this.accumScene = new THREE.Scene();
    this.accumScene.add(new THREE.Mesh(this.quadGeo, this.accumMat));

    this.compMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: COMPOSITE_FRAG,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uCurrentFrame: { value: this.liveFrameTarget.texture },
        uAccumFrame: { value: this.accumA.texture },
        uTrailFrame: { value: this.trailTarget.texture },
        uMode: { value: 1.0 },
      },
    });
    this.compScene = new THREE.Scene();
    this.compScene.add(new THREE.Mesh(this.quadGeo, this.compMat));

    // Dedicated 3D trail scene sharing the main perspective camera
    this.trailScene = new THREE.Scene();
    this.trailPositions = new Float32Array(MAX_LINE_SEGS * 6);
    this.trailColors = new Float32Array(MAX_LINE_SEGS * 6);
    this.trailGeo = new THREE.BufferGeometry();
    this.trailGeo.setAttribute('position', new THREE.BufferAttribute(this.trailPositions, 3));
    this.trailGeo.setAttribute('color', new THREE.BufferAttribute(this.trailColors, 3));
    this.trailGeo.setDrawRange(0, 0);

    const trailMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.96,
      depthTest: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.trailLines = new THREE.LineSegments(this.trailGeo, trailMat);
    this.trailLines.frustumCulled = false;
    this.trailScene.add(this.trailLines);

    for (let i = 0; i < LOCAL_FLOW_TRACERS; i++) {
      const isCloud = i >= LOCAL_FLOW_TRACERS / 2;
      this.flowTracers.push({
        altM: isCloud ? 175 + (i % 5) * 28 : 8 + (i % 4) * 6,
        isCloudLayer: isCloud,
        points: [],
        reversals: [],
        age: (i / LOCAL_FLOW_TRACERS) * 3.5,
        maxAge: 2.8 + (i % 7) * 0.4,
      });
    }
  }

  public isActive(): boolean {
    return this.mode !== 'off';
  }

  public setMode(mode: MotionDebugMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.clear();
  }

  public setExposureSec(sec: number): void {
    this.exposureSec = clamp(sec, 0.25, 6.0);
  }

  public setTintMode(tint: ExposureTintMode): void {
    this.tintMode = tint;
    this.needsClear = true;
  }

  public clear(): void {
    this.needsClear = true;
    this.tracker.reset();
    for (const tr of this.flowTracers) {
      tr.points.length = 0;
      tr.reversals.length = 0;
    }
  }

  public resize(bufW: number, bufH: number): void {
    this.liveFrameTarget.setSize(bufW, bufH);
    this.accumA.setSize(bufW, bufH);
    this.accumB.setSize(bufW, bufH);
    this.trailTarget.setSize(bufW, bufH);
    this.needsClear = true;
  }

  public getTelemetry(): MotionDebugTelemetry {
    return {
      mode: this.mode,
      exposureSec: this.exposureSec,
      tintMode: this.tintMode,
      fps: Math.round(this.smoothedFps),
      activeReversalCount: this.tracker.activeReversalCount,
      totalReversalSamples: this.tracker.totalReversalSamples,
      activeFlags: [...this.tracker.activeFlags],
      sampleCount: this.tracker.yachtHistory.length,
      simTimeSec: Math.max(0, this.lastSimTime),
    };
  }

  private respawnFlowTracer(tr: LocalFlowTracer, sim: SeaSimulation, camAltM: number, idx: number): void {
    const anchor = sim.focusDir;
    const frame = getTangentFrame(anchor);
    const spanM = tr.isCloudLayer
      ? clamp(camAltM * 1.6 + 240, 220, 2600)
      : clamp(camAltM * 0.9 + 55, 45, 750);

    // Deterministic pseudo-random spread around focus so the ring covers the viewport nicely
    const h1 = Math.sin(idx * 12.9898 + sim.simTimeSec * 1.7) * 43758.5453;
    const h2 = Math.sin(idx * 78.233 + sim.simTimeSec * 2.3) * 24634.6345;
    const u1 = h1 - Math.floor(h1) - 0.5;
    const u2 = h2 - Math.floor(h2) - 0.5;

    const dir = normalize3({
      x: anchor.x + (frame.east.x * u1 + frame.north.x * u2) * (spanM / PLANET_RADIUS),
      y: anchor.y + (frame.east.y * u1 + frame.north.y * u2) * (spanM / PLANET_RADIUS),
      z: anchor.z + (frame.east.z * u1 + frame.north.z * u2) * (spanM / PLANET_RADIUS),
    });

    const R = PLANET_RADIUS + tr.altM;
    tr.points = [{ x: dir.x * R, y: dir.y * R, z: dir.z * R }];
    tr.reversals = [false];
    tr.age = 0;
  }

  private updateFlowTracers(sim: SeaSimulation, visualDt: number, camAltM: number): void {
    if (visualDt <= 1e-5) return;
    const stepScale = clamp(1.0 + (camAltM - 80) * 0.004, 1.0, 4.5);

    for (let i = 0; i < this.flowTracers.length; i++) {
      const tr = this.flowTracers[i];
      tr.age += visualDt;
      if (tr.points.length === 0 || tr.age > tr.maxAge) {
        this.respawnFlowTracer(tr, sim, camAltM, i);
        continue;
      }

      const prevPos = tr.points[tr.points.length - 1];
      const prevDir = normalize3(prevPos);
      const w = sim.sampleWindAtDir(prevDir, tr.altM);
      const R = PLANET_RADIUS + tr.altM;
      const advanceM = visualDt * (tr.isCloudLayer ? 2.4 : 1.5) * stepScale;

      const nextDir = normalize3({
        x: prevDir.x * R + w.vel3D.x * advanceM,
        y: prevDir.y * R + w.vel3D.y * advanceM,
        z: prevDir.z * R + w.vel3D.z * advanceM,
      });
      const nextPos: Vec3 = { x: nextDir.x * R, y: nextDir.y * R, z: nextDir.z * R };

      let isRev = false;
      if (tr.points.length >= 2 && w.speedMs > 1.5) {
        const p0 = tr.points[tr.points.length - 2];
        const vPrevX = prevPos.x - p0.x;
        const vPrevY = prevPos.y - p0.y;
        const vPrevZ = prevPos.z - p0.z;
        const vCurX = nextPos.x - prevPos.x;
        const vCurY = nextPos.y - prevPos.y;
        const vCurZ = nextPos.z - prevPos.z;
        const l0 = Math.hypot(vPrevX, vPrevY, vPrevZ);
        const l1 = Math.hypot(vCurX, vCurY, vCurZ);
        if (l0 > 1e-3 && l1 > 1e-3) {
          const cosA = (vPrevX * vCurX + vPrevY * vCurY + vPrevZ * vCurZ) / (l0 * l1);
          if (cosA < 0.45) isRev = true; // >63° abrupt reversal in a single frame
        }
      }

      tr.points.push(nextPos);
      tr.reversals.push(isRev);
      if (tr.points.length > LOCAL_FLOW_POINTS) {
        tr.points.shift();
        tr.reversals.shift();
      }
    }
  }

  private rebuildTrailGeometry(sim: SeaSimulation): void {
    const pos = this.trailPositions;
    const col = this.trailColors;
    let seg = 0;

    const pushSeg = (
      a: Vec3,
      b: Vec3,
      r0: number,
      g0: number,
      b0: number,
      r1 = r0,
      g1 = g0,
      b1 = b0
    ): void => {
      if (seg >= MAX_LINE_SEGS) return;
      const bi = seg * 6;
      pos[bi + 0] = a.x;
      pos[bi + 1] = a.y;
      pos[bi + 2] = a.z;
      pos[bi + 3] = b.x;
      pos[bi + 4] = b.y;
      pos[bi + 5] = b.z;

      col[bi + 0] = r0;
      col[bi + 1] = g0;
      col[bi + 2] = b0;
      col[bi + 3] = r1;
      col[bi + 4] = g1;
      col[bi + 5] = b1;
      seg++;
    };

    const pushAnomalyCross = (p: Vec3, radiusM: number, intensity: number): void => {
      const u = normalize3(p);
      const f = getTangentFrame(u);
      const r = radiusM;
      const red = 1.0 * intensity;
      const grn = 0.14 * intensity;
      const blu = 0.14 * intensity;

      pushSeg(
        { x: p.x - f.east.x * r, y: p.y - f.east.y * r, z: p.z - f.east.z * r },
        { x: p.x + f.east.x * r, y: p.y + f.east.y * r, z: p.z + f.east.z * r },
        red, grn, blu
      );
      pushSeg(
        { x: p.x - f.north.x * r, y: p.y - f.north.y * r, z: p.z - f.north.z * r },
        { x: p.x + f.north.x * r, y: p.y + f.north.y * r, z: p.z + f.north.z * r },
        red, grn, blu
      );
      pushSeg(
        { x: p.x - f.up.x * r, y: p.y - f.up.y * r, z: p.z - f.up.z * r },
        { x: p.x + f.up.x * r, y: p.y + f.up.y * r, z: p.z + f.up.z * r },
        red, grn, blu
      );
    };

    // --- 1. 6-DOF Yacht Skeleton Trails & Rapid Reversals ---
    const hist = this.tracker.yachtHistory;
    const nY = hist.length;
    if (nY >= 2) {
      const latestT = hist[nY - 1].simTimeSec;
      const trailWindowSec = Math.max(2.2, this.exposureSec * 2.8);

      for (let i = 1; i < nY; i++) {
        const a = hist[i - 1];
        const b = hist[i];
        const age = latestT - b.simTimeSec;
        if (age > trailWindowSec) continue;

        const fade = clamp(1.0 - age / trailWindowSec, 0.08, 1.0);
        const f0 = clamp(1.0 - (latestT - a.simTimeSec) / trailWindowSec, 0.06, 1.0);

        if (b.hasAnomaly) {
          // Bright red highlight on reversed / unstable segments
          const sev = clamp(0.65 + b.reversalSeverity * 0.35, 0.65, 1.0) * fade;
          pushSeg(a.bow, b.bow, sev, 0.14 * sev, 0.14 * sev);
          pushSeg(a.stern, b.stern, sev, 0.14 * sev, 0.14 * sev);
          pushSeg(a.masthead, b.masthead, sev, 0.22 * sev, 0.12 * sev);
          pushSeg(a.boomTip, b.boomTip, sev, 0.18 * sev, 0.12 * sev);
          pushAnomalyCross(b.hullCenter, 1.25, sev);
          pushAnomalyCross(b.masthead, 0.9, sev);
        } else {
          // Cyan = Body / Hull ribbons (bow, stern, keel)
          pushSeg(a.bow, b.bow, 0.18 * f0, 0.72 * f0, 0.98 * f0, 0.22 * fade, 0.78 * fade, 1.0 * fade);
          pushSeg(a.stern, b.stern, 0.12 * f0, 0.56 * f0, 0.88 * f0, 0.16 * fade, 0.64 * fade, 0.95 * fade);
          pushSeg(a.keelTip, b.keelTip, 0.08 * f0, 0.42 * f0, 0.75 * f0, 0.12 * fade, 0.48 * fade, 0.82 * fade);

          // Gold = Rig / Sails ribbons (masthead, boom tip, jib clew)
          pushSeg(a.masthead, b.masthead, 0.96 * f0, 0.74 * f0, 0.20 * f0, 1.0 * fade, 0.82 * fade, 0.28 * fade);
          pushSeg(a.boomTip, b.boomTip, 0.98 * f0, 0.58 * f0, 0.14 * f0, 1.0 * fade, 0.66 * fade, 0.20 * fade);
          pushSeg(a.jibClew, b.jibClew, 0.88 * f0, 0.82 * f0, 0.36 * f0, 0.94 * fade, 0.88 * fade, 0.42 * fade);
        }

        // Emerald = Exact sea surface directly below bow & stern (shows wave-hull tracking!)
        pushSeg(a.waterBow, b.waterBow, 0.16 * f0, 0.82 * f0, 0.58 * f0, 0.20 * fade, 0.88 * fade, 0.64 * fade);
        pushSeg(a.waterStern, b.waterStern, 0.12 * f0, 0.66 * f0, 0.48 * f0, 0.15 * fade, 0.72 * fade, 0.54 * fade);

        // Stroboscopic skeleton crossbars every 6 samples (and on the newest frame)
        if (i % 6 === 0 || i === nY - 1) {
          const skAlpha = i === nY - 1 ? 1.0 : fade * 0.55;
          const hr = b.hasAnomaly ? 1.0 : 0.36;
          const hg = b.hasAnomaly ? 0.22 : 0.85;
          const hb = b.hasAnomaly ? 0.22 : 1.0;
          pushSeg(b.stern, b.bow, hr * skAlpha, hg * skAlpha, hb * skAlpha);
          pushSeg(b.keelTip, b.masthead, 0.98 * skAlpha, 0.76 * skAlpha, 0.25 * skAlpha);
          pushSeg(b.hullCenter, b.boomTip, 1.0 * skAlpha, 0.62 * skAlpha, 0.18 * skAlpha);
          pushSeg(b.bow, b.jibClew, 0.88 * skAlpha, 0.84 * skAlpha, 0.42 * skAlpha);
          // Vertical tether showing hull-to-water offset
          pushSeg(b.waterMid, b.hullCenter, 0.22 * skAlpha, 0.92 * skAlpha, 0.62 * skAlpha);
        }
      }
    }

    // --- 2. ODAS Buoy Motion Trails ---
    const bHist = this.tracker.buoyHistory;
    const nB = bHist.length;
    if (nB >= 2) {
      const latestT = bHist[nB - 1].simTimeSec;
      const win = Math.max(2.0, this.exposureSec * 2.5);
      for (let i = 1; i < nB; i++) {
        const a = bHist[i - 1];
        const b = bHist[i];
        const age = latestT - b.simTimeSec;
        if (age > win) continue;
        const fade = clamp(1.0 - age / win, 0.08, 1.0);
        if (b.hasAnomaly) {
          pushSeg(a.beaconTop, b.beaconTop, 1.0 * fade, 0.16 * fade, 0.16 * fade);
          pushAnomalyCross(b.hullCenter, 0.85, fade);
        } else {
          pushSeg(a.hullCenter, b.hullCenter, 0.22 * fade, 0.78 * fade, 0.95 * fade);
          pushSeg(a.beaconTop, b.beaconTop, 0.98 * fade, 0.78 * fade, 0.24 * fade);
        }
      }
    }

    // --- 3. Dropped Drifter Buoy Trails ---
    for (const d of sim.drifters.drifters) {
      for (let t = 1; t < d.trailDirs.length; t++) {
        const p0 = d.trailDirs[t - 1];
        const p1 = d.trailDirs[t];
        const r0 = PLANET_RADIUS + sim.sampleSurfaceAtDir(p0).height + 0.35;
        const r1 = PLANET_RADIUS + sim.sampleSurfaceAtDir(p1).height + 0.35;
        const fade = t / d.trailDirs.length;
        pushSeg(
          { x: p0.x * r0, y: p0.y * r0, z: p0.z * r0 },
          { x: p1.x * r1, y: p1.y * r1, z: p1.z * r1 },
          0.18 * fade,
          0.86 * fade,
          0.74 * fade
        );
      }
    }

    // --- 4. Local Wind & Cloud-Deck Advection Streaklines ---
    for (const tr of this.flowTracers) {
      const pts = tr.points;
      const m = pts.length;
      for (let k = 1; k < m; k++) {
        const frac = k / (m - 1);
        const fade = frac * Math.sin(clamp(tr.age / tr.maxAge, 0, 1) * Math.PI);
        if (fade < 0.04) continue;
        if (tr.reversals[k]) {
          pushSeg(pts[k - 1], pts[k], 1.0, 0.16, 0.16);
        } else if (tr.isCloudLayer) {
          // Warm gold cloud-altitude advection streaks
          pushSeg(
            pts[k - 1],
            pts[k],
            0.95 * fade * 0.4,
            0.72 * fade * 0.4,
            0.22 * fade * 0.4,
            0.98 * fade * 0.85,
            0.78 * fade * 0.85,
            0.28 * fade * 0.85
          );
        } else {
          // Emerald/teal low-level wind flow streaks
          pushSeg(
            pts[k - 1],
            pts[k],
            0.14 * fade * 0.35,
            0.76 * fade * 0.35,
            0.62 * fade * 0.35,
            0.22 * fade * 0.82,
            0.92 * fade * 0.82,
            0.74 * fade * 0.82
          );
        }
      }
    }

    this.trailGeo.setDrawRange(0, seg * 2);
    (this.trailGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.trailGeo.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
  }

  /**
   * Executes long-exposure accumulation, 3D semantic trail rendering, and final screen composition.
   * Assumes the caller has already rendered the live frame into `this.liveFrameTarget`.
   */
  public renderComposite(
    renderer: THREE.WebGLRenderer,
    sim: SeaSimulation,
    mainCamera: THREE.PerspectiveCamera,
    realDt: number,
    simVisualDt: number,
    camAltM: number
  ): void {
    const safeRealDt = Math.max(0.001, Math.min(realDt, 0.1));
    this.smoothedFps += (1 / safeRealDt - this.smoothedFps) * 0.08;
    this.lastSimTime = sim.simTimeSec;

    // Sample skeleton & reversal history at ~30 Hz (or when sim time advances)
    this.sampleAccumDt += safeRealDt;
    if (this.sampleAccumDt >= 0.032 || this.tracker.yachtHistory.length === 0) {
      this.sampleAccumDt = 0;
      if (simVisualDt > 0 || this.tracker.yachtHistory.length === 0) {
        this.tracker.sample(sim);
      }
    }

    this.updateFlowTracers(sim, simVisualDt, camAltM);

    // Pass A: Update Ping-Pong Long-Exposure Accumulator (read accumA -> write accumB, then swap)
    this.accumMat.uniforms.uPrevAccum.value = this.accumA.texture;
    this.accumMat.uniforms.uCurrentFrame.value = this.liveFrameTarget.texture;
    this.accumMat.uniforms.uDt.value = safeRealDt;
    this.accumMat.uniforms.uExposureSec.value = this.exposureSec;
    this.accumMat.uniforms.uClear.value = this.needsClear ? 1.0 : 0.0;
    this.accumMat.uniforms.uTintMode.value = this.tintMode === 'chromatic' ? 1.0 : 0.0;
    this.needsClear = false;

    renderer.setRenderTarget(this.accumB);
    renderer.render(this.accumScene, this.orthoCam);

    // Swap ping-pong buffers so accumA always holds the latest exposure frame
    const tmp = this.accumA;
    this.accumA = this.accumB;
    this.accumB = tmp;

    // Pass B: Render 3D semantic motion trails & red reversal bursts into trailTarget
    if (this.mode === 'split' || this.mode === 'trails') {
      this.rebuildTrailGeometry(sim);
      const prevAutoClear = renderer.autoClear;
      const prevClearColor = renderer.getClearColor(new THREE.Color());
      const prevClearAlpha = renderer.getClearAlpha();

      renderer.setRenderTarget(this.trailTarget);
      renderer.setClearColor(0x000000, 0);
      renderer.autoClear = true;
      renderer.clear(true, false, false);
      renderer.render(this.trailScene, mainCamera);

      renderer.setClearColor(prevClearColor, prevClearAlpha);
      renderer.autoClear = prevAutoClear;
    }

    // Pass C: Final screen composite (Split | Exposure | Trails)
    this.compMat.uniforms.uCurrentFrame.value = this.liveFrameTarget.texture;
    this.compMat.uniforms.uAccumFrame.value = this.accumA.texture;
    this.compMat.uniforms.uTrailFrame.value = this.trailTarget.texture;
    this.compMat.uniforms.uMode.value =
      this.mode === 'split' ? 1.0 : this.mode === 'exposure' ? 2.0 : 3.0;

    renderer.setRenderTarget(null);
    renderer.render(this.compScene, this.orthoCam);
  }
}
