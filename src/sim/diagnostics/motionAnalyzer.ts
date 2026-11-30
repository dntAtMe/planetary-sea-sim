import { SeaSimulation } from '../seaSimulation';
import { BoatSpec } from '../sailing/boatSpecs';
import { YachtState } from '../sailing/yachtPhysics';
import { BuoyState, Vec3 } from '../types';
import { clamp, normalizeAngleDeg } from '../noise';
import { PLANET_RADIUS, dot3, getTangentFrame, normalize3 } from '../planetMath';

export type AnomalyKind =
  | 'pitch-jitter'
  | 'roll-jitter'
  | 'yaw-jitter'
  | 'boom-thrash'
  | 'rudder-hunt'
  | 'heave-chatter'
  | 'water-desync'
  | 'broach-stall'
  | 'wave-spike'
  | 'wave-discontinuity'
  | 'flow-reversal';

export interface AnomalyEvent {
  kind: AnomalyKind;
  simTimeSec: number;
  severity: number; // 0..1
  detail: string;
  worldPos?: Vec3;
}

export interface YachtSkeletonSample {
  simTimeSec: number;
  // World-space 3D coordinates (radius = PLANET_RADIUS + alt)
  hullCenter: Vec3;
  bow: Vec3;
  stern: Vec3;
  keelTip: Vec3;
  masthead: Vec3;
  boomTip: Vec3;
  jibClew: Vec3;
  // Exact water surface sampled directly below bow / center / stern
  waterBow: Vec3;
  waterMid: Vec3;
  waterStern: Vec3;

  // Scalar telemetry
  altM: number;
  waterMidM: number;
  waterDesyncM: number;
  pitchDeg: number;
  rollDeg: number;
  headingDeg: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  radialVel: number;
  boomAngleRad: number;
  jibAngleRad: number;
  rudderAngleRad: number;
  boomVel: number;
  rudderVel: number;
  stwKnots: number;
  sogKnots: number;
  awaDeg: number;
  awsKnots: number;
  twsKnots: number;
  rudderStall: number;
  keelStall: number;
  mainLuff: number;
  isGrounded: boolean;
  isKnockedDown: boolean;
  isSurfing: boolean;

  // Reversal & pathology detection
  reversalFlags: AnomalyKind[];
  reversalSeverity: number; // 0..1
  hasAnomaly: boolean;
}

export interface BuoySkeletonSample {
  simTimeSec: number;
  hullCenter: Vec3;
  beaconTop: Vec3;
  waterPos: Vec3;
  pitchVel: number;
  rollVel: number;
  hasAnomaly: boolean;
}

export interface ReversalChannelConfig {
  kind: AnomalyKind;
  deadband: number;
  minFlipsInWindow: number;
}

const DEFAULT_REVERSAL_WINDOW_SEC = 1.2;

const YACHT_REVERSAL_CHANNELS: ReversalChannelConfig[] = [
  { kind: 'pitch-jitter', deadband: 0.06, minFlipsInWindow: 4 },
  { kind: 'roll-jitter', deadband: 0.07, minFlipsInWindow: 4 },
  { kind: 'yaw-jitter', deadband: 0.08, minFlipsInWindow: 4 },
  { kind: 'boom-thrash', deadband: 0.25, minFlipsInWindow: 4 },
  { kind: 'rudder-hunt', deadband: 0.28, minFlipsInWindow: 4 },
  { kind: 'heave-chatter', deadband: 0.22, minFlipsInWindow: 5 },
];

class SignFlipChannel {
  private lastSign = 0;
  private flipTimes: number[] = [];

  public reset(): void {
    this.lastSign = 0;
    this.flipTimes.length = 0;
  }

  public push(simTimeSec: number, value: number, deadband: number, windowSec: number): number {
    // Handle time reset / rewind gracefully
    if (this.flipTimes.length > 0 && simTimeSec < this.flipTimes[this.flipTimes.length - 1] - 0.5) {
      this.reset();
    }

    if (Math.abs(value) >= deadband) {
      const sign = value > 0 ? 1 : -1;
      if (this.lastSign !== 0 && sign !== this.lastSign) {
        this.flipTimes.push(simTimeSec);
      }
      this.lastSign = sign;
    }

    const cutoff = simTimeSec - windowSec;
    while (this.flipTimes.length > 0 && this.flipTimes[0] < cutoff) {
      this.flipTimes.shift();
    }
    return this.flipTimes.length;
  }
}

/**
 * Transforms a local boat-frame point (same convention as sailboatMesh.ts / overlays.ts:
 * -Z = bow, +Z = stern, +X = starboard, +Y = up) into exact 3D planet world coordinates.
 * Matches Three.js Euler(pitch, -headingRad, -roll, 'YXZ') multiplied onto tangent basis (east, up, south).
 */
function boatLocalToWorld(
  dir: Vec3,
  altM: number,
  pitchRad: number,
  headingRad: number,
  rollRad: number,
  lx: number,
  ly: number,
  lz: number
): Vec3 {
  // Euler YXZ: R = Ry(ry) * Rx(rx) * Rz(rz)
  const rx = pitchRad;
  const ry = -headingRad;
  const rz = -rollRad;

  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);

  // Step 1: Rz(rz)
  const x1 = lx * cz - ly * sz;
  const y1 = lx * sz + ly * cz;
  const z1 = lz;

  // Step 2: Rx(rx)
  const x2 = x1;
  const y2 = y1 * cx - z1 * sx;
  const z2 = y1 * sx + z1 * cx;

  // Step 3: Ry(ry)
  const ex = x2 * cy + z2 * sy;
  const ey = y2;
  const ez = -x2 * sy + z2 * cy;

  // Map tangent basis (east, up, south) into planet world coordinates
  const frame = getTangentFrame(dir);
  const R = PLANET_RADIUS + altM;
  return {
    x: dir.x * R + frame.east.x * ex + frame.up.x * ey + frame.south.x * ez,
    y: dir.y * R + frame.east.y * ex + frame.up.y * ey + frame.south.y * ez,
    z: dir.z * R + frame.east.z * ex + frame.up.z * ey + frame.south.z * ez,
  };
}

function worldPosToSurfacePoint(sim: SeaSimulation, worldPos: Vec3): { pos: Vec3; heightM: number } {
  const u = normalize3(worldPos);
  const surf = sim.sampleSurfaceAtDir(u);
  const R = PLANET_RADIUS + surf.height;
  return {
    pos: { x: u.x * R, y: u.y * R, z: u.z * R },
    heightM: surf.height,
  };
}

/**
 * Extracts world-space skeleton landmarks for the 6-DOF sailing yacht & sampled sea surface below.
 */
export function extractYachtSkeleton(
  sim: SeaSimulation,
  h: YachtState,
  spec: BoatSpec,
  boomVel = 0,
  rudderVel = 0
): Omit<YachtSkeletonSample, 'reversalFlags' | 'reversalSeverity' | 'hasAnomaly'> {
  const zBow = -spec.loaM * 0.52;
  const zStern = spec.loaM * 0.48;
  const zMast = -spec.loaM * 0.05;
  const zJibTack = -spec.loaM * 0.47;
  const jibFoot = spec.loaM * 0.40;

  const hullCenter = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, 0, 0, 0);
  const bow = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, 0, spec.freeboardM * 1.1, zBow);
  const stern = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, 0, spec.freeboardM * 0.85, zStern);
  const keelTip = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, 0, -spec.draftM, 0);
  const masthead = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, 0, spec.mastHeightM, zMast);

  // Boom & jib clew match sailboatMesh.ts convention (+angle swings aft-pointing +Z spar toward +X starboard)
  const boomTipX = Math.sin(h.boomAngleRad) * spec.boomLengthM;
  const boomTipZ = zMast + Math.cos(h.boomAngleRad) * spec.boomLengthM;
  const boomTip = boatLocalToWorld(h.dir, h.alt, h.pitch, h.headingRad, h.roll, boomTipX, spec.boomHeightM, boomTipZ);

  const jibClewX = Math.sin(h.jibAngleRad) * jibFoot;
  const jibClewZ = zJibTack + Math.cos(h.jibAngleRad) * jibFoot;
  const jibClew = boatLocalToWorld(
    h.dir,
    h.alt,
    h.pitch,
    h.headingRad,
    h.roll,
    jibClewX,
    spec.freeboardM + 0.75,
    jibClewZ
  );

  const wBow = worldPosToSurfacePoint(sim, bow);
  const wMid = worldPosToSurfacePoint(sim, hullCenter);
  const wStern = worldPosToSurfacePoint(sim, stern);

  return {
    simTimeSec: sim.simTimeSec,
    hullCenter,
    bow,
    stern,
    keelTip,
    masthead,
    boomTip,
    jibClew,
    waterBow: wBow.pos,
    waterMid: wMid.pos,
    waterStern: wStern.pos,
    altM: h.alt,
    waterMidM: wMid.heightM,
    waterDesyncM: h.alt - wMid.heightM,
    pitchDeg: (h.pitch * 180) / Math.PI,
    rollDeg: (h.roll * 180) / Math.PI,
    headingDeg: normalizeAngleDeg((h.headingRad * 180) / Math.PI),
    pitchVel: h.pitchVel,
    rollVel: h.rollVel,
    yawVel: h.yawVel,
    radialVel: h.radialVel,
    boomAngleRad: h.boomAngleRad,
    jibAngleRad: h.jibAngleRad,
    rudderAngleRad: h.rudderAngleRad,
    boomVel,
    rudderVel,
    stwKnots: h.speedThroughWaterKnots,
    sogKnots: h.speedOverGroundKnots,
    awaDeg: h.awaDeg,
    awsKnots: h.awsKnots,
    twsKnots: h.twsKnots,
    rudderStall: h.rudderStall,
    keelStall: h.keelStall,
    mainLuff: h.mainLuff,
    isGrounded: h.isGrounded,
    isKnockedDown: h.isKnockedDown,
    isSurfing: h.isSurfing,
  };
}

/**
 * Shared real-time & headless motion trail + rapid-reversal tracker.
 * Used by BOTH the Tier 1 headless CLI harness and Tier 2 WebGL split-view debug pass.
 */
export class MotionReversalTracker {
  public readonly yachtHistory: YachtSkeletonSample[] = [];
  public readonly buoyHistory: BuoySkeletonSample[] = [];
  public readonly events: AnomalyEvent[] = [];

  private readonly maxHistory: number;
  private readonly windowSec: number;
  private readonly channels = new Map<AnomalyKind, SignFlipChannel>();
  private readonly buoyPitchCh = new SignFlipChannel();
  private readonly buoyRollCh = new SignFlipChannel();

  private prevTimeSec = -1;
  private prevBoomAngle = 0;
  private prevRudderAngle = 0;

  public totalReversalSamples = 0;
  public activeReversalCount = 0;
  public activeFlags: AnomalyKind[] = [];
  public anomalyCountsByKind: Record<string, number> = {};

  constructor(maxHistory = 360, windowSec = DEFAULT_REVERSAL_WINDOW_SEC) {
    this.maxHistory = maxHistory;
    this.windowSec = windowSec;
    for (const cfg of YACHT_REVERSAL_CHANNELS) {
      this.channels.set(cfg.kind, new SignFlipChannel());
    }
  }

  public reset(): void {
    this.yachtHistory.length = 0;
    this.buoyHistory.length = 0;
    this.events.length = 0;
    for (const ch of this.channels.values()) ch.reset();
    this.buoyPitchCh.reset();
    this.buoyRollCh.reset();
    this.prevTimeSec = -1;
    this.totalReversalSamples = 0;
    this.activeReversalCount = 0;
    this.activeFlags = [];
    this.anomalyCountsByKind = {};
  }

  public sample(sim: SeaSimulation): YachtSkeletonSample {
    const h = sim.getYachtState();
    const spec = sim.getBoatSpec();
    const t = sim.simTimeSec;

    let boomVel = 0;
    let rudderVel = 0;
    if (this.prevTimeSec >= 0) {
      const dt = t - this.prevTimeSec;
      if (dt > 1e-4 && dt < 1.0) {
        boomVel = (h.boomAngleRad - this.prevBoomAngle) / dt;
        rudderVel = (h.rudderAngleRad - this.prevRudderAngle) / dt;
      }
    }
    this.prevTimeSec = t;
    this.prevBoomAngle = h.boomAngleRad;
    this.prevRudderAngle = h.rudderAngleRad;

    const base = extractYachtSkeleton(sim, h, spec, boomVel, rudderVel);

    const channelValues: Record<string, number> = {
      'pitch-jitter': h.pitchVel,
      'roll-jitter': h.rollVel,
      'yaw-jitter': h.yawVel,
      'boom-thrash': boomVel,
      'rudder-hunt': rudderVel,
      'heave-chatter': h.radialVel,
    };

    const flags: AnomalyKind[] = [];
    let severity = 0;

    for (const cfg of YACHT_REVERSAL_CHANNELS) {
      const ch = this.channels.get(cfg.kind)!;
      const flips = ch.push(t, channelValues[cfg.kind], cfg.deadband, this.windowSec);
      if (flips >= cfg.minFlipsInWindow) {
        flags.push(cfg.kind);
        severity = Math.max(severity, clamp((flips - cfg.minFlipsInWindow + 1) / 4, 0.35, 1.0));
      }
    }

    // Hull-to-sea-surface desync check (catches airborne launch / deep dive / buoyancy divergence)
    const desyncLimit = spec.freeboardM * 1.15 + 0.55;
    if (Math.abs(base.waterDesyncM) > desyncLimit) {
      flags.push('water-desync');
      severity = Math.max(severity, clamp((Math.abs(base.waterDesyncM) - desyncLimit) / 1.5, 0.45, 1.0));
    }

    // Broach / rudder stall / knockdown check
    if (h.rudderStall > 0.72 || h.isKnockedDown) {
      flags.push('broach-stall');
      severity = Math.max(severity, h.isKnockedDown ? 1.0 : 0.65);
    }

    const hasAnomaly = flags.length > 0;
    const sample: YachtSkeletonSample = {
      ...base,
      reversalFlags: flags,
      reversalSeverity: severity,
      hasAnomaly,
    };

    this.yachtHistory.push(sample);
    if (this.yachtHistory.length > this.maxHistory) {
      this.yachtHistory.shift();
    }

    if (hasAnomaly) {
      this.totalReversalSamples++;
      for (const f of flags) {
        this.anomalyCountsByKind[f] = (this.anomalyCountsByKind[f] || 0) + 1;
      }
      if (this.events.length < 400) {
        this.events.push({
          kind: flags[0],
          simTimeSec: t,
          severity,
          detail: `${flags.join(', ')} (desync=${base.waterDesyncM.toFixed(2)}m, heel=${base.rollDeg.toFixed(1)}°)`,
          worldPos: base.hullCenter,
        });
      }
    }

    this.activeFlags = flags;
    this.activeReversalCount = this.yachtHistory.reduce((acc, s) => acc + (s.hasAnomaly ? 1 : 0), 0);

    // Also sample ODAS buoy motion for 3D trails
    this.sampleBuoy(sim, sim.getBuoyState());

    return sample;
  }

  private sampleBuoy(sim: SeaSimulation, b: BuoyState): void {
    const t = sim.simTimeSec;
    const R = PLANET_RADIUS + b.alt;
    const hullCenter: Vec3 = { x: b.dir.x * R, y: b.dir.y * R, z: b.dir.z * R };
    const beaconTop = boatLocalToWorld(b.dir, b.alt, b.pitch, -b.yaw, -b.roll, 0, 3.8, 0);
    const w = worldPosToSurfacePoint(sim, hullCenter);

    const pFlips = this.buoyPitchCh.push(t, b.pitchVel, 0.12, this.windowSec);
    const rFlips = this.buoyRollCh.push(t, b.rollVel, 0.12, this.windowSec);
    const hasAnomaly = pFlips >= 5 || rFlips >= 5 || Math.abs(b.alt - w.heightM) > 1.35;

    this.buoyHistory.push({
      simTimeSec: t,
      hullCenter,
      beaconTop,
      waterPos: w.pos,
      pitchVel: b.pitchVel,
      rollVel: b.rollVel,
      hasAnomaly,
    });
    if (this.buoyHistory.length > this.maxHistory) {
      this.buoyHistory.shift();
    }
  }
}

// ============================================================================
// Wave Hovmöller (x-t) Space-Time & Sawtooth/Phase-Folding Analyzer
// ============================================================================

export interface WaveHovmollerOptions {
  startDir: Vec3;
  azimuthRad: number; // Direction of transect (0 = North, pi/2 = East)
  spanM: number;      // Total spatial length of transect (m)
  nx: number;         // Number of spatial points
  nt: number;         // Number of time steps
  dtSec: number;      // Simulation step per row (s)
}

export interface WaveHovmollerResult {
  nx: number;
  nt: number;
  dxM: number;
  dtSec: number;
  spanM: number;
  durationSec: number;
  eta: Float32Array;         // [t * nx + x] surface elevation (m)
  depth: Float32Array;       // [x] water depth (m, 0 on land)
  isLand: Uint8Array;        // [x] 1 if land
  anomalyMask: Float32Array; // [t * nx + x] 0..1 spike/discontinuity intensity
  minEtaM: number;
  maxEtaM: number;
  maxSteepness: number;      // max |dEta/dx|
  maxCurvature: number;      // max |d2Eta/dx2|
  maxTemporalJumpM: number;  // max |dEta/dt| * dt
  spikeCellCount: number;
  spikeFraction: number;
  discontinuityCount: number;
  nanCount: number;
  dominantPhaseSpeedMs: number;
  passed: boolean;
}

/**
 * Samples a 1D spherical geodesic transect over time to build a Hovmöller (x, t) wave diagram.
 * Healthy traveling waves appear as smooth diagonal stripes; sawtooth phase-folding, standing-wave
 * seams, and discontinuities light up bright red in `anomalyMask`.
 */
export function analyzeWaveHovmoller(
  sim: SeaSimulation,
  opts: WaveHovmollerOptions
): WaveHovmollerResult {
  const { startDir, azimuthRad, spanM, nx, nt, dtSec } = opts;
  const dxM = spanM / Math.max(1, nx - 1);

  const u0 = normalize3(startDir);
  const frame = getTangentFrame(u0);
  const sa = Math.sin(azimuthRad);
  const ca = Math.cos(azimuthRad);
  const tangentDir: Vec3 = {
    x: frame.east.x * sa + frame.north.x * ca,
    y: frame.east.y * sa + frame.north.y * ca,
    z: frame.east.z * sa + frame.north.z * ca,
  };

  // Precompute geodesic transect unit directions & bathymetry
  const dirs: Vec3[] = new Array(nx);
  const depth = new Float32Array(nx);
  const isLand = new Uint8Array(nx);
  for (let ix = 0; ix < nx; ix++) {
    const distM = ix * dxM;
    const ang = distM / PLANET_RADIUS;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const dir = normalize3({
      x: u0.x * c + tangentDir.x * s,
      y: u0.y * c + tangentDir.y * s,
      z: u0.z * c + tangentDir.z * s,
    });
    dirs[ix] = dir;
    const geo = sim.geography.sampleDir(dir);
    isLand[ix] = geo.isLand ? 1 : 0;
    depth[ix] = geo.depth;
  }

  const eta = new Float32Array(nt * nx);
  const anomalyMask = new Float32Array(nt * nx);

  let minEtaM = Infinity;
  let maxEtaM = -Infinity;
  let nanCount = 0;

  for (let it = 0; it < nt; it++) {
    if (it > 0) sim.step(dtSec);
    const rowOff = it * nx;
    for (let ix = 0; ix < nx; ix++) {
      if (isLand[ix]) {
        eta[rowOff + ix] = 0;
        continue;
      }
      const s = sim.sampleSurfaceAtDir(dirs[ix]);
      const h = s.height;
      if (!Number.isFinite(h)) {
        nanCount++;
        eta[rowOff + ix] = 0;
        anomalyMask[rowOff + ix] = 1.0;
      } else {
        eta[rowOff + ix] = h;
        if (h < minEtaM) minEtaM = h;
        if (h > maxEtaM) maxEtaM = h;
      }
    }
  }

  if (!Number.isFinite(minEtaM)) {
    minEtaM = -1;
    maxEtaM = 1;
  }

  const etaRange = Math.max(0.25, maxEtaM - minEtaM);
  // Physical breaking wave limit steepness is ~0.44 (Miche limit H/L ≈ 0.142 -> max slope ~0.45..0.65)
  const steepLimit = 0.85;
  // Curvature threshold catches sharp sawtooth folds / kinks
  const curvLimit = Math.max(0.28, (etaRange * 0.45) / Math.max(1.0, dxM));
  // Temporal jump threshold catches sudden phase resets / teleports
  const temporalJumpLimit = Math.max(0.45, etaRange * 0.42);

  let maxSteepness = 0;
  let maxCurvature = 0;
  let maxTemporalJumpM = 0;
  let spikeCellCount = 0;
  let discontinuityCount = 0;
  let waterCellCount = 0;

  // Estimate dominant phase speed via gradient correlation c = -(dEta/dt)/(dEta/dx)
  let cNum = 0;
  let cDen = 0;

  for (let it = 0; it < nt; it++) {
    const rowOff = it * nx;
    for (let ix = 0; ix < nx; ix++) {
      if (isLand[ix]) continue;
      waterCellCount++;

      let score = anomalyMask[rowOff + ix];

      // Spatial steepness & curvature (skip land boundaries)
      if (ix > 0 && ix < nx - 1 && !isLand[ix - 1] && !isLand[ix + 1]) {
        const hL = eta[rowOff + ix - 1];
        const hC = eta[rowOff + ix];
        const hR = eta[rowOff + ix + 1];
        const dEtaDx = (hR - hL) / (2 * dxM);
        const absSlope = Math.abs(dEtaDx);
        const d2EtaDx2 = (hR - 2 * hC + hL) / (dxM * dxM);
        const absCurv = Math.abs(d2EtaDx2);

        if (absSlope > maxSteepness) maxSteepness = absSlope;
        if (absCurv > maxCurvature) maxCurvature = absCurv;

        // Sharp sawtooth / cusp / phase-folding detector
        if (absSlope > steepLimit || absCurv > curvLimit) {
          const sScore = clamp(Math.max((absSlope - steepLimit) / 0.8, (absCurv - curvLimit) / curvLimit), 0.35, 1.0);
          score = Math.max(score, sScore);
          spikeCellCount++;
        }

        // Phase velocity correlation (only on well-sloped water interior)
        if (it > 0 && it < nt - 1) {
          const dEtaDt = (eta[(it + 1) * nx + ix] - eta[(it - 1) * nx + ix]) / (2 * dtSec);
          if (absSlope > 0.015) {
            cNum += -dEtaDt * dEtaDx;
            cDen += dEtaDx * dEtaDx;
          }
        }
      }

      // Temporal continuity check
      if (it > 0) {
        const dEta = Math.abs(eta[rowOff + ix] - eta[(it - 1) * nx + ix]);
        if (dEta > maxTemporalJumpM) maxTemporalJumpM = dEta;
        if (dEta > temporalJumpLimit) {
          score = Math.max(score, clamp((dEta - temporalJumpLimit) / temporalJumpLimit, 0.5, 1.0));
          discontinuityCount++;
        }
      }

      anomalyMask[rowOff + ix] = score;
    }
  }

  const spikeFraction = waterCellCount > 0 ? spikeCellCount / waterCellCount : 0;
  const dominantPhaseSpeedMs = cDen > 1e-6 ? cNum / cDen : 0;
  const passed = nanCount === 0 && discontinuityCount === 0 && spikeFraction < 0.015;

  return {
    nx,
    nt,
    dxM,
    dtSec,
    spanM,
    durationSec: (nt - 1) * dtSec,
    eta,
    depth,
    isLand,
    anomalyMask,
    minEtaM,
    maxEtaM,
    maxSteepness,
    maxCurvature,
    maxTemporalJumpM,
    spikeCellCount,
    spikeFraction,
    discontinuityCount,
    nanCount,
    dominantPhaseSpeedMs,
    passed,
  };
}

// ============================================================================
// Wind & Cloud-Deck Lagrangian Streakline & Reversal Analyzer
// ============================================================================

export interface StreakPoint {
  xNorm: number; // 0..1 inside local patch
  yNorm: number; // 0..1 inside local patch
  speedMs: number;
  turnDeg: number;
  isReversal: boolean;
}

export interface WindStreakline {
  layer: 'surface-10m' | 'cloud-220m';
  points: StreakPoint[];
  hasReversal: boolean;
}

export interface WindCloudFlowResult {
  patchSpanKm: number;
  gridN: number;
  cloudGrid: Float32Array;     // [gridN * gridN] cloud coverage 0..1
  pressureGrid: Float32Array;  // [gridN * gridN] hPa
  precipGrid: Float32Array;    // [gridN * gridN] 0..1
  streaks: WindStreakline[];
  meanSurfaceSpeedKt: number;
  meanCloudSpeedKt: number;
  meanVerticalShearDeg: number;
  reversalCount: number;
  nanCount: number;
  passed: boolean;
}

export function analyzeWindCloudFlow(
  sim: SeaSimulation,
  centerDir: Vec3,
  patchSpanKm = 320,
  seedGrid = 7,
  steps = 22,
  advectDtSec = 240
): WindCloudFlowResult {
  const u0 = normalize3(centerDir);
  const frame = getTangentFrame(u0);
  const halfSpanM = (patchSpanKm * 1000) * 0.5;
  // Project tangent offsets onto our miniature planet radius (1 unit ≈ 1 m on scaled sphere,
  // while weather features span ~0.1–0.6 rad on the globe). Use angular span proportional to patchSpanKm/6371km
  // so synoptic fronts & cyclones are visible at planetary scale!
  const halfSpanRad = clamp((patchSpanKm / 6371) * 2.2, 0.04, 0.45);

  const offsetToDir = (nx: number, ny: number): Vec3 => {
    const ax = (nx * 2 - 1) * halfSpanRad;
    const ay = (1 - ny * 2) * halfSpanRad; // y=0 top = North, y=1 bottom = South
    return normalize3({
      x: u0.x + frame.east.x * ax + frame.north.x * ay,
      y: u0.y + frame.east.y * ax + frame.north.y * ay,
      z: u0.z + frame.east.z * ax + frame.north.z * ay,
    });
  };

  const dirToNorm = (d: Vec3): { xNorm: number; yNorm: number } => {
    const ex = dot3(d, frame.east);
    const ny = dot3(d, frame.north);
    return {
      xNorm: (ex / halfSpanRad + 1) * 0.5,
      yNorm: (1 - ny / halfSpanRad) * 0.5,
    };
  };

  // Sample background weather/cloud/pressure field
  const gridN = 64;
  const cloudGrid = new Float32Array(gridN * gridN);
  const pressureGrid = new Float32Array(gridN * gridN);
  const precipGrid = new Float32Array(gridN * gridN);

  for (let iy = 0; iy < gridN; iy++) {
    const ny = iy / (gridN - 1);
    for (let ix = 0; ix < gridN; ix++) {
      const nx = ix / (gridN - 1);
      const d = offsetToDir(nx, ny);
      const wx = sim.sampleLocalWeatherAtDir(d);
      const idx = iy * gridN + ix;
      cloudGrid[idx] = wx.cloudCoverage;
      pressureGrid[idx] = wx.pressureHpa;
      precipGrid[idx] = wx.precipitation;
    }
  }

  const streaks: WindStreakline[] = [];
  let sumSurfKt = 0;
  let cntSurf = 0;
  let sumCloudKt = 0;
  let cntCloud = 0;
  let sumShearDeg = 0;
  let cntShear = 0;
  let reversalCount = 0;
  let nanCount = 0;

  // Compute angular advection step scale so streaklines span readable ~12-25% of patch
  const radPerMeterOnPatch = halfSpanRad / Math.max(1000, halfSpanM);

  const layers: Array<{ name: 'surface-10m' | 'cloud-220m'; altM: number }> = [
    { name: 'surface-10m', altM: 10 },
    { name: 'cloud-220m', altM: 220 },
  ];

  for (let sy = 0; sy < seedGrid; sy++) {
    for (let sx = 0; sx < seedGrid; sx++) {
      const x0 = (sx + 0.5) / seedGrid;
      const y0 = (sy + 0.5) / seedGrid;
      const startD = offsetToDir(x0, y0);

      // Compare surface vs cloud-deck direction at seed
      const ws = sim.sampleWindAtDir(startD, 10);
      const wc = sim.sampleWindAtDir(startD, 220);
      if (ws.speedMs > 0.5 && wc.speedMs > 0.5) {
        const cosA = clamp(dot3(ws.vel3D, wc.vel3D) / (ws.speedMs * wc.speedMs), -1, 1);
        sumShearDeg += (Math.acos(cosA) * 180) / Math.PI;
        cntShear++;
      }

      for (const layer of layers) {
        let curD = startD;
        let prevVel: Vec3 | null = null;
        const points: StreakPoint[] = [];
        let hasReversal = false;

        for (let k = 0; k < steps; k++) {
          const w = sim.sampleWindAtDir(curD, layer.altM);
          if (!Number.isFinite(w.speedMs) || !Number.isFinite(w.vel3D.x)) {
            nanCount++;
            break;
          }

          if (layer.name === 'surface-10m') {
            sumSurfKt += w.speedKnots;
            cntSurf++;
          } else {
            sumCloudKt += w.speedKnots;
            cntCloud++;
          }

          let turnDeg = 0;
          let isRev = false;
          if (prevVel && w.speedMs > 1.5) {
            const pLen = Math.hypot(prevVel.x, prevVel.y, prevVel.z);
            if (pLen > 1.5) {
              const cosT = clamp(dot3(prevVel, w.vel3D) / (pLen * w.speedMs), -1, 1);
              turnDeg = (Math.acos(cosT) * 180) / Math.PI;
              if (turnDeg > 55) {
                isRev = true;
                hasReversal = true;
                reversalCount++;
              }
            }
          }

          const pt = dirToNorm(curD);
          points.push({
            xNorm: pt.xNorm,
            yNorm: pt.yNorm,
            speedMs: w.speedMs,
            turnDeg,
            isReversal: isRev,
          });

          prevVel = w.vel3D;

          // Advance tracer along spherical wind velocity
          const stepRad = w.speedMs * advectDtSec * radPerMeterOnPatch * 0.42;
          const invSpd = 1 / (w.speedMs + 1e-4);
          curD = normalize3({
            x: curD.x + w.vel3D.x * invSpd * stepRad,
            y: curD.y + w.vel3D.y * invSpd * stepRad,
            z: curD.z + w.vel3D.z * invSpd * stepRad,
          });

          const nextNorm = dirToNorm(curD);
          if (nextNorm.xNorm < -0.05 || nextNorm.xNorm > 1.05 || nextNorm.yNorm < -0.05 || nextNorm.yNorm > 1.05) {
            break;
          }
        }

        streaks.push({ layer: layer.name, points, hasReversal });
      }
    }
  }

  return {
    patchSpanKm,
    gridN,
    cloudGrid,
    pressureGrid,
    precipGrid,
    streaks,
    meanSurfaceSpeedKt: cntSurf > 0 ? sumSurfKt / cntSurf : 0,
    meanCloudSpeedKt: cntCloud > 0 ? sumCloudKt / cntCloud : 0,
    meanVerticalShearDeg: cntShear > 0 ? sumShearDeg / cntShear : 0,
    reversalCount,
    nanCount,
    passed: nanCount === 0 && reversalCount === 0,
  };
}
