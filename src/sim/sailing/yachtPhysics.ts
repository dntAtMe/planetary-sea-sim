import { BalticGeography } from '../balticGeography';
import { OceanWaveEngine } from '../oceanWaveEngine';
import { WindEngine } from '../windEngine';
import { Vec3 } from '../types';
import { angleDiffRad, clamp, normalizeAngleDeg, smoothstep } from '../noise';
import { PLANET_RADIUS, advanceOnSphere, dot3, getTangentFrame, normalize3 } from '../planetMath';
import { BOAT_SPECS, BoatClassId, BoatSpec, ReefLevel } from './boatSpecs';
import { airDensityKgM3, computeSailAerodynamics } from './sailAero';
import { computeHullHydrodynamics } from './hullHydro';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MS_TO_KNOTS = 1.943844;
const TWO_PI = Math.PI * 2;
const MAX_SUB_DT = 0.016; // <= 0.02s for rock-solid stiff buoyancy & righting stability

export type AutopilotMode = 'off' | 'heading' | 'wind';

export interface YachtControls {
  rudderInput: number; // -1..+1 (+1 = turn starboard / right, -1 = turn port / left)
  mainSheet: number; // 0..1 (0 = tight centerline, 1 = fully eased)
  jibSheet: number; // 0..1 (0 = tight, 1 = fully eased)
  mainReef: ReefLevel; // 0 = Full, 1 = Reef 1, 2 = Reef 2, 3 = Furled/Down
  jibFurled: boolean;
  engineThrottle: number; // -0.4..+1.0
  autoTrim: boolean;
  autopilot: AutopilotMode;
  targetHeadingDeg: number;
  targetAwaDeg: number;
}

export interface YachtState {
  // Core rigid-body & TestHull-compatible fields
  active: boolean;
  boatClass: BoatClassId;
  dir: Vec3;
  alt: number;
  vel3D: Vec3;
  radialVel: number;
  headingRad: number; // 0 = Local North, pi/2 = Local East
  pitch: number; // rad (+ = bow up)
  roll: number; // rad (+ = heel to starboard)
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  speedThroughWaterKnots: number;
  speedOverGroundKnots: number;
  heelDeg: number;
  sailsUp: boolean;
  rudderInput: number;
  rudderAngleRad: number;
  boomAngleRad: number;
  jibAngleRad: number;

  // Rich sailing telemetry (for 3D rig animation & Nautical HUD)
  vmgKnots: number;
  leewayDeg: number;
  awaDeg: number; // -180..+180 (+ = wind from starboard bow, - = port bow)
  awsKnots: number;
  twaDeg: number; // -180..+180
  twsKnots: number;
  mainAlphaDeg: number;
  jibAlphaDeg: number;
  mainLuff: number; // 0..1
  jibLuff: number; // 0..1
  mainStall: number; // 0..1
  jibStall: number; // 0..1
  mainSheet: number;
  jibSheet: number;
  mainReef: ReefLevel;
  jibFurled: boolean;
  engineThrottle: number;
  rudderStall: number; // 0..1 (broach indicator)
  keelStall: number; // 0..1
  weatherHelmNm: number; // positive = wants to round up into wind
  underKeelClearanceM: number;
  isGrounded: boolean;
  isSurfing: boolean;
  isKnockedDown: boolean;
  airDensityKgM3: number;
  trimAdvice: string;
}

function wrapRadSigned(rad: number): number {
  let a = rad % TWO_PI;
  if (a > Math.PI) a -= TWO_PI;
  if (a < -Math.PI) a += TWO_PI;
  return a;
}

function safeFinite(val: number, fallback = 0): number {
  return Number.isFinite(val) ? val : fallback;
}

/**
 * 100% renderer-independent 6-DOF Naval Architecture & Sailing Physics Engine
 * operating natively on the curved spherical planet.
 */
export class YachtPhysicsEngine {
  public spec: BoatSpec;
  public state: YachtState;
  public controls: YachtControls;

  private geography: BalticGeography;
  private ocean: OceanWaveEngine;
  private wind: WindEngine;

  constructor(
    geography: BalticGeography,
    ocean: OceanWaveEngine,
    wind: WindEngine,
    initialClass: BoatClassId = 'light-racer'
  ) {
    this.geography = geography;
    this.ocean = ocean;
    this.wind = wind;
    this.spec = BOAT_SPECS[initialClass];

    this.controls = {
      rudderInput: 0,
      mainSheet: 0.35,
      jibSheet: 0.35,
      mainReef: 0,
      jibFurled: false,
      engineThrottle: 0,
      autoTrim: true,
      autopilot: 'off',
      targetHeadingDeg: 320,
      targetAwaDeg: 50,
    };

    this.state = {
      active: true,
      boatClass: initialClass,
      dir: { x: 0, y: 0.45, z: 0.89 },
      alt: 0,
      vel3D: { x: 0, y: 0, z: 0 },
      radialVel: 0,
      headingRad: 320 * DEG2RAD,
      pitch: 0,
      roll: 0,
      pitchVel: 0,
      rollVel: 0,
      yawVel: 0,
      speedThroughWaterKnots: 0,
      speedOverGroundKnots: 0,
      heelDeg: 0,
      sailsUp: true,
      rudderInput: 0,
      rudderAngleRad: 0,
      boomAngleRad: 0.35,
      jibAngleRad: 0.35,

      vmgKnots: 0,
      leewayDeg: 0,
      awaDeg: 0,
      awsKnots: 0,
      twaDeg: 0,
      twsKnots: 0,
      mainAlphaDeg: 0,
      jibAlphaDeg: 0,
      mainLuff: 0,
      jibLuff: 0,
      mainStall: 0,
      jibStall: 0,
      mainSheet: 0.35,
      jibSheet: 0.35,
      mainReef: 0,
      jibFurled: false,
      engineThrottle: 0,
      rudderStall: 0,
      keelStall: 0,
      weatherHelmNm: 0,
      underKeelClearanceM: 25,
      isGrounded: false,
      isSurfing: false,
      isKnockedDown: false,
      airDensityKgM3: airDensityKgM3(1013.25, 16.0),
      trimAdvice: 'Optimal Trim',
    };
  }

  /**
   * Switches boat class seamlessly in-place while preserving current position,
   * heading, and smooth motion.
   */
  public setBoatClass(id: BoatClassId): void {
    const nextSpec = BOAT_SPECS[id];
    if (!nextSpec) return;
    this.spec = nextSpec;
    this.state.boatClass = id;
    // Gently damp angular rates to prevent inertia jump on swap
    this.state.rollVel *= 0.4;
    this.state.pitchVel *= 0.4;
    this.state.yawVel *= 0.5;
    this.state.radialVel *= 0.4;
  }

  /**
   * Places the yacht cleanly on the local sea surface at `dir` with `headingRad`.
   */
  public placeAt(dir: Vec3, headingRad: number, simTimeSec: number): void {
    const u = normalize3(dir);
    const s = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    const geo = this.geography.sampleDir(u);

    let h = headingRad % TWO_PI;
    if (h < 0) h += TWO_PI;

    this.state.dir = u;
    this.state.alt = s.height;
    this.state.vel3D = { ...s.current3D };
    this.state.radialVel = 0;
    this.state.headingRad = h;
    this.state.pitch = 0;
    this.state.roll = 0;
    this.state.pitchVel = 0;
    this.state.rollVel = 0;
    this.state.yawVel = 0;
    this.state.rudderAngleRad = 0;
    this.state.speedThroughWaterKnots = 0;
    this.state.speedOverGroundKnots =
      Math.hypot(s.current3D.x, s.current3D.y, s.current3D.z) * MS_TO_KNOTS;
    this.state.heelDeg = 0;
    this.state.isKnockedDown = false;
    this.state.isSurfing = false;
    const effDepth = Math.max(0, -geo.elevation + this.ocean.seaLevelM);
    this.state.underKeelClearanceM = effDepth - this.spec.draftM;
    this.state.isGrounded = this.state.underKeelClearanceM < 0 || geo.isLand;

    this.controls.targetHeadingDeg = normalizeAngleDeg(h * RAD2DEG);
  }

  public getHeadingDeg(): number {
    return normalizeAngleDeg(this.state.headingRad * RAD2DEG);
  }

  /**
   * Advances the 6-DOF sailing physics using sub-stepped semi-implicit integration
   * with added-mass denominators for stability across calm air, gales, knockdowns,
   * grounding, and time acceleration.
   */
  public step(
    dt: number,
    simTimeSec: number,
    pressureHpa = 1013.25,
    airTempC = 16.0
  ): YachtState {
    const st = this.state;
    if (!st.active || !Number.isFinite(dt) || dt <= 0) {
      return st;
    }

    const totalDt = clamp(dt, 0.0005, 0.25);
    const nSteps = Math.max(1, Math.ceil(totalDt / MAX_SUB_DT));
    const subDt = totalDt / nSteps;

    // Sanitize controls
    this.controls.mainSheet = clamp(safeFinite(this.controls.mainSheet, 0.35), 0, 1);
    this.controls.jibSheet = clamp(safeFinite(this.controls.jibSheet, 0.35), 0, 1);
    this.controls.rudderInput = clamp(safeFinite(this.controls.rudderInput, 0), -1, 1);
    this.controls.engineThrottle = clamp(safeFinite(this.controls.engineThrottle, 0), -0.4, 1.0);

    const spec = this.spec;
    const mSurge = spec.massKg + spec.addedMassSurge;
    const mSway = spec.massKg + spec.addedMassSway;
    const mHeave = spec.massKg + spec.addedMassHeave;
    const iRoll = spec.ixx;
    const iPitch = spec.iyy;
    const iYaw = spec.izz;

    let lastAero = null as ReturnType<typeof computeSailAerodynamics> | null;
    let lastHydro = null as ReturnType<typeof computeHullHydrodynamics> | null;
    let effRudderInput = this.controls.rudderInput;

    for (let stepIdx = 0; stepIdx < nSteps; stepIdx++) {
      const tStep = simTimeSec + stepIdx * subDt;
      const u = st.dir;
      const frame = getTangentFrame(u);

      const sh = Math.sin(st.headingRad);
      const ch = Math.cos(st.headingRad);
      const fwd: Vec3 = {
        x: frame.east.x * sh + frame.north.x * ch,
        y: frame.east.y * sh + frame.north.y * ch,
        z: frame.east.z * sh + frame.north.z * ch,
      };
      const rgt: Vec3 = {
        x: frame.east.x * ch - frame.north.x * sh,
        y: frame.east.y * ch - frame.north.y * sh,
        z: frame.east.z * ch - frame.north.z * sh,
      };

      // 1. Evaluate 3D Sail & Rig Aerodynamics
      const aero = computeSailAerodynamics({
        spec,
        wind: this.wind,
        dir: u,
        fwd,
        rgt,
        up: frame.up,
        vel3D: st.vel3D,
        radialVel: st.radialVel,
        pitch: st.pitch,
        roll: st.roll,
        pitchVel: st.pitchVel,
        rollVel: st.rollVel,
        yawVel: st.yawVel,
        mainSheet: this.controls.mainSheet,
        jibSheet: this.controls.jibSheet,
        mainReef: this.controls.mainReef,
        jibFurled: this.controls.jibFurled,
        prevBoomAngleRad: st.boomAngleRad,
        prevJibAngleRad: st.jibAngleRad,
        simTimeSec: tStep,
        pressureHpa,
        airTempC,
      });
      lastAero = aero;

      // 2. Auto-Trim (smoothly optimizes sheet trim for AWA and feathers mainsheet in heavy gusts)
      if (this.controls.autoTrim) {
        const absAwa = Math.abs(aero.awaRad);
        const absHeelDeg = Math.abs(st.roll * RAD2DEG);
        // Target optimal angle of attack ~16.5° main, ~15.5° jib
        const gustEase = smoothstep(25, 42, absHeelDeg) * 0.42;
        const targetMainLimit = clamp(absAwa - 16.5 * DEG2RAD, 0.08, 1.46);
        const targetMainSheet = clamp((targetMainLimit - 0.08) / 1.38 + gustEase, 0, 1);

        const targetJibLimit = clamp(absAwa - 15.5 * DEG2RAD, 0.14, 1.44);
        const targetJibSheet = clamp((targetJibLimit - 0.14) / 1.30 + gustEase * 0.25, 0, 1);

        const trimAlpha = 1 - Math.exp(-subDt * 2.8);
        this.controls.mainSheet += (targetMainSheet - this.controls.mainSheet) * trimAlpha;
        this.controls.jibSheet += (targetJibSheet - this.controls.jibSheet) * trimAlpha;
      }

      // 3. Autopilot (Off / Compass Heading / Wind-Vane AWA)
      // At sailing speeds, cap autopilot helm below rudder stall angle (~22°) like a skilled helmsman
      const vBoatSpeed = Math.hypot(st.vel3D.x, st.vel3D.y, st.vel3D.z);
      const apMaxCmd = 1.0 - smoothstep(1.5, 4.0, vBoatSpeed) * 0.34;
      if (this.controls.autopilot === 'heading') {
        const targetRad = normalizeAngleDeg(this.controls.targetHeadingDeg) * DEG2RAD;
        const err = angleDiffRad(targetRad, st.headingRad);
        effRudderInput = clamp(err * 1.45 - st.yawVel * 1.35, -apMaxCmd, apMaxCmd);
      } else if (this.controls.autopilot === 'wind') {
        const targetAwaRad = clamp(this.controls.targetAwaDeg, -175, 175) * DEG2RAD;
        // If current AWA is wider than target AWA (e.g. +55° vs +45°), turn starboard (+1) to head up
        const err = angleDiffRad(aero.awaRad, targetAwaRad);
        effRudderInput = clamp(err * 1.35 - st.yawVel * 1.25, -apMaxCmd, apMaxCmd);
      } else {
        effRudderInput = this.controls.rudderInput;
      }

      // Smooth steering helm servo
      const targetRudderRad = effRudderInput * spec.maxRudderRad;
      const rudderAlpha = 1 - Math.exp(-subDt * 12.0);
      st.rudderAngleRad += (targetRudderRad - st.rudderAngleRad) * rudderAlpha;

      // Smooth boom & jib visual angles toward aerodynamic equilibrium
      const sailSwingAlpha = 1 - Math.exp(-subDt * 7.5);
      st.boomAngleRad += (aero.mainBoomRad - st.boomAngleRad) * sailSwingAlpha;
      st.jibAngleRad += (aero.jibAngleRad - st.jibAngleRad) * sailSwingAlpha;

      // 4. Evaluate 10-Station Buoyancy, Hydrodynamics, Keel, Rudder & Tidal Grounding
      const hydro = computeHullHydrodynamics({
        spec,
        geography: this.geography,
        ocean: this.ocean,
        dir: u,
        alt: st.alt,
        fwd,
        rgt,
        vel3D: st.vel3D,
        radialVel: st.radialVel,
        pitch: st.pitch,
        roll: st.roll,
        pitchVel: st.pitchVel,
        rollVel: st.rollVel,
        yawVel: st.yawVel,
        rudderAngleRad: st.rudderAngleRad,
        engineThrottle: this.controls.engineThrottle,
        awaRad: aero.awaRad,
        simTimeSec: tStep,
      });
      lastHydro = hydro;

      // 5. Sum 6-DOF Forces & Torques and Integrate (Semi-Implicit Euler with Added Mass)
      const fxTotal = aero.fx + hydro.fx;
      const fyTotal = aero.fy + hydro.fy;
      const fzTotal = aero.fz + hydro.fz;

      const mxTotal = aero.mx + hydro.mx;
      const myTotal = aero.my + hydro.my;
      const mzTotal = aero.mz + hydro.mz;

      // Linear accelerations (clamped defensively against extreme transient impulses)
      const aFwd = clamp(fxTotal / mSurge, -25, 25);
      const aSide = clamp(fyTotal / mSway, -25, 25);
      const aUp = clamp(fzTotal / mHeave, -35, 35);

      // Update world tangent velocity
      st.vel3D.x += (fwd.x * aFwd + rgt.x * aSide) * subDt;
      st.vel3D.y += (fwd.y * aFwd + rgt.y * aSide) * subDt;
      st.vel3D.z += (fwd.z * aFwd + rgt.z * aSide) * subDt;

      // Cap extreme velocity defensively (~32 kt max physical envelope)
      const vMag = Math.hypot(st.vel3D.x, st.vel3D.y, st.vel3D.z);
      if (vMag > 18.0) {
        const sc = 18.0 / vMag;
        st.vel3D.x *= sc;
        st.vel3D.y *= sc;
        st.vel3D.z *= sc;
      }

      // Heave integration
      st.radialVel = clamp(st.radialVel + aUp * subDt, -12, 12);
      st.alt += st.radialVel * subDt;
      // Keep altitude tethered within physical sea-surface band
      st.alt = clamp(st.alt, hydro.meanWaterHeight - 4.5, hydro.meanWaterHeight + 5.5);

      // Angular accelerations
      const aRoll = clamp(mxTotal / iRoll, -12, 12);
      const aPitch = clamp(myTotal / iPitch, -10, 10);
      const aYaw = clamp(mzTotal / iYaw, -8, 8);

      st.rollVel = clamp(st.rollVel + aRoll * subDt, -4.5, 4.5);
      st.pitchVel = clamp(st.pitchVel + aPitch * subDt, -3.5, 3.5);
      st.yawVel = clamp(st.yawVel + aYaw * subDt, -2.5, 2.5);

      // Allow authentic knockdowns up to ~115° (so ballast keel visibly rights the boat!),
      // while preventing permanent upside-down lock beyond AVS
      const maxRoll = Math.min(spec.avsRad * 0.96, 112 * DEG2RAD);
      st.roll = clamp(st.roll + st.rollVel * subDt, -maxRoll, maxRoll);
      if (Math.abs(st.roll) >= maxRoll - 1e-4) st.rollVel *= 0.25;

      st.pitch = clamp(st.pitch + st.pitchVel * subDt, -0.72, 0.72);
      if (Math.abs(st.pitch) >= 0.719) st.pitchVel *= 0.25;

      // 6. Advance Position on Curved Spherical Planet + Parallel-Transport Heading & Velocity
      const nextDir = advanceOnSphere(u, st.vel3D, subDt, PLANET_RADIUS);
      const nextGeo = this.geography.sampleDir(nextDir);

      // Prevent clipping deep onto dry land while allowing real shallow tidal grounding
      if (nextGeo.isLand && nextGeo.coastSdf > 1.8) {
        st.vel3D.x *= -0.18;
        st.vel3D.y *= -0.18;
        st.vel3D.z *= -0.18;
      } else {
        st.dir = nextDir;
      }

      // Project velocity strictly tangent to the new sphere normal
      const uNew = st.dir;
      const vn = dot3(st.vel3D, uNew);
      st.vel3D.x -= vn * uNew.x;
      st.vel3D.y -= vn * uNew.y;
      st.vel3D.z -= vn * uNew.z;

      // Parallel-transport old forward axis into new local tangent frame before applying yaw
      const nextFrame = getTangentFrame(uNew);
      const fE = dot3(fwd, nextFrame.east);
      const fN = dot3(fwd, nextFrame.north);
      const transportedHeading =
        Math.hypot(fE, fN) > 1e-4 ? Math.atan2(fE, fN) : st.headingRad;

      let nextHeading = (transportedHeading + st.yawVel * subDt) % TWO_PI;
      if (nextHeading < 0) nextHeading += TWO_PI;
      st.headingRad = nextHeading;

      // Final NaN/Infinity defensive guard on every substep
      if (
        !Number.isFinite(st.alt) ||
        !Number.isFinite(st.roll) ||
        !Number.isFinite(st.pitch) ||
        !Number.isFinite(st.headingRad) ||
        !Number.isFinite(st.vel3D.x) ||
        !Number.isFinite(st.vel3D.y) ||
        !Number.isFinite(st.vel3D.z)
      ) {
        st.alt = safeFinite(hydro.meanWaterHeight, 0);
        st.radialVel = 0;
        st.roll = 0;
        st.pitch = 0;
        st.rollVel = 0;
        st.pitchVel = 0;
        st.yawVel = 0;
        st.vel3D = { x: 0, y: 0, z: 0 };
        st.headingRad = safeFinite(st.headingRad, 0);
      }
    }

    // =========================================================================
    // Update Telemetry Snapshot
    // =========================================================================
    if (lastAero && lastHydro) {
      const stwMs = Math.hypot(lastHydro.vFwdWater, lastHydro.vSideWater);
      const sogMs = Math.hypot(st.vel3D.x, st.vel3D.y, st.vel3D.z);

      st.speedThroughWaterKnots = stwMs * MS_TO_KNOTS;
      st.speedOverGroundKnots = sogMs * MS_TO_KNOTS;
      st.heelDeg = st.roll * RAD2DEG;
      st.sailsUp = this.controls.mainReef < 3 || !this.controls.jibFurled;
      st.rudderInput = effRudderInput;

      // VMG directly upwind (|TWA| <= 90°) or directly downwind (|TWA| > 90°)
      const twa = wrapRadSigned(lastAero.twaRad);
      const vUpwindMs =
        lastHydro.vFwdWater * Math.cos(twa) + lastHydro.vSideWater * Math.sin(twa);
      const vmgMs = Math.abs(twa) <= Math.PI * 0.5 ? vUpwindMs : -vUpwindMs;
      st.vmgKnots = vmgMs * MS_TO_KNOTS;

      st.leewayDeg = lastHydro.leewayDeg;
      st.awaDeg = wrapRadSigned(lastAero.awaRad) * RAD2DEG;
      st.awsKnots = lastAero.awsMs * MS_TO_KNOTS;
      st.twaDeg = twa * RAD2DEG;
      st.twsKnots = lastAero.twsMs * MS_TO_KNOTS;

      st.mainAlphaDeg = lastAero.mainAlphaDeg;
      st.jibAlphaDeg = lastAero.jibAlphaDeg;
      st.mainLuff = lastAero.mainLuff;
      st.jibLuff = lastAero.jibLuff;
      st.mainStall = lastAero.mainStall;
      st.jibStall = lastAero.jibStall;

      st.mainSheet = this.controls.mainSheet;
      st.jibSheet = this.controls.jibSheet;
      st.mainReef = this.controls.mainReef;
      st.jibFurled = this.controls.jibFurled;
      st.engineThrottle = this.controls.engineThrottle;

      st.rudderStall = lastHydro.rudderStall;
      st.keelStall = lastHydro.keelStall;
      st.weatherHelmNm = lastAero.sailWeatherHelmNm + lastHydro.hydroWeatherHelmNm;
      st.underKeelClearanceM = lastHydro.underKeelClearanceM;
      st.isGrounded = lastHydro.isGrounded;
      st.isSurfing = lastHydro.isSurfing;
      st.isKnockedDown = Math.abs(st.heelDeg) >= 62.0;
      st.airDensityKgM3 = lastAero.airDensity;

      st.trimAdvice = this.computeTrimAdvice(st);
    }

    return st;
  }

  private computeTrimAdvice(st: YachtState): string {
    const absHeel = Math.abs(st.heelDeg);
    const absAwa = Math.abs(st.awaDeg);
    const motoring = Math.abs(st.engineThrottle) > 0.06;

    if (st.isGrounded) return 'Aground!';
    if (st.isKnockedDown) return 'Knocked Down!';
    if (st.rudderStall > 0.62 && absHeel > 34) return 'Broach Risk!';
    if (!st.sailsUp) return motoring ? 'Motoring' : 'Bare Poles';
    if (absHeel > 33 && st.mainReef < 2) return 'Overpowered — Reef!';
    if (st.isSurfing) return 'Surfing!';
    if (st.twsKnots < 2.2) return motoring ? 'Motoring' : 'Light Air';
    if (absAwa < 26 && st.speedThroughWaterKnots < 1.8 && !motoring) return 'In Irons';

    // Weighted active sail luff/stall evaluation
    const mainActive = st.mainReef < 3;
    const jibActive = !st.jibFurled;
    let luffSum = 0;
    let stallSum = 0;
    let activeW = 0;
    if (mainActive) {
      luffSum += st.mainLuff * 0.6;
      stallSum += st.mainStall * 0.6;
      activeW += 0.6;
    }
    if (jibActive) {
      luffSum += st.jibLuff * 0.4;
      stallSum += st.jibStall * 0.4;
      activeW += 0.4;
    }
    const avgLuff = activeW > 0 ? luffSum / activeW : 0;
    const avgStall = activeW > 0 ? stallSum / activeW : 0;

    if (avgLuff > 0.34) return 'Luffing — Sheet In';
    if (avgStall > 0.45) return 'Stalled — Ease Sheet';
    if (motoring) return 'Motor-Sailing';
    return 'Optimal Trim';
  }
}
