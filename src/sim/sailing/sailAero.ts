import { WindEngine } from '../windEngine';
import { Vec3 } from '../types';
import { clamp, smoothstep } from '../noise';
import { dot3 } from '../planetMath';
import { BoatSpec, REEF_AREA_FACTOR, REEF_CE_Z_FACTOR, ReefLevel } from './boatSpecs';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const R_DRY_AIR = 287.05; // J/(kg·K)

// 5 spanwise integration strips for Mainsail (tapered trapezoidal planform with roach)
const MAIN_STRIP_V = [0.10, 0.30, 0.50, 0.72, 0.90];
const MAIN_STRIP_AREA_W = [0.275, 0.255, 0.215, 0.160, 0.095]; // sums to 1.000

// 4 spanwise integration strips for Jib/Genoa (deck-sweeping high-aspect triangle)
const JIB_STRIP_V = [0.12, 0.36, 0.62, 0.86];
const JIB_STRIP_AREA_W = [0.34, 0.30, 0.22, 0.14]; // sums to 1.00

// 3 spanwise strips for Asymmetric Gennaker
const GENN_STRIP_V = [0.18, 0.50, 0.82];
const GENN_STRIP_AREA_W = [0.34, 0.40, 0.26]; // sums to 1.00

export interface SailAeroInput {
  spec: BoatSpec;
  wind: WindEngine;
  dir: Vec3;
  fwd: Vec3;
  rgt: Vec3;
  up: Vec3;
  vel3D: Vec3;
  radialVel: number;
  pitch: number;
  roll: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  mainSheet: number; // 0 = tight centerline, 1 = eased out
  jibSheet: number; // 0 = tight, 1 = eased out
  vang?: number; // 0 = eased (twisted open head), 1 = tight (flat leech)
  outhaul?: number; // 0 = deep full draft, 1 = flat depowered sail
  mainReef: ReefLevel;
  jibFurled: boolean;
  jibFurl?: number; // Continuous 0..1 deployment (1 = full jib, 0 = furled)
  gennakerUp?: boolean;
  gennakerSheet?: number; // 0..1
  prevBoomAngleRad: number;
  prevJibAngleRad: number;
  prevGennAngleRad?: number;
  simTimeSec: number;
  pressureHpa: number;
  airTempC: number;
}

export interface SailAeroResult {
  // Total aerodynamic forces (N) in boat body frame (+x fwd, +y stbd, +z up)
  fx: number;
  fy: number;
  fz: number;
  // Total aerodynamic torques (N·m): mx = roll (+stbd), my = pitch (+bow up), mz = yaw (+turn stbd)
  mx: number;
  my: number;
  mz: number;

  // Wind telemetry (at fixed mid-rig height, invariant to reefing)
  awaRad: number; // -pi..+pi (+ = from starboard bow)
  awsMs: number;
  twaRad: number; // -pi..+pi (+ = true wind from starboard)
  twsMs: number;

  // Per-sail geometry & aerodynamic telemetry
  mainBoomRad: number;
  jibAngleRad: number;
  gennakerAngleRad: number;
  mainAlphaDeg: number;
  jibAlphaDeg: number;
  mainLuff: number; // 0..1
  jibLuff: number; // 0..1
  gennakerLuff: number; // 0..1
  mainStall: number; // 0..1
  jibStall: number; // 0..1
  mainDriveN: number;
  jibDriveN: number;
  gennakerDriveN: number;
  slotEfficiency: number; // 0..1 live jib-main slot boost telemetry
  sailWeatherHelmNm: number;
  airDensity: number;
}

interface StripAggregate {
  fx: number;
  fy: number;
  fz: number;
  mx: number;
  my: number;
  mz: number;
  angleRad: number;
  alphaRad: number;
  luff: number;
  stall: number;
  backed: boolean;
}

/**
 * Computes dry-air density (kg/m³) via the ideal gas law:
 * rho = P_pa / (R_specific * T_K), clamped to realistic marine bounds [1.05, 1.45].
 */
export function airDensityKgM3(pressureHpa: number, airTempC: number): number {
  const pPa = clamp(pressureHpa, 870, 1080) * 100.0;
  const tK = clamp(airTempC, -40, 55) + 273.15;
  return clamp(pPa / (R_DRY_AIR * tK), 1.05, 1.45);
}

/**
 * Evaluates ORC/Hazen-inspired soft-sail airfoil CL(alpha) and CD(alpha) across 0..pi
 * with explicit aspect-ratio induced drag C_Di = CL² / (pi * AR_eff * e) and camber (outhaul) control.
 */
function sailLiftDragCoeffs(
  alphaRad: number,
  kind: 'main' | 'jib' | 'gennaker',
  aspectRatioEff: number,
  camberDepth: number // 0 = flat (outhaul tight), 1 = full deep draft (outhaul eased)
): { cl: number; cd: number; rawStall: number } {
  const a = clamp(alphaRad, 0, Math.PI);
  const sinA = Math.sin(a);

  let basePeakCl: number;
  let optAlphaDeg: number;
  let cdMin: number;
  let cdBroad: number;
  let oswaldE: number;

  if (kind === 'gennaker') {
    basePeakCl = 1.72;
    optAlphaDeg = 22.5;
    cdMin = 0.082;
    cdBroad = 1.38;
    oswaldE = 0.68;
  } else if (kind === 'main') {
    basePeakCl = 1.46 + (camberDepth - 0.5) * 0.24; // 1.34 flat .. 1.58 full draft
    optAlphaDeg = 16.5 + (camberDepth - 0.5) * 3.0;
    cdMin = 0.044 + camberDepth * 0.014;
    cdBroad = 1.24;
    oswaldE = 0.78;
  } else {
    basePeakCl = 1.40 + (camberDepth - 0.5) * 0.18;
    optAlphaDeg = 15.5 + (camberDepth - 0.5) * 2.2;
    cdMin = 0.048 + camberDepth * 0.012;
    cdBroad = 1.18;
    oswaldE = 0.84; // Deck-sweeping foot acts as aerodynamic endplate!
  }

  const optAlpha = optAlphaDeg * DEG2RAD;
  const normA = clamp(a / optAlpha, 0, 1.48);
  const clAttached = basePeakCl * Math.sin(clamp(normA * (Math.PI * 0.5), 0, Math.PI * 0.69));

  // Post-stall separated flow (bluff membrane approximation)
  const postPeak = kind === 'gennaker' ? 1.05 : kind === 'main' ? 0.90 : 0.82;
  const clPost = postPeak * Math.sin(2.0 * a);

  const stallStart = (optAlphaDeg + 3.2) * DEG2RAD;
  const stallEnd = (optAlphaDeg + 17.5) * DEG2RAD;
  const stallBlend = smoothstep(stallStart, stallEnd, a);
  const cl = clAttached * (1 - stallBlend) + Math.max(0, clPost) * stallBlend;

  // Explicit 3D lifting-line induced drag + viscous profile drag + separated pressure drag
  const arSafe = Math.max(1.2, aspectRatioEff);
  const cdi = (cl * cl) / (Math.PI * arSafe * oswaldE);
  const sepDrag = cdBroad * sinA * sinA * (0.28 + 0.72 * stallBlend) + 0.12 * sinA * sinA;
  const cd = cdMin + cdi * (1 - stallBlend * 0.55) + sepDrag;

  const rawStall = smoothstep(stallStart + 1.5 * DEG2RAD, stallEnd + 2.0 * DEG2RAD, a);
  return { cl, cd, rawStall };
}

/**
 * Computes the apparent wind vector in boat axes at a displaced rig point (rx, ry, rz)
 * including rigid-body rotation velocity (omega x r).
 */
function computePointApparentWind(
  wFwd: number,
  wRgt: number,
  wUp: number,
  vBoatFwd: number,
  vBoatRgt: number,
  vBoatUp: number,
  rx: number,
  ry: number,
  rz: number,
  pitchVel: number,
  rollVel: number,
  yawVel: number
): { awFwd: number; awRgt: number; awUp: number } {
  const vPtFwd = vBoatFwd - pitchVel * rz - yawVel * ry;
  const vPtRgt = vBoatRgt + rollVel * rz + yawVel * rx;
  const vPtUp = vBoatUp - rollVel * ry + pitchVel * rx;

  return {
    awFwd: wFwd - vPtFwd,
    awRgt: wRgt - vPtRgt,
    awUp: wUp - vPtUp,
  };
}

/**
 * Interpolates local true wind (fwd, rgt, up) at arbitrary height zM from deck/mid/top samples.
 */
function interpWindAtZ(
  zM: number,
  zDeck: number,
  zMid: number,
  zTop: number,
  wDeckFwd: number,
  wDeckRgt: number,
  wDeckUp: number,
  wMidFwd: number,
  wMidRgt: number,
  wMidUp: number,
  wTopFwd: number,
  wTopRgt: number,
  wTopUp: number
): { fwd: number; rgt: number; up: number } {
  if (zM <= zMid) {
    const t = clamp((zM - zDeck) / Math.max(0.5, zMid - zDeck), 0, 1);
    return {
      fwd: wDeckFwd + (wMidFwd - wDeckFwd) * t,
      rgt: wDeckRgt + (wMidRgt - wDeckRgt) * t,
      up: wDeckUp + (wMidUp - wDeckUp) * t,
    };
  }
  const t = clamp((zM - zMid) / Math.max(0.5, zTop - zMid), 0, 1.15);
  return {
    fwd: wMidFwd + (wTopFwd - wMidFwd) * t,
    rgt: wMidRgt + (wTopRgt - wMidRgt) * t,
    up: wMidUp + (wTopUp - wMidUp) * t,
  };
}

/**
 * Evaluates a sail via spanwise horizontal strips (5 main / 4 jib / 3 gennaker) with:
 *  - Per-strip height-sheared & Ekman-veered true wind
 *  - Per-strip rigid-body angular velocity (omega x r) for realistic masthead roll/pitch aero damping
 *  - Per-strip aerodynamic twist controlled by boom vang & sheet ease
 *  - Explicit 3D aspect-ratio induced drag & camber (outhaul) control
 *  - Continuous jib-main slot boost / backwind choke & downwind blanketing
 */
function evaluateSailStrips(params: {
  kind: 'main' | 'jib' | 'gennaker';
  stripV: readonly number[];
  stripW: readonly number[];
  totalAreaM2: number;
  baseZ: number;
  topZ: number;
  baseX: number;
  topX: number;
  sheetTrim: number;
  maxTwistRad: number;
  camberDepth: number;
  aspectRatioEff: number;
  airRho: number;
  prevAngleRad: number;
  boatFwdSpeedMs: number;
  vBoatFwd: number;
  vBoatRgt: number;
  vBoatUp: number;
  cosRoll: number;
  sinRoll: number;
  cosPitch: number;
  sinPitch: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  zDeck: number;
  zMid: number;
  zTop: number;
  wDeckFwd: number;
  wDeckRgt: number;
  wDeckUp: number;
  wMidFwd: number;
  wMidRgt: number;
  wMidUp: number;
  wTopFwd: number;
  wTopRgt: number;
  wTopUp: number;
  slotClBoost: number;
  slotCdScale: number;
  areaEffectiveness: number; // < 1 when blanketed downwind
}): StripAggregate {
  const {
    kind,
    stripV,
    stripW,
    totalAreaM2,
    baseZ,
    topZ,
    baseX,
    topX,
    sheetTrim,
    maxTwistRad,
    camberDepth,
    aspectRatioEff,
    airRho,
    prevAngleRad,
    boatFwdSpeedMs,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    cosRoll,
    sinRoll,
    cosPitch,
    sinPitch,
    pitchVel,
    rollVel,
    yawVel,
    zDeck,
    zMid,
    zTop,
    wDeckFwd,
    wDeckRgt,
    wDeckUp,
    wMidFwd,
    wMidRgt,
    wMidUp,
    wTopFwd,
    wTopRgt,
    wTopUp,
    slotClBoost,
    slotCdScale,
    areaEffectiveness,
  } = params;

  const effTotalArea = totalAreaM2 * clamp(areaEffectiveness, 0.15, 1.0);
  if (effTotalArea <= 1e-3) {
    return {
      fx: 0,
      fy: 0,
      fz: 0,
      mx: 0,
      my: 0,
      mz: 0,
      angleRad: prevAngleRad * 0.90,
      alphaRad: 0,
      luff: 1.0,
      stall: 0.0,
      backed: false,
    };
  }

  const baseSheetLimit =
    kind === 'main'
      ? 0.075 + clamp(sheetTrim, 0, 1) * 1.385 // ~4.3° .. 83.7°
      : kind === 'jib'
        ? 0.135 + clamp(sheetTrim, 0, 1) * 1.305 // ~7.7° .. 82.5°
        : 0.42 + clamp(sheetTrim, 0, 1) * 1.12; // Gennaker: ~24° .. 88°

  let fxSum = 0;
  let fySum = 0;
  let fzSum = 0;
  let mxSum = 0;
  let mySum = 0;
  let mzSum = 0;
  let alphaSum = 0;
  let luffSum = 0;
  let stallSum = 0;
  let angleRef = prevAngleRad * 0.92;
  let anyBacked = false;

  const nStrips = stripV.length;
  for (let i = 0; i < nStrips; i++) {
    const v = stripV[i];
    const wFrac = stripW[i];
    const stripArea = effTotalArea * wFrac;

    const sZ = baseZ + (topZ - baseZ) * v;
    const sX = baseX + (topX - baseX) * v;
    const rx = sX * cosPitch - sZ * cosRoll * sinPitch;
    const ry = sZ * sinRoll;
    const rz = sZ * cosRoll * cosPitch + sX * sinPitch;

    const sampleZ = Math.max(1.8, rz);
    const wPt = interpWindAtZ(
      sampleZ,
      zDeck,
      zMid,
      zTop,
      wDeckFwd,
      wDeckRgt,
      wDeckUp,
      wMidFwd,
      wMidRgt,
      wMidUp,
      wTopFwd,
      wTopRgt,
      wTopUp
    );

    const aw = computePointApparentWind(
      wPt.fwd,
      wPt.rgt,
      wPt.up,
      vBoatFwd,
      vBoatRgt,
      vBoatUp,
      rx,
      ry,
      rz,
      pitchVel,
      rollVel,
      yawVel
    );

    // Project apparent wind into heeled sail plane (cross-mast axis = (0, cosRoll, -sinRoll))
    const awCross = aw.awRgt * cosRoll - aw.awUp * sinRoll;
    const awSpeed = Math.hypot(aw.awFwd, awCross);
    if (awSpeed < 0.08) {
      luffSum += wFrac;
      continue;
    }

    const awa = Math.atan2(-awCross, -aw.awFwd);
    const absAwa = Math.abs(awa);
    const windSide = awa >= 0 ? 1 : -1;

    // Spanwise twist opens the upper leech smoothly (v^1.75 profile)
    const stripTwist = maxTwistRad * Math.pow(v, 1.75);
    const stripLimit = clamp(baseSheetLimit + stripTwist, 0.075, 1.54);

    // Backed jib detection during slow tacks or heaving-to
    const prevSide = prevAngleRad > 0.04 ? 1 : prevAngleRad < -0.04 ? -1 : 0;
    const jibBacked =
      kind === 'jib' &&
      prevSide !== 0 &&
      prevSide === windSide &&
      sheetTrim < 0.28 &&
      absAwa < 0.58 &&
      boatFwdSpeedMs < 2.2;

    let angleRad: number;
    let alphaRad: number;
    let luff: number;

    if (jibBacked) {
      anyBacked = true;
      angleRad = windSide * stripLimit;
      alphaRad = clamp(absAwa + stripLimit, 0.05, 1.35);
      luff = 0.0;
    } else if (kind === 'gennaker' && absAwa < 58 * DEG2RAD) {
      // Gennaker collapses sharply if pinched closer than ~58° AWA!
      angleRad = -windSide * Math.min(absAwa, stripLimit);
      alphaRad = 0.03;
      luff = clamp(0.65 + (58 * DEG2RAD - absAwa) * 1.4, 0.65, 1.0);
    } else {
      const rawAlpha = absAwa - stripLimit;
      if (rawAlpha > 0) {
        angleRad = -windSide * stripLimit;
        alphaRad = rawAlpha;
        luff = smoothstep(0.15, 0.0, rawAlpha) * 0.55;
      } else {
        angleRad = -windSide * Math.min(absAwa, stripLimit);
        alphaRad = 0.025;
        luff = clamp(0.55 + (-rawAlpha / 0.25) * 0.45, 0.55, 1.0);
      }
    }

    if (i === 0) {
      // Boom / foot angle reference from lower strip (without upper leech twist)
      angleRef = jibBacked ? windSide * baseSheetLimit : -windSide * Math.min(absAwa, baseSheetLimit);
    }

    const { cl: baseCl, cd: baseCd, rawStall } = sailLiftDragCoeffs(
      alphaRad,
      kind,
      aspectRatioEff,
      camberDepth
    );

    const luffLiftScale = 1.0 - luff * 0.92;
    const cl = baseCl * luffLiftScale * slotClBoost;
    const cd = (baseCd + luff * 0.068) * slotCdScale;

    const isNormalBroadRun = absAwa > 98 * DEG2RAD && sheetTrim > 0.85;
    const stall = isNormalBroadRun ? rawStall * 0.14 : rawStall * (1 - luff);

    const q = 0.5 * airRho * awSpeed * awSpeed;
    const liftMag = q * stripArea * cl;
    const dragMag = q * stripArea * cd;

    const uWindFwd = aw.awFwd / awSpeed;
    const uWindCross = awCross / awSpeed;
    const uLiftFwd = -uWindCross * windSide;
    const uLiftCross = uWindFwd * windSide;

    const fFwd = liftMag * uLiftFwd + dragMag * uWindFwd;
    const fCross = liftMag * uLiftCross + dragMag * uWindCross;

    const fx = fFwd;
    const fy = fCross * cosRoll;
    const fz = -fCross * sinRoll;

    fxSum += fx;
    fySum += fy;
    fzSum += fz;
    mxSum += rz * fy - ry * fz;
    mySum += rx * fz - rz * fx;
    mzSum += rx * fy - ry * fx * 0.58;

    alphaSum += alphaRad * wFrac;
    luffSum += luff * wFrac;
    stallSum += stall * wFrac;
  }

  return {
    fx: fxSum,
    fy: fySum,
    fz: fzSum,
    mx: mxSum,
    my: mySum,
    mz: mzSum,
    angleRad: angleRef,
    alphaRad: alphaSum,
    luff: clamp(luffSum, 0, 1),
    stall: clamp(stallSum, 0, 1),
    backed: anyBacked,
  };
}

/**
 * Evaluates full 3D multi-strip yacht aerodynamics across the rig:
 * - Ideal-gas air density
 * - 5-strip Mainsail, 4-strip Jib/Genoa & 3-strip Asymmetric Gennaker integration
 * - Height-sheared & Ekman-veered apparent wind + per-strip (omega x r) masthead damping
 * - Boom Vang aerodynamic twist & Outhaul camber depth
 * - Explicit 3D lifting-line induced drag C_Di = CL² / (pi * AR_eff * e)
 * - Continuous Fossati/ORC Jib-Main Slot interaction + downwind main-on-jib blanketing
 * - Bare hull, cabin, mast & standing rigging parasitic windage
 */
export function computeSailAerodynamics(input: SailAeroInput): SailAeroResult {
  const {
    spec,
    wind,
    dir,
    fwd,
    rgt,
    up,
    vel3D,
    radialVel,
    pitch,
    roll,
    pitchVel,
    rollVel,
    yawVel,
    mainSheet,
    jibSheet,
    mainReef,
    jibFurled,
    prevBoomAngleRad,
    prevJibAngleRad,
    simTimeSec,
    pressureHpa,
    airTempC,
  } = input;

  const vang = clamp(input.vang ?? 0.55, 0, 1);
  const outhaul = clamp(input.outhaul ?? 0.45, 0, 1);
  const jibFurl = clamp(input.jibFurl ?? (jibFurled ? 0 : 1), 0, 1);
  const gennakerUp = Boolean(input.gennakerUp);
  const gennakerSheet = clamp(input.gennakerSheet ?? 0.65, 0, 1);
  const prevGennAngleRad = input.prevGennAngleRad ?? prevJibAngleRad;

  const rho = airDensityKgM3(pressureHpa, airTempC);
  const cosRoll = Math.cos(roll);
  const sinRoll = Math.sin(roll);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);

  const vBoatFwd = dot3(vel3D, fwd);
  const vBoatRgt = dot3(vel3D, rgt);
  const vBoatUp = radialVel;

  // Fixed-height wind profile sampling (invariant to mainsail reefing!)
  const heelCos = Math.max(0.25, Math.abs(cosRoll));
  const zDeck = 2.0;
  const zMid = Math.max(2.2, spec.mainCeZ * heelCos);
  const zTop = Math.max(3.0, spec.mastHeightM * heelCos);

  const wDeck = wind.sampleWindAtDir(dir, zDeck, simTimeSec);
  const wMid = wind.sampleWindAtDir(dir, zMid, simTimeSec);
  const wTop = wind.sampleWindAtDir(dir, zTop, simTimeSec);

  const wDeckFwd = dot3(wDeck.vel3D, fwd);
  const wDeckRgt = dot3(wDeck.vel3D, rgt);
  const wDeckUp = dot3(wDeck.vel3D, up);

  const wMidFwd = dot3(wMid.vel3D, fwd);
  const wMidRgt = dot3(wMid.vel3D, rgt);
  const wMidUp = dot3(wMid.vel3D, up);

  const wTopFwd = dot3(wTop.vel3D, fwd);
  const wTopRgt = dot3(wTop.vel3D, rgt);
  const wTopUp = dot3(wTop.vel3D, up);

  // True & Apparent wind telemetry at fixed mid-rig reference height
  const twsMs = Math.hypot(wMidFwd, wMidRgt);
  const twaRad = twsMs > 0.05 ? Math.atan2(-wMidRgt, -wMidFwd) : 0;

  const awInstFwd = wMidFwd - vBoatFwd;
  const awInstRgt = wMidRgt - vBoatRgt;
  const awsMs = Math.hypot(awInstFwd, awInstRgt);
  const awaRad = awsMs > 0.05 ? Math.atan2(-awInstRgt, -awInstFwd) : 0;
  const absAwa = Math.abs(awaRad);

  // Sail areas & effective aspect ratios
  const reefAreaF = REEF_AREA_FACTOR[mainReef];
  const reefZFactor = REEF_CE_Z_FACTOR[mainReef];
  const mainArea = spec.mainAreaM2 * reefAreaF;
  const mainSpanM = Math.max(1.5, (spec.mastHeightM - spec.boomHeightM) * reefZFactor);
  const mainArEff = mainArea > 0.5 ? clamp((mainSpanM * mainSpanM) / mainArea * 1.15, 2.0, 5.2) : 3.2;

  const jibArea = spec.jibAreaM2 * jibFurl;
  const jibSpanM = Math.max(1.5, (spec.jibHeadZ - spec.freeboardM) * Math.sqrt(Math.max(0.25, jibFurl)));
  const jibArEff = jibArea > 0.5 ? clamp((jibSpanM * jibSpanM) / jibArea * 1.25, 2.2, 5.8) : 3.8;

  const gennArea = gennakerUp ? spec.gennakerAreaM2 : 0;
  const gennArEff = 2.05;

  // Aerodynamic twist: eased vang + eased sheet allows upper leech to twist open (spilling gusts!)
  const mainMaxTwistRad = ((1.0 - vang) * 16.0 + mainSheet * 9.0 + 3.5) * DEG2RAD;
  const jibMaxTwistRad = (5.0 + jibSheet * 11.0) * DEG2RAD;
  const gennMaxTwistRad = (8.0 + gennakerSheet * 10.0) * DEG2RAD;

  // Camber depth: outhaul=0 -> full deep draft (1.0), outhaul=1 -> flat blade (0.15)
  const mainCamber = clamp(1.0 - outhaul * 0.82, 0.15, 1.0);
  const jibCamber = clamp(0.75 - jibSheet * 0.18 + (1 - jibFurl) * 0.15, 0.25, 0.90);

  // Downwind blanketing: on a deep run (>148° AWA), mainsail shadows the jib unless winged-out
  const downwindShadow =
    mainArea > 0.5 && !gennakerUp
      ? smoothstep(145 * DEG2RAD, 168 * DEG2RAD, absAwa) * (1.0 - smoothstep(0.82, 0.96, jibSheet) * 0.55)
      : 0.0;
  const jibEff = 1.0 - downwindShadow * 0.68;

  // 1. Evaluate Jib first (independent of mainsail reefing)
  const jibOut = evaluateSailStrips({
    kind: 'jib',
    stripV: JIB_STRIP_V,
    stripW: JIB_STRIP_AREA_W,
    totalAreaM2: jibArea,
    baseZ: spec.freeboardM + 0.35,
    topZ: spec.jibHeadZ,
    baseX: spec.jibTackX * 0.58,
    topX: spec.jibCeX * 0.65,
    sheetTrim: jibSheet,
    maxTwistRad: jibMaxTwistRad,
    camberDepth: jibCamber,
    aspectRatioEff: jibArEff,
    airRho: rho,
    prevAngleRad: prevJibAngleRad,
    boatFwdSpeedMs: vBoatFwd,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    cosRoll,
    sinRoll,
    cosPitch,
    sinPitch,
    pitchVel,
    rollVel,
    yawVel,
    zDeck,
    zMid,
    zTop,
    wDeckFwd,
    wDeckRgt,
    wDeckUp,
    wMidFwd,
    wMidRgt,
    wMidUp,
    wTopFwd,
    wTopRgt,
    wTopUp,
    slotClBoost: 1.0,
    slotCdScale: 1.0,
    areaEffectiveness: jibEff,
  });

  // 2. Continuous Fossati/ORC Jib-Main Slot Effect (smoothly ramps with jib deployment, AWA, trim & flow quality!)
  const slotGeom =
    mainArea > 0.5 && jibArea > 0.5 && !jibOut.backed
      ? clamp(jibFurl, 0, 1) *
        (1.0 - smoothstep(105 * DEG2RAD, 138 * DEG2RAD, absAwa)) *
        (1.0 - smoothstep(0.20, 0.70, jibOut.luff)) *
        (1.0 - smoothstep(0.35, 0.80, jibOut.stall))
      : 0.0;
  // Over-sheeting jib way tighter than mainsail chokes the slot & backwinds the main luff
  const slotChoke = smoothstep(0.18, 0.42, mainSheet - jibSheet) * 0.45;
  const slotEfficiency = clamp(slotGeom * (1.0 - slotChoke), 0, 1);

  const mainSlotClBoost = 1.0 + 0.18 * slotEfficiency;
  const mainSlotCdScale = 1.0 - 0.12 * slotEfficiency;

  const mainTopZ = spec.boomHeightM + mainSpanM;
  const mainOut = evaluateSailStrips({
    kind: 'main',
    stripV: MAIN_STRIP_V,
    stripW: MAIN_STRIP_AREA_W,
    totalAreaM2: mainArea,
    baseZ: spec.boomHeightM,
    topZ: mainTopZ,
    baseX: spec.mainCeX * 1.15,
    topX: spec.mainCeX * 0.52,
    sheetTrim: mainSheet,
    maxTwistRad: mainMaxTwistRad,
    camberDepth: mainCamber,
    aspectRatioEff: mainArEff,
    airRho: rho,
    prevAngleRad: prevBoomAngleRad,
    boatFwdSpeedMs: vBoatFwd,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    cosRoll,
    sinRoll,
    cosPitch,
    sinPitch,
    pitchVel,
    rollVel,
    yawVel,
    zDeck,
    zMid,
    zTop,
    wDeckFwd,
    wDeckRgt,
    wDeckUp,
    wMidFwd,
    wMidRgt,
    wMidUp,
    wTopFwd,
    wTopRgt,
    wTopUp,
    slotClBoost: mainSlotClBoost,
    slotCdScale: mainSlotCdScale,
    areaEffectiveness: 1.0,
  });

  // 3. Asymmetric Gennaker / Spinnaker (downwind powerhouse!)
  const gennOut = evaluateSailStrips({
    kind: 'gennaker',
    stripV: GENN_STRIP_V,
    stripW: GENN_STRIP_AREA_W,
    totalAreaM2: gennArea,
    baseZ: spec.freeboardM + 0.55,
    topZ: spec.mastHeightM * 0.96,
    baseX: spec.gennakerCeX * 1.15,
    topX: spec.gennakerCeX * 0.62,
    sheetTrim: gennakerSheet,
    maxTwistRad: gennMaxTwistRad,
    camberDepth: 0.95,
    aspectRatioEff: gennArEff,
    airRho: rho,
    prevAngleRad: prevGennAngleRad,
    boatFwdSpeedMs: vBoatFwd,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    cosRoll,
    sinRoll,
    cosPitch,
    sinPitch,
    pitchVel,
    rollVel,
    yawVel,
    zDeck,
    zMid,
    zTop,
    wDeckFwd,
    wDeckRgt,
    wDeckUp,
    wMidFwd,
    wMidRgt,
    wMidUp,
    wTopFwd,
    wTopRgt,
    wTopUp,
    slotClBoost: 1.0,
    slotCdScale: 1.0,
    areaEffectiveness: 1.0,
  });

  // 4. Parasitic windage on bare hull, cabin, mast & standing rigging
  const rigZ = spec.mastHeightM * 0.48;
  const rigRx = -rigZ * cosRoll * sinPitch;
  const rigRy = rigZ * sinRoll;
  const rigRz = rigZ * cosRoll * cosPitch;
  const awRig = computePointApparentWind(
    (wMidFwd + wTopFwd) * 0.5,
    (wMidRgt + wTopRgt) * 0.5,
    (wMidUp + wTopUp) * 0.5,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    rigRx,
    rigRy,
    rigRz,
    pitchVel,
    rollVel,
    yawVel
  );
  const rigSpeed = Math.hypot(awRig.awFwd, awRig.awRgt);
  let rigFx = 0;
  let rigFy = 0;
  if (rigSpeed > 0.05) {
    const qRig = 0.5 * rho * rigSpeed * rigSpeed * spec.rigWindageAreaM2 * 1.12;
    rigFx = qRig * (awRig.awFwd / rigSpeed);
    rigFy = qRig * (awRig.awRgt / rigSpeed);
  }
  const rigMx = rigRz * rigFy;
  const rigMy = -rigRz * rigFx;
  const rigMz = -rigRy * rigFx;

  const hullWindZ = spec.freeboardM * 0.65 + spec.cabinHeightM * 0.45;
  const awHull = computePointApparentWind(
    wDeckFwd,
    wDeckRgt,
    wDeckUp,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    0,
    hullWindZ * sinRoll,
    hullWindZ * cosRoll,
    pitchVel,
    rollVel,
    yawVel
  );
  const hullWindSpeed = Math.hypot(awHull.awFwd, awHull.awRgt);
  let hullWindFx = 0;
  let hullWindFy = 0;
  if (hullWindSpeed > 0.05) {
    const sinRel = Math.abs(awHull.awRgt) / hullWindSpeed;
    const cosRel = Math.abs(awHull.awFwd) / hullWindSpeed;
    const effHullArea = spec.hullWindageAreaM2 * (0.42 * cosRel + 1.15 * sinRel);
    const qHull = 0.5 * rho * hullWindSpeed * hullWindSpeed * effHullArea * 0.85;
    hullWindFx = qHull * (awHull.awFwd / hullWindSpeed);
    hullWindFy = qHull * (awHull.awRgt / hullWindSpeed);
  }
  const hullWindMx = hullWindZ * hullWindFy;
  const hullWindMy = -hullWindZ * hullWindFx;
  const hullWindMz = 0.15 * spec.lwlM * hullWindFy;

  const fx = mainOut.fx + jibOut.fx + gennOut.fx + rigFx + hullWindFx;
  const fy = mainOut.fy + jibOut.fy + gennOut.fy + rigFy + hullWindFy;
  const fz = mainOut.fz + jibOut.fz + gennOut.fz;

  const mx = mainOut.mx + jibOut.mx + gennOut.mx + rigMx + hullWindMx;
  const my = mainOut.my + jibOut.my + gennOut.my + rigMy + hullWindMy;
  const mz = mainOut.mz + jibOut.mz + gennOut.mz + rigMz + hullWindMz;

  const windSide = awaRad >= 0 ? 1 : -1;
  const sailWeatherHelmNm = (mainOut.mz + jibOut.mz + gennOut.mz) * windSide;

  return {
    fx,
    fy,
    fz,
    mx,
    my,
    mz,
    awaRad,
    awsMs,
    twaRad,
    twsMs,
    mainBoomRad: mainOut.angleRad,
    jibAngleRad: jibOut.angleRad,
    gennakerAngleRad: gennOut.angleRad,
    mainAlphaDeg: mainOut.alphaRad * RAD2DEG,
    jibAlphaDeg: jibOut.alphaRad * RAD2DEG,
    mainLuff: mainOut.luff,
    jibLuff: jibOut.luff,
    gennakerLuff: gennOut.luff,
    mainStall: mainOut.stall,
    jibStall: jibOut.stall,
    mainDriveN: mainOut.fx,
    jibDriveN: jibOut.fx,
    gennakerDriveN: gennOut.fx,
    slotEfficiency,
    sailWeatherHelmNm,
    airDensity: rho,
  };
}
