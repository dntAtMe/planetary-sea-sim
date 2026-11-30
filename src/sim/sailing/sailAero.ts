import { WindEngine } from '../windEngine';
import { Vec3 } from '../types';
import { clamp, smoothstep } from '../noise';
import { dot3 } from '../planetMath';
import { BoatSpec, REEF_AREA_FACTOR, REEF_CE_Z_FACTOR, ReefLevel } from './boatSpecs';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const R_DRY_AIR = 287.05; // J/(kg·K)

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
  mainReef: ReefLevel;
  jibFurled: boolean;
  prevBoomAngleRad: number;
  prevJibAngleRad: number;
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

  // Wind telemetry (at mid-sail height)
  awaRad: number; // -pi..+pi (+ = from starboard bow)
  awsMs: number;
  twaRad: number; // -pi..+pi (+ = true wind from starboard)
  twsMs: number;

  // Per-sail geometry & aerodynamic telemetry
  mainBoomRad: number;
  jibAngleRad: number;
  mainAlphaDeg: number;
  jibAlphaDeg: number;
  mainLuff: number; // 0..1
  jibLuff: number; // 0..1
  mainStall: number; // 0..1
  jibStall: number; // 0..1
  mainDriveN: number;
  jibDriveN: number;
  sailWeatherHelmNm: number;
  airDensity: number;
}

interface FoilAeroOutput {
  fFwd: number;
  fCross: number; // Force perpendicular to mast in the heeled sail plane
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
 * Evaluates ORC-inspired soft-sail airfoil CL(alpha) and CD(alpha) across 0..pi.
 * - Optimal attached flow around alpha = 12°..19° (CL ≈ 1.35..1.54)
 * - Smooth stall drop past ~22° into separated bluff-body flow
 * - Luffing flutter below ~8°
 */
function sailLiftDragCoeffs(
  alphaRad: number,
  isMain: boolean
): { cl: number; cd: number; rawStall: number } {
  const a = clamp(alphaRad, 0, Math.PI);
  const sinA = Math.sin(a);

  // Peak attached-flow lift slightly higher for battened mainsail than jib
  const peakCl = isMain ? 1.50 : 1.42;
  const optAlpha = isMain ? 17.5 * DEG2RAD : 16.0 * DEG2RAD;

  // Smooth attached-flow lift curve (sinusoidal saturation around optAlpha)
  const normA = clamp(a / optAlpha, 0, 1.45);
  const clAttached = peakCl * Math.sin(clamp(normA * (Math.PI * 0.5), 0, Math.PI * 0.68));

  // Post-stall separated flow (flat-plate approximation)
  const clPost = (isMain ? 0.90 : 0.82) * Math.sin(2.0 * a);

  const stallBlend = smoothstep(19.5 * DEG2RAD, 34.0 * DEG2RAD, a);
  const cl = clAttached * (1 - stallBlend) + Math.max(0, clPost) * stallBlend;

  // Profile + induced + separated bluff-body drag
  // Low drag when attached (~0.08..0.15), climbing to ~1.28 broadside at 90°
  const cdMin = isMain ? 0.055 : 0.062;
  const cd = cdMin + 1.22 * sinA * sinA + 0.08 * stallBlend * (1 - sinA * sinA);

  const rawStall = smoothstep(21.5 * DEG2RAD, 36.0 * DEG2RAD, a);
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
 * Evaluates a single sail (Mainsail or Jib) in the heeled sail plane.
 */
function evaluateSail(
  awFwd: number,
  awCross: number,
  areaM2: number,
  sheetTrim: number,
  isMain: boolean,
  airRho: number,
  prevAngleRad: number,
  boatFwdSpeedMs: number,
  slotClBoost: number,
  slotCdScale: number
): FoilAeroOutput {
  const awSpeed = Math.hypot(awFwd, awCross);
  if (areaM2 <= 1e-4 || awSpeed < 0.08) {
    return {
      fFwd: 0,
      fCross: 0,
      angleRad: prevAngleRad * 0.92,
      alphaRad: 0,
      luff: 1.0,
      stall: 0.0,
      backed: false,
    };
  }

  // Apparent wind angle in heeled sail plane: + = from starboard, - = from port
  const awa = Math.atan2(-awCross, -awFwd);
  const absAwa = Math.abs(awa);
  const windSide = awa >= 0 ? 1 : -1;

  // Sheet limit angle from centerline (0 = tight close-hauled, 1 = eased to shrouds)
  const sheetLimit = isMain
    ? 0.08 + clamp(sheetTrim, 0, 1) * 1.38 // ~4.6° .. 83.7°
    : 0.14 + clamp(sheetTrim, 0, 1) * 1.30; // ~8.0° .. 82.5°

  // Detect backed jib during slow tacks or heaving-to:
  // If jib was sheeted tightly on the opposite side and the wind just crossed the bow slowly
  const prevSide = prevAngleRad > 0.04 ? 1 : prevAngleRad < -0.04 ? -1 : 0;
  const jibBacked =
    !isMain &&
    prevSide !== 0 &&
    prevSide === windSide && // Boom/clew is still on windward side (since normal leeward = -windSide)
    sheetTrim < 0.28 &&
    absAwa < 0.58 &&
    boatFwdSpeedMs < 2.2;

  let angleRad: number;
  let alphaRad: number;
  let luff: number;
  let liftSign = windSide;

  if (jibBacked) {
    // Wind hits the windward-held clew face: aerodynamic lift + drag both push the bow leeward onto the new tack
    angleRad = windSide * sheetLimit;
    alphaRad = clamp(absAwa + sheetLimit, 0.05, 1.35);
    luff = 0.0;
    liftSign = windSide; // Same leeward cross-wind sign as normal flow; high alpha drag brakes while pushing bow off
  } else {
    const rawAlpha = absAwa - sheetLimit;
    if (rawAlpha > 0) {
      // Wind fills the sail taut against the sheet
      angleRad = -windSide * sheetLimit;
      alphaRad = rawAlpha;
      // Early luffing warning if angle of attack is very shallow (< 9°)
      luff = smoothstep(0.16, 0.0, rawAlpha) * 0.55;
    } else {
      // Sail is over-eased or boat is pinching inside sheet limit -> weathervanes & luffs!
      angleRad = -windSide * Math.min(absAwa, sheetLimit);
      alphaRad = 0.025; // Minimal residual cloth flutter
      luff = clamp(0.55 + (-rawAlpha / 0.25) * 0.45, 0.55, 1.0);
    }
  }

  const { cl: baseCl, cd: baseCd, rawStall } = sailLiftDragCoeffs(alphaRad, isMain);

  // Reduce lift sharply while luffing; add fluttering cloth drag
  const luffLiftScale = 1.0 - luff * 0.92;
  const cl = baseCl * luffLiftScale * slotClBoost;
  const cd = (baseCd + luff * 0.065) * slotCdScale;

  // Discount telemetry stall when reaching/running deep with sheet already eased against the shrouds
  const isNormalBroadRun = absAwa > 98 * DEG2RAD && sheetTrim > 0.88;
  const stall = isNormalBroadRun ? rawStall * 0.15 : rawStall * (1 - luff);

  const q = 0.5 * airRho * awSpeed * awSpeed;
  const liftMag = q * areaM2 * cl;
  const dragMag = q * areaM2 * cd;

  // Unit vector along apparent wind flow (drag direction)
  const uWindFwd = awFwd / awSpeed;
  const uWindCross = awCross / awSpeed;

  // Unit vector perpendicular to apparent wind flow (lift direction: forward & leeward on upwind/reach)
  const uLiftFwd = -uWindCross * liftSign;
  const uLiftCross = uWindFwd * liftSign;

  const fFwd = liftMag * uLiftFwd + dragMag * uWindFwd;
  const fCross = liftMag * uLiftCross + dragMag * uWindCross;

  return {
    fFwd,
    fCross,
    angleRad,
    alphaRad,
    luff,
    stall,
    backed: jibBacked,
  };
}

/**
 * Evaluates full 3D yacht aerodynamics across deck (2m), mid-sail (mainCeZ), and masthead (mastHeightM):
 * - Ideal-gas air density
 * - Rigid-body angular velocity contribution (omega x r) at each Center of Effort
 * - Heeled sail-plane projection (spilling wind gracefully as heel increases)
 * - Independent Mainsail & Jib airfoils with Jib-Main Slot Effect and Reefing CE drop
 * - Bare hull, cabin, mast, and standing rigging parasitic windage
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

  const rho = airDensityKgM3(pressureHpa, airTempC);
  const cosRoll = Math.cos(roll);
  const sinRoll = Math.sin(roll);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);

  // Boat linear velocity in local tangent frame
  const vBoatFwd = dot3(vel3D, fwd);
  const vBoatRgt = dot3(vel3D, rgt);
  const vBoatUp = radialVel;

  // Sample vertical wind shear profile at deck (2m), reefed mainsail CE, fixed jib/instrument height, and masthead
  const reefZFactor = REEF_CE_Z_FACTOR[mainReef];
  const mainCeZ = spec.mainCeZ * reefZFactor;
  const heelCos = Math.max(0.25, Math.abs(cosRoll));
  const mainSampleZ = Math.max(2.0, mainCeZ * heelCos);
  const instSampleZ = Math.max(2.0, spec.mainCeZ * heelCos);
  const jibSampleZ = Math.max(2.0, spec.jibCeZ * heelCos);
  const mastSampleZ = Math.max(2.5, spec.mastHeightM * heelCos);

  const wDeck = wind.sampleWindAtDir(dir, 2.0, simTimeSec);
  const wMainMid = wind.sampleWindAtDir(dir, mainSampleZ, simTimeSec);
  const wJibMid = wind.sampleWindAtDir(dir, jibSampleZ, simTimeSec);
  const wInst = wind.sampleWindAtDir(dir, instSampleZ, simTimeSec);
  const wTop = wind.sampleWindAtDir(dir, mastSampleZ, simTimeSec);

  // Convert wind samples into boat local tangent axes (fwd, rgt, up)
  const wDeckFwd = dot3(wDeck.vel3D, fwd);
  const wDeckRgt = dot3(wDeck.vel3D, rgt);
  const wDeckUp = dot3(wDeck.vel3D, up);

  const wMainMidFwd = dot3(wMainMid.vel3D, fwd);
  const wMainMidRgt = dot3(wMainMid.vel3D, rgt);
  const wMainMidUp = dot3(wMainMid.vel3D, up);

  const wJibMidFwd = dot3(wJibMid.vel3D, fwd);
  const wJibMidRgt = dot3(wJibMid.vel3D, rgt);
  const wJibMidUp = dot3(wJibMid.vel3D, up);

  const wMidFwd = dot3(wInst.vel3D, fwd);
  const wMidRgt = dot3(wInst.vel3D, rgt);
  const wMidUp = dot3(wInst.vel3D, up);

  const wTopFwd = dot3(wTop.vel3D, fwd);
  const wTopRgt = dot3(wTop.vel3D, rgt);
  const wTopUp = dot3(wTop.vel3D, up);

  // True wind telemetry at fixed un-reefed mid-rig height (invariant to reef state)
  const twsMs = Math.hypot(wMidFwd, wMidRgt);
  const twaRad = twsMs > 0.05 ? Math.atan2(-wMidRgt, -wMidFwd) : 0;

  // Weighted wind across sail span (65% reefed mid-sail, 20% upper masthead, 15% deck) for Mainsail
  const wMainFwd = wMainMidFwd * 0.65 + wTopFwd * 0.20 + wDeckFwd * 0.15;
  const wMainRgt = wMainMidRgt * 0.65 + wTopRgt * 0.20 + wDeckRgt * 0.15;
  const wMainUp = wMainMidUp * 0.65 + wTopUp * 0.20 + wDeckUp * 0.15;

  // Weighted wind for Jib (independent of mainsail reef state: 60% jib CE, 30% deck, 10% masthead)
  const wJibFwd = wJibMidFwd * 0.60 + wDeckFwd * 0.30 + wTopFwd * 0.10;
  const wJibRgt = wJibMidRgt * 0.60 + wDeckRgt * 0.30 + wTopRgt * 0.10;
  const wJibUp = wJibMidUp * 0.60 + wDeckUp * 0.30 + wTopUp * 0.10;

  // Displaced Centers of Effort in world-aligned boat axes (accounting for heel & pitch)
  const mainRx = spec.mainCeX * cosPitch - mainCeZ * cosRoll * sinPitch;
  const mainRy = mainCeZ * sinRoll;
  const mainRz = mainCeZ * cosRoll * cosPitch + spec.mainCeX * sinPitch;

  const jibCeZ = spec.jibCeZ;
  const jibRx = spec.jibCeX * cosPitch - jibCeZ * cosRoll * sinPitch;
  const jibRy = jibCeZ * sinRoll;
  const jibRz = jibCeZ * cosRoll * cosPitch + spec.jibCeX * sinPitch;

  // Apparent wind at Mainsail CE & Jib CE (including rig angular velocity!)
  const awMain = computePointApparentWind(
    wMainFwd,
    wMainRgt,
    wMainUp,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    mainRx,
    mainRy,
    mainRz,
    pitchVel,
    rollVel,
    yawVel
  );

  const awJib = computePointApparentWind(
    wJibFwd,
    wJibRgt,
    wJibUp,
    vBoatFwd,
    vBoatRgt,
    vBoatUp,
    jibRx,
    jibRy,
    jibRz,
    pitchVel,
    rollVel,
    yawVel
  );

  // Unheeled fixed-height apparent wind telemetry (for masthead/instrument display)
  const awInstFwd = wMidFwd - vBoatFwd;
  const awInstRgt = wMidRgt - vBoatRgt;
  const awsMs = Math.hypot(awInstFwd, awInstRgt);
  const awaRad = awsMs > 0.05 ? Math.atan2(-awInstRgt, -awInstFwd) : 0;

  // Project apparent wind into the heeled sail plane (cross-mast axis = (0, cosRoll, -sinRoll))
  const mainAwCross = awMain.awRgt * cosRoll - awMain.awUp * sinRoll;
  const jibAwCross = awJib.awRgt * cosRoll - awJib.awUp * sinRoll;

  const mainArea = spec.mainAreaM2 * REEF_AREA_FACTOR[mainReef];
  const jibArea = jibFurled ? 0 : spec.jibAreaM2;

  // 1. Evaluate Jib first so we know if the Jib-Main Slot Effect is active
  const jibOut = evaluateSail(
    awJib.awFwd,
    jibAwCross,
    jibArea,
    jibSheet,
    false,
    rho,
    prevJibAngleRad,
    vBoatFwd,
    1.0,
    1.0
  );

  // Preliminary check for slot effect (requires both sails drawing cleanly upwind/reaching)
  const preMain = evaluateSail(
    awMain.awFwd,
    mainAwCross,
    mainArea,
    mainSheet,
    true,
    rho,
    prevBoomAngleRad,
    vBoatFwd,
    1.0,
    1.0
  );

  const absAwa = Math.abs(awaRad);
  const slotActive =
    mainArea > 0.5 &&
    jibArea > 0.5 &&
    !jibOut.backed &&
    absAwa < 135 * DEG2RAD &&
    preMain.luff < 0.4 &&
    jibOut.luff < 0.4 &&
    preMain.stall < 0.6 &&
    jibOut.stall < 0.6;

  // Re-evaluate mainsail with +16% CL slot boost and -10% drag when slot is active
  const mainOut = slotActive
    ? evaluateSail(
        awMain.awFwd,
        mainAwCross,
        mainArea,
        mainSheet,
        true,
        rho,
        prevBoomAngleRad,
        vBoatFwd,
        1.16,
        0.90
      )
    : preMain;

  // Convert sail-plane forces (fFwd, fCross) back to boat body forces (fx, fy, fz)
  // Cross-mast unit vector is (0, cosRoll, -sinRoll)
  const mainFx = mainOut.fFwd;
  const mainFy = mainOut.fCross * cosRoll;
  const mainFz = -mainOut.fCross * sinRoll;

  const jibFx = jibOut.fFwd;
  const jibFy = jibOut.fCross * cosRoll;
  const jibFz = -jibOut.fCross * sinRoll;

  // Torques from Mainsail & Jib (exact formulas for +x fwd, +y stbd, +z up):
  //   Roll  (+stbd):   r_z * F_y - r_y * F_z
  //   Pitch (+bow up): r_x * F_z - r_z * F_x
  //   Yaw   (+stbd):   r_x * F_y - r_y * F_x (0.55 effective leeward-drive lever accounting for heeled hull balance)
  const mainMx = mainRz * mainFy - mainRy * mainFz;
  const mainMy = mainRx * mainFz - mainRz * mainFx;
  const mainMz = mainRx * mainFy - mainRy * mainFx * 0.55;

  const jibMx = jibRz * jibFy - jibRy * jibFz;
  const jibMy = jibRx * jibFz - jibRz * jibFx;
  const jibMz = jibRx * jibFy - jibRy * jibFx * 0.55;

  // 2. Parasitic windage on bare hull, cabin, mast & standing rigging
  const rigZ = spec.mastHeightM * 0.48;
  const rigRx = 0.0;
  const rigRy = rigZ * sinRoll;
  const rigRz = rigZ * cosRoll;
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
  const awHullFwd = wDeckFwd - vBoatFwd;
  const awHullRgt = wDeckRgt - vBoatRgt;
  const hullWindSpeed = Math.hypot(awHullFwd, awHullRgt);
  let hullWindFx = 0;
  let hullWindFy = 0;
  if (hullWindSpeed > 0.05) {
    // Broadside hull windage area is larger than head-on frontal area
    const sinRel = Math.abs(awHullRgt) / hullWindSpeed;
    const cosRel = Math.abs(awHullFwd) / hullWindSpeed;
    const effHullArea = spec.hullWindageAreaM2 * (0.42 * cosRel + 1.15 * sinRel);
    const qHull = 0.5 * rho * hullWindSpeed * hullWindSpeed * effHullArea * 0.85;
    hullWindFx = qHull * (awHullFwd / hullWindSpeed);
    hullWindFy = qHull * (awHullRgt / hullWindSpeed);
  }
  const hullWindMx = hullWindZ * hullWindFy;
  const hullWindMy = -hullWindZ * hullWindFx;
  const hullWindMz = 0.15 * spec.lwlM * hullWindFy; // Slight bow-high freeboard leeward drift

  const fx = mainFx + jibFx + rigFx + hullWindFx;
  const fy = mainFy + jibFy + rigFy + hullWindFy;
  const fz = mainFz + jibFz;

  const mx = mainMx + jibMx + rigMx + hullWindMx;
  const my = mainMy + jibMy + rigMy + hullWindMy;
  const mz = mainMz + jibMz + rigMz + hullWindMz;

  // Weather helm contribution from sails (positive = rounds up into the wind)
  const windSide = awaRad >= 0 ? 1 : -1;
  const sailWeatherHelmNm = (mainMz + jibMz) * windSide;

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
    mainAlphaDeg: mainOut.alphaRad * RAD2DEG,
    jibAlphaDeg: jibOut.alphaRad * RAD2DEG,
    mainLuff: mainOut.luff,
    jibLuff: jibOut.luff,
    mainStall: mainOut.stall,
    jibStall: jibOut.stall,
    mainDriveN: mainFx,
    jibDriveN: jibFx,
    sailWeatherHelmNm,
    airDensity: rho,
  };
}
