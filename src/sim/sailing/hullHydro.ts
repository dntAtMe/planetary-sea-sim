import { BalticGeography } from '../balticGeography';
import { OceanWaveEngine } from '../oceanWaveEngine';
import { Vec3 } from '../types';
import { clamp, smoothstep } from '../noise';
import { PLANET_RADIUS, dot3, getTangentFrame, normalize3 } from '../planetMath';
import { BoatSpec } from './boatSpecs';

const G = 9.81;
const RHO_WATER = 1014.0; // Baltic / brackish marine seawater (kg/m³)
const NU_WATER = 1.19e-6; // Kinematic viscosity of ~14°C seawater (m²/s)
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MS_TO_KNOTS = 1.943844;

export interface HullHydroInput {
  spec: BoatSpec;
  geography: BalticGeography;
  ocean: OceanWaveEngine;
  dir: Vec3;
  alt: number;
  fwd: Vec3;
  rgt: Vec3;
  vel3D: Vec3;
  radialVel: number;
  pitch: number;
  roll: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  rudderAngleRad: number;
  engineThrottle: number; // -0.4 .. +1.0
  awaRad: number;
  prevBowSub?: number; // Previous substep bow station submergence (m) for Ochi-Motter slamming
  simTimeSec: number;
}

export interface HullHydroResult {
  // Total hydrodynamic + hydrostatic + propulsion + grounding forces (N) in boat frame
  fx: number;
  fy: number;
  fz: number;
  // Total torques (N·m): mx = roll (+stbd), my = pitch (+bow up), mz = yaw (+turn stbd)
  mx: number;
  my: number;
  mz: number;

  // Hydrodynamic telemetry
  meanWaterHeight: number;
  wavePitchRad: number;
  waveRollRad: number;
  vFwdWater: number;
  vSideWater: number;
  leewayDeg: number;
  rudderStall: number; // 0..1
  keelStall: number; // 0..1
  hydroWeatherHelmNm: number;
  underKeelClearanceM: number;
  isGrounded: boolean;
  isSurfing: boolean;
  breakingImpact: number; // 0..1 wave breaking severity across hull
  bowSub: number; // Instantaneous bow station submergence (m)
  slamIntensity: number; // 0..1 Ochi-Motter bow slamming event intensity
}

/**
 * Evaluates the exact C¹-smooth hydrostatic ballast keel righting arm GZ(phi) in meters:
 * - GZ(0) = 0, GZ'(0) = gm0M
 * - Peak maxGzM at maxGzAngleRad
 * - Crosses zero at avsRad (Angle of Vanishing Stability: ~108° light racer, ~124° heavy cruiser)
 */
export function evaluateGzCurveM(absRollRad: number, spec: BoatSpec): number {
  const phi = clamp(absRollRad, 0, Math.PI);
  const phiMax = spec.maxGzAngleRad;
  const avs = spec.avsRad;

  if (phi <= phiMax) {
    const u = phi / phiMax;
    const u2 = u * u;
    const u3 = u2 * u;
    const h10 = u3 - 2 * u2 + u;
    const h01 = -2 * u3 + 3 * u2;
    return h10 * (spec.gm0M * phiMax) + h01 * spec.maxGzM;
  }

  if (phi <= avs) {
    const v = (phi - phiMax) / Math.max(0.05, avs - phiMax);
    return spec.maxGzM * Math.cos(v * Math.PI * 0.5);
  }

  const past = Math.min(phi - avs, Math.PI * 0.5);
  return -0.35 * spec.maxGzM * Math.sin(past);
}

/**
 * Evaluates full 6-DOF yacht hydrodynamics & seakeeping:
 *  - 10-station 3D spherical wave buoyancy with physical free-fall limit & Ochi-Motter bow slamming
 *  - Ballast GZ(phi) righting stability + breaking-wave crest knockdown
 *  - Delft Systematic Yacht Hull Series (DSYHS) DLR-scaled & heeled residuary resistance + C1 planing
 *  - Exact inflow-normal keel & rudder foil projection + heel ventilation / broach stall
 *  - Added-mass Coriolis & Munk yaw moment + lateral Froude-Krylov wave-slope force
 *  - Live wave-trough & heeled-draft tidal grounding
 */
export function computeHullHydrodynamics(input: HullHydroInput): HullHydroResult {
  const {
    spec,
    geography,
    ocean,
    dir,
    alt,
    fwd,
    rgt,
    vel3D,
    radialVel,
    pitch,
    roll,
    pitchVel,
    rollVel,
    yawVel,
    rudderAngleRad,
    engineThrottle,
    awaRad,
    simTimeSec,
  } = input;

  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);
  const cosRoll = Math.cos(roll);
  const sinRoll = Math.sin(roll);
  const prevBowSub = input.prevBowSub ?? 0.05;

  // =========================================================================
  // 1. 10-Station 3D Spherical Wave Buoyancy & Ochi-Motter Bow Slamming
  // =========================================================================
  let totalArea = 0;
  let meanWaterH = 0;
  let meanOrbUp = 0;
  let curX = 0;
  let curY = 0;
  let curZ = 0;
  let orbX = 0;
  let orbY = 0;
  let orbZ = 0;

  let bowH = 0;
  let bowW = 0;
  let sternH = 0;
  let sternW = 0;
  let portH = 0;
  let portW = 0;
  let stbdH = 0;
  let stbdW = 0;

  let buoyFz = 0;
  let buoyMy = 0; // Pitch torque from 10 stations (+ = bow up)
  let minJacobian = 1.0;

  let bowSub = 0.05;
  let slamFx = 0;
  let slamFz = 0;
  let slamMy = 0;
  let slamIntensity = 0;

  let totalWaterplaneArea = 0;
  for (let i = 0; i < spec.hullStations.length; i++) {
    totalWaterplaneArea += spec.hullStations[i].area;
  }
  // Exact physical equilibrium immersion depth: when a station rises above water by > eqSub,
  // buoyancy drops cleanly to 0 (1.0g free fall), never creating artificial downward suction!
  const eqSub = spec.massKg / (RHO_WATER * Math.max(totalWaterplaneArea, 1.0));
  const invR = 1.0 / PLANET_RADIUS;

  for (let i = 0; i < spec.hullStations.length; i++) {
    const st = spec.hullStations[i];
    const wx = st.x * cosPitch - st.z * cosRoll * sinPitch;
    const wy = st.y * cosRoll + st.z * sinRoll;

    const stDir = normalize3({
      x: dir.x + (fwd.x * wx + rgt.x * wy) * invR,
      y: dir.y + (fwd.y * wx + rgt.y * wy) * invR,
      z: dir.z + (fwd.z * wx + rgt.z * wy) * invR,
    });

    const surf = ocean.sampleSurfaceAtDir(stDir, simTimeSec);
    const area = st.area;
    totalArea += area;

    meanWaterH += surf.height * area;
    meanOrbUp += surf.orbitalUp * area;
    curX += (surf.current3D.x + surf.stokesDrift3D.x) * area;
    curY += (surf.current3D.y + surf.stokesDrift3D.y) * area;
    curZ += (surf.current3D.z + surf.stokesDrift3D.z) * area;
    orbX += surf.orbitalVel.x * area;
    orbY += surf.orbitalVel.y * area;
    orbZ += surf.orbitalVel.z * area;

    if (surf.jacobian < minJacobian) minJacobian = surf.jacobian;

    if (st.x > 0.05) {
      bowH += surf.height * area * st.x;
      bowW += area * st.x;
    } else if (st.x < -0.05) {
      sternH += surf.height * area * -st.x;
      sternW += area * -st.x;
    }

    if (st.y < -0.05) {
      portH += surf.height * area * -st.y;
      portW += area * -st.y;
    } else if (st.y > 0.05) {
      stbdH += surf.height * area * st.y;
      stbdW += area * st.y;
    }

    // 3D station elevation including keel/bilge/overhang offset st.z
    const zStation = alt + st.z * cosPitch * cosRoll + st.x * sinPitch - st.y * sinRoll;
    const deltaSub = surf.height - zStation;

    const kBuoy = RHO_WATER * G * area;
    const fStatic = kBuoy * clamp(deltaSub, -eqSub, spec.freeboardM * 1.45);

    // Station vertical velocity relative to local wave orbital vertical velocity (zero damping when airborne!)
    const vStUp = radialVel + pitchVel * st.x - rollVel * st.y;
    const wetMask = smoothstep(-eqSub, 0.04, deltaSub);
    const fDamp = (surf.orbitalUp - vStUp) * (RHO_WATER * 1.65 * area) * wetMask;

    const fzStation = fStatic + fDamp;
    buoyFz += fzStation;
    buoyMy += st.x * fzStation;

    // Ochi-Motter Bow Slamming on bow stem station (i === 0):
    // Triggered when emerged bow re-enters a steep wave crest at high downward relative impact velocity!
    if (i === 0) {
      bowSub = deltaSub;
      const vImpact = surf.orbitalUp - vStUp; // positive = water slamming upward into descending bow
      const wasEmerged = prevBowSub < -0.025;
      if ((wasEmerged || deltaSub < 0.16) && deltaSub > -0.03 && vImpact > 1.25) {
        // Wagner / Ochi-Motter deadrise factor: flatter bows (26°) slam harder than deep-V bows (38°)
        const tanBeta = Math.max(0.28, Math.tan(st.deadriseRad));
        const cSlam = clamp(0.42 / (tanBeta * tanBeta), 0.35, 2.2);
        const entryFactor = wasEmerged ? 1.0 : smoothstep(1.25, 2.6, vImpact) * 0.65;
        const slamMag = Math.min(
          0.5 * RHO_WATER * cSlam * area * vImpact * vImpact * entryFactor,
          spec.massKg * G * 1.4
        );
        slamFz += slamMag;
        slamMy += st.x * slamMag * 0.72;
        slamFx -= slamMag * 0.28; // Bow wave-entry slamming brakes forward speed cleanly!
        slamIntensity = clamp(slamMag / (spec.massKg * G * 0.65), 0, 1);
      }
    }
  }

  const invTotalArea = 1.0 / Math.max(totalArea, 1e-4);
  meanWaterH *= invTotalArea;
  meanOrbUp *= invTotalArea;
  curX *= invTotalArea;
  curY *= invTotalArea;
  curZ *= invTotalArea;
  orbX *= invTotalArea;
  orbY *= invTotalArea;
  orbZ *= invTotalArea;

  const avgBowH = bowW > 1e-4 ? bowH / bowW : meanWaterH;
  const avgSternH = sternW > 1e-4 ? sternH / sternW : meanWaterH;
  const avgPortH = portW > 1e-4 ? portH / portW : meanWaterH;
  const avgStbdH = stbdW > 1e-4 ? stbdH / stbdW : meanWaterH;

  // Effective longitudinal & transverse lever arms of weighted stations
  const wavePitchRad = Math.atan2(avgBowH - avgSternH, spec.lwlM * 0.56);
  const waveRollRad = Math.atan2(avgPortH - avgStbdH, spec.beamM * 0.68);

  // =========================================================================
  // 2. Ballast Keel GZ(phi) Righting Stability + Breaking Wave Knockdown
  // =========================================================================
  const relRoll = roll - waveRollRad;
  const gzM = evaluateGzCurveM(Math.abs(relRoll), spec);
  const rightingMx = -Math.sign(relRoll) * spec.massKg * G * gzM;

  // Hydrodynamic roll damping (hull bilges + deep fin keel resisting roll velocity)
  const keelRollArm = Math.abs(spec.keelCenterZ);
  const keelRollDragCoeff = RHO_WATER * spec.keelAreaM2 * keelRollArm * keelRollArm * keelRollArm;
  const linRollDamp =
    -rollVel * (Math.sqrt(spec.ixx * spec.massKg * G * spec.gm0M) * 0.42);
  const quadRollDamp = -rollVel * Math.abs(rollVel) * keelRollDragCoeff * 1.15;

  // Pitch damping supplement for clean wave-riding behavior
  const pitchDampMy = -pitchVel * (spec.iyy * 0.65);

  // Breaking wave crest impact (when Jacobian < 0.55 on a steep beam sea)
  const breakingImpact = smoothstep(0.58, 0.12, minJacobian);
  let breakingRollMx = 0;
  let breakingSwayFy = 0;
  if (breakingImpact > 0.01) {
    const slopeSign = waveRollRad >= 0 ? 1 : -1;
    const slopeMag = Math.min(Math.abs(waveRollRad) * 2.2, 1.0);
    breakingRollMx = slopeSign * breakingImpact * slopeMag * spec.massKg * G * spec.maxGzM * 1.35;
    // Breaking crest also shoves hull bodily down the wave face
    breakingSwayFy = slopeSign * breakingImpact * slopeMag * spec.massKg * G * 0.28;
  }

  // =========================================================================
  // 3. Relative Water Velocity (Current + Orbital Wave Particle Drift)
  // =========================================================================
  // Smith-effect depth-averaged orbital coupling across hull & keel draft
  const waterVel3: Vec3 = {
    x: curX + orbX * 0.48,
    y: curY + orbY * 0.48,
    z: curZ + orbZ * 0.48,
  };
  const rel3: Vec3 = {
    x: vel3D.x - waterVel3.x,
    y: vel3D.y - waterVel3.y,
    z: vel3D.z - waterVel3.z,
  };
  const vFwd = dot3(rel3, fwd);
  const vSide = dot3(rel3, rgt);
  const absVFwd = Math.abs(vFwd);
  const absVSide = Math.abs(vSide);

  // =========================================================================
  // 4. DSYHS Hull Resistance: Skin Friction, DLR Froude Curve, Heeled Drag & Surfing
  // =========================================================================
  // ITTC-57 viscous friction line
  const re = Math.max(1.0e5, absVFwd * spec.lwlM / NU_WATER);
  const logRe = Math.log10(re);
  const cf = 0.075 / Math.max(4.0, (logRe - 2.0) * (logRe - 2.0));

  const hullWaveCelerity = Math.sqrt(G * spec.lwlM);
  const froude = absVFwd / hullWaveCelerity;

  // Semi-planing lift factor (strong on Light Racer above Fn ~ 0.37, minimal on Heavy Cruiser)
  const planingProgress =
    smoothstep(spec.planingThresholdFroude, spec.planingThresholdFroude + 0.32, froude) *
    spec.planingLiftFactor;

  // Dynamic wetted surface reduction when planing; slight increase when heeled hard
  const heelWetScale = 1.0 + 0.14 * sinRoll * sinRoll;
  const effWettedArea = spec.wettedAreaM2 * heelWetScale * (1.0 - 0.24 * planingProgress);

  const skinDragMag = 0.5 * RHO_WATER * absVFwd * absVFwd * effWettedArea * cf * 1.18;

  // Delft Systematic Yacht Hull Series (Keuning & Katgert 2008) DLR-scaled C1 Froude residuary curve:
  // Slender low-DLR Light Racer (~85) carries ~16% less wave-making ratio than fuller Heavy Cruiser (~195)
  const dispWeight = spec.massKg * G;
  const dlrScale = clamp(Math.pow(spec.dlr / 140.0, 0.34), 0.78, 1.24);
  const baseCoeff = 0.0022 * dlrScale;
  let residuaryRatio: number;
  if (froude <= 0.44) {
    residuaryRatio = baseCoeff * Math.pow(froude / 0.22, 4.15);
  } else {
    const humpVal = baseCoeff * Math.pow(0.44 / 0.22, 4.15);
    const humpSlope = (4.15 / 0.44) * humpVal;
    const excess = froude - 0.44;
    const dispContinuation = humpVal + excess * (humpSlope + excess * 2.8);
    const planingCurve = humpVal + humpSlope * Math.tanh(excess * 1.6) * 0.24 + excess * 0.024;
    const planeBlend = clamp(spec.planingLiftFactor * 1.18, 0, 0.94);
    residuaryRatio = dispContinuation * (1.0 - planeBlend) + planingCurve * planeBlend;
  }

  // Heeled residuary resistance Delta R_r(phi): asymmetric immersed hull distortion past 20° heel!
  const heeledResidRatio = 0.016 * sinRoll * sinRoll * Math.pow(Math.min(froude, 0.65), 1.8);
  const residuaryDragMag = dispWeight * (residuaryRatio + heeledResidRatio);

  // Wave added resistance when pitching into steep HEAD-SEAS (not when surfing following seas!)
  const orbFwd = dot3({ x: orbX, y: orbY, z: orbZ }, fwd);
  const headSeaOpposition = clamp(-orbFwd * 0.45 + Math.max(0, wavePitchRad) * 2.5, 0, 1.2);
  const pitchActivity = clamp(Math.abs(pitchVel) * 0.65 * headSeaOpposition + Math.max(0, wavePitchRad) * 1.4, 0, 1.2);
  const headSeaFactor = vFwd > 0.3 ? smoothstep(0.3, 2.8, vFwd) : 0;
  const chopSensitivity = spec.massKg < 3000 ? 0.018 : 0.009;
  const waveAddedDragMag = dispWeight * chopSensitivity * pitchActivity * headSeaFactor;

  const reverseScale = vFwd < 0 ? 1.85 : 1.0;
  const linearSurgeDrag = -vFwd * (spec.massKg * 0.008);
  const hullDragFx =
    -Math.sign(vFwd) * (skinDragMag + residuaryDragMag + waveAddedDragMag) * reverseScale +
    linearSurgeDrag;

  // Dynamic planing hydrodynamic lift (lifts bow & hull slightly at high planing speeds)
  const planingLiftFz = planingProgress * dispWeight * 0.065;
  const planingTrimMy = planingProgress * dispWeight * spec.lwlM * 0.012;

  // Froude-Krylov wave-slope gravity force: longitudinal surfing & lateral beam-sea sliding!
  const surfGain = 0.92 + spec.planingLiftFactor * 0.24;
  const waveSurfFx = -dispWeight * Math.sin(clamp(wavePitchRad, -0.45, 0.45)) * surfGain;
  const waveSurfFy = dispWeight * Math.sin(clamp(waveRollRad, -0.45, 0.45)) * 0.42;

  const isSurfing =
    vFwd * MS_TO_KNOTS > spec.hullSpeedKnots * 1.14 &&
    (planingProgress > 0.22 || wavePitchRad < -0.035);

  // =========================================================================
  // 5. Added-Mass Coriolis & Munk Moment (Rigid-Body Fluid Cross-Coupling)
  // =========================================================================
  const coriolisFx = spec.addedMassSway * vSide * yawVel * 0.65;
  const coriolisFy = -spec.addedMassSurge * vFwd * yawVel;
  // Munk destabilizing yaw moment from elongated hull added-mass anisotropy (damped by keel)
  const munkMz = -(spec.addedMassSway - spec.addedMassSurge) * vFwd * vSide * 0.34;

  // =========================================================================
  // 6. Keel Foil Lift (Exact Inflow-Normal Projection), Induced Drag & Weather Helm
  // =========================================================================
  const speedSq = vFwd * vFwd + vSide * vSide;
  const speed = Math.sqrt(speedSq);
  const leewayRad = speed > 0.12 ? Math.atan2(-vSide, Math.max(absVFwd, 0.18)) : 0;
  const absLeeway = Math.abs(leewayRad);

  const keelAr = spec.keelAspectRatio;
  const keelSlope = (2 * Math.PI * keelAr) / (keelAr + 2.0);
  const clKeelAttach = keelSlope * Math.sin(absLeeway);
  const clKeelPost = 0.84 * Math.sin(2.0 * absLeeway);
  const keelStall = smoothstep(12.5 * DEG2RAD, 22.0 * DEG2RAD, absLeeway);
  const clKeel = (clKeelAttach * (1 - keelStall) + clKeelPost * keelStall) * Math.sign(leewayRad);

  const cdiKeel = (clKeel * clKeel) / (Math.PI * keelAr * 0.82);
  const cdKeel = 0.012 + cdiKeel + 0.72 * keelStall * Math.sin(absLeeway) * Math.sin(absLeeway);

  const keelCos2 = Math.max(0.18, cosRoll * cosRoll);
  const effKeelArea = spec.keelAreaM2 * 1.55;
  const qKeel = 0.5 * RHO_WATER * speedSq;

  // Exact inflow-normal lift & inflow-parallel drag projection in horizontal boat plane
  const liftKeelMag = qKeel * effKeelArea * clKeel * keelCos2;
  const dragKeelMag = qKeel * spec.keelAreaM2 * cdKeel;
  let keelFx = 0;
  let keelFy = 0;
  if (speed > 0.05) {
    const uFlowX = -vFwd / speed; // water flow relative to boat
    const uFlowY = -vSide / speed;
    // Unit normal to water flow pointing roughly +y (starboard) when moving forward (uFlowX < 0): (-uFlowY, -uFlowX)
    const uLiftX = -uFlowY;
    const uLiftY = -uFlowX;
    keelFx = liftKeelMag * uLiftX + dragKeelMag * uFlowX;
    keelFy = liftKeelMag * uLiftY + dragKeelMag * uFlowY;
  }

  // Low-speed / broadside hull lateral resistance (bluff-body canoe drag)
  const hullSideArea = spec.lwlM * (spec.draftM * 0.42);
  const hullSideDragFy =
    -0.5 * RHO_WATER * vSide * absVSide * hullSideArea * 0.95 - vSide * spec.massKg * 0.42;

  // Asymmetric Heeled CLR Shift (shifts forward with heel -> authentic weather helm!)
  const clrX = spec.keelClrX + 0.32 * Math.sin(Math.abs(roll)) * spec.lwlM * 0.08;
  const keelMx = spec.keelCenterZ * cosRoll * keelFy;
  const keelMz = clrX * keelFy;

  // Asymmetric immersed leeward bow cheek moment (heeled bow wave pushes bow into wind!)
  const asymHullYawMz =
    -sinRoll * 0.5 * RHO_WATER * vFwd * absVFwd * spec.lwlM * spec.beamM * 0.016;

  // Hull hydrodynamic yaw damping
  const hullYawDampMz =
    -yawVel * (spec.izz * 0.72 + RHO_WATER * spec.lwlM * spec.lwlM * spec.lwlM * 0.045 * absVFwd) -
    yawVel * Math.abs(yawVel) * (RHO_WATER * Math.pow(spec.lwlM, 4) * 0.0085);

  // =========================================================================
  // 7. Auxiliary Engine Thrust & Propwash
  // =========================================================================
  const clampedThrottle = clamp(engineThrottle, -0.4, 1.0);
  const engineFx = clampedThrottle * spec.engineMaxThrustN;
  const propwashMs =
    clampedThrottle > 0.01
      ? Math.sqrt((2.0 * engineFx) / (RHO_WATER * (spec.rudderAreaM2 * 0.75 + 0.18))) * 0.68
      : 0;

  // =========================================================================
  // 8. Rudder Foil (Exact Inflow-Normal Projection) + Heel Ventilation / Broach Stall
  // =========================================================================
  const uRudFlow = vFwd + propwashMs;
  const vRudBoatSide = vSide + yawVel * spec.rudderX;
  const vRudWaterSide = -vRudBoatSide;
  const rudSpeedSq = uRudFlow * uRudFlow + vRudWaterSide * vRudWaterSide;
  const rudSpeed = Math.sqrt(rudSpeedSq);

  const flowSign = uRudFlow >= 0 ? 1 : -1;
  const inflowAngle = rudSpeed > 0.08 ? Math.atan2(vRudWaterSide, Math.max(Math.abs(uRudFlow), 0.14)) : 0;
  const alphaRud = clamp(inflowAngle - flowSign * rudderAngleRad, -Math.PI * 0.48, Math.PI * 0.48);
  const absAlphaRud = Math.abs(alphaRud);

  // Heel ventilation: above ~34° heel, single rudder starts drawing air; past ~42° it ventilates/broaches!
  const ventFactor = smoothstep(34.0 * DEG2RAD, 48.0 * DEG2RAD, Math.abs(roll));
  const rudderImmersion = 1.0 - ventFactor * 0.76;
  const rudStallAngle = (24.5 - ventFactor * 12.0) * DEG2RAD;
  const aeroStall = smoothstep(rudStallAngle * 0.85, rudStallAngle * 1.48, absAlphaRud);
  // Only report hydrodynamic rudder stall/broach when there is meaningful flow over the foil (avoids false broach alarms when stopped/drifting in irons)
  const flowActive = smoothstep(0.55, 1.8, Math.abs(uRudFlow));
  const rudderStall = clamp(aeroStall * flowActive * (1 - ventFactor * 0.32) + ventFactor * 0.68, 0, 1);

  const rudAr = spec.rudderAspectRatio;
  const rudSlope = (2 * Math.PI * rudAr) / (rudAr + 2.0);
  const clRudAttach = rudSlope * Math.sin(absAlphaRud);
  const clRudPost = 0.72 * Math.sin(2.0 * absAlphaRud);
  const clRud =
    (clRudAttach * (1 - aeroStall) + clRudPost * aeroStall) *
    Math.sign(alphaRud) *
    rudderImmersion;
  const cdRud =
    (0.014 +
      (clRud * clRud) / (Math.PI * rudAr * 0.8) +
      0.85 * aeroStall * Math.sin(absAlphaRud) * Math.sin(absAlphaRud)) *
    rudderImmersion;

  const qRud = 0.5 * RHO_WATER * rudSpeedSq;
  const liftRudMag = qRud * spec.rudderAreaM2 * clRud * Math.max(0.25, Math.abs(cosRoll));
  const dragRudMag = qRud * spec.rudderAreaM2 * cdRud;
  let rudderFx = 0;
  let rudderFy = 0;
  if (rudSpeed > 0.05) {
    const rFlowX = -uRudFlow / rudSpeed;
    const rFlowY = vRudWaterSide / rudSpeed;
    const rLiftX = -rFlowY * flowSign;
    const rLiftY = -rFlowX * flowSign;
    rudderFx = liftRudMag * rLiftX + dragRudMag * rFlowX;
    rudderFy = liftRudMag * rLiftY + dragRudMag * rFlowY;
  }
  const rudderMx = spec.rudderZ * cosRoll * rudderFy;
  const rudderMz = spec.rudderX * rudderFy;

  // =========================================================================
  // 9. Live Wave-Trough & Heeled-Draft Tidal Grounding
  // =========================================================================
  const geo = geography.sampleDir(dir);
  // Instantaneous water column depth includes live tide, storm surge AND passing wave trough/crest!
  const effectiveDepthM = Math.max(0, -geo.elevation + meanWaterH);
  // Heeling a keelboat reduces effective vertical keel draft (classic shoal-escape seamanship!)
  const effDraftM = spec.draftM * Math.max(0.55, Math.abs(cosRoll));
  const underKeelClearanceM = effectiveDepthM - effDraftM;
  const isGrounded = underKeelClearanceM < 0 || geo.isLand;

  let groundFx = 0;
  let groundFy = 0;
  let groundFz = 0;
  let groundMx = 0;
  let groundMz = 0;

  if (isGrounded) {
    const pen = clamp(-underKeelClearanceM, 0.05, 2.8);
    const vGroundFwd = dot3(vel3D, fwd);
    const vGroundSide = dot3(vel3D, rgt);

    groundFz = pen * spec.massKg * 24.0 - radialVel * spec.massKg * 6.5;

    const frictionRate = 3.2 + pen * 4.8;
    groundFx = -vGroundFwd * spec.massKg * frictionRate;
    groundFy = -vGroundSide * spec.massKg * (frictionRate * 1.4);

    groundMx = -rollVel * spec.ixx * 2.2 - roll * spec.ixx * 1.2;
    groundMz = -yawVel * spec.izz * 3.0;

    if (geo.isLand || effectiveDepthM < effDraftM * 0.65) {
      const cn = geography.sampleCoastNormalLocal(dir);
      const frame = getTangentFrame(dir);
      const offshore3: Vec3 = {
        x: -(frame.east.x * cn.nE + frame.south.x * cn.nS),
        y: -(frame.east.y * cn.nE + frame.south.y * cn.nS),
        z: -(frame.east.z * cn.nE + frame.south.z * cn.nS),
      };
      const pushMag = spec.massKg * (geo.isLand ? 6.5 : 2.2 * pen);
      groundFx += dot3(offshore3, fwd) * pushMag;
      groundFy += dot3(offshore3, rgt) * pushMag;
    }
  }

  const windSide = awaRad >= 0 ? 1 : -1;
  const hydroWeatherHelmNm = (keelMz + asymHullYawMz + munkMz) * windSide;

  const fx = hullDragFx + waveSurfFx + coriolisFx + keelFx + rudderFx + engineFx + slamFx + groundFx;
  const fy = keelFy + hullSideDragFy + waveSurfFy + breakingSwayFy + coriolisFy + rudderFy + groundFy;
  const fz = buoyFz + planingLiftFz + slamFz + groundFz;

  const mx = rightingMx + linRollDamp + quadRollDamp + breakingRollMx + keelMx + rudderMx + groundMx;
  const my = buoyMy + pitchDampMy + planingTrimMy + slamMy;
  const mz = keelMz + asymHullYawMz + munkMz + hullYawDampMz + rudderMz + groundMz;

  return {
    fx,
    fy,
    fz,
    mx,
    my,
    mz,
    meanWaterHeight: meanWaterH,
    wavePitchRad,
    waveRollRad,
    vFwdWater: vFwd,
    vSideWater: vSide,
    leewayDeg: leewayRad * RAD2DEG,
    rudderStall,
    keelStall,
    hydroWeatherHelmNm,
    underKeelClearanceM,
    isGrounded,
    isSurfing,
    breakingImpact,
    bowSub,
    slamIntensity,
  };
}
