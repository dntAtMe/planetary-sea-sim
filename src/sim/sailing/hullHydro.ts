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
 * Evaluates full 6-DOF yacht hydrodynamics, 10-station spherical wave buoyancy,
 * ballast GZ(phi) righting stability, Froude wave-making + semi-planing/surfing,
 * keel & rudder foil dynamics with broach ventilation, auxiliary engine propwash,
 * and live tidal grounding.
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

  // =========================================================================
  // 1. 10-Station Spherical Wave Buoyancy & Sea-State Sampling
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

  let totalWaterplaneArea = 0;
  for (let i = 0; i < spec.hullStations.length; i++) {
    totalWaterplaneArea += spec.hullStations[i].area;
  }
  // Exact physical equilibrium immersion depth: when a station rises above the surface by more than eqSub,
  // buoyancy reaches zero (1.0g free fall), never pulling downward with artificial suction.
  const eqSub = spec.massKg / (RHO_WATER * Math.max(totalWaterplaneArea, 1.0));
  const invR = 1.0 / PLANET_RADIUS;

  for (let i = 0; i < spec.hullStations.length; i++) {
    const st = spec.hullStations[i];
    const wx = st.x * cosPitch;
    const wy = st.y * cosRoll;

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
    curX += surf.current3D.x * area;
    curY += surf.current3D.y * area;
    curZ += surf.current3D.z * area;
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

    // Station vertical elevation (pitch > 0 lifts bow +x, roll > 0 drops stbd +y)
    const zStation = alt + st.x * sinPitch - st.y * sinRoll;
    const deltaSub = surf.height - zStation;

    const kBuoy = RHO_WATER * G * area;
    const fStatic = kBuoy * clamp(deltaSub, -eqSub, spec.freeboardM * 1.45);

    // Station vertical velocity relative to local wave orbital vertical velocity (zero damping once airborne!)
    const vStUp = radialVel + pitchVel * st.x - rollVel * st.y;
    const wetMask = smoothstep(-eqSub, 0.04, deltaSub);
    const fDamp = (surf.orbitalUp - vStUp) * (RHO_WATER * 1.65 * area) * wetMask;

    const fzStation = fStatic + fDamp;
    buoyFz += fzStation;
    // Pitch torque (+bow up = +st.x * fz)
    buoyMy += st.x * fzStation;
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
  // Relative roll to instantaneous local wave slope avoids double-counting station BM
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
  if (breakingImpact > 0.01) {
    // Breaking crest imparts a steep rolling impulse aligned with wave slope
    const slopeSign = waveRollRad >= 0 ? 1 : -1;
    breakingRollMx =
      slopeSign *
      breakingImpact *
      Math.min(Math.abs(waveRollRad) * 2.2, 1.0) *
      spec.massKg *
      G *
      spec.maxGzM *
      1.35;
  }

  // =========================================================================
  // 3. Relative Water Velocity (Current + Orbital Wave Particle Drift)
  // =========================================================================
  const waterVel3: Vec3 = {
    x: curX + orbX * 0.42,
    y: curY + orbY * 0.42,
    z: curZ + orbZ * 0.42,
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
  // 4. Hull Resistance: Skin Friction, Froude Wall, Semi-Planing & Wave Surfing
  // =========================================================================
  // ITTC-57 viscous friction line
  const re = Math.max(1.0e5, absVFwd * spec.lwlM / NU_WATER);
  const logRe = Math.log10(re);
  const cf = 0.075 / Math.max(4.0, (logRe - 2.0) * (logRe - 2.0));

  // Froude number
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

  // Delft-inspired C1-continuous Froude wave-making residuary resistance:
  // Rises steeply across Fn = 0.32..0.44 (displacement hull-speed wall),
  // then transitions smoothly onto a flat planing slope when planingLiftFactor is high!
  const dispWeight = spec.massKg * G;
  let residuaryRatio: number;
  if (froude <= 0.44) {
    // Classic rapid displacement rise: ~0.006 at Fn=0.28, ~0.022 at Fn=0.36, ~0.039 at Fn=0.44
    residuaryRatio = 0.0022 * Math.pow(froude / 0.22, 4.15);
  } else {
    // C1-continuous continuation past primary hull-speed hump (zero step discontinuity at Fn = 0.44)
    const humpVal = 0.0022 * Math.pow(0.44 / 0.22, 4.15); // ~0.0391
    const humpSlope = (4.15 / 0.44) * humpVal; // exact derivative at Fn = 0.44 (~0.369)
    const excess = froude - 0.44;
    const dispContinuation = humpVal + excess * (humpSlope + excess * 2.8);
    // Planing hull crests the hump smoothly and flattens onto low-slope hydrodynamic lift
    const planingCurve = humpVal + humpSlope * Math.tanh(excess * 1.6) * 0.24 + excess * 0.024;
    const planeBlend = clamp(spec.planingLiftFactor * 1.18, 0, 0.94);
    residuaryRatio = dispContinuation * (1.0 - planeBlend) + planingCurve * planeBlend;
  }
  const residuaryDragMag = dispWeight * residuaryRatio;

  // Wave added resistance when pitching into steep HEAD-SEAS (not when surfing following seas!)
  // Approximated via head-sea orbital opposition + upward bow pitching activity
  const orbFwd = dot3({ x: orbX, y: orbY, z: orbZ }, fwd);
  const headSeaOpposition = clamp(-orbFwd * 0.45 + Math.max(0, wavePitchRad) * 2.5, 0, 1.2);
  const pitchActivity = clamp(Math.abs(pitchVel) * 0.65 * headSeaOpposition + Math.max(0, wavePitchRad) * 1.4, 0, 1.2);
  const headSeaFactor = vFwd > 0.3 ? smoothstep(0.3, 2.8, vFwd) : 0;
  // Lighter hulls get slowed slightly more per tonne by steep chop than heavy 7.4t cruisers
  const chopSensitivity = spec.massKg < 3000 ? 0.018 : 0.009;
  const waveAddedDragMag = dispWeight * chopSensitivity * pitchActivity * headSeaFactor;

  // Reverse hull transom drag penalty if backing up
  const reverseScale = vFwd < 0 ? 1.85 : 1.0;

  // Tiny low-speed viscous rest damping so boat comes smoothly to 0 kt in dead calm
  const linearSurgeDrag = -vFwd * (spec.massKg * 0.008);
  const hullDragFx =
    -Math.sign(vFwd) * (skinDragMag + residuaryDragMag + waveAddedDragMag) * reverseScale +
    linearSurgeDrag;

  // Dynamic planing hydrodynamic lift (lifts bow & hull slightly at high planing speeds)
  const planingLiftFz = planingProgress * dispWeight * 0.065;
  const planingTrimMy = planingProgress * dispWeight * spec.lwlM * 0.012;

  // Gravity surfing force along instantaneous wave slope (bow down wave face -> accelerates!)
  // Light planing hull surfs eagerly down steep faces!
  const surfGain = 0.85 + spec.planingLiftFactor * 0.65;
  const waveSurfFx = -dispWeight * Math.sin(clamp(wavePitchRad, -0.45, 0.45)) * surfGain;

  const isSurfing =
    vFwd * MS_TO_KNOTS > spec.hullSpeedKnots * 1.14 &&
    (planingProgress > 0.22 || wavePitchRad < -0.035);

  // =========================================================================
  // 5. Keel Foil Lift, Induced Drag, Stall & Authentic Weather Helm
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

  // Induced drag + profile drag + separated stall drag
  const cdiKeel = (clKeel * clKeel) / (Math.PI * keelAr * 0.82);
  const cdKeel = 0.012 + cdiKeel + 0.72 * keelStall * Math.sin(absLeeway) * Math.sin(absLeeway);

  // Effective keel + canoe-body lateral foil area (heeling projects keel area by cos²(roll))
  const keelCos2 = Math.max(0.18, cosRoll * cosRoll);
  const effKeelArea = spec.keelAreaM2 * 1.55;
  const qKeel = 0.5 * RHO_WATER * speedSq;

  // Foil lift opposes leeway (+fy when vSide < 0); foil drag opposes water speed
  const keelFy = qKeel * effKeelArea * clKeel * keelCos2;
  const keelFx = speed > 0.05 ? -qKeel * spec.keelAreaM2 * cdKeel * (vFwd / speed) : 0;

  // Low-speed / broadside hull lateral resistance (bluff-body canoe drag)
  const hullSideArea = spec.lwlM * (spec.draftM * 0.42);
  const hullSideDragFy =
    -0.5 * RHO_WATER * vSide * absVSide * hullSideArea * 0.95 - vSide * spec.massKg * 0.42;

  // Asymmetric Heeled CLR Shift (shifts forward with heel -> authentic weather helm!)
  const clrX = spec.keelClrX + 0.32 * Math.sin(Math.abs(roll)) * spec.lwlM * 0.08;
  const keelMx = spec.keelCenterZ * cosRoll * keelFy; // Adds to real sail-keel heeling couple!
  const keelMz = clrX * keelFy;

  // Asymmetric immersed leeward bow cheek moment (heeled bow wave pushes bow into wind!)
  const asymHullYawMz =
    -sinRoll * 0.5 * RHO_WATER * vFwd * absVFwd * spec.lwlM * spec.beamM * 0.016;

  // Hull hydrodynamic yaw damping (canoe body resisting rotation)
  const hullYawDampMz =
    -yawVel * (spec.izz * 0.72 + RHO_WATER * spec.lwlM * spec.lwlM * spec.lwlM * 0.045 * absVFwd) -
    yawVel * Math.abs(yawVel) * (RHO_WATER * Math.pow(spec.lwlM, 4) * 0.0085);

  // =========================================================================
  // 6. Auxiliary Engine Thrust & Propwash
  // =========================================================================
  const clampedThrottle = clamp(engineThrottle, -0.4, 1.0);
  const engineFx = clampedThrottle * spec.engineMaxThrustN;
  // Propwash jet speed over the rudder when engine is pushing forward
  const propwashMs =
    clampedThrottle > 0.01
      ? Math.sqrt((2.0 * engineFx) / (RHO_WATER * (spec.rudderAreaM2 * 0.75 + 0.18))) * 0.68
      : 0;

  // =========================================================================
  // 7. Rudder Foil + Heel Ventilation / Broach Stall
  // =========================================================================
  const uRudFlow = vFwd + propwashMs;
  const vRudBoatSide = vSide + yawVel * spec.rudderX;
  const vRudWaterSide = -vRudBoatSide; // Relative water velocity hitting rudder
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
  const rudderFy = qRud * spec.rudderAreaM2 * clRud * Math.max(0.25, Math.abs(cosRoll));
  const rudderFx =
    rudSpeed > 0.05 ? -qRud * spec.rudderAreaM2 * cdRud * (uRudFlow / rudSpeed) : 0;
  const rudderMx = spec.rudderZ * cosRoll * rudderFy;
  const rudderMz = spec.rudderX * rudderFy;

  // =========================================================================
  // 8. Live Tidal Grounding (Under-Keel Clearance with Tide + Surge)
  // =========================================================================
  const geo = geography.sampleDir(dir);
  const effectiveDepthM = Math.max(0, -geo.elevation + ocean.seaLevelM);
  const underKeelClearanceM = effectiveDepthM - spec.draftM;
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

    // Sandy-bottom vertical keel support + damping
    groundFz = pen * spec.massKg * 24.0 - radialVel * spec.massKg * 6.5;

    // Strong seabed keel friction slowing the yacht to a halt
    const frictionRate = 3.2 + pen * 4.8;
    groundFx = -vGroundFwd * spec.massKg * frictionRate;
    groundFy = -vGroundSide * spec.massKg * (frictionRate * 1.4);

    // Damps yaw and roll against bottom
    groundMx = -rollVel * spec.ixx * 2.2 - roll * spec.ixx * 1.2;
    groundMz = -yawVel * spec.izz * 3.0;

    // If pushed onto dry shoreline / very shallow bank, gently push offshore along -coastNormal
    if (geo.isLand || effectiveDepthM < spec.draftM * 0.65) {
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

  // Hydrodynamic weather helm (positive = rounds up into the wind)
  const windSide = awaRad >= 0 ? 1 : -1;
  const hydroWeatherHelmNm = (keelMz + asymHullYawMz) * windSide;

  const fx = hullDragFx + waveSurfFx + keelFx + rudderFx + engineFx + groundFx;
  const fy = keelFy + hullSideDragFy + rudderFy + groundFy;
  const fz = buoyFz + planingLiftFz + groundFz;

  const mx = rightingMx + linRollDamp + quadRollDamp + breakingRollMx + keelMx + rudderMx + groundMx;
  const my = buoyMy + pitchDampMy + planingTrimMy;
  const mz = keelMz + asymHullYawMz + hullYawDampMz + rudderMz + groundMz;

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
  };
}
