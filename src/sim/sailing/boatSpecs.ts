export type BoatClassId = 'light-racer' | 'heavy-cruiser';

/**
 * Mainsail reefing state:
 * 0 = Full main (100% area, 100% CE height)
 * 1 = Reef 1    (72% area,  85% CE height)
 * 2 = Reef 2    (48% area,  72% CE height)
 * 3 = Furled / Down (0% area)
 */
export type ReefLevel = 0 | 1 | 2 | 3;

export const REEF_AREA_FACTOR: Record<ReefLevel, number> = {
  0: 1.0,
  1: 0.72,
  2: 0.48,
  3: 0.0,
};

export const REEF_CE_Z_FACTOR: Record<ReefLevel, number> = {
  0: 1.0,
  1: 0.85,
  2: 0.72,
  3: 0.5,
};

/**
 * Hull buoyancy sampling station in boat body frame:
 * +x = forward bow, +y = starboard, +z = up (0 = design waterline).
 */
export interface HullStation {
  x: number;
  y: number;
  z: number;
  area: number;
  deadriseRad: number;
}

export interface BoatSpec {
  id: BoatClassId;
  name: string;
  shortName: string;
  description: string;

  // Dimensions (meters)
  loaM: number;
  lwlM: number;
  beamM: number;
  draftM: number;
  freeboardM: number;
  mastHeightM: number;
  boomLengthM: number;
  boomHeightM: number;
  jibTackX: number;
  jibHeadZ: number;

  // Mass & Inertia (kg, kg·m²)
  massKg: number;
  ballastKg: number;
  addedMassSurge: number;
  addedMassSway: number;
  addedMassHeave: number;
  ixx: number; // Roll moment of inertia (including added inertia)
  iyy: number; // Pitch moment of inertia (including added inertia)
  izz: number; // Yaw moment of inertia (including added inertia)

  // Hydrostatic Stability (GZ(phi) righting arm curve)
  gm0M: number;
  maxGzM: number;
  maxGzAngleRad: number;
  avsRad: number; // Angle of Vanishing Stability (rad)

  // Sail Plan & Windage (m², m)
  mainAreaM2: number;
  mainCeX: number; // Aft of CLR (negative)
  mainCeZ: number;
  jibAreaM2: number;
  jibCeX: number; // Forward of CLR (positive)
  jibCeZ: number;
  gennakerAreaM2: number; // Asymmetric downwind spinnaker / gennaker
  gennakerCeX: number;
  gennakerCeZ: number;
  rigWindageAreaM2: number;
  hullWindageAreaM2: number;

  // Hydrodynamics (Delft Systematic Yacht Hull Series parameters)
  wettedAreaM2: number;
  hullSpeedKnots: number;
  dlr: number; // Displacement-Length Ratio (light racer ~85, offshore cruiser ~195)
  bowDeadriseDeg: number; // Bow bottom deadrise angle (deg) controlling slamming pressure
  planingThresholdFroude: number;
  planingLiftFactor: number;
  keelAreaM2: number;
  keelAspectRatio: number;
  keelClrX: number;
  keelCenterZ: number;
  rudderAreaM2: number;
  rudderAspectRatio: number;
  rudderX: number; // Aft (negative)
  rudderZ: number;
  maxRudderRad: number;
  engineMaxThrustN: number;
  hullStations: HullStation[];

  // Visual palette metadata (pure numeric data, zero renderer imports)
  hullColorHex: number;
  deckColorHex: number;
  sailTintHex: number;
  cabinHeightM: number;
}

const DEG2RAD = Math.PI / 180;

/**
 * Generates 10 symmetrically balanced 3D buoyancy stations spanning bow to stern
 * and port/starboard, scaled to match the boat's waterplane area with realistic
 * keel/bilge/overhang vertical z offsets and sectional deadrise angles.
 */
function buildHullStations(
  lwlM: number,
  beamM: number,
  totalWaterplaneM2: number,
  bowDeadriseDeg: number
): HullStation[] {
  const bowDr = bowDeadriseDeg * DEG2RAD;
  const midDr = (bowDeadriseDeg * 0.58) * DEG2RAD;
  const aftDr = (bowDeadriseDeg * 0.36) * DEG2RAD;

  // Raw stations with weights chosen so sum(x * w) ≈ 0 and sum(y * w) = 0
  const raw: Array<{ xf: number; yf: number; z: number; w: number; dr: number }> = [
    // Bow stem (slight overhang lift z=+0.05m -> emerges cleanly over crests & slams on re-entry)
    { xf: 0.44, yf: 0.0, z: 0.05, w: 0.065, dr: bowDr },
    // Fore-quarters (port & starboard)
    { xf: 0.22, yf: -0.28, z: 0.01, w: 0.115, dr: bowDr * 0.85 },
    { xf: 0.22, yf: 0.28, z: 0.01, w: 0.115, dr: bowDr * 0.85 },
    // Midships (port & starboard)
    { xf: 0.0, yf: -0.40, z: -0.02, w: 0.145, dr: midDr },
    { xf: 0.0, yf: 0.40, z: -0.02, w: 0.145, dr: midDr },
    // Mid-keel centerline canoe station
    { xf: 0.02, yf: 0.0, z: -0.08, w: 0.095, dr: midDr },
    // Aft-quarters (port & starboard)
    { xf: -0.22, yf: -0.37, z: 0.0, w: 0.105, dr: aftDr },
    { xf: -0.22, yf: 0.37, z: 0.0, w: 0.105, dr: aftDr },
    // Transom quarters (port & starboard)
    { xf: -0.41, yf: -0.26, z: 0.03, w: 0.055, dr: aftDr * 0.8 },
    { xf: -0.41, yf: 0.26, z: 0.03, w: 0.055, dr: aftDr * 0.8 },
  ];

  // Normalize weights and fine-balance longitudinal centroid to 0
  let wSum = 0;
  for (const s of raw) wSum += s.w;

  let xMoment = 0;
  for (const s of raw) xMoment += (s.xf * lwlM) * (s.w / wSum);

  return raw.map((s) => ({
    x: s.xf * lwlM - xMoment,
    y: s.yf * beamM,
    z: s.z,
    area: (s.w / wSum) * totalWaterplaneM2,
    deadriseRad: s.dr,
  }));
}

export const BOAT_SPECS: Record<BoatClassId, BoatSpec> = {
  'light-racer': {
    id: 'light-racer',
    name: '7.5m Baltic Sport Skiff',
    shortName: 'Light Racer',
    description:
      'Featherweight carbon-rigged 7.5m planing keelboat. Lightning acceleration in light air, lively heel in gusts, asymmetric A2 gennaker, and breaks free to surf steep Baltic waves at 12–17+ kt.',

    // Dimensions
    loaM: 7.5,
    lwlM: 7.1,
    beamM: 2.55,
    draftM: 1.75,
    freeboardM: 0.72,
    mastHeightM: 10.8,
    boomLengthM: 3.45,
    boomHeightM: 1.25,
    jibTackX: 3.45,
    jibHeadZ: 9.6,

    // Mass & Inertia
    massKg: 1350,
    ballastKg: 540,
    addedMassSurge: 125,
    addedMassSway: 1180,
    addedMassHeave: 1380,
    ixx: 4600,
    iyy: 8400,
    izz: 6900,

    // Stability curve
    gm0M: 1.15,
    maxGzM: 0.88,
    maxGzAngleRad: 56 * DEG2RAD,
    avsRad: 108 * DEG2RAD,

    // Sails & windage
    mainAreaM2: 21.5,
    mainCeX: -0.58,
    mainCeZ: 4.8,
    jibAreaM2: 13.0,
    jibCeX: 1.65,
    jibCeZ: 4.0,
    gennakerAreaM2: 44.0,
    gennakerCeX: 2.35,
    gennakerCeZ: 5.3,
    rigWindageAreaM2: 0.85,
    hullWindageAreaM2: 2.1,

    // Hydrodynamics (DSYHS)
    wettedAreaM2: 13.4,
    hullSpeedKnots: 6.5,
    dlr: 85,
    bowDeadriseDeg: 26,
    planingThresholdFroude: 0.37,
    planingLiftFactor: 0.76,
    keelAreaM2: 1.48,
    keelAspectRatio: 3.4,
    keelClrX: 0.08,
    keelCenterZ: -0.95,
    rudderAreaM2: 0.56,
    rudderAspectRatio: 3.1,
    rudderX: -3.35,
    rudderZ: -0.55,
    maxRudderRad: 36 * DEG2RAD,
    engineMaxThrustN: 1650,
    hullStations: buildHullStations(7.1, 2.55, 12.2, 26),

    // Visual palette metadata
    hullColorHex: 0x163c68,
    deckColorHex: 0xeef3f8,
    sailTintHex: 0xd9e1e8,
    cabinHeightM: 0.34,
  },

  'heavy-cruiser': {
    id: 'heavy-cruiser',
    name: '11.4m Offshore Blue-Water Cruiser',
    shortName: 'Heavy Cruiser',
    description:
      'Stiff 7.4-tonne Baltic offshore sloop with deep fin-and-skeg keel and cruising asymmetric gennaker. Slices cleanly through steep chop, shrugs off sudden gusts, and boasts a 124° AVS.',

    // Dimensions
    loaM: 11.4,
    lwlM: 10.2,
    beamM: 3.65,
    draftM: 2.05,
    freeboardM: 1.18,
    mastHeightM: 14.8,
    boomLengthM: 4.65,
    boomHeightM: 2.25,
    jibTackX: 5.25,
    jibHeadZ: 13.4,

    // Mass & Inertia
    massKg: 7400,
    ballastKg: 2900,
    addedMassSurge: 660,
    addedMassSway: 6350,
    addedMassHeave: 7500,
    ixx: 39500,
    iyy: 79000,
    izz: 65000,

    // Stability curve
    gm0M: 1.42,
    maxGzM: 1.28,
    maxGzAngleRad: 62 * DEG2RAD,
    avsRad: 124 * DEG2RAD,

    // Sails & windage
    mainAreaM2: 36.0,
    mainCeX: -0.78,
    mainCeZ: 6.4,
    jibAreaM2: 30.0,
    jibCeX: 2.45,
    jibCeZ: 5.4,
    gennakerAreaM2: 78.0,
    gennakerCeX: 3.65,
    gennakerCeZ: 7.2,
    rigWindageAreaM2: 1.65,
    hullWindageAreaM2: 5.4,

    // Hydrodynamics (DSYHS)
    wettedAreaM2: 30.2,
    hullSpeedKnots: 7.9,
    dlr: 195,
    bowDeadriseDeg: 38,
    planingThresholdFroude: 0.44,
    planingLiftFactor: 0.14,
    keelAreaM2: 3.25,
    keelAspectRatio: 2.65,
    keelClrX: 0.12,
    keelCenterZ: -1.18,
    rudderAreaM2: 1.05,
    rudderAspectRatio: 2.55,
    rudderX: -4.95,
    rudderZ: -0.78,
    maxRudderRad: 35 * DEG2RAD,
    engineMaxThrustN: 5800,
    hullStations: buildHullStations(10.2, 3.65, 26.8, 38),

    // Visual palette metadata
    hullColorHex: 0x0f253f,
    deckColorHex: 0xf4efe6,
    sailTintHex: 0xfbf7ee,
    cabinHeightM: 0.72,
  },
};
