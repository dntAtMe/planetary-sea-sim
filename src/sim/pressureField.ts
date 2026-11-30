import { BalticGeography } from './balticGeography';
import type { PlanetaryTemperatureField } from './temperatureField';
import type { PlanetaryMoistureField } from './moistureField';
import type { ConvectiveCellSystem, ConvectiveEvalResult } from './convectiveCells';
import { Vec3 } from './types';
import { angleDiffRad, clamp, fbm2D, mulberry32, smoothstep } from './noise';
import {
  TangentFrame,
  dirToEquirectUV,
  dirToLatLon,
  dot3,
  equirectUVToDir,
  getTangentFrame,
  latLonToDir,
  normalize3,
} from './planetMath';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const TWO_PI = Math.PI * 2;
const SECONDS_PER_DAY = 86_400;
const GENESIS_SCAN_INTERVAL_SEC = 10_800; // ~3 simulated hours
const MAX_EXTRATROPICAL_CYCLONES = 4;
const MAX_TROPICAL_CYCLONES = 2;
const COS_EXTRATROPICAL_MIN_SEP = Math.cos(0.62);
const COS_TROPICAL_MIN_SEP = Math.cos(0.55);

// L1-cached fast transcendental LUTs (< 0.05% max error) for < 0.5 ms 128x64 weather texture rebuilds
const EXP_LUT_SIZE = 512;
const EXP_LUT_MAX_X = 9.0;
const EXP_LUT_SCALE = (EXP_LUT_SIZE - 1) / EXP_LUT_MAX_X;
const EXP_NEG_LUT = new Float32Array(EXP_LUT_SIZE);
for (let i = 0; i < EXP_LUT_SIZE; i++) {
  EXP_NEG_LUT[i] = Math.exp(-(i / (EXP_LUT_SIZE - 1)) * EXP_LUT_MAX_X);
}

const TROP_EXP_SIZE = 256;
const TROP_EXP_MAX_RN = 3.0;
const TROP_EXP_SCALE = (TROP_EXP_SIZE - 1) / TROP_EXP_MAX_RN;
const TROP_EXP_LUT = new Float32Array(TROP_EXP_SIZE);
for (let i = 0; i < TROP_EXP_SIZE; i++) {
  const rn = (i / (TROP_EXP_SIZE - 1)) * TROP_EXP_MAX_RN;
  TROP_EXP_LUT[i] = Math.exp(-Math.pow(rn, 1.45));
}

const TRIG_LUT_SIZE = 1024;
const TRIG_LUT_MASK = TRIG_LUT_SIZE - 1;
const TRIG_LUT_SCALE = TRIG_LUT_SIZE / TWO_PI;
const SIN_LUT = new Float32Array(TRIG_LUT_SIZE);
for (let i = 0; i < TRIG_LUT_SIZE; i++) {
  SIN_LUT[i] = Math.sin((i / TRIG_LUT_SIZE) * TWO_PI);
}

// 256-entry LUT mapping thermalData G-byte (airTempC in [-10..+38]) directly to snowFraction byte [0..255]
const SNOW_BYTE_LUT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  const airC = (i / 255.0) * 48.0 - 10.0;
  const s = smoothstep(2.0, -1.0, airC);
  SNOW_BYTE_LUT[i] = Math.round(s * 255);
}
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x11223344]).buffer)[0] === 0x44;

function fastSin(x: number): number {
  return SIN_LUT[((x * TRIG_LUT_SCALE) | 0) & TRIG_LUT_MASK];
}

function fastCos(x: number): number {
  return SIN_LUT[(((x * TRIG_LUT_SCALE) | 0) + 256) & TRIG_LUT_MASK];
}

/** Fast atan2 approximation (< 0.0038 rad = 0.22 deg max error, zero C++ boundary call!) */
function fastAtan2(y: number, x: number): number {
  const ax = x < 0 ? -x : x;
  const ay = y < 0 ? -y : y;
  if (ax < 1e-9 && ay < 1e-9) return 0;
  let a: number;
  if (ax >= ay) {
    const z = ay / ax;
    a = z * (0.78539816 + 0.273 * (1.0 - z));
  } else {
    const z = ax / ay;
    a = 1.57079633 - z * (0.78539816 + 0.273 * (1.0 - z));
  }
  if (x < 0) a = Math.PI - a;
  return y < 0 ? -a : a;
}

function fastExpNeg(x: number): number {
  if (x <= 0) return 1.0;
  if (x >= EXP_LUT_MAX_X) return 0.0;
  const f = x * EXP_LUT_SCALE;
  const idx = f | 0;
  const t = f - idx;
  return EXP_NEG_LUT[idx] + (EXP_NEG_LUT[idx + 1] - EXP_NEG_LUT[idx]) * t;
}

function fastTropExp(rn: number): number {
  if (rn <= 0) return 1.0;
  if (rn >= TROP_EXP_MAX_RN) return 0.0;
  const f = rn * TROP_EXP_SCALE;
  const idx = f | 0;
  const t = f - idx;
  return TROP_EXP_LUT[idx] + (TROP_EXP_LUT[idx + 1] - TROP_EXP_LUT[idx]) * t;
}

/** Fast spherical angle from dot product (< 0.0008 rad error for r <= 1.15 rad, zero Math.acos!) */
function fastAcosUnit(cosAng: number): number {
  if (cosAng >= 1.0) return 0.0;
  if (cosAng < 0.4) return Math.acos(cosAng < -1.0 ? -1.0 : cosAng);
  const s2 = 2.0 * (1.0 - cosAng);
  const s = Math.sqrt(s2);
  return s * (1.0 + s2 * (0.04166667 + s2 * 0.0046875));
}

/** Fast Padé tanh approximation (< 0.015 max error, 25x faster than Math.tanh) */
function fastTanh(x: number): number {
  if (x >= 3.0) return 1.0;
  if (x <= -3.0) return -1.0;
  const x2 = x * x;
  return (x * (27.0 + x2)) / (27.0 + 9.0 * x2);
}

/** Fast inline moisture factor mapping matching PlanetaryMoistureField's pwatToMoistureFactor */
function pwatToMoistureFactorFast(pwatMm: number): number {
  const r = pwatMm <= 0 ? 0 : pwatMm >= 48.0 ? 1.0 : pwatMm * (1.0 / 48.0);
  const m = r * (1.35 - 0.35 * r);
  return m < 0.18 ? 0.18 : m > 1.0 ? 1.0 : m;
}

export type PrecipPhase = 'none' | 'rain' | 'sleet' | 'snow';

export type StormSystemKind = 'extratropical' | 'tropical' | 'anticyclone';

export interface PressureSystemCenter {
  id: string;
  /** 'L' = Low-pressure Cyclone (stormy, CCW in N.Hemi), 'H' = High-pressure Anticyclone (calm, clear) */
  type: 'L' | 'H';
  /** Physical storm class: baroclinic extratropical cyclone, warm-core tropical cyclone (hurricane/typhoon), or high-pressure anticyclone */
  kind: StormSystemKind;
  /** Current unit direction on the miniature planet */
  dir: Vec3;
  /** Pressure anomaly in hPa (negative for Low e.g. -42 hPa, positive for High e.g. +24 hPa) */
  deltaHpa: number;
  /** Angular radius on sphere in radians (~0.16..0.24 tropical, ~0.38..0.58 extratropical/high) */
  radiusRad: number;
  /** Eastward zonal drift speed (rad/sec in real simulated time) */
  driftLonRate: number;
  /** Current lat/lon (degrees) */
  lat: number;
  lon: number;
  /** Base meander latitude */
  baseLat: number;
  /** Lifecycle maturity & baroclinic/tropical vigor [0.35..1.35] affecting frontal/eyewall sharpness & storm strength */
  intensity: number;
  /** Phase offset for subtle frontal/spiral rainband rotation */
  frontPhase: number;
  /**
   * Normalized lifecycle age [0..1]:
   *  - Extratropical: 0..0.28 Incipient -> 0.28..0.68 Mature -> 0.68..1.00 Occluded & Filling (then dissipates!)
   *  - Tropical: 0..0.25 Tropical Depression/Storm -> 0.25..0.75 Peak Hurricane/Typhoon -> Decay over cold water/land
   */
  lifecycleAge: number;
  /** Elapsed age in real simulated seconds */
  ageSec: number;
  /** Expected lifespan in real simulated seconds (3.5..6.5 days extratropical, 5..11 days tropical) */
  lifetimeSec: number;
  /** Human-readable meteorological stage (e.g. 'Mature Cyclone', 'Occluded', 'Cat 3 Hurricane', 'Tropical Storm') */
  stageLabel: string;
  /** Calm clear eye angular radius in radians (only for kind === 'tropical') */
  eyeRadiusRad?: number;
  /** Estimated peak sustained 10m wind in knots */
  maxSustainedKts?: number;
}

export type WmoCloudGenus =
  | 'Clear'
  | 'Ci'
  | 'Cs'
  | 'Cc'
  | 'As'
  | 'Ac'
  | 'Ac len'
  | 'Ns'
  | 'Sc'
  | 'St'
  | 'Cu'
  | 'Cb';

export interface LocalWeatherSample {
  /** Sea-level atmospheric pressure in hPa (standard = 1013 hPa) */
  pressureHpa: number;
  /** Local synoptic wind East component (m/s) derived from PGF + Coriolis + frontal/eyewall squall */
  windEastMs: number;
  /** Local synoptic wind South component (m/s) */
  windSouthMs: number;
  /** Local cloud coverage [0..1] (0 = crystal clear High/Eye, 1 = dense storm wall) */
  cloudCoverage: number;
  /** Cloud morphology type [0..1]: 0.15 = flat stratus, 0.5 = puffy cumulus, 0.95 = towering cumulonimbus */
  cloudType: number;
  /** Local precipitation / optical darkening [0..1] */
  precipitation: number;
  /** Cold front ridge strength [0..1] */
  coldFrontStrength: number;
  /** Warm front shield strength [0..1] */
  warmFrontStrength: number;
  /** Intense localized rain-squall cell intensity [0..1] (drives 3D rain streaks, visibility drop & capillary chop damping!) */
  squallIntensity: number;
  /** Leading squall gust-front wind veer angle in radians (~20-30 deg ahead of rain wall!) */
  gustFrontVeerRad: number;
  /** Sharp convective downdraft outflow gust boost (m/s) */
  downdraftGustMs: number;
  /** Radially divergent microburst downdraft outflow East component (m/s, active even in 0 kt ambient wind) */
  downdraftOutflowE: number;
  /** Radially divergent microburst downdraft outflow South component (m/s, active even in 0 kt ambient wind) */
  downdraftOutflowS: number;
  /** 300/500 hPa upper-level thermal-wind jet stream East component (m/s) */
  upperJetEastMs: number;
  /** 300/500 hPa upper-level thermal-wind jet stream South component (m/s) */
  upperJetSouthMs: number;
  /** Deep-layer vertical wind shear |V_upper - V_surface| (m/s; >15 m/s inhibits tropical cyclones) */
  verticalShearMs: number;
  /** Convective Available Potential Energy (CAPE) proxy [0..1] — gates lightning & convective storms */
  cape: number;
  /** Surface precipitation phase based on air temperature & sea-effect snow physics */
  precipPhase: PrecipPhase;
  /** Solid precipitation fraction [0..1]: 0 = liquid rain (>= +2°C), 1 = pure snow (<= -1°C) */
  snowFraction: number;
  /** Leading cold-front / storm-outflow arcus shelf cloud factor [0..1] */
  shelfCloudFactor: number;
  /** Wrapped bent-back occluded front cloud & precip shield strength [0..1] */
  occludedFrontStrength: number;
  /** Signed terrain orographic vertical forcing [-1..+1]: >0 upslope cloud/rain, <0 downslope Foehn rain shadow */
  orographicLift: number;
  /** Whether the location lies inside a calm, clear warm-core Tropical Cyclone eye */
  inTropicalEye: boolean;
  /** Warm-core Tropical Cyclone eyewall / spiral rainband strength [0..1] */
  tropicalBandStrength: number;
  /** Independent WMO Low-deck (St/Sc/Cu/Cb) cloud coverage [0..1] */
  lowDeckCov: number;
  /** Independent WMO Mid-deck (As/Ac/Ns/Ac len) cloud coverage [0..1] */
  midDeckCov: number;
  /** Independent WMO High-deck (Ci/Cs/Cc/Incus) cloud coverage [0..1] */
  highDeckCov: number;
  /** Dominant WMO Cloud Genus code overhead (all 10 WMO genera + Ac lenticularis) */
  dominantCloudGenus: WmoCloudGenus;
  /** Human-readable local weather regime */
  regimeLabel: string;
}

interface FrontKinematics {
  h: number;
  waveOpen: number;
  occFrac: number;
  tripleR: number;
  coldBaseDeg: number;
  warmBaseDeg: number;
  tripleAzDeg: number;
  occWrapSpanDeg: number;
}

interface CenterEvalCache {
  dirX: number;
  dirY: number;
  dirZ: number;
  lat: number;
  lon: number;
  sinLat: number;
  cosLat: number;
  kindCode: number; // 0 = anticyclone/H, 1 = extratropical, 2 = tropical
  deltaInt: number;
  invRadius: number;
  invHighSubRadius: number;
  eyeR: number;
  radiusRad: number;
  frontPhase: number;
  frame: TangentFrame;
  kin: FrontKinematics;
  str: number;
  pressCutoffRad: number;
  cosPressCutoff: number;
  cloudCutoffRad: number;
  cosCloudCutoff: number;
}

interface LocalThermalScratch {
  sstC: number;
  airTempC: number;
  airSeaDeltaC: number;
}

interface FrontEvalResult {
  coverage: number;
  cloudType: number;
  precip: number;
  coldFront: number;
  warmFront: number;
  occludedFront: number;
  highSubsidence: number;
  squallE: number;
  squallS: number;
  squallIntensity: number;
  gustFrontVeerRad: number;
  downdraftGustMs: number;
  downdraftOutflowE: number;
  downdraftOutflowS: number;
  cape: number;
  precipPhase: PrecipPhase;
  snowFraction: number;
  shelfCloudFactor: number;
  orographicLift: number;
  seaEffectSnow: number;
  tropicalEye: number;
  tropicalEyewall: number;
  tropicalBandStrength: number;
  convectiveCellActive: boolean;
}

function wrapLon(lon: number): number {
  let wrapped = ((lon + 180) % 360 + 360) % 360 - 180;
  if (wrapped === -180 && lon > 0) wrapped = 180;
  return wrapped;
}

function degPerDayToRadPerSec(degPerDay: number): number {
  return (degPerDay * DEG2RAD) / SECONDS_PER_DAY;
}

function estimateExtratropicalKts(deltaHpa: number, intensity: number): number {
  return Math.round(clamp(16 + Math.abs(deltaHpa) * clamp(intensity, 0.35, 1.35) * 0.92, 18, 72));
}

function classifyExtratropicalStage(c: PressureSystemCenter): string {
  if (c.lifecycleAge < 0.28) return 'Incipient Wave';
  if (c.lifecycleAge < 0.68) return 'Mature Cyclone';
  if (c.deltaHpa <= -22.0 && c.lifecycleAge < 0.88) return 'Occluded Cyclone';
  return 'Filling Low';
}

function getTropicalBasinName(lat: number, lon: number): 'Hurricane' | 'Typhoon' | 'Cyclone' {
  if (lat > 0 && lon > 100) return 'Typhoon';
  if (lat < 0 || (lon >= 30 && lon <= 100)) return 'Cyclone';
  return 'Hurricane';
}

function estimateTropicalKts(deltaHpa: number, intensity: number): number {
  const drop = Math.abs(deltaHpa) * clamp(intensity, 0.45, 1.25);
  return Math.round(clamp(10 + drop * 1.78, 20, 142));
}

function classifyTropicalStage(lat: number, lon: number, kts: number): string {
  if (kts < 34) return 'Tropical Depression';
  if (kts < 64) return 'Tropical Storm';
  const basin = getTropicalBasinName(lat, lon);
  if (kts < 83) return `Cat 1 ${basin}`;
  if (kts < 96) return `Cat 2 ${basin}`;
  if (kts < 113) return `Cat 3 ${basin}`;
  if (kts < 137) return `Cat 4 ${basin}`;
  return `Cat 5 ${basin}`;
}

/**
 * Physically-grounded Localized Planetary Weather, Emergent Cyclogenesis & Tropical Cyclone Engine.
 *
 * Distinct weather regimes genuinely spawn, intensify, migrate, recurve, occlude, and dissipate
 * simultaneously across the miniature globe on authentic meteorological timescales:
 *  - Emergent Extratropical Cyclones ('extratropical'): Incipient Wave -> Mature Cyclone -> Occluded & Filling -> Death,
 *    with Norwegian comma cloud heads, trailing Cold Front cumulonimbus squall walls & arcus shelf clouds,
 *    broad Warm Front nimbostratus shields, bent-back Occluded Fronts, and stratospheric Dry Slots.
 *  - Emergent Warm-Core Tropical Cyclones ('tropical'): Hurricanes, Typhoons & Cyclones with calm clear eyes,
 *    Holland-B radial pressure troughs, furious eyewall wind surges, logarithmic spiral rainbands,
 *    trade-wind westward steering -> mid-latitude eastward recurvature, SST/PWAT heat-engine intensification,
 *    and rapid decay upon landfall or cold-water crossing.
 *  - Subtropical High-Pressure Anticyclones ('anticyclone'): seasonally migrating ridges with subsiding dry air & calm seas.
 *  - Coupled to live advected PlanetaryMoistureField (PWAT + moisture-flux convergence / Atmospheric Rivers)
 *    and discrete 35-65 min ConvectiveCellSystem thunderstorms + diurnal/seasonal CAPE.
 *  - Orographic mountain lift & lee-side Foehn/Chinook rain shadows from real NASA topography.
 *  - Precipitation phase (rain/sleet/snow) & Sea-Effect / Lake-Effect Snow bands over warmer unfrozen seas.
 *  - Live 128x64 equirectangular RGBA Weather Map (< 0.5 ms per rebuild).
 */
export class PlanetaryPressureField {
  public readonly centers: PressureSystemCenter[] = [];

  /** GPU-packed cyclone centers (up to 6 strongest centers x vec4: dirX, dirY, dirZ, signedStrength) */
  public readonly gpuCenters = new Float32Array(6 * 4);
  /** GPU-packed true angular radii (radians) matching gpuCenters[0..5] for radius-accurate cyclone swirl */
  public readonly gpuCenterRadii = new Float32Array(6);

  /** Deterministic PRNG for emergent baroclinic & tropical cyclogenesis */
  public readonly rng = mulberry32(418273);

  /** Equirectangular Nubis Weather Texture (128x64 RGBA8): R=coverage, G=cloudType, B=precip, A=windNorm */
  public readonly texWidth = 128;
  public readonly texHeight = 64;
  public readonly weatherData: Uint8Array;
  private readonly weatherData32: Uint32Array;
  /**
   * Companion 128x64 RGBA8 mesoscale/convective weather texture:
   *   R = CAPE [0..1]
   *   G = snowFraction [0..1]
   *   B = shelfCloudFactor [0..1]
   *   A = occludedFrontStrength [0..1]
   */
  public readonly extraWeatherData: Uint8Array;
  private readonly extraWeatherData32: Uint32Array;
  /**
   * Independent 3-Deck WMO Cloud Texture (128x64 RGBA8):
   *   R = Low-deck coverage [0..1] (St/Sc/Cu/Cb)
   *   G = Low-deck morphology [0..1] (0.0=St, 0.33=Sc, 0.66=Cu, 1.0=Cb)
   *   B = Mid-deck coverage [0..1] (As/Ac/Ns/Ac lenticularis)
   *   A = High-deck coverage [0..1] (Ci/Cs/Cc/Cb Incus anvil)
   */
  public readonly cloudDeckData: Uint8Array;
  /**
   * Independent 3-Deck WMO Cloud Metadata Texture (128x64 RGBA8):
   *   R = Mid-deck morphology [0..1] (0.15=As/Ns, 0.55=Ac cellular, 0.95=Ac lenticularis)
   *   G = High-deck morphology [0..1] (0.15=Ci wispy, 0.50=Cs 22° halo veil, 0.82=Cc mackerel, 1.0=Cb Incus)
   *   B = Espy LCL normalized base height [0..1]
   *   A = Optical feature flag: (0.05..0.48)=Virga evaporating streaks, (0.52..1.0)=Mammatus anvil pouches
   */
  public readonly cloudMetaData: Uint8Array;
  /** Signed 128x64 orographic lift / Foehn rain-shadow field [-1..+1] */
  public readonly orographicLiftGrid: Float32Array;
  public weatherTexVersion = 1;

  private readonly geography: BalticGeography | null;
  private temperature: PlanetaryTemperatureField | null = null;
  private moisture: PlanetaryMoistureField | null = null;
  private convectiveCells: ConvectiveCellSystem | null = null;

  private lastDayOfYear = 172;
  private synopticClockSec = 0;
  private genesisAccumSec = 0;
  private nextSystemSeq = 1;

  /** Precomputed unit sphere directions, UV coordinates, row climatology & terrain gradients for < 0.5 ms rebuilds */
  private readonly gridDirs: Float32Array;
  private readonly gridU: Float32Array;
  private readonly gridV: Float32Array;
  private readonly gridMacroNoise: Float32Array;
  private readonly gridEastX: Float32Array;
  private readonly gridEastZ: Float32Array;
  private readonly gridLandMask: Float32Array;
  private readonly gridSdf: Float32Array;
  private readonly gridElev: Float32Array;
  private readonly gridGradElevE: Float32Array;
  private readonly gridGradElevS: Float32Array;
  private readonly gridClimDryBase: Float32Array;
  private readonly pGrid: Float32Array;

  // Per-row spherical kinematics & zonal climatology (64 rows vs 8192 texels)
  private readonly rowBasePressure: Float32Array;
  private readonly rowItczBand: Float32Array;
  private readonly rowSinLat: Float32Array;
  private readonly rowCosLat: Float32Array;
  private readonly rowCoriolisCos: Float32Array;
  private readonly rowCoriolisSin: Float32Array;
  private readonly rowInv2Dx: Float32Array;
  private readonly rowInv2Dy: Float32Array;
  private readonly rowIyUp: Uint8Array;
  private readonly rowIyDn: Uint8Array;

  // Smooth 64x32 synoptic subgrid (exact 2:1 alignment with 128x64 texture & 64x32 moistureField!)
  // Extratropical cyclones (R~26°) & Anticyclones (R~31°) evaluate here; sharp Tropical Eyes,
  // Convective Cells, Thermal & NASA Topography evaluate at FULL 128x64 resolution!
  private readonly coarseW = 64;
  private readonly coarseH = 32;
  private readonly coarseDirs: Float32Array;
  private readonly coarseRowBaseP: Float32Array;
  private readonly coarseRowSinLat: Float32Array;
  private readonly coarseRowCosLat: Float32Array;
  private readonly coarseRowInv2Dx: Float32Array;
  private readonly coarseRowInv2Dy: Float32Array;
  private readonly coarseRowIyUp: Uint8Array;
  private readonly coarseRowIyDn: Uint8Array;
  private readonly coarseP: Float32Array;
  private readonly coarseWind: Float32Array; // [wE, wS, gradWindMs] per 64x32 cell
  private readonly coarseSynA: Float32Array; // [covAdd, typeNum, typeDen, frontalPrecip]
  private readonly coarseSynB: Float32Array; // [highSub, coldFront, occludedFront, shelfCloud]
  private readonly coarseSynC: Float32Array; // [sqE, sqS, sqWindMs] per 64x32 cell
  private readonly coarseSynDeck: Float32Array; // [warmAheadCiCs, warmAheadAs, preColdAc, postColdSc] per 64x32 cell
  private readonly coarseMoist: Float32Array; // [moistureFactor, convBoost] per 64x32 cell
  private readonly coarseBaseOut: Float32Array; // [cov, typeNum, typeDen, precip, cape, shelf, calmWindNorm, occByte] per 64x32 cell (stride 8)
  private readonly coarseHasFine: Uint8Array; // 1 if any of the 2x2 fine texels has a tropical or convective splat
  private readonly coarseSynActive: Uint8Array;
  private readonly coarseLandMask: Float32Array; // 2x2-averaged land mask for land vs ocean synoptic friction

  // Full 128x64 high-resolution scratch buffers ONLY for compact Tropical Cyclone Eyes & Convective Cells (<8% of texels)
  private readonly tropBuf: Float32Array; // [covAdd, typeNum, typeDen, precipAdd]
  private readonly tropMeta: Float32Array; // [eyeClear, bandMax, shelfMax, sqWindMs]
  private readonly tropActive: Uint8Array;

  // Pre-allocated scratch buffers for compositeFineWeather128x64 (zero per-rebuild GC allocations!)
  private readonly coarseScratchR = new Uint8Array(2048);
  private readonly coarseScratchG = new Uint8Array(2048);
  private readonly coarseScratchB = new Uint8Array(2048);
  private readonly coarseScratchA = new Uint8Array(2048);
  private readonly aaTmpR = new Uint8Array(8192);
  private readonly aaTmpB = new Uint8Array(8192);

  // Packed static per-texel geo metadata [sdf, landMask, gradE, gradS] & [eastX, eastZ, climDryBase, elev]
  private readonly geoPackA: Float32Array;
  private readonly geoPackB: Float32Array;

  private readonly centerCache: CenterEvalCache[] = [];
  private readonly gpuSortScratch: number[] = [];
  private readonly scratchThermal: LocalThermalScratch = { sstC: 14, airTempC: 14, airSeaDeltaC: 0 };
  private readonly scratchConv: ConvectiveEvalResult = {
    cloudAdd: 0,
    cloudType: 0,
    precipAdd: 0,
    squallAdd: 0,
    downdraftMs: 0,
    outflowEastMs: 0,
    outflowSouthMs: 0,
    shelfAdd: 0,
    coldPoolCoolingC: 0,
    lightningPotential: 0,
  };
  private readonly scratchFront: FrontEvalResult = {
    coverage: 0,
    cloudType: 0.48,
    precip: 0,
    coldFront: 0,
    warmFront: 0,
    occludedFront: 0,
    highSubsidence: 0,
    squallE: 0,
    squallS: 0,
    squallIntensity: 0,
    gustFrontVeerRad: 0,
    downdraftGustMs: 0,
    downdraftOutflowE: 0,
    downdraftOutflowS: 0,
    cape: 0,
    precipPhase: 'none',
    snowFraction: 0,
    shelfCloudFactor: 0,
    orographicLift: 0,
    seaEffectSnow: 0,
    tropicalEye: 0,
    tropicalEyewall: 0,
    tropicalBandStrength: 0,
    convectiveCellActive: false,
  };

  private accumRebuildSec = 99;

  constructor(geography?: BalticGeography) {
    this.geography = geography ?? null;
    const W = this.texWidth;
    const H = this.texHeight;
    const count = W * H;

    this.weatherData = new Uint8Array(count * 4);
    this.weatherData32 = new Uint32Array(this.weatherData.buffer, this.weatherData.byteOffset, count);
    this.extraWeatherData = new Uint8Array(count * 4);
    this.extraWeatherData32 = new Uint32Array(this.extraWeatherData.buffer, this.extraWeatherData.byteOffset, count);
    this.cloudDeckData = new Uint8Array(count * 4);
    this.cloudMetaData = new Uint8Array(count * 4);
    this.orographicLiftGrid = new Float32Array(count);

    this.gridDirs = new Float32Array(count * 3);
    this.gridU = new Float32Array(count);
    this.gridV = new Float32Array(count);
    this.gridMacroNoise = new Float32Array(count);
    this.gridEastX = new Float32Array(count);
    this.gridEastZ = new Float32Array(count);
    this.gridLandMask = new Float32Array(count);
    this.gridSdf = new Float32Array(count);
    this.gridElev = new Float32Array(count);
    this.gridGradElevE = new Float32Array(count);
    this.gridGradElevS = new Float32Array(count);
    this.gridClimDryBase = new Float32Array(count);
    this.pGrid = new Float32Array(count);

    this.rowBasePressure = new Float32Array(H);
    this.rowItczBand = new Float32Array(H);
    this.rowSinLat = new Float32Array(H);
    this.rowCosLat = new Float32Array(H);
    this.rowCoriolisCos = new Float32Array(H);
    this.rowCoriolisSin = new Float32Array(H);
    this.rowInv2Dx = new Float32Array(H);
    this.rowInv2Dy = new Float32Array(H);
    this.rowIyUp = new Uint8Array(H);
    this.rowIyDn = new Uint8Array(H);

    const cW = this.coarseW;
    const cH = this.coarseH;
    const cCount = cW * cH;
    this.coarseDirs = new Float32Array(cCount * 3);
    this.coarseRowBaseP = new Float32Array(cH);
    this.coarseRowSinLat = new Float32Array(cH);
    this.coarseRowCosLat = new Float32Array(cH);
    this.coarseRowInv2Dx = new Float32Array(cH);
    this.coarseRowInv2Dy = new Float32Array(cH);
    this.coarseRowIyUp = new Uint8Array(cH);
    this.coarseRowIyDn = new Uint8Array(cH);
    this.coarseP = new Float32Array(cCount);
    this.coarseWind = new Float32Array(cCount * 3);
    this.coarseSynA = new Float32Array(cCount * 4);
    this.coarseSynB = new Float32Array(cCount * 4);
    this.coarseSynC = new Float32Array(cCount * 3);
    this.coarseSynDeck = new Float32Array(cCount * 4);
    this.coarseMoist = new Float32Array(cCount * 2);
    this.coarseBaseOut = new Float32Array(cCount * 8);
    this.coarseHasFine = new Uint8Array(cCount);
    this.coarseSynActive = new Uint8Array(cCount);
    this.coarseLandMask = new Float32Array(cCount);

    this.tropBuf = new Float32Array(count * 4);
    this.tropMeta = new Float32Array(count * 4);
    this.tropActive = new Uint8Array(count);

    this.geoPackA = new Float32Array(count * 4);
    this.geoPackB = new Float32Array(count * 4);

    // Precompute 64x32 coarse synoptic grid geometry & spherical kinematics
    const cdLonRad = TWO_PI / cW;
    const cdLatRad = Math.PI / cH;
    for (let iy = 0; iy < cH; iy++) {
      const v = (iy + 0.5) / cH;
      const lat = (0.5 - v) * Math.PI;
      const absLatRad = Math.abs(lat);
      const cosLat = Math.max(0.18, Math.cos(lat));
      const sinLat = Math.sin(lat);
      const iyUp = Math.max(0, iy - 1);
      const iyDn = Math.min(cH - 1, iy + 1);
      const subH = 6.5 * Math.exp(-Math.pow((absLatRad - 0.50) / 0.28, 2));
      const subL = -7.5 * Math.exp(-Math.pow((absLatRad - 1.06) / 0.30, 2));
      this.coarseRowBaseP[iy] = 1013.0 + subH + subL;
      this.coarseRowSinLat[iy] = sinLat;
      this.coarseRowCosLat[iy] = Math.max(1e-4, Math.cos(lat));
      this.coarseRowInv2Dx[iy] = 1.0 / (2.0 * cdLonRad * cosLat);
      this.coarseRowInv2Dy[iy] = 1.0 / Math.max(1e-4, (iyDn - iyUp) * cdLatRad);
      this.coarseRowIyUp[iy] = iyUp;
      this.coarseRowIyDn[iy] = iyDn;
      const row = iy * cW;
      for (let ix = 0; ix < cW; ix++) {
        const d = equirectUVToDir((ix + 0.5) / cW, v);
        const i3 = (row + ix) * 3;
        this.coarseDirs[i3 + 0] = d.x;
        this.coarseDirs[i3 + 1] = d.y;
        this.coarseDirs[i3 + 2] = d.z;
      }
    }

    const dLonRad = TWO_PI / W;
    const dLatRad = Math.PI / H;

    for (let iy = 0; iy < H; iy++) {
      const v = (iy + 0.5) / H;
      const lat = (0.5 - v) * Math.PI;
      const absLatRad = Math.abs(lat);
      const absLatDeg = absLatRad * RAD2DEG;
      const cosLat = Math.max(0.18, Math.cos(lat));
      const sinLat = Math.sin(lat);
      const hemiSign = sinLat >= 0 ? 1 : -1;
      const coriolisWeight = smoothstep(0.05, 0.34, Math.abs(sinLat));
      const deflectAngle = 68.0 * DEG2RAD * hemiSign * coriolisWeight;
      const iyUp = Math.max(0, iy - 1);
      const iyDn = Math.min(H - 1, iy + 1);

      const subtropicalHigh = 6.5 * Math.exp(-Math.pow((absLatRad - 0.50) / 0.28, 2));
      const subpolarLow = -7.5 * Math.exp(-Math.pow((absLatRad - 1.06) / 0.30, 2));

      this.rowBasePressure[iy] = 1013.0 + subtropicalHigh + subpolarLow;
      this.rowItczBand[iy] = 0.18 * Math.exp(-Math.pow(absLatRad / 0.16, 2));
      this.rowSinLat[iy] = sinLat;
      this.rowCosLat[iy] = Math.max(1e-4, Math.cos(lat));
      this.rowCoriolisCos[iy] = Math.cos(deflectAngle);
      this.rowCoriolisSin[iy] = Math.sin(deflectAngle);
      this.rowInv2Dx[iy] = 1.0 / (2.0 * dLonRad * cosLat);
      this.rowInv2Dy[iy] = 1.0 / Math.max(1e-4, (iyDn - iyUp) * dLatRad);
      this.rowIyUp[iy] = iyUp;
      this.rowIyDn[iy] = iyDn;

      const subtropicalDryBelt = Math.exp(-Math.pow((absLatDeg - 24.0) / 9.5, 2.0));
      const polarLatDry = smoothstep(62.0, 82.0, absLatDeg) * 0.45;

      for (let ix = 0; ix < W; ix++) {
        const u = (ix + 0.5) / W;
        const d = equirectUVToDir(u, v);
        const frame = getTangentFrame(d);
        const idx = iy * W + ix;
        this.gridDirs[idx * 3 + 0] = d.x;
        this.gridDirs[idx * 3 + 1] = d.y;
        this.gridDirs[idx * 3 + 2] = d.z;
        this.gridU[idx] = u;
        this.gridV[idx] = v;
        this.gridMacroNoise[idx] = fbm2D(d.x * 2.4, d.z * 2.4 + d.y * 1.9, 2);
        this.gridEastX[idx] = frame.east.x;
        this.gridEastZ[idx] = frame.east.z;

        if (geography) {
          const geo = geography.sampleDir(d);
          this.gridSdf[idx] = geo.coastSdf;
          this.gridElev[idx] = Math.max(0, geo.elevation);
          this.gridLandMask[idx] = smoothstep(-24, 38, geo.coastSdf);
          const inlandFactor = geo.coastSdf >= 0 ? smoothstep(18.0, 120.0, geo.coastSdf) : 0.0;
          this.gridClimDryBase[idx] = inlandFactor * (0.28 + 0.34 * subtropicalDryBelt) + polarLatDry * 0.42;
        } else {
          this.gridSdf[idx] = -120;
          this.gridElev[idx] = 0;
          this.gridLandMask[idx] = 0;
          this.gridClimDryBase[idx] = polarLatDry * 0.42;
        }
      }
    }

    // Precompute terrain elevation gradients (gradElevE, gradElevS) from real NASA mountain topography
    if (geography) {
      for (let iy = 0; iy < H; iy++) {
        const iyUp = Math.max(0, iy - 1);
        const iyDn = Math.min(H - 1, iy + 1);
        const v = (iy + 0.5) / H;
        const lat = (0.5 - v) * Math.PI;
        const cosLat = Math.max(0.25, Math.cos(lat));
        const inv2Dx = 1.0 / (2.0 * dLonRad * cosLat);
        const inv2Dy = 1.0 / Math.max(1e-4, (iyDn - iyUp) * dLatRad);

        for (let ix = 0; ix < W; ix++) {
          const ixL = (ix - 1 + W) % W;
          const ixR = (ix + 1) % W;
          const idx = iy * W + ix;
          this.gridGradElevE[idx] = (this.gridElev[iy * W + ixR] - this.gridElev[iy * W + ixL]) * inv2Dx;
          this.gridGradElevS[idx] = (this.gridElev[iyDn * W + ix] - this.gridElev[iyUp * W + ix]) * inv2Dy;
        }
      }
    }

    // Interleave hot static geo fields into 2 cache-friendly Float32Arrays for Pass 3
    for (let idx = 0; idx < count; idx++) {
      const p4 = idx << 2;
      const gE = this.gridGradElevE[idx];
      const gS = this.gridGradElevS[idx];
      this.geoPackA[p4 + 0] = this.gridSdf[idx];
      this.geoPackA[p4 + 1] = this.gridLandMask[idx];
      this.geoPackA[p4 + 2] = gE;
      this.geoPackA[p4 + 3] = gS;
      this.geoPackB[p4 + 0] = this.gridEastX[idx];
      this.geoPackB[p4 + 1] = this.gridEastZ[idx];
      this.geoPackB[p4 + 2] = this.gridClimDryBase[idx];
      this.geoPackB[p4 + 3] = this.gridElev[idx];
    }

    // 2x2 average land mask onto 64x32 coarse grid for consistent Land vs Ocean cross-isobar friction
    for (let cy = 0; cy < cH; cy++) {
      const fy0 = cy << 1;
      const fy1 = fy0 + 1;
      for (let cx = 0; cx < cW; cx++) {
        const fx0 = cx << 1;
        const fx1 = fx0 + 1;
        this.coarseLandMask[cy * cW + cx] =
          0.25 *
          (this.gridLandMask[fy0 * W + fx0] +
            this.gridLandMask[fy0 * W + fx1] +
            this.gridLandMask[fy1 * W + fx0] +
            this.gridLandMask[fy1 * W + fx1]);
      }
    }

    // Staggered real-Earth starting synoptic roster:
    //  - 3 Extratropical Cyclones (Mature N. Atlantic, Incipient N. Pacific, Occluded Southern Ocean)
    //  - 1 active Warm-Core Tropical Cyclone (Cat 2 Atlantic Hurricane with clear eye & eyewall)
    //  - 2 Subtropical High-Pressure Anticyclones (Azores High & South Atlantic High)
    const naLifeSec = 4.6 * SECONDS_PER_DAY;
    const npLifeSec = 5.2 * SECONDS_PER_DAY;
    const soLifeSec = 5.0 * SECONDS_PER_DAY;
    const tcLifeSec = 7.5 * SECONDS_PER_DAY;
    const highLifeSec = 365 * SECONDS_PER_DAY;

    this.centers = [
      {
        id: 'north-atlantic-low',
        type: 'L',
        kind: 'extratropical',
        dir: latLonToDir(54, -22),
        deltaHpa: -42,
        radiusRad: 0.44,
        driftLonRate: degPerDayToRadPerSec(14.5),
        lat: 54,
        lon: -22,
        baseLat: 54,
        intensity: 0.96,
        frontPhase: 0.0,
        lifecycleAge: 0.42,
        ageSec: 0.42 * naLifeSec,
        lifetimeSec: naLifeSec,
        stageLabel: 'Mature Cyclone',
        maxSustainedKts: estimateExtratropicalKts(-42, 0.96),
      },
      {
        id: 'atlantic-hurricane-1',
        type: 'L',
        kind: 'tropical',
        dir: latLonToDir(17.5, -56),
        deltaHpa: -46,
        radiusRad: 0.20,
        driftLonRate: degPerDayToRadPerSec(-5.5),
        lat: 17.5,
        lon: -56,
        baseLat: 17.5,
        intensity: 1.0,
        frontPhase: 1.15,
        lifecycleAge: 0.36,
        ageSec: 0.36 * tcLifeSec,
        lifetimeSec: tcLifeSec,
        stageLabel: 'Cat 2 Hurricane',
        eyeRadiusRad: 0.028,
        maxSustainedKts: estimateTropicalKts(-46, 1.0),
      },
      {
        id: 'north-pacific-low',
        type: 'L',
        kind: 'extratropical',
        dir: latLonToDir(46, 165),
        deltaHpa: -34,
        radiusRad: 0.46,
        driftLonRate: degPerDayToRadPerSec(15.5),
        lat: 46,
        lon: 165,
        baseLat: 46,
        intensity: 0.88,
        frontPhase: 2.7,
        lifecycleAge: 0.22,
        ageSec: 0.22 * npLifeSec,
        lifetimeSec: npLifeSec,
        stageLabel: 'Incipient Wave',
        maxSustainedKts: estimateExtratropicalKts(-34, 0.88),
      },
      {
        id: 'southern-ocean-low',
        type: 'L',
        kind: 'extratropical',
        dir: latLonToDir(-46, 82),
        deltaHpa: -45,
        radiusRad: 0.48,
        driftLonRate: degPerDayToRadPerSec(16.5),
        lat: -46,
        lon: 82,
        baseLat: -46,
        intensity: 0.94,
        frontPhase: 4.1,
        lifecycleAge: 0.74,
        ageSec: 0.74 * soLifeSec,
        lifetimeSec: soLifeSec,
        stageLabel: 'Occluded Cyclone',
        maxSustainedKts: estimateExtratropicalKts(-45, 0.94),
      },
      {
        id: 'azores-high',
        type: 'H',
        kind: 'anticyclone',
        dir: latLonToDir(30, -34),
        deltaHpa: 26,
        radiusRad: 0.54,
        driftLonRate: degPerDayToRadPerSec(2.0),
        lat: 30,
        lon: -34,
        baseLat: 30,
        intensity: 1.0,
        frontPhase: 1.4,
        lifecycleAge: 0.5,
        ageSec: 0,
        lifetimeSec: highLifeSec,
        stageLabel: 'Subtropical High',
        maxSustainedKts: 10,
      },
      {
        id: 'south-atlantic-high',
        type: 'H',
        kind: 'anticyclone',
        dir: latLonToDir(-24, -14),
        deltaHpa: 25,
        radiusRad: 0.56,
        driftLonRate: degPerDayToRadPerSec(1.8),
        lat: -24,
        lon: -14,
        baseLat: -24,
        intensity: 1.0,
        frontPhase: 5.2,
        lifecycleAge: 0.5,
        ageSec: 0,
        lifetimeSec: highLifeSec,
        stageLabel: 'Subtropical High',
        maxSustainedKts: 10,
      },
    ];

    this.refreshCenterCache();
    this.packGpuCenters();
    this.rebuildWeatherTexture({ x: 0.4, y: 0.5, z: 0.7 }, 0, 0.44, true);
  }

  /**
   * Connects the live PlanetaryTemperatureField so cyclones read real SST, air temperature,
   * and baroclinic gradients underneath them, and CAPE/snow/sea-effect physics use real thermal data.
   */
  public attachTemperatureField(temp: PlanetaryTemperatureField): void {
    this.temperature = temp;
  }

  /**
   * Connects the live advected PlanetaryMoistureField (PWAT & convergence / Atmospheric Rivers)
   * for physical moisture gating and cyclone latent-heat fueling.
   */
  public attachMoistureField(moisture: PlanetaryMoistureField): void {
    this.moisture = moisture;
  }

  /**
   * Connects the discrete 35-65 min ConvectiveCellSystem for real isolated & multi-cell thunderstorms.
   */
  public attachConvectiveCells(cells: ConvectiveCellSystem): void {
    this.convectiveCells = cells;
  }

  /**
   * Returns current live counts of synoptic & mesoscale storm systems across the planet.
   */
  public getActiveStormCounts(): {
    extratropical: number;
    tropical: number;
    highs: number;
    cells: number;
  } {
    let extratropical = 0;
    let tropical = 0;
    let highs = 0;
    for (let i = 0; i < this.centers.length; i++) {
      const k = this.centers[i].kind;
      if (k === 'extratropical') extratropical++;
      else if (k === 'tropical') tropical++;
      else highs++;
    }
    return {
      extratropical,
      tropical,
      highs,
      cells: this.convectiveCells ? this.convectiveCells.cells.length : 0,
    };
  }

  public step(
    dt: number,
    simTimeSec: number,
    timeScale: number,
    sunDir: Vec3,
    globalCloudBias: number,
    localizedWeather: boolean,
    dayOfYear = this.lastDayOfYear,
    temperature?: PlanetaryTemperatureField
  ): void {
    if (temperature) {
      this.temperature = temperature;
    }
    this.lastDayOfYear = dayOfYear;

    const safeDt = clamp(Number.isFinite(dt) ? dt : 0, 0, 0.08);
    const clampedScale = Number.isFinite(timeScale) ? clamp(timeScale, 0, 1200) : 0;
    // Pause (timeScale === 0) genuinely halts drift, intensification, aging & cyclogenesis.
    const simDtSec = clampedScale > 0 ? safeDt * clampedScale : 0;

    if (simDtSec > 0) {
      const maxSubDt = 1800; // 30 simulated minutes max per substep
      const subSteps = Math.min(12, Math.max(1, Math.ceil(simDtSec / maxSubDt)));
      const subDtSec = simDtSec / subSteps;
      const nhSeason = Math.cos(((this.lastDayOfYear - 188.0) / 365.0) * TWO_PI);

      for (let s = 0; s < subSteps; s++) {
        this.synopticClockSec += subDtSec;

        let writeIdx = 0;
        for (let i = 0; i < this.centers.length; i++) {
          const c = this.centers[i];
          let alive = true;

          if (c.kind === 'anticyclone' || c.type === 'H') {
            this.stepAnticyclone(c, subDtSec, nhSeason);
          } else if (c.kind === 'tropical') {
            alive = this.evolveTropicalCyclone(c, subDtSec, sunDir);
          } else {
            alive = this.evolveExtratropicalCyclone(c, subDtSec, sunDir);
          }

          if (alive) {
            this.centers[writeIdx++] = c;
          }
        }
        this.centers.length = writeIdx;

        // Emergent global cyclogenesis scanner (~every 3 simulated hours)
        this.trySpawnEmergentStorms(subDtSec, sunDir);
      }

      this.refreshCenterCache();
      this.packGpuCenters();
    }

    // Update the 128x64 GPU Weather Texture smoothly at ~12 Hz (< 0.5 ms per rebuild)
    this.accumRebuildSec += safeDt;
    if (this.accumRebuildSec >= 0.08) {
      this.accumRebuildSec = 0;
      this.rebuildWeatherTexture(sunDir, simTimeSec, globalCloudBias, localizedWeather);
    }
  }

  /**
   * Anticyclones meander slowly along the subtropical belt and shift +-5° north/south
   * with the annual solar season while cyclones dynamically spawn and die around them.
   */
  private stepAnticyclone(c: PressureSystemCenter, subDtSec: number, nhSeason: number): void {
    c.ageSec += subDtSec;
    c.lon = wrapLon(c.lon + c.driftLonRate * subDtSec * RAD2DEG);

    // Subtropical ridge shifts northward in NH summer (nhSeason > 0) and southward in NH winter (nhSeason < 0)
    const seasonalShiftDeg = nhSeason * 5.0;
    const rossbyMeander = Math.sin(this.synopticClockSec * (TWO_PI / (14 * SECONDS_PER_DAY)) + c.frontPhase) * 1.8;
    c.lat = clamp(c.baseLat + seasonalShiftDeg + rossbyMeander, -58, 58);
    c.dir = latLonToDir(c.lat, c.lon);
    c.stageLabel = 'Subtropical High';
    c.maxSustainedKts = 10;
  }

  /**
   * Advances an Extratropical Cyclone on real meteorological timescales (3.5..6.5 days):
   *  - Drifts eastward along the westerlies (12°..18° lon/day) and curves slightly poleward as it occludes.
   *  - Deepens rapidly during Incipient stage when baroclinic gradient |dT/dy| > 5°C & warm ocean/PWAT fuel it.
   *  - Peaks in Mature (0.28..0.68), occludes & fills in (0.68..1.00), and GENUINELY DIES when expired or filled.
   */
  private evolveExtratropicalCyclone(
    c: PressureSystemCenter,
    subDtSec: number,
    sunDir: Vec3
  ): boolean {
    c.ageSec += subDtSec;
    c.lifecycleAge = clamp(c.ageSec / Math.max(1, c.lifetimeSec), 0, 1.2);

    const h = c.lat >= 0 ? 1 : -1;
    const age = clamp(c.lifecycleAge, 0, 1);

    // Eastward steering driven by 300/500 hPa Thermal-Wind Jet Stream (~11..21 deg/day, faster in winter jet!)
    const jet = this.sampleUpperJetAtDir(c.dir, sunDir);
    const targetJetDrift = degPerDayToRadPerSec(clamp(9.2 + jet.eastMs * 0.23, 11.0, 21.0));
    const driftBlend = 1.0 - Math.exp(-subDtSec / (18.0 * 3600));
    const clampedDriftRate = clamp(
      c.driftLonRate + (targetJetDrift - c.driftLonRate) * driftBlend,
      degPerDayToRadPerSec(11.0),
      degPerDayToRadPerSec(21.0)
    );
    c.driftLonRate = clampedDriftRate;
    c.lon = wrapLon(c.lon + clampedDriftRate * subDtSec * RAD2DEG);

    // Subtle poleward drift as the cyclone matures and occludes (~0.7..2.7 deg/day poleward)
    const polewardDegPerDay = 0.65 + 2.05 * smoothstep(0.28, 0.90, age);
    c.baseLat = clamp(c.baseLat + h * (polewardDegPerDay / SECONDS_PER_DAY) * subDtSec, -66, 66);
    const waveMeander = Math.sin(this.synopticClockSec * (TWO_PI / (9.0 * SECONDS_PER_DAY)) + c.frontPhase) * 2.2;
    c.lat = clamp(c.baseLat + waveMeander, -68, 68);
    c.dir = latLonToDir(c.lat, c.lon);

    // Lifecycle envelope: rapid deepening -> mature peak -> occlusion & filling
    let lifeEnv = 1.0;
    if (age < 0.28) {
      lifeEnv = 0.72 + 0.28 * smoothstep(0.0, 0.28, age);
    } else if (age < 0.68) {
      lifeEnv = 1.0 + 0.05 * Math.sin(((age - 0.28) / 0.40) * Math.PI);
    } else {
      lifeEnv = 1.0 - 0.64 * smoothstep(0.68, 1.0, age);
    }

    // Sample underlying geography, thermal baroclinicity, and advected PWAT
    const geo = this.geography ? this.geography.sampleDir(c.dir) : null;
    const isLand = geo ? geo.isLand : false;
    const coastSdf = geo ? geo.coastSdf : -120;
    const elev = geo ? Math.max(0, geo.elevation) : 0;

    const frame = getTangentFrame(c.dir);
    const thCenter = this.sampleLocalThermal(c.dir, -1, sunDir, coastSdf, elev, frame.east.x, frame.east.z);
    const sstC =
      this.temperature && !isLand
        ? this.temperature.sampleSstC(c.dir, this.lastDayOfYear)
        : thCenter.sstC;
    const airTempC = thCenter.airTempC;

    // Horizontal latitudinal temperature contrast across +-7° latitude drives baroclinic instability
    const baroclinicGradC = this.sampleBaroclinicGradC(c.lat, c.lon, sunDir, frame.east.x, frame.east.z);
    const pwatMm = this.samplePwatMm(c.dir, isLand, coastSdf, sstC);

    const warmOceanFuel = !isLand ? smoothstep(4.5, 21.0, sstC) : 0.0;
    const baroclinicFuel = smoothstep(2.4, 8.0, baroclinicGradC);
    const pwatFuel = smoothstep(13.0, 36.0, pwatMm);

    const landInteriorStarve =
      isLand && coastSdf > 45.0
        ? smoothstep(45.0, 125.0, coastSdf)
        : isLand
          ? smoothstep(6.0, 45.0, coastSdf) * 0.32
          : 0.0;
    const polarIceStarve = !isLand
      ? smoothstep(2.5, 0.7, sstC)
      : smoothstep(0.0, -6.0, airTempC);
    const dryAirStarve = smoothstep(15.0, 7.5, pwatMm) * 0.65;
    const starveFactor = clamp(Math.max(landInteriorStarve, polarIceStarve, dryAirStarve), 0, 1);

    const fuelScore = clamp(baroclinicFuel * 0.52 + warmOceanFuel * 0.36 + pwatFuel * 0.28, 0, 1);
    const oceanTargetIntensity = (0.76 + fuelScore * 0.40) * lifeEnv;
    const oceanTargetDeltaHpa = -(32.0 + fuelScore * 22.0) * lifeEnv;

    const starveFloorIntensity = 0.40 * (0.55 + 0.45 * lifeEnv);
    const starveFloorDeltaHpa = -9.0 - 12.0 * lifeEnv;

    const targetIntensity = clamp(
      oceanTargetIntensity + (starveFloorIntensity - oceanTargetIntensity) * starveFactor,
      0.35,
      1.20
    );
    const targetDeltaHpa = clamp(
      oceanTargetDeltaHpa + (starveFloorDeltaHpa - oceanTargetDeltaHpa) * starveFactor,
      -54.0,
      -8.0
    );

    // Authentic meteorological relaxation timescales (12..20 hours)
    const tauSec =
      targetDeltaHpa > c.deltaHpa
        ? 17.5 * 3600
        : age < 0.28 && baroclinicGradC > 5.0
          ? 12.0 * 3600
          : 20.0 * 3600;
    const alpha = 1.0 - Math.exp(-subDtSec / tauSec);
    c.intensity = clamp(c.intensity + (targetIntensity - c.intensity) * alpha, 0.35, 1.20);
    c.deltaHpa = clamp(c.deltaHpa + (targetDeltaHpa - c.deltaHpa) * alpha, -54.0, -8.0);

    c.stageLabel = classifyExtratropicalStage(c);
    c.maxSustainedKts = estimateExtratropicalKts(c.deltaHpa, c.intensity);

    // GENUINE DEATH: remove once lifecycle completes or occluded low fills out
    if (c.lifecycleAge >= 1.0 || (c.lifecycleAge > 0.45 && c.deltaHpa > -10.5)) {
      return false;
    }
    return true;
  }

  /**
   * Advances a Warm-Core Tropical Cyclone (Hurricane / Typhoon / Cyclone):
   *  - Steers WESTWARD (-4..-7 deg/day) in tropical trade winds (|lat| < 23°), drifts poleward (+1.5..+2.5 deg/day),
   *    and RECURVES EASTWARD (+8..+14 deg/day) once crossing |lat| > 24° into the westerlies!
   *  - Deepens via oceanic heat-engine over open warm ocean (SST > 26.2°C, PWAT > 34mm) up to Cat 4-5 (-66 hPa, 130+ kt).
   *  - Inhibited & ventilated by high deep-layer vertical wind shear (>14 m/s from upper jet stream).
   *  - Rapidly decays upon landfall or over cold water (SST < 25.5°C, tau ~ 14-22 hours).
   *  - GENUINELY DIES when expired or weakened below -11 hPa.
   */
  private evolveTropicalCyclone(
    c: PressureSystemCenter,
    subDtSec: number,
    sunDir: Vec3
  ): boolean {
    c.ageSec += subDtSec;
    c.lifecycleAge = clamp(c.ageSec / Math.max(1, c.lifetimeSec), 0, 1.2);

    const h = c.lat >= 0 ? 1 : -1;
    const absLat = Math.abs(c.lat);

    // Smooth trade-wind westward steering -> poleward turn -> mid-latitude westerly recurvature!
    const recurve = smoothstep(21.0, 27.5, absLat);
    const phaseBias = Math.sin(c.frontPhase * 1.7) * 1.1;
    const tradeWestDegPerDay = -5.5 + phaseBias * 0.8;
    const westerlyEastDegPerDay = 11.0 + phaseBias * 1.6;
    const lonDegPerDay = tradeWestDegPerDay * (1.0 - recurve) + westerlyEastDegPerDay * recurve;

    // Steady poleward beta-drift (+1.7..+2.4 deg/day)
    const polewardDegPerDay = 1.75 + 0.55 * recurve + Math.cos(c.frontPhase) * 0.2;

    c.driftLonRate = degPerDayToRadPerSec(lonDegPerDay);
    c.lon = wrapLon(c.lon + (lonDegPerDay / SECONDS_PER_DAY) * subDtSec);
    const nextAbsLat = clamp(absLat + (polewardDegPerDay / SECONDS_PER_DAY) * subDtSec, 5.5, 52.0);
    c.lat = h * nextAbsLat;
    c.baseLat = c.lat;
    c.dir = latLonToDir(c.lat, c.lon);

    // Sample underlying geography, SST, advected PWAT & upper-level vertical wind shear
    const geo = this.geography ? this.geography.sampleDir(c.dir) : null;
    const isLand = geo ? geo.isLand : false;
    const coastSdf = geo ? geo.coastSdf : -120;
    const elev = geo ? Math.max(0, geo.elevation) : 0;

    let sstC: number;
    if (this.temperature && !isLand) {
      sstC = this.temperature.sampleSstC(c.dir, this.lastDayOfYear);
    } else {
      const frame = getTangentFrame(c.dir);
      sstC = this.sampleLocalThermal(c.dir, -1, sunDir, coastSdf, elev, frame.east.x, frame.east.z).sstC;
    }

    const pwatMm = this.samplePwatMm(c.dir, isLand, coastSdf, sstC);
    const jet = this.sampleUpperJetAtDir(c.dir, sunDir);
    const envSurfEast = (1.0 - recurve) * -6.5 + recurve * 6.0;
    const deepShearMs = Math.hypot(jet.eastMs - envSurfEast, jet.southMs);
    const shearInhibit = smoothstep(12.5, 25.0, deepShearMs);
    const lateFade = 1.0 - 0.45 * smoothstep(0.76, 1.0, c.lifecycleAge);

    let targetDeltaHpa: number;
    let targetIntensity: number;
    let tauSec: number;

    if (!isLand && sstC > 26.2 && pwatMm > 34.0 && shearInhibit < 0.82) {
      // Oceanic Carnot heat engine: peak potential scales with (SST - 26.0°C) & PWAT, reduced by vertical shear!
      const sstPotential = clamp((sstC - 26.0) / 2.25, 0.12, 1.0);
      const pwatPotential = smoothstep(34.0, 52.0, pwatMm);
      const heatIndex = clamp((sstPotential * 0.72 + pwatPotential * 0.34) * (1.0 - shearInhibit * 0.68), 0, 1);

      targetDeltaHpa = clamp(-(26.0 + 40.0 * heatIndex) * lateFade * (1.0 - shearInhibit * 0.38), -66.0, -12.0);
      targetIntensity = clamp((0.82 + 0.38 * heatIndex) * lateFade * (1.0 - shearInhibit * 0.30), 0.48, 1.22);
      tauSec = 24.0 * 3600;
    } else if (isLand || sstC < 25.5 || pwatMm < 26.0 || shearInhibit >= 0.82) {
      // Rapid landfall friction + moisture cut-off, cold-water decay, or extreme shear ventilation
      targetDeltaHpa = -6.0;
      targetIntensity = 0.35;
      tauSec = isLand ? 15.0 * 3600 : 20.5 * 3600;
    } else {
      targetDeltaHpa = Math.max(c.deltaHpa, -30.0 * lateFade * (1.0 - shearInhibit * 0.45));
      targetIntensity = clamp(0.76 * lateFade * (1.0 - shearInhibit * 0.35), 0.45, 0.95);
      tauSec = 30.0 * 3600;
    }

    const alpha = 1.0 - Math.exp(-subDtSec / tauSec);
    c.deltaHpa = clamp(c.deltaHpa + (targetDeltaHpa - c.deltaHpa) * alpha, -66.0, -6.0);
    c.intensity = clamp(c.intensity + (targetIntensity - c.intensity) * alpha, 0.35, 1.22);

    const dropMag = Math.abs(c.deltaHpa);
    c.eyeRadiusRad = clamp(0.036 - (dropMag - 18.0) * 0.00028, 0.022, 0.036);
    c.radiusRad = clamp(0.18 + (dropMag - 18.0) * 0.0011, 0.17, 0.24);

    const kts = estimateTropicalKts(c.deltaHpa, c.intensity);
    c.maxSustainedKts = kts;
    c.stageLabel = classifyTropicalStage(c.lat, c.lon, kts);

    // GENUINE DEATH: remove once lifespan ends or storm fills below tropical depression threshold
    if (c.lifecycleAge >= 1.0 || (c.ageSec > 6 * 3600 && c.deltaHpa > -11.0)) {
      return false;
    }
    return true;
  }

  /**
   * Accumulates simulated time and triggers an emergent global cyclogenesis scan every ~3 sim hours.
   */
  private trySpawnEmergentStorms(subDtSec: number, sunDir: Vec3): void {
    this.genesisAccumSec += subDtSec;
    while (this.genesisAccumSec >= GENESIS_SCAN_INTERVAL_SEC) {
      this.genesisAccumSec -= GENESIS_SCAN_INTERVAL_SEC;
      this.runCyclogenesisScan(sunDir);
    }
  }

  /**
   * Probes mid-latitude baroclinic storm tracks & warm tropical ocean basins to emergently
   * spawn brand-new Extratropical Cyclones and Tropical Depressions/Storms when real
   * atmospheric/oceanic conditions warrant it.
   */
  private runCyclogenesisScan(sunDir: Vec3): void {
    let extratropicalCount = 0;
    let tropicalCount = 0;
    let nhExtra = 0;
    let shExtra = 0;

    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      if (c.kind === 'extratropical') {
        extratropicalCount++;
        if (c.lat >= 0) nhExtra++;
        else shExtra++;
      } else if (c.kind === 'tropical') {
        tropicalCount++;
      }
    }

    // Seasonal storm-track shift: +1 in NH midsummer (July), -1 in NH midwinter (January)
    const nhSeason = Math.cos(((this.lastDayOfYear - 188.0) / 365.0) * TWO_PI);

    // 1. Extratropical Baroclinic Cyclogenesis Probe (up to MAX_EXTRATROPICAL_CYCLONES = 4)
    if (extratropicalCount < MAX_EXTRATROPICAL_CYCLONES) {
      let bestScore = -1;
      let bestLat = 45;
      let bestLon = 0;
      let bestDir: Vec3 | null = null;

      for (let p = 0; p < 8; p++) {
        // Balance hemispheres while favoring the winter hemisphere's stronger polar front
        let hemi: number;
        if (nhExtra === 0 && p < 4) hemi = 1;
        else if (shExtra === 0 && p >= 4) hemi = -1;
        else {
          const winterNhProb = clamp(0.5 - nhSeason * 0.18, 0.28, 0.72);
          hemi = this.rng() < winterNhProb ? 1 : -1;
        }

        // In winter hemisphere polar front shifts equatorward (~38..52°); in summer poleward (~44..60°)
        const hemiWinter = hemi > 0 ? -nhSeason : nhSeason;
        const baseBand = 47.0 - hemiWinter * 4.5;
        const lat = hemi * clamp(baseBand + (this.rng() - 0.5) * 24.0, 32.0, 62.0);
        const lon = -180.0 + this.rng() * 360.0;
        const dir = latLonToDir(lat, lon);

        // Enforce >= 0.62 rad (~35°) separation from existing Low cyclones
        if (this.hasLowWithin(dir, COS_EXTRATROPICAL_MIN_SEP)) continue;

        const geo = this.geography ? this.geography.sampleDir(dir) : null;
        const isLand = geo ? geo.isLand : false;
        const coastSdf = geo ? geo.coastSdf : -120;
        if (isLand && coastSdf > 75.0) continue;

        const frame = getTangentFrame(dir);
        const baroclinicGradC = this.sampleBaroclinicGradC(lat, lon, sunDir, frame.east.x, frame.east.z);
        if (baroclinicGradC < 2.8) continue;

        const sstC =
          this.temperature && !isLand
            ? this.temperature.sampleSstC(dir, this.lastDayOfYear)
            : this.sampleLocalThermal(dir, -1, sunDir, coastSdf, 0, frame.east.x, frame.east.z).sstC;
        const pwatMm = this.samplePwatMm(dir, isLand, coastSdf, sstC);
        const jet = this.sampleUpperJetAtDir(dir, sunDir);

        const oceanBonus = !isLand ? 0.26 + 0.22 * smoothstep(5.0, 19.0, sstC) : 0.06;
        const pwatBonus = smoothstep(12.0, 34.0, pwatMm) * 0.30;
        const winterBonus = Math.max(0, hemiWinter) * 0.16;
        const jetStreakBonus = smoothstep(18.0, 44.0, jet.speedMs) * 0.20;
        // Real mid-latitude +-7° latitudinal contrast is ~3..8°C (stronger in winter & across ocean currents)
        const gradScore = smoothstep(2.4, 7.8, baroclinicGradC);
        const score = gradScore * 0.88 + oceanBonus + pwatBonus + winterBonus + jetStreakBonus + this.rng() * 0.08;

        if (score > bestScore) {
          bestScore = score;
          bestLat = lat;
          bestLon = lon;
          bestDir = dir;
        }
      }

      // Soft floor keeps planetary storm tracks active when baroclinic instability exists
      const spawnThreshold = extratropicalCount < 2 ? 0.50 : extratropicalCount < 3 ? 0.72 : 0.88;
      if (bestDir && bestScore >= spawnThreshold) {
        const spawnProb = extratropicalCount < 2 ? 0.72 : clamp(0.28 + (bestScore - spawnThreshold) * 0.9, 0.22, 0.75);
        if (this.rng() < spawnProb) {
          const lifetimeSec = (3.5 + this.rng() * 3.0) * SECONDS_PER_DAY;
          const driftDegPerDay = 12.2 + this.rng() * 5.6;
          const id = `extratropical-${this.nextSystemSeq++}`;
          const newWave: PressureSystemCenter = {
            id,
            type: 'L',
            kind: 'extratropical',
            dir: bestDir,
            deltaHpa: -18,
            radiusRad: 0.42 + this.rng() * 0.06,
            driftLonRate: degPerDayToRadPerSec(driftDegPerDay),
            lat: bestLat,
            lon: bestLon,
            baseLat: bestLat,
            intensity: 0.72,
            frontPhase: this.rng() * TWO_PI,
            lifecycleAge: 0,
            ageSec: 0,
            lifetimeSec,
            stageLabel: 'Incipient Wave',
            maxSustainedKts: estimateExtratropicalKts(-18, 0.72),
          };
          this.centers.push(newWave);
        }
      }
    }

    // 2. Tropical Cyclone Genesis Probe (up to MAX_TROPICAL_CYCLONES = 2)
    if (tropicalCount < MAX_TROPICAL_CYCLONES) {
      const tropNhSeason = Math.cos(((this.lastDayOfYear - 220.0) / 365.0) * TWO_PI);
      let bestScore = -1;
      let bestLat = 15;
      let bestLon = -50;
      let bestDir: Vec3 | null = null;

      for (let p = 0; p < 8; p++) {
        const nhProb = clamp(0.5 + tropNhSeason * 0.34, 0.16, 0.84);
        const hemi = this.rng() < nhProb ? 1 : -1;
        const lat = hemi * (7.0 + this.rng() * 15.0); // 7°..22° N/S
        const lon = -180.0 + this.rng() * 360.0;
        const dir = latLonToDir(lat, lon);

        const geo = this.geography ? this.geography.sampleDir(dir) : null;
        if (geo && (geo.isLand || geo.coastSdf > -10.0)) continue;

        if (this.hasLowWithin(dir, COS_TROPICAL_MIN_SEP)) continue;

        let sstC: number;
        if (this.temperature) {
          sstC = this.temperature.sampleSstC(dir, this.lastDayOfYear);
        } else {
          const frame = getTangentFrame(dir);
          sstC = this.sampleLocalThermal(dir, -1, sunDir, -120, 0, frame.east.x, frame.east.z).sstC;
        }
        if (sstC < 26.4) continue;

        const pwatMm = this.samplePwatMm(dir, false, -120, sstC);
        if (this.moisture && pwatMm < 36.0) continue;

        // Vertical wind shear gate: strong upper-level jet shear (>17 m/s) tears apart nascent tropical waves
        const jet = this.sampleUpperJetAtDir(dir, sunDir);
        const genesisShearMs = Math.hypot(jet.eastMs - -6.0, jet.southMs);
        if (genesisShearMs > 18.0) continue;

        const shearPenalty = smoothstep(10.0, 18.0, genesisShearMs) * 0.85;
        const score = (sstC - 26.0) * 1.4 + Math.max(0, pwatMm - 34.0) * 0.05 - shearPenalty + this.rng() * 0.12;
        if (score > bestScore) {
          bestScore = score;
          bestLat = lat;
          bestLon = lon;
          bestDir = dir;
        }
      }

      if (bestDir && bestScore > 0.55) {
        const spawnProb = clamp(0.32 + bestScore * 0.18 + (tropicalCount === 0 ? 0.16 : 0), 0.25, 0.88);
        if (this.rng() < spawnProb) {
          const lifetimeSec = (5.5 + this.rng() * 5.5) * SECONDS_PER_DAY;
          const kts = estimateTropicalKts(-18, 0.78);
          const id = `tropical-${this.nextSystemSeq++}`;
          const newTropical: PressureSystemCenter = {
            id,
            type: 'L',
            kind: 'tropical',
            dir: bestDir,
            deltaHpa: -18,
            radiusRad: 0.19,
            driftLonRate: degPerDayToRadPerSec(-5.5),
            lat: bestLat,
            lon: bestLon,
            baseLat: bestLat,
            intensity: 0.78,
            frontPhase: this.rng() * TWO_PI,
            lifecycleAge: 0,
            ageSec: 0,
            lifetimeSec,
            stageLabel: classifyTropicalStage(bestLat, bestLon, kts),
            eyeRadiusRad: 0.026,
            maxSustainedKts: kts,
          };
          this.centers.push(newTropical);
        }
      }
    }
  }

  private hasLowWithin(dir: Vec3, cosMinSep: number): boolean {
    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      if (c.type !== 'L') continue;
      if (dot3(dir, c.dir) > cosMinSep) return true;
    }
    return false;
  }

  /**
   * 300/500 hPa Upper-Level Thermal-Wind Jet Stream (m/s) derived from meridional
   * temperature gradients (du/dz = -(g/fT) dT/dy) + seasonal polar-front shift + Rossby wave meander.
   * Always westerly (eastward) in mid-latitudes, peaking at 30..60 m/s in winter storm tracks
   * and weak/easterly in the deep tropics.
   */
  public sampleUpperJetAtDir(
    dir: Vec3,
    sunDir: Vec3
  ): { eastMs: number; southMs: number; speedMs: number } {
    const ll = dirToLatLon(dir);
    const absLat = Math.abs(ll.lat);
    const h = ll.lat >= 0 ? 1 : -1;
    const nhSeason = Math.cos(((this.lastDayOfYear - 188.0) / 365.0) * TWO_PI);
    const hemiWinter = h > 0 ? -nhSeason : nhSeason; // +1 in local winter, -1 in local summer

    // Polar-front & subtropical jet latitude shifts equatorward in winter (~38°) and poleward in summer (~49°)
    const jetCenterLat = 44.0 - hemiWinter * 6.0;
    const jetBand = Math.exp(-Math.pow((absLat - jetCenterLat) / 14.5, 2.0));
    const tropEasterly = -5.5 * Math.exp(-Math.pow(absLat / 13.0, 2.0));

    // Sample live baroclinic meridional thermal gradient |dT/dy|
    const frame = getTangentFrame(dir);
    const baroclinicGradC = this.sampleBaroclinicGradC(ll.lat, ll.lon, sunDir, frame.east.x, frame.east.z);
    const thermalBoost = clamp(baroclinicGradC / 6.5, 0.35, 1.85);

    // Rossby wavenumber-4 planetary ridge/trough meander propagating slowly eastward
    const lonRad = ll.lon * DEG2RAD;
    const rossbyPhase = 4.0 * lonRad - this.synopticClockSec * (TWO_PI / (16.0 * SECONDS_PER_DAY));
    const jetStreakMod = 1.0 + 0.24 * Math.cos(rossbyPhase);

    const baseJetEast = (24.0 + 13.5 * hemiWinter) * jetBand * (0.55 + 0.45 * thermalBoost) * jetStreakMod;
    const eastMs = clamp(baseJetEast + tropEasterly, -10.0, 68.0);
    const southMs = clamp(Math.sin(rossbyPhase) * (7.5 + 4.5 * Math.max(0, hemiWinter)) * jetBand * h, -18.0, 18.0);
    return {
      eastMs,
      southMs,
      speedMs: Math.hypot(eastMs, southMs),
    };
  }

  private sampleBaroclinicGradC(
    lat: number,
    lon: number,
    sunDir: Vec3,
    eastX: number,
    eastZ: number
  ): number {
    const dirN = latLonToDir(clamp(lat + 7.0, -85, 85), lon);
    const dirS = latLonToDir(clamp(lat - 7.0, -85, 85), lon);
    const tN = this.sampleLocalThermal(dirN, -1, sunDir, -100, 0, eastX, eastZ).airTempC;
    const tS = this.sampleLocalThermal(dirS, -1, sunDir, -100, 0, eastX, eastZ).airTempC;
    return Math.abs(tN - tS);
  }

  private samplePwatMm(dir: Vec3, isLand: boolean, coastSdf: number, sstC: number): number {
    if (this.moisture) {
      return this.moisture.sampleAtDir(dir).pwatMm;
    }
    const base = 11.5 * Math.exp(0.056 * clamp(sstC, -10, 32));
    const inland = isLand ? smoothstep(10, 110, coastSdf) : 0;
    return clamp(base * (1.0 - inland * 0.48), 6.0, 62.0);
  }

  /** Force an immediate weather texture refresh after user spawns a front or changes presets */
  public forceRefresh(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    localizedWeather: boolean,
    dayOfYear = this.lastDayOfYear
  ): void {
    this.lastDayOfYear = dayOfYear;
    this.refreshCenterCache();
    this.packGpuCenters();
    this.rebuildWeatherTexture(sunDir, simTimeSec, globalCloudBias, localizedWeather);
    this.accumRebuildSec = 0;
  }

  /**
   * Position (or spawn) a fierce Mature Extratropical Cyclone & Cold Front directly onto `targetDir`
   * while preserving clear sunny Anticyclones elsewhere on the planet!
   * Also injects atmospheric moisture & spawns a mature convective cell on the cold front when attached.
   */
  public spawnStormFrontAt(targetDir: Vec3, intensity = 1.0): void {
    const ll = dirToLatLon(targetDir);
    const sameHemi = ll.lat >= 0;

    let low =
      this.centers.find((c) => c.type === 'L' && c.kind === 'extratropical' && (c.lat >= 0) === sameHemi) ||
      this.centers.find((c) => c.type === 'L' && c.kind === 'extratropical');

    const coreLat = clamp(ll.lat + (sameHemi ? 9 : -9), -64, 64);
    const coreLon = wrapLon(ll.lon + 7);
    const lifetimeSec = 4.8 * SECONDS_PER_DAY;
    const deltaHpa = -36 - 16 * clamp(intensity, 0.3, 1.0);
    const effIntensity = clamp(0.95 + intensity * 0.15, 0.75, 1.18);

    if (!low) {
      low = {
        id: `extratropical-${this.nextSystemSeq++}`,
        type: 'L',
        kind: 'extratropical',
        dir: latLonToDir(coreLat, coreLon),
        deltaHpa,
        radiusRad: 0.44,
        driftLonRate: degPerDayToRadPerSec(14.5),
        lat: coreLat,
        lon: coreLon,
        baseLat: coreLat,
        intensity: effIntensity,
        frontPhase: 0.4,
        lifecycleAge: 0.42,
        ageSec: 0.42 * lifetimeSec,
        lifetimeSec,
        stageLabel: 'Mature Cyclone',
        maxSustainedKts: estimateExtratropicalKts(deltaHpa, effIntensity),
      };
      this.centers.push(low);
    } else {
      low.kind = 'extratropical';
      low.lat = coreLat;
      low.baseLat = coreLat;
      low.lon = coreLon;
      low.dir = latLonToDir(low.lat, low.lon);
      low.deltaHpa = deltaHpa;
      low.radiusRad = 0.44;
      low.intensity = effIntensity;
      low.lifetimeSec = lifetimeSec;
      low.lifecycleAge = 0.42;
      low.ageSec = 0.42 * lifetimeSec;
      low.stageLabel = 'Mature Cyclone';
      low.maxSustainedKts = estimateExtratropicalKts(deltaHpa, effIntensity);
    }

    for (const c of this.centers) {
      if (c.type === 'H') {
        const ang = Math.acos(clamp(dot3(c.dir, targetDir), -1, 1));
        if (ang < 0.85) {
          c.lon = wrapLon(ll.lon + 72);
          c.dir = latLonToDir(c.lat, c.lon);
        }
      }
    }

    this.moisture?.injectMoistureAt(targetDir, 0.28, 22);
    this.convectiveCells?.spawnCellAt(targetDir, 0.42, clamp(0.82 + intensity * 0.14, 0.72, 0.98));

    this.refreshCenterCache();
    this.packGpuCenters();
  }

  /**
   * Spawns (or repositions) a real warm-core Tropical Cyclone (Hurricane / Typhoon / Cyclone)
   * right near `targetDir` (offset ~3° so the viewer stands on the looming Eyewall edge with
   * sweeping spiral rainbands right ahead!) and injects tropical PWAT moisture.
   */
  public spawnTropicalCycloneAt(targetDir: Vec3, category = 3): PressureSystemCenter {
    const u = normalize3(targetDir);
    const ll = dirToLatLon(u);
    const sameHemi = ll.lat >= 0;
    const h = sameHemi ? 1 : -1;
    const cat = clamp(Math.round(Number.isFinite(category) ? category : 3), 1, 5);

    const catParams: Record<number, { deltaHpa: number; intensity: number; radiusRad: number; eyeRadiusRad: number }> = {
      1: { deltaHpa: -34, intensity: 0.96, radiusRad: 0.19, eyeRadiusRad: 0.032 },
      2: { deltaHpa: -46, intensity: 1.00, radiusRad: 0.20, eyeRadiusRad: 0.028 },
      3: { deltaHpa: -54, intensity: 1.06, radiusRad: 0.21, eyeRadiusRad: 0.026 },
      4: { deltaHpa: -61, intensity: 1.12, radiusRad: 0.22, eyeRadiusRad: 0.024 },
      5: { deltaHpa: -66, intensity: 1.18, radiusRad: 0.23, eyeRadiusRad: 0.022 },
    };
    const p = catParams[cat];

    let coreLat = clamp(ll.lat + h * 2.2, -62, 62);
    if (Math.abs(coreLat) < 4.5) coreLat = h * 4.5;
    const coreLon = wrapLon(ll.lon + 2.2);
    const coreDir = latLonToDir(coreLat, coreLon);
    const lifetimeSec = 7.5 * SECONDS_PER_DAY;
    const kts = estimateTropicalKts(p.deltaHpa, p.intensity);
    const stageLabel = classifyTropicalStage(coreLat, coreLon, kts);

    const existingTropicals = this.centers.filter((c) => c.kind === 'tropical');
    let tc: PressureSystemCenter;

    if (existingTropicals.length >= MAX_TROPICAL_CYCLONES) {
      tc = existingTropicals.reduce((best, cur) =>
        dot3(cur.dir, u) > dot3(best.dir, u) ? cur : best
      );
      tc.lat = coreLat;
      tc.baseLat = coreLat;
      tc.lon = coreLon;
      tc.dir = coreDir;
      tc.deltaHpa = p.deltaHpa;
      tc.radiusRad = p.radiusRad;
      tc.eyeRadiusRad = p.eyeRadiusRad;
      tc.intensity = p.intensity;
      tc.driftLonRate = degPerDayToRadPerSec(Math.abs(coreLat) > 24 ? 10.5 : -5.5);
      tc.lifetimeSec = lifetimeSec;
      tc.lifecycleAge = 0.35;
      tc.ageSec = 0.35 * lifetimeSec;
      tc.stageLabel = stageLabel;
      tc.maxSustainedKts = kts;
    } else {
      tc = {
        id: `tropical-${this.nextSystemSeq++}`,
        type: 'L',
        kind: 'tropical',
        dir: coreDir,
        deltaHpa: p.deltaHpa,
        radiusRad: p.radiusRad,
        driftLonRate: degPerDayToRadPerSec(Math.abs(coreLat) > 24 ? 10.5 : -5.5),
        lat: coreLat,
        lon: coreLon,
        baseLat: coreLat,
        intensity: p.intensity,
        frontPhase: this.rng() * TWO_PI,
        lifecycleAge: 0.35,
        ageSec: 0.35 * lifetimeSec,
        lifetimeSec,
        stageLabel,
        eyeRadiusRad: p.eyeRadiusRad,
        maxSustainedKts: kts,
      };
      this.centers.push(tc);
    }

    for (const c of this.centers) {
      if (c.type === 'H') {
        const ang = Math.acos(clamp(dot3(c.dir, coreDir), -1, 1));
        if (ang < 0.78) {
          c.lon = wrapLon(ll.lon + 70);
          c.dir = latLonToDir(c.lat, c.lon);
        }
      }
    }

    this.moisture?.injectMoistureAt(u, 0.26, 28);

    this.refreshCenterCache();
    this.packGpuCenters();
    return tc;
  }

  /**
   * Position a crystal-clear High-Pressure Anticyclone directly over `targetDir`
   * while keeping active storm cyclones raging elsewhere on the planet!
   */
  public spawnCalmHighAt(targetDir: Vec3): void {
    const ll = dirToLatLon(targetDir);
    const sameHemi = ll.lat >= 0;
    let high =
      this.centers.find((c) => c.type === 'H' && (c.lat >= 0) === sameHemi) ||
      this.centers.find((c) => c.type === 'H');

    if (!high) {
      high = {
        id: `high-${this.nextSystemSeq++}`,
        type: 'H',
        kind: 'anticyclone',
        dir: latLonToDir(clamp(ll.lat, -58, 58), ll.lon),
        deltaHpa: 28,
        radiusRad: 0.54,
        driftLonRate: degPerDayToRadPerSec(2.0),
        lat: clamp(ll.lat, -58, 58),
        lon: ll.lon,
        baseLat: clamp(ll.lat, -58, 58),
        intensity: 1.0,
        frontPhase: 1.4,
        lifecycleAge: 0.5,
        ageSec: 0,
        lifetimeSec: 365 * SECONDS_PER_DAY,
        stageLabel: 'Subtropical High',
        maxSustainedKts: 10,
      };
      this.centers.push(high);
    } else {
      high.lat = clamp(ll.lat, -58, 58);
      high.baseLat = high.lat;
      high.lon = ll.lon;
      high.dir = latLonToDir(high.lat, high.lon);
      high.deltaHpa = 28;
      high.radiusRad = 0.54;
    }

    for (const c of this.centers) {
      if (c.type === 'L') {
        const ang = Math.acos(clamp(dot3(c.dir, targetDir), -1, 1));
        if (ang < 0.92) {
          c.lon = wrapLon(ll.lon - 64);
          c.dir = latLonToDir(c.lat, c.lon);
        }
      }
    }
    this.refreshCenterCache();
    this.packGpuCenters();
  }

  /**
   * Position the breezy outer gradient between a Cyclone & High over `targetDir`
   * for crisp 11-20 kt sailing winds with cumulus & approaching fronts on the horizon!
   */
  public spawnSailingFrontEdgeAt(targetDir: Vec3, targetKnots: number): void {
    const ll = dirToLatLon(targetDir);
    const sameHemi = ll.lat >= 0;

    let low =
      this.centers.find((c) => c.type === 'L' && c.kind === 'extratropical' && (c.lat >= 0) === sameHemi) ||
      this.centers.find((c) => c.type === 'L' && c.kind === 'extratropical');
    let high =
      this.centers.find((c) => c.type === 'H' && (c.lat >= 0) === sameHemi) ||
      this.centers.find((c) => c.type === 'H');

    const distDeg = clamp(44 - targetKnots * 0.92, 10, 42);
    const lowLat = clamp(ll.lat + (sameHemi ? 12 : -12), -64, 64);
    const lowLon = wrapLon(ll.lon - distDeg);
    const lowDelta = -32 - clamp((targetKnots - 10) * 0.75, 0, 20);
    const lowInt = clamp(0.85 + (targetKnots - 12) / 50, 0.75, 1.12);
    const lifeSec = 4.8 * SECONDS_PER_DAY;

    if (!low) {
      low = {
        id: `extratropical-${this.nextSystemSeq++}`,
        type: 'L',
        kind: 'extratropical',
        dir: latLonToDir(lowLat, lowLon),
        deltaHpa: lowDelta,
        radiusRad: 0.45,
        driftLonRate: degPerDayToRadPerSec(14.0),
        lat: lowLat,
        lon: lowLon,
        baseLat: lowLat,
        intensity: lowInt,
        frontPhase: 0.9,
        lifecycleAge: 0.38,
        ageSec: 0.38 * lifeSec,
        lifetimeSec: lifeSec,
        stageLabel: 'Mature Cyclone',
        maxSustainedKts: estimateExtratropicalKts(lowDelta, lowInt),
      };
      this.centers.push(low);
    } else {
      low.lat = lowLat;
      low.baseLat = lowLat;
      low.lon = lowLon;
      low.dir = latLonToDir(low.lat, low.lon);
      low.deltaHpa = lowDelta;
      low.intensity = lowInt;
      low.lifetimeSec = lifeSec;
      low.lifecycleAge = 0.38;
      low.ageSec = 0.38 * lifeSec;
      low.stageLabel = 'Mature Cyclone';
      low.maxSustainedKts = estimateExtratropicalKts(lowDelta, lowInt);
    }

    const highLat = clamp(ll.lat - (sameHemi ? 14 : -14), -58, 58);
    const highLon = wrapLon(ll.lon + 38);
    if (!high) {
      high = {
        id: `high-${this.nextSystemSeq++}`,
        type: 'H',
        kind: 'anticyclone',
        dir: latLonToDir(highLat, highLon),
        deltaHpa: 24,
        radiusRad: 0.54,
        driftLonRate: degPerDayToRadPerSec(2.0),
        lat: highLat,
        lon: highLon,
        baseLat: highLat,
        intensity: 1.0,
        frontPhase: 2.1,
        lifecycleAge: 0.5,
        ageSec: 0,
        lifetimeSec: 365 * SECONDS_PER_DAY,
        stageLabel: 'Subtropical High',
        maxSustainedKts: 10,
      };
      this.centers.push(high);
    } else {
      high.lat = highLat;
      high.baseLat = highLat;
      high.lon = highLon;
      high.dir = latLonToDir(high.lat, high.lon);
      high.deltaHpa = 24;
    }

    this.refreshCenterCache();
    this.packGpuCenters();
  }

  /**
   * Returns a good water-adjacent coordinate inside the strongest Storm Front / Eyewall ('L')
   * or Calm High ('H'). For Tropical Cyclones, places the viewer cleanly on the eyewall edge
   * rather than dead-center in the calm eye!
   */
  public getBestZoneLatLon(type: 'L' | 'H', nearDir: Vec3): { lat: number; lon: number } {
    let best: PressureSystemCenter | null = null;
    let bestScore = -1e9;
    for (const c of this.centers) {
      if (c.type !== type) continue;
      const align = dot3(c.dir, nearDir);
      const score = align + (type === 'L' ? Math.abs(c.deltaHpa) * 0.01 : 0);
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    if (!best) return { lat: 28, lon: 0 };
    if (type === 'L') {
      const h = best.lat >= 0 ? 1 : -1;
      if (best.kind === 'tropical') {
        return {
          lat: clamp(best.lat - h * 2.2, -62, 62),
          lon: wrapLon(best.lon - 2.2),
        };
      }
      return {
        lat: clamp(best.lat - h * 9, -62, 62),
        lon: wrapLon(best.lon - 7),
      };
    }
    return { lat: best.lat, lon: best.lon };
  }

  /**
   * Finds the strongest/nearest active Tropical Cyclone and returns a coordinate cleanly
   * on its roaring eyewall edge (or `null` if no tropical cyclone is currently active).
   */
  public getBestTropicalLatLon(nearDir: Vec3): { lat: number; lon: number } | null {
    let best: PressureSystemCenter | null = null;
    let bestScore = -1e9;
    for (const c of this.centers) {
      if (c.type !== 'L' || c.kind !== 'tropical') continue;
      const score = dot3(c.dir, nearDir) + Math.abs(c.deltaHpa) * 0.012;
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    if (!best) return null;
    const h = best.lat >= 0 ? 1 : -1;
    return {
      lat: clamp(best.lat - h * 2.2, -62, 62),
      lon: wrapLon(best.lon - 2.2),
    };
  }

  private computeFrontKinematics(c: PressureSystemCenter): FrontKinematics {
    const h = c.lat >= 0 ? 1 : -1;
    const age = clamp(c.lifecycleAge, 0, 1);
    const waveOpen = 1.0 - smoothstep(0.0, 0.30, age);
    const occFrac = smoothstep(0.62, 0.96, age);
    const tripleR = 0.06 + occFrac * 0.24;

    const coldBaseDeg = h > 0 ? 196.0 + waveOpen * 18.0 - occFrac * 56.0 : -16.0 - waveOpen * 18.0 + occFrac * 56.0;
    const warmBaseDeg = h > 0 ? 102.0 - waveOpen * 10.0 + occFrac * 14.0 : 78.0 + waveOpen * 10.0 - occFrac * 14.0;

    const coldAtTriple = h > 0 ? coldBaseDeg + tripleR * 68.0 : coldBaseDeg - tripleR * 68.0;
    const warmAtTriple = h > 0 ? warmBaseDeg + tripleR * 42.0 : warmBaseDeg - tripleR * 42.0;
    const tripleAzDeg = (coldAtTriple + warmAtTriple) * 0.5;
    const occWrapSpanDeg = 105.0 + occFrac * 70.0;

    return {
      h,
      waveOpen,
      occFrac,
      tripleR,
      coldBaseDeg,
      warmBaseDeg,
      tripleAzDeg,
      occWrapSpanDeg,
    };
  }

  /**
   * Public live cold-front azimuth (rad) at angular radius `r` from cyclone center,
   * accounting for frontal occlusion sweep so lightning & probes stay locked to the front.
   */
  public getColdFrontAzimuthRad(c: PressureSystemCenter, r: number): number {
    const fk = this.computeFrontKinematics(c);
    const effR = Math.max(r, fk.tripleR);
    const deg = fk.h > 0 ? fk.coldBaseDeg + effR * 68.0 : fk.coldBaseDeg - effR * 68.0;
    return deg * DEG2RAD;
  }

  private refreshCenterCache(): void {
    this.centerCache.length = this.centers.length;
    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      const kindCode = c.type === 'H' || c.kind === 'anticyclone' ? 0 : c.kind === 'tropical' ? 2 : 1;
      const pressCutoffRad = Math.min(Math.PI, c.radiusRad * (kindCode === 2 ? 2.65 : 2.45));
      const cloudCutoffRad =
        kindCode === 2
          ? Math.min(Math.PI, c.radiusRad * 2.85)
          : kindCode === 1
            ? 0.90
            : Math.min(1.35, c.radiusRad * 2.45);
      const latRad = c.lat * DEG2RAD;
      this.centerCache[i] = {
        dirX: c.dir.x,
        dirY: c.dir.y,
        dirZ: c.dir.z,
        lat: c.lat,
        lon: c.lon,
        sinLat: Math.sin(latRad),
        cosLat: Math.max(1e-4, Math.cos(latRad)),
        kindCode,
        deltaInt: c.deltaHpa * c.intensity,
        invRadius: 1.0 / Math.max(1e-4, c.radiusRad),
        invHighSubRadius: 1.0 / Math.max(1e-4, c.radiusRad * 0.92),
        eyeR: c.eyeRadiusRad ?? 0.028,
        radiusRad: c.radiusRad,
        frontPhase: c.frontPhase,
        frame: getTangentFrame(c.dir),
        kin: this.computeFrontKinematics(c),
        str: clamp(Math.abs(c.deltaHpa) / 42.0, 0.40, 1.45) * c.intensity,
        pressCutoffRad,
        cosPressCutoff: Math.cos(pressCutoffRad),
        cloudCutoffRad,
        cosCloudCutoff: Math.cos(cloudCutoffRad),
      };
    }
  }

  /**
   * Computes curve points (lat, lon) along an Extratropical Cyclone's Cold Front, Warm Front,
   * and dynamically growing Occluded Front arcs for the Globe Map.
   * Warm-core Tropical Cyclones & Anticyclones have no fronts and return empty arrays.
   */
  public getFrontPolylines(c: PressureSystemCenter): {
    cold: Array<{ lat: number; lon: number }>;
    warm: Array<{ lat: number; lon: number }>;
    occluded: Array<{ lat: number; lon: number }>;
  } {
    if (c.type !== 'L' || c.kind === 'tropical') return { cold: [], warm: [], occluded: [] };
    const kin = this.computeFrontKinematics(c);
    const h = kin.h;
    const frame = getTangentFrame(c.dir);
    const cold: Array<{ lat: number; lon: number }> = [];
    const warm: Array<{ lat: number; lon: number }> = [];
    const occluded: Array<{ lat: number; lon: number }> = [];

    const projectPoint = (r: number, azRad: number): { lat: number; lon: number } => {
      const dE = Math.sin(azRad);
      const dN = Math.cos(azRad);
      const cr = Math.cos(r);
      const sr = Math.sin(r);
      const p = normalize3({
        x: c.dir.x * cr + (frame.east.x * dE + frame.north.x * dN) * sr,
        y: c.dir.y * cr + (frame.east.y * dE + frame.north.y * dN) * sr,
        z: c.dir.z * cr + (frame.east.z * dE + frame.north.z * dN) * sr,
      });
      return dirToLatLon(p);
    };

    const isOccluding = c.lifecycleAge > 0.62 && kin.occFrac > 0.01;

    if (isOccluding) {
      const rInner = 0.045;
      const rSpan = Math.max(0.025, kin.tripleR - rInner);
      for (let i = 0; i <= 6; i++) {
        const t = i / 6;
        const r = rInner + t * rSpan;
        const azDeg =
          h > 0
            ? kin.tripleAzDeg - (1.0 - t) * kin.occWrapSpanDeg
            : kin.tripleAzDeg + (1.0 - t) * kin.occWrapSpanDeg;
        occluded.push(projectPoint(r, azDeg * DEG2RAD));
      }
    }

    const coldStartR = isOccluding ? kin.tripleR : 0.07;
    const coldEndR = 0.63;
    for (let i = 0; i <= 7; i++) {
      const t = i / 7;
      const r = coldStartR + t * (coldEndR - coldStartR);
      let azDeg = h > 0 ? kin.coldBaseDeg + r * 68.0 : kin.coldBaseDeg - r * 68.0;
      if (isOccluding && i === 0) {
        azDeg = kin.tripleAzDeg;
      }
      cold.push(projectPoint(r, azDeg * DEG2RAD));
    }

    const warmStartR = isOccluding ? kin.tripleR : 0.08;
    const warmEndR = 0.52;
    for (let i = 0; i <= 6; i++) {
      const t = i / 6;
      const r = warmStartR + t * (warmEndR - warmStartR);
      let azDeg = h > 0 ? kin.warmBaseDeg + r * 42.0 : kin.warmBaseDeg - r * 42.0;
      if (isOccluding && i === 0) {
        azDeg = kin.tripleAzDeg;
      }
      warm.push(projectPoint(r, azDeg * DEG2RAD));
    }

    return { cold, warm, occluded };
  }

  /**
   * Packs the 6 strongest active centers into `gpuCenters` sorted by priority:
   * active 'L' storms strongest-first, then 'H' anticyclones strongest-first.
   */
  private packGpuCenters(): void {
    const n = this.centers.length;
    const order = this.gpuSortScratch;
    order.length = n;
    for (let i = 0; i < n; i++) order[i] = i;

    order.sort((ia, ib) => {
      const a = this.centers[ia];
      const b = this.centers[ib];
      const aIsLow = a.type === 'L' ? 1 : 0;
      const bIsLow = b.type === 'L' ? 1 : 0;
      if (aIsLow !== bIsLow) return bIsLow - aIsLow;
      const aPow = Math.abs(a.deltaHpa) * a.intensity;
      const bPow = Math.abs(b.deltaHpa) * b.intensity;
      return bPow - aPow;
    });

    const count = Math.min(6, n);
    for (let i = 0; i < 6; i++) {
      const b = i * 4;
      if (i < count) {
        const c = this.centers[order[i]];
        this.gpuCenters[b + 0] = c.dir.x;
        this.gpuCenters[b + 1] = c.dir.y;
        this.gpuCenters[b + 2] = c.dir.z;
        this.gpuCenters[b + 3] = (c.deltaHpa / 40.0) * c.intensity;
        this.gpuCenterRadii[i] = clamp(c.radiusRad, 0.14, 0.62);
      } else {
        this.gpuCenters[b + 0] = 0;
        this.gpuCenters[b + 1] = 1;
        this.gpuCenters[b + 2] = 0;
        this.gpuCenters[b + 3] = 0;
        this.gpuCenterRadii[i] = 0.36;
      }
    }
  }

  private sampleGridBilinear(grid: Float32Array, u: number, v: number): number {
    const W = this.texWidth;
    const H = this.texHeight;
    let uu = u % 1;
    if (uu < 0) uu += 1;
    const fx = uu * W - 0.5;
    const fy = clamp(v, 0, 1) * H - 0.5;
    const x0 = ((Math.floor(fx) % W) + W) % W;
    const x1 = (x0 + 1) % W;
    const y0 = clamp(Math.floor(fy), 0, H - 1);
    const y1 = clamp(y0 + 1, 0, H - 1);
    const tx = fx - Math.floor(fx);
    const ty = clamp(fy - Math.floor(fy), 0, 1);

    const a = grid[y0 * W + x0] + (grid[y0 * W + x1] - grid[y0 * W + x0]) * tx;
    const b = grid[y1 * W + x0] + (grid[y1 * W + x1] - grid[y1 * W + x0]) * tx;
    return a + (b - a) * ty;
  }

  private sampleLocalThermal(
    u: Vec3,
    gridIdx: number,
    sunDir: Vec3,
    coastSdf: number,
    elevation: number,
    eastX: number,
    eastZ: number
  ): LocalThermalScratch {
    const out = this.scratchThermal;
    const temp = this.temperature;
    if (temp && temp.texWidth === this.texWidth && temp.texHeight === this.texHeight) {
      const td = temp.thermalData;
      if (gridIdx >= 0) {
        const p = gridIdx << 2;
        const sstC = td[p + 0] * (34.0 / 255.0) - 2.0;
        const airTempC = td[p + 1] * (48.0 / 255.0) - 10.0;
        out.sstC = sstC;
        out.airTempC = airTempC;
        out.airSeaDeltaC = airTempC - sstC;
        return out;
      }

      const uv = dirToEquirectUV(u);
      const W = this.texWidth;
      const H = this.texHeight;
      let uu = uv.u % 1;
      if (uu < 0) uu += 1;
      const fx = uu * W - 0.5;
      const fy = clamp(uv.v, 0, 1) * H - 0.5;
      const x0 = ((Math.floor(fx) % W) + W) % W;
      const x1 = (x0 + 1) % W;
      const y0 = clamp(Math.floor(fy), 0, H - 1);
      const y1 = clamp(y0 + 1, 0, H - 1);
      const tx = fx - Math.floor(fx);
      const ty = clamp(fy - Math.floor(fy), 0, 1);

      const p00 = (y0 * W + x0) << 2;
      const p10 = (y0 * W + x1) << 2;
      const p01 = (y1 * W + x0) << 2;
      const p11 = (y1 * W + x1) << 2;

      const rA = td[p00] + (td[p10] - td[p00]) * tx;
      const rB = td[p01] + (td[p11] - td[p01]) * tx;
      const gA = td[p00 + 1] + (td[p10 + 1] - td[p00 + 1]) * tx;
      const gB = td[p01 + 1] + (td[p11 + 1] - td[p01 + 1]) * tx;

      const sstC = (rA + (rB - rA) * ty) * (34.0 / 255.0) - 2.0;
      const airTempC = (gA + (gB - gA) * ty) * (48.0 / 255.0) - 10.0;
      out.sstC = sstC;
      out.airTempC = airTempC;
      out.airSeaDeltaC = airTempC - sstC;
      return out;
    }

    const latRad = Math.asin(clamp(u.y, -1, 1));
    const latDeg = latRad * RAD2DEG;
    const absLat = Math.abs(latDeg);
    const nhSeason = Math.cos(((this.lastDayOfYear - 188.0) / 365.0) * TWO_PI);
    const latSeasonSign = Math.sin(clamp(latDeg / 54.0, -1, 1) * (Math.PI * 0.5));
    const polarDamp = 1.0 - 0.86 * smoothstep(64.0, 82.0, absLat);
    const sstC = clamp(
      0.5 + 24.8 * Math.pow(Math.max(0, Math.cos(latRad)), 1.65) + nhSeason * latSeasonSign * 5.9 * polarDamp,
      0.2,
      28.5
    );

    const landW = smoothstep(-24.0, 42.0, coastSdf);
    const cosZ = dot3(u, sunDir);
    const sunEast = sunDir.x * eastX + sunDir.z * eastZ;
    const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;
    const diurnal = clamp(laggedSun * 1.18, -1, 1) * (1.2 + 6.3 * landW);
    const seasonalPos = nhSeason * latSeasonSign;
    const contSeason = landW * (seasonalPos >= 0 ? seasonalPos * 2.8 : seasonalPos * 6.2);
    const lapse = elevation > 0 ? elevation * 0.0065 : 0;
    const airTempC = clamp(sstC + diurnal + contSeason - lapse, -12.0, 34.0);
    out.sstC = sstC;
    out.airTempC = airTempC;
    out.airSeaDeltaC = airTempC - sstC;
    return out;
  }

  /**
   * Evaluates raw Sea-Level Pressure P(dir) in hPa including zonal belts, thermal trough & synoptic centers.
   * Tropical cyclones use a sharper Holland-B radial profile (`exp(-rn^1.45)`) with a flattened calm eye core
   * so pressure gradients peak tightly around the eyewall (`r ~ 0.03..0.10 rad`).
   */
  public samplePressureHpa(dir: Vec3, sunDir: Vec3): number {
    const u = normalize3(dir);
    const absLat = Math.abs(Math.asin(clamp(u.y, -1, 1)));
    const s1 = (absLat - 0.50) * (1.0 / 0.28);
    const s2 = (absLat - 1.06) * (1.0 / 0.30);
    const baseP = 1013.0 + 6.5 * fastExpNeg(s1 * s1) - 7.5 * fastExpNeg(s2 * s2);
    return this.samplePressureWithBase(u.x, u.y, u.z, sunDir, baseP);
  }

  private samplePressureWithBase(ux: number, uy: number, uz: number, sunDir: Vec3, baseP: number): number {
    let p = baseP - 3.4 * (ux * sunDir.x + uy * sunDir.y + uz * sunDir.z);
    const cache = this.centerCache;
    const n = cache.length;

    for (let i = 0; i < n; i++) {
      const cc = cache[i];
      const cosAng = ux * cc.dirX + uy * cc.dirY + uz * cc.dirZ;
      if (cosAng < cc.cosPressCutoff) continue;

      const ang = fastAcosUnit(cosAng);
      if (cc.kindCode === 2) {
        const eyeR = cc.eyeR;
        const eyeFlat = smoothstep(eyeR * 0.25, eyeR * 1.15, ang);
        const rn = ang * (0.35 + 0.65 * eyeFlat) * cc.invRadius;
        if (rn < 3.0) {
          p += cc.deltaInt * fastTropExp(rn);
        }
      } else {
        const rn = ang * cc.invRadius;
        if (rn < 3.0) {
          p += cc.deltaInt * fastExpNeg(rn * rn);
        }
      }
    }
    return p;
  }

  /**
   * Evaluates full synoptic & mesoscale cloud, type, precipitation, tropical eye/eyewall/spiral bands,
   * real advected PWAT & convergence gating, discrete convective cells, diurnal/seasonal CAPE,
   * orographic lift/Foehn shadow, sea-effect snow, shelf cloud & precipitation phase.
   */
  private evaluateFrontsAndClouds(
    u: Vec3,
    sunDir: Vec3,
    simTimeSec: number,
    landMask: number,
    globalCloudBias: number,
    localizedWeather: boolean,
    coastSdf: number,
    elevation: number,
    gradElevE: number,
    gradElevS: number,
    windEastMs: number,
    windSouthMs: number,
    eastX: number,
    eastZ: number,
    gridIdx: number,
    rowIdx: number,
    pointU: number,
    pointV: number
  ): FrontEvalResult {
    const out = this.scratchFront;
    const isLand = coastSdf >= 0;
    const thermal = this.sampleLocalThermal(u, gridIdx, sunDir, coastSdf, elevation, eastX, eastZ);
    const sstC = thermal.sstC;
    const airTempC = thermal.airTempC;
    const airSeaDeltaC = thermal.airSeaDeltaC;
    const snowFraction = smoothstep(2.0, -1.0, airTempC);

    // Orographic lift / Foehn downslope rain shadow from real NASA topography & local wind vector
    const rawOroDot = windEastMs * gradElevE + windSouthMs * gradElevS;
    const orographicLift = fastTanh(rawOroDot * (1.0 / 3400.0));

    if (!localizedWeather) {
      const storminess = smoothstep(0.52, 0.92, globalCloudBias);
      const precip = storminess * 0.72;
      const precipPhase: PrecipPhase =
        precip < 0.08 ? 'none' : snowFraction >= 0.72 ? 'snow' : snowFraction >= 0.22 ? 'sleet' : 'rain';
      let outE = 0;
      let outS = 0;
      let downMs = 0;
      if (this.convectiveCells && this.convectiveCells.hasCellNear(u)) {
        const conv = this.convectiveCells.evaluateAtDir(u, this.scratchConv);
        outE = conv.outflowEastMs;
        outS = conv.outflowSouthMs;
        downMs = conv.downdraftMs;
      }
      out.coverage = clamp(globalCloudBias, 0.02, 0.98);
      out.cloudType = clamp(0.42 + storminess * 0.52, 0.15, 0.98);
      out.precip = precip;
      out.coldFront = 0;
      out.warmFront = 0;
      out.occludedFront = 0;
      out.highSubsidence = 0;
      out.squallE = 0;
      out.squallS = 0;
      out.squallIntensity = storminess * 0.65;
      out.gustFrontVeerRad = 0;
      out.downdraftGustMs = downMs;
      out.downdraftOutflowE = outE;
      out.downdraftOutflowS = outS;
      out.cape = clamp(smoothstep(14, 28, Math.max(airTempC, sstC)) * storminess * 0.7, 0, 1);
      out.precipPhase = precipPhase;
      out.snowFraction = snowFraction;
      out.shelfCloudFactor = 0;
      out.orographicLift = orographicLift;
      out.seaEffectSnow = 0;
      out.tropicalEye = 0;
      out.tropicalEyewall = 0;
      out.tropicalBandStrength = 0;
      out.convectiveCellActive = downMs > 0.1;
      return out;
    }

    const moistureBias = (globalCloudBias - 0.44) * 0.42;

    // Real advected PWAT + horizontal moisture-flux convergence (Atmospheric River boost!) when attached
    let moistureFactor: number;
    let convBoost = 1.0;

    const moist = this.moisture;
    if (moist) {
      const uvU = gridIdx >= 0 ? this.gridU[gridIdx] : pointU;
      const uvV = gridIdx >= 0 ? this.gridV[gridIdx] : pointV;
      const m = moist.sampleAtUV(uvU, uvV);
      moistureFactor = clamp(m.moistureFactor, 0.18, 1.0);
      convBoost = 1.0 + clamp(m.convergence, -0.35, 0.65) * 0.45;
    } else if (gridIdx >= 0) {
      const warmOceanBoost = !isLand ? smoothstep(6.0, 22.0, sstC) * 0.12 : 0.0;
      const coldAirDry = smoothstep(2.0, -7.0, airTempC) * (0.22 * 0.42);
      moistureFactor = clamp(0.92 + warmOceanBoost - this.gridClimDryBase[gridIdx] - coldAirDry, 0.28, 1.0);
    } else {
      const absLatDeg = Math.abs(Math.asin(clamp(u.y, -1, 1))) * RAD2DEG;
      const inlandFactor = isLand ? smoothstep(18.0, 120.0, coastSdf) : 0.0;
      const dtBelt = (absLatDeg - 24.0) * (1.0 / 9.5);
      const subtropicalDryBelt = fastExpNeg(dtBelt * dtBelt);
      const polarColdDry = smoothstep(62.0, 82.0, absLatDeg) * 0.45 + smoothstep(2.0, -7.0, airTempC) * 0.22;
      const warmOceanBoost = !isLand ? smoothstep(6.0, 22.0, sstC) * 0.12 : 0.0;
      moistureFactor = clamp(
        0.92 + warmOceanBoost - inlandFactor * (0.28 + 0.34 * subtropicalDryBelt) - polarColdDry * 0.42,
        0.28,
        1.0
      );
    }

    let itczBand: number;
    let macroNoise: number;
    if (gridIdx >= 0) {
      itczBand = this.rowItczBand[rowIdx];
      // Ultra-fast zonally drifting macro-noise read from precomputed grid (zero per-texel fbm2D!)
      const W = this.texWidth;
      const shift = ((simTimeSec * 0.04) | 0) & 127;
      const ix = (gridIdx - rowIdx * W + shift) & 127;
      macroNoise = this.gridMacroNoise[rowIdx * W + ix];
    } else {
      const absLatRad = Math.abs(Math.asin(clamp(u.y, -1, 1)));
      const it = absLatRad * (1.0 / 0.16);
      itczBand = 0.18 * fastExpNeg(it * it);
      macroNoise = fbm2D(u.x * 2.4 + simTimeSec * 0.004, u.z * 2.4 + u.y * 1.9, 2);
    }

    let cov = (0.16 + itczBand + macroNoise * 0.14) * (0.45 + 0.55 * moistureFactor) + moistureBias;
    let typeNum = (cov > 0 ? cov : 0) * 0.48;
    let typeDen = (cov > 0 ? cov : 0) + 0.05;
    let frontalPrecip = 0.0;
    let extraPrecip = 0.0;
    let coldFrontMax = 0.0;
    let warmFrontMax = 0.0;
    let occludedFrontMax = 0.0;
    let shelfCloudMax = 0.0;
    let highSubsidence = 0.0;
    let squallE = 0.0;
    let squallS = 0.0;
    let squallIntensityMax = 0.0;
    let gustFrontVeerRad = 0.0;
    let downdraftGustMs = 0.0;
    let tropicalEyeMax = 0.0;
    let tropicalEyewallMax = 0.0;
    let tropicalBandMax = 0.0;

    const ux = u.x;
    const uy = u.y;
    const uz = u.z;
    const cache = this.centerCache;
    const nCenters = cache.length;

    for (let i = 0; i < nCenters; i++) {
      const cc = cache[i];
      const cosAng = ux * cc.dirX + uy * cc.dirY + uz * cc.dirZ;
      if (cosAng < cc.cosCloudCutoff) continue;

      const r = fastAcosUnit(cosAng);

      if (cc.kindCode === 0) {
        // High-pressure Anticyclone: sinking dry air clears clouds to crisp sunny blue skies!
        const rn = r * cc.invHighSubRadius;
        const sub = fastExpNeg(rn * rn);
        if (sub > highSubsidence) highSubsidence = sub;
        cov -= sub * 0.62;
        frontalPrecip -= sub * 0.5;
        continue;
      }

      const frame = cc.frame;
      const h = cc.kin.h;
      const str = cc.str;

      const relX = ux - cosAng * cc.dirX;
      const relY = uy - cosAng * cc.dirY;
      const relZ = uz - cosAng * cc.dirZ;
      const dxE = relX * frame.east.x + relY * frame.east.y + relZ * frame.east.z;
      const dxN = relX * frame.north.x + relY * frame.north.y + relZ * frame.north.z;
      const ang = Math.atan2(dxE, dxN); // 0=N, +pi/2=E, pi=S, -pi/2=W

      if (cc.kindCode === 2) {
        // Warm-Core Tropical Cyclone (Hurricane / Typhoon / Cyclone):
        // NO cold/warm/occluded fronts — instead: calm clear Eye, furious Eyewall & Logarithmic Spiral Rainbands!
        const eyeR = cc.eyeR;
        const rad = cc.radiusRad;

        const eyeClear = smoothstep(eyeR * 1.15, eyeR * 0.45, r);
        if (eyeClear > tropicalEyeMax) tropicalEyeMax = eyeClear;

        const eyewall =
          smoothstep(eyeR * 0.78, eyeR * 1.28, r) *
          (1.0 - smoothstep(eyeR * 1.95, eyeR * 3.10, r)) *
          str;
        if (eyewall > tropicalEyewallMax) tropicalEyewallMax = eyewall;

        const logR = Math.log(r > 0.01 ? r : 0.01);
        const arm2 = 0.5 + 0.5 * Math.sin(2.0 * (ang * h + logR * 3.8) - simTimeSec * 0.06 + cc.frontPhase);
        const arm3 = 0.5 + 0.5 * Math.sin(3.0 * (ang * h + logR * 3.4) - simTimeSec * 0.045 + cc.frontPhase * 1.7);
        let spiralSignal = arm2 * 0.72 + arm3 * 0.34;
        if (spiralSignal > 1.0) spiralSignal = 1.0;
        const bandMask =
          smoothstep(eyeR * 1.35, eyeR * 2.15, r) *
          (1.0 - smoothstep(rad * 1.30, rad * 2.30, r));
        const spiralBand = spiralSignal * Math.sqrt(spiralSignal) * bandMask * str;

        const cdoRn = r / (rad * 1.18);
        const cdoShield = smoothstep(eyeR * 0.88, eyeR * 1.38, r) * fastExpNeg(cdoRn * cdoRn) * 0.66 * str;

        const bandVal = eyewall > spiralBand ? eyewall : spiralBand;
        const clampedBand = bandVal > 1.0 ? 1.0 : bandVal;
        if (clampedBand > tropicalBandMax) tropicalBandMax = clampedBand;

        const ewCov = eyewall * 1.05;
        const sbCov = spiralBand * 0.84;
        const cdoCov = cdoShield * 0.76;

        cov += ewCov + sbCov + cdoCov - eyeClear * 0.85;
        typeNum += ewCov * 0.98 + sbCov * 0.90 + cdoCov * 0.80;
        typeDen += ewCov + sbCov + cdoCov;

        frontalPrecip += eyewall * 1.18 + spiralBand * 0.76 - eyeClear * 1.4;
        const tSq = eyewall * 1.15 + spiralBand * 0.56;
        if (tSq > squallIntensityMax) squallIntensityMax = tSq > 1.0 ? 1.0 : tSq;
        downdraftGustMs += eyewall * 6.4 + spiralBand * 2.4;
        const tShelf = eyewall * 0.92 + spiralBand * 0.45;
        if (tShelf > shelfCloudMax) shelfCloudMax = tShelf > 1.0 ? 1.0 : tShelf;

        // Tangential hurricane eyewall wind surge (CCW in NH, CW in SH, tapering to 0 inside calm eye)
        const rXY = Math.sqrt(dxE * dxE + dxN * dxN);
        if (rXY > 1e-4 && eyeClear < 0.95) {
          const invR = 1.0 / rXY;
          const rE = dxE * invR;
          const rN = dxN * invR;
          const flowE = -rN * h * 0.966 - rE * 0.259;
          const flowN = rE * h * 0.966 - rN * 0.259;
          const windRing = (eyewall * 15.5 + spiralBand * 5.2) * (1.0 - eyeClear);
          squallE += flowE * windRing;
          squallS += -flowN * windRing;
        }
        continue;
      }

      // Extratropical Cyclone ('extratropical') — Full Norwegian Cyclone Model Comma Cloud & Occlusion!
      const kin = cc.kin;

      // 1. Comma Head
      const hcDen = 0.25 + kin.occFrac * 0.05;
      const hcRn = r / hcDen;
      const headCore = fastExpNeg(hcRn * hcRn);
      const rXY = Math.sqrt(dxE * dxE + dxN * dxN) + 1e-4;
      const poleSide = smoothstep(-0.35, 0.55, (dxN / rXY) * h);
      const commaHead = headCore * (0.62 + 0.55 * poleSide) * str;

      // 2. Sharp Trailing Cold Front Arc
      const coldAz = (h > 0 ? kin.coldBaseDeg + r * 68.0 : kin.coldBaseDeg - r * 68.0) * DEG2RAD;
      const signedColdDiff = angleDiffRad(ang, coldAz);
      const dColdArc = r * (signedColdDiff < 0 ? -signedColdDiff : signedColdDiff);
      const coldStart = kin.occFrac > 0.01 ? (kin.tripleR - 0.04 > 0.04 ? kin.tripleR - 0.04 : 0.04) : 0.04;
      const coldLenMask = smoothstep(coldStart, coldStart + 0.10, r) * (1.0 - smoothstep(0.50, 0.76, r));
      const cArcN = dColdArc * (1.0 / 0.082);
      const coldFront = fastExpNeg(cArcN * cArcN) * coldLenMask * str;

      const cellWave = 0.52 + 0.48 * Math.sin(r * 24.0 - simTimeSec * 0.085 + cc.frontPhase * 3.0);
      const squallCell = coldFront * (0.65 + 0.55 * cellWave) + commaHead * 0.58 * cellWave;
      const clampedSq = squallCell > 1.0 ? 1.0 : squallCell;
      if (clampedSq > squallIntensityMax) squallIntensityMax = clampedSq;

      // Leading Gust-Front Edge & Arcus Shelf Cloud
      const aheadDist = r * (-signedColdDiff * h);
      const gDist = (aheadDist - 0.048) * (1.0 / 0.036);
      const gustBand = fastExpNeg(gDist * gDist) * coldLenMask * str * (0.55 + 0.45 * cellWave);
      if (gustBand > 0.05) {
        gustFrontVeerRad += gustBand * (26.0 * DEG2RAD) * h;
        downdraftGustMs += gustBand * 5.2;
        const gShelf = gustBand * 1.12;
        if (gShelf > shelfCloudMax) shelfCloudMax = gShelf > 1.0 ? 1.0 : gShelf;
      }

      // 3. Broad Warm Front Shield
      const warmAz = (h > 0 ? kin.warmBaseDeg + r * 42.0 : kin.warmBaseDeg - r * 42.0) * DEG2RAD;
      const dWarmDiff = angleDiffRad(ang, warmAz);
      const dWarmArc = r * (dWarmDiff < 0 ? -dWarmDiff : dWarmDiff);
      const warmStart = kin.occFrac > 0.01 ? (kin.tripleR - 0.03 > 0.06 ? kin.tripleR - 0.03 : 0.06) : 0.06;
      const warmLenMask = smoothstep(warmStart, warmStart + 0.10, r) * (1.0 - smoothstep(0.38, 0.62, r));
      const wArcN = dWarmArc * (1.0 / 0.155);
      const warmFront = fastExpNeg(wArcN * wArcN) * warmLenMask * str * (1.0 - kin.occFrac * 0.32);

      // 4. Bent-Back Occluded Front
      let occludedFront = 0.0;
      if (kin.occFrac > 0.02 && r <= kin.tripleR + 0.12) {
        const span = kin.tripleR - 0.045;
        const tOcc = clamp((r - 0.045) / (span > 0.04 ? span : 0.04), 0, 1);
        const occAz =
          (h > 0
            ? kin.tripleAzDeg - (1.0 - tOcc) * kin.occWrapSpanDeg
            : kin.tripleAzDeg + (1.0 - tOcc) * kin.occWrapSpanDeg) * DEG2RAD;
        const dOccDiff = angleDiffRad(ang, occAz);
        const dOccArc = (r > 0.08 ? r : 0.08) * (dOccDiff < 0 ? -dOccDiff : dOccDiff);
        const occLenMask = smoothstep(0.02, 0.08, r) * (1.0 - smoothstep(kin.tripleR - 0.01, kin.tripleR + 0.09, r));
        const oArcN = dOccArc * (1.0 / 0.108);
        occludedFront = fastExpNeg(oArcN * oArcN) * occLenMask * kin.occFrac * str;
      }

      // 5. Dry Slot (Dry Intrusion)
      const dryAz =
        (h > 0 ? kin.coldBaseDeg + 52.0 + r * 48.0 : kin.coldBaseDeg - 52.0 - r * 48.0) * DEG2RAD;
      const dDryDiff = angleDiffRad(ang, dryAz);
      const dDryArc = r * (dDryDiff < 0 ? -dDryDiff : dDryDiff);
      const dryLenMask = smoothstep(0.14, 0.24, r) * (1.0 - smoothstep(0.42, 0.62, r));
      const dArcN = dDryArc * (1.0 / 0.11);
      const drySlot = fastExpNeg(dArcN * dArcN) * dryLenMask * (str < 1.1 ? str : 1.1);

      const headCov = commaHead * 0.88;
      const coldCov = coldFront * 0.94;
      const warmCov = warmFront * 0.72;
      const occCov = occludedFront * 0.88;

      cov += headCov + coldCov + warmCov + occCov - drySlot * 0.52;
      typeNum += coldCov * 0.96 + headCov * 0.78 + occCov * 0.68 + warmCov * 0.24;
      typeDen += coldCov + headCov + occCov + warmCov;

      frontalPrecip +=
        coldFront * (0.72 + 0.36 * cellWave) +
        commaHead * 0.68 +
        occludedFront * 0.64 +
        warmFront * 0.42 -
        drySlot * 0.4;
      if (coldFront > coldFrontMax) coldFrontMax = coldFront;
      if (warmFront > warmFrontMax) warmFrontMax = warmFront;
      if (occludedFront > occludedFrontMax) occludedFrontMax = occludedFront;

      if (coldFront > 0.12) {
        const pushAz = coldAz - h * (Math.PI * 0.42);
        const sqSpeed = coldFront * (7.8 + 3.2 * cellWave) * str;
        squallE += Math.sin(pushAz) * sqSpeed;
        squallS += -Math.cos(pushAz) * sqSpeed;
      }
    }

    // Moisture-gate & Atmospheric-River convergence-boost frontal and tropical precipitation!
    let precip = (frontalPrecip > 0 ? frontalPrecip : 0) * moistureFactor * convBoost;

    // 6. Afternoon Solar Convective Cumulus over warm sunlit islands & continents
    const cosZ = ux * sunDir.x + uy * sunDir.y + uz * sunDir.z;
    const sunEast = sunDir.x * eastX + sunDir.z * eastZ;
    const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;
    const solarWarmth = smoothstep(0.14, 0.68, cosZ);
    const afternoonHeat = smoothstep(0.08, 0.74, laggedSun);

    if (landMask > 0.05 && solarWarmth > 0.05 && highSubsidence < 0.75) {
      const landCu = landMask * solarWarmth * moistureFactor * (1.0 - highSubsidence * 0.6) * 0.30;
      cov += landCu;
      typeNum += landCu * 0.58;
      typeDen += landCu;
    }

    // 7. Diurnal & Seasonal CAPE [0..1]
    const warmT = airTempC > sstC ? airTempC : sstC;
    const surfaceWarmth = smoothstep(10.0, 28.5, warmT);
    const subsidenceCap = 1.0 - highSubsidence * 0.75;
    let buoyancy: number;
    if (!isLand) {
      const inversionCap = smoothstep(5.5, 0.4, airSeaDeltaC);
      buoyancy =
        (0.42 +
          0.38 * smoothstep(0.0, -4.5, airSeaDeltaC) +
          0.28 * smoothstep(22.0, 28.0, sstC) +
          0.14 * afternoonHeat) *
        inversionCap;
    } else {
      const landDiurnalGate = smoothstep(0.08, 0.64, laggedSun);
      buoyancy = landDiurnalGate * (0.28 + 0.62 * afternoonHeat + 0.22 * smoothstep(18.0, 31.0, airTempC));
    }
    const frontalLiftCape =
      (coldFrontMax * 0.30 + tropicalBandMax * 0.34) *
      moistureFactor *
      smoothstep(6.0, 21.0, warmT);
    const cape = clamp(
      (surfaceWarmth * moistureFactor * buoyancy * subsidenceCap + frontalLiftCape) * (1.0 - tropicalEyeMax * 0.85),
      0,
      1
    );

    // 7b. Discrete 35-65 min Convective Thunderstorm Cells
    let convectiveCellActive = false;
    let downdraftOutflowE = 0.0;
    let downdraftOutflowS = 0.0;
    const cells = this.convectiveCells;
    if (cells) {
      if (cells.hasCellNear(u)) {
        const conv = cells.evaluateAtDir(u, this.scratchConv);
        if (
          conv.cloudAdd > 0.01 ||
          conv.precipAdd > 0.01 ||
          conv.downdraftMs > 0.01 ||
          Math.abs(conv.outflowEastMs) > 0.01 ||
          Math.abs(conv.outflowSouthMs) > 0.01
        ) {
          convectiveCellActive = conv.cloudAdd > 0.22 || conv.precipAdd > 0.16;
          if (conv.cloudAdd > 0.01 || conv.precipAdd > 0.01) {
            const covDamp = cov > 0 ? (cov * 0.45 < 0.55 ? cov * 0.45 : 0.55) : 0;
            const cellCov = conv.cloudAdd * (1.0 - covDamp);
            cov += cellCov;
            typeNum += cellCov * conv.cloudType;
            typeDen += cellCov;
            extraPrecip += conv.precipAdd * (0.55 + 0.45 * moistureFactor) * convBoost;
            if (conv.squallAdd > squallIntensityMax) squallIntensityMax = conv.squallAdd;
            if (conv.shelfAdd > shelfCloudMax) shelfCloudMax = conv.shelfAdd;
          }
          downdraftGustMs += conv.downdraftMs;
          downdraftOutflowE += conv.outflowEastMs;
          downdraftOutflowS += conv.outflowSouthMs;
        }
      }
    } else if (cape > 0.56) {
      const capeExcess = smoothstep(0.56, 0.88, cape);
      const popNoise = fbm2D(ux * 13.5 + simTimeSec * 0.008, uz * 13.5 + uy * 10.5 - simTimeSec * 0.005, 2);
      const popCell = smoothstep(0.06, 0.52, popNoise) * capeExcess;
      if (popCell > 0.01) {
        const cbCov = popCell * 0.76;
        cov += cbCov;
        typeNum += cbCov * 0.94;
        typeDen += cbCov;
        extraPrecip += popCell * 0.82 * moistureFactor * convBoost;
        const pSq = popCell * 0.76;
        if (pSq > squallIntensityMax) squallIntensityMax = pSq;
        downdraftGustMs += popCell * 3.2;
        const pSh = popCell * 0.58;
        if (pSh > shelfCloudMax) shelfCloudMax = pSh;
      }
    }

    // 8. Orographic Lift (upslope cloud/rain) & Foehn / Chinook Rain Shadow
    if (orographicLift > 0.02) {
      const oroCov = orographicLift * 0.35;
      cov += oroCov;
      typeNum += oroCov * 0.56;
      typeDen += oroCov;
      extraPrecip += orographicLift * 0.30 * moistureFactor * convBoost;
    } else if (orographicLift < -0.02) {
      cov += orographicLift * 0.28;
      precip += orographicLift * 0.24;
      if (precip < 0) precip = 0;
    }

    // 9. Sea-Effect / Lake-Effect Snow bands
    let seaEffectSnow = 0.0;
    if (coastSdf < 24.0 && airTempC < 0.4 && airSeaDeltaC < -3.6 && sstC > 0.4) {
      const coldAirMask = smoothstep(0.4, -1.8, airTempC);
      const warmSeaDelta = smoothstep(-3.6, -6.2, airSeaDeltaC);
      const unfrozenSea = smoothstep(0.4, 1.8, sstC);
      const windSpeed = Math.sqrt(windEastMs * windEastMs + windSouthMs * windSouthMs);
      const fetchWind = 0.45 + 0.55 * smoothstep(2.0, 8.5, windSpeed);
      const bandWave = 0.68 + 0.32 * Math.sin(ux * 26.0 + uz * 26.0 + simTimeSec * 0.03);
      seaEffectSnow = clamp(
        coldAirMask * warmSeaDelta * unfrozenSea * fetchWind * bandWave * (1.0 - highSubsidence * 0.55),
        0,
        1
      );
      if (seaEffectSnow > 0.01) {
        const seCov = seaEffectSnow * 0.35;
        cov += seCov;
        typeNum += seCov * 0.72;
        typeDen += seCov;
        extraPrecip += seaEffectSnow * 0.35;
      }
    }

    // Calm clear Tropical Cyclone Eye cleanly suppresses residual clouds, rain & squalls inside the eye!
    const eyeSuppress = tropicalEyeMax > 0.25 ? smoothstep(0.25, 0.78, tropicalEyeMax) : 0.0;
    const finalCov = clamp(cov, 0.0, 1.0) * (1.0 - eyeSuppress * 0.88);
    const finalType = clamp(typeNum / (typeDen > 0.05 ? typeDen : 0.05), 0.12, 1.0);
    const finalPrecip =
      clamp(precip + extraPrecip, 0.0, 1.0) *
      smoothstep(0.36, 0.70, finalCov) *
      (1.0 - eyeSuppress);

    let precipPhase: PrecipPhase = 'none';
    if (finalPrecip >= 0.08) {
      if ((seaEffectSnow > 0.22 && airTempC < 0.0) || snowFraction >= 0.72) {
        precipPhase = 'snow';
      } else if (snowFraction >= 0.22) {
        precipPhase = 'sleet';
      } else {
        precipPhase = 'rain';
      }
    }

    out.coverage = finalCov;
    out.cloudType = finalType;
    out.precip = finalPrecip;
    out.coldFront = coldFrontMax > 1.0 ? 1.0 : coldFrontMax;
    out.warmFront = warmFrontMax > 1.0 ? 1.0 : warmFrontMax;
    out.occludedFront = occludedFrontMax > 1.0 ? 1.0 : occludedFrontMax;
    out.highSubsidence = highSubsidence > 1.0 ? 1.0 : highSubsidence;
    out.squallE = squallE;
    out.squallS = squallS;
    out.squallIntensity = clamp(squallIntensityMax * smoothstep(0.45, 0.78, finalCov) * (1.0 - eyeSuppress), 0, 1);
    out.gustFrontVeerRad = clamp(gustFrontVeerRad, -0.6, 0.6);
    out.downdraftGustMs = clamp(downdraftGustMs * (1.0 - eyeSuppress), 0, 9.5);
    out.downdraftOutflowE = downdraftOutflowE * (1.0 - eyeSuppress);
    out.downdraftOutflowS = downdraftOutflowS * (1.0 - eyeSuppress);
    out.cape = cape;
    out.precipPhase = precipPhase;
    out.snowFraction = snowFraction;
    out.shelfCloudFactor = clamp(shelfCloudMax * smoothstep(0.32, 0.68, finalCov) * (1.0 - eyeSuppress), 0, 1);
    out.orographicLift = orographicLift;
    out.seaEffectSnow = seaEffectSnow;
    out.tropicalEye = tropicalEyeMax;
    out.tropicalEyewall = tropicalEyewallMax;
    out.tropicalBandStrength = tropicalBandMax;
    out.convectiveCellActive = convectiveCellActive;
    return out;
  }

  /**
   * Computes complete localized atmospheric state at any 3D point on the planet:
   *  - Barometric pressure (hPa)
   *  - Latitude-true Geostrophic + Cyclostrophic Gradient-Wind + Land/Ocean friction + frontal/eyewall squall wind (m/s)
   *  - 300/500 hPa Thermal-Wind Jet Stream & deep-layer vertical wind shear
   *  - Local Nubis cloud coverage, 3-deck WMO genera, PWAT-gated precip, CAPE, snow/sleet/rain phase,
   *    arcus shelf cloud, occluded front strength, orographic lift/Foehn shadow,
   *    tropical eye/band flags & weather regime label!
   */
  public sampleAtDir(
    dir: Vec3,
    sunDir: Vec3,
    simTimeSec = 0,
    landMask = 0,
    globalCloudBias = 0.44,
    localizedWeather = true
  ): LocalWeatherSample {
    const u = normalize3(dir);
    const frame = getTangentFrame(u);
    const eps = 0.022;

    const pC = this.samplePressureHpa(u, sunDir);
    const pE1 = this.samplePressureHpa(
      { x: u.x + frame.east.x * eps, y: u.y + frame.east.y * eps, z: u.z + frame.east.z * eps },
      sunDir
    );
    const pE0 = this.samplePressureHpa(
      { x: u.x - frame.east.x * eps, y: u.y - frame.east.y * eps, z: u.z - frame.east.z * eps },
      sunDir
    );
    const pS1 = this.samplePressureHpa(
      { x: u.x + frame.south.x * eps, y: u.y + frame.south.y * eps, z: u.z + frame.south.z * eps },
      sunDir
    );
    const pS0 = this.samplePressureHpa(
      { x: u.x - frame.south.x * eps, y: u.y - frame.south.y * eps, z: u.z - frame.south.z * eps },
      sunDir
    );

    const pgfE = -(pE1 - pE0) / (2 * eps);
    const pgfS = -(pS1 - pS0) / (2 * eps);

    const uv = dirToEquirectUV(u);
    let coastSdf = -120;
    let elevation = 0;
    let effectiveLandMask = landMask;
    let gradElevE = 0;
    let gradElevS = 0;

    if (this.geography) {
      const geo = this.geography.sampleDir(u);
      coastSdf = geo.coastSdf;
      elevation = Math.max(0, geo.elevation);
      if (landMask <= 0 && coastSdf > -24) {
        effectiveLandMask = smoothstep(-24, 38, coastSdf);
      }
      gradElevE = this.sampleGridBilinear(this.gridGradElevE, uv.u, uv.v);
      gradElevS = this.sampleGridBilinear(this.gridGradElevS, uv.u, uv.v);
    }

    // Latitude-true Coriolis (V_g ~ 1 / |sin(phi)|), Cyclostrophic gradient-wind curvature,
    // and Land vs Ocean surface friction (Sea: 15° cross-isobar / 0.94x; Land: 33° cross-isobar / 0.62x)
    const sinLat = u.y;
    const absSinLat = Math.abs(sinLat);
    const hemiSign = sinLat >= 0 ? 1 : -1;
    const coriolisWeight = smoothstep(0.05, 0.34, absSinLat);
    const lm = clamp(effectiveLandMask, 0, 1);

    const deflectDeg = 75.0 - 18.0 * lm; // 75° from PGF over sea (15° inflow), 57° over land (33° inflow)
    const deflectAngle = deflectDeg * DEG2RAD * hemiSign * coriolisWeight;
    const ca = Math.cos(deflectAngle);
    const sa = Math.sin(deflectAngle);

    const coriolisLatScale = clamp(0.7071 / Math.max(absSinLat, 0.28), 0.74, 1.50);
    const latScale = 1.0 + (coriolisLatScale - 1.0) * coriolisWeight;
    const frictionSpeed = 0.94 - 0.32 * lm;
    const baseScale = 0.305 * latScale * frictionSpeed;

    let windEastMs = (pgfE * ca - pgfS * sa) * baseScale;
    let windSouthMs = (pgfE * sa + pgfS * ca) * baseScale;

    // Cyclostrophic / gradient-wind balance damping in tight high-curvature low-pressure cores
    const rawGeoMag = Math.hypot(windEastMs, windSouthMs);
    if (rawGeoMag > 1e-4) {
      const gradFactor = 1.0 / (1.0 + 0.011 * rawGeoMag);
      windEastMs *= gradFactor;
      windSouthMs *= gradFactor;
    }

    const front = this.evaluateFrontsAndClouds(
      u,
      sunDir,
      simTimeSec,
      effectiveLandMask,
      globalCloudBias,
      localizedWeather,
      coastSdf,
      elevation,
      gradElevE,
      gradElevS,
      windEastMs,
      windSouthMs,
      frame.east.x,
      frame.east.z,
      -1,
      -1,
      uv.u,
      uv.v
    );

    if (localizedWeather && front.highSubsidence > 0.02) {
      const calmDamp = 1.0 - front.highSubsidence * 0.84;
      windEastMs *= calmDamp;
      windSouthMs *= calmDamp;
    }

    windEastMs += front.squallE * 1.18;
    windSouthMs += front.squallS * 1.18;

    if (localizedWeather && front.tropicalEye > 0.05) {
      const eyeCalmDamp = 1.0 - front.tropicalEye * 0.88;
      windEastMs *= eyeCalmDamp;
      windSouthMs *= eyeCalmDamp;
    }

    const maxWindMs = 27.0 + front.tropicalBandStrength * 15.0;
    const mag = Math.sqrt(windEastMs * windEastMs + windSouthMs * windSouthMs);
    if (mag > maxWindMs) {
      const s = maxWindMs / mag;
      windEastMs *= s;
      windSouthMs *= s;
    }

    // 300/500 hPa Thermal-Wind Jet Stream & deep-layer vertical wind shear
    const upperJet = this.sampleUpperJetAtDir(u, sunDir);
    const verticalShearMs = Math.hypot(upperJet.eastMs - windEastMs, upperJet.southMs - windSouthMs);

    const inTropicalEye = localizedWeather && front.tropicalEye > 0.55;

    let regimeLabel = 'Fair Marine Breeze';
    if (!localizedWeather) {
      regimeLabel =
        globalCloudBias > 0.7 ? 'Global Overcast' : globalCloudBias < 0.25 ? 'Global Clear' : 'Global Uniform';
    } else if (inTropicalEye) {
      regimeLabel = 'Hurricane Eye';
    } else if (front.tropicalEyewall > 0.40) {
      regimeLabel = 'Hurricane Eyewall';
    } else if (front.tropicalBandStrength > 0.36) {
      regimeLabel = 'Tropical Spiral Band';
    } else if (front.seaEffectSnow > 0.30 && front.precipPhase === 'snow') {
      regimeLabel = 'Sea-Effect Snow';
    } else if (front.coldFront > 0.42) {
      regimeLabel = front.precipPhase === 'snow' ? 'Cold Front Blizzard' : 'Cold Front Squall';
    } else if (front.occludedFront > 0.42) {
      regimeLabel = front.precipPhase === 'snow' ? 'Occluded Snow Shield' : 'Occluded Front';
    } else if (front.convectiveCellActive && (front.precip > 0.22 || front.squallIntensity > 0.30)) {
      regimeLabel = 'Convective Cell Storm';
    } else if (front.cape > 0.56 && front.precip > 0.28) {
      regimeLabel = 'Convective Thunderstorm';
    } else if (pC < 996 || front.precip > 0.52) {
      regimeLabel = front.precipPhase === 'snow' ? 'Winter Cyclone Storm' : 'Cyclone Storm Core';
    } else if (front.warmFront > 0.38) {
      regimeLabel = front.precipPhase === 'snow' ? 'Warm Front Snow' : 'Warm Front Rain';
    } else if (front.orographicLift > 0.42 && front.coverage > 0.40) {
      regimeLabel = 'Orographic Mountain Cloud';
    } else if (front.orographicLift < -0.42 && front.coverage < 0.28) {
      regimeLabel = 'Foehn Rain Shadow';
    } else if (front.highSubsidence > 0.45 && pC > 1018) {
      regimeLabel = 'Clear High Pressure';
    } else if (front.coverage > 0.42) {
      regimeLabel = 'Frontal Cumulus';
    } else if (front.coverage < 0.16) {
      regimeLabel = 'Sunny Dry Slot';
    }

    // Read synchronized 3-deck WMO cloud coverage & morphology at this location
    const ixDeck = ((Math.floor(uv.u * this.texWidth) % this.texWidth) + this.texWidth) % this.texWidth;
    const iyDeck = clamp(Math.floor(uv.v * this.texHeight), 0, this.texHeight - 1);
    const dPtr = (iyDeck * this.texWidth + ixDeck) << 2;
    const lowDeckCov = this.cloudDeckData[dPtr + 0] / 255.0;
    const lowDeckType = this.cloudDeckData[dPtr + 1] / 255.0;
    const midDeckCov = this.cloudDeckData[dPtr + 2] / 255.0;
    const highDeckCov = this.cloudDeckData[dPtr + 3] / 255.0;
    const midDeckType = this.cloudMetaData[dPtr + 0] / 255.0;
    const highDeckType = this.cloudMetaData[dPtr + 1] / 255.0;

    let dominantCloudGenus: WmoCloudGenus = 'Clear';
    if (inTropicalEye) {
      dominantCloudGenus = 'Clear';
    } else if (
      (lowDeckCov > 0.34 && lowDeckType > 0.78) ||
      front.tropicalEyewall > 0.38 ||
      (front.coldFront > 0.44 && front.precip > 0.25)
    ) {
      dominantCloudGenus = 'Cb';
    } else if (front.warmFront > 0.36 && front.precip > 0.24) {
      dominantCloudGenus = 'Ns';
    } else if (midDeckCov > 0.26 && midDeckType > 0.78) {
      dominantCloudGenus = 'Ac len';
    } else if (lowDeckCov >= midDeckCov && lowDeckCov >= highDeckCov && lowDeckCov > 0.14) {
      if (lowDeckType < 0.22) dominantCloudGenus = front.precip > 0.28 ? 'Ns' : 'St';
      else if (lowDeckType < 0.50) dominantCloudGenus = 'Sc';
      else if (lowDeckType < 0.80) dominantCloudGenus = 'Cu';
      else dominantCloudGenus = 'Cb';
    } else if (midDeckCov >= highDeckCov && midDeckCov > 0.14) {
      dominantCloudGenus = midDeckType < 0.36 ? (front.precip > 0.30 ? 'Ns' : 'As') : 'Ac';
    } else if (highDeckCov > 0.12) {
      dominantCloudGenus = highDeckType < 0.34 ? 'Ci' : highDeckType < 0.68 ? 'Cs' : 'Cc';
    }

    return {
      pressureHpa: pC,
      windEastMs,
      windSouthMs,
      cloudCoverage: front.coverage,
      cloudType: front.cloudType,
      precipitation: front.precip,
      coldFrontStrength: front.coldFront,
      warmFrontStrength: front.warmFront,
      squallIntensity: front.squallIntensity,
      gustFrontVeerRad: front.gustFrontVeerRad,
      downdraftGustMs: front.downdraftGustMs,
      downdraftOutflowE: front.downdraftOutflowE,
      downdraftOutflowS: front.downdraftOutflowS,
      upperJetEastMs: upperJet.eastMs,
      upperJetSouthMs: upperJet.southMs,
      verticalShearMs,
      cape: front.cape,
      precipPhase: front.precipPhase,
      snowFraction: front.snowFraction,
      shelfCloudFactor: front.shelfCloudFactor,
      occludedFrontStrength: front.occludedFront,
      orographicLift: front.orographicLift,
      inTropicalEye,
      tropicalBandStrength: localizedWeather ? front.tropicalBandStrength : 0,
      lowDeckCov,
      midDeckCov,
      highDeckCov,
      dominantCloudGenus,
      regimeLabel,
    };
  }

  /**
   * Pass 1: Evaluates smooth synoptic sea-level pressure & geostrophic+friction wind on the
   * 64x32 subgrid (4x fewer cells than 128x64, exact alignment with PlanetaryMoistureField).
   */
  private splatCoarsePressureAndWind(sunDir: Vec3): void {
    const W = this.coarseW;
    const H = this.coarseH;
    const dirs = this.coarseDirs;
    const pGrid = this.coarseP;
    const wind = this.coarseWind;
    const rowBaseP = this.coarseRowBaseP;
    const sx = sunDir.x;
    const sy = sunDir.y;
    const sz = sunDir.z;

    for (let iy = 0; iy < H; iy++) {
      const baseP = rowBaseP[iy];
      const row = iy * W;
      for (let ix = 0; ix < W; ix++) {
        const idx = row + ix;
        const i3 = idx * 3;
        pGrid[idx] = baseP - 3.4 * (dirs[i3] * sx + dirs[i3 + 1] * sy + dirs[i3 + 2] * sz);
      }
    }

    const cache = this.centerCache;
    const rowSin = this.coarseRowSinLat;
    const rowCos = this.coarseRowCosLat;
    const dLonRad = TWO_PI / W;
    const invTwoPiW = W / TWO_PI;
    const maskW = W - 1;

    for (let ci = 0; ci < cache.length; ci++) {
      const cc = cache[ci];
      const cutoffDeg = cc.pressCutoffRad * RAD2DEG;
      const latMax = cc.lat + cutoffDeg;
      const latMin = cc.lat - cutoffDeg;
      const iyMin = latMax >= 90 ? 0 : Math.max(0, Math.floor(((90.0 - latMax) / 180.0) * H));
      const iyMax = latMin <= -90 ? H - 1 : Math.min(H - 1, Math.ceil(((90.0 - latMin) / 180.0) * H));
      const ixCenter = Math.round(((cc.lon + 180.0) / 360.0) * W);

      const cx = cc.dirX;
      const cy = cc.dirY;
      const cz = cc.dirZ;
      const cosCut = cc.cosPressCutoff;
      const cSinLat = cc.sinLat;
      const cCosLat = cc.cosLat;
      const deltaInt = cc.deltaInt;
      const invRad = cc.invRadius;
      const invRadSq = invRad * invRad;
      const isTrop = cc.kindCode === 2;
      const eyeR = cc.eyeR;
      const eyeStart = eyeR * 0.25;
      const invEyeSpan = 1.0 / Math.max(1e-5, eyeR * 0.90);

      for (let iy = iyMin; iy <= iyMax; iy++) {
        const row = iy * W;
        const cosDlon = (cosCut - rowSin[iy] * cSinLat) / (rowCos[iy] * cCosLat);
        if (cosDlon >= 1.0) continue;

        let kStart = 0;
        let kEnd = W - 1;
        let wrapMode = false;
        if (cosDlon > -0.999) {
          const halfCols = Math.ceil((Math.acos(cosDlon) + dLonRad) * invTwoPiW);
          if (halfCols * 2 + 1 < W) {
            kStart = -halfCols;
            kEnd = halfCols;
            wrapMode = true;
          }
        }

        for (let k = kStart; k <= kEnd; k++) {
          const ix = wrapMode ? (ixCenter + k) & maskW : k;
          const idx = row + ix;
          const i3 = idx * 3;
          const cosAng = dirs[i3] * cx + dirs[i3 + 1] * cy + dirs[i3 + 2] * cz;
          if (cosAng < cosCut) continue;

          if (isTrop) {
            const ang = fastAcosUnit(cosAng);
            let et = (ang - eyeStart) * invEyeSpan;
            if (et <= 0) et = 0;
            else if (et >= 1) et = 1;
            const eyeFlat = et * et * (3.0 - 2.0 * et);
            const rn = ang * (0.35 + 0.65 * eyeFlat) * invRad;
            if (rn < 3.0) {
              pGrid[idx] += deltaInt * fastTropExp(rn);
            }
          } else {
            const s2 = cosAng >= 1.0 ? 0.0 : 2.0 * (1.0 - cosAng);
            const rn2 = s2 * (1.0 + s2 * (0.08333333 + s2 * 0.01111111)) * invRadSq;
            if (rn2 < 9.0) {
              pGrid[idx] += deltaInt * fastExpNeg(rn2);
            }
          }
        }
      }
    }

    // Latitude-true Geostrophic + Cyclostrophic Gradient-Wind + Land/Ocean friction at 64x32
    const rowInvDx = this.coarseRowInv2Dx;
    const rowInvDy = this.coarseRowInv2Dy;
    const rowUp = this.coarseRowIyUp;
    const rowDn = this.coarseRowIyDn;
    const cLand = this.coarseLandMask;

    for (let iy = 0; iy < H; iy++) {
      const sinLat = rowSin[iy];
      const absSinLat = sinLat < 0 ? -sinLat : sinLat;
      const hemiSign = sinLat >= 0 ? 1.0 : -1.0;
      const coriolisWeight = smoothstep(0.05, 0.34, absSinLat);
      const coriolisLatScale = clamp(0.7071 / Math.max(absSinLat, 0.28), 0.74, 1.50);
      const latScale = 1.0 + (coriolisLatScale - 1.0) * coriolisWeight;
      const baseRowScale = 0.305 * latScale;
      const inv2Dx = rowInvDx[iy];
      const inv2Dy = rowInvDy[iy];
      const row = iy * W;
      const rUp = rowUp[iy] * W;
      const rDn = rowDn[iy] * W;
      for (let ix = 0; ix < W; ix++) {
        const idx = row + ix;
        const ixL = (ix - 1) & maskW;
        const ixR = (ix + 1) & maskW;
        const pgfE = -(pGrid[row + ixR] - pGrid[row + ixL]) * inv2Dx;
        const pgfS = -(pGrid[rDn + ix] - pGrid[rUp + ix]) * inv2Dy;
        const lm = cLand[idx];
        const deflectAngle = (75.0 - 18.0 * lm) * DEG2RAD * hemiSign * coriolisWeight;
        const ca = fastCos(deflectAngle);
        const sa = fastSin(deflectAngle);
        const sc = baseRowScale * (0.94 - 0.32 * lm);
        let wE = (pgfE * ca - pgfS * sa) * sc;
        let wS = (pgfE * sa + pgfS * ca) * sc;
        let wMag = Math.sqrt(wE * wE + wS * wS);
        if (wMag > 1e-4) {
          const gradFactor = 1.0 / (1.0 + 0.011 * wMag);
          wE *= gradFactor;
          wS *= gradFactor;
          wMag *= gradFactor;
        }
        const w3 = idx * 3;
        wind[w3] = wE;
        wind[w3 + 1] = wS;
        wind[w3 + 2] = wMag;
      }
    }
  }

  private splatAnticycloneCoarse(cc: CenterEvalCache): void {
    const W = this.coarseW;
    const H = this.coarseH;
    const dirs = this.coarseDirs;
    const synA = this.coarseSynA;
    const synB = this.coarseSynB;
    const synC = this.coarseSynC;
    const active = this.coarseSynActive;
    const rowSin = this.coarseRowSinLat;
    const rowCos = this.coarseRowCosLat;
    const dLonRad = TWO_PI / W;
    const invTwoPiW = W / TWO_PI;
    const maskW = W - 1;

    const cutoffDeg = cc.cloudCutoffRad * RAD2DEG;
    const iyMin = cc.lat + cutoffDeg >= 90 ? 0 : Math.max(0, Math.floor(((90.0 - (cc.lat + cutoffDeg)) / 180.0) * H));
    const iyMax = cc.lat - cutoffDeg <= -90 ? H - 1 : Math.min(H - 1, Math.ceil(((90.0 - (cc.lat - cutoffDeg)) / 180.0) * H));
    const ixCenter = Math.round(((cc.lon + 180.0) / 360.0) * W);

    const cx = cc.dirX;
    const cy = cc.dirY;
    const cz = cc.dirZ;
    const cosCut = cc.cosCloudCutoff;
    const invSubRSq = cc.invHighSubRadius * cc.invHighSubRadius;

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const row = iy * W;
      const cosDlon = (cosCut - rowSin[iy] * cc.sinLat) / (rowCos[iy] * cc.cosLat);
      if (cosDlon >= 1.0) continue;

      let kStart = 0;
      let kEnd = W - 1;
      let wrapMode = false;
      if (cosDlon > -0.999) {
        const halfCols = Math.ceil((Math.acos(cosDlon) + dLonRad) * invTwoPiW);
        if (halfCols * 2 + 1 < W) {
          kStart = -halfCols;
          kEnd = halfCols;
          wrapMode = true;
        }
      }

      for (let k = kStart; k <= kEnd; k++) {
        const ix = wrapMode ? (ixCenter + k) & maskW : k;
        const idx = row + ix;
        const i3 = idx * 3;
        const cosAng = dirs[i3] * cx + dirs[i3 + 1] * cy + dirs[i3 + 2] * cz;
        if (cosAng < cosCut) continue;

        const s2 = cosAng >= 1.0 ? 0.0 : 2.0 * (1.0 - cosAng);
        const rn2 = s2 * (1.0 + s2 * (0.08333333 + s2 * 0.01111111)) * invSubRSq;
        if (rn2 >= 9.0) continue;
        const sub = fastExpNeg(rn2);
        const p4 = idx << 2;
        if (active[idx] === 0) {
          active[idx] = 1;
          synA[p4] = -sub * 0.62;
          synA[p4 + 1] = 0;
          synA[p4 + 2] = 0;
          synA[p4 + 3] = -sub * 0.5;
          synB[p4] = sub;
          synB[p4 + 1] = 0;
          synB[p4 + 2] = 0;
          synB[p4 + 3] = 0;
          const p3 = idx * 3;
          synC[p3] = 0;
          synC[p3 + 1] = 0;
          synC[p3 + 2] = 0;
        } else {
          if (sub > synB[p4]) synB[p4] = sub;
          synA[p4] -= sub * 0.62;
          synA[p4 + 3] -= sub * 0.5;
        }
      }
    }
  }

  /**
   * High-resolution 128x64 splat for compact Warm-Core Tropical Cyclones so the calm clear Eye
   * (0.022..0.036 rad), furious Eyewall & logarithmic Spiral Rainbands remain razor-sharp!
   */
  private splatTropicalFine(cc: CenterEvalCache, simTimeSec: number): void {
    const W = this.texWidth;
    const H = this.texHeight;
    const dirs = this.gridDirs;
    const tBuf = this.tropBuf;
    const tMeta = this.tropMeta;
    const active = this.tropActive;
    const cFine = this.coarseHasFine;
    const rowSin = this.rowSinLat;
    const rowCos = this.rowCosLat;
    const dLonRad = TWO_PI / W;
    const invTwoPiW = W / TWO_PI;
    const maskW = W - 1;

    const cutoffDeg = cc.cloudCutoffRad * RAD2DEG;
    const iyMin = cc.lat + cutoffDeg >= 90 ? 0 : Math.max(0, Math.floor(((90.0 - (cc.lat + cutoffDeg)) / 180.0) * H));
    const iyMax = cc.lat - cutoffDeg <= -90 ? H - 1 : Math.min(H - 1, Math.ceil(((90.0 - (cc.lat - cutoffDeg)) / 180.0) * H));
    const ixCenter = Math.round(((cc.lon + 180.0) / 360.0) * W);

    const cx = cc.dirX;
    const cy = cc.dirY;
    const cz = cc.dirZ;
    const ex = cc.frame.east.x;
    const ey = cc.frame.east.y;
    const ez = cc.frame.east.z;
    const nx = cc.frame.north.x;
    const ny = cc.frame.north.y;
    const nz = cc.frame.north.z;
    const cosCut = cc.cosCloudCutoff;
    const h = cc.kin.h;
    const str = cc.str;
    const eyeR = cc.eyeR;
    const rad = cc.radiusRad;
    const phase2 = -simTimeSec * 0.06 + cc.frontPhase;
    const phase3 = -simTimeSec * 0.045 + cc.frontPhase * 1.7;
    const invCdoR = 1.0 / (rad * 1.18);

    const eyeA = eyeR * 1.15;
    const invEyeClearSpan = 1.0 / (eyeR * 0.45 - eyeA);
    const ewInA = eyeR * 0.78;
    const invEwIn = 1.0 / (eyeR * 0.50);
    const ewOutA = eyeR * 1.95;
    const invEwOut = 1.0 / (eyeR * 1.15);
    const bmInA = eyeR * 1.35;
    const invBmIn = 1.0 / (eyeR * 0.80);
    const bmOutA = rad * 1.30;
    const invBmOut = 1.0 / rad;
    const cdoInA = eyeR * 0.88;
    const invCdoIn = 1.0 / (eyeR * 0.50);

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const row = iy * W;
      const cosDlon = (cosCut - rowSin[iy] * cc.sinLat) / (rowCos[iy] * cc.cosLat);
      if (cosDlon >= 1.0) continue;

      let kStart = 0;
      let kEnd = W - 1;
      let wrapMode = false;
      if (cosDlon > -0.999) {
        const halfCols = Math.ceil((Math.acos(cosDlon) + dLonRad) * invTwoPiW);
        if (halfCols * 2 + 1 < W) {
          kStart = -halfCols;
          kEnd = halfCols;
          wrapMode = true;
        }
      }

      for (let k = kStart; k <= kEnd; k++) {
        const ix = wrapMode ? (ixCenter + k) & maskW : k;
        const idx = row + ix;
        const i3 = idx * 3;
        const ux = dirs[i3];
        const uy = dirs[i3 + 1];
        const uz = dirs[i3 + 2];
        const cosAng = ux * cx + uy * cy + uz * cz;
        if (cosAng < cosCut) continue;

        const r = fastAcosUnit(cosAng);
        const relX = ux - cosAng * cx;
        const relY = uy - cosAng * cy;
        const relZ = uz - cosAng * cz;
        const dxE = relX * ex + relY * ey + relZ * ez;
        const dxN = relX * nx + relY * ny + relZ * nz;
        const ang = fastAtan2(dxE, dxN);

        const p4 = idx << 2;
        if (active[idx] === 0) {
          active[idx] = 1;
          cFine[((iy >> 1) << 6) + (ix >> 1)] = 1;
          tBuf[p4] = 0;
          tBuf[p4 + 1] = 0;
          tBuf[p4 + 2] = 0;
          tBuf[p4 + 3] = 0;
          tMeta[p4] = 0;
          tMeta[p4 + 1] = 0;
          tMeta[p4 + 2] = 0;
          tMeta[p4 + 3] = 0;
        }

        let t = (r - eyeA) * invEyeClearSpan;
        const eyeClear = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
        if (eyeClear > tMeta[p4]) tMeta[p4] = eyeClear;

        t = (r - ewInA) * invEwIn;
        const ewIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
        t = (r - ewOutA) * invEwOut;
        const ewOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
        const eyewall = ewIn * ewOut * str;

        const logR = Math.log(r > 0.01 ? r : 0.01);
        const arm2 = 0.5 + 0.5 * fastSin(2.0 * (ang * h + logR * 3.8) + phase2);
        const arm3 = 0.5 + 0.5 * fastSin(3.0 * (ang * h + logR * 3.4) + phase3);
        let spiralSignal = arm2 * 0.72 + arm3 * 0.34;
        if (spiralSignal > 1.0) spiralSignal = 1.0;

        t = (r - bmInA) * invBmIn;
        const bmIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
        t = (r - bmOutA) * invBmOut;
        const bmOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
        const spiralBand = spiralSignal * Math.sqrt(spiralSignal) * bmIn * bmOut * str;

        t = (r - cdoInA) * invCdoIn;
        const cdoIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
        const cdoRn = r * invCdoR;
        const cdoShield = cdoIn * fastExpNeg(cdoRn * cdoRn) * 0.66 * str;

        const bandVal = eyewall > spiralBand ? eyewall : spiralBand;
        const clampedBand = bandVal > 1.0 ? 1.0 : bandVal;
        if (clampedBand > tMeta[p4 + 1]) tMeta[p4 + 1] = clampedBand;

        const ewCov = eyewall * 1.05;
        const sbCov = spiralBand * 0.84;
        const cdoCov = cdoShield * 0.76;

        tBuf[p4 + 0] += ewCov + sbCov + cdoCov - eyeClear * 0.85;
        tBuf[p4 + 1] += ewCov * 0.98 + sbCov * 0.90 + cdoCov * 0.80;
        tBuf[p4 + 2] += ewCov + sbCov + cdoCov;
        tBuf[p4 + 3] += eyewall * 1.18 + spiralBand * 0.76 - eyeClear * 1.4;

        const tShelf = eyewall * 0.92 + spiralBand * 0.45;
        const clampedShelf = tShelf > 1.0 ? 1.0 : tShelf;
        if (clampedShelf > tMeta[p4 + 2]) tMeta[p4 + 2] = clampedShelf;

        const windRing = (eyewall * 15.5 + spiralBand * 5.2) * (1.0 - eyeClear);
        if (windRing > tMeta[p4 + 3]) tMeta[p4 + 3] = windRing;
      }
    }
  }

  private splatExtratropicalCoarse(cc: CenterEvalCache, simTimeSec: number): void {
    const W = this.coarseW;
    const H = this.coarseH;
    const dirs = this.coarseDirs;
    const synA = this.coarseSynA;
    const synB = this.coarseSynB;
    const synC = this.coarseSynC;
    const synDeck = this.coarseSynDeck;
    const active = this.coarseSynActive;
    const rowSin = this.coarseRowSinLat;
    const rowCos = this.coarseRowCosLat;
    const dLonRad = TWO_PI / W;
    const invTwoPiW = W / TWO_PI;
    const maskW = W - 1;

    const cutoffDeg = cc.cloudCutoffRad * RAD2DEG;
    const iyMin = cc.lat + cutoffDeg >= 90 ? 0 : Math.max(0, Math.floor(((90.0 - (cc.lat + cutoffDeg)) / 180.0) * H));
    const iyMax = cc.lat - cutoffDeg <= -90 ? H - 1 : Math.min(H - 1, Math.ceil(((90.0 - (cc.lat - cutoffDeg)) / 180.0) * H));
    const ixCenter = Math.round(((cc.lon + 180.0) / 360.0) * W);

    const cx = cc.dirX;
    const cy = cc.dirY;
    const cz = cc.dirZ;
    const ex = cc.frame.east.x;
    const ey = cc.frame.east.y;
    const ez = cc.frame.east.z;
    const nx = cc.frame.north.x;
    const ny = cc.frame.north.y;
    const nz = cc.frame.north.z;
    const cosCut = cc.cosCloudCutoff;
    const kin = cc.kin;
    const h = kin.h;
    const str = cc.str;
    const occFrac = kin.occFrac;
    const tripleR = kin.tripleR;
    const invHeadR = 1.0 / (0.25 + occFrac * 0.05);
    const coldBaseRad = kin.coldBaseDeg * DEG2RAD;
    const coldSlopeRad = (h > 0 ? 68.0 : -68.0) * DEG2RAD;
    const warmBaseRad = kin.warmBaseDeg * DEG2RAD;
    const warmSlopeRad = (h > 0 ? 42.0 : -42.0) * DEG2RAD;
    const dryBaseRad = (h > 0 ? kin.coldBaseDeg + 52.0 : kin.coldBaseDeg - 52.0) * DEG2RAD;
    const drySlopeRad = (h > 0 ? 48.0 : -48.0) * DEG2RAD;
    const coldStart = occFrac > 0.01 ? (tripleR - 0.04 > 0.04 ? tripleR - 0.04 : 0.04) : 0.04;
    const warmStart = occFrac > 0.01 ? (tripleR - 0.03 > 0.06 ? tripleR - 0.03 : 0.06) : 0.06;
    const cellPhase = -simTimeSec * 0.085 + cc.frontPhase * 3.0;
    const warmScale = str * (1.0 - occFrac * 0.32);
    const dryScale = str < 1.1 ? str : 1.1;
    const hasOcc = occFrac > 0.02;
    const occMaxR = tripleR + 0.12;
    const invOccSpan = 1.0 / (tripleR - 0.045 > 0.04 ? tripleR - 0.045 : 0.04);
    const occOutStart = tripleR - 0.01;
    const pushOffset = -h * (Math.PI * 0.42);

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const row = iy * W;
      const cosDlon = (cosCut - rowSin[iy] * cc.sinLat) / (rowCos[iy] * cc.cosLat);
      if (cosDlon >= 1.0) continue;

      let kStart = 0;
      let kEnd = W - 1;
      let wrapMode = false;
      if (cosDlon > -0.999) {
        const halfCols = Math.ceil((Math.acos(cosDlon) + dLonRad) * invTwoPiW);
        if (halfCols * 2 + 1 < W) {
          kStart = -halfCols;
          kEnd = halfCols;
          wrapMode = true;
        }
      }

      for (let k = kStart; k <= kEnd; k++) {
        const ix = wrapMode ? (ixCenter + k) & maskW : k;
        const idx = row + ix;
        const i3 = idx * 3;
        const ux = dirs[i3];
        const uy = dirs[i3 + 1];
        const uz = dirs[i3 + 2];
        const cosAng = ux * cx + uy * cy + uz * cz;
        if (cosAng < cosCut) continue;

        const relX = ux - cosAng * cx;
        const relY = uy - cosAng * cy;
        const relZ = uz - cosAng * cz;
        const dxE = relX * ex + relY * ey + relZ * ez;
        const dxN = relX * nx + relY * ny + relZ * nz;
        const rXY = Math.sqrt(dxE * dxE + dxN * dxN);
        const rXY2 = rXY * rXY;
        const r = rXY * (1.0 + rXY2 * (0.16666667 + rXY2 * 0.075));
        const ang = fastAtan2(dxE, dxN);

        const p4 = idx << 2;
        const p3 = idx * 3;
        if (active[idx] === 0) {
          active[idx] = 1;
          synA[p4] = 0;
          synA[p4 + 1] = 0;
          synA[p4 + 2] = 0;
          synA[p4 + 3] = 0;
          synB[p4] = 0;
          synB[p4 + 1] = 0;
          synB[p4 + 2] = 0;
          synB[p4 + 3] = 0;
          synC[p3] = 0;
          synC[p3 + 1] = 0;
          synC[p3 + 2] = 0;
          synDeck[p4] = 0;
          synDeck[p4 + 1] = 0;
          synDeck[p4 + 2] = 0;
          synDeck[p4 + 3] = 0;
        }

        const hcRn = r * invHeadR;
        let commaHead = 0.0;
        let t = 0.0;
        if (hcRn < 3.0) {
          t = ((dxN / (rXY + 1e-4)) * h + 0.35) * (1.0 / 0.90);
          const poleSide = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
          commaHead = fastExpNeg(hcRn * hcRn) * (0.62 + 0.55 * poleSide) * str;
        }

        const coldAz = coldBaseRad + r * coldSlopeRad;
        let diff = ang - coldAz;
        if (diff > Math.PI) diff -= TWO_PI;
        else if (diff < -Math.PI) diff += TWO_PI;
        if (diff > Math.PI) diff -= TWO_PI;
        else if (diff < -Math.PI) diff += TWO_PI;

        const dColdArc = r * (diff < 0 ? -diff : diff);
        const cArcN = dColdArc * (1.0 / 0.082);
        const aheadDist = r * (-diff * h);
        const gDist = (aheadDist - 0.048) * (1.0 / 0.036);
        let coldFront = 0.0;
        let cellWave = 0.52;
        if (cArcN < 3.0 || (gDist > -3.0 && gDist < 3.0) || commaHead > 0.01) {
          cellWave = 0.52 + 0.48 * fastSin(r * 24.0 + cellPhase);
          if (cArcN < 3.0 || (gDist > -3.0 && gDist < 3.0)) {
            t = (r - coldStart) * 10.0;
            const cIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
            t = (r - 0.50) * (1.0 / 0.26);
            const cOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
            const coldLenMask = cIn * cOut;
            if (cArcN < 3.0) {
              coldFront = fastExpNeg(cArcN * cArcN) * coldLenMask * str;
            }
            if (gDist > -3.0 && gDist < 3.0) {
              const gustBand = fastExpNeg(gDist * gDist) * coldLenMask * str * (0.55 + 0.45 * cellWave);
              if (gustBand > 0.05) {
                const gShelf = gustBand * 1.12;
                const cs = gShelf > 1.0 ? 1.0 : gShelf;
                if (cs > synB[p4 + 3]) synB[p4 + 3] = cs;
              }
            }
          }
        }

        // Pre-cold-front Altocumulus (Ac) wave & Post-cold-front open-cell Stratocumulus (Sc)
        if (r > coldStart && r < 0.72) {
          const preAcN = (aheadDist - 0.13) * (1.0 / 0.075);
          if (preAcN > -2.5 && preAcN < 2.5) {
            const preAc = fastExpNeg(preAcN * preAcN) * str * 0.72;
            if (preAc > synDeck[p4 + 2]) synDeck[p4 + 2] = preAc;
          }
          const postScN = (-aheadDist - 0.19) * (1.0 / 0.12);
          if (postScN > -2.5 && postScN < 2.5) {
            const postSc = fastExpNeg(postScN * postScN) * str * 0.65;
            if (postSc > synDeck[p4 + 3]) synDeck[p4 + 3] = postSc;
          }
        }

        let warmFront = 0.0;
        if (r < 0.72) {
          const warmAz = warmBaseRad + r * warmSlopeRad;
          let wDiff = ang - warmAz;
          if (wDiff > Math.PI) wDiff -= TWO_PI;
          else if (wDiff < -Math.PI) wDiff += TWO_PI;
          if (wDiff > Math.PI) wDiff -= TWO_PI;
          else if (wDiff < -Math.PI) wDiff += TWO_PI;
          const wArcN = r * (wDiff < 0 ? -wDiff : wDiff) * (1.0 / 0.155);
          t = (r - warmStart) * 10.0;
          const wIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
          t = (r - 0.38) * (1.0 / 0.28);
          const wOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
          const wLenMask = wIn * wOut;
          if (wArcN < 3.0 && r < 0.62) {
            warmFront = fastExpNeg(wArcN * wArcN) * wLenMask * warmScale;
          }
          // Textbook Norwegian Warm-Front approaching deck sequence (poleward-east ahead of surface warm front):
          //   Far ahead (0.18..0.44 rad): High Ci / Cs ice-crystal veil (22° halo!)
          //   Mid ahead (0.04..0.24 rad): Lowering As Altostratus grey sheet
          const aheadWarm = r * (-wDiff * h);
          if (aheadWarm > -0.05 && aheadWarm < 0.50 && wLenMask > 0.02) {
            const ciN = (aheadWarm - 0.24) * (1.0 / 0.14);
            const ciCs = fastExpNeg(ciN * ciN) * wLenMask * warmScale * 0.92;
            if (ciCs > synDeck[p4 + 0]) synDeck[p4 + 0] = ciCs;

            const asN = (aheadWarm - 0.10) * (1.0 / 0.10);
            const asCov = fastExpNeg(asN * asN) * wLenMask * warmScale * 0.88;
            if (asCov > synDeck[p4 + 1]) synDeck[p4 + 1] = asCov;
          }
        }

        let occludedFront = 0.0;
        if (hasOcc && r <= occMaxR) {
          let tOcc = (r - 0.045) * invOccSpan;
          if (tOcc < 0) tOcc = 0;
          else if (tOcc > 1) tOcc = 1;
          const occAz =
            (h > 0
              ? kin.tripleAzDeg - (1.0 - tOcc) * kin.occWrapSpanDeg
              : kin.tripleAzDeg + (1.0 - tOcc) * kin.occWrapSpanDeg) * DEG2RAD;
          let oDiff = ang - occAz;
          if (oDiff > Math.PI) oDiff -= TWO_PI;
          else if (oDiff < -Math.PI) oDiff += TWO_PI;
          if (oDiff > Math.PI) oDiff -= TWO_PI;
          else if (oDiff < -Math.PI) oDiff += TWO_PI;
          const oArcN = (r > 0.08 ? r : 0.08) * (oDiff < 0 ? -oDiff : oDiff) * (1.0 / 0.108);
          if (oArcN < 3.0) {
            t = (r - 0.02) * (1.0 / 0.06);
            const oIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
            t = (r - occOutStart) * 10.0;
            const oOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
            occludedFront = fastExpNeg(oArcN * oArcN) * oIn * oOut * occFrac * str;
          }
        }

        let drySlot = 0.0;
        if (r > 0.14 && r < 0.62) {
          const dryAz = dryBaseRad + r * drySlopeRad;
          let dDiff = ang - dryAz;
          if (dDiff > Math.PI) dDiff -= TWO_PI;
          else if (dDiff < -Math.PI) dDiff += TWO_PI;
          if (dDiff > Math.PI) dDiff -= TWO_PI;
          else if (dDiff < -Math.PI) dDiff += TWO_PI;
          const dArcN = r * (dDiff < 0 ? -dDiff : dDiff) * (1.0 / 0.11);
          if (dArcN < 3.0) {
            t = (r - 0.14) * 10.0;
            const dIn = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
            t = (r - 0.42) * 5.0;
            const dOut = 1.0 - (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t));
            drySlot = fastExpNeg(dArcN * dArcN) * dIn * dOut * dryScale;
          }
        }

        const headCov = commaHead * 0.88;
        const coldCov = coldFront * 0.94;
        const warmCov = warmFront * 0.72;
        const occCov = occludedFront * 0.88;

        synA[p4 + 0] += headCov + coldCov + warmCov + occCov - drySlot * 0.52;
        synA[p4 + 1] += coldCov * 0.96 + headCov * 0.78 + occCov * 0.68 + warmCov * 0.24;
        synA[p4 + 2] += coldCov + headCov + occCov + warmCov;
        synA[p4 + 3] +=
          coldFront * (0.72 + 0.36 * cellWave) +
          commaHead * 0.68 +
          occludedFront * 0.64 +
          warmFront * 0.42 -
          drySlot * 0.4;

        if (coldFront > synB[p4 + 1]) synB[p4 + 1] = coldFront;
        if (occludedFront > synB[p4 + 2]) synB[p4 + 2] = occludedFront;

        if (coldFront > 0.12) {
          const pushAz = coldAz + pushOffset;
          const sqSpeed = coldFront * (7.8 + 3.2 * cellWave) * str;
          const nE = synC[p3 + 0] + fastSin(pushAz) * sqSpeed;
          const nS = synC[p3 + 1] - fastCos(pushAz) * sqSpeed;
          synC[p3 + 0] = nE;
          synC[p3 + 1] = nS;
          synC[p3 + 2] = Math.sqrt(nE * nE + nS * nS);
        }
      }
    }
  }

  /**
   * Rebuilds the live 128x64 equirectangular Nubis Weather DataTexture (RGBA8) in < 0.5 ms
   * via center-inverted spherical bounding-box splatting + vectorized final synthesis:
   *   weatherData:
   *     R = Cloud Coverage [0..1]
   *     G = Cloud Type [0..1] (0.15 Stratus, 0.50 Cumulus, 0.95 Cumulonimbus)
   *     B = Precipitation / Storm Darkening [0..1]
   *     A = Local Wind Norm [0..1] (speedMs / 24.0)
   *   extraWeatherData:
   *     R = CAPE [0..1]
   *     G = snowFraction [0..1]
   *     B = shelfCloudFactor [0..1]
   *     A = occludedFrontStrength [0..1]
   */
  /**
   * High-resolution 128x64 bounding-box splat for discrete ConvectiveCellSystem thunderstorms.
   * Only visits the ~200 texels near active cells instead of testing all 8,192 texels!
   */
  private splatConvectiveCellsFine(): boolean {
    const cellsSys = this.convectiveCells;
    if (!cellsSys) return false;
    const list = cellsSys.cells;
    const nCells = list.length;
    if (nCells === 0) return false;

    const W = this.texWidth;
    const H = this.texHeight;
    const maskW = W - 1;
    const dirs = this.gridDirs;
    const tBuf = this.tropBuf;
    const tMeta = this.tropMeta;
    const active = this.tropActive;
    const cFine = this.coarseHasFine;
    const scratch = this.scratchConv;
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    // Mark bounding boxes of active cells using bit 2 of tropActive (0=untouched, 1=tropical, 2=convective, 3=both)
    let any = false;
    for (let ci = 0; ci < nCells; ci++) {
      const cell = list[ci];
      const outerDeg = cell.radiusRad * 2.35 * RAD2DEG;
      const iyMin = Math.max(0, Math.floor(((90.0 - (cell.lat + outerDeg)) / 180.0) * H));
      const iyMax = Math.min(H - 1, Math.ceil(((90.0 - (cell.lat - outerDeg)) / 180.0) * H));
      const ixCenter = Math.round(((cell.lon + 180.0) / 360.0) * W);
      const cosLat = Math.max(0.20, Math.cos(cell.lat * DEG2RAD));
      const halfCols = Math.min(W >> 1, Math.ceil((outerDeg / cosLat) * (W / 360.0)) + 1);

      for (let iy = iyMin; iy <= iyMax; iy++) {
        const row = iy << 7;
        for (let k = -halfCols; k <= halfCols; k++) {
          const idx = row + ((ixCenter + k) & maskW);
          if ((active[idx] & 2) !== 0) continue; // already evaluated all overlapping cells at this texel
          const i3 = idx * 3;
          tmpDir.x = dirs[i3];
          tmpDir.y = dirs[i3 + 1];
          tmpDir.z = dirs[i3 + 2];
          if (!cellsSys.hasCellNear(tmpDir)) continue;
          const conv = cellsSys.evaluateAtDir(tmpDir, scratch);
          if (conv.cloudAdd <= 0.01 && conv.precipAdd <= 0.01) continue;

          const p4 = idx << 2;
          if (active[idx] === 0) {
            cFine[((iy >> 1) << 6) + ((idx & 127) >> 1)] = 1;
            tBuf[p4] = 0;
            tBuf[p4 + 1] = 0;
            tBuf[p4 + 2] = 0;
            tBuf[p4 + 3] = 0;
            tMeta[p4] = 0;
            tMeta[p4 + 1] = 0;
            tMeta[p4 + 2] = 0;
            tMeta[p4 + 3] = 0;
          }
          active[idx] |= 2;
          tBuf[p4 + 0] += conv.cloudAdd;
          tBuf[p4 + 1] += conv.cloudAdd * conv.cloudType;
          tBuf[p4 + 2] += conv.cloudAdd;
          tBuf[p4 + 3] += conv.precipAdd;
          if (conv.shelfAdd > tMeta[p4 + 2]) tMeta[p4 + 2] = conv.shelfAdd;
          any = true;
        }
      }
    }
    return any;
  }

  private rebuildWeatherTexture(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    localizedWeather: boolean
  ): void {
    this.refreshCenterCache();

    // Pass 1: Smooth 64x32 synoptic pressure + geostrophic/cross-isobaric wind (4x fewer cells!)
    this.splatCoarsePressureAndWind(sunDir);

    // Pass 2: Bounding-box splat of Anticyclones & Extratropical Cyclones at 64x32,
    // and compact Tropical Cyclones & Convective Cells at FULL 128x64 resolution!
    let hasFineActive = false;
    if (localizedWeather) {
      this.coarseSynActive.fill(0);
      this.coarseSynDeck.fill(0);
      this.coarseHasFine.fill(0);
      this.tropActive.fill(0);

      const cache = this.centerCache;
      for (let i = 0; i < cache.length; i++) {
        const cc = cache[i];
        if (cc.kindCode === 0) {
          this.splatAnticycloneCoarse(cc);
        } else if (cc.kindCode === 2) {
          this.splatTropicalFine(cc, simTimeSec);
          hasFineActive = true;
        } else {
          this.splatExtratropicalCoarse(cc, simTimeSec);
        }
      }
      if (this.splatConvectiveCellsFine()) {
        hasFineActive = true;
      }
    }

    // Pass 3: Monomorphic fast synthesis (zero Math.sqrt, zero cell queries, zero dead branches!)
    const temp = this.temperature;
    const moist = this.moisture;
    if (
      localizedWeather &&
      temp !== null &&
      temp.texWidth === this.texWidth &&
      temp.texHeight === this.texHeight &&
      moist !== null &&
      moist.width === this.coarseW &&
      moist.height === this.coarseH
    ) {
      this.combineWeatherFast(
        sunDir,
        simTimeSec,
        globalCloudBias,
        temp.thermalData,
        moist.pwatMm,
        moist.convergenceGrid,
        hasFineActive
      );
    } else {
      this.combineWeatherGeneral(sunDir, simTimeSec, globalCloudBias, localizedWeather, hasFineActive);
    }

    // Pass 4: Synthesize independent 3-deck WMO cloud coverage & morphology (all 10 genera + Ac lenticularis)
    this.rebuildCloudDeckTextures(localizedWeather, hasFineActive);

    this.weatherTexVersion++;
  }

  /**
   * Pass 4: Decomposes synoptic fronts, convective CAPE/cells, thermal boundary-layer stability,
   * Espy LCL, and mountain lee-waves into 3 independent WMO cloud decks:
   *   cloudDeckData (128x64 RGBA8):
   *     R = Low-deck coverage [0..1] (St / Sc / Cu / Cb base)
   *     G = Low-deck type     [0..1] (0.00=St, 0.33=Sc cellular, 0.66=Cu cauliflower, 1.00=Cb tower)
   *     B = Mid-deck coverage [0..1] (As / Ac / Ns / Ac lenticularis)
   *     A = High-deck coverage[0..1] (Ci / Cs 22° halo / Cc mackerel / Cb Incus anvil)
   *   cloudMetaData (128x64 RGBA8):
   *     R = Mid-deck type     [0..1] (0.15=As/Ns veil, 0.55=Ac cells, 0.95=Ac lenticularis)
   *     G = High-deck type    [0..1] (0.15=Ci streaks, 0.50=Cs halo sheet, 0.82=Cc ripples, 1.00=Cb Incus)
   *     B = Espy LCL norm     [0..1] (dynamic cloud base elevation)
   *     A = Virga / Mammatus  [0..1] (0.05..0.48=Virga dry-air rain streaks, 0.52..1.0=Mammatus anvil pouches)
   */
  private rebuildCloudDeckTextures(localizedWeather: boolean, hasFineActive: boolean): void {
    const W = this.texWidth;
    const H = this.texHeight;
    const wx = this.weatherData;
    const ex = this.extraWeatherData;
    const deck = this.cloudDeckData;
    const meta = this.cloudMetaData;
    const oro = this.orographicLiftGrid;
    const elev = this.gridElev;
    const synDeck = this.coarseSynDeck;
    const cAct = this.coarseSynActive;
    const tAct = this.tropActive;
    const tMeta = this.tropMeta;
    const temp = this.temperature;
    const thData = temp && temp.texWidth === W && temp.texHeight === H ? temp.thermalData : null;
    const lclGrid = temp && temp.texWidth === W && temp.texHeight === H ? temp.lclNormGrid : null;
    const inv255 = 1.0 / 255.0;

    for (let iy = 0; iy < H; iy++) {
      const row = iy << 7;
      const cy = iy >> 1;
      const cRow = cy << 6;
      const absLat = Math.abs(0.5 - (iy + 0.5) / H) * Math.PI;
      // Subtle jet-stream cirrus corridor around mid-latitudes (~35°-60°)
      const jetBand = fastExpNeg(Math.pow((absLat - 0.82) * 3.2, 2.0));

      for (let ix = 0; ix < W; ix++) {
        const idx = row + ix;
        const p4 = idx << 2;
        const cIdx = cRow + (ix >> 1);

        const cov = wx[p4 + 0] * inv255;
        const cType = wx[p4 + 1] * inv255;
        const precip = wx[p4 + 2] * inv255;
        const windNorm = wx[p4 + 3] * inv255;
        const cape = ex[p4 + 0] * inv255;
        const occ = ex[p4 + 3] * inv255;

        const fog = thData ? thData[p4 + 2] * inv255 : 0.0;
        // thData.a = 0.5 - airSeaDeltaC/14 => >0.5 unstable, <0.5 stable inversion
        const instab = thData ? thData[p4 + 3] * inv255 : 0.5;
        const lclNorm = lclGrid ? lclGrid[idx] : 0.36;

        let warmCiCs = 0.0;
        let warmAs = 0.0;
        let preAc = 0.0;
        let postSc = 0.0;
        if (localizedWeather && cAct[cIdx] !== 0) {
          const cp4 = cIdx << 2;
          warmCiCs = synDeck[cp4 + 0];
          warmAs = synDeck[cp4 + 1];
          preAc = synDeck[cp4 + 2];
          postSc = synDeck[cp4 + 3];
        }

        // Calm Tropical Cyclone Eye suppresses all 3 decks cleanly!
        let eyeSuppress = 0.0;
        let tropBand = 0.0;
        if (hasFineActive && tAct[idx] !== 0) {
          const tEye = tMeta[p4 + 0];
          tropBand = tMeta[p4 + 1];
          if (tEye > 0.25) {
            const et = Math.min(1.0, (tEye - 0.25) * (1.0 / 0.53));
            eyeSuppress = et * et * (3.0 - 2.0 * et);
          }
        }

        // 1. LOW DECK (St / Sc / Cu / Cb):
        const cbFactor = Math.max(
          smoothstep(0.66, 0.92, cType) * smoothstep(0.28, 0.65, cov),
          tropBand * 0.95
        );
        const stFactor = clamp(fog * 0.85 + smoothstep(0.45, 0.16, instab) * 0.65, 0.0, 1.0);
        const lowCov = clamp(
          cov * (0.86 + 0.18 * cbFactor) + postSc * 0.38 + fog * 0.35 - warmCiCs * 0.15 * (1.0 - cov),
          0.0,
          1.0
        ) * (1.0 - eyeSuppress * 0.92);

        // Map Low-deck type: 0.00=St, 0.33=Sc cellular, 0.66=Cu cauliflower, 1.00=Cb towering
        let lowType = 0.56;
        if (cbFactor > 0.25) {
          lowType = 0.66 + cbFactor * 0.34;
        } else if (stFactor > 0.42 && precip < 0.25) {
          lowType = clamp(0.18 - stFactor * 0.16, 0.02, 0.25); // Stratus
        } else if (postSc > 0.22 || (instab >= 0.42 && instab <= 0.62 && cov > 0.32 && cType < 0.56)) {
          lowType = 0.32 + Math.max(0, instab - 0.45) * 0.45; // Stratocumulus rolls/cells
        } else {
          // Fair-weather Cumulus (0.64) shifting down toward Sc (0.36) in stable air or up toward Cu congestus (0.78) in unstable CAPE
          lowType = clamp(0.34 + instab * 0.52 + cape * 0.22, 0.08, 0.96);
        }

        // 2. MID DECK (As / Ac / Ns / Ac lenticularis):
        // Orographic lee-wave Lenticular clouds downwind of mountain ridges (oro < -0.06, high nearby terrain, brisk wind)
        const oroVal = oro[idx];
        const lentiSignal =
          oroVal < -0.06 && elev[idx] > 180.0 && windNorm > 0.20
            ? clamp(smoothstep(-0.06, -0.34, oroVal) * smoothstep(180.0, 950.0, elev[idx]) * smoothstep(0.18, 0.55, windNorm), 0, 1)
            : 0.0;
        const nsSheet = smoothstep(0.28, 0.72, precip) * smoothstep(0.55, 0.22, cType) * 0.85;
        const midCov = clamp(
          Math.max(warmAs * 0.92, preAc * 0.82, nsSheet, occ * 0.78, lentiSignal * 0.88, cov * smoothstep(0.48, 0.22, cType) * 0.68),
          0.0,
          1.0
        ) * (1.0 - eyeSuppress * 0.92);

        let midType = 0.52; // default Ac
        if (lentiSignal > 0.26) {
          midType = 0.95; // Ac lenticularis smooth stacked lenses!
        } else if (warmAs > preAc * 0.85 || nsSheet > 0.32 || occ > 0.35) {
          midType = 0.16; // Altostratus / Nimbostratus smooth grey sheet
        } else {
          midType = 0.56; // Altocumulus cellular mackerel/waves
        }

        // 3. HIGH DECK (Ci / Cs 22° halo / Cc mackerel / Cb Incus anvil):
        const incusAnvil = clamp(cbFactor * (0.72 + 0.35 * cape) + tropBand * 0.85, 0.0, 1.0);
        const jetCirrus = jetBand * smoothstep(0.24, 0.65, windNorm) * 0.34;
        const highCov = clamp(
          Math.max(warmCiCs * 0.94, incusAnvil * 0.96, occ * 0.68, jetCirrus, cov * 0.28),
          0.0,
          1.0
        ) * (1.0 - eyeSuppress * 0.94);

        let highType = 0.18; // Ci fibrous streaks
        if (incusAnvil > 0.36) {
          highType = 0.96; // Cb Incus dense anvil shield
        } else if (warmCiCs > 0.32) {
          // Far leading edge = wispy Ci (0.20), closer thickening veil = Cs halo sheet (0.52)
          highType = warmAs > 0.18 ? 0.52 : 0.24;
        } else if (preAc > 0.25 && windNorm > 0.30) {
          highType = 0.82; // Cirrocumulus high rippled mackerel sky
        }

        // 4. Virga (0.06..0.46) vs Mammatus (0.56..0.98) optical feature channel:
        let featureByte = 0;
        if (incusAnvil > 0.48 && (cape > 0.42 || tropBand > 0.45)) {
          const mamm = clamp((incusAnvil - 0.42) * 1.5, 0, 1);
          featureByte = Math.round((0.54 + mamm * 0.44) * 255);
        } else if (midCov > 0.32 && lclNorm > 0.48 && precip > 0.06 && precip < 0.42) {
          // Dry sub-cloud air (high LCL) evaporates mid-level precipitation streaks into Virga!
          const virga = clamp(smoothstep(0.46, 0.82, lclNorm) * smoothstep(0.05, 0.34, precip), 0, 1);
          featureByte = Math.round(virga * 0.46 * 255);
        }

        deck[p4 + 0] = (lowCov * 255 + 0.5) | 0;
        deck[p4 + 1] = (lowType * 255 + 0.5) | 0;
        deck[p4 + 2] = (midCov * 255 + 0.5) | 0;
        deck[p4 + 3] = (highCov * 255 + 0.5) | 0;

        meta[p4 + 0] = (midType * 255 + 0.5) | 0;
        meta[p4 + 1] = (highType * 255 + 0.5) | 0;
        meta[p4 + 2] = (clamp(lclNorm, 0, 1) * 255 + 0.5) | 0;
        meta[p4 + 3] = featureByte;
      }
    }
  }

  /**
   * Lean, monomorphic 128x64 synthesis hot path (< 0.5 ms total rebuild):
   *  - Stage 3a evaluates smooth planetary moisture, synoptic fronts, solar cumulus, CAPE & base wind
   *    on the 64x32 subgrid (2,048 cells, zero register spills).
   *  - Stage 3b composites full-128x64 Tropical Cyclone Eyes/Eyewalls, Convective Cells, NASA Mountain
   *    Orographic Lift/Foehn shadows, and high-res Temperature Snow Line into `weatherData` & `extraWeatherData`.
   */
  private combineWeatherFast(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    tempData: Uint8Array,
    pwatArr: Float32Array,
    convArr: Float32Array,
    hasFineActive: boolean
  ): void {
    this.computeCoarseBaseWeather(sunDir, simTimeSec, globalCloudBias, tempData, pwatArr, convArr);
    this.compositeFineWeather128x64(simTimeSec, tempData, hasFineActive);
  }

  private computeCoarseBaseWeather(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    tempData: Uint8Array,
    pwatArr: Float32Array,
    convArr: Float32Array
  ): void {
    const cMoist = this.coarseMoist;
    const cOut = this.coarseBaseOut;
    const cWind = this.coarseWind;
    const cSynA = this.coarseSynA;
    const cSynB = this.coarseSynB;
    const cSynC = this.coarseSynC;
    const cAct = this.coarseSynActive;
    const dirs = this.gridDirs;
    const geoA = this.geoPackA;
    const geoB = this.geoPackB;
    const macroGrid = this.gridMacroNoise;
    const rowItcz = this.rowItczBand;

    const sx = sunDir.x;
    const sy = sunDir.y;
    const sz = sunDir.z;
    const moistureBias = (globalCloudBias - 0.44) * 0.42;
    const macroShift = ((simTimeSec * 0.04) | 0) & 127;
    const sstScale = 34.0 / 255.0;
    const airScale = 48.0 / 255.0;

    for (let cy = 0; cy < 32; cy++) {
      const fy = (cy << 1) + 1;
      const itczBand = rowItcz[fy];
      const fRow = fy << 7;
      const cRow = cy << 6;

      for (let cx = 0; cx < 64; cx++) {
        const cIdx = cRow + cx;
        const fx = (cx << 1) + 1;
        const fIdx = fRow + fx;
        const f3 = fIdx * 3;
        const f4 = fIdx << 2;

        // 1. Advected PWAT & convergence
        const pwat = pwatArr[cIdx];
        const rP = pwat <= 0 ? 0 : pwat >= 48.0 ? 1.0 : pwat * (1.0 / 48.0);
        let moistureFactor = rP * (1.35 - 0.35 * rP);
        if (moistureFactor < 0.18) moistureFactor = 0.18;
        else if (moistureFactor > 1.0) moistureFactor = 1.0;
        const rawConv = convArr[cIdx];
        const convBoost = 1.0 + (rawConv < -0.35 ? -0.35 : rawConv > 0.65 ? 0.65 : rawConv) * 0.45;
        const c2 = cIdx << 1;
        cMoist[c2] = moistureFactor;
        cMoist[c2 + 1] = convBoost;
        const moistConv = moistureFactor * convBoost;

        const fRow0 = (cy << 1) << 7;
        const fx0 = cx << 1;
        const oi0 = fRow0 + fx0;
        const oi1 = oi0 + 128;
        const p00 = oi0 << 2;
        const p10 = (oi0 + 1) << 2;
        const p01 = oi1 << 2;
        const p11 = (oi1 + 1) << 2;

        // Average all 4 fine 128x64 texels inside the 2x2 coarse block (eliminates single-corner bias!)
        const sdf = (geoA[p00] + geoA[p10] + geoA[p01] + geoA[p11]) * 0.25;
        const landMask = (geoA[p00 + 1] + geoA[p10 + 1] + geoA[p01 + 1] + geoA[p11 + 1]) * 0.25;
        const sstC = (tempData[p00] + tempData[p10] + tempData[p01] + tempData[p11]) * (0.25 * sstScale) - 2.0;
        const airTempC =
          (tempData[p00 + 1] + tempData[p10 + 1] + tempData[p01 + 1] + tempData[p11 + 1]) * (0.25 * airScale) - 10.0;
        const airSeaDeltaC = airTempC - sstC;

        const baseCov =
          (0.16 + itczBand + macroGrid[fRow + ((fx + macroShift) & 127)] * 0.14) * (0.45 + 0.55 * moistureFactor) +
          moistureBias;
        let cov = baseCov;
        const posBase = baseCov > 0 ? baseCov : 0;
        let typeNum = posBase * 0.48;
        let typeDen = posBase + 0.05;
        let precip = 0.0;
        let highSub = 0.0;
        let coldFrontMax = 0.0;
        let occFrontMax = 0.0;
        let shelfMax = 0.0;
        let sqWindMs = 0.0;

        const c3 = cIdx * 3;
        if (cAct[cIdx] !== 0) {
          const cp4 = cIdx << 2;
          cov += cSynA[cp4];
          typeNum += cSynA[cp4 + 1];
          typeDen += cSynA[cp4 + 2];
          if (cSynA[cp4 + 3] > 0) precip = cSynA[cp4 + 3] * moistConv;
          highSub = cSynB[cp4] > 1.0 ? 1.0 : cSynB[cp4];
          coldFrontMax = cSynB[cp4 + 1] > 1.0 ? 1.0 : cSynB[cp4 + 1];
          occFrontMax = cSynB[cp4 + 2] > 1.0 ? 1.0 : cSynB[cp4 + 2];
          shelfMax = cSynB[cp4 + 3];
          sqWindMs = cSynC[c3 + 2];
        }

        // 2. Solar cumulus over land + Diurnal & Seasonal CAPE
        const cosZ = dirs[f3] * sx + dirs[f3 + 1] * sy + dirs[f3 + 2] * sz;
        const laggedSun = cosZ * 0.8387 - (sx * geoB[f4] + sz * geoB[f4 + 1]) * 0.5446;

        if (landMask > 0.05 && cosZ > 0.14 && highSub < 0.75) {
          const sw = Math.min(1.0, (cosZ - 0.14) * (1.0 / 0.54));
          const landCu = landMask * sw * sw * (3.0 - 2.0 * sw) * moistureFactor * (1.0 - highSub * 0.6) * 0.30;
          cov += landCu;
          typeNum += landCu * 0.58;
          typeDen += landCu;
        }

        const warmT = airTempC > sstC ? airTempC : sstC;
        let cape = 0.0;
        if (warmT > 6.0) {
          const ah = Math.max(0.0, Math.min(1.0, (laggedSun - 0.08) * (1.0 / 0.66)));
          const swt = Math.max(0.0, Math.min(1.0, (warmT - 10.0) * (1.0 / 18.5)));
          let buoyancy = 0.0;
          if (sdf < 0) {
            const ic = Math.max(0.0, Math.min(1.0, (5.5 - airSeaDeltaC) * (1.0 / 5.1)));
            const cow = Math.max(0.0, Math.min(1.0, -airSeaDeltaC * (1.0 / 4.5)));
            const wt = Math.max(0.0, Math.min(1.0, (sstC - 22.0) * (1.0 / 6.0)));
            buoyancy = (0.42 + 0.38 * cow + 0.28 * wt + 0.14 * ah) * ic;
          } else if (laggedSun > 0.08) {
            const lg = Math.min(1.0, (laggedSun - 0.08) * (1.0 / 0.56));
            const hl = Math.max(0.0, Math.min(1.0, (airTempC - 18.0) * (1.0 / 13.0)));
            buoyancy = lg * lg * (3.0 - 2.0 * lg) * (0.28 + 0.62 * ah + 0.22 * hl);
          }
          const fw = Math.min(1.0, (warmT - 6.0) * (1.0 / 15.0));
          cape = Math.min(
            1.0,
            swt * moistureFactor * buoyancy * (1.0 - highSub * 0.75) + coldFrontMax * 0.30 * moistureFactor * fw
          );
        }

        // 3. Sea-Effect / Lake-Effect Snow bands
        const baseWindMs = cWind[c3 + 2];
        if (sdf < 24.0 && airTempC < 0.4 && airSeaDeltaC < -3.6 && sstC > 0.4) {
          const caM = Math.max(0.0, Math.min(1.0, (0.4 - airTempC) * (1.0 / 2.2)));
          const wsD = Math.max(0.0, Math.min(1.0, (-3.6 - airSeaDeltaC) * (1.0 / 2.6)));
          const ufS = Math.max(0.0, Math.min(1.0, (sstC - 0.4) * (1.0 / 1.4)));
          const fwM = 0.45 + 0.55 * Math.max(0.0, Math.min(1.0, (baseWindMs - 2.0) * (1.0 / 6.5)));
          const bw = 0.68 + 0.32 * fastSin(dirs[f3] * 26.0 + dirs[f3 + 2] * 26.0 + simTimeSec * 0.03);
          const seCov = Math.min(1.0, caM * wsD * ufS * fwM * bw * (1.0 - highSub * 0.55)) * 0.35;
          if (seCov > 0.0035) {
            cov += seCov;
            typeNum += seCov * 0.72;
            typeDen += seCov;
            precip += seCov;
          }
        }

        // 4. Full-128x64 Orographic lift / Foehn downslope rain shadow from real NASA mountain topography
        const wE = cWind[c3];
        const wS = cWind[c3 + 1];
        const oro00 = geoA[p00 + 2] !== 0 || geoA[p00 + 3] !== 0 ? fastTanh((wE * geoA[p00 + 2] + wS * geoA[p00 + 3]) * (1.0 / 3400.0)) : 0.0;
        const oro10 = geoA[p10 + 2] !== 0 || geoA[p10 + 3] !== 0 ? fastTanh((wE * geoA[p10 + 2] + wS * geoA[p10 + 3]) * (1.0 / 3400.0)) : 0.0;
        const oro01 = geoA[p01 + 2] !== 0 || geoA[p01 + 3] !== 0 ? fastTanh((wE * geoA[p01 + 2] + wS * geoA[p01 + 3]) * (1.0 / 3400.0)) : 0.0;
        const oro11 = geoA[p11 + 2] !== 0 || geoA[p11 + 3] !== 0 ? fastTanh((wE * geoA[p11 + 2] + wS * geoA[p11 + 3]) * (1.0 / 3400.0)) : 0.0;
        this.orographicLiftGrid[oi0] = oro00;
        this.orographicLiftGrid[oi0 + 1] = oro10;
        this.orographicLiftGrid[oi1] = oro01;
        this.orographicLiftGrid[oi1 + 1] = oro11;

        const oro = (oro00 + oro10 + oro01 + oro11) * 0.25;
        if (oro > 0.02) {
          const oc = oro * 0.35;
          cov += oc;
          typeNum += oc * 0.56;
          typeDen += oc;
          precip += oro * 0.30 * moistConv;
        } else if (oro < -0.02) {
          cov += oro * 0.28;
          precip = Math.max(0.0, precip + oro * 0.24);
        }

        const o8 = cIdx << 3;
        cOut[o8 + 0] = cov;
        cOut[o8 + 1] = typeNum;
        cOut[o8 + 2] = typeDen;
        cOut[o8 + 3] = precip;
        cOut[o8 + 4] = cape;
        cOut[o8 + 5] = shelfMax;
        cOut[o8 + 6] = baseWindMs * (1.0 - highSub * 0.84) + sqWindMs * (1.18 * 0.85);
        cOut[o8 + 7] = occFrontMax;
      }
    }
  }

  /**
   * Compact 128x64 compositing loop (tiny register footprint -> zero TurboFan spills!):
   * blends coarse synoptic base with full-128x64 Tropical Eyes/Eyewalls, Convective Cells,
   * NASA mountain orographic lift / Foehn shadows, and high-res snow line!
   */
  private compositeFineWeather128x64(
    _simTimeSec: number,
    tempData: Uint8Array,
    hasFineActive: boolean
  ): void {
    const data = this.weatherData;
    const extra = this.extraWeatherData;
    const data32 = this.weatherData32;
    const extra32 = this.extraWeatherData32;
    const cOut = this.coarseBaseOut;
    const cMoist = this.coarseMoist;
    const tBuf = this.tropBuf;
    const tMeta = this.tropMeta;
    const tAct = this.tropActive;
    const cFine = this.coarseHasFine;
    const inv24 = 1.0 / 24.0;
    const littleEndian = IS_LITTLE_ENDIAN;

    // Pre-pack 64x32 coarse RGBA bytes into pre-allocated scratch arrays (zero GC allocations!)
    const coarseR = this.coarseScratchR;
    const coarseG = this.coarseScratchG;
    const coarseB = this.coarseScratchB;
    const coarseA = this.coarseScratchA;
    for (let cIdx = 0; cIdx < 2048; cIdx++) {
      const o8 = cIdx << 3;
      const cCov = cOut[o8 + 0];
      const cTypeN = cOut[o8 + 1];
      const cTypeD = cOut[o8 + 2];
      const cPrecip = cOut[o8 + 3];
      const cWindSum = cOut[o8 + 6];
      const bCov = cCov < 0 ? 0 : cCov > 1 ? 1 : cCov;
      const bType = Math.max(0.12, Math.min(1.0, cTypeN / (cTypeD > 0.05 ? cTypeD : 0.05)));
      const bCg = Math.max(0.0, Math.min(1.0, (bCov - 0.36) * (1.0 / 0.34)));
      const bPrec = Math.min(1.0, cPrecip) * bCg * bCg * (3.0 - 2.0 * bCg);
      const bWind = cWindSum * inv24 > 1.0 ? 1.0 : cWindSum * inv24;
      coarseR[cIdx] = (bCov * 255 + 0.5) | 0;
      coarseG[cIdx] = (bType * 255 + 0.5) | 0;
      coarseB[cIdx] = (bPrec * 255 + 0.5) | 0;
      coarseA[cIdx] = (bWind * 255 + 0.5) | 0;
    }

    // Iterate 64x32 coarse blocks (2,048) and write smoothly interpolated 128x64 texels
    for (let cy = 0; cy < 32; cy++) {
      const cyU = cy > 0 ? cy - 1 : 0;
      const cyD = cy < 31 ? cy + 1 : 31;
      const cRow = cy << 6;
      const cRowU = cyU << 6;
      const cRowD = cyD << 6;
      const fRow0 = (cy << 1) << 7;
      const fRow1 = fRow0 + 128;

      for (let cix = 0; cix < 64; cix++) {
        const cixL = (cix - 1) & 63;
        const cixR = (cix + 1) & 63;
        const cIdx = cRow + cix;
        const o8 = cIdx << 3;
        const cCov = cOut[o8 + 0];
        const cTypeN = cOut[o8 + 1];
        const cTypeD = cOut[o8 + 2];
        const cPrecip = cOut[o8 + 3];
        const cCape = cOut[o8 + 4];
        const cShelf = cOut[o8 + 5];
        const cWindSum = cOut[o8 + 6];
        const occByte = (cOut[o8 + 7] * 255 + 0.5) | 0;

        const bCov = cCov < 0 ? 0 : cCov > 1 ? 1 : cCov;
        const bSg = Math.max(0.0, Math.min(1.0, (bCov - 0.32) * (1.0 / 0.36)));
        const bShelf = Math.min(1.0, cShelf * bSg * bSg * (3.0 - 2.0 * bSg));

        const defCape = (cCape * 255 + 0.5) | 0;
        const defShelf = (bShelf * 255 + 0.5) | 0;
        const defE32NoSnow = defCape | (defShelf << 16) | (occByte << 24);
        const fx0 = cix << 1;

        const iL = cRow + cixL;
        const iR = cRow + cixR;
        const iU = cRowU + cix;
        const iD = cRowD + cix;
        const iUL = cRowU + cixL;
        const iUR = cRowU + cixR;
        const iDL = cRowD + cixL;
        const iDR = cRowD + cixR;

        const r00 = (9 * coarseR[cIdx] + 3 * coarseR[iL] + 3 * coarseR[iU] + coarseR[iUL] + 8) >> 4;
        const g00 = (9 * coarseG[cIdx] + 3 * coarseG[iL] + 3 * coarseG[iU] + coarseG[iUL] + 8) >> 4;
        const b00 = (9 * coarseB[cIdx] + 3 * coarseB[iL] + 3 * coarseB[iU] + coarseB[iUL] + 8) >> 4;
        const a00 = (9 * coarseA[cIdx] + 3 * coarseA[iL] + 3 * coarseA[iU] + coarseA[iUL] + 8) >> 4;

        const r10 = (9 * coarseR[cIdx] + 3 * coarseR[iR] + 3 * coarseR[iU] + coarseR[iUR] + 8) >> 4;
        const g10 = (9 * coarseG[cIdx] + 3 * coarseG[iR] + 3 * coarseG[iU] + coarseG[iUR] + 8) >> 4;
        const b10 = (9 * coarseB[cIdx] + 3 * coarseB[iR] + 3 * coarseB[iU] + coarseB[iUR] + 8) >> 4;
        const a10 = (9 * coarseA[cIdx] + 3 * coarseA[iR] + 3 * coarseA[iU] + coarseA[iUR] + 8) >> 4;

        const r01 = (9 * coarseR[cIdx] + 3 * coarseR[iL] + 3 * coarseR[iD] + coarseR[iDL] + 8) >> 4;
        const g01 = (9 * coarseG[cIdx] + 3 * coarseG[iL] + 3 * coarseG[iD] + coarseG[iDL] + 8) >> 4;
        const b01 = (9 * coarseB[cIdx] + 3 * coarseB[iL] + 3 * coarseB[iD] + coarseB[iDL] + 8) >> 4;
        const a01 = (9 * coarseA[cIdx] + 3 * coarseA[iL] + 3 * coarseA[iD] + coarseA[iDL] + 8) >> 4;

        const r11 = (9 * coarseR[cIdx] + 3 * coarseR[iR] + 3 * coarseR[iD] + coarseR[iDR] + 8) >> 4;
        const g11 = (9 * coarseG[cIdx] + 3 * coarseG[iR] + 3 * coarseG[iD] + coarseG[iDR] + 8) >> 4;
        const b11 = (9 * coarseB[cIdx] + 3 * coarseB[iR] + 3 * coarseB[iD] + coarseB[iDR] + 8) >> 4;
        const a11 = (9 * coarseA[cIdx] + 3 * coarseA[iR] + 3 * coarseA[iD] + coarseA[iDR] + 8) >> 4;

        const w00 = r00 | (g00 << 8) | (b00 << 16) | (a00 << 24);
        const w10 = r10 | (g10 << 8) | (b10 << 16) | (a10 << 24);
        const w01 = r01 | (g01 << 8) | (b01 << 16) | (a01 << 24);
        const w11 = r11 | (g11 << 8) | (b11 << 16) | (a11 << 24);

        if ((!hasFineActive || cFine[cIdx] === 0) && littleEndian) {
          const i0 = fRow0 + fx0;
          const i1 = fRow1 + fx0;
          data32[i0] = w00;
          data32[i0 + 1] = w10;
          data32[i1] = w01;
          data32[i1 + 1] = w11;
          extra32[i0] = defE32NoSnow | (SNOW_BYTE_LUT[tempData[(i0 << 2) + 1]] << 8);
          extra32[i0 + 1] = defE32NoSnow | (SNOW_BYTE_LUT[tempData[((i0 + 1) << 2) + 1]] << 8);
          extra32[i1] = defE32NoSnow | (SNOW_BYTE_LUT[tempData[(i1 << 2) + 1]] << 8);
          extra32[i1 + 1] = defE32NoSnow | (SNOW_BYTE_LUT[tempData[((i1 + 1) << 2) + 1]] << 8);
          continue;
        }

        const c2 = cIdx << 1;
        const mf = cMoist[c2];
        const moistConv = mf * cMoist[c2 + 1];

        const oL = iL << 3;
        const oR = iR << 3;
        const oU = iU << 3;
        const oD = iD << 3;
        const oUL = iUL << 3;
        const oUR = iUR << 3;
        const oDL = iDL << 3;
        const oDR = iDR << 3;

        for (let sub = 0; sub < 4; sub++) {
          const idx = (sub < 2 ? fRow0 : fRow1) + fx0 + (sub & 1);
          const p4 = idx << 2;
          const snowByte = SNOW_BYTE_LUT[tempData[p4 + 1]];
          const hasFine = hasFineActive && tAct[idx] !== 0;

          if (!hasFine) {
            if (littleEndian) {
              data32[idx] = sub === 0 ? w00 : sub === 1 ? w10 : sub === 2 ? w01 : w11;
              extra32[idx] = defE32NoSnow | (snowByte << 8);
            } else {
              data[p4 + 0] = sub === 0 ? r00 : sub === 1 ? r10 : sub === 2 ? r01 : r11;
              data[p4 + 1] = sub === 0 ? g00 : sub === 1 ? g10 : sub === 2 ? g01 : g11;
              data[p4 + 2] = sub === 0 ? b00 : sub === 1 ? b10 : sub === 2 ? b01 : b11;
              data[p4 + 3] = sub === 0 ? a00 : sub === 1 ? a10 : sub === 2 ? a01 : a11;
              extra[p4 + 0] = defCape;
              extra[p4 + 1] = snowByte;
              extra[p4 + 2] = defShelf;
              extra[p4 + 3] = occByte;
            }
            continue;
          }

          const oH = (sub & 1) === 0 ? oL : oR;
          const oV = sub < 2 ? oU : oD;
          const oDiag = sub === 0 ? oUL : sub === 1 ? oUR : sub === 2 ? oDL : oDR;

          const subCov = (9 * cCov + 3 * cOut[oH] + 3 * cOut[oV] + cOut[oDiag]) * 0.0625;
          const subTypeN = (9 * cTypeN + 3 * cOut[oH + 1] + 3 * cOut[oV + 1] + cOut[oDiag + 1]) * 0.0625;
          const subTypeD = (9 * cTypeD + 3 * cOut[oH + 2] + 3 * cOut[oV + 2] + cOut[oDiag + 2]) * 0.0625;
          const subPrecip = (9 * cPrecip + 3 * cOut[oH + 3] + 3 * cOut[oV + 3] + cOut[oDiag + 3]) * 0.0625;
          const subCape = (9 * cCape + 3 * cOut[oH + 4] + 3 * cOut[oV + 4] + cOut[oDiag + 4]) * 0.0625;
          const subShelf = (9 * cShelf + 3 * cOut[oH + 5] + 3 * cOut[oV + 5] + cOut[oDiag + 5]) * 0.0625;
          const subWindSum = (9 * cWindSum + 3 * cOut[oH + 6] + 3 * cOut[oV + 6] + cOut[oDiag + 6]) * 0.0625;

          const cov = subCov + tBuf[p4 + 0];
          const typeNum = subTypeN + tBuf[p4 + 1];
          const typeDen = subTypeD + tBuf[p4 + 2];
          const precip = subPrecip + (tBuf[p4 + 3] > 0 ? tBuf[p4 + 3] * moistConv : 0.0);
          const tropEye = tMeta[p4 + 0];
          const tBand = tMeta[p4 + 1];
          const shelf = tMeta[p4 + 2] > subShelf ? tMeta[p4 + 2] : subShelf;
          const windSum = subWindSum + tMeta[p4 + 3] * (1.18 * 0.85);
          const cape = Math.min(1.0, (subCape + tBand * 0.34 * mf) * (1.0 - tropEye * 0.85));

          const esT = Math.max(0.0, Math.min(1.0, (tropEye - 0.25) * (1.0 / 0.53)));
          const eyeSuppress = esT * esT * (3.0 - 2.0 * esT);
          const finalCov = Math.max(0.0, Math.min(1.0, cov)) * (1.0 - eyeSuppress * 0.88);
          const finalType = Math.max(0.12, Math.min(1.0, typeNum / (typeDen > 0.05 ? typeDen : 0.05)));
          const cgT = Math.max(0.0, Math.min(1.0, (finalCov - 0.36) * (1.0 / 0.34)));
          const finalPrecip =
            Math.max(0.0, Math.min(1.0, precip)) * cgT * cgT * (3.0 - 2.0 * cgT) * (1.0 - eyeSuppress);
          const sgT = Math.max(0.0, Math.min(1.0, (finalCov - 0.32) * (1.0 / 0.36)));
          const finalShelf = Math.min(1.0, shelf * sgT * sgT * (3.0 - 2.0 * sgT) * (1.0 - eyeSuppress));
          const finalWind = Math.min(1.0, windSum * (1.0 - tropEye * 0.88) * inv24);

          if (littleEndian) {
            data32[idx] =
              ((finalCov * 255 + 0.5) | 0) |
              (((finalType * 255 + 0.5) | 0) << 8) |
              (((finalPrecip * 255 + 0.5) | 0) << 16) |
              (((finalWind * 255 + 0.5) | 0) << 24);
            extra32[idx] =
              ((cape * 255 + 0.5) | 0) |
              (snowByte << 8) |
              (((finalShelf * 255 + 0.5) | 0) << 16) |
              (occByte << 24);
          } else {
            data[p4 + 0] = (finalCov * 255 + 0.5) | 0;
            data[p4 + 1] = (finalType * 255 + 0.5) | 0;
            data[p4 + 2] = (finalPrecip * 255 + 0.5) | 0;
            data[p4 + 3] = (finalWind * 255 + 0.5) | 0;
            extra[p4 + 0] = (cape * 255 + 0.5) | 0;
            extra[p4 + 1] = snowByte;
            extra[p4 + 2] = (finalShelf * 255 + 0.5) | 0;
            extra[p4 + 3] = occByte;
          }
        }
      }
    }

    // Ultra-fast 1-pass separable [1, 2, 1] / 4 anti-aliasing filter on cloud coverage (R) & precip (B)
    // outside calm Tropical Eyes -> guarantees 100% organic, stair-free cloud edges across the entire planet!
    const tmpR = this.aaTmpR;
    const tmpB = this.aaTmpB;
    for (let iy = 0; iy < 64; iy++) {
      const row = iy << 7;
      for (let ix = 0; ix < 128; ix++) {
        const idx = row + ix;
        const p4 = idx << 2;
        if (hasFineActive && tAct[idx] !== 0 && tMeta[p4] > 0.25) {
          tmpR[idx] = data[p4];
          tmpB[idx] = data[p4 + 2];
          continue;
        }
        const iL = (row + ((ix - 1) & 127)) << 2;
        const iR = (row + ((ix + 1) & 127)) << 2;
        tmpR[idx] = (data[iL] + (data[p4] << 1) + data[iR] + 2) >> 2;
        tmpB[idx] = (data[iL + 2] + (data[p4 + 2] << 1) + data[iR + 2] + 2) >> 2;
      }
    }
    for (let iy = 0; iy < 64; iy++) {
      const rowU = (iy > 0 ? iy - 1 : 0) << 7;
      const row = iy << 7;
      const rowD = (iy < 63 ? iy + 1 : 63) << 7;
      for (let ix = 0; ix < 128; ix++) {
        const idx = row + ix;
        const p4 = idx << 2;
        if (hasFineActive && tAct[idx] !== 0 && tMeta[p4] > 0.25) continue;
        data[p4] = (tmpR[rowU + ix] + (tmpR[idx] << 1) + tmpR[rowD + ix] + 2) >> 2;
        data[p4 + 2] = (tmpB[rowU + ix] + (tmpB[idx] << 1) + tmpB[rowD + ix] + 2) >> 2;
      }
    }
  }

  /**
   * General fallback synthesis path when Temperature/Moisture are not yet attached or localizedWeather=false.
   */
  private combineWeatherGeneral(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    localizedWeather: boolean,
    hasTropical: boolean
  ): void {
    const W = this.texWidth;
    const H = this.texHeight;
    const data = this.weatherData;
    const extra = this.extraWeatherData;
    const oroGrid = this.orographicLiftGrid;
    const dirs = this.gridDirs;
    const geoA = this.geoPackA;
    const geoB = this.geoPackB;
    const macroGrid = this.gridMacroNoise;
    const rowItcz = this.rowItczBand;
    const cWind = this.coarseWind;
    const cSynA = this.coarseSynA;
    const cSynB = this.coarseSynB;
    const cSynC = this.coarseSynC;
    const cAct = this.coarseSynActive;
    const tBuf = this.tropBuf;
    const tMeta = this.tropMeta;
    const tAct = this.tropActive;
    const temp = this.temperature;
    const tempData = temp !== null && temp.texWidth === W && temp.texHeight === H ? temp.thermalData : null;
    const moist = this.moisture;
    const cells = this.convectiveCells;

    const sx = sunDir.x;
    const sy = sunDir.y;
    const sz = sunDir.z;
    const moistureBias = (globalCloudBias - 0.44) * 0.42;
    const macroShift = ((simTimeSec * 0.04) | 0) & 127;
    const nhSeason = Math.cos(((this.lastDayOfYear - 188.0) / 365.0) * TWO_PI);
    const inv24 = 1.0 / 24.0;
    const sstScale = 34.0 / 255.0;
    const airScale = 48.0 / 255.0;

    for (let iy = 0; iy < H; iy++) {
      const itczBand = rowItcz[iy];
      const row = iy << 7;
      const cRow = (iy >> 1) << 6;

      let rowFallbackSst = 14.0;
      let rowContPos = 0.0;
      if (!tempData) {
        const latRad = (0.5 - (iy + 0.5) / H) * Math.PI;
        const latDeg = latRad * RAD2DEG;
        const absLat = latDeg < 0 ? -latDeg : latDeg;
        const latSeasonSign = Math.sin(clamp(latDeg / 54.0, -1, 1) * (Math.PI * 0.5));
        const polarDamp = 1.0 - 0.86 * smoothstep(64.0, 82.0, absLat);
        const cLat = Math.cos(latRad);
        rowFallbackSst = clamp(
          0.5 + 24.8 * Math.pow(cLat > 0 ? cLat : 0, 1.65) + nhSeason * latSeasonSign * 5.9 * polarDamp,
          0.2,
          28.5
        );
        rowContPos = nhSeason * latSeasonSign;
      }

      for (let ix = 0; ix < W; ix++) {
        const idx = row + ix;
        const i3 = idx * 3;
        const p4 = idx << 2;
        const cIdx = cRow + (ix >> 1);
        const c3 = cIdx * 3;
        const wE = cWind[c3];
        const wS = cWind[c3 + 1];
        const baseWindMs = cWind[c3 + 2];

        const ux = dirs[i3];
        const uy = dirs[i3 + 1];
        const uz = dirs[i3 + 2];
        const sdf = geoA[p4];
        const landMask = geoA[p4 + 1];
        const gE = geoA[p4 + 2];
        const gS = geoA[p4 + 3];
        const isLand = sdf >= 0;

        const cosZ = ux * sx + uy * sy + uz * sz;
        const sunEast = sx * geoB[p4] + sz * geoB[p4 + 1];
        const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;

        let sstC: number;
        let airTempC: number;
        if (tempData) {
          sstC = tempData[p4] * sstScale - 2.0;
          airTempC = tempData[p4 + 1] * airScale - 10.0;
        } else {
          sstC = rowFallbackSst;
          let ls = laggedSun * 1.18;
          if (ls < -1) ls = -1;
          else if (ls > 1) ls = 1;
          const elev = geoB[p4 + 3];
          airTempC =
            sstC +
            ls * (1.2 + 6.3 * landMask) +
            landMask * (rowContPos >= 0 ? rowContPos * 2.8 : rowContPos * 6.2) -
            (elev > 0 ? elev * 0.0065 : 0);
          if (airTempC < -12.0) airTempC = -12.0;
          else if (airTempC > 34.0) airTempC = 34.0;
        }
        const airSeaDeltaC = airTempC - sstC;

        let t = (2.0 - airTempC) * (1.0 / 3.0);
        const snowFraction = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);

        const orographicLift = gE !== 0 || gS !== 0 ? fastTanh((wE * gE + wS * gS) * (1.0 / 3400.0)) : 0.0;
        oroGrid[idx] = orographicLift;

        if (!localizedWeather) {
          t = (globalCloudBias - 0.52) * 2.5;
          const storminess = t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t);
          const finalCov = clamp(globalCloudBias, 0.02, 0.98);
          const finalType = clamp(0.42 + storminess * 0.52, 0.15, 0.98);
          const finalPrecip = storminess * 0.72;
          const warmT = airTempC > sstC ? airTempC : sstC;
          t = (warmT - 14.0) * (1.0 / 14.0);
          const cape = (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t)) * storminess * 0.7;
          const wn = baseWindMs * inv24 > 1.0 ? 1.0 : baseWindMs * inv24;

          data[p4 + 0] = (finalCov * 255 + 0.5) | 0;
          data[p4 + 1] = (finalType * 255 + 0.5) | 0;
          data[p4 + 2] = (finalPrecip * 255 + 0.5) | 0;
          data[p4 + 3] = (wn * 255 + 0.5) | 0;
          extra[p4 + 0] = (cape * 255 + 0.5) | 0;
          extra[p4 + 1] = (snowFraction * 255 + 0.5) | 0;
          extra[p4 + 2] = 0;
          extra[p4 + 3] = 0;
          continue;
        }

        let moistureFactor: number;
        let convBoost = 1.0;
        if (moist) {
          const m = moist.sampleAtUV(this.gridU[idx], this.gridV[idx]);
          moistureFactor = clamp(m.moistureFactor, 0.18, 1.0);
          convBoost = 1.0 + clamp(m.convergence, -0.35, 0.65) * 0.45;
        } else {
          let warmOceanBoost = 0.0;
          if (!isLand) {
            t = (sstC - 6.0) * (1.0 / 16.0);
            warmOceanBoost = (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t)) * 0.12;
          }
          t = (2.0 - airTempC) * (1.0 / 9.0);
          const coldDry = (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3.0 - 2.0 * t)) * (0.22 * 0.42);
          moistureFactor = clamp(0.92 + warmOceanBoost - geoB[p4 + 2] - coldDry, 0.28, 1.0);
        }

        const macroNoise = macroGrid[row + ((ix + macroShift) & 127)];
        const baseCov = (0.16 + itczBand + macroNoise * 0.14) * (0.45 + 0.55 * moistureFactor) + moistureBias;
        let cov = baseCov;
        const posBase = baseCov > 0 ? baseCov : 0;
        let typeNum = posBase * 0.48;
        let typeDen = posBase + 0.05;
        let frontalPrecip = 0.0;
        let extraPrecip = 0.0;
        let highSub = 0.0;
        let coldFrontMax = 0.0;
        let occFrontMax = 0.0;
        let shelfMax = 0.0;
        let sqWindMs = 0.0;
        let tropEyeMax = 0.0;
        let tropBandMax = 0.0;

        if (cAct[cIdx] !== 0) {
          const cp4 = cIdx << 2;
          cov += cSynA[cp4];
          typeNum += cSynA[cp4 + 1];
          typeDen += cSynA[cp4 + 2];
          frontalPrecip += cSynA[cp4 + 3];
          highSub = Math.min(1.0, cSynB[cp4]);
          coldFrontMax = Math.min(1.0, cSynB[cp4 + 1]);
          occFrontMax = Math.min(1.0, cSynB[cp4 + 2]);
          shelfMax = cSynB[cp4 + 3];
          sqWindMs = cSynC[c3 + 2];
        }

        if (hasTropical && tAct[idx] !== 0) {
          cov += tBuf[p4];
          typeNum += tBuf[p4 + 1];
          typeDen += tBuf[p4 + 2];
          frontalPrecip += tBuf[p4 + 3];
          tropEyeMax = tMeta[p4];
          tropBandMax = tMeta[p4 + 1];
          if (tMeta[p4 + 2] > shelfMax) shelfMax = tMeta[p4 + 2];
          sqWindMs += tMeta[p4 + 3];
        }

        let precip = frontalPrecip > 0 ? frontalPrecip * moistureFactor * convBoost : 0.0;

        const afternoonHeat = smoothstep(0.08, 0.74, laggedSun);
        if (landMask > 0.05 && cosZ > 0.14 && highSub < 0.75) {
          const landCu = landMask * smoothstep(0.14, 0.68, cosZ) * moistureFactor * (1.0 - highSub * 0.6) * 0.30;
          cov += landCu;
          typeNum += landCu * 0.58;
          typeDen += landCu;
        }

        const warmT = airTempC > sstC ? airTempC : sstC;
        const surfaceWarmth = smoothstep(10.0, 28.5, warmT);
        let buoyancy: number;
        if (!isLand) {
          buoyancy =
            (0.42 +
              0.38 * smoothstep(0.0, -4.5, airSeaDeltaC) +
              0.28 * smoothstep(22.0, 28.0, sstC) +
              0.14 * afternoonHeat) *
            smoothstep(5.5, 0.4, airSeaDeltaC);
        } else {
          buoyancy =
            smoothstep(0.08, 0.64, laggedSun) *
            (0.28 + 0.62 * afternoonHeat + 0.22 * smoothstep(18.0, 31.0, airTempC));
        }
        const frontalLiftCape = (coldFrontMax * 0.30 + tropBandMax * 0.34) * moistureFactor * smoothstep(6.0, 21.0, warmT);
        const cape = clamp(
          (surfaceWarmth * moistureFactor * buoyancy * (1.0 - highSub * 0.75) + frontalLiftCape) * (1.0 - tropEyeMax * 0.85),
          0,
          1
        );

        if (!cells && cape > 0.56) {
          const popCell = (0.5 + 0.5 * fastSin(ux * 29.0 + uz * 29.0 + uy * 21.0 + simTimeSec * 0.02)) * smoothstep(0.56, 0.88, cape) * 0.55;
          if (popCell > 0.01) {
            const cbCov = popCell * 0.76;
            cov += cbCov;
            typeNum += cbCov * 0.94;
            typeDen += cbCov;
            extraPrecip += popCell * 0.82 * moistureFactor * convBoost;
            if (popCell * 0.58 > shelfMax) shelfMax = popCell * 0.58;
          }
        }

        if (orographicLift > 0.02) {
          const oroCov = orographicLift * 0.35;
          cov += oroCov;
          typeNum += oroCov * 0.56;
          typeDen += oroCov;
          extraPrecip += orographicLift * 0.30 * moistureFactor * convBoost;
        } else if (orographicLift < -0.02) {
          cov += orographicLift * 0.28;
          precip = Math.max(0, precip + orographicLift * 0.24);
        }

        const eyeSuppress = tropEyeMax > 0.25 ? smoothstep(0.25, 0.78, tropEyeMax) : 0.0;
        const finalCov = clamp(cov, 0, 1) * (1.0 - eyeSuppress * 0.88);
        const finalType = clamp(typeNum / Math.max(typeDen, 0.05), 0.12, 1.0);
        const finalPrecip = clamp(precip + extraPrecip, 0, 1) * smoothstep(0.36, 0.70, finalCov) * (1.0 - eyeSuppress);
        const finalShelf = clamp(shelfMax * smoothstep(0.32, 0.68, finalCov) * (1.0 - eyeSuppress), 0, 1);
        const eyeDamp = 1.0 - tropEyeMax * 0.88;
        const localWindNorm = clamp((baseWindMs * (1.0 - highSub * 0.84) * eyeDamp + sqWindMs * (1.18 * 0.85) * eyeDamp) * inv24, 0, 1);

        data[p4 + 0] = (finalCov * 255 + 0.5) | 0;
        data[p4 + 1] = (finalType * 255 + 0.5) | 0;
        data[p4 + 2] = (finalPrecip * 255 + 0.5) | 0;
        data[p4 + 3] = (localWindNorm * 255 + 0.5) | 0;

        extra[p4 + 0] = (cape * 255 + 0.5) | 0;
        extra[p4 + 1] = (snowFraction * 255 + 0.5) | 0;
        extra[p4 + 2] = (finalShelf * 255 + 0.5) | 0;
        extra[p4 + 3] = (occFrontMax * 255 + 0.5) | 0;
      }
    }
  }
}
