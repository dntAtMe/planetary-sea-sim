import { BalticGeography } from './balticGeography';
import type { ConvectiveCellSystem, ConvectiveEvalResult } from './convectiveCells';
import { saturationPwatMm, type PlanetaryMoistureField } from './moistureField';
import { LocalWeatherSample, PlanetaryPressureField } from './pressureField';
import { Vec3 } from './types';
import { angleDiffRad, clamp, fbm2D, smoothstep } from './noise';
import {
  dirToEquirectUV,
  dirToLatLon,
  dot3,
  equirectUVToDir,
  getTangentFrame,
  latLonToDir,
  normalize3,
} from './planetMath';

const DEG2RAD = Math.PI / 180;
const TWO_PI = Math.PI * 2;

// Real Earth Baltic Sea geographic bounding box
const REAL_BALTIC_LON_MIN = 10.0;
const REAL_BALTIC_LON_MAX = 30.5;
const REAL_BALTIC_LAT_MIN = 53.3;
const REAL_BALTIC_LAT_MAX = 66.2;

export type FogKind = 'none' | 'advection' | 'sea-smoke' | 'radiation';

export interface ThermalSample {
  /** Sea Surface Temperature in °C (typical range ~-1.8..30.8°C) */
  sstC: number;
  /** 2m Air Temperature in °C (typical range ~-18..38°C) */
  airTempC: number;
  /** Dew Point temperature in °C (<= airTempC) */
  dewPointC: number;
  /** Air minus Sea temperature difference (airTempC - sstC): >0 stable inversion, <0 unstable convective */
  airSeaDeltaC: number;
  /** Local Ekman coastal upwelling cooling anomaly in °C (0..10°C) */
  upwellingDropC: number;
  /** Localized near-surface fog density [0..1] (Advection Sea-Fog, Arctic Sea Smoke, or Land Radiation Fog) */
  marineFogDensity: number;
  /** Active physical fog formation mechanism */
  fogKind: FogKind;
  /** Espy Lifting Condensation Level (cloud base height) in meters (~120..3200 m) */
  lclMeters: number;
  /** Normalized LCL height [0..1] for volumetric cloud base placement */
  lclNorm: number;
  /** 4-level parcel buoyancy Convective Available Potential Energy in J/kg (0..3800) */
  capeJkg: number;
  /** Low-level Convective Inhibition in J/kg (0..320) */
  cinJkg: number;
  /** Monin-Obukhov boundary-layer stability multiplier on wind gusts (~0.58 cold inversion .. 1.0 neutral .. ~1.32 unstable) */
  stabilityGustFactor: number;
  /** Boundary-layer coupling multiplier on 10m wind (~0.78 cold inversion .. 1.0 neutral .. ~1.12 unstable) */
  stabilityWindFactor: number;
  /** Temperature-driven coastal sea-breeze / land-breeze East velocity (m/s) */
  seaBreezeE: number;
  /** Temperature-driven coastal sea-breeze / land-breeze South velocity (m/s) */
  seaBreezeS: number;
  /** Human-readable thermal / fog / stability regime label */
  thermalLabel: string;
}

export interface SoundingResult {
  lclMeters: number;
  lclNorm: number;
  capeJkg: number;
  cinJkg: number;
}

/**
 * Fast 4-level thermodynamic parcel sounding:
 *  - Espy LCL: z_LCL = 125 * (T - T_d) m
 *  - Dry adiabatic ascent (9.8 °C/km) to LCL, then temperature-dependent moist adiabatic ascent
 *  - Integrates positive buoyancy (CAPE, J/kg) and boundary-layer negative buoyancy cap (CIN, J/kg)
 */
export function computeThermodynamicSounding(
  airTempC: number,
  dewPointC: number,
  airSeaDeltaC: number,
  highFactor: number,
  frontalLift: number,
  isLand: boolean
): SoundingResult {
  const spread = Math.max(0.2, airTempC - dewPointC);
  const lclMeters = clamp(125.0 * spread, 120.0, 3200.0);
  const lclNorm = clamp((lclMeters - 160.0) / 2140.0, 0.0, 1.0);
  const lclKm = lclMeters * 0.001;

  // Environmental tropospheric lapse rate (°C/km):
  // Standard ~6.5 °C/km, steeper in unstable cold-over-warm air or frontal lift, shallower under high-pressure subsidence
  const unstabBonus = !isLand ? clamp(-airSeaDeltaC * 0.14, -0.55, 0.75) : clamp((airTempC - 16.0) * 0.04, -0.35, 0.65);
  const envLapse = clamp(6.45 + unstabBonus + frontalLift * 0.62 - highFactor * 0.85, 5.1, 7.85);
  // Boundary-layer warm cap / marine inversion anomaly at ~0.8–1.5 km (°C)
  const capWarmingC = (!isLand ? Math.max(0, airSeaDeltaC) * 0.65 : 0.0) + highFactor * 2.4 - frontalLift * 1.4;

  // Temperature-dependent moist adiabatic lapse rate (°C/km): ~4.4 in warm tropics -> ~7.6 in cold polar air
  const tLclC = airTempC - 9.8 * lclKm;
  const moistLapseBase = clamp(4.25 + 3.35 * Math.exp(-Math.max(-18.0, tLclC + 10.0) / 19.0), 4.2, 7.9);

  // 4-level midpoint heights (km) and layer thicknesses (m)
  const levelsKm = [1.0, 2.5, 5.0, 8.2];
  const dzM = [1200.0, 1800.0, 2800.0, 3200.0];

  let capeJkg = 0.0;
  let cinJkg = 0.0;
  const g = 9.81;

  for (let i = 0; i < 4; i++) {
    const zKm = levelsKm[i];
    // Parcel temperature at zKm
    let tParcelC: number;
    if (zKm <= lclKm) {
      tParcelC = airTempC - 9.8 * zKm;
    } else {
      const aboveKm = zKm - lclKm;
      // Moist lapse steepens slightly aloft as water vapor condenses out
      const effMoistLapse = moistLapseBase + aboveKm * 0.19;
      tParcelC = tLclC - effMoistLapse * aboveKm;
    }

    // Environmental temperature at zKm (includes subsidence/marine inversion lid near 1–2.5 km)
    const invWeight = i === 0 ? 0.85 : i === 1 ? 0.55 : 0.10;
    const tEnvC = airTempC - envLapse * zKm + Math.max(0, capWarmingC) * invWeight;
    const tEnvK = Math.max(200.0, tEnvC + 273.15);
    const dT = tParcelC - tEnvC;

    if (dT > 0) {
      capeJkg += g * (dT / tEnvK) * dzM[i];
    } else if (i <= 1) {
      cinJkg += g * (-dT / tEnvK) * dzM[i];
    }
  }

  return {
    lclMeters,
    lclNorm,
    capeJkg: clamp(capeJkg, 0, 3800),
    cinJkg: clamp(cinJkg, 0, 320),
  };
}

function wrapLonDiffDeg(lon: number, centerLon: number): number {
  let d = lon - centerLon;
  if (d > 180) d -= 360;
  else if (d < -180) d += 360;
  return d;
}

/**
 * Smooth tilted Gaussian corridor along an ocean boundary current between
 * (latMin, lonAtMinLat) and (latMax, lonAtMaxLat).
 */
function currentCorridor(
  latDeg: number,
  lonDeg: number,
  latMin: number,
  latMax: number,
  lonAtMinLat: number,
  lonAtMaxLat: number,
  lonSigma: number,
  latPad: number
): number {
  const latEnv =
    smoothstep(latMin - latPad, latMin + latPad * 0.8, latDeg) *
    (1.0 - smoothstep(latMax - latPad * 0.8, latMax + latPad, latDeg));
  if (latEnv <= 1e-4) return 0;
  const t = clamp((latDeg - latMin) / Math.max(1e-3, latMax - latMin), 0, 1);
  const centerLon = lonAtMinLat + (lonAtMaxLat - lonAtMinLat) * t;
  const normLon = wrapLonDiffDeg(lonDeg, centerLon) / lonSigma;
  if (Math.abs(normLon) > 3.2) return 0;
  return latEnv * Math.exp(-normLon * normLon);
}

/**
 * Real Earth climatological warm & cold ocean-current SST anomalies (°C):
 *  - Gulf Stream & North Atlantic Drift (26°N..62°N, -80°W..-5°W): up to +4.2°C
 *  - Caribbean / Gulf of Mexico / Tropical Atlantic MDR (10°N..26°N, -95°W..-30°W): up to +2.6°C
 *  - Kuroshio & Western Pacific Warm Pool (4°N..38°N, 118°E..162°E): up to +3.4°C
 *  - Coral Sea / SW Indian Ocean Warm Currents (-24°S..-8°S, 45°E..168°E): up to +2.4°C
 *  - Cold Eastern-Boundary Currents (California, Canary, Humboldt/Peru, Benguela): -2.2°C..-3.0°C
 *  - Polar Outflows (Labrador, Oyashio): -2.5°C right beside Gulf Stream & Kuroshio
 */
export function computeOceanCurrentSstAnomalyC(latDeg: number, lonDeg: number): number {
  let warmC = 0;

  // 1. Gulf Stream & North Atlantic Drift diagonal corridor (keeps Western Europe/UK/Norway mild)
  const gulfStream = currentCorridor(latDeg, lonDeg, 26.0, 42.0, -79.0, -61.0, 9.0, 4.5) * 4.2;
  const northAtlanticDrift = currentCorridor(latDeg, lonDeg, 40.0, 62.5, -55.0, 5.0, 16.5, 5.5) * 3.8;

  // 2. Caribbean / Gulf of Mexico / Tropical Atlantic Main Development Region (summer SST 28-30°C)
  const caribLat = smoothstep(6.0, 12.0, latDeg) * (1.0 - smoothstep(24.5, 29.5, latDeg));
  const caribLon = smoothstep(-98.0, -88.0, lonDeg) * (1.0 - smoothstep(-34.0, -24.0, lonDeg));
  const caribMdr = caribLat * caribLon * (2.15 + 0.45 * smoothstep(-48.0, -74.0, lonDeg));
  warmC += Math.max(gulfStream, northAtlanticDrift, caribMdr);

  // 3. Kuroshio & Western Pacific Warm Pool (Typhoon alley 28.5-30.5°C in summer)
  const wpacLat = smoothstep(0.0, 6.0, latDeg) * (1.0 - smoothstep(22.5, 29.0, latDeg));
  const wpacLon = smoothstep(112.0, 122.0, lonDeg) * (1.0 - smoothstep(156.0, 168.0, lonDeg));
  const wpacWarmPool = wpacLat * wpacLon * 3.4;
  const kuroshio = currentCorridor(latDeg, lonDeg, 21.0, 38.5, 124.0, 152.0, 10.5, 4.5) * 3.2;
  warmC += Math.max(wpacWarmPool, kuroshio);

  // 4. Coral Sea / SW Indian Ocean Warm Currents (drives SH summer Tropical Cyclones)
  const shLat = smoothstep(-28.0, -22.0, latDeg) * (1.0 - smoothstep(-10.0, -4.0, latDeg));
  const shLon = smoothstep(39.0, 48.0, lonDeg) * (1.0 - smoothstep(162.0, 173.0, lonDeg));
  const shBasinBoost = Math.max(
    Math.exp(-Math.pow((lonDeg - 56.0) / 18.0, 2.0)),
    Math.exp(-Math.pow((lonDeg - 154.0) / 16.0, 2.0))
  );
  warmC += shLat * shLon * (2.05 + 0.35 * shBasinBoost);

  // 5. Cold Eastern-Boundary Currents (coastal advection fog & eastern-basin hurricane cap)
  const california = currentCorridor(latDeg, lonDeg, 24.0, 44.0, -117.5, -125.5, 5.5, 4.0) * -2.8;
  const canary = currentCorridor(latDeg, lonDeg, 16.0, 36.0, -21.0, -14.5, 5.2, 4.0) * -2.4;
  const humboldt = currentCorridor(latDeg, lonDeg, -36.0, -6.0, -74.5, -81.5, 5.8, 4.5) * -3.0;
  const benguela = currentCorridor(latDeg, lonDeg, -35.0, -14.0, 16.5, 11.0, 5.2, 4.0) * -2.8;

  // 6. Labrador & Oyashio Polar Outflows (intense winter baroclinic cyclogenesis zones)
  const labrador = currentCorridor(latDeg, lonDeg, 44.0, 62.0, -51.0, -56.5, 6.2, 4.0) * -2.5;
  const oyashio = currentCorridor(latDeg, lonDeg, 40.0, 56.0, 148.5, 160.5, 7.5, 4.0) * -2.5;

  const coldC = california + canary + humboldt + benguela + labrador + oyashio;
  return clamp(warmC + coldC, -3.2, 4.4);
}

/**
 * Computes 24h diurnal solar index in [-1, +1] with ~2.2h afternoon thermal lag
 * (warmest ~14:30 local solar time, coldest ~05:00 predawn).
 */
function computeDiurnalIndex(u: Vec3, eastX: number, eastZ: number, sunDir: Vec3): number {
  const cosZ = dot3(u, sunDir);
  const sunEast = sunDir.x * eastX + sunDir.z * eastZ;
  // Rotate solar phase ~33° toward afternoon (-sunEast = sun in west)
  const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;
  return clamp(laggedSun * 1.18, -1, 1);
}

/**
 * Polar winter sea-ice margin weight [0..1] above ~72° latitude in local winter.
 */
function computePolarSeaIceFactor(effLatDeg: number, nhSeason: number): number {
  const absLat = Math.abs(effLatDeg);
  if (absLat <= 69.0) return 0;
  const hemiSign = effLatDeg >= 0 ? 1 : -1;
  return smoothstep(70.0, 78.0, absLat) * smoothstep(0.15, -0.55, nhSeason * hemiSign);
}

/**
 * Computes true Earth climatological latitude (degrees) and smooth Baltic Sea shelf weight [0..1].
 */
function computeEffectiveClimateLat(latDeg: number, lonDeg: number): { effLatDeg: number; balticMask: number } {
  const lonIn =
    smoothstep(REAL_BALTIC_LON_MIN - 2.5, REAL_BALTIC_LON_MIN + 1.5, lonDeg) *
    (1.0 - smoothstep(REAL_BALTIC_LON_MAX - 1.5, REAL_BALTIC_LON_MAX + 2.5, lonDeg));
  const latIn =
    smoothstep(REAL_BALTIC_LAT_MIN - 2.0, REAL_BALTIC_LAT_MIN + 1.0, latDeg) *
    (1.0 - smoothstep(REAL_BALTIC_LAT_MAX - 1.0, REAL_BALTIC_LAT_MAX + 2.0, latDeg));
  return {
    effLatDeg: latDeg,
    balticMask: lonIn * latIn,
  };
}

/**
 * Northern-hemisphere seasonal cosine wave in [-1, +1] with realistic ~16-day maritime thermal lag:
 *  - Midsummer (day 172) -> +0.96
 *  - Autumn (day 265)    -> +0.24
 *  - Winter (day 355)    -> -0.97
 */
function computeNhSeasonWave(dayOfYear: number): number {
  const phase = ((dayOfYear - 188.0) / 365.0) * TWO_PI;
  return Math.cos(phase);
}

/**
 * Seasonal summer stratification factor [0..1] for Ekman upwelling (inverted by hemisphere).
 */
function computeSummerStratification(effLatDeg: number, nhSeason: number): number {
  const hemiSign = effLatDeg >= 0 ? 1 : -1;
  const absLat = Math.abs(effLatDeg);
  // Mid/high latitudes have strong summer thermocline & isothermal winter; tropics stay modestly stratified
  const tropicalFloor = 0.32 * (1.0 - smoothstep(8.0, 24.0, absLat));
  const polarCapDamp = 1.0 - 0.55 * smoothstep(70.0, 84.0, absLat);
  const summerFactor = clamp(0.5 + 0.5 * nhSeason * hemiSign, 0, 1);
  return clamp(Math.max(tropicalFloor, smoothstep(0.1, 0.9, summerFactor)) * polarCapDamp, 0, 1);
}

/**
 * Physically-grounded Planetary Sea Surface Temperature, Air-Sea Boundary Layer,
 * Ekman Coastal Upwelling, Coastal Sea-Breeze & Marine Advection Sea-Fog Engine.
 *
 * 100% renderer-independent (zero Three.js / DOM dependencies).
 */
export class PlanetaryTemperatureField {
  private readonly geography: BalticGeography;

  /** Persistent 64x32 Ekman coastal upwelling anomaly grid in °C [0..10] */
  public readonly upwellingWidth = 64;
  public readonly upwellingHeight = 32;
  public readonly upwellingGrid: Float32Array;
  /** Persistent 64x32 Hurricane / Tropical Cyclone mixed-layer Cold-Wake SST cooling grid in °C [0..3.5] */
  public readonly coldWakeGrid: Float32Array;

  /** Live 128x64 RGBA8 Thermal & Fog GPU DataTexture buffer:
   *   R = normalized SST (sstC + 2) / 34
   *   G = normalized Air Temp (airTempC + 10) / 48
   *   B = marineFogDensity [0..1]
   *   A = normalized atmospheric instability clamp(0.5 - airSeaDeltaC / 14, 0, 1)
   */
  public readonly texWidth = 128;
  public readonly texHeight = 64;
  public readonly thermalData: Uint8Array;
  /** Per-texel normalized Espy LCL height [0..1] (160m..2300m) for 3-deck volumetric cloud bases */
  public readonly lclNormGrid: Float32Array;
  public thermalTexVersion = 1;

  // Precomputed 64x32 upwelling grid geometry & geography metadata
  private readonly upwellDirs: Float32Array;
  private readonly upwellSdf: Float32Array;
  private readonly upwellNormE: Float32Array;
  private readonly upwellNormS: Float32Array;
  private readonly upwellEffLatDeg: Float32Array;
  private readonly upwellCoastalMask: Uint8Array;
  private readonly upwellIsWater: Uint8Array;
  private readonly upwellSeedBaseline: Float32Array;

  // Precomputed 128x64 thermal texture grid geometry & geography metadata
  private readonly texDirs: Float32Array;
  private readonly texEastX: Float32Array;
  private readonly texEastZ: Float32Array;
  private readonly texU: Float32Array;
  private readonly texV: Float32Array;
  private readonly texSdf: Float32Array;
  private readonly texDepth: Float32Array;
  private readonly texElev: Float32Array;
  private readonly texEffLatDeg: Float32Array;
  private readonly texBalticMask: Float32Array;
  private readonly texCurrentSstAnom: Float32Array;

  private moisture: PlanetaryMoistureField | null = null;
  private convectiveCells: ConvectiveCellSystem | null = null;
  private readonly tmpConvEval: ConvectiveEvalResult = {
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

  private accumUpdateSec = 99;
  private lastPressure: PlanetaryPressureField | null = null;
  private lastLocalizedWeather = true;
  private lastSimTimeSec = 0;

  constructor(geography: BalticGeography) {
    this.geography = geography;

    const uCount = this.upwellingWidth * this.upwellingHeight;
    this.upwellingGrid = new Float32Array(uCount);
    this.coldWakeGrid = new Float32Array(uCount);
    this.upwellDirs = new Float32Array(uCount * 3);
    this.upwellSdf = new Float32Array(uCount);
    this.upwellNormE = new Float32Array(uCount);
    this.upwellNormS = new Float32Array(uCount);
    this.upwellEffLatDeg = new Float32Array(uCount);
    this.upwellCoastalMask = new Uint8Array(uCount);
    this.upwellIsWater = new Uint8Array(uCount);
    this.upwellSeedBaseline = new Float32Array(uCount);

    // Famous real-Earth coastal Ekman upwelling & advection sea-fog zones:
    //  1. Baltic Sea / Eastern Sweden & Gotland West coast (57.2°N, 17.8°E)
    //  2. San Francisco / California Coast (37.6°N, -123.0°W — iconic Golden Gate advection fog!)
    //  3. Cape Town / Benguela Current (-33.5°S, 17.5°E)
    const balticSeedDir = latLonToDir(57.2, 17.8);
    const californiaSeedDir = latLonToDir(37.6, -123.0);
    const benguelaSeedDir = latLonToDir(-33.5, 17.5);

    for (let iy = 0; iy < this.upwellingHeight; iy++) {
      const v = (iy + 0.5) / this.upwellingHeight;
      for (let ix = 0; ix < this.upwellingWidth; ix++) {
        const u = (ix + 0.5) / this.upwellingWidth;
        const idx = iy * this.upwellingWidth + ix;
        const dir = equirectUVToDir(u, v);
        this.upwellDirs[idx * 3 + 0] = dir.x;
        this.upwellDirs[idx * 3 + 1] = dir.y;
        this.upwellDirs[idx * 3 + 2] = dir.z;

        const geo = geography.sampleDir(dir);
        this.upwellSdf[idx] = geo.coastSdf;
        this.upwellIsWater[idx] = geo.coastSdf < 0 ? 1 : 0;

        const ll = dirToLatLon(dir);
        const { effLatDeg } = computeEffectiveClimateLat(ll.lat, ll.lon);
        this.upwellEffLatDeg[idx] = effLatDeg;

        if (geo.coastSdf > -210.0 && geo.coastSdf < 0.0) {
          this.upwellCoastalMask[idx] = 1;
          const n = geography.sampleCoastNormalLocal(dir);
          this.upwellNormE[idx] = n.nE;
          this.upwellNormS[idx] = n.nS;

          // Seed realistic baseline coastal Ekman upwelling at Baltic, California & Benguela coasts
          const angBal = Math.acos(clamp(dot3(dir, balticSeedDir), -1, 1));
          const angCal = Math.acos(clamp(dot3(dir, californiaSeedDir), -1, 1));
          const angBen = Math.acos(clamp(dot3(dir, benguelaSeedDir), -1, 1));
          const seedEnv = Math.max(
            Math.exp(-Math.pow(angBal / 0.14, 2.0)) * 5.8,
            Math.exp(-Math.pow(angCal / 0.15, 2.0)) * 6.4,
            Math.exp(-Math.pow(angBen / 0.15, 2.0)) * 5.2
          );
          const coastWeight = smoothstep(-210.0, -24.0, geo.coastSdf);
          const seedDrop = seedEnv * coastWeight;
          this.upwellSeedBaseline[idx] = seedDrop;
          // Pre-seed initial Midsummer upwelling so cold upwelling & sea-fog banks exist on frame 0
          this.upwellingGrid[idx] = seedDrop;
        }
      }
    }

    // Precompute 128x64 thermal texture grid geometry & static geography
    const tCount = this.texWidth * this.texHeight;
    this.thermalData = new Uint8Array(tCount * 4);
    this.lclNormGrid = new Float32Array(tCount);
    this.lclNormGrid.fill(0.35);
    this.texDirs = new Float32Array(tCount * 3);
    this.texEastX = new Float32Array(tCount);
    this.texEastZ = new Float32Array(tCount);
    this.texU = new Float32Array(tCount);
    this.texV = new Float32Array(tCount);
    this.texSdf = new Float32Array(tCount);
    this.texDepth = new Float32Array(tCount);
    this.texElev = new Float32Array(tCount);
    this.texEffLatDeg = new Float32Array(tCount);
    this.texBalticMask = new Float32Array(tCount);
    this.texCurrentSstAnom = new Float32Array(tCount);

    for (let iy = 0; iy < this.texHeight; iy++) {
      const v = (iy + 0.5) / this.texHeight;
      for (let ix = 0; ix < this.texWidth; ix++) {
        const u = (ix + 0.5) / this.texWidth;
        const idx = iy * this.texWidth + ix;
        const dir = equirectUVToDir(u, v);
        this.texDirs[idx * 3 + 0] = dir.x;
        this.texDirs[idx * 3 + 1] = dir.y;
        this.texDirs[idx * 3 + 2] = dir.z;

        const frame = getTangentFrame(dir);
        this.texEastX[idx] = frame.east.x;
        this.texEastZ[idx] = frame.east.z;
        this.texU[idx] = u;
        this.texV[idx] = v;

        const geo = geography.sampleDir(dir);
        this.texSdf[idx] = geo.coastSdf;
        this.texDepth[idx] = geo.depth;
        this.texElev[idx] = geo.elevation;

        const ll = dirToLatLon(dir);
        const { effLatDeg, balticMask } = computeEffectiveClimateLat(ll.lat, ll.lon);
        this.texEffLatDeg[idx] = effLatDeg;
        this.texBalticMask[idx] = balticMask;
        this.texCurrentSstAnom[idx] = computeOceanCurrentSstAnomalyC(ll.lat, ll.lon);
      }
    }

    // Populate initial thermal texture at default Midsummer afternoon sun so frame 0 is immediately valid
    this.rebuildThermalTexture(0, 172, normalize3({ x: -0.35, y: 0.52, z: 0.78 }), null, true);
  }

  /**
   * Attaches the live advected planetary moisture field (PWAT) for physically coupled
   * relative humidity, dew-point depression, subtropical aridity, and advection sea-fog.
   */
  public attachMoistureField(moisture: PlanetaryMoistureField): void {
    this.moisture = moisture;
  }

  /**
   * Attaches the live mesoscale convective cell system so rain-cooled thunderstorm
   * downdraft cold pools directly chill the 2m surface air temperature field.
   */
  public attachConvectiveCells(cells: ConvectiveCellSystem): void {
    this.convectiveCells = cells;
  }

  /**
   * Smoothly advances the persistent 64x32 Ekman coastal upwelling field and refreshes
   * the live 128x64 RGBA8 thermal & marine sea-fog texture at ~8 Hz.
   */
  public step(
    dt: number,
    simTimeSec: number,
    dayOfYear: number,
    sunDir: Vec3,
    pressure: PlanetaryPressureField,
    localizedWeather = true,
    timeScale = 1.0
  ): void {
    const safeDt = clamp(dt, 0, 0.12);
    this.lastPressure = pressure;
    this.lastLocalizedWeather = localizedWeather;
    this.lastSimTimeSec = simTimeSec;
    if (timeScale <= 0) return;

    this.accumUpdateSec += safeDt;
    if (this.accumUpdateSec >= 0.125) {
      const stepDt = this.accumUpdateSec * clamp(timeScale, 0.2, 600);
      this.accumUpdateSec = 0;
      this.updateUpwellingGrid(stepDt, simTimeSec, dayOfYear, sunDir, pressure, localizedWeather, false);
      this.rebuildThermalTexture(simTimeSec, dayOfYear, sunDir, pressure, localizedWeather);
    }
  }

  /**
   * Forces an immediate upwelling equilibrium sync & 128x64 thermal texture rebuild
   * (e.g. after switching season, weather preset, or spawning a front).
   */
  public forceRefresh(
    simTimeSec: number,
    dayOfYear: number,
    sunDir: Vec3,
    pressure: PlanetaryPressureField,
    localizedWeather = true
  ): void {
    this.lastPressure = pressure;
    this.lastLocalizedWeather = localizedWeather;
    this.lastSimTimeSec = simTimeSec;
    this.accumUpdateSec = 0;

    this.updateUpwellingGrid(1.0, simTimeSec, dayOfYear, sunDir, pressure, localizedWeather, true);
    this.rebuildThermalTexture(simTimeSec, dayOfYear, sunDir, pressure, localizedWeather);
  }

  /**
   * Updates the persistent 64x32 coastal Ekman upwelling anomaly grid (°C, 0..10°C).
   */
  private updateUpwellingGrid(
    stepDt: number,
    simTimeSec: number,
    dayOfYear: number,
    sunDir: Vec3,
    pressure: PlanetaryPressureField,
    localizedWeather: boolean,
    immediate: boolean
  ): void {
    const count = this.upwellingWidth * this.upwellingHeight;
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    for (let i = 0; i < count; i++) {
      if (this.upwellCoastalMask[i] === 0) {
        this.upwellingGrid[i] = 0;
        continue;
      }

      tmpDir.x = this.upwellDirs[i * 3 + 0];
      tmpDir.y = this.upwellDirs[i * 3 + 1];
      tmpDir.z = this.upwellDirs[i * 3 + 2];

      const strat = computeSummerStratification(this.upwellEffLatDeg[i], nhSeason);
      const sdf = this.upwellSdf[i];
      const coastWeight = smoothstep(-210.0, -24.0, sdf);

      // Local synoptic wind from planetary pressure field
      const ws = pressure.sampleAtDir(tmpDir, sunDir, simTimeSec, 0, 0.44, localizedWeather);
      const wE = ws.windEastMs;
      const wS = ws.windSouthMs;

      // Ekman transport: 90° RIGHT of wind in N. Hemisphere (u.y >= 0), 90° LEFT in S. Hemisphere (u.y < 0).
      // In local (East, South) coordinates, 90° clockwise (right) of (wE, wS) is (-wS, +wE).
      const hemiSign = tmpDir.y >= 0 ? 1 : -1;
      const ekmanE = -wS * hemiSign;
      const ekmanS = wE * hemiSign;

      // Offshore unit normal points away from land: (-coastNormal)
      const offE = -this.upwellNormE[i];
      const offS = -this.upwellNormS[i];
      const offshoreEkman = ekmanE * offE + ekmanS * offS;

      // Wind-driven cold deep-water upwelling (up to ~9.5°C in summer stratified Baltic waters)
      const windUpwell =
        offshoreEkman > 0
          ? clamp(Math.pow(offshoreEkman / 10.5, 0.88) * 8.8, 0, 9.5) * coastWeight * strat
          : 0;

      // Subtle seeded summer upwelling along Eastern Sweden / Gotland West coast (suppressed gently by strong downwelling)
      const downwellSuppress = offshoreEkman < 0 ? 1.0 - 0.55 * smoothstep(2.0, 12.0, -offshoreEkman) : 1.0;
      const seedUpwell = this.upwellSeedBaseline[i] * strat * downwellSuppress;

      const targetDropC = clamp(Math.max(windUpwell, seedUpwell) + Math.min(windUpwell, seedUpwell) * 0.22, 0, 10.0);

      if (immediate) {
        this.upwellingGrid[i] = targetDropC;
      } else {
        const cur = this.upwellingGrid[i];
        const tau = targetDropC > cur ? 14.0 : offshoreEkman < -1.5 ? 11.0 : 24.0;
        const alpha = 1.0 - Math.exp(-stepDt / tau);
        this.upwellingGrid[i] = cur + (targetDropC - cur) * alpha;
      }
    }

    // 2. Hurricane / Tropical Cyclone Ocean Mixed-Layer Cold Wake (up to -3.5°C trailing warm-core storms!)
    const wakeDecay = immediate ? 1.0 : Math.exp(-stepDt / 360000.0); // ~4.2 sim-day thermal recovery
    const wakeGrid = this.coldWakeGrid;
    for (let i = 0; i < count; i++) {
      wakeGrid[i] *= wakeDecay;
    }
    if (localizedWeather && pressure) {
      for (let ci = 0; ci < pressure.centers.length; ci++) {
        const c = pressure.centers[ci];
        if (c.kind !== 'tropical') continue;
        const tStr = clamp(Math.abs(c.deltaHpa) / 48.0, 0.35, 1.35) * clamp(c.intensity, 0.35, 1.35);
        const maxWakeC = clamp(tStr * 2.9, 0.6, 3.5);
        const rWake = Math.max(0.08, c.radiusRad * 0.72);
        const cosCut = Math.cos(rWake * 2.2);
        const rate = immediate ? 0.65 : 1.0 - Math.exp(-stepDt / 18000.0);

        for (let i = 0; i < count; i++) {
          if (this.upwellIsWater[i] === 0) continue;
          const cosA =
            this.upwellDirs[i * 3 + 0] * c.dir.x +
            this.upwellDirs[i * 3 + 1] * c.dir.y +
            this.upwellDirs[i * 3 + 2] * c.dir.z;
          if (cosA < cosCut) continue;
          const ang = Math.acos(clamp(cosA, -1, 1));
          const rn = ang / rWake;
          const targetWake = maxWakeC * Math.exp(-rn * rn);
          if (targetWake > wakeGrid[i]) {
            wakeGrid[i] += (targetWake - wakeGrid[i]) * rate;
          }
        }
      }
    }
  }

  /** Bilinear lookup of active Tropical Cyclone cold-wake SST cooling (°C, 0..3.5°C) */
  private sampleColdWakeUV(u: number, v: number): number {
    const W = this.upwellingWidth;
    const H = this.upwellingHeight;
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

    const g = this.coldWakeGrid;
    const a = g[y0 * W + x0] + (g[y0 * W + x1] - g[y0 * W + x0]) * tx;
    const b = g[y1 * W + x0] + (g[y1 * W + x1] - g[y1 * W + x0]) * tx;
    return clamp(a + (b - a) * ty, 0, 3.5);
  }

  /**
   * Water-weighted bilinear lookup on the 64x32 upwelling grid so coastal water
   * right beside shorelines retains full upwelling strength without land-zero dilution.
   */
  private sampleUpwellingUV(u: number, v: number, coastSdf: number): number {
    if (coastSdf >= 0) return 0;
    const coastEnv = smoothstep(-235.0, -32.0, coastSdf);
    if (coastEnv <= 1e-4) return 0;

    const W = this.upwellingWidth;
    const H = this.upwellingHeight;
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

    const i00 = y0 * W + x0;
    const i10 = y0 * W + x1;
    const i01 = y1 * W + x0;
    const i11 = y1 * W + x1;

    const w00 = (1 - tx) * (1 - ty) * this.upwellIsWater[i00];
    const w10 = tx * (1 - ty) * this.upwellIsWater[i10];
    const w01 = (1 - tx) * ty * this.upwellIsWater[i01];
    const w11 = tx * ty * this.upwellIsWater[i11];
    const wSum = w00 + w10 + w01 + w11;

    if (wSum <= 1e-4) return 0;
    const val =
      (this.upwellingGrid[i00] * w00 +
        this.upwellingGrid[i10] * w10 +
        this.upwellingGrid[i01] * w01 +
        this.upwellingGrid[i11] * w11) /
      wSum;
    return clamp(val * coastEnv, 0, 10.0);
  }

  /**
   * Samples local Ekman coastal upwelling cooling anomaly (°C, 0..10°C) at unit direction `dir`.
   */
  public sampleUpwellingDropC(dir: Vec3): number {
    const uVec = normalize3(dir);
    const geo = this.geography.sampleDir(uVec);
    if (geo.isLand) return 0;
    const { u, v } = dirToEquirectUV(uVec);
    return this.sampleUpwellingUV(u, v, geo.coastSdf);
  }

  /**
   * Computes baseline un-upwelled Sea Surface Temperature (°C) from latitude, season,
   * shelf depth, and real Earth warm/cold ocean-current anomalies.
   */
  private computeAmbientSstC(
    effLatDeg: number,
    balticMask: number,
    depthM: number,
    nhSeason: number,
    currentSstAnom = 0
  ): number {
    const absLat = Math.abs(effLatDeg);
    const cosLat = Math.cos(absLat * DEG2RAD);

    // Annual mean SST: ~25.3°C equator -> ~14.4°C mid-lat (45°) -> ~11.1°C S. Baltic -> ~0.5°C polar
    const latBaseline = 0.5 + 24.8 * Math.pow(Math.max(0, cosLat), 1.65) + 0.75 * balticMask;

    // Smooth hemisphere-inverted seasonal swing (zero at equator, peak mid/high-lat, damped under polar ice)
    const latSeasonSign = Math.sin(clamp(effLatDeg / 54.0, -1, 1) * (Math.PI * 0.5));
    const polarSeasonDamp = 1.0 - 0.86 * smoothstep(64.0, 82.0, absLat);
    // Semi-enclosed Baltic basin has larger annual seasonal swing (~7.8°C) than open deep ocean (~5.9°C)
    const seasonAmp = (5.9 + 1.9 * balticMask) * polarSeasonDamp;
    const seasonalShift = nhSeason * latSeasonSign * seasonAmp;

    // Shallow coastal shelves warm faster in summer and chill faster in winter
    const shallowFactor = depthM > 0 ? smoothstep(140.0, 10.0, depthM) : 0.45;
    const shelfShift = shallowFactor * nhSeason * latSeasonSign * 1.45;

    // Polar winter sea-ice margin chilling above ~72° latitude (down to -1.8°C seawater freezing point)
    const polarIceFactor = computePolarSeaIceFactor(effLatDeg, nhSeason);
    const minSst = 0.2 - 2.0 * polarIceFactor;
    const polarIceCooling = -2.4 * polarIceFactor;

    return clamp(latBaseline + seasonalShift + shelfShift + currentSstAnom + polarIceCooling, minSst, 30.8);
  }

  /**
   * Computes Sea Surface Temperature in °C at any 3D point on the globe:
   *  - Latitude baseline (25°C equator -> 14°C mid-lat -> 0.5°C polar)
   *  - Real Earth warm/cold ocean currents (Gulf Stream, Kuroshio, Warm Pools, California/Canary/Humboldt/Benguela, Labrador/Oyashio)
   *  - Hemisphere-inverted seasonal cycle (Midsummer Baltic ~18-20°C, Caribbean/Typhoon Alley ~28-30.5°C, Winter Baltic ~2°C)
   *  - Shallow-shelf summer warming / winter cooling
   *  - Minus local Ekman coastal upwelling drop
   */
  public sampleSstC(dir: Vec3, dayOfYear: number): number {
    const uVec = normalize3(dir);
    const geo = this.geography.sampleDir(uVec);
    const ll = dirToLatLon(uVec);
    const { effLatDeg, balticMask } = computeEffectiveClimateLat(ll.lat, ll.lon);
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const currentSstAnom = computeOceanCurrentSstAnomalyC(ll.lat, ll.lon);

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason, currentSstAnom);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);
    const coldWakeDropC = geo.isLand ? 0 : this.sampleColdWakeUV(u, v);
    const minSst = 0.2 - 2.0 * computePolarSeaIceFactor(effLatDeg, nhSeason);
    return clamp(ambientSst - upwellingDropC - coldWakeDropC, minSst, 30.8);
  }

  /**
   * Computes synoptic warm-sector / cold-sector air-mass temperature anomaly (°C)
   * from nearby cyclones in `pressure.centers` (Norwegian Cyclone Model) and
   * warm-core eye / rain-cooled eyewall thermal signatures for Tropical Cyclones.
   */
  private computeCycloneSectorDeltaC(
    u: Vec3,
    pressure: PlanetaryPressureField | null,
    localizedWeather: boolean
  ): {
    warmSector: number;
    coldSector: number;
    highFactor: number;
    tropicalEyeWarmth: number;
    tropicalEyewallCooling: number;
  } {
    if (!pressure || !localizedWeather) {
      return {
        warmSector: 0,
        coldSector: 0,
        highFactor: 0,
        tropicalEyeWarmth: 0,
        tropicalEyewallCooling: 0,
      };
    }

    let warmSector = 0;
    let coldSector = 0;
    let highFactor = 0;
    let tropicalEyeWarmth = 0;
    let tropicalEyewallCooling = 0;

    for (let i = 0; i < pressure.centers.length; i++) {
      const c = pressure.centers[i];
      const cosAng = clamp(dot3(u, c.dir), -1, 1);
      const r = Math.acos(cosAng);
      if (r > 1.05) continue;

      if (c.type === 'H') {
        highFactor = Math.max(highFactor, Math.exp(-Math.pow(r / (c.radiusRad * 0.95), 2.0)));
        continue;
      }

      // Warm-core Tropical Cyclones (Hurricanes / Typhoons): skip extratropical frontal sectors!
      // Instead emit clear subsiding eye warmth (+2.2°C) and rain-cooled eyewall downdraft ring (-2.4°C).
      if (c.kind === 'tropical') {
        const eyeR = Math.max(0.012, c.eyeRadiusRad ?? c.radiusRad * 0.16);
        const tStr = clamp(Math.abs(c.deltaHpa) / 48.0, 0.45, 1.25) * clamp(c.intensity, 0.35, 1.35);
        const normStr = Math.min(1.0, tStr);

        if (r < eyeR * 1.45) {
          const eyeMask = 1.0 - smoothstep(eyeR * 0.55, eyeR * 1.25, r);
          tropicalEyeWarmth = Math.max(tropicalEyeWarmth, eyeMask * normStr);
        }
        if (r >= eyeR * 0.65 && r <= eyeR * 3.4) {
          const innerRamp = smoothstep(eyeR * 0.72, eyeR * 1.18, r);
          const outerFade = 1.0 - smoothstep(eyeR * 2.1, eyeR * 3.1, r);
          tropicalEyewallCooling = Math.max(tropicalEyewallCooling, innerRamp * outerFade * normStr);
        }
        continue;
      }

      const h = c.lat >= 0 ? 1 : -1;
      const frame = getTangentFrame(c.dir);
      const relX = u.x - cosAng * c.dir.x;
      const relY = u.y - cosAng * c.dir.y;
      const relZ = u.z - cosAng * c.dir.z;
      const dxE = relX * frame.east.x + relY * frame.east.y + relZ * frame.east.z;
      const dxN = relX * frame.north.x + relY * frame.north.y + relZ * frame.north.z;
      const ang = Math.atan2(dxE, dxN); // 0=N, +pi/2=E, pi=S, -pi/2=W
      const str = clamp(Math.abs(c.deltaHpa) / 42.0, 0.45, 1.35) * c.intensity;

      // Radial envelope covering active frontal sectors
      const radialEnv = smoothstep(0.05, 0.16, r) * (1.0 - smoothstep(0.42, 0.82, r));
      if (radialEnv <= 1e-4) continue;

      // Warm sector lies between the warm front (~102°+r*42°) and cold front (~196°+r*68°) in N. Hemisphere
      const warmCenterAz = h > 0 ? (152.0 + r * 52.0) * DEG2RAD : (28.0 - r * 52.0) * DEG2RAD;
      const dWarm = Math.abs(angleDiffRad(ang, warmCenterAz));
      const warmMask = Math.exp(-Math.pow(dWarm / 0.62, 2.0)) * radialEnv * str;
      warmSector = Math.max(warmSector, warmMask);

      // Post-frontal cold sector lies behind/west & poleward-west of the cold front
      const coldCenterAz = h > 0 ? (268.0 + r * 36.0) * DEG2RAD : (272.0 - r * 36.0) * DEG2RAD;
      const dCold = Math.abs(angleDiffRad(ang, coldCenterAz));
      const coldMask = Math.exp(-Math.pow(dCold / 0.85, 2.0)) * radialEnv * str;
      coldSector = Math.max(coldSector, coldMask);
    }

    return {
      warmSector: clamp(warmSector, 0, 1.2),
      coldSector: clamp(coldSector, 0, 1.2),
      highFactor: clamp(highFactor, 0, 1.0),
      tropicalEyeWarmth: clamp(tropicalEyeWarmth, 0, 1.0),
      tropicalEyewallCooling: clamp(tropicalEyewallCooling, 0, 1.0),
    };
  }

  /**
   * Computes 2m Air Temperature in °C at any 3D point on the globe:
   *  - Maritime baseline (including real Earth ocean currents) + strong continental summer/winter contrast
   *  - 24h diurnal solar cycle with ~2.2h afternoon thermal lag, subtropical desert extremes & clear/cloudy night IR
   *  - Frontal air-mass contrast (+3.5..+5°C warm front/sector, -4.5..-7°C cold front/behind cyclone)
   *  - Tropical cyclone warm-core eye (+2.2°C) & rain-cooled eyewall (-2.4°C)
   *  - Rain-cooled thunderstorm convective cold pools (up to -5.5°C)
   */
  public sampleAirTempC(
    dir: Vec3,
    dayOfYear: number,
    sunDir: Vec3,
    pressureSample: LocalWeatherSample,
    pressure?: PlanetaryPressureField,
    localizedWeather = this.lastLocalizedWeather
  ): number {
    const uVec = normalize3(dir);
    const geo = this.geography.sampleDir(uVec);
    const ll = dirToLatLon(uVec);
    const { effLatDeg, balticMask } = computeEffectiveClimateLat(ll.lat, ll.lon);
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const currentSstAnom = computeOceanCurrentSstAnomalyC(ll.lat, ll.lon);

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason, currentSstAnom);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);
    const pwatMm = this.moisture ? this.moisture.sampleAtUV(u, v).pwatMm : undefined;

    let coldPoolCoolingC = 0;
    if (this.convectiveCells && this.convectiveCells.hasCellNear(uVec)) {
      coldPoolCoolingC = this.convectiveCells.evaluateAtDir(uVec, this.tmpConvEval).coldPoolCoolingC;
    }

    const frame = getTangentFrame(uVec);
    const diurnalIndex = computeDiurnalIndex(uVec, frame.east.x, frame.east.z, sunDir);
    const activePressure = pressure ?? this.lastPressure;
    const sector = this.computeCycloneSectorDeltaC(uVec, activePressure, localizedWeather);

    return this.computeAirTempCore(
      diurnalIndex,
      effLatDeg,
      nhSeason,
      ambientSst,
      upwellingDropC,
      geo.coastSdf,
      geo.elevation,
      pressureSample.cloudCoverage,
      pressureSample.warmFrontStrength,
      pressureSample.coldFrontStrength,
      pressureSample.windSouthMs,
      sector.warmSector,
      sector.coldSector,
      sector.highFactor,
      sector.tropicalEyeWarmth,
      sector.tropicalEyewallCooling,
      coldPoolCoolingC,
      pwatMm,
      false
    );
  }

  /**
   * Core 2m air temperature evaluator shared by both point sampling and the 128x64 GPU texture builder.
   * When `forceLand = true`, evaluates the local coastal land temperature `T_land` for sea-breeze forcing.
   */
  private computeAirTempCore(
    diurnalIndex: number,
    effLatDeg: number,
    nhSeason: number,
    ambientSst: number,
    upwellingDropC: number,
    coastSdf: number,
    elevationM: number,
    cloudCoverage: number,
    warmFrontStrength: number,
    coldFrontStrength: number,
    windSouthMs: number,
    warmSector: number,
    coldSector: number,
    highFactor: number,
    tropicalEyeWarmth: number,
    tropicalEyewallCooling: number,
    coldPoolCoolingC: number,
    pwatMm: number | undefined,
    forceLand: boolean
  ): number {
    const landWeight = forceLand ? 1.0 : smoothstep(-24.0, 42.0, coastSdf);
    const coastalBleed = forceLand ? 0.0 : smoothstep(-165.0, 0.0, coastSdf) * (1.0 - landWeight);
    const clampedCloud = clamp(cloudCoverage, 0, 1);

    // Continental seasonal land-sea offset (land strongly warmer in summer, deeply freezing in winter)
    const latSeasonSign = Math.sin(clamp(effLatDeg / 54.0, -1, 1) * (Math.PI * 0.5));
    const seasonalPos = nhSeason * latSeasonSign; // +1 summer, -1 winter
    const continentalSeasonal =
      landWeight * (seasonalPos >= 0 ? seasonalPos * 4.2 : seasonalPos * 8.5) +
      coastalBleed * (seasonalPos >= 0 ? seasonalPos * 1.05 : seasonalPos * 1.65);

    // Subtropical arid desert regime (|lat| 15°..33°, low moisture):
    // amplifies daytime solar heating (32-37°C summer afternoons) and clear-sky nocturnal cooling (-8..11°C swing)
    const absLat = Math.abs(effLatDeg);
    const subtropBand = smoothstep(10.0, 18.0, absLat) * (1.0 - smoothstep(31.0, 39.0, absLat));
    let aridDryness = 0;
    if (subtropBand > 1e-4 && landWeight > 1e-4) {
      if (pwatMm !== undefined && Number.isFinite(pwatMm)) {
        aridDryness = clamp(smoothstep(40.0, 16.0, pwatMm) * (1.0 - 0.55 * clampedCloud), 0, 1);
      } else {
        aridDryness = clamp((1.0 - 0.85 * clampedCloud) * (0.65 + 0.35 * highFactor), 0, 1);
      }
    }
    const desertWeight = landWeight * subtropBand * aridDryness;
    const desertHeatBase = desertWeight * (0.55 + 0.95 * Math.max(0, seasonalPos));

    // Cloud cover damps diurnal heating/cooling swings; arid subtropical land has wider clear-sky swing
    const cloudDamp = 1.0 - 0.52 * clampedCloud;
    const diurnalAmp = 1.2 + (7.5 - 1.2) * landWeight + coastalBleed * 1.45 + desertWeight * 2.3;
    const diurnalDelta = diurnalIndex * diurnalAmp * cloudDamp;

    // Explicit nocturnal clear-sky longwave cooling vs. cloud greenhouse blanket (at night: diurnalIndex < 0)
    let nocturnalRadiative = 0;
    if (diurnalIndex < 0) {
      const nightFactor = -diurnalIndex;
      const landOrCalmBay = clamp(landWeight + coastalBleed * 0.55, 0, 1);
      const clearSkyFactor = smoothstep(0.32, 0.04, clampedCloud);
      const thickCloudFactor = smoothstep(0.45, 0.92, clampedCloud);
      // Clear skies allow extra longwave cooling (-1.4°C over land/calm bays, up to -2.1°C in arid desert)
      const clearCooling = -nightFactor * clearSkyFactor * landOrCalmBay * (1.4 + 0.7 * desertWeight);
      // Thick clouds trap outgoing longwave IR at night (+1.3°C greenhouse blanket)
      const cloudBlanket = nightFactor * thickCloudFactor * landOrCalmBay * 1.3;
      nocturnalRadiative = clearCooling + cloudBlanket;
    }

    // Subtle elevation lapse rate over hills (-6.5°C / km)
    const lapseDrop = !forceLand && elevationM > 0 ? elevationM * 0.0065 : 0;

    // Frontal & synoptic air-mass temperature contrast:
    //  - Warm Front / warm sector adds +3.5..+5.0°C
    //  - Cold Front / post-frontal cold sector drops -4.5..-7.0°C
    const warmSignal = clamp(Math.max(warmFrontStrength, warmSector * 0.92), 0, 1.15);
    const coldSignal = clamp(Math.max(coldFrontStrength, coldSector * 0.96), 0, 1.15);
    let frontalDelta = warmSignal * 4.4 - coldSignal * 5.9;

    // Warm-core Tropical Cyclone eye warmth (+2.2°C) vs. rain-cooled eyewall downdrafts (-2.4°C)
    const tropicalDelta = tropicalEyeWarmth * 2.2 - tropicalEyewallCooling * 2.4;

    // Meridional wind advection (poleward wind brings mild air, equatorward wind brings polar cold)
    const hemiSign = effLatDeg >= 0 ? 1 : -1;
    const polewardWindMs = -windSouthMs * hemiSign; // positive when blowing toward pole
    const meridAdvect = clamp(polewardWindMs * 0.14, -1.8, 1.4);
    frontalDelta += meridAdvect;

    // High-pressure clear-sky radiative bias (mild daytime warmth, crisp nighttime cooling)
    const highRadiative = highFactor * (0.9 * diurnalIndex + 0.35 * seasonalPos);

    // Cold Ekman upwelling cools overlying air only partially (~26%), preserving strong positive airSeaDeltaC!
    const upwellAirCooling = forceLand ? 0 : -upwellingDropC * 0.26;

    // Slight winter maritime air chill relative to warm water (cold air outbreaks over winter sea)
    const winterMaritimeBias = (1.0 - landWeight) * Math.min(0, seasonalPos) * 1.15;

    // Rain-cooled thunderstorm downdraft cold pool (up to -5.5°C)
    const coldPoolDelta = forceLand ? 0 : -clamp(coldPoolCoolingC, 0, 5.5);

    const airTemp =
      ambientSst +
      diurnalDelta +
      nocturnalRadiative +
      continentalSeasonal +
      desertHeatBase +
      frontalDelta +
      tropicalDelta +
      highRadiative +
      upwellAirCooling +
      winterMaritimeBias +
      coldPoolDelta -
      lapseDrop;

    return clamp(airTemp, -18.0, 38.0);
  }

  /**
   * Computes Dew Point (°C), Marine Advection Sea-Fog density [0..1],
   * Monin-Obukhov stability multipliers, and human-readable thermal label.
   */
  private computeMoistureFogAndStability(
    u: Vec3,
    simTimeSec: number,
    isLand: boolean,
    coastSdf: number,
    sstC: number,
    airTempC: number,
    upwellingDropC: number,
    cloudCoverage: number,
    precipitation: number,
    warmFrontStrength: number,
    highFactor: number,
    windSpeedMs: number,
    pwatMm?: number,
    diurnalIndex = 0,
    frontalLift = 0
  ): {
    dewPointC: number;
    airSeaDeltaC: number;
    marineFogDensity: number;
    fogKind: FogKind;
    lclMeters: number;
    lclNorm: number;
    capeJkg: number;
    cinJkg: number;
    stabilityGustFactor: number;
    stabilityWindFactor: number;
    thermalLabel: string;
  } {
    const airSeaDeltaC = airTempC - sstC;

    // Estimate near-surface relative humidity, coupled with live advected PWAT when attached
    const landWeight = smoothstep(-18.0, 40.0, coastSdf);
    let rh = 0.80 - 0.18 * landWeight;
    rh += 0.10 * clamp(cloudCoverage, 0, 1) + 0.10 * clamp(precipitation, 0, 1) + 0.08 * warmFrontStrength;
    rh -= 0.12 * highFactor * (0.4 + 0.6 * landWeight);

    if (pwatMm !== undefined && Number.isFinite(pwatMm)) {
      const pwatRh = clamp(pwatMm / Math.max(6.0, saturationPwatMm(airTempC)), 0.18, 0.99);
      rh = rh * 0.45 + pwatRh * 0.55;
    }

    // Over cold water, marine boundary-layer cooling drives RH smoothly toward saturation (100%)
    if (!isLand && airSeaDeltaC > 0) {
      const coolingSat = smoothstep(0.5, 5.2, airSeaDeltaC) * 0.18 + smoothstep(1.5, 5.5, upwellingDropC) * 0.09;
      rh += coolingSat;
    }
    rh = clamp(rh, 0.18, 0.992);

    // Magnus-Tetens dew point formula
    const a = 17.27;
    const b = 237.7;
    const gamma = (a * airTempC) / (b + airTempC) + Math.log(rh);
    const dewPointC = Math.min(airTempC, (b * gamma) / (a - gamma));
    const dewSpread = Math.max(0, airTempC - dewPointC);

    // Physical 4-level thermodynamic sounding (Espy LCL + parcel CAPE & CIN)
    const sounding = computeThermodynamicSounding(
      airTempC,
      dewPointC,
      airSeaDeltaC,
      highFactor,
      frontalLift,
      isLand
    );

    // Near-surface fog physics:
    //  1) Marine Advection Sea-Fog (warm moist air over cold water / upwelling)
    //  2) Arctic Sea Smoke / Steam Fog (frigid air airSeaDeltaC < -7.5°C over open warmer sea)
    //  3) Pre-Dawn Land Radiation Fog (clear calm nights/valleys near dew point)
    let marineFogDensity = 0;
    let fogKind: FogKind = 'none';

    if (!isLand) {
      // 1. Marine Advection Sea-Fog (warm humid air over cold water)
      const inversionTrigger = smoothstep(1.8, 5.8, airSeaDeltaC);
      const upwellBoost = smoothstep(1.6, 5.4, upwellingDropC) * smoothstep(1.1, 3.2, airSeaDeltaC) * 0.42;
      const moistureSupport = smoothstep(5.4, 0.7, dewSpread);

      let dawnCoastalBoost = 0;
      if (diurnalIndex < -0.35) {
        const dawnStrength = smoothstep(-0.35, -0.78, diurnalIndex);
        const calmWind = smoothstep(6.5, 2.2, windSpeedMs);
        const coolBayMask = smoothstep(-95.0, -8.0, coastSdf) * smoothstep(22.0, 11.0, sstC);
        const nearSatSupport = smoothstep(0.0, 2.4, airSeaDeltaC + 1.2) * (0.35 + 0.65 * moistureSupport);
        dawnCoastalBoost = dawnStrength * calmWind * coolBayMask * nearSatSupport * 0.34;
      }

      const windMixFactor = smoothstep(15.0, 8.0, windSpeedMs);
      const coastFade = smoothstep(0.0, -14.0, coastSdf);
      const rawAdvection =
        clamp(inversionTrigger * 0.92 + upwellBoost + dawnCoastalBoost, 0, 1) *
        (0.42 + 0.58 * moistureSupport) *
        windMixFactor;

      // 2. Arctic Sea Smoke (evaporation steam fog when frigid air blows over unfrozen water)
      const rawSeaSmoke =
        airSeaDeltaC < -7.0 && sstC > 0.2
          ? smoothstep(-7.0, -13.5, airSeaDeltaC) *
            smoothstep(0.2, 2.5, sstC) *
            smoothstep(16.0, 6.5, windSpeedMs) *
            0.82
          : 0.0;

      const rawFog = Math.max(rawAdvection, rawSeaSmoke);
      if (rawFog > 1e-4 && coastFade > 1e-4) {
        const drift = simTimeSec * 0.0032;
        const n1 = fbm2D(u.x * 11.5 + drift, u.z * 11.5 + u.y * 8.4 - drift * 0.55, 3);
        const n2 = fbm2D(u.z * 15.2 - drift * 0.75, u.y * 15.2 + u.x * 9.2 + 3.7, 2);
        const bankNoise = n1 * 0.65 + n2 * 0.35;
        const fogBankMask = smoothstep(-0.20, 0.34, bankNoise);
        marineFogDensity = clamp(rawFog * (0.12 + 1.02 * fogBankMask) * coastFade, 0, 1);
        if (marineFogDensity >= 0.12) {
          fogKind = rawSeaSmoke > rawAdvection ? 'sea-smoke' : 'advection';
        }
      }
    } else if (diurnalIndex < -0.35 && cloudCoverage < 0.42 && windSpeedMs < 4.5 && dewSpread < 3.4) {
      // 3. Pre-Dawn Land Radiation Fog (calm clear night radiative cooling to dew point)
      const nightStr = smoothstep(-0.35, -0.82, diurnalIndex);
      const clearStr = smoothstep(0.42, 0.08, cloudCoverage);
      const calmStr = smoothstep(4.5, 1.2, windSpeedMs);
      const satStr = smoothstep(3.4, 0.6, dewSpread);
      const rawRad = nightStr * clearStr * calmStr * satStr * 0.78;
      if (rawRad > 0.02) {
        const patch = smoothstep(-0.22, 0.35, fbm2D(u.x * 14.0, u.z * 14.0 + u.y * 11.0, 2));
        marineFogDensity = clamp(rawRad * (0.20 + 0.95 * patch), 0, 0.85);
        if (marineFogDensity >= 0.12) fogKind = 'radiation';
      }
    }

    // Monin-Obukhov boundary-layer stability multipliers on gusts & 10m wind coupling:
    let stabilityGustFactor: number;
    let stabilityWindFactor: number;
    if (airSeaDeltaC >= 0) {
      const s = Math.tanh(airSeaDeltaC / 4.2);
      stabilityGustFactor = 1.0 - 0.42 * s;
      stabilityWindFactor = 1.0 - 0.22 * s;
    } else {
      const uns = Math.tanh(-airSeaDeltaC / 4.5);
      stabilityGustFactor = 1.0 + 0.32 * uns;
      stabilityWindFactor = 1.0 + 0.12 * uns;
    }

    // Thermal / Fog / Stability regime classification
    let thermalLabel = 'Mild Maritime';
    if (marineFogDensity >= 0.32) {
      thermalLabel =
        fogKind === 'sea-smoke'
          ? 'Arctic Sea Smoke'
          : fogKind === 'radiation'
            ? 'Radiation Fog'
            : 'Advection Sea Fog';
    } else if (!isLand && upwellingDropC >= 3.0) {
      thermalLabel = 'Cold Upwelling';
    } else if (airTempC <= 1.0) {
      thermalLabel = 'Polar Cold Air';
    } else if (airSeaDeltaC >= 2.2) {
      thermalLabel = 'Thermal Inversion';
    } else if (airSeaDeltaC <= -2.2) {
      thermalLabel = 'Unstable Convective';
    }

    return {
      dewPointC,
      airSeaDeltaC,
      marineFogDensity,
      fogKind,
      lclMeters: sounding.lclMeters,
      lclNorm: sounding.lclNorm,
      capeJkg: sounding.capeJkg,
      cinJkg: sounding.cinJkg,
      stabilityGustFactor,
      stabilityWindFactor,
      thermalLabel,
    };
  }

  /**
   * Computes complete thermal, upwelling, advection sea-fog, stability, and coastal
   * sea-breeze / land-breeze sample at any 3D point on the miniature planet.
   */
  public sampleAtDir(
    dir: Vec3,
    dayOfYear: number,
    sunDir: Vec3,
    pressureSample: LocalWeatherSample,
    simTimeSec = this.lastSimTimeSec,
    pressure?: PlanetaryPressureField,
    localizedWeather = this.lastLocalizedWeather
  ): ThermalSample {
    const uVec = normalize3(dir);
    const geo = this.geography.sampleDir(uVec);
    const ll = dirToLatLon(uVec);
    const { effLatDeg, balticMask } = computeEffectiveClimateLat(ll.lat, ll.lon);
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const currentSstAnom = computeOceanCurrentSstAnomalyC(ll.lat, ll.lon);

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason, currentSstAnom);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);
    const coldWakeDropC = geo.isLand ? 0 : this.sampleColdWakeUV(u, v);
    const minSst = 0.2 - 2.0 * computePolarSeaIceFactor(effLatDeg, nhSeason);
    const sstC = clamp(ambientSst - upwellingDropC - coldWakeDropC, minSst, 30.8);
    const pwatMm = this.moisture ? this.moisture.sampleAtUV(u, v).pwatMm : undefined;

    let coldPoolCoolingC = 0;
    if (this.convectiveCells && this.convectiveCells.hasCellNear(uVec)) {
      coldPoolCoolingC = this.convectiveCells.evaluateAtDir(uVec, this.tmpConvEval).coldPoolCoolingC;
    }

    const frame = getTangentFrame(uVec);
    const diurnalIndex = computeDiurnalIndex(uVec, frame.east.x, frame.east.z, sunDir);
    const activePressure = pressure ?? this.lastPressure;
    const sector = this.computeCycloneSectorDeltaC(uVec, activePressure, localizedWeather);

    const airTempC = this.computeAirTempCore(
      diurnalIndex,
      effLatDeg,
      nhSeason,
      ambientSst,
      upwellingDropC,
      geo.coastSdf,
      geo.elevation,
      pressureSample.cloudCoverage,
      pressureSample.warmFrontStrength,
      pressureSample.coldFrontStrength,
      pressureSample.windSouthMs,
      sector.warmSector,
      sector.coldSector,
      sector.highFactor,
      sector.tropicalEyeWarmth,
      sector.tropicalEyewallCooling,
      coldPoolCoolingC,
      pwatMm,
      false
    );

    const windSpeedMs = Math.hypot(pressureSample.windEastMs, pressureSample.windSouthMs);
    const frontalLift = clamp(
      Math.max(pressureSample.coldFrontStrength, pressureSample.tropicalBandStrength, pressureSample.orographicLift * 0.5),
      0,
      1
    );

    const {
      dewPointC,
      airSeaDeltaC,
      marineFogDensity,
      fogKind,
      lclMeters,
      lclNorm,
      capeJkg,
      cinJkg,
      stabilityGustFactor,
      stabilityWindFactor,
      thermalLabel,
    } = this.computeMoistureFogAndStability(
      uVec,
      simTimeSec,
      geo.isLand,
      geo.coastSdf,
      sstC,
      airTempC,
      upwellingDropC,
      pressureSample.cloudCoverage,
      pressureSample.precipitation,
      pressureSample.warmFrontStrength,
      sector.highFactor,
      windSpeedMs,
      pwatMm,
      diurnalIndex,
      frontalLift
    );

    // Real temperature-driven coastal sea-breeze / land-breeze velocity (m/s) from local (T_land - T_sst)
    let seaBreezeE = 0;
    let seaBreezeS = 0;
    const coastEnv =
      geo.coastSdf < 0
        ? smoothstep(-240.0, -24.0, geo.coastSdf)
        : 1.0 - smoothstep(10.0, 140.0, geo.coastSdf);

    if (coastEnv > 1e-4) {
      const tLandLocal = this.computeAirTempCore(
        diurnalIndex,
        effLatDeg,
        nhSeason,
        ambientSst,
        0,
        geo.coastSdf,
        0,
        pressureSample.cloudCoverage,
        pressureSample.warmFrontStrength,
        pressureSample.coldFrontStrength,
        pressureSample.windSouthMs,
        sector.warmSector,
        sector.coldSector,
        sector.highFactor,
        sector.tropicalEyeWarmth,
        sector.tropicalEyewallCooling,
        0,
        pwatMm,
        true
      );
      const landSeaDiffC = tLandLocal - sstC;
      // Daytime sea breeze (T_land > T_sst -> onshore) is deeper/stronger than nocturnal land breeze
      const rawBreezeMs =
        landSeaDiffC >= 0
          ? Math.min(4.8, landSeaDiffC * 0.42)
          : Math.max(-2.6, landSeaDiffC * 0.24);
      // Strong synoptic gales partially overwhelm mesoscale sea-breeze circulation
      const synopticAllow = 1.0 - 0.65 * smoothstep(9.0, 17.0, windSpeedMs);
      const breezeSpeed = rawBreezeMs * coastEnv * synopticAllow;

      if (Math.abs(breezeSpeed) > 1e-4) {
        const { nE, nS } = this.geography.sampleCoastNormalLocal(uVec);
        // Subtle Coriolis veering (~18° right in N. Hemi, left in S. Hemi)
        const hemiSign = uVec.y >= 0 ? 1 : -1;
        const coriolisWeight = smoothstep(0.08, 0.38, Math.abs(uVec.y));
        const veerRad = 18.0 * DEG2RAD * hemiSign * coriolisWeight;
        const ca = Math.cos(veerRad);
        const sa = Math.sin(veerRad);
        seaBreezeE = (nE * ca - nS * sa) * breezeSpeed;
        seaBreezeS = (nE * sa + nS * ca) * breezeSpeed;
      }
    }

    return {
      sstC,
      airTempC,
      dewPointC,
      airSeaDeltaC,
      upwellingDropC,
      marineFogDensity,
      fogKind,
      lclMeters,
      lclNorm,
      capeJkg,
      cinJkg,
      stabilityGustFactor,
      stabilityWindFactor,
      seaBreezeE,
      seaBreezeS,
      thermalLabel,
    };
  }

  /**
   * Rebuilds the live 128x64 equirectangular RGBA8 thermal & sea-fog texture:
   *   R = normalized SST (sstC + 2) / 34
   *   G = normalized Air Temp (airTempC + 10) / 48
   *   B = marineFogDensity [0..1] (Advection Sea Fog + Arctic Sea Smoke + Radiation Fog)
   *   A = normalized atmospheric instability clamp(0.5 - airSeaDeltaC / 14, 0, 1)
   */
  private rebuildThermalTexture(
    simTimeSec: number,
    dayOfYear: number,
    sunDir: Vec3,
    pressure: PlanetaryPressureField | null,
    localizedWeather: boolean
  ): void {
    const count = this.texWidth * this.texHeight;
    const data = this.thermalData;
    const lclGrid = this.lclNormGrid;
    const weatherData = pressure && pressure.texWidth === this.texWidth && pressure.texHeight === this.texHeight
      ? pressure.weatherData
      : null;
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const moisture = this.moisture;
    const convective = this.convectiveCells;
    const tmpConv = this.tmpConvEval;
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    for (let idx = 0; idx < count; idx++) {
      tmpDir.x = this.texDirs[idx * 3 + 0];
      tmpDir.y = this.texDirs[idx * 3 + 1];
      tmpDir.z = this.texDirs[idx * 3 + 2];

      const sdf = this.texSdf[idx];
      const isLand = sdf >= 0;
      const effLatDeg = this.texEffLatDeg[idx];
      const balticMask = this.texBalticMask[idx];
      const u = this.texU[idx];
      const v = this.texV[idx];

      const ambientSst = this.computeAmbientSstC(
        effLatDeg,
        balticMask,
        this.texDepth[idx],
        nhSeason,
        this.texCurrentSstAnom[idx]
      );
      const upwellingDropC = isLand ? 0 : this.sampleUpwellingUV(u, v, sdf);
      const coldWakeDropC = isLand ? 0 : this.sampleColdWakeUV(u, v);
      const minSst = 0.2 - 2.0 * computePolarSeaIceFactor(effLatDeg, nhSeason);
      const sstC = clamp(ambientSst - upwellingDropC - coldWakeDropC, minSst, 30.8);

      const p = idx * 4;
      const cloudCoverage = weatherData ? weatherData[p + 0] / 255.0 : 0.35;
      const precipitation = weatherData ? weatherData[p + 2] / 255.0 : 0.0;
      const windSpeedMs = weatherData ? (weatherData[p + 3] / 255.0) * 24.0 : 5.5;

      const pwatMm = moisture ? moisture.sampleAtUV(u, v).pwatMm : undefined;
      let coldPoolCoolingC = 0;
      if (convective && convective.hasCellNear(tmpDir)) {
        coldPoolCoolingC = convective.evaluateAtDir(tmpDir, tmpConv).coldPoolCoolingC;
      }

      const diurnalIndex = computeDiurnalIndex(tmpDir, this.texEastX[idx], this.texEastZ[idx], sunDir);
      const sector = this.computeCycloneSectorDeltaC(tmpDir, pressure, localizedWeather);

      const airTempC = this.computeAirTempCore(
        diurnalIndex,
        effLatDeg,
        nhSeason,
        ambientSst,
        upwellingDropC,
        sdf,
        this.texElev[idx],
        cloudCoverage,
        sector.warmSector * 0.85,
        sector.coldSector * 0.85,
        0,
        sector.warmSector,
        sector.coldSector,
        sector.highFactor,
        sector.tropicalEyeWarmth,
        sector.tropicalEyewallCooling,
        coldPoolCoolingC,
        pwatMm,
        false
      );

      const { airSeaDeltaC, marineFogDensity, lclNorm } = this.computeMoistureFogAndStability(
        tmpDir,
        simTimeSec,
        isLand,
        sdf,
        sstC,
        airTempC,
        upwellingDropC,
        cloudCoverage,
        precipitation,
        sector.warmSector * 0.85,
        sector.highFactor,
        windSpeedMs,
        pwatMm,
        diurnalIndex,
        sector.coldSector * 0.8
      );

      lclGrid[idx] = lclNorm;

      const rNorm = clamp((sstC + 2.0) / 34.0, 0, 1);
      const gNorm = clamp((airTempC + 10.0) / 48.0, 0, 1);
      const bNorm = clamp(marineFogDensity, 0, 1);
      const aNorm = clamp(0.5 - airSeaDeltaC / 14.0, 0, 1);

      data[p + 0] = Math.round(rNorm * 255);
      data[p + 1] = Math.round(gNorm * 255);
      data[p + 2] = Math.round(bNorm * 255);
      data[p + 3] = Math.round(aNorm * 255);
    }

    this.thermalTexVersion++;
  }

  /**
   * Returns a navigable water coordinate (lat, lon) inside the strongest active
   * coastal marine advection sea-fog bank, biased softly toward `nearDir`.
   */
  public getBestFogBankLatLon(nearDir: Vec3): { lat: number; lon: number } {
    const refDir = normalize3(nearDir);
    const count = this.texWidth * this.texHeight;
    let bestIdx = -1;
    let bestScore = -1e9;
    let bestFog = 0;

    for (let idx = 0; idx < count; idx++) {
      const sdf = this.texSdf[idx];
      if (sdf >= -14.0) continue; // Ensure navigable water

      const fog = this.thermalData[idx * 4 + 2] / 255.0;
      if (fog < 0.06) continue;

      const dx = this.texDirs[idx * 3 + 0];
      const dy = this.texDirs[idx * 3 + 1];
      const dz = this.texDirs[idx * 3 + 2];
      const align = dx * refDir.x + dy * refDir.y + dz * refDir.z;
      const coastalBonus = sdf > -190.0 ? 0.18 : 0.0;
      const balticBonus = this.texBalticMask[idx] * 0.14;
      const score = fog * 2.5 + align * 0.28 + coastalBonus + balticBonus;

      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
        bestFog = fog;
      }
    }

    if (bestIdx >= 0 && bestFog >= 0.08) {
      const candidate: Vec3 = {
        x: this.texDirs[bestIdx * 3 + 0],
        y: this.texDirs[bestIdx * 3 + 1],
        z: this.texDirs[bestIdx * 3 + 2],
      };
      const safeWater = this.geography.clampDirToNearestWater(candidate);
      return dirToLatLon(safeWater);
    }

    // Fallback (e.g. winter or extreme global gale): strongest active coastal upwelling cell or Gotland West
    let bestUpIdx = -1;
    let bestUpScore = -1e9;
    const uCount = this.upwellingWidth * this.upwellingHeight;
    for (let i = 0; i < uCount; i++) {
      if (this.upwellCoastalMask[i] === 0) continue;
      const drop = this.upwellingGrid[i];
      if (drop < 0.5) continue;
      const align =
        this.upwellDirs[i * 3 + 0] * refDir.x +
        this.upwellDirs[i * 3 + 1] * refDir.y +
        this.upwellDirs[i * 3 + 2] * refDir.z;
      const score = drop * 0.35 + align * 0.25;
      if (score > bestUpScore) {
        bestUpScore = score;
        bestUpIdx = i;
      }
    }

    if (bestUpIdx >= 0) {
      const candidate: Vec3 = {
        x: this.upwellDirs[bestUpIdx * 3 + 0],
        y: this.upwellDirs[bestUpIdx * 3 + 1],
        z: this.upwellDirs[bestUpIdx * 3 + 2],
      };
      return dirToLatLon(this.geography.clampDirToNearestWater(candidate));
    }

    // Ultimate fallback: Gotland West (Visby) navigable coastal water
    return dirToLatLon(this.geography.clampDirToNearestWater(latLonToDir(57.2, 17.8)));
  }
}
