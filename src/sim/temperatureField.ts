import { BalticGeography } from './balticGeography';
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

// Matching Hero Baltic Basin projection bounds from balticGeography.ts
const REAL_BALTIC_LAT_MIN = 53.3;
const REAL_BALTIC_LAT_MAX = 66.2;
const PLANET_BALTIC_LON_MIN = -46.0;
const PLANET_BALTIC_LON_MAX = 46.0;
const PLANET_BALTIC_LAT_MIN = -4.0;
const PLANET_BALTIC_LAT_MAX = 60.0;

export interface ThermalSample {
  /** Sea Surface Temperature in °C (typical range ~1..26°C) */
  sstC: number;
  /** 2m Air Temperature in °C (typical range ~-8..30°C) */
  airTempC: number;
  /** Dew Point temperature in °C (<= airTempC) */
  dewPointC: number;
  /** Air minus Sea temperature difference (airTempC - sstC): >0 stable inversion, <0 unstable convective */
  airSeaDeltaC: number;
  /** Local Ekman coastal upwelling cooling anomaly in °C (0..10°C) */
  upwellingDropC: number;
  /** Localized marine advection sea-fog density [0..1] */
  marineFogDensity: number;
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

/**
 * Computes effective climatological latitude (degrees) and smooth Baltic basin weight [0..1].
 * Maps the prominent miniature-planet Baltic Sea hero region smoothly to real Baltic latitudes
 * (53.3°N..66.2°N) while keeping the rest of the miniature globe on true planetary latitudes.
 */
function computeEffectiveClimateLat(latDeg: number, lonDeg: number): { effLatDeg: number; balticMask: number } {
  const lonIn =
    smoothstep(PLANET_BALTIC_LON_MIN - 9.0, PLANET_BALTIC_LON_MIN + 3.0, lonDeg) *
    (1.0 - smoothstep(PLANET_BALTIC_LON_MAX - 3.0, PLANET_BALTIC_LON_MAX + 9.0, lonDeg));
  const latIn =
    smoothstep(PLANET_BALTIC_LAT_MIN - 8.0, PLANET_BALTIC_LAT_MIN + 3.0, latDeg) *
    (1.0 - smoothstep(PLANET_BALTIC_LAT_MAX - 3.0, PLANET_BALTIC_LAT_MAX + 8.0, latDeg));
  const balticMask = lonIn * latIn;

  if (balticMask <= 1e-4) {
    return { effLatDeg: latDeg, balticMask: 0 };
  }

  const ty = clamp((latDeg - PLANET_BALTIC_LAT_MIN) / (PLANET_BALTIC_LAT_MAX - PLANET_BALTIC_LAT_MIN), 0, 1);
  const realBalticLat = REAL_BALTIC_LAT_MIN + ty * (REAL_BALTIC_LAT_MAX - REAL_BALTIC_LAT_MIN);
  return {
    effLatDeg: latDeg + (realBalticLat - latDeg) * balticMask,
    balticMask,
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

  /** Live 128x64 RGBA8 Thermal & Fog GPU DataTexture buffer:
   *   R = normalized SST (sstC + 2) / 34
   *   G = normalized Air Temp (airTempC + 10) / 48
   *   B = marineFogDensity [0..1]
   *   A = normalized atmospheric instability clamp(0.5 - airSeaDeltaC / 14, 0, 1)
   */
  public readonly texWidth = 128;
  public readonly texHeight = 64;
  public readonly thermalData: Uint8Array;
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

  private accumUpdateSec = 99;
  private lastPressure: PlanetaryPressureField | null = null;
  private lastLocalizedWeather = true;
  private lastSimTimeSec = 0;

  constructor(geography: BalticGeography) {
    this.geography = geography;

    const uCount = this.upwellingWidth * this.upwellingHeight;
    this.upwellingGrid = new Float32Array(uCount);
    this.upwellDirs = new Float32Array(uCount * 3);
    this.upwellSdf = new Float32Array(uCount);
    this.upwellNormE = new Float32Array(uCount);
    this.upwellNormS = new Float32Array(uCount);
    this.upwellEffLatDeg = new Float32Array(uCount);
    this.upwellCoastalMask = new Uint8Array(uCount);
    this.upwellIsWater = new Uint8Array(uCount);
    this.upwellSeedBaseline = new Float32Array(uCount);

    // Classic Baltic summer upwelling centers: Eastern Sweden coast & Gotland West (Visby)
    const swedenSeedDir = latLonToDir(19.5, -11.4);
    const gotlandWestSeedDir = latLonToDir(17.2, -8.8);
    const olandSeedDir = latLonToDir(13.2, -13.2);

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

          // Seed realistic baseline summer upwelling along Eastern Sweden & Gotland West coast
          const angSwe = Math.acos(clamp(dot3(dir, swedenSeedDir), -1, 1));
          const angGot = Math.acos(clamp(dot3(dir, gotlandWestSeedDir), -1, 1));
          const angOla = Math.acos(clamp(dot3(dir, olandSeedDir), -1, 1));
          const seedEnv = Math.max(
            Math.exp(-Math.pow(angSwe / 0.16, 2.0)) * 5.6,
            Math.exp(-Math.pow(angGot / 0.14, 2.0)) * 6.0,
            Math.exp(-Math.pow(angOla / 0.12, 2.0)) * 4.4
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
      }
    }

    // Populate initial thermal texture at default Midsummer afternoon sun so frame 0 is immediately valid
    this.rebuildThermalTexture(0, 172, normalize3({ x: -0.35, y: 0.52, z: 0.78 }), null, true);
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
    localizedWeather = true
  ): void {
    const safeDt = clamp(dt, 0, 0.12);
    this.lastPressure = pressure;
    this.lastLocalizedWeather = localizedWeather;
    this.lastSimTimeSec = simTimeSec;

    this.accumUpdateSec += safeDt;
    if (this.accumUpdateSec >= 0.125) {
      const stepDt = this.accumUpdateSec;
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
   * Computes baseline un-upwelled Sea Surface Temperature (°C) from latitude, season & shelf depth.
   */
  private computeAmbientSstC(effLatDeg: number, balticMask: number, depthM: number, nhSeason: number): number {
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

    return clamp(latBaseline + seasonalShift + shelfShift, 0.2, 28.5);
  }

  /**
   * Computes Sea Surface Temperature in °C at any 3D point on the globe:
   *  - Latitude baseline (25°C equator -> 14°C mid-lat -> 0.5°C polar)
   *  - Hemisphere-inverted seasonal cycle (Midsummer Baltic ~18-20°C, Autumn ~12°C, Winter ~2°C)
   *  - Shallow-shelf summer warming / winter cooling
   *  - Minus local Ekman coastal upwelling drop
   */
  public sampleSstC(dir: Vec3, dayOfYear: number): number {
    const uVec = normalize3(dir);
    const geo = this.geography.sampleDir(uVec);
    const ll = dirToLatLon(uVec);
    const { effLatDeg, balticMask } = computeEffectiveClimateLat(ll.lat, ll.lon);
    const nhSeason = computeNhSeasonWave(dayOfYear);

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);
    return clamp(ambientSst - upwellingDropC, 0.2, 28.5);
  }

  /**
   * Computes synoptic warm-sector / cold-sector air-mass temperature anomaly (°C)
   * from nearby cyclones in `pressure.centers` (Norwegian Cyclone Model).
   */
  private computeCycloneSectorDeltaC(
    u: Vec3,
    pressure: PlanetaryPressureField | null,
    localizedWeather: boolean
  ): { warmSector: number; coldSector: number; highFactor: number } {
    if (!pressure || !localizedWeather) {
      return { warmSector: 0, coldSector: 0, highFactor: 0 };
    }

    let warmSector = 0;
    let coldSector = 0;
    let highFactor = 0;

    for (let i = 0; i < pressure.centers.length; i++) {
      const c = pressure.centers[i];
      const cosAng = clamp(dot3(u, c.dir), -1, 1);
      const r = Math.acos(cosAng);
      if (r > 1.05) continue;

      if (c.type === 'H') {
        highFactor = Math.max(highFactor, Math.exp(-Math.pow(r / (c.radiusRad * 0.95), 2.0)));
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
    };
  }

  /**
   * Computes 2m Air Temperature in °C at any 3D point on the globe:
   *  - Maritime baseline + continental summer/winter contrast over land
   *  - 24h diurnal solar cycle with ~2h afternoon thermal lag (±7.5°C land vs ±1.2°C open sea)
   *  - Frontal air-mass contrast (+3.5..+5°C warm front/sector, -4.5..-7°C cold front/behind cyclone)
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

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);

    const frame = getTangentFrame(uVec);
    const activePressure = pressure ?? this.lastPressure;
    const sector = this.computeCycloneSectorDeltaC(uVec, activePressure, localizedWeather);

    return this.computeAirTempCore(
      uVec,
      frame.east.x,
      frame.east.z,
      sunDir,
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
      false
    );
  }

  /**
   * Core 2m air temperature evaluator shared by both point sampling and the 128x64 GPU texture builder.
   * When `forceLand = true`, evaluates the local coastal land temperature `T_land` for sea-breeze forcing.
   */
  private computeAirTempCore(
    u: Vec3,
    eastX: number,
    eastZ: number,
    sunDir: Vec3,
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
    forceLand: boolean
  ): number {
    const landWeight = forceLand ? 1.0 : smoothstep(-24.0, 42.0, coastSdf);
    const coastalBleed = forceLand ? 0.0 : smoothstep(-165.0, 0.0, coastSdf) * (1.0 - landWeight);

    // 24h diurnal solar cycle with ~2.2h afternoon thermal lag (warmest ~14:30, coldest ~05:00)
    const cosZ = dot3(u, sunDir);
    const sunEast = sunDir.x * eastX + sunDir.z * eastZ;
    // Rotate solar phase ~33° toward afternoon (-sunEast = sun in west)
    const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;
    const diurnalIndex = clamp(laggedSun * 1.18, -1, 1);

    // Cloud cover damps diurnal heating/cooling swings
    const cloudDamp = 1.0 - 0.52 * clamp(cloudCoverage, 0, 1);
    const diurnalAmp = 1.2 + (7.5 - 1.2) * landWeight + coastalBleed * 1.45;
    const diurnalDelta = diurnalIndex * diurnalAmp * cloudDamp;

    // Continental seasonal land-sea offset (land warmer in summer, significantly colder in winter)
    const latSeasonSign = Math.sin(clamp(effLatDeg / 54.0, -1, 1) * (Math.PI * 0.5));
    const seasonalPos = nhSeason * latSeasonSign; // +1 summer, -1 winter
    const continentalSeasonal =
      landWeight * (seasonalPos >= 0 ? seasonalPos * 2.8 : seasonalPos * 6.2) +
      coastalBleed * (seasonalPos >= 0 ? seasonalPos * 0.75 : seasonalPos * 1.25);

    // Subtle elevation lapse rate over hills (-6.5°C / km)
    const lapseDrop = !forceLand && elevationM > 0 ? elevationM * 0.0065 : 0;

    // Frontal & synoptic air-mass temperature contrast:
    //  - Warm Front / warm sector adds +3.5..+5.0°C
    //  - Cold Front / post-frontal cold sector drops -4.5..-7.0°C
    const warmSignal = clamp(Math.max(warmFrontStrength, warmSector * 0.92), 0, 1.15);
    const coldSignal = clamp(Math.max(coldFrontStrength, coldSector * 0.96), 0, 1.15);
    let frontalDelta = warmSignal * 4.4 - coldSignal * 5.9;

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

    const airTemp =
      ambientSst +
      diurnalDelta +
      continentalSeasonal +
      frontalDelta +
      highRadiative +
      upwellAirCooling +
      winterMaritimeBias -
      lapseDrop;

    return clamp(airTemp, -12.0, 34.0);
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
    windSpeedMs: number
  ): {
    dewPointC: number;
    airSeaDeltaC: number;
    marineFogDensity: number;
    stabilityGustFactor: number;
    stabilityWindFactor: number;
    thermalLabel: string;
  } {
    const airSeaDeltaC = airTempC - sstC;

    // Estimate near-surface relative humidity [0.28..0.99]
    const landWeight = smoothstep(-18.0, 40.0, coastSdf);
    let rh = 0.80 - 0.18 * landWeight;
    rh += 0.10 * clamp(cloudCoverage, 0, 1) + 0.10 * clamp(precipitation, 0, 1) + 0.08 * warmFrontStrength;
    rh -= 0.12 * highFactor * (0.4 + 0.6 * landWeight);

    // Over cold water, marine boundary-layer cooling drives RH smoothly toward saturation (100%)
    if (!isLand && airSeaDeltaC > 0) {
      const coolingSat = smoothstep(0.5, 5.2, airSeaDeltaC) * 0.18 + smoothstep(1.5, 5.5, upwellingDropC) * 0.09;
      rh += coolingSat;
    }
    rh = clamp(rh, 0.25, 0.992);

    // Magnus-Tetens dew point formula
    const a = 17.27;
    const b = 237.7;
    const gamma = (a * airTempC) / (b + airTempC) + Math.log(rh);
    const dewPointC = Math.min(airTempC, (b * gamma) / (a - gamma));

    // Marine Advection Sea-Fog (strictly over water)
    let marineFogDensity = 0;
    if (!isLand) {
      // Triggered when warm humid air flows over cold water (airSeaDeltaC > +1.8°C)
      const inversionTrigger = smoothstep(1.8, 5.8, airSeaDeltaC);
      const upwellBoost = smoothstep(1.6, 5.4, upwellingDropC) * smoothstep(1.1, 3.2, airSeaDeltaC) * 0.42;
      const dewSpread = Math.max(0, airTempC - dewPointC);
      const moistureSupport = smoothstep(5.4, 0.7, dewSpread);

      // Gentle wind-mixing dissipation above ~24 kt (~12.3 m/s): smoothstep(15, 8, windSpeedMs)
      const windMixFactor = smoothstep(15.0, 8.0, windSpeedMs);

      // Coherent 3D spherical patchiness so fog forms distinct, navigable drifting banks
      const drift = simTimeSec * 0.0032;
      const n1 = fbm2D(u.x * 11.5 + drift, u.z * 11.5 + u.y * 8.4 - drift * 0.55, 3);
      const n2 = fbm2D(u.z * 15.2 - drift * 0.75, u.y * 15.2 + u.x * 9.2 + 3.7, 2);
      const bankNoise = n1 * 0.65 + n2 * 0.35;
      const fogBankMask = smoothstep(-0.20, 0.34, bankNoise);

      const coastFade = smoothstep(0.0, -14.0, coastSdf);
      const rawFog =
        clamp(inversionTrigger * 0.92 + upwellBoost, 0, 1) *
        (0.42 + 0.58 * moistureSupport) *
        windMixFactor;

      marineFogDensity = clamp(rawFog * (0.12 + 1.02 * fogBankMask) * coastFade, 0, 1);
    }

    // Monin-Obukhov boundary-layer stability multipliers on gusts & 10m wind coupling:
    //  - Cold inversion (airSeaDeltaC > 0): gusts ~0.58, 10m wind ~0.78
    //  - Neutral (airSeaDeltaC == 0): 1.00 / 1.00
    //  - Unstable warm water (airSeaDeltaC < 0): gusts ~1.32, 10m wind ~1.12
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
    if (marineFogDensity >= 0.35) {
      thermalLabel = 'Advection Sea Fog';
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

    const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, geo.depth, nhSeason);
    const { u, v } = dirToEquirectUV(uVec);
    const upwellingDropC = geo.isLand ? 0 : this.sampleUpwellingUV(u, v, geo.coastSdf);
    const sstC = clamp(ambientSst - upwellingDropC, 0.2, 28.5);

    const frame = getTangentFrame(uVec);
    const activePressure = pressure ?? this.lastPressure;
    const sector = this.computeCycloneSectorDeltaC(uVec, activePressure, localizedWeather);

    const airTempC = this.computeAirTempCore(
      uVec,
      frame.east.x,
      frame.east.z,
      sunDir,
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
      false
    );

    const windSpeedMs = Math.hypot(pressureSample.windEastMs, pressureSample.windSouthMs);

    const {
      dewPointC,
      airSeaDeltaC,
      marineFogDensity,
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
      windSpeedMs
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
        uVec,
        frame.east.x,
        frame.east.z,
        sunDir,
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
   *   B = marineFogDensity [0..1]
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
    const weatherData = pressure && pressure.texWidth === this.texWidth && pressure.texHeight === this.texHeight
      ? pressure.weatherData
      : null;
    const nhSeason = computeNhSeasonWave(dayOfYear);
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    for (let idx = 0; idx < count; idx++) {
      tmpDir.x = this.texDirs[idx * 3 + 0];
      tmpDir.y = this.texDirs[idx * 3 + 1];
      tmpDir.z = this.texDirs[idx * 3 + 2];

      const sdf = this.texSdf[idx];
      const isLand = sdf >= 0;
      const effLatDeg = this.texEffLatDeg[idx];
      const balticMask = this.texBalticMask[idx];

      const ambientSst = this.computeAmbientSstC(effLatDeg, balticMask, this.texDepth[idx], nhSeason);
      const upwellingDropC = isLand ? 0 : this.sampleUpwellingUV(this.texU[idx], this.texV[idx], sdf);
      const sstC = clamp(ambientSst - upwellingDropC, 0.2, 28.5);

      const p = idx * 4;
      const cloudCoverage = weatherData ? weatherData[p + 0] / 255.0 : 0.35;
      const precipitation = weatherData ? weatherData[p + 2] / 255.0 : 0.0;
      const windSpeedMs = weatherData ? (weatherData[p + 3] / 255.0) * 24.0 : 5.5;

      const sector = this.computeCycloneSectorDeltaC(tmpDir, pressure, localizedWeather);

      const airTempC = this.computeAirTempCore(
        tmpDir,
        this.texEastX[idx],
        this.texEastZ[idx],
        sunDir,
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
        false
      );

      const { airSeaDeltaC, marineFogDensity } = this.computeMoistureFogAndStability(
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
        windSpeedMs
      );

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
    return dirToLatLon(this.geography.clampDirToNearestWater(latLonToDir(17.5, -8.5)));
  }
}
