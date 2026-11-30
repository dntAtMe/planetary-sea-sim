import { BalticGeography } from './balticGeography';
import type { PlanetaryTemperatureField } from './temperatureField';
import { Vec3 } from './types';
import { angleDiffRad, clamp, fbm2D, smoothstep } from './noise';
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

export type PrecipPhase = 'none' | 'rain' | 'sleet' | 'snow';

export interface PressureSystemCenter {
  id: string;
  /** 'L' = Low-pressure Cyclone (stormy, fronts, CCW in N.Hemi), 'H' = High-pressure Anticyclone (calm, clear) */
  type: 'L' | 'H';
  /** Current unit direction on the miniature planet */
  dir: Vec3;
  /** Pressure anomaly in hPa (negative for Low e.g. -42 hPa, positive for High e.g. +24 hPa) */
  deltaHpa: number;
  /** Angular radius on sphere in radians (~0.38..0.58 rad) */
  radiusRad: number;
  /** Eastward zonal drift speed (rad/sec) */
  driftLonRate: number;
  /** Current lat/lon (degrees) */
  lat: number;
  lon: number;
  /** Base meander latitude */
  baseLat: number;
  /** Lifecycle maturity & baroclinic vigor [0.58..1.18] affecting frontal sharpness & storm strength */
  intensity: number;
  /** Phase offset for subtle frontal rotation/wobble */
  frontPhase: number;
  /**
   * Norwegian Cyclone Model lifecycle age [0..1]:
   *  - 0.00..0.28: Incipient Wave (wide warm sector, rapid deepening)
   *  - 0.28..0.68: Mature Cyclone (peak storm intensity, sharpest cold-front squalls)
   *  - 0.68..0.98: Occluded Stage (cold front overtakes warm front, bent-back occluded front wraps core)
   *  - >= 1.00: Wraps smoothly back into a fresh wave along the polar front
   */
  lifecycleAge: number;
}

export interface LocalWeatherSample {
  /** Sea-level atmospheric pressure in hPa (standard = 1013 hPa) */
  pressureHpa: number;
  /** Local synoptic wind East component (m/s) derived from PGF + Coriolis + frontal squall */
  windEastMs: number;
  /** Local synoptic wind South component (m/s) */
  windSouthMs: number;
  /** Local cloud coverage [0..1] (0 = crystal clear High, 1 = dense storm wall) */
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
  /** Convective Available Potential Energy (CAPE) proxy [0..1] — gates lightning & pop-up thunderstorms */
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
  frame: TangentFrame;
  kin: FrontKinematics;
  str: number;
}

/**
 * Physically-grounded Localized Planetary Weather & Norwegian Cyclone Front Engine.
 *
 * Instead of uniform global weather across the whole planet, distinct weather regimes
 * coexist simultaneously on the miniature globe:
 *  - Full Norwegian Cyclone Lifecycle ('L'): Incipient Wave -> Mature Cyclone -> Occluded Stage
 *    with comma-shaped cloud heads, trailing Cold Front cumulonimbus squall walls & arcus shelf clouds,
 *    broad Warm Front nimbostratus shields, bent-back Occluded Fronts, and clear stratospheric Dry Slots!
 *  - Two-way Baroclinic & Latent-Heat SST/Land feedback: cyclones deepen over warm oceans with strong
 *    horizontal temperature gradients and starve/fill over dry continental interiors & polar ice!
 *  - High-Pressure Anticyclones ('H') with subsiding dry air, 2-6 kt calm seas & sunny blue skies!
 *  - Real CAPE & moisture-gated precipitation + standalone tropical / afternoon pop-up thunderstorms!
 *  - Orographic mountain lift & lee-side Foehn/Chinook rain shadows from real NASA topography!
 *  - Precipitation phase (rain/sleet/snow) & Sea-Effect / Lake-Effect Snow bands over warmer unfrozen seas!
 *  - Live 128x64 equirectangular RGBA Weather Map (Nubis standard: R=Coverage, G=Type, B=Precip, A=Wind)
 *    plus companion 128x64 extraWeatherData (R=CAPE, G=SnowFraction, B=ShelfCloud, A=OccludedFront).
 */
export class PlanetaryPressureField {
  public readonly centers: PressureSystemCenter[] = [];

  /** GPU-packed cyclone centers (up to 6 centers x vec4: dirX, dirY, dirZ, signedStrength) */
  public readonly gpuCenters = new Float32Array(6 * 4);

  /** Equirectangular Nubis Weather Texture (128x64 RGBA8): R=coverage, G=cloudType, B=precip, A=windNorm */
  public readonly texWidth = 128;
  public readonly texHeight = 64;
  public readonly weatherData: Uint8Array;
  /**
   * Companion 128x64 RGBA8 mesoscale/convective weather texture:
   *   R = CAPE [0..1]
   *   G = snowFraction [0..1]
   *   B = shelfCloudFactor [0..1]
   *   A = occludedFrontStrength [0..1]
   */
  public readonly extraWeatherData: Uint8Array;
  /** Signed 128x64 orographic lift / Foehn rain-shadow field [-1..+1] */
  public readonly orographicLiftGrid: Float32Array;
  public weatherTexVersion = 1;

  private readonly geography: BalticGeography | null;
  private temperature: PlanetaryTemperatureField | null = null;
  private lastDayOfYear = 172;
  private synopticClockSec = 0;

  /** Precomputed unit sphere directions, land/topography metadata & elevation gradients for fast <0.3ms synthesis */
  private readonly gridDirs: Float32Array;
  private readonly gridEastX: Float32Array;
  private readonly gridEastZ: Float32Array;
  private readonly gridLandMask: Float32Array;
  private readonly gridSdf: Float32Array;
  private readonly gridElev: Float32Array;
  private readonly gridGradElevE: Float32Array;
  private readonly gridGradElevS: Float32Array;
  private readonly pGrid: Float32Array;

  private readonly centerCache: CenterEvalCache[] = [];
  private accumRebuildSec = 99;

  constructor(geography?: BalticGeography) {
    this.geography = geography ?? null;
    const count = this.texWidth * this.texHeight;

    this.weatherData = new Uint8Array(count * 4);
    this.extraWeatherData = new Uint8Array(count * 4);
    this.orographicLiftGrid = new Float32Array(count);

    this.gridDirs = new Float32Array(count * 3);
    this.gridEastX = new Float32Array(count);
    this.gridEastZ = new Float32Array(count);
    this.gridLandMask = new Float32Array(count);
    this.gridSdf = new Float32Array(count);
    this.gridElev = new Float32Array(count);
    this.gridGradElevE = new Float32Array(count);
    this.gridGradElevS = new Float32Array(count);
    this.pGrid = new Float32Array(count);

    for (let iy = 0; iy < this.texHeight; iy++) {
      const v = (iy + 0.5) / this.texHeight;
      for (let ix = 0; ix < this.texWidth; ix++) {
        const u = (ix + 0.5) / this.texWidth;
        const d = equirectUVToDir(u, v);
        const frame = getTangentFrame(d);
        const idx = iy * this.texWidth + ix;
        this.gridDirs[idx * 3 + 0] = d.x;
        this.gridDirs[idx * 3 + 1] = d.y;
        this.gridDirs[idx * 3 + 2] = d.z;
        this.gridEastX[idx] = frame.east.x;
        this.gridEastZ[idx] = frame.east.z;

        if (geography) {
          const geo = geography.sampleDir(d);
          this.gridSdf[idx] = geo.coastSdf;
          this.gridElev[idx] = Math.max(0, geo.elevation);
          // Smooth coastal+inland mask for daytime convective cumulus over islands & continents
          this.gridLandMask[idx] = smoothstep(-24, 38, geo.coastSdf);
        } else {
          this.gridSdf[idx] = -120;
          this.gridElev[idx] = 0;
          this.gridLandMask[idx] = 0;
        }
      }
    }

    // Precompute terrain elevation gradients (gradElevE, gradElevS) from real NASA mountain topography
    if (geography) {
      const W = this.texWidth;
      const H = this.texHeight;
      const dLonRad = TWO_PI / W;
      const dLatRad = Math.PI / H;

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
          // Positive gradElevE = terrain rises eastward; positive gradElevS = terrain rises southward
          this.gridGradElevE[idx] = (this.gridElev[iy * W + ixR] - this.gridElev[iy * W + ixL]) * inv2Dx;
          this.gridGradElevS[idx] = (this.gridElev[iyDn * W + ix] - this.gridElev[iyUp * W + ix]) * inv2Dy;
        }
      }
    }

    // 5 living planetary synoptic systems on real-Earth storm tracks & subtropical ridges
    // Staggered lifecycle stages (Mature, Incipient Wave, Occluded) showcase the full Norwegian model immediately:
    this.centers = [
      {
        id: 'north-atlantic-low',
        type: 'L',
        dir: latLonToDir(54, -22),
        deltaHpa: -42,
        radiusRad: 0.44,
        driftLonRate: 0.0024,
        lat: 54,
        lon: -22,
        baseLat: 54,
        intensity: 0.96,
        frontPhase: 0.0,
        lifecycleAge: 0.42, // Peak Mature cyclone
      },
      {
        id: 'azores-high',
        type: 'H',
        dir: latLonToDir(30, -34),
        deltaHpa: 26,
        radiusRad: 0.54,
        driftLonRate: 0.0011,
        lat: 30,
        lon: -34,
        baseLat: 30,
        intensity: 1.0,
        frontPhase: 1.4,
        lifecycleAge: 0.5,
      },
      {
        id: 'north-pacific-low',
        type: 'L',
        dir: latLonToDir(46, 165),
        deltaHpa: -40,
        radiusRad: 0.46,
        driftLonRate: 0.0028,
        lat: 46,
        lon: 165,
        baseLat: 46,
        intensity: 0.90,
        frontPhase: 2.7,
        lifecycleAge: 0.22, // Deepening Incipient Wave
      },
      {
        id: 'southern-ocean-low',
        type: 'L',
        dir: latLonToDir(-46, 82),
        deltaHpa: -45,
        radiusRad: 0.48,
        driftLonRate: 0.0030,
        lat: -46,
        lon: 82,
        baseLat: -46,
        intensity: 0.94,
        frontPhase: 4.1,
        lifecycleAge: 0.74, // Occluded Cyclone with bent-back occluded front!
      },
      {
        id: 'south-atlantic-high',
        type: 'H',
        dir: latLonToDir(-24, -14),
        deltaHpa: 25,
        radiusRad: 0.56,
        driftLonRate: 0.0010,
        lat: -24,
        lon: -14,
        baseLat: -24,
        intensity: 1.0,
        frontPhase: 5.2,
        lifecycleAge: 0.5,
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
    // Pause (timeScale === 0) genuinely halts cyclone drift, intensification & lifecycle aging;
    // 60x / 300x / 1200x scales synoptic evolution smoothly!
    const effectiveDt = clampedScale > 0 ? safeDt * clampedScale : 0;

    if (effectiveDt > 0) {
      // Normalized synoptic time increment (1.0x reference pace at default 120x timeScale)
      const totalSynDt = effectiveDt / 120.0;
      const subSteps = Math.min(8, Math.max(1, Math.ceil(totalSynDt / 0.12)));
      const subDt = totalSynDt / subSteps;

      for (let s = 0; s < subSteps; s++) {
        this.synopticClockSec += subDt;

        for (let i = 0; i < this.centers.length; i++) {
          const c = this.centers[i];
          c.lon += (c.driftLonRate * 1.25 * subDt * 180.0) / Math.PI;
          if (c.lon > 180) c.lon -= 360;
          if (c.lon < -180) c.lon += 360;

          const latOsc = Math.sin(this.synopticClockSec * 0.0055 + i * 1.9) * 4.2;
          c.lat = clamp(c.baseLat + latOsc, -66, 66);
          c.dir = latLonToDir(c.lat, c.lon);

          if (c.type === 'L') {
            this.evolveCyclone(c, i, subDt, sunDir, latOsc);
          }
        }
      }

      this.refreshCenterCache();
      this.packGpuCenters();
    }

    // Update the 128x64 GPU Weather Texture smoothly at ~12 Hz (imperceptibly fluid & ultra-fast!)
    this.accumRebuildSec += safeDt;
    if (this.accumRebuildSec >= 0.08) {
      this.accumRebuildSec = 0;
      this.rebuildWeatherTexture(sunDir, simTimeSec, globalCloudBias, localizedWeather);
    }
  }

  /**
   * Advances a Low-pressure cyclone's Norwegian lifecycle stage and applies two-way
   * baroclinic (horizontal dT/dy) & latent-heat (warm ocean SST vs dry land/polar ice) feedback.
   */
  private evolveCyclone(
    c: PressureSystemCenter,
    index: number,
    subDt: number,
    sunDir: Vec3,
    latOsc: number
  ): void {
    // 1. Advance Norwegian Cyclone Lifecycle [0..1]
    const ageRate = 0.0046 + (index % 3) * 0.0005;
    c.lifecycleAge += ageRate * subDt;
    if (c.lifecycleAge >= 1.0) {
      c.lifecycleAge -= 1.0;
      const h = c.baseLat >= 0 ? 1 : -1;
      // Gently wrap back into a fresh wave slightly equatorward & upstream along the polar front
      c.baseLat = clamp(c.baseLat + (h * 45.0 - c.baseLat) * 0.35 - h * 2.0, -60, 60);
      c.lon -= 5.0;
      if (c.lon < -180) c.lon += 360;
      c.lat = clamp(c.baseLat + latOsc, -66, 66);
      c.dir = latLonToDir(c.lat, c.lon);
      c.frontPhase = (c.frontPhase + 1.37) % TWO_PI;
    }

    const age = clamp(c.lifecycleAge, 0, 1);
    let lifeEnv = 1.0;
    if (age < 0.28) {
      // Incipient wave: rapid deepening
      lifeEnv = 0.76 + 0.24 * smoothstep(0.0, 0.28, age);
    } else if (age < 0.68) {
      // Mature cyclone: peak storm intensity
      lifeEnv = 1.0 + 0.04 * Math.sin(((age - 0.28) / 0.40) * Math.PI);
    } else {
      // Occluded stage: gradual filling as warm sector pinches off
      lifeEnv = 1.0 - 0.26 * smoothstep(0.68, 0.98, age);
    }

    // 2. Sample underlying geography (ocean vs dry continental interior)
    const geo = this.geography ? this.geography.sampleDir(c.dir) : null;
    const isLand = geo ? geo.isLand : false;
    const coastSdf = geo ? geo.coastSdf : -120;
    const elev = geo ? Math.max(0, geo.elevation) : 0;

    // 3. Sample local SST, air temperature & horizontal latitudinal temperature gradient (baroclinicity)
    const frame = getTangentFrame(c.dir);
    const thCenter = this.sampleLocalThermal(c.dir, -1, sunDir, coastSdf, elev, frame.east.x, frame.east.z);
    const sstC =
      this.temperature && !isLand
        ? this.temperature.sampleSstC(c.dir, this.lastDayOfYear)
        : thCenter.sstC;
    const airTempC = thCenter.airTempC;

    // Horizontal latitudinal temperature contrast across +-7° latitude drives baroclinic instability
    const dirN = latLonToDir(clamp(c.lat + 7.0, -85, 85), c.lon);
    const dirS = latLonToDir(clamp(c.lat - 7.0, -85, 85), c.lon);
    const thN = this.sampleLocalThermal(dirN, -1, sunDir, -100, 0, frame.east.x, frame.east.z);
    const thS = this.sampleLocalThermal(dirS, -1, sunDir, -100, 0, frame.east.x, frame.east.z);
    const baroclinicGradC = Math.abs(thN.airTempC - thS.airTempC);

    // 4. Latent-heat & baroclinic fuel vs dry land / desert / polar ice starvation
    const warmOceanFuel = !isLand ? smoothstep(4.5, 23.0, sstC) : 0.0;
    const baroclinicFuel = smoothstep(2.5, 11.5, baroclinicGradC);

    // Dry continental interior (isLand && coastSdf > 45) or subtropical desert starves moisture
    const landInteriorStarve =
      isLand && coastSdf > 45.0
        ? smoothstep(45.0, 125.0, coastSdf)
        : isLand
          ? smoothstep(6.0, 45.0, coastSdf) * 0.30
          : 0.0;
    // Polar ice / freezing sea (SST < 2°C) cuts off oceanic latent heat flux
    const polarIceStarve = !isLand
      ? smoothstep(2.5, 0.7, sstC)
      : smoothstep(0.0, -6.0, airTempC);
    const starveFactor = clamp(Math.max(landInteriorStarve, polarIceStarve), 0, 1);

    const fuelScore = clamp(warmOceanFuel * 0.65 + baroclinicFuel * 0.55, 0, 1);
    const oceanTargetIntensity = (0.86 + fuelScore * 0.30) * lifeEnv;
    const oceanTargetDeltaHpa = -(36.0 + fuelScore * 16.0) * (0.82 + 0.18 * lifeEnv);

    const targetIntensity = clamp(
      oceanTargetIntensity + (0.58 - oceanTargetIntensity) * starveFactor,
      0.58,
      1.18
    );
    const targetDeltaHpa = clamp(
      oceanTargetDeltaHpa + (-24.0 - oceanTargetDeltaHpa) * starveFactor,
      -52.0,
      -24.0
    );

    const tau = targetIntensity < c.intensity ? 14.0 : age < 0.28 ? 11.0 : 18.0;
    const alpha = 1.0 - Math.exp(-subDt / tau);
    c.intensity = clamp(c.intensity + (targetIntensity - c.intensity) * alpha, 0.58, 1.18);
    c.deltaHpa = clamp(c.deltaHpa + (targetDeltaHpa - c.deltaHpa) * alpha, -52.0, -24.0);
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
   * Position a fierce Cyclone & Cold Front directly onto `targetDir` while preserving
   * clear sunny Anticyclones elsewhere on the planet!
   */
  public spawnStormFrontAt(targetDir: Vec3, intensity = 1.0): void {
    const ll = dirToLatLon(targetDir);
    const sameHemi = ll.lat >= 0;
    // Pick nearest Low cyclone in matching hemisphere (or first Low)
    const low = this.centers.find((c) => c.type === 'L' && (c.lat >= 0) === sameHemi) || this.centers[0];
    // Place the cyclone core slightly poleward-east so the fierce Cold Front & inner gale ring hit targetDir!
    const coreLat = clamp(ll.lat + (sameHemi ? 9 : -9), -64, 64);
    let coreLon = ll.lon + 7;
    if (coreLon > 180) coreLon -= 360;
    low.lat = coreLat;
    low.baseLat = coreLat;
    low.lon = coreLon;
    low.dir = latLonToDir(low.lat, low.lon);
    low.deltaHpa = -36 - 16 * clamp(intensity, 0.3, 1.0);
    low.radiusRad = 0.44;
    low.intensity = clamp(0.95 + intensity * 0.15, 0.75, 1.18);
    low.lifecycleAge = 0.42; // Peak Mature stage -> immediate dramatic Cold Front + Warm Sector!

    // Ensure nearby Highs move politely out of the way (~55-80 deg away) so the storm isn't cancelled out
    for (const c of this.centers) {
      if (c.type === 'H') {
        const ang = Math.acos(clamp(dot3(c.dir, targetDir), -1, 1));
        if (ang < 0.85) {
          c.lon = ((ll.lon + 72 + 180) % 360) - 180;
          c.dir = latLonToDir(c.lat, c.lon);
        }
      }
    }
    this.refreshCenterCache();
    this.packGpuCenters();
  }

  /**
   * Position a crystal-clear High-Pressure Anticyclone directly over `targetDir`
   * while keeping active storm cyclones raging elsewhere on the planet!
   */
  public spawnCalmHighAt(targetDir: Vec3): void {
    const ll = dirToLatLon(targetDir);
    const sameHemi = ll.lat >= 0;
    const high = this.centers.find((c) => c.type === 'H' && (c.lat >= 0) === sameHemi) || this.centers[1];
    high.lat = clamp(ll.lat, -58, 58);
    high.baseLat = high.lat;
    high.lon = ll.lon;
    high.dir = latLonToDir(high.lat, high.lon);
    high.deltaHpa = 28;
    high.radiusRad = 0.54;

    // Push any overlapping Low cyclone ~62 deg upwind/west so it approaches as a dramatic distant front!
    for (const c of this.centers) {
      if (c.type === 'L') {
        const ang = Math.acos(clamp(dot3(c.dir, targetDir), -1, 1));
        if (ang < 0.92) {
          c.lon = ((ll.lon - 64 + 540) % 360) - 180;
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
    const low = this.centers.find((c) => c.type === 'L' && (c.lat >= 0) === sameHemi) || this.centers[0];
    const high = this.centers.find((c) => c.type === 'H' && (c.lat >= 0) === sameHemi) || this.centers[1];

    // Closer cyclone = stronger breeze (11kt -> 34° away, 22kt -> 21° away, 34kt -> 13° away)
    const distDeg = clamp(44 - targetKnots * 0.92, 10, 42);
    low.lat = clamp(ll.lat + (sameHemi ? 12 : -12), -64, 64);
    low.baseLat = low.lat;
    low.lon = ((ll.lon - distDeg + 540) % 360) - 180;
    low.dir = latLonToDir(low.lat, low.lon);
    low.deltaHpa = -32 - clamp((targetKnots - 10) * 0.75, 0, 20);
    low.intensity = clamp(0.85 + (targetKnots - 12) / 50, 0.75, 1.12);
    low.lifecycleAge = 0.38;

    high.lat = clamp(ll.lat - (sameHemi ? 14 : -14), -58, 58);
    high.baseLat = high.lat;
    high.lon = ((ll.lon + 38 + 540) % 360) - 180;
    high.dir = latLonToDir(high.lat, high.lon);
    high.deltaHpa = 24;

    this.refreshCenterCache();
    this.packGpuCenters();
  }

  /** Returns a good water-adjacent coordinate inside the strongest Storm Front ('L') or Calm High ('H') */
  public getBestZoneLatLon(type: 'L' | 'H', nearDir: Vec3): { lat: number; lon: number } {
    let best: PressureSystemCenter | null = null;
    let bestScore = -1e9;
    for (const c of this.centers) {
      if (c.type !== type) continue;
      // Prefer closest system of the requested type (weighted slightly by intensity)
      const align = dot3(c.dir, nearDir);
      const score = align + (type === 'L' ? Math.abs(c.deltaHpa) * 0.01 : 0);
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    if (!best) return { lat: 28, lon: 0 };
    if (type === 'L') {
      // Jump directly into the fierce Cold Front / Inner Cyclone Gale Ring (not the calmer exact eye!)
      const h = best.lat >= 0 ? 1 : -1;
      return {
        lat: clamp(best.lat - h * 9, -62, 62),
        lon: ((best.lon - 7 + 540) % 360) - 180,
      };
    }
    return { lat: best.lat, lon: best.lon };
  }

  /**
   * Computes consistent Norwegian Cyclone frontal azimuths & occlusion geometry
   * shared by both GPU cloud/precip synthesis and synoptic chart polylines.
   */
  private computeFrontKinematics(c: PressureSystemCenter): FrontKinematics {
    const h = c.lat >= 0 ? 1 : -1;
    const age = clamp(c.lifecycleAge, 0, 1);
    const waveOpen = 1.0 - smoothstep(0.0, 0.30, age);
    const occFrac = smoothstep(0.62, 0.96, age);
    const tripleR = 0.06 + occFrac * 0.24;

    // Mature stage (waveOpen=0, occFrac=0): NH cold=196°, warm=102°; SH cold=-16° (344°), warm=78°.
    // Incipient wave: wider warm sector. Occluded stage: cold front swings forward toward warm front!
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

  private refreshCenterCache(): void {
    this.centerCache.length = this.centers.length;
    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      this.centerCache[i] = {
        frame: getTangentFrame(c.dir),
        kin: this.computeFrontKinematics(c),
        str: clamp(Math.abs(c.deltaHpa) / 42.0, 0.45, 1.35) * c.intensity,
      };
    }
  }

  /**
   * Computes curve points (lat, lon) along a Cyclone's Cold Front, Warm Front,
   * and dynamically growing Occluded Front arcs for the Globe Map!
   */
  public getFrontPolylines(c: PressureSystemCenter): {
    cold: Array<{ lat: number; lon: number }>;
    warm: Array<{ lat: number; lon: number }>;
    occluded: Array<{ lat: number; lon: number }>;
  } {
    if (c.type !== 'L') return { cold: [], warm: [], occluded: [] };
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

    // Occluded front wraps bent-back around the Low core and extends out to the triple point!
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

    // Cold front sweeps equatorward & westward with cyclonic curvature (starts at triple point when occluded)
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

    // Warm front sweeps eastward & slightly equatorward ahead of the cyclone (starts at triple point when occluded)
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

  private packGpuCenters(): void {
    const count = Math.min(6, this.centers.length);
    for (let i = 0; i < 6; i++) {
      const b = i * 4;
      if (i < count) {
        const c = this.centers[i];
        this.gpuCenters[b + 0] = c.dir.x;
        this.gpuCenters[b + 1] = c.dir.y;
        this.gpuCenters[b + 2] = c.dir.z;
        this.gpuCenters[b + 3] = (c.deltaHpa / 40.0) * c.intensity;
      } else {
        this.gpuCenters[b + 0] = 0;
        this.gpuCenters[b + 1] = 1;
        this.gpuCenters[b + 2] = 0;
        this.gpuCenters[b + 3] = 0;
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

  /**
   * Fast, recursion-free thermal reader:
   *  - When `PlanetaryTemperatureField` is attached, reads directly from its live 128x64 `thermalData`
   *    (exact 1:1 grid index in texture rebuild, bilinear UV in point queries).
   *  - Before attachment, falls back to matching latitude/season/diurnal/elevation climatology.
   */
  private sampleLocalThermal(
    u: Vec3,
    gridIdx: number,
    sunDir: Vec3,
    coastSdf: number,
    elevation: number,
    eastX: number,
    eastZ: number
  ): { sstC: number; airTempC: number; airSeaDeltaC: number } {
    const temp = this.temperature;
    if (temp && temp.texWidth === this.texWidth && temp.texHeight === this.texHeight) {
      const td = temp.thermalData;
      if (gridIdx >= 0) {
        const p = gridIdx * 4;
        const sstC = (td[p + 0] / 255.0) * 34.0 - 2.0;
        const airTempC = (td[p + 1] / 255.0) * 48.0 - 10.0;
        return { sstC, airTempC, airSeaDeltaC: airTempC - sstC };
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

      const p00 = (y0 * W + x0) * 4;
      const p10 = (y0 * W + x1) * 4;
      const p01 = (y1 * W + x0) * 4;
      const p11 = (y1 * W + x1) * 4;

      const rA = td[p00] + (td[p10] - td[p00]) * tx;
      const rB = td[p01] + (td[p11] - td[p01]) * tx;
      const gA = td[p00 + 1] + (td[p10 + 1] - td[p00 + 1]) * tx;
      const gB = td[p01 + 1] + (td[p11 + 1] - td[p01 + 1]) * tx;

      const sstC = ((rA + (rB - rA) * ty) / 255.0) * 34.0 - 2.0;
      const airTempC = ((gA + (gB - gA) * ty) / 255.0) * 48.0 - 10.0;
      return { sstC, airTempC, airSeaDeltaC: airTempC - sstC };
    }

    // Climatological fallback when temperatureField has not been attached yet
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
    return { sstC, airTempC, airSeaDeltaC: airTempC - sstC };
  }

  /**
   * Evaluates raw Sea-Level Pressure P(dir) in hPa including zonal belts, thermal trough & synoptic centers.
   */
  public samplePressureHpa(dir: Vec3, sunDir: Vec3): number {
    const u = normalize3(dir);
    const absLat = Math.abs(Math.asin(clamp(u.y, -1, 1)));

    const subtropicalHigh = 6.5 * Math.exp(-Math.pow((absLat - 0.50) / 0.28, 2));
    const subpolarLow = -7.5 * Math.exp(-Math.pow((absLat - 1.06) / 0.30, 2));
    const thermalTrough = -3.4 * dot3(u, sunDir);

    let p = 1013.0 + subtropicalHigh + subpolarLow + thermalTrough;

    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      const cosAng = clamp(dot3(u, c.dir), -1, 1);
      const ang = Math.acos(cosAng);
      const rn = ang / c.radiusRad;
      if (rn < 3.0) {
        p += c.deltaHpa * c.intensity * Math.exp(-rn * rn);
      }
    }
    return p;
  }

  /**
   * Evaluates the full Norwegian Cyclone Model frontal cloud, type, precipitation, CAPE,
   * moisture gating, orographic lift/Foehn shadow, sea-effect snow, shelf cloud & phase structure.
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
    gridIdx: number
  ): {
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
    cape: number;
    precipPhase: PrecipPhase;
    snowFraction: number;
    shelfCloudFactor: number;
    orographicLift: number;
    seaEffectSnow: number;
  } {
    const isLand = coastSdf >= 0;
    const thermal = this.sampleLocalThermal(u, gridIdx, sunDir, coastSdf, elevation, eastX, eastZ);
    const sstC = thermal.sstC;
    const airTempC = thermal.airTempC;
    const airSeaDeltaC = thermal.airSeaDeltaC;
    const snowFraction = clamp(smoothstep(2.0, -1.0, airTempC), 0, 1);

    // Orographic lift / Foehn downslope rain shadow from real NASA topography & local wind vector
    const rawOroDot = windEastMs * gradElevE + windSouthMs * gradElevS;
    const orographicLift = clamp(Math.tanh(rawOroDot / 3400.0), -1.0, 1.0);

    if (!localizedWeather) {
      // Uniform global mode if user explicitly turns off Localized Fronts
      const storminess = smoothstep(0.52, 0.92, globalCloudBias);
      const precip = storminess * 0.72;
      const precipPhase: PrecipPhase =
        precip < 0.08 ? 'none' : snowFraction >= 0.72 ? 'snow' : snowFraction >= 0.22 ? 'sleet' : 'rain';
      return {
        coverage: clamp(globalCloudBias, 0.02, 0.98),
        cloudType: clamp(0.42 + storminess * 0.52, 0.15, 0.98),
        precip,
        coldFront: 0,
        warmFront: 0,
        occludedFront: 0,
        highSubsidence: 0,
        squallE: 0,
        squallS: 0,
        squallIntensity: storminess * 0.65,
        gustFrontVeerRad: 0,
        downdraftGustMs: 0,
        cape: clamp(smoothstep(14, 28, Math.max(airTempC, sstC)) * storminess * 0.7, 0, 1),
        precipPhase,
        snowFraction,
        shelfCloudFactor: 0,
        orographicLift,
        seaEffectSnow: 0,
      };
    }

    // Gentle planetary cloud bias offset around neutral 0.44 so the cloud slider still nudges global moisture cleanly
    const moistureBias = (globalCloudBias - 0.44) * 0.42;

    const absLatRad = Math.abs(Math.asin(clamp(u.y, -1, 1)));
    const absLatDeg = absLatRad * RAD2DEG;

    // Physically-grounded Moisture Factor:
    //  ~1.0 over warm oceans & humid coasts
    //  ~0.35 over dry continental interiors & subtropical deserts (Sahara, Arabia, Outback)
    //  ~0.55 over cold polar caps (low Clausius-Clapeyron vapor capacity)
    const inlandFactor = isLand ? smoothstep(18.0, 120.0, coastSdf) : 0.0;
    const subtropicalDryBelt = Math.exp(-Math.pow((absLatDeg - 24.0) / 9.5, 2.0));
    const polarColdDry = smoothstep(62.0, 82.0, absLatDeg) * 0.45 + smoothstep(2.0, -7.0, airTempC) * 0.22;
    const warmOceanBoost = !isLand ? smoothstep(6.0, 22.0, sstC) * 0.12 : 0.0;
    let moistureFactor = 0.92 + warmOceanBoost;
    moistureFactor -= inlandFactor * (0.28 + 0.34 * subtropicalDryBelt);
    moistureFactor -= polarColdDry * 0.42;
    moistureFactor = clamp(moistureFactor, 0.28, 1.0);

    // Subtle organic planetary moisture bands (ITCZ equatorial puffiness + mid-lat storm tracks)
    const itczBand = 0.18 * Math.exp(-Math.pow(absLatRad / 0.16, 2));
    const macroNoise = fbm2D(u.x * 2.4 + simTimeSec * 0.004, u.z * 2.4 + u.y * 1.9, 2);

    let cov = (0.16 + itczBand + macroNoise * 0.14) * (0.45 + 0.55 * moistureFactor) + moistureBias;
    let typeNum = Math.max(0, cov) * 0.48; // default fair-weather cumulus
    let typeDen = Math.max(0, cov) + 0.05;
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

    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      const cosAng = clamp(dot3(u, c.dir), -1, 1);
      const r = Math.acos(cosAng);
      if (r > 1.05) continue;

      if (c.type === 'H') {
        // High-pressure Anticyclone: sinking dry air clears clouds to crisp sunny blue skies!
        const sub = Math.exp(-Math.pow(r / (c.radiusRad * 0.92), 2.0));
        highSubsidence = Math.max(highSubsidence, sub);
        cov -= sub * 0.62;
        frontalPrecip -= sub * 0.5;
        continue;
      }

      // Low-pressure Cyclone ('L') — Full Norwegian Cyclone Model Comma Cloud & Occlusion!
      const cache = this.centerCache[i];
      const frame = cache.frame;
      const kin = cache.kin;
      const h = kin.h;
      const str = cache.str;

      const relX = u.x - cosAng * c.dir.x;
      const relY = u.y - cosAng * c.dir.y;
      const relZ = u.z - cosAng * c.dir.z;
      const dxE = relX * frame.east.x + relY * frame.east.y + relZ * frame.east.z;
      const dxN = relX * frame.north.x + relY * frame.north.y + relZ * frame.north.z;
      const ang = Math.atan2(dxE, dxN); // 0=N, +pi/2=E, pi=S, -pi/2=W

      // 1. Comma Head: dense swirling cloud shield poleward & around the low-pressure core
      const headCore = Math.exp(-Math.pow(r / (0.25 + kin.occFrac * 0.05), 2.0));
      const poleSide = smoothstep(-0.35, 0.55, (dxN / (Math.hypot(dxE, dxN) + 1e-4)) * h);
      const commaHead = headCore * (0.62 + 0.55 * poleSide) * str;

      // 2. Sharp Trailing Cold Front Arc (swings forward during Occlusion!)
      const coldAz = (h > 0 ? kin.coldBaseDeg + r * 68.0 : kin.coldBaseDeg - r * 68.0) * DEG2RAD;
      const signedColdDiff = angleDiffRad(ang, coldAz);
      const dColdArc = r * Math.abs(signedColdDiff);
      const coldStart = kin.occFrac > 0.01 ? Math.max(0.04, kin.tripleR - 0.04) : 0.04;
      const coldLenMask = smoothstep(coldStart, coldStart + 0.10, r) * (1.0 - smoothstep(0.50, 0.76, r));
      const coldFront = Math.exp(-Math.pow(dColdArc / 0.082, 2.0)) * coldLenMask * str;

      // Moving convective rain squall cells pulsing along the Cold Front & inner Comma Head!
      const cellWave = 0.52 + 0.48 * Math.sin(r * 24.0 - simTimeSec * 0.085 + c.frontPhase * 3.0);
      const squallCell = clamp(coldFront * (0.65 + 0.55 * cellWave) + commaHead * 0.58 * cellWave, 0, 1.15);
      squallIntensityMax = Math.max(squallIntensityMax, clamp(squallCell, 0, 1));

      // Leading Gust-Front Edge & Arcus Shelf Cloud right AHEAD of the advancing Cold Front rain wall:
      // triggers sharp downdraft gust + 20-30° wind veer (CW in N. Hemi, CCW in S. Hemi)!
      const aheadDist = r * (-signedColdDiff * h); // positive just ahead (east/equatorward) of cold front
      const gustBand =
        Math.exp(-Math.pow((aheadDist - 0.048) / 0.036, 2.0)) * coldLenMask * str * (0.55 + 0.45 * cellWave);
      if (gustBand > 0.05) {
        gustFrontVeerRad += gustBand * (26.0 * DEG2RAD) * h;
        downdraftGustMs += gustBand * 5.2;
        shelfCloudMax = Math.max(shelfCloudMax, clamp(gustBand * 1.12, 0, 1));
      }

      // 3. Broad Warm Front Shield ahead/east of cyclone (thick layered Nimbostratus / Stratus!)
      const warmAz = (h > 0 ? kin.warmBaseDeg + r * 42.0 : kin.warmBaseDeg - r * 42.0) * DEG2RAD;
      const dWarmAng = Math.abs(angleDiffRad(ang, warmAz));
      const dWarmArc = r * dWarmAng;
      const warmStart = kin.occFrac > 0.01 ? Math.max(0.06, kin.tripleR - 0.03) : 0.06;
      const warmLenMask = smoothstep(warmStart, warmStart + 0.10, r) * (1.0 - smoothstep(0.38, 0.62, r));
      const warmFront = Math.exp(-Math.pow(dWarmArc / 0.155, 2.0)) * warmLenMask * str * (1.0 - kin.occFrac * 0.32);

      // 4. Bent-Back Occluded Front (wraps cyclonically around Low core when lifecycleAge > 0.62)
      let occludedFront = 0.0;
      if (kin.occFrac > 0.02 && r <= kin.tripleR + 0.12) {
        const tOcc = clamp((r - 0.045) / Math.max(0.04, kin.tripleR - 0.045), 0, 1);
        const occAz =
          (h > 0
            ? kin.tripleAzDeg - (1.0 - tOcc) * kin.occWrapSpanDeg
            : kin.tripleAzDeg + (1.0 - tOcc) * kin.occWrapSpanDeg) * DEG2RAD;
        const dOccArc = Math.max(r, 0.08) * Math.abs(angleDiffRad(ang, occAz));
        const occLenMask = smoothstep(0.02, 0.08, r) * (1.0 - smoothstep(kin.tripleR - 0.01, kin.tripleR + 0.09, r));
        occludedFront = Math.exp(-Math.pow(dOccArc / 0.108, 2.0)) * occLenMask * kin.occFrac * str;
      }

      // 5. Dry Slot (Dry Intrusion): clear notch right behind the cold front sharpening the comma shape!
      const dryAz =
        (h > 0 ? kin.coldBaseDeg + 52.0 + r * 48.0 : kin.coldBaseDeg - 52.0 - r * 48.0) * DEG2RAD;
      const dDryArc = r * Math.abs(angleDiffRad(ang, dryAz));
      const dryLenMask = smoothstep(0.14, 0.24, r) * (1.0 - smoothstep(0.42, 0.62, r));
      const drySlot = Math.exp(-Math.pow(dDryArc / 0.11, 2.0)) * dryLenMask * clamp(str, 0, 1.1);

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
      coldFrontMax = Math.max(coldFrontMax, coldFront);
      warmFrontMax = Math.max(warmFrontMax, warmFront);
      occludedFrontMax = Math.max(occludedFrontMax, occludedFront);

      if (coldFront > 0.12) {
        const pushAz = coldAz - h * (Math.PI * 0.42);
        const sqSpeed = coldFront * (7.8 + 3.2 * cellWave) * str;
        squallE += Math.sin(pushAz) * sqSpeed;
        squallS += -Math.cos(pushAz) * sqSpeed;
      }
    }

    // Moisture-gate frontal precipitation so dry continental interiors/deserts don't get torrential ocean rain!
    let precip = Math.max(0, frontalPrecip) * moistureFactor;

    // 6. Afternoon Solar Convective Cumulus over warm sunlit islands & continents
    const cosZ = dot3(u, sunDir);
    const sunEast = sunDir.x * eastX + sunDir.z * eastZ;
    const laggedSun = cosZ * 0.8387 - sunEast * 0.5446;
    const solarWarmth = smoothstep(0.14, 0.68, cosZ);
    const afternoonHeat = smoothstep(0.12, 0.74, laggedSun);

    if (landMask > 0.05 && solarWarmth > 0.05 && highSubsidence < 0.75) {
      const landCu = landMask * solarWarmth * moistureFactor * (1.0 - highSubsidence * 0.6) * 0.30;
      cov += landCu;
      typeNum += landCu * 0.58;
      typeDen += landCu;
    }

    // 7. Physically-grounded CAPE / Convective Potential [0..1] + Standalone Pop-Up Thunderstorms!
    const surfaceWarmth = smoothstep(10.0, 28.5, Math.max(airTempC, sstC));
    const subsidenceCap = 1.0 - highSubsidence * 0.75;
    let buoyancy: number;
    if (!isLand) {
      // Warm tropical seas & unstable cold-air-over-warm-water release marine CAPE; cold inversion caps it
      const inversionCap = smoothstep(5.5, 0.4, airSeaDeltaC);
      buoyancy =
        (0.42 +
          0.38 * smoothstep(0.0, -4.5, airSeaDeltaC) +
          0.26 * smoothstep(22.0, 28.0, sstC) +
          0.16 * afternoonHeat) *
        inversionCap;
    } else {
      // Sunlit humid coasts & tropical continents build afternoon thermal CAPE (dry Sahara capped by moistureFactor!)
      buoyancy = 0.24 + 0.66 * afternoonHeat + 0.20 * smoothstep(20.0, 32.0, airTempC);
    }
    const frontalLiftCape = coldFrontMax * moistureFactor * smoothstep(6.0, 21.0, airTempC) * 0.28;
    const cape = clamp(surfaceWarmth * moistureFactor * buoyancy * subsidenceCap + frontalLiftCape, 0, 1);

    // Where CAPE > 0.56 (warm humid tropics or hot afternoon sunlit coasts), trigger localized pop-up thunderheads!
    if (cape > 0.56) {
      const capeExcess = smoothstep(0.56, 0.88, cape);
      const popNoise = fbm2D(u.x * 13.5 + simTimeSec * 0.008, u.z * 13.5 + u.y * 10.5 - simTimeSec * 0.005, 2);
      const popCell = smoothstep(0.06, 0.52, popNoise) * capeExcess;
      if (popCell > 0.01) {
        const cbCov = popCell * 0.76;
        cov += cbCov;
        typeNum += cbCov * 0.94; // towering cumulonimbus anvil (~0.92+)
        typeDen += cbCov;
        extraPrecip += popCell * 0.82 * moistureFactor;
        squallIntensityMax = Math.max(squallIntensityMax, popCell * 0.76);
        downdraftGustMs += popCell * 3.2;
        shelfCloudMax = Math.max(shelfCloudMax, popCell * 0.58);
      }
    }

    // 8. Orographic Lift (upslope cloud/rain) & Foehn / Chinook Rain Shadow (downslope drying)
    if (orographicLift > 0.02) {
      const oroCov = orographicLift * 0.35;
      cov += oroCov;
      typeNum += oroCov * 0.56;
      typeDen += oroCov;
      extraPrecip += orographicLift * 0.30 * moistureFactor;
    } else if (orographicLift < -0.02) {
      // Downslope Foehn / Chinook warming & clearing
      cov += orographicLift * 0.28; // -0.28 at -1.0
      precip = Math.max(0, precip + orographicLift * 0.24);
    }

    // 9. Sea-Effect / Lake-Effect Snow bands:
    //    Freezing air (airTempC < 0°C) blowing over warmer unfrozen sea (airSeaDeltaC < -4.5°C)
    let seaEffectSnow = 0.0;
    if (coastSdf < 24.0 && airTempC < 0.4 && airSeaDeltaC < -3.6 && sstC > 0.4) {
      const coldAirMask = smoothstep(0.4, -1.8, airTempC);
      const warmSeaDelta = smoothstep(-3.6, -6.2, airSeaDeltaC);
      const unfrozenSea = smoothstep(0.4, 1.8, sstC);
      const windSpeed = Math.hypot(windEastMs, windSouthMs);
      const fetchWind = 0.45 + 0.55 * smoothstep(2.0, 8.5, windSpeed);
      const bandWave = 0.68 + 0.32 * Math.sin(u.x * 26.0 + u.z * 26.0 + simTimeSec * 0.03);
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

    const finalCov = clamp(cov, 0.0, 1.0);
    const finalType = clamp(typeNum / Math.max(typeDen, 0.05), 0.12, 1.0);
    const finalPrecip = clamp(precip + extraPrecip, 0.0, 1.0) * smoothstep(0.36, 0.70, finalCov);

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

    return {
      coverage: finalCov,
      cloudType: finalType,
      precip: finalPrecip,
      coldFront: clamp(coldFrontMax, 0, 1),
      warmFront: clamp(warmFrontMax, 0, 1),
      occludedFront: clamp(occludedFrontMax, 0, 1),
      highSubsidence: clamp(highSubsidence, 0, 1),
      squallE,
      squallS,
      squallIntensity: clamp(squallIntensityMax * smoothstep(0.45, 0.78, finalCov), 0, 1),
      gustFrontVeerRad: clamp(gustFrontVeerRad, -0.6, 0.6),
      downdraftGustMs: clamp(downdraftGustMs, 0, 8.5),
      cape,
      precipPhase,
      snowFraction,
      shelfCloudFactor: clamp(shelfCloudMax * smoothstep(0.32, 0.68, finalCov), 0, 1),
      orographicLift,
      seaEffectSnow,
    };
  }

  /**
   * Computes complete localized atmospheric state at any 3D point on the planet:
   *  - Barometric pressure (hPa)
   *  - Geostrophic + Coriolis + friction + frontal squall wind (m/s)
   *  - Local Nubis cloud coverage, cloud type, moisture-gated precip, CAPE, snow/sleet/rain phase,
   *    arcus shelf cloud, occluded front strength, orographic lift/Foehn shadow & weather regime label!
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
      normalize3({ x: u.x + frame.east.x * eps, y: u.y + frame.east.y * eps, z: u.z + frame.east.z * eps }),
      sunDir
    );
    const pE0 = this.samplePressureHpa(
      normalize3({ x: u.x - frame.east.x * eps, y: u.y - frame.east.y * eps, z: u.z - frame.east.z * eps }),
      sunDir
    );
    const pS1 = this.samplePressureHpa(
      normalize3({ x: u.x + frame.south.x * eps, y: u.y + frame.south.y * eps, z: u.z + frame.south.z * eps }),
      sunDir
    );
    const pS0 = this.samplePressureHpa(
      normalize3({ x: u.x - frame.south.x * eps, y: u.y - frame.south.y * eps, z: u.z - frame.south.z * eps }),
      sunDir
    );

    const pgfE = -(pE1 - pE0) / (2 * eps);
    const pgfS = -(pS1 - pS0) / (2 * eps);

    const sinLat = u.y;
    const hemiSign = sinLat >= 0 ? 1 : -1;
    const coriolisWeight = smoothstep(0.05, 0.34, Math.abs(sinLat));

    // Rotate PGF ~68° right in N. Hemisphere (left in S. Hemisphere) -> realistic 22° cross-isobar inflow into Lows!
    const deflectAngle = 68.0 * DEG2RAD * hemiSign * coriolisWeight;
    const ca = Math.cos(deflectAngle);
    const sa = Math.sin(deflectAngle);

    // Calibrated so:
    //  - Inside a High center: 1-3 m/s (2-5 kt glassy calm!)
    //  - Outer cyclone / trade belt: 6-11 m/s (12-21 kt fresh sailing!)
    //  - Inner cyclone gale ring & cold front: 18-26 m/s (35-50 kt storm!)
    const windScale = 0.275;
    let windEastMs = (pgfE * ca - pgfS * sa) * windScale;
    let windSouthMs = (pgfE * sa + pgfS * ca) * windScale;

    // Sample precomputed geography & mountain elevation gradient at UV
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
      -1
    );

    // Anticyclonic high-pressure subsidence flattens background zonal gradients -> genuine 2-5 kt glassy calm!
    if (localizedWeather && front.highSubsidence > 0.02) {
      const calmDamp = 1.0 - front.highSubsidence * 0.84;
      windEastMs *= calmDamp;
      windSouthMs *= calmDamp;
    }

    // Add localized cold-front squall surge
    windEastMs += front.squallE * 1.18;
    windSouthMs += front.squallS * 1.18;

    // Gentle cap at violent storm speeds (~27 m/s = 52 kt)
    const mag = Math.hypot(windEastMs, windSouthMs);
    if (mag > 27.0) {
      const s = 27.0 / mag;
      windEastMs *= s;
      windSouthMs *= s;
    }

    // Classify human-readable weather zone
    let regimeLabel = 'Fair Marine Breeze';
    if (!localizedWeather) {
      regimeLabel =
        globalCloudBias > 0.7 ? 'Global Overcast' : globalCloudBias < 0.25 ? 'Global Clear' : 'Global Uniform';
    } else if (front.seaEffectSnow > 0.30 && front.precipPhase === 'snow') {
      regimeLabel = 'Sea-Effect Snow';
    } else if (front.coldFront > 0.42) {
      regimeLabel = front.precipPhase === 'snow' ? 'Cold Front Blizzard' : 'Cold Front Squall';
    } else if (front.occludedFront > 0.42) {
      regimeLabel = front.precipPhase === 'snow' ? 'Occluded Snow Shield' : 'Occluded Front';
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
      cape: front.cape,
      precipPhase: front.precipPhase,
      snowFraction: front.snowFraction,
      shelfCloudFactor: front.shelfCloudFactor,
      occludedFrontStrength: front.occludedFront,
      orographicLift: front.orographicLift,
      regimeLabel,
    };
  }

  /**
   * Rebuilds the live 128x64 equirectangular Nubis Weather DataTexture (RGBA8) in <0.3ms:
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
  private rebuildWeatherTexture(
    sunDir: Vec3,
    simTimeSec: number,
    globalCloudBias: number,
    localizedWeather: boolean
  ): void {
    const W = this.texWidth;
    const H = this.texHeight;
    const data = this.weatherData;
    const extra = this.extraWeatherData;
    const oroGrid = this.orographicLiftGrid;
    const dirs = this.gridDirs;
    const eastX = this.gridEastX;
    const eastZ = this.gridEastZ;
    const lands = this.gridLandMask;
    const sdfs = this.gridSdf;
    const elevs = this.gridElev;
    const gradE = this.gridGradElevE;
    const gradS = this.gridGradElevS;
    const pGrid = this.pGrid;

    this.refreshCenterCache();

    // Fast scalar pressure grid first so wind gradient uses direct grid neighbors (10x faster than 5x sphere calls!)
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    for (let i = 0; i < W * H; i++) {
      tmpDir.x = dirs[i * 3 + 0];
      tmpDir.y = dirs[i * 3 + 1];
      tmpDir.z = dirs[i * 3 + 2];
      pGrid[i] = this.samplePressureHpa(tmpDir, sunDir);
    }

    const dLonRad = TWO_PI / W;
    const dLatRad = Math.PI / H;

    for (let iy = 0; iy < H; iy++) {
      const iyUp = Math.max(0, iy - 1);
      const iyDn = Math.min(H - 1, iy + 1);
      const v = (iy + 0.5) / H;
      const lat = (0.5 - v) * Math.PI;
      const cosLat = Math.max(0.18, Math.cos(lat));
      const sinLat = Math.sin(lat);
      const hemiSign = sinLat >= 0 ? 1 : -1;
      const coriolisWeight = smoothstep(0.05, 0.34, Math.abs(sinLat));
      const deflectAngle = 68.0 * DEG2RAD * hemiSign * coriolisWeight;
      const ca = Math.cos(deflectAngle);
      const sa = Math.sin(deflectAngle);
      const inv2Dx = 1.0 / (2.0 * dLonRad * cosLat);
      const inv2Dy = 1.0 / Math.max(1e-4, (iyDn - iyUp) * dLatRad);

      for (let ix = 0; ix < W; ix++) {
        const idx = iy * W + ix;
        tmpDir.x = dirs[idx * 3 + 0];
        tmpDir.y = dirs[idx * 3 + 1];
        tmpDir.z = dirs[idx * 3 + 2];

        // Compute local geostrophic + friction wind vector BEFORE frontal/orographic evaluation
        const ixL = (ix - 1 + W) % W;
        const ixR = (ix + 1) % W;
        const pgfE = -(pGrid[iy * W + ixR] - pGrid[iy * W + ixL]) * inv2Dx;
        const pgfS = -(pGrid[iyDn * W + ix] - pGrid[iyUp * W + ix]) * inv2Dy;
        const wE = (pgfE * ca - pgfS * sa) * 0.275;
        const wS = (pgfE * sa + pgfS * ca) * 0.275;

        const front = this.evaluateFrontsAndClouds(
          tmpDir,
          sunDir,
          simTimeSec,
          lands[idx],
          globalCloudBias,
          localizedWeather,
          sdfs[idx],
          elevs[idx],
          gradE[idx],
          gradS[idx],
          wE,
          wS,
          eastX[idx],
          eastZ[idx],
          idx
        );

        const calmDamp = localizedWeather ? 1.0 - front.highSubsidence * 0.84 : 1.0;
        const gradWindMs = Math.hypot(wE, wS) * calmDamp;
        const sqWindMs = Math.hypot(front.squallE, front.squallS) * 1.18;
        const localWindNorm = clamp((gradWindMs + sqWindMs * 0.85) / 24.0, 0.0, 1.0);

        const p = idx * 4;
        data[p + 0] = Math.round(clamp(front.coverage, 0, 1) * 255);
        data[p + 1] = Math.round(clamp(front.cloudType, 0, 1) * 255);
        data[p + 2] = Math.round(clamp(front.precip, 0, 1) * 255);
        data[p + 3] = Math.round(localWindNorm * 255);

        extra[p + 0] = Math.round(clamp(front.cape, 0, 1) * 255);
        extra[p + 1] = Math.round(clamp(front.snowFraction, 0, 1) * 255);
        extra[p + 2] = Math.round(clamp(front.shelfCloudFactor, 0, 1) * 255);
        extra[p + 3] = Math.round(clamp(front.occludedFront, 0, 1) * 255);

        oroGrid[idx] = front.orographicLift;
      }
    }

    this.weatherTexVersion++;
  }
}
