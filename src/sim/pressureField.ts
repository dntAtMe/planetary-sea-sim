import { BalticGeography } from './balticGeography';
import { Vec3 } from './types';
import { angleDiffRad, clamp, fbm2D, smoothstep } from './noise';
import { dirToLatLon, dot3, equirectUVToDir, getTangentFrame, latLonToDir, normalize3 } from './planetMath';

const DEG2RAD = Math.PI / 180;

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
  /** Lifecycle maturity [0.35..1.0] affecting frontal sharpness & storm strength */
  intensity: number;
  /** Phase offset for subtle frontal rotation/wobble */
  frontPhase: number;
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
  /** Human-readable local weather regime */
  regimeLabel: string;
}

/**
 * Physically-grounded Localized Planetary Weather & Norwegian Cyclone Front Engine.
 *
 * Instead of uniform global weather across the whole planet, distinct weather regimes
 * coexist simultaneously on the miniature globe:
 *  - Mature Low-Pressure Cyclones ('L') with comma-shaped cloud heads, sharp trailing
 *    Cold Front cumulonimbus squall walls, broad Warm Front nimbostratus rain shields,
 *    and clear stratospheric Dry Slots!
 *  - High-Pressure Anticyclones ('H') with subsiding dry air, 2-6 kt calm seas & sunny blue skies!
 *  - Diurnal sunlit coastal/island convective cumulus clouds!
 *  - Live 128x64 equirectangular RGBA Weather Map (Nubis standard: R=Coverage, G=Type, B=Precip, A=Wind)
 *    uploaded smoothly to GPU for volumetric clouds, rain shafts, ocean storm roughness & globe radar!
 */
export class PlanetaryPressureField {
  public readonly centers: PressureSystemCenter[] = [];

  /** GPU-packed cyclone centers (up to 6 centers x vec4: dirX, dirY, dirZ, signedStrength) */
  public readonly gpuCenters = new Float32Array(6 * 4);

  /** Equirectangular Nubis Weather Texture (128x64 RGBA8): R=coverage, G=cloudType, B=precip, A=windNorm */
  public readonly texWidth = 128;
  public readonly texHeight = 64;
  public readonly weatherData: Uint8Array;
  public weatherTexVersion = 1;

  /** Precomputed unit sphere directions & land mask for fast <0.25ms weather map synthesis */
  private readonly gridDirs: Float32Array;
  private readonly gridLandMask: Float32Array;
  private accumRebuildSec = 99;

  constructor(geography?: BalticGeography) {
    this.weatherData = new Uint8Array(this.texWidth * this.texHeight * 4);
    this.gridDirs = new Float32Array(this.texWidth * this.texHeight * 3);
    this.gridLandMask = new Float32Array(this.texWidth * this.texHeight);

    for (let iy = 0; iy < this.texHeight; iy++) {
      const v = (iy + 0.5) / this.texHeight;
      for (let ix = 0; ix < this.texWidth; ix++) {
        const u = (ix + 0.5) / this.texWidth;
        const d = equirectUVToDir(u, v);
        const idx = iy * this.texWidth + ix;
        this.gridDirs[idx * 3 + 0] = d.x;
        this.gridDirs[idx * 3 + 1] = d.y;
        this.gridDirs[idx * 3 + 2] = d.z;
        if (geography) {
          const sdf = geography.sampleDir(d).coastSdf;
          // Smooth coastal+inland mask for daytime convective cumulus over islands & continents
          this.gridLandMask[idx] = smoothstep(-24, 38, sdf);
        }
      }
    }

    // 5 living planetary synoptic systems: 3 Cyclones ('L') with active fronts + 2 Sunny Anticyclones ('H')
    this.centers = [
      {
        id: 'baltic-cyclone',
        type: 'L',
        dir: latLonToDir(39, -28),
        deltaHpa: -42,
        radiusRad: 0.44,
        driftLonRate: 0.0024,
        lat: 39,
        lon: -28,
        baseLat: 39,
        intensity: 0.95,
        frontPhase: 0.0,
      },
      {
        id: 'azores-high',
        type: 'H',
        dir: latLonToDir(18, 36),
        deltaHpa: 26,
        radiusRad: 0.54,
        driftLonRate: 0.0011,
        lat: 18,
        lon: 36,
        baseLat: 18,
        intensity: 1.0,
        frontPhase: 1.4,
      },
      {
        id: 'boreal-cyclone',
        type: 'L',
        dir: latLonToDir(50, 128),
        deltaHpa: -44,
        radiusRad: 0.46,
        driftLonRate: 0.0028,
        lat: 50,
        lon: 128,
        baseLat: 50,
        intensity: 0.92,
        frontPhase: 2.7,
      },
      {
        id: 'southern-cyclone',
        type: 'L',
        dir: latLonToDir(-38, -116),
        deltaHpa: -46,
        radiusRad: 0.48,
        driftLonRate: 0.0030,
        lat: -38,
        lon: -116,
        baseLat: -38,
        intensity: 0.98,
        frontPhase: 4.1,
      },
      {
        id: 'southern-high',
        type: 'H',
        dir: latLonToDir(-18, 18),
        deltaHpa: 25,
        radiusRad: 0.56,
        driftLonRate: 0.0010,
        lat: -18,
        lon: 18,
        baseLat: -18,
        intensity: 1.0,
        frontPhase: 5.2,
      },
    ];

    this.packGpuCenters();
    this.rebuildWeatherTexture({ x: 0.4, y: 0.5, z: 0.7 }, 0, 0.44, true);
  }

  public step(
    dt: number,
    simTimeSec: number,
    timeScale: number,
    sunDir: Vec3,
    globalCloudBias: number,
    localizedWeather: boolean
  ): void {
    const safeDt = Math.min(dt, 0.08);
    const rateScale = 1.0 + clamp(timeScale / 420, 0, 4.5);

    for (let i = 0; i < this.centers.length; i++) {
      const c = this.centers[i];
      c.lon += ((c.driftLonRate * rateScale * safeDt * 180) / Math.PI);
      if (c.lon > 180) c.lon -= 360;
      if (c.lon < -180) c.lon += 360;
      const latOsc = Math.sin(simTimeSec * 0.0055 + i * 1.9) * 4.2;
      c.lat = clamp(c.baseLat + latOsc, -66, 66);
      c.dir = latLonToDir(c.lat, c.lon);
      // Gentle natural cyclone breathing (deepening / occluding over time)
      if (c.type === 'L') {
        c.intensity = clamp(0.84 + 0.16 * Math.sin(simTimeSec * 0.008 + c.frontPhase), 0.65, 1.08);
      }
    }

    this.packGpuCenters();

    // Update the 128x64 GPU Weather Texture smoothly at ~12 Hz (imperceptibly fluid & ultra-fast!)
    this.accumRebuildSec += safeDt;
    if (this.accumRebuildSec >= 0.08) {
      this.accumRebuildSec = 0;
      this.rebuildWeatherTexture(sunDir, simTimeSec, globalCloudBias, localizedWeather);
    }
  }

  /** Force an immediate weather texture refresh after user spawns a front or changes presets */
  public forceRefresh(sunDir: Vec3, simTimeSec: number, globalCloudBias: number, localizedWeather: boolean): void {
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
    let low = this.centers.find((c) => c.type === 'L' && (c.lat >= 0) === sameHemi) || this.centers[0];
    // Place the cyclone core slightly poleward-east so the fierce Cold Front & inner gale ring hit targetDir!
    const coreLat = clamp(ll.lat + (sameHemi ? 9 : -9), -64, 64);
    let coreLon = ll.lon + 7;
    if (coreLon > 180) coreLon -= 360;
    low.lat = coreLat;
    low.baseLat = coreLat;
    low.lon = coreLon;
    low.dir = latLonToDir(low.lat, low.lon);
    low.deltaHpa = -36 - 18 * clamp(intensity, 0.3, 1.2);
    low.radiusRad = 0.44;
    low.intensity = clamp(0.95 + intensity * 0.15, 0.75, 1.15);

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
    low.deltaHpa = -32 - clamp((targetKnots - 10) * 0.75, 0, 22);
    low.intensity = clamp(0.85 + (targetKnots - 12) / 50, 0.75, 1.12);

    high.lat = clamp(ll.lat - (sameHemi ? 14 : -14), -58, 58);
    high.baseLat = high.lat;
    high.lon = ((ll.lon + 38 + 540) % 360) - 180;
    high.dir = latLonToDir(high.lat, high.lon);
    high.deltaHpa = 24;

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
   * Computes curve points (lat, lon) along a Cyclone's Cold Front and Warm Front arcs for the Globe Map!
   */
  public getFrontPolylines(c: PressureSystemCenter): {
    cold: Array<{ lat: number; lon: number }>;
    warm: Array<{ lat: number; lon: number }>;
  } {
    if (c.type !== 'L') return { cold: [], warm: [] };
    const h = c.lat >= 0 ? 1 : -1;
    const frame = getTangentFrame(c.dir);
    const cold: Array<{ lat: number; lon: number }> = [];
    const warm: Array<{ lat: number; lon: number }> = [];

    // Cold front sweeps equatorward & westward with cyclonic curvature
    for (let i = 0; i <= 7; i++) {
      const r = 0.07 + (i / 7) * 0.56;
      const az = h > 0 ? (196 + r * 68) * DEG2RAD : (344 - r * 68) * DEG2RAD;
      const dE = Math.sin(az);
      const dN = Math.cos(az);
      const p = normalize3({
        x: c.dir.x * Math.cos(r) + (frame.east.x * dE + frame.north.x * dN) * Math.sin(r),
        y: c.dir.y * Math.cos(r) + (frame.east.y * dE + frame.north.y * dN) * Math.sin(r),
        z: c.dir.z * Math.cos(r) + (frame.east.z * dE + frame.north.z * dN) * Math.sin(r),
      });
      cold.push(dirToLatLon(p));
    }

    // Warm front sweeps eastward & slightly equatorward ahead of the cyclone
    for (let i = 0; i <= 6; i++) {
      const r = 0.08 + (i / 6) * 0.44;
      const az = h > 0 ? (102 + r * 42) * DEG2RAD : (78 - r * 42) * DEG2RAD;
      const dE = Math.sin(az);
      const dN = Math.cos(az);
      const p = normalize3({
        x: c.dir.x * Math.cos(r) + (frame.east.x * dE + frame.north.x * dN) * Math.sin(r),
        y: c.dir.y * Math.cos(r) + (frame.east.y * dE + frame.north.y * dN) * Math.sin(r),
        z: c.dir.z * Math.cos(r) + (frame.east.z * dE + frame.north.z * dN) * Math.sin(r),
      });
      warm.push(dirToLatLon(p));
    }

    return { cold, warm };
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
   * Evaluates the full Norwegian Cyclone Model frontal cloud, type, precipitation & squall structure at unit dir `u`.
   */
  private evaluateFrontsAndClouds(
    u: Vec3,
    sunDir: Vec3,
    simTimeSec: number,
    landMask: number,
    globalCloudBias: number,
    localizedWeather: boolean
  ): {
    coverage: number;
    cloudType: number;
    precip: number;
    coldFront: number;
    warmFront: number;
    highSubsidence: number;
    squallE: number;
    squallS: number;
    squallIntensity: number;
    gustFrontVeerRad: number;
    downdraftGustMs: number;
  } {
    if (!localizedWeather) {
      // Uniform global mode if user explicitly turns off Localized Fronts
      const storminess = smoothstep(0.52, 0.92, globalCloudBias);
      return {
        coverage: clamp(globalCloudBias, 0.02, 0.98),
        cloudType: clamp(0.42 + storminess * 0.52, 0.15, 0.98),
        precip: storminess * 0.72,
        coldFront: 0,
        warmFront: 0,
        highSubsidence: 0,
        squallE: 0,
        squallS: 0,
        squallIntensity: storminess * 0.65,
        gustFrontVeerRad: 0,
        downdraftGustMs: 0,
      };
    }

    // Gentle planetary cloud bias offset around neutral 0.44 so the cloud slider still nudges global moisture cleanly
    const moistureBias = (globalCloudBias - 0.44) * 0.42;

    // Subtle organic planetary moisture bands (ITCZ equatorial puffiness + mid-lat storm tracks)
    const absLat = Math.abs(Math.asin(clamp(u.y, -1, 1)));
    const itczBand = 0.18 * Math.exp(-Math.pow(absLat / 0.16, 2));
    const macroNoise = fbm2D(u.x * 2.4 + simTimeSec * 0.004, u.z * 2.4 + u.y * 1.9, 2);

    let cov = 0.16 + itczBand + macroNoise * 0.14 + moistureBias;
    let typeNum = cov * 0.48; // default fair-weather cumulus
    let typeDen = cov + 0.05;
    let precip = 0.0;
    let coldFrontMax = 0.0;
    let warmFrontMax = 0.0;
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
        precip -= sub * 0.5;
        continue;
      }

      // Low-pressure Cyclone ('L') — Norwegian Cyclone Model Comma Cloud!
      const h = c.lat >= 0 ? 1 : -1;
      const frame = getTangentFrame(c.dir);
      const relX = u.x - cosAng * c.dir.x;
      const relY = u.y - cosAng * c.dir.y;
      const relZ = u.z - cosAng * c.dir.z;
      const dxE = relX * frame.east.x + relY * frame.east.y + relZ * frame.east.z;
      const dxN = relX * frame.north.x + relY * frame.north.y + relZ * frame.north.z;
      const ang = Math.atan2(dxE, dxN); // 0=N, +pi/2=E, pi=S, -pi/2=W
      const str = clamp(Math.abs(c.deltaHpa) / 42.0, 0.45, 1.35) * c.intensity;

      // 1. Comma Head: dense swirling cloud shield poleward & around the low-pressure core
      const headCore = Math.exp(-Math.pow(r / 0.25, 2.0));
      const poleSide = smoothstep(-0.35, 0.55, (dxN / (Math.hypot(dxE, dxN) + 1e-4)) * h);
      const commaHead = headCore * (0.62 + 0.55 * poleSide) * str;

      // 2. Sharp Trailing Cold Front Arc (towering Cumulonimbus squall line!)
      const coldAz = h > 0 ? (196 + r * 68) * DEG2RAD : (344 - r * 68) * DEG2RAD;
      const signedColdDiff = angleDiffRad(ang, coldAz);
      const dColdArc = r * Math.abs(signedColdDiff);
      const coldLenMask = smoothstep(0.04, 0.14, r) * (1.0 - smoothstep(0.50, 0.76, r));
      const coldFront = Math.exp(-Math.pow(dColdArc / 0.082, 2.0)) * coldLenMask * str;

      // Moving convective rain squall cells pulsing along the Cold Front & inner Comma Head!
      const cellWave = 0.52 + 0.48 * Math.sin(r * 24.0 - simTimeSec * 0.085 + c.frontPhase * 3.0);
      const squallCell = clamp((coldFront * (0.65 + 0.55 * cellWave) + commaHead * 0.58 * cellWave), 0, 1.15);
      squallIntensityMax = Math.max(squallIntensityMax, clamp(squallCell, 0, 1));

      // Leading Gust-Front Edge right AHEAD of the advancing Cold Front rain wall:
      // triggers sharp downdraft gust + 20-30° wind veer (CW in N. Hemi, CCW in S. Hemi)!
      const aheadDist = r * (-signedColdDiff * h); // positive just ahead (east/equatorward) of cold front
      const gustBand = Math.exp(-Math.pow((aheadDist - 0.048) / 0.036, 2.0)) * coldLenMask * str * (0.55 + 0.45 * cellWave);
      if (gustBand > 0.05) {
        gustFrontVeerRad += gustBand * (26.0 * DEG2RAD) * h;
        downdraftGustMs += gustBand * 5.2;
      }

      // 3. Broad Warm Front Shield ahead/east of cyclone (thick layered Nimbostratus / Stratus!)
      const warmAz = h > 0 ? (102 + r * 42) * DEG2RAD : (78 - r * 42) * DEG2RAD;
      const dWarmAng = Math.abs(angleDiffRad(ang, warmAz));
      const dWarmArc = r * dWarmAng;
      const warmLenMask = smoothstep(0.06, 0.16, r) * (1.0 - smoothstep(0.38, 0.62, r));
      const warmFront = Math.exp(-Math.pow(dWarmArc / 0.155, 2.0)) * warmLenMask * str;

      // 4. Dry Slot (Dry Intrusion): clear notch right behind the cold front sharpening the comma shape!
      const dryAz = h > 0 ? (248 + r * 48) * DEG2RAD : (292 - r * 48) * DEG2RAD;
      const dDryArc = r * Math.abs(angleDiffRad(ang, dryAz));
      const dryLenMask = smoothstep(0.14, 0.24, r) * (1.0 - smoothstep(0.42, 0.62, r));
      const drySlot = Math.exp(-Math.pow(dDryArc / 0.11, 2.0)) * dryLenMask * clamp(str, 0, 1.1);

      const headCov = commaHead * 0.88;
      const coldCov = coldFront * 0.94;
      const warmCov = warmFront * 0.72;

      cov += headCov + coldCov + warmCov - drySlot * 0.52;
      typeNum += coldCov * 0.96 + headCov * 0.78 + warmCov * 0.24;
      typeDen += coldCov + headCov + warmCov;

      precip += coldFront * (0.72 + 0.36 * cellWave) + commaHead * 0.68 + warmFront * 0.42 - drySlot * 0.4;
      coldFrontMax = Math.max(coldFrontMax, coldFront);
      warmFrontMax = Math.max(warmFrontMax, warmFront);

      if (coldFront > 0.12) {
        const pushAz = coldAz - h * (Math.PI * 0.42);
        const sqSpeed = coldFront * (7.8 + 3.2 * cellWave) * str;
        squallE += Math.sin(pushAz) * sqSpeed;
        squallS += -Math.cos(pushAz) * sqSpeed;
      }
    }

    // 5. Afternoon Solar Convective Cumulus over warm sunlit islands & continents!
    const solarWarmth = smoothstep(0.14, 0.68, dot3(u, sunDir));
    if (landMask > 0.05 && solarWarmth > 0.05 && highSubsidence < 0.75) {
      const landCu = landMask * solarWarmth * (1.0 - highSubsidence * 0.6) * 0.30;
      cov += landCu;
      typeNum += landCu * 0.58;
      typeDen += landCu;
    }

    const finalCov = clamp(cov, 0.0, 1.0);
    const finalType = clamp(typeNum / Math.max(typeDen, 0.05), 0.12, 1.0);
    const finalPrecip = clamp(precip, 0.0, 1.0) * smoothstep(0.38, 0.72, finalCov);

    return {
      coverage: finalCov,
      cloudType: finalType,
      precip: finalPrecip,
      coldFront: clamp(coldFrontMax, 0, 1),
      warmFront: clamp(warmFrontMax, 0, 1),
      highSubsidence: clamp(highSubsidence, 0, 1),
      squallE,
      squallS,
      squallIntensity: clamp(squallIntensityMax * smoothstep(0.45, 0.78, finalCov), 0, 1),
      gustFrontVeerRad: clamp(gustFrontVeerRad, -0.6, 0.6),
      downdraftGustMs: clamp(downdraftGustMs, 0, 8.5),
    };
  }

  /**
   * Computes complete localized atmospheric state at any 3D point on the planet:
   *  - Barometric pressure (hPa)
   *  - Geostrophic + Coriolis + friction + frontal squall wind (m/s)
   *  - Local Nubis cloud coverage, cloud type (Stratus/Cumulus/Cumulonimbus), precipitation & weather label!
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
    const pE1 = this.samplePressureHpa(normalize3({ x: u.x + frame.east.x * eps, y: u.y + frame.east.y * eps, z: u.z + frame.east.z * eps }), sunDir);
    const pE0 = this.samplePressureHpa(normalize3({ x: u.x - frame.east.x * eps, y: u.y - frame.east.y * eps, z: u.z - frame.east.z * eps }), sunDir);
    const pS1 = this.samplePressureHpa(normalize3({ x: u.x + frame.south.x * eps, y: u.y + frame.south.y * eps, z: u.z + frame.south.z * eps }), sunDir);
    const pS0 = this.samplePressureHpa(normalize3({ x: u.x - frame.south.x * eps, y: u.y - frame.south.y * eps, z: u.z - frame.south.z * eps }), sunDir);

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

    const front = this.evaluateFrontsAndClouds(u, sunDir, simTimeSec, landMask, globalCloudBias, localizedWeather);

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
      regimeLabel = globalCloudBias > 0.7 ? 'Global Overcast' : globalCloudBias < 0.25 ? 'Global Clear' : 'Global Uniform';
    } else if (front.coldFront > 0.42) {
      regimeLabel = 'Cold Front Squall';
    } else if (pC < 996 || front.precip > 0.52) {
      regimeLabel = 'Cyclone Storm Core';
    } else if (front.warmFront > 0.38) {
      regimeLabel = 'Warm Front Rain';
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
      regimeLabel,
    };
  }

  /**
   * Rebuilds the live 128x64 equirectangular Nubis Weather DataTexture (RGBA8) in <0.25ms:
   *   R = Cloud Coverage [0..1]
   *   G = Cloud Type [0..1] (0.15 Stratus, 0.50 Cumulus, 0.95 Cumulonimbus)
   *   B = Precipitation / Storm Darkening [0..1]
   *   A = Local Wind Norm [0..1] (speedMs / 25.0)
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
    const dirs = this.gridDirs;
    const lands = this.gridLandMask;

    // Fast scalar pressure grid first so wind gradient uses direct grid neighbors (10x faster than 5x sphere calls!)
    const pGrid = new Float32Array(W * H);
    const tmpDir: Vec3 = { x: 0, y: 0, z: 0 };

    for (let i = 0; i < W * H; i++) {
      tmpDir.x = dirs[i * 3 + 0];
      tmpDir.y = dirs[i * 3 + 1];
      tmpDir.z = dirs[i * 3 + 2];
      pGrid[i] = this.samplePressureHpa(tmpDir, sunDir);
    }

    const dLonRad = (Math.PI * 2) / W;
    const dLatRad = Math.PI / H;

    for (let iy = 0; iy < H; iy++) {
      const iyUp = Math.max(0, iy - 1);
      const iyDn = Math.min(H - 1, iy + 1);
      const v = (iy + 0.5) / H;
      const lat = (0.5 - v) * Math.PI;
      const cosLat = Math.max(0.18, Math.cos(lat));

      for (let ix = 0; ix < W; ix++) {
        const idx = iy * W + ix;
        tmpDir.x = dirs[idx * 3 + 0];
        tmpDir.y = dirs[idx * 3 + 1];
        tmpDir.z = dirs[idx * 3 + 2];

        const front = this.evaluateFrontsAndClouds(
          tmpDir,
          sunDir,
          simTimeSec,
          lands[idx],
          globalCloudBias,
          localizedWeather
        );

        // Approximate local synoptic wind speed from pressure gradient + cold-front squall
        const ixL = (ix - 1 + W) % W;
        const ixR = (ix + 1) % W;
        const dPdE = (pGrid[iy * W + ixR] - pGrid[iy * W + ixL]) / (2 * dLonRad * cosLat);
        const dPdS = (pGrid[iyDn * W + ix] - pGrid[iyUp * W + ix]) / (2 * dLatRad);
        const calmDamp = localizedWeather ? 1.0 - front.highSubsidence * 0.84 : 1.0;
        const gradWindMs = Math.hypot(dPdE, dPdS) * 0.275 * calmDamp;
        const sqWindMs = Math.hypot(front.squallE, front.squallS) * 1.18;
        const localWindNorm = clamp((gradWindMs + sqWindMs * 0.85) / 24.0, 0.0, 1.0);

        const p = idx * 4;
        data[p + 0] = Math.round(clamp(front.coverage, 0, 1) * 255);
        data[p + 1] = Math.round(clamp(front.cloudType, 0, 1) * 255);
        data[p + 2] = Math.round(clamp(front.precip, 0, 1) * 255);
        data[p + 3] = Math.round(localWindNorm * 255);
      }
    }

    this.weatherTexVersion++;
  }
}
