import { BalticGeography } from './balticGeography';
import { WindEngine } from './windEngine';
import { Vec3 } from './types';
import { clamp, normalizeAngleDeg } from './noise';
import { dirToEquirectUV, equirectUVToDir } from './planetMath';

const TWO_PI = Math.PI * 2;
const RAD2DEG = 180 / Math.PI;

/** Coarse spherical swell propagation grid dimensions (64 lon x 32 lat x 8 compass sectors) */
export const SWELL_GRID_W = 64;
export const SWELL_GRID_H = 32;
/** Matches DIR_SECTORS = 8 in oceanWaveEngine.ts (0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW) */
export const SWELL_SECTORS = 8;

/** Upper bound of swellHeightMap encoding (0..255 -> 0..4.5 m significant swell height) */
export const SWELL_MAX_HS_M = 4.5;

/** Calibrated angular group velocity (rad/s) so cyclone swells cross the Baltic & oceans in ~20-60s */
const SWELL_CG_RAD_PER_SEC = 0.044;
/** Minimum 10m wind speed (m/s, ~15 kt) required to generate long-period propagating groundswell */
const WIND_THRESHOLD_MS = 7.5;
/** Reference storm wind excess (m/s) for normalized swell generation scaling */
const WIND_EXCESS_REF_MS = 14.0;
/** Total directional swell energy injection rate (m^2/s) at wind speed = 21.5 m/s (~42 kt gale) */
const SWELL_SOURCE_GAIN = 0.082;
/** Gentle open-ocean viscous & dispersive attenuation rate (1/s) */
const SWELL_DECAY_RATE = 0.018;
/** Per-sector energy safety cap (m^2) preventing runaway energy under extreme global forcing */
const MAX_SECTOR_ENERGY = 2.6;
/** Maximum per-substep displacement in grid cells so swells never tunnel through thin islands */
const MAX_STEP_CELLS = 0.72;
/** Target async advection interval (~5.5 Hz, every 0.18s accumulated time) */
const STEP_INTERVAL_SEC = 0.18;
/** Number of water cells refreshed per non-advection frame (~0.09ms/frame; full globe every ~1.7s at 60fps) */
const WIND_SLICE_PER_FRAME = 16;

export interface SwellGridSample {
  /** Directional propagated groundswell energy E(s) in m^2 across the 8 fixed compass sectors */
  sectorEnergy: Float32Array;
  /** Total integrated groundswell variance m0 = sum(sectorEnergy) in m^2 */
  totalEnergy: number;
  /** Significant propagated swell height Hs = 4 * sqrt(totalEnergy) in meters */
  swellHsM: number;
  /** Dominant swell propagation direction TO in radians (0=N, pi/2=E, pi=S, 3*pi/2=W) */
  dominantToRad: number;
  /** Dominant swell origin direction FROM in degrees [0, 360) */
  dominantFromDeg: number;
}

/**
 * Renderer-independent Spherical Wave Action / Swell Energy Propagation Grid (64 x 32 x 8).
 *
 * Advects long-period ocean & Baltic groundswell energy E(lon, lat, sector) across the miniature
 * planet using unconditionally stable Semi-Lagrangian group-velocity advection:
 *  - Active cyclones & cold fronts inject directional swell energy where U10 > 7.5 m/s (~15 kt).
 *  - Swells radiate out of storm cores across open seas into calm sunny anticyclone zones over
 *    20-60 seconds of play time.
 *  - Continents & islands (Gotland, Bornholm, Hel Peninsula, Sweden, etc.) cleanly absorb incident
 *    energy and cast realistic lee swell shadows.
 *  - Amortizes 10m wind field sampling cleanly across frames so every `step()` call stays < 0.25ms.
 *  - Exposes a 64x32 Uint8Array `swellHeightMap` (0..255 -> 0..4.5m Hs) + `swellMapVersion` for
 *    optional Mini-Planet Globe visualization.
 */
export class SphericalSwellGrid {
  public readonly width = SWELL_GRID_W;
  public readonly height = SWELL_GRID_H;
  public readonly sectors = SWELL_SECTORS;

  /** Precomputed open-water mask (64 * 32): 1 = open water, 0 = land (absorbs & blocks swells) */
  public readonly waterMask: Uint8Array;
  /** Precomputed unit sphere cell directions (64 * 32 * 3) for ultra-fast stepping */
  public readonly cellDirs: Float32Array;
  /** Fixed compass azimuths (rad) for sectors 0..7 (0=N, pi/2=E, pi=S, 3*pi/2=W) */
  public readonly sectorAzimuths: Float32Array;

  /** Encoded 64x32 propagated swell Hs map (0..255 maps 0..4.5 m) for globe/radar overlays */
  public readonly swellHeightMap: Uint8Array;
  /** Monotonically incremented whenever `swellHeightMap` is updated */
  public swellMapVersion = 1;

  /** Ping-pong directional swell energy buffers (64 * 32 * 8) in m^2; energyA is always current */
  private energyA: Float32Array;
  private energyB: Float32Array;

  /** Compact list of open-water cell indices for amortized wind sampling */
  private readonly waterIndices: Uint16Array;
  /** Cached per-cell 10m wind speed (m/s) & direction TO (rad) updated continuously via windEngine */
  private readonly cachedWindSpeedMs: Float32Array;
  private readonly cachedWindToRad: Float32Array;
  private windCursor = 0;
  private windInitialized = false;
  private refreshedSinceAdvect = false;

  private readonly sectorSinAz: Float32Array;
  private readonly sectorCosAz: Float32Array;
  private readonly rowInvCosLat: Float32Array;
  private readonly dirWeightsScratch = new Float32Array(SWELL_SECTORS);
  private readonly sampleDirScratch: Vec3 = { x: 0, y: 1, z: 0 };

  private accumSec = 0;

  constructor(geography: BalticGeography, windEngine?: WindEngine, initialSimTimeSec = 0) {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const cellCount = W * H;

    this.waterMask = new Uint8Array(cellCount);
    this.cellDirs = new Float32Array(cellCount * 3);
    this.swellHeightMap = new Uint8Array(cellCount);
    this.energyA = new Float32Array(cellCount * S);
    this.energyB = new Float32Array(cellCount * S);
    this.cachedWindSpeedMs = new Float32Array(cellCount);
    this.cachedWindToRad = new Float32Array(cellCount);

    this.sectorAzimuths = new Float32Array(S);
    this.sectorSinAz = new Float32Array(S);
    this.sectorCosAz = new Float32Array(S);
    for (let s = 0; s < S; s++) {
      const az = (s / S) * TWO_PI;
      this.sectorAzimuths[s] = az;
      this.sectorSinAz[s] = Math.sin(az);
      this.sectorCosAz[s] = Math.cos(az);
    }

    this.rowInvCosLat = new Float32Array(H);
    const waterList: number[] = [];

    for (let iy = 0; iy < H; iy++) {
      const v = (iy + 0.5) / H;
      const latRad = (0.5 - v) * Math.PI;
      // Clamp away from polar singularities so high-latitude zonal advection stays smooth & bounded
      this.rowInvCosLat[iy] = 1.0 / Math.max(0.22, Math.cos(latRad));

      for (let ix = 0; ix < W; ix++) {
        const u = (ix + 0.5) / W;
        const dir = equirectUVToDir(u, v);
        const cellIdx = iy * W + ix;
        const d3 = cellIdx * 3;
        this.cellDirs[d3 + 0] = dir.x;
        this.cellDirs[d3 + 1] = dir.y;
        this.cellDirs[d3 + 2] = dir.z;

        const geo = geography.sampleDir(dir);
        if (!geo.isLand) {
          this.waterMask[cellIdx] = 1;
          waterList.push(cellIdx);
        } else {
          this.waterMask[cellIdx] = 0;
        }
      }
    }

    this.waterIndices = new Uint16Array(waterList);

    if (windEngine) {
      this.prewarm(windEngine, initialSimTimeSec);
    }
  }

  /** Clear all stored swell energy back to calm flat sea */
  public reset(): void {
    this.energyA.fill(0);
    this.energyB.fill(0);
    this.swellHeightMap.fill(0);
    this.accumSec = 0;
    this.swellMapVersion++;
  }

  /** Immediately refresh the cached 10m wind field across all open-water cells */
  public refreshWindField(windEngine: WindEngine, simTimeSec: number): void {
    const waterIndices = this.waterIndices;
    const cellDirs = this.cellDirs;
    const tmpDir = this.sampleDirScratch;
    const speeds = this.cachedWindSpeedMs;
    const toRads = this.cachedWindToRad;

    for (let i = 0; i < waterIndices.length; i++) {
      const cellIdx = waterIndices[i];
      const d3 = cellIdx * 3;
      tmpDir.x = cellDirs[d3 + 0];
      tmpDir.y = cellDirs[d3 + 1];
      tmpDir.z = cellDirs[d3 + 2];
      const wind = windEngine.sampleWindAtDir(tmpDir, 10.0, simTimeSec);
      speeds[cellIdx] = Number.isFinite(wind.speedMs) ? wind.speedMs : 0;
      toRads[cellIdx] = Number.isFinite(wind.toRad) ? wind.toRad : 0;
    }

    this.windCursor = 0;
    this.windInitialized = true;
    this.refreshedSinceAdvect = true;
  }

  /** Refresh a small ring-buffer slice of water cells (~0.10ms) to keep wind sources live with zero stutter */
  private refreshWindSlice(windEngine: WindEngine, simTimeSec: number, count: number): void {
    const waterIndices = this.waterIndices;
    const totalWater = waterIndices.length;
    if (totalWater === 0) return;

    const cellDirs = this.cellDirs;
    const tmpDir = this.sampleDirScratch;
    const speeds = this.cachedWindSpeedMs;
    const toRads = this.cachedWindToRad;
    let cursor = this.windCursor;

    for (let k = 0; k < count; k++) {
      const cellIdx = waterIndices[cursor];
      cursor++;
      if (cursor >= totalWater) cursor = 0;

      const d3 = cellIdx * 3;
      tmpDir.x = cellDirs[d3 + 0];
      tmpDir.y = cellDirs[d3 + 1];
      tmpDir.z = cellDirs[d3 + 2];
      const wind = windEngine.sampleWindAtDir(tmpDir, 10.0, simTimeSec);
      speeds[cellIdx] = Number.isFinite(wind.speedMs) ? wind.speedMs : 0;
      toRads[cellIdx] = Number.isFinite(wind.toRad) ? wind.toRad : 0;
    }

    this.windCursor = cursor;
    this.refreshedSinceAdvect = true;
  }

  /**
   * Run ~24 quick semi-Lagrangian advection + wind injection steps so realistic basin-crossing
   * swells radiated from active cyclones already exist at t = 0 (or after a weather reset).
   */
  public prewarm(windEngine: WindEngine, simTimeSec = 0, steps = 24, subDt = 1.4): void {
    const safeSteps = Math.max(1, Math.floor(steps));
    const safeSubDt = clamp(subDt, 0.1, 2.5);

    this.refreshWindField(windEngine, simTimeSec);
    for (let i = 0; i < safeSteps; i++) {
      this.advectAndInject(safeSubDt, false);
    }
    this.rebuildSwellHeightMap();
  }

  /**
   * Low-cost asynchronous-style swell grid step (~5.5 Hz advection every 0.18s accumulated time,
   * with amortized wind-source refreshes on intermediate frames so every call stays < 0.25ms).
   */
  public step(dt: number, windEngine: WindEngine, simTimeSec: number, timeScale = 1.0): void {
    if (!Number.isFinite(dt) || dt <= 0) return;

    if (!this.windInitialized) {
      this.refreshWindField(windEngine, simTimeSec);
    }

    if (timeScale <= 0) return;

    const safeDt = Math.min(dt, 0.1);
    this.accumSec += safeDt;

    if (this.accumSec < STEP_INTERVAL_SEC) {
      // Amortize 10m wind sampling across non-advection frames (~0.10ms/frame)
      this.refreshWindSlice(windEngine, simTimeSec, WIND_SLICE_PER_FRAME);
      return;
    }

    // If caller steps coarsely (e.g. directly at 5 Hz), still keep wind field moving forward
    if (!this.refreshedSinceAdvect) {
      this.refreshWindSlice(windEngine, simTimeSec, WIND_SLICE_PER_FRAME);
    }
    this.refreshedSinceAdvect = false;

    const elapsed = Math.min(this.accumSec, STEP_INTERVAL_SEC * 3.0);
    this.accumSec = 0;

    // Scale swell propagation directly with timeScale (sub-stepped safely so swells never tunnel through islands!)
    const rateScale = clamp(Math.pow(Math.max(1, timeScale), 0.58), 1.0, 22.0);
    const totalSubDt = elapsed * rateScale;

    this.advectAndInject(totalSubDt, true);
  }

  /**
   * Core Semi-Lagrangian spherical advection + storm wind source injection + gentle dissipation.
   * Operates strictly on flat typed arrays (~0.14ms per full 64x32x8 update).
   */
  private advectAndInject(totalSubDt: number, updateMap: boolean): void {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const cellsPerRad = H / Math.PI; // Equal to W / (2*PI) for 64x32 equirectangular grid

    // Sub-step if displacement would exceed MAX_STEP_CELLS so swells never skip over narrow islands
    const rawStepCells = SWELL_CG_RAD_PER_SEC * totalSubDt * cellsPerRad;
    const subSteps = rawStepCells > MAX_STEP_CELLS ? Math.min(8, Math.ceil(rawStepCells / MAX_STEP_CELLS)) : 1;
    const subDt = totalSubDt / subSteps;
    const stepRad = SWELL_CG_RAD_PER_SEC * subDt;
    const stepCells = Math.min(stepRad * cellsPerRad, MAX_STEP_CELLS);
    const decay = Math.exp(-subDt * SWELL_DECAY_RATE);

    const waterMask = this.waterMask;
    const windSpeeds = this.cachedWindSpeedMs;
    const windToRads = this.cachedWindToRad;
    const sinAz = this.sectorSinAz;
    const cosAz = this.sectorCosAz;
    const rowInvCosLat = this.rowInvCosLat;
    const dirWeights = this.dirWeightsScratch;

    const minY = 0.5;
    const maxY = H - 1.5;

    for (let iter = 0; iter < subSteps; iter++) {
      const src = this.energyA;
      const dst = this.energyB;

      for (let iy = 0; iy < H; iy++) {
        const invCosLat = rowInvCosLat[iy];
        const rowOffset = iy * W;

        for (let ix = 0; ix < W; ix++) {
          const cellIdx = rowOffset + ix;
          const base = cellIdx * S;

          if (waterMask[cellIdx] === 0) {
            // Land absorbs 100% of incident swell energy, casting clean lee shadows
            for (let s = 0; s < S; s++) dst[base + s] = 0;
            continue;
          }

          // 1. Storm wind source injection (only where U10 > 7.5 m/s ~ 15 kt)
          const speedMs = windSpeeds[cellIdx];
          let hasWindSource = false;
          let sourceScale = 0;

          if (speedMs > WIND_THRESHOLD_MS) {
            const excess = (speedMs - WIND_THRESHOLD_MS) / WIND_EXCESS_REF_MS;
            const totalInject = SWELL_SOURCE_GAIN * Math.pow(excess, 2.2) * subDt;
            const toRad = windToRads[cellIdx];
            const windSin = Math.sin(toRad);
            const windCos = Math.cos(toRad);

            let weightSum = 0;
            for (let s = 0; s < S; s++) {
              // cos(az - windToRad) = cos(az)*cos(windToRad) + sin(az)*sin(windToRad)
              const cosAlign = cosAz[s] * windCos + sinAz[s] * windSin;
              const w = cosAlign > 0 ? cosAlign * cosAlign * cosAlign : 0;
              dirWeights[s] = w;
              weightSum += w;
            }
            if (weightSum > 1e-6 && totalInject > 0) {
              hasWindSource = true;
              sourceScale = totalInject / weightSum;
            }
          }

          // 2. Semi-Lagrangian backward trace along (-sin(az), +cos(az)) for each compass sector
          //    (equirectangular v=0 is North Pole, +v/+iy is South, +u/+ix is East)
          for (let s = 0; s < S; s++) {
            let sx = ix - sinAz[s] * stepCells * invCosLat;
            while (sx < 0) sx += W;
            while (sx >= W) sx -= W;

            let backY = iy + cosAz[s] * stepCells;
            if (backY < minY) backY = minY;
            else if (backY > maxY) backY = maxY;

            // Check nearest upstream cell so land walls sharply block incoming swell energy
            let nearX = (sx + 0.5) | 0;
            if (nearX >= W) nearX = 0;
            const nearY = (backY + 0.5) | 0;
            let advectedE = 0;

            if (waterMask[nearY * W + nearX] === 1) {
              const x0 = sx | 0;
              const y0 = backY | 0;
              const x1 = x0 + 1 < W ? x0 + 1 : 0;
              const y1 = y0 + 1 < H ? y0 + 1 : H - 1;
              const tx = sx - x0;
              const ty = backY - y0;

              const r0 = y0 * W;
              const r1 = y1 * W;
              const i00 = r0 + x0;
              const i10 = r0 + x1;
              const i01 = r1 + x0;
              const i11 = r1 + x1;

              const e00 = waterMask[i00] === 1 ? src[i00 * S + s] : 0;
              const e10 = waterMask[i10] === 1 ? src[i10 * S + s] : 0;
              const e01 = waterMask[i01] === 1 ? src[i01 * S + s] : 0;
              const e11 = waterMask[i11] === 1 ? src[i11 * S + s] : 0;

              const a = e00 + (e10 - e00) * tx;
              const b = e01 + (e11 - e01) * tx;
              advectedE = a + (b - a) * ty;
            }

            // 3. Apply wind source + gentle viscous/breaking decay + strict safety clamp
            let nextE = advectedE * decay;
            if (hasWindSource) {
              nextE += dirWeights[s] * sourceScale;
            }
            dst[base + s] =
              nextE > 0 && Number.isFinite(nextE)
                ? nextE > MAX_SECTOR_ENERGY
                  ? MAX_SECTOR_ENERGY
                  : nextE
                : 0;
          }
        }
      }

      // Swap ping-pong arrays (energyA always holds the latest valid state)
      this.energyA = dst;
      this.energyB = src;
    }

    if (updateMap) {
      this.rebuildSwellHeightMap();
    }
  }

  /** Recomputes the lightweight 64x32 Uint8Array swell Hs map (0..255 -> 0..4.5 m) */
  private rebuildSwellHeightMap(): void {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const cellCount = W * H;
    const energy = this.energyA;
    const waterMask = this.waterMask;
    const outMap = this.swellHeightMap;
    const invMaxHs = 255.0 / SWELL_MAX_HS_M;

    for (let i = 0; i < cellCount; i++) {
      if (waterMask[i] === 0) {
        outMap[i] = 0;
        continue;
      }
      const base = i * S;
      let totalE = 0;
      for (let s = 0; s < S; s++) {
        totalE += energy[base + s];
      }
      const hs = totalE > 0 ? 4.0 * Math.sqrt(totalE) : 0;
      const encoded = Math.round(hs * invMaxHs);
      outMap[i] = encoded <= 0 ? 0 : encoded >= 255 ? 255 : encoded;
    }

    this.swellMapVersion++;
  }

  /**
   * Bilinearly interpolates all 8 directional swell energy sectors at any unit direction `dir`
   * on the spherical planet.
   */
  public sampleAtDir(dir: Vec3): SwellGridSample {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const energy = this.energyA;
    const sinAz = this.sectorSinAz;
    const cosAz = this.sectorCosAz;

    const { u, v } = dirToEquirectUV(dir);
    let uu = u % 1;
    if (uu < 0) uu += 1;

    let fx = uu * W - 0.5;
    if (fx < 0) fx += W;
    if (fx >= W) fx = 0;

    const fy = clamp(v * H - 0.5, 0, H - 1);

    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = (x0 + 1) % W;
    const y1 = y0 + 1 < H ? y0 + 1 : H - 1;
    const tx = fx - x0;
    const ty = fy - y0;

    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;

    const b00 = (y0 * W + x0) * S;
    const b10 = (y0 * W + x1) * S;
    const b01 = (y1 * W + x0) * S;
    const b11 = (y1 * W + x1) * S;

    const sectorEnergy = new Float32Array(S);
    let totalEnergy = 0;
    let vecE = 0;
    let vecN = 0;

    for (let s = 0; s < S; s++) {
      const e =
        energy[b00 + s] * w00 +
        energy[b10 + s] * w10 +
        energy[b01 + s] * w01 +
        energy[b11 + s] * w11;
      const safeE = e > 0 && Number.isFinite(e) ? e : 0;
      sectorEnergy[s] = safeE;
      totalEnergy += safeE;
      vecE += safeE * sinAz[s];
      vecN += safeE * cosAz[s];
    }

    const swellHsM = totalEnergy > 0 ? 4.0 * Math.sqrt(totalEnergy) : 0;
    let dominantToRad = 0;
    if (Math.hypot(vecE, vecN) > 1e-6) {
      dominantToRad = Math.atan2(vecE, vecN);
      if (dominantToRad < 0) dominantToRad += TWO_PI;
    }
    const dominantFromDeg = normalizeAngleDeg(dominantToRad * RAD2DEG + 180);

    return {
      sectorEnergy,
      totalEnergy,
      swellHsM,
      dominantToRad,
      dominantFromDeg,
    };
  }
}
