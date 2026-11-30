import { BalticGeography } from './balticGeography';
import { WindEngine } from './windEngine';
import { Vec3 } from './types';
import { clamp, normalizeAngleDeg } from './noise';
import { dirToEquirectUV, equirectUVToDir, getTangentFrame } from './planetMath';

const TWO_PI = Math.PI * 2;
const RAD2DEG = 180 / Math.PI;

/** Coarse spherical swell propagation grid dimensions (64 lon x 32 lat x 8 compass sectors) */
export const SWELL_GRID_W = 64;
export const SWELL_GRID_H = 32;
/** Matches DIR_SECTORS = 8 in oceanWaveEngine.ts (0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW) */
export const SWELL_SECTORS = 8;

/** Upper bound of swellHeightMap encoding (0..255 -> 0..4.5 m significant swell height) */
export const SWELL_MAX_HS_M = 4.5;

/**
 * 2 Dispersive Swell Period Bands (deep-water dispersion c_g = g*T/(4*pi)):
 *  - Band 0: Fast ~13.5s long-period forerunner groundswell (arrives first ahead of distant cyclones!)
 *  - Band 1: Main ~8.5s storm swell (carries core storm swell energy, arrives later & decays faster)
 */
const BAND0_CG_RAD_PER_SEC = 0.056;
const BAND1_CG_RAD_PER_SEC = 0.036;
const BAND0_DECAY_RATE = 0.013;
const BAND1_DECAY_RATE = 0.022;
const BAND0_WIND_THRESH_MS = 10.5;
const BAND1_WIND_THRESH_MS = 7.2;

const WIND_EXCESS_REF_MS = 14.0;
const SWELL_SOURCE_GAIN = 0.086;
const MAX_SECTOR_ENERGY = 2.6;
const MAX_STEP_CELLS = 0.72;
const STEP_INTERVAL_SEC = 0.18;
const WIND_SLICE_PER_FRAME = 16;

export interface SwellGridSample {
  /** Combined directional groundswell energy E(s) = band0 + band1 in m^2 across 8 compass sectors */
  sectorEnergy: Float32Array;
  /** Band 0 (~13.5s fast forerunner swell) directional energy across 8 compass sectors */
  band0Energy: Float32Array;
  /** Band 1 (~8.5s main storm swell) directional energy across 8 compass sectors */
  band1Energy: Float32Array;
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
 * Renderer-independent 2-Band Dispersive Great-Circle Spherical Swell Propagation Grid (64 x 32 x 8 x 2).
 *
 * Advects both long-period (~13.5s forerunner) and mid-period (~8.5s main) ocean & Baltic groundswell
 * along TRUE 3D great-circle geodesics on the unit sphere (eliminating equirectangular loxodrome
 * distortion & polar clamping artifacts!), with clean island lee shadows and < 0.30 ms per step.
 */
export class SphericalSwellGrid {
  public readonly width = SWELL_GRID_W;
  public readonly height = SWELL_GRID_H;
  public readonly sectors = SWELL_SECTORS;

  /** Precomputed open-water mask (64 * 32): 1 = open water, 0 = land (absorbs & blocks swells) */
  public readonly waterMask: Uint8Array;
  /** Precomputed unit sphere cell directions (64 * 32 * 3) */
  public readonly cellDirs: Float32Array;
  /** Precomputed local tangent East & North unit vectors (64 * 32 * 3 each) for exact 3D great-circle tracing */
  private readonly cellEast: Float32Array;
  private readonly cellNorth: Float32Array;
  /** Fixed compass azimuths (rad) for sectors 0..7 (0=N, pi/2=E, pi=S, 3*pi/2=W) */
  public readonly sectorAzimuths: Float32Array;

  /** Encoded 64x32 propagated swell Hs map (0..255 maps 0..4.5 m) for globe/radar overlays */
  public readonly swellHeightMap: Uint8Array;
  /** Monotonically incremented whenever `swellHeightMap` is updated */
  public swellMapVersion = 1;

  /** Ping-pong directional swell energy buffers for Band 0 (13.5s fast) & Band 1 (8.5s main) */
  private band0A: Float32Array;
  private band0B: Float32Array;
  private band1A: Float32Array;
  private band1B: Float32Array;

  private readonly waterIndices: Uint16Array;
  private readonly cachedWindSpeedMs: Float32Array;
  private readonly cachedWindToRad: Float32Array;
  private windCursor = 0;
  private windInitialized = false;
  private refreshedSinceAdvect = false;

  private readonly sectorSinAz: Float32Array;
  private readonly sectorCosAz: Float32Array;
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
    this.cellEast = new Float32Array(cellCount * 3);
    this.cellNorth = new Float32Array(cellCount * 3);
    this.swellHeightMap = new Uint8Array(cellCount);
    this.band0A = new Float32Array(cellCount * S);
    this.band0B = new Float32Array(cellCount * S);
    this.band1A = new Float32Array(cellCount * S);
    this.band1B = new Float32Array(cellCount * S);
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

    const waterList: number[] = [];

    for (let iy = 0; iy < H; iy++) {
      const v = (iy + 0.5) / H;
      for (let ix = 0; ix < W; ix++) {
        const u = (ix + 0.5) / W;
        const dir = equirectUVToDir(u, v);
        const frame = getTangentFrame(dir);
        const cellIdx = iy * W + ix;
        const d3 = cellIdx * 3;
        this.cellDirs[d3 + 0] = dir.x;
        this.cellDirs[d3 + 1] = dir.y;
        this.cellDirs[d3 + 2] = dir.z;
        this.cellEast[d3 + 0] = frame.east.x;
        this.cellEast[d3 + 1] = frame.east.y;
        this.cellEast[d3 + 2] = frame.east.z;
        this.cellNorth[d3 + 0] = frame.north.x;
        this.cellNorth[d3 + 1] = frame.north.y;
        this.cellNorth[d3 + 2] = frame.north.z;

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
    this.band0A.fill(0);
    this.band0B.fill(0);
    this.band1A.fill(0);
    this.band1B.fill(0);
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

  public prewarm(windEngine: WindEngine, simTimeSec = 0, steps = 24, subDt = 1.4): void {
    const safeSteps = Math.max(1, Math.floor(steps));
    const safeSubDt = clamp(subDt, 0.1, 2.5);

    this.refreshWindField(windEngine, simTimeSec);
    for (let i = 0; i < safeSteps; i++) {
      this.advectAndInject(safeSubDt, false);
    }
    this.rebuildSwellHeightMap();
  }

  public step(dt: number, windEngine: WindEngine, simTimeSec: number, timeScale = 1.0): void {
    if (!Number.isFinite(dt) || dt <= 0) return;

    if (!this.windInitialized) {
      this.refreshWindField(windEngine, simTimeSec);
    }

    if (timeScale <= 0) return;

    const safeDt = Math.min(dt, 0.1);
    this.accumSec += safeDt;

    if (this.accumSec < STEP_INTERVAL_SEC) {
      this.refreshWindSlice(windEngine, simTimeSec, WIND_SLICE_PER_FRAME);
      return;
    }

    if (!this.refreshedSinceAdvect) {
      this.refreshWindSlice(windEngine, simTimeSec, WIND_SLICE_PER_FRAME);
    }
    this.refreshedSinceAdvect = false;

    const elapsed = Math.min(this.accumSec, STEP_INTERVAL_SEC * 3.0);
    this.accumSec = 0;

    const rateScale = clamp(Math.pow(Math.max(1, timeScale), 0.58), 1.0, 22.0);
    const totalSubDt = elapsed * rateScale;

    this.advectAndInject(totalSubDt, true);
  }

  /**
   * True 3D Great-Circle Semi-Lagrangian backward trace on the unit sphere for one dispersive band!
   * Traces backward along the exact local geodesic tangent `t = sin(az)*east + cos(az)*north`
   * by angle `stepRad`, maps back to equirectangular UV, and samples bilinearly with land masking.
   */
  private sampleGreatCircleBack(
    src: Float32Array,
    dx: number,
    dy: number,
    dz: number,
    tx: number,
    ty: number,
    tz: number,
    cosStep: number,
    sinStep: number,
    s: number
  ): number {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const waterMask = this.waterMask;

    // Exact 3D point on sphere `stepRad` upstream along the great circle!
    const bx = dx * cosStep - tx * sinStep;
    const by = dy * cosStep - ty * sinStep;
    const bz = dz * cosStep - tz * sinStep;

    const u = Math.atan2(bx, bz) / TWO_PI + 0.5;
    const clampedBy = by < -1.0 ? -1.0 : by > 1.0 ? 1.0 : by;
    const v = 0.5 - Math.asin(clampedBy) / Math.PI;

    let sx = u * W - 0.5;
    if (sx < 0) sx += W;
    else if (sx >= W) sx -= W;
    let sy = v * H - 0.5;
    if (sy < 0) sy = 0;
    else if (sy > H - 1.001) sy = H - 1.001;

    let nearX = (sx + 0.5) | 0;
    if (nearX >= W) nearX = 0;
    const nearY = (sy + 0.5) | 0;
    if (waterMask[nearY * W + nearX] === 0) return 0;

    const x0 = sx | 0;
    const y0 = sy | 0;
    const x1 = x0 + 1 < W ? x0 + 1 : 0;
    const y1 = y0 + 1 < H ? y0 + 1 : H - 1;
    const fx = sx - x0;
    const fy = sy - y0;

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

    const a = e00 + (e10 - e00) * fx;
    const b = e01 + (e11 - e01) * fx;
    return a + (b - a) * fy;
  }

  /**
   * 2-Band Dispersive Great-Circle Semi-Lagrangian Advection + Wind Energy Injection.
   * Band 0 (13.5s) outruns Band 1 (8.5s) across ocean basins just like real storm forerunners!
   */
  private advectAndInject(totalSubDt: number, updateMap: boolean): void {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const cellsPerRad = H / Math.PI;

    // Sub-step safely based on the faster Band 0 group velocity so swells never tunnel through thin islands
    const rawStepCells = BAND0_CG_RAD_PER_SEC * totalSubDt * cellsPerRad;
    const subSteps = rawStepCells > MAX_STEP_CELLS ? Math.min(8, Math.ceil(rawStepCells / MAX_STEP_CELLS)) : 1;
    const subDt = totalSubDt / subSteps;

    const stepRad0 = Math.min(BAND0_CG_RAD_PER_SEC * subDt, MAX_STEP_CELLS / cellsPerRad);
    const stepRad1 = Math.min(BAND1_CG_RAD_PER_SEC * subDt, MAX_STEP_CELLS / cellsPerRad);
    const cos0 = Math.cos(stepRad0);
    const sin0 = Math.sin(stepRad0);
    const cos1 = Math.cos(stepRad1);
    const sin1 = Math.sin(stepRad1);
    const decay0 = Math.exp(-subDt * BAND0_DECAY_RATE);
    const decay1 = Math.exp(-subDt * BAND1_DECAY_RATE);

    const waterMask = this.waterMask;
    const dirs = this.cellDirs;
    const easts = this.cellEast;
    const norths = this.cellNorth;
    const windSpeeds = this.cachedWindSpeedMs;
    const windToRads = this.cachedWindToRad;
    const sinAz = this.sectorSinAz;
    const cosAz = this.sectorCosAz;
    const dirWeights = this.dirWeightsScratch;

    for (let iter = 0; iter < subSteps; iter++) {
      const src0 = this.band0A;
      const dst0 = this.band0B;
      const src1 = this.band1A;
      const dst1 = this.band1B;

      for (let cellIdx = 0; cellIdx < W * H; cellIdx++) {
        const base = cellIdx * S;
        if (waterMask[cellIdx] === 0) {
          for (let s = 0; s < S; s++) {
            dst0[base + s] = 0;
            dst1[base + s] = 0;
          }
          continue;
        }

        const d3 = cellIdx * 3;
        const dx = dirs[d3 + 0];
        const dy = dirs[d3 + 1];
        const dz = dirs[d3 + 2];
        const ex = easts[d3 + 0];
        const ey = easts[d3 + 1];
        const ez = easts[d3 + 2];
        const nx = norths[d3 + 0];
        const ny = norths[d3 + 1];
        const nz = norths[d3 + 2];

        const speedMs = windSpeeds[cellIdx];
        let srcScale0 = 0;
        let srcScale1 = 0;
        if (speedMs > BAND1_WIND_THRESH_MS) {
          const toRad = windToRads[cellIdx];
          const windSin = Math.sin(toRad);
          const windCos = Math.cos(toRad);
          let weightSum = 0;
          for (let s = 0; s < S; s++) {
            const cosAlign = cosAz[s] * windCos + sinAz[s] * windSin;
            const w = cosAlign > 0 ? cosAlign * cosAlign * cosAlign : 0;
            dirWeights[s] = w;
            weightSum += w;
          }
          if (weightSum > 1e-6) {
            const ex1 = (speedMs - BAND1_WIND_THRESH_MS) / WIND_EXCESS_REF_MS;
            srcScale1 = (SWELL_SOURCE_GAIN * 0.56 * Math.pow(ex1, 2.1) * subDt) / weightSum;
            if (speedMs > BAND0_WIND_THRESH_MS) {
              // Strong gale/hurricane cores inject long-period 13.5s forerunner swell!
              const ex0 = (speedMs - BAND0_WIND_THRESH_MS) / WIND_EXCESS_REF_MS;
              srcScale0 = (SWELL_SOURCE_GAIN * 0.62 * Math.pow(ex0, 2.35) * subDt) / weightSum;
            }
          }
        }

        for (let s = 0; s < S; s++) {
          const sa = sinAz[s];
          const ca = cosAz[s];
          const tx = ex * sa + nx * ca;
          const ty = ey * sa + ny * ca;
          const tz = ez * sa + nz * ca;

          let e0 = this.sampleGreatCircleBack(src0, dx, dy, dz, tx, ty, tz, cos0, sin0, s) * decay0;
          let e1 = this.sampleGreatCircleBack(src1, dx, dy, dz, tx, ty, tz, cos1, sin1, s) * decay1;

          if (srcScale0 > 0) e0 += dirWeights[s] * srcScale0;
          if (srcScale1 > 0) e1 += dirWeights[s] * srcScale1;

          dst0[base + s] = e0 > 0 && Number.isFinite(e0) ? (e0 > MAX_SECTOR_ENERGY ? MAX_SECTOR_ENERGY : e0) : 0;
          dst1[base + s] = e1 > 0 && Number.isFinite(e1) ? (e1 > MAX_SECTOR_ENERGY ? MAX_SECTOR_ENERGY : e1) : 0;
        }
      }

      this.band0A = dst0;
      this.band0B = src0;
      this.band1A = dst1;
      this.band1B = src1;
    }

    if (updateMap) {
      this.rebuildSwellHeightMap();
    }
  }

  private rebuildSwellHeightMap(): void {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const cellCount = W * H;
    const b0 = this.band0A;
    const b1 = this.band1A;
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
        totalE += b0[base + s] + b1[base + s];
      }
      const hs = totalE > 0 ? 4.0 * Math.sqrt(totalE) : 0;
      const encoded = Math.round(hs * invMaxHs);
      outMap[i] = encoded <= 0 ? 0 : encoded >= 255 ? 255 : encoded;
    }

    this.swellMapVersion++;
  }

  public sampleAtDir(dir: Vec3): SwellGridSample {
    const W = this.width;
    const H = this.height;
    const S = this.sectors;
    const b0 = this.band0A;
    const b1 = this.band1A;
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

    const p00 = (y0 * W + x0) * S;
    const p10 = (y0 * W + x1) * S;
    const p01 = (y1 * W + x0) * S;
    const p11 = (y1 * W + x1) * S;

    const sectorEnergy = new Float32Array(S);
    const band0Energy = new Float32Array(S);
    const band1Energy = new Float32Array(S);
    let totalEnergy = 0;
    let vecE = 0;
    let vecN = 0;

    for (let s = 0; s < S; s++) {
      const e0 =
        b0[p00 + s] * w00 + b0[p10 + s] * w10 + b0[p01 + s] * w01 + b0[p11 + s] * w11;
      const e1 =
        b1[p00 + s] * w00 + b1[p10 + s] * w10 + b1[p01 + s] * w01 + b1[p11 + s] * w11;
      const safe0 = e0 > 0 && Number.isFinite(e0) ? e0 : 0;
      const safe1 = e1 > 0 && Number.isFinite(e1) ? e1 : 0;
      const safeSum = safe0 + safe1;
      band0Energy[s] = safe0;
      band1Energy[s] = safe1;
      sectorEnergy[s] = safeSum;
      totalEnergy += safeSum;
      vecE += safeSum * sinAz[s];
      vecN += safeSum * cosAz[s];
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
      band0Energy,
      band1Energy,
      totalEnergy,
      swellHsM,
      dominantToRad,
      dominantFromDeg,
    };
  }
}
