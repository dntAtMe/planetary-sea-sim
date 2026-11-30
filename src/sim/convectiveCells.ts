import { Vec3 } from './types';
import { clamp, mulberry32, smoothstep } from './noise';
import {
  cross3,
  dirToLatLon,
  dot3,
  getTangentFrame,
  latLonToDir,
  normalize3,
} from './planetMath';

export type ConvectiveCellStage = 'developing' | 'mature' | 'dissipating';

export interface ConvectiveCell {
  id: number;
  dir: Vec3;
  lat: number;
  lon: number;
  /** Angular radius of the convective core on the sphere (~0.024..0.055 rad) */
  radiusRad: number;
  /** Elapsed lifetime in simulated seconds */
  ageSec: number;
  /** Total lifespan in simulated seconds (2100..3900 s = 35..65 real simulated minutes!) */
  lifetimeSec: number;
  /** Peak convective vigor [0.45..1.0] */
  peakIntensity: number;
  /** Current lifecycle stage */
  stage: ConvectiveCellStage;
  /** Current normalized intensity envelope [0..1] */
  liveIntensity: number;
  /** Current surface cold-pool strength [0..1] (builds during Mature, chokes off cell during Dissipating) */
  coldPoolStrength: number;
  /** Horizontal drift speed East/South (m/s) carried by ambient steering wind */
  driftEastMs: number;
  driftSouthMs: number;
  /** Generation counter (0 = initial trigger, 1..4 = gust-front daughter cells in multi-cell squall/training bands) */
  generation: number;
  /** Whether this cell has already triggered a gust-front daughter cell */
  spawnedDaughter: boolean;
}

export interface ConvectiveEnvSample {
  cape: number;          // [0..1]
  pwatMm: number;        // mm (e.g. 5..65)
  windEastMs: number;    // m/s
  windSouthMs: number;   // m/s
  coldFront: number;     // [0..1]
  highSubsidence: number;// [0..1]
  isLand: boolean;
  sunElevation: number;  // dot(dir, sunDir) [-1..1]
}

export interface ConvectiveEvalResult {
  /** Additive cumulonimbus / cumulus congestus cloud coverage [0..1] */
  cloudAdd: number;
  /** Target cloud type (0.60 developing cumulus -> 0.96 mature Cb anvil) */
  cloudType: number;
  /** Additive intense convective rainfall rate [0..1] */
  precipAdd: number;
  /** Localized convective squall shaft intensity [0..1] */
  squallAdd: number;
  /** Sharp microburst / downdraft gust boost (m/s) */
  downdraftMs: number;
  /** Radially divergent microburst downdraft outflow East component (m/s, works even in 0 kt ambient wind) */
  outflowEastMs: number;
  /** Radially divergent microburst downdraft outflow South component (m/s, works even in 0 kt ambient wind) */
  outflowSouthMs: number;
  /** Leading outflow gust-front arcus shelf cloud [0..1] */
  shelfAdd: number;
  /** Surface air cooling from rain-cooled downdraft cold pool (degrees C, 0..5.5°C) */
  coldPoolCoolingC: number;
  /** Strongest active cell lightning charge potential [0..1] */
  lightningPotential: number;
}

export const MAX_CONVECTIVE_CELLS = 24;

const EARTH_RADIUS_M = 6_371_000;
const STEERING_SCALE = 2.2;
const SPAWN_TICK_SEC = 180;
const ENV_REFRESH_INTERVAL_SEC = 360;
const MIN_CELL_SPACING_RAD = 0.06;
const COS_MIN_CELL_SPACING = Math.cos(MIN_CELL_SPACING_RAD);
const DAUGHTER_SPACING_RAD = 0.032;
const COS_DAUGHTER_SPACING = Math.cos(DAUGHTER_SPACING_RAD);
const DAUGHTER_OFFSET_RAD = 0.042;
const GOLDEN_ANGLE_RAD = Math.PI * (3 - Math.sqrt(5));
const RAD2DEG = 180 / Math.PI;

/** Precomputed per-cell spatial & lifecycle cache for ultra-fast texture evaluation. */
interface CellEvalCache {
  dirX: number;
  dirY: number;
  dirZ: number;
  driftX: number;
  driftY: number;
  driftZ: number;
  radiusRad: number;
  invRadius: number;
  outerRad: number;
  cosOuterRad: number;
  anvilOffset: number;
  invAnvilLong: number;
  invAnvilWideSq: number;
  invDownRadSq: number;
  invShelfThick: number;
  invColdPoolRadSq: number;
  coreCloudAmp: number;
  anvilCloudAmp: number;
  coreCloudType: number;
  anvilCloudType: number;
  precipAmp: number;
  squallAmp: number;
  downdraftAmp: number;
  shelfAmp: number;
  coldPoolCoolingAmp: number;
  lightningAmp: number;
  envRefreshTimerSec: number;
}

function finiteOr(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

function createEmptyEvalResult(): ConvectiveEvalResult {
  return {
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
}

/**
 * Renderer-independent emergent convective thunderstorm cell system.
 *
 * Models discrete 3-stage single-cell thunderstorms (Developing -> Mature -> Dissipating,
 * 35–65 simulated minutes) with rain-cooled surface cold pools, microburst downdrafts,
 * leading arcus shelf clouds, sheared cirrus anvils, and gust-front daughter cell
 * propagation into multi-cell squall lines and training rain bands.
 */
export class ConvectiveCellSystem {
  public static readonly MAX_CELLS = MAX_CONVECTIVE_CELLS;

  public readonly cells: ConvectiveCell[] = [];

  private readonly evalCache: CellEvalCache[] = [];
  /** Flat tightly-packed [dirX, dirY, dirZ, cosOuterRad] per cell for L1-friendly dot rejects */
  private readonly hotBounds = new Float64Array(MAX_CONVECTIVE_CELLS * 4);
  /**
   * Exact 3D spatial bitmask index over (x in 16 bins) x (y in 16 bins) x (z >= 0 ? 1 : 0).
   * Because MAX_CONVECTIVE_CELLS = 24 <= 32, every active cell fits in one 32-bit bitmask.
   * 512 Uint32 entries (2 KB, L1-resident) skip >95% of texels on the 128x64 weather texture
   * in a few ops with zero false negatives.
   */
  private readonly spatialMasks = new Uint32Array(512);
  private readonly rng: () => number;
  private nextId = 1;
  private spawnAccumSec = 0;
  private probeCursor = 0;

  constructor(seed = 742193) {
    this.rng = mulberry32(seed);
  }

  /**
   * Populate ~6–10 staggered real convective cells across active tropical,
   * warm-afternoon, and frontal high-CAPE zones at simulation startup.
   */
  public seedInitialCells(sampleEnv: (dir: Vec3) => ConvectiveEnvSample): void {
    this.cells.length = 0;
    this.evalCache.length = 0;
    this.spawnAccumSec = 0;

    interface ScoredCandidate {
      dir: Vec3;
      env: ConvectiveEnvSample;
      score: number;
    }

    const primary: ScoredCandidate[] = [];
    const fallback: ScoredCandidate[] = [];
    const probeCount = 160;

    for (let i = 0; i < probeCount; i++) {
      // Golden-spiral sphere coverage biased slightly toward convective latitudes (-58..+64 deg)
      const frac = (i + 0.5) / probeCount;
      const sinLat = clamp((1 - 2 * frac) * 0.88 + (this.rng() - 0.5) * 0.08, -0.88, 0.90);
      const latDeg = Math.asin(sinLat) * RAD2DEG;
      const lonDeg = ((((i * GOLDEN_ANGLE_RAD) % (Math.PI * 2)) * RAD2DEG + 540) % 360) - 180;
      const dir = latLonToDir(latDeg, lonDeg);
      const env = sampleEnv(dir);

      const cape = clamp(finiteOr(env.cape, 0), 0, 1);
      const pwat = Math.max(0, finiteOr(env.pwatMm, 0));
      const subsidence = clamp(finiteOr(env.highSubsidence, 0), 0, 1);
      const front = clamp(finiteOr(env.coldFront, 0), 0, 1);
      const sunEl = clamp(finiteOr(env.sunElevation, 0), -1, 1);

      const score =
        cape * 1.2 +
        clamp((pwat - 18) / 36, 0, 1) * 0.45 +
        front * 0.55 +
        (env.isLand && sunEl > 0.2 ? 0.35 * sunEl : 0) -
        subsidence * 0.65 +
        this.rng() * 0.14;

      if (cape > 0.46 && pwat > 21 && subsidence < 0.44) {
        primary.push({ dir, env, score });
      } else if (cape > 0.34 && pwat > 17 && subsidence < 0.52) {
        fallback.push({ dir, env, score });
      }
    }

    primary.sort((a, b) => b.score - a.score);
    fallback.sort((a, b) => b.score - a.score);

    const targetCount = 8 + Math.floor(this.rng() * 3); // 8..10 cells when atmosphere supports it
    const staggeredFracs = [0.12, 0.22, 0.34, 0.43, 0.52, 0.61, 0.72, 0.81, 0.18, 0.47];
    const cosInitialSpacing = Math.cos(0.11);

    const trySeedFromList = (list: ScoredCandidate[], minCosSpacing: number) => {
      for (let i = 0; i < list.length && this.cells.length < targetCount; i++) {
        const cand = list[i];
        if (this.hasCellWithin(cand.dir, minCosSpacing)) continue;

        const idx = this.cells.length;
        const baseFrac = staggeredFracs[idx % staggeredFracs.length];
        const ageFrac = clamp(baseFrac + (this.rng() - 0.5) * 0.06, 0.04, 0.88);
        const peak = this.computePeakIntensity(cand.env);

        this.insertCell(cand.dir, cand.env, ageFrac, peak, 0);
      }
    };

    trySeedFromList(primary, cosInitialSpacing);
    if (this.cells.length < 6) {
      trySeedFromList(primary, COS_MIN_CELL_SPACING);
    }
    if (this.cells.length < 6) {
      trySeedFromList(fallback, COS_MIN_CELL_SPACING);
    }
    this.rebuildSpatialIndex();
  }

  /**
   * Advance all active convective cells, propagate gust-front daughter cells,
   * prune expired cells, and emergently trigger new cells in favorable environments.
   */
  public step(
    realDt: number,
    timeScale: number,
    sampleEnv: (dir: Vec3) => ConvectiveEnvSample,
  ): void {
    if (!Number.isFinite(realDt) || !Number.isFinite(timeScale) || realDt <= 0 || timeScale <= 0) {
      return;
    }

    const simDtSec = Math.min(realDt, 0.06) * Math.min(timeScale, 1200);
    if (simDtSec <= 0) return;

    const daughterQueue: Array<{
      dir: Vec3;
      env: ConvectiveEnvSample;
      generation: number;
      parentPeak: number;
    }> = [];

    // 1. Advance existing cells, drift on Earth sphere, check daughter trigger, prune expired
    let writeIdx = 0;
    for (let i = 0; i < this.cells.length; i++) {
      const cell = this.cells[i];
      const cache = this.evalCache[i];

      cell.ageSec += simDtSec;
      if (cell.ageSec >= cell.lifetimeSec) {
        // Cell has completed its 35..65 min lifecycle — genuinely remove it
        continue;
      }

      // Periodically refresh steering wind gently so cells curve with synoptic flow
      cache.envRefreshTimerSec += simDtSec;
      if (cache.envRefreshTimerSec >= ENV_REFRESH_INTERVAL_SEC) {
        cache.envRefreshTimerSec -= ENV_REFRESH_INTERVAL_SEC;
        const env = sampleEnv(cell.dir);
        const wE = finiteOr(env.windEastMs, cell.driftEastMs);
        const wS = finiteOr(env.windSouthMs, cell.driftSouthMs);
        cell.driftEastMs = cell.driftEastMs * 0.65 + wE * 0.35;
        cell.driftSouthMs = cell.driftSouthMs * 0.65 + wS * 0.35;
      }

      // Drift on real Earth sphere (scaled 2.2x to match synoptic steering)
      const frame = getTangentFrame(cell.dir);
      const dEastRad = (cell.driftEastMs * STEERING_SCALE * simDtSec) / EARTH_RADIUS_M;
      const dSouthRad = (cell.driftSouthMs * STEERING_SCALE * simDtSec) / EARTH_RADIUS_M;

      const nextDir = normalize3({
        x: cell.dir.x + frame.east.x * dEastRad + frame.south.x * dSouthRad,
        y: cell.dir.y + frame.east.y * dEastRad + frame.south.y * dSouthRad,
        z: cell.dir.z + frame.east.z * dEastRad + frame.south.z * dSouthRad,
      });
      const ll = dirToLatLon(nextDir);
      cell.dir = nextDir;
      cell.lat = ll.lat;
      cell.lon = ll.lon;

      // Update 3-stage lifecycle & precomputed evaluation parameters
      this.updateCellLifecycleAndCache(cell, cache);

      // Gust-front daughter cell propagation (multi-cell squall lines & training bands)
      const ageFrac = cell.ageSec / cell.lifetimeSec;
      if (
        !cell.spawnedDaughter &&
        ageFrac >= 0.48 &&
        cell.peakIntensity > 0.62 &&
        cell.generation < 4
      ) {
        const windSpeed = Math.hypot(cell.driftEastMs, cell.driftSouthMs);
        if (windSpeed > 5.5) {
          cell.spawnedDaughter = true;
          if (this.cells.length + daughterQueue.length < MAX_CONVECTIVE_CELLS) {
            const driftVec: Vec3 = {
              x: cache.driftX,
              y: cache.driftY,
              z: cache.driftZ,
            };
            const sideVec = normalize3(cross3(cell.dir, driftVec));
            const jitterRad = (this.rng() - 0.5) * 0.28;
            const forwardOffset = DAUGHTER_OFFSET_RAD * (0.92 + this.rng() * 0.22);
            const sideOffset = forwardOffset * Math.sin(jitterRad);
            const cosOff = Math.cos(forwardOffset);
            const sinOff = Math.sin(forwardOffset) * Math.cos(jitterRad);

            const candDir = normalize3({
              x: cell.dir.x * cosOff + driftVec.x * sinOff + sideVec.x * sideOffset,
              y: cell.dir.y * cosOff + driftVec.y * sinOff + sideVec.y * sideOffset,
              z: cell.dir.z * cosOff + driftVec.z * sinOff + sideVec.z * sideOffset,
            });

            if (!this.hasCellWithin(candDir, COS_DAUGHTER_SPACING, cell.id)) {
              const candEnv = sampleEnv(candDir);
              const cape = finiteOr(candEnv.cape, 0);
              const pwat = finiteOr(candEnv.pwatMm, 0);
              const sub = finiteOr(candEnv.highSubsidence, 1);

              if (cape > 0.44 && pwat > 22 && sub < 0.45) {
                daughterQueue.push({
                  dir: candDir,
                  env: candEnv,
                  generation: cell.generation + 1,
                  parentPeak: cell.peakIntensity,
                });
              }
            }
          }
        }
      }

      if (writeIdx !== i) {
        this.cells[writeIdx] = cell;
        this.evalCache[writeIdx] = cache;
      }
      writeIdx++;
    }

    this.cells.length = writeIdx;
    this.evalCache.length = writeIdx;

    // Insert queued daughter cells
    for (let i = 0; i < daughterQueue.length && this.cells.length < MAX_CONVECTIVE_CELLS; i++) {
      const d = daughterQueue[i];
      if (this.hasCellWithin(d.dir, COS_DAUGHTER_SPACING)) continue;
      const peak = clamp(
        this.computePeakIntensity(d.env) * 0.72 + d.parentPeak * 0.28,
        0.48,
        1.0,
      );
      this.insertCell(d.dir, d.env, 0, peak, d.generation);
    }

    // 2. Periodic emergent convective triggering (~10 probes every 180 simulated seconds)
    this.spawnAccumSec += simDtSec;
    // Prevent backlog bursts during extreme timeScale jumps
    if (this.spawnAccumSec > SPAWN_TICK_SEC * 2.5) {
      this.spawnAccumSec = SPAWN_TICK_SEC * 2.5;
    }

    let ticksRun = 0;
    let spawnedThisStep = 0;
    const maxTicksPerStep = 2;
    const maxSpawnsPerStep = 2;

    while (
      this.spawnAccumSec >= SPAWN_TICK_SEC &&
      ticksRun < maxTicksPerStep &&
      this.cells.length < MAX_CONVECTIVE_CELLS
    ) {
      this.spawnAccumSec -= SPAWN_TICK_SEC;
      ticksRun++;

      const probesPerTick = 10;
      for (let p = 0; p < probesPerTick; p++) {
        if (this.cells.length >= MAX_CONVECTIVE_CELLS || spawnedThisStep >= maxSpawnsPerStep) {
          break;
        }

        const candDir = this.nextCandidateDir(p < 7);
        if (this.hasCellWithin(candDir, COS_MIN_CELL_SPACING)) continue;

        const env = sampleEnv(candDir);
        const cape = clamp(finiteOr(env.cape, 0), 0, 1);
        const pwat = Math.max(0, finiteOr(env.pwatMm, 0));
        const subsidence = clamp(finiteOr(env.highSubsidence, 1), 0, 1);
        const front = clamp(finiteOr(env.coldFront, 0), 0, 1);
        const sunEl = clamp(finiteOr(env.sunElevation, 0), -1, 1);

        if (cape <= 0.48 || pwat <= 22 || subsidence >= 0.42) continue;

        let triggerProb =
          0.26 +
          0.46 * clamp((cape - 0.48) / 0.42, 0, 1) +
          0.18 * clamp((pwat - 22) / 36, 0, 1);

        if (front > 0.30) {
          triggerProb += 0.34 * front;
        }
        if (env.isLand && sunEl > 0.25) {
          triggerProb += 0.30 * clamp((sunEl - 0.25) / 0.65, 0, 1);
        }

        // Keep the global pool healthy (4..20 cells) without crowding the hard cap
        if (this.cells.length < 4) {
          triggerProb += 0.25;
        } else if (this.cells.length >= 16) {
          triggerProb *= clamp(1.0 - (this.cells.length - 15) / 10, 0.12, 1.0);
        }

        if (this.rng() < clamp(triggerProb, 0.05, 0.96)) {
          const peak = this.computePeakIntensity(env);
          this.insertCell(candDir, env, 0, peak, 0);
          spawnedThisStep++;
        }
      }
    }

    this.rebuildSpatialIndex();
  }

  /**
   * Ultra-fast conservative check: returns `false` when no active convective cell
   * can possibly influence unit direction `u` (zero false negatives).
   * Useful in bulk 128x64 texture loops to skip >90% of texels in ~3 ops before calling `evaluateAtDir`.
   */
  public hasCellNear(u: Vec3): boolean {
    let bx = ((u.x + 1.0) * 8.0) | 0;
    if (bx < 0) bx = 0;
    else if (bx > 15) bx = 15;
    let by = ((u.y + 1.0) * 8.0) | 0;
    if (by < 0) by = 0;
    else if (by > 15) by = 15;
    return this.spatialMasks[(u.z >= 0 ? 256 : 0) | (by << 4) | bx] !== 0;
  }

  /**
   * Evaluate combined convective cloud, precipitation, squall, microburst downdraft,
   * leading arcus shelf cloud, cold-pool cooling, and lightning potential at unit direction `u`.
   *
   * Ultra-fast: uses a 512-bin exact 3D spatial bitmask + dot-product check against precomputed
   * `cosOuterRad` so >99% of cells are rejected in a few ops.
   * Pass an optional `out` object to avoid per-texel allocations during bulk texture updates.
   */
  public evaluateAtDir(u: Vec3, out?: ConvectiveEvalResult): ConvectiveEvalResult {
    const ux = u.x;
    const uy = u.y;
    const uz = u.z;

    let bx = ((ux + 1.0) * 8.0) | 0;
    if (bx < 0) bx = 0;
    else if (bx > 15) bx = 15;
    let by = ((uy + 1.0) * 8.0) | 0;
    if (by < 0) by = 0;
    else if (by > 15) by = 15;

    let mask = this.spatialMasks[(uz >= 0 ? 256 : 0) | (by << 4) | bx];
    if (mask === 0) {
      if (out) {
        out.cloudAdd = 0;
        out.cloudType = 0;
        out.precipAdd = 0;
        out.squallAdd = 0;
        out.downdraftMs = 0;
        out.outflowEastMs = 0;
        out.outflowSouthMs = 0;
        out.shelfAdd = 0;
        out.coldPoolCoolingC = 0;
        out.lightningPotential = 0;
        return out;
      }
      return createEmptyEvalResult();
    }

    const res = out ?? createEmptyEvalResult();
    const cache = this.evalCache;
    const bounds = this.hotBounds;

    let cloudClear = 1.0; // 1 - cloudAdd (screen blend)
    let cloudTypeSum = 0.0;
    let cloudTypeWeight = 0.0;
    let precipAdd = 0.0;
    let squallAdd = 0.0;
    let downdraftMs = 0.0;
    let outflowEastMs = 0.0;
    let outflowSouthMs = 0.0;
    let shelfAdd = 0.0;
    let coldPoolCoolingC = 0.0;
    let lightningPotential = 0.0;
    let frameComputed = false;
    let eastX = 0.0;
    let eastY = 0.0;
    let eastZ = 0.0;
    let southX = 0.0;
    let southY = 0.0;
    let southZ = 0.0;

    while (mask !== 0) {
      const bit = mask & -mask;
      const i = 31 - Math.clz32(bit);
      mask ^= bit;

      // 3-flop angular bounding reject using flat L1-packed bounds
      const b = i << 2;
      const d = ux * bounds[b] + uy * bounds[b + 1] + uz * bounds[b + 2];
      if (d < bounds[b + 3]) continue;

      const c = cache[i];

      // Small-angle exact approximation (error < 0.06% for theta <= 0.12 rad), avoids Math.acos
      const distSq = d >= 1.0 ? 0.0 : 2.0 * (1.0 - d);
      const dist = Math.sqrt(distSq);

      // Signed angular coordinate along cell steering drift & perpendicular squared distance
      const along = ux * c.driftX + uy * c.driftY + uz * c.driftZ;
      const crossSq = distSq > along * along ? distSq - along * along : 0.0;

      // 1. Convective core & heavy rain shaft
      const coreNorm = dist * c.invRadius;
      const coreProfile = coreNorm < 1.15 ? smoothstep(1.15, 0.15, coreNorm) : 0.0;
      const rainCore = coreNorm < 0.95 ? smoothstep(0.95, 0.10, coreNorm) : 0.0;

      // 2. Sheared downwind cirrus anvil
      const anvilAlong = (along - c.anvilOffset) * c.invAnvilLong;
      const anvilR2 = anvilAlong * anvilAlong + crossSq * c.invAnvilWideSq;
      const anvilProfile = anvilR2 < 1.0 ? (1.0 - anvilR2) * (1.0 - anvilR2) : 0.0;

      // 3. Leading outflow gust-front arcus shelf cloud
      let cellShelf = 0.0;
      if (c.shelfAmp > 0.001 && along > 0.25 * c.radiusRad && dist > 1e-6) {
        const shelfBand = Math.abs(dist - 0.92 * c.radiusRad) * c.invShelfThick;
        if (shelfBand < 1.0) {
          const forwardAlign = along / dist;
          const arcMask = smoothstep(0.20, 0.72, forwardAlign);
          const bandMask = 1.0 - shelfBand * shelfBand;
          cellShelf = bandMask * arcMask * c.shelfAmp;
          if (cellShelf > shelfAdd) shelfAdd = cellShelf;
        }
      }

      // 4. Additive cloud coverage & weighted cloud morphology type
      const coreCloud = coreProfile * c.coreCloudAmp;
      const anvilCloud = anvilProfile * c.anvilCloudAmp;
      const cellCloud = clamp(coreCloud + anvilCloud * (1.0 - coreCloud * 0.65) + cellShelf * 0.35, 0, 1);

      if (cellCloud > 0.001) {
        cloudClear *= 1.0 - cellCloud;
        const coreShare = coreCloud / (coreCloud + anvilCloud + 1e-4);
        const localType = c.anvilCloudType + (c.coreCloudType - c.anvilCloudType) * coreShare;
        cloudTypeSum += localType * cellCloud;
        cloudTypeWeight += cellCloud;
      }

      // 5. Intense convective precipitation & localized squall shaft
      if (rainCore > 0.0) {
        const cellPrecip = rainCore * c.precipAmp;
        precipAdd = precipAdd + cellPrecip * (1.0 - precipAdd * 0.5);

        const cellSquall = rainCore * c.squallAmp;
        if (cellSquall > squallAdd) squallAdd = cellSquall;
      }

      // 6. Microburst / downdraft radially divergent 360° outflow gust (m/s, works even in 0 kt ambient wind!)
      if (c.downdraftAmp > 0.01) {
        const downAlong = along - 0.18 * c.radiusRad;
        const downR2 = (downAlong * downAlong + crossSq) * c.invDownRadSq;
        if (downR2 < 1.0) {
          const t = 1.0 - downR2;
          const cellDowndraft = t * t * c.downdraftAmp;
          if (cellDowndraft > downdraftMs) downdraftMs = cellDowndraft;

          // Tangent vector pointing radially OUTWARD from cell core to evaluation point u:
          // v_out = normalize((u - d * c.dir) projected onto tangent plane at u) = normalize(d * u - c.dir)
          const radX = d * ux - bounds[b];
          const radY = d * uy - bounds[b + 1];
          const radZ = d * uz - bounds[b + 2];
          const radLen = Math.sqrt(radX * radX + radY * radY + radZ * radZ);
          if (radLen > 1e-5) {
            if (!frameComputed) {
              const f = getTangentFrame(u);
              eastX = f.east.x;
              eastY = f.east.y;
              eastZ = f.east.z;
              southX = f.south.x;
              southY = f.south.y;
              southZ = f.south.z;
              frameComputed = true;
            }
            const invLen = 1.0 / radLen;
            const dirOutX = radX * invLen;
            const dirOutY = radY * invLen;
            const dirOutZ = radZ * invLen;
            // Ring profile: calm stagnation at exact center (r -> 0), peak outward surge in microburst ring (r ~ 0.35..0.75 R)
            const rNorm = Math.sqrt(downR2);
            const ringAmp = smoothstep(0.03, 0.30, rNorm) * t * (1.0 + 0.35 * t);
            const outSpeed = ringAmp * c.downdraftAmp * 1.25;
            outflowEastMs += (dirOutX * eastX + dirOutY * eastY + dirOutZ * eastZ) * outSpeed;
            outflowSouthMs += (dirOutX * southX + dirOutY * southY + dirOutZ * southZ) * outSpeed;
          }
        }
      }

      // 7. Rain-cooled surface cold pool (0..5.5 deg C)
      if (c.coldPoolCoolingAmp > 0.01) {
        const cpAlong = along - 0.20 * c.radiusRad;
        const cpR2 = (cpAlong * cpAlong + crossSq) * c.invColdPoolRadSq;
        if (cpR2 < 1.0) {
          const t = 1.0 - cpR2;
          const cpProfile = t * t * (3.0 - 2.0 * t);
          const cellCooling = cpProfile * c.coldPoolCoolingAmp;
          if (cellCooling > coldPoolCoolingC) coldPoolCoolingC = cellCooling;
        }
      }

      // 8. Lightning charge potential
      if (coreProfile > 0.0 && c.lightningAmp > 0.001) {
        const cellLightning = coreProfile * c.lightningAmp;
        if (cellLightning > lightningPotential) lightningPotential = cellLightning;
      }
    }

    const outMag = Math.hypot(outflowEastMs, outflowSouthMs);
    if (outMag > 11.5) {
      const s = 11.5 / outMag;
      outflowEastMs *= s;
      outflowSouthMs *= s;
    }

    res.cloudAdd = clamp(1.0 - cloudClear, 0, 1);
    res.cloudType = cloudTypeWeight > 1e-4 ? clamp(cloudTypeSum / cloudTypeWeight, 0.60, 0.96) : 0;
    res.precipAdd = clamp(precipAdd, 0, 1);
    res.squallAdd = clamp(squallAdd, 0, 1);
    res.downdraftMs = clamp(downdraftMs, 0, 6.5);
    res.outflowEastMs = outflowEastMs;
    res.outflowSouthMs = outflowSouthMs;
    res.shelfAdd = clamp(shelfAdd, 0, 1);
    res.coldPoolCoolingC = clamp(coldPoolCoolingC, 0, 5.5);
    res.lightningPotential = clamp(lightningPotential, 0, 1);

    return res;
  }

  /**
   * Convenience helper to manually spawn a convective cell at a chosen unit direction
   * (e.g. for local storm seeding or automated testing).
   */
  public spawnCellAt(
    dir: Vec3,
    initialAgeFrac = 0.38,
    peakIntensity = 0.88,
    env?: ConvectiveEnvSample,
  ): ConvectiveCell {
    // If pool is full, evict the oldest/most-dissipating cell so manual spawn always succeeds
    if (this.cells.length >= MAX_CONVECTIVE_CELLS) {
      let evictIdx = 0;
      let maxAgeFrac = -1;
      for (let i = 0; i < this.cells.length; i++) {
        const frac = this.cells[i].ageSec / this.cells[i].lifetimeSec;
        if (frac > maxAgeFrac) {
          maxAgeFrac = frac;
          evictIdx = i;
        }
      }
      this.cells.splice(evictIdx, 1);
      this.evalCache.splice(evictIdx, 1);
    }

    const fallbackEnv: ConvectiveEnvSample = env ?? {
      cape: 0.78,
      pwatMm: 40,
      windEastMs: 7.5,
      windSouthMs: 1.5,
      coldFront: 0.2,
      highSubsidence: 0.0,
      isLand: false,
      sunElevation: 0.4,
    };

    const cell = this.insertCell(
      normalize3(dir),
      fallbackEnv,
      clamp(finiteOr(initialAgeFrac, 0.38), 0, 0.99),
      clamp(finiteOr(peakIntensity, 0.88), 0.45, 1.0),
      0,
    );
    this.rebuildSpatialIndex();
    return cell;
  }

  private insertCell(
    dir: Vec3,
    env: ConvectiveEnvSample,
    initialAgeFrac: number,
    peakIntensity: number,
    generation: number,
  ): ConvectiveCell {
    const u = normalize3(dir);
    const ll = dirToLatLon(u);
    const clampedPeak = clamp(finiteOr(peakIntensity, 0.7), 0.45, 1.0);
    const lifetimeSec = clamp(2100 + this.rng() * 1500 + (clampedPeak - 0.45) * 545, 2100, 3900);
    const radiusRad = clamp(0.024 + (clampedPeak - 0.45) * 0.036 + this.rng() * 0.011, 0.024, 0.055);

    const cell: ConvectiveCell = {
      id: this.nextId++,
      dir: u,
      lat: ll.lat,
      lon: ll.lon,
      radiusRad,
      ageSec: clamp(initialAgeFrac, 0, 0.99) * lifetimeSec,
      lifetimeSec,
      peakIntensity: clampedPeak,
      stage: 'developing',
      liveIntensity: 0,
      coldPoolStrength: 0,
      driftEastMs: clamp(finiteOr(env.windEastMs, 6.0), -45, 45),
      driftSouthMs: clamp(finiteOr(env.windSouthMs, 0.0), -45, 45),
      generation,
      spawnedDaughter: initialAgeFrac >= 0.62,
    };

    const cache: CellEvalCache = {
      dirX: u.x,
      dirY: u.y,
      dirZ: u.z,
      driftX: 1,
      driftY: 0,
      driftZ: 0,
      radiusRad,
      invRadius: 1 / radiusRad,
      outerRad: radiusRad * 2.25,
      cosOuterRad: Math.cos(radiusRad * 2.25),
      anvilOffset: 0,
      invAnvilLong: 1 / (radiusRad * 1.6),
      invAnvilWideSq: 1 / (radiusRad * 1.25 * (radiusRad * 1.25)),
      invDownRadSq: 1 / (radiusRad * 0.90 * (radiusRad * 0.90)),
      invShelfThick: 1 / (radiusRad * 0.30),
      invColdPoolRadSq: 1 / (radiusRad * 1.45 * (radiusRad * 1.45)),
      coreCloudAmp: 0,
      anvilCloudAmp: 0,
      coreCloudType: 0.64,
      anvilCloudType: 0.78,
      precipAmp: 0,
      squallAmp: 0,
      downdraftAmp: 0,
      shelfAmp: 0,
      coldPoolCoolingAmp: 0,
      lightningAmp: 0,
      envRefreshTimerSec: this.rng() * ENV_REFRESH_INTERVAL_SEC,
    };

    this.updateCellLifecycleAndCache(cell, cache);
    this.cells.push(cell);
    this.evalCache.push(cache);
    return cell;
  }

  private updateCellLifecycleAndCache(cell: ConvectiveCell, cache: CellEvalCache): void {
    const t = clamp(cell.ageSec / cell.lifetimeSec, 0, 1);
    const peak = cell.peakIntensity;

    let stage: ConvectiveCellStage;
    let liveIntensity: number;
    let coldPoolStrength: number;
    let coreCloudType: number;
    let coreCloudFactor: number;
    let anvilFactor: number;
    let precipFactor: number;
    let downdraftFactor: number;
    let shelfFactor: number;
    let lightningFactor: number;

    if (t < 0.28) {
      // Stage 1: Developing (towering cumulus congestus, rapid updraft growth, minimal rain/cold pool)
      stage = 'developing';
      const u = t / 0.28;
      liveIntensity = smoothstep(0.0, 0.28, t);
      coldPoolStrength = 0.0;
      coreCloudType = 0.64 + 0.24 * liveIntensity; // 0.64 -> 0.88
      coreCloudFactor = 0.18 + 0.72 * liveIntensity;
      anvilFactor = 0.12 * smoothstep(0.18, 0.28, t);
      precipFactor = 0.15 * u;
      downdraftFactor = 0.08 * smoothstep(0.20, 0.28, t);
      shelfFactor = 0.10 * smoothstep(0.22, 0.28, t);
      lightningFactor = 0.22 * smoothstep(0.16, 0.28, t);
    } else if (t < 0.66) {
      // Stage 2: Mature (peak Cb anvil, heavy rain shaft, strong microbursts, cold pool builds 0 -> 1)
      stage = 'mature';
      liveIntensity = 1.0;
      coldPoolStrength = smoothstep(0.28, 0.66, t);
      const matureRamp = smoothstep(0.28, 0.37, t);
      coreCloudType = 0.88 + 0.08 * matureRamp; // 0.88 -> 0.96
      coreCloudFactor = 0.90 + 0.10 * matureRamp;
      anvilFactor = 0.12 + 0.78 * smoothstep(0.28, 0.50, t);
      precipFactor = 0.15 + 0.85 * smoothstep(0.28, 0.35, t);
      downdraftFactor = 0.08 + 0.92 * smoothstep(0.28, 0.42, t);
      shelfFactor = (0.10 + 0.90 * smoothstep(0.28, 0.46, t)) * (1.0 - 0.14 * smoothstep(0.58, 0.66, t));
      lightningFactor = 0.22 + 0.78 * matureRamp;
    } else {
      // Stage 3: Dissipating (cold pool chokes off warm inflow; rain/lightning taper, cirrus anvil lingers)
      stage = 'dissipating';
      const decay = smoothstep(1.0, 0.66, t);
      liveIntensity = decay;
      // Cold pool lingers briefly after mature, then decays slowly over the final third
      coldPoolStrength = smoothstep(1.0, 0.72, t);
      // Anvil stays around ~0.78 spreading cirrus
      coreCloudType = 0.78 + 0.18 * smoothstep(0.84, 0.66, t);
      coreCloudFactor = decay * 0.92;
      // Spreading anvil lingers noticeably longer than rain shaft, still reaching 0 at t=1
      anvilFactor = 0.90 * Math.pow(decay, 0.58);
      precipFactor = smoothstep(0.95, 0.66, t);
      downdraftFactor = smoothstep(0.92, 0.66, t);
      shelfFactor = 0.86 * smoothstep(0.88, 0.66, t);
      lightningFactor = smoothstep(0.93, 0.66, t);
    }

    cell.stage = stage;
    cell.liveIntensity = liveIntensity;
    cell.coldPoolStrength = coldPoolStrength;

    // Update 3D position & tangent drift direction vector
    cache.dirX = cell.dir.x;
    cache.dirY = cell.dir.y;
    cache.dirZ = cell.dir.z;

    const frame = getTangentFrame(cell.dir);
    const windSpeed = Math.hypot(cell.driftEastMs, cell.driftSouthMs);
    if (windSpeed > 1e-4) {
      const eFrac = cell.driftEastMs / windSpeed;
      const sFrac = cell.driftSouthMs / windSpeed;
      const dx = frame.east.x * eFrac + frame.south.x * sFrac;
      const dy = frame.east.y * eFrac + frame.south.y * sFrac;
      const dz = frame.east.z * eFrac + frame.south.z * sFrac;
      const dLen = Math.hypot(dx, dy, dz);
      if (dLen > 1e-6) {
        cache.driftX = dx / dLen;
        cache.driftY = dy / dLen;
        cache.driftZ = dz / dLen;
      } else {
        cache.driftX = frame.east.x;
        cache.driftY = frame.east.y;
        cache.driftZ = frame.east.z;
      }
    } else {
      cache.driftX = frame.east.x;
      cache.driftY = frame.east.y;
      cache.driftZ = frame.east.z;
    }

    // Wind-sheared anvil geometry scales gently with ambient wind speed
    const shearFactor = clamp(windSpeed / 16.0, 0.15, 1.0);
    const r = cell.radiusRad;
    const anvilLong = r * (1.28 + 0.52 * shearFactor);
    const anvilWide = r * (1.12 + 0.22 * shearFactor);
    cache.anvilOffset = r * (0.18 + 0.42 * shearFactor);
    cache.invAnvilLong = 1 / anvilLong;
    cache.invAnvilWideSq = 1 / (anvilWide * anvilWide);

    // Outer bounding cone safely covers core, sheared anvil, cold pool, and shelf cloud
    const maxAnvilReach = cache.anvilOffset + anvilLong;
    const outerRad = Math.max(maxAnvilReach, r * 1.55);
    cache.outerRad = outerRad;
    cache.cosOuterRad = Math.cos(outerRad);

    // Stage-scaled physical amplitudes
    cache.coreCloudAmp = clamp((0.52 + 0.48 * peak) * coreCloudFactor, 0, 1);
    cache.anvilCloudAmp = clamp((0.40 + 0.45 * peak) * anvilFactor, 0, 0.88);
    cache.coreCloudType = clamp(coreCloudType, 0.60, 0.96);
    cache.anvilCloudType = 0.78;
    cache.precipAmp = clamp((0.42 + 0.58 * peak) * precipFactor, 0, 1);
    cache.squallAmp = clamp((0.35 + 0.65 * peak) * precipFactor * (0.65 + 0.35 * shearFactor), 0, 1);
    cache.downdraftAmp = clamp(6.5 * peak * downdraftFactor, 0, 6.5);
    cache.shelfAmp = clamp((0.38 + 0.62 * peak) * shelfFactor * (0.45 + 0.55 * shearFactor), 0, 1);
    cache.coldPoolCoolingAmp = clamp((2.6 + 2.9 * peak) * coldPoolStrength, 0, 5.5);
    // Peak mature lightning potential lands in 0.85..1.0 across peakIntensity [0.45..1.0]
    cache.lightningAmp = clamp((0.72 + 0.28 * peak) * lightningFactor, 0, 1);
  }

  private computePeakIntensity(env: ConvectiveEnvSample): number {
    const cape = clamp(finiteOr(env.cape, 0.5), 0, 1);
    const pwat = clamp((finiteOr(env.pwatMm, 28) - 18) / 42, 0, 1);
    const front = clamp(finiteOr(env.coldFront, 0), 0, 1);
    const jitter = (this.rng() - 0.5) * 0.14;
    return clamp(0.42 + 0.40 * cape + 0.14 * pwat + 0.12 * front + jitter, 0.45, 1.0);
  }

  private nextCandidateDir(warmLatBiased: boolean): Vec3 {
    const idx = this.probeCursor++;
    // Quasi-random golden-angle longitude + stratified/jittered latitude
    const lonDeg = ((((idx * GOLDEN_ANGLE_RAD + this.rng() * 0.35) % (Math.PI * 2)) * RAD2DEG + 540) % 360) - 180;
    let sinLat: number;
    if (warmLatBiased) {
      // Biased toward tropical & mid-latitude convective belts (-55..+62 deg)
      const u = (this.rng() + this.rng()) * 0.5; // triangular around 0.5 (equator/subtropics)
      sinLat = clamp((u * 2 - 1) * 0.86 + 0.04, -0.82, 0.88);
    } else {
      // Global uniform sphere sample
      sinLat = clamp(this.rng() * 2 - 1, -0.96, 0.96);
    }
    const latDeg = Math.asin(sinLat) * RAD2DEG;
    return latLonToDir(latDeg, lonDeg);
  }

  private rebuildSpatialIndex(): void {
    const masks = this.spatialMasks;
    masks.fill(0);
    const bounds = this.hotBounds;
    const cache = this.evalCache;
    const len = cache.length;

    for (let i = 0; i < len; i++) {
      const c = cache[i];
      const base = i << 2;
      bounds[base] = c.dirX;
      bounds[base + 1] = c.dirY;
      bounds[base + 2] = c.dirZ;
      bounds[base + 3] = c.cosOuterRad;

      // Exact Euclidean chord radius on unit sphere: ||u - c|| <= 2*sin(outerRad/2)
      const chord = 2.0 * Math.sin(c.outerRad * 0.5) + 1e-4;
      const minBx = Math.max(0, Math.min(15, Math.floor((c.dirX - chord + 1.0) * 8.0)));
      const maxBx = Math.max(0, Math.min(15, Math.floor((c.dirX + chord + 1.0) * 8.0)));
      const minBy = Math.max(0, Math.min(15, Math.floor((c.dirY - chord + 1.0) * 8.0)));
      const maxBy = Math.max(0, Math.min(15, Math.floor((c.dirY + chord + 1.0) * 8.0)));
      const minBz = c.dirZ - chord < 0 ? 0 : 1;
      const maxBz = c.dirZ + chord >= 0 ? 1 : 0;
      const bit = 1 << i;

      for (let bz = minBz; bz <= maxBz; bz++) {
        const zOff = bz << 8;
        for (let by = minBy; by <= maxBy; by++) {
          const yzOff = zOff | (by << 4);
          for (let bx = minBx; bx <= maxBx; bx++) {
            masks[yzOff | bx] |= bit;
          }
        }
      }
    }
  }

  private hasCellWithin(dir: Vec3, cosThreshold: number, ignoreId = -1): boolean {
    for (let i = 0; i < this.cells.length; i++) {
      const c = this.cells[i];
      if (c.id === ignoreId) continue;
      if (dot3(dir, c.dir) > cosThreshold) return true;
    }
    return false;
  }
}
