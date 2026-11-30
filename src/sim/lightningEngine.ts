import { Vec3 } from './types';
import { clamp, mulberry32, smoothstep } from './noise';
import {
  CLOUD_ALT_MIN,
  CLOUD_ALT_MAX,
  PLANET_RADIUS,
  dot3,
  getTangentFrame,
  normalize3,
  surfaceDistance,
} from './planetMath';
import { PlanetaryPressureField, PressureSystemCenter } from './pressureField';
import type { ConvectiveCellSystem } from './convectiveCells';

export const MAX_LIGHTNING_FLASHES = 6;

const DEG2RAD = Math.PI / 180;
const SPEED_OF_SOUND_MS = 343.0;
const MAX_PENDING_THUNDER = 16;

export interface StormCellSample {
  precip: number;
  cloudType: number;
  cape: number;
  airTempC: number;
}

export interface LightningBolt {
  id: number;
  dir: Vec3;
  baseAltM: number;
  topAltM: number;
  isCloudToSea: boolean;
  intensity: number;
  ageSec: number;
  durationSec: number;
  seed: number;
}

export interface ThunderCue {
  distM: number;
  delaySec: number;
  strength: number;
}

/**
 * Physically-gated Planetary & Local Thunderstorm Lightning Engine.
 *
 * 100% renderer-independent (zero Three.js or DOM imports).
 *
 * Charge separation requires active mixed-phase convection:
 *   cloudType > 0.65 && precip > 0.42 && cape > 0.30 && airTempC > -6
 *
 * Spawns flashes organically across two coupled zones:
 *  1. Local Thunderstorm Zone (60m..650m around focusDir):
 *     - 65% intra-cloud sheet flashes, 35% cloud-to-sea forked bolts
 *     - Emits distance-delayed ThunderCue events using speed of sound (343 m/s)
 *  2. Planetary Cyclone Cold Fronts & Comma Heads:
 *     - Intra-cloud flashes inside active low-pressure ('L') storm systems
 *       visible across the night hemisphere from orbital altitude.
 */
export class LightningEngine {
  /** Packed GPU flash array A: [dirX, dirY, dirZ, liveIntensity] x MAX_LIGHTNING_FLASHES */
  public readonly gpuFlashA = new Float32Array(MAX_LIGHTNING_FLASHES * 4);
  /** Packed GPU flash array B: [altM, isCloudToSea(0|1), radiusRad, 0] x MAX_LIGHTNING_FLASHES */
  public readonly gpuFlashB = new Float32Array(MAX_LIGHTNING_FLASHES * 4);

  public readonly activeBolts: LightningBolt[] = [];
  public readonly pendingThunder: ThunderCue[] = [];

  /** Instantaneous sky/ocean directional flash intensity [0..1] near focusDir for specular glint */
  public focusFlashIntensity = 0;

  private readonly rng: () => number;
  private nextBoltId = 1;
  private localCooldownSec = 0.6;
  private globalCooldownSec = 0.9;

  constructor(seed = 947321) {
    this.rng = mulberry32(seed);
    this.clearGpuBuffers();
  }

  /**
   * Consumes and clears all queued thunder cues produced since the last drain.
   */
  public drainThunderCues(): ThunderCue[] {
    if (this.pendingThunder.length === 0) return [];
    const drained = this.pendingThunder.slice();
    this.pendingThunder.length = 0;
    return drained;
  }

  /**
   * Clears all active lightning flashes, queued thunder cues, and GPU uniform buffers.
   */
  public reset(): void {
    this.activeBolts.length = 0;
    this.pendingThunder.length = 0;
    this.focusFlashIntensity = 0;
    this.localCooldownSec = 0.6;
    this.globalCooldownSec = 0.9;
    this.clearGpuBuffers();
  }

  /**
   * Computes the realistic multi-stroke flicker live intensity for an active bolt.
   */
  public getBoltLiveIntensity(bolt: LightningBolt): number {
    if (bolt.durationSec <= 1e-4 || bolt.ageSec < 0 || bolt.ageSec >= bolt.durationSec) {
      return 0;
    }

    const t = bolt.ageSec / bolt.durationSec;
    const s1 = (bolt.seed % 17) / 17;
    const s2 = ((bolt.seed >>> 4) % 13) / 13;

    // Primary dart-leader restrikes (2-3 rapid re-illuminations typical of multi-stroke discharges)
    const restrike1Center = 0.24 + s1 * 0.14;
    const restrike2Center = 0.54 + s2 * 0.16;
    const p1 = Math.exp(-Math.pow((t - restrike1Center) / 0.065, 2));
    const p2 = Math.exp(-Math.pow((t - restrike2Center) / 0.085, 2));
    const highFreqFlicker = 0.5 + 0.5 * Math.sin(bolt.ageSec * (48.0 + s1 * 28.0) + bolt.seed * 0.13);
    const restrikePulse = clamp(
      Math.max(p1, p2 * 0.78) * (0.72 + 0.28 * highFreqFlicker) + 0.22 * highFreqFlicker * (1.0 - t),
      0,
      1
    );

    // Smooth tail taper so flashes fade cleanly without abrupt frame pops; instant microsecond onset at ageSec = 0
    const tailFade = 1.0 - smoothstep(0.78, 1.0, t);
    const envelope = Math.exp(-bolt.ageSec / bolt.durationSec) * (0.65 + 0.35 * restrikePulse) * tailFade;

    return clamp(bolt.intensity * envelope, 0, 1.5);
  }

  /**
   * Advances active lightning bolts, spawns physically-gated local & planetary strikes,
   * updates GPU uniform buffers, and computes focusFlashIntensity.
   */
  public step(
    dt: number,
    simTimeSec: number,
    timeScale: number,
    focusDir: Vec3,
    pressure: PlanetaryPressureField,
    sampleStormCell: (dir: Vec3) => StormCellSample,
    convectiveCells?: ConvectiveCellSystem
  ): void {
    // Freeze active flashes cleanly when simulation is paused
    if (timeScale === 0) {
      return;
    }

    const safeDt = clamp(dt, 0, 0.1);
    const focusNorm = normalize3(focusDir);

    // 1. Age and retire active bolts
    for (let i = this.activeBolts.length - 1; i >= 0; i--) {
      const bolt = this.activeBolts[i];
      bolt.ageSec += safeDt;
      if (bolt.ageSec >= bolt.durationSec) {
        this.activeBolts.splice(i, 1);
      }
    }

    // Subtle timelapse boost for orbital viewing without creating strobe artifacts
    const timeRateBoost = 1.0 + clamp(Math.abs(timeScale) / 600.0, 0, 1.4);

    // 2. Zone A: Local Thunderstorm Zone (60m..650m around focusDir)
    this.localCooldownSec -= safeDt * timeRateBoost;
    if (this.localCooldownSec <= 0) {
      this.trySpawnLocalStrike(focusNorm, simTimeSec, sampleStormCell);
    }

    // 3. Zone B: Planetary Storm Systems (extratropical fronts, hurricane eyewalls & mature discrete convective cells)
    this.globalCooldownSec -= safeDt * timeRateBoost;
    if (this.globalCooldownSec <= 0) {
      this.trySpawnPlanetaryStrike(focusNorm, simTimeSec, pressure, sampleStormCell, convectiveCells);
    }

    // 4. Sync GPU buffers and instantaneous directional glint near focusDir
    this.syncGpuBuffersAndFocusGlint(focusNorm);
  }

  /**
   * Evaluates physical mixed-phase charge separation potential [0..1].
   * Returns 0 when atmospheric conditions do not support lightning (e.g. cold dry stratiform snow).
   */
  private evaluateChargePotential(cell: StormCellSample): number {
    if (
      cell.cloudType <= 0.65 ||
      cell.precip <= 0.42 ||
      cell.cape <= 0.30 ||
      cell.airTempC <= -6
    ) {
      return 0;
    }

    const typeScore = smoothstep(0.65, 0.96, cell.cloudType);
    const precipScore = smoothstep(0.42, 0.88, cell.precip);
    const capeScore = smoothstep(0.30, 0.85, cell.cape);
    const thermalScore = smoothstep(-6.0, 5.0, cell.airTempC);

    return clamp(
      (0.30 * typeScore + 0.30 * precipScore + 0.40 * capeScore) * (0.45 + 0.55 * thermalScore),
      0.08,
      1.0
    );
  }

  private trySpawnLocalStrike(
    focusDir: Vec3,
    simTimeSec: number,
    sampleStormCell: (dir: Vec3) => StormCellSample
  ): void {
    const frame = getTangentFrame(focusDir);

    // Probe 3 candidate points around focusDir within 60m..650m to find an electrically active cell
    let bestDir: Vec3 | null = null;
    let bestCharge = 0;

    for (let i = 0; i < 3; i++) {
      const az = this.rng() * Math.PI * 2;
      // Blend linear + sqrt distribution so strikes occur both nearby and across the storm wall
      const distM = 60.0 + (0.35 * this.rng() + 0.65 * Math.sqrt(this.rng())) * 590.0;
      const angDist = distM / PLANET_RADIUS;
      const cosA = Math.cos(angDist);
      const sinA = Math.sin(angDist);
      const cAz = Math.cos(az);
      const sAz = Math.sin(az);

      const candidateDir = normalize3({
        x: focusDir.x * cosA + (frame.east.x * cAz + frame.north.x * sAz) * sinA,
        y: focusDir.y * cosA + (frame.east.y * cAz + frame.north.y * sAz) * sinA,
        z: focusDir.z * cosA + (frame.east.z * cAz + frame.north.z * sAz) * sinA,
      });

      const cell = sampleStormCell(candidateDir);
      const charge = this.evaluateChargePotential(cell);
      if (charge > bestCharge) {
        bestCharge = charge;
        bestDir = candidateDir;
      }
    }

    if (!bestDir || bestCharge <= 0) {
      // No active thunderhead nearby — check again soon in case the viewer enters a storm
      this.localCooldownSec = 0.42 + this.rng() * 0.35;
      return;
    }

    // 35% dramatic cloud-to-sea forked bolts, 65% intra-cloud sheet flashes
    const isCloudToSea = this.rng() < 0.35;
    const baseAltM = isCloudToSea
      ? 0.0
      : CLOUD_ALT_MIN + 35.0 + this.rng() * 65.0;
    const topAltM = isCloudToSea
      ? CLOUD_ALT_MIN + 75.0 + this.rng() * (CLOUD_ALT_MAX - CLOUD_ALT_MIN - 95.0)
      : clamp(baseAltM + 65.0 + this.rng() * 75.0, baseAltM + 55.0, CLOUD_ALT_MAX - 10.0);

    const durationSec = 0.28 + this.rng() * 0.30;
    const intensity = clamp(
      (isCloudToSea ? 0.92 : 0.72) + bestCharge * 0.36 + this.rng() * 0.14,
      0.55,
      1.35
    );

    const bolt: LightningBolt = {
      id: this.nextBoltId++,
      dir: bestDir,
      baseAltM,
      topAltM,
      isCloudToSea,
      intensity,
      ageSec: 0,
      durationSec,
      seed: Math.floor((simTimeSec * 997.0 + this.rng() * 1e6)) >>> 0,
    };

    this.insertBolt(bolt, focusDir, true);

    // Emit physical speed-of-sound delayed thunder cue
    const distM = surfaceDistance(focusDir, bestDir);
    const delaySec = clamp(distM / SPEED_OF_SOUND_MS, 0.12, 8.0);
    const distAtten = 1.0 - smoothstep(100.0, 1100.0, distM) * 0.72;
    const strength = clamp(
      (isCloudToSea ? 1.0 : 0.68) * (0.58 + 0.42 * bestCharge) * distAtten,
      0.14,
      1.0
    );

    this.pushThunderCue({ distM, delaySec, strength });

    // Stronger storms produce more frequent lightning (every ~1.5..4.2s in intense squalls, ~3.5..7.5s moderate)
    const rateFactor = 1.0 - bestCharge * 0.56;
    this.localCooldownSec = (1.3 + this.rng() * 3.8) * (0.55 + rateFactor);
  }

  private trySpawnPlanetaryStrike(
    focusDir: Vec3,
    simTimeSec: number,
    pressure: PlanetaryPressureField,
    sampleStormCell: (dir: Vec3) => StormCellSample,
    convectiveCells?: ConvectiveCellSystem
  ): void {
    // Collect active Low-pressure cyclones (extratropical + tropical) and mature discrete thunderstorm cells
    const lows: PressureSystemCenter[] = [];
    for (let i = 0; i < pressure.centers.length; i++) {
      const c = pressure.centers[i];
      if (c.type === 'L') lows.push(c);
    }
    const matureCells = convectiveCells
      ? convectiveCells.cells.filter((cell) => cell.stage === 'mature' && cell.liveIntensity > 0.45)
      : [];

    if (lows.length === 0 && matureCells.length === 0) {
      this.globalCooldownSec = 1.5;
      return;
    }

    // Try up to 3 candidate spots across planetary fronts, hurricane eyewalls & mature convective cells
    let bestDir: Vec3 | null = null;
    let bestCharge = 0;

    for (let attempt = 0; attempt < 3; attempt++) {
      let candidateDir: Vec3;

      if (matureCells.length > 0 && (lows.length === 0 || this.rng() < 0.34)) {
        // Strike directly inside an active mature discrete convective thunderstorm cell!
        const cellObj = matureCells[Math.floor(this.rng() * matureCells.length)];
        const frame = getTangentFrame(cellObj.dir);
        const r = this.rng() * cellObj.radiusRad * 0.72;
        const az = this.rng() * Math.PI * 2;
        const cosR = Math.cos(r);
        const sinR = Math.sin(r);
        candidateDir = normalize3({
          x: cellObj.dir.x * cosR + (frame.east.x * Math.sin(az) + frame.north.x * Math.cos(az)) * sinR,
          y: cellObj.dir.y * cosR + (frame.east.y * Math.sin(az) + frame.north.y * Math.cos(az)) * sinR,
          z: cellObj.dir.z * cosR + (frame.east.z * Math.sin(az) + frame.north.z * Math.cos(az)) * sinR,
        });
      } else {
        const cyclone = lows[Math.floor(this.rng() * lows.length)];
        const h = cyclone.lat >= 0 ? 1 : -1;
        const frame = getTangentFrame(cyclone.dir);

        let r: number;
        let az: number;
        if (cyclone.kind === 'tropical') {
          // Warm-core Tropical Cyclone: intense lightning ring around the eyewall & inner spiral rainbands!
          const eyeR = cyclone.eyeRadiusRad ?? 0.028;
          r = eyeR * (1.08 + this.rng() * 1.45);
          az = this.rng() * Math.PI * 2;
        } else if (this.rng() < 0.76) {
          // Along the live trailing Cold Front cumulonimbus arc (matches occluding PlanetaryPressureField geometry!)
          r = 0.09 + this.rng() * 0.48;
          const coldAz = pressure.getColdFrontAzimuthRad(cyclone, r);
          const crossJitter = ((this.rng() - 0.5) * 0.10) / Math.max(r, 0.08);
          az = coldAz + crossJitter;
        } else {
          // Inside the active convective Comma Head core
          r = 0.05 + this.rng() * 0.21;
          az = this.rng() * Math.PI * 2;
        }

        const dE = Math.sin(az);
        const dN = Math.cos(az);
        const cosR = Math.cos(r);
        const sinR = Math.sin(r);

        candidateDir = normalize3({
          x: cyclone.dir.x * cosR + (frame.east.x * dE + frame.north.x * dN) * sinR,
          y: cyclone.dir.y * cosR + (frame.east.y * dE + frame.north.y * dN) * sinR,
          z: cyclone.dir.z * cosR + (frame.east.z * dE + frame.north.z * dN) * sinR,
        });
      }

      // Keep global flashes outside the immediate local zone so both zones complement each other cleanly
      if (surfaceDistance(focusDir, candidateDir) < 550.0) {
        continue;
      }

      const cell = sampleStormCell(candidateDir);
      const charge = this.evaluateChargePotential(cell);
      if (charge > bestCharge) {
        bestCharge = charge;
        bestDir = candidateDir;
      }
    }

    if (!bestDir || bestCharge <= 0) {
      this.globalCooldownSec = 0.65 + this.rng() * 0.55;
      return;
    }

    // Planetary flashes are luminous intra-cloud discharges visible from orbit (especially on the night side)
    const baseAltM = CLOUD_ALT_MIN + 48.0 + this.rng() * 52.0;
    const topAltM = clamp(baseAltM + 75.0 + this.rng() * 70.0, baseAltM + 60.0, CLOUD_ALT_MAX - 8.0);
    const durationSec = 0.30 + this.rng() * 0.28;
    const intensity = clamp(0.78 + bestCharge * 0.38 + this.rng() * 0.16, 0.6, 1.35);

    const bolt: LightningBolt = {
      id: this.nextBoltId++,
      dir: bestDir,
      baseAltM,
      topAltM,
      isCloudToSea: false,
      intensity,
      ageSec: 0,
      durationSec,
      seed: Math.floor((simTimeSec * 1291.0 + this.rng() * 1e6)) >>> 0,
    };

    this.insertBolt(bolt, focusDir, false);
    this.globalCooldownSec = 0.75 + this.rng() * 1.65;
  }

  private insertBolt(bolt: LightningBolt, focusDir: Vec3, preferKeepLocal: boolean): void {
    if (this.activeBolts.length < MAX_LIGHTNING_FLASHES) {
      this.activeBolts.push(bolt);
      return;
    }

    // Evict the lowest-priority slot (prefer evicting distant or nearly expired flashes when a local strike fires)
    let evictIdx = -1;
    let worstScore = Infinity;

    for (let i = 0; i < this.activeBolts.length; i++) {
      const existing = this.activeBolts[i];
      const live = this.getBoltLiveIntensity(existing);
      const distNorm = clamp(surfaceDistance(focusDir, existing.dir) / 1000.0, 0, 4);
      const score = live - (preferKeepLocal ? distNorm * 0.35 : 0);
      if (score < worstScore) {
        worstScore = score;
        evictIdx = i;
      }
    }

    // For global flashes, only replace an existing flash if it is nearly finished
    if (!preferKeepLocal && evictIdx >= 0) {
      const candidate = this.activeBolts[evictIdx];
      if (candidate.ageSec < candidate.durationSec * 0.65) {
        return;
      }
    }

    if (evictIdx >= 0) {
      this.activeBolts[evictIdx] = bolt;
    }
  }

  private pushThunderCue(cue: ThunderCue): void {
    if (this.pendingThunder.length >= MAX_PENDING_THUNDER) {
      this.pendingThunder.shift();
    }
    this.pendingThunder.push(cue);
  }

  private clearGpuBuffers(): void {
    for (let i = 0; i < MAX_LIGHTNING_FLASHES; i++) {
      const b = i * 4;
      this.gpuFlashA[b + 0] = 0;
      this.gpuFlashA[b + 1] = 1;
      this.gpuFlashA[b + 2] = 0;
      this.gpuFlashA[b + 3] = 0;

      this.gpuFlashB[b + 0] = 0;
      this.gpuFlashB[b + 1] = 0;
      this.gpuFlashB[b + 2] = 0;
      this.gpuFlashB[b + 3] = 0;
    }
  }

  private syncGpuBuffersAndFocusGlint(focusDir: Vec3): void {
    let focusAccum = 0;

    for (let i = 0; i < MAX_LIGHTNING_FLASHES; i++) {
      const b = i * 4;
      if (i < this.activeBolts.length) {
        const bolt = this.activeBolts[i];
        const liveIntensity = this.getBoltLiveIntensity(bolt);
        const altM = bolt.isCloudToSea
          ? bolt.topAltM * 0.55
          : (bolt.baseAltM + bolt.topAltM) * 0.5;
        const radiusRad = bolt.isCloudToSea
          ? 0.11 + 0.05 * clamp(bolt.intensity, 0.5, 1.3)
          : 0.15 + 0.08 * clamp(bolt.intensity, 0.5, 1.3);

        this.gpuFlashA[b + 0] = bolt.dir.x;
        this.gpuFlashA[b + 1] = bolt.dir.y;
        this.gpuFlashA[b + 2] = bolt.dir.z;
        this.gpuFlashA[b + 3] = liveIntensity;

        this.gpuFlashB[b + 0] = altM;
        this.gpuFlashB[b + 1] = bolt.isCloudToSea ? 1 : 0;
        this.gpuFlashB[b + 2] = radiusRad;
        this.gpuFlashB[b + 3] = 0;

        // Instantaneous sky/ocean directional flash near focusDir for water specular glint
        const ang = Math.acos(clamp(dot3(focusDir, bolt.dir), -1, 1));
        const distM = ang * PLANET_RADIUS;
        const proximity = Math.exp(-Math.pow(distM / 460.0, 1.6));
        const glintWeight = bolt.isCloudToSea ? 1.05 : 0.82;
        focusAccum += liveIntensity * proximity * glintWeight;
      } else {
        this.gpuFlashA[b + 0] = 0;
        this.gpuFlashA[b + 1] = 1;
        this.gpuFlashA[b + 2] = 0;
        this.gpuFlashA[b + 3] = 0;

        this.gpuFlashB[b + 0] = 0;
        this.gpuFlashB[b + 1] = 0;
        this.gpuFlashB[b + 2] = 0;
        this.gpuFlashB[b + 3] = 0;
      }
    }

    // Soft-compress overlapping local flashes into [0..1]
    this.focusFlashIntensity = clamp(1.0 - Math.exp(-focusAccum * 1.15), 0, 1);
  }
}
