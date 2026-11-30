import { BalticGeography } from './balticGeography';
import { WindEngine } from './windEngine';
import { SphericalSwellGrid } from './swellGrid';
import { SeaStateSummary, SurfaceSample, Vec3, WaveComponent } from './types';
import { clamp, mulberry32, normalizeAngleDeg, smoothstep } from './noise';
import { PLANET_RADIUS, dot3, getTangentFrame, normalize3 } from './planetMath';

const G = 9.81;
const TWO_PI = Math.PI * 2;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const KNOTS_TO_MS = 0.514444;
const METERS_PER_NM = 1852.0;

/**
 * 48 Fixed-Azimuth Directional JONSWAP Spectral Bins (6 log-spaced frequency bands x 8 compass sectors).
 * Because every wave slot keeps a FIXED compass direction and FIXED angular frequency,
 * changing wind direction or switching Calm <-> Storm NEVER rotates wave crests in a circle!
 * Instead, wave energy physically grows in the new wind-aligned compass bins while old bins
 * decay slowly as crossing residual swell — true spectral directional relaxation!
 */
export const FREQ_BANDS = 6;
export const DIR_SECTORS = 8;
export const WAVE_COUNT = FREQ_BANDS * DIR_SECTORS; // 48
export const MAX_IMPULSES = 8;

export interface SphericalWaveImpulse {
  dir: Vec3;
  startTime: number;
  strength: number;
  active: boolean;
}

interface SpectralBin {
  bandIdx: number;
  sectorIdx: number;
  omega: number;          // Fixed angular frequency (rad/s)
  omegaLo: number;        // Band lower edge for exact quadrature
  omegaHi: number;        // Band upper edge for exact quadrature
  dOmega: number;         // Frequency band width (rad/s)
  azimuthToRad: number;   // Fixed compass propagation direction (0 = North, pi/2 = East)
  energyJitter: number;   // Subtle organic irregularity
  phaseInit: number;
  kind: 0 | 1;            // 1 = long-period swell bands (0..1), 0 = wind-sea bands (2..5)
}

export class OceanWaveEngine {
  private geography: BalticGeography;
  private windEngine: WindEngine;
  private swellGrid?: SphericalSwellGrid;
  private bins: SpectralBin[] = [];

  public readonly components: WaveComponent[] = [];
  private binEnergy: Float64Array = new Float64Array(WAVE_COUNT);
  private localFocusPhases: Float64Array = new Float64Array(WAVE_COUNT);

  public readonly impulses: SphericalWaveImpulse[] = [];
  private nextImpulseIdx = 0;
  private tidalCurrentProvider?: (dir: Vec3) => { vx: number; vz: number };

  /**
   * GPU-ready wave buffers (WAVE_COUNT * 4 floats each):
   *   gpuWaveDataA[i] = [dir3X, dir3Y, dir3Z, k]
   *   gpuWaveDataB[i] = [amplitude, steepness Q, focusPhaseRad, omega]
   */
  public readonly gpuWaveDataA = new Float32Array(WAVE_COUNT * 4);
  public readonly gpuWaveDataB = new Float32Array(WAVE_COUNT * 4);

  /** GPU impulse buffers: dir (XYZ + strength) & meta (age) */
  public readonly gpuImpulseA = new Float32Array(MAX_IMPULSES * 4);
  public readonly gpuImpulseB = new Float32Array(MAX_IMPULSES * 4);

  // Active focus point on the unit sphere (tracks camera/vessel smoothly)
  public focusDir: Vec3 = { x: 0, y: 0.45, z: 0.89 };

  /** Dynamic local Mean Sea Level offset in meters (Astronomical Tide + Barometric Surge + Wind Set-Up) */
  public seaLevelM = 0;

  // Smooth local sea-state tracking
  private effWindMs = 9.0;
  private effWindToRad = ((245 + 180) % 360) * DEG2RAD;
  private effFetchM = 85000;
  private effDepthM = 55;
  private waveScale = 1.0;
  private lastSimTimeSec = 0;

  public summary: SeaStateSummary;
  private readonly specBins = 48;
  private readonly specFreqHz: Float32Array;
  private readonly specDensity: Float32Array;

  constructor(geography: BalticGeography, windEngine: WindEngine, swellGrid?: SphericalSwellGrid) {
    this.geography = geography;
    this.windEngine = windEngine;
    this.swellGrid = swellGrid;
    this.specFreqHz = new Float32Array(this.specBins);
    this.specDensity = new Float32Array(this.specBins);

    this.initFixedSpectralBins();

    for (let i = 0; i < WAVE_COUNT; i++) {
      const bin = this.bins[i];
      this.components.push({
        dir3D: { x: 1, y: 0, z: 0 },
        k: (bin.omega * bin.omega) / G,
        omega: bin.omega,
        amplitude: 0.01,
        steepness: 0.25,
        phase: bin.phaseInit,
        kind: bin.kind,
      });
      this.localFocusPhases[i] = bin.phaseInit;
    }

    for (let i = 0; i < MAX_IMPULSES; i++) {
      this.impulses.push({
        dir: { x: 0, y: 1, z: 0 },
        startTime: -999,
        strength: 0,
        active: false,
      });
    }

    this.summary = {
      significantWaveHeightM: 1.1,
      peakPeriodS: 4.8,
      peakWavelengthM: 36,
      fetchNm: 35,
      dominantWaveFromDeg: 245,
      swellFromDeg: 225,
      swellHeightM: 0.35,
      waveAge: 0.85,
      meanSteepness: 0.031,
      spectrumFreqHz: this.specFreqHz,
      spectrumDensity: this.specDensity,
    };

    this.updateComponentsFromEnergies(1.0);
  }

  /** Attach live astronomical flood/ebb tidal current callback from SeaSimulation/SeaLevelEngine */
  public attachTidalCurrentProvider(fn: (dir: Vec3) => { vx: number; vz: number }): void {
    this.tidalCurrentProvider = fn;
  }

  /**
   * Initialize 6 log-spaced frequency bands (period 11.4s storm swell -> 2.5s wind chop)
   * x 8 staggered fixed compass azimuths = 48 permanently anchored directional bins.
   */
  private initFixedSpectralBins(): void {
    const rng = mulberry32(20260521);
    const omegaMin = 0.48; // ~13.1s period, ~267m big ocean storm rollers
    const omegaMax = 3.25; // ~1.93s period, ~5.8m steep messy wind chop!
    const bandEdges: number[] = [];
    for (let b = 0; b <= FREQ_BANDS; b++) {
      const t = b / FREQ_BANDS;
      bandEdges.push(omegaMin * Math.pow(omegaMax / omegaMin, t));
    }

    for (let b = 0; b < FREQ_BANDS; b++) {
      const wCenter = Math.sqrt(bandEdges[b] * bandEdges[b + 1]);
      const dOmega = bandEdges[b + 1] - bandEdges[b];
      // Golden-ratio stagger across frequency bands prevents coherent parallel roller ridges!
      const bandAzOffset = (b * 0.6180339) * (TWO_PI / DIR_SECTORS);

      for (let s = 0; s < DIR_SECTORS; s++) {
        const baseAz = (s / DIR_SECTORS) * TWO_PI + bandAzOffset;
        const azJitter = (rng() - 0.5) * (18.0 * DEG2RAD);
        const omegaJitter = 0.93 + rng() * 0.14;
        this.bins.push({
          bandIdx: b,
          sectorIdx: s,
          omega: wCenter * omegaJitter,
          omegaLo: bandEdges[b],
          omegaHi: bandEdges[b + 1],
          dOmega,
          azimuthToRad: ((baseAz + azJitter) % TWO_PI + TWO_PI) % TWO_PI,
          energyJitter: 0.64 + rng() * 0.76,
          phaseInit: rng() * TWO_PI,
          kind: b <= 1 ? 1 : 0,
        });
      }
    }
  }

  public getChopDirectionRad(): number {
    return this.effWindToRad;
  }

  public addImpulse(dir: Vec3, simTimeSec: number, strength = 1.0): void {
    const imp = this.impulses[this.nextImpulseIdx];
    this.nextImpulseIdx = (this.nextImpulseIdx + 1) % MAX_IMPULSES;
    imp.dir = normalize3(dir);
    imp.startTime = simTimeSec;
    imp.strength = clamp(strength, 0.2, 2.2);
    imp.active = true;
  }

  /**
   * Shift wind +75° while boosting residual energy in the current swell bands so crossing seas are immediately vivid.
   */
  public triggerCrossSeaShift(currentWindFromDeg: number): number {
    for (let i = 0; i < WAVE_COUNT; i++) {
      if (this.bins[i].bandIdx <= 2) {
        this.binEnergy[i] = Math.max(this.binEnergy[i], this.binEnergy[i] * 1.15);
      }
    }
    return normalizeAngleDeg(currentWindFromDeg + 75);
  }

  /**
   * Bouws et al. (1985) TMA Shallow-Water Spectral Attenuation Factor Phi(omega_h):
   * Smoothly limits wave spectral energy in finite-depth basins & coastal shelves (omega_h = omega * sqrt(d/g)).
   */
  private tmaPhi(omega: number, depthM: number): number {
    const d = Math.max(1.2, depthM);
    const wh = omega * Math.sqrt(d / G);
    if (wh >= 2.0) return 1.0;
    if (wh <= 1.0) return 0.5 * wh * wh;
    const t = 2.0 - wh;
    return 1.0 - 0.5 * t * t;
  }

  private jonswapDensity(omega: number, omegaP: number, alpha: number, gamma = 3.3, depthM = 200): number {
    if (omega <= 0.05) return 0;
    const sigma = omega <= omegaP ? 0.07 : 0.09;
    const r = Math.exp(-Math.pow((omega - omegaP) / (sigma * omegaP), 2) * 0.5);
    const pm =
      ((alpha * G * G) / Math.pow(omega, 5)) * Math.exp(-1.25 * Math.pow(omegaP / omega, 4));
    return pm * Math.pow(gamma, r) * this.tmaPhi(omega, depthM);
  }

  private solveWavenumber(omega: number, depth: number): number {
    const kDeep = (omega * omega) / G;
    const d = Math.max(1.5, depth);
    if (kDeep * d > 5.0) return kDeep;
    let k = kDeep / Math.pow(Math.tanh(Math.pow(kDeep * d, 0.75)), 2 / 3);
    for (let iter = 0; iter < 3; iter++) {
      const kd = k * d;
      const th = Math.tanh(kd);
      const sech2 = 1 - th * th;
      const f = G * k * th - omega * omega;
      const df = G * (th + kd * sech2);
      k = Math.max(0.002, k - f / (df + 1e-6));
    }
    return k;
  }

  /**
   * Compute target 2D directional TMA-JONSWAP energy for every fixed (frequency, compass-azimuth) bin,
   * using frequency-dependent Mitsuyasu/Hasselmann directional spreading s(omega/omegaP) and
   * injecting 2 dispersive groundswell bands (13.5s forerunner + 8.5s main) from SphericalSwellGrid!
   */
  private computeTargetBinEnergies(
    U10: number,
    windToRad: number,
    fetchM: number,
    depthM: number,
    focusDir: Vec3
  ): { targets: Float64Array; omegaP: number; alpha: number; gamma: number; stormBoost: number; omegaPS: number; propSwellTotalE: number } {
    const clampedU = Math.max(0.35, U10);
    const clampedFetch = clamp(fetchM, 2500, 280000);
    const fetchNorm = smoothstep(4000, 180000, clampedFetch);
    const fTilde = Math.min((G * clampedFetch) / (Math.max(clampedU, 1.4) * Math.max(clampedU, 1.4)), 22000);
    const alpha = clamp(0.076 * Math.pow(fTilde, -0.22), 0.0081, 0.029);

    const rawOmegaP = 20.5 * Math.pow((G * G) / (Math.max(clampedU, 1.8) * clampedFetch), 1 / 3);
    const pmFloor = (0.85 * G) / Math.max(clampedU, 1.8);
    const omegaP = clamp(Math.max(pmFloor, rawOmegaP), 0.56, 2.38);
    const gamma = 3.55 - 0.55 * fetchNorm;

    const stormBoost =
      1.0 +
      0.38 * smoothstep(9.0, 22.0, clampedU) +
      0.32 * smoothstep(19.0, 34.0, clampedU);
    const stormConfusion = smoothstep(8.0, 22.0, clampedU);
    const calmDamp = smoothstep(0.5, 2.8, clampedU);
    const energyGain = (0.04 + 0.96 * calmDamp) * (0.04 + 0.96 * calmDamp) * stormBoost * stormBoost;

    const swellPresence = smoothstep(5000, 55000, clampedFetch) * smoothstep(4.0, 20.0, depthM);
    const swellToRad = windToRad - 22 * DEG2RAD;
    const swellU = Math.max(2.0, clampedU * 0.58);
    const omegaPS = clamp((0.76 * G) / Math.max(swellU, 3.8), 0.50, 1.25);

    // Query 2-band dispersive great-circle distant groundswell from SphericalSwellGrid!
    const propagatedSwell = this.swellGrid ? this.swellGrid.sampleAtDir(focusDir) : null;
    const propDepthFade = smoothstep(2.5, 16.0, depthM);

    const targets = new Float64Array(WAVE_COUNT);

    for (let b = 0; b < FREQ_BANDS; b++) {
      const firstIdx = b * DIR_SECTORS;
      const wLo = this.bins[firstIdx].omegaLo;
      const wHi = this.bins[firstIdx].omegaHi;
      const wMid = Math.sqrt(wLo * wHi);
      const subD = (wHi - wLo) / 5.0;

      // Horvath (2015) / Mitsuyasu frequency-, fetch- & storm-dependent directional spreading:
      // Short-fetch bays & stormy seas are broad and 3D short-crested; longer-fetch seas focus slightly more,
      // while distant groundswell remains cleaner and longer-crested underneath the chop!
      const ratioP = wMid / Math.max(0.35, omegaP);
      const peakSpread = 2.45 + 1.35 * fetchNorm;
      const baseSpreadS =
        ratioP <= 1.0
          ? clamp(peakSpread * Math.pow(ratioP, 2.1), 1.1, peakSpread + 0.25)
          : clamp(peakSpread * Math.pow(ratioP, -1.65), 0.80, peakSpread + 0.25);
      const mitsuyasuS = Math.max(0.75, baseSpreadS * (1.0 - stormConfusion * 0.26));

      let sumW = 0;
      let sumSwellW = 0;
      const wDirWeights = new Float64Array(DIR_SECTORS);
      const sDirWeights = new Float64Array(DIR_SECTORS);

      for (let s = 0; s < DIR_SECTORS; s++) {
        const bin = this.bins[firstIdx + s];
        const cosW = Math.cos(bin.azimuthToRad - windToRad);
        // Add subtle storm cross-chop confusion at +-45..85 deg in rough/stormy seas (messy short-crested pyramids!)
        const crossChop = b >= 3 ? stormConfusion * 0.14 * Math.pow(Math.max(0, 1.0 - Math.abs(cosW)), 1.4) : 0.0;
        const dW = (cosW > 0 ? Math.pow(cosW, mitsuyasuS) : 0.0) + crossChop;
        wDirWeights[s] = dW;
        sumW += dW;

        // Groundswell trains stay longer-crested & more directionally coherent than local wind chop
        const cosS = Math.cos(bin.azimuthToRad - swellToRad);
        const dS = cosS > 0 ? Math.pow(cosS, 5.2) : 0.0;
        sDirWeights[s] = dS;
        sumSwellW += dS;
      }

      let intWind = 0;
      let intSwell = 0;
      for (let q = 0; q < 5; q++) {
        const wq = wLo + (q + 0.5) * subD;
        intWind += this.jonswapDensity(wq, omegaP, alpha, gamma, depthM) * subD;
        intSwell += this.jonswapDensity(wq, omegaPS, 0.011, 2.2, depthM) * subD;
      }
      // Boost short choppy wind-sea bands (b >= 4) so crisp messy wavelets visibly ride big storm rollers
      const chopTailBoost = b >= 4 ? 1.0 + (0.35 + 0.55 * stormConfusion) * (b === 5 ? 1.35 : 0.85) : 1.0;
      const sWindBand = intWind * energyGain * chopTailBoost;
      const sSwellBand = intSwell * 0.22 * swellPresence * calmDamp;

      for (let s = 0; s < DIR_SECTORS; s++) {
        const idx = firstIdx + s;
        const bin = this.bins[idx];
        const eWind = sumW > 1e-5 ? sWindBand * (wDirWeights[s] / sumW) : 0;
        const eLocalSwell = sumSwellW > 1e-5 ? sSwellBand * (sDirWeights[s] / sumSwellW) : 0;

        // Inject 2 dispersive great-circle swell bands directly:
        // Band 0 (fast 13.5s forerunner) -> wave band 0; Band 1 (main 8.5s swell) -> wave band 1!
        let ePropagated = 0;
        if (propagatedSwell && b <= 1) {
          const bandArr = b === 0 ? propagatedSwell.band0Energy : propagatedSwell.band1Energy;
          let sectorE = 0;
          for (let gs = 0; gs < 8; gs++) {
            const gAz = (gs / 8) * TWO_PI;
            const cAlign = Math.cos(bin.azimuthToRad - gAz);
            if (cAlign > 0.72) {
              sectorE += bandArr[gs] * Math.pow(cAlign, 4.0);
            }
          }
          ePropagated = sectorE * 0.48 * propDepthFade * this.tmaPhi(wMid, depthM);
        }

        targets[idx] = (eWind + Math.max(eLocalSwell, ePropagated)) * bin.energyJitter;
      }
    }

    return {
      targets,
      omegaP,
      alpha,
      gamma,
      stormBoost,
      omegaPS,
      propSwellTotalE: propagatedSwell ? propagatedSwell.totalEnergy * propDepthFade : 0,
    };
  }

  public snapToState(dir: Vec3, windSpeedKnots: number, windFromDeg: number): void {
    this.focusDir = normalize3(dir);
    const localWind = this.windEngine.sampleWindAtDir(this.focusDir, 10.0, this.lastSimTimeSec);
    const useSpeedMs = this.windEngine.localizedWeather
      ? Math.max(0.35, localWind.speedMs / Math.max(0.55, localWind.gustFactor))
      : Math.max(0.35, windSpeedKnots * KNOTS_TO_MS * this.windEngine.computeLeeFactor(this.focusDir, windFromDeg * DEG2RAD));
    const fromRad = this.windEngine.localizedWeather
      ? localWind.fromDeg * DEG2RAD
      : normalizeAngleDeg(windFromDeg) * DEG2RAD;
    const toRad = fromRad + Math.PI;

    const geo = this.geography.sampleDir(this.focusDir);
    const fetchM = this.geography.computeUpwindFetch(this.focusDir, fromRad);

    this.effWindMs = useSpeedMs;
    this.effWindToRad = toRad;
    this.effFetchM = fetchM;
    this.effDepthM = Math.max(3.5, geo.depth);

    const { targets, omegaP, alpha, gamma, stormBoost, omegaPS, propSwellTotalE } = this.computeTargetBinEnergies(
      this.effWindMs,
      this.effWindToRad,
      this.effFetchM,
      this.effDepthM,
      this.focusDir
    );
    for (let i = 0; i < WAVE_COUNT; i++) {
      this.binEnergy[i] = targets[i];
    }

    this.updateSpectrumChart(omegaP, alpha, gamma, stormBoost, this.waveScale, omegaPS, propSwellTotalE);
    this.updateComponentsFromEnergies(this.waveScale);
    this.packGpuBuffers(this.lastSimTimeSec);
  }

  public step(
    dt: number,
    newFocusDir: Vec3,
    simTimeSec: number,
    waveScale: number,
    envDtOverride?: number
  ): void {
    const phaseDt = Math.max(0, Math.min(dt, 1.2));
    const envDt = envDtOverride !== undefined ? Math.max(0, Math.min(envDtOverride, 24.0)) : phaseDt;
    this.lastSimTimeSec = simTimeSec;
    this.waveScale = waveScale;

    const prevFocus = this.focusDir;
    const nextFocus = normalize3(newFocusDir);
    const dFocus: Vec3 = {
      x: nextFocus.x - prevFocus.x,
      y: nextFocus.y - prevFocus.y,
      z: nextFocus.z - prevFocus.z,
    };
    this.focusDir = nextFocus;

    if (envDt > 1e-6) {
      const regionalWind = this.windEngine.sampleWindAtDir(nextFocus, 10.0, simTimeSec);
      const synopticFromRad = regionalWind.fromDeg * DEG2RAD;
      const synopticToRad = synopticFromRad + Math.PI;
      const geo = this.geography.sampleDir(nextFocus);
      const targetFetchM = this.geography.computeUpwindFetch(nextFocus, synopticFromRad);
      const targetWindMs = Math.max(0.3, regionalWind.speedMs / Math.max(0.55, regionalWind.gustFactor));

      const envAlpha = 1 - Math.exp(-envDt / 3.2);
      this.effWindMs += (targetWindMs - this.effWindMs) * envAlpha;
      this.effFetchM += (targetFetchM - this.effFetchM) * envAlpha;
      this.effDepthM += (Math.max(3.5, geo.depth) - this.effDepthM) * envAlpha;
      this.effWindToRad = synopticToRad;

      const { targets, omegaP, alpha, gamma, stormBoost, omegaPS, propSwellTotalE } = this.computeTargetBinEnergies(
        this.effWindMs,
        synopticToRad,
        this.effFetchM,
        this.effDepthM,
        nextFocus
      );

      for (let i = 0; i < WAVE_COUNT; i++) {
        const bin = this.bins[i];
        const curE = this.binEnergy[i];
        const tgtE = targets[i];
        const isGrowing = tgtE > curE;

        const tauGrow = clamp(10.5 / Math.pow(bin.omega, 1.25), 2.8, 16.0);
        const tauDecay = clamp(24.0 / Math.pow(bin.omega, 1.20), 7.5, 44.0);
        const tau = isGrowing ? tauGrow : tauDecay;
        const a = 1 - Math.exp(-envDt / tau);
        this.binEnergy[i] = curE + (tgtE - curE) * a;
      }

      this.updateSpectrumChart(omegaP, alpha, gamma, stormBoost, waveScale, omegaPS, propSwellTotalE);
      this.updateComponentsFromEnergies(waveScale);
    }

    const focusMoved = Math.hypot(dFocus.x, dFocus.y, dFocus.z) > 1e-8;
    if (phaseDt > 1e-6 || focusMoved) {
      for (let i = 0; i < WAVE_COUNT; i++) {
        const c = this.components[i];
        let ph = this.localFocusPhases[i] - c.omega * phaseDt;
        if (focusMoved) {
          ph += c.k * PLANET_RADIUS * dot3(c.dir3D, dFocus);
        }
        ph = ph % TWO_PI;
        if (ph < 0) ph += TWO_PI;
        this.localFocusPhases[i] = ph;
        c.phase = ph;
      }
    }

    this.packGpuBuffers(simTimeSec);
  }

  /** Updates bimodal HUD energy density spectrum E(f) including BOTH wind-sea AND propagated groundswell! */
  private updateSpectrumChart(
    omegaP: number,
    alpha: number,
    gamma: number,
    stormBoost: number,
    waveScale: number,
    omegaPS = 0.72,
    propSwellTotalE = 0
  ): void {
    const calmDamp = smoothstep(0.5, 2.8, this.effWindMs);
    const scale2 = waveScale * waveScale * (0.04 + 0.96 * calmDamp) * (0.04 + 0.96 * calmDamp);
    const swellAmp = clamp(propSwellTotalE * 0.42, 0, 1.2) * waveScale * waveScale;
    for (let b = 0; b < this.specBins; b++) {
      const fHz = 0.04 + (b / (this.specBins - 1)) * 0.61;
      const w = TWO_PI * fHz;
      this.specFreqHz[b] = fHz;
      const sWind = this.jonswapDensity(w, omegaP, alpha, gamma, this.effDepthM) * stormBoost * stormBoost;
      const sSwell =
        swellAmp > 0.002
          ? swellAmp * Math.exp(-Math.pow((w - omegaPS) / 0.16, 2.0)) * 2.2
          : 0;
      this.specDensity[b] = (sWind * scale2 + sSwell) * TWO_PI;
    }
  }

  private updateComponentsFromEnergies(waveScale: number): void {
    const depthM = Math.max(3.5, this.effDepthM);
    const frame = getTangentFrame(this.focusDir);
    const shallowSteepBoost = 1.0 + 0.28 * smoothstep(26, 7, depthM) * smoothstep(1.5, 5.0, depthM);

    let m0Total = 0;
    let m0Swell = 0;
    let peakEnergy = -1;
    let peakOmega = 1.25;
    let vecWindE = 0, vecWindN = 0;
    let vecSwellE = 0, vecSwellN = 0;
    let totalSteepnessSum = 0;
    let totalSteepnessSq = 0;
    const windSteepBoost = 1.0 + 0.24 * smoothstep(8.0, 22.0, this.effWindMs);

    for (let i = 0; i < WAVE_COUNT; i++) {
      const bin = this.bins[i];
      const comp = this.components[i];
      const E = Math.max(0, this.binEnergy[i]);

      const amp = Math.sqrt(2.0 * E) * 0.96 * waveScale;
      const k = this.solveWavenumber(bin.omega, depthM);
      const cp = bin.omega / Math.max(0.004, k);

      // Physical Wave-Age Partitioning (c_p / (U10 * cos(delta_theta)) > 1.2 => Swell, else Wind-Sea!)
      const cosWindAlign = Math.cos(bin.azimuthToRad - this.effWindToRad);
      const isSwell = cosWindAlign <= 0.12 || cp > 1.2 * Math.max(1.2, this.effWindMs) * cosWindAlign;
      const dynKind: 0 | 1 = isSwell ? 1 : 0;

      m0Total += E;
      if (dynKind === 1) m0Swell += E;

      const dE = Math.sin(bin.azimuthToRad);
      const dN = Math.cos(bin.azimuthToRad);
      comp.dir3D = normalize3({
        x: frame.east.x * dE + frame.north.x * dN,
        y: frame.east.y * dE + frame.north.y * dN,
        z: frame.east.z * dE + frame.north.z * dN,
      });
      comp.k = k;
      comp.omega = bin.omega;
      comp.amplitude = amp;
      comp.kind = dynKind;

      // Fetch- & storm-aware trochoidal steepness Q (capped per component so no single wave loops!)
      const fetchMaturity = smoothstep(6000, 140000, this.effFetchM);
      const youngSteepScale = 1.10 - 0.18 * fetchMaturity;
      const rawQ = (dynKind === 0 ? 1.12 * windSteepBoost * youngSteepScale : 0.56) * shallowSteepBoost;
      const maxSingleQ = k * amp > 1e-4 ? 0.55 / (k * amp) : rawQ;
      const baseQ = Math.min(rawQ, maxSingleQ, 1.48);
      comp.steepness = baseQ;
      const kaq = k * amp * baseQ;
      totalSteepnessSum += kaq;
      totalSteepnessSq += kaq * kaq;

      if (dynKind === 0) {
        vecWindE += E * dE;
        vecWindN += E * dN;
      } else {
        vecSwellE += E * dE;
        vecSwellN += E * dN;
      }
      if (E > peakEnergy) {
        peakEnergy = E;
        peakOmega = bin.omega;
      }
    }

    // RMS-aware Gerstner budget: uncorrelated 48 spectral bins rarely align simultaneously;
    // capping RMS <= 0.48 & arithmetic sum <= 4.2 keeps sharp realistic crests & breaking Jacobians without loops!
    const rmsSteep = Math.sqrt(totalSteepnessSq);
    let scaleQ = 1.0;
    if (rmsSteep > 0.48) scaleQ = Math.min(scaleQ, 0.48 / rmsSteep);
    if (totalSteepnessSum > 4.2) scaleQ = Math.min(scaleQ, 4.2 / totalSteepnessSum);
    if (scaleQ < 1.0) {
      for (let i = 0; i < WAVE_COUNT; i++) this.components[i].steepness *= scaleQ;
    }

    const ampFactor = 0.96 * waveScale;
    const hs = 4.0 * Math.sqrt(Math.max(0, m0Total * ampFactor * ampFactor));
    const hsSwell = 4.0 * Math.sqrt(Math.max(0, m0Swell * ampFactor * ampFactor));
    const tp = TWO_PI / Math.max(0.45, peakOmega);
    const kp = this.solveWavenumber(peakOmega, depthM);
    const lp = TWO_PI / Math.max(0.005, kp);
    const cpPeak = peakOmega / Math.max(0.005, kp);
    const waveAge = clamp(cpPeak / Math.max(1.2, this.effWindMs), 0.25, 3.5);
    const meanSteepness = clamp(hs / Math.max(4.0, lp), 0.0, 0.14);

    const domToRad =
      Math.hypot(vecWindE, vecWindN) > 1e-6 ? Math.atan2(vecWindE, vecWindN) : this.effWindToRad;
    const swellToRad =
      Math.hypot(vecSwellE, vecSwellN) > 1e-6 ? Math.atan2(vecSwellE, vecSwellN) : domToRad;

    this.summary = {
      significantWaveHeightM: hs,
      peakPeriodS: tp,
      peakWavelengthM: lp,
      fetchNm: this.effFetchM / METERS_PER_NM,
      dominantWaveFromDeg: normalizeAngleDeg(domToRad * RAD2DEG + 180),
      swellFromDeg: normalizeAngleDeg(swellToRad * RAD2DEG + 180),
      swellHeightM: hsSwell,
      waveAge,
      meanSteepness,
      spectrumFreqHz: this.specFreqHz,
      spectrumDensity: this.specDensity,
    };
  }

  private packGpuBuffers(simTimeSec: number): void {
    for (let i = 0; i < WAVE_COUNT; i++) {
      const c = this.components[i];
      const b = i * 4;
      this.gpuWaveDataA[b + 0] = c.dir3D.x;
      this.gpuWaveDataA[b + 1] = c.dir3D.y;
      this.gpuWaveDataA[b + 2] = c.dir3D.z;
      this.gpuWaveDataA[b + 3] = c.k;

      this.gpuWaveDataB[b + 0] = c.amplitude;
      this.gpuWaveDataB[b + 1] = c.steepness;
      this.gpuWaveDataB[b + 2] = this.localFocusPhases[i];
      this.gpuWaveDataB[b + 3] = c.omega;
    }

    for (let i = 0; i < MAX_IMPULSES; i++) {
      const imp = this.impulses[i];
      const age = simTimeSec - imp.startTime;
      const b = i * 4;
      if (imp.active && age >= 0 && age < 15.0) {
        this.gpuImpulseA[b + 0] = imp.dir.x;
        this.gpuImpulseA[b + 1] = imp.dir.y;
        this.gpuImpulseA[b + 2] = imp.dir.z;
        this.gpuImpulseA[b + 3] = imp.strength;
        this.gpuImpulseB[b + 0] = age;
      } else {
        imp.active = false;
        this.gpuImpulseA[b + 3] = 0;
        this.gpuImpulseB[b + 0] = 999;
      }
    }
  }

  public sampleCurrentAtDir(dir: Vec3, simTimeSec: number): { vx: number; vz: number; vel3D: Vec3 } {
    const u = normalize3(dir);
    const geo = this.geography.sampleDir(u);
    if (geo.isLand) return { vx: 0, vz: 0, vel3D: { x: 0, y: 0, z: 0 } };

    const wind = this.windEngine.sampleWindAtDir(u, 10.0, simTimeSec);
    const hemiSign = u.y >= 0 ? 1 : -1;
    const ekmanAngle = wind.toRad + 25.0 * DEG2RAD * hemiSign;
    const depthFade = smoothstep(1.0, 12.0, geo.depth);
    const ekmanSpeed = wind.speedMs * 0.026 * depthFade;

    let vx = geo.baseCurrentX + Math.sin(ekmanAngle) * ekmanSpeed;
    let vz = geo.baseCurrentZ - Math.cos(ekmanAngle) * ekmanSpeed;

    // Add astronomical M2/S2 flood/ebb tidal streams!
    if (this.tidalCurrentProvider) {
      const tideCur = this.tidalCurrentProvider(u);
      vx += tideCur.vx;
      vz += tideCur.vz;
    }

    const frame = getTangentFrame(u);
    return {
      vx,
      vz,
      vel3D: {
        x: frame.east.x * vx + frame.south.x * vz,
        y: frame.east.y * vx + frame.south.y * vz,
        z: frame.east.z * vx + frame.south.z * vz,
      },
    };
  }

  /**
   * Exact 1:1 CPU evaluation of the spherical sea surface at unit direction `dir` on the mini-planet.
   */
  public sampleSurfaceAtDir(dir: Vec3, simTimeSec: number): SurfaceSample {
    const u = normalize3(dir);
    const geo = this.geography.sampleDir(u);
    const seaLevel = this.seaLevelM;
    // Dynamic water column depth accounts for live Astronomical Tides + Storm Surge!
    const depth = Math.max(0, -geo.elevation + seaLevel);

    const distFromFocus = Math.acos(clamp(dot3(u, this.focusDir), -1, 1));
    let regionalScale = 1.0;
    if (distFromFocus > 0.04) {
      const localW = this.windEngine.sampleWindAtDir(u, 10.0, simTimeSec);
      const ratio = clamp(localW.speedMs / Math.max(this.effWindMs, 1.5), 0.14, 2.2);
      const blend = smoothstep(0.04, 0.20, distFromFocus);
      regionalScale = 1.0 + (ratio - 1.0) * blend;
    }
    // Keep energetic shoaling waves pushing closer to the beach instead of dying 18m offshore!
    const shoreDamp = smoothstep(0.05, 8.5, depth) * regionalScale;

    const duX = u.x - this.focusDir.x;
    const duY = u.y - this.focusDir.y;
    const duZ = u.z - this.focusDir.z;

    let dispH = 0;
    let dispTX = 0;
    let dispTY = 0;
    let dispTZ = 0;

    let orbUp = 0;
    let orbTX = 0;
    let orbTY = 0;
    let orbTZ = 0;

    let stokesX = 0;
    let stokesY = 0;
    let stokesZ = 0;

    let slopeX = 0;
    let slopeY = 0;
    let slopeZ = 0;
    let compression = 0;

    const refractBlend = smoothstep(42.0, 3.0, depth) * 0.78;
    const frameU = getTangentFrame(u);
    let shoreNX = 0, shoreNY = 0, shoreNZ = 0;
    if (refractBlend > 0.01) {
      const { nE, nS } = this.geography.sampleCoastNormalLocal(u);
      shoreNX = frameU.east.x * nE + frameU.south.x * nS;
      shoreNY = frameU.east.y * nE + frameU.south.y * nS;
      shoreNZ = frameU.east.z * nE + frameU.south.z * nS;
    }

    // Local coastal lee sheltering: offshore winds blowing from land onto water create a calm fetch-limited lee band!
    const localWindHere = this.windEngine.sampleWindAtDir(u, 10.0, simTimeSec);
    const wTanE = Math.sin(localWindHere.toRad);
    const wTanN = Math.cos(localWindHere.toRad);
    const wTanX = frameU.east.x * wTanE + frameU.north.x * wTanN;
    const wTanY = frameU.east.y * wTanE + frameU.north.y * wTanN;
    const wTanZ = frameU.east.z * wTanE + frameU.north.z * wTanN;
    let coastalLeeFactor = 1.0;
    if (refractBlend > 0.01 && geo.coastSdf < 0 && geo.coastSdf > -220.0) {
      // shoreN points from water toward land; offshore wind points opposite (-shoreN · wTan > 0)
      const offshoreAlign = clamp(-(shoreNX * wTanX + shoreNY * wTanY + shoreNZ * wTanZ), 0, 1);
      const nearCoastBand = smoothstep(-220.0, -6.0, geo.coastSdf);
      coastalLeeFactor = 1.0 - offshoreAlign * nearCoastBand * 0.58;
    }
    const localWindMsHere = localWindHere.speedMs;

    // Wave-Current Interaction ("Wind Against Tide") including Tidal + Outflow + Ekman currents!
    const cur = this.sampleCurrentAtDir(u, simTimeSec);
    const cur3X = cur.vel3D.x;
    const cur3Y = cur.vel3D.y;
    const cur3Z = cur.vel3D.z;

    // Green's Law Shoaling (Ks = sqrt(cg0/cg)) & Miche/McCowan Breaker Depth Envelope
    const hsRef = Math.max(0.12, this.summary.significantWaveHeightM);
    const dSafe = Math.max(0.35, depth);
    const breakerCap = depth < hsRef * 1.6 ? clamp((0.78 * dSafe) / Math.max(hsRef * 0.85, 0.25), 0.12, 1.0) : 1.0;

    for (let i = 0; i < WAVE_COUNT; i++) {
      const b = i * 4;
      const dx = this.gpuWaveDataA[b + 0];
      const dy = this.gpuWaveDataA[b + 1];
      const dz = this.gpuWaveDataA[b + 2];
      const kBase = this.gpuWaveDataA[b + 3];

      let amp = this.gpuWaveDataB[b + 0] * shoreDamp * coastalLeeFactor;
      if (amp < 1e-5) continue;
      let Q = this.gpuWaveDataB[b + 1];
      const focusPhase = this.gpuWaveDataB[b + 2];
      const omega = this.gpuWaveDataB[b + 3];

      // Green's Law Shoaling amplification Ks = sqrt(cg0/cg) before breaking, then Miche/McCowan dissipation
      const kd = kBase * dSafe;
      let ks = 1.0;
      if (kd < 2.8) {
        const th = Math.tanh(Math.max(0.18, kd));
        const sinh2 = Math.sinh(Math.min(10.0, 2.0 * Math.max(0.18, kd)));
        const nFactor = 0.5 * (1.0 + (2.0 * Math.max(0.18, kd)) / Math.max(0.36, sinh2));
        // cg / cg0 = th * 2 * nFactor; Ks = 1 / sqrt(2 * nFactor * th)
        ks = clamp(1.0 / Math.sqrt(Math.max(0.45, 2.0 * nFactor * th)), 0.92, 1.34);
      }
      amp *= ks * breakerCap;

      const dDotU = dx * u.x + dy * u.y + dz * u.z;
      let tx = dx - dDotU * u.x;
      let ty = dy - dDotU * u.y;
      let tz = dz - dDotU * u.z;
      const tLen = Math.hypot(tx, ty, tz);
      if (tLen < 0.08) continue;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;

      // Doppler Wave-Current Interaction: opposing current contracts wavelength (kEff > kBase) & steepens wave!
      let k = kBase;
      const oppCurrent = -(tx * cur3X + ty * cur3Y + tz * cur3Z);
      if (Math.abs(oppCurrent) > 0.03) {
        const cgEst = Math.max(1.8, (0.5 * omega) / Math.max(0.01, kBase));
        const dopplerRatio = clamp(1.0 + oppCurrent / cgEst, 0.78, 1.42);
        k = kBase * dopplerRatio;
        amp *= clamp(1.0 + oppCurrent * 0.42, 0.78, 1.48);
        Q *= clamp(1.0 + oppCurrent * 0.65, 0.72, 1.52);
      }

      // Prevent steep Gerstner horizontal loops from self-intersecting in shallow shoaling water (matches GPU 1:1)
      Q *= 0.42 + 0.58 * smoothstep(0.6, 6.5, depth);

      // WKB Snell's Law coastal refraction
      let refractPhaseShift = 0;
      if (refractBlend > 0.01) {
        const alignShore = tx * shoreNX + ty * shoreNY + tz * shoreNZ;
        amp *= 0.35 + 0.65 * smoothstep(-0.45, 0.35, alignShore);
        if (geo.coastSdf < 0 && geo.coastSdf > -120.0 && alignShore > 0.0) {
          const sNorm = clamp(-geo.coastSdf / 120.0, 0.0, 1.0);
          const refractDist = 18.0 * (1.0 - sNorm) * (1.0 - sNorm);
          const longWaveRefract = clamp(0.18 / Math.max(k, 0.03), 0.35, 1.85);
          refractPhaseShift = k * refractDist * longWaveRefract * smoothstep(0.0, 0.38, alignShore);
        }
        tx = tx * (1 - refractBlend) + shoreNX * refractBlend;
        ty = ty * (1 - refractBlend) + shoreNY * refractBlend;
        tz = tz * (1 - refractBlend) + shoreNZ * refractBlend;
        const rLen = Math.hypot(tx, ty, tz);
        if (rLen > 0.05) {
          tx /= rLen;
          ty /= rLen;
          tz /= rLen;
        }
      }

      const theta = k * PLANET_RADIUS * (dx * duX + dy * duY + dz * duZ) + focusPhase + refractPhaseShift;
      const s = Math.sin(theta);
      const c = Math.cos(theta);

      // Physical Nonlinear Wave Shaping (Stokes 2nd-order in deep water -> Ruessink 2012 Ursell Cnoidal & Forward Pitch in shallows!)
      const kdNL = Math.max(0.18, k * dSafe);
      const ursell = (0.75 * amp * k) / (kdNL * kdNL * kdNL);
      const shallowB =
        ursell > 0.08
          ? (0.28 / (1.0 + Math.exp((-0.38 - Math.log10(ursell)) / 0.62))) * smoothstep(26.0, 1.8, dSafe)
          : 0.0;
      const psi =
        shallowB > 0.004
          ? (Math.PI * 0.5) * (1.0 - Math.tanh(0.815 / Math.pow(Math.max(ursell, 0.05), 0.672)))
          : 0.0;
      const stokesSkew = clamp(0.36 * k * amp, 0, 0.18);
      const windPush =
        clamp(0.14 * k * amp * smoothstep(5.0, 18.0, localWindMsHere) * Math.max(0, tx * wTanX + ty * wTanY + tz * wTanZ), 0, 0.12);

      const cos2 = 2.0 * c * c - 1.0;
      const sin2 = 2.0 * s * c;
      const harmSkew = stokesSkew + shallowB * Math.cos(psi);
      const harmAsym = windPush + shallowB * Math.sin(psi);
      const nlH = amp * (harmSkew * cos2 + harmAsym * sin2);
      const nlSlopeFactor = 2.0 * (harmSkew * sin2 - harmAsym * cos2);

      // Local shallow-water wavenumber slope contraction (waves steepen as c = sqrt(g*d) slows near shore!)
      const kSlope = k * clamp(1.0 / Math.sqrt(Math.tanh(kdNL)), 1.0, 1.65);

      const qa = Q * amp;
      dispH += amp * c + nlH;
      dispTX -= tx * qa * s;
      dispTY -= ty * qa * s;
      dispTZ -= tz * qa * s;

      // Exact Finite-Depth Linear + 2nd-Harmonic Wave Orbital Velocity: u_h = A*omega*coth(k*d)*cos(theta), u_z = d(eta)/dt
      const kdEff = Math.max(0.24, k * dSafe);
      const cothKd = kdEff > 4.0 ? 1.0 : clamp(1.0 / Math.tanh(kdEff), 1.0, 3.2);
      const orbH = amp * omega * cothKd * c;
      orbUp += amp * omega * (s + nlSlopeFactor * 0.5);
      orbTX += tx * orbH;
      orbTY += ty * orbH;
      orbTZ += tz * orbH;

      // Explicit Surface Stokes Drift: u_S = omega * k * A^2 * cosh(2kd) / (2 sinh^2(kd))
      // Deep water limit (kd > 3): cosh(2kd)/(2 sinh^2(kd)) -> 1.0
      let stokesDepthMul = 1.0;
      if (kdEff < 3.0) {
        const sh = Math.sinh(kdEff);
        stokesDepthMul = clamp(Math.cosh(2.0 * kdEff) / Math.max(0.12, 2.0 * sh * sh), 1.0, 3.8);
      }
      const stokesMag = omega * k * amp * amp * stokesDepthMul;
      stokesX += tx * stokesMag;
      stokesY += ty * stokesMag;
      stokesZ += tz * stokesMag;

      const comp = kSlope * qa * c + 1.15 * kSlope * nlH;
      const trochoidSlope = (kSlope * amp * (s + nlSlopeFactor)) / Math.max(0.42, 1.0 - comp);
      slopeX += tx * trochoidSlope;
      slopeY += ty * trochoidSlope;
      slopeZ += tz * trochoidSlope;
      compression += comp;
    }

    // Shoaling Surf Bore & Rhythmic Beach Swash Run-Up (matches oceanShader.ts constant-omega dispersion -> ZERO phase-folding spikes!)
    // Real shoaling waves conserve angular frequency omega; spatially varying omega(depth)*simTimeSec causes Nyquist aliasing at late times.
    if (refractBlend > 0.02 && geo.coastSdf > -110.0 && geo.coastSdf < 18.0) {
      const surfZone = smoothstep(-110.0, -18.0, geo.coastSdf) * (1.0 - smoothstep(-2.0, 16.0, geo.coastSdf));
      const shallowCap = 0.22 + 0.78 * smoothstep(0.0, 4.5, depth);
      const surfAmp = clamp(0.09 + this.summary.significantWaveHeightM * 0.14, 0.08, 0.54) * surfZone * shallowCap;
      const kSurf = 0.115;
      const omegaSurf = 1.08;
      // Time-independent shoaling wavenumber compression (waves smoothly bunch closer near beach without ever folding!)
      const distFromShore = Math.max(0.0, -geo.coastSdf);
      const shoalCoord = distFromShore + 2.4 * Math.sqrt(distFromShore + 1.0);
      const surfPhase = kSurf * shoalCoord + omegaSurf * simTimeSec;
      const swashEnv = 0.76 + 0.24 * Math.sin(simTimeSec * 0.29 + u.x * 14.0 + u.z * 14.0);
      const sS = Math.sin(surfPhase);
      const cS = Math.cos(surfPhase);
      const boreH = (cS + 0.14 * Math.cos(2.0 * surfPhase - 0.45)) * 0.88;
      dispH += surfAmp * boreH * swashEnv;
      orbUp -= surfAmp * omegaSurf * sS * swashEnv;
      slopeX -= shoreNX * kSurf * surfAmp * sS * swashEnv;
      slopeY -= shoreNY * kSurf * surfAmp * sS * swashEnv;
      slopeZ -= shoreNZ * kSurf * surfAmp * sS * swashEnv;
      compression += kSurf * surfAmp * 0.48 * cS * swashEnv;
    }

    let impHeightSum = 0;
    let impActiveEnergy = 0;
    let impActiveCount = 0;
    for (let i = 0; i < MAX_IMPULSES; i++) {
      const b = i * 4;
      const str = this.gpuImpulseA[b + 3];
      if (str <= 0.001) continue;
      const ix = this.gpuImpulseA[b + 0];
      const iy = this.gpuImpulseA[b + 1];
      const iz = this.gpuImpulseA[b + 2];
      const age = this.gpuImpulseB[b + 0];

      const cosAng = clamp(u.x * ix + u.y * iy + u.z * iz, -1, 1);
      const r = PLANET_RADIUS * Math.acos(cosAng);
      const ringRadius = age * 7.2;
      const bandWidth = 4.2 + age * 1.4;
      const diff = r - ringRadius;
      const env = Math.exp(-(diff * diff) / (bandWidth * bandWidth)) * Math.exp(-age * 0.28) / (1.0 + r * 0.045);
      if (env < 0.002) continue;

      const kRing = 0.72;
      const ph = kRing * diff;
      const hThis = str * env * Math.cos(ph);
      impHeightSum += hThis;
      impActiveEnergy += Math.abs(hThis);
      impActiveCount++;
      dispH += hThis;
      orbUp += str * env * kRing * 7.2 * Math.sin(ph);

      let rx = u.x - cosAng * ix;
      let ry = u.y - cosAng * iy;
      let rz = u.z - cosAng * iz;
      const rLen = Math.hypot(rx, ry, rz);
      if (rLen > 1e-4) {
        rx /= rLen;
        ry /= rLen;
        rz /= rLen;
        const dhdr = str * env * (-kRing * Math.sin(ph) - (2 * diff / (bandWidth * bandWidth)) * Math.cos(ph));
        slopeX -= rx * dhdr;
        slopeY -= ry * dhdr;
        slopeZ -= rz * dhdr;
      }
    }
    // Nonlinear clapotis crest boost when 2+ ripple rings constructively collide at the same spot!
    if (impActiveCount >= 2 && impHeightSum > 0.12) {
      const clapotisBoost = Math.min(0.45, impHeightSum * impActiveEnergy * 0.42);
      dispH += clapotisBoost;
      orbUp += clapotisBoost * 2.5;
    }

    // Iribarren Surf-Similarity Number xi = tan(beta) / sqrt(H0 / L0) + McCowan H/d > 0.78 Breaking Criterion!
    // Spilling (xi < 0.5): gentle foamy crest; Plunging (0.5 <= xi < 3.3): hollow curling tube; Surging (xi >= 3.3): steep cliff wash
    const beachSlope = geo.coastSdf < 0 ? clamp(depth / Math.max(8.0, -geo.coastSdf), 0.015, 0.35) : 0.04;
    const steepness0 = clamp(this.summary.significantWaveHeightM / Math.max(8.0, this.summary.peakWavelengthM), 0.005, 0.14);
    const iribarrenNumber = beachSlope / Math.sqrt(steepness0);

    let plungeFoam = 0;
    if (depth > 0.55 && depth < 15.0 && dispH > 0.10) {
      const depthEnv = smoothstep(0.55, 2.5, depth) * (1.0 - smoothstep(8.5, 14.5, depth));
      const crestEnv = smoothstep(0.10, 0.38, dispH);
      const hOverD = (2.0 * dispH) / Math.max(depth, 0.85);
      const breakRatio = smoothstep(0.68, 1.05, hOverD) * depthEnv * crestEnv;
      if (breakRatio > 0.01) {
        // Plunging breakers (xi in 0.5..3.3) curl forward sharply; spilling (xi < 0.5) tumble softly
        const plungeFactor = smoothstep(0.28, 0.85, iribarrenNumber) * (1.0 - 0.55 * smoothstep(2.8, 4.2, iribarrenNumber));
        const curlPush = breakRatio * (0.45 + 0.75 * plungeFactor) * Math.min(dispH * 0.26, 0.38);
        dispTX += shoreNX * curlPush;
        dispTY += shoreNY * curlPush;
        dispTZ += shoreNZ * curlPush;
        slopeX += shoreNX * (breakRatio * (0.24 + 0.18 * plungeFactor));
        slopeY += shoreNY * (breakRatio * (0.24 + 0.18 * plungeFactor));
        slopeZ += shoreNZ * (breakRatio * (0.24 + 0.18 * plungeFactor));
        compression += breakRatio * 0.42;
        plungeFoam = breakRatio;
      }
    }

    const normal = normalize3({
      x: u.x + slopeX,
      y: u.y + slopeY,
      z: u.z + slopeZ,
    });

    const totalHeight = seaLevel + dispH;
    const R = PLANET_RADIUS + totalHeight;
    const worldPos: Vec3 = {
      x: u.x * R + dispTX,
      y: u.y * R + dispTY,
      z: u.z * R + dispTZ,
    };

    const orbitalVel: Vec3 = {
      x: u.x * orbUp + orbTX,
      y: u.y * orbUp + orbTY,
      z: u.z * orbUp + orbTZ,
    };

    // Cap Stokes drift physically (max ~0.85 m/s in hurricane seas)
    const stokesLen = Math.hypot(stokesX, stokesY, stokesZ);
    const stokesCap = stokesLen > 0.85 ? 0.85 / stokesLen : 1.0;
    const stokesDrift3D: Vec3 = {
      x: stokesX * stokesCap,
      y: stokesY * stokesCap,
      z: stokesZ * stokesCap,
    };

    const jacobian = clamp(1.0 - compression, 0.08, 2.0);
    const foam = clamp(Math.max(smoothstep(0.84, 0.34, jacobian), plungeFoam), 0, 1);

    return {
      height: totalHeight,
      worldPos,
      normal,
      orbitalVel,
      orbitalUp: orbUp,
      jacobian,
      foam,
      depth,
      currentX: cur.vx,
      currentZ: cur.vz,
      current3D: cur.vel3D,
      stokesDrift3D,
      iribarrenNumber,
    };
  }
}
