import { BalticGeography } from './balticGeography';
import { PlanetaryPressureField } from './pressureField';
import { PlanetaryTemperatureField } from './temperatureField';
import { Vec3, WindSample } from './types';
import { clamp, fbm2D, normalizeAngleDeg, smoothstep } from './noise';
import { PLANET_RADIUS, getTangentFrame, normalize3 } from './planetMath';

const KNOTS_TO_MS = 0.514444;
const MS_TO_KNOTS = 1 / KNOTS_TO_MS;
const DEG2RAD = Math.PI / 180;

const BEAUFORT_THRESHOLDS_KTS = [1, 4, 7, 11, 17, 22, 28, 34, 41, 48, 56, 64];
const BEAUFORT_LABELS = [
  'Calm',
  'Light Air',
  'Light Breeze',
  'Gentle Breeze',
  'Moderate Breeze',
  'Fresh Breeze',
  'Strong Breeze',
  'Near Gale',
  'Gale',
  'Strong Gale',
  'Storm',
  'Violent Storm',
  'Hurricane Force',
];

export function classifyBeaufort(knots: number): { force: number; label: string } {
  for (let i = 0; i < BEAUFORT_THRESHOLDS_KTS.length; i++) {
    if (knots < BEAUFORT_THRESHOLDS_KTS[i]) {
      return { force: i, label: BEAUFORT_LABELS[i] };
    }
  }
  return { force: 12, label: BEAUFORT_LABELS[12] };
}

function busingerDyerPsiM(zeta: number): number {
  if (zeta > 0) {
    // Stable boundary layer (Businger 1971 / Dyer 1974): steeper vertical wind shear
    return -4.7 * Math.min(zeta, 1.5);
  }
  if (zeta < 0) {
    // Unstable convective boundary layer: flatter well-mixed profile
    const x = Math.pow(1.0 - 16.0 * Math.max(zeta, -2.0), 0.25);
    return (
      2.0 * Math.log(0.5 * (1.0 + x)) +
      Math.log(0.5 * (1.0 + x * x)) -
      2.0 * Math.atan(x) +
      Math.PI * 0.5
    );
  }
  return 0.0;
}

export interface TopographicWindMod {
  /** Upwind terrain lee shelter factor [0.24..1.0] (deeper behind tall cliffs than flat dunes) */
  leeFactor: number;
  /** Strait Venturi funneling & headland acceleration multiplier [1.0..1.32] */
  venturiBoost: number;
  /** Coastal headland deflection & leeward eddy wind shift in radians */
  topoShiftRad: number;
}

/**
 * Physically structured Spherical Marine Wind Engine:
 * - Localized Cyclones ('L'), Cold/Warm Fronts, Calm Highs ('H') with latitude-true Coriolis + land/ocean friction
 * - Leading Rain-Squall Gust Fronts & 360° radially divergent convective microburst outflows (active even in 0 kt!)
 * - Full Monin-Obukhov Similarity vertical wind profile psi_m(z/L) + Wave-Age Charnock roughness z0
 * - Ekman directional wind veering/backing with altitude (feeds 3D sail twist aerodynamics!)
 * - Local-wind-advected gust cells, temperature-driven sea/land breezes, and elevation-aware coastal
 *   lee shadows, Strait Venturi funneling, and headland/cape acceleration.
 */
export class WindEngine {
  private geography: BalticGeography;
  public readonly pressure: PlanetaryPressureField;
  private temperature?: PlanetaryTemperatureField;

  public baseSpeedKnots = 18;
  public baseFromDeg = 245;
  public dynamicWeather = true;
  public localizedWeather = true;
  public cloudCover = 0.44;
  public dayOfYear = 172;
  public sunDir: Vec3 = { x: 0.4, y: 0.5, z: 0.7 };

  public currentSynopticFromDeg = 245;
  private synopticShiftDeg = 0;
  private synopticSpeedFactor = 1.0;

  // Two-way wave-to-wind feedback (wave-age Charnock aerodynamic roughness z0 = alpha_C(cp/u*) * u*^2 / g)
  private seaWaveAge = 0.95;
  private seaSteepness = 0.03;

  constructor(
    geography: BalticGeography,
    pressure: PlanetaryPressureField,
    temperature?: PlanetaryTemperatureField
  ) {
    this.geography = geography;
    this.pressure = pressure;
    this.temperature = temperature;
  }

  public attachTemperatureField(temperature: PlanetaryTemperatureField): void {
    this.temperature = temperature;
  }

  /** Receives live peak wave age (c_p / U10) & steepness (Hs / Lp) from OceanWaveEngine for Charnock roughness */
  public setSeaStateFeedback(waveAge: number, meanSteepness: number): void {
    if (Number.isFinite(waveAge)) this.seaWaveAge = clamp(waveAge, 0.25, 3.5);
    if (Number.isFinite(meanSteepness)) this.seaSteepness = clamp(meanSteepness, 0.0, 0.14);
  }

  public update(
    simTimeSec: number,
    baseSpeedKnots: number,
    baseFromDeg: number,
    dynamicWeather: boolean,
    localizedWeather: boolean,
    sunDir: Vec3,
    cloudCover = 0.44,
    dayOfYear = 172
  ): void {
    this.baseSpeedKnots = baseSpeedKnots;
    this.baseFromDeg = normalizeAngleDeg(baseFromDeg);
    this.dynamicWeather = dynamicWeather;
    this.localizedWeather = localizedWeather;
    this.sunDir = sunDir;
    this.cloudCover = cloudCover;
    this.dayOfYear = dayOfYear;

    if (dynamicWeather) {
      const storminess =
        clamp((baseSpeedKnots - 14) / 28, 0, 1) * 0.65 + clamp(cloudCover - 0.35, 0, 0.65) * 0.35;

      const slowWave = fbm2D(simTimeSec * 0.014 + 2.3, 1.7, 3);
      const medSquall = fbm2D(simTimeSec * 0.055 + 9.1, -4.2, 3);
      const sharpLurch = fbm2D(simTimeSec * 0.16 - 5.4, 8.6, 2);

      this.synopticShiftDeg =
        slowWave * (8 + storminess * 18) +
        medSquall * (5 + storminess * 14) +
        sharpLurch * (2 + storminess * 9);

      const speedNoiseSlow = fbm2D(simTimeSec * 0.024 - 12.1, 3.3, 3);
      const speedNoiseGust = fbm2D(simTimeSec * 0.095 + 4.7, -7.8, 2);
      const gustSpan = 0.12 + storminess * 0.24;
      this.synopticSpeedFactor = clamp(
        1.0 + speedNoiseSlow * gustSpan + speedNoiseGust * gustSpan * 0.7,
        0.52,
        1.56
      );
    } else {
      this.synopticShiftDeg = 0;
      this.synopticSpeedFactor = 1.0;
    }

    this.currentSynopticFromDeg = normalizeAngleDeg(this.baseFromDeg + this.synopticShiftDeg);
  }

  /**
   * Elevation-aware coastal topographic wind modifier:
   * - Upwind terrain height scales lee shadow depth & reach (cliffs/mountains > flat dunes)
   * - Bilateral cross-wind land flanks produce Strait Venturi funnel acceleration (+up to 28%)
   * - Unilateral land flank produces Headland/Cape corner acceleration (+up to 14%) & coastal deflection
   * - Leeward wake adds subtle terrain-steered eddy shift.
   */
  public computeTopographicWindMod(dir: Vec3, windFromRad: number): TopographicWindMod {
    const frame = getTangentFrame(dir);
    const upE = Math.sin(windFromRad);
    const upN = Math.cos(windFromRad);
    const tx = frame.east.x * upE + frame.north.x * upN;
    const ty = frame.east.y * upE + frame.north.y * upN;
    const tz = frame.east.z * upE + frame.north.z * upN;

    // 1. Upwind elevation-aware lee shadow probes
    let shelter = 0;
    const probes = [
      { dist: 38, weight: 0.74 },
      { dist: 95, weight: 0.50 },
      { dist: 210, weight: 0.28 },
      { dist: 360, weight: 0.14 },
    ];
    for (let i = 0; i < probes.length; i++) {
      const p = probes[i];
      const ang = p.dist / PLANET_RADIUS;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const samplePos = normalize3({
        x: dir.x * ca + tx * sa,
        y: dir.y * ca + ty * sa,
        z: dir.z * ca + tz * sa,
      });
      const geo = this.geography.sampleDir(samplePos);
      if (geo.coastSdf > 0) {
        const elev = Math.max(0, geo.elevation);
        // Tall cliffs/mountains (elev >= 100m) cast much deeper & longer shadows than low flat coasts!
        const elevMult = clamp(0.45 + smoothstep(0, 110, elev) * 0.85, 0.45, 1.30);
        const sVal = p.weight * smoothstep(0, 65, geo.coastSdf + 18) * elevMult;
        if (sVal > shelter) shelter = sVal;
      }
    }
    const leeFactor = clamp(1.0 - shelter, 0.24, 1.0);

    // 2. Cross-wind flank probes (port & starboard perpendicular to flow) for Strait Venturi & Headland boost
    // Right-hand perpendicular vector (+90° from upwind): rE = cos(windFromRad), rN = -sin(windFromRad)
    const rE = Math.cos(windFromRad);
    const rN = -Math.sin(windFromRad);
    const rx = frame.east.x * rE + frame.north.x * rN;
    const ry = frame.east.y * rE + frame.north.y * rN;
    const rz = frame.east.z * rE + frame.north.z * rN;

    let stbdLand = 0;
    let portLand = 0;
    const flankDists = [55, 130];
    const flankWeights = [0.70, 0.45];
    for (let i = 0; i < flankDists.length; i++) {
      const ang = flankDists[i] / PLANET_RADIUS;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const w = flankWeights[i];

      const pStbd = normalize3({
        x: dir.x * ca + rx * sa,
        y: dir.y * ca + ry * sa,
        z: dir.z * ca + rz * sa,
      });
      const gS = this.geography.sampleDir(pStbd);
      if (gS.coastSdf > 0) {
        const hW = 0.58 + 0.42 * smoothstep(0, 90, Math.max(0, gS.elevation));
        stbdLand = Math.max(stbdLand, w * smoothstep(0, 55, gS.coastSdf + 12) * hW);
      }

      const pPort = normalize3({
        x: dir.x * ca - rx * sa,
        y: dir.y * ca - ry * sa,
        z: dir.z * ca - rz * sa,
      });
      const gP = this.geography.sampleDir(pPort);
      if (gP.coastSdf > 0) {
        const hW = 0.58 + 0.42 * smoothstep(0, 90, Math.max(0, gP.elevation));
        portLand = Math.max(portLand, w * smoothstep(0, 55, gP.coastSdf + 12) * hW);
      }
    }

    // Strait Venturi funneling (land on BOTH flanks squeezes & accelerates flow!)
    const straitSqueeze = Math.min(portLand, stbdLand);
    // Headland / Cape acceleration (land on ONE flank, open sea on the other)
    const asymmetry = Math.abs(stbdLand - portLand);
    const headlandBoost = 0.15 * asymmetry * (1.0 - straitSqueeze);
    // Only boost over open/coastal water (attenuate boost if deeply sheltered behind an upwind cliff)
    const openWaterGate = smoothstep(0.35, 0.85, leeFactor);
    const venturiBoost = clamp(1.0 + (0.30 * straitSqueeze + headlandBoost) * openWaterGate, 1.0, 1.32);

    // Coastal deflection away from unilateral headland + leeward eddy shift behind upwind terrain
    const flankDiff = stbdLand - portLand;
    const headlandShift = flankDiff * 0.13 * openWaterGate;
    const eddyShift = flankDiff * shelter * 0.18;
    const topoShiftRad = clamp(headlandShift + eddyShift, -0.26, 0.26);

    return { leeFactor, venturiBoost, topoShiftRad };
  }

  public computeLeeFactor(dir: Vec3, windFromRad: number): number {
    return this.computeTopographicWindMod(dir, windFromRad).leeFactor;
  }

  /**
   * Sample true 3D marine wind at any point on the miniature planet, including:
   * - Synoptic pressure gradient + latitude-true Coriolis + land/ocean friction
   * - Leading rain-squall downdraft gusts, 20-30° wind veer & 360° convective microburst outflow (active at 0 kt!)
   * - Full Monin-Obukhov Similarity vertical profile psi_m(z/L) + Wave-Age Charnock roughness z0
   * - Ekman directional wind veering/backing with altitude z
   * - Local-wind-advected gust cells & elevation-aware lee/Venturi/headland topography
   * - Temperature-driven coastal sea-breeze / land-breeze fronts
   */
  public sampleWindAtDir(dir: Vec3, altitudeM: number, simTimeSec: number): WindSample {
    const u = normalize3(dir);
    const frame = getTangentFrame(u);

    const meanFromDeg = this.currentSynopticFromDeg;
    const meanFromRad = meanFromDeg * DEG2RAD;
    const meanToRad = meanFromRad + Math.PI;

    let vE = 0;
    let vS = 0;
    let localStorminess = 0;
    let squallVeerRad = 0;
    let downdraftMs = 0;
    let microburstE = 0;
    let microburstS = 0;

    const pSample = this.pressure.sampleAtDir(
      u,
      this.sunDir,
      simTimeSec,
      0,
      this.cloudCover,
      this.localizedWeather
    );

    if (this.localizedWeather) {
      const vigor = clamp(0.65 + (this.baseSpeedKnots / 18.0) * 0.35, 0.55, 1.50);
      vE = pSample.windEastMs * vigor;
      vS = pSample.windSouthMs * vigor;

      const pSpeed = Math.hypot(vE, vS);
      const highCalmDamp = smoothstep(1024, 1014, pSample.pressureHpa);
      const driftMs = Math.min(2.6, this.baseSpeedKnots * KNOTS_TO_MS * 0.14) * highCalmDamp;
      vE += Math.sin(meanToRad) * driftMs;
      vS += -Math.cos(meanToRad) * driftMs;

      squallVeerRad = pSample.gustFrontVeerRad;
      downdraftMs = pSample.downdraftGustMs;
      microburstE = pSample.downdraftOutflowE;
      microburstS = pSample.downdraftOutflowS;
      localStorminess =
        clamp((pSpeed - 7.5) / 14.0, 0, 1) * 0.72 +
        pSample.coldFrontStrength * 0.45 +
        pSample.squallIntensity * 0.32;
    } else {
      const userMs = Math.max(0, this.baseSpeedKnots * KNOTS_TO_MS * this.synopticSpeedFactor);
      vE = Math.sin(meanToRad) * userMs;
      vS = -Math.cos(meanToRad) * userMs;
      microburstE = pSample.downdraftOutflowE;
      microburstS = pSample.downdraftOutflowS;
      localStorminess = clamp((this.baseSpeedKnots - 14) / 28, 0, 1);
    }

    // Air-Sea Thermal Stability & Temperature-Driven Sea-Breeze Fronts
    let stabilityWind = 1.0;
    let stabilityGust = 1.0;
    let airSeaDeltaC = 0.0;
    let thermalBreezeE = 0;
    let thermalBreezeS = 0;
    if (this.temperature) {
      const th = this.temperature.sampleAtDir(
        u,
        this.dayOfYear,
        this.sunDir,
        pSample,
        simTimeSec,
        this.pressure,
        this.localizedWeather
      );
      airSeaDeltaC = th.airSeaDeltaC;
      if (this.dynamicWeather) {
        stabilityWind = th.stabilityWindFactor;
        stabilityGust = th.stabilityGustFactor;
        thermalBreezeE = th.seaBreezeE;
        thermalBreezeS = th.seaBreezeS;
      }
    }

    // 1. Frontal rain-squall along-flow boost (excluding convective cell radial outflow to avoid double-counting)
    const microburstMag = Math.hypot(microburstE, microburstS);
    const frontalDowndraft = Math.max(0, downdraftMs - microburstMag * 0.75);
    const preMag = Math.hypot(vE, vS);
    if (frontalDowndraft > 0.1 && preMag > 0.2) {
      const boost = (preMag + frontalDowndraft) / preMag;
      vE *= boost;
      vS *= boost;
    }

    // 2. Radially divergent 360° convective microburst outflow (works vectorially EVEN in 0 kt ambient wind!)
    vE += microburstE;
    vS += microburstS;

    const baseSpeedMs = Math.hypot(vE, vS);
    const storminess = clamp(localStorminess + clamp(microburstMag * 0.08, 0, 0.45), 0, 1.15);

    // Local-wind-advected mesoscale gust cells & turbulent direction shifts
    // Advects along the LIVE 3D wind vector (instead of a hardcoded global direction!)
    let gustFactor = 1.0;
    let localShiftRad = squallVeerRad;
    if (baseSpeedMs > 0.25) {
      const invSpd = 1.0 / baseSpeedMs;
      const wDirX = (frame.east.x * vE + frame.south.x * vS) * invSpd;
      const wDirY = (frame.east.y * vE + frame.south.y * vS) * invSpd;
      const wDirZ = (frame.east.z * vE + frame.south.z * vS) * invSpd;
      const adv = simTimeSec * 0.0022 * clamp(baseSpeedMs, 2.0, 26.0);
      const gx = u.x * 8.5 - wDirX * adv;
      const gy = u.y * 8.5 - wDirY * adv;
      const gz = u.z * 8.5 - wDirZ * adv;

      const gustNoise = fbm2D(gx + gy * 0.7 + 3.1, gz - gy * 0.6 - 5.2, 3);
      const shiftNoise = fbm2D(gz * 0.85 - 11.4, gx * 0.85 + gy * 0.9 + 7.2, 3);
      const microTurb = fbm2D(gx * 2.4 + simTimeSec * 0.11, gz * 2.4 - simTimeSec * 0.08, 2);

      const gustAmp = ((this.dynamicWeather ? 0.20 : 0.06) + storminess * 0.24) * stabilityGust;
      gustFactor = clamp(
        1.0 + gustNoise * gustAmp + microTurb * storminess * 0.16 * stabilityGust,
        0.48,
        1.68
      );

      const maxLocalShiftDeg = ((this.dynamicWeather ? 11 : 4) + storminess * 22) * stabilityGust;
      localShiftRad += (shiftNoise * 0.75 + microTurb * 0.35) * maxLocalShiftDeg * DEG2RAD;
    }

    // Wave-age Charnock aerodynamic roughness z0 = alpha_C(waveAge) * u_*^2 / g (Smith 1988 / Oost 2002)
    // + Full Monin-Obukhov Similarity vertical profile psi_m(z/L):
    //   - Stable inversion (air > sea): steeper mast wind shear (calm on deck, stronger aloft)
    //   - Unstable convective (air < sea): flatter well-mixed profile from deck to masthead
    const uStar = Math.max(0.06, 0.042 * baseSpeedMs);
    const charnockAlpha = clamp(
      0.011 + 0.022 * smoothstep(1.25, 0.42, this.seaWaveAge) + this.seaSteepness * 0.14,
      0.011,
      0.042
    );
    const z0 = clamp(0.00012 + (charnockAlpha * uStar * uStar) / 9.81, 0.00012, 0.024);
    const zClamped = Math.max(0.35, Math.min(altitudeM, 900));

    const invL = clamp((0.0085 * airSeaDeltaC) / Math.max(uStar * uStar, 0.045), -0.12, 0.12);
    const psiZ = busingerDyerPsiM(zClamped * invL);
    const psi10 = busingerDyerPsiM(10.0 * invL);
    const numLog = Math.max(0.45, Math.log(zClamped / z0) - psiZ);
    const denLog = Math.max(0.45, Math.log(10.0 / z0) - psi10);
    const altitudeFactor = clamp(numLog / denLog, 0.45, 2.05);

    // Unified Marine Boundary Layer Ekman Directional Veering/Backing with Altitude z:
    // Wind smoothly veers clockwise with height in NH (CCW in SH, continuous zero at equator,
    // unchanged at 10m reference height): ~9-12° across 2m..15m sail rig and ~14-18° across 10m..260m cloud deck.
    const hemiSigned = clamp(u.y * 4.5, -1.0, 1.0);
    const stabEkman = clamp(
      1.0 + 0.45 * smoothstep(0.0, 4.5, airSeaDeltaC) - 0.25 * smoothstep(0.0, -4.5, airSeaDeltaC),
      0.70,
      1.55
    );
    const ekmanVeerRad = clamp(
      hemiSigned * stabEkman * Math.log(zClamped / 10.0) * (4.8 * DEG2RAD),
      -0.34,
      0.34
    );

    const preShift = localShiftRad + ekmanVeerRad;
    const cS0 = Math.cos(preShift);
    const sS0 = Math.sin(preShift);
    const midE = vE * cS0 - vS * sS0;
    const midS = vE * sS0 + vS * cS0;

    const localToRad = baseSpeedMs > 1e-4 ? Math.atan2(midE, -midS) : meanToRad;
    const localFromRad = localToRad + Math.PI;
    const topo = this.computeTopographicWindMod(u, localFromRad);

    // Apply coastal headland deflection / lee eddy shift
    const cT = Math.cos(topo.topoShiftRad);
    const sT = Math.sin(topo.topoShiftRad);
    const rotE = midE * cT - midS * sT;
    const rotS = midE * sT + midS * cT;

    const topoSpeedMult = topo.leeFactor * topo.venturiBoost;
    vE = rotE * gustFactor * topoSpeedMult * altitudeFactor * stabilityWind;
    vS = rotS * gustFactor * topoSpeedMult * altitudeFactor * stabilityWind;

    // Add real Temperature-Driven Coastal Sea-Breeze / Land-Breeze (from T_land - T_sst!)
    if (this.dynamicWeather) {
      const altScale = Math.min(altitudeFactor, 1.2);
      vE += thermalBreezeE * altScale;
      vS += thermalBreezeS * altScale;
    }

    const totalSpeedMs = Math.hypot(vE, vS);
    const totalSpeedKnots = totalSpeedMs * MS_TO_KNOTS;
    const toRad = totalSpeedMs > 1e-4 ? Math.atan2(vE, -vS) : meanToRad;
    const fromDeg = normalizeAngleDeg((toRad * 180) / Math.PI + 180);
    const { force, label } = classifyBeaufort(totalSpeedKnots);

    const vel3D: Vec3 = {
      x: frame.east.x * vE + frame.south.x * vS,
      y: frame.east.y * vE + frame.south.y * vS,
      z: frame.east.z * vE + frame.south.z * vS,
    };

    return {
      vx: vE,
      vz: vS,
      vel3D,
      speedMs: totalSpeedMs,
      speedKnots: totalSpeedKnots,
      fromDeg,
      toRad,
      gustFactor,
      leeFactor: clamp(topoSpeedMult, 0.24, 1.32),
      altitudeFactor,
      beaufort: force,
      beaufortLabel: label,
    };
  }
}
