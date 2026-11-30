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

/**
 * Physically structured Spherical Marine Wind Engine:
 * - Localized Cyclones ('L'), Cold/Warm Fronts, Calm Highs ('H') with Coriolis + friction inflow
 * - Leading Rain-Squall Gust Fronts: sharp downdraft outflow boost + 20-30° wind veer ahead of rain curtains!
 * - Air-Sea Monin-Obukhov Thermal Stability: cold coastal upwelling inversions dampen gusts & decouple wind;
 *   cold-air outbreaks over warm water intensify convective gustiness!
 * - Real Temperature-Driven Coastal Sea-Breeze / Land-Breeze fronts from T_land - T_sst
 * - Logarithmic vertical mast wind shear & topographic island lee shadows.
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

  public computeLeeFactor(dir: Vec3, windFromRad: number): number {
    const frame = getTangentFrame(dir);
    const upE = Math.sin(windFromRad);
    const upN = Math.cos(windFromRad);
    const tx = frame.east.x * upE + frame.north.x * upN;
    const ty = frame.east.y * upE + frame.north.y * upN;
    const tz = frame.east.z * upE + frame.north.z * upN;

    let shelter = 0;
    const probes = [
      { dist: 38, weight: 0.70 },
      { dist: 95, weight: 0.46 },
      { dist: 210, weight: 0.24 },
    ];
    for (const p of probes) {
      const ang = p.dist / PLANET_RADIUS;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const samplePos = normalize3({
        x: dir.x * ca + tx * sa,
        y: dir.y * ca + ty * sa,
        z: dir.z * ca + tz * sa,
      });
      const sdf = this.geography.sampleDir(samplePos).coastSdf;
      if (sdf > 0) {
        shelter = Math.max(shelter, p.weight * smoothstep(0, 65, sdf + 18));
      }
    }
    return clamp(1.0 - shelter, 0.28, 1.0);
  }

  /**
   * Sample true 3D marine wind at any point on the miniature planet, including:
   * - Synoptic pressure gradient + Coriolis + cross-isobar friction
   * - Rain-squall leading downdraft gusts & 20-30° wind veer
   * - Air-sea Monin-Obukhov thermal stability (cold upwelling inversion vs convective cold air)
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
      localStorminess =
        clamp((pSpeed - 7.5) / 14.0, 0, 1) * 0.72 +
        pSample.coldFrontStrength * 0.45 +
        pSample.squallIntensity * 0.32;
    } else {
      const userMs = Math.max(0, this.baseSpeedKnots * KNOTS_TO_MS * this.synopticSpeedFactor);
      vE = Math.sin(meanToRad) * userMs;
      vS = -Math.cos(meanToRad) * userMs;
      localStorminess = clamp((this.baseSpeedKnots - 14) / 28, 0, 1);
    }

    // Air-Sea Thermal Stability & Temperature-Driven Sea-Breeze Fronts
    let stabilityWind = 1.0;
    let stabilityGust = 1.0;
    let thermalBreezeE = 0;
    let thermalBreezeS = 0;
    if (this.temperature && this.dynamicWeather) {
      const th = this.temperature.sampleAtDir(
        u,
        this.dayOfYear,
        this.sunDir,
        pSample,
        simTimeSec,
        this.pressure,
        this.localizedWeather
      );
      stabilityWind = th.stabilityWindFactor;
      stabilityGust = th.stabilityGustFactor;
      thermalBreezeE = th.seaBreezeE;
      thermalBreezeS = th.seaBreezeS;
    }

    // Apply leading rain-squall downdraft outflow boost along flow direction + 20-30° veer!
    const preMag = Math.hypot(vE, vS);
    if (downdraftMs > 0.1 && preMag > 0.2) {
      const boost = (preMag + downdraftMs) / preMag;
      vE *= boost;
      vS *= boost;
    }

    const baseSpeedMs = Math.hypot(vE, vS);
    const storminess = clamp(localStorminess, 0, 1.15);

    // Advected mesoscale gust fronts, squall cells & turbulent direction shifts
    // Modulated by Monin-Obukhov thermal stability (calm inversion over cold upwelling vs convective over warm water!)
    let gustFactor = 1.0;
    let localShiftRad = squallVeerRad;
    if (baseSpeedMs > 0.25) {
      const adv = simTimeSec * 0.018 * (0.6 + 0.4 * storminess);
      const gx = u.x * 8.5 - adv;
      const gy = u.y * 8.5 + adv * 0.35;
      const gz = u.z * 8.5 + adv * 0.55;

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

    const cS = Math.cos(localShiftRad);
    const sS = Math.sin(localShiftRad);
    const rotE = vE * cS - vS * sS;
    const rotS = vE * sS + vS * cS;

    const localToRad = baseSpeedMs > 1e-4 ? Math.atan2(rotE, -rotS) : meanToRad;
    const localFromRad = localToRad + Math.PI;
    const leeFactor = this.computeLeeFactor(u, localFromRad);

    // Wave-age Charnock aerodynamic roughness z0 = alpha_C(waveAge) * u_*^2 / g (Smith 1988 / Oost 2002):
    // Young steep wind-seas have ~2.5x higher drag roughness than mature/old swell!
    const uStar = Math.max(0.05, 0.042 * baseSpeedMs);
    const charnockAlpha = clamp(0.011 + 0.022 * smoothstep(1.25, 0.42, this.seaWaveAge) + this.seaSteepness * 0.14, 0.011, 0.042);
    const z0 = clamp(0.00012 + (charnockAlpha * uStar * uStar) / 9.81, 0.00012, 0.024);
    const zClamped = Math.max(0.35, Math.min(altitudeM, 900));
    const altitudeFactor = clamp(Math.log(zClamped / z0) / Math.log(10.0 / z0), 0.55, 1.85);

    // Marine Boundary Layer Ekman Veering: wind smoothly veers clockwise with height in NH
    // (counter-clockwise in SH, zero at equator) by up to ~16.5° between 10m surface & 260m cloud deck.
    const ekmanFrac = smoothstep(10.0, 260.0, zClamped);
    let dirE = rotE;
    let dirS = rotS;
    if (ekmanFrac > 0.001) {
      const hemiSign = clamp(u.y * 4.5, -1.0, 1.0);
      const ekmanRad = hemiSign * ekmanFrac * (16.5 * DEG2RAD);
      const cE = Math.cos(ekmanRad);
      const sE = Math.sin(ekmanRad);
      dirE = rotE * cE - rotS * sE;
      dirS = rotE * sE + rotS * cE;
    }

    vE = dirE * gustFactor * leeFactor * altitudeFactor * stabilityWind;
    vS = dirS * gustFactor * leeFactor * altitudeFactor * stabilityWind;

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
      leeFactor,
      altitudeFactor,
      beaufort: force,
      beaufortLabel: label,
    };
  }
}
