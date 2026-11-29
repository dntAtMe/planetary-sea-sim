import { BalticGeography } from './balticGeography';
import { PlanetaryPressureField } from './pressureField';
import { Vec3, WindSample } from './types';
import { clamp, fbm2D, normalizeAngleDeg, smoothstep } from './noise';
import { PLANET_RADIUS, dot3, getTangentFrame, normalize3 } from './planetMath';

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
 * - In `localizedWeather` mode (default), wind everywhere on the planet emerges directly from
 *   real Planetary Pressure Systems (Cyclones 'L', Cold Front squalls, Anticyclones 'H',
 *   Coriolis + marine friction cross-isobar flow, and coastal thermal sea-breezes).
 *   -> A 44 kt Cold Front storm and a 3 kt glassy Calm High coexist simultaneously on the globe!
 * - In Global Uniform mode, user wind speed & direction act as a planetary forcing with gusts.
 * - Includes storm-scaled squall turbulence, logarithmic mast wind shear & island lee shadows.
 */
export class WindEngine {
  private geography: BalticGeography;
  public readonly pressure: PlanetaryPressureField;

  public baseSpeedKnots = 18;
  public baseFromDeg = 245;
  public dynamicWeather = true;
  public localizedWeather = true;
  public cloudCover = 0.44;
  public sunDir: Vec3 = { x: 0.4, y: 0.5, z: 0.7 };

  public currentSynopticFromDeg = 245;
  private synopticShiftDeg = 0;
  private synopticSpeedFactor = 1.0;

  constructor(geography: BalticGeography, pressure: PlanetaryPressureField) {
    this.geography = geography;
    this.pressure = pressure;
  }

  public update(
    simTimeSec: number,
    baseSpeedKnots: number,
    baseFromDeg: number,
    dynamicWeather: boolean,
    localizedWeather: boolean,
    sunDir: Vec3,
    cloudCover = 0.44
  ): void {
    this.baseSpeedKnots = baseSpeedKnots;
    this.baseFromDeg = normalizeAngleDeg(baseFromDeg);
    this.dynamicWeather = dynamicWeather;
    this.localizedWeather = localizedWeather;
    this.sunDir = sunDir;
    this.cloudCover = cloudCover;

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
   * Sample true 3D marine wind at any point on the miniature planet.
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
    let localCloudCov = this.cloudCover;

    if (this.localizedWeather) {
      // TRUE LOCALIZED PLANETARY WEATHER:
      // Wind emerges directly from local Cyclones ('L'), Cold Fronts, and Calm Highs ('H')!
      const pSample = this.pressure.sampleAtDir(
        u,
        this.sunDir,
        simTimeSec,
        0,
        this.cloudCover,
        true
      );
      localCloudCov = pSample.cloudCoverage;

      // Subtle intensity scaling from slider (centered at 18kt = 1.0x) so calm Highs stay calm
      // while user can gently dial overall planetary wind vigor up/down!
      const vigor = clamp(0.65 + (this.baseSpeedKnots / 18.0) * 0.35, 0.55, 1.50);
      vE = pSample.windEastMs * vigor;
      vS = pSample.windSouthMs * vigor;

      // Very gentle synoptic trade/westerly drift (~12% influence only outside High cores)
      const pSpeed = Math.hypot(vE, vS);
      const highCalmDamp = smoothstep(1024, 1014, pSample.pressureHpa);
      const driftMs = Math.min(2.6, this.baseSpeedKnots * KNOTS_TO_MS * 0.14) * highCalmDamp;
      vE += Math.sin(meanToRad) * driftMs;
      vS += -Math.cos(meanToRad) * driftMs;

      localStorminess = clamp((pSpeed - 7.5) / 14.0, 0, 1) * 0.72 + pSample.coldFrontStrength * 0.45;
    } else {
      // GLOBAL UNIFORM OVERRIDE MODE
      const userMs = Math.max(0, this.baseSpeedKnots * KNOTS_TO_MS * this.synopticSpeedFactor);
      vE = Math.sin(meanToRad) * userMs;
      vS = -Math.cos(meanToRad) * userMs;
      localStorminess = clamp((this.baseSpeedKnots - 14) / 28, 0, 1);
    }

    const baseSpeedMs = Math.hypot(vE, vS);
    const storminess = clamp(localStorminess, 0, 1.1);

    // Advected mesoscale gust fronts, squall cells & turbulent direction shifts
    let gustFactor = 1.0;
    let localShiftRad = 0;
    if (baseSpeedMs > 0.25) {
      const adv = simTimeSec * 0.018 * (0.6 + 0.4 * storminess);
      const gx = u.x * 8.5 - adv;
      const gy = u.y * 8.5 + adv * 0.35;
      const gz = u.z * 8.5 + adv * 0.55;

      const gustNoise = fbm2D(gx + gy * 0.7 + 3.1, gz - gy * 0.6 - 5.2, 3);
      const shiftNoise = fbm2D(gz * 0.85 - 11.4, gx * 0.85 + gy * 0.9 + 7.2, 3);
      const microTurb = fbm2D(gx * 2.4 + simTimeSec * 0.11, gz * 2.4 - simTimeSec * 0.08, 2);

      const gustAmp = (this.dynamicWeather ? 0.20 : 0.06) + storminess * 0.24;
      gustFactor = clamp(1.0 + gustNoise * gustAmp + microTurb * storminess * 0.16, 0.48, 1.62);

      const maxLocalShiftDeg = (this.dynamicWeather ? 11 : 4) + storminess * 22;
      localShiftRad = (shiftNoise * 0.75 + microTurb * 0.35) * maxLocalShiftDeg * DEG2RAD;
    }

    const cS = Math.cos(localShiftRad);
    const sS = Math.sin(localShiftRad);
    const rotE = vE * cS - vS * sS;
    const rotS = vE * sS + vS * cS;

    const localToRad = baseSpeedMs > 1e-4 ? Math.atan2(rotE, -rotS) : meanToRad;
    const localFromRad = localToRad + Math.PI;
    const leeFactor = this.computeLeeFactor(u, localFromRad);

    const z0 = clamp(0.0002 + 0.00008 * baseSpeedMs * baseSpeedMs, 0.0002, 0.015);
    const zClamped = Math.max(0.35, Math.min(altitudeM, 900));
    const altitudeFactor = clamp(Math.log(zClamped / z0) / Math.log(10.0 / z0), 0.55, 1.85);

    vE = rotE * gustFactor * leeFactor * altitudeFactor;
    vS = rotS * gustFactor * leeFactor * altitudeFactor;

    // Warm/Cold Thermal Coastal Sea-Breeze / Land-Breeze (strongest on sunny clear coasts!)
    const localSolar = dot3(u, this.sunDir);
    const thermal = clamp(localSolar * 1.35 - 0.15, -1, 1) * (1.0 - localCloudCov * 0.72);
    if (this.dynamicWeather && Math.abs(thermal) > 0.05) {
      const geo = this.geography.sampleDir(u);
      const coastalBand = 1.0 - smoothstep(15, 240, Math.abs(geo.coastSdf));
      if (coastalBand > 0.01) {
        const { nE, nS } = this.geography.sampleCoastNormalLocal(u);
        const breezeMs = thermal * 2.8 * coastalBand * Math.min(altitudeFactor, 1.2);
        vE += nE * breezeMs;
        vS += nS * breezeMs;
      }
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
