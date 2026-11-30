import { AtmosphereState, GeographySample, Vec3 } from './types';
import { LocalWeatherSample } from './pressureField';
import { clamp, smoothstep } from './noise';
import { dirToLatLon, dot3, normalize3 } from './planetMath';

export type TideTrend = 'Rising' | 'Falling' | 'High' | 'Low';

export interface SeaLevelSample {
  /** Total local mean sea-level offset above datum PLANET_RADIUS in meters (~ -1.6m .. +3.2m) */
  seaLevelM: number;
  /** Astronomical Lunar M2 + Solar S2 equilibrium tide in meters */
  tideM: number;
  /** Inverse-barometer pressure surge in meters (+ in low-pressure cyclones/hurricanes, - in highs) */
  baroSurgeM: number;
  /** Onshore wind set-up / Ekman coastal pile-up in meters (+ onshore gale, - offshore gale) */
  windSetupM: number;
  /** Maximum recent high-water mark above datum (for wet-sand shoreline band) */
  highWaterMarkM: number;
  /** Tidal phase trend ('Rising' | 'Falling' | 'High' | 'Low') */
  tideTrend: TideTrend;
  /** Human-readable summary (e.g. 'Spring High', 'Storm Surge', 'Ebb Tide') */
  regimeLabel: string;
}

/**
 * Physically-grounded Planetary Sea-Level, Astronomical Tide & Storm Surge Engine.
 * 100% renderer-independent (zero Three.js or DOM imports).
 *
 * Models three real oceanographic sea-level drivers:
 *  1. Equilibrium Astronomical Tides driven by the real 3D orbiting Moon (M2) & Sun (S2):
 *     - Two tidal bulges (sub-lunar & antipodal) -> 2 high tides & 2 low tides per day!
 *     - Automatic Spring Tides (Full/New Moon alignment) and Neap Tides (Quarter Moon)!
 *     - Realistic shelf amplification (higher on shallow continental coasts, damped inside semi-enclosed Baltic).
 *  2. Inverse Barometer Effect:
 *     - Low-pressure cyclones & hurricanes physically pull sea level upward (~3.2 cm/hPa miniature coastal scale,
 *       producing realistic +1.0..+2.2 m hurricane storm surges that visibly flood low beaches!).
 *  3. Onshore Wind Set-Up:
 *     - Strong onshore winds pile water up against shallow coastlines (+0.2..+1.3 m); offshore winds push water out.
 */
export class SeaLevelEngine {
  /** Evaluates raw astronomical tide at direction `u` for given `moonDir` and `sunDir` */
  private computeAstronomicalTide(
    u: Vec3,
    moonDir: Vec3,
    sunDir: Vec3,
    depthM: number,
    latDeg: number,
    lonDeg: number
  ): { tideM: number; maxTideAmpM: number } {
    const cosMoon = dot3(u, moonDir);
    const cosSun = dot3(u, sunDir);

    // Classic Laplace equilibrium tidal potential P2(cos theta) = 0.5 * (3 cos^2(theta) - 1) in [-0.5, +1.0]
    // Centered around 0 mean -> (3 cos^2(theta) - 1) ranges [-1, +2], shift to symmetric [-1, +1] bulge
    const p2Moon = 1.5 * cosMoon * cosMoon - 0.5; // [-0.5, +1.0], mean 0 on sphere
    const p2Sun = 1.5 * cosSun * cosSun - 0.5;

    // Shelf shoaling resonance amplifies coastal tides (1.0 deep ocean -> 1.48x coastal shelves!)
    const shelfAmp = 1.0 + 0.48 * smoothstep(140.0, 12.0, Math.max(0, depthM));

    // Semi-enclosed Baltic Sea has real micro-tides (~0.32x) while open ocean coasts (Channel, NYC, SF, Sydney) have large tides!
    const inBaltic =
      smoothstep(10.0, 14.0, lonDeg) *
      (1.0 - smoothstep(27.0, 31.0, lonDeg)) *
      smoothstep(53.0, 55.0, latDeg) *
      (1.0 - smoothstep(64.5, 67.0, latDeg));
    const basinFactor = 1.0 - 0.58 * inBaltic;

    const m2Amp = 0.96 * shelfAmp * basinFactor;
    const s2Amp = 0.44 * shelfAmp * basinFactor;

    const tideM = p2Moon * m2Amp + p2Sun * s2Amp;
    const maxTideAmpM = (m2Amp + s2Amp) * 0.95;
    return { tideM, maxTideAmpM };
  }

  public sampleAtDir(
    dir: Vec3,
    atmo: AtmosphereState,
    wx: LocalWeatherSample,
    geo: GeographySample,
    coastNormal?: { nE: number; nS: number }
  ): SeaLevelSample {
    const u = normalize3(dir);
    const ll = dirToLatLon(u);

    // 1. Astronomical Tide (Lunar M2 + Solar S2)
    const { tideM, maxTideAmpM } = this.computeAstronomicalTide(
      u,
      atmo.moonDir,
      atmo.sunDir,
      geo.depth,
      ll.lat,
      ll.lon
    );

    // Compute tide trend by sampling the Moon/Sun rotated +15 minutes westward in longitude
    const rotRad = (15.0 / 60.0) * (Math.PI / 12.0); // 3.75 deg westward
    const cr = Math.cos(rotRad);
    const sr = Math.sin(rotRad);
    const futureMoon: Vec3 = {
      x: atmo.moonDir.x * cr - atmo.moonDir.z * sr,
      y: atmo.moonDir.y,
      z: atmo.moonDir.x * sr + atmo.moonDir.z * cr,
    };
    const futureSun: Vec3 = {
      x: atmo.sunDir.x * cr - atmo.sunDir.z * sr,
      y: atmo.sunDir.y,
      z: atmo.sunDir.x * sr + atmo.sunDir.z * cr,
    };
    const futureTide = this.computeAstronomicalTide(
      u,
      futureMoon,
      futureSun,
      geo.depth,
      ll.lat,
      ll.lon
    ).tideM;
    const dTide = futureTide - tideM;

    let tideTrend: TideTrend = dTide >= 0 ? 'Rising' : 'Falling';
    if (Math.abs(dTide) < 0.018 * Math.max(0.4, maxTideAmpM)) {
      tideTrend = tideM >= 0 ? 'High' : 'Low';
    }

    // 2. Inverse Barometer Storm Surge:
    // Standard 1013.25 hPa = 0m; 983 hPa cyclone = +0.96m; 950 hPa hurricane = +2.02m; 1035 hPa High = -0.45m
    const pressureDropHpa = 1013.25 - wx.pressureHpa;
    const baroSurgeM =
      pressureDropHpa >= 0
        ? clamp(pressureDropHpa * 0.032, 0, 2.35)
        : clamp(pressureDropHpa * 0.020, -0.55, 0);

    // 3. Onshore Wind Set-Up (water piles up against shallow coastlines during onshore gales!)
    let windSetupM = 0;
    const shallowCoastal = smoothstep(-210.0, -8.0, geo.coastSdf) * smoothstep(85.0, 6.0, Math.max(0, geo.depth));
    if (shallowCoastal > 0.01 && coastNormal) {
      // coastNormal points TOWARD land; positive dot = onshore wind pushing water onto shore
      const onshoreMs = wx.windEastMs * coastNormal.nE + wx.windSouthMs * coastNormal.nS;
      const signedSq = Math.sign(onshoreMs) * onshoreMs * onshoreMs;
      // Scales gently in breezes (+0.05m @ 15kt) and surges dramatically in gales/hurricanes (+0.6..1.35m @ 45-100kt)
      const rawSetup = signedSq * 0.00055 * shallowCoastal;
      windSetupM = clamp(rawSetup, -0.55, 1.35);
    }

    const seaLevelM = clamp(tideM + baroSurgeM + windSetupM, -1.75, 3.45);
    const highWaterMarkM = Math.max(seaLevelM, maxTideAmpM * 0.85 + Math.max(0, baroSurgeM + windSetupM));

    // Human-readable water-level label
    let regimeLabel = tideTrend === 'Rising' ? 'Flood Tide' : tideTrend === 'Falling' ? 'Ebb Tide' : `${tideTrend} Tide`;
    if (baroSurgeM + windSetupM >= 0.75) {
      regimeLabel = 'Storm Surge';
    } else if (baroSurgeM + windSetupM >= 0.35) {
      regimeLabel = 'Surge + Tide';
    } else if (tideM > maxTideAmpM * 0.65) {
      regimeLabel = 'High Tide';
    } else if (tideM < -maxTideAmpM * 0.42) {
      regimeLabel = 'Low Tide';
    }

    return {
      seaLevelM,
      tideM,
      baroSurgeM,
      windSetupM,
      highWaterMarkM,
      tideTrend,
      regimeLabel,
    };
  }

  /**
   * Computes horizontal astronomical flood/ebb tidal currents (m/s, local East & South)
   * from the spatial/temporal gradient of the rotating lunar M2 + solar S2 equilibrium wave.
   * Amplifies naturally on shallow continental shelves & straits (e.g. English Channel) while
   * staying micro-tidal inside the semi-enclosed Baltic basin.
   */
  public computeTidalCurrentAtDir(
    dir: Vec3,
    atmo: AtmosphereState,
    geo: GeographySample,
    coastNormal?: { nE: number; nS: number }
  ): { vx: number; vz: number } {
    if (geo.isLand || geo.depth < 0.8) return { vx: 0, vz: 0 };
    const u = normalize3(dir);
    const ll = dirToLatLon(u);

    const rotRad = (20.0 / 60.0) * (Math.PI / 12.0); // +20 min tidal phase derivative
    const cr = Math.cos(rotRad);
    const sr = Math.sin(rotRad);
    const futureMoon: Vec3 = {
      x: atmo.moonDir.x * cr - atmo.moonDir.z * sr,
      y: atmo.moonDir.y,
      z: atmo.moonDir.x * sr + atmo.moonDir.z * cr,
    };
    const futureSun: Vec3 = {
      x: atmo.sunDir.x * cr - atmo.sunDir.z * sr,
      y: atmo.sunDir.y,
      z: atmo.sunDir.x * sr + atmo.sunDir.z * cr,
    };

    const curTide = this.computeAstronomicalTide(u, atmo.moonDir, atmo.sunDir, geo.depth, ll.lat, ll.lon);
    const futTide = this.computeAstronomicalTide(u, futureMoon, futureSun, geo.depth, ll.lat, ll.lon);
    const dTide = futTide.tideM - curTide.tideM; // >0 Flood (rising), <0 Ebb (falling)

    // Shallow-water tidal stream speed scales with sqrt(g/d) and tidal range (peaks on shelves & channels)
    const shelfStream = 0.08 + 0.92 * smoothstep(220.0, 14.0, geo.depth) * smoothstep(0.8, 5.5, geo.depth);
    // English Channel & North Sea resonance boost (realistic 1.5–3 kt tidal streams!)
    const inChannel =
      Math.exp(-Math.pow((ll.lat - 50.4) / 2.6, 2) - Math.pow((ll.lon + 1.5) / 5.5, 2));
    const streamAmp = (1.0 + 1.45 * inChannel) * shelfStream;

    // Combine progressive wave velocity (proportional to eta, westward) and standing flood/ebb (proportional to dEta/dt)
    const floodRate = clamp(dTide * 8.5, -1.2, 1.2);
    const hemiSign = ll.lat >= 0 ? 1 : -1;

    let vx = -curTide.tideM * 0.14 * streamAmp + floodRate * 0.34 * streamAmp;
    let vz = floodRate * 0.14 * hemiSign * streamAmp;

    // Near coastlines, deflect tidal stream cleanly alongshore (Kelvin wave / bathymetric steering)
    if (coastNormal && geo.coastSdf > -180 && geo.coastSdf < 0) {
      const coastW = smoothstep(-180, -22, geo.coastSdf);
      const tE = coastNormal.nS * hemiSign;
      const tS = -coastNormal.nE * hemiSign;
      // Alongshore flood/ebb + gentle cross-shore fill
      const alongSpd = floodRate * 0.44 * streamAmp;
      const crossSpd = floodRate * 0.12 * streamAmp;
      const cVx = tE * alongSpd + coastNormal.nE * crossSpd;
      const cVz = tS * alongSpd + coastNormal.nS * crossSpd;
      vx = vx * (1 - coastW * 0.72) + cVx * (coastW * 0.72);
      vz = vz * (1 - coastW * 0.72) + cVz * (coastW * 0.72);
    }

    return {
      vx: clamp(vx, -1.45, 1.45),
      vz: clamp(vz, -1.45, 1.45),
    };
  }
}
