import { AtmosphereState, Vec3 } from './types';
import { clamp, smoothstep } from './noise';
import { dot3, getTangentFrame, normalize3 } from './planetMath';

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), z: lerp(a.z, b.z, t) };
}

/**
 * Global 3D Planetary 24-Hour Astronomy Engine.
 * The Sun & Moon orbit the miniature planet in 3D space so flying around the globe
 * reveals a true 24h day/night terminator, golden sunset band, and starry moonlit night hemisphere!
 */
export class AtmosphereEngine {
  public state: AtmosphereState;

  constructor() {
    this.state = this.compute(15.5, 172, { x: 0, y: 0.45, z: 0.89 }, 0.42, 0.22);
  }

  public compute(
    timeHours: number,
    dayOfYear: number,
    focusDir: Vec3,
    cloudCover: number,
    haze: number
  ): AtmosphereState {
    const h = ((timeHours % 24) + 24) % 24;
    const uFocus = normalize3(focusDir);

    // Solar declination by season (+23.4 deg Midsummer, 0 Autumn, -23.4 deg Winter)
    const declRad = -23.44 * DEG2RAD * Math.cos(((2 * Math.PI) / 365) * (dayOfYear + 10));
    // Subsolar longitude: at 12:00, Sun is overhead at lon = 0 deg (our Hero Baltic Sea hemisphere!)
    // As time advances 12 -> 18, Sun moves westward (toward -lon)
    const sunLonRad = (12.0 - h) * 15.0 * DEG2RAD;
    const cosDecl = Math.cos(declRad);
    const sunDir: Vec3 = normalize3({
      x: cosDecl * Math.sin(sunLonRad),
      y: Math.sin(declRad),
      z: cosDecl * Math.cos(sunLonRad),
    });

    // True synodic lunar orbit (29.53059 days) -> genuine Spring (New/Full) and Neap (Quarter) astronomical tides!
    // Phase offset +12.5d keeps default midsummer day 172 near bright waxing gibbous for dramatic moonlit waves.
    const synodic = (((dayOfYear + h / 24 + 12.5) % 29.53059) + 29.53059) % 29.53059 / 29.53059;
    const moonLonRad = sunLonRad + synodic * Math.PI * 2;
    const moonDeclRad = -declRad * 0.45 + 5.14 * DEG2RAD * Math.sin(synodic * Math.PI * 2);
    const cosMDecl = Math.cos(moonDeclRad);
    const moonDir: Vec3 = normalize3({
      x: cosMDecl * Math.sin(moonLonRad),
      y: Math.sin(moonDeclRad),
      z: cosMDecl * Math.cos(moonLonRad),
    });
    // Exact illuminated fraction [0 = New Moon, 0.5 = Quarter/Neap, 1.0 = Full Moon/Spring]
    const moonPhase = 0.5 * (1.0 - Math.cos(synodic * Math.PI * 2));

    // Local solar & lunar elevation/azimuth at the viewer's focus point on the globe
    const frame = getTangentFrame(uFocus);
    const sinSunAlt = clamp(dot3(uFocus, sunDir), -1, 1);
    const sunAltDeg = Math.asin(sinSunAlt) * RAD2DEG;
    const sunE = dot3(sunDir, frame.east);
    const sunN = dot3(sunDir, frame.north);
    let sunAzDeg = Math.atan2(sunE, sunN) * RAD2DEG;
    if (sunAzDeg < 0) sunAzDeg += 360;

    const sinMoonAlt = clamp(dot3(uFocus, moonDir), -1, 1);
    const moonAltDeg = Math.asin(sinMoonAlt) * RAD2DEG;

    // Local atmospheric lighting palette for HUD & surface materials
    const daylight = smoothstep(-6.0, 14.0, sunAltDeg);
    const highSun = smoothstep(4.0, 34.0, sunAltDeg);
    const twilight =
      smoothstep(-13.0, -1.0, sunAltDeg) * (1.0 - smoothstep(2.0, 18.0, sunAltDeg));

    const cloudAtten = 1.0 - cloudCover * 0.55;

    const sunHorizon: Vec3 = { x: 1.0, y: 0.38, z: 0.14 };
    const sunMid: Vec3 = { x: 1.0, y: 0.80, z: 0.58 };
    const sunHigh: Vec3 = { x: 1.0, y: 0.97, z: 0.92 };
    const rawSun =
      sunAltDeg < 10
        ? lerpVec3(sunHorizon, sunMid, smoothstep(-2, 10, sunAltDeg))
        : lerpVec3(sunMid, sunHigh, smoothstep(10, 36, sunAltDeg));
    const sunVis = smoothstep(-2.5, 3.0, sunAltDeg) * cloudAtten;
    const sunColor: Vec3 = {
      x: rawSun.x * sunVis * 2.5,
      y: rawSun.y * sunVis * 2.4,
      z: rawSun.z * sunVis * 2.3,
    };

    const moonVis = smoothstep(-3, 12, moonAltDeg) * (0.3 + 0.7 * moonPhase) * (1 - daylight * 0.82);
    const moonColor: Vec3 = {
      x: 0.34 * moonVis,
      y: 0.46 * moonVis,
      z: 0.70 * moonVis,
    };

    const nightZenith: Vec3 = { x: 0.012, y: 0.024, z: 0.055 };
    const twilightZenith: Vec3 = { x: 0.06, y: 0.11, z: 0.24 };
    const dayZenith: Vec3 = { x: 0.10, y: 0.28, z: 0.60 };
    const overcastZenith: Vec3 = { x: 0.24, y: 0.30, z: 0.36 };

    let zenithColor = lerpVec3(nightZenith, twilightZenith, smoothstep(-14, -2, sunAltDeg));
    zenithColor = lerpVec3(zenithColor, dayZenith, highSun);
    zenithColor = lerpVec3(
      zenithColor,
      {
        x: overcastZenith.x * (0.08 + 0.92 * daylight),
        y: overcastZenith.y * (0.09 + 0.91 * daylight),
        z: overcastZenith.z * (0.12 + 0.88 * daylight),
      },
      cloudCover * 0.58
    );

    const nightHorizon: Vec3 = { x: 0.024, y: 0.044, z: 0.082 };
    const twilightHorizon: Vec3 = { x: 0.85, y: 0.42, z: 0.22 };
    const dayHorizon: Vec3 = { x: 0.54, y: 0.70, z: 0.84 };
    const overcastHorizon: Vec3 = { x: 0.46, y: 0.51, z: 0.56 };

    let horizonColor = lerpVec3(nightHorizon, dayHorizon, daylight);
    horizonColor = lerpVec3(horizonColor, twilightHorizon, twilight * (1.0 - cloudCover * 0.42));
    horizonColor = lerpVec3(
      horizonColor,
      {
        x: overcastHorizon.x * (0.1 + 0.9 * daylight),
        y: overcastHorizon.y * (0.11 + 0.89 * daylight),
        z: overcastHorizon.z * (0.13 + 0.87 * daylight),
      },
      cloudCover * 0.52
    );

    const ambientSkyColor: Vec3 = {
      x: lerp(0.05, zenithColor.x * 0.68 + horizonColor.x * 0.44, 0.35 + 0.65 * daylight) + moonColor.x * 0.20,
      y: lerp(0.08, zenithColor.y * 0.68 + horizonColor.y * 0.44, 0.35 + 0.65 * daylight) + moonColor.y * 0.24,
      z: lerp(0.14, zenithColor.z * 0.68 + horizonColor.z * 0.44, 0.35 + 0.65 * daylight) + moonColor.z * 0.30,
    };

    const ambientGroundColor: Vec3 = {
      x: 0.02 + 0.06 * daylight + 0.03 * twilight,
      y: 0.04 + 0.10 * daylight + 0.02 * twilight,
      z: 0.05 + 0.11 * daylight,
    };

    // Diurnal coastal sea-breeze forcing based on local solar elevation (peaks in afternoon)
    const thermalIndex = clamp(sinSunAlt * 1.35 - 0.15, -1, 1) * (1.0 - cloudCover * 0.65);

    this.state = {
      timeHours: h,
      dayOfYear,
      sunDir,
      moonDir,
      sunAltitudeDeg: sunAltDeg,
      sunAzimuthDeg: sunAzDeg,
      moonAltitudeDeg: moonAltDeg,
      moonPhase,
      daylight,
      twilight,
      thermalIndex,
      sunColor,
      moonColor,
      zenithColor,
      horizonColor,
      ambientSkyColor,
      ambientGroundColor,
      cloudCover,
      haze,
    };
    return this.state;
  }
}
