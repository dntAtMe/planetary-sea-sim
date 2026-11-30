export interface Vec2 {
  x: number;
  z: number;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface LatLon {
  lat: number;
  lon: number;
}

export interface GeographySample {
  /** Elevation in meters (> 0 land, < 0 seabed) */
  elevation: number;
  /** Water depth in meters (0 on land, positive in water) */
  depth: number;
  /** True if above sea level */
  isLand: boolean;
  /** Signed distance to coastline in miniature-planet meters (< 0 water, > 0 land) */
  coastSdf: number;
  /** Mean surface current East (m/s) */
  baseCurrentX: number;
  /** Mean surface current South (m/s) */
  baseCurrentZ: number;
}

export interface WindSample {
  /** Local East component (m/s) */
  vx: number;
  /** Local South component (m/s) */
  vz: number;
  /** Full 3D world tangent velocity vector (m/s) on the spherical planet */
  vel3D: Vec3;
  /** Speed in m/s */
  speedMs: number;
  /** Speed in knots */
  speedKnots: number;
  /** Meteorological wind direction FROM in degrees [0, 360) (0=N, 90=E, 180=S, 270=W) */
  fromDeg: number;
  /** Direction wind is blowing TO in radians (0=N, pi/2=E) */
  toRad: number;
  /** Local gust multiplier around 1.0 */
  gustFactor: number;
  /** Topographic wind-shadow factor in [0.28, 1.0] */
  leeFactor: number;
  /** Altitude shear multiplier relative to 10m reference */
  altitudeFactor: number;
  /** Beaufort scale integer 0..12 */
  beaufort: number;
  beaufortLabel: string;
}

export interface SurfaceSample {
  /** Sea surface elevation above PLANET_RADIUS in meters */
  height: number;
  /** Full 3D world position on displaced spherical sea surface */
  worldPos: Vec3;
  /** Unit surface normal in 3D world space (points roughly along radial up) */
  normal: Vec3;
  /** Water particle orbital velocity in 3D world space (m/s) */
  orbitalVel: Vec3;
  /** Radial (vertical) orbital velocity (m/s) */
  orbitalUp: number;
  /** Surface Jacobian determinant (< 0.55 indicates breaking whitecap crest) */
  jacobian: number;
  /** Instantaneous foam / whitecap intensity [0, 1] */
  foam: number;
  /** Local water depth in meters */
  depth: number;
  /** Total surface current in local East/South (m/s) */
  currentX: number;
  currentZ: number;
  /** Total surface current in 3D world tangent space (m/s) */
  current3D: Vec3;
  /** Wave-induced Stokes drift velocity in 3D world tangent space (m/s) */
  stokesDrift3D: Vec3;
  /** Coastal Iribarren surf-similarity parameter xi = tan(beta)/sqrt(H0/L0) (spilling <0.5, plunging 0.5..3.3, surging >3.3) */
  iribarrenNumber: number;
}

export interface WaveComponent {
  /** 3D unit propagation direction vector on the globe */
  dir3D: Vec3;
  /** Wavenumber k = 2*pi / lambda (rad/m) */
  k: number;
  /** Angular frequency omega (rad/s) */
  omega: number;
  /** Wave amplitude (m) */
  amplitude: number;
  /** Steepness parameter Q in [0, 1] */
  steepness: number;
  /** Local origin-anchored phase (rad) */
  phase: number;
  /** 0 = wind-sea, 1 = swell */
  kind: 0 | 1;
}

export interface AtmosphereState {
  /** Hours in [0, 24) global planet solar time (12:00 = noon at lon 0° Baltic Sea) */
  timeHours: number;
  /** Day of year [1, 365] */
  dayOfYear: number;
  /** Normalized 3D world direction pointing TO Sun from planet center */
  sunDir: Vec3;
  /** Normalized 3D world direction pointing TO Moon from planet center */
  moonDir: Vec3;
  /** Local sun altitude at current camera/focus point on the globe (degrees) */
  sunAltitudeDeg: number;
  /** Local sun azimuth at current focus point (degrees) */
  sunAzimuthDeg: number;
  /** Local moon altitude (degrees) */
  moonAltitudeDeg: number;
  /** Moon illumination phase [0, 1] */
  moonPhase: number;
  /** Local daylight factor [0, 1] at focus point */
  daylight: number;
  /** Local twilight factor [0, 1] at focus point */
  twilight: number;
  /** Diurnal land-sea thermal index [-1, +1] at focus point */
  thermalIndex: number;
  /** Direct sun light RGB */
  sunColor: Vec3;
  /** Direct moon light RGB */
  moonColor: Vec3;
  /** Local sky zenith RGB */
  zenithColor: Vec3;
  /** Local horizon scatter RGB */
  horizonColor: Vec3;
  /** Ambient hemisphere sky RGB */
  ambientSkyColor: Vec3;
  /** Ambient bounce RGB */
  ambientGroundColor: Vec3;
  /** Cloud cover [0, 1] */
  cloudCover: number;
  /** Atmospheric haze [0, 1] */
  haze: number;
}

export interface BuoyState {
  dir: Vec3;
  alt: number; // meters above PLANET_RADIUS
  vel3D: Vec3;
  radialVel: number;
  pitch: number;
  roll: number;
  yaw: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  heaveM: number;
  driftSpeedKnots: number;
  driftDirDeg: number;
  apparentWindDeg: number;
}

export interface SeaStateSummary {
  significantWaveHeightM: number;
  peakPeriodS: number;
  peakWavelengthM: number;
  fetchNm: number;
  dominantWaveFromDeg: number;
  swellFromDeg: number;
  swellHeightM: number;
  /** Physical wave age c_p / U10 (~0.4 young steep fetch-limited sea .. 1.2 mature .. >1.5 old swell) */
  waveAge: number;
  /** Significant wave steepness Hs / Lp */
  meanSteepness: number;
  spectrumFreqHz: Float32Array;
  spectrumDensity: Float32Array;
}

export interface BalticPresetLocation {
  id: string;
  name: string;
  subtitle: string;
  lat: number;
  lon: number;
  cameraYawDeg?: number;
}

export interface SimConfig {
  windSpeedKnots: number;
  windFromDeg: number;
  dynamicWeather: boolean;
  /** When true, weather varies regionally across the globe via live cyclones, cold/warm fronts & calm highs */
  localizedWeather: boolean;
  timeHours: number;
  timeScale: number;
  dayOfYear: number;
  cloudCover: number;
  haze: number;
  waveScale: number;
}
