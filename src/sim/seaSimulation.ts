import { BalticGeography, BALTIC_PRESETS } from './balticGeography';
import { LocalWeatherSample, PlanetaryPressureField } from './pressureField';
import { PlanetaryTemperatureField, ThermalSample } from './temperatureField';
import { SphericalSwellGrid, SwellGridSample } from './swellGrid';
import { AtmosphereEngine } from './atmosphereEngine';
import { WindEngine } from './windEngine';
import { OceanWaveEngine } from './oceanWaveEngine';
import { BuoyPhysics } from './buoyPhysics';
import { TestHullPhysics, TestHullState } from './testHullPhysics';
import { DriftBuoySystem } from './driftBuoySystem';
import {
  AtmosphereState,
  BuoyState,
  GeographySample,
  LatLon,
  SeaStateSummary,
  SimConfig,
  SurfaceSample,
  Vec3,
  WindSample,
} from './types';
import {
  PLANET_RADIUS,
  dirToLatLon,
  getTangentFrame,
  latLonToDir,
  normalize3,
} from './planetMath';

export interface WaterProbePin {
  id: number;
  dir: Vec3;
}

const MAX_PROBES = 6;

/**
 * Unified Miniature Baltic Planet Sea Simulation Engine (100% renderer-independent).
 * Combines:
 *  - Localized Cyclones ('L'), Cold/Warm Fronts, Rain Squalls & Calm Highs ('H')
 *  - Air-Sea Thermodynamics: SST, Air Temp, Dew Point, Ekman Coastal Upwelling, MABL Stability & Advection Sea Fog
 *  - 64x32 Spherical Swell Energy Propagation Grid (distant storm groundswell crossing basins!)
 *  - 48 Fixed-Azimuth JONSWAP Waves with Wave-Current Steepening & H/d > 0.78 Breaking Shore Plungers
 *  - 6-DOF Test Sailboat Hull, ODAS Buoy, Floating Drifters & Fixed Multi-Point World Probes
 */
export class SeaSimulation {
  public readonly geography: BalticGeography;
  public readonly pressure: PlanetaryPressureField;
  public readonly temperature: PlanetaryTemperatureField;
  public readonly atmosphere: AtmosphereEngine;
  public readonly wind: WindEngine;
  public readonly swellGrid: SphericalSwellGrid;
  public readonly ocean: OceanWaveEngine;
  public readonly buoy: BuoyPhysics;
  public readonly testHull: TestHullPhysics;
  public readonly drifters: DriftBuoySystem;

  public readonly probes: WaterProbePin[] = [];
  private nextProbeId = 1;

  public config: SimConfig;
  public simTimeSec = 0;

  /** Active focus unit direction on the planet surface (tracks camera / sailing zone) */
  public focusDir: Vec3 = { x: 0, y: 0.45, z: 0.89 };

  constructor(initialConfig?: Partial<SimConfig>) {
    this.config = {
      windSpeedKnots: 18,
      windFromDeg: 245,
      dynamicWeather: true,
      localizedWeather: true,
      timeHours: 14.8,
      timeScale: 120,
      dayOfYear: 172,
      cloudCover: 0.44,
      haze: 0.24,
      waveScale: 1.0,
      ...initialConfig,
    };

    this.geography = new BalticGeography();
    this.pressure = new PlanetaryPressureField(this.geography);
    this.temperature = new PlanetaryTemperatureField(this.geography);
    this.atmosphere = new AtmosphereEngine();
    this.wind = new WindEngine(this.geography, this.pressure, this.temperature);
    this.swellGrid = new SphericalSwellGrid(this.geography, this.wind, 0);
    this.ocean = new OceanWaveEngine(this.geography, this.wind, this.swellGrid);
    this.buoy = new BuoyPhysics(this.geography, this.ocean, this.wind);
    this.testHull = new TestHullPhysics(this.geography, this.ocean, this.wind);
    this.drifters = new DriftBuoySystem(this.geography, this.ocean, this.wind);

    const start = BALTIC_PRESETS[0];
    this.teleportToLatLon(start.lat, start.lon);
  }

  public teleportToLatLon(lat: number, lon: number): void {
    this.teleportToDir(latLonToDir(lat, lon));
  }

  public teleportToDir(rawDir: Vec3): void {
    const safe = this.geography.clampDirToNearestWater(rawDir);
    this.focusDir = safe;

    this.atmosphere.compute(
      this.config.timeHours,
      this.config.dayOfYear,
      this.focusDir,
      this.config.cloudCover,
      this.config.haze
    );
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      this.config.localizedWeather
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      this.config.localizedWeather
    );
    this.wind.update(
      this.simTimeSec,
      this.config.windSpeedKnots,
      this.config.windFromDeg,
      this.config.dynamicWeather,
      this.config.localizedWeather,
      this.atmosphere.state.sunDir,
      this.config.cloudCover,
      this.config.dayOfYear
    );
    this.ocean.snapToState(this.focusDir, this.config.windSpeedKnots, this.config.windFromDeg);

    const frame = getTangentFrame(this.focusDir);
    const offsetDir = (eastM: number, northM: number): Vec3 =>
      normalize3({
        x: this.focusDir.x + (frame.east.x * eastM + frame.north.x * northM) / PLANET_RADIUS,
        y: this.focusDir.y + (frame.east.y * eastM + frame.north.y * northM) / PLANET_RADIUS,
        z: this.focusDir.z + (frame.east.z * eastM + frame.north.z * northM) / PLANET_RADIUS,
      });

    this.buoy.placeAt(offsetDir(-11, 14), this.simTimeSec);
    this.testHull.placeAt(offsetDir(5, 18), (325 * Math.PI) / 180, this.simTimeSec);
  }

  /** Spawns a localized Cyclone & Cold Front right onto the current focus area */
  public spawnStormHere(intensity = 1.0): void {
    this.config.localizedWeather = true;
    this.pressure.spawnStormFrontAt(this.focusDir, intensity);
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      true
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      true
    );
    this.swellGrid.refreshWindField(this.wind, this.simTimeSec);
  }

  /** Spawns a crystal-clear Calm High-Pressure Anticyclone right over the current focus area */
  public spawnCalmHere(): void {
    this.config.localizedWeather = true;
    this.pressure.spawnCalmHighAt(this.focusDir);
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      true
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      true
    );
  }

  /** Positions a breezy frontal edge over the current focus area */
  public spawnBreezeHere(targetKnots: number): void {
    this.config.localizedWeather = true;
    this.pressure.spawnSailingFrontEdgeAt(this.focusDir, targetKnots);
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      true
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      true
    );
  }

  /** Jumps camera/vessel directly into the nearest active Storm Front ('L') or Calm High ('H') */
  public jumpToWeatherZone(type: 'L' | 'H'): { lat: number; lon: number } {
    const ll = this.pressure.getBestZoneLatLon(type, this.focusDir);
    this.teleportToLatLon(ll.lat, ll.lon);
    return dirToLatLon(this.focusDir);
  }

  /** Jumps camera/vessel directly to the strongest active coastal Ekman upwelling Sea-Fog Bank! */
  public jumpToFogBank(): { lat: number; lon: number } {
    const ll = this.temperature.getBestFogBankLatLon(this.focusDir);
    this.teleportToLatLon(ll.lat, ll.lon);
    return dirToLatLon(this.focusDir);
  }

  public setFocusDir(dir: Vec3): void {
    this.focusDir = normalize3(dir);
  }

  public dropSplash(dir: Vec3, strength = 1.1): void {
    this.ocean.addImpulse(dir, this.simTimeSec, strength);
  }

  public dropDrifter(dir: Vec3): void {
    this.drifters.dropAt(dir, this.simTimeSec);
  }

  public placeProbe(dir: Vec3): WaterProbePin {
    const safeDir = this.geography.clampDirToNearestWater(dir);
    const pin: WaterProbePin = { id: this.nextProbeId++, dir: safeDir };
    if (this.probes.length >= MAX_PROBES) this.probes.shift();
    this.probes.push(pin);
    return pin;
  }

  public clearProbes(): void {
    this.probes.length = 0;
  }

  public triggerCrossSea(): void {
    const nextDir = this.ocean.triggerCrossSeaShift(this.config.windFromDeg);
    this.config.windFromDeg = Math.round(nextDir);
    if (this.config.localizedWeather) {
      const c = this.pressure.centers[0];
      c.lon = ((c.lon + 26 + 180) % 360) - 180;
      c.dir = latLonToDir(c.lat, c.lon);
      this.pressure.forceRefresh(this.atmosphere.state.sunDir, this.simTimeSec, this.config.cloudCover, true);
    }
  }

  public step(dt: number): void {
    const safeDt = Math.min(dt, 0.08);
    this.simTimeSec += safeDt;

    if (this.config.timeScale > 0) {
      this.config.timeHours = (this.config.timeHours + (safeDt * this.config.timeScale) / 3600) % 24;
    }

    const focusWx = this.sampleLocalWeatherAtDir(this.focusDir);
    const localCloudForLight = this.config.localizedWeather ? focusWx.cloudCoverage : this.config.cloudCover;

    this.atmosphere.compute(
      this.config.timeHours,
      this.config.dayOfYear,
      this.focusDir,
      localCloudForLight,
      this.config.haze
    );

    this.pressure.step(
      safeDt,
      this.simTimeSec,
      this.config.timeScale,
      this.atmosphere.state.sunDir,
      this.config.cloudCover,
      this.config.localizedWeather
    );

    this.temperature.step(
      safeDt,
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      this.config.localizedWeather
    );

    this.wind.update(
      this.simTimeSec,
      this.config.windSpeedKnots,
      this.config.windFromDeg,
      this.config.dynamicWeather,
      this.config.localizedWeather,
      this.atmosphere.state.sunDir,
      this.config.cloudCover,
      this.config.dayOfYear
    );

    this.swellGrid.step(safeDt, this.wind, this.simTimeSec, this.config.timeScale);
    this.ocean.step(safeDt, this.focusDir, this.simTimeSec, this.config.waveScale);
    this.buoy.step(safeDt, this.simTimeSec);
    this.testHull.step(safeDt, this.simTimeSec);
    this.drifters.step(safeDt, this.simTimeSec);
  }

  public sampleLocalWeatherAtDir(dir: Vec3): LocalWeatherSample {
    const geo = this.geography.sampleDir(dir);
    const landMask = geo.coastSdf > -24 ? Math.min(1, Math.max(0, (geo.coastSdf + 24) / 62)) : 0;
    return this.pressure.sampleAtDir(
      dir,
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      landMask,
      this.config.cloudCover,
      this.config.localizedWeather
    );
  }

  public sampleThermalAtDir(dir: Vec3): ThermalSample {
    const wx = this.sampleLocalWeatherAtDir(dir);
    return this.temperature.sampleAtDir(
      dir,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      wx,
      this.simTimeSec,
      this.pressure,
      this.config.localizedWeather
    );
  }

  public sampleSwellAtDir(dir: Vec3): SwellGridSample {
    return this.swellGrid.sampleAtDir(dir);
  }

  public getFocusLatLon(): LatLon {
    return dirToLatLon(this.focusDir);
  }

  public getAtmosphere(): AtmosphereState {
    return this.atmosphere.state;
  }

  public getSeaSummary(): SeaStateSummary {
    return this.ocean.summary;
  }

  public getBuoyState(): BuoyState {
    return this.buoy.state;
  }

  public getTestHullState(): TestHullState {
    return this.testHull.state;
  }

  public sampleGeographyAtDir(dir: Vec3): GeographySample {
    return this.geography.sampleDir(dir);
  }

  public sampleWindAtDir(dir: Vec3, altitudeM = 10.0): WindSample {
    return this.wind.sampleWindAtDir(dir, altitudeM, this.simTimeSec);
  }

  public sampleSurfaceAtDir(dir: Vec3): SurfaceSample {
    return this.ocean.sampleSurfaceAtDir(dir, this.simTimeSec);
  }

  public sampleCurrentAtDir(dir: Vec3): { vx: number; vz: number; vel3D: Vec3 } {
    return this.ocean.sampleCurrentAtDir(dir, this.simTimeSec);
  }
}
