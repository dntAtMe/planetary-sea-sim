import { BalticGeography, BALTIC_PRESETS } from './balticGeography';
import { LocalWeatherSample, PlanetaryPressureField } from './pressureField';
import { PlanetaryTemperatureField, ThermalSample } from './temperatureField';
import { MoistureSample, PlanetaryMoistureField } from './moistureField';
import { ConvectiveCellSystem, ConvectiveEnvSample } from './convectiveCells';
import { SphericalSwellGrid, SwellGridSample } from './swellGrid';
import { LightningEngine } from './lightningEngine';
import { SeaLevelEngine, SeaLevelSample } from './seaLevelEngine';
import { AtmosphereEngine } from './atmosphereEngine';
import { WindEngine } from './windEngine';
import { OceanWaveEngine } from './oceanWaveEngine';
import { BuoyPhysics } from './buoyPhysics';
import { YachtPhysicsEngine, YachtState } from './sailing/yachtPhysics';
import { BoatClassId, BoatSpec } from './sailing/boatSpecs';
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
  dot3,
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
 * Unified Miniature Earth Sea, Weather & Atmosphere Simulation Engine (100% renderer-independent).
 * Combines:
 *  - Two-Way Coupled Cyclones ('L'), Cold/Warm/Occluded Fronts, CAPE Thunderstorms, Orographic Lift & Rain Shadows
 *  - Air-Sea Thermodynamics: SST, Air Temp, Dew Point, Ekman Coastal Upwelling, MABL Stability, Sea-Effect Snow & Advection Fog
 *  - Charge-Separation Gated Lightning Engine (Intra-Cloud Sheet Flashes + Cloud-to-Sea Bolts + Delayed Thunder Cues)
 *  - 64x32 Spherical Swell Energy Propagation Grid + 48 Fixed-Azimuth JONSWAP Waves with Wave-Current Steepening
 *  - Full-Simulation Time Acceleration (Pause 0x -> 1x Real-Time -> 10x / 60x / 300x / 1200x Time-Lapse!)
 */
export class SeaSimulation {
  public readonly geography: BalticGeography;
  public readonly pressure: PlanetaryPressureField;
  public readonly temperature: PlanetaryTemperatureField;
  public readonly moisture: PlanetaryMoistureField;
  public readonly convectiveCells: ConvectiveCellSystem;
  public readonly atmosphere: AtmosphereEngine;
  public readonly wind: WindEngine;
  public readonly swellGrid: SphericalSwellGrid;
  public readonly lightning: LightningEngine;
  public readonly seaLevel: SeaLevelEngine;
  public readonly ocean: OceanWaveEngine;
  public readonly buoy: BuoyPhysics;
  public readonly yacht: YachtPhysicsEngine;
  /** Alias to `yacht` for backward compatibility with ocean wake/foam & chart callers */
  public readonly testHull: YachtPhysicsEngine;
  public readonly drifters: DriftBuoySystem;

  public readonly probes: WaterProbePin[] = [];
  private nextProbeId = 1;

  public config: SimConfig;
  public simTimeSec = 0;
  private lastBowSlamImpulseSec = -10;

  /** Active focus unit direction on the planet surface (tracks camera / sailing zone) */
  public focusDir: Vec3 = { x: 0, y: 0.45, z: 0.89 };

  constructor(initialConfig?: Partial<SimConfig>) {
    this.config = {
      windSpeedKnots: 18,
      windFromDeg: 245,
      dynamicWeather: true,
      localizedWeather: true,
      timeHours: 14.8,
      timeScale: 1,
      dayOfYear: 172,
      cloudCover: 0.44,
      haze: 0.24,
      waveScale: 1.0,
      ...initialConfig,
    };

    this.geography = new BalticGeography();
    this.pressure = new PlanetaryPressureField(this.geography);
    this.temperature = new PlanetaryTemperatureField(this.geography);
    this.moisture = new PlanetaryMoistureField(this.geography);
    this.convectiveCells = new ConvectiveCellSystem();

    // Two-way cross-coupling between pressure, temperature, advected PWAT moisture & convective cells
    this.pressure.attachTemperatureField(this.temperature);
    this.pressure.attachMoistureField(this.moisture);
    this.pressure.attachConvectiveCells(this.convectiveCells);
    this.temperature.attachMoistureField(this.moisture);
    this.temperature.attachConvectiveCells(this.convectiveCells);

    this.atmosphere = new AtmosphereEngine();
    this.wind = new WindEngine(this.geography, this.pressure, this.temperature);
    this.swellGrid = new SphericalSwellGrid(this.geography, this.wind, 0);
    this.lightning = new LightningEngine();
    this.seaLevel = new SeaLevelEngine();
    this.ocean = new OceanWaveEngine(this.geography, this.wind, this.swellGrid);
    this.ocean.attachTidalCurrentProvider((dir) => {
      const geo = this.geography.sampleDir(dir);
      const coastN = geo.coastSdf > -200 && geo.coastSdf < 0 ? this.geography.sampleCoastNormalLocal(dir) : undefined;
      return this.seaLevel.computeTidalCurrentAtDir(dir, this.atmosphere.state, geo, coastN);
    });
    this.buoy = new BuoyPhysics(this.geography, this.ocean, this.wind);
    this.yacht = new YachtPhysicsEngine(this.geography, this.ocean, this.wind, 'light-racer');
    this.testHull = this.yacht;
    this.drifters = new DriftBuoySystem(this.geography, this.ocean, this.wind);

    const start = BALTIC_PRESETS[0];
    this.teleportToLatLon(start.lat, start.lon);

    // Seed initial staggered discrete thunderstorm cells across high-CAPE tropical, afternoon & frontal zones
    this.convectiveCells.seedInitialCells(this.sampleConvectiveEnv);
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      this.config.localizedWeather,
      this.config.dayOfYear
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      this.config.localizedWeather
    );
  }

  private readonly sampleConvectiveEnv = (dir: Vec3): ConvectiveEnvSample => {
    const geo = this.geography.sampleDir(dir);
    const wx = this.sampleLocalWeatherAtDir(dir);
    const m = this.moisture.sampleAtDir(dir);
    const highSubsidence = wx.pressureHpa > 1018 ? Math.min(1, (wx.pressureHpa - 1018) / 16) : 0;
    return {
      cape: wx.cape,
      pwatMm: m.pwatMm,
      windEastMs: wx.windEastMs,
      windSouthMs: wx.windSouthMs,
      coldFront: wx.coldFrontStrength,
      highSubsidence,
      isLand: geo.isLand,
      sunElevation: dot3(normalize3(dir), this.atmosphere.state.sunDir),
    };
  };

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
      this.config.localizedWeather,
      this.config.dayOfYear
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
    this.ocean.seaLevelM = this.sampleSeaLevelAtDir(this.focusDir).seaLevelM;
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

  /** Spawns a localized Mature Cyclone & Thunderstorm Cold Front right onto the current focus area */
  public spawnStormHere(intensity = 1.0): void {
    this.config.localizedWeather = true;
    this.pressure.spawnStormFrontAt(this.focusDir, intensity);
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      true,
      this.config.dayOfYear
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
      true,
      this.config.dayOfYear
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
      true,
      this.config.dayOfYear
    );
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      true
    );
  }

  /** Immediately syncs sun declination, air/sea temperature, snowline & fronts after time-of-day or season changes (works even while Paused!) */
  public setTimeAndSeason(timeHours: number, dayOfYear: number): void {
    this.config.timeHours = ((timeHours % 24) + 24) % 24;
    this.config.dayOfYear = (((Math.round(dayOfYear) - 1) % 365) + 365) % 365 + 1;

    const focusWx = this.sampleLocalWeatherAtDir(this.focusDir);
    const localCloudForLight = this.config.localizedWeather ? focusWx.cloudCoverage : this.config.cloudCover;
    this.atmosphere.compute(
      this.config.timeHours,
      this.config.dayOfYear,
      this.focusDir,
      localCloudForLight,
      this.config.haze
    );
    // Refresh temperature first with updated sunDir & dayOfYear so pressure/CAPE/snowline read fresh thermal data!
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      this.config.localizedWeather
    );
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      this.config.localizedWeather,
      this.config.dayOfYear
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
    this.ocean.seaLevelM = this.sampleSeaLevelAtDir(this.focusDir).seaLevelM;
  }

  public setTimeHours(timeHours: number): void {
    this.setTimeAndSeason(timeHours, this.config.dayOfYear);
  }

  public setDayOfYear(dayOfYear: number): void {
    this.setTimeAndSeason(this.config.timeHours, dayOfYear);
  }

  /** Spawns a localized Warm-Core Hurricane / Typhoon right next to the current focus area */
  public spawnHurricaneHere(category = 3): void {
    this.config.localizedWeather = true;
    this.pressure.spawnTropicalCycloneAt(this.focusDir, category);
    this.temperature.forceRefresh(
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      true
    );
    this.pressure.forceRefresh(
      this.atmosphere.state.sunDir,
      this.simTimeSec,
      this.config.cloudCover,
      true,
      this.config.dayOfYear
    );
    this.swellGrid.refreshWindField(this.wind, this.simTimeSec);
  }

  public jumpToHurricane(): { lat: number; lon: number } {
    let ll = this.pressure.getBestTropicalLatLon(this.focusDir);
    if (!ll) {
      // If none currently active (e.g. deep off-season), spawn a fresh warm-ocean tropical cyclone in the summer hemisphere!
      const nhSummer = Math.cos(((this.config.dayOfYear - 188) / 365) * Math.PI * 2) >= 0;
      const seedDir = nhSummer ? latLonToDir(18.5, -62.0) : latLonToDir(-16.5, 154.0);
      this.pressure.spawnTropicalCycloneAt(seedDir, 3);
      ll = this.pressure.getBestTropicalLatLon(this.focusDir) ?? { lat: 18.5, lon: -62.0 };
    }
    this.teleportToLatLon(ll.lat, ll.lon);
    return dirToLatLon(this.focusDir);
  }

  public jumpToWeatherZone(type: 'L' | 'H'): { lat: number; lon: number } {
    const ll = this.pressure.getBestZoneLatLon(type, this.focusDir);
    this.teleportToLatLon(ll.lat, ll.lon);
    return dirToLatLon(this.focusDir);
  }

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
      const c = this.pressure.centers.find((sys) => sys.type === 'L') ?? this.pressure.centers[0];
      if (c) {
        c.lon = ((c.lon + 26 + 180) % 360) - 180;
        c.dir = latLonToDir(c.lat, c.lon);
      }
      this.pressure.forceRefresh(
        this.atmosphere.state.sunDir,
        this.simTimeSec,
        this.config.cloudCover,
        true,
        this.config.dayOfYear
      );
    }
  }

  /**
   * Full-Simulation Time-Scaled Step:
   *  - timeScale === 0 (Pause): Freezes waves, fronts, moisture, cells, clouds, lightning, currents & vessels cleanly!
   *  - timeScale > 0 (1x..1200x): Accelerates 24h cycle + calendar dayOfYear rollover, emergent cyclogenesis/hurricanes,
   *    advected PWAT moisture & 24h rainfall, 35-65min convective cells, SST upwelling, swell grid, wave growth & 6-DOF physics!
   */
  public step(dt: number): void {
    const realDt = Math.min(dt, 0.06);
    const scale = Math.max(0, this.config.timeScale);

    // Always compute atmosphere so manual time slider dragging updates lighting even while Paused!
    const focusWx = this.sampleLocalWeatherAtDir(this.focusDir);
    const localCloudForLight = this.config.localizedWeather ? focusWx.cloudCoverage : this.config.cloudCover;

    if (scale > 0) {
      const nextHours = this.config.timeHours + (realDt * scale) / 3600;
      if (nextHours >= 24) {
        const daysElapsed = Math.floor(nextHours / 24);
        this.config.dayOfYear = ((this.config.dayOfYear - 1 + daysElapsed) % 365) + 1;
        this.config.timeHours = nextHours - daysElapsed * 24;
      } else {
        this.config.timeHours = nextHours;
      }
    }

    this.atmosphere.compute(
      this.config.timeHours,
      this.config.dayOfYear,
      this.focusDir,
      localCloudForLight,
      this.config.haze
    );

    this.ocean.seaLevelM = this.sampleSeaLevelAtDir(this.focusDir).seaLevelM;
    if (scale <= 0) {
      // Keep focus tracking synced if user flies around a paused snapshot
      this.ocean.step(0, this.focusDir, this.simTimeSec, this.config.waveScale, 0);
      return;
    }

    // Multi-rate numerically stable time acceleration:
    //  - Waves roll up to 16x smoothly without strobing; wave energy grows/decays up to 300x to track rushing fronts!
    //  - Weather fronts, emergent cyclones/hurricanes, PWAT advection, convective cells, upwelling & swell scale up to 1200x!
    const wavePhaseDt = realDt * Math.min(scale, 16);
    const waveEnvDt = realDt * Math.min(scale, 300);
    this.simTimeSec += wavePhaseDt;

    this.moisture.step(
      realDt,
      scale,
      this.pressure,
      this.temperature,
      this.atmosphere.state.sunDir,
      this.config.dayOfYear,
      this.config.localizedWeather
    );

    this.convectiveCells.step(realDt, scale, this.sampleConvectiveEnv);

    this.pressure.step(
      realDt,
      this.simTimeSec,
      scale,
      this.atmosphere.state.sunDir,
      this.config.cloudCover,
      this.config.localizedWeather,
      this.config.dayOfYear,
      this.temperature
    );

    this.temperature.step(
      realDt,
      this.simTimeSec,
      this.config.dayOfYear,
      this.atmosphere.state.sunDir,
      this.pressure,
      this.config.localizedWeather,
      scale
    );

    this.wind.setSeaStateFeedback(this.ocean.summary.waveAge, this.ocean.summary.meanSteepness);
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

    this.swellGrid.step(realDt, this.wind, this.simTimeSec, scale);
    this.ocean.step(wavePhaseDt, this.focusDir, this.simTimeSec, this.config.waveScale, waveEnvDt);

    // Charge-separation gated thunderstorm lightning engine (local + fronts + hurricane eyewalls + discrete convective cells)
    this.lightning.step(
      realDt,
      this.simTimeSec,
      scale,
      this.focusDir,
      this.pressure,
      (dir) => {
        const wx = this.sampleLocalWeatherAtDir(dir);
        const th = this.sampleThermalAtDir(dir);
        return {
          precip: wx.precipitation,
          cloudType: wx.cloudType,
          cape: wx.cape,
          airTempC: th.airTempC,
        };
      },
      this.convectiveCells
    );

    // Sub-step 6-DOF rigid bodies safely (<= 0.04s per substep) with monotonic substep timestamps
    const yachtBaro = this.pressure.samplePressureHpa(this.yacht.state.dir, this.atmosphere.state.sunDir);
    const yachtAirC = this.sampleThermalAtDir(this.yacht.state.dir).airTempC;
    const bodyTotalDt = realDt * Math.min(scale, 12);
    const subSteps = Math.max(1, Math.min(8, Math.ceil(bodyTotalDt / 0.04)));
    const subDt = bodyTotalDt / subSteps;
    const frameStartTime = this.simTimeSec - wavePhaseDt;
    for (let s = 0; s < subSteps; s++) {
      const tSub = frameStartTime + ((s + 1) / subSteps) * wavePhaseDt;
      this.buoy.step(subDt, tSub);
      this.yacht.step(subDt, tSub, yachtBaro, yachtAirC);
      this.drifters.step(subDt, tSub);
    }

    // Two-way hull-to-ocean coupling: Ochi-Motter bow slamming launches a physical radial splash wave!
    if (this.yacht.state.slamIntensity > 0.28 && this.simTimeSec - this.lastBowSlamImpulseSec > 0.65) {
      const yst = this.yacht.state;
      const yf = getTangentFrame(yst.dir);
      const sh = Math.sin(yst.headingRad);
      const ch = Math.cos(yst.headingRad);
      const bowOff = (this.yacht.spec.loaM * 0.44) / PLANET_RADIUS;
      const bowDir = normalize3({
        x: yst.dir.x + (yf.east.x * sh + yf.north.x * ch) * bowOff,
        y: yst.dir.y + (yf.east.y * sh + yf.north.y * ch) * bowOff,
        z: yst.dir.z + (yf.east.z * sh + yf.north.z * ch) * bowOff,
      });
      this.ocean.addImpulse(bowDir, this.simTimeSec, Math.min(0.65, yst.slamIntensity * 0.52));
      this.lastBowSlamImpulseSec = this.simTimeSec;
    }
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

  public sampleMoistureAtDir(dir: Vec3): MoistureSample {
    return this.moisture.sampleAtDir(dir);
  }

  public sampleSeaLevelAtDir(dir: Vec3): SeaLevelSample {
    const geo = this.geography.sampleDir(dir);
    const wx = this.sampleLocalWeatherAtDir(dir);
    const coastN = geo.coastSdf > -220 && geo.coastSdf < 60 ? this.geography.sampleCoastNormalLocal(dir) : undefined;
    return this.seaLevel.sampleAtDir(dir, this.atmosphere.state, wx, geo, coastN);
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

  public getTestHullState(): YachtState {
    return this.yacht.state;
  }

  public getYachtState(): YachtState {
    return this.yacht.state;
  }

  public getBoatSpec(): BoatSpec {
    return this.yacht.spec;
  }

  public setBoatClass(id: BoatClassId): void {
    this.yacht.setBoatClass(id);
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
