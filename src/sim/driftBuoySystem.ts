import { BalticGeography } from './balticGeography';
import { OceanWaveEngine } from './oceanWaveEngine';
import { WindEngine } from './windEngine';
import { Vec3 } from './types';
import { PLANET_RADIUS, advanceOnSphere, dot3, normalize3 } from './planetMath';

export interface DriftBuoy {
  id: number;
  dir: Vec3;
  alt: number;
  vel3D: Vec3;
  radialVel: number;
  normal: Vec3;
  age: number;
  trailDirs: Vec3[];
  trailAccum: number;
}

const MAX_DRIFTERS = 14;
const TRAIL_POINTS = 28;

/**
 * Interactive dropped drifter buoys floating & leaving luminous current trails on the curved globe.
 */
export class DriftBuoySystem {
  public readonly drifters: DriftBuoy[] = [];
  private nextId = 1;
  private geography: BalticGeography;
  private ocean: OceanWaveEngine;
  private wind: WindEngine;

  constructor(geography: BalticGeography, ocean: OceanWaveEngine, wind: WindEngine) {
    this.geography = geography;
    this.ocean = ocean;
    this.wind = wind;
  }

  public dropAt(dir: Vec3, simTimeSec: number): DriftBuoy {
    let u = normalize3(dir);
    if (this.geography.sampleDir(u).isLand) {
      u = this.geography.clampDirToNearestWater(u);
    }

    const s = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    this.ocean.addImpulse(u, simTimeSec, 0.45);

    const drifter: DriftBuoy = {
      id: this.nextId++,
      dir: u,
      alt: s.height + 0.6,
      vel3D: { ...s.current3D },
      radialVel: -1.8,
      normal: { ...u },
      age: 0,
      trailDirs: [{ ...u }],
      trailAccum: 0,
    };

    if (this.drifters.length >= MAX_DRIFTERS) this.drifters.shift();
    this.drifters.push(drifter);
    return drifter;
  }

  public clear(): void {
    this.drifters.length = 0;
  }

  public step(dt: number, simTimeSec: number): void {
    const hDt = Math.min(dt, 0.05);
    for (let i = 0; i < this.drifters.length; i++) {
      const d = this.drifters[i];
      d.age += hDt;

      const s = this.ocean.sampleSurfaceAtDir(d.dir, simTimeSec);
      const w = this.wind.sampleWindAtDir(d.dir, 1.2, simTimeSec);

      const heaveAccel = (s.height - d.alt) * 32.0 + (s.orbitalUp - d.radialVel) * 5.2;
      d.radialVel += heaveAccel * hDt;
      d.alt += d.radialVel * hDt;
      d.normal = s.normal;

      const tvx = s.current3D.x + s.stokesDrift3D.x + s.orbitalVel.x * 0.38 + w.vel3D.x * 0.02;
      const tvy = s.current3D.y + s.stokesDrift3D.y + s.orbitalVel.y * 0.38 + w.vel3D.y * 0.02;
      const tvz = s.current3D.z + s.stokesDrift3D.z + s.orbitalVel.z * 0.38 + w.vel3D.z * 0.02;
      const k = Math.min(1, hDt * 3.5);
      d.vel3D.x += (tvx - d.vel3D.x) * k;
      d.vel3D.y += (tvy - d.vel3D.y) * k;
      d.vel3D.z += (tvz - d.vel3D.z) * k;

      const vn = dot3(d.vel3D, d.dir);
      d.vel3D.x -= vn * d.dir.x;
      d.vel3D.y -= vn * d.dir.y;
      d.vel3D.z -= vn * d.dir.z;

      const nextDir = advanceOnSphere(d.dir, d.vel3D, hDt, PLANET_RADIUS);
      if (!this.geography.sampleDir(nextDir).isLand) {
        d.dir = nextDir;
      }

      d.trailAccum += hDt;
      if (d.trailAccum >= 0.45) {
        d.trailAccum = 0;
        d.trailDirs.push({ ...d.dir });
        if (d.trailDirs.length > TRAIL_POINTS) d.trailDirs.shift();
      }
    }
  }
}
