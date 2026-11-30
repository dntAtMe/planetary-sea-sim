import { OceanWaveEngine } from './oceanWaveEngine';
import { WindEngine } from './windEngine';
import { BalticGeography } from './balticGeography';
import { BuoyState, Vec3 } from './types';
import { clamp, normalizeAngleDeg } from './noise';
import { PLANET_RADIUS, advanceOnSphere, dot3, getTangentFrame, normalize3 } from './planetMath';

const MS_TO_KNOTS = 1.943844;

/**
 * 6-DOF spherical oceanographic telemetry buoy riding the curved miniature planet sea.
 */
export class BuoyPhysics {
  public state: BuoyState;
  private ocean: OceanWaveEngine;
  private wind: WindEngine;
  private geography: BalticGeography;

  constructor(geography: BalticGeography, ocean: OceanWaveEngine, wind: WindEngine) {
    this.geography = geography;
    this.ocean = ocean;
    this.wind = wind;

    this.state = {
      dir: { x: 0, y: 0.45, z: 0.89 },
      alt: 0,
      vel3D: { x: 0, y: 0, z: 0 },
      radialVel: 0,
      pitch: 0,
      roll: 0,
      yaw: 0,
      pitchVel: 0,
      rollVel: 0,
      yawVel: 0,
      heaveM: 0,
      driftSpeedKnots: 0,
      driftDirDeg: 0,
      apparentWindDeg: 0,
    };
  }

  public placeAt(dir: Vec3, simTimeSec: number): void {
    const u = normalize3(dir);
    const s = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    this.state.dir = u;
    this.state.alt = s.height;
    this.state.vel3D = { ...s.current3D };
    this.state.radialVel = 0;
    this.state.pitch = 0;
    this.state.roll = 0;
    this.state.pitchVel = 0;
    this.state.rollVel = 0;
  }

  public step(dt: number, simTimeSec: number): BuoyState {
    const hDt = Math.min(dt, 0.05);
    const st = this.state;
    const u = st.dir;
    const frame = getTangentFrame(u);

    const eps = 1.35 / PLANET_RADIUS;
    const dN = normalize3({ x: u.x + frame.north.x * eps, y: u.y + frame.north.y * eps, z: u.z + frame.north.z * eps });
    const dS = normalize3({ x: u.x + frame.south.x * eps, y: u.y + frame.south.y * eps, z: u.z + frame.south.z * eps });
    const dE = normalize3({ x: u.x + frame.east.x * eps, y: u.y + frame.east.y * eps, z: u.z + frame.east.z * eps });
    const dW = normalize3({ x: u.x - frame.east.x * eps, y: u.y - frame.east.y * eps, z: u.z - frame.east.z * eps });

    const sC = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    const sN = this.ocean.sampleSurfaceAtDir(dN, simTimeSec);
    const sS = this.ocean.sampleSurfaceAtDir(dS, simTimeSec);
    const sE = this.ocean.sampleSurfaceAtDir(dE, simTimeSec);
    const sW = this.ocean.sampleSurfaceAtDir(dW, simTimeSec);

    const avgY = (sC.height * 2 + sN.height + sS.height + sE.height + sW.height) / 6;
    // Basis (east=+X, up=+Y, south=+Z): +pitch lifts North (-Z); +roll lifts East (+X)
    const targetPitch = Math.atan2(sN.height - sS.height, 2.7) * 0.88;
    const targetRoll = Math.atan2(sE.height - sW.height, 2.7) * 0.88;

    const heaveAccel = (avgY - st.alt) * 26.0 + (sC.orbitalUp - st.radialVel) * 4.8;
    st.radialVel += heaveAccel * hDt;
    st.alt += st.radialVel * hDt;
    st.heaveM = st.alt;

    st.pitchVel += ((targetPitch - st.pitch) * 18.0 - st.pitchVel * 3.8) * hDt;
    st.rollVel += ((targetRoll - st.roll) * 18.0 - st.rollVel * 3.8) * hDt;
    st.pitch = clamp(st.pitch + st.pitchVel * hDt, -0.75, 0.75);
    st.roll = clamp(st.roll + st.rollVel * hDt, -0.75, 0.75);

    const windAtBuoy = this.wind.sampleWindAtDir(u, 2.5, simTimeSec);
    // Gentle 6-DOF hydrodynamic/wind-vane yaw alignment so buoy slowly weathervanes in sea & breeze
    const desiredYaw = -(windAtBuoy.fromDeg * Math.PI) / 180;
    let yawErr = (desiredYaw - st.yaw + Math.PI * 3) % (Math.PI * 2) - Math.PI;
    st.yawVel += (yawErr * 0.35 - st.yawVel * 1.45) * hDt;
    st.yaw += st.yawVel * hDt;

    const targetVx = sC.current3D.x + sC.stokesDrift3D.x + sC.orbitalVel.x * 0.32 + windAtBuoy.vel3D.x * 0.025;
    const targetVy = sC.current3D.y + sC.stokesDrift3D.y + sC.orbitalVel.y * 0.32 + windAtBuoy.vel3D.y * 0.025;
    const targetVz = sC.current3D.z + sC.stokesDrift3D.z + sC.orbitalVel.z * 0.32 + windAtBuoy.vel3D.z * 0.025;

    const dragK = Math.min(1, hDt * 2.4);
    st.vel3D.x += (targetVx - st.vel3D.x) * dragK;
    st.vel3D.y += (targetVy - st.vel3D.y) * dragK;
    st.vel3D.z += (targetVz - st.vel3D.z) * dragK;

    // Keep velocity strictly tangent to sphere
    const vn = dot3(st.vel3D, u);
    st.vel3D.x -= vn * u.x;
    st.vel3D.y -= vn * u.y;
    st.vel3D.z -= vn * u.z;

    const nextDir = advanceOnSphere(u, st.vel3D, hDt, PLANET_RADIUS);
    const nextGeo = this.geography.sampleDir(nextDir);
    if (!nextGeo.isLand && nextGeo.depth > 1.5) {
      st.dir = nextDir;
    } else {
      st.vel3D.x *= -0.3;
      st.vel3D.y *= -0.3;
      st.vel3D.z *= -0.3;
    }

    const vE = dot3(st.vel3D, frame.east);
    const vN = dot3(st.vel3D, frame.north);
    const driftMs = Math.hypot(vE, vN);
    st.driftSpeedKnots = driftMs * MS_TO_KNOTS;
    st.driftDirDeg = driftMs > 0.01 ? normalizeAngleDeg((Math.atan2(vE, vN) * 180) / Math.PI) : 0;

    const appE = windAtBuoy.vx - vE;
    const appN = -windAtBuoy.vz - vN;
    st.apparentWindDeg = normalizeAngleDeg((Math.atan2(-appE, -appN) * 180) / Math.PI);

    return st;
  }
}
