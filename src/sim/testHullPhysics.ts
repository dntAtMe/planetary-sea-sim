import { BalticGeography } from './balticGeography';
import { OceanWaveEngine } from './oceanWaveEngine';
import { WindEngine } from './windEngine';
import { Vec3 } from './types';
import { clamp, normalizeAngleDeg } from './noise';
import { PLANET_RADIUS, advanceOnSphere, dot3, getTangentFrame, normalize3 } from './planetMath';

const MS_TO_KNOTS = 1.943844;

export interface TestHullState {
  active: boolean;
  dir: Vec3;
  alt: number;
  vel3D: Vec3;
  radialVel: number;
  headingRad: number; // 0 = Local North, pi/2 = Local East
  pitch: number;
  roll: number;
  pitchVel: number;
  rollVel: number;
  yawVel: number;
  speedThroughWaterKnots: number;
  speedOverGroundKnots: number;
  heelDeg: number;
  sailsUp: boolean;
  rudderInput: number;
  boomAngleRad: number;
}

/**
 * 9-meter Baltic Sailboat 6-DOF Test Hull operating seamlessly on the curved miniature planet.
 * Samples spherical waves at 5 hull buoyancy stations + masthead wind for authentic
 * pitching, wind heeling, keel leeway resistance, wave surfing, and rudder steering!
 */
export class TestHullPhysics {
  public state: TestHullState;
  private geography: BalticGeography;
  private ocean: OceanWaveEngine;
  private wind: WindEngine;

  constructor(geography: BalticGeography, ocean: OceanWaveEngine, wind: WindEngine) {
    this.geography = geography;
    this.ocean = ocean;
    this.wind = wind;

    this.state = {
      active: true,
      dir: { x: 0, y: 0.45, z: 0.89 },
      alt: 0,
      vel3D: { x: 0, y: 0, z: 0 },
      radialVel: 0,
      headingRad: (320 * Math.PI) / 180,
      pitch: 0,
      roll: 0,
      pitchVel: 0,
      rollVel: 0,
      yawVel: 0,
      speedThroughWaterKnots: 0,
      speedOverGroundKnots: 0,
      heelDeg: 0,
      sailsUp: true,
      rudderInput: 0,
      boomAngleRad: 0.45,
    };
  }

  public placeAt(dir: Vec3, headingRad: number, simTimeSec: number): void {
    const u = normalize3(dir);
    const s = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    this.state.dir = u;
    this.state.alt = s.height;
    this.state.vel3D = { ...s.current3D };
    this.state.radialVel = 0;
    this.state.headingRad = headingRad;
    this.state.pitch = 0;
    this.state.roll = 0;
    this.state.pitchVel = 0;
    this.state.rollVel = 0;
    this.state.yawVel = 0;
  }

  public step(dt: number, simTimeSec: number): TestHullState {
    const st = this.state;
    if (!st.active) return st;
    const hDt = Math.min(dt, 0.05);

    const u = st.dir;
    const frame = getTangentFrame(u);

    // Local boat Forward & Starboard unit 3D tangent vectors on the sphere
    const sh = Math.sin(st.headingRad);
    const ch = Math.cos(st.headingRad);
    const fwd: Vec3 = {
      x: frame.east.x * sh + frame.north.x * ch,
      y: frame.east.y * sh + frame.north.y * ch,
      z: frame.east.z * sh + frame.north.z * ch,
    };
    const rgt: Vec3 = {
      x: frame.east.x * ch - frame.north.x * sh,
      y: frame.east.y * ch - frame.north.y * sh,
      z: frame.east.z * ch - frame.north.z * sh,
    };

    const epsL = 4.1 / PLANET_RADIUS;
    const epsB = 1.45 / PLANET_RADIUS;
    const dBow = normalize3({ x: u.x + fwd.x * epsL, y: u.y + fwd.y * epsL, z: u.z + fwd.z * epsL });
    const dStern = normalize3({ x: u.x - fwd.x * epsL, y: u.y - fwd.y * epsL, z: u.z - fwd.z * epsL });
    const dPort = normalize3({ x: u.x - rgt.x * epsB, y: u.y - rgt.y * epsB, z: u.z - rgt.z * epsB });
    const dStbd = normalize3({ x: u.x + rgt.x * epsB, y: u.y + rgt.y * epsB, z: u.z + rgt.z * epsB });

    const sCenter = this.ocean.sampleSurfaceAtDir(u, simTimeSec);
    const sBow = this.ocean.sampleSurfaceAtDir(dBow, simTimeSec);
    const sStern = this.ocean.sampleSurfaceAtDir(dStern, simTimeSec);
    const sPort = this.ocean.sampleSurfaceAtDir(dPort, simTimeSec);
    const sStbd = this.ocean.sampleSurfaceAtDir(dStbd, simTimeSec);

    const waterY = (sCenter.height * 2 + sBow.height + sStern.height + sPort.height + sStbd.height) / 6;
    const wavePitch = Math.atan2(sBow.height - sStern.height, 8.2);
    const waveRoll = Math.atan2(sPort.height - sStbd.height, 2.9);

    // Apparent wind at sail center-of-effort (6.5m)
    const windSail = this.wind.sampleWindAtDir(u, 6.5, simTimeSec);
    const aw3: Vec3 = {
      x: windSail.vel3D.x - st.vel3D.x,
      y: windSail.vel3D.y - st.vel3D.y,
      z: windSail.vel3D.z - st.vel3D.z,
    };
    const awFwd = dot3(aw3, fwd);
    const awRgt = dot3(aw3, rgt);
    const awSpeed = Math.hypot(awFwd, awRgt);

    let thrustAccel = 0;
    let sideWindForce = 0;
    let windHeelTorque = 0;

    if (st.sailsUp && awSpeed > 0.4) {
      const relWindFromBow = Math.atan2(-awRgt, -awFwd);
      const absAngle = Math.abs(relWindFromBow);
      const signSide = relWindFromBow >= 0 ? 1 : -1;

      const driveCoeff =
        absAngle < 0.55
          ? 0.0
          : Math.sin(clamp((absAngle - 0.35) * 0.92, 0, Math.PI)) * 0.55 + (absAngle > 2.2 ? 0.28 : 0.0);
      const sideCoeff = Math.sin(absAngle) * 0.65 * signSide;

      const qDyn = 0.0085 * awSpeed * awSpeed;
      thrustAccel = qDyn * driveCoeff * 2.2;
      sideWindForce = qDyn * sideCoeff * 0.45;
      windHeelTorque = -sideCoeff * Math.min(awSpeed * awSpeed * 0.0042, 0.58);

      const targetBoom = -signSide * clamp((absAngle - 0.35) * 0.52, 0.12, 1.32);
      st.boomAngleRad += (targetBoom - st.boomAngleRad) * (1 - Math.exp(-hDt * 4.0));
    } else {
      sideWindForce = awRgt * 0.015;
      thrustAccel = awFwd * 0.012;
      windHeelTorque = -awRgt * 0.008;
    }

    const heaveAccel = (waterY - st.alt) * 20.0 + (sCenter.orbitalUp - st.radialVel) * 4.2;
    st.radialVel += heaveAccel * hDt;
    st.alt += st.radialVel * hDt;

    st.pitchVel += ((wavePitch - st.pitch) * 14.0 - st.pitchVel * 3.4) * hDt;
    st.rollVel += ((waveRoll + windHeelTorque - st.roll) * 11.5 - st.rollVel * 2.6) * hDt;
    st.pitch = clamp(st.pitch + st.pitchVel * hDt, -0.58, 0.58);
    st.roll = clamp(st.roll + st.rollVel * hDt, -0.78, 0.78);

    // Hydrodynamics in boat frame
    const waterVel3: Vec3 = {
      x: sCenter.current3D.x + sCenter.orbitalVel.x * 0.32,
      y: sCenter.current3D.y + sCenter.orbitalVel.y * 0.32,
      z: sCenter.current3D.z + sCenter.orbitalVel.z * 0.32,
    };
    const rel3: Vec3 = {
      x: st.vel3D.x - waterVel3.x,
      y: st.vel3D.y - waterVel3.y,
      z: st.vel3D.z - waterVel3.z,
    };
    const vFwd = dot3(rel3, fwd);
    const vSide = dot3(rel3, rgt);

    const fwdDrag = -vFwd * (0.28 + 0.09 * Math.abs(vFwd));
    const keelDrag = -vSide * 3.4;
    const waveSurfAccel = -Math.sin(wavePitch) * 2.4;

    const aFwd = thrustAccel + fwdDrag + waveSurfAccel;
    const aSide = sideWindForce + keelDrag;

    st.vel3D.x += (fwd.x * aFwd + rgt.x * aSide) * hDt;
    st.vel3D.y += (fwd.y * aFwd + rgt.y * aSide) * hDt;
    st.vel3D.z += (fwd.z * aFwd + rgt.z * aSide) * hDt;

    // Project velocity strictly tangent to sphere
    const vn = dot3(st.vel3D, u);
    st.vel3D.x -= vn * u.x;
    st.vel3D.y -= vn * u.y;
    st.vel3D.z -= vn * u.z;

    const rudderAuth = clamp(Math.abs(vFwd) * 0.45, 0.15, 1.4);
    const weatherHelm = -st.roll * 0.18;
    st.yawVel += (st.rudderInput * 1.15 * rudderAuth + weatherHelm - st.yawVel * 2.4) * hDt;
    st.headingRad = (st.headingRad + st.yawVel * hDt) % (Math.PI * 2);
    if (st.headingRad < 0) st.headingRad += Math.PI * 2;

    const nextDir = advanceOnSphere(u, st.vel3D, hDt, PLANET_RADIUS);
    const nextGeo = this.geography.sampleDir(nextDir);
    if (!nextGeo.isLand && nextGeo.depth > 2.2) {
      st.dir = nextDir;
    } else {
      st.vel3D.x *= -0.35;
      st.vel3D.y *= -0.35;
      st.vel3D.z *= -0.35;
      st.headingRad += 0.65;
    }

    st.speedThroughWaterKnots = Math.hypot(vFwd, vSide) * MS_TO_KNOTS;
    st.speedOverGroundKnots = Math.hypot(st.vel3D.x, st.vel3D.y, st.vel3D.z) * MS_TO_KNOTS;
    st.heelDeg = (st.roll * 180) / Math.PI;
    return st;
  }

  public getHeadingDeg(): number {
    return normalizeAngleDeg((this.state.headingRad * 180) / Math.PI);
  }
}
