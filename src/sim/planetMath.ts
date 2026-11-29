import { Vec3 } from './types';
import { clamp } from './noise';

/**
 * Miniature Planet physical constants (meters).
 * Carefully proportioned so:
 *  - Sea-level waves (up to 7m in storm) & 9m sailboat feel grounded and realistic
 *  - Clouds (155m-265m) are thrilling to fly through AND hug the globe naturally from orbit
 *  - Atmosphere (480m outer rim, ~18% of radius) renders a crisp, realistic sapphire limb in space
 */
export const PLANET_RADIUS = 2600.0;          // 5.2 km diameter miniature sea planet
export const CLOUD_ALT_MIN = 115.0;           // Low storm cloud base altitude above sea level (m)
export const CLOUD_ALT_MAX = 355.0;           // Towering cumulonimbus anvil top altitude (m)
export const ATMOSPHERE_HEIGHT = 500.0;       // Outer Rayleigh atmosphere rim above sea level (m)
export const ATMOSPHERE_RADIUS = PLANET_RADIUS + ATMOSPHERE_HEIGHT;

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export interface TangentFrame {
  up: Vec3;
  east: Vec3;
  south: Vec3;
  north: Vec3;
}

export function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-8) return { x: 0, y: 1, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function latLonToDir(latDeg: number, lonDeg: number): Vec3 {
  const lat = clamp(latDeg, -89.99, 89.99) * DEG2RAD;
  const lon = lonDeg * DEG2RAD;
  const cosLat = Math.cos(lat);
  return {
    x: cosLat * Math.sin(lon),
    y: Math.sin(lat),
    z: cosLat * Math.cos(lon),
  };
}

export function dirToLatLon(dir: Vec3): { lat: number; lon: number } {
  const u = normalize3(dir);
  const lat = Math.asin(clamp(u.y, -1, 1)) * RAD2DEG;
  const lon = Math.atan2(u.x, u.z) * RAD2DEG;
  return { lat, lon };
}

export function dirToEquirectUV(dir: Vec3): { u: number; v: number } {
  const u = normalize3(dir);
  const lon = Math.atan2(u.x, u.z);
  const lat = Math.asin(clamp(u.y, -1, 1));
  return {
    u: lon / (Math.PI * 2) + 0.5,
    v: 0.5 - lat / Math.PI,
  };
}

export function equirectUVToDir(u: number, v: number): Vec3 {
  const lon = (u - 0.5) * Math.PI * 2;
  const lat = (0.5 - v) * Math.PI;
  const cosLat = Math.cos(lat);
  return {
    x: cosLat * Math.sin(lon),
    y: Math.sin(lat),
    z: cosLat * Math.cos(lon),
  };
}

export function getTangentFrame(dir: Vec3): TangentFrame {
  const up = normalize3(dir);
  const ex = up.z;
  const ez = -up.x;
  const eLen = Math.hypot(ex, ez);
  const east: Vec3 = eLen < 1e-4 ? { x: 1, y: 0, z: 0 } : { x: ex / eLen, y: 0, z: ez / eLen };
  const north = normalize3(cross3(up, east));
  const south = { x: -north.x, y: -north.y, z: -north.z };
  return { up, east, north, south };
}

export function advanceOnSphere(dir: Vec3, tangentVel: Vec3, dt: number, radius = PLANET_RADIUS): Vec3 {
  const p = {
    x: dir.x * radius + tangentVel.x * dt,
    y: dir.y * radius + tangentVel.y * dt,
    z: dir.z * radius + tangentVel.z * dt,
  };
  return normalize3(p);
}

export function surfaceDistance(a: Vec3, b: Vec3, radius = PLANET_RADIUS): number {
  return radius * Math.acos(clamp(dot3(a, b), -1, 1));
}

export function classifyAltitudeZone(altMeters: number): string {
  if (altMeters < 105) return 'SEA LEVEL';
  if (altMeters < CLOUD_ALT_MAX + 30) return 'CLOUD DECK';
  if (altMeters < 520) return 'TROPOSPHERE';
  if (altMeters < 1450) return 'STRATOSPHERE';
  return 'LOW ORBIT';
}
