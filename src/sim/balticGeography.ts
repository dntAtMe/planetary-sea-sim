import { BalticPresetLocation, GeographySample, LatLon, Vec3 } from './types';
import { clamp, fbm2D, smoothstep } from './noise';
import {
  PLANET_RADIUS,
  dirToEquirectUV,
  dirToLatLon,
  equirectUVToDir,
  getTangentFrame,
  latLonToDir,
  normalize3,
} from './planetMath';

/**
 * Miniature Baltic Planet Geography:
 * - Equirectangular global map (512 x 256) wrapping seamlessly 360 deg around the planet.
 * - Prime Northern Hemisphere hosts a faithful, recognizable Baltic Sea basin (Sweden, Finland,
 *   Poland, Hel Peninsula, Gotland, Öland, Bornholm, Saaremaa, Åland, Gulf of Bothnia & Finland)
 *   opening out via the Danish Straits into a scenic miniature planetary ocean with volcanic
 *   archipelagos, emerald atolls, polar ice-ringed skerries, and deep ocean trenches!
 */
export const GRID_W = 512;
export const GRID_H = 256;

// Mapping from real Baltic (lon 9..31, lat 53..66) onto a prominent hero region on the mini-planet
// centered around planet (lon = 0 deg, lat = +28 deg) spanning ~92 deg lon x 62 deg lat so the
// Baltic coastline & islands look dramatic from BOTH deck level AND orbital stratosphere!
const REAL_BALTIC_LON_MIN = 9.2;
const REAL_BALTIC_LON_MAX = 30.8;
const REAL_BALTIC_LAT_MIN = 53.3;
const REAL_BALTIC_LAT_MAX = 66.2;

const PLANET_BALTIC_LON_MIN = -46.0;
const PLANET_BALTIC_LON_MAX = 46.0;
const PLANET_BALTIC_LAT_MIN = -4.0;
const PLANET_BALTIC_LAT_MAX = 60.0;

function realBalticToPlanetLatLon(realLat: number, realLon: number): { lat: number; lon: number } {
  const tx = (realLon - REAL_BALTIC_LON_MIN) / (REAL_BALTIC_LON_MAX - REAL_BALTIC_LON_MIN);
  const ty = (realLat - REAL_BALTIC_LAT_MIN) / (REAL_BALTIC_LAT_MAX - REAL_BALTIC_LAT_MIN);
  return {
    lon: PLANET_BALTIC_LON_MIN + tx * (PLANET_BALTIC_LON_MAX - PLANET_BALTIC_LON_MIN),
    lat: PLANET_BALTIC_LAT_MIN + ty * (PLANET_BALTIC_LAT_MAX - PLANET_BALTIC_LAT_MIN),
  };
}

function planetToRealBaltic(pLat: number, pLon: number): { lat: number; lon: number } {
  const tx = (pLon - PLANET_BALTIC_LON_MIN) / (PLANET_BALTIC_LON_MAX - PLANET_BALTIC_LON_MIN);
  const ty = (pLat - PLANET_BALTIC_LAT_MIN) / (PLANET_BALTIC_LAT_MAX - PLANET_BALTIC_LAT_MIN);
  return {
    lon: REAL_BALTIC_LON_MIN + tx * (REAL_BALTIC_LON_MAX - REAL_BALTIC_LON_MIN),
    lat: REAL_BALTIC_LAT_MIN + ty * (REAL_BALTIC_LAT_MAX - REAL_BALTIC_LAT_MIN),
  };
}

export const BALTIC_PRESETS: BalticPresetLocation[] = [
  {
    id: 'hel-gdansk',
    name: 'Hel Peninsula & Gdańsk Bay',
    subtitle: 'Baltic Shelf · Hel Spit visible ahead · Open rolling chop',
    ...realBalticToPlanetLatLon(54.82, 19.22),
    cameraYawDeg: 295,
  },
  {
    id: 'puck-shelter',
    name: 'Puck Bay (Sheltered Lee)',
    subtitle: 'Calm shallow bay inside Hel Spit · flat lee water',
    ...realBalticToPlanetLatLon(54.635, 18.56),
    cameraYawDeg: 135,
  },
  {
    id: 'gotland-west',
    name: 'Gotland Cliffs (Visby)',
    subtitle: 'Limestone cliffs & rolling Baltic swells',
    ...realBalticToPlanetLatLon(57.64, 18.02),
    cameraYawDeg: 75,
  },
  {
    id: 'bornholm-deep',
    name: 'Bornholm Channel',
    subtitle: 'Granite island & strong Danish outflow currents',
    ...realBalticToPlanetLatLon(55.32, 15.12),
    cameraYawDeg: 210,
  },
  {
    id: 'gulf-of-finland',
    name: 'Gulf of Finland (Chop)',
    subtitle: 'Narrow steep Baltic chop between shores',
    ...realBalticToPlanetLatLon(59.78, 24.85),
    cameraYawDeg: 10,
  },
  {
    id: 'gotland-deep',
    name: 'Gotland Deep (Open Sea)',
    subtitle: 'Deep Baltic Proper · Long rolling swells',
    ...realBalticToPlanetLatLon(57.32, 19.95),
    cameraYawDeg: 260,
  },
  {
    id: 'antipode-ocean',
    name: 'Outer Trade-Wind Ocean',
    subtitle: 'Far side of the mini-planet · Open ocean & atolls',
    lat: -18.0,
    lon: 145.0,
    cameraYawDeg: 40,
  },
];

// Outer Baltic water basin polygon in real [lon, lat] (opens smoothly at Kattegat NW corner)
const BALTIC_WATER_POLYGON: [number, number][] = [
  [10.20, 57.60], [10.85, 56.55], [10.62, 56.18], [10.22, 56.10],
  [9.95, 55.65], [9.65, 55.25], [9.90, 54.85], [10.12, 54.42],
  [10.85, 54.35], [10.90, 54.02], [11.45, 54.05], [12.10, 54.18],
  [12.50, 54.48], [13.08, 54.32], [13.78, 54.08], [14.25, 53.93],
  [14.95, 54.07], [15.58, 54.19], [16.15, 54.28], [16.85, 54.58],
  [17.56, 54.77], [18.34, 54.83],
  [18.82, 54.60], [18.74, 54.58], [18.42, 54.72], [18.45, 54.63],
  [18.58, 54.51], [18.67, 54.37], [19.15, 54.34], [19.65, 54.47],
  [19.95, 54.64], [19.98, 54.96], [20.52, 55.02], [20.95, 55.38],
  [21.10, 55.72], [21.02, 56.15], [20.98, 56.55], [21.18, 57.05],
  [21.55, 57.42], [22.15, 57.68], [22.60, 57.76],
  [23.10, 57.32], [23.65, 57.02], [24.15, 57.05], [24.42, 57.45],
  [24.38, 57.95], [24.45, 58.35], [23.75, 58.42], [23.52, 58.65],
  [23.48, 58.95], [23.68, 59.22], [24.12, 59.38], [24.75, 59.46],
  [25.65, 59.58], [26.55, 59.52], [27.55, 59.45], [28.15, 59.58],
  [28.75, 59.78], [29.75, 59.86], [30.18, 59.96],
  [29.80, 60.16], [28.95, 60.22], [28.60, 60.52], [27.75, 60.48],
  [26.95, 60.45], [26.05, 60.35], [24.95, 60.14], [23.85, 59.95],
  [22.92, 59.82],
  [22.45, 60.15], [22.12, 60.45], [21.52, 60.75], [21.42, 61.18],
  [21.45, 61.68], [21.32, 62.28], [21.22, 62.82], [21.62, 63.15],
  [22.35, 63.55], [23.08, 63.92], [23.88, 64.25], [24.55, 64.68],
  [25.28, 65.02], [25.25, 65.45], [24.55, 65.78], [24.12, 65.82],
  [23.15, 65.75], [22.25, 65.55], [21.55, 65.22], [21.35, 64.72],
  [20.92, 64.28], [20.38, 63.72], [19.45, 63.48], [18.85, 63.18],
  [18.22, 62.72], [17.42, 62.38], [17.32, 61.78], [17.18, 61.22],
  [17.38, 60.68], [18.08, 60.58], [18.52, 60.28],
  [19.05, 59.72], [18.88, 59.28], [18.32, 58.92], [17.85, 58.74],
  [17.12, 58.65], [16.75, 58.18], [16.72, 57.72], [16.52, 57.25],
  [16.45, 56.68], [16.05, 56.22], [15.55, 56.14], [14.85, 56.12],
  [14.22, 55.88], [14.35, 55.52], [13.78, 55.41], [12.84, 55.38],
  [12.95, 55.62], [12.75, 55.98], [12.50, 56.28], [12.72, 56.65],
  [12.22, 57.05], [11.82, 57.60],
];

// Outer silhouette of the Baltic Continental landmass (Scandinavia + Northern Europe)
// so outside this continent lies the open miniature planetary ocean!
const BALTIC_CONTINENT_SHELL: [number, number][] = [
  [7.0, 57.8], [8.5, 54.0], [11.0, 52.6], [19.0, 52.5], [27.0, 54.5],
  [32.5, 58.5], [32.0, 64.5], [26.5, 67.4], [19.0, 67.2], [13.5, 64.0],
  [11.0, 59.2], [10.4, 57.4],
];

const BALTIC_ISLANDS: [number, number][][] = [
  // Gotland
  [[18.16, 56.92], [18.42, 57.15], [18.78, 57.38], [18.92, 57.62], [19.02, 57.82], [19.32, 57.96], [19.15, 58.00], [18.82, 57.88], [18.58, 57.82], [18.28, 57.64], [18.14, 57.42], [18.12, 57.15]],
  // Öland
  [[16.40, 56.20], [16.56, 56.35], [16.72, 56.68], [16.92, 57.02], [17.10, 57.36], [16.98, 57.36], [16.78, 57.05], [16.54, 56.68], [16.38, 56.36]],
  // Bornholm
  [[14.70, 55.10], [14.95, 55.00], [15.16, 55.08], [15.08, 55.22], [14.80, 55.29], [14.68, 55.20]],
  // Saaremaa
  [[21.95, 57.92], [22.32, 58.18], [22.95, 58.38], [23.38, 58.55], [23.18, 58.66], [22.65, 58.62], [22.02, 58.48], [21.82, 58.28]],
  // Hiiumaa
  [[22.05, 58.92], [22.58, 58.78], [23.02, 58.88], [22.88, 59.06], [22.42, 59.08]],
  // Åland
  [[19.55, 60.15], [19.95, 60.06], [20.38, 60.16], [20.32, 60.38], [19.90, 60.42], [19.58, 60.32]],
  // Zealand
  [[11.08, 55.45], [11.55, 55.12], [12.18, 55.08], [12.56, 55.58], [12.55, 56.04], [11.95, 56.10], [11.35, 55.95], [11.06, 55.68]],
  // Funen
  [[9.85, 55.38], [10.22, 55.08], [10.75, 55.18], [10.78, 55.48], [10.35, 55.58], [9.95, 55.52]],
  // Rügen
  [[13.15, 54.35], [13.68, 54.32], [13.72, 54.55], [13.38, 54.68], [13.15, 54.52]],
];

function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function edt1d(f: Float32Array, n: number, out: Float32Array, v: Int32Array, z: Float32Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -1e20;
  z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e20;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const d = q - v[k];
    out[q] = d * d + f[v[k]];
  }
}

function computeEdt2DRect(mask: Uint8Array, w: number, h: number, targetVal: number): Float32Array {
  const INF = 1e12;
  const dist = new Float32Array(w * h);
  const maxDim = Math.max(w, h);
  const f = new Float32Array(maxDim);
  const out = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);

  for (let i = 0; i < w * h; i++) dist[i] = mask[i] === targetVal ? 0 : INF;

  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = dist[y * w + x];
    edt1d(f, h, out, v, z);
    for (let y = 0; y < h; y++) dist[y * w + x] = out[y];
  }
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) f[x] = dist[off + x];
    edt1d(f, w, out, v, z);
    for (let x = 0; x < w; x++) dist[off + x] = Math.sqrt(out[x]);
  }
  return dist;
}

export class BalticGeography {
  public readonly width = GRID_W;
  public readonly height = GRID_H;

  /** Signed distance to coastline in miniature-planet meters (< 0 water, > 0 land) */
  public readonly sdfGrid: Float32Array;
  /** Elevation / bathymetry in meters (< 0 seabed depth, > 0 terrain height up to ~135m) */
  public readonly elevationGrid: Float32Array;
  /** Mean surface current East (m/s) */
  public readonly currentEGrid: Float32Array;
  /** Mean surface current South (m/s) */
  public readonly currentSGrid: Float32Array;

  /** Packed RGBA Float32Array for GPU equirectangular sampling: R=elev, G=sdf, B=curE, A=curS */
  public readonly gpuData: Float32Array;

  constructor() {
    const W = this.width;
    const H = this.height;
    const landMask = new Uint8Array(W * H);

    // 1. Rasterize global miniature planet: Hero Baltic Continent + Sea + Far-hemisphere Archipelagos & Polar Caps
    for (let iy = 0; iy < H; iy++) {
      const v = iy / (H - 1);
      const pLat = 90.0 - v * 180.0;
      for (let ix = 0; ix < W; ix++) {
        const u = ix / (W - 1);
        const pLon = -180.0 + u * 360.0;

        let isLand = false;

        // Check Hero Baltic Sea Continental Region
        if (
          pLon >= PLANET_BALTIC_LON_MIN - 14 &&
          pLon <= PLANET_BALTIC_LON_MAX + 14 &&
          pLat >= PLANET_BALTIC_LAT_MIN - 10 &&
          pLat <= PLANET_BALTIC_LAT_MAX + 12
        ) {
          const rb = planetToRealBaltic(pLat, pLon);
          const inContinent = pointInPolygon(rb.lon, rb.lat, BALTIC_CONTINENT_SHELL);
          const inBalticWater = pointInPolygon(rb.lon, rb.lat, BALTIC_WATER_POLYGON);
          if (inContinent && !inBalticWater) {
            isLand = true;
          } else if (inBalticWater) {
            for (let k = 0; k < BALTIC_ISLANDS.length; k++) {
              if (pointInPolygon(rb.lon, rb.lat, BALTIC_ISLANDS[k])) {
                isLand = true;
                break;
              }
            }
          }
        } else {
          // Rest of the miniature planet: scenic oceanic archipelagos, volcanic island chains, and polar sea-ice/land!
          const dir = equirectUVToDir(u, v);
          // Seamless 3D spherical noise via two projected 2D FBM combinations (zero longitude seam!)
          const nA = fbm2D(dir.x * 2.8 + 4.1, dir.z * 2.8 - 1.7 + dir.y * 2.1, 4);
          const nB = fbm2D(dir.z * 3.5 - 6.3, dir.y * 3.5 + dir.x * 2.4, 3);
          const archNoise = nA * 0.6 + nB * 0.4;

          // Keep wide navigable oceans around the globe with picturesque island chains & small continents
          const polarCap = smoothstep(73, 84, Math.abs(pLat));
          if (archNoise + polarCap * 0.48 > 0.25) {
            isLand = true;
          }
        }

        landMask[iy * W + ix] = isLand ? 1 : 0;
      }
    }

    // 2. Exact Euclidean Distance Transform (converted to miniature-planet surface meters!)
    const distToLandPx = computeEdt2DRect(landMask, W, H, 1);
    const distToWaterPx = computeEdt2DRect(landMask, W, H, 0);
    const metersPerPx = (Math.PI * PLANET_RADIUS) / (H - 1); // ~22m per pixel on our 1800m radius globe!

    const rawSdf = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const pxDist =
        landMask[i] === 1
          ? Math.max(0.2, distToWaterPx[i] - 0.45)
          : -Math.max(0.2, distToLandPx[i] - 0.45);
      rawSdf[i] = pxDist * metersPerPx;
    }

    // Smooth SDF (wrapping horizontally across lon = +-180!)
    this.sdfGrid = new Float32Array(W * H);
    for (let iy = 0; iy < H; iy++) {
      for (let ix = 0; ix < W; ix++) {
        let acc = 0;
        let wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = clamp(iy + dy, 0, H - 1);
          for (let dx = -1; dx <= 1; dx++) {
            const xx = (ix + dx + W) % W;
            const wt = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
            acc += rawSdf[yy * W + xx] * wt;
            wsum += wt;
          }
        }
        const dir = equirectUVToDir(ix / (W - 1), iy / (H - 1));
        const coastDetail = fbm2D(dir.x * 16 + dir.y * 9, dir.z * 16 - dir.y * 7, 3) * 18.0;
        this.sdfGrid[iy * W + ix] = acc / wsum + coastDetail;
      }
    }

    // 3. Elevation & Bathymetry (scaled realistically for miniature planet: hills up to ~135m, seabed to -320m)
    this.elevationGrid = new Float32Array(W * H);
    for (let iy = 0; iy < H; iy++) {
      const v = iy / (H - 1);
      for (let ix = 0; ix < W; ix++) {
        const u = ix / (W - 1);
        const idx = iy * W + ix;
        const sdf = this.sdfGrid[idx];
        const dir = equirectUVToDir(u, v);

        const hills = fbm2D(dir.x * 7.5 + 1.2, dir.z * 7.5 + dir.y * 5.2, 4);
        const ridges = Math.abs(fbm2D(dir.x * 14.0 - 3.1, dir.y * 14.0 + dir.z * 9.0, 3));

        if (sdf >= 0) {
          const inland = Math.pow(clamp(sdf / 320.0, 0, 1), 0.62);
          const elev = 2.2 + inland * 62.0 + (hills * 0.5 + 0.5) * inland * 58.0 + ridges * inland * 32.0;
          this.elevationGrid[idx] = Math.max(0.8, elev);
        } else {
          const offshore = -sdf;
          const shelf = 1.5 + 240.0 * Math.pow(clamp(offshore / 650.0, 0, 1), 0.78);
          const noise = hills * 14.0 * smoothstep(20, 140, offshore);
          this.elevationGrid[idx] = -Math.max(0.5, shelf + noise);
        }
      }
    }

    // 4. Cyclonic Coastal Currents + Planetary Trade/Westerly Gyres
    this.currentEGrid = new Float32Array(W * H);
    this.currentSGrid = new Float32Array(W * H);
    for (let iy = 1; iy < H - 1; iy++) {
      const v = iy / (H - 1);
      const latRad = (0.5 - v) * Math.PI;
      const cosLat = Math.max(0.18, Math.cos(latRad));
      const inv2Dx = 1.0 / (2 * metersPerPx * cosLat);
      const inv2Dy = 1.0 / (2 * metersPerPx);

      for (let ix = 0; ix < W; ix++) {
        const idx = iy * W + ix;
        const sdf = this.sdfGrid[idx];
        if (sdf >= 0) continue;

        const ixR = (ix + 1) % W;
        const ixL = (ix - 1 + W) % W;
        const gE = (this.sdfGrid[iy * W + ixR] - this.sdfGrid[iy * W + ixL]) * inv2Dx;
        const gS = (this.sdfGrid[(iy + 1) * W + ix] - this.sdfGrid[(iy - 1) * W + ix]) * inv2Dy;
        const gLen = Math.hypot(gE, gS) + 1e-6;
        const nE = gE / gLen;
        const nS = gS / gLen;

        // Cyclonic coast-following current (CCW in N. Hemisphere, CW in S. Hemisphere!)
        const hemiSign = latRad >= 0 ? 1 : -1;
        const tE = nS * hemiSign;
        const tS = -nE * hemiSign;

        const offshore = -sdf;
        const coastEnv = smoothstep(8, 85, offshore) * (1.0 - 0.5 * smoothstep(180, 620, offshore));
        // Subtle planetary zonal ocean gyre (westward near equator, eastward in mid-latitudes)
        const zonalE = -Math.cos(latRad * 3.0) * 0.16 * smoothstep(25, 160, offshore);

        this.currentEGrid[idx] = tE * 0.30 * coastEnv + zonalE;
        this.currentSGrid[idx] = tS * 0.30 * coastEnv;
      }
    }

    // 5. Pack GPU RGBA32F equirectangular texture
    this.gpuData = new Float32Array(W * H * 4);
    for (let i = 0; i < W * H; i++) {
      this.gpuData[i * 4 + 0] = this.elevationGrid[i];
      this.gpuData[i * 4 + 1] = this.sdfGrid[i];
      this.gpuData[i * 4 + 2] = this.currentEGrid[i];
      this.gpuData[i * 4 + 3] = this.currentSGrid[i];
    }
  }

  private sampleBilinear(grid: Float32Array, u: number, v: number): number {
    const W = this.width;
    const H = this.height;
    let uu = u % 1;
    if (uu < 0) uu += 1;
    const fx = uu * (W - 1);
    const fy = clamp(v, 0, 1) * (H - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = (x0 + 1) % W;
    const y1 = Math.min(y0 + 1, H - 1);
    const tx = fx - x0;
    const ty = fy - y0;

    const i00 = y0 * W + x0;
    const i10 = y0 * W + x1;
    const i01 = y1 * W + x0;
    const i11 = y1 * W + x1;

    const a = grid[i00] + (grid[i10] - grid[i00]) * tx;
    const b = grid[i01] + (grid[i11] - grid[i01]) * tx;
    return a + (b - a) * ty;
  }

  public sampleDir(dir: Vec3): GeographySample {
    const { u, v } = dirToEquirectUV(dir);
    const elevation = this.sampleBilinear(this.elevationGrid, u, v);
    const coastSdf = this.sampleBilinear(this.sdfGrid, u, v);
    const baseCurrentX = this.sampleBilinear(this.currentEGrid, u, v);
    const baseCurrentZ = this.sampleBilinear(this.currentSGrid, u, v);

    return {
      elevation,
      depth: elevation < 0 ? -elevation : 0,
      isLand: coastSdf >= 0,
      coastSdf,
      baseCurrentX,
      baseCurrentZ,
    };
  }

  public sampleLatLon(lat: number, lon: number): GeographySample {
    return this.sampleDir(latLonToDir(lat, lon));
  }

  /** Local tangent coastal gradient pointing toward nearest land (in local East, South coordinates) */
  public sampleCoastNormalLocal(dir: Vec3): { nE: number; nS: number } {
    const frame = getTangentFrame(dir);
    const eps = 24.0 / PLANET_RADIUS;
    const dE1 = normalize3({ x: dir.x + frame.east.x * eps, y: dir.y + frame.east.y * eps, z: dir.z + frame.east.z * eps });
    const dE0 = normalize3({ x: dir.x - frame.east.x * eps, y: dir.y - frame.east.y * eps, z: dir.z - frame.east.z * eps });
    const dS1 = normalize3({ x: dir.x + frame.south.x * eps, y: dir.y + frame.south.y * eps, z: dir.z + frame.south.z * eps });
    const dS0 = normalize3({ x: dir.x - frame.south.x * eps, y: dir.y - frame.south.y * eps, z: dir.z - frame.south.z * eps });

    const gE = this.sampleDir(dE1).coastSdf - this.sampleDir(dE0).coastSdf;
    const gS = this.sampleDir(dS1).coastSdf - this.sampleDir(dS0).coastSdf;
    const len = Math.hypot(gE, gS);
    if (len < 1e-4) return { nE: 0, nS: 0 };
    return { nE: gE / len, nS: gS / len };
  }

  /**
   * Raymarches UPWIND along a great circle across the miniature planet to compute effective fetch!
   * Scales miniature-planet open-water arc into realistic oceanographic fetch (meters, up to 240 km)
   * so sheltered bays stay calm/choppy while open planetary oceans develop majestic rolling swells!
   */
  public computeUpwindFetch(dir: Vec3, windFromRad: number): number {
    const frame = getTangentFrame(dir);
    const upE = Math.sin(windFromRad);
    const upN = Math.cos(windFromRad);
    const tx = frame.east.x * upE + frame.north.x * upN;
    const ty = frame.east.y * upE + frame.north.y * upN;
    const tz = frame.east.z * upE + frame.north.z * upN;

    let arcDist = 0;
    const maxArc = 2800;
    for (let i = 0; i < 28 && arcDist < maxArc; i++) {
      const ang = arcDist / PLANET_RADIUS;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const p: Vec3 = {
        x: dir.x * ca + tx * sa,
        y: dir.y * ca + ty * sa,
        z: dir.z * ca + tz * sa,
      };
      const sdf = this.sampleDir(p).coastSdf;
      if (sdf >= 0) {
        // Map miniature-planet open-water distance -> real Baltic oceanographic fetch (3 km sheltered -> 280 km open sea!)
        return clamp(arcDist * 240.0, 2800, 280000);
      }
      arcDist += Math.max(24, Math.min(-sdf * 0.85, 220));
    }
    return 280000;
  }

  /** Push any inland click cleanly out to nearest navigable ocean water on the globe */
  public clampDirToNearestWater(dir: Vec3): Vec3 {
    let cur = normalize3(dir);
    for (let i = 0; i < 18; i++) {
      const s = this.sampleDir(cur);
      if (!s.isLand && s.coastSdf < -8) return cur;
      const { nE, nS } = this.sampleCoastNormalLocal(cur);
      const frame = getTangentFrame(cur);
      const step = Math.max(12, Math.abs(s.coastSdf) + 10) / PLANET_RADIUS;
      cur = normalize3({
        x: cur.x - (frame.east.x * nE + frame.south.x * nS) * step,
        y: cur.y - (frame.east.y * nE + frame.south.y * nS) * step,
        z: cur.z - (frame.east.z * nE + frame.south.z * nS) * step,
      });
    }
    return cur;
  }

  public getLatLon(dir: Vec3): LatLon {
    return dirToLatLon(dir);
  }
}
