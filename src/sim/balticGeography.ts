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
import {
  EARTH_MASK_H,
  EARTH_MASK_W,
  EARTH_TOPO_H,
  EARTH_TOPO_W,
  decodeEarthLandMask,
  decodeEarthTopography,
} from './earthBakedData';

/**
 * Miniature Planet Earth Geography (1024 x 512 Natural Earth 50m + NASA Topography):
 * - Exact real-world continents, seas & islands wrapping 360 deg seamlessly around the globe
 *   (Europe & Baltic Sea, Americas, Africa, Asia, Japan, Australia, New Zealand, Greenland, Antarctica).
 * - Real NASA topographic mountain heights (Himalayas, Andes, Rockies, Alps) & continental shelves.
 * - Real global ocean currents: Gulf Stream, Kuroshio, Antarctic Circumpolar Current,
 *   Equatorial Currents, Baltic Outflow & coastal eastern boundary currents!
 */
export const GRID_W = EARTH_MASK_W; // 1024
export const GRID_H = EARTH_MASK_H; // 512

export const BALTIC_PRESETS: BalticPresetLocation[] = [
  {
    id: 'gdansk',
    name: 'Gdańsk & Hel (Baltic)',
    subtitle: 'Baltic Sea · Hel Lighthouse & Gdańsk waterfront',
    lat: 55.25,
    lon: 19.35,
    cameraYawDeg: 205,
  },
  {
    id: 'nyc',
    name: 'New York City',
    subtitle: 'US East Coast · Statue of Liberty & Manhattan Skyline',
    lat: 39.85,
    lon: -73.05,
    cameraYawDeg: 320,
  },
  {
    id: 'sf',
    name: 'San Francisco',
    subtitle: 'Pacific Coast · Golden Gate Bridge & California Upwelling',
    lat: 37.35,
    lon: -123.55,
    cameraYawDeg: 62,
  },
  {
    id: 'sydney',
    name: 'Sydney Harbour',
    subtitle: 'Tasman Sea · Sydney Opera House & Harbour Bridge',
    lat: -34.20,
    lon: 152.45,
    cameraYawDeg: 288,
  },
  {
    id: 'rio',
    name: 'Rio de Janeiro',
    subtitle: 'South Atlantic · Christ the Redeemer & Sugarloaf Peak',
    lat: -23.75,
    lon: -42.65,
    cameraYawDeg: 332,
  },
  {
    id: 'tokyo',
    name: 'Tokyo & Mt. Fuji',
    subtitle: 'Kuroshio Current · Tokyo Tower & Snow-Capped Mt. Fuji',
    lat: 34.75,
    lon: 140.75,
    cameraYawDeg: 318,
  },
  {
    id: 'dubai',
    name: 'Dubai Coast',
    subtitle: 'Persian Gulf · Burj Khalifa & Warm Arabian Sea',
    lat: 25.85,
    lon: 54.45,
    cameraYawDeg: 132,
  },
  {
    id: 'giza',
    name: 'Giza & Nile Delta',
    subtitle: 'Eastern Mediterranean · Great Pyramids of Giza',
    lat: 31.95,
    lon: 29.85,
    cameraYawDeg: 168,
  },
  {
    id: 'paris',
    name: 'English Channel',
    subtitle: 'Strait of Dover · Eiffel Tower & Strong Channel Currents',
    lat: 50.85,
    lon: 0.45,
    cameraYawDeg: 102,
  },
  {
    id: 'capetown',
    name: 'Cape Town',
    subtitle: 'Cape of Good Hope · Table Mountain & Roaring Forties Swell',
    lat: -34.45,
    lon: 17.35,
    cameraYawDeg: 58,
  },
];

export const EARTH_PRESETS = BALTIC_PRESETS;

// Fast 1D Felzenszwalb & Huttenlocher exact squared Euclidean Distance Transform
function edt1d(
  f: Float32Array,
  n: number,
  out: Float32Array,
  v: Int32Array,
  z: Float32Array
): void {
  let k = 0;
  v[0] = 0;
  z[0] = -1e18;
  z[1] = 1e18;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e18;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    out[q] = dx * dx + f[v[k]];
  }
}

function computeEdt2DRect(mask: Uint8Array, w: number, h: number, targetVal: number): Float32Array {
  const INF = 1e12;
  const maxDim = Math.max(w, h);
  const f = new Float32Array(maxDim);
  const out = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);
  const temp = new Float32Array(w * h);

  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      f[y] = mask[y * w + x] === targetVal ? 0 : INF;
    }
    edt1d(f, h, out, v, z);
    for (let y = 0; y < h; y++) temp[y * w + x] = out[y];
  }

  const dist = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) f[x] = temp[off + x];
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
  /** Elevation / bathymetry in meters (< 0 seabed depth, > 0 real mountain elevation up to ~155m) */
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

    // 1. Decode exact Natural Earth 50m 1024x512 land mask & 256x128 NASA Earth Topography!
    const landMask = decodeEarthLandMask();
    const topo = decodeEarthTopography();

    // 2. Exact 2D Euclidean Distance Transform -> miniature-planet surface meters (~16m/px!)
    const distToLandPx = computeEdt2DRect(landMask, W, H, 1);
    const distToWaterPx = computeEdt2DRect(landMask, W, H, 0);
    const metersPerPx = (Math.PI * PLANET_RADIUS) / (H - 1);

    const rawSdf = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const pxDist =
        landMask[i] === 1
          ? Math.max(0.2, distToWaterPx[i] - 0.45)
          : -Math.max(0.2, distToLandPx[i] - 0.45);
      rawSdf[i] = pxDist * metersPerPx;
    }

    // Light 3x3 smoothing (wrapping horizontally across +-180° antimeridian) to keep coasts crisp yet alias-free
    this.sdfGrid = new Float32Array(W * H);
    for (let iy = 0; iy < H; iy++) {
      const yUp = Math.max(0, iy - 1);
      const yDn = Math.min(H - 1, iy + 1);
      for (let ix = 0; ix < W; ix++) {
        const xL = (ix - 1 + W) % W;
        const xR = (ix + 1) % W;
        const idx = iy * W + ix;
        const sm =
          (rawSdf[idx] * 4 +
            (rawSdf[iy * W + xL] + rawSdf[iy * W + xR] + rawSdf[yUp * W + ix] + rawSdf[yDn * W + ix]) * 2 +
            rawSdf[yUp * W + xL] + rawSdf[yUp * W + xR] + rawSdf[yDn * W + xL] + rawSdf[yDn * W + xR]) /
          16;
        this.sdfGrid[idx] = sm;
      }
    }

    // Helper for bilinear sampling 256x128 NASA topography
    const sampleTopo = (u: number, v: number): number => {
      const fx = u * (EARTH_TOPO_W - 1);
      const fy = clamp(v, 0, 1) * (EARTH_TOPO_H - 1);
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const x1 = (x0 + 1) % EARTH_TOPO_W;
      const y1 = Math.min(y0 + 1, EARTH_TOPO_H - 1);
      const tx = fx - x0;
      const ty = fy - y0;
      const a = topo[y0 * EARTH_TOPO_W + x0] + (topo[y0 * EARTH_TOPO_W + x1] - topo[y0 * EARTH_TOPO_W + x0]) * tx;
      const b = topo[y1 * EARTH_TOPO_W + x0] + (topo[y1 * EARTH_TOPO_W + x1] - topo[y1 * EARTH_TOPO_W + x0]) * tx;
      return (a + (b - a) * ty) / 255.0;
    };

    // 3. Real Earth Elevation & Bathymetry
    this.elevationGrid = new Float32Array(W * H);
    for (let iy = 0; iy < H; iy++) {
      const v = iy / (H - 1);
      for (let ix = 0; ix < W; ix++) {
        const u = ix / (W - 1);
        const idx = iy * W + ix;
        const sdf = this.sdfGrid[idx];
        const dir = equirectUVToDir(u, v);

        const topoNorm = sampleTopo(u, v);
        const microHills = fbm2D(dir.x * 16.0 + 1.2, dir.z * 16.0 + dir.y * 11.2, 3);

        if (sdf >= 0) {
          // Real NASA mountain ranges: smooth beaches -> coastal plains -> Alps/Rockies -> Himalayas/Andes (~155m!)
          const coastRamp = smoothstep(0, 55, sdf);
          const mtn = Math.pow(clamp(topoNorm * 1.12, 0, 1), 1.35) * 145.0;
          const elev = 1.6 + coastRamp * (8.0 + mtn + (microHills * 0.5 + 0.5) * 12.0);
          this.elevationGrid[idx] = Math.max(0.8, elev);
        } else {
          // Realistic continental shelves (shallow sandy turquoise waters < 14m near coasts!) -> deep abyssal oceans
          const offshore = -sdf;
          const shelf = 1.2 + 245.0 * Math.pow(clamp(offshore / 580.0, 0, 1), 0.82);
          const depth = clamp(shelf + microHills * 14.0, 0.8, 320.0);
          this.elevationGrid[idx] = -depth;
        }
      }
    }

    // 4. Real Global Earth Ocean Currents (Gulf Stream, Kuroshio, ACC, Equatorial Gyres, Baltic Outflow!)
    this.currentEGrid = new Float32Array(W * H);
    this.currentSGrid = new Float32Array(W * H);
    const inv2Dx = 1.0 / (2.0 * metersPerPx);
    const inv2Dy = 1.0 / (2.0 * metersPerPx);

    for (let iy = 1; iy < H - 1; iy++) {
      const v = iy / (H - 1);
      const latDeg = 90.0 - v * 180.0;
      const latRad = (latDeg * Math.PI) / 180;
      for (let ix = 0; ix < W; ix++) {
        const u = ix / (W - 1);
        const lonDeg = -180.0 + u * 360.0;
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

        // Coriolis coast-hugging boundary current
        const hemiSign = latRad >= 0 ? 1 : -1;
        const tE = nS * hemiSign;
        const tS = -nE * hemiSign;
        const offshore = -sdf;
        const coastEnv = smoothstep(6, 70, offshore) * (1.0 - 0.55 * smoothstep(140, 480, offshore));

        // Real planetary ocean gyres:
        // - Equatorial currents (westward near +-12 deg)
        const eqWest = -0.45 * Math.exp(-Math.pow((Math.abs(latDeg) - 11) / 10, 2));
        // - Antarctic Circumpolar Current (strong eastward ~0.85 m/s around -54 deg S!)
        const accEast = 0.85 * Math.exp(-Math.pow((latDeg + 54) / 11, 2));
        // - North Atlantic Gulf Stream (strong NE warm jet off US East Coast -> Europe!)
        const gulfW = Math.exp(-Math.pow((latDeg - 38) / 11, 2) - Math.pow((lonDeg + 58) / 22, 2));
        // - Kuroshio Current (strong NE jet past Japan!)
        const kuroW = Math.exp(-Math.pow((latDeg - 34) / 10, 2) - Math.pow((lonDeg - 144) / 18, 2));
        // - Agulhas Current (SW jet past Cape Town!)
        const agulhasW = Math.exp(-Math.pow((latDeg + 35) / 8, 2) - Math.pow((lonDeg - 22) / 12, 2));
        // - Baltic Sea Brackish Outflow Jet (flowing WNW out of southern Baltic -> Danish Straits -> Kattegat/Skagerrak)
        const balticOutW = Math.exp(-Math.pow((latDeg - 56.2) / 2.2, 2) - Math.pow((lonDeg - 12.2) / 3.4, 2));
        // - English Channel / Dover Strait residual NE current
        const channelW = Math.exp(-Math.pow((latDeg - 50.3) / 1.8, 2) - Math.pow((lonDeg + 1.2) / 4.2, 2));

        const deepEnv = smoothstep(14, 90, offshore);
        const straitEnv = smoothstep(0.5, 12, offshore);
        let curE = tE * 0.28 * coastEnv + (eqWest + accEast) * deepEnv;
        let curS = tS * 0.28 * coastEnv;

        curE += (gulfW * 0.82 + kuroW * 0.78 - agulhasW * 0.65) * deepEnv;
        curS += (-gulfW * 0.52 - kuroW * 0.45 + agulhasW * 0.48) * deepEnv;
        curE += (-balticOutW * 0.44 + channelW * 0.52) * straitEnv;
        curS += (-balticOutW * 0.36 - channelW * 0.22) * straitEnv;

        this.currentEGrid[idx] = clamp(curE, -1.35, 1.35);
        this.currentSGrid[idx] = clamp(curS, -1.35, 1.35);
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
    const eps = 18.0 / PLANET_RADIUS;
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
   * Raymarches UPWIND along a great circle across Miniature Earth to compute effective fetch!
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
        return clamp(arcDist * 260.0, 3200, 280000);
      }
      arcDist += Math.max(20, Math.min(-sdf * 0.85, 220));
    }
    return 280000;
  }

  /** Push any inland click cleanly out to nearest navigable ocean water on Earth */
  public clampDirToNearestWater(dir: Vec3): Vec3 {
    let cur = normalize3(dir);
    for (let i = 0; i < 22; i++) {
      const s = this.sampleDir(cur);
      if (!s.isLand && s.coastSdf < -8) return cur;
      const { nE, nS } = this.sampleCoastNormalLocal(cur);
      const frame = getTangentFrame(cur);
      const step = Math.max(12, Math.abs(s.coastSdf) + 12) / PLANET_RADIUS;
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
