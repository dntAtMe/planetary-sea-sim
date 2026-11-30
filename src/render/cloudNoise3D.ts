import * as THREE from 'three';

export interface CloudNoise3DTextures {
  /** 64x64x64 RGBA8 tileable 3D volume: R=Perlin-Worley, G=Worley6, B=Worley10, A=PerlinFBM */
  shapeTex: THREE.Data3DTexture;
  /** 32x32x32 RGBA8 tileable 3D volume: R=Worley4, G=Worley8, B=Worley12, A=Perlin6 */
  detailTex: THREE.Data3DTexture;
}

// Fast deterministic integer hash -> [0, 1)
function hash3(ix: number, iy: number, iz: number, seed: number): number {
  let h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967296;
}

function fade(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Tileable periodic 3D value-gradient noise with integer period `freq`, returns [0..1] */
function periodicNoise3(x: number, y: number, z: number, freq: number, seed: number): number {
  const px = x * freq;
  const py = y * freq;
  const pz = z * freq;

  const ix0 = Math.floor(px);
  const iy0 = Math.floor(py);
  const iz0 = Math.floor(pz);
  const fx = fade(px - ix0);
  const fy = fade(py - iy0);
  const fz = fade(pz - iz0);

  const x0 = ((ix0 % freq) + freq) % freq;
  const y0 = ((iy0 % freq) + freq) % freq;
  const z0 = ((iz0 % freq) + freq) % freq;
  const x1 = (x0 + 1) % freq;
  const y1 = (y0 + 1) % freq;
  const z1 = (z0 + 1) % freq;

  const n000 = hash3(x0, y0, z0, seed);
  const n100 = hash3(x1, y0, z0, seed);
  const n010 = hash3(x0, y1, z0, seed);
  const n110 = hash3(x1, y1, z0, seed);
  const n001 = hash3(x0, y0, z1, seed);
  const n101 = hash3(x1, y0, z1, seed);
  const n011 = hash3(x0, y1, z1, seed);
  const n111 = hash3(x1, y1, z1, seed);

  const nx00 = lerp(n000, n100, fx);
  const nx10 = lerp(n010, n110, fx);
  const nx01 = lerp(n001, n101, fx);
  const nx11 = lerp(n011, n111, fx);
  const nxy0 = lerp(nx00, nx10, fy);
  const nxy1 = lerp(nx01, nx11, fy);
  return lerp(nxy0, nxy1, fz);
}

/** Precomputed periodic 3D Worley cell jitter points for ultra-fast O(27) sampling */
interface WorleyGrid {
  freq: number;
  pts: Float32Array; // 3 * freq^3
}

function buildWorleyGrid(freq: number, seed: number): WorleyGrid {
  const count = freq * freq * freq;
  const pts = new Float32Array(count * 3);
  let ptr = 0;
  for (let z = 0; z < freq; z++) {
    for (let y = 0; y < freq; y++) {
      for (let x = 0; x < freq; x++) {
        pts[ptr++] = 0.12 + 0.76 * hash3(x, y, z, seed + 11);
        pts[ptr++] = 0.12 + 0.76 * hash3(x, y, z, seed + 37);
        pts[ptr++] = 0.12 + 0.76 * hash3(x, y, z, seed + 73);
      }
    }
  }
  return { freq, pts };
}

/** Returns inverted periodic Worley cellular distance (1 = puffy lobe center, 0 = cell boundary crease) */
function sampleInvertedWorley(grid: WorleyGrid, x: number, y: number, z: number): number {
  const f = grid.freq;
  const pts = grid.pts;
  const px = x * f;
  const py = y * f;
  const pz = z * f;
  const cx = Math.floor(px);
  const cy = Math.floor(py);
  const cz = Math.floor(pz);
  const fx = px - cx;
  const fy = py - cy;
  const fz = pz - cz;

  let minD2 = 9.0;
  for (let dz = -1; dz <= 1; dz++) {
    const wz = ((cz + dz) % f + f) % f;
    const zBase = wz * f;
    for (let dy = -1; dy <= 1; dy++) {
      const wy = ((cy + dy) % f + f) % f;
      const yBase = (zBase + wy) * f;
      for (let dx = -1; dx <= 1; dx++) {
        const wx = ((cx + dx) % f + f) % f;
        const idx = (yBase + wx) * 3;
        const rx = dx + pts[idx] - fx;
        const ry = dy + pts[idx + 1] - fy;
        const rz = dz + pts[idx + 2] - fz;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (d2 < minD2) minD2 = d2;
      }
    }
  }
  const d = Math.sqrt(minD2);
  const inv = 1.0 - Math.min(1.0, d / 1.05);
  return inv * inv * (3.0 - 2.0 * inv); // smooth cauliflower dome falloff
}

function remap01(v: number, lo: number, hi: number): number {
  const t = (v - lo) / Math.max(1e-5, hi - lo);
  return t <= 0 ? 0 : t >= 1 ? 1 : t;
}

let cachedNoise3D: CloudNoise3DTextures | null = null;

/**
 * Generates (and caches) two tileable WebGL2 3D Perlin-Worley volumetric cloud noise textures:
 *  - `shapeTex` (64^3 RGBA8): Nubis-style Perlin-Worley base, medium/fine Worley billows, smooth Perlin FBM.
 *  - `detailTex` (32^3 RGBA8): High-frequency Worley/Perlin cauliflower edge erosion.
 */
export function getCloudNoise3DTextures(): CloudNoise3DTextures {
  if (cachedNoise3D) return cachedNoise3D;

  // 1. Base Shape Volume (64 x 64 x 64 RGBA8)
  const S = 64;
  const shapeData = new Uint8Array(S * S * S * 4);
  const w4 = buildWorleyGrid(4, 101);
  const w6 = buildWorleyGrid(6, 211);
  const w10 = buildWorleyGrid(10, 307);

  let ptr = 0;
  for (let iz = 0; iz < S; iz++) {
    const z = iz / S;
    for (let iy = 0; iy < S; iy++) {
      const y = iy / S;
      for (let ix = 0; ix < S; ix++) {
        const x = ix / S;

        // 3-octave tileable Perlin FBM (smooth sheet & streak generator)
        const pFbm =
          periodicNoise3(x, y, z, 4, 17) * 0.56 +
          periodicNoise3(x, y, z, 8, 53) * 0.30 +
          periodicNoise3(x, y, z, 16, 97) * 0.14;

        const c4 = sampleInvertedWorley(w4, x, y, z);
        const c6 = sampleInvertedWorley(w6, x, y, z);
        const c10 = sampleInvertedWorley(w10, x, y, z);

        // Schneider/Nubis Perlin-Worley hybrid: soft Perlin cloud envelopes carved into billowing lobes
        const worleyFbm = c4 * 0.58 + c6 * 0.28 + c10 * 0.14;
        const perlinWorley = remap01(pFbm, (1.0 - worleyFbm) * 0.42, 0.96);

        shapeData[ptr++] = Math.round(perlinWorley * 255);
        shapeData[ptr++] = Math.round(c6 * 255);
        shapeData[ptr++] = Math.round(c10 * 255);
        shapeData[ptr++] = Math.round(remap01(pFbm, 0.14, 0.86) * 255);
      }
    }
  }

  const shapeTex = new THREE.Data3DTexture(shapeData, S, S, S);
  shapeTex.format = THREE.RGBAFormat;
  shapeTex.type = THREE.UnsignedByteType;
  shapeTex.minFilter = THREE.LinearFilter;
  shapeTex.magFilter = THREE.LinearFilter;
  shapeTex.wrapS = THREE.RepeatWrapping;
  shapeTex.wrapT = THREE.RepeatWrapping;
  shapeTex.wrapR = THREE.RepeatWrapping;
  shapeTex.unpackAlignment = 1;
  shapeTex.needsUpdate = true;

  // 2. Detail Erosion Volume (32 x 32 x 32 RGBA8)
  const D = 32;
  const detailData = new Uint8Array(D * D * D * 4);
  const dw4 = buildWorleyGrid(4, 419);
  const dw8 = buildWorleyGrid(8, 521);
  const dw12 = buildWorleyGrid(12, 631);

  ptr = 0;
  for (let iz = 0; iz < D; iz++) {
    const z = iz / D;
    for (let iy = 0; iy < D; iy++) {
      const y = iy / D;
      for (let ix = 0; ix < D; ix++) {
        const x = ix / D;
        const d4 = sampleInvertedWorley(dw4, x, y, z);
        const d8 = sampleInvertedWorley(dw8, x, y, z);
        const d12 = sampleInvertedWorley(dw12, x, y, z);
        const dp6 = periodicNoise3(x, y, z, 6, 743);

        detailData[ptr++] = Math.round(d4 * 255);
        detailData[ptr++] = Math.round(d8 * 255);
        detailData[ptr++] = Math.round(d12 * 255);
        detailData[ptr++] = Math.round(dp6 * 255);
      }
    }
  }

  const detailTex = new THREE.Data3DTexture(detailData, D, D, D);
  detailTex.format = THREE.RGBAFormat;
  detailTex.type = THREE.UnsignedByteType;
  detailTex.minFilter = THREE.LinearFilter;
  detailTex.magFilter = THREE.LinearFilter;
  detailTex.wrapS = THREE.RepeatWrapping;
  detailTex.wrapT = THREE.RepeatWrapping;
  detailTex.wrapR = THREE.RepeatWrapping;
  detailTex.unpackAlignment = 1;
  detailTex.needsUpdate = true;

  cachedNoise3D = { shapeTex, detailTex };
  return cachedNoise3D;
}
