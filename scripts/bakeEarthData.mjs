import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import * as topojson from 'topojson-client';

const ROOT = 'e:/Github projects/baltic-sea-sim';
const landTopo = JSON.parse(fs.readFileSync(path.join(ROOT, 'node_modules/world-atlas/land-50m.json'), 'utf8'));
const landGeo = topojson.feature(landTopo, landTopo.objects.land);

// Extract all outer/hole rings from Polygon / MultiPolygon / FeatureCollection
const rings = [];
function collectGeom(geom) {
  if (!geom) return;
  if (geom.type === 'FeatureCollection') {
    for (const f of geom.features) collectGeom(f.geometry);
  } else if (geom.type === 'Feature') {
    collectGeom(geom.geometry);
  } else if (geom.type === 'Polygon') {
    for (const ring of geom.coordinates) rings.push(ring);
  } else if (geom.type === 'MultiPolygon') {
    for (const poly of geom.coordinates) {
      for (const ring of poly) rings.push(ring);
    }
  }
}
collectGeom(landGeo);
console.log(`Loaded Natural Earth 50m land: ${rings.length} rings`);

// 1. Scanline rasterize all 50m land polygons onto exact 1024x512 equirectangular grid!
//    u = (lon + 180) / 360 in [0..1], v = (90 - lat) / 180 in [0..1]
const W = 1024;
const H = 512;
const mask = new Uint8Array(W * H);

// Precompute ring bounding boxes in pixel Y for ultra-fast scanline fill
const ringData = rings.map((ring) => {
  let minY = H, maxY = -1;
  const pts = new Float32Array(ring.length * 2);
  for (let i = 0; i < ring.length; i++) {
    const lon = ring[i][0];
    const lat = ring[i][1];
    const x = ((lon + 180) / 360) * W;
    const y = ((90 - lat) / 180) * H;
    pts[i * 2 + 0] = x;
    pts[i * 2 + 1] = y;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { pts, len: ring.length, minY, maxY };
});

for (let iy = 0; iy < H; iy++) {
  const sy = iy + 0.5;
  const xs = [];
  for (let r = 0; r < ringData.length; r++) {
    const rd = ringData[r];
    if (sy < rd.minY || sy > rd.maxY) continue;
    const pts = rd.pts;
    const n = rd.len;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const x1 = pts[j * 2 + 0];
      const y1 = pts[j * 2 + 1];
      const x2 = pts[i * 2 + 0];
      const y2 = pts[i * 2 + 1];
      // Skip antimeridian wrap artifacts (edges jumping > 180 deg)
      if (Math.abs(x2 - x1) > W * 0.5) continue;
      if ((y1 <= sy && y2 > sy) || (y2 <= sy && y1 > sy)) {
        const t = (sy - y1) / (y2 - y1);
        xs.push(x1 + t * (x2 - x1));
      }
    }
  }
  xs.sort((a, b) => a - b);
  const rowOff = iy * W;
  for (let k = 0; k + 1 < xs.length; k += 2) {
    const xStart = Math.max(0, Math.floor(xs[k]));
    const xEnd = Math.min(W - 1, Math.floor(xs[k + 1]));
    for (let ix = xStart; ix <= xEnd; ix++) {
      mask[rowOff + ix] = 1;
    }
  }
}

// Fill Antarctica cleanly at the extreme south pole (lat < -84.5 deg) where equirectangular antimeridian splits
for (let iy = Math.floor(H * (174.5 / 180)); iy < H; iy++) {
  mask.fill(1, iy * W, (iy + 1) * W);
}

let landCount = 0;
for (let i = 0; i < mask.length; i++) landCount += mask[i];
console.log(`Rasterized 1024x512 mask: ${((landCount / mask.length) * 100).toFixed(2)}% land`);

// Pack 1-bit mask -> deflate -> base64 (tiny ~14 KB!)
const packedBits = new Uint8Array((W * H) / 8);
for (let i = 0; i < W * H; i++) {
  if (mask[i]) packedBits[i >> 3] |= 1 << (i & 7);
}
const maskDeflated = zlib.deflateSync(Buffer.from(packedBits), { level: 9 });
console.log(`Deflated 1024x512 mask: ${maskDeflated.length} bytes`);

// 2. Decode public/assets/earth-topology.png (pure Node PNG parser) -> downsample to 256x128 heightmap!
function decodePngGrayscale(filePath) {
  const buf = fs.readFileSync(filePath);
  let pos = 8;
  let width = 0, height = 0, bitDepth = 0, colorType = 0;
  const idats = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idats.push(data);
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idats));
  const bpp = colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 6 ? 4 : colorType === 4 ? 2 : 1;
  const stride = width * bpp;
  const recon = new Uint8Array(height * stride);

  function paeth(a, b, c) {
    const p = a + b - c;
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  }

  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowIn = y * (stride + 1) + 1;
    const rowOut = y * stride;
    for (let x = 0; x < stride; x++) {
      const cur = raw[rowIn + x];
      const a = x >= bpp ? recon[rowOut + x - bpp] : 0;
      const b = y > 0 ? recon[rowOut - stride + x] : 0;
      const c = x >= bpp && y > 0 ? recon[rowOut - stride + x - bpp] : 0;
      let val = cur;
      if (filter === 1) val = (cur + a) & 255;
      else if (filter === 2) val = (cur + b) & 255;
      else if (filter === 3) val = (cur + ((a + b) >> 1)) & 255;
      else if (filter === 4) val = (cur + paeth(a, b, c)) & 255;
      recon[rowOut + x] = val;
    }
  }
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    gray[i] = recon[i * bpp];
  }
  return { width, height, gray, bitDepth, colorType };
}

const topo = decodePngGrayscale(path.join(ROOT, 'public/assets/earth-topology.png'));
console.log(`Decoded earth-topology.png: ${topo.width}x${topo.height} (colorType=${topo.colorType})`);

const TW = 256;
const TH = 128;
const topoSmall = new Uint8Array(TW * TH);
for (let iy = 0; iy < TH; iy++) {
  const sy = Math.min(topo.height - 1, Math.floor(((iy + 0.5) / TH) * topo.height));
  for (let ix = 0; ix < TW; ix++) {
    const sx = Math.min(topo.width - 1, Math.floor(((ix + 0.5) / TW) * topo.width));
    topoSmall[iy * TW + ix] = topo.gray[sy * topo.width + sx];
  }
}

// Simple browser+Node compatible RLE for 1-bit land mask (no zlib needed in browser runtime!)
// Runs of 0s and 1s alternating (starting with 0), encoded as variable-length bytes (<= 127 literal, >127 two-byte)
const rleOut = [];
let curBit = 0;
let runLen = 0;
function emitRun(len) {
  while (len >= 16383) {
    rleOut.push(0xff, 0x7f);
    rleOut.push(0); // zero run of opposite bit
    len -= 16383;
  }
  if (len < 128) {
    rleOut.push(len);
  } else {
    rleOut.push((len & 0x7f) | 0x80, len >> 7);
  }
}
for (let i = 0; i < W * H; i++) {
  const b = mask[i];
  if (b === curBit) {
    runLen++;
  } else {
    emitRun(runLen);
    curBit = b;
    runLen = 1;
  }
}
emitRun(runLen);

const rleB64 = Buffer.from(rleOut).toString('base64');
const topoB64 = Buffer.from(topoSmall).toString('base64');
console.log(`RLE 1024x512 land mask: ${rleOut.length} bytes (${rleB64.length} chars base64)`);
console.log(`Topo 256x128 heightmap: ${topoSmall.length} bytes (${topoB64.length} chars base64)`);

const tsOut = `// AUTO-GENERATED from Natural Earth 50m (world-atlas) + NASA Earth Topology
// 100% browser + Node compatible (zero external runtime decompression deps!)
export const EARTH_MASK_W = ${W};
export const EARTH_MASK_H = ${H};
export const EARTH_TOPO_W = ${TW};
export const EARTH_TOPO_H = ${TH};

const EARTH_MASK_RLE_B64 = '${rleB64}';
const EARTH_TOPO_B64 = '${topoB64}';

function decodeB64(b64: string): Uint8Array {
  const bin = globalThis.atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function decodeEarthLandMask(): Uint8Array {
  const src = decodeB64(EARTH_MASK_RLE_B64);
  const out = new Uint8Array(EARTH_MASK_W * EARTH_MASK_H);
  let ptr = 0;
  let bit = 0;
  let i = 0;
  while (i < src.length && ptr < out.length) {
    let run = src[i++];
    if (run & 0x80) {
      run = (run & 0x7f) | (src[i++] << 7);
    }
    if (bit === 1) {
      const end = Math.min(out.length, ptr + run);
      out.fill(1, ptr, end);
    }
    ptr += run;
    bit ^= 1;
  }
  return out;
}

export function decodeEarthTopography(): Uint8Array {
  return decodeB64(EARTH_TOPO_B64);
}
`;

fs.writeFileSync(path.join(ROOT, 'src/sim/earthBakedData.ts'), tsOut, 'utf8');
console.log('Wrote src/sim/earthBakedData.ts successfully!');
