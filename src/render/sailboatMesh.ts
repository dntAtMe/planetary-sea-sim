import * as THREE from 'three';

export type VisualBoatClass = 'light-racer' | 'heavy-cruiser';

export interface SailboatVisualInput {
  boatClass: VisualBoatClass;
  loaM: number;
  beamM: number;
  draftM: number;
  freeboardM: number;
  mastHeightM: number;
  boomLengthM: number;
  boomHeightM: number;
  cabinHeightM: number;
  hullColorHex: number;
  deckColorHex: number;
  sailTintHex: number;

  // Live animation state:
  boomAngleRad: number;     // Negative = boom out to port, Positive = boom out to starboard (matching right-handed convention!)
  jibAngleRad: number;      // Clew angle relative to centerline
  rudderAngleRad: number;   // Rudder blade deflection
  mainReef: 0 | 1 | 2 | 3;  // 0 = Full, 1 = Reef 1 (72%), 2 = Reef 2 (48%), 3 = Furled/Down
  jibFurled: boolean;
  jibFurl?: number;         // Continuous 0..1 roller-furling deployment (1 = full, 0 = furled)
  vang?: number;            // 0..1 boom vang (0 = twisted open head, 1 = flat leech)
  outhaul?: number;         // 0..1 outhaul (0 = deep full draft, 1 = flat camber)
  gennakerUp?: boolean;     // Asymmetric downwind gennaker hoist
  gennakerAngleRad?: number;// Asymmetric gennaker clew angle
  gennakerLuff?: number;    // [0..1] gennaker collapse/luffing
  mainLuff: number;         // [0..1] fluttering cloth ripple when under-trimmed!
  jibLuff: number;          // [0..1]
  mainStall: number;        // [0..1]
  jibStall: number;         // [0..1]
  awaDeg: number;           // [-180..+180] Apparent Wind Angle relative to bow (+ starboard, - port)
  awsKnots: number;         // Apparent wind speed (drives billow camber depth & luff ripple frequency!)
  heelDeg: number;
  speedThroughWaterKnots: number;
}

export interface SailboatVisualSystem {
  group: THREE.Group;
  /** Position of the 1st-person Helm / Cockpit eye point in local boat coordinates */
  getHelmEyeLocal(): THREE.Vector3;
  /** Updates boat class geometry (if changed) and animates sails, camber, luffing ripples, boom, jib, gennaker, rudder, telltales & Windex */
  update(input: SailboatVisualInput, dt: number, simTimeSec: number): void;
}

/**
 * Local body-frame convention (100% matched to src/render/overlays.ts):
 *   -Z = Bow (Forward)
 *   +Z = Stern (Aft)
 *   +X = Starboard (Right when facing bow)
 *   -X = Port (Left when facing bow)
 *   +Y = Up (y = 0 is the design waterline)
 *
 * Rotation sign conventions (right-handed Three.js around +Y):
 *   boomPivot.rotation.y = +boomAngleRad -> aft-pointing (+Z) boom swings to +X (Starboard)
 *   jibPivot.rotation.y  = +jibAngleRad  -> aft-pointing (+Z) jib clew swings to +X (Starboard)
 *   windexPivot.rotation.y = -awaRad     -> forward-pointing (-Z) arrow points into AWA (+ starboard, - port)
 *   rudderPivot.rotation.y = +rudderAngleRad -> aft blade deflects to +X (Starboard), forward tiller swings to -X (Port)
 *   helmWheel.rotation.z   = -rudderAngleRad * 3.0 -> top of wheel turns clockwise to +X (Starboard)
 */

const SAIL_COLS = 10; // chordwise segments (u: 0 luff -> 1 leech)
const SAIL_ROWS = 12; // spanwise segments  (v: 0 foot -> 1 head)

interface HullProfileSpec {
  isRacer: boolean;
  loa: number;
  halfBeam: number;
  freeboard: number;
  zBow: number;
  zStern: number;
  canoeDepth: number;
}

interface TelltaleRibbon {
  mesh: THREE.Mesh;
  geo: THREE.BufferGeometry;
  basePos: THREE.Vector3;
  length: number;
  side: -1 | 1; // -1 port (red), +1 starboard (green)
  kind: 'shroud' | 'jib';
  vFrac: number; // height fraction along jib luff for jib telltales
}

interface BuiltRig {
  signature: string;
  contentRoot: THREE.Group;
  helmEyeLocal: THREE.Vector3;

  // Dynamic pivots & meshes
  boomPivot: THREE.Group;
  mainSailMesh: THREE.Mesh;
  mainSailGeo: THREE.BufferGeometry;
  mainFurledMesh: THREE.Mesh;
  mainReefBundleMesh: THREE.Mesh;

  jibStayGroup: THREE.Group;
  jibPivot: THREE.Group;
  jibSailMesh: THREE.Mesh;
  jibSailGeo: THREE.BufferGeometry;
  jibFurledMesh: THREE.Mesh;

  gennakerPivot: THREE.Group;
  gennakerSailMesh: THREE.Mesh;
  gennakerSailGeo: THREE.BufferGeometry;

  rudderPivot: THREE.Group;
  helmWheelPivot: THREE.Group | null;
  windexPivot: THREE.Group;
  telltales: TelltaleRibbon[];

  // Cached sail dimensions for fast per-frame CPU vertex deformation
  isRacer: boolean;
  boomLen: number;
  fullHoistH: number;
  jibStayLen: number;
  jibClewLocalY: number;
  jibClewLocalZ: number;
  jibFootTackOff: number;
  jibHeadTopOff: number;
  gennHoistH: number;
  gennFootLen: number;

  // Disposable per-build GPU resources (excludes shared procedural textures)
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// ============================================================================
// Shared Procedural DataTextures (Zero DOM/External Asset Dependencies!)
// ============================================================================

let sharedTeakTexture: THREE.DataTexture | null = null;
let sharedNonSkidTexture: THREE.DataTexture | null = null;
let sharedSailTextureRacer: THREE.DataTexture | null = null;
let sharedSailTextureCruiser: THREE.DataTexture | null = null;

function getTeakDeckTexture(): THREE.DataTexture {
  if (sharedTeakTexture) return sharedTeakTexture;
  const w = 128;
  const h = 128;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const plankIdx = Math.floor(x / 16);
      const inPlankX = x % 16;
      const isCaulkX = inPlankX === 0 || inPlankX === 1;
      const buttOffset = (plankIdx * 43) % h;
      const isCaulkY = (y + buttOffset) % 64 === 0;
      const grain =
        Math.sin(y * 0.28 + plankIdx * 2.1) * 7 +
        Math.sin(x * 1.1 + y * 0.08) * 4 +
        ((plankIdx * 37) % 13) - 6;

      let r: number;
      let g: number;
      let b: number;
      if (isCaulkX || isCaulkY) {
        r = 34;
        g = 31;
        b = 28;
      } else {
        r = clamp(Math.round(176 + grain), 120, 215);
        g = clamp(Math.round(132 + grain * 0.8), 85, 175);
        b = clamp(Math.round(82 + grain * 0.5), 50, 125);
      }
      const idx = (y * w + x) * 4;
      data[idx + 0] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3.5, 9.0);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  sharedTeakTexture = tex;
  return tex;
}

function getNonSkidTexture(): THREE.DataTexture {
  if (sharedNonSkidTexture) return sharedNonSkidTexture;
  const w = 64;
  const h = 64;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const gx = (x % 8) - 3.5;
      const gy = (y % 8) - 3.5;
      const diamond = Math.abs(gx) + Math.abs(gy);
      const bump = diamond < 2.6 ? 18 : -10;
      const base = 76 + bump;
      const idx = (y * w + x) * 4;
      data[idx + 0] = clamp(base, 40, 120);
      data[idx + 1] = clamp(base + 4, 42, 128);
      data[idx + 2] = clamp(base + 10, 48, 136);
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 22);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  sharedNonSkidTexture = tex;
  return tex;
}

function getSailClothTexture(isRacer: boolean): THREE.DataTexture {
  if (isRacer && sharedSailTextureRacer) return sharedSailTextureRacer;
  if (!isRacer && sharedSailTextureCruiser) return sharedSailTextureCruiser;

  const w = 128;
  const h = 128;
  const data = new Uint8Array(w * h * 4);

  for (let y = 0; y < h; y++) {
    const v = y / (h - 1); // 0 = foot, 1 = head
    for (let x = 0; x < w; x++) {
      const u = x / (w - 1); // 0 = luff, 1 = leech

      // Subtle sailcloth weave & panel seams
      const weave = ((x + y) & 1) === 0 ? 3 : -3;
      const panelSeam = Math.abs((v * 7.0) % 1.0 - 0.5) > 0.485;

      // Dark camber draft stripes (so you can visually read aerodynamic belly & luffing!)
      const isDraftStripe =
        Math.abs(v - 0.27) < 0.014 ||
        Math.abs(v - 0.53) < 0.014 ||
        Math.abs(v - 0.77) < 0.013;

      // Crisp horizontal batten pockets & reefing bands
      const isBatten = isRacer
        ? Math.abs(v - 0.22) < 0.008 ||
          Math.abs(v - 0.44) < 0.008 ||
          Math.abs(v - 0.66) < 0.008 ||
          Math.abs(v - 0.87) < 0.009
        : (u > 0.42 &&
            (Math.abs(v - 0.25) < 0.007 ||
              Math.abs(v - 0.48) < 0.007 ||
              Math.abs(v - 0.70) < 0.007 ||
              Math.abs(v - 0.86) < 0.007));

      // Reef reinforcement bands at Reef 1 (~0.24 from foot) & Reef 2 (~0.46 from foot)
      const isReefCringle =
        (Math.abs(v - 0.24) < 0.022 || Math.abs(v - 0.46) < 0.022) &&
        (u < 0.07 || u > 0.91);

      // Corner reinforcement patches (tack, clew, head)
      const cornerDist = Math.min(
        Math.hypot(u, v),
        Math.hypot(1 - u, v),
        Math.hypot(u, 1 - v)
      );
      const isPatch = cornerDist < 0.11;

      let r = isRacer ? 236 : 248;
      let g = isRacer ? 242 : 246;
      let b = isRacer ? 248 : 238;

      // Subtle laminate x-ply grid on light-racer sail
      if (isRacer) {
        const diag1 = (x + y) % 12 === 0;
        const diag2 = (x - y + 256) % 12 === 0;
        if (diag1 || diag2) {
          r -= 14;
          g -= 12;
          b -= 8;
        }
      }

      if (panelSeam) {
        r -= 12;
        g -= 12;
        b -= 10;
      }

      if (isPatch) {
        r -= 14;
        g -= 13;
        b -= 11;
      }

      if (isDraftStripe) {
        if (isRacer) {
          r = 22;
          g = 118;
          b = 186;
        } else {
          r = 36;
          g = 62;
          b = 104;
        }
      } else if (isBatten) {
        r = 56;
        g = 64;
        b = 76;
      } else if (isReefCringle) {
        r = 192;
        g = 72;
        b = 54;
      } else {
        r = clamp(r + weave, 0, 255);
        g = clamp(g + weave, 0, 255);
        b = clamp(b + weave, 0, 255);
      }

      const idx = (y * w + x) * 4;
      data[idx + 0] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  if (isRacer) sharedSailTextureRacer = tex;
  else sharedSailTextureCruiser = tex;
  return tex;
}

// ============================================================================
// Parametric Lofted Hull & Deck Surface Helpers
// ============================================================================

function evalHullStation(
  spec: HullProfileSpec,
  u: number
): { z: number; hb: number; ySheer: number; yKeel: number } {
  const z = lerp(spec.zBow, spec.zStern, u);

  let hbFrac: number;
  let sheerFrac: number;
  let keelFrac: number;

  if (spec.isRacer) {
    // Sleek sport-skiff planform: razor entry, beam carried far aft to wide planing transom
    if (u < 0.001) {
      hbFrac = 0.002;
    } else if (u < 0.62) {
      const t = u / 0.62;
      hbFrac = Math.pow(Math.sin(t * Math.PI * 0.5), 0.78);
    } else {
      const t = (u - 0.62) / 0.38;
      hbFrac = 1.0 - 0.17 * t * t;
    }
    // Sporty low sheer, gentle bow lift
    sheerFrac = 1.13 - 0.24 * Math.sin(u * Math.PI * 0.78) - 0.04 * u;
    // Flat-aft planing run
    keelFrac =
      u < 0.14
        ? smoothstep(0.0, 0.14, u)
        : u < 0.58
          ? 1.0
          : lerp(1.0, 0.16, smoothstep(0.58, 1.0, u));
  } else {
    // Classic offshore cruiser planform: graceful bow, fullest amidships, tapered wineglass stern
    if (u < 0.001) {
      hbFrac = 0.002;
    } else if (u < 0.54) {
      const t = u / 0.54;
      hbFrac = Math.pow(Math.sin(t * Math.PI * 0.5), 0.86);
    } else {
      const t = (u - 0.54) / 0.46;
      hbFrac = 1.0 - 0.32 * Math.pow(t, 1.65);
    }
    // Graceful concave sheerline: proud bow, low midship waist, slight aft rise
    sheerFrac = 1.24 - 0.29 * Math.sin(u * Math.PI * 0.88) - 0.07 * u;
    // Deep ocean-going canoe body sweeping cleanly up at bow overhang and stern counter
    keelFrac =
      u < 0.18
        ? smoothstep(0.0, 0.18, u)
        : u < 0.62
          ? 1.0
          : lerp(1.0, 0.22, smoothstep(0.62, 1.0, u));
  }

  return {
    z,
    hb: spec.halfBeam * hbFrac,
    ySheer: spec.freeboard * sheerFrac,
    yKeel: -spec.canoeDepth * keelFrac,
  };
}

function evalHullSectionPoint(
  spec: HullProfileSpec,
  u: number,
  v: number, // 0 = keel centerline, 1 = sheerline gunwale
  side: -1 | 1
): { x: number; y: number; z: number } {
  const st = evalHullStation(spec, u);

  // Subtle bow stem rake (classic cruiser has more bow overhang than plumb-bow racer)
  const bowOverhang = spec.isRacer ? 0.04 : 0.36;
  const stemFactor = Math.max(0, 1.0 - u / 0.16);
  const zStemOffset = stemFactor * stemFactor * (1.0 - v) * bowOverhang;

  let xFrac: number;
  let yFrac: number;
  if (spec.isRacer) {
    // Flared modern sport-skiff hull with crisp soft chine around v = 0.45
    if (v <= 0.45) {
      const t = v / 0.45;
      xFrac = 0.80 * Math.pow(t, 0.85);
      yFrac = 0.34 * Math.pow(t, 1.45);
    } else {
      const t = (v - 0.45) / 0.55;
      xFrac = lerp(0.80, 1.0, Math.pow(t, 0.85));
      yFrac = lerp(0.34, 1.0, t);
    }
  } else {
    // Full-bodied rounded offshore cruiser bilge
    xFrac = Math.pow(Math.sin(v * Math.PI * 0.5), 0.78);
    yFrac = Math.pow(v, 1.32);
  }

  // At very tip of bow (u = 0), keep sharp stem line
  const x = side * st.hb * xFrac;
  const y = lerp(st.yKeel, st.ySheer, yFrac);
  const z = st.z + zStemOffset;
  return { x, y, z };
}

function buildLoftedHullGeometry(
  spec: HullProfileSpec,
  hullColorHex: number,
  stripeColorHex: number,
  antifoulingHex: number,
  sheerAccentHex: number
): THREE.BufferGeometry {
  const NS = 26;
  const NV = 10;

  const positions: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  const cHull = new THREE.Color(hullColorHex);
  const cStripe = new THREE.Color(stripeColorHex);
  const cBottom = new THREE.Color(antifoulingHex);
  const cSheer = new THREE.Color(sheerAccentHex);
  const cTmp = new THREE.Color();

  const pickHullColor = (y: number, ySheer: number, v: number): THREE.Color => {
    // Clean antifouling bottom below waterline, crisp waterline boot stripe, sheer cove accent
    const wlBand = spec.isRacer ? 0.08 : 0.11;
    if (y < -0.02) {
      return cTmp.copy(cBottom);
    }
    if (y < wlBand) {
      return cTmp.copy(cStripe);
    }
    if (y > ySheer - (spec.isRacer ? 0.10 : 0.13) && y < ySheer - 0.03 && v > 0.82) {
      return cTmp.copy(cSheer);
    }
    return cTmp.copy(cHull);
  };

  // Build Starboard (side=+1) then Port (side=-1) hull shells
  const buildSide = (side: -1 | 1): number => {
    const baseVertex = positions.length / 3;
    for (let i = 0; i <= NS; i++) {
      const u = i / NS;
      const st = evalHullStation(spec, u);
      for (let j = 0; j <= NV; j++) {
        const v = j / NV;
        const p = evalHullSectionPoint(spec, u, v, side);
        positions.push(p.x, p.y, p.z);
        const col = pickHullColor(p.y, st.ySheer, v);
        colors.push(col.r, col.g, col.b);
      }
    }
    const stride = NV + 1;
    for (let i = 0; i < NS; i++) {
      for (let j = 0; j < NV; j++) {
        const a = baseVertex + i * stride + j;
        const b = baseVertex + (i + 1) * stride + j;
        const c = baseVertex + i * stride + (j + 1);
        const d = baseVertex + (i + 1) * stride + (j + 1);
        if (side === 1) {
          // Outward +X / -Y normal
          indices.push(a, c, b, b, c, d);
        } else {
          // Outward -X / -Y normal
          indices.push(a, b, c, b, d, c);
        }
      }
    }
    return baseVertex;
  };

  buildSide(1);
  buildSide(-1);

  // Close Stern Transom (normal +Z)
  const stStern = evalHullStation(spec, 1.0);
  const transomTopY = spec.isRacer
    ? Math.min(stStern.ySheer - 0.24, spec.freeboard - 0.26)
    : stStern.ySheer;
  const centerIdx = positions.length / 3;
  const transomCenterY = lerp(stStern.yKeel, transomTopY, 0.55);
  positions.push(0, transomCenterY, stStern.z);
  colors.push(cHull.r, cHull.g, cHull.b);

  const ringIndices: number[] = [];
  // Starboard bottom -> sheer
  for (let j = 0; j <= NV; j++) {
    const v = j / NV;
    const p = evalHullSectionPoint(spec, 1.0, v, 1);
    const py = spec.isRacer ? Math.min(p.y, transomTopY) : p.y;
    ringIndices.push(positions.length / 3);
    positions.push(p.x, py, p.z);
    const col = pickHullColor(py, stStern.ySheer, v);
    colors.push(col.r, col.g, col.b);
  }
  // Port sheer -> bottom
  for (let j = NV; j >= 0; j--) {
    const v = j / NV;
    const p = evalHullSectionPoint(spec, 1.0, v, -1);
    const py = spec.isRacer ? Math.min(p.y, transomTopY) : p.y;
    ringIndices.push(positions.length / 3);
    positions.push(p.x, py, p.z);
    const col = pickHullColor(py, stStern.ySheer, v);
    colors.push(col.r, col.g, col.b);
  }

  for (let k = 0; k < ringIndices.length - 1; k++) {
    indices.push(centerIdx, ringIndices[k], ringIndices[k + 1]);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Builds lofted deck surface (foredeck, side decks, aft deck) with clean crown camber */
function buildDeckSurfaceGeometry(
  spec: HullProfileSpec,
  uStart: number,
  uEnd: number,
  innerFracFn: (u: number) => number,
  yOffset: number
): THREE.BufferGeometry {
  const NU = Math.max(4, Math.round((uEnd - uStart) * 26));
  const NV = 4;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const buildHalf = (side: -1 | 1): void => {
    const baseVertex = positions.length / 3;
    for (let i = 0; i <= NU; i++) {
      const u = lerp(uStart, uEnd, i / NU);
      const st = evalHullStation(spec, u);
      const innerFrac = innerFracFn(u);
      for (let j = 0; j <= NV; j++) {
        const w = lerp(innerFrac, 1.0, j / NV);
        const x = side * st.hb * w;
        // Subtle realistic deck crown camber
        const crown = (1.0 - w * w) * (spec.isRacer ? 0.05 : 0.09);
        const y = st.ySheer + crown + yOffset;
        positions.push(x, y, st.z);
        uvs.push(x / (spec.halfBeam * 2) + 0.5, u);
      }
    }
    const stride = NV + 1;
    for (let i = 0; i < NU; i++) {
      for (let j = 0; j < NV; j++) {
        const a = baseVertex + i * stride + j;
        const b = baseVertex + (i + 1) * stride + j;
        const c = baseVertex + i * stride + (j + 1);
        const d = baseVertex + (i + 1) * stride + (j + 1);
        if (side === 1) {
          indices.push(a, b, c, b, d, c); // +Y normal
        } else {
          indices.push(a, c, b, b, c, d); // +Y normal
        }
      }
    }
  };

  buildHalf(1);
  buildHalf(-1);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Builds a clean tapered airfoil-like foil geometry for keel fin & rudder blade */
function buildFoilBladeGeometry(
  topChord: number,
  botChord: number,
  span: number,
  thicknessRatio: number,
  sweepAft: number
): THREE.BufferGeometry {
  const N = 16;
  const shape = new THREE.Shape();
  // Build unit NACA-00xx foil profile along Z (mapped from shape X -> later rotated)
  for (let i = 0; i <= N; i++) {
    const beta = (i / N) * Math.PI;
    const x = 0.5 * (1 - Math.cos(beta)); // 0 (leading edge) -> 1 (trailing edge)
    const yt =
      5 *
      thicknessRatio *
      (0.2969 * Math.sqrt(Math.max(0, x)) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1015 * x * x * x * x);
    if (i === 0) shape.moveTo(x - 0.3, yt);
    else shape.lineTo(x - 0.3, yt);
  }
  for (let i = N - 1; i >= 0; i--) {
    const beta = (i / N) * Math.PI;
    const x = 0.5 * (1 - Math.cos(beta));
    const yt =
      5 *
      thicknessRatio *
      (0.2969 * Math.sqrt(Math.max(0, x)) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1015 * x * x * x * x);
    shape.lineTo(x - 0.3, -yt);
  }
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: span,
    steps: 4,
    bevelEnabled: false,
  });
  // ExtrudeGeometry extrudes along +Z, profile in XY.
  // Rotate so leading edge is -Z, trailing edge is +Z, thickness is X, span goes downwards (-Y).
  geo.rotateX(Math.PI / 2); // now profile X->X, Y->-Z, depth->-Y
  geo.rotateY(-Math.PI / 2); // now profile chord goes -Z to +Z, thickness along X!

  // Apply realistic planform taper & aft sweep along span (-Y from 0 to -span)
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i); // 0 at root -> -span at tip
    const t = clamp(-y / Math.max(0.001, span), 0, 1);
    const chord = lerp(topChord, botChord, t);
    const x = pos.getX(i) * chord;
    const z = pos.getZ(i) * chord + sweepAft * t;
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

/** Helper to place a crisp cylindrical strut/wire between two 3D points */
function createCylinderBetween(
  a: THREE.Vector3,
  b: THREE.Vector3,
  radiusTop: number,
  radiusBot: number,
  mat: THREE.Material,
  radialSegments = 6,
  geometries?: THREE.BufferGeometry[]
): THREE.Mesh {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(0.001, dir.length());
  const geo = new THREE.CylinderGeometry(radiusTop, radiusBot, len, radialSegments);
  if (geometries) geometries.push(geo);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  return mesh;
}

/** Creates an empty indexed grid BufferGeometry for a dynamically deformed sail */
function createSailGridGeometry(cols: number, rows: number): THREE.BufferGeometry {
  const vCount = (cols + 1) * (rows + 1);
  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const indices: number[] = [];

  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const idx = r * (cols + 1) + c;
      uvs[idx * 2 + 0] = u;
      uvs[idx * 2 + 1] = v;
      normals[idx * 3 + 0] = 1;
    }
  }

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * (cols + 1) + c;
      const b = a + 1;
      const d = (r + 1) * (cols + 1) + c;
      const e = d + 1;
      indices.push(a, b, d, b, e, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/** Creates a lightweight 4-segment streaming yarn telltale ribbon */
function createTelltaleRibbon(
  basePos: THREE.Vector3,
  length: number,
  width: number,
  side: -1 | 1,
  kind: 'shroud' | 'jib',
  vFrac: number,
  mat: THREE.Material,
  geometries: THREE.BufferGeometry[]
): TelltaleRibbon {
  const segs = 4;
  const positions = new Float32Array((segs + 1) * 2 * 3);
  const indices: number[] = [];
  for (let i = 0; i < segs; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    indices.push(a, b, c, b, d, c);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geometries.push(geo);

  // Initialize flat strip along +Z
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const z = t * length;
    const halfW = width * 0.5 * (1 - t * 0.35);
    positions[(i * 2 + 0) * 3 + 0] = 0;
    positions[(i * 2 + 0) * 3 + 1] = -halfW;
    positions[(i * 2 + 0) * 3 + 2] = z;
    positions[(i * 2 + 1) * 3 + 0] = 0;
    positions[(i * 2 + 1) * 3 + 1] = halfW;
    positions[(i * 2 + 1) * 3 + 2] = z;
  }
  geo.computeVertexNormals();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(basePos);
  mesh.frustumCulled = false;

  return { mesh, geo, basePos: basePos.clone(), length, side, kind, vFrac };
}

// ============================================================================
// Complete Yacht Rig Builder (Light Racer & Heavy Cruiser)
// ============================================================================

function computeSignature(input: SailboatVisualInput): string {
  return [
    input.boatClass,
    input.loaM.toFixed(2),
    input.beamM.toFixed(2),
    input.draftM.toFixed(2),
    input.freeboardM.toFixed(2),
    input.mastHeightM.toFixed(2),
    input.boomLengthM.toFixed(2),
    input.boomHeightM.toFixed(2),
    input.cabinHeightM.toFixed(2),
    input.hullColorHex,
    input.deckColorHex,
    input.sailTintHex,
  ].join('|');
}

function buildYachtRig(input: SailboatVisualInput): BuiltRig {
  const isRacer = input.boatClass === 'light-racer';
  const loa = Math.max(4.5, input.loaM);
  const beam = Math.max(1.6, input.beamM);
  const halfBeam = beam * 0.5;
  const draft = Math.max(0.9, input.draftM);
  const freeboard = Math.max(0.42, input.freeboardM);
  const cabinHeight = Math.max(0.05, input.cabinHeightM);

  const zBow = -loa * 0.52;
  const zStern = loa * 0.48;
  const canoeDepth = isRacer ? Math.min(0.34, draft * 0.24) : Math.min(0.58, draft * 0.30);

  const hullSpec: HullProfileSpec = {
    isRacer,
    loa,
    halfBeam,
    freeboard,
    zBow,
    zStern,
    canoeDepth,
  };

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  const contentRoot = new THREE.Group();

  // --- Materials ---
  const hullMat = trackMat(
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: isRacer ? 0.18 : 0.24,
      metalness: 0.08,
    })
  );

  const deckMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: isRacer ? input.deckColorHex : 0xffffff,
      map: isRacer ? getNonSkidTexture() : getTeakDeckTexture(),
      roughness: isRacer ? 0.84 : 0.68,
      metalness: 0.03,
    })
  );

  const fiberglassWhiteMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xf4f7fb,
      roughness: 0.24,
      metalness: 0.05,
    })
  );

  const teakTrimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xa67444,
      roughness: 0.65,
      metalness: 0.04,
    })
  );

  const tintedGlassMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x0c1b2e,
      roughness: 0.12,
      metalness: 0.65,
    })
  );

  const stainlessMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xdbe5f0,
      roughness: 0.22,
      metalness: 0.88,
    })
  );

  const sparMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: isRacer ? 0x1c222b : 0xcbd5e1,
      roughness: isRacer ? 0.36 : 0.30,
      metalness: isRacer ? 0.42 : 0.82,
    })
  );

  const riggingWireMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xc2cedb,
      roughness: 0.35,
      metalness: 0.85,
    })
  );

  const darkAccentMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x1f2937,
      roughness: 0.55,
      metalness: 0.25,
    })
  );

  const keelMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: isRacer ? 0x172538 : 0x5c1f24,
      roughness: 0.45,
      metalness: 0.20,
    })
  );

  const sailMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: input.sailTintHex,
      map: getSailClothTexture(isRacer),
      emissive: isRacer ? 0xdbeafe : 0xfef9ef,
      emissiveMap: getSailClothTexture(isRacer),
      emissiveIntensity: 0.14,
      roughness: isRacer ? 0.50 : 0.68,
      metalness: 0.02,
      side: THREE.DoubleSide,
    })
  );

  const sailCoverMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: isRacer ? 0x1e293b : 0x1b365d,
      roughness: 0.78,
      metalness: 0.04,
    })
  );

  const windexMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xff3b2f,
      emissive: 0x66120c,
      emissiveIntensity: 0.45,
      roughness: 0.32,
      metalness: 0.1,
    })
  );

  const portTellMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0xff3040,
      side: THREE.DoubleSide,
    })
  );

  const stbdTellMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0x18e066,
      side: THREE.DoubleSide,
    })
  );

  // --- 1. Sculpted Lofted Hull ---
  const stripeHex = isRacer ? 0x0ea5e9 : 0xf8fafc;
  const antifoulingHex = isRacer ? 0x1a2639 : 0x6a2026;
  const sheerAccentHex = isRacer ? 0x0284c7 : 0xd4a446;

  const hullGeo = trackGeo(
    buildLoftedHullGeometry(hullSpec, input.hullColorHex, stripeHex, antifoulingHex, sheerAccentHex)
  );
  const hullMesh = new THREE.Mesh(hullGeo, hullMat);
  hullMesh.castShadow = true;
  hullMesh.receiveShadow = true;
  contentRoot.add(hullMesh);

  // --- 2. Foredeck, Side Decks, Aft Deck & Recessed Cockpit ---
  const uCockpitStart = isRacer ? 0.46 : 0.60;
  const uCockpitEnd = isRacer ? 0.99 : 0.91;

  // Foredeck (u: 0 -> uCockpitStart)
  const foredeckGeo = trackGeo(buildDeckSurfaceGeometry(hullSpec, 0, uCockpitStart, () => 0, -0.01));
  const foredeckMesh = new THREE.Mesh(foredeckGeo, deckMat);
  foredeckMesh.receiveShadow = true;
  contentRoot.add(foredeckMesh);

  // Recessed Cockpit Tub dimensions (computed first so side decks meet coamings watertightly!)
  const stCStart = evalHullStation(hullSpec, uCockpitStart);
  const stCEnd = evalHullStation(hullSpec, uCockpitEnd);
  const cockpitZMid = (stCStart.z + stCEnd.z) * 0.5;
  const cockpitLen = Math.max(1.2, stCEnd.z - stCStart.z);
  const sideInnerFrac = isRacer ? 0.78 : 0.72;
  const cockpitWidth = Math.min(stCStart.hb, stCEnd.hb) * sideInnerFrac * 2.0;
  const cockpitHalfW = cockpitWidth * 0.5;

  // Side decks flanking the cockpit well (inner edge matched exactly to cockpitHalfW!)
  const sideDecksGeo = trackGeo(
    buildDeckSurfaceGeometry(
      hullSpec,
      uCockpitStart,
      uCockpitEnd,
      (u) => clamp(cockpitHalfW / Math.max(0.1, evalHullStation(hullSpec, u).hb), 0.15, 0.94),
      -0.01
    )
  );
  const sideDecksMesh = new THREE.Mesh(sideDecksGeo, deckMat);
  sideDecksMesh.receiveShadow = true;
  contentRoot.add(sideDecksMesh);

  // Aft deck behind cockpit (cruiser has spacious aft deck, racer has open transom)
  if (!isRacer) {
    const aftDeckGeo = trackGeo(buildDeckSurfaceGeometry(hullSpec, uCockpitEnd, 1.0, () => 0, -0.01));
    const aftDeckMesh = new THREE.Mesh(aftDeckGeo, deckMat);
    aftDeckMesh.receiveShadow = true;
    contentRoot.add(aftDeckMesh);
  }

  const soleY = freeboard - (isRacer ? 0.28 : 0.52);
  const benchY = freeboard - (isRacer ? 0.10 : 0.19);
  const benchW = cockpitWidth * (isRacer ? 0.22 : 0.25);

  const soleMesh = new THREE.Mesh(
    trackGeo(new THREE.BoxGeometry(cockpitWidth + 0.08, 0.08, cockpitLen + 0.08)),
    isRacer ? deckMat : deckMat
  );
  soleMesh.position.set(0, soleY - 0.04, cockpitZMid);
  soleMesh.receiveShadow = true;
  contentRoot.add(soleMesh);

  // Forward cockpit bulkhead
  const fwdBulkheadH = Math.max(0.3, stCStart.ySheer - soleY + 0.04);
  const fwdBulkhead = new THREE.Mesh(
    trackGeo(new THREE.BoxGeometry(cockpitWidth + 0.16, fwdBulkheadH, 0.10)),
    fiberglassWhiteMat
  );
  fwdBulkhead.position.set(0, soleY + fwdBulkheadH * 0.5, stCStart.z);
  contentRoot.add(fwdBulkhead);

  // Aft cockpit bulkhead (solid on cruiser, very low drainage lip on open-transom racer)
  if (!isRacer) {
    const aftBulkH = Math.max(0.3, stCEnd.ySheer - soleY + 0.04);
    const aftBulkhead = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(cockpitWidth + 0.16, aftBulkH, 0.10)),
      fiberglassWhiteMat
    );
    aftBulkhead.position.set(0, soleY + aftBulkH * 0.5, stCEnd.z);
    contentRoot.add(aftBulkhead);
  }

  // Port & Starboard cockpit benches + coaming walls
  for (const side of [-1, 1] as const) {
    const benchX = side * (cockpitWidth * 0.5 - benchW * 0.5);
    const benchBox = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(benchW, benchY - soleY, cockpitLen)),
      fiberglassWhiteMat
    );
    benchBox.position.set(benchX, (soleY + benchY) * 0.5, cockpitZMid);
    contentRoot.add(benchBox);

    // Teak or non-skid seat top
    const seatTop = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(benchW + 0.02, 0.035, cockpitLen - 0.04)),
      isRacer ? darkAccentMat : teakTrimMat
    );
    seatTop.position.set(benchX, benchY + 0.015, cockpitZMid);
    contentRoot.add(seatTop);

    // Outer cockpit coaming wall rising cleanly to sheer + protective backrest
    const coamingH = isRacer ? 0.16 : 0.34;
    const coaming = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(0.11, coamingH, cockpitLen + 0.08)),
      fiberglassWhiteMat
    );
    coaming.position.set(side * (cockpitWidth * 0.5 + 0.03), benchY + coamingH * 0.45, cockpitZMid);
    contentRoot.add(coaming);

    // Chrome self-tailing primary sheet winches mounted on coaming!
    const winchZ = cockpitZMid - cockpitLen * (isRacer ? 0.16 : 0.12);
    const winchBase = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(isRacer ? 0.055 : 0.085, isRacer ? 0.068 : 0.105, isRacer ? 0.10 : 0.15, 12)),
      isRacer ? darkAccentMat : stainlessMat
    );
    winchBase.position.set(
      side * (cockpitWidth * 0.5 + 0.05),
      benchY + coamingH * 0.92 + (isRacer ? 0.04 : 0.07),
      winchZ
    );
    contentRoot.add(winchBase);
  }

  // --- 3. Class-Specific Superstructure: Cabin Coachroof, Pulpit, Stanchions & Lifelines ---
  const mastZ = zBow + loa * (isRacer ? 0.40 : 0.42);
  const stMast = evalHullStation(hullSpec, (mastZ - zBow) / loa);

  if (!isRacer) {
    // === HEAVY CRUISER: Sculpted White Cabin Coachroof with Tinted Portlight Windows ===
    const cabinZStart = zBow + loa * 0.27;
    const cabinZEnd = stCStart.z + 0.05;
    const cabinLen = Math.max(2.0, cabinZEnd - cabinZStart);
    const cabinZMid = (cabinZStart + cabinZEnd) * 0.5;
    const cabinW = beam * 0.58;
    const cabinBaseY = freeboard + 0.04;

    // Tapered sculptural coachroof via extruded rounded trapezoid
    const roofShape = new THREE.Shape();
    const hwAft = cabinW * 0.5;
    const hwFwd = cabinW * 0.35;
    const hl = cabinLen * 0.5;
    roofShape.moveTo(-hwFwd, -hl);
    roofShape.quadraticCurveTo(0, -hl - 0.35, hwFwd, -hl);
    roofShape.lineTo(hwAft, hl);
    roofShape.lineTo(-hwAft, hl);
    roofShape.closePath();

    const cabinGeo = trackGeo(
      new THREE.ExtrudeGeometry(roofShape, {
        depth: cabinHeight,
        bevelEnabled: true,
        bevelThickness: 0.12,
        bevelSize: 0.10,
        bevelSegments: 3,
      })
    );
    cabinGeo.rotateX(Math.PI / 2);
    cabinGeo.translate(0, cabinBaseY + cabinHeight, cabinZMid);
    const cabinMesh = new THREE.Mesh(cabinGeo, fiberglassWhiteMat);
    cabinMesh.castShadow = true;
    cabinMesh.receiveShadow = true;
    contentRoot.add(cabinMesh);

    // Tinted panoramic side portlight windows along both sides of coachroof
    for (const side of [-1, 1] as const) {
      const winLen = cabinLen * 0.62;
      const winH = Math.min(0.24, cabinHeight * 0.42);
      const winBox = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(0.06, winH, winLen)),
        tintedGlassMat
      );
      const sideX = side * (lerp(hwFwd, hwAft, 0.56) + 0.075);
      winBox.position.set(sideX, cabinBaseY + cabinHeight * 0.54, cabinZMid + 0.18);
      winBox.rotation.y = side * -Math.atan2(hwAft - hwFwd, cabinLen);
      contentRoot.add(winBox);

      // Teak handrail on coachroof top
      const railY = cabinBaseY + cabinHeight + 0.15;
      const railX = side * (hwAft * 0.68);
      const railBar = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.022, 0.022, cabinLen * 0.66, 8)),
        teakTrimMat
      );
      railBar.rotation.x = Math.PI / 2;
      railBar.position.set(railX, railY, cabinZMid + 0.15);
      contentRoot.add(railBar);
    }

    // Forward skylight hatch on foredeck
    const hatchW = Math.min(0.75, beam * 0.22);
    const hatchFrame = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(hatchW, 0.08, hatchW * 0.95)),
      stainlessMat
    );
    hatchFrame.position.set(0, evalHullStation(hullSpec, 0.20).ySheer + 0.09, zBow + loa * 0.20);
    contentRoot.add(hatchFrame);
    const hatchGlass = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(hatchW * 0.86, 0.095, hatchW * 0.82)),
      tintedGlassMat
    );
    hatchGlass.position.copy(hatchFrame.position);
    contentRoot.add(hatchGlass);

    // Companionway sliding hatch & dark teak washboards facing aft into cockpit
    const compW = Math.min(0.88, cabinW * 0.42);
    const compHood = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(compW + 0.14, 0.14, 0.95)),
      fiberglassWhiteMat
    );
    compHood.position.set(0, cabinBaseY + cabinHeight + 0.11, cabinZEnd - 0.35);
    contentRoot.add(compHood);

    const washboard = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(compW, cabinHeight * 0.86, 0.08)),
      teakTrimMat
    );
    washboard.position.set(0, cabinBaseY + cabinHeight * 0.45, cabinZEnd + 0.06);
    contentRoot.add(washboard);

    // Stainless Steel Bow Pulpit, Stern Pushpit, Stanchions & Double Lifelines!
    const railH = 0.62;
    const stanchionUs = [0.06, 0.22, 0.38, 0.55, 0.72, 0.87, 0.97];
    for (const side of [-1, 1] as const) {
      const topPts: THREE.Vector3[] = [];
      const midPts: THREE.Vector3[] = [];
      for (const u of stanchionUs) {
        const st = evalHullStation(hullSpec, u);
        const inset = u < 0.1 ? 0.04 : 0.08;
        const x = side * Math.max(0.08, st.hb - inset);
        const base = new THREE.Vector3(x, st.ySheer + 0.02, st.z);
        const top = new THREE.Vector3(x * 1.01, st.ySheer + railH, st.z);
        const mid = new THREE.Vector3(x * 1.005, st.ySheer + railH * 0.52, st.z);
        contentRoot.add(createCylinderBetween(base, top, 0.015, 0.017, stainlessMat, 6, geometries));
        topPts.push(top);
        midPts.push(mid);
      }
      for (let k = 0; k < topPts.length - 1; k++) {
        const isPulpit = k === 0 || k === topPts.length - 2;
        const wireR = isPulpit ? 0.015 : 0.007;
        contentRoot.add(createCylinderBetween(topPts[k], topPts[k + 1], wireR, wireR, stainlessMat, 6, geometries));
        contentRoot.add(createCylinderBetween(midPts[k], midPts[k + 1], wireR * 0.85, wireR * 0.85, stainlessMat, 6, geometries));
      }
    }

    // Wrap bow pulpit across stem & stern pushpit rails at quarters
    const bowPulpitSt = evalHullStation(hullSpec, 0.06);
    const bowTipSt = evalHullStation(hullSpec, 0.008);
    const bowNoseTop = new THREE.Vector3(0, bowTipSt.ySheer + railH + 0.04, bowTipSt.z - 0.14);
    for (const side of [-1, 1] as const) {
      const pTop = new THREE.Vector3(side * Math.max(0.08, bowPulpitSt.hb - 0.04), bowPulpitSt.ySheer + railH, bowPulpitSt.z);
      contentRoot.add(createCylinderBetween(pTop, bowNoseTop, 0.016, 0.016, stainlessMat, 6, geometries));
    }
    const bowStemBase = new THREE.Vector3(0, bowTipSt.ySheer + 0.02, bowTipSt.z + 0.05);
    contentRoot.add(createCylinderBetween(bowStemBase, bowNoseTop, 0.016, 0.016, stainlessMat, 6, geometries));

    // Raised Teak Toe-Rail along gunwale
    for (const side of [-1, 1] as const) {
      for (let i = 0; i < 16; i++) {
        const u0 = i / 16;
        const u1 = (i + 1) / 16;
        const s0 = evalHullStation(hullSpec, u0);
        const s1 = evalHullStation(hullSpec, u1);
        const p0 = new THREE.Vector3(side * Math.max(0.03, s0.hb - 0.03), s0.ySheer + 0.035, s0.z);
        const p1 = new THREE.Vector3(side * Math.max(0.03, s1.hb - 0.03), s1.ySheer + 0.035, s1.z);
        contentRoot.add(createCylinderBetween(p0, p1, 0.025, 0.025, teakTrimMat, 6, geometries));
      }
    }
  } else {
    // === LIGHT RACER: Sleek Low-Profile Racing Cuddy, Mainsheet Traveler & Carbon Bowsprit Stub ===
    const cuddyLen = loa * 0.22;
    const cuddyW = beam * 0.46;
    const cuddyH = Math.min(0.26, Math.max(0.14, cabinHeight));
    const cuddyZ = stCStart.z - cuddyLen * 0.5;
    const cuddyGeo = trackGeo(new THREE.BoxGeometry(cuddyW, cuddyH, cuddyLen));
    const cuddyMesh = new THREE.Mesh(cuddyGeo, fiberglassWhiteMat);
    cuddyMesh.position.set(0, freeboard + cuddyH * 0.42, cuddyZ);
    contentRoot.add(cuddyMesh);

    // Sleek dark racing stripe visor on cuddy
    const visor = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(cuddyW + 0.02, cuddyH * 0.45, cuddyLen * 0.65)),
      tintedGlassMat
    );
    visor.position.set(0, freeboard + cuddyH * 0.52, cuddyZ - cuddyLen * 0.05);
    contentRoot.add(visor);

    // Athwartships Mainsheet Traveler Track across cockpit
    const travBar = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(cockpitWidth * 0.96, 0.05, 0.06)),
      sparMat
    );
    travBar.position.set(0, soleY + 0.22, cockpitZMid - cockpitLen * 0.14);
    contentRoot.add(travBar);

    const travCar = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(0.14, 0.09, 0.10)),
      windexMat
    );
    travCar.position.copy(travBar.position).add(new THREE.Vector3(0, 0.03, 0));
    contentRoot.add(travCar);

    // Retracted carbon bowsprit tip poking sleekly out the plumb bow
    const bowSt = evalHullStation(hullSpec, 0.0);
    const sprit = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.032, 0.038, 0.55, 10)),
      sparMat
    );
    sprit.rotation.x = Math.PI / 2;
    sprit.position.set(0, bowSt.ySheer - 0.05, zBow - 0.22);
    contentRoot.add(sprit);
  }

  // --- 4. Underwater Appendages: Fin Keel + Torpedo Lead Bulb + Animated Spade Rudder ---
  const keelTopY = -canoeDepth * 0.85;
  const keelSpan = Math.max(0.65, draft - canoeDepth * 0.85 - (isRacer ? 0.18 : 0.22));
  const keelTopChord = isRacer ? loa * 0.14 : loa * 0.20;
  const keelBotChord = isRacer ? loa * 0.09 : loa * 0.14;
  const keelFinGeo = trackGeo(
    buildFoilBladeGeometry(keelTopChord, keelBotChord, keelSpan, isRacer ? 0.11 : 0.14, loa * 0.035)
  );
  const keelFin = new THREE.Mesh(keelFinGeo, keelMat);
  keelFin.position.set(0, keelTopY, mastZ + loa * 0.05);
  contentRoot.add(keelFin);

  // Streamlined Lead Torpedo Bulb at bottom of keel
  const bulbLen = isRacer ? loa * 0.23 : loa * 0.21;
  const bulbRad = isRacer ? 0.17 : 0.24;
  const bulbGeo = trackGeo(new THREE.SphereGeometry(bulbRad, 14, 10));
  bulbGeo.scale(0.85, 0.72, bulbLen / (bulbRad * 2));
  const keelBulb = new THREE.Mesh(bulbGeo, keelMat);
  keelBulb.position.set(0, keelTopY - keelSpan, mastZ + loa * 0.08);
  contentRoot.add(keelBulb);

  // Animated Rudder Pivot (underwater spade rudder + racer tiller)
  const rudderZ = zStern - loa * (isRacer ? 0.075 : 0.095);
  const rudderPivot = new THREE.Group();
  rudderPivot.position.set(0, -canoeDepth * 0.25, rudderZ);
  contentRoot.add(rudderPivot);

  const rudderSpan = draft * (isRacer ? 0.66 : 0.68);
  const rudderGeo = trackGeo(
    buildFoilBladeGeometry(loa * 0.068, loa * 0.045, rudderSpan, 0.12, loa * 0.018)
  );
  const rudderBlade = new THREE.Mesh(rudderGeo, keelMat);
  rudderBlade.position.set(0, 0, 0.02);
  rudderPivot.add(rudderBlade);

  let helmWheelPivot: THREE.Group | null = null;
  let helmEyeLocal: THREE.Vector3;

  if (isRacer) {
    // Carbon Tiller + Hiking Extension attached directly to Rudder Stock!
    const stockH = (benchY + 0.16) - rudderPivot.position.y;
    const stock = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.035, 0.04, stockH, 10)),
      sparMat
    );
    stock.position.set(0, stockH * 0.5, 0);
    rudderPivot.add(stock);

    const tillerLen = Math.min(1.55, cockpitLen * 0.44);
    const tiller = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.020, 0.028, tillerLen, 8)),
      sparMat
    );
    tiller.rotation.x = Math.PI / 2 - 0.10;
    tiller.position.set(0, stockH + 0.06, -tillerLen * 0.5);
    rudderPivot.add(tiller);

    // Tiller hiking extension angled cleanly to port side
    const ext = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.010, 0.012, tillerLen * 0.68, 6)),
      stainlessMat
    );
    ext.rotation.z = Math.PI * 0.36;
    ext.rotation.y = 0.22;
    ext.position.set(-0.28, stockH + 0.12, -tillerLen * 0.92);
    rudderPivot.add(ext);

    helmEyeLocal = new THREE.Vector3(0, freeboard + 0.88, cockpitZMid + cockpitLen * 0.28);
  } else {
    // === HEAVY CRUISER: Helm Pedestal, Glowing Binnacle Compass & 6-Spoke Leather Helm Wheel ===
    const helmZ = stCEnd.z - Math.min(1.05, cockpitLen * 0.30);
    const pedH = (freeboard + 0.44) - soleY;

    // Pedestal column
    const ped = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.11, 0.14, pedH, 14)),
      fiberglassWhiteMat
    );
    ped.position.set(0, soleY + pedH * 0.5, helmZ);
    contentRoot.add(ped);

    // Pedestal stainless guard hoop (in front of binnacle)
    const guardH = pedH + 0.24;
    for (const side of [-1, 1] as const) {
      const gPost = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.016, 0.016, guardH, 8)),
        stainlessMat
      );
      gPost.position.set(side * 0.20, soleY + guardH * 0.5, helmZ - 0.18);
      contentRoot.add(gPost);
    }
    const gTop = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.016, 0.016, 0.42, 8)),
      stainlessMat
    );
    gTop.rotation.z = Math.PI / 2;
    gTop.position.set(0, soleY + guardH, helmZ - 0.18);
    contentRoot.add(gTop);

    // Binnacle Compass Housing & Softly Lit Compass Dome (Hero 1st-Person Detail!)
    const binnacleBase = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.115, 0.125, 0.11, 16)),
      darkAccentMat
    );
    binnacleBase.position.set(0, soleY + pedH + 0.055, helmZ);
    contentRoot.add(binnacleBase);

    const compassDomeMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffe4b5,
        emissive: 0xd97706,
        emissiveIntensity: 0.45,
        roughness: 0.18,
        metalness: 0.1,
      })
    );
    const compassDome = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.095, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.55)),
      compassDomeMat
    );
    compassDome.position.set(0, soleY + pedH + 0.10, helmZ);
    contentRoot.add(compassDome);

    // Engine Throttle Lever on starboard side of pedestal
    const throttle = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.012, 0.012, 0.22, 8)),
      stainlessMat
    );
    throttle.rotation.x = -0.35;
    throttle.position.set(0.15, soleY + pedH - 0.06, helmZ - 0.03);
    contentRoot.add(throttle);
    const throttleKnob = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.025, 10, 8)),
      windexMat
    );
    throttleKnob.position.set(0.15, soleY + pedH + 0.05, helmZ - 0.07);
    contentRoot.add(throttleKnob);

    // Animated 6-Spoke Stainless Helm Wheel facing aft toward helmsman
    const wheelRadius = Math.min(0.56, cockpitWidth * 0.24);
    helmWheelPivot = new THREE.Group();
    helmWheelPivot.position.set(0, soleY + pedH - 0.05, helmZ + 0.14);
    contentRoot.add(helmWheelPivot);

    const hub = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.055, 0.055, 0.10, 12)),
      stainlessMat
    );
    hub.rotation.x = Math.PI / 2;
    helmWheelPivot.add(hub);

    const leatherRimMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x3b2a20,
        roughness: 0.72,
        metalness: 0.08,
      })
    );
    const rim = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(wheelRadius, 0.022, 10, 28)),
      leatherRimMat
    );
    helmWheelPivot.add(rim);

    // 6 Stainless Spokes + Gold/Red King-Spoke Marker at 12 o'clock
    for (let s = 0; s < 6; s++) {
      const ang = (s / 6) * Math.PI * 2;
      const spoke = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.010, 0.012, wheelRadius, 6)),
        stainlessMat
      );
      spoke.position.set(Math.sin(ang) * wheelRadius * 0.5, Math.cos(ang) * wheelRadius * 0.5, 0);
      spoke.rotation.z = -ang;
      helmWheelPivot.add(spoke);
    }
    const kingMarker = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.026, 0.010, 8, 12)),
      windexMat
    );
    kingMarker.rotation.y = Math.PI / 2;
    kingMarker.position.set(0, wheelRadius, 0);
    helmWheelPivot.add(kingMarker);

    // 1st-Person Helm Eye standing right behind the wheel, looking cleanly over compass & coachroof to bow & horizon!
    helmEyeLocal = new THREE.Vector3(0, soleY + pedH + 0.78, helmZ + 0.72);
  }

  // --- 5. Mast, Spreaders, Standing Rigging & Masthead Windex ---
  const mastBaseY = isRacer ? freeboard : freeboard + cabinHeight;
  const boomY = Math.max(input.boomHeightM, mastBaseY + (isRacer ? 0.52 : 0.36));
  const mastheadY = Math.max(boomY + loa * 0.85, input.mastHeightM + 0.35);
  const mastTubeLen = mastheadY - mastBaseY;
  const mastRadBot = isRacer ? 0.068 : 0.095;
  const mastRadTop = isRacer ? 0.044 : 0.062;

  const mastMesh = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(mastRadTop, mastRadBot, mastTubeLen, 12)),
    sparMat
  );
  mastMesh.scale.set(0.75, 1.0, 1.25); // Aerodynamic oval spar section!
  mastMesh.position.set(0, mastBaseY + mastTubeLen * 0.5, mastZ);
  mastMesh.castShadow = true;
  contentRoot.add(mastMesh);

  // Spreaders (1 swept pair on light-racer, 2 pairs on heavy-cruiser)
  const spreaderFracs = isRacer ? [0.54] : [0.38, 0.69];
  const spreaderTipsPort: THREE.Vector3[] = [];
  const spreaderTipsStbd: THREE.Vector3[] = [];
  const spreaderRoots: THREE.Vector3[] = [];

  for (let si = 0; si < spreaderFracs.length; si++) {
    const sy = mastBaseY + mastTubeLen * spreaderFracs[si];
    const span = halfBeam * (si === 0 ? 0.78 : 0.54);
    const sweepBack = isRacer ? 0.28 : 0.16;
    const rootPt = new THREE.Vector3(0, sy, mastZ);
    const tipP = new THREE.Vector3(-span, sy + 0.08, mastZ + sweepBack);
    const tipS = new THREE.Vector3(span, sy + 0.08, mastZ + sweepBack);
    spreaderRoots.push(rootPt);
    spreaderTipsPort.push(tipP);
    spreaderTipsStbd.push(tipS);

    contentRoot.add(createCylinderBetween(rootPt, tipP, 0.016, 0.024, sparMat, 8, geometries));
    contentRoot.add(createCylinderBetween(rootPt, tipS, 0.016, 0.024, sparMat, 8, geometries));
  }

  // Forestay attachment points
  const bowSt = evalHullStation(hullSpec, 0.015);
  const tackPos = new THREE.Vector3(0, bowSt.ySheer + 0.08, bowSt.z + 0.12);
  const houndsY = isRacer ? mastBaseY + mastTubeLen * 0.87 : mastheadY - 0.16;
  const houndsPos = new THREE.Vector3(0, houndsY, mastZ - mastRadTop * 1.1);
  const mastTopPos = new THREE.Vector3(0, mastheadY, mastZ);

  // Forestay wire
  contentRoot.add(createCylinderBetween(tackPos, houndsPos, 0.008, 0.008, riggingWireMat, 6, geometries));

  // Roller-furler drum at bow tack
  const furlerDrum = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.065, 0.065, 0.16, 12)),
    darkAccentMat
  );
  furlerDrum.position.copy(tackPos).add(new THREE.Vector3(0, 0.10, 0.03));
  contentRoot.add(furlerDrum);

  // Backstay (single swept racing backstay or split Y-backstay on heavy cruiser)
  const sternSt = evalHullStation(hullSpec, 0.99);
  if (isRacer) {
    const backTack = new THREE.Vector3(0, sternSt.ySheer + 0.02, sternSt.z - 0.06);
    contentRoot.add(createCylinderBetween(mastTopPos, backTack, 0.006, 0.006, riggingWireMat, 6, geometries));
  } else {
    const ySplitPt = new THREE.Vector3(0, sternSt.ySheer + 2.4, sternSt.z - 0.18);
    const backP = new THREE.Vector3(-sternSt.hb * 0.65, sternSt.ySheer + 0.02, sternSt.z - 0.08);
    const backS = new THREE.Vector3(sternSt.hb * 0.65, sternSt.ySheer + 0.02, sternSt.z - 0.08);
    contentRoot.add(createCylinderBetween(mastTopPos, ySplitPt, 0.007, 0.007, riggingWireMat, 6, geometries));
    contentRoot.add(createCylinderBetween(ySplitPt, backP, 0.006, 0.006, riggingWireMat, 6, geometries));
    contentRoot.add(createCylinderBetween(ySplitPt, backS, 0.006, 0.006, riggingWireMat, 6, geometries));
  }

  // Cap Shrouds & Lower Shrouds
  const chainU = (mastZ - zBow) / loa + (isRacer ? 0.05 : 0.03);
  const chainSt = evalHullStation(hullSpec, clamp(chainU, 0.25, 0.65));
  const chainInset = isRacer ? 0.05 : 0.16;
  const chainPort = new THREE.Vector3(-(chainSt.hb - chainInset), chainSt.ySheer + 0.04, chainSt.z);
  const chainStbd = new THREE.Vector3(chainSt.hb - chainInset, chainSt.ySheer + 0.04, chainSt.z);
  const shroudTopPos = new THREE.Vector3(0, isRacer ? houndsY : mastheadY - 0.10, mastZ);

  const wireR = isRacer ? 0.006 : 0.008;
  // Port & Starboard cap shrouds routed cleanly over spreader tips
  for (const [chainPt, tips] of [
    [chainPort, spreaderTipsPort],
    [chainStbd, spreaderTipsStbd],
  ] as const) {
    let prev = chainPt;
    for (const tip of tips) {
      contentRoot.add(createCylinderBetween(prev, tip, wireR, wireR, riggingWireMat, 6, geometries));
      prev = tip;
    }
    contentRoot.add(createCylinderBetween(prev, shroudTopPos, wireR, wireR, riggingWireMat, 6, geometries));
    // Lower shroud to lower spreader root
    contentRoot.add(createCylinderBetween(chainPt, spreaderRoots[0], wireR * 0.9, wireR * 0.9, riggingWireMat, 6, geometries));
  }

  // Masthead Windex Weathervane Arrow
  const windexStalk = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.010, 0.012, 0.42, 6)),
    stainlessMat
  );
  windexStalk.position.set(0, mastheadY + 0.21, mastZ);
  contentRoot.add(windexStalk);

  // Reference tacking tabs (±30° fixed to masthead)
  for (const side of [-1, 1] as const) {
    const refTab = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(0.014, 0.014, 0.26)),
      stainlessMat
    );
    refTab.position.set(side * 0.07, mastheadY + 0.34, mastZ + 0.11);
    refTab.rotation.y = side * 0.52;
    contentRoot.add(refTab);
  }

  const windexPivot = new THREE.Group();
  windexPivot.position.set(0, mastheadY + 0.42, mastZ);
  contentRoot.add(windexPivot);

  const windexShaft = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.011, 0.011, 0.62, 6)),
    windexMat
  );
  windexShaft.rotation.x = Math.PI / 2;
  windexPivot.add(windexShaft);

  // Pointy arrow head facing -Z (into wind when rotation.y = -awaRad)
  const windexHead = new THREE.Mesh(
    trackGeo(new THREE.ConeGeometry(0.055, 0.16, 4)),
    windexMat
  );
  windexHead.rotation.x = -Math.PI / 2;
  windexHead.position.set(0, 0, -0.34);
  windexPivot.add(windexHead);

  // Tail fin at +Z
  const windexTail = new THREE.Mesh(
    trackGeo(new THREE.BoxGeometry(0.015, 0.14, 0.22)),
    windexMat
  );
  windexTail.position.set(0, 0.03, 0.25);
  windexPivot.add(windexTail);

  // --- 6. Pivoting Boom Group, Rigid Vang & Physically Animated Mainsail ---
  const boomLen = Math.max(2.2, input.boomLengthM);
  const fullHoistH = Math.max(3.5, mastheadY - boomY - 0.32);

  const boomPivot = new THREE.Group();
  boomPivot.position.set(0, boomY, mastZ + mastRadBot * 1.15);
  contentRoot.add(boomPivot);

  // Boom spar extending aft along +Z
  const boomSpar = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(isRacer ? 0.044 : 0.058, isRacer ? 0.052 : 0.068, boomLen, 10)),
    sparMat
  );
  boomSpar.rotation.x = Math.PI / 2;
  boomSpar.position.set(0, 0, boomLen * 0.5);
  boomSpar.castShadow = true;
  boomPivot.add(boomSpar);

  // Rigid Boom Vang (rod kicker from mast base up to underside of boom)
  const vangStart = new THREE.Vector3(0, -(boomY - mastBaseY) * 0.85, -0.02);
  const vangEnd = new THREE.Vector3(0, -0.04, boomLen * 0.28);
  boomPivot.add(createCylinderBetween(vangStart, vangEnd, 0.024, 0.028, sparMat, 8, geometries));

  // Dynamic Mainsail BufferGeometry Grid (10 x 12)
  const mainSailGeo = trackGeo(createSailGridGeometry(SAIL_COLS, SAIL_ROWS));
  const mainSailMesh = new THREE.Mesh(mainSailGeo, sailMat);
  mainSailMesh.castShadow = true;
  mainSailMesh.frustumCulled = false;
  boomPivot.add(mainSailMesh);

  // Furled mainsail cover bundle (shown when mainReef === 3)
  const mainFurledMesh = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(isRacer ? 0.095 : 0.135, isRacer ? 0.115 : 0.16, boomLen * 0.94, 10)),
    sailCoverMat
  );
  mainFurledMesh.rotation.x = Math.PI / 2;
  mainFurledMesh.scale.set(0.85, 1.0, 1.25);
  mainFurledMesh.position.set(0, isRacer ? 0.11 : 0.15, boomLen * 0.48);
  mainFurledMesh.visible = false;
  boomPivot.add(mainFurledMesh);

  // Reefed cloth roll along boom (shown when mainReef === 1 or 2)
  const mainReefBundleMesh = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.065, 0.08, boomLen * 0.90, 8)),
    sailMat
  );
  mainReefBundleMesh.rotation.x = Math.PI / 2;
  mainReefBundleMesh.position.set(0, 0.08, boomLen * 0.47);
  mainReefBundleMesh.visible = false;
  boomPivot.add(mainReefBundleMesh);

  // --- 7. Forestay-Aligned Jib / Genoa Group & Roller-Furler Sock ---
  const stayVec = new THREE.Vector3().subVectors(houndsPos, tackPos);
  const jibStayLen = stayVec.length();
  const forestayRakeRad = Math.atan2(stayVec.z, stayVec.y);

  const jibStayGroup = new THREE.Group();
  jibStayGroup.position.copy(tackPos);
  jibStayGroup.rotation.x = forestayRakeRad;
  contentRoot.add(jibStayGroup);

  const jibPivot = new THREE.Group();
  jibStayGroup.add(jibPivot);

  // Compute jib clew in jibStayGroup's raked local frame
  const clewBoatZ = isRacer
    ? mastZ - 0.25 // High-aspect non-overlapping 95% racing jib
    : mastZ + loa * 0.11; // 130% overlapping cruising genoa!
  const clewBoatY = freeboard + (isRacer ? 0.42 : 0.56);
  const relY = clewBoatY - tackPos.y;
  const relZ = clewBoatZ - tackPos.z;
  const cosR = Math.cos(forestayRakeRad);
  const sinR = Math.sin(forestayRakeRad);
  const jibClewLocalY = relY * cosR + relZ * sinR;
  const jibClewLocalZ = Math.max(1.0, -relY * sinR + relZ * cosR);
  const jibFootTackOff = 0.22;
  const jibHeadTopOff = 0.24;

  const jibSailGeo = trackGeo(createSailGridGeometry(SAIL_COLS, SAIL_ROWS));
  const jibSailMesh = new THREE.Mesh(jibSailGeo, sailMat);
  jibSailMesh.castShadow = true;
  jibSailMesh.frustumCulled = false;
  jibPivot.add(jibSailMesh);

  // Rolled furled jib sock wrapped snugly around the forestay wire when jibFurled === true
  const jibFurledLen = Math.max(1.5, jibStayLen - jibFootTackOff - jibHeadTopOff);
  const jibFurledMesh = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.052, 0.072, jibFurledLen, 10)),
    sailCoverMat
  );
  jibFurledMesh.position.set(0, jibFootTackOff + jibFurledLen * 0.5, 0);
  jibFurledMesh.visible = false;
  jibStayGroup.add(jibFurledMesh);

  // --- 7b. Asymmetric Downwind Gennaker (A2/A3 Ripstop Nylon) on Retractable Bowsprit ---
  const spritExt = isRacer ? 0.95 : 0.45;
  const gennTackPos = new THREE.Vector3(0, bowSt.ySheer + 0.06, bowSt.z - spritExt);
  if (isRacer) {
    // Sleek retractable carbon bowsprit pole extending forward of the plumb bow
    const spritAnchor = new THREE.Vector3(0, bowSt.ySheer + 0.04, bowSt.z + 0.55);
    contentRoot.add(createCylinderBetween(spritAnchor, gennTackPos, 0.032, 0.042, sparMat, 8, geometries));
  }
  const gennMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: isRacer ? 0xff5a2c : 0x2299dd,
      roughness: 0.44,
      metalness: 0.02,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.91,
    })
  );
  const gennakerPivot = new THREE.Group();
  gennakerPivot.position.copy(gennTackPos);
  contentRoot.add(gennakerPivot);

  const gennHoistH = Math.max(4.0, (isRacer ? mastheadY - 0.15 : mastheadY - 0.35) - gennTackPos.y);
  const gennFootLen = Math.max(2.6, (mastZ - gennTackPos.z) * (isRacer ? 1.48 : 1.32));
  const gennakerSailGeo = trackGeo(createSailGridGeometry(SAIL_COLS, SAIL_ROWS));
  const gennakerSailMesh = new THREE.Mesh(gennakerSailGeo, gennMat);
  gennakerSailMesh.castShadow = true;
  gennakerSailMesh.frustumCulled = false;
  gennakerSailMesh.visible = false;
  gennakerPivot.add(gennakerSailMesh);

  // --- 8. Interactive Sailing Tell-Tales (Shroud + Jib Luff Wool Ribbons) ---
  const telltales: TelltaleRibbon[] = [];

  // Shroud telltales (super visible in 1st-person Helm view!)
  const shroudTellHeight = 1.65;
  for (const [side, chainPt, tipPt, mat] of [
    [-1 as const, chainPort, spreaderTipsPort[0], portTellMat],
    [1 as const, chainStbd, spreaderTipsStbd[0], stbdTellMat],
  ] as const) {
    const tFrac = clamp(shroudTellHeight / Math.max(1.0, tipPt.y - chainPt.y), 0.15, 0.55);
    const pos = new THREE.Vector3().lerpVectors(chainPt, tipPt, tFrac);
    const tt = createTelltaleRibbon(pos, 0.44, 0.036, side, 'shroud', 0, mat, geometries);
    contentRoot.add(tt.mesh);
    telltales.push(tt);
  }

  // Jib Luff telltales (3 height stations on port & starboard faces of jib)
  const jibTellFracs = [0.28, 0.52, 0.74];
  for (const vFrac of jibTellFracs) {
    for (const side of [-1, 1] as const) {
      const mat = side === -1 ? portTellMat : stbdTellMat;
      const tt = createTelltaleRibbon(
        new THREE.Vector3(0, 0, 0),
        0.34,
        0.028,
        side,
        'jib',
        vFrac,
        mat,
        geometries
      );
      jibPivot.add(tt.mesh);
      telltales.push(tt);
    }
  }

  // --- 9. Navigation Lights (Port Red, Starboard Green, White Stern & Masthead) ---
  const navPortMat = trackMat(
    new THREE.MeshBasicMaterial({ color: 0xff2a3c })
  );
  const navStbdMat = trackMat(
    new THREE.MeshBasicMaterial({ color: 0x18f06a })
  );
  const navWhiteMat = trackMat(
    new THREE.MeshBasicMaterial({ color: 0xfff5d6 })
  );

  const navBowSt = evalHullStation(hullSpec, 0.075);
  const navY = isRacer ? navBowSt.ySheer + 0.05 : navBowSt.ySheer + 0.54;
  const navX = Math.max(0.14, navBowSt.hb - 0.05);

  const portLight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.048, 8, 8)), navPortMat);
  portLight.position.set(-navX, navY, navBowSt.z);
  contentRoot.add(portLight);

  const stbdLight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.048, 8, 8)), navStbdMat);
  stbdLight.position.set(navX, navY, navBowSt.z);
  contentRoot.add(stbdLight);

  const sternLight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.050, 8, 8)), navWhiteMat);
  sternLight.position.set(0, sternSt.ySheer + (isRacer ? 0.05 : 0.45), sternSt.z + 0.02);
  contentRoot.add(sternLight);

  const mastLight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.055, 8, 8)), navWhiteMat);
  mastLight.position.set(0, mastheadY + 0.08, mastZ);
  contentRoot.add(mastLight);

  // Subtle dark lamp housings behind bow nav lights
  for (const side of [-1, 1] as const) {
    const housing = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.06, 0.07, 0.11)), darkAccentMat);
    housing.position.set(side * (navX - 0.02), navY, navBowSt.z + 0.03);
    contentRoot.add(housing);
  }

  return {
    signature: computeSignature(input),
    contentRoot,
    helmEyeLocal,
    boomPivot,
    mainSailMesh,
    mainSailGeo,
    mainFurledMesh,
    mainReefBundleMesh,
    jibStayGroup,
    jibPivot,
    jibSailMesh,
    jibSailGeo,
    jibFurledMesh,
    gennakerPivot,
    gennakerSailMesh,
    gennakerSailGeo,
    rudderPivot,
    helmWheelPivot,
    windexPivot,
    telltales,
    isRacer,
    boomLen,
    fullHoistH,
    jibStayLen,
    jibClewLocalY,
    jibClewLocalZ,
    jibFootTackOff,
    jibHeadTopOff,
    gennHoistH,
    gennFootLen,
    geometries,
    materials,
  };
}

function disposeBuiltRig(rig: BuiltRig): void {
  for (const g of rig.geometries) g.dispose();
  for (const m of rig.materials) m.dispose();
}

// ============================================================================
// Per-Frame Dynamic Sail Cloth & Tell-Tale Physics Deformation
// ============================================================================

function updateMainsailCloth(
  rig: BuiltRig,
  hoistFrac: number,
  windSide: number,
  awsKnots: number,
  luff: number,
  stall: number,
  vang: number,
  outhaul: number,
  simTimeSec: number
): void {
  const posAttr = rig.mainSailGeo.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const footLen = rig.boomLen * 0.94;
  const hoistH = rig.fullHoistH * hoistFrac;
  const headWidth = rig.isRacer ? footLen * 0.28 : footLen * 0.045;
  const roachAmt = rig.isRacer ? footLen * 0.14 : footLen * 0.095;

  const windFactor = clamp(awsKnots / 18.0, 0.12, 1.38);
  const filledFactor = clamp(1.0 - luff * 0.85, 0.08, 1.0);
  const stallFlatten = 1.0 - stall * 0.18;
  // Outhaul controls draft fullness: 0 = deep full belly (1.28x), 1 = flat blade (0.70x)
  const outhaulDraftMul = lerp(1.28, 0.70, clamp(outhaul, 0, 1));
  const waveFreq = 10.5 + awsKnots * 0.95;
  const luffAmpBase = luff > 0.05 ? (luff - 0.05) * clamp(awsKnots / 12.0, 0.35, 1.55) * 0.12 : 0;
  const stallBuffet = stall > 0.25 ? (stall - 0.25) * clamp(awsKnots / 15.0, 0.3, 1.3) * 0.045 : 0;

  // Boom vang controls upper-leech twist: 0 = eased (wide open twisted head), 1 = cranked flat leech
  const twistSide = windSide >= 0 ? 1 : -1;
  const vangTwistMul = lerp(2.15, 0.35, clamp(vang, 0, 1));
  const twistMax = Math.abs(windSide) * (0.075 + 0.06 * clamp(awsKnots / 20.0, 0, 1)) * vangTwistMul * filledFactor;

  for (let r = 0; r <= SAIL_ROWS; r++) {
    const v = r / SAIL_ROWS;
    const y = 0.06 + v * hoistH;

    // Chord length at height fraction v (square-top fathead vs classic triangular roach)
    const baseChord = lerp(footLen, headWidth, Math.pow(v, rig.isRacer ? 1.18 : 1.0));
    const chord = baseChord + roachAmt * Math.sin(Math.PI * Math.pow(v, 0.85));

    // Spanwise camber envelope: loose-footed slight fullness at boom, peaking mid-sail
    const camberV = 0.16 + 0.84 * Math.sin(Math.PI * Math.pow(v, 0.82));
    const luffV = Math.sin(Math.PI * clamp(0.06 + 0.88 * v, 0, 1));
    const twistZ = v * v * twistMax * twistSide;

    for (let c = 0; c <= SAIL_COLS; c++) {
      const u = c / SAIL_COLS;
      const zBase = 0.05 + u * chord;

      // NACA-style forward-draft aerodynamic airfoil camber (peaking around u = 0.38)
      const camberU = Math.sin(Math.PI * Math.pow(u, 0.76));
      let x = chord * 0.155 * outhaulDraftMul * windFactor * filledFactor * stallFlatten * windSide * camberU * camberV;

      // Upper-leech twist
      x += u * chord * twistZ;

      // Traveling sinusoidal cloth luffing waves (luff -> leech) when under-trimmed!
      if (luffAmpBase > 0.0005 && u > 0) {
        const luffU = Math.pow(u, 0.65) * (0.45 + 0.55 * Math.sin(Math.PI * Math.min(1, u * 1.1)));
        const phase = u * 11.5 - simTimeSec * waveFreq + v * 2.4;
        const ripple =
          0.68 * Math.sin(phase) +
          0.32 * Math.sin(phase * 1.85 + v * 4.3);
        x += chord * luffAmpBase * luffU * luffV * ripple;
      }

      // Subtle trailing-edge leech flutter when over-sheeted / stalled
      if (stallBuffet > 0.0005 && u > 0.5) {
        const su = (u - 0.5) * 2.0;
        const sWave = Math.sin(simTimeSec * (14.0 + awsKnots * 0.7) - u * 7.0 + v * 5.0);
        x += chord * stallBuffet * su * su * luffV * sWave;
      }

      // Slight foreshortening of chord when heavily billowed (cloth length preservation!)
      const z = zBase - Math.min(chord * 0.08, (x * x) / Math.max(0.5, chord * 2.2));

      const idx = (r * (SAIL_COLS + 1) + c) * 3;
      arr[idx + 0] = x;
      arr[idx + 1] = y;
      arr[idx + 2] = z;
    }
  }

  posAttr.needsUpdate = true;
  rig.mainSailGeo.computeVertexNormals();
}

function updateGennakerCloth(
  rig: BuiltRig,
  deployFrac: number,
  windSide: number,
  awsKnots: number,
  luff: number,
  simTimeSec: number
): void {
  const posAttr = rig.gennakerSailGeo.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const hoistH = rig.gennHoistH * deployFrac;
  const footLen = rig.gennFootLen * (0.28 + 0.72 * deployFrac);
  const windFactor = clamp(awsKnots / 14.0, 0.16, 1.45);
  const filledFactor = clamp(1.0 - luff * 0.78, 0.12, 1.0);
  const sideSign = windSide >= 0 ? 1 : -1;
  const sideMag = Math.max(0.25, Math.abs(windSide));
  const waveFreq = 9.0 + awsKnots * 0.75;
  const luffAmp = luff > 0.08 ? (luff - 0.08) * clamp(awsKnots / 12.0, 0.4, 1.5) * 0.18 : 0;

  for (let r = 0; r <= SAIL_ROWS; r++) {
    const v = r / SAIL_ROWS;
    // Asymmetric spinnaker luff bows forward ahead of the tack/head line when filled!
    const luffFwdCurve = -footLen * 0.24 * Math.sin(Math.PI * Math.pow(v, 0.78)) * filledFactor * windFactor;
    const headAftShift = rig.gennFootLen * 0.32 * v;
    const y = 0.08 + v * hoistH;

    // Generous mid-girth shoulder width typical of an A2/A3 asymmetric gennaker
    const girth = footLen * (Math.pow(1.0 - v, 0.72) + 0.38 * Math.sin(Math.PI * Math.pow(v, 0.85)));
    const camberV = 0.20 + 0.80 * Math.sin(Math.PI * Math.pow(v, 0.72));

    for (let c = 0; c <= SAIL_COLS; c++) {
      const u = c / SAIL_COLS;
      const zBase = luffFwdCurve * (1.0 - u) + headAftShift + u * girth;

      // Deep round downwind parachute camber (~28% chord depth)
      const camberU = Math.sin(Math.PI * Math.pow(u, 0.68));
      let x = girth * 0.28 * windFactor * filledFactor * sideSign * sideMag * camberU * camberV;

      // Soft nylon collapse / curl ripples when under-trimmed or sailing too close to wind
      if (luffAmp > 0.0005 && u > 0) {
        const phase = u * 9.5 - simTimeSec * waveFreq + v * 3.1;
        const ripple = 0.65 * Math.sin(phase) + 0.35 * Math.sin(phase * 1.7 + v * 4.0);
        x += girth * luffAmp * Math.sin(Math.PI * u) * camberV * ripple;
      }

      const z = zBase - Math.min(girth * 0.14, (x * x) / Math.max(0.6, girth * 2.4));
      const idx = (r * (SAIL_COLS + 1) + c) * 3;
      arr[idx + 0] = x;
      arr[idx + 1] = y;
      arr[idx + 2] = z;
    }
  }

  posAttr.needsUpdate = true;
  rig.gennakerSailGeo.computeVertexNormals();
}

function updateJibCloth(
  rig: BuiltRig,
  furlScale: number,
  windSide: number,
  awsKnots: number,
  luff: number,
  stall: number,
  simTimeSec: number
): void {
  const posAttr = rig.jibSailGeo.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const tackY = rig.jibFootTackOff;
  const headY = rig.jibStayLen - rig.jibHeadTopOff;
  const clewY = lerp(tackY, rig.jibClewLocalY, furlScale);
  const clewZ = rig.jibClewLocalZ * furlScale;

  const windFactor = clamp(awsKnots / 18.0, 0.12, 1.35);
  const filledFactor = clamp(1.0 - luff * 0.85, 0.08, 1.0);
  const stallFlatten = 1.0 - stall * 0.18;
  const waveFreq = 12.0 + awsKnots * 1.05;
  const luffAmpBase = luff > 0.05 ? (luff - 0.05) * clamp(awsKnots / 12.0, 0.35, 1.6) * 0.13 : 0;
  const stallBuffet = stall > 0.25 ? (stall - 0.25) * clamp(awsKnots / 15.0, 0.3, 1.3) * 0.045 : 0;

  const twistSide = windSide >= 0 ? 1 : -1;
  const twistMax = Math.abs(windSide) * (0.07 + 0.05 * clamp(awsKnots / 20.0, 0, 1)) * filledFactor;

  for (let r = 0; r <= SAIL_ROWS; r++) {
    const v = r / SAIL_ROWS;
    // Luff point along forestay (u = 0 -> x = 0, z = 0)
    const luffY = lerp(tackY, headY, v);

    // Leech point from clew (v = 0) up to head (v = 1) with gentle hollow leech
    const leechY = lerp(clewY, headY, v);
    const hollow = -0.04 * clewZ * Math.sin(Math.PI * v);
    const leechZ = Math.max(0.03, clewZ * (1.0 - v) + hollow + 0.03 * v);

    const chord = Math.max(0.04, leechZ);
    const camberV = 0.22 + 0.78 * Math.sin(Math.PI * Math.pow(v, 0.78));
    const luffV = Math.sin(Math.PI * clamp(0.06 + 0.88 * v, 0, 1));
    const twistX = v * v * twistMax * twistSide;

    for (let c = 0; c <= SAIL_COLS; c++) {
      const u = c / SAIL_COLS;
      const y = lerp(luffY, leechY, u);
      const zBase = u * leechZ;

      const camberU = Math.sin(Math.PI * Math.pow(u, 0.72));
      let x = chord * 0.145 * windFactor * filledFactor * stallFlatten * windSide * camberU * camberV;
      x += u * chord * twistX;

      if (luffAmpBase > 0.0005 && u > 0) {
        const luffU = Math.pow(u, 0.62) * (0.42 + 0.58 * Math.sin(Math.PI * Math.min(1, u * 1.12)));
        const phase = u * 12.0 - simTimeSec * waveFreq + v * 2.8 + 1.1;
        const ripple =
          0.66 * Math.sin(phase) +
          0.34 * Math.sin(phase * 1.92 + v * 3.9);
        x += chord * luffAmpBase * luffU * luffV * ripple;
      }

      if (stallBuffet > 0.0005 && u > 0.48) {
        const su = (u - 0.48) * 1.92;
        const sWave = Math.sin(simTimeSec * (15.0 + awsKnots * 0.8) - u * 7.5 + v * 4.7);
        x += chord * stallBuffet * su * su * luffV * sWave;
      }

      const z = zBase - Math.min(chord * 0.07, (x * x) / Math.max(0.5, chord * 2.2));

      const idx = (r * (SAIL_COLS + 1) + c) * 3;
      arr[idx + 0] = x;
      arr[idx + 1] = y;
      arr[idx + 2] = z;
    }
  }

  posAttr.needsUpdate = true;
  rig.jibSailGeo.computeVertexNormals();
}

function updateTelltales(
  rig: BuiltRig,
  awaRad: number,
  awsKnots: number,
  jibWindSide: number,
  jibLuff: number,
  jibStall: number,
  jibVisible: boolean,
  simTimeSec: number
): void {
  const segs = 4;
  const speedFreq = 6.5 + awsKnots * 0.75;
  const windStrength = clamp(awsKnots / 14.0, 0.15, 1.4);

  // Jib luff positions along u ≈ 0.14 (just aft of forestay where telltales sit)
  const jibPosAttr = rig.jibSailGeo.getAttribute('position') as THREE.BufferAttribute;
  const jibArr = jibPosAttr.array as Float32Array;
  const colSample = 2; // u = 0.20

  for (let ti = 0; ti < rig.telltales.length; ti++) {
    const tt = rig.telltales[ti];
    const posAttr = tt.geo.getAttribute('position') as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;

    if (tt.kind === 'shroud') {
      // Shroud telltales stream straight downwind in local boat frame (+Z rotated by -awaRad)
      tt.mesh.rotation.y = -awaRad;
      const droop = (1.0 - clamp(awsKnots / 8.0, 0, 1)) * 0.55;
      const flutter = 0.035 + 0.045 * windStrength;
      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        const z = t * tt.length;
        const y = -t * t * tt.length * droop + Math.sin(simTimeSec * speedFreq - t * 4.5 + ti) * flutter * t * 0.35;
        const x = Math.sin(simTimeSec * (speedFreq * 1.15) - t * 5.2 + ti * 1.7) * flutter * t;
        const hw = 0.018 * (1 - t * 0.35);
        arr[(i * 2 + 0) * 3 + 0] = x;
        arr[(i * 2 + 0) * 3 + 1] = y - hw;
        arr[(i * 2 + 0) * 3 + 2] = z;
        arr[(i * 2 + 1) * 3 + 0] = x;
        arr[(i * 2 + 1) * 3 + 1] = y + hw;
        arr[(i * 2 + 1) * 3 + 2] = z;
      }
      posAttr.needsUpdate = true;
    } else {
      // Jib Luff telltales: stick right to the curved jib surface and visually indicate luff vs stall!
      tt.mesh.visible = jibVisible;
      if (!jibVisible) continue;

      const row = clamp(Math.round(tt.vFrac * SAIL_ROWS), 1, SAIL_ROWS - 1);
      const baseVIdx = (row * (SAIL_COLS + 1) + colSample) * 3;
      const nextVIdx = (row * (SAIL_COLS + 1) + colSample + 1) * 3;

      const bx = jibArr[baseVIdx + 0];
      const by = jibArr[baseVIdx + 1];
      const bz = jibArr[baseVIdx + 2];
      const dx = jibArr[nextVIdx + 0] - bx;
      const dy = jibArr[nextVIdx + 1] - by;
      const dz = jibArr[nextVIdx + 2] - bz;
      const dLen = Math.max(0.001, Math.hypot(dx, dy, dz));
      const tx = dx / dLen;
      const ty = dy / dLen;
      const tz = dz / dLen;

      // Offset slightly off port (-1) or starboard (+1) face so no z-fighting
      tt.mesh.position.set(bx + tt.side * 0.028, by, bz);
      tt.mesh.rotation.set(0, 0, 0);

      // Determine whether this ribbon is on the windward or leeward face of the jib
      // jibWindSide > 0 means wind pushes toward +X, so -1 is windward and +1 is leeward!
      const isLeeward = jibWindSide >= 0 ? tt.side === 1 : tt.side === -1;
      const isWindward = !isLeeward;

      // Attached flow = straight back along sail tangent; luffing lifts windward telltale; stall whips leeward!
      const erraticLuff = isWindward && jibLuff > 0.35 ? (jibLuff - 0.35) / 0.65 : jibLuff * 0.25;
      const erraticStall = isLeeward && jibStall > 0.45 ? (jibStall - 0.45) / 0.55 : jibStall * 0.20;
      const chaos = clamp(Math.max(erraticLuff, erraticStall), 0, 1);

      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        const dist = t * tt.length;
        const liftY = erraticLuff * 0.72 * dist * t - erraticStall * 0.35 * dist * t;
        const whipLat =
          (0.015 + chaos * 0.19) *
          t *
          Math.sin(simTimeSec * (speedFreq * (1.0 + chaos * 1.4)) - t * 6.0 + ti * 2.3);
        const whipVert =
          chaos * 0.14 * t * Math.cos(simTimeSec * (speedFreq * 1.7) - t * 5.0 + ti * 1.3);

        const px = tx * dist + tt.side * (0.01 * t + Math.abs(whipLat) * 0.4) + whipLat;
        const py = ty * dist + liftY + whipVert;
        const pz = tz * dist * (1.0 - chaos * 0.35);
        const hw = 0.014 * (1 - t * 0.35);

        arr[(i * 2 + 0) * 3 + 0] = px;
        arr[(i * 2 + 0) * 3 + 1] = py - hw;
        arr[(i * 2 + 0) * 3 + 2] = pz;
        arr[(i * 2 + 1) * 3 + 0] = px;
        arr[(i * 2 + 1) * 3 + 1] = py + hw;
        arr[(i * 2 + 1) * 3 + 2] = pz;
      }
      posAttr.needsUpdate = true;
    }
  }
}

// ============================================================================
// Public Factory: createSailboatVisual()
// ============================================================================

const DEFAULT_INITIAL_INPUT: SailboatVisualInput = {
  boatClass: 'heavy-cruiser',
  loaM: 11.4,
  beamM: 3.75,
  draftM: 2.1,
  freeboardM: 1.15,
  mastHeightM: 15.2,
  boomLengthM: 4.6,
  boomHeightM: 2.25,
  cabinHeightM: 0.62,
  hullColorHex: 0x16325b,
  deckColorHex: 0xa67c52,
  sailTintHex: 0xfbf9f2,
  boomAngleRad: 0.25,
  jibAngleRad: 0.28,
  rudderAngleRad: 0,
  mainReef: 0,
  jibFurled: false,
  jibFurl: 1,
  vang: 0.55,
  outhaul: 0.45,
  gennakerUp: false,
  gennakerAngleRad: 0.5,
  gennakerLuff: 0,
  mainLuff: 0,
  jibLuff: 0,
  mainStall: 0,
  jibStall: 0,
  awaDeg: -45,
  awsKnots: 12,
  heelDeg: 0,
  speedThroughWaterKnots: 0,
};

export function createSailboatVisual(): SailboatVisualSystem {
  const group = new THREE.Group();
  let rig: BuiltRig = buildYachtRig(DEFAULT_INITIAL_INPUT);
  group.add(rig.contentRoot);

  // Smoothed animation states for silky visual transitions (reefing, furling, gennaker hoist, Windex damping)
  let smoothMainHoist = 1.0;
  let smoothJibDeploy = 1.0;
  let smoothGennDeploy = 0.0;
  let smoothWindexRad = 0.0;
  let smoothMainWindSide = 0.6;
  let smoothJibWindSide = 0.6;
  let smoothGennWindSide = 0.6;
  let initialized = false;

  const reefTargetFrac = (reef: 0 | 1 | 2 | 3): number => {
    switch (reef) {
      case 0:
        return 1.0;
      case 1:
        return 0.78;
      case 2:
        return 0.56;
      case 3:
        return 0.0;
    }
  };

  const getHelmEyeLocal = (): THREE.Vector3 => {
    return rig.helmEyeLocal.clone();
  };

  const update = (input: SailboatVisualInput, dt: number, simTimeSec: number): void => {
    const sig = computeSignature(input);
    if (sig !== rig.signature) {
      group.remove(rig.contentRoot);
      disposeBuiltRig(rig);
      rig = buildYachtRig(input);
      group.add(rig.contentRoot);
      initialized = false;
    }

    const safeDt = clamp(Number.isFinite(dt) ? dt : 0.016, 0.001, 0.25);
    const blend = initialized ? 1.0 - Math.exp(-safeDt * 6.5) : 1.0;
    const fastBlend = initialized ? 1.0 - Math.exp(-safeDt * 12.0) : 1.0;

    // 1. Boom, Jib, Gennaker & Rudder / Helm Steering
    rig.boomPivot.rotation.y = input.boomAngleRad;
    rig.jibPivot.rotation.y = input.jibAngleRad;
    rig.gennakerPivot.rotation.y = input.gennakerAngleRad ?? input.jibAngleRad;
    rig.rudderPivot.rotation.y = input.rudderAngleRad;
    if (rig.helmWheelPivot) {
      rig.helmWheelPivot.rotation.z = -input.rudderAngleRad * 3.0;
    }

    // 2. Smooth Masthead Windex pointing dead into Apparent Wind Angle
    const awaRad = (input.awaDeg * Math.PI) / 180;
    const targetWindex = -awaRad;
    if (!initialized) {
      smoothWindexRad = targetWindex;
    } else {
      let delta = targetWindex - smoothWindexRad;
      while (delta > Math.PI) delta -= Math.PI * 2;
      while (delta < -Math.PI) delta += Math.PI * 2;
      smoothWindexRad += delta * fastBlend;
    }
    const windexJitter =
      Math.sin(simTimeSec * (7.0 + input.awsKnots * 0.4)) * 0.025 * clamp(input.awsKnots / 15, 0.2, 1.0);
    rig.windexPivot.rotation.y = smoothWindexRad + windexJitter;

    // 3. Smooth Mainsail Reefing & Aerodynamic Cloth Deformation (with Vang twist & Outhaul camber)
    const targetHoist = reefTargetFrac(input.mainReef);
    smoothMainHoist = lerp(smoothMainHoist, targetHoist, blend);

    // Exact leeward pressure sign in sail-local frame: -sin(awa + sailAngle)
    const rawMainSide = -Math.sin(awaRad + input.boomAngleRad);
    smoothMainWindSide = lerp(smoothMainWindSide, rawMainSide, blend);

    const mainFlying = smoothMainHoist > 0.06;
    rig.mainSailMesh.visible = mainFlying;
    rig.mainFurledMesh.visible = !mainFlying;
    rig.mainReefBundleMesh.visible = mainFlying && input.mainReef > 0;
    if (rig.mainReefBundleMesh.visible) {
      const reefScale = input.mainReef === 1 ? 0.85 : 1.25;
      rig.mainReefBundleMesh.scale.set(reefScale, 1.0, reefScale);
    }
    if (mainFlying) {
      updateMainsailCloth(
        rig,
        smoothMainHoist,
        smoothMainWindSide,
        input.awsKnots,
        clamp(input.mainLuff, 0, 1),
        clamp(input.mainStall, 0, 1),
        input.vang ?? 0.55,
        input.outhaul ?? 0.45,
        simTimeSec
      );
    }

    // 4. Smooth Jib / Genoa Continuous Roller-Furling & Aerodynamic Cloth Deformation
    const targetJibDeploy = clamp(input.jibFurl ?? (input.jibFurled ? 0.0 : 1.0), 0.0, 1.0);
    smoothJibDeploy = lerp(smoothJibDeploy, targetJibDeploy, blend);

    const rawJibSide = -Math.sin(awaRad + input.jibAngleRad);
    smoothJibWindSide = lerp(smoothJibWindSide, rawJibSide, blend);

    const jibFlying = smoothJibDeploy > 0.08;
    rig.jibSailMesh.visible = jibFlying;
    rig.jibFurledMesh.visible = !jibFlying || smoothJibDeploy < 0.92;
    if (rig.jibFurledMesh.visible) {
      const sockScale = lerp(1.0, 0.42, smoothJibDeploy);
      rig.jibFurledMesh.scale.set(sockScale, 1.0, sockScale);
    }
    if (jibFlying) {
      updateJibCloth(
        rig,
        smoothJibDeploy,
        smoothJibWindSide,
        input.awsKnots,
        clamp(input.jibLuff, 0, 1),
        clamp(input.jibStall, 0, 1),
        simTimeSec
      );
    }

    // 4b. Asymmetric Downwind Gennaker Hoist & Parachute Billow Deformation
    const targetGennDeploy = input.gennakerUp ? 1.0 : 0.0;
    smoothGennDeploy = lerp(smoothGennDeploy, targetGennDeploy, blend * 0.7);
    const gennAng = input.gennakerAngleRad ?? input.jibAngleRad;
    const rawGennSide = -Math.sin(awaRad + gennAng);
    smoothGennWindSide = lerp(smoothGennWindSide, rawGennSide, blend);

    const gennFlying = smoothGennDeploy > 0.05;
    rig.gennakerSailMesh.visible = gennFlying;
    if (gennFlying) {
      updateGennakerCloth(
        rig,
        smoothGennDeploy,
        smoothGennWindSide,
        input.awsKnots,
        clamp(input.gennakerLuff ?? 0, 0, 1),
        simTimeSec
      );
    }

    // 5. Streaming Shroud & Jib Luff Tell-Tales
    updateTelltales(
      rig,
      awaRad,
      input.awsKnots,
      smoothJibWindSide,
      clamp(input.jibLuff, 0, 1),
      clamp(input.jibStall, 0, 1),
      jibFlying,
      simTimeSec
    );

    initialized = true;
  };

  // Run one initial pose pass so sail cloth buffers are immediately populated before first external update()
  update(DEFAULT_INITIAL_INPUT, 0.016, 0);

  return {
    group,
    getHelmEyeLocal,
    update,
  };
}
