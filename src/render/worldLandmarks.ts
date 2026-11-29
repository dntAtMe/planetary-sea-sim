import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { PLANET_RADIUS, dot3, getTangentFrame, latLonToDir, normalize3 } from '../sim/planetMath';
import { Vec3 } from '../sim/types';
import { clamp, mulberry32, smoothstep } from '../sim/noise';

export interface WorldLandmarkDef {
  id: string;
  name: string;
  region: string;
  subtitle: string;
  /** Exact coastal land coordinates where the 3D landmark & city skyline sit */
  landLat: number;
  landLon: number;
  /** Nearby navigable open coastal water coordinates where the sailboat spawns looking at the landmark */
  harborLat: number;
  harborLon: number;
  /** Compass heading (deg, 0=N, 90=E, 180=S, 270=W) from harborLat/Lon toward landLat/Lon */
  cameraYawDeg: number;
}

export const WORLD_LANDMARKS: WorldLandmarkDef[] = [
  {
    id: 'gdansk',
    name: 'Gdańsk & Hel Lighthouse',
    region: 'Baltic Sea',
    subtitle: 'Hel Striped Lighthouse · Historic Żuraw Crane · Hanseatic Harbor',
    landLat: 54.52,
    landLon: 18.80,
    harborLat: 55.25,
    harborLon: 19.35,
    cameraYawDeg: 203,
  },
  {
    id: 'nyc',
    name: 'New York City',
    region: 'USA East Coast',
    subtitle: 'Statue of Liberty · One World Trade Center · Lower Manhattan',
    landLat: 40.72,
    landLon: -74.02,
    harborLat: 39.85,
    harborLon: -73.05,
    cameraYawDeg: 320,
  },
  {
    id: 'sf',
    name: 'San Francisco',
    region: 'USA West Coast',
    subtitle: 'Golden Gate Bridge · Transamerica Pyramid · Bayfront Skyline',
    landLat: 37.80,
    landLon: -122.42,
    harborLat: 37.35,
    harborLon: -123.55,
    cameraYawDeg: 63,
  },
  {
    id: 'sydney',
    name: 'Sydney',
    region: 'Australia',
    subtitle: 'Sydney Opera House · Harbour Bridge · Circular Quay CBD',
    landLat: -33.86,
    landLon: 151.20,
    harborLat: -34.20,
    harborLon: 152.45,
    cameraYawDeg: 288,
  },
  {
    id: 'rio',
    name: 'Rio de Janeiro',
    region: 'Brazil',
    subtitle: 'Christ the Redeemer · Corcovado Peak · Copacabana Skyline',
    landLat: -22.92,
    landLon: -43.22,
    harborLat: -23.75,
    harborLon: -42.65,
    cameraYawDeg: 328,
  },
  {
    id: 'tokyo',
    name: 'Tokyo & Mt. Fuji',
    region: 'Japan',
    subtitle: 'Tokyo Tower · Snow-Capped Mt. Fuji · Tokyo Bay Skyline',
    landLat: 35.62,
    landLon: 139.75,
    harborLat: 34.75,
    harborLon: 140.75,
    cameraYawDeg: 317,
  },
  {
    id: 'dubai',
    name: 'Dubai',
    region: 'Persian Gulf',
    subtitle: 'Burj Khalifa · Burj Al Arab Sail · Dubai Marina Supertalls',
    landLat: 25.20,
    landLon: 55.30,
    harborLat: 25.85,
    harborLon: 54.45,
    cameraYawDeg: 130,
  },
  {
    id: 'giza',
    name: 'Giza & Alexandria',
    region: 'Egypt / Mediterranean',
    subtitle: 'Great Pyramids of Giza · Great Sphinx · Alexandria Harbor',
    landLat: 30.85,
    landLon: 30.15,
    harborLat: 31.95,
    harborLon: 29.85,
    cameraYawDeg: 167,
  },
  {
    id: 'paris',
    name: 'English Channel & Eiffel Tower',
    region: 'Northern Europe',
    subtitle: 'Eiffel Tower · Golden Channel Beacon · Haussmannian Waterfront',
    landLat: 50.65,
    landLon: 1.95,
    harborLat: 50.85,
    harborLon: 0.45,
    cameraYawDeg: 102,
  },
  {
    id: 'capetown',
    name: 'Cape Town & Table Mountain',
    region: 'South Africa',
    subtitle: 'Table Mountain Plateau · Cape Point Lighthouse · V&A Waterfront',
    landLat: -33.92,
    landLon: 18.46,
    harborLat: -34.45,
    harborLon: 17.35,
    cameraYawDeg: 60,
  },
];

export interface WorldLandmarksSystem {
  group: THREE.Group;
  update: (sim: SeaSimulation, dt: number, camAlt: number) => void;
}

interface NightEmissiveEntry {
  mat: THREE.MeshStandardMaterial;
  maxIntensity: number;
  dayIntensity: number;
}

interface NightOpacityEntry {
  mat: THREE.MeshBasicMaterial;
  dayOpacity: number;
  nightOpacity: number;
}

interface RotatorEntry {
  obj: THREE.Object3D;
  speedRad: number;
}

interface PulserEntry {
  mat: THREE.MeshBasicMaterial;
  freq: number;
  phase: number;
  onColor: THREE.Color;
  offColor: THREE.Color;
}

interface LandmarkRuntime {
  def: WorldLandmarkDef;
  root: THREE.Group;
  dir: Vec3;
  nightEmissives: NightEmissiveEntry[];
  nightOpacities: NightOpacityEntry[];
  rotators: RotatorEntry[];
  pulsers: PulserEntry[];
}

interface SharedTextures {
  glassWindows: THREE.CanvasTexture;
  warmWindows: THREE.CanvasTexture;
  beamGrad: THREE.CanvasTexture;
}

const _mBasis = new THREE.Matrix4();
const _qBasis = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _vEast = new THREE.Vector3();
const _vUp = new THREE.Vector3();
const _vSouth = new THREE.Vector3();
const _yAxis = new THREE.Vector3(0, 1, 0);

function setSphereTangentQuat(out: THREE.Quaternion, dir: Vec3): void {
  const f = getTangentFrame(dir);
  _vEast.set(f.east.x, f.east.y, f.east.z);
  _vUp.set(f.up.x, f.up.y, f.up.z);
  _vSouth.set(f.south.x, f.south.y, f.south.z);
  _mBasis.makeBasis(_vEast, _vUp, _vSouth);
  out.setFromRotationMatrix(_mBasis);
}

/** Create procedural skyscraper & historic window textures + volumetric lighthouse beam gradient */
function createSharedTextures(): SharedTextures {
  // 1. Modern glass skyscraper night-window emissive pattern
  const glassCanvas = document.createElement('canvas');
  glassCanvas.width = 128;
  glassCanvas.height = 256;
  const gctx = glassCanvas.getContext('2d')!;
  gctx.fillStyle = '#05070c';
  gctx.fillRect(0, 0, 128, 256);
  const rngG = mulberry32(90210);
  const colsG = 16;
  const rowsG = 36;
  const cw = 128 / colsG;
  const rh = 256 / rowsG;
  for (let r = 0; r < rowsG; r++) {
    const floorLitProb = 0.25 + 0.55 * rngG();
    for (let c = 0; c < colsG; c++) {
      if (rngG() < floorLitProb) {
        const temp = rngG();
        if (temp < 0.62) gctx.fillStyle = '#ffd584';
        else if (temp < 0.86) gctx.fillStyle = '#fff1cc';
        else gctx.fillStyle = '#a8e4ff';
        gctx.fillRect(c * cw + 1, r * rh + 1.5, cw - 2, rh - 3);
      }
    }
  }
  const glassWindows = new THREE.CanvasTexture(glassCanvas);
  glassWindows.wrapS = THREE.RepeatWrapping;
  glassWindows.wrapT = THREE.RepeatWrapping;
  glassWindows.colorSpace = THREE.SRGBColorSpace;

  // 2. Warm historic / coastal apartment night-window emissive pattern
  const warmCanvas = document.createElement('canvas');
  warmCanvas.width = 128;
  warmCanvas.height = 128;
  const wctx = warmCanvas.getContext('2d')!;
  wctx.fillStyle = '#040406';
  wctx.fillRect(0, 0, 128, 128);
  const rngW = mulberry32(77319);
  const colsW = 10;
  const rowsW = 12;
  const wcw = 128 / colsW;
  const wrh = 128 / rowsW;
  for (let r = 0; r < rowsW; r++) {
    for (let c = 0; c < colsW; c++) {
      if (rngW() < 0.52) {
        wctx.fillStyle = rngW() < 0.72 ? '#ffbe55' : '#ffe39c';
        wctx.fillRect(c * wcw + 2.5, r * wrh + 2.5, wcw - 5, wrh - 5);
      }
    }
  }
  const warmWindows = new THREE.CanvasTexture(warmCanvas);
  warmWindows.wrapS = THREE.RepeatWrapping;
  warmWindows.wrapT = THREE.RepeatWrapping;
  warmWindows.colorSpace = THREE.SRGBColorSpace;

  // 3. Smooth vertical alpha/luminance fade for rotating lighthouse searchlight cones
  const beamCanvas = document.createElement('canvas');
  beamCanvas.width = 64;
  beamCanvas.height = 128;
  const bctx = beamCanvas.getContext('2d')!;
  const grad = bctx.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0.0, 'rgba(255, 244, 195, 0.95)');
  grad.addColorStop(0.22, 'rgba(255, 224, 130, 0.45)');
  grad.addColorStop(0.65, 'rgba(255, 204, 102, 0.12)');
  grad.addColorStop(1.0, 'rgba(255, 196, 80, 0.0)');
  bctx.fillStyle = grad;
  bctx.fillRect(0, 0, 64, 128);
  const beamGrad = new THREE.CanvasTexture(beamCanvas);
  beamGrad.colorSpace = THREE.SRGBColorSpace;

  return { glassWindows, warmWindows, beamGrad };
}

/** Ensure landmark sits solidly inland when 50m coastline discretization places raw lat/lon slightly offshore */
function anchorLandmarkOnLand(
  sim: SeaSimulation,
  rawDir: Vec3
): { dir: Vec3; elevation: number; coastSdf: number } {
  let cur = normalize3(rawDir);
  let geo = sim.geography.sampleDir(cur);
  let nudgedM = 0;
  const MAX_NUDGE_M = 160;

  for (let iter = 0; iter < 16 && nudgedM < MAX_NUDGE_M; iter++) {
    if (geo.coastSdf >= 2.0 && geo.elevation > 1.5) break;
    const { nE, nS } = sim.geography.sampleCoastNormalLocal(cur);
    if (Math.hypot(nE, nS) < 1e-4) break;
    const frame = getTangentFrame(cur);
    const stepM = clamp(Math.max(10.0, 5.0 - geo.coastSdf), 8.0, 28.0);
    const ang = stepM / PLANET_RADIUS;
    cur = normalize3({
      x: cur.x + (frame.east.x * nE + frame.south.x * nS) * ang,
      y: cur.y + (frame.east.y * nE + frame.south.y * nS) * ang,
      z: cur.z + (frame.east.z * nE + frame.south.z * nS) * ang,
    });
    nudgedM += stepM;
    geo = sim.geography.sampleDir(cur);
  }

  return { dir: cur, elevation: geo.elevation, coastSdf: geo.coastSdf };
}

/** Local Y rotation so local +Z faces toward the harbor coordinates */
function computeHarborFacingYaw(landDir: Vec3, harborDir: Vec3): number {
  const frame = getTangentFrame(landDir);
  const dx = harborDir.x - landDir.x;
  const dy = harborDir.y - landDir.y;
  const dz = harborDir.z - landDir.z;
  const toE = dx * frame.east.x + dy * frame.east.y + dz * frame.east.z;
  const toS = dx * frame.south.x + dy * frame.south.y + dz * frame.south.z;
  if (Math.hypot(toE, toS) < 1e-6) return 0;
  return Math.atan2(toE, toS);
}

// =============================================================================
// Architectural Geometry Helpers
// =============================================================================

function addBox(
  parent: THREE.Object3D,
  w: number,
  h: number,
  d: number,
  x: number,
  yBase: number,
  z: number,
  mat: THREE.Material
): THREE.Mesh {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, yBase + h * 0.5, z);
  parent.add(m);
  return m;
}

function addCyl(
  parent: THREE.Object3D,
  rTop: number,
  rBot: number,
  h: number,
  segs: number,
  x: number,
  yBase: number,
  z: number,
  mat: THREE.Material
): THREE.Mesh {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, h, segs), mat);
  m.position.set(x, yBase + h * 0.5, z);
  parent.add(m);
  return m;
}

function makeNightMat(
  rt: LandmarkRuntime,
  opts: THREE.MeshStandardMaterialParameters,
  maxIntensity: number,
  dayIntensity = 0.0
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    ...opts,
    emissiveIntensity: dayIntensity,
  });
  rt.nightEmissives.push({ mat, maxIntensity, dayIntensity });
  return mat;
}

function addRotatingBeacon(
  parent: THREE.Object3D,
  x: number,
  y: number,
  z: number,
  beamLen: number,
  beamRadius: number,
  speedRad: number,
  colorHex: number,
  tex: SharedTextures,
  rt: LandmarkRuntime
): void {
  const pivot = new THREE.Group();
  pivot.position.set(x, y, z);

  const beamMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    alphaMap: tex.beamGrad,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  rt.nightOpacities.push({ mat: beamMat, dayOpacity: 0.14, nightOpacity: 0.62 });

  // Open-ended cone tapering from lantern outward along +Z and -Z
  const coneGeo = new THREE.CylinderGeometry(0.45, beamRadius, beamLen, 14, 1, true);
  coneGeo.translate(0, -beamLen * 0.5, 0);
  coneGeo.rotateX(-Math.PI / 2);

  const beamA = new THREE.Mesh(coneGeo, beamMat);
  const beamB = new THREE.Mesh(coneGeo, beamMat);
  beamB.rotation.y = Math.PI;
  pivot.add(beamA, beamB);

  // Bright lantern halo core
  const haloMat = new THREE.MeshBasicMaterial({
    color: 0xfff5cc,
    transparent: true,
    opacity: 0.85,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  rt.nightOpacities.push({ mat: haloMat, dayOpacity: 0.35, nightOpacity: 0.95 });
  const halo = new THREE.Mesh(new THREE.SphereGeometry(1.35, 10, 8), haloMat);
  pivot.add(halo);

  parent.add(pivot);
  rt.rotators.push({ obj: pivot, speedRad });
}

function addAviationStrobe(
  parent: THREE.Object3D,
  x: number,
  y: number,
  z: number,
  radius: number,
  phase: number,
  rt: LandmarkRuntime,
  onHex = 0xff2b2b,
  offHex = 0x541111
): void {
  const mat = new THREE.MeshBasicMaterial({ color: onHex });
  const bulb = new THREE.Mesh(new THREE.SphereGeometry(radius, 8, 8), mat);
  bulb.position.set(x, y, z);
  parent.add(bulb);
  rt.pulsers.push({
    mat,
    freq: 2.2,
    phase,
    onColor: new THREE.Color(onHex),
    offColor: new THREE.Color(offHex),
  });
}

/** Add a seeded coastal skyline cluster with embedded foundations (down to -6m) */
function addSkylineCluster(
  parent: THREE.Object3D,
  seed: number,
  blocks: Array<{ x: number; z: number; w: number; d: number; h: number; roofStyle?: 'flat' | 'step' | 'gable' }>,
  mats: THREE.Material[],
  roofMat: THREE.Material
): void {
  const rng = mulberry32(seed);
  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i];
    const mat = mats[Math.floor(rng() * mats.length)];
    // Embed foundation 24m below local anchor so sloped coastal beaches never expose bottom faces
    const totalH = b.h + 24.0;
    addBox(parent, b.w, totalH, b.d, b.x, -24.0, b.z, mat);
    if (b.roofStyle === 'step' || (!b.roofStyle && b.h > 16 && rng() > 0.45)) {
      addBox(parent, b.w * 0.62, b.h * 0.16, b.d * 0.62, b.x, b.h, b.z, roofMat);
    } else if (b.roofStyle === 'gable') {
      const prism = new THREE.Mesh(new THREE.ConeGeometry(Math.max(b.w, b.d) * 0.68, 3.6, 4), roofMat);
      prism.position.set(b.x, b.h + 1.8, b.z);
      prism.rotation.y = Math.PI / 4;
      parent.add(prism);
    }
  }
}

// =============================================================================
// 1. GDAŃSK & HEL LIGHTHOUSE (Baltic Sea)
// =============================================================================
function buildGdansk(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const redPaint = new THREE.MeshStandardMaterial({ color: 0xc92a2a, roughness: 0.48, metalness: 0.08 });
  const whitePaint = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.45, metalness: 0.05 });
  const brickMat = makeNightMat(
    rt,
    { color: 0x9b3c2c, roughness: 0.78, emissive: 0xffa838, emissiveMap: tex.warmWindows },
    1.15
  );
  const hanseaticCream = makeNightMat(
    rt,
    { color: 0xd8c3a5, roughness: 0.72, emissive: 0xffb84d, emissiveMap: tex.warmWindows },
    1.25
  );
  const hanseaticOchre = makeNightMat(
    rt,
    { color: 0xc98a4b, roughness: 0.74, emissive: 0xffb347, emissiveMap: tex.warmWindows },
    1.2
  );
  const timberMat = new THREE.MeshStandardMaterial({ color: 0x3b2618, roughness: 0.82 });
  const slateRoof = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.62, metalness: 0.15 });
  const terraRoof = new THREE.MeshStandardMaterial({ color: 0xa6412a, roughness: 0.72 });
  const stonePlinth = new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.85 });
  const lanternGlow = makeNightMat(
    rt,
    { color: 0xfff3c4, emissive: 0xffd166, roughness: 0.15 },
    2.6,
    0.55
  );

  // Coastal quay foundation apron
  addBox(root, 68, 8.0, 44, 0, -6.5, 2, stonePlinth);

  // --- HERO A: Hel Red-and-White Striped Lighthouse (44m tall) ---
  const lhX = -15;
  const lhZ = 14;
  addCyl(root, 5.2, 6.2, 8.0, 12, lhX, -6.0, lhZ, stonePlinth);
  // 6 alternating red & white tapered cylindrical bands
  const bandH = 5.4;
  for (let i = 0; i < 6; i++) {
    const rBot = 4.2 - i * 0.28;
    const rTop = 4.2 - (i + 1) * 0.28;
    addCyl(root, rTop, rBot, bandH, 12, lhX, 2.0 + i * bandH, lhZ, i % 2 === 0 ? redPaint : whitePaint);
  }
  const deckY = 2.0 + 6 * bandH; // 34.4m
  addCyl(root, 3.6, 3.2, 1.3, 16, lhX, deckY, lhZ, slateRoof);
  addCyl(root, 2.2, 2.2, 4.2, 16, lhX, deckY + 1.3, lhZ, lanternGlow);
  const dome = new THREE.Mesh(new THREE.ConeGeometry(2.7, 3.8, 16), redPaint);
  dome.position.set(lhX, deckY + 5.5 + 1.9, lhZ);
  root.add(dome);
  addCyl(root, 0.12, 0.22, 2.2, 8, lhX, deckY + 9.0, lhZ, slateRoof);
  addRotatingBeacon(root, lhX, deckY + 3.4, lhZ, 58, 7.5, 0.95, 0xffe08a, tex, rt);

  // --- HERO B: Historic Gdańsk Crane (Żuraw) on the waterfront ---
  const crX = 12;
  const crZ = 15;
  addCyl(root, 3.6, 4.0, 21.0, 14, crX - 4.8, -4.0, crZ, brickMat);
  addCyl(root, 3.6, 4.0, 21.0, 14, crX + 4.8, -4.0, crZ, brickMat);
  // Dark overhanging timber crane hoist housing between the twin brick towers
  addBox(root, 9.6, 17.0, 9.5, crX, 4.0, crZ + 2.2, timberMat);
  addBox(root, 8.2, 9.0, 5.2, crX, 11.5, crZ + 5.4, timberMat);
  const craneRoof = new THREE.Mesh(new THREE.ConeGeometry(8.8, 7.5, 4), terraRoof);
  craneRoof.position.set(crX, 24.5, crZ + 1.5);
  craneRoof.rotation.y = Math.PI / 4;
  root.add(craneRoof);

  // --- St. Mary's Brick Basilica tower behind Old Town ---
  addBox(root, 12, 32, 11, 2, -5.0, -10, brickMat);
  addBox(root, 22, 18, 12, 2, -5.0, -14, brickMat);
  addBox(root, 13, 3.5, 12, 2, 27, -10, terraRoof);

  // --- Hanseatic Baltic Merchant Skyline ---
  addSkylineCluster(
    root,
    101,
    [
      { x: -24, z: -2, w: 6.5, d: 7, h: 12, roofStyle: 'gable' },
      { x: -16, z: -8, w: 7, d: 7, h: 14, roofStyle: 'gable' },
      { x: -7, z: 4, w: 6, d: 6.5, h: 13, roofStyle: 'gable' },
      { x: -1, z: 6, w: 5.5, d: 6, h: 11, roofStyle: 'gable' },
      { x: 24, z: 8, w: 7, d: 6.5, h: 13, roofStyle: 'gable' },
      { x: 22, z: -6, w: 8, d: 8, h: 16, roofStyle: 'gable' },
      { x: 12, z: -4, w: 6.5, d: 7, h: 14, roofStyle: 'gable' },
      { x: -26, z: -14, w: 8, d: 7.5, h: 15, roofStyle: 'gable' },
      { x: 16, z: -18, w: 9, d: 7, h: 12, roofStyle: 'flat' },
    ],
    [brickMat, hanseaticCream, hanseaticOchre],
    terraRoof
  );
}

// =============================================================================
// 2. NEW YORK CITY (USA East Coast)
// =============================================================================
function buildNewYork(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const patinaMat = new THREE.MeshStandardMaterial({ color: 0x5ea892, roughness: 0.48, metalness: 0.35 });
  const graniteMat = new THREE.MeshStandardMaterial({ color: 0xb7afa3, roughness: 0.78 });
  const darkBaseMat = new THREE.MeshStandardMaterial({ color: 0x4b5563, roughness: 0.82 });
  const glassBlue = makeNightMat(
    rt,
    { color: 0x5c85a8, roughness: 0.22, metalness: 0.65, emissive: 0xffd584, emissiveMap: tex.glassWindows },
    1.6
  );
  const glassSilver = makeNightMat(
    rt,
    { color: 0x8ea8bd, roughness: 0.18, metalness: 0.75, emissive: 0xffe4a3, emissiveMap: tex.glassWindows },
    1.5
  );
  const artDecoLimestone = makeNightMat(
    rt,
    { color: 0xcbc2b3, roughness: 0.62, metalness: 0.12, emissive: 0xffca6b, emissiveMap: tex.glassWindows },
    1.45
  );
  const spireMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.25, metalness: 0.85 });
  const torchFlameMat = makeNightMat(
    rt,
    { color: 0xffd86b, emissive: 0xffa61a, roughness: 0.1 },
    3.2,
    0.85
  );
  const crownGlowMat = makeNightMat(
    rt,
    { color: 0xfff0c2, emissive: 0xffcb66, roughness: 0.2 },
    2.1,
    0.1
  );

  // --- HERO A: Statue of Liberty on Liberty Island Star-Fort Pedestal (38m total) ---
  const sx = -20;
  const sz = 22;
  // Star-fort base (two rotated squares)
  addBox(root, 12.5, 9.0, 12.5, sx, -6.0, sz, darkBaseMat);
  const star2 = addBox(root, 12.5, 9.0, 12.5, sx, -6.0, sz, darkBaseMat);
  star2.rotation.y = Math.PI / 4;
  // Stepped neoclassical granite pedestal
  addBox(root, 7.6, 5.0, 7.6, sx, 3.0, sz, graniteMat);
  addBox(root, 5.8, 8.0, 5.8, sx, 8.0, sz, graniteMat);
  addBox(root, 6.4, 1.2, 6.4, sx, 16.0, sz, graniteMat);
  // Verdigris copper statue body & draped robe
  addCyl(root, 1.65, 2.75, 11.5, 10, sx, 17.2, sz, patinaMat);
  addCyl(root, 1.45, 1.8, 3.4, 10, sx, 28.4, sz, patinaMat);
  // Head & 7-ray crown
  const head = new THREE.Mesh(new THREE.SphereGeometry(1.15, 10, 8), patinaMat);
  head.position.set(sx, 32.8, sz);
  root.add(head);
  for (let i = -3; i <= 3; i++) {
    const spike = new THREE.Mesh(new THREE.ConeGeometry(0.18, 1.5, 4), patinaMat);
    const a = i * 0.34;
    spike.position.set(sx + Math.sin(a) * 1.4, 33.4 + Math.cos(a) * 1.15, sz + 0.35);
    spike.rotation.z = -a;
    root.add(spike);
  }
  // Left arm holding tablet
  const tablet = addBox(root, 1.5, 2.4, 0.55, sx - 1.9, 27.2, sz + 0.9, patinaMat);
  tablet.rotation.z = 0.25;
  // Right arm raised high holding golden torch
  const arm = addCyl(root, 0.42, 0.55, 6.8, 8, sx + 1.85, 29.8, sz + 0.35, patinaMat);
  arm.rotation.z = -0.18;
  addCyl(root, 0.85, 0.45, 1.4, 10, sx + 2.55, 36.2, sz + 0.35, patinaMat);
  const flame = new THREE.Mesh(new THREE.ConeGeometry(0.82, 2.6, 8), torchFlameMat);
  flame.position.set(sx + 2.55, 38.7, sz + 0.35);
  root.add(flame);
  const torchHaloMat = new THREE.MeshBasicMaterial({
    color: 0xffc857,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  rt.nightOpacities.push({ mat: torchHaloMat, dayOpacity: 0.16, nightOpacity: 0.65 });
  const torchHalo = new THREE.Mesh(new THREE.SphereGeometry(2.4, 10, 8), torchHaloMat);
  torchHalo.position.set(sx + 2.55, 38.5, sz + 0.35);
  root.add(torchHalo);

  // --- HERO B: One World Trade Center (60m total with spire) ---
  const wtcX = 4;
  const wtcZ = -4;
  addBox(root, 11.5, 12.0, 11.5, wtcX, -6.0, wtcZ, darkBaseMat);
  // Iconic chamfered octagonal tapering glass shaft
  const wtcShaft = addCyl(root, 5.2, 7.2, 41.0, 8, wtcX, 6.0, wtcZ, glassSilver);
  wtcShaft.rotation.y = Math.PI / 8;
  addCyl(root, 4.4, 4.8, 2.4, 12, wtcX, 47.0, wtcZ, crownGlowMat);
  addCyl(root, 0.22, 0.9, 11.5, 8, wtcX, 49.4, wtcZ, spireMat);
  addAviationStrobe(root, wtcX, 61.1, wtcZ, 0.65, 0.0, rt);

  // --- HERO C: Empire State Building (53m total with Art Deco setbacks) ---
  const esbX = 20;
  const esbZ = -12;
  addBox(root, 12.5, 15.0, 10.5, esbX, -6.0, esbZ, artDecoLimestone);
  addBox(root, 9.2, 22.0, 8.2, esbX, 9.0, esbZ, artDecoLimestone);
  addBox(root, 6.4, 8.5, 6.2, esbX, 31.0, esbZ, artDecoLimestone);
  addBox(root, 4.2, 4.0, 4.2, esbX, 39.5, esbZ, crownGlowMat);
  addCyl(root, 0.2, 1.35, 9.5, 10, esbX, 43.5, esbZ, spireMat);
  addAviationStrobe(root, esbX, 53.2, esbZ, 0.55, 1.4, rt);

  // --- Lower Manhattan Glass Skyscraper Skyline ---
  addSkylineCluster(
    root,
    202,
    [
      { x: -9, z: -2, w: 7.5, d: 7.5, h: 31, roofStyle: 'step' },
      { x: -16, z: -12, w: 8.5, d: 7.5, h: 27, roofStyle: 'flat' },
      { x: -6, z: -16, w: 8.0, d: 8.0, h: 36, roofStyle: 'step' },
      { x: 14, z: 4, w: 7.5, d: 7.0, h: 29, roofStyle: 'step' },
      { x: 26, z: 2, w: 7.0, d: 7.5, h: 24, roofStyle: 'flat' },
      { x: 30, z: -8, w: 7.5, d: 7.0, h: 21, roofStyle: 'flat' },
      { x: 6, z: -20, w: 9.0, d: 7.5, h: 33, roofStyle: 'step' },
      { x: -22, z: -4, w: 6.5, d: 6.5, h: 19, roofStyle: 'flat' },
      { x: 0, z: 8, w: 6.8, d: 6.5, h: 22, roofStyle: 'flat' },
      { x: 10, z: 12, w: 6.2, d: 6.2, h: 17, roofStyle: 'flat' },
      { x: -12, z: 9, w: 6.0, d: 6.0, h: 15, roofStyle: 'flat' },
      { x: 22, z: 12, w: 6.5, d: 6.0, h: 14, roofStyle: 'flat' },
    ],
    [glassBlue, glassSilver, artDecoLimestone],
    spireMat
  );
}

// =============================================================================
// 3. SAN FRANCISCO (USA West Coast)
// =============================================================================
function buildSanFrancisco(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const intlOrange = new THREE.MeshStandardMaterial({ color: 0xc83e2b, roughness: 0.45, metalness: 0.32 });
  const cableMat = new THREE.MeshStandardMaterial({ color: 0xd94c36, roughness: 0.4, metalness: 0.45 });
  const concreteMat = new THREE.MeshStandardMaterial({ color: 0x8b9199, roughness: 0.85 });
  const roadMat = new THREE.MeshStandardMaterial({ color: 0x333a44, roughness: 0.78 });
  const ivoryPyramid = makeNightMat(
    rt,
    { color: 0xe9e6de, roughness: 0.42, metalness: 0.12, emissive: 0xffdd94, emissiveMap: tex.glassWindows },
    1.15
  );
  const bayGlass = makeNightMat(
    rt,
    { color: 0x6285a0, roughness: 0.22, metalness: 0.65, emissive: 0xffd27d, emissiveMap: tex.glassWindows },
    1.5
  );
  const bayStone = makeNightMat(
    rt,
    { color: 0xc8b9a6, roughness: 0.65, emissive: 0xffc062, emissiveMap: tex.warmWindows },
    1.25
  );
  const lampGlow = makeNightMat(
    rt,
    { color: 0xffe4a0, emissive: 0xffb732, roughness: 0.2 },
    2.4,
    0.25
  );

  // --- HERO A: Golden Gate Bridge (46m towers, 104m dramatic coastal span) ---
  const brZ = 18;
  const spanHalf = 52;
  const towerX = 25;
  const deckY = 14.0;
  const towerTopY = 46.0;

  // Roadway deck & red truss underside
  addBox(root, spanHalf * 2, 1.4, 6.2, 0, deckY, brZ, roadMat);
  addBox(root, spanHalf * 2, 1.8, 6.6, 0, deckY - 1.8, brZ, intlOrange);

  // Warm golden streetlamp strip along the bridge deck
  for (let lx = -46; lx <= 46; lx += 8) {
    addBox(root, 0.7, 0.7, 0.7, lx, deckY + 1.6, brZ + 2.6, lampGlow);
  }

  // Twin Art Deco suspension towers
  for (const sign of [-1, 1]) {
    const tx = sign * towerX;
    // Deep concrete foundation piers
    addBox(root, 6.8, 12.0, 11.5, tx, -8.0, brZ, concreteMat);
    // Front & rear stepped tower legs
    for (const zOff of [-3.4, 3.4]) {
      addBox(root, 3.0, 16.0, 2.6, tx, 4.0, brZ + zOff, intlOrange);
      addBox(root, 2.4, 14.0, 2.2, tx, 20.0, brZ + zOff, intlOrange);
      addBox(root, 1.9, 12.0, 1.8, tx, 34.0, brZ + zOff, intlOrange);
    }
    // 4 horizontal Art Deco cross-bracing struts
    for (const sy of [11.5, 22.0, 32.0, 42.5]) {
      addBox(root, 2.1, 2.2, 7.6, tx, sy, brZ, intlOrange);
    }
    addAviationStrobe(root, tx, towerTopY + 0.8, brZ, 0.65, sign > 0 ? 0.0 : 1.5, rt);
  }

  // True parabolic catenary suspension cables (front and back faces!)
  for (const zOff of [-3.4, 3.4]) {
    const cablePts: THREE.Vector3[] = [];
    const steps = 32;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const x = -spanHalf + t * (spanHalf * 2);
      let y: number;
      if (Math.abs(x) <= towerX) {
        const u = x / towerX; // -1..+1
        y = deckY + 3.0 + (towerTopY - deckY - 3.6) * u * u;
      } else {
        const u = (Math.abs(x) - towerX) / (spanHalf - towerX); // 0..1
        y = deckY + 1.2 + (towerTopY - deckY - 1.8) * Math.pow(1 - u, 1.65);
      }
      cablePts.push(new THREE.Vector3(x, y, brZ + zOff));
    }
    const curve = new THREE.CatmullRomCurve3(cablePts);
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 44, 0.52, 6, false), cableMat);
    root.add(tube);

    // Vertical suspender cables
    for (let sx = -44; sx <= 44; sx += 5.5) {
      if (Math.abs(Math.abs(sx) - towerX) < 3.0) continue;
      let cy: number;
      if (Math.abs(sx) <= towerX) {
        const u = sx / towerX;
        cy = deckY + 3.0 + (towerTopY - deckY - 3.6) * u * u;
      } else {
        const u = (Math.abs(sx) - towerX) / (spanHalf - towerX);
        cy = deckY + 1.2 + (towerTopY - deckY - 1.8) * Math.pow(1 - u, 1.65);
      }
      const h = cy - (deckY + 1.2);
      if (h > 1.2) {
        addCyl(root, 0.12, 0.12, h, 4, sx, deckY + 1.2, brZ + zOff, cableMat);
      }
    }
  }

  // --- HERO B: Transamerica Pyramid (43m tall) ---
  const tpX = 12;
  const tpZ = -14;
  addBox(root, 12.0, 9.0, 12.0, tpX, -6.0, tpZ, concreteMat);
  const pyr = new THREE.Mesh(new THREE.ConeGeometry(8.2, 38.0, 4), ivoryPyramid);
  pyr.position.set(tpX, 3.0 + 19.0, tpZ);
  pyr.rotation.y = Math.PI / 4;
  root.add(pyr);
  // Signature twin side elevator wings
  addBox(root, 11.4, 21.0, 2.4, tpX, 3.0, tpZ, ivoryPyramid);
  addCyl(root, 0.16, 0.75, 4.5, 4, tpX, 39.5, tpZ, lampGlow);

  // --- Bayfront Financial District Skyline ---
  addCyl(root, 4.2, 4.8, 36.0, 14, -4, -6.0, -16, bayGlass); // Rounded Salesforce-style tower
  addSkylineCluster(
    root,
    303,
    [
      { x: -18, z: -12, w: 8, d: 7, h: 24, roofStyle: 'step' },
      { x: -12, z: -22, w: 8.5, d: 8, h: 28, roofStyle: 'flat' },
      { x: 24, z: -16, w: 7.5, d: 7, h: 23, roofStyle: 'step' },
      { x: 4, z: -24, w: 9, d: 7.5, h: 26, roofStyle: 'flat' },
      { x: -26, z: -4, w: 7, d: 6.5, h: 16, roofStyle: 'flat' },
      { x: 28, z: -4, w: 7.5, d: 6.5, h: 18, roofStyle: 'flat' },
      { x: -2, z: -4, w: 7, d: 6.5, h: 19, roofStyle: 'flat' },
    ],
    [bayGlass, bayStone],
    concreteMat
  );
}

// =============================================================================
// 4. SYDNEY (Australia)
// =============================================================================
function buildSydney(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const shellWhite = makeNightMat(
    rt,
    { color: 0xf8fafc, roughness: 0.24, metalness: 0.14, emissive: 0xffe8c2 },
    0.42
  );
  const podiumSandstone = new THREE.MeshStandardMaterial({ color: 0xd4be9c, roughness: 0.78 });
  const shellGlass = makeNightMat(
    rt,
    { color: 0x3b2f24, roughness: 0.22, metalness: 0.35, emissive: 0xffb347 },
    1.85,
    0.1
  );
  const bridgeSteel = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.48, metalness: 0.68 });
  const pylonGranite = new THREE.MeshStandardMaterial({ color: 0x9ca3af, roughness: 0.78 });
  const cbdGlass = makeNightMat(
    rt,
    { color: 0x5c8ab0, roughness: 0.2, metalness: 0.7, emissive: 0xffd584, emissiveMap: tex.glassWindows },
    1.55
  );
  const goldTurret = makeNightMat(
    rt,
    { color: 0xd4a442, roughness: 0.28, metalness: 0.78, emissive: 0xffc65c },
    1.15
  );

  // --- HERO A: Sydney Opera House (gleaming white arched shells on Bennelong podium) ---
  const ohX = -10;
  const ohZ = 16;
  addBox(root, 40.0, 9.5, 24.0, ohX, -6.0, ohZ, podiumSandstone);
  addBox(root, 36.0, 2.2, 20.0, ohX, 3.5, ohZ, podiumSandstone);

  // Helper to build a billowing white Opera House sail-shell + warm glazed arch opening
  const addOperaShell = (
    cx: number,
    cz: number,
    scaleX: number,
    scaleY: number,
    scaleZ: number,
    tiltX: number,
    yaw: number
  ) => {
    const shellGroup = new THREE.Group();
    shellGroup.position.set(cx, 5.5, cz);
    shellGroup.rotation.y = yaw;

    // Sculpted spherical-lune sail shell (tilted dome slice pinched into an iconic Gothic-sail ridge!)
    const sailGeo = new THREE.SphereGeometry(
      1.0,
      14,
      10,
      0,
      Math.PI,
      0,
      Math.PI * 0.54
    );
    const sail = new THREE.Mesh(sailGeo, shellWhite);
    sail.scale.set(scaleX, scaleY, scaleZ);
    sail.rotation.x = tiltX;
    shellGroup.add(sail);

    // Warm golden glazed window curtain tucked under the shell mouth
    const glass = new THREE.Mesh(new THREE.CylinderGeometry(scaleX * 0.72, scaleX * 0.85, scaleY * 0.56, 10, 1, false, 0, Math.PI), shellGlass);
    glass.position.set(0, scaleY * 0.24, scaleZ * 0.12);
    shellGroup.add(glass);

    root.add(shellGroup);
  };

  // Main Concert Hall cluster (4 overlapping soaring white shells)
  addOperaShell(ohX - 8.5, ohZ - 1.5, 5.5, 19.5, 8.2, -0.22, 0.12);
  addOperaShell(ohX - 8.0, ohZ + 3.0, 4.9, 15.8, 7.0, -0.20, 0.12);
  addOperaShell(ohX - 7.4, ohZ + 6.8, 4.1, 11.8, 5.6, -0.18, 0.12);
  addOperaShell(ohX - 9.0, ohZ - 6.2, 4.6, 13.5, 6.2, 0.26, Math.PI + 0.12);

  // Joan Sutherland Theatre cluster beside it (3 soaring shells)
  addOperaShell(ohX + 5.5, ohZ - 0.5, 4.8, 16.5, 7.2, -0.22, -0.08);
  addOperaShell(ohX + 5.8, ohZ + 3.8, 4.2, 13.0, 6.0, -0.19, -0.08);
  addOperaShell(ohX + 5.2, ohZ - 5.0, 3.8, 11.2, 5.4, 0.25, Math.PI - 0.08);

  // Bennelong Restaurant mini-cluster at front-right corner
  addOperaShell(ohX + 13.5, ohZ + 4.5, 3.2, 8.8, 4.5, -0.18, -0.35);

  // --- HERO B: Sydney Harbour Bridge ("Coathanger" steel arch + granite pylons) ---
  const brGroup = new THREE.Group();
  brGroup.position.set(22, 0, 2);
  brGroup.rotation.y = -0.32;
  const brHalf = 34;
  const brDeckY = 12.0;
  const archTopY = 34.0;
  addBox(brGroup, brHalf * 2 + 12, 1.6, 7.5, 0, brDeckY, 0, bridgeSteel);

  // Twin pairs of Art Deco granite pylons
  for (const s of [-1, 1]) {
    addBox(brGroup, 5.2, 27.0, 3.2, s * brHalf, -6.0, -4.4, pylonGranite);
    addBox(brGroup, 5.2, 27.0, 3.2, s * brHalf, -6.0, 4.4, pylonGranite);
  }

  // Double parabolic steel arch ribs (lower + upper chord on both sides!)
  for (const zOff of [-3.4, 3.4]) {
    const lowPts: THREE.Vector3[] = [];
    const hiPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i++) {
      const u = (i / 24) * 2 - 1; // -1..+1
      const x = u * brHalf;
      const arch = 1 - u * u;
      lowPts.push(new THREE.Vector3(x, brDeckY - 2.0 + arch * (archTopY - brDeckY - 2.5), zOff));
      hiPts.push(new THREE.Vector3(x, brDeckY + 4.0 + arch * (archTopY - brDeckY - 1.5), zOff));
    }
    brGroup.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(lowPts), 28, 0.62, 6, false), bridgeSteel));
    brGroup.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(hiPts), 28, 0.55, 6, false), bridgeSteel));

    // Vertical hangers & truss struts
    for (let hx = -28; hx <= 28; hx += 5.5) {
      const u = hx / brHalf;
      const topY = brDeckY + 4.0 + (1 - u * u) * (archTopY - brDeckY - 1.5);
      addCyl(brGroup, 0.16, 0.16, topY - brDeckY, 4, hx, brDeckY, zOff, bridgeSteel);
    }
  }
  root.add(brGroup);

  // --- Sydney Tower Eye & Circular Quay CBD Skyline ---
  addCyl(root, 1.2, 1.6, 39.0, 12, -2, -6.0, -18, pylonGranite);
  addCyl(root, 4.2, 3.4, 4.2, 16, -2, 31.0, -18, goldTurret);
  addCyl(root, 0.18, 0.65, 11.0, 8, -2, 35.2, -18, bridgeSteel);
  addAviationStrobe(root, -2, 46.4, -18, 0.55, 0.7, rt);

  addSkylineCluster(
    root,
    404,
    [
      { x: -18, z: -10, w: 8, d: 7.5, h: 27, roofStyle: 'step' },
      { x: -10, z: -14, w: 8.5, d: 8, h: 32, roofStyle: 'step' },
      { x: 6, z: -16, w: 8, d: 8, h: 29, roofStyle: 'flat' },
      { x: -24, z: -2, w: 7, d: 7, h: 19, roofStyle: 'flat' },
      { x: 14, z: -22, w: 8, d: 7.5, h: 24, roofStyle: 'step' },
      { x: -16, z: -24, w: 7.5, d: 7.5, h: 22, roofStyle: 'flat' },
      { x: 4, z: -6, w: 6.8, d: 6.8, h: 21, roofStyle: 'flat' },
    ],
    [cbdGlass, podiumSandstone],
    bridgeSteel
  );
}

// =============================================================================
// 5. RIO DE JANEIRO (Brazil)
// =============================================================================
function buildRio(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const forestMat = new THREE.MeshStandardMaterial({ color: 0x265933, roughness: 0.88 });
  const graniteMat = new THREE.MeshStandardMaterial({ color: 0x6d706c, roughness: 0.84 });
  const soapstoneMat = makeNightMat(
    rt,
    { color: 0xf4f2ec, roughness: 0.42, metalness: 0.05, emissive: 0xffe4b5 },
    1.15
  );
  const sandMat = new THREE.MeshStandardMaterial({ color: 0xe6d2a4, roughness: 0.92 });
  const copaWhite = makeNightMat(
    rt,
    { color: 0xece8df, roughness: 0.52, emissive: 0xffc864, emissiveMap: tex.warmWindows },
    1.4
  );
  const copaCream = makeNightMat(
    rt,
    { color: 0xd9cbb8, roughness: 0.56, emissive: 0xffbe55, emissiveMap: tex.warmWindows },
    1.35
  );

  // --- HERO A: Corcovado Granite Peak + Christ the Redeemer (56m total) ---
  const cx = -8;
  const cz = -12;
  // Lush Atlantic-forest foothills & sheer granite monolith peak
  const baseHill = addCyl(root, 12.0, 26.0, 26.0, 9, cx, -7.0, cz, forestMat);
  baseHill.rotation.y = 0.4;
  const crag = addCyl(root, 5.2, 13.5, 22.0, 8, cx, 14.0, cz, graniteMat);
  crag.rotation.y = 0.9;
  // Side green buttress ridge
  const ridge = addCyl(root, 6.0, 16.0, 22.0, 7, cx - 12, -7.0, cz - 4, forestMat);
  ridge.rotation.z = -0.18;

  // Chapel pedestal & iconic Christ the Redeemer statue facing +Z (Copacabana & Ocean!)
  const sumY = 35.5;
  addBox(root, 6.4, 4.5, 6.4, cx, sumY, cz, graniteMat);
  // Sculpted robed torso & column
  addCyl(root, 1.55, 2.3, 13.5, 10, cx, sumY + 4.5, cz, soapstoneMat);
  // Iconic outstretched horizontal arms (16.5m span!)
  addBox(root, 16.5, 1.85, 1.85, cx, sumY + 14.4, cz, soapstoneMat);
  // Draped sleeve folds under the arms
  const foldL = addBox(root, 6.8, 1.1, 1.2, cx - 4.4, sumY + 13.4, cz, soapstoneMat);
  foldL.rotation.z = 0.14;
  const foldR = addBox(root, 6.8, 1.1, 1.2, cx + 4.4, sumY + 13.4, cz, soapstoneMat);
  foldR.rotation.z = -0.14;
  // Tilted sculpted head
  const head = new THREE.Mesh(new THREE.SphereGeometry(1.35, 10, 8), soapstoneMat);
  head.position.set(cx, sumY + 19.2, cz + 0.25);
  root.add(head);

  // Subtle upward floodlight glow cone around the statue at night
  const floodMat = new THREE.MeshBasicMaterial({
    color: 0xffe4ad,
    alphaMap: tex.beamGrad,
    transparent: true,
    opacity: 0.25,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  rt.nightOpacities.push({ mat: floodMat, dayOpacity: 0.0, nightOpacity: 0.36 });
  const flood = new THREE.Mesh(new THREE.CylinderGeometry(8.5, 3.2, 18.0, 14, 1, true), floodMat);
  flood.position.set(cx, sumY + 12.5, cz);
  root.add(flood);

  // --- Iconic Sugarloaf Mountain (Pão de Açúcar) dome beside the bay ---
  const sl = new THREE.Mesh(new THREE.SphereGeometry(14.5, 14, 10), graniteMat);
  sl.scale.set(0.95, 2.15, 0.88);
  sl.position.set(28, 3.0, 8);
  root.add(sl);
  addCyl(root, 12.0, 19.0, 12.0, 10, 28, -7.0, 8, forestMat);

  // --- Copacabana Beach Crescent & High-Rise Waterfront Skyline ---
  addBox(root, 58.0, 7.0, 16.0, 0, -6.2, 20, sandMat);
  addSkylineCluster(
    root,
    505,
    [
      { x: -24, z: 14, w: 6.5, d: 6.5, h: 17, roofStyle: 'flat' },
      { x: -16, z: 15, w: 7.0, d: 6.0, h: 21, roofStyle: 'flat' },
      { x: -8, z: 16, w: 6.5, d: 6.5, h: 19, roofStyle: 'flat' },
      { x: 0, z: 16, w: 7.5, d: 6.5, h: 23, roofStyle: 'step' },
      { x: 8, z: 15, w: 6.8, d: 6.2, h: 20, roofStyle: 'flat' },
      { x: 16, z: 14, w: 6.5, d: 6.5, h: 18, roofStyle: 'flat' },
      { x: -20, z: 6, w: 7.5, d: 7.0, h: 15, roofStyle: 'flat' },
      { x: 10, z: 5, w: 7.2, d: 7.0, h: 16, roofStyle: 'flat' },
    ],
    [copaWhite, copaCream],
    graniteMat
  );
}

// =============================================================================
// 6. TOKYO & MT. FUJI (Japan)
// =============================================================================
function buildTokyo(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const towerOrange = makeNightMat(
    rt,
    { color: 0xe64526, roughness: 0.42, metalness: 0.35, emissive: 0xff6b2b },
    0.85
  );
  const towerWhite = makeNightMat(
    rt,
    { color: 0xf8fafc, roughness: 0.38, metalness: 0.22, emissive: 0xffe4b8 },
    0.65
  );
  const fujiVolcanic = new THREE.MeshStandardMaterial({ color: 0x3f4756, roughness: 0.88 });
  const fujiSnow = new THREE.MeshStandardMaterial({ color: 0xf4f8fc, roughness: 0.55, metalness: 0.04 });
  const tokyoGlass = makeNightMat(
    rt,
    { color: 0x4c7094, roughness: 0.2, metalness: 0.72, emissive: 0x99e0ff, emissiveMap: tex.glassWindows },
    1.65
  );
  const tokyoWarmGlass = makeNightMat(
    rt,
    { color: 0x627c96, roughness: 0.22, metalness: 0.65, emissive: 0xffc864, emissiveMap: tex.glassWindows },
    1.6
  );
  const deckGlow = makeNightMat(
    rt,
    { color: 0xfff0cc, emissive: 0xffaa33, roughness: 0.2 },
    2.2,
    0.15
  );
  const darkBase = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.78 });

  // --- HERO A: Tokyo Tower (54m tall International Orange & White lattice spire) ---
  const tx = -12;
  const tz = 12;
  addBox(root, 15.0, 8.0, 15.0, tx, -6.0, tz, darkBase);
  // 4 splayed Eiffel-style legs converging to main deck (y = 20m)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 1.35, 20.5, 6), towerOrange);
      leg.position.set(tx + sx * 4.4, 11.2, tz + sz * 4.4);
      leg.rotation.z = sx * 0.22;
      leg.rotation.x = -sz * 0.22;
      root.add(leg);
    }
  }
  // Cross-truss rings & FootTown base
  addBox(root, 9.2, 4.2, 9.2, tx, 2.0, tz, towerWhite);
  // Main Observation Deck (y = 20m)
  addBox(root, 7.6, 3.0, 7.6, tx, 19.8, tz, towerWhite);
  addBox(root, 7.9, 1.0, 7.9, tx, 20.8, tz, deckGlow);
  // Alternating Orange & White tapering upper lattice shaft
  addCyl(root, 1.9, 3.0, 5.5, 4, tx, 22.8, tz, towerOrange);
  addCyl(root, 1.4, 1.9, 5.5, 4, tx, 28.3, tz, towerWhite);
  // Top Observatory Deck (y = 34m)
  addBox(root, 4.2, 2.2, 4.2, tx, 33.8, tz, deckGlow);
  // Upper broadcast antenna mast (red/white alternating bands to 54m)
  addCyl(root, 0.9, 1.3, 5.0, 8, tx, 36.0, tz, towerOrange);
  addCyl(root, 0.6, 0.9, 4.8, 8, tx, 41.0, tz, towerWhite);
  addCyl(root, 0.35, 0.6, 4.4, 8, tx, 45.8, tz, towerOrange);
  addCyl(root, 0.14, 0.35, 4.0, 8, tx, 50.2, tz, towerWhite);
  addAviationStrobe(root, tx, 54.4, tz, 0.65, 0.4, rt);

  // --- HERO B: Snow-Capped Mount Fuji (majestic concave volcanic cone behind the bay) ---
  const fx = -24;
  const fz = -36;
  // Dark basalt volcanic lower slope (LatheGeometry concave profile)
  const fujiPts: THREE.Vector2[] = [
    new THREE.Vector2(38.0, -7.0),
    new THREE.Vector2(32.0, 2.0),
    new THREE.Vector2(23.5, 13.0),
    new THREE.Vector2(16.0, 26.0),
    new THREE.Vector2(10.8, 37.5),
    new THREE.Vector2(5.2, 49.0),
  ];
  const fujiBase = new THREE.Mesh(new THREE.LatheGeometry(fujiPts, 24), fujiVolcanic);
  fujiBase.position.set(fx, 0, fz);
  root.add(fujiBase);

  // Gleaming snow-capped volcanic summit with subtle caldera rim
  const snowPts: THREE.Vector2[] = [
    new THREE.Vector2(12.2, 35.0),
    new THREE.Vector2(8.8, 42.5),
    new THREE.Vector2(5.4, 51.0),
    new THREE.Vector2(3.4, 55.8),
    new THREE.Vector2(1.8, 54.6),
    new THREE.Vector2(0.0, 54.3),
  ];
  const fujiCap = new THREE.Mesh(new THREE.LatheGeometry(snowPts, 24), fujiSnow);
  fujiCap.position.set(fx, 0, fz);
  root.add(fujiCap);

  // --- Tokyo Bay Glass Skyscraper Skyline ---
  addSkylineCluster(
    root,
    606,
    [
      { x: 10, z: 8, w: 8.0, d: 7.5, h: 31, roofStyle: 'step' },
      { x: 20, z: 12, w: 7.5, d: 7.0, h: 25, roofStyle: 'flat' },
      { x: 2, z: -2, w: 8.5, d: 8.0, h: 35, roofStyle: 'step' },
      { x: 14, z: -4, w: 9.0, d: 8.0, h: 38, roofStyle: 'step' },
      { x: 26, z: -2, w: 8.0, d: 7.5, h: 29, roofStyle: 'flat' },
      { x: 22, z: -14, w: 8.5, d: 8.0, h: 33, roofStyle: 'step' },
      { x: 8, z: -16, w: 7.5, d: 7.5, h: 26, roofStyle: 'flat' },
      { x: -24, z: 6, w: 7.0, d: 6.5, h: 21, roofStyle: 'flat' },
      { x: 30, z: 10, w: 7.0, d: 6.5, h: 19, roofStyle: 'flat' },
    ],
    [tokyoGlass, tokyoWarmGlass],
    darkBase
  );
}

// =============================================================================
// 7. DUBAI (Persian Gulf)
// =============================================================================
function buildDubai(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const burjGlass = makeNightMat(
    rt,
    { color: 0xa7c4d9, roughness: 0.14, metalness: 0.82, emissive: 0xd8f0ff, emissiveMap: tex.glassWindows },
    1.5
  );
  const marinaGold = makeNightMat(
    rt,
    { color: 0xcbb692, roughness: 0.2, metalness: 0.72, emissive: 0xffcf70, emissiveMap: tex.glassWindows },
    1.55
  );
  const sailWhite = makeNightMat(
    rt,
    { color: 0xf8fafc, roughness: 0.26, metalness: 0.12, emissive: 0x62d4ff },
    0.75
  );
  const sailFrame = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.3, metalness: 0.55 });
  const sandQuay = new THREE.MeshStandardMaterial({ color: 0xdcc59b, roughness: 0.85 });
  const spireGlow = makeNightMat(
    rt,
    { color: 0xffffff, emissive: 0xdff6ff, roughness: 0.15 },
    2.4,
    0.2
  );

  // --- HERO A: Burj Khalifa (62m tall spiraling Y-wing setback supertall!) ---
  const bkX = -8;
  const bkZ = -10;
  addCyl(root, 12.0, 14.0, 8.0, 12, bkX, -6.0, bkZ, sandQuay);
  // Central silver-glass hexagonal core
  addCyl(root, 1.35, 3.6, 51.0, 6, bkX, 2.0, bkZ, burjGlass);
  // 3 spiraling setback wings (120° apart) stepping inward as they ascend!
  const tiers = [
    { h: 14, r: 5.4, w: 3.6, rotIdx: 0 },
    { h: 19, r: 4.8, w: 3.3, rotIdx: 1 },
    { h: 24, r: 4.3, w: 3.0, rotIdx: 2 },
    { h: 29, r: 3.7, w: 2.7, rotIdx: 0 },
    { h: 34, r: 3.2, w: 2.4, rotIdx: 1 },
    { h: 39, r: 2.6, w: 2.1, rotIdx: 2 },
    { h: 44, r: 2.1, w: 1.8, rotIdx: 0 },
    { h: 48, r: 1.6, w: 1.5, rotIdx: 1 },
  ];
  for (const t of tiers) {
    const ang = (t.rotIdx * Math.PI * 2) / 3;
    const wing = addCyl(root, t.w * 0.55, t.w * 0.72, t.h, 8, bkX + Math.cos(ang) * t.r, 2.0, bkZ + Math.sin(ang) * t.r, burjGlass);
    wing.scale.set(1.0, 1.0, 1.35);
    wing.rotation.y = -ang;
  }
  // Telescoping illuminated crown spire to 62m!
  addCyl(root, 0.65, 1.35, 5.5, 8, bkX, 51.0, bkZ, spireGlow);
  addCyl(root, 0.14, 0.55, 6.0, 8, bkX, 56.5, bkZ, spireGlow);
  addAviationStrobe(root, bkX, 62.7, bkZ, 0.68, 0.2, rt, 0xffffff, 0x334455);

  // --- HERO B: Burj Al Arab (36m iconic white curved dhow sail on waterfront causeway) ---
  const baX = 20;
  const baZ = 18;
  // Island platform & causeway bridge
  addCyl(root, 9.5, 11.0, 8.0, 14, baX, -6.0, baZ, sandQuay);
  addBox(root, 4.0, 4.0, 16.0, baX - 4, -2.5, baZ - 10, sandQuay);

  // Curved billowing sail extrusion
  const sailShape = new THREE.Shape();
  sailShape.moveTo(0, 0);
  sailShape.lineTo(0, 32.0);
  sailShape.quadraticCurveTo(13.5, 22.0, 10.5, 0);
  sailShape.closePath();
  const sailGeo = new THREE.ExtrudeGeometry(sailShape, {
    depth: 5.0,
    bevelEnabled: true,
    bevelSize: 0.45,
    bevelThickness: 0.45,
    bevelSegments: 2,
  });
  sailGeo.translate(-3.5, 2.0, -2.5);
  const sailMesh = new THREE.Mesh(sailGeo, sailWhite);
  sailMesh.position.set(baX, 0, baZ);
  sailMesh.rotation.y = -0.35;
  root.add(sailMesh);

  // Iconic rear exoskeleton spine, skyview cantilever restaurant & helipad disc
  const baGroup = new THREE.Group();
  baGroup.position.set(baX, 0, baZ);
  baGroup.rotation.y = -0.35;
  addCyl(baGroup, 0.55, 0.85, 37.5, 8, -3.6, 2.0, 0, sailFrame); // Rear spine mast
  addBox(baGroup, 11.5, 2.0, 3.0, 1.5, 26.0, 0, burjGlass); // Skyview cantilever bar
  addCyl(baGroup, 2.8, 2.8, 0.5, 14, 5.2, 29.0, 0, sailFrame); // Iconic cantilevered helipad!
  root.add(baGroup);

  // --- Dubai Marina Supertall Skyline ---
  addSkylineCluster(
    root,
    707,
    [
      { x: -24, z: -2, w: 7.5, d: 7.5, h: 33, roofStyle: 'step' },
      { x: -18, z: 8, w: 7.0, d: 7.0, h: 27, roofStyle: 'step' },
      { x: 6, z: -14, w: 8.0, d: 8.0, h: 36, roofStyle: 'step' },
      { x: 18, z: -12, w: 7.5, d: 7.5, h: 30, roofStyle: 'flat' },
      { x: 8, z: 2, w: 7.2, d: 7.0, h: 25, roofStyle: 'step' },
      { x: -6, z: 10, w: 6.8, d: 6.8, h: 22, roofStyle: 'flat' },
      { x: -26, z: -16, w: 8.0, d: 7.5, h: 28, roofStyle: 'step' },
      { x: 26, z: -2, w: 7.0, d: 7.0, h: 23, roofStyle: 'flat' },
    ],
    [burjGlass, marinaGold],
    sailFrame
  );
}

// =============================================================================
// 8. GIZA & ALEXANDRIA (Egypt / Mediterranean)
// =============================================================================
function buildGiza(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const limestoneWarm = new THREE.MeshStandardMaterial({ color: 0xdcb97b, roughness: 0.86, flatShading: true });
  const limestoneCap = new THREE.MeshStandardMaterial({ color: 0xf0dfba, roughness: 0.65, flatShading: true });
  const desertSand = new THREE.MeshStandardMaterial({ color: 0xd6b072, roughness: 0.94 });
  const alexStone = makeNightMat(
    rt,
    { color: 0xdcc7a4, roughness: 0.72, emissive: 0xffb84d, emissiveMap: tex.warmWindows },
    1.3
  );
  const alexTerracotta = makeNightMat(
    rt,
    { color: 0xc99c72, roughness: 0.75, emissive: 0xffb040, emissiveMap: tex.warmWindows },
    1.2
  );
  const pharosFire = makeNightMat(
    rt,
    { color: 0xffe49c, emissive: 0xff9f1c, roughness: 0.15 },
    2.8,
    0.45
  );

  // Desert sandstone plateau embedded into terrain
  addBox(root, 90.0, 8.0, 68.0, 4, -6.5, 0, desertSand);

  // --- HERO A: The Three Great Pyramids of Giza ---
  const addPyramid = (x: number, z: number, baseHalf: number, h: number, hasSmoothCap = false) => {
    const pyr = new THREE.Mesh(new THREE.ConeGeometry(baseHalf * Math.SQRT2, h + 4.0, 4), limestoneWarm);
    pyr.position.set(x, (h + 4.0) * 0.5 - 4.0, z);
    pyr.rotation.y = Math.PI / 4;
    root.add(pyr);
    if (hasSmoothCap) {
      const capH = h * 0.28;
      const cap = new THREE.Mesh(new THREE.ConeGeometry(baseHalf * 0.28 * Math.SQRT2 + 0.15, capH + 0.15, 4), limestoneCap);
      cap.position.set(x, h - capH * 0.5 + 0.1, z);
      cap.rotation.y = Math.PI / 4;
      root.add(cap);
    }
  };

  // Great Pyramid of Khufu (40m tall)
  addPyramid(-10, -14, 24.0, 40.0, false);
  // Pyramid of Khafre (36m tall with smooth pale limestone apex cap!)
  addPyramid(18, -2, 21.0, 36.0, true);
  // Pyramid of Menkaure (22m tall)
  addPyramid(34, 15, 13.5, 22.0, false);

  // Stylized Great Sphinx guarding the eastern forecourt
  const spX = 2;
  const spZ = 18;
  addBox(root, 5.2, 5.5, 11.5, spX, 0.0, spZ, limestoneWarm);
  addBox(root, 1.4, 1.8, 5.5, spX - 2.2, 0.0, spZ + 6.5, limestoneWarm);
  addBox(root, 1.4, 1.8, 5.5, spX + 2.2, 0.0, spZ + 6.5, limestoneWarm);
  addBox(root, 4.4, 4.2, 4.0, spX, 5.0, spZ + 3.2, limestoneCap); // Nemes headdress

  // --- HERO B: Alexandria Coastal Harbor & Pharos-Inspired Harbor Beacon ---
  const phX = -28;
  const phZ = 20;
  addBox(root, 9.0, 14.0, 9.0, phX, -5.0, phZ, alexStone);
  addCyl(root, 3.2, 3.8, 8.5, 8, phX, 9.0, phZ, alexStone);
  addCyl(root, 2.0, 2.2, 4.5, 12, phX, 17.5, phZ, pharosFire);
  const phCap = new THREE.Mesh(new THREE.ConeGeometry(2.6, 3.2, 12), limestoneCap);
  phCap.position.set(phX, 23.6, phZ);
  root.add(phCap);

  // Warm Mediterranean Alexandria harbor towers
  addSkylineCluster(
    root,
    808,
    [
      { x: -36, z: 10, w: 7.5, d: 7.0, h: 14, roofStyle: 'flat' },
      { x: -26, z: 6, w: 7.0, d: 6.5, h: 16, roofStyle: 'flat' },
      { x: -16, z: 14, w: 6.5, d: 6.5, h: 13, roofStyle: 'flat' },
      { x: -34, z: -2, w: 8.0, d: 7.0, h: 15, roofStyle: 'flat' },
      { x: -22, z: 22, w: 6.0, d: 6.0, h: 11, roofStyle: 'flat' },
    ],
    [alexStone, alexTerracotta],
    limestoneCap
  );
}

// =============================================================================
// 9. ENGLISH CHANNEL & EIFFEL TOWER (Northern Europe)
// =============================================================================
function buildParis(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const wroughtIron = makeNightMat(
    rt,
    { color: 0x5c4c3e, roughness: 0.52, metalness: 0.62, emissive: 0xffb347 },
    0.85
  );
  const ironBright = makeNightMat(
    rt,
    { color: 0x735f4d, roughness: 0.45, metalness: 0.65, emissive: 0xffc864 },
    1.15
  );
  const haussCream = makeNightMat(
    rt,
    { color: 0xe6dcc8, roughness: 0.66, emissive: 0xffbe55, emissiveMap: tex.warmWindows },
    1.35
  );
  const haussWarm = makeNightMat(
    rt,
    { color: 0xd6c7ae, roughness: 0.68, emissive: 0xffb84d, emissiveMap: tex.warmWindows },
    1.28
  );
  const mansardSlate = new THREE.MeshStandardMaterial({ color: 0x3b4859, roughness: 0.58, metalness: 0.25 });
  const plazaStone = new THREE.MeshStandardMaterial({ color: 0x9c9689, roughness: 0.85 });

  // Grand Champ-de-Mars waterfront promenade plinth
  addBox(root, 64.0, 8.0, 50.0, 0, -6.5, 0, plazaStone);

  // --- HERO: Eiffel Tower (58m tall wrought-iron hyperbolic lattice + sweeping beacon!) ---
  const ex = 0;
  const ez = 4;

  // 4 sweeping hyperbolic curved base legs (built as two angled tapered lattice segments per corner)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      // Lower splayed leg (y = 0 -> 14m)
      const legLow = new THREE.Mesh(new THREE.CylinderGeometry(1.4, 2.6, 15.8, 4), wroughtIron);
      legLow.position.set(ex + sx * 7.2, 6.8, ez + sz * 7.2);
      legLow.rotation.y = Math.PI / 4;
      legLow.rotation.z = sx * 0.36;
      legLow.rotation.x = -sz * 0.36;
      root.add(legLow);

      // Middle curving leg (y = 14m -> 26m)
      const legMid = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 1.45, 13.0, 4), wroughtIron);
      legMid.position.set(ex + sx * 3.8, 19.8, ez + sz * 3.8);
      legMid.rotation.y = Math.PI / 4;
      legMid.rotation.z = sx * 0.20;
      legMid.rotation.x = -sz * 0.20;
      root.add(legMid);
    }
  }

  // Decorative semicircular entrance arches on all 4 faces
  const archGeo = new THREE.TorusGeometry(6.2, 0.55, 6, 16, Math.PI);
  for (let a = 0; a < 4; a++) {
    const arch = new THREE.Mesh(archGeo, ironBright);
    const ang = (a * Math.PI) / 2;
    arch.position.set(ex + Math.sin(ang) * 7.5, 4.2, ez + Math.cos(ang) * 7.5);
    arch.rotation.y = ang;
    root.add(arch);
  }

  // 1st Platform (y = 14m) & 2nd Platform (y = 26m)
  addBox(root, 12.2, 2.0, 12.2, ex, 13.5, ez, ironBright);
  addBox(root, 7.6, 1.8, 7.6, ex, 25.5, ez, ironBright);

  // Tapering upper lattice spire (y = 27m -> 52m)
  const upperShaft = addCyl(root, 1.15, 3.2, 25.0, 4, ex, 27.0, ez, wroughtIron);
  upperShaft.rotation.y = Math.PI / 4;

  // Summit cupola & broadcast antenna (to 58m)
  addBox(root, 2.8, 2.4, 2.8, ex, 51.5, ez, ironBright);
  addCyl(root, 0.14, 0.45, 5.2, 8, ex, 53.9, ez, ironBright);

  // Iconic sweeping golden Paris searchlight beacon at the summit!
  addRotatingBeacon(root, ex, 53.6, ez, 64, 7.0, 0.72, 0xffe49e, tex, rt);

  // --- Haussmannian Mansard-Roofed Harbor City Blocks ---
  addSkylineCluster(
    root,
    909,
    [
      { x: -22, z: 12, w: 10.0, d: 8.0, h: 13, roofStyle: 'step' },
      { x: -22, z: -2, w: 10.0, d: 8.5, h: 14, roofStyle: 'step' },
      { x: -20, z: -14, w: 11.0, d: 8.0, h: 13, roofStyle: 'step' },
      { x: 22, z: 12, w: 10.0, d: 8.0, h: 13, roofStyle: 'step' },
      { x: 22, z: -2, w: 10.0, d: 8.5, h: 14, roofStyle: 'step' },
      { x: 20, z: -14, w: 11.0, d: 8.0, h: 13, roofStyle: 'step' },
      { x: -8, z: -18, w: 9.5, d: 8.0, h: 14, roofStyle: 'step' },
      { x: 8, z: -18, w: 9.5, d: 8.0, h: 14, roofStyle: 'step' },
    ],
    [haussCream, haussWarm],
    mansardSlate
  );
}

// =============================================================================
// 10. CAPE TOWN & TABLE MOUNTAIN (South Africa)
// =============================================================================
function buildCapeTown(root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  const sandstoneCliff = new THREE.MeshStandardMaterial({ color: 0x7c766c, roughness: 0.88, flatShading: true });
  const fynbosSlope = new THREE.MeshStandardMaterial({ color: 0x3b593c, roughness: 0.9 });
  const whiteLighthouse = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.42 });
  const redTrim = new THREE.MeshStandardMaterial({ color: 0xc92a2a, roughness: 0.48 });
  const lanternGlow = makeNightMat(
    rt,
    { color: 0xfff3c4, emissive: 0xffd166, roughness: 0.15 },
    2.6,
    0.5
  );
  const ctGlass = makeNightMat(
    rt,
    { color: 0x5c809c, roughness: 0.22, metalness: 0.65, emissive: 0xffd27d, emissiveMap: tex.glassWindows },
    1.5
  );
  const ctWarehouse = makeNightMat(
    rt,
    { color: 0xc97b54, roughness: 0.72, emissive: 0xffb84d, emissiveMap: tex.warmWindows },
    1.25
  );
  const darkRoof = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.65 });

  // --- HERO A: Table Mountain Flat-Topped Mesa Plateau (46m tall, 76m wide!) ---
  const tmZ = -26;
  // Green fynbos talus foothills
  const foothill = new THREE.Mesh(new THREE.CylinderGeometry(28.0, 42.0, 22.0, 14), fynbosSlope);
  foothill.scale.set(1.35, 1.0, 0.72);
  foothill.position.set(0, 4.0, tmZ);
  root.add(foothill);
  // Sheer fluted flat-topped sandstone cliff plateau
  const mesa = new THREE.Mesh(new THREE.CylinderGeometry(26.5, 31.5, 34.0, 16), sandstoneCliff);
  mesa.scale.set(1.32, 1.0, 0.56);
  mesa.position.set(0, 29.0, tmZ);
  root.add(mesa);
  // Subtle "Tablecloth" white cloud mist draped across the flat summit
  const clothMat = new THREE.MeshBasicMaterial({
    color: 0xf1f5f9,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  });
  rt.nightOpacities.push({ mat: clothMat, dayOpacity: 0.36, nightOpacity: 0.14 });
  const cloth = new THREE.Mesh(new THREE.BoxGeometry(62.0, 2.2, 24.0), clothMat);
  cloth.position.set(0, 46.8, tmZ);
  root.add(cloth);

  // Flanking Devil's Peak (left) & Lion's Head (right)
  const devilsPeak = new THREE.Mesh(new THREE.ConeGeometry(16.0, 40.0, 7), sandstoneCliff);
  devilsPeak.position.set(-40, 14.0, tmZ + 4);
  root.add(devilsPeak);
  const lionsHead = new THREE.Mesh(new THREE.ConeGeometry(13.0, 32.0, 8), sandstoneCliff);
  lionsHead.position.set(40, 10.0, tmZ + 12);
  root.add(lionsHead);

  // --- HERO B: Cape Point / Green Point White Coastal Lighthouse (31m tall) ---
  const lhX = 24;
  const lhZ = 20;
  addCyl(root, 4.6, 5.6, 8.0, 12, lhX, -6.0, lhZ, sandstoneCliff);
  addCyl(root, 2.4, 3.6, 21.0, 16, lhX, 2.0, lhZ, whiteLighthouse);
  addCyl(root, 3.2, 3.0, 1.2, 16, lhX, 23.0, lhZ, redTrim);
  addCyl(root, 1.9, 1.9, 3.6, 14, lhX, 24.2, lhZ, lanternGlow);
  const lhRoof = new THREE.Mesh(new THREE.ConeGeometry(2.3, 3.2, 14), redTrim);
  lhRoof.position.set(lhX, 29.4, lhZ);
  root.add(lhRoof);
  addRotatingBeacon(root, lhX, 26.0, lhZ, 58, 7.2, 1.05, 0xffe49c, tex, rt);

  // --- V&A Waterfront & City Bowl Towers ---
  addSkylineCluster(
    root,
    1010,
    [
      { x: -16, z: 6, w: 8.0, d: 7.5, h: 24, roofStyle: 'step' },
      { x: -6, z: 4, w: 8.5, d: 7.5, h: 28, roofStyle: 'step' },
      { x: 5, z: 6, w: 8.0, d: 7.0, h: 22, roofStyle: 'flat' },
      { x: -24, z: 14, w: 7.5, d: 6.5, h: 14, roofStyle: 'gable' },
      { x: -12, z: 16, w: 7.5, d: 6.5, h: 16, roofStyle: 'flat' },
      { x: 0, z: 17, w: 8.0, d: 6.5, h: 15, roofStyle: 'gable' },
      { x: 12, z: 15, w: 7.0, d: 6.5, h: 14, roofStyle: 'flat' },
      { x: 14, z: 2, w: 7.5, d: 7.0, h: 19, roofStyle: 'flat' },
    ],
    [ctGlass, ctWarehouse],
    darkRoof
  );
}

// =============================================================================
// System Factory
// =============================================================================

function buildLandmarkById(id: string, root: THREE.Group, tex: SharedTextures, rt: LandmarkRuntime): void {
  switch (id) {
    case 'gdansk':
      buildGdansk(root, tex, rt);
      break;
    case 'nyc':
      buildNewYork(root, tex, rt);
      break;
    case 'sf':
      buildSanFrancisco(root, tex, rt);
      break;
    case 'sydney':
      buildSydney(root, tex, rt);
      break;
    case 'rio':
      buildRio(root, tex, rt);
      break;
    case 'tokyo':
      buildTokyo(root, tex, rt);
      break;
    case 'dubai':
      buildDubai(root, tex, rt);
      break;
    case 'giza':
      buildGiza(root, tex, rt);
      break;
    case 'paris':
      buildParis(root, tex, rt);
      break;
    case 'capetown':
      buildCapeTown(root, tex, rt);
      break;
  }
}

export function createWorldLandmarksSystem(sim: SeaSimulation): WorldLandmarksSystem {
  const group = new THREE.Group();
  group.name = 'WorldLandmarksSystem';

  const tex = createSharedTextures();
  const runtimes: LandmarkRuntime[] = [];

  for (let i = 0; i < WORLD_LANDMARKS.length; i++) {
    const def = WORLD_LANDMARKS[i];
    const rawLandDir = latLonToDir(def.landLat, def.landLon);
    const harborDir = latLonToDir(def.harborLat, def.harborLon);
    const anchored = anchorLandmarkOnLand(sim, rawLandDir);

    const cityRoot = new THREE.Group();
    cityRoot.name = `Landmark_${def.id}`;

    // Anchor coastal landmarks firmly at waterfront elevation so cities hug the shoreline with zero hovering!
    const anchorR = PLANET_RADIUS + Math.max(1.0, Math.min(anchored.elevation, 12.0)) - 2.2;
    cityRoot.position.set(
      anchored.dir.x * anchorR,
      anchored.dir.y * anchorR,
      anchored.dir.z * anchorR
    );

    // Radial-up orientation with local +Z facing toward the approaching harbor
    setSphereTangentQuat(_qBasis, anchored.dir);
    const harborYaw = computeHarborFacingYaw(anchored.dir, harborDir);
    _qYaw.setFromAxisAngle(_yAxis, harborYaw);
    cityRoot.quaternion.copy(_qBasis).multiply(_qYaw);

    const rt: LandmarkRuntime = {
      def,
      root: cityRoot,
      dir: anchored.dir,
      nightEmissives: [],
      nightOpacities: [],
      rotators: [],
      pulsers: [],
    };

    buildLandmarkById(def.id, cityRoot, tex, rt);
    group.add(cityRoot);
    runtimes.push(rt);
  }

  let pulseClock = 0;

  return {
    group,
    update(simInst: SeaSimulation, dt: number, camAlt: number): void {
      const safeDt = Math.min(Math.max(dt, 0), 0.1);
      pulseClock += safeDt;

      const atmo = simInst.getAtmosphere();
      const sunDir = atmo.sunDir;

      // True-to-scale at sea level -> subtly amplified in stratosphere/low orbit so iconic
      // silhouettes & night-hemisphere beacons remain legible from space without floating!
      const orbitBoost = 1.0 + smoothstep(320, 2400, camAlt) * 1.45;

      for (let i = 0; i < runtimes.length; i++) {
        const rt = runtimes[i];
        rt.root.visible = true;
        rt.root.scale.setScalar(orbitBoost);

        // Local 24h solar elevation for THIS specific city on the Miniature Earth!
        const sunDot = dot3(rt.dir, sunDir);
        const localDaylight = smoothstep(-0.08, 0.16, sunDot);
        const localNight = 1.0 - localDaylight;

        // Smoothly modulate night-window & monument floodlight emissive intensities
        for (let m = 0; m < rt.nightEmissives.length; m++) {
          const entry = rt.nightEmissives[m];
          entry.mat.emissiveIntensity =
            entry.dayIntensity + (entry.maxIntensity - entry.dayIntensity) * localNight;
        }

        // Smoothly modulate lighthouse volumetric searchlight beams & halos
        for (let o = 0; o < rt.nightOpacities.length; o++) {
          const entry = rt.nightOpacities[o];
          entry.mat.opacity =
            entry.dayOpacity + (entry.nightOpacity - entry.dayOpacity) * localNight;
        }

        // Rotate lighthouse & Eiffel Tower beacons
        for (let r = 0; r < rt.rotators.length; r++) {
          const rot = rt.rotators[r];
          rot.obj.rotation.y += rot.speedRad * safeDt;
        }

        // Pulse aviation warning strobes on supertalls & Golden Gate Bridge towers
        for (let p = 0; p < rt.pulsers.length; p++) {
          const pulser = rt.pulsers[p];
          const blink = Math.sin(pulseClock * pulser.freq + pulser.phase) > 0.35;
          pulser.mat.color.copy(blink ? pulser.onColor : pulser.offColor);
        }
      }
    },
  };
}
