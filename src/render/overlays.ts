import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { PLANET_RADIUS, getTangentFrame, latLonToDir, normalize3 } from '../sim/planetMath';
import { Vec3 } from '../sim/types';
import { clamp, mulberry32 } from '../sim/noise';
import { createSailboatVisual, SailboatVisualSystem } from './sailboatMesh';

export interface OverlayFlags {
  showBuoy: boolean;
  showTestHull: boolean;
  showWindStreams: boolean;
  showCurrentGrid: boolean;
}

export interface OverlaySystem {
  group: THREE.Group;
  buoyGroup: THREE.Group;
  hullGroup: THREE.Group;
  sailboatVisual: SailboatVisualSystem;
  update: (sim: SeaSimulation, dt: number, flags: OverlayFlags, camAlt: number) => void;
}

interface GlobalWindStreak {
  dir: Vec3;
  alt: number;
  age: number;
  maxAge: number;
  isBalticBias: boolean;
}

interface SphericalSpray {
  dir: Vec3;
  alt: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
}

const _mBasis = new THREE.Matrix4();
const _qBasis = new THREE.Quaternion();
const _qLocal = new THREE.Quaternion();
const _eulerLocal = new THREE.Euler(0, 0, 0, 'YXZ');
const _vEast = new THREE.Vector3();
const _vUp = new THREE.Vector3();
const _vSouth = new THREE.Vector3();

function setSphereTangentQuat(out: THREE.Quaternion, dir: Vec3): void {
  const f = getTangentFrame(dir);
  _vEast.set(f.east.x, f.east.y, f.east.z);
  _vUp.set(f.up.x, f.up.y, f.up.z);
  _vSouth.set(f.south.x, f.south.y, f.south.z);
  _mBasis.makeBasis(_vEast, _vUp, _vSouth);
  out.setFromRotationMatrix(_mBasis);
}

function buildBuoyMesh(): {
  root: THREE.Group;
  vanePivot: THREE.Group;
  beaconMat: THREE.MeshBasicMaterial;
  beaconLight: THREE.PointLight;
} {
  const root = new THREE.Group();
  const yellowMat = new THREE.MeshStandardMaterial({ color: 0xf4b41a, roughness: 0.42, metalness: 0.18 });
  const redMat = new THREE.MeshStandardMaterial({ color: 0xc9352b, roughness: 0.48, metalness: 0.15 });
  const darkMetalMat = new THREE.MeshStandardMaterial({ color: 0x26323f, roughness: 0.55, metalness: 0.65 });
  const solarMat = new THREE.MeshStandardMaterial({ color: 0x102447, roughness: 0.25, metalness: 0.4 });

  const hull = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.35, 0.85, 24), yellowMat);
  hull.position.y = 0.05;
  root.add(hull);

  const collar = new THREE.Mesh(new THREE.CylinderGeometry(1.62, 1.56, 0.24, 24), redMat);
  collar.position.y = -0.18;
  root.add(collar);

  const keel = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.25, 1.4, 12), darkMetalMat);
  keel.position.y = -1.0;
  root.add(keel);

  for (let i = 0; i < 3; i++) {
    const ang = (i / 3) * Math.PI * 2;
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.075, 2.85, 8), yellowMat);
    leg.position.set(Math.cos(ang) * 0.55, 1.75, Math.sin(ang) * 0.55);
    leg.rotation.z = Math.cos(ang) * 0.19;
    leg.rotation.x = -Math.sin(ang) * 0.19;
    root.add(leg);
  }

  for (let i = 0; i < 3; i++) {
    const ang = (i / 3) * Math.PI * 2 + Math.PI / 3;
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.65, 0.42, 0.05), solarMat);
    panel.position.set(Math.cos(ang) * 0.65, 1.35, Math.sin(ang) * 0.65);
    panel.lookAt(Math.cos(ang) * 3.0, 1.55, Math.sin(ang) * 3.0);
    root.add(panel);
  }

  const topPlate = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.46, 0.12, 16), darkMetalMat);
  topPlate.position.y = 3.12;
  root.add(topPlate);

  const vanePivot = new THREE.Group();
  vanePivot.position.y = 3.42;
  const vaneShaft = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.85), darkMetalMat);
  const vaneTail = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.24, 0.30), redMat);
  vaneTail.position.set(0, 0.04, 0.34);
  vanePivot.add(vaneShaft, vaneTail);
  root.add(vanePivot);

  const beaconMat = new THREE.MeshBasicMaterial({ color: 0xffb833 });
  const beaconBulb = new THREE.Mesh(new THREE.SphereGeometry(0.14, 12, 10), beaconMat);
  beaconBulb.position.y = 3.78;
  root.add(beaconBulb);

  const beaconLight = new THREE.PointLight(0xffaa22, 0, 32, 1.8);
  beaconLight.position.y = 3.85;
  root.add(beaconLight);

  return { root, vanePivot, beaconMat, beaconLight };
}

function buildProbeTowerMesh(): THREE.Group {
  const g = new THREE.Group();
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(1.2, 1.7, 24),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.88 })
  );
  ring.rotation.x = -Math.PI / 2;
  const pole = new THREE.Mesh(
    new THREE.CylinderGeometry(0.07, 0.07, 4.8, 8),
    new THREE.MeshBasicMaterial({ color: 0x7dd3fc })
  );
  pole.position.y = 2.4;
  const orb = new THREE.Mesh(
    new THREE.SphereGeometry(0.32, 12, 10),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
  );
  orb.position.y = 4.9;
  g.add(ring, pole, orb);
  return g;
}

/** Generate fixed world-wide ocean points (Fibonacci sphere + extra dense Baltic Sea coverage) */
function buildFixedGlobalCurrentStations(sim: SeaSimulation): Vec3[] {
  const stations: Vec3[] = [];

  // 1. Uniform Fibonacci Sphere covering the entire 360-deg planetary oceans (~600 ocean stations)
  const fibN = 950;
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < fibN; i++) {
    const y = 1 - (i / (fibN - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    const dir = normalize3({ x: Math.cos(theta) * r, y, z: Math.sin(theta) * r });
    const geo = sim.sampleGeographyAtDir(dir);
    if (!geo.isLand && geo.depth > 4.0) {
      stations.push(dir);
    }
  }

  // 2. Extra dense stations across Baltic Sea, North Atlantic Gulf Stream & Kuroshio
  for (let lat = 20; lat <= 64; lat += 6.0) {
    for (let lon = -80; lon <= 40; lon += 7.5) {
      const dir = latLonToDir(lat, lon);
      const geo = sim.sampleGeographyAtDir(dir);
      if (!geo.isLand && geo.depth > 3.5) {
        stations.push(dir);
      }
    }
  }
  return stations;
}

export function createOverlaySystem(sim: SeaSimulation): OverlaySystem {
  const group = new THREE.Group();

  const buoy = buildBuoyMesh();
  group.add(buoy.root);

  const sailboatVisual = createSailboatVisual();
  group.add(sailboatVisual.group);

  // Dropped drifter buoys & curved spherical trails
  const MAX_DRIFTERS = 14;
  const drifterMesh = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.55, 14, 12),
    new THREE.MeshStandardMaterial({ color: 0xff6b2b, emissive: 0x451200, roughness: 0.35 }),
    MAX_DRIFTERS
  );
  drifterMesh.frustumCulled = false;
  group.add(drifterMesh);

  const MAX_TRAIL_SEGS = MAX_DRIFTERS * 27;
  const trailPositions = new Float32Array(MAX_TRAIL_SEGS * 2 * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
  const trailLines = new THREE.LineSegments(
    trailGeo,
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78, depthWrite: false })
  );
  trailLines.frustumCulled = false;
  group.add(trailLines);

  // Up to 6 fixed world-anchored Water/Wind Probe Towers
  const MAX_PROBES = 6;
  const probeMeshes: THREE.Group[] = [];
  for (let i = 0; i < MAX_PROBES; i++) {
    const pm = buildProbeTowerMesh();
    pm.visible = false;
    group.add(pm);
    probeMeshes.push(pm);
  }

  // =========================================================================
  // WORLD-WIDE 3D Planetary Wind Streamlines (680 streams across the ENTIRE globe!)
  // Anchored to planetary wind field — NEVER follows or teleports with the camera!
  // =========================================================================
  const STREAK_COUNT = 680;
  const rng = mulberry32(420691);
  const randomSphereDir = (balticBias: boolean): Vec3 => {
    if (balticBias) {
      // Mid-latitude ocean & Europe/Americas bias for lively coastal sailing winds
      const lat = -45 + rng() * 110;
      const lon = -130 + rng() * 290;
      return latLonToDir(lat, lon);
    }
    const z = rng() * 2 - 1;
    const phi = rng() * Math.PI * 2;
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    return { x: r * Math.cos(phi), y: z, z: r * Math.sin(phi) };
  };

  const streaks: GlobalWindStreak[] = [];
  for (let i = 0; i < STREAK_COUNT; i++) {
    const isBalticBias = i < 220;
    streaks.push({
      dir: randomSphereDir(isBalticBias),
      alt: i % 3 === 0 ? 110 + rng() * 65 : 14 + rng() * 26,
      age: rng() * 6.0,
      maxAge: 3.5 + rng() * 4.5,
      isBalticBias,
    });
  }
  const streakPos = new Float32Array(STREAK_COUNT * 2 * 3);
  const streakCol = new Float32Array(STREAK_COUNT * 2 * 3);
  const streakGeo = new THREE.BufferGeometry();
  streakGeo.setAttribute('position', new THREE.BufferAttribute(streakPos, 3));
  streakGeo.setAttribute('color', new THREE.BufferAttribute(streakCol, 3));
  const windLines = new THREE.LineSegments(
    streakGeo,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
  );
  windLines.frustumCulled = false;
  group.add(windLines);

  // =========================================================================
  // WORLD-WIDE Fixed Surface Current Vector Field (~850 permanent ocean stations!)
  // Fixed to exact lat/lon on the miniature planet — NEVER slides with camera!
  // =========================================================================
  const fixedCurrentStations = buildFixedGlobalCurrentStations(sim);
  const arrowShape = new THREE.ConeGeometry(0.65, 3.2, 5);
  arrowShape.rotateX(Math.PI / 2);
  const currentMesh = new THREE.InstancedMesh(
    arrowShape,
    new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 }),
    fixedCurrentStations.length
  );
  currentMesh.frustumCulled = false;
  group.add(currentMesh);

  // Subtle Fine Crest Spindrift Mist (active in Beaufort 7+)
  const SPRAY_COUNT = 180;
  const sprays: SphericalSpray[] = [];
  const sprayPos = new Float32Array(SPRAY_COUNT * 3);
  for (let i = 0; i < SPRAY_COUNT; i++) {
    sprays.push({
      dir: { x: 0, y: 1, z: 0 },
      alt: -100,
      vx: 0,
      vy: 0,
      vz: 0,
      life: Math.random() * 1.5,
      maxLife: 1.0 + Math.random() * 1.2,
    });
  }
  const sprayGeo = new THREE.BufferGeometry();
  sprayGeo.setAttribute('position', new THREE.BufferAttribute(sprayPos, 3));
  const spriteCanvas = document.createElement('canvas');
  spriteCanvas.width = 64;
  spriteCanvas.height = 64;
  const sctx = spriteCanvas.getContext('2d')!;
  const grad = sctx.createRadialGradient(32, 32, 1, 32, 32, 30);
  grad.addColorStop(0, 'rgba(235, 246, 252, 0.42)');
  grad.addColorStop(0.38, 'rgba(215, 232, 244, 0.14)');
  grad.addColorStop(1, 'rgba(210, 230, 244, 0.0)');
  sctx.fillStyle = grad;
  sctx.fillRect(0, 0, 64, 64);
  const sprayMat = new THREE.PointsMaterial({
    color: 0xdbe9f2,
    map: new THREE.CanvasTexture(spriteCanvas),
    size: 0.65,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const sprayPoints = new THREE.Points(sprayGeo, sprayMat);
  sprayPoints.frustumCulled = false;
  group.add(sprayPoints);

  // --- 7b. 3D Yacht Bow-Wave & Ochi-Motter Bow-Slamming Spray Burst (64 particles) ---
  const BOW_SPRAY_COUNT = 64;
  const bowSprays: SphericalSpray[] = [];
  const bowSprayPos = new Float32Array(BOW_SPRAY_COUNT * 3);
  for (let i = 0; i < BOW_SPRAY_COUNT; i++) {
    bowSprays.push({
      dir: { x: 0, y: 1, z: 0 },
      alt: -100,
      vx: 0,
      vy: 0,
      vz: 0,
      life: 10.0,
      maxLife: 0.7,
    });
  }
  const bowSprayGeo = new THREE.BufferGeometry();
  bowSprayGeo.setAttribute('position', new THREE.BufferAttribute(bowSprayPos, 3));
  const bowSprayMat = new THREE.PointsMaterial({
    color: 0xeef8ff,
    map: new THREE.CanvasTexture(spriteCanvas),
    size: 0.85,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const bowSprayPoints = new THREE.Points(bowSprayGeo, bowSprayMat);
  bowSprayPoints.frustumCulled = false;
  group.add(bowSprayPoints);

  // --- 8. Dynamic 3D Slanted Falling Rain Squall Streaks (active inside rain curtains!) ---
  const RAIN_COUNT = 280;
  const rainOffsets = new Float32Array(RAIN_COUNT * 3); // local (east, up, north) offsets around focus
  for (let i = 0; i < RAIN_COUNT; i++) {
    rainOffsets[i * 3 + 0] = (Math.random() - 0.5) * 90;
    rainOffsets[i * 3 + 1] = Math.random() * 48;
    rainOffsets[i * 3 + 2] = (Math.random() - 0.5) * 90;
  }
  const rainPos = new Float32Array(RAIN_COUNT * 6);
  const rainGeo = new THREE.BufferGeometry();
  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
  const rainMat = new THREE.LineBasicMaterial({
    color: 0xc8dff0,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const rainLines = new THREE.LineSegments(rainGeo, rainMat);
  rainLines.frustumCulled = false;
  group.add(rainLines);

  // --- 9. Swirling 3D Winter Snow Squall Flakes (when airTempC < +1.5°C!) ---
  const SNOW_COUNT = 340;
  const snowOffsets = new Float32Array(SNOW_COUNT * 3);
  for (let i = 0; i < SNOW_COUNT; i++) {
    snowOffsets[i * 3 + 0] = (Math.random() - 0.5) * 90;
    snowOffsets[i * 3 + 1] = Math.random() * 48;
    snowOffsets[i * 3 + 2] = (Math.random() - 0.5) * 90;
  }
  const snowPos = new Float32Array(SNOW_COUNT * 3);
  const snowGeo = new THREE.BufferGeometry();
  snowGeo.setAttribute('position', new THREE.BufferAttribute(snowPos, 3));
  const snowMat = new THREE.PointsMaterial({
    color: 0xf4f8ff,
    map: new THREE.CanvasTexture(spriteCanvas),
    size: 0.72,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const snowPoints = new THREE.Points(snowGeo, snowMat);
  snowPoints.frustumCulled = false;
  group.add(snowPoints);

  // --- 10. 3D Forked Cloud-to-Sea Lightning Bolts ---
  const MAX_BOLT_SEGS = 128;
  const boltPos = new Float32Array(MAX_BOLT_SEGS * 2 * 3);
  const boltGeo = new THREE.BufferGeometry();
  boltGeo.setAttribute('position', new THREE.BufferAttribute(boltPos, 3));
  const boltMat = new THREE.LineBasicMaterial({
    color: 0xe6f4ff,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const boltLines = new THREE.LineSegments(boltGeo, boltMat);
  boltLines.frustumCulled = false;
  group.add(boltLines);

  const dummy = new THREE.Object3D();

  return {
    group,
    buoyGroup: buoy.root,
    hullGroup: sailboatVisual.group,
    sailboatVisual,
    update(simInst, dt, flags, camAlt) {
      const safeDt = Math.min(dt, 0.06);
      const atmo = simInst.getAtmosphere();
      const hideSmallCraft = camAlt > 850;
      const focusFrame = getTangentFrame(simInst.focusDir);

      // --- 1. ODAS Telemetry Buoy ---
      buoy.root.visible = flags.showBuoy && !hideSmallCraft;
      if (buoy.root.visible) {
        const b = simInst.getBuoyState();
        const R = PLANET_RADIUS + b.alt;
        buoy.root.position.set(b.dir.x * R, b.dir.y * R, b.dir.z * R);
        setSphereTangentQuat(_qBasis, b.dir);
        _eulerLocal.set(b.pitch, b.yaw, b.roll, 'YXZ');
        _qLocal.setFromEuler(_eulerLocal);
        buoy.root.quaternion.copy(_qBasis).multiply(_qLocal);

        const appRad = (b.apparentWindDeg * Math.PI) / 180;
        buoy.vanePivot.rotation.y = -appRad - b.yaw;

        const nightBoost = 1.0 - atmo.daylight * 0.78;
        const cycle = simInst.simTimeSec % 3.2;
        const flashOn = cycle < 0.25 || (cycle > 0.55 && cycle < 0.80);
        buoy.beaconMat.color.setHex(flashOn ? 0xffcc44 : 0x553b10);
        buoy.beaconLight.intensity = flashOn ? 8.0 * nightBoost : 0.0;
      }

      // --- 2. 6-DOF Sailing Yacht (Light Racer / Heavy Cruiser) with Live Animated Sailcloth ---
      const h = simInst.getYachtState();
      const spec = simInst.getBoatSpec();
      sailboatVisual.group.visible = flags.showTestHull && h.active && !hideSmallCraft;
      if (sailboatVisual.group.visible) {
        const R = PLANET_RADIUS + h.alt;
        sailboatVisual.group.position.set(h.dir.x * R, h.dir.y * R, h.dir.z * R);
        setSphereTangentQuat(_qBasis, h.dir);
        _eulerLocal.set(h.pitch, -h.headingRad, -h.roll, 'YXZ');
        _qLocal.setFromEuler(_eulerLocal);
        sailboatVisual.group.quaternion.copy(_qBasis).multiply(_qLocal);

        sailboatVisual.update(
          {
            boatClass: spec.id,
            loaM: spec.loaM,
            beamM: spec.beamM,
            draftM: spec.draftM,
            freeboardM: spec.freeboardM,
            mastHeightM: spec.mastHeightM,
            boomLengthM: spec.boomLengthM,
            boomHeightM: spec.boomHeightM,
            cabinHeightM: spec.cabinHeightM,
            hullColorHex: spec.hullColorHex,
            deckColorHex: spec.deckColorHex,
            sailTintHex: spec.sailTintHex,
            boomAngleRad: h.boomAngleRad,
            jibAngleRad: h.jibAngleRad,
            rudderAngleRad: h.rudderAngleRad,
            mainReef: h.mainReef,
            jibFurled: h.jibFurled,
            jibFurl: h.jibFurl,
            vang: h.vang,
            outhaul: h.outhaul,
            gennakerUp: h.gennakerUp,
            gennakerAngleRad: h.gennakerAngleRad,
            gennakerLuff: h.gennakerLuff,
            mainLuff: h.mainLuff,
            jibLuff: h.jibLuff,
            mainStall: h.mainStall,
            jibStall: h.jibStall,
            awaDeg: h.awaDeg,
            awsKnots: h.awsKnots,
            heelDeg: h.heelDeg,
            speedThroughWaterKnots: h.speedThroughWaterKnots,
          },
          safeDt,
          simInst.simTimeSec
        );
      }

      // --- 3. Interactive Dropped Drift Buoys & Spherical Trails ---
      const drifters = simInst.drifters.drifters;
      drifterMesh.visible = drifters.length > 0 && !hideSmallCraft;
      trailLines.visible = drifters.length > 0 && !hideSmallCraft;
      if (drifterMesh.visible) {
        let segPtr = 0;
        for (let i = 0; i < MAX_DRIFTERS; i++) {
          if (i < drifters.length) {
            const d = drifters[i];
            const R = PLANET_RADIUS + d.alt + 0.15;
            dummy.position.set(d.dir.x * R, d.dir.y * R, d.dir.z * R);
            dummy.quaternion.setFromUnitVectors(
              new THREE.Vector3(0, 1, 0),
              new THREE.Vector3(d.normal.x, d.normal.y, d.normal.z)
            );
            dummy.scale.setScalar(1.0);
            dummy.updateMatrix();
            drifterMesh.setMatrixAt(i, dummy.matrix);

            for (let t = 0; t < d.trailDirs.length - 1 && segPtr < MAX_TRAIL_SEGS; t++) {
              const p0 = d.trailDirs[t];
              const p1 = d.trailDirs[t + 1];
              const r0 = PLANET_RADIUS + simInst.sampleSurfaceAtDir(p0).height + 0.25;
              const r1 = PLANET_RADIUS + simInst.sampleSurfaceAtDir(p1).height + 0.25;
              const bi = segPtr * 6;
              trailPositions[bi + 0] = p0.x * r0;
              trailPositions[bi + 1] = p0.y * r0;
              trailPositions[bi + 2] = p0.z * r0;
              trailPositions[bi + 3] = p1.x * r1;
              trailPositions[bi + 4] = p1.y * r1;
              trailPositions[bi + 5] = p1.z * r1;
              segPtr++;
            }
          } else {
            dummy.position.set(0, 0, 0);
            dummy.scale.setScalar(0.0001);
            dummy.updateMatrix();
            drifterMesh.setMatrixAt(i, dummy.matrix);
          }
        }
        drifterMesh.instanceMatrix.needsUpdate = true;
        trailGeo.setDrawRange(0, segPtr * 2);
        (trailGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      }

      // --- 4. Fixed Multi-Point Water/Wind Probes (visible even from high altitude!) ---
      const probeScale = 1.0 + clamp((camAlt - 120) * 0.012, 0, 18.0);
      for (let i = 0; i < MAX_PROBES; i++) {
        const pm = probeMeshes[i];
        if (i < simInst.probes.length) {
          const pin = simInst.probes[i];
          pm.visible = true;
          const ps = simInst.sampleSurfaceAtDir(pin.dir);
          const R = PLANET_RADIUS + ps.height + 0.12;
          pm.position.set(pin.dir.x * R, pin.dir.y * R, pin.dir.z * R);
          setSphereTangentQuat(pm.quaternion, pin.dir);
          pm.scale.setScalar(probeScale);
        } else {
          pm.visible = false;
        }
      }

      // --- 5. WORLD-WIDE 3D Planetary Wind Streamlines (Visible from Sea Level to Orbit!) ---
      windLines.visible = flags.showWindStreams;
      if (windLines.visible) {
        const posAttr = streakGeo.getAttribute('position') as THREE.BufferAttribute;
        const colAttr = streakGeo.getAttribute('color') as THREE.BufferAttribute;
        const posArr = posAttr.array as Float32Array;
        const colArr = colAttr.array as Float32Array;

        // Longer ribbons when viewing the planet from stratosphere/orbit so cyclone spirals pop!
        const altLenScale = 1.0 + clamp((camAlt - 120) * 0.0065, 0, 9.5);
        const speedBoost = 1.0 + clamp((camAlt - 150) * 0.0035, 0, 4.5);

        for (let i = 0; i < STREAK_COUNT; i++) {
          const s = streaks[i];
          s.age += safeDt;
          if (s.age > s.maxAge) {
            s.dir = randomSphereDir(s.isBalticBias);
            s.age = 0;
          }

          const w = simInst.sampleWindAtDir(s.dir, s.alt);
          const R = PLANET_RADIUS + s.alt;
          // Advect smoothly along the real planetary wind field!
          s.dir = normalize3({
            x: s.dir.x * R + w.vel3D.x * safeDt * 1.8 * speedBoost,
            y: s.dir.y * R + w.vel3D.y * safeDt * 1.8 * speedBoost,
            z: s.dir.z * R + w.vel3D.z * safeDt * 1.8 * speedBoost,
          });

          const hx = s.dir.x * R;
          const hy = s.dir.y * R;
          const hz = s.dir.z * R;

          const tailLen = clamp(w.speedMs * 2.2, 6.0, 45.0) * altLenScale;
          const invSpd = 1.0 / (w.speedMs + 0.05);
          const lifeFade = Math.sin((s.age / s.maxAge) * Math.PI);
          const speedNorm = clamp(w.speedKnots / 38.0, 0, 1);

          // Cyan in breeze -> warm gold/coral in cyclone gale bands!
          const cr = (0.26 + 0.74 * Math.max(0, speedNorm - 0.35) * 1.5) * lifeFade;
          const cg = (0.78 + 0.16 * (1 - speedNorm)) * lifeFade;
          const cb = (0.98 - 0.58 * speedNorm) * lifeFade;

          const vi = i * 6;
          posArr[vi + 0] = hx - w.vel3D.x * invSpd * tailLen;
          posArr[vi + 1] = hy - w.vel3D.y * invSpd * tailLen;
          posArr[vi + 2] = hz - w.vel3D.z * invSpd * tailLen;
          posArr[vi + 3] = hx;
          posArr[vi + 4] = hy;
          posArr[vi + 5] = hz;

          colArr[vi + 0] = cr * 0.12;
          colArr[vi + 1] = cg * 0.12;
          colArr[vi + 2] = cb * 0.12;
          colArr[vi + 3] = cr;
          colArr[vi + 4] = cg;
          colArr[vi + 5] = cb;
        }
        posAttr.needsUpdate = true;
        colAttr.needsUpdate = true;
      }

      // --- 6. WORLD-WIDE Fixed Surface Current Vector Field (Visible from Sea Level to Orbit!) ---
      currentMesh.visible = flags.showCurrentGrid;
      if (currentMesh.visible) {
        const altArrowScale = 1.0 + clamp((camAlt - 120) * 0.011, 0, 16.0);
        const R = PLANET_RADIUS + 2.2 + clamp(camAlt * 0.008, 0, 16);
        for (let i = 0; i < fixedCurrentStations.length; i++) {
          const pDir = fixedCurrentStations[i];
          const cur = simInst.sampleCurrentAtDir(pDir);
          const cSpeed = Math.hypot(cur.vx, cur.vz);
          if (cSpeed < 0.02) {
            dummy.position.set(0, 0, 0);
            dummy.scale.setScalar(0.0001);
          } else {
            dummy.position.set(pDir.x * R, pDir.y * R, pDir.z * R);
            setSphereTangentQuat(_qBasis, pDir);
            const heading = Math.atan2(cur.vx, cur.vz);
            _eulerLocal.set(0, heading, 0, 'YXZ');
            _qLocal.setFromEuler(_eulerLocal);
            dummy.quaternion.copy(_qBasis).multiply(_qLocal);
            const lenMul = clamp(cSpeed * 3.4, 0.55, 2.8);
            dummy.scale.set(altArrowScale, altArrowScale, altArrowScale * lenMul);
          }
          dummy.updateMatrix();
          currentMesh.setMatrixAt(i, dummy.matrix);
        }
        currentMesh.instanceMatrix.needsUpdate = true;
      }

      // --- 7. Subtle Fine Crest Spindrift Mist ---
      const localWind = simInst.sampleWindAtDir(simInst.focusDir, 10.0);
      const sprayStrength = Math.max(0, Math.min(1, (localWind.speedKnots - 24) / 26));
      sprayPoints.visible = sprayStrength > 0.02 && camAlt < 120;
      if (sprayPoints.visible) {
        sprayMat.opacity = sprayStrength * (0.14 + 0.24 * atmo.daylight);
        const sAttr = sprayGeo.getAttribute('position') as THREE.BufferAttribute;
        const sArr = sAttr.array as Float32Array;
        for (let i = 0; i < SPRAY_COUNT; i++) {
          const p = sprays[i];
          p.life += safeDt;
          if (p.life >= p.maxLife) {
            const rx = ((Math.random() - 0.5) * 110) / PLANET_RADIUS;
            const rz = ((Math.random() - 0.5) * 110) / PLANET_RADIUS;
            p.dir = normalize3({
              x: simInst.focusDir.x + focusFrame.east.x * rx + focusFrame.north.x * rz,
              y: simInst.focusDir.y + focusFrame.east.y * rx + focusFrame.north.y * rz,
              z: simInst.focusDir.z + focusFrame.east.z * rx + focusFrame.north.z * rz,
            });
            const surf = simInst.sampleSurfaceAtDir(p.dir);
            p.alt = Math.max(0.3, surf.height + 0.3);
            p.vy = 0.8 + Math.random() * 2.0 * sprayStrength;
            p.life = 0;
            p.maxLife = 0.7 + Math.random() * 1.1;
          } else {
            p.vy -= 4.2 * safeDt;
            p.alt += p.vy * safeDt;
            const R = PLANET_RADIUS + p.alt;
            p.dir = normalize3({
              x: p.dir.x * R + localWind.vel3D.x * safeDt * 0.7,
              y: p.dir.y * R + localWind.vel3D.y * safeDt * 0.7,
              z: p.dir.z * R + localWind.vel3D.z * safeDt * 0.7,
            });
          }
          const R = PLANET_RADIUS + p.alt;
          sArr[i * 3 + 0] = p.dir.x * R;
          sArr[i * 3 + 1] = p.dir.y * R;
          sArr[i * 3 + 2] = p.dir.z * R;
        }
        sAttr.needsUpdate = true;
      }

      // --- 7b. 3D Yacht Bow-Wave & Ochi-Motter Bow-Slamming Spray Burst ---
      const bowSpeedStr = clamp((h.speedThroughWaterKnots - 4.5) / 8.5, 0, 1);
      const bowSlamStr = clamp(h.slamIntensity, 0, 1);
      const bowIntensity = clamp(bowSpeedStr * 0.55 + bowSlamStr * 1.15, 0, 1);
      bowSprayPoints.visible = flags.showTestHull && h.active && !hideSmallCraft && camAlt < 160 && (bowIntensity > 0.04 || bowSprayMat.opacity > 0.02);
      if (bowSprayPoints.visible) {
        const targetOp = bowIntensity * (0.28 + 0.42 * atmo.daylight);
        bowSprayMat.opacity = bowSprayMat.opacity + (targetOp - bowSprayMat.opacity) * Math.min(1, safeDt * 7.0);
        bowSprayMat.size = 0.65 + bowSlamStr * 0.85;

        const bsAttr = bowSprayGeo.getAttribute('position') as THREE.BufferAttribute;
        const bsArr = bsAttr.array as Float32Array;
        const yf = getTangentFrame(h.dir);
        const sinH = Math.sin(h.headingRad);
        const cosH = Math.cos(h.headingRad);
        // Forward (+bow) and Starboard unit vectors in 3D world space
        const fwdX = yf.east.x * sinH + yf.north.x * cosH;
        const fwdY = yf.east.y * sinH + yf.north.y * cosH;
        const fwdZ = yf.east.z * sinH + yf.north.z * cosH;
        const stbdX = yf.east.x * cosH - yf.north.x * sinH;
        const stbdY = yf.east.y * cosH - yf.north.y * sinH;
        const stbdZ = yf.east.z * cosH - yf.north.z * sinH;

        const bowWind = simInst.sampleWindAtDir(h.dir, 3.0);
        const bowOffM = spec.loaM * 0.42;
        const leeSign = h.roll >= 0 ? 1 : -1;
        const spawnProb = clamp(bowSpeedStr * 0.32 + bowSlamStr * 0.85, 0, 1);

        for (let i = 0; i < BOW_SPRAY_COUNT; i++) {
          const p = bowSprays[i];
          p.life += safeDt;
          if (p.life >= p.maxLife) {
            if (Math.random() < spawnProb) {
              const side = Math.random() < 0.72 ? leeSign : -leeSign;
              const along = bowOffM * (0.65 + Math.random() * 0.42);
              const beamOff = side * spec.beamM * (0.16 + Math.random() * 0.24);
              const invR = 1.0 / PLANET_RADIUS;
              p.dir = normalize3({
                x: h.dir.x + (fwdX * along + stbdX * beamOff) * invR,
                y: h.dir.y + (fwdY * along + stbdY * beamOff) * invR,
                z: h.dir.z + (fwdZ * along + stbdZ * beamOff) * invR,
              });
              p.alt = h.alt + 0.15 + Math.random() * 0.35;
              const burst = 1.6 + bowSpeedStr * 2.2 + bowSlamStr * 4.2;
              const latSpd = side * (1.2 + Math.random() * 2.2) * (0.6 + bowSlamStr * 0.9);
              const fwdSpd = h.speedThroughWaterKnots * 0.5144 * 0.35;
              p.vx = fwdX * fwdSpd + stbdX * latSpd + bowWind.vel3D.x * 0.55;
              p.vy = burst * (0.55 + Math.random() * 0.75);
              p.vz = fwdZ * fwdSpd + stbdZ * latSpd + bowWind.vel3D.z * 0.55;
              p.life = 0;
              p.maxLife = 0.45 + Math.random() * 0.65 + bowSlamStr * 0.35;
            } else {
              p.alt = -80;
            }
          } else {
            p.vy -= 9.2 * safeDt;
            p.alt += p.vy * safeDt;
            const R = PLANET_RADIUS + Math.max(-2, p.alt);
            const drag = Math.max(0, 1.0 - safeDt * 1.4);
            p.vx = p.vx * drag + bowWind.vel3D.x * (1.0 - drag) * 0.65;
            p.vz = p.vz * drag + bowWind.vel3D.z * (1.0 - drag) * 0.65;
            p.dir = normalize3({
              x: p.dir.x * R + p.vx * safeDt,
              y: p.dir.y * R + (bowWind.vel3D.y * 0.4) * safeDt,
              z: p.dir.z * R + p.vz * safeDt,
            });
          }
          const R = PLANET_RADIUS + p.alt;
          bsArr[i * 3 + 0] = p.dir.x * R;
          bsArr[i * 3 + 1] = p.dir.y * R;
          bsArr[i * 3 + 2] = p.dir.z * R;
        }
        bsAttr.needsUpdate = true;
      }

      // --- 8. Dynamic 3D Slanted Rain Streaks & Swirling Snow Squalls (Temperature-Gated!) ---
      const localWx = simInst.sampleLocalWeatherAtDir(simInst.focusDir);
      const precipStr = clamp((localWx.precipitation - 0.25) / 0.62, 0, 1);
      const snowFrac = localWx.snowFraction;
      const rainStr = precipStr * (1.0 - snowFrac);
      const snowStr = precipStr * snowFrac;

      const baseR = PLANET_RADIUS + Math.max(2.0, camAlt - 18.0);
      const cx = simInst.focusDir.x * baseR;
      const cy = simInst.focusDir.y * baseR;
      const cz = simInst.focusDir.z * baseR;

      rainLines.visible = rainStr > 0.02 && camAlt < 140;
      if (rainLines.visible) {
        rainMat.opacity = rainStr * (0.20 + 0.36 * atmo.daylight);
        const rAttr = rainGeo.getAttribute('position') as THREE.BufferAttribute;
        const rArr = rAttr.array as Float32Array;
        const fallSpeed = 19.0 + rainStr * 8.0;
        const wE = localWind.vx * 0.42;
        const wN = -localWind.vz * 0.42;
        const streakLenT = 0.065;

        for (let i = 0; i < RAIN_COUNT; i++) {
          let lx = rainOffsets[i * 3 + 0] + wE * safeDt;
          let ly = rainOffsets[i * 3 + 1] - fallSpeed * safeDt;
          let lz = rainOffsets[i * 3 + 2] + wN * safeDt;

          if (ly < -18) {
            ly = 34 + Math.random() * 14;
            lx = (Math.random() - 0.5) * 90;
            lz = (Math.random() - 0.5) * 90;
          }
          if (lx > 45) lx -= 90;
          if (lx < -45) lx += 90;
          if (lz > 45) lz -= 90;
          if (lz < -45) lz += 90;

          rainOffsets[i * 3 + 0] = lx;
          rainOffsets[i * 3 + 1] = ly;
          rainOffsets[i * 3 + 2] = lz;

          const px = cx + focusFrame.east.x * lx + focusFrame.up.x * ly + focusFrame.north.x * lz;
          const py = cy + focusFrame.east.y * lx + focusFrame.up.y * ly + focusFrame.north.y * lz;
          const pz = cz + focusFrame.east.z * lx + focusFrame.up.z * ly + focusFrame.north.z * lz;

          const tailX = px - (focusFrame.east.x * wE - focusFrame.up.x * fallSpeed + focusFrame.north.x * wN) * streakLenT;
          const tailY = py - (focusFrame.east.y * wE - focusFrame.up.y * fallSpeed + focusFrame.north.y * wN) * streakLenT;
          const tailZ = pz - (focusFrame.east.z * wE - focusFrame.up.z * fallSpeed + focusFrame.north.z * wN) * streakLenT;

          const bi = i * 6;
          rArr[bi + 0] = px;
          rArr[bi + 1] = py;
          rArr[bi + 2] = pz;
          rArr[bi + 3] = tailX;
          rArr[bi + 4] = tailY;
          rArr[bi + 5] = tailZ;
        }
        rAttr.needsUpdate = true;
      }

      snowPoints.visible = snowStr > 0.02 && camAlt < 145;
      if (snowPoints.visible) {
        snowMat.opacity = snowStr * (0.48 + 0.42 * atmo.daylight);
        const snAttr = snowGeo.getAttribute('position') as THREE.BufferAttribute;
        const snArr = snAttr.array as Float32Array;
        const snowFall = 3.2 + snowStr * 1.8;
        const wE = localWind.vx * 0.55;
        const wN = -localWind.vz * 0.55;
        const t = simInst.simTimeSec;

        for (let i = 0; i < SNOW_COUNT; i++) {
          const flutterE = Math.sin(t * 2.1 + i * 1.7) * 1.6;
          const flutterN = Math.cos(t * 1.8 + i * 2.3) * 1.6;
          let lx = snowOffsets[i * 3 + 0] + (wE + flutterE) * safeDt;
          let ly = snowOffsets[i * 3 + 1] - snowFall * safeDt;
          let lz = snowOffsets[i * 3 + 2] + (wN + flutterN) * safeDt;

          if (ly < -18) {
            ly = 34 + Math.random() * 14;
            lx = (Math.random() - 0.5) * 90;
            lz = (Math.random() - 0.5) * 90;
          }
          if (lx > 45) lx -= 90;
          if (lx < -45) lx += 90;
          if (lz > 45) lz -= 90;
          if (lz < -45) lz += 90;

          snowOffsets[i * 3 + 0] = lx;
          snowOffsets[i * 3 + 1] = ly;
          snowOffsets[i * 3 + 2] = lz;

          snArr[i * 3 + 0] = cx + focusFrame.east.x * lx + focusFrame.up.x * ly + focusFrame.north.x * lz;
          snArr[i * 3 + 1] = cy + focusFrame.east.y * lx + focusFrame.up.y * ly + focusFrame.north.y * lz;
          snArr[i * 3 + 2] = cz + focusFrame.east.z * lx + focusFrame.up.z * ly + focusFrame.north.z * lz;
        }
        snAttr.needsUpdate = true;
      }

      // --- 10. 3D Forked Cloud-to-Sea Lightning Bolts ---
      const activeBolts = simInst.lightning.activeBolts;
      let segCount = 0;
      let peakBoltAlpha = 0;
      const bAttr = boltGeo.getAttribute('position') as THREE.BufferAttribute;
      const bArr = bAttr.array as Float32Array;

      for (let bi = 0; bi < activeBolts.length; bi++) {
        const bolt = activeBolts[bi];
        if (!bolt.isCloudToSea) continue;
        const liveI = simInst.lightning.getBoltLiveIntensity(bolt);
        if (liveI < 0.06) continue;
        peakBoltAlpha = Math.max(peakBoltAlpha, liveI);

        const bf = getTangentFrame(bolt.dir);
        const boltRng = mulberry32(Math.floor(bolt.seed * 100000) + bolt.id * 97);
        const steps = 10;
        let prevX = 0, prevY = 0, prevZ = 0;
        let offE = 0, offN = 0;

        for (let s = 0; s <= steps && segCount < MAX_BOLT_SEGS; s++) {
          const frac = s / steps;
          const alt = bolt.topAltM * (1 - frac) + bolt.baseAltM * frac;
          if (s > 0 && s < steps) {
            offE += (boltRng() - 0.5) * 14.0;
            offN += (boltRng() - 0.5) * 14.0;
          } else if (s === steps) {
            offE *= 0.35;
            offN *= 0.35;
          }
          const R = PLANET_RADIUS + alt;
          const x = bolt.dir.x * R + bf.east.x * offE + bf.north.x * offN;
          const y = bolt.dir.y * R + bf.east.y * offE + bf.north.y * offN;
          const z = bolt.dir.z * R + bf.east.z * offE + bf.north.z * offN;

          if (s > 0) {
            const p = segCount * 6;
            bArr[p + 0] = prevX; bArr[p + 1] = prevY; bArr[p + 2] = prevZ;
            bArr[p + 3] = x;     bArr[p + 4] = y;     bArr[p + 5] = z;
            segCount++;

            // Side branch fork on mid-height segments
            if (s >= 2 && s <= 6 && boltRng() > 0.45 && segCount + 2 < MAX_BOLT_SEGS) {
              const fE = offE + (boltRng() - 0.5) * 24.0;
              const fN = offN + (boltRng() - 0.5) * 24.0;
              const fR = PLANET_RADIUS + Math.max(4, alt - 22 - boltRng() * 18);
              const fx = bolt.dir.x * fR + bf.east.x * fE + bf.north.x * fN;
              const fy = bolt.dir.y * fR + bf.east.y * fE + bf.north.y * fN;
              const fz = bolt.dir.z * fR + bf.east.z * fE + bf.north.z * fN;
              const fp = segCount * 6;
              bArr[fp + 0] = x;  bArr[fp + 1] = y;  bArr[fp + 2] = z;
              bArr[fp + 3] = fx; bArr[fp + 4] = fy; bArr[fp + 5] = fz;
              segCount++;
            }
          }
          prevX = x; prevY = y; prevZ = z;
        }
      }

      boltLines.visible = segCount > 0 && camAlt < 1600;
      if (boltLines.visible) {
        boltMat.opacity = clamp(peakBoltAlpha * 1.15, 0.15, 1.0);
        boltGeo.setDrawRange(0, segCount * 2);
        bAttr.needsUpdate = true;
      }
    },
  };
}
