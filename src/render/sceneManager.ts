import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { createSpaceSkySystem, SpaceSkySystem } from './skyShader';
import { createOceanSystem, OceanSystem } from './oceanShader';
import { createTerrainSystem, TerrainSystem } from './terrainShader';
import { createAtmospherePostPass, AtmospherePostPass } from './atmosphereShell';
import { createFoamAdvectionBuffer, FoamAdvectionBuffer } from './foamBuffer';
import { createRippleWaveBuffer, RippleWaveBuffer } from './rippleBuffer';
import { createOverlaySystem, OverlayFlags, OverlaySystem } from './overlays';
import { createWorldLandmarksSystem, WorldLandmarksSystem } from './worldLandmarks';
import { StormAudioEngine } from './stormAudio';
import { ExposureTintMode, MotionDebugMode, MotionDebugSystem } from './motionDebugPass';
import {
  PerfProfiler,
  QualityPresetId,
  QualitySettings,
  buildPresetSettings,
  loadSavedQualitySettings,
  saveQualitySettings,
} from './perfProfiler';
import { clamp } from '../sim/noise';
import { PLANET_RADIUS, getTangentFrame, normalize3 } from '../sim/planetMath';
import { Vec3 } from '../sim/types';

export type { ExposureTintMode, MotionDebugMode, QualityPresetId, QualitySettings };
export type CameraMode = 'orbit' | 'hull' | 'helm' | 'fly' | 'clouds' | 'stratosphere' | 'planet';
export type InteractionTool = 'look' | 'splash' | 'drifter' | 'probe';

export class SceneManager {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;

  private readonly sim: SeaSimulation;
  private readonly geoTexture: THREE.DataTexture;
  private readonly weatherTexture: THREE.DataTexture;
  private readonly extraWeatherTexture: THREE.DataTexture;
  private readonly cloudDeckTexture: THREE.DataTexture;
  private readonly cloudMetaTexture: THREE.DataTexture;
  private lastWeatherTexVersion = -1;
  private readonly thermalTexture: THREE.DataTexture;
  private lastThermalTexVersion = -1;
  private readonly foamBuffer: FoamAdvectionBuffer;
  private readonly rippleBuffer: RippleWaveBuffer;
  public readonly audio: StormAudioEngine;
  public readonly motionDebug: MotionDebugSystem;
  public readonly perf: PerfProfiler;
  public quality: QualitySettings;
  private qualityListeners: Array<(q: QualitySettings) => void> = [];
  private foamFrameTick = 0;
  private foamAccumDt = 0;
  private pendingSnapshot = false;
  private readonly spaceSky: SpaceSkySystem;
  private readonly ocean: OceanSystem;
  private readonly terrain: TerrainSystem;
  private readonly landmarks: WorldLandmarksSystem;
  private readonly atmospherePass: AtmospherePostPass;
  private readonly overlays: OverlaySystem;

  // Offscreen HDR + Hardware DepthTexture targets (Seabed Pass 1A -> Scene Pass 1B -> Volumetric Pass 2A -> Composite Pass 2B)
  private seabedTarget: THREE.WebGLRenderTarget;
  private seabedDepthTexture: THREE.DepthTexture;
  private sceneTarget: THREE.WebGLRenderTarget;
  private depthTexture: THREE.DepthTexture;
  private volTarget: THREE.WebGLRenderTarget;
  private bufWidth = 1280;
  private bufHeight = 720;
  private seabedBufWidth = 640;
  private seabedBufHeight = 360;
  private cloudBufWidth = 640;
  private cloudBufHeight = 360;

  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly raycaster = new THREE.Raycaster();
  private readonly planetSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), PLANET_RADIUS);

  public cameraMode: CameraMode = 'orbit';
  public activeTool: InteractionTool = 'look';
  public overlayFlags: OverlayFlags = {
    showBuoy: true,
    showTestHull: true,
    showWindStreams: false,
    showCurrentGrid: false,
  };

  public yawRad = (205 * Math.PI) / 180;
  public pitchRad = 0.20;
  public orbitDistance = 42.0;
  public targetOrbitDistance = 42.0;

  // Smart Sailboat Chase & 1st-Person Cockpit Helm camera state
  public hullOrbitRelYawRad = 0.54; // 3/4 stern-quarter angle relative to yacht heading
  public helmLookYawRad = 0.0;      // Free-look yaw inside cockpit (0 = straight over bow)
  public helmLookPitchRad = 0.04;   // Slight upward bias to view sails & horizon
  private helmFovDeg = 64.0;
  private smoothedHullHeadingRad = (325 * Math.PI) / 180;
  private hullHeadingInit = false;

  // True 3D Spherical Free-Flight state (pole-free parallel transport + 3D look-vector movement!)
  private flyPos = new THREE.Vector3(0, 0, PLANET_RADIUS + 90);
  private flyVel = new THREE.Vector3();
  private flyQuat = new THREE.Quaternion();
  private flyPrevUp = new THREE.Vector3(0, 1, 0);
  private flySpeedMult = 1.0;

  public planetOrbitLon = 0.0;
  public planetOrbitLat = 0.46;
  public planetOrbitDist = 6600.0;
  public targetPlanetOrbitDist = 6600.0;

  private cloudSpinRad = 0;

  private isDragging = false;
  private pointerMovedDist = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private readonly keys = new Set<string>();

  constructor(canvas: HTMLCanvasElement, sim: SeaSimulation) {
    this.sim = sim;
    this.flyPos.set(sim.focusDir.x, sim.focusDir.y, sim.focusDir.z).multiplyScalar(PLANET_RADIUS + 90);
    this.flyPrevUp.set(sim.focusDir.x, sim.focusDir.y, sim.focusDir.z).normalize();

    this.quality = loadSavedQualitySettings();

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: false, // DepthTexture post-pass resolves clean full-DPR image
      powerPreference: 'high-performance',
    });
    const renderScale = this.quality.renderScale;
    this.renderer.setPixelRatio(renderScale);
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.info.autoReset = false;

    const bufW = Math.max(1, Math.floor(window.innerWidth * renderScale));
    const bufH = Math.max(1, Math.floor(window.innerHeight * renderScale));
    this.bufWidth = bufW;
    this.bufHeight = bufH;

    const sbW = Math.max(1, Math.floor(bufW * this.quality.seabedResScale));
    const sbH = Math.max(1, Math.floor(bufH * this.quality.seabedResScale));
    this.seabedBufWidth = sbW;
    this.seabedBufHeight = sbH;

    const clW = Math.max(1, Math.floor(bufW * this.quality.cloudResScale));
    const clH = Math.max(1, Math.floor(bufH * this.quality.cloudResScale));
    this.cloudBufWidth = clW;
    this.cloudBufHeight = clH;

    this.seabedDepthTexture = new THREE.DepthTexture(sbW, sbH, THREE.UnsignedIntType);
    this.seabedTarget = new THREE.WebGLRenderTarget(sbW, sbH, {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      depthTexture: this.seabedDepthTexture,
    });

    this.depthTexture = new THREE.DepthTexture(bufW, bufH, THREE.UnsignedIntType);
    this.sceneTarget = new THREE.WebGLRenderTarget(bufW, bufH, {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      depthTexture: this.depthTexture,
    });

    this.volTarget = new THREE.WebGLRenderTarget(clW, clH, {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
    });

    this.perf = new PerfProfiler(this.renderer);
    this.perf.setBufferSizes(bufW, bufH, clW, clH, sbW, sbH);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(56, window.innerWidth / window.innerHeight, 0.35, 36000);

    const g = sim.geography;
    const supportsFloatLinear = !!this.renderer.extensions.get('OES_texture_float_linear');
    this.geoTexture = new THREE.DataTexture(
      g.gpuData,
      g.width,
      g.height,
      THREE.RGBAFormat,
      THREE.FloatType
    );
    this.geoTexture.minFilter = supportsFloatLinear ? THREE.LinearFilter : THREE.NearestFilter;
    this.geoTexture.magFilter = supportsFloatLinear ? THREE.LinearFilter : THREE.NearestFilter;
    this.geoTexture.wrapS = THREE.RepeatWrapping;
    this.geoTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.geoTexture.flipY = false;
    this.geoTexture.needsUpdate = true;

    const p = sim.pressure;
    this.weatherTexture = new THREE.DataTexture(
      p.weatherData,
      p.texWidth,
      p.texHeight,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.weatherTexture.minFilter = THREE.LinearFilter;
    this.weatherTexture.magFilter = THREE.LinearFilter;
    this.weatherTexture.wrapS = THREE.RepeatWrapping;
    this.weatherTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.weatherTexture.flipY = false;
    this.weatherTexture.needsUpdate = true;
    this.lastWeatherTexVersion = p.weatherTexVersion;

    this.extraWeatherTexture = new THREE.DataTexture(
      p.extraWeatherData,
      p.texWidth,
      p.texHeight,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.extraWeatherTexture.minFilter = THREE.LinearFilter;
    this.extraWeatherTexture.magFilter = THREE.LinearFilter;
    this.extraWeatherTexture.wrapS = THREE.RepeatWrapping;
    this.extraWeatherTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.extraWeatherTexture.flipY = false;
    this.extraWeatherTexture.needsUpdate = true;

    this.cloudDeckTexture = new THREE.DataTexture(
      p.cloudDeckData,
      p.texWidth,
      p.texHeight,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.cloudDeckTexture.minFilter = THREE.LinearFilter;
    this.cloudDeckTexture.magFilter = THREE.LinearFilter;
    this.cloudDeckTexture.wrapS = THREE.RepeatWrapping;
    this.cloudDeckTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.cloudDeckTexture.flipY = false;
    this.cloudDeckTexture.needsUpdate = true;

    this.cloudMetaTexture = new THREE.DataTexture(
      p.cloudMetaData,
      p.texWidth,
      p.texHeight,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.cloudMetaTexture.minFilter = THREE.LinearFilter;
    this.cloudMetaTexture.magFilter = THREE.LinearFilter;
    this.cloudMetaTexture.wrapS = THREE.RepeatWrapping;
    this.cloudMetaTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.cloudMetaTexture.flipY = false;
    this.cloudMetaTexture.needsUpdate = true;

    this.audio = new StormAudioEngine();

    const th = sim.temperature;
    this.thermalTexture = new THREE.DataTexture(
      th.thermalData,
      th.texWidth,
      th.texHeight,
      THREE.RGBAFormat,
      THREE.UnsignedByteType
    );
    this.thermalTexture.minFilter = THREE.LinearFilter;
    this.thermalTexture.magFilter = THREE.LinearFilter;
    this.thermalTexture.wrapS = THREE.RepeatWrapping;
    this.thermalTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.thermalTexture.flipY = false;
    this.thermalTexture.needsUpdate = true;
    this.lastThermalTexVersion = th.thermalTexVersion;

    this.foamBuffer = createFoamAdvectionBuffer();
    this.rippleBuffer = createRippleWaveBuffer();

    this.sunLight = new THREE.DirectionalLight(0xfff4e0, 2.35);
    this.hemiLight = new THREE.HemisphereLight(0x8ec5f5, 0x243b4d, 1.25);
    this.scene.add(this.sunLight, this.hemiLight);

    this.spaceSky = createSpaceSkySystem();
    this.ocean = createOceanSystem(this.geoTexture, sim);
    this.terrain = createTerrainSystem(this.geoTexture, sim);
    this.landmarks = createWorldLandmarksSystem(sim);
    this.overlays = createOverlaySystem(sim);
    this.atmospherePass = createAtmospherePostPass();
    this.motionDebug = new MotionDebugSystem(bufW, bufH);

    this.scene.add(this.spaceSky.mesh);
    this.scene.add(this.ocean.mesh);
    this.scene.add(this.terrain.group);
    this.scene.add(this.landmarks.group);
    this.scene.add(this.overlays.group);

    this.bindEvents(canvas);
  }

  private raycastPlanetSurface(clientX: number, clientY: number): Vec3 | null {
    const ndc = new THREE.Vector2(
      (clientX / window.innerWidth) * 2 - 1,
      -(clientY / window.innerHeight) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = new THREE.Vector3();
    const ok = this.raycaster.ray.intersectSphere(this.planetSphere, hit);
    if (!ok) return null;
    hit.normalize();
    return { x: hit.x, y: hit.y, z: hit.z };
  }

  private handleWaterClick(clientX: number, clientY: number, shiftKey: boolean): void {
    const hitDir = this.raycastPlanetSurface(clientX, clientY);
    if (!hitDir) return;

    const tool: InteractionTool = shiftKey ? 'splash' : this.activeTool;
    if (tool === 'splash') {
      this.sim.dropSplash(hitDir, 1.25);
    } else if (tool === 'drifter') {
      this.sim.dropDrifter(hitDir);
    } else if (tool === 'probe') {
      this.sim.placeProbe(hitDir);
    }
  }

  public onQualityChange(cb: (q: QualitySettings) => void): void {
    this.qualityListeners.push(cb);
  }

  public applyQualityPreset(preset: Exclude<QualityPresetId, 'custom'>): void {
    this.quality = buildPresetSettings(preset);
    this.applyBufferSizing();
    saveQualitySettings(this.quality);
    for (const cb of this.qualityListeners) cb(this.quality);
  }

  public updateQuality(patch: Partial<QualitySettings>): void {
    const prevRenderScale = this.quality.renderScale;
    const prevCloudScale = this.quality.cloudResScale;
    const prevSeabedScale = this.quality.seabedResScale;
    this.quality = {
      ...this.quality,
      ...patch,
      preset: patch.preset ?? 'custom',
    };
    if (
      this.quality.renderScale !== prevRenderScale ||
      this.quality.cloudResScale !== prevCloudScale ||
      this.quality.seabedResScale !== prevSeabedScale
    ) {
      this.applyBufferSizing();
    }
    saveQualitySettings(this.quality);
    for (const cb of this.qualityListeners) cb(this.quality);
  }

  public applyBufferSizing(): void {
    const scale = clamp(this.quality.renderScale, 0.4, 2.0);
    this.camera.aspect = window.innerWidth / window.innerHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(scale);
    this.renderer.setSize(window.innerWidth, window.innerHeight);

    const bufW = Math.max(1, Math.floor(window.innerWidth * scale));
    const bufH = Math.max(1, Math.floor(window.innerHeight * scale));
    const sbW = Math.max(1, Math.floor(bufW * clamp(this.quality.seabedResScale, 0.25, 1.0)));
    const sbH = Math.max(1, Math.floor(bufH * clamp(this.quality.seabedResScale, 0.25, 1.0)));
    const clW = Math.max(1, Math.floor(bufW * clamp(this.quality.cloudResScale, 0.25, 1.0)));
    const clH = Math.max(1, Math.floor(bufH * clamp(this.quality.cloudResScale, 0.25, 1.0)));

    this.bufWidth = bufW;
    this.bufHeight = bufH;
    this.seabedBufWidth = sbW;
    this.seabedBufHeight = sbH;
    this.cloudBufWidth = clW;
    this.cloudBufHeight = clH;

    this.seabedTarget.setSize(sbW, sbH);
    this.sceneTarget.setSize(bufW, bufH);
    this.volTarget.setSize(clW, clH);
    this.motionDebug.resize(bufW, bufH);
    this.perf.setBufferSizes(bufW, bufH, clW, clH, sbW, sbH);
  }

  private bindEvents(canvas: HTMLCanvasElement): void {
    window.addEventListener('resize', () => {
      this.applyBufferSizing();
    });

    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this.isDragging = true;
      this.pointerMovedDist = 0;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.pointerMovedDist += Math.hypot(dx, dy);
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;

      if (this.cameraMode === 'planet') {
        this.planetOrbitLon -= dx * 0.0052;
        this.planetOrbitLat = clamp(this.planetOrbitLat + dy * 0.0052, -1.48, 1.48);
      } else if (this.cameraMode === 'helm') {
        this.helmLookYawRad = clamp(this.helmLookYawRad - dx * 0.0046, -2.55, 2.55);
        this.helmLookPitchRad = clamp(this.helmLookPitchRad - dy * 0.0042, -0.58, 1.28);
      } else if (this.cameraMode === 'hull') {
        this.hullOrbitRelYawRad += dx * 0.0048;
        this.pitchRad = clamp(this.pitchRad + dy * 0.0042, 0.04, 1.38);
      } else if (this.cameraMode === 'fly' || this.cameraMode === 'clouds' || this.cameraMode === 'stratosphere') {
        // Pole-free 3D free-flight look: yaw around local planet up, pitch around local camera right!
        const localUp = this.flyPos.clone().normalize();
        const qYaw = new THREE.Quaternion().setFromAxisAngle(localUp, -dx * 0.0038);
        this.flyQuat.premultiply(qYaw);

        const localRight = new THREE.Vector3(1, 0, 0).applyQuaternion(this.flyQuat).normalize();
        const curFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.flyQuat).normalize();
        const curPitchSin = curFwd.dot(localUp);
        const pitchDelta = -dy * 0.0038;
        // Clamp vertical look cleanly to [-82°, +82°] so horizon never flips upside-down
        if ((curPitchSin < 0.985 || pitchDelta < 0) && (curPitchSin > -0.985 || pitchDelta > 0)) {
          const qPitch = new THREE.Quaternion().setFromAxisAngle(localRight, pitchDelta);
          this.flyQuat.premultiply(qPitch);
        }
        this.flyQuat.normalize();
      } else {
        this.yawRad += dx * 0.0045;
        this.pitchRad = clamp(this.pitchRad + dy * 0.0042, 0.02, 1.42);
      }
    });

    const endDrag = (e: PointerEvent) => {
      const wasClick = this.isDragging && this.pointerMovedDist < 6;
      this.isDragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
      if (wasClick && (this.activeTool !== 'look' || e.shiftKey)) {
        this.handleWaterClick(e.clientX, e.clientY, e.shiftKey);
      }
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        if (this.cameraMode === 'planet') {
          this.targetPlanetOrbitDist = clamp(this.targetPlanetOrbitDist * factor, PLANET_RADIUS + 420, 15500);
        } else if (this.cameraMode === 'helm') {
          this.helmFovDeg = clamp(this.helmFovDeg * Math.exp(e.deltaY * 0.0005), 44, 78);
        } else if (this.cameraMode === 'hull') {
          this.targetOrbitDistance = clamp(this.targetOrbitDistance * factor, 7.5, 160.0);
        } else if (this.cameraMode === 'fly' || this.cameraMode === 'clouds' || this.cameraMode === 'stratosphere') {
          // Scroll smoothly adjusts cruise throttle in Free Flight (0.25x wave-skim -> 6x orbital jet!)
          this.flySpeedMult = clamp(this.flySpeedMult * Math.exp(-e.deltaY * 0.001), 0.25, 6.0);
        } else {
          this.targetOrbitDistance = clamp(this.targetOrbitDistance * factor, 8.0, 7500.0);
        }
      },
      { passive: false }
    );

    window.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement) return;
      this.keys.add(e.code);

      // Instant sailing hotkeys (reefing, jib furl, auto-trim, helm/chase camera toggle)
      const yc = this.sim.yacht.controls;
      if (e.code === 'Digit1') { yc.mainReef = 0; }
      else if (e.code === 'Digit2') { yc.mainReef = 1; }
      else if (e.code === 'Digit3') { yc.mainReef = 2; }
      else if (e.code === 'Digit4') { yc.mainReef = 3; }
      else if (e.code === 'KeyJ') { yc.jibFurled = !yc.jibFurled; }
      else if (e.code === 'KeyG') { yc.gennakerUp = !yc.gennakerUp; }
      else if (e.code === 'KeyT') { yc.autoTrim = !yc.autoTrim; }
      else if (e.code === 'KeyV') {
        this.setCameraMode(this.cameraMode === 'helm' ? 'hull' : 'helm');
      } else if (e.code === 'F3') {
        e.preventDefault();
        this.perf.visible = !this.perf.visible;
      } else if (e.code === 'F8') {
        e.preventDefault();
        this.motionDebug.setMode(this.motionDebug.mode === 'off' ? 'split' : 'off');
      } else if (e.code === 'F9') {
        e.preventDefault();
        this.requestSnapshotPng();
      } else if (e.code === 'F10') {
        e.preventDefault();
        this.motionDebug.clear();
      }

      if (e.code === 'Space') {
        e.preventDefault();
        const f = getTangentFrame(this.sim.focusDir);
        const sx = Math.sin(this.yawRad);
        const cz = Math.cos(this.yawRad);
        const splashDir = normalize3({
          x: this.sim.focusDir.x + (f.east.x * sx + f.north.x * cz) * (14 / PLANET_RADIUS),
          y: this.sim.focusDir.y + (f.east.y * sx + f.north.y * cz) * (14 / PLANET_RADIUS),
          z: this.sim.focusDir.z + (f.east.z * sx + f.north.z * cz) * (14 / PLANET_RADIUS),
        });
        this.sim.dropSplash(splashDir, 1.3);
      }
    });
    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });
  }

  private orientFlyCameraAt(dir: Vec3, altM: number, pitchDownRad: number): void {
    const u = normalize3(dir);
    const R = PLANET_RADIUS + altM;
    this.flyPos.set(u.x * R, u.y * R, u.z * R);
    this.flyVel.set(0, 0, 0);
    this.flyPrevUp.set(u.x, u.y, u.z);

    const frame = getTangentFrame(u);
    const sh = Math.sin(this.yawRad);
    const ch = Math.cos(this.yawRad);
    const cp = Math.cos(pitchDownRad);
    const sp = Math.sin(pitchDownRad);
    const fwd = new THREE.Vector3(
      (frame.east.x * sh + frame.north.x * ch) * cp - u.x * sp,
      (frame.east.y * sh + frame.north.y * ch) * cp - u.y * sp,
      (frame.east.z * sh + frame.north.z * ch) * cp - u.z * sp
    ).normalize();

    const up = new THREE.Vector3(u.x, u.y, u.z);
    const m = new THREE.Matrix4().lookAt(new THREE.Vector3(0, 0, 0), fwd, up);
    this.flyQuat.setFromRotationMatrix(m);
  }

  public syncAfterTeleport(): void {
    const curAlt = clamp(this.getCameraAltitudeM(), 25, 600);
    this.orientFlyCameraAt(this.sim.focusDir, curAlt, 0.14);
    const ll = this.sim.getFocusLatLon();
    this.planetOrbitLon = (ll.lon * Math.PI) / 180;
    this.planetOrbitLat = (ll.lat * Math.PI) / 180;
    this.motionDebug.clear();
  }

  public requestSnapshotPng(): void {
    this.pendingSnapshot = true;
  }

  public setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
    this.motionDebug.clear();
    if (mode === 'orbit') {
      this.targetOrbitDistance = 42;
      this.pitchRad = 0.20;
    } else if (mode === 'hull') {
      const loa = this.sim.getBoatSpec().loaM;
      this.targetOrbitDistance = clamp(loa * 2.15, 16, 26);
      this.pitchRad = 0.21;
      this.hullOrbitRelYawRad = 0.56;
      this.smoothedHullHeadingRad = this.sim.getYachtState().headingRad;
      this.hullHeadingInit = true;
    } else if (mode === 'helm') {
      this.helmLookYawRad = 0.0;
      this.helmLookPitchRad = 0.05;
      this.helmFovDeg = 64.0;
    } else if (mode === 'fly') {
      // Seamless handoff from exact current camera position & orientation (ZERO snap!)
      this.flyPos.copy(this.camera.position);
      this.flyQuat.copy(this.camera.quaternion);
      this.flyPrevUp.copy(this.camera.position).normalize();
      this.flyVel.set(0, 0, 0);
    } else if (mode === 'clouds') {
      this.orientFlyCameraAt(this.sim.focusDir, 285, 0.10);
    } else if (mode === 'stratosphere') {
      this.orientFlyCameraAt(this.sim.focusDir, 780, 0.42);
    } else if (mode === 'planet') {
      const ll = this.sim.getFocusLatLon();
      this.planetOrbitLon = (ll.lon * Math.PI) / 180;
      this.planetOrbitLat = clamp((ll.lat * Math.PI) / 180, -1.2, 1.2);
      this.targetPlanetOrbitDist = 6600;
    }
  }

  public setCameraYawDeg(deg: number): void {
    this.yawRad = (deg * Math.PI) / 180;
  }

  public getCameraAltitudeM(): number {
    return Math.max(0, this.camera.position.length() - PLANET_RADIUS);
  }

  public getCameraHeadingDeg(): number {
    let deg = ((this.yawRad * 180) / Math.PI) % 360;
    if (deg < 0) deg += 360;
    return deg;
  }

  public render(dt: number): void {
    const safeDt = Math.min(dt, 0.06);
    const wind = this.sim.sampleWindAtDir(this.sim.focusDir, 10.0);
    const simScale = Math.max(0, this.sim.config.timeScale);
    const simVisualDt = simScale > 0 ? safeDt * Math.min(simScale, 16) : 0;

    // Cloud drift cleanly freezes on Pause (0x) and accelerates smoothly with timeScale!
    if (simScale > 0) {
      // Gentle physical cloud drift synced to timeScale (avoids frantic UV-sliding inside storm masks!)
      const cloudBoost = clamp(Math.pow(Math.max(1, simScale), 0.45), 1.0, 14.0);
      const cloudAngVel = (0.00085 + wind.speedMs * 0.00014) * cloudBoost;
      this.cloudSpinRad = (this.cloudSpinRad + cloudAngVel * safeDt) % (Math.PI * 2);
    }

    const isSailingCam = this.cameraMode === 'hull' || this.cameraMode === 'helm';
    const yc = this.sim.yacht.controls;

    let rudder = 0;
    if (this.keys.has('KeyQ') || (isSailingCam && (this.keys.has('KeyA') || this.keys.has('ArrowLeft')))) rudder -= 1;
    if (this.keys.has('KeyE') || (isSailingCam && (this.keys.has('KeyD') || this.keys.has('ArrowRight')))) rudder += 1;
    if (rudder !== 0 && yc.autopilot !== 'off') {
      yc.autopilot = 'off';
    }
    yc.rudderInput = rudder;

    // Manual Sail Sheet Trim hotkeys (W/S mainsheet in sailing cams; [ / ] jib sheet anytime)
    const sheetRate = 0.58 * safeDt;
    if (isSailingCam) {
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) {
        yc.autoTrim = false;
        yc.mainSheet = clamp(yc.mainSheet - sheetRate, 0, 1);
      }
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) {
        yc.autoTrim = false;
        yc.mainSheet = clamp(yc.mainSheet + sheetRate, 0, 1);
      }
    }
    if (this.keys.has('BracketLeft')) {
      yc.autoTrim = false;
      yc.jibSheet = clamp(yc.jibSheet - sheetRate, 0, 1);
    }
    if (this.keys.has('BracketRight')) {
      yc.autoTrim = false;
      yc.jibSheet = clamp(yc.jibSheet + sheetRate, 0, 1);
    }

    const isFlyMode =
      this.cameraMode === 'fly' || this.cameraMode === 'clouds' || this.cameraMode === 'stratosphere';

    if (isFlyMode) {
      // Smooth true 3D Free Flight along camera look direction + local Up climb/dive!
      const curUp = this.flyPos.clone().normalize();
      const curAlt = Math.max(4, this.flyPos.length() - PLANET_RADIUS);
      const baseSpeed = (24 + curAlt * 0.42) * this.flySpeedMult;

      const camFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.flyQuat).normalize();
      const camRight = new THREE.Vector3(1, 0, 0).applyQuaternion(this.flyQuat).normalize();

      const desiredVel = new THREE.Vector3();
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) desiredVel.add(camFwd);
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) desiredVel.sub(camFwd);
      if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) desiredVel.add(camRight);
      if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) desiredVel.sub(camRight);
      if (this.keys.has('KeyR') || this.keys.has('ShiftLeft') || this.keys.has('ShiftRight')) desiredVel.add(curUp);
      if (this.keys.has('KeyF') || this.keys.has('ControlLeft')) desiredVel.sub(curUp);

      if (desiredVel.lengthSq() > 0.001) {
        desiredVel.normalize().multiplyScalar(baseSpeed);
      }

      // Smooth aerodynamic flight inertia
      const velLerp = 1 - Math.exp(-safeDt * 6.5);
      this.flyVel.lerp(desiredVel, velLerp);
      this.flyPos.addScaledVector(this.flyVel, safeDt);

      // Clamp gracefully between surface/terrain floor and orbital ceiling
      const newUp = this.flyPos.clone().normalize();
      const geo = this.sim.sampleGeographyAtDir({ x: newUp.x, y: newUp.y, z: newUp.z });
      const minR = PLANET_RADIUS + (geo.isLand ? geo.elevation + 6.0 : 4.0);
      const maxR = PLANET_RADIUS + 8500.0;
      const rLen = this.flyPos.length();
      if (rLen < minR) this.flyPos.copy(newUp).multiplyScalar(minR);
      else if (rLen > maxR) this.flyPos.copy(newUp).multiplyScalar(maxR);

      // Parallel-transport camera orientation along the sphere's curvature so horizon stays level with ZERO pole flip!
      const transportQ = new THREE.Quaternion().setFromUnitVectors(this.flyPrevUp, newUp);
      this.flyQuat.premultiply(transportQ).normalize();
      this.flyPrevUp.copy(newUp);

      // Gently re-level roll relative to local planet up (keeps flight crisp & horizon flat)
      const fwdAfter = new THREE.Vector3(0, 0, -1).applyQuaternion(this.flyQuat).normalize();
      if (Math.abs(fwdAfter.dot(newUp)) < 0.99) {
        const levelM = new THREE.Matrix4().lookAt(new THREE.Vector3(0, 0, 0), fwdAfter, newUp);
        const levelQ = new THREE.Quaternion().setFromRotationMatrix(levelM);
        this.flyQuat.slerp(levelQ, Math.min(1, safeDt * 12.0));
      }

      this.sim.setFocusDir({ x: newUp.x, y: newUp.y, z: newUp.z });
      this.camera.position.copy(this.flyPos);
      this.camera.quaternion.copy(this.flyQuat);
    } else {
      // Orbit / Hull / Planet keyboard movement
      if (this.keys.size > 0) {
        const alt = Math.max(8, this.getCameraAltitudeM());
        const moveSpeed = (28 + alt * 0.45) * safeDt;

        if (this.keys.has('KeyR') || this.keys.has('ShiftLeft') || this.keys.has('ShiftRight')) {
          if (this.cameraMode === 'orbit') this.targetOrbitDistance = clamp(this.targetOrbitDistance * (1 + 1.35 * safeDt), 8, 7500);
          else if (this.cameraMode === 'planet') this.targetPlanetOrbitDist = clamp(this.targetPlanetOrbitDist * (1 + 1.1 * safeDt), PLANET_RADIUS + 420, 15500);
        }
        if (this.keys.has('KeyF') || this.keys.has('ControlLeft')) {
          if (this.cameraMode === 'orbit') this.targetOrbitDistance = clamp(this.targetOrbitDistance / (1 + 1.35 * safeDt), 8, 7500);
          else if (this.cameraMode === 'planet') this.targetPlanetOrbitDist = clamp(this.targetPlanetOrbitDist / (1 + 1.1 * safeDt), PLANET_RADIUS + 420, 15500);
        }

        if (this.cameraMode !== 'planet' && this.cameraMode !== 'hull' && this.cameraMode !== 'helm') {
          const baseDir = this.sim.focusDir;
          const frame = getTangentFrame(baseDir);
          const sh = Math.sin(this.yawRad);
          const ch = Math.cos(this.yawRad);
          const fwd = { x: frame.east.x * sh + frame.north.x * ch, y: frame.east.y * sh + frame.north.y * ch, z: frame.east.z * sh + frame.north.z * ch };
          const rgt = { x: frame.east.x * ch - frame.north.x * sh, y: frame.east.y * ch - frame.north.y * sh, z: frame.east.z * ch - frame.north.z * sh };

          let mx = 0, my = 0, mz = 0;
          if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) { mx += fwd.x; my += fwd.y; mz += fwd.z; }
          if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) { mx -= fwd.x; my -= fwd.y; mz -= fwd.z; }
          if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) { mx += rgt.x; my += rgt.y; mz += rgt.z; }
          if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) { mx -= rgt.x; my -= rgt.y; mz -= rgt.z; }

          const mLen = Math.hypot(mx, my, mz);
          if (mLen > 0.01) {
            const angStep = moveSpeed / PLANET_RADIUS;
            this.sim.setFocusDir(normalize3({
              x: baseDir.x + (mx / mLen) * angStep,
              y: baseDir.y + (my / mLen) * angStep,
              z: baseDir.z + (mz / mLen) * angStep,
            }));
          }
        }
      }

      const damp = 1 - Math.exp(-safeDt * 6.0);
      this.orbitDistance += (this.targetOrbitDistance - this.orbitDistance) * damp;
      this.planetOrbitDist += (this.targetPlanetOrbitDist - this.planetOrbitDist) * damp;

      if (this.cameraMode === 'planet') {
        const cosLat = Math.cos(this.planetOrbitLat);
        const u = normalize3({
          x: cosLat * Math.sin(this.planetOrbitLon),
          y: Math.sin(this.planetOrbitLat),
          z: cosLat * Math.cos(this.planetOrbitLon),
        });
        this.camera.position.set(u.x * this.planetOrbitDist, u.y * this.planetOrbitDist, u.z * this.planetOrbitDist);
        this.camera.up.set(0, 1, 0);
        this.camera.lookAt(0, 0, 0);
        this.sim.setFocusDir(u);
      } else if (this.cameraMode === 'helm') {
        // 1st-Person Cockpit Helm Camera with horizon-damped human head stabilization + free look!
        const h = this.sim.getYachtState();
        this.sim.setFocusDir(h.dir);
        const u = h.dir;
        const frame = getTangentFrame(u);

        // Exact boat world transform (matches overlays.ts) so cockpit eye has zero 1-frame lag
        const basisM = new THREE.Matrix4().makeBasis(
          new THREE.Vector3(frame.east.x, frame.east.y, frame.east.z),
          new THREE.Vector3(frame.up.x, frame.up.y, frame.up.z),
          new THREE.Vector3(frame.south.x, frame.south.y, frame.south.z)
        );
        const qBasis = new THREE.Quaternion().setFromRotationMatrix(basisM);
        const qBoatLocal = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(h.pitch, -h.headingRad, -h.roll, 'YXZ')
        );
        const qBoatWorld = qBasis.clone().multiply(qBoatLocal);

        const rHull = PLANET_RADIUS + h.alt;
        const boatPos = new THREE.Vector3(u.x * rHull, u.y * rHull, u.z * rHull);
        const eyeLocal = this.overlays.sailboatVisual.getHelmEyeLocal().clone();
        const eyeWorld = eyeLocal.applyQuaternion(qBoatWorld).add(boatPos);

        // Horizon-stabilized cockpit orientation: feel ~36% of boat heel & ~38% of pitch while eyes stay level with horizon
        const qHeadStab = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(h.pitch * 0.38, -h.headingRad, -h.roll * 0.36, 'YXZ')
        );
        const qFreeLook = new THREE.Quaternion().setFromEuler(
          new THREE.Euler(this.helmLookPitchRad, this.helmLookYawRad, 0, 'YXZ')
        );
        const qCam = qBasis.multiply(qHeadStab).multiply(qFreeLook);

        this.camera.position.copy(eyeWorld);
        this.camera.quaternion.copy(qCam);
        this.yawRad = h.headingRad - this.helmLookYawRad;
      } else {
        let anchorDir = this.sim.focusDir;
        let anchorAlt = 1.2;
        let effectiveYaw = this.yawRad;

        if (this.cameraMode === 'hull') {
          const h = this.sim.getYachtState();
          const spec = this.sim.getBoatSpec();
          anchorDir = h.dir;
          anchorAlt = h.alt + spec.freeboardM + 1.45;
          this.sim.setFocusDir(h.dir);

          if (!this.hullHeadingInit) {
            this.smoothedHullHeadingRad = h.headingRad;
            this.hullHeadingInit = true;
          } else {
            let dh = (h.headingRad - this.smoothedHullHeadingRad + Math.PI * 3) % (Math.PI * 2) - Math.PI;
            this.smoothedHullHeadingRad += dh * (1 - Math.exp(-safeDt * 2.6));
          }
          effectiveYaw = this.smoothedHullHeadingRad + this.hullOrbitRelYawRad;
          this.yawRad = effectiveYaw;
        }

        const u = anchorDir;
        const frame = getTangentFrame(u);
        const R0 = PLANET_RADIUS + anchorAlt;
        const tx = u.x * R0;
        const ty = u.y * R0;
        const tz = u.z * R0;

        const sh = Math.sin(effectiveYaw);
        const ch = Math.cos(effectiveYaw);
        const cp = Math.cos(this.pitchRad);
        const sp = Math.sin(this.pitchRad);
        const fwdX = frame.east.x * sh + frame.north.x * ch;
        const fwdY = frame.east.y * sh + frame.north.y * ch;
        const fwdZ = frame.east.z * sh + frame.north.z * ch;

        const dist = this.orbitDistance;
        const cx = tx - fwdX * cp * dist + u.x * sp * dist;
        const cy = ty - fwdY * cp * dist + u.y * sp * dist;
        const cz = tz - fwdZ * cp * dist + u.z * sp * dist;

        const cLen = Math.hypot(cx, cy, cz);
        const minR = PLANET_RADIUS + Math.max(2.6, this.sim.ocean.seaLevelM + 2.8);
        const scale = cLen < minR ? minR / cLen : 1.0;

        this.camera.position.set(cx * scale, cy * scale, cz * scale);
        const camUp = normalize3({ x: cx, y: cy, z: cz });
        this.camera.up.set(camUp.x, camUp.y, camUp.z);
        this.camera.lookAt(tx, ty, tz);
      }
    }

    const camAlt = this.getCameraAltitudeM();
    const desiredFov = this.cameraMode === 'helm' ? this.helmFovDeg : 56;
    const desiredNear = this.cameraMode === 'helm' ? 0.16 : clamp(camAlt * 0.014, 0.35, 55.0);
    const desiredFar = clamp(camAlt * 4.0 + 22000, 22000, 48000);
    if (
      Math.abs(this.camera.fov - desiredFov) > 0.1 ||
      Math.abs(this.camera.near - desiredNear) / this.camera.near > 0.08 ||
      Math.abs(this.camera.far - desiredFar) / this.camera.far > 0.08
    ) {
      this.camera.fov = desiredFov;
      this.camera.near = desiredNear;
      this.camera.far = desiredFar;
      this.camera.updateProjectionMatrix();
    }
    this.camera.updateMatrixWorld();

    const atmo = this.sim.getAtmosphere();
    const useMoon = atmo.daylight < 0.08;
    const keyDir = useMoon ? atmo.moonDir : atmo.sunDir;
    this.sunLight.position.set(keyDir.x * 6000, keyDir.y * 6000, keyDir.z * 6000);
    if (useMoon) {
      this.sunLight.color.setRGB(0.65, 0.78, 1.0);
      this.sunLight.intensity = 0.72;
    } else {
      this.sunLight.color.setRGB(
        clamp(atmo.sunColor.x * 0.5, 0.2, 1),
        clamp(atmo.sunColor.y * 0.5, 0.2, 1),
        clamp(atmo.sunColor.z * 0.5, 0.2, 1)
      );
      this.sunLight.intensity = 1.8 * atmo.daylight + 0.45 * atmo.twilight;
    }
    this.hemiLight.color.setRGB(
      clamp(atmo.ambientSkyColor.x, 0.05, 1),
      clamp(atmo.ambientSkyColor.y, 0.07, 1),
      clamp(atmo.ambientSkyColor.z, 0.12, 1)
    );
    this.hemiLight.groundColor.setRGB(
      atmo.ambientGroundColor.x,
      atmo.ambientGroundColor.y,
      atmo.ambientGroundColor.z
    );

    const orbitExp = clamp(camAlt / 2600, 0, 1);
    this.renderer.toneMappingExposure = 0.98 + (1.0 - atmo.daylight) * 0.28 * (1 - orbitExp);

    if (this.sim.pressure.weatherTexVersion !== this.lastWeatherTexVersion) {
      this.weatherTexture.needsUpdate = true;
      this.extraWeatherTexture.needsUpdate = true;
      this.cloudDeckTexture.needsUpdate = true;
      this.cloudMetaTexture.needsUpdate = true;
      this.lastWeatherTexVersion = this.sim.pressure.weatherTexVersion;
    }
    if (this.sim.temperature.thermalTexVersion !== this.lastThermalTexVersion) {
      this.thermalTexture.needsUpdate = true;
      this.lastThermalTexVersion = this.sim.temperature.thermalTexVersion;
    }

    // Step 2D Wave-Equation Interactive Ripple Buffer (wave-wave interference + shoreline/hull reflections!)
    if (camAlt < 750) {
      this.rippleBuffer.update(this.renderer, this.sim, this.geoTexture, simVisualDt);
    }

    // Step persistent Ping-Pong GPU Foam & Wake Advection Buffer (freezes on Pause, scales with time!)
    this.foamAccumDt += simVisualDt;
    this.foamFrameTick++;
    const foamStepDue = this.quality.enableFoamPass && this.foamFrameTick >= Math.max(1, this.quality.foamInterval);
    if (foamStepDue) {
      this.perf.beginGpuPass('foam');
      this.foamBuffer.update(
        this.renderer,
        this.sim,
        this.foamAccumDt,
        this.rippleBuffer.getTexture(),
        this.rippleBuffer.worldSpanM
      );
      this.perf.endGpuPass('foam');
      this.foamAccumDt = 0;
      this.foamFrameTick = 0;
    } else {
      this.perf.recordZeroPass('foam');
    }

    this.spaceSky.update(atmo);
    this.terrain.update(this.sim, this.weatherTexture, this.cloudSpinRad);
    this.landmarks.update(this.sim, simVisualDt, camAlt);
    this.overlays.update(this.sim, simVisualDt, this.overlayFlags, camAlt);

    // Optional procedural Web Audio storm/wind/surf/thunder + 6-DOF sailing soundscape
    const focusWxAudio = this.sim.sampleLocalWeatherAtDir(this.sim.focusDir);
    const thunderCues = this.sim.lightning.drainThunderCues();
    const ystAudio = this.sim.getYachtState();
    const yDistM = this.camera.position.distanceTo(
      new THREE.Vector3(
        ystAudio.dir.x * (PLANET_RADIUS + ystAudio.alt),
        ystAudio.dir.y * (PLANET_RADIUS + ystAudio.alt),
        ystAudio.dir.z * (PLANET_RADIUS + ystAudio.alt)
      )
    );
    const yachtProximity =
      this.cameraMode === 'helm' ? 1.0 : clamp(1.0 - (yDistM - 10.0) / 55.0, 0, 1);
    const maxLuff = Math.max(
      ystAudio.mainReef < 3 ? ystAudio.mainLuff : 0,
      !ystAudio.jibFurled ? ystAudio.jibLuff : 0,
      ystAudio.gennakerUp ? ystAudio.gennakerLuff : 0
    );
    this.audio.update(
      wind.speedKnots,
      this.sim.getSeaSummary().significantWaveHeightM,
      focusWxAudio.precipitation,
      focusWxAudio.snowFraction,
      camAlt,
      this.sim.config.timeScale,
      thunderCues,
      {
        speedKnots: ystAudio.speedThroughWaterKnots,
        awsKnots: ystAudio.awsKnots,
        luff: maxLuff,
        isSurfing: ystAudio.isSurfing,
        slamIntensity: ystAudio.slamIntensity,
        proximity: yachtProximity,
      }
    );

    // Pass 1A: Render terrain, shallow seabed AND 3D coastal landmarks/seawalls/piers into seabedTarget
    // so oceanShader gets millimeter-accurate water thickness for refraction, caustics & zero-clip contact foam!
    // Threshold (680m) strictly covers oceanShader's seabed sampling cutoff (640m) to avoid stale frozen frames.
    const runSeabed = this.quality.enableSeabedPass && camAlt < 680;
    if (runSeabed) {
      this.perf.beginGpuPass('seabed');
      this.ocean.mesh.visible = false;
      this.overlays.group.visible = false;
      this.renderer.setRenderTarget(this.seabedTarget);
      this.renderer.render(this.scene, this.camera);
      this.ocean.mesh.visible = true;
      this.overlays.group.visible = true;
      this.perf.endGpuPass('seabed');
    } else {
      this.perf.recordZeroPass('seabed');
    }

    this.ocean.update(
      this.sim,
      this.camera,
      this.weatherTexture,
      this.extraWeatherTexture,
      this.thermalTexture,
      this.foamBuffer.getTexture(),
      this.foamBuffer.worldSpanM,
      this.rippleBuffer.getTexture(),
      this.rippleBuffer.worldSpanM,
      this.seabedTarget.texture,
      this.seabedDepthTexture,
      this.bufWidth,
      this.bufHeight,
      this.cloudSpinRad,
      simVisualDt,
      runSeabed,
      this.quality.enableOceanCaustics
    );

    // Pass 1B: Render space, planet terrain, spherical ocean, landmarks, sailboat & buoys into HDR + DepthTexture
    this.perf.beginGpuPass('scene');
    this.renderer.setRenderTarget(this.sceneTarget);
    this.renderer.render(this.scene, this.camera);
    this.perf.endGpuPass('scene');

    // Pass 2: Depth-tested Rayleigh atmosphere + 3D volumetric 3-deck WMO clouds + lightning + fog!
    // When cloudResScale < 1, raymarch at lower resolution into volTarget and depth-aware upsample onto full-res scene!
    const useSplitVolumetric = this.quality.cloudResScale < 0.99;
    this.atmospherePass.update(
      this.sim,
      this.camera,
      this.sceneTarget.texture,
      this.depthTexture,
      this.weatherTexture,
      this.extraWeatherTexture,
      this.thermalTexture,
      this.cloudDeckTexture,
      this.cloudMetaTexture,
      this.cloudSpinRad,
      this.quality,
      useSplitVolumetric
    );

    const finalTarget = this.motionDebug.isActive() ? this.motionDebug.liveFrameTarget : null;
    if (useSplitVolumetric) {
      this.perf.beginGpuPass('atmo');
      this.renderer.setRenderTarget(this.volTarget);
      this.renderer.render(this.atmospherePass.scene, this.atmospherePass.camera);
      this.perf.endGpuPass('atmo');

      this.perf.beginGpuPass('composite');
      this.atmospherePass.updateComposite(
        this.sceneTarget.texture,
        this.depthTexture,
        this.volTarget.texture,
        this.cloudBufWidth,
        this.cloudBufHeight
      );
      this.renderer.setRenderTarget(finalTarget);
      this.renderer.render(this.atmospherePass.compositeScene, this.atmospherePass.compositeCamera);
      this.perf.endGpuPass('composite');
    } else {
      this.perf.beginGpuPass('atmo');
      this.renderer.setRenderTarget(finalTarget);
      this.renderer.render(this.atmospherePass.scene, this.atmospherePass.camera);
      this.perf.endGpuPass('atmo');
      this.perf.recordZeroPass('composite');
    }

    if (this.motionDebug.isActive()) {
      this.motionDebug.renderComposite(
        this.renderer,
        this.sim,
        this.camera,
        safeDt,
        simVisualDt,
        camAlt
      );
    }

    if (this.pendingSnapshot) {
      this.pendingSnapshot = false;
      try {
        const dataUrl = this.renderer.domElement.toDataURL('image/png');
        const link = document.createElement('a');
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        link.download = `baltic-motion-${this.motionDebug.mode}-${stamp}.png`;
        link.href = dataUrl;
        link.click();
      } catch {
        // Ignore if browser blocks programmatic download
      }
    }
  }
}
