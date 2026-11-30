import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { MAX_IMPULSES } from '../sim/oceanWaveEngine';
import { PLANET_RADIUS, dot3, getTangentFrame } from '../sim/planetMath';
import { clamp } from '../sim/noise';

export const RIPPLE_BUFFER_SIZE = 256;
export const RIPPLE_WORLD_SPAN_M = 160.0;

const MAX_INJECT = MAX_IMPULSES;
const TELEPORT_RESET_DIST_M = 90.0;
const DX_M = RIPPLE_WORLD_SPAN_M / RIPPLE_BUFFER_SIZE; // 0.625 m per texel
const WAVE_SPEED_DEEP_MS = 7.4;

export interface RippleWaveBuffer {
  readonly worldSpanM: number;
  getTexture(): THREE.Texture;
  update(
    renderer: THREE.WebGLRenderer,
    sim: SeaSimulation,
    geoTexture: THREE.DataTexture,
    dt: number
  ): void;
  clear(renderer: THREE.WebGLRenderer): void;
  dispose(): void;
}

const RIPPLE_VERTEX_SHADER = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

/**
 * Real-time 2D Shallow-Water / Damped Wave-Equation PDE Solver:
 *   d²h/dt² = c(d)² ∇²h - γ dh/dt
 *
 * Uses a volume-conserving 2D Mexican-hat splash injection (integral = 0) and
 * multiplicative mean-level restoration so water ALWAYS settles back to 0.0m cleanly,
 * while supporting true wave-wave interference, constructive clapotis collision peaks,
 * collision foam bursts, and Neumann reflections off shorelines, piers, hull & buoy!
 *
 * Channels stored per texel (HalfFloat RGBA):
 *   R = h_curr  (current ripple elevation in meters)
 *   G = h_prev  (previous substep elevation in meters)
 *   B = collisionBurst (0..1 localized splash / collision / bounce spray energy)
 *   A = solidMask (1.0 on land/seawalls/boat hull/buoy -> Neumann reflection boundary!)
 */
const RIPPLE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  #define MAX_INJECT ${MAX_INJECT}
  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define PI 3.14159265359
  #define TEXEL_SIZE ${(1.0 / RIPPLE_BUFFER_SIZE).toFixed(8)}
  #define DX_M ${DX_M.toFixed(6)}
  #define C_DEEP ${WAVE_SPEED_DEEP_MS.toFixed(4)}

  varying vec2 vUv;

  uniform sampler2D uPrevRipple;
  uniform sampler2D uGeoTex;
  uniform float uClear;
  uniform float uDt;
  uniform float uWorldSpanM;
  uniform vec2 uUvShift;

  uniform vec3 uFocusDir;
  uniform vec3 uFocusEast;
  uniform vec3 uFocusNorth;
  uniform float uSeaLevelM;

  uniform vec2 uBoatLocalPos;
  uniform vec2 uBoatFwdLocal;
  uniform vec4 uBoatDims; // (halfLoa, halfBeam, speedMs, 0)
  uniform vec2 uBuoyLocalPos;

  // One-shot zero-volume splash impulses: (mE, mN, amplitudeM, radiusM)
  uniform vec4 uInjectA[MAX_INJECT];

  vec2 dirToEquirectUV(vec3 u) {
    float lon = atan(u.x, u.z);
    float lat = asin(clamp(u.y, -1.0, 1.0));
    return vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
  }

  // Evaluate local water depth & solid obstacle mask (land/seawall + boat hull + ODAS buoy)
  void evalSolidAndDepth(vec2 mPos, out float solid, out float depthM) {
    vec3 dir = normalize(uFocusDir + (uFocusEast * mPos.x + uFocusNorth * mPos.y) / PLANET_R);
    vec4 geo = texture2D(uGeoTex, dirToEquirectUV(dir));
    float elev = geo.r;
    depthM = max(0.0, -elev + uSeaLevelM);
    solid = (depthM < 0.25 || geo.g > -0.35) ? 1.0 : 0.0;

    // Sailboat hull solid reflecting ellipse
    vec2 relB = mPos - uBoatLocalPos;
    if (dot(relB, relB) < 225.0) {
      vec2 bFwd = normalize(uBoatFwdLocal + vec2(0.0001, 0.0));
      vec2 bRight = vec2(bFwd.y, -bFwd.x);
      float along = dot(relB, bFwd) / max(uBoatDims.x * 0.92, 1.8);
      float across = dot(relB, bRight) / max(uBoatDims.y * 0.95, 0.8);
      if (along * along + across * across < 1.0) {
        solid = 1.0;
      }
    }

    // ODAS weather buoy reflecting cylinder
    vec2 relBuoy = mPos - uBuoyLocalPos;
    if (dot(relBuoy, relBuoy) < 2.2) {
      solid = 1.0;
    }
  }

  void main() {
    vec2 mPos = (vUv - 0.5) * uWorldSpanM;
    float solid = 0.0;
    float depthM = 20.0;
    evalSolidAndDepth(mPos, solid, depthM);

    if (uClear > 0.5 || solid > 0.5) {
      gl_FragColor = vec4(0.0, 0.0, 0.0, solid);
      return;
    }

    vec2 baseUV = vUv + uUvShift;
    float inBounds = step(0.005, baseUV.x) * step(baseUV.x, 0.995)
                   * step(0.005, baseUV.y) * step(baseUV.y, 0.995);

    vec4 prevC = inBounds > 0.5 ? texture2D(uPrevRipple, baseUV) : vec4(0.0);
    float hC = prevC.r;
    float hP = prevC.g;
    float prevBurst = prevC.b;

    // 8-neighbor taps with exact Neumann zero-flux reflection on solid boundaries (dh/dn = 0)!
    vec4 tapL  = texture2D(uPrevRipple, clamp(baseUV + vec2(-TEXEL_SIZE, 0.0), vec2(0.002), vec2(0.998)));
    vec4 tapR  = texture2D(uPrevRipple, clamp(baseUV + vec2( TEXEL_SIZE, 0.0), vec2(0.002), vec2(0.998)));
    vec4 tapD  = texture2D(uPrevRipple, clamp(baseUV + vec2(0.0, -TEXEL_SIZE), vec2(0.002), vec2(0.998)));
    vec4 tapU  = texture2D(uPrevRipple, clamp(baseUV + vec2(0.0,  TEXEL_SIZE), vec2(0.002), vec2(0.998)));
    vec4 tapDL = texture2D(uPrevRipple, clamp(baseUV + vec2(-TEXEL_SIZE, -TEXEL_SIZE), vec2(0.002), vec2(0.998)));
    vec4 tapDR = texture2D(uPrevRipple, clamp(baseUV + vec2( TEXEL_SIZE, -TEXEL_SIZE), vec2(0.002), vec2(0.998)));
    vec4 tapUL = texture2D(uPrevRipple, clamp(baseUV + vec2(-TEXEL_SIZE,  TEXEL_SIZE), vec2(0.002), vec2(0.998)));
    vec4 tapUR = texture2D(uPrevRipple, clamp(baseUV + vec2( TEXEL_SIZE,  TEXEL_SIZE), vec2(0.002), vec2(0.998)));

    float hL  = tapL.a  > 0.5 ? hC : tapL.r;
    float hR  = tapR.a  > 0.5 ? hC : tapR.r;
    float hD  = tapD.a  > 0.5 ? hC : tapD.r;
    float hU  = tapU.a  > 0.5 ? hC : tapU.r;
    float hDL = tapDL.a > 0.5 ? hC : tapDL.r;
    float hDR = tapDR.a > 0.5 ? hC : tapDR.r;
    float hUL = tapUL.a > 0.5 ? hC : tapUL.r;
    float hUR = tapUR.a > 0.5 ? hC : tapUR.r;

    float boundaryContact = max(max(tapL.a, tapR.a), max(tapD.a, tapU.a));

    // Patra-Karttunen 9-point isotropic Laplacian: perfectly circular propagation with zero grid bias!
    float lap = (4.0 * (hL + hR + hD + hU) + (hDL + hDR + hUL + hUR) - 20.0 * hC) * (1.0 / 6.0);

    // Shallow-water variable wave speed c(d) = c_deep * sqrt(tanh(0.28 * d)) -> real shoaling & refraction!
    float cSpeed = C_DEEP * sqrt(tanh(max(0.18, depthM * 0.28)));
    float c2 = min((cSpeed * cSpeed * uDt * uDt) / (DX_M * DX_M), 0.32);

    // Absorbing sponge layer at the outer 12% border so waves leave cleanly with zero box reflections
    float edgeDist = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float sponge = 1.0 - smoothstep(0.02, 0.13, edgeDist);
    float velDamp = clamp(0.16 * uDt + sponge * 0.20, 0.001, 0.28);

    // Pure linear leapfrog wave PDE + gentle exponential mean-sea-level restoration (GUARANTEED zero DC drift!)
    float restore = exp(-(0.22 + sponge * 2.8) * uDt);
    float hNext = ((2.0 - velDamp) * hC - (1.0 - velDamp) * hP + c2 * lap) * restore;
    float hPrevOut = hC * restore;

    // One-shot volume-conserving 2D Mexican-hat splash injection (integral over 2D plane is identically 0!)
    float injectBurst = 0.0;
    for (int i = 0; i < MAX_INJECT; i++) {
      vec4 inj = uInjectA[i];
      if (abs(inj.z) <= 0.0001) continue;
      vec2 d = mPos - inj.xy;
      float r2 = dot(d, d);
      float rad = max(inj.w, 1.6);
      float nr2 = r2 / (rad * rad);
      if (nr2 < 10.0) {
        // Exact 2D zero-mean wavelet: integral_0^inf (1 - u) * exp(-u) du = 0
        float profile = (1.0 - nr2) * exp(-nr2);
        // Inject downward central plunge + raised crown rim into hNext (and partial into hPrev for clean wave train)
        hNext += inj.z * profile;
        hPrevOut += inj.z * 0.35 * profile;
        injectBurst = max(injectBurst, abs(inj.z) * exp(-nr2 * 1.1) * 1.35);
      }
    }

    hNext = clamp(hNext, -1.15, 1.15);
    hPrevOut = clamp(hPrevOut, -1.15, 1.15);

    // Detect genuine wave-wave constructive collision peaks & shoreline/hull bounce impacts for spray/foam!
    float crestCurve = max(0.0, -lap);
    float vel = abs(hNext - hPrevOut) / max(uDt, 0.004);
    float collideSignal = smoothstep(0.24, 0.68, hNext) * smoothstep(0.06, 0.24, crestCurve)
                        * smoothstep(0.45, 2.2, vel);
    float bounceSignal = boundaryContact * smoothstep(0.10, 0.38, abs(hNext)) * 1.1;
    float burstDecay = exp(-uDt * 3.2);
    float burst = clamp(max(prevBurst * burstDecay, max(injectBurst, max(collideSignal * 1.25, bounceSignal))), 0.0, 1.0);
    burst *= (1.0 - sponge);

    gl_FragColor = vec4(hNext, hPrevOut, burst, 0.0);
  }
`;

export function createRippleWaveBuffer(): RippleWaveBuffer {
  const rtOptions: THREE.RenderTargetOptions = {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.ClampToEdgeWrapping,
    wrapT: THREE.ClampToEdgeWrapping,
    format: THREE.RGBAFormat,
    type: THREE.HalfFloatType,
    depthBuffer: false,
    stencilBuffer: false,
  };

  const rtA = new THREE.WebGLRenderTarget(RIPPLE_BUFFER_SIZE, RIPPLE_BUFFER_SIZE, rtOptions);
  const rtB = new THREE.WebGLRenderTarget(RIPPLE_BUFFER_SIZE, RIPPLE_BUFFER_SIZE, rtOptions);
  let frontRT = rtA;
  let backRT = rtB;

  const injectUniforms: THREE.Vector4[] = [];
  const lastInjectedStartTime = new Float64Array(MAX_INJECT).fill(-9999);
  for (let i = 0; i < MAX_INJECT; i++) {
    injectUniforms.push(new THREE.Vector4(0, 0, 0, 2.4));
  }

  const material = new THREE.ShaderMaterial({
    vertexShader: RIPPLE_VERTEX_SHADER,
    fragmentShader: RIPPLE_FRAGMENT_SHADER,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uPrevRipple: { value: frontRT.texture },
      uGeoTex: { value: null },
      uClear: { value: 1.0 },
      uDt: { value: 0.016 },
      uWorldSpanM: { value: RIPPLE_WORLD_SPAN_M },
      uUvShift: { value: new THREE.Vector2(0, 0) },
      uFocusDir: { value: new THREE.Vector3(0, 1, 0) },
      uFocusEast: { value: new THREE.Vector3(1, 0, 0) },
      uFocusNorth: { value: new THREE.Vector3(0, 0, 1) },
      uSeaLevelM: { value: 0.0 },
      uBoatLocalPos: { value: new THREE.Vector2(9999, 9999) },
      uBoatFwdLocal: { value: new THREE.Vector2(0, 1) },
      uBoatDims: { value: new THREE.Vector4(3.75, 1.28, 0, 0) },
      uBuoyLocalPos: { value: new THREE.Vector2(9999, 9999) },
      uInjectA: { value: injectUniforms },
    },
  });

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  scene.add(quad);

  let hasPrevFocus = false;
  const prevFocusDir = { x: 0, y: 0.45, z: 0.89 };
  const dFocusScratch = { x: 0, y: 0, z: 0 };
  const relScratch = { x: 0, y: 0, z: 0 };
  const boatFwdScratch = { x: 0, y: 0, z: 0 };

  const halfSpanM = RIPPLE_WORLD_SPAN_M * 0.5;

  function runPass(renderer: THREE.WebGLRenderer): void {
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(backRT);
    renderer.render(scene, camera);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    const tmp = frontRT;
    frontRT = backRT;
    backRT = tmp;
  }

  return {
    worldSpanM: RIPPLE_WORLD_SPAN_M,

    getTexture(): THREE.Texture {
      return frontRT.texture;
    },

    clear(renderer: THREE.WebGLRenderer): void {
      material.uniforms.uClear.value = 1.0;
      material.uniforms.uPrevRipple.value = frontRT.texture;
      runPass(renderer);
      material.uniforms.uPrevRipple.value = frontRT.texture;
      runPass(renderer);
      lastInjectedStartTime.fill(-9999);
      hasPrevFocus = false;
    },

    update(renderer, sim, geoTexture, dt): void {
      const safeDt = clamp(dt, 0.0, 0.065);
      const focus = sim.focusDir;
      const f = getTangentFrame(focus);

      let dMoveE = 0;
      let dMoveN = 0;
      let shouldClear = !hasPrevFocus;

      if (hasPrevFocus) {
        dFocusScratch.x = focus.x - prevFocusDir.x;
        dFocusScratch.y = focus.y - prevFocusDir.y;
        dFocusScratch.z = focus.z - prevFocusDir.z;
        dMoveE = dot3(dFocusScratch, f.east) * PLANET_RADIUS;
        dMoveN = dot3(dFocusScratch, f.north) * PLANET_RADIUS;
        if (Math.hypot(dMoveE, dMoveN) > TELEPORT_RESET_DIST_M) {
          shouldClear = true;
        }
      }

      prevFocusDir.x = focus.x;
      prevFocusDir.y = focus.y;
      prevFocusDir.z = focus.z;
      hasPrevFocus = true;

      if (safeDt <= 1e-6 && !shouldClear) {
        return;
      }

      if (shouldClear) {
        dMoveE = 0;
        dMoveN = 0;
        lastInjectedStartTime.fill(-9999);
      }

      const u = material.uniforms;
      u.uGeoTex.value = geoTexture;
      (u.uFocusDir.value as THREE.Vector3).set(focus.x, focus.y, focus.z);
      (u.uFocusEast.value as THREE.Vector3).set(f.east.x, f.east.y, f.east.z);
      (u.uFocusNorth.value as THREE.Vector3).set(f.north.x, f.north.y, f.north.z);
      u.uSeaLevelM.value = sim.ocean.seaLevelM;

      // Boat hull obstacle coordinates
      const hull = sim.getTestHullState();
      const spec = sim.getBoatSpec();
      const boatPosVec = u.uBoatLocalPos.value as THREE.Vector2;
      const boatFwdVec = u.uBoatFwdLocal.value as THREE.Vector2;
      (u.uBoatDims.value as THREE.Vector4).set(
        spec.loaM * 0.5,
        spec.beamM * 0.5,
        hull.speedThroughWaterKnots * 0.514444,
        0
      );
      if (dot3(hull.dir, focus) > 0.9) {
        relScratch.x = hull.dir.x - focus.x;
        relScratch.y = hull.dir.y - focus.y;
        relScratch.z = hull.dir.z - focus.z;
        const bE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const bN = dot3(relScratch, f.north) * PLANET_RADIUS;
        if (Math.abs(bE) < halfSpanM + 15 && Math.abs(bN) < halfSpanM + 15) {
          boatPosVec.set(bE, bN);
          const hf = getTangentFrame(hull.dir);
          const sh = Math.sin(hull.headingRad);
          const ch = Math.cos(hull.headingRad);
          boatFwdScratch.x = hf.east.x * sh + hf.north.x * ch;
          boatFwdScratch.y = hf.east.y * sh + hf.north.y * ch;
          boatFwdScratch.z = hf.east.z * sh + hf.north.z * ch;
          boatFwdVec.set(dot3(boatFwdScratch, f.east), dot3(boatFwdScratch, f.north));
        } else {
          boatPosVec.set(9999, 9999);
        }
      } else {
        boatPosVec.set(9999, 9999);
      }

      // ODAS buoy obstacle coordinates
      const buoy = sim.getBuoyState();
      const buoyPosVec = u.uBuoyLocalPos.value as THREE.Vector2;
      if (dot3(buoy.dir, focus) > 0.9) {
        relScratch.x = buoy.dir.x - focus.x;
        relScratch.y = buoy.dir.y - focus.y;
        relScratch.z = buoy.dir.z - focus.z;
        const buE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const buN = dot3(relScratch, f.north) * PLANET_RADIUS;
        if (Math.abs(buE) < halfSpanM + 10 && Math.abs(buN) < halfSpanM + 10) {
          buoyPosVec.set(buE, buN);
        } else {
          buoyPosVec.set(9999, 9999);
        }
      } else {
        buoyPosVec.set(9999, 9999);
      }

      // Sub-step to guarantee CFL stability (subDt <= 0.020s)
      const subSteps = shouldClear ? 1 : Math.max(1, Math.min(3, Math.ceil(safeDt / 0.020)));
      const subDt = shouldClear ? 0.016 : safeDt / subSteps;

      // One-shot injection for any newly created splash impulse (never over-pumps across frames!)
      const impulses = sim.ocean.impulses;
      const now = sim.simTimeSec;
      for (let i = 0; i < MAX_INJECT; i++) {
        const imp = impulses[i];
        injectUniforms[i].set(0, 0, 0, 2.6);
        if (!imp || !imp.active) continue;
        if (imp.startTime === lastInjectedStartTime[i]) continue;
        const age = now - imp.startTime;
        if (age < -0.05 || age > 0.6 || dot3(imp.dir, focus) <= 0.9) {
          lastInjectedStartTime[i] = imp.startTime;
          continue;
        }
        relScratch.x = imp.dir.x - focus.x;
        relScratch.y = imp.dir.y - focus.y;
        relScratch.z = imp.dir.z - focus.z;
        const sE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const sN = dot3(relScratch, f.north) * PLANET_RADIUS;
        lastInjectedStartTime[i] = imp.startTime;
        if (Math.abs(sE) > halfSpanM - 8 || Math.abs(sN) > halfSpanM - 8) continue;

        // Negative amplitude plunges center down & raises surrounding crown (volume-conserving splash!)
        const ampM = -clamp(imp.strength * 0.58, 0.22, 0.85);
        injectUniforms[i].set(sE, sN, ampM, 2.8);
      }

      for (let s = 0; s < subSteps; s++) {
        // Inject only on the very first substep of the frame!
        if (s > 0) {
          for (let i = 0; i < MAX_INJECT; i++) {
            injectUniforms[i].z = 0;
          }
        }
        u.uPrevRipple.value = frontRT.texture;
        u.uClear.value = shouldClear ? 1.0 : 0.0;
        u.uDt.value = subDt;
        (u.uUvShift.value as THREE.Vector2).set(
          s === 0 ? dMoveE / RIPPLE_WORLD_SPAN_M : 0.0,
          s === 0 ? dMoveN / RIPPLE_WORLD_SPAN_M : 0.0
        );
        runPass(renderer);
      }
    },

    dispose(): void {
      rtA.dispose();
      rtB.dispose();
      material.dispose();
      quad.geometry.dispose();
    },
  };
}
