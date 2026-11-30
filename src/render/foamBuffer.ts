import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { PLANET_RADIUS, dot3, getTangentFrame } from '../sim/planetMath';
import { clamp, smoothstep } from '../sim/noise';

export const FOAM_BUFFER_SIZE = 512;
export const FOAM_WORLD_SPAN_M = 320.0;

const MAX_DRIFTERS = 8;
const MAX_SPLASHES = 4;
const TOP_WAVE_COUNT = 8;
const TELEPORT_RESET_DIST_M = 120.0;
const KNOTS_TO_MS = 0.514444;

export interface FoamAdvectionBuffer {
  readonly worldSpanM: number;
  getTexture(): THREE.Texture;
  update(
    renderer: THREE.WebGLRenderer,
    sim: SeaSimulation,
    dt: number,
    rippleTex?: THREE.Texture | null,
    rippleSpanM?: number
  ): void;
  dispose(): void;
}

const FOAM_VERTEX_SHADER = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const FOAM_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  #define MAX_DRIFTERS ${MAX_DRIFTERS}
  #define MAX_SPLASHES ${MAX_SPLASHES}
  #define TOP_WAVE_COUNT ${TOP_WAVE_COUNT}
  #define TEXEL_SIZE ${(1.0 / FOAM_BUFFER_SIZE).toFixed(8)}

  varying vec2 vUv;

  uniform sampler2D uPrevFoam;
  uniform sampler2D uRippleTex;
  uniform float uRippleSpanM;
  uniform float uHasRippleTex;
  uniform float uClear;
  uniform float uDt;
  uniform float uTime;
  uniform float uWorldSpanM;

  uniform vec2 uUvShift;
  uniform vec2 uAdvectUv;
  uniform vec2 uWorldOriginM;
  uniform vec2 uWindDir2D;
  uniform float uWindSpeedMs;
  uniform float uFocusWaveHs;
  uniform float uWaveCompBoost;

  uniform vec2 uBoatLocalPos;
  uniform vec2 uBoatFwdLocal;
  uniform float uBoatSpeedMs;
  uniform vec4 uBoatDims;       // (halfLoaM, halfBeamM, heelRad, leewayRad)
  uniform vec4 uBoatWakeMeta;   // (engineThrottle, isSurfing, rudderRad, 0)
  uniform vec2 uBuoyLocalPos;

  uniform vec4 uDrifters[MAX_DRIFTERS];    // (mE, mN, active, 0)
  uniform vec4 uSplashes[MAX_SPLASHES];    // (mE, mN, ringRadiusM, strength)
  uniform vec4 uTopWaveA[TOP_WAVE_COUNT];  // (dE, dN, k, phase)
  uniform vec4 uTopWaveB[TOP_WAVE_COUNT];  // (amp, Q, 0, 0)

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm2(vec2 p) {
    float v = 0.0;
    float a = 0.54;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; i++) {
      v += a * noise2(p);
      p = rot * p * 2.03 + vec2(17.1, 31.7);
      a *= 0.48;
    }
    return v;
  }

  float approachStamp(float currentVal, float targetVal, float rate, float dt) {
    float blend = 1.0 - exp(-dt * rate);
    return mix(currentVal, max(currentVal, targetVal), blend);
  }

  void main() {
    vec2 mPos = (vUv - 0.5) * uWorldSpanM;
    vec2 worldPosM = mPos + uWorldOriginM;

    vec2 wDir = normalize(uWindDir2D + vec2(0.0001, 0.0));
    vec2 wPerp = vec2(-wDir.y, wDir.x);

    // =========================================================================
    // 1. World-Anchored Semi-Lagrangian Advection + 5-Tap Turbulent Diffusion
    // =========================================================================
    float foamR = 0.0; // Bright fresh aerated whitecap / breaking-crest / bow-spray foam
    float foamG = 0.0; // Persistent lingering bubble-carpet & Kelvin wake trail foam
    float foamB = 0.0; // Boat wake turbulence / foam age tint (0..1)

    if (uClear < 0.5) {
      // Subtle oceanic micro-eddy dispersion so lingering wakes meander organically
      vec2 eddyCoord = worldPosM * 0.065 + vec2(uTime * 0.075, -uTime * 0.055);
      vec2 eddyDir = vec2(
        noise2(eddyCoord) - 0.5,
        noise2(eddyCoord + vec2(37.2, 19.8)) - 0.5
      );
      float eddyScale = (0.38 + 0.025 * uWindSpeedMs) * uDt / uWorldSpanM;
      vec2 prevUV = vUv + uUvShift - uAdvectUv + eddyDir * eddyScale;

      // Smooth fade at texture boundaries so ClampToEdge never streaks inward
      float edgeX = smoothstep(0.0, 0.045, prevUV.x) * (1.0 - smoothstep(0.955, 1.0, prevUV.x));
      float edgeY = smoothstep(0.0, 0.045, prevUV.y) * (1.0 - smoothstep(0.955, 1.0, prevUV.y));
      float edgeFade = edgeX * edgeY;

      if (edgeFade > 0.0005) {
        // Anisotropic 5-tap diffusion kernel: slight downwind stretch + gentle ~1px crosswind blur
        float wDown = clamp(uDt * 1.35, 0.006, 0.11);
        float wPerpK = clamp(uDt * 0.90, 0.004, 0.08);
        float wCenter = max(0.20, 1.0 - 2.0 * wDown - 2.0 * wPerpK);

        vec2 stepDown = wDir * (TEXEL_SIZE * 1.28);
        vec2 stepUp   = wDir * (TEXEL_SIZE * 1.08);
        vec2 stepSide = wPerp * (TEXEL_SIZE * 0.88);

        vec3 c0 = texture2D(uPrevFoam, prevUV).rgb;
        vec3 c1 = texture2D(uPrevFoam, prevUV - stepDown).rgb;
        vec3 c2 = texture2D(uPrevFoam, prevUV + stepUp).rgb;
        vec3 c3 = texture2D(uPrevFoam, prevUV + stepSide).rgb;
        vec3 c4 = texture2D(uPrevFoam, prevUV - stepSide).rgb;

        vec3 advected = (c0 * wCenter + (c1 + c2) * wDown + (c3 + c4) * wPerpK) * edgeFade;

        // Balanced persistence decay: fresh whitecaps collapse in ~4.5s, lingering wakes/trails fade cleanly in ~11-16s
        // (keeps sailboat Kelvin wakes lush while preventing storm waves from saturating the entire sea!)
        float wakeLifeBoost = 1.0 + 0.85 * clamp(advected.b, 0.0, 1.0);
        float decayR = exp(-uDt / (4.2 * wakeLifeBoost));
        float decayG = exp(-uDt / (9.5 * wakeLifeBoost));
        float decayB = exp(-uDt / 14.0);

        float collapsedR = advected.r * (1.0 - decayR);
        foamR = advected.r * decayR;
        // Collapsing aerated whitecaps gently feed lingering subsurface bubble veils (G)
        foamG = min(1.0, advected.g * decayG + collapsedR * 0.28);
        foamB = advected.b * decayB;
      }
    }

    // Shared organic breakup noise in world-anchored meter space (never slides on pan)
    float patchNoise = fbm2(worldPosM * 0.16 - wDir * (uTime * 0.12));
    float fineNoise  = noise2(worldPosM * 0.58 + vec2(uTime * 0.25, -uTime * 0.18));
    float frothyTex  = clamp(patchNoise * 0.62 + fineNoise * 0.38, 0.0, 1.0);

    // =========================================================================
    // 2. Class-Scaled Sailboat Hull, Heeled Bow Wave, Leeway Kelvin V-Wake & Propwash
    // =========================================================================
    vec2 relBoat = mPos - uBoatLocalPos;
    float boatDistSq = dot(relBoat, relBoat);
    if (boatDistSq < 784.0) { // Within 28m of hull center
      float halfLoa = max(uBoatDims.x, 2.5);
      float halfBeam = max(uBoatDims.y, 0.9);
      float heelRad = uBoatDims.z;
      float leewayRad = uBoatDims.w;
      float engProp = clamp(abs(uBoatWakeMeta.x), 0.0, 1.0);
      float surfBoost = uBoatWakeMeta.y;

      vec2 bFwd = normalize(uBoatFwdLocal + vec2(0.0001, 0.0));
      vec2 bRight = vec2(bFwd.y, -bFwd.x);

      // Hull coordinates along physical heading
      float along = dot(relBoat, bFwd);
      float signedAcross = dot(relBoat, bRight);
      float across = abs(signedAcross);

      // Wake trail aligns with true course-through-water (heading + leeway!)
      float cLw = cos(leewayRad);
      float sLw = sin(leewayRad);
      vec2 wakeFwd = normalize(bFwd * cLw - bRight * sLw);
      vec2 wakeRight = vec2(wakeFwd.y, -wakeFwd.x);
      float wAlong = dot(relBoat, wakeFwd);
      float wAcross = abs(dot(relBoat, wakeRight));

      float speedF = smoothstep(0.25, 3.2, uBoatSpeedMs) * (1.0 + 0.25 * surfBoost);
      float bowGain = clamp(uBoatSpeedMs / 2.2, 0.14, 1.35) * (1.0 + 0.22 * surfBoost);

      // Heel-asymmetric immersed leeward rail & bow bias (+heel = heeled to starboard +bRight)
      float heelSideShift = sin(heelRad) * halfBeam * 0.28;
      float leeBoost = 1.0 + clamp(sin(heelRad) * sign(signedAcross) * 0.42, -0.25, 0.48);

      // Tapered hull waterline collar scaled to actual boat LOA & Beam
      float hullNormX = along / (halfLoa * 0.96);
      float hullNormY = (signedAcross - heelSideShift) / (halfBeam * 1.12);
      float hullEllip = sqrt(hullNormX * hullNormX + hullNormY * hullNormY);
      float dCollar = (hullEllip - 1.02) / 0.28;
      float hullCollar = exp(-(dCollar * dCollar)) * (0.34 + 0.56 * min(bowGain, 1.0)) * leeBoost;

      // Swept bow-wave mustache & leeward bow-shoulder spray
      float bowTip = halfLoa * 0.88;
      float dBowAlong = (along - (bowTip - across * 0.44)) / (halfLoa * 0.24);
      float dBowAcross = (signedAcross - heelSideShift * 0.7) / (halfBeam * 0.88 + 0.50 * speedF);
      float bowWave = exp(-(dBowAlong * dBowAlong) - (dBowAcross * dBowAcross)) * bowGain * leeBoost;

      float dSprayA = (along - halfLoa * 0.52) / (halfLoa * 0.30);
      float dSprayC = (across - (halfBeam * 1.02 + 0.35 * speedF)) / (halfBeam * 0.44);
      float bowSpray = exp(-(dSprayA * dSprayA) - (dSprayC * dSprayC)) * speedF * (0.85 + 0.35 * surfBoost) * leeBoost;

      // Dual 19.5-degree Kelvin V-arms aligned with course-through-water (narrows slightly when planing/surfing!)
      float kelvinTan = mix(0.3535, 0.275, surfBoost * 0.75);
      float behindBow = max(0.0, halfLoa * 0.50 - wAlong);
      float kelvinHalfW = halfBeam * 0.82 + behindBow * kelvinTan;
      float armW = halfBeam * 0.46 + behindBow * 0.046;
      float dArm = (wAcross - kelvinHalfW) / armW;
      float kelvinV = exp(-(dArm * dArm))
                    * smoothstep(0.0, halfLoa * 0.48, behindBow)
                    * exp(-behindBow * 0.12)
                    * speedF;

      // Churning rudder, planing transom rooster-tail & engine propwash froth
      float sternPos = -halfLoa * 0.78;
      float behindStern = max(0.0, sternPos - wAlong);
      float sternW = halfBeam * 0.68 + behindStern * 0.082;
      float dStern = wAcross / sternW;
      float sternFroth = exp(-(dStern * dStern))
                       * smoothstep(0.0, 1.25, -wAlong - halfLoa * 0.55)
                       * exp(-behindStern * 0.17)
                       * (0.24 + 0.92 * speedF + 0.55 * engProp + 0.35 * surfBoost);

      float wakeMod = 0.52 + 0.72 * frothyTex;
      float boatFresh = clamp(max(max(bowWave, bowSpray), max(hullCollar * 0.88, max(sternFroth * 0.95, kelvinV * 0.80))) * wakeMod, 0.0, 1.0);
      float boatPersist = clamp(max(max(hullCollar * 0.75, bowWave * 0.78), max(sternFroth * 1.05, kelvinV * 0.96)) * (0.62 + 0.52 * patchNoise), 0.0, 1.0);
      float boatTurb = clamp(max(max(bowWave * 0.92, sternFroth * 1.0), max(kelvinV * 0.88, hullCollar * 0.65)), 0.0, 1.0);

      foamR = approachStamp(foamR, boatFresh, 14.0, uDt);
      foamG = approachStamp(foamG, boatPersist, 10.5, uDt);
      foamB = approachStamp(foamB, boatTurb, 12.0, uDt);
    }

    // =========================================================================
    // 3. ODAS Weather Buoy Waterline Collar + Leeward Drift Tail
    // =========================================================================
    vec2 relBuoy = mPos - uBuoyLocalPos;
    float buoyDistSq = dot(relBuoy, relBuoy);
    if (buoyDistSq < 196.0) { // Within 14m of buoy
      float buoyDist = sqrt(buoyDistSq);
      float dRing = (buoyDist - 1.65) / 0.72;
      float buoyRing = exp(-(dRing * dRing));

      float downwind = dot(relBuoy, wDir);
      float crosswind = abs(dot(relBuoy, wPerp));
      float tailW = 1.25 + max(downwind, 0.0) * 0.13;
      float dTail = crosswind / tailW;
      float leeTail = exp(-(dTail * dTail))
                    * smoothstep(-0.3, 1.4, downwind)
                    * exp(-max(downwind, 0.0) * 0.24)
                    * (0.25 + 0.75 * smoothstep(2.0, 12.0, uWindSpeedMs));

      float buoyFresh = clamp((buoyRing * 0.76 + leeTail * 0.35) * (0.58 + 0.56 * frothyTex), 0.0, 1.0);
      float buoyPersist = clamp((buoyRing * 0.68 + leeTail * 0.62) * (0.65 + 0.45 * patchNoise), 0.0, 1.0);

      foamR = approachStamp(foamR, buoyFresh, 10.0, uDt);
      foamG = approachStamp(foamG, buoyPersist, 7.5, uDt);
      foamB = approachStamp(foamB, max(buoyRing * 0.48, leeTail * 0.35), 8.0, uDt);
    }

    // =========================================================================
    // 4. Active Drifter Buoys (up to 8 nearest)
    // =========================================================================
    for (int i = 0; i < MAX_DRIFTERS; i++) {
      vec4 dr = uDrifters[i];
      if (dr.z < 0.5) continue;
      vec2 relD = mPos - dr.xy;
      float dSq = dot(relD, relD);
      if (dSq > 25.0) continue;
      float dLen = sqrt(dSq);
      float dR = (dLen - 0.85) / 0.52;
      float ring = exp(-(dR * dR)) * (0.55 + 0.45 * fineNoise);
      foamR = approachStamp(foamR, ring * 0.52, 8.0, uDt);
      foamG = approachStamp(foamG, ring * 0.58, 6.0, uDt);
      foamB = approachStamp(foamB, ring * 0.32, 6.0, uDt);
    }

    // =========================================================================
    // 5. 2D Wave-Equation Splash Impacts, Colliding Crests & Shoreline Bounce Spray
    // =========================================================================
    if (uHasRippleTex > 0.5 && uRippleSpanM > 1.0) {
      vec2 ripUV = mPos / uRippleSpanM + 0.5;
      if (ripUV.x > 0.04 && ripUV.x < 0.96 && ripUV.y > 0.04 && ripUV.y < 0.96) {
        vec4 rip = texture2D(uRippleTex, ripUV);
        float ripEdge = smoothstep(0.04, 0.11, ripUV.x) * smoothstep(0.96, 0.89, ripUV.x)
                      * smoothstep(0.04, 0.11, ripUV.y) * smoothstep(0.96, 0.89, ripUV.y);
        float burst = rip.b * ripEdge;
        if (burst > 0.06) {
          float spFresh = clamp(burst * (0.55 + 0.65 * frothyTex), 0.0, 0.96);
          float spPersist = clamp(burst * (0.52 + 0.52 * patchNoise) * 0.72, 0.0, 0.78);
          foamR = approachStamp(foamR, spFresh, 12.0, uDt);
          foamG = approachStamp(foamG, spPersist, 6.5, uDt);
          foamB = approachStamp(foamB, burst * 0.48, 8.0, uDt);
        }
      }
    }

    // =========================================================================
    // 6. Selective Localized Breaking-Peak Whitecap Injection (Beaufort 5+ > 7.5 m/s)
    // =========================================================================
    if (uWindSpeedMs > 7.5 && uFocusWaveHs > 0.35) {
      float stormEnable = smoothstep(7.5, 19.0, uWindSpeedMs);
      float comp = 0.0;
      float waveH = 0.0;

      for (int i = 0; i < TOP_WAVE_COUNT; i++) {
        vec4 wa = uTopWaveA[i];
        vec4 wb = uTopWaveB[i];
        float amp = wb.x;
        if (amp <= 0.0001) continue;
        float k = wa.z;
        float phase = wa.w;
        float Q = wb.y;
        float theta = k * (wa.x * mPos.x + wa.y * mPos.y) + phase;
        float c = cos(theta);
        float stokes2 = min(0.32 * k * amp, 0.22) * amp;
        float c2 = cos(2.0 * theta - 0.36);
        waveH += amp * c + stokes2 * c2;
        comp += k * Q * amp * c + 1.35 * k * stokes2 * c2;
      }

      // Only inject on truly steep localized breaking peaks (never wall-to-wall stripes!)
      float compScale = min(uWaveCompBoost, 1.32);
      float jacobian = clamp(1.0 - comp * compScale, 0.08, 2.0);
      float crestFold = smoothstep(0.68, 0.16, jacobian);

      if (crestFold > 0.25) {
        // Require high wave crest elevation so flanks and troughs never stamp whitecaps
        float crestElev = smoothstep(0.32 * uFocusWaveHs, 0.78 * uFocusWaveHs, waveH);
        float breakIntensity = smoothstep(0.25, 0.85, crestFold) * crestElev * stormEnable;

        // Multi-scale isotropic + warped breakup so whitecaps form sporadic irregular bursts along crests
        vec2 warpP = vec2(
          noise2(worldPosM * 0.031 + vec2(4.2, -3.1)) - 0.5,
          noise2(worldPosM * 0.031 + vec2(-6.7, 8.4)) - 0.5
        ) * 14.0;
        vec2 pBreak = worldPosM + warpP;
        float macroBurst = smoothstep(0.44, 0.78, fbm2(pBreak * 0.038 - wDir * (uTime * 0.06)));
        float detailBurst = smoothstep(0.34, 0.76, fbm2(pBreak * 0.13 + vec2(11.3, -7.2) - wDir * (uTime * 0.14)));
        float whitecapMask = breakIntensity * macroBurst * (0.35 + 0.65 * detailBurst) * (0.45 + 0.55 * frothyTex);

        if (whitecapMask > 0.04) {
          float wcFresh = clamp(whitecapMask * 0.78, 0.0, 0.82);
          float wcPersist = clamp(whitecapMask * 0.42, 0.0, 0.52);

          foamR = approachStamp(foamR, wcFresh, 5.2, uDt);
          foamG = approachStamp(foamG, wcPersist, 2.8, uDt);
          foamB = approachStamp(foamB, clamp(whitecapMask * 0.14, 0.0, 0.22), 3.0, uDt);
        }
      }
    }

    gl_FragColor = vec4(
      clamp(foamR, 0.0, 1.0),
      clamp(foamG, 0.0, 1.0),
      clamp(foamB, 0.0, 1.0),
      1.0
    );
  }
`;

export function createFoamAdvectionBuffer(): FoamAdvectionBuffer {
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

  const rtA = new THREE.WebGLRenderTarget(FOAM_BUFFER_SIZE, FOAM_BUFFER_SIZE, rtOptions);
  const rtB = new THREE.WebGLRenderTarget(FOAM_BUFFER_SIZE, FOAM_BUFFER_SIZE, rtOptions);
  let frontRT = rtA;
  let backRT = rtB;

  const drifterUniforms: THREE.Vector4[] = [];
  for (let i = 0; i < MAX_DRIFTERS; i++) {
    drifterUniforms.push(new THREE.Vector4(0, 0, 0, 0));
  }

  const splashUniforms: THREE.Vector4[] = [];
  for (let i = 0; i < MAX_SPLASHES; i++) {
    splashUniforms.push(new THREE.Vector4(0, 0, 0, 0));
  }

  const topWaveAUniforms: THREE.Vector4[] = [];
  const topWaveBUniforms: THREE.Vector4[] = [];
  for (let i = 0; i < TOP_WAVE_COUNT; i++) {
    topWaveAUniforms.push(new THREE.Vector4(1, 0, 0.1, 0));
    topWaveBUniforms.push(new THREE.Vector4(0, 0, 0, 0));
  }

  const material = new THREE.ShaderMaterial({
    vertexShader: FOAM_VERTEX_SHADER,
    fragmentShader: FOAM_FRAGMENT_SHADER,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uPrevFoam: { value: frontRT.texture },
      uRippleTex: { value: null },
      uRippleSpanM: { value: 160.0 },
      uHasRippleTex: { value: 0.0 },
      uClear: { value: 1.0 },
      uDt: { value: 0.016 },
      uTime: { value: 0.0 },
      uWorldSpanM: { value: FOAM_WORLD_SPAN_M },

      uUvShift: { value: new THREE.Vector2(0, 0) },
      uAdvectUv: { value: new THREE.Vector2(0, 0) },
      uWorldOriginM: { value: new THREE.Vector2(0, 0) },
      uWindDir2D: { value: new THREE.Vector2(1, 0) },
      uWindSpeedMs: { value: 0.0 },
      uFocusWaveHs: { value: 1.0 },
      uWaveCompBoost: { value: 1.35 },

      uBoatLocalPos: { value: new THREE.Vector2(9999, 9999) },
      uBoatFwdLocal: { value: new THREE.Vector2(0, 1) },
      uBoatSpeedMs: { value: 0.0 },
      uBoatDims: { value: new THREE.Vector4(3.75, 1.28, 0.0, 0.0) },
      uBoatWakeMeta: { value: new THREE.Vector4(0.0, 0.0, 0.0, 0.0) },
      uBuoyLocalPos: { value: new THREE.Vector2(9999, 9999) },

      uDrifters: { value: drifterUniforms },
      uSplashes: { value: splashUniforms },
      uTopWaveA: { value: topWaveAUniforms },
      uTopWaveB: { value: topWaveBUniforms },
    },
  });

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quadGeo = new THREE.PlaneGeometry(2, 2);
  const quad = new THREE.Mesh(quadGeo, material);
  quad.frustumCulled = false;
  scene.add(quad);

  // CPU tracking state & zero-allocation scratch buffers
  let hasPrevFocus = false;
  const prevFocusDir = { x: 0, y: 0.45, z: 0.89 };
  const dFocusScratch = { x: 0, y: 0, z: 0 };
  const relScratch = { x: 0, y: 0, z: 0 };
  const boatFwdScratch = { x: 0, y: 0, z: 0 };
  let worldOriginE = 0;
  let worldOriginN = 0;

  const drifterDistSq = new Float32Array(MAX_DRIFTERS);
  const drifterPosE = new Float32Array(MAX_DRIFTERS);
  const drifterPosN = new Float32Array(MAX_DRIFTERS);

  const splashScore = new Float32Array(MAX_SPLASHES);
  const splashPosE = new Float32Array(MAX_SPLASHES);
  const splashPosN = new Float32Array(MAX_SPLASHES);
  const splashRad = new Float32Array(MAX_SPLASHES);
  const splashStr = new Float32Array(MAX_SPLASHES);

  const topWaveIdx = new Int32Array(TOP_WAVE_COUNT);
  const topWaveScore = new Float32Array(TOP_WAVE_COUNT);

  const halfSpanM = FOAM_WORLD_SPAN_M * 0.5;

  return {
    worldSpanM: FOAM_WORLD_SPAN_M,

    getTexture(): THREE.Texture {
      return frontRT.texture;
    },

    update(
      renderer: THREE.WebGLRenderer,
      sim: SeaSimulation,
      dt: number,
      rippleTex: THREE.Texture | null = null,
      rippleSpanM = 160.0
    ): void {
      const safeDt = clamp(dt, 0.0, 0.08);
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

      // Skip pass when paused (dt == 0) unless initializing/resetting, to avoid idle diffusion
      if (safeDt <= 1e-6 && !shouldClear) {
        return;
      }

      if (shouldClear) {
        dMoveE = 0;
        dMoveN = 0;
        worldOriginE = 0;
        worldOriginN = 0;
      } else {
        worldOriginE += dMoveE;
        worldOriginN += dMoveN;
        if (Math.abs(worldOriginE) > 4096.0) worldOriginE %= 2048.0;
        if (Math.abs(worldOriginN) > 4096.0) worldOriginN %= 2048.0;
      }

      const wind = sim.sampleWindAtDir(focus, 10.0);
      const cur = sim.sampleCurrentAtDir(focus);
      const wDirE = Math.sin(wind.toRad);
      const wDirN = Math.cos(wind.toRad);

      const curE = dot3(cur.vel3D, f.east);
      const curN = dot3(cur.vel3D, f.north);
      const advVelE = curE + 0.032 * (wDirE * wind.speedMs);
      const advVelN = curN + 0.032 * (wDirN * wind.speedMs);

      const u = material.uniforms;
      u.uPrevFoam.value = frontRT.texture;
      u.uRippleTex.value = rippleTex;
      u.uRippleSpanM.value = rippleSpanM;
      u.uHasRippleTex.value = rippleTex ? 1.0 : 0.0;
      u.uClear.value = shouldClear ? 1.0 : 0.0;
      u.uDt.value = shouldClear ? Math.max(safeDt, 0.016) : safeDt;
      u.uTime.value = sim.simTimeSec;

      (u.uUvShift.value as THREE.Vector2).set(
        dMoveE / FOAM_WORLD_SPAN_M,
        dMoveN / FOAM_WORLD_SPAN_M
      );
      (u.uAdvectUv.value as THREE.Vector2).set(
        (advVelE * safeDt) / FOAM_WORLD_SPAN_M,
        (advVelN * safeDt) / FOAM_WORLD_SPAN_M
      );
      (u.uWorldOriginM.value as THREE.Vector2).set(worldOriginE, worldOriginN);
      (u.uWindDir2D.value as THREE.Vector2).set(wDirE, wDirN);
      u.uWindSpeedMs.value = wind.speedMs;
      u.uFocusWaveHs.value = sim.getSeaSummary().significantWaveHeightM;

      // 1. Sailboat local tangent coordinates, heading, class dimensions, leeway & heel
      const hull = sim.getTestHullState();
      const spec = sim.getBoatSpec();
      const boatPosVec = u.uBoatLocalPos.value as THREE.Vector2;
      const boatFwdVec = u.uBoatFwdLocal.value as THREE.Vector2;
      (u.uBoatDims.value as THREE.Vector4).set(
        spec.loaM * 0.5,
        spec.beamM * 0.5,
        hull.roll,
        (hull.leewayDeg * Math.PI) / 180
      );
      (u.uBoatWakeMeta.value as THREE.Vector4).set(
        hull.engineThrottle,
        hull.isSurfing ? 1.0 : 0.0,
        hull.rudderAngleRad,
        0.0
      );
      if (dot3(hull.dir, focus) > 0.9) {
        relScratch.x = hull.dir.x - focus.x;
        relScratch.y = hull.dir.y - focus.y;
        relScratch.z = hull.dir.z - focus.z;
        const bE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const bN = dot3(relScratch, f.north) * PLANET_RADIUS;
        if (Math.abs(bE) < halfSpanM + 30.0 && Math.abs(bN) < halfSpanM + 30.0) {
          boatPosVec.set(bE, bN);
          const hf = getTangentFrame(hull.dir);
          const sh = Math.sin(hull.headingRad);
          const ch = Math.cos(hull.headingRad);
          boatFwdScratch.x = hf.east.x * sh + hf.north.x * ch;
          boatFwdScratch.y = hf.east.y * sh + hf.north.y * ch;
          boatFwdScratch.z = hf.east.z * sh + hf.north.z * ch;
          const bfE = dot3(boatFwdScratch, f.east);
          const bfN = dot3(boatFwdScratch, f.north);
          const bfLen = Math.hypot(bfE, bfN);
          if (bfLen > 1e-5) {
            boatFwdVec.set(bfE / bfLen, bfN / bfLen);
          } else {
            boatFwdVec.set(0, 1);
          }
          u.uBoatSpeedMs.value = Math.max(0, hull.speedThroughWaterKnots * KNOTS_TO_MS);
        } else {
          boatPosVec.set(9999, 9999);
          u.uBoatSpeedMs.value = 0.0;
        }
      } else {
        boatPosVec.set(9999, 9999);
        u.uBoatSpeedMs.value = 0.0;
      }

      // 2. ODAS weather buoy local tangent coordinates
      const buoy = sim.getBuoyState();
      const buoyPosVec = u.uBuoyLocalPos.value as THREE.Vector2;
      if (dot3(buoy.dir, focus) > 0.9) {
        relScratch.x = buoy.dir.x - focus.x;
        relScratch.y = buoy.dir.y - focus.y;
        relScratch.z = buoy.dir.z - focus.z;
        const buE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const buN = dot3(relScratch, f.north) * PLANET_RADIUS;
        if (Math.abs(buE) < halfSpanM + 18.0 && Math.abs(buN) < halfSpanM + 18.0) {
          buoyPosVec.set(buE, buN);
        } else {
          buoyPosVec.set(9999, 9999);
        }
      } else {
        buoyPosVec.set(9999, 9999);
      }

      // 3. Up to 8 nearest active drifter buoys
      let drifterCount = 0;
      const drifters = sim.drifters.drifters;
      for (let i = 0; i < drifters.length; i++) {
        const d = drifters[i];
        if (dot3(d.dir, focus) <= 0.9) continue;
        relScratch.x = d.dir.x - focus.x;
        relScratch.y = d.dir.y - focus.y;
        relScratch.z = d.dir.z - focus.z;
        const dE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const dN = dot3(relScratch, f.north) * PLANET_RADIUS;
        if (Math.abs(dE) > halfSpanM + 8.0 || Math.abs(dN) > halfSpanM + 8.0) continue;
        const distSq = dE * dE + dN * dN;

        let insertAt = drifterCount;
        if (drifterCount < MAX_DRIFTERS) {
          drifterCount++;
        } else if (distSq >= drifterDistSq[MAX_DRIFTERS - 1]) {
          continue;
        } else {
          insertAt = MAX_DRIFTERS - 1;
        }

        while (insertAt > 0 && distSq < drifterDistSq[insertAt - 1]) {
          drifterDistSq[insertAt] = drifterDistSq[insertAt - 1];
          drifterPosE[insertAt] = drifterPosE[insertAt - 1];
          drifterPosN[insertAt] = drifterPosN[insertAt - 1];
          insertAt--;
        }
        drifterDistSq[insertAt] = distSq;
        drifterPosE[insertAt] = dE;
        drifterPosN[insertAt] = dN;
      }
      for (let i = 0; i < MAX_DRIFTERS; i++) {
        if (i < drifterCount) {
          drifterUniforms[i].set(drifterPosE[i], drifterPosN[i], 1.0, 0.0);
        } else {
          drifterUniforms[i].set(0.0, 0.0, 0.0, 0.0);
        }
      }

      // 4. Up to 4 strongest active click splash rings from sim.ocean.impulses
      let splashCount = 0;
      const impulses = sim.ocean.impulses;
      const now = sim.simTimeSec;
      for (let i = 0; i < impulses.length; i++) {
        const imp = impulses[i];
        if (!imp.active) continue;
        const age = now - imp.startTime;
        if (age < 0 || age >= 15.0) continue;
        if (dot3(imp.dir, focus) <= 0.9) continue;

        relScratch.x = imp.dir.x - focus.x;
        relScratch.y = imp.dir.y - focus.y;
        relScratch.z = imp.dir.z - focus.z;
        const sE = dot3(relScratch, f.east) * PLANET_RADIUS;
        const sN = dot3(relScratch, f.north) * PLANET_RADIUS;
        const ringRadiusM = age * 6.5;
        const maxReach = halfSpanM + ringRadiusM + 14.0;
        if (Math.abs(sE) > maxReach || Math.abs(sN) > maxReach) continue;

        const effStrength = imp.strength * Math.exp(-age * 0.28);
        if (effStrength <= 0.01) continue;

        let insertAt = splashCount;
        if (splashCount < MAX_SPLASHES) {
          splashCount++;
        } else if (effStrength <= splashScore[MAX_SPLASHES - 1]) {
          continue;
        } else {
          insertAt = MAX_SPLASHES - 1;
        }

        while (insertAt > 0 && effStrength > splashScore[insertAt - 1]) {
          splashScore[insertAt] = splashScore[insertAt - 1];
          splashPosE[insertAt] = splashPosE[insertAt - 1];
          splashPosN[insertAt] = splashPosN[insertAt - 1];
          splashRad[insertAt] = splashRad[insertAt - 1];
          splashStr[insertAt] = splashStr[insertAt - 1];
          insertAt--;
        }
        splashScore[insertAt] = effStrength;
        splashPosE[insertAt] = sE;
        splashPosN[insertAt] = sN;
        splashRad[insertAt] = ringRadiusM;
        splashStr[insertAt] = effStrength;
      }
      for (let i = 0; i < MAX_SPLASHES; i++) {
        if (i < splashCount) {
          splashUniforms[i].set(splashPosE[i], splashPosN[i], splashRad[i], splashStr[i]);
        } else {
          splashUniforms[i].set(0.0, 0.0, 0.0, 0.0);
        }
      }

      // 5. Top 8 strongest wave components for breaking wave-crest whitecap injection
      const comps = sim.ocean.components;
      const geo = sim.sampleGeographyAtDir(focus);
      const shoreDamp = geo.isLand ? 0.0 : smoothstep(0.3, 18.0, geo.depth);

      let topCount = 0;
      let totalSteepAll = 0;
      for (let i = 0; i < comps.length; i++) {
        const c = comps[i];
        const steep = c.k * c.amplitude * c.steepness;
        if (steep <= 1e-6) continue;
        totalSteepAll += steep;

        let insertAt = topCount;
        if (topCount < TOP_WAVE_COUNT) {
          topCount++;
        } else if (steep <= topWaveScore[TOP_WAVE_COUNT - 1]) {
          continue;
        } else {
          insertAt = TOP_WAVE_COUNT - 1;
        }

        while (insertAt > 0 && steep > topWaveScore[insertAt - 1]) {
          topWaveScore[insertAt] = topWaveScore[insertAt - 1];
          topWaveIdx[insertAt] = topWaveIdx[insertAt - 1];
          insertAt--;
        }
        topWaveScore[insertAt] = steep;
        topWaveIdx[insertAt] = i;
      }

      let totalSteepTop = 0;
      for (let i = 0; i < TOP_WAVE_COUNT; i++) {
        if (i < topCount) {
          const c = comps[topWaveIdx[i]];
          totalSteepTop += topWaveScore[i];
          const dE = dot3(c.dir3D, f.east);
          const dN = dot3(c.dir3D, f.north);
          topWaveAUniforms[i].set(dE, dN, c.k, c.phase);
          topWaveBUniforms[i].set(c.amplitude * shoreDamp, c.steepness, 0.0, 0.0);
        } else {
          topWaveAUniforms[i].set(1.0, 0.0, 0.1, 0.0);
          topWaveBUniforms[i].set(0.0, 0.0, 0.0, 0.0);
        }
      }
      u.uWaveCompBoost.value =
        totalSteepTop > 1e-5 ? clamp(totalSteepAll / totalSteepTop, 1.0, 1.75) : 1.0;

      // Ping-pong GPU pass: render into backRT while cleanly preserving renderer state
      const prevTarget = renderer.getRenderTarget();
      const prevAutoClear = renderer.autoClear;
      renderer.autoClear = false;
      renderer.setRenderTarget(backRT);
      renderer.render(scene, camera);
      renderer.setRenderTarget(prevTarget);
      renderer.autoClear = prevAutoClear;

      // Swap front <-> back so getTexture() returns the freshly updated foam buffer
      const tmp = frontRT;
      frontRT = backRT;
      backRT = tmp;
    },

    dispose(): void {
      rtA.dispose();
      rtB.dispose();
      quadGeo.dispose();
      material.dispose();
    },
  };
}
