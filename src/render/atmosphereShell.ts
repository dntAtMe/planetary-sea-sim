import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { MAX_LIGHTNING_FLASHES } from '../sim/lightningEngine';
import {
  ATMOSPHERE_RADIUS,
  CLOUD_ALT_MAX,
  CLOUD_ALT_MIN,
  PLANET_RADIUS,
} from '../sim/planetMath';

export interface AtmospherePostPass {
  scene: THREE.Scene;
  camera: THREE.OrthographicCamera;
  material: THREE.ShaderMaterial;
  update: (
    sim: SeaSimulation,
    mainCamera: THREE.PerspectiveCamera,
    colorTex: THREE.Texture,
    depthTex: THREE.DepthTexture,
    weatherTex: THREE.DataTexture,
    extraWeatherTex: THREE.DataTexture,
    thermalTex: THREE.DataTexture,
    cloudSpinRad: number
  ) => void;
}

const POST_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const POST_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define ATMO_R ${ATMOSPHERE_RADIUS.toFixed(1)}
  #define MAX_LIGHTNING ${MAX_LIGHTNING_FLASHES}
  #define PI 3.14159265359

  varying vec2 vUv;

  uniform sampler2D tColor;
  uniform sampler2D tDepth;
  uniform sampler2D uWeatherTex;      // R=coverage, G=cloudType, B=precip, A=windNorm
  uniform sampler2D uExtraWeatherTex; // R=cape, G=snowFraction, B=shelfCloudFactor, A=occludedFront
  uniform sampler2D uThermalTex;      // R=SST, G=AirTemp, B=MarineFog, A=Instability

  uniform mat4 uInvProj;
  uniform mat4 uCamWorld;
  uniform vec3 uCamPos;

  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;
  uniform float uHaze;
  uniform float uCloudSpin;
  uniform float uSimTime;
  uniform float uCloudRMin;
  uniform float uCloudRMax;
  uniform float uOrbitBlend;
  uniform vec4 uPressureCenters[6];
  uniform vec4 uLightningA[MAX_LIGHTNING]; // xyz=unit dir, w=liveIntensity
  uniform vec4 uLightningB[MAX_LIGHTNING]; // x=altM, y=isCloudToSea, z=radiusRad

  vec2 intersectSphere(vec3 ro, vec3 rd, float rad) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - rad * rad;
    float disc = b * b - c;
    if (disc < 0.0) return vec2(-1.0);
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
  }

  vec2 dirToEquirectUV(vec3 u) {
    float lon = atan(u.x, u.z);
    float lat = asin(clamp(u.y, -1.0, 1.0));
    return vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
  }

  float hash31(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i);
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    return mix(
      mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
      mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
      f.z
    );
  }

  // Smooth rounded cloud puff lobe (zero sharp ridge creases!)
  float billow3(vec3 p) {
    float n = noise3(p);
    float d = abs(n * 2.0 - 1.0);
    return 1.0 - d * d;
  }

  // Orthonormal 3D octave rotation eliminates all Cartesian square/diamond grid artifacts!
  mat3 getOctRot() {
    return mat3(
       0.00,  0.80,  0.60,
      -0.80,  0.36, -0.48,
      -0.60, -0.48,  0.64
    );
  }

  // Returns vec2(broadFbm, fineFbm) at CONSTANT coordinates so cloud morphology blends cleanly
  // without ever multiplying coordinates by spatially varying cloudType or time!
  vec2 fbmCloud3D(vec3 p, float puffyMix) {
    mat3 rot = getOctRot();
    float n0 = noise3(p);
    float b0 = 1.0 - (n0 * 2.0 - 1.0) * (n0 * 2.0 - 1.0);
    float v0 = mix(n0, b0, puffyMix);

    p = rot * p * 2.04 + vec3(13.7, -8.3, 9.5);
    float n1 = noise3(p);
    float b1 = 1.0 - (n1 * 2.0 - 1.0) * (n1 * 2.0 - 1.0);
    float v1 = mix(n1, b1, puffyMix);

    p = rot * p * 2.06 + vec3(-7.1, 11.4, -5.9);
    float n2 = noise3(p);
    float b2 = 1.0 - (n2 * 2.0 - 1.0) * (n2 * 2.0 - 1.0);
    float v2 = mix(n2, b2, puffyMix);

    p = rot * p * 2.05 + vec3(5.3, -12.6, 8.2);
    float n3 = noise3(p);
    float b3 = 1.0 - (n3 * 2.0 - 1.0) * (n3 * 2.0 - 1.0);
    float v3 = mix(n3, b3, puffyMix);

    float broad = v0 * 0.56 + v1 * 0.28 + v2 * 0.12 + v3 * 0.04;
    float fine  = v0 * 0.36 + v1 * 0.30 + v2 * 0.21 + v3 * 0.13;
    return vec2(broad, fine);
  }

  float remap(float val, float lo1, float hi1, float lo2, float hi2) {
    return lo2 + clamp((val - lo1) / max(hi1 - lo1, 0.0001), 0.0, 1.0) * (hi2 - lo2);
  }

  // Nubis-inspired vertical height density profiles for 3 real cloud families:
  //  - cloudType ~ 0.15: Flat Warm-Front Stratus / Nimbostratus (low, wide blanket)
  //  - cloudType ~ 0.50: Fair-Weather Cumulus (flat base, crisp puffy dome)
  //  - cloudType ~ 0.95: Cold-Front Towering Cumulonimbus (low dark base -> massive column -> flared anvil!)
  float cloudHeightGradient(float h, float cloudType) {
    float stratus = smoothstep(0.04, 0.14, h) * smoothstep(0.46, 0.24, h);
    float cumulus = smoothstep(0.14, 0.24, h) * smoothstep(0.68, 0.36, h);
    float cbTower = smoothstep(0.00, 0.09, h) * smoothstep(0.96, 0.58, h);
    // Anvil flare near tropopause for intense cumulonimbus storms
    float cbAnvil = smoothstep(0.70, 0.84, h) * smoothstep(0.99, 0.88, h) * 0.65;
    float cb = max(cbTower, cbAnvil);

    float wStratus = 1.0 - smoothstep(0.15, 0.52, cloudType);
    float wCb = smoothstep(0.55, 0.92, cloudType);
    float wCumulus = clamp(1.0 - wStratus - wCb, 0.0, 1.0);
    return stratus * wStratus + cumulus * wCumulus + cb * wCb;
  }

  // Evaluate dense, localized 3D volumetric cloud density coupled directly to live planetary weather fronts!
  // Uses adaptive orbital shell compression, high-frequency satellite detail, and a second high-altitude wispy Cirrus deck.
  float sampleSphericalCloud(vec3 p, bool detailed, out vec4 wxOut, out vec4 exOut) {
    float r = length(p);
    float shellThick = max(uCloudRMax - uCloudRMin, 1.0);
    float hNorm = (r - uCloudRMin) / shellThick;
    wxOut = vec4(0.0);
    exOut = vec4(0.0);
    if (hNorm <= 0.0 || hNorm >= 1.0) return 0.0;

    vec3 u = p / r;
    vec2 eqUV = dirToEquirectUV(u);
    vec4 wx = texture2D(uWeatherTex, eqUV);
    vec4 ex = texture2D(uExtraWeatherTex, eqUV);
    vec4 th = texture2D(uThermalTex, eqUV);
    wxOut = wx;
    exOut = ex;

    // Keep fair-weather clear oceans crisp from orbit while preserving local thermal cumulus at sea level
    float convBoost = (smoothstep(0.58, 0.94, th.a) * 0.13 + ex.r * 0.07) * (1.0 - uOrbitBlend * 0.65);
    float coverage = clamp(wx.r + convBoost, 0.0, 1.0);
    if (coverage < 0.025) return 0.0;

    float cloudType = clamp(wx.g + convBoost * 0.75, 0.0, 1.0);
    float precip = wx.b;
    float shelfCloud = ex.b;

    // Lowered Arcus Shelf Cloud along leading Cold Front gust edges (drops base lower!)
    float baseShift = mix(0.09, 0.0, clamp(shelfCloud * 1.4, 0.0, 1.0));
    float adjH = clamp((hNorm - baseShift) / max(1.0 - baseShift, 0.01), 0.0, 1.0);
    float heightProfile = cloudHeightGradient(adjH, cloudType);
    if (shelfCloud > 0.25 && hNorm < 0.22) {
      heightProfile = max(heightProfile, smoothstep(0.0, 0.07, hNorm) * smoothstep(0.24, 0.10, hNorm) * shelfCloud * 0.95);
    }

    // 1. Gentle Local Front-Coupled Swirl Advection (cyclonic comma & hurricane spiral curvature!)
    vec3 advU = u;
    for (int i = 0; i < 6; i++) {
      vec4 pc = uPressureCenters[i];
      if (pc.w >= -0.15) continue;
      float cosA = clamp(dot(u, pc.xyz), -1.0, 1.0);
      float ang = acos(cosA);
      if (ang > 0.65) continue;
      float falloff = exp(-pow(ang / 0.36, 2.0));
      float hemiSign = pc.y >= 0.0 ? 1.0 : -1.0;
      // Bounded smooth spiral curl (never over-twists noise cells into tight ribbons!)
      float twist = clamp(falloff * (-pc.w) * 0.72, 0.0, 0.92) * hemiSign;
      vec3 k = pc.xyz;
      float ct = cos(twist);
      float st = sin(twist);
      advU = advU * ct + cross(k, advU) * st + k * dot(k, advU) * (1.0 - ct);
    }

    // Smooth planetary detail drift: gentle breeze overhead at sea level, and locked closely to real synoptic
    // storm motion from Space Orbit so clouds move as coherent systems rather than UV-sliding inside a fixed mask!
    float spinAng = -uCloudSpin * mix(1.0, 0.06, uOrbitBlend);
    float cs = cos(spinAng);
    float sn = sin(spinAng);
    vec3 rotU = vec3(advU.x * cs - advU.z * sn, advU.y, advU.x * sn + advU.z * cs);

    // Subtle uniform anvil shear at high altitudes (constant across cloud types -> zero contour lines!)
    float jetLean = hNorm * hNorm * mix(0.032, 0.015, uOrbitBlend);
    rotU = normalize(rotU + vec3(rotU.z, 0.0, -rotU.x) * jetLean);

    // High-altitude icy Cirrus veil (hNorm 0.74..0.98) streaming off warm fronts & hurricane/storm anvils
    float cirrusDens = 0.0;
    if (hNorm > 0.72 && coverage > 0.18) {
      float cirBand = smoothstep(0.72, 0.85, hNorm) * smoothstep(0.99, 0.87, hNorm);
      float cirMask = max(smoothstep(0.52, 0.20, cloudType) * 0.60, smoothstep(0.68, 0.94, cloudType) * 0.80);
      vec3 cWarp = vec3(noise3(rotU * 11.0) - 0.5, 0.0, noise3(rotU * 11.0 + 7.1) - 0.5) * 0.12;
      vec3 cCoord = (rotU + cWarp) * vec3(20.0, 30.0, 20.0);
      float streak = noise3(cCoord) * 0.62 + noise3(cCoord * 2.1 + 4.1) * 0.38;
      cirrusDens = smoothstep(0.46, 0.82, streak) * cirBand * cirMask * smoothstep(0.18, 0.62, coverage) * 0.54;
    }

    if (heightProfile < 0.005) return cirrusDens;

    // CRITICAL: Keep spatialFreq and updraft SPATIALLY CONSTANT (uniform-only)!
    // Multiplying coordinates by spatially varying cloudType/precip creates concentric topographic contour rings!
    float spatialFreq = mix(10.5, 22.0, uOrbitBlend);

    // Gentle organic domain warp breaks up large uniform shapes without folding into lines
    vec3 wShift = vec3(
      noise3(rotU * 6.5 + vec3(1.7, 0.0, -2.3)) - 0.5,
      0.0,
      noise3(rotU * 6.5 + vec3(-4.1, 2.5, 3.2)) - 0.5
    ) * mix(0.018, 0.036, uOrbitBlend);
    vec3 warpedU = normalize(rotU + wShift);

    float updraft = uSimTime * 0.0045 * (1.0 - uOrbitBlend * 0.72);
    vec3 sp = warpedU * spatialFreq + vec3(0.0, hNorm * mix(2.0, 1.25, uOrbitBlend) - updraft, 0.0);

    // Blend broad stratus smoothness vs fine puffy cumulus via octave weights (NOT frequency scaling!)
    float puffyMix = clamp(0.16 + cloudType * 0.52, 0.16, 0.68);
    float fineMix = smoothstep(0.18, 0.65, cloudType);
    mat3 octR = getOctRot();
    float baseShape;
    if (detailed) {
      vec2 fbmPair = fbmCloud3D(sp, puffyMix);
      baseShape = mix(fbmPair.x, fbmPair.y, fineMix);
    } else {
      baseShape = noise3(sp) * 0.66 + billow3(octR * sp * 2.04) * 0.34;
    }

    // Coverage-driven density remap:
    // CRITICAL: threshold MUST approach >= 0.96 as coverage -> 0 (above max fbm peak!) AND density must
    // feather smoothly via smoothstep(0.01, 0.16, coverage) so clouds naturally thin into scattered wispy
    // puffs at high-pressure edges instead of getting scissor-cut at the coverage = 0.025 contour!
    float shaped = baseShape * heightProfile;
    float covEff = mix(coverage, pow(coverage, 1.05), uOrbitBlend);
    float threshold = mix(0.96, 0.11, pow(covEff, 0.70));
    float baseCloud = remap(shaped, threshold, threshold + mix(0.16, 0.34, covEff), 0.0, 1.0);
    baseCloud *= smoothstep(0.01, 0.18, coverage);
    if (baseCloud <= 0.002) return cirrusDens;

    // High-frequency cauliflower & wispy satellite erosion (also at spatially constant frequency!)
    if (detailed) {
      float detailMul = mix(2.9, 2.5, uOrbitBlend);
      vec3 ep = (octR * warpedU) * (spatialFreq * detailMul) + vec3(uSimTime * 0.014, hNorm * 3.4 - updraft * 1.2, -uSimTime * 0.011);
      float erodeN = mix(noise3(ep), billow3(octR * ep * 1.45), 0.55);
      float erodeAmt = mix(0.38, 0.22, precip) * (0.36 + 0.64 * hNorm);
      baseCloud = remap(baseCloud, (1.0 - erodeN) * erodeAmt, 1.0, 0.0, 1.0);
    }

    // Thick optical density boost for dense cumulonimbus & rain-bearing storm cores
    float opticalBoost = mix(1.02, 2.35, clamp(precip * 0.68 + cloudType * 0.42, 0.0, 1.0));
    return max(max(0.0, baseCloud) * opticalBoost, cirrusDens);
  }

  float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 0.05), 1.5));
  }

  void main() {
    vec3 sceneCol = texture2D(tColor, vUv).rgb;
    float rawDepth = texture2D(tDepth, vUv).r;

    // Reconstruct exact world-space camera ray
    vec4 clipFar = vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
    vec4 viewFar = uInvProj * clipFar;
    viewFar.xyz /= viewFar.w;
    vec3 viewDir = normalize(viewFar.xyz);
    vec3 rd = normalize((uCamWorld * vec4(viewDir, 0.0)).xyz);
    vec3 ro = uCamPos;

    bool hitsGeom = rawDepth < 0.99998;
    float sceneDist = 1e9;
    if (hitsGeom) {
      float ndcZ = rawDepth * 2.0 - 1.0;
      vec4 hitClip = vec4(vUv * 2.0 - 1.0, ndcZ, 1.0);
      vec4 hitView = uInvProj * hitClip;
      hitView.xyz /= hitView.w;
      sceneDist = length(hitView.xyz);
    }

    vec2 hitAtmo = intersectSphere(ro, rd, ATMO_R);
    if (hitAtmo.y <= 0.0) {
      gl_FragColor = vec4(sceneCol, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      return;
    }

    float tStart = max(0.0, hitAtmo.x);
    float tEnd = min(hitAtmo.y, sceneDist);

    if (tEnd <= tStart + 0.05) {
      gl_FragColor = vec4(sceneCol, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      return;
    }

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

    // =========================================================================
    // 1. Crisp, Realistic Planetary Rayleigh/Mie Atmosphere (Locally Weather-Aware!)
    // =========================================================================
    const int ATMO_STEPS = 12;
    float atmoDt = (tEnd - tStart) / float(ATMO_STEPS);
    float cosSun = dot(rd, uSunDir);
    float phaseR = 0.75 * (1.0 + cosSun * cosSun);
    float phaseM = hgPhase(cosSun, 0.74) * 1.45;

    vec3 betaR = vec3(0.00028, 0.00068, 0.00168);
    float betaM = mix(0.00012, 0.00044, uHaze);
    float H_R = 94.0;
    float H_M = 40.0;

    vec3 rayleighSum = vec3(0.0);
    vec3 mieSum = vec3(0.0);
    vec3 skyFillSum = vec3(0.0);
    vec3 rainScatter = vec3(0.0);
    float rainTrans = 1.0;
    float optDepthR = 0.0;
    float optDepthM = 0.0;

    float rCam = length(ro);
    bool belowCloudTop = rCam < uCloudRMax + 220.0;

    for (int i = 0; i < ATMO_STEPS; i++) {
      float t = tStart + (float(i) + ign) * atmoDt;
      vec3 p = ro + rd * t;
      float rP = length(p);
      float alt = max(0.0, rP - PLANET_R);

      float dR = exp(-alt / H_R) * atmoDt;
      float dM = exp(-alt / H_M) * atmoDt;
      optDepthR += dR;
      optDepthM += dM;

      vec3 uP = p / rP;
      vec2 eqP = dirToEquirectUV(uP);
      vec4 localWx = texture2D(uWeatherTex, eqP);
      vec4 localTh = texture2D(uThermalTex, eqP);
      float localCov = localWx.r;
      float localPrecip = localWx.b;
      float localSeaFog = localTh.b;

      float sunDotP = dot(uP, uSunDir);
      float sunDay = smoothstep(-0.20, 0.24, sunDotP);
      // Silky-smooth C-infinity Gaussian twilight bell centered just above horizon (zero terminator kink!)
      float sunTwi = exp(-pow((sunDotP - 0.01) / 0.105, 2.0)) * smoothstep(-0.26, -0.10, sunDotP);

      vec3 sunTint = mix(vec3(1.0, 0.96, 0.92), vec3(1.0, 0.42, 0.16), sunTwi);
      vec3 viewTrans = exp(-(betaR * optDepthR * 0.42 + vec3(betaM * optDepthM * 0.55)));

      float clearBlueMask = 1.0 - localCov * 0.52;
      rayleighSum += viewTrans * sunTint * dR * sunDay * (0.42 + 0.58 * clearBlueMask);
      mieSum += viewTrans * sunTint * dM * (sunDay + sunTwi * 0.65);

      vec3 dayFill = mix(vec3(0.20, 0.44, 0.80), vec3(0.24, 0.29, 0.35), clamp(localCov * 0.72 + localPrecip * 0.28, 0.0, 1.0));
      vec3 fillCol = mix(dayFill, vec3(0.88, 0.42, 0.20), sunTwi * (1.0 - localCov * 0.45) * 0.85);
      skyFillSum += viewTrans * fillCol * dR * (sunDay * 0.00058 + sunTwi * 0.00034);

      float moonVis = smoothstep(-0.08, 0.22, dot(uP, uMoonDir)) * (1.0 - sunDay * 0.85) * uMoonPhase;
      skyFillSum += viewTrans * vec3(0.03, 0.06, 0.13) * dR * moonVis * 0.00024;
    }

    // 1C. Dedicated High-Resolution Near-Surface Volumetric March for Sea-Fog Banks & Rain/Snow Curtains!
    // Intersects the thin [PLANET_R, PLANET_R + 142m] marine layer so grazing helm rays sample at ~15-60m resolution
    // instead of skipping thin 0-64m advection fog banks inside the coarse 12-step planetary atmosphere loop.
    if (belowCloudTop) {
      vec2 hitNear = intersectSphere(ro, rd, PLANET_R + 142.0);
      if (hitNear.y > 0.0) {
        float nStart = max(tStart, max(0.0, hitNear.x));
        float nEnd = min(tEnd, min(hitNear.y, nStart + 1500.0));
        if (nEnd > nStart + 2.0) {
          const int NEAR_STEPS = 16;
          float nDt = (nEnd - nStart) / float(NEAR_STEPS);
          for (int j = 0; j < NEAR_STEPS; j++) {
            float tN = nStart + (float(j) + ign) * nDt;
            vec3 pN = ro + rd * tN;
            float rN = length(pN);
            float altN = max(0.0, rN - PLANET_R);
            if (altN > 140.0) continue;

            vec3 uN = pN / rN;
            vec2 eqN = dirToEquirectUV(uN);
            vec4 nearWx = texture2D(uWeatherTex, eqN);
            vec4 nearTh = texture2D(uThermalTex, eqN);
            float nearPrecip = nearWx.b;
            float nearSeaFog = nearTh.b;
            if (nearPrecip <= 0.34 && nearSeaFog <= 0.08) continue;

            float sunDotN = dot(uN, uSunDir);
            float sunDayN = smoothstep(-0.20, 0.24, sunDotN);
            float sunTwiN = exp(-pow((sunDotN - 0.01) / 0.105, 2.0)) * smoothstep(-0.26, -0.10, sunDotN);

            // Visible Rain / Snow Squall Curtains beneath dense storm cores
            if (altN < 135.0 && nearPrecip > 0.34 && tN > 10.0) {
              float localSnow = texture2D(uExtraWeatherTex, eqN).g;
              float rainBand = smoothstep(0.34, 0.80, nearPrecip) * (1.0 - smoothstep(105.0, 135.0, altN));
              float streak = noise3(uN * 85.0 + vec3(0.0, altN * 0.015 + uSimTime * (0.24 - localSnow * 0.16), 0.0));
              float squallVeil = smoothstep(0.52, 0.92, nearPrecip) * (0.0018 + localSnow * 0.0014);
              float rainDens = rainBand * (smoothstep(0.24, 0.78, streak) * 0.0021 + squallVeil);
              float rSigma = rainDens * nDt;
              float rStepT = exp(-rSigma);
              vec3 rainCol = mix(vec3(0.02, 0.03, 0.05), mix(vec3(0.24, 0.29, 0.35), vec3(0.72, 0.78, 0.86), localSnow), sunDayN);
              rainScatter += rainTrans * rainCol * (1.0 - rStepT);
              rainTrans *= rStepT;
            }

            // Localized Marine Advection Sea-Fog & Arctic Sea Smoke Banks (0..64m)
            if (altN < 68.0 && nearSeaFog > 0.08 && tN > 6.0) {
              float fogHeight = (1.0 - smoothstep(18.0, 64.0, altN)) * smoothstep(0.08, 0.65, nearSeaFog);
              float wisp = noise3(uN * 42.0 + vec3(uSimTime * 0.014, altN * 0.04, -uSimTime * 0.011));
              float bankDens = fogHeight * (0.45 + 0.75 * smoothstep(0.22, 0.82, wisp)) * 0.0046;
              float fSigma = bankDens * nDt;
              float fStepT = exp(-fSigma);
              vec3 fogCol = mix(vec3(0.025, 0.04, 0.065), vec3(0.68, 0.75, 0.82), sunDayN);
              fogCol = mix(fogCol, vec3(0.84, 0.54, 0.36), sunTwiN * 0.55);
              rainScatter += rainTrans * fogCol * (1.0 - fStepT);
              rainTrans *= fStepT;
            }
            if (rainTrans < 0.02) break;
          }
        }
      }
    }

    vec3 rawAtmo = (rayleighSum * betaR * phaseR + mieSum * vec3(betaM) * phaseM) * 1.45 + skyFillSum;
    vec3 atmoColor = rawAtmo / (1.0 + rawAtmo * 0.65);

    float nearClear = hitsGeom ? smoothstep(90.0, 720.0, sceneDist) : 1.0;
    float atmoOptical = optDepthR * 0.00145 + optDepthM * mix(0.00032, 0.00095, uHaze);
    float atmoTrans = exp(-atmoOptical * nearClear);

    float skyDayCover = (!hitsGeom) ? clamp(length(atmoColor) * 1.55, 0.0, 0.97) : 0.0;
    atmoTrans = min(atmoTrans, 1.0 - skyDayCover);

    // =========================================================================
    // 2. Multi-Scattering 3D Spherical Volumetric Clouds (Frostbite/Nubis Model)
    //    - 3-Octave Wrenninge/Hillaire multi-scattering + raindrop storm absorption
    //    - Genuine dark gunmetal/charcoal storm bellies vs pewter stratus vs crisp white cumulus
    //    - Adaptive sleek planetary shell from Orbit with 3D cloud-top relief & wispy cirrus!
    // =========================================================================
    vec3 cloudScatter = vec3(0.0);
    float cloudTrans = 1.0;

    vec2 hitCMin = intersectSphere(ro, rd, uCloudRMin);
    vec2 hitCMax = intersectSphere(ro, rd, uCloudRMax);

    float cStart = -1.0;
    float cEnd = -1.0;

    if (rCam < uCloudRMin) {
      if (hitCMin.y > 0.0 && hitCMax.y > hitCMin.y) {
        cStart = max(0.0, hitCMin.y);
        cEnd = hitCMax.y;
      }
    } else if (rCam <= uCloudRMax) {
      cStart = 0.0;
      cEnd = hitCMin.x > 0.0 ? hitCMin.x : hitCMax.y;
    } else {
      if (hitCMax.y > 0.0) {
        cStart = max(0.0, hitCMax.x);
        cEnd = hitCMin.x > 0.0 ? hitCMin.x : hitCMax.y;
      }
    }

    if (cEnd > cStart + 1.5 && cStart < tEnd) {
      cEnd = min(cEnd, tEnd);
      cEnd = min(cEnd, cStart + 1500.0);

      const int CLOUD_STEPS = 48;
      float cDt = (cEnd - cStart) / float(CLOUD_STEPS);
      float shellThick = max(uCloudRMax - uCloudRMin, 1.0);
      // Forward silver-lining + warm back-scatter dual-lobe Henyey-Greenstein phase (per octave!)
      float pFwd0 = hgPhase(cosSun, 0.72);
      float pBck0 = hgPhase(cosSun, -0.26);
      float phase0 = mix(pFwd0, pBck0, 0.28);
      float phase1 = mix(hgPhase(cosSun, 0.36), 0.25 / PI, 0.45);
      float phase2 = 0.25 / PI;
      float fwdSun = smoothstep(-0.2, 0.85, cosSun);
      float cosMoon = dot(rd, uMoonDir);
      float moonPhaseFn = 0.45 + 1.15 * mix(hgPhase(cosMoon, 0.45), 0.25 / PI, 0.5);

      bool wasEmpty = true;

      for (int i = 0; i < CLOUD_STEPS; i++) {
        float t = cStart + (float(i) + ign) * cDt;
        vec3 p = ro + rd * t;
        vec4 wx;
        vec4 ex;
        float dens = sampleSphericalCloud(p, true, wx, ex);

        if (dens > 0.004) {
          // 1-step entry refinement smooths the outer cloud isosurface (eliminates contour-ring stepping from orbit!)
          if (wasEmpty && i > 0) {
            vec4 hWx;
            vec4 hEx;
            float midD = sampleSphericalCloud(p - rd * (cDt * 0.5), false, hWx, hEx);
            dens = mix(dens, 0.5 * (dens + midD), 0.65);
          }
          wasEmpty = false;

          // Soft ray-entry/exit feathering eliminates grazing step-slice edges from Stratosphere & Orbit
          float edgeFade = smoothstep(cStart, cStart + cDt * 1.4, t) * smoothstep(cEnd, cEnd - cDt * 1.4, t);
          dens *= (0.35 + 0.65 * edgeFade);
          vec3 uP = normalize(p);
          float precip = wx.b;
          float cloudType = wx.g;
          float snowFrac = ex.g;
          float sunElev = dot(uP, uSunDir);
          float dayF = smoothstep(-0.20, 0.24, sunElev);
          float twiF = exp(-pow((sunElev - 0.01) / 0.105, 2.0)) * smoothstep(-0.26, -0.10, sunElev);
          float sunVis = smoothstep(-0.14, 0.12, sunElev);
          float moonF = smoothstep(-0.08, 0.24, dot(uP, uMoonDir)) * (1.0 - dayF * 0.85) * uMoonPhase;

          float hNorm = clamp((length(p) - uCloudRMin) / shellThick, 0.0, 1.0);

          // Raindrop/graupel absorption inside active storm cores (Nubis/Frostbite storm-darkening physics!)
          float rainCore = clamp(precip * (1.0 - snowFrac * 0.42), 0.0, 1.0);
          float overcastF = clamp(smoothstep(0.45, 0.95, wx.r) * (1.0 - smoothstep(0.55, 0.85, cloudType)) * 0.55, 0.0, 0.65);
          float bellyWeight = 1.0 - smoothstep(0.28, 0.84, hNorm);
          float sigmaSun = mix(1.45, 3.65, clamp(rainCore * 0.85 + overcastF * 0.35, 0.0, 1.0));
          float aOct = mix(0.56, 0.24, rainCore * (0.45 + 0.55 * bellyWeight));

          // Independent, continuous Sun & Moon light marches (NEVER a hard boolean flip across the terminator!)
          vec4 dWx;
          vec4 dEx;
          float sunLightE = 0.0;
          if (sunVis > 0.002) {
            float lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.065), false, dWx, dEx) * 0.35
                           + sampleSphericalCloud(p + uSunDir * (shellThick * 0.165), false, dWx, dEx) * 0.65
                           + sampleSphericalCloud(p + uSunDir * (shellThick * 0.340), false, dWx, dEx) * 0.95
                           + sampleSphericalCloud(p + uSunDir * (shellThick * 0.620), false, dWx, dEx) * 1.15
                           + sampleSphericalCloud(p + uSunDir * (shellThick * 1.020), false, dWx, dEx) * 1.25;
            float tauS = lDensSun * sigmaSun;
            float msS = exp(-tauS) * (0.45 + 2.4 * phase0)
                      + aOct * exp(-tauS * 0.42) * (0.45 + 2.1 * phase1)
                      + (aOct * aOct) * exp(-tauS * 0.16) * (0.55 + 1.4 * phase2);
            float powder = 1.0 - exp(-dens * 2.2);
            float powderMix = mix(0.18, 0.55, fwdSun) * (1.0 - rainCore * 0.65);
            sunLightE = mix(msS, msS * (0.45 + 1.15 * powder), powderMix);
          }

          float moonLightE = 0.0;
          if (moonF > 0.005) {
            float lDensMoon = sampleSphericalCloud(p + uMoonDir * (shellThick * 0.16), false, dWx, dEx) * 0.85
                            + sampleSphericalCloud(p + uMoonDir * (shellThick * 0.52), false, dWx, dEx) * 1.35;
            float tauM = lDensMoon * sigmaSun * 0.85;
            moonLightE = (exp(-tauM) + 0.42 * exp(-tauM * 0.35)) * moonPhaseFn;
          }

          // Direction-independent upward sky occlusion (zero sun/moon terminator seam!)
          float upDens = sampleSphericalCloud(p + uP * (shellThick * 0.26), false, dWx, dEx);

          // Weather-driven Cloud Albedo Tint (distinct from BOTH sea level AND above/orbit!):
          //  - Fair cumulus & cirrus: crisp bright sunlit white (0.98)
          //  - Overcast stratus / light rain: cool pewter-grey (0.64..0.72)
          //  - Heavy rainstorms / squalls / hurricane cores: brooding slate-grey even from above (0.44..0.58),
          //    deep charcoal underneath (0.18..0.28), with bright highlights only on highest sun-facing peaks!
          vec3 fairAlbedo  = vec3(0.98, 0.98, 0.99);
          vec3 stratAlbedo = vec3(0.62, 0.67, 0.74);
          vec3 stormBelly  = mix(vec3(0.18, 0.22, 0.30), vec3(0.50, 0.55, 0.64), snowFrac);
          vec3 stormTop    = mix(vec3(0.46, 0.51, 0.59), vec3(0.76, 0.80, 0.87), snowFrac);
          // Highest sun-facing anvil peaks catch a subtle pale silver-cream rim while the storm deck stays moody grey
          float peakHighlight = smoothstep(0.74, 0.96, hNorm) * smoothstep(0.10, 0.55, sunElev) * (1.0 - rainCore * 0.45);
          vec3 stormAlbedo = mix(stormBelly, stormTop, smoothstep(0.24, 0.84, hNorm)) + vec3(0.14, 0.14, 0.13) * peakHighlight;
          vec3 cloudAlbedo = mix(fairAlbedo, stratAlbedo, overcastF * (1.0 - rainCore * 0.65));
          cloudAlbedo = mix(cloudAlbedo, stormAlbedo, clamp(rainCore * (0.76 + 0.24 * bellyWeight), 0.0, 1.0));

          // Calibrated HDR Sun/Moon irradiance
          float orbitLitScale = mix(1.0, 0.72, uOrbitBlend);
          vec3 sunLight = mix(vec3(1.0, 0.36, 0.11), vec3(1.0, 0.97, 0.93), smoothstep(-0.04, 0.34, sunElev))
                          * sunVis * 1.15 * orbitLitScale;
          vec3 moonLight = vec3(0.20, 0.33, 0.58) * moonF * 0.58 * orbitLitScale;

          // Sky-to-ground vertical ambient gradient with rich storm contrast & smooth twilight blend
          vec3 clearTop = vec3(0.56, 0.66, 0.80);
          vec3 stormAmbTop = vec3(0.22, 0.27, 0.34);
          vec3 ambTop = mix(vec3(0.018, 0.032, 0.068), mix(clearTop, stormAmbTop, clamp(rainCore * 0.92 + overcastF * 0.55, 0.0, 1.0)), dayF);
          ambTop = mix(ambTop, vec3(0.92, 0.42, 0.18), twiF * 0.68);

          vec3 clearBot = vec3(0.24, 0.32, 0.44);
          vec3 stormAmbBot = mix(vec3(0.038, 0.052, 0.082), vec3(0.16, 0.19, 0.25), snowFrac);
          vec3 ambBot = mix(vec3(0.008, 0.013, 0.026), mix(clearBot, stormAmbBot, clamp(rainCore * 0.95 + overcastF * 0.55, 0.0, 1.0)), dayF);
          ambBot = mix(ambBot, vec3(0.22, 0.11, 0.18), twiF * 0.48);

          float vertAO = mix(0.36, 1.0, smoothstep(0.0, 0.72, hNorm)) * exp(-upDens * mix(0.42, 0.95, rainCore));
          vec3 ambCol = mix(ambBot, ambTop, smoothstep(0.06, 0.80, hNorm)) * (0.48 + 0.52 * vertAO) * mix(1.0, 0.72, uOrbitBlend);

          // Balanced orbital extinction so rays integrate smoothly over 6-10 steps (zero wood-grain contour bands!)
          float thickComp = 264.0 / shellThick;
          float extCoeff = mix(0.026, 0.052, clamp(rainCore * 0.70 + cloudType * 0.30, 0.0, 1.0)) * mix(1.0, thickComp * 0.46, uOrbitBlend);
          float sigma = dens * cDt * extCoeff;
          float sTrans = exp(-sigma);

          // Intra-cloud & Cloud-to-Sea Volumetric Lightning Illumination
          vec3 lightningGlow = vec3(0.0);
          for (int k = 0; k < MAX_LIGHTNING; k++) {
            vec4 lfA = uLightningA[k];
            if (lfA.w <= 0.01) continue;
            vec4 lfB = uLightningB[k];
            float angL = acos(clamp(dot(uP, lfA.xyz), -1.0, 1.0));
            float radL = max(lfB.z, 0.03);
            if (angL < radL * 2.8) {
              float radialFall = exp(-pow(angL / radL, 2.0));
              float altDiff = abs((length(p) - PLANET_R) - lfB.x * (shellThick / 264.0));
              float vertFall = exp(-pow(altDiff / max(shellThick * 0.55, 50.0), 2.0));
              lightningGlow += vec3(0.76, 0.88, 1.0) * (lfA.w * radialFall * vertFall * 4.2);
            }
          }

          vec3 stepCol = cloudAlbedo * (ambCol * 0.74 + sunLight * sunLightE + moonLight * moonLightE) + lightningGlow;
          cloudScatter += cloudTrans * stepCol * (1.0 - sTrans);
          cloudTrans *= sTrans;
          if (cloudTrans < 0.018) {
            cloudTrans = 0.0;
            break;
          }
        } else {
          wasEmpty = true;
        }
      }
    }

    // Composite scene + localized rain curtains + dense volumetric clouds + thin planetary atmosphere!
    vec3 sceneWithRain = sceneCol * rainTrans + rainScatter;
    vec3 litScene = sceneWithRain * (atmoTrans * cloudTrans);
    vec3 finalCol = litScene + cloudScatter + atmoColor * (0.30 + 0.70 * cloudTrans) * nearClear;

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createAtmospherePostPass(): AtmospherePostPass {
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  const material = new THREE.ShaderMaterial({
    vertexShader: POST_VERTEX_SHADER,
    fragmentShader: POST_FRAGMENT_SHADER,
    depthWrite: false,
    depthTest: false,
    uniforms: {
      tColor: { value: null },
      tDepth: { value: null },
      uWeatherTex: { value: null },
      uExtraWeatherTex: { value: null },
      uThermalTex: { value: null },
      uInvProj: { value: new THREE.Matrix4() },
      uCamWorld: { value: new THREE.Matrix4() },
      uCamPos: { value: new THREE.Vector3() },
      uSunDir: { value: new THREE.Vector3(0.5, 0.4, 0.7) },
      uMoonDir: { value: new THREE.Vector3(-0.5, 0.3, -0.7) },
      uMoonPhase: { value: 0.8 },
      uHaze: { value: 0.24 },
      uCloudSpin: { value: 0.0 },
      uSimTime: { value: 0.0 },
      uCloudRMin: { value: PLANET_RADIUS + CLOUD_ALT_MIN - 24.0 },
      uCloudRMax: { value: PLANET_RADIUS + CLOUD_ALT_MAX },
      uOrbitBlend: { value: 0.0 },
      uPressureCenters: {
        value: [
          new THREE.Vector4(0, 1, 0, 0),
          new THREE.Vector4(0, 1, 0, 0),
          new THREE.Vector4(0, 1, 0, 0),
          new THREE.Vector4(0, 1, 0, 0),
          new THREE.Vector4(0, 1, 0, 0),
          new THREE.Vector4(0, 1, 0, 0),
        ],
      },
      uLightningA: {
        value: Array.from({ length: MAX_LIGHTNING_FLASHES }, () => new THREE.Vector4(0, 1, 0, 0)),
      },
      uLightningB: {
        value: Array.from({ length: MAX_LIGHTNING_FLASHES }, () => new THREE.Vector4(180, 0, 0.08, 0)),
      },
    },
  });

  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  scene.add(quad);

  return {
    scene,
    camera,
    material,
    update(sim, mainCamera, colorTex, depthTex, weatherTex, extraWeatherTex, thermalTex, cloudSpinRad) {
      const u = material.uniforms;
      const atmo = sim.getAtmosphere();
      u.tColor.value = colorTex;
      u.tDepth.value = depthTex;
      u.uWeatherTex.value = weatherTex;
      u.uExtraWeatherTex.value = extraWeatherTex;
      u.uThermalTex.value = thermalTex;
      u.uInvProj.value.copy(mainCamera.projectionMatrixInverse);
      u.uCamWorld.value.copy(mainCamera.matrixWorld);
      u.uCamPos.value.copy(mainCamera.position);

      u.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      u.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      u.uMoonPhase.value = atmo.moonPhase;
      u.uHaze.value = atmo.haze;
      u.uCloudSpin.value = cloudSpinRad;
      u.uSimTime.value = sim.simTimeSec;

      // Smoothly hug clouds closer to Earth's surface when climbing into Stratosphere & Space Orbit!
      const camAlt = Math.max(0, mainCamera.position.length() - PLANET_RADIUS);
      const tOrb = Math.min(1, Math.max(0, (camAlt - 650) / 1850));
      const orbitBlend = tOrb * tOrb * (3 - 2 * tOrb);
      u.uOrbitBlend.value = orbitBlend;
      const localMin = PLANET_RADIUS + CLOUD_ALT_MIN - 24.0;
      const localMax = PLANET_RADIUS + CLOUD_ALT_MAX;
      const orbitMin = PLANET_RADIUS + 28.0;
      const orbitMax = PLANET_RADIUS + 112.0;
      u.uCloudRMin.value = localMin + (orbitMin - localMin) * orbitBlend;
      u.uCloudRMax.value = localMax + (orbitMax - localMax) * orbitBlend;

      const pcs = u.uPressureCenters.value as THREE.Vector4[];
      const srcP = sim.pressure.gpuCenters;
      for (let i = 0; i < 6; i++) {
        const b = i * 4;
        pcs[i].set(srcP[b], srcP[b + 1], srcP[b + 2], srcP[b + 3]);
      }

      const lA = u.uLightningA.value as THREE.Vector4[];
      const lB = u.uLightningB.value as THREE.Vector4[];
      const srcLA = sim.lightning.gpuFlashA;
      const srcLB = sim.lightning.gpuFlashB;
      for (let i = 0; i < MAX_LIGHTNING_FLASHES; i++) {
        const b = i * 4;
        lA[i].set(srcLA[b], srcLA[b + 1], srcLA[b + 2], srcLA[b + 3]);
        lB[i].set(srcLB[b], srcLB[b + 1], srcLB[b + 2], srcLB[b + 3]);
      }
    },
  };
}
