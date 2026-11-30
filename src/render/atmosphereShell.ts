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

  // Cauliflower billow lobe function (inverted-ridge Perlin-Worley style puffiness!)
  float billow3(vec3 p) {
    float n = noise3(p);
    float b = 1.0 - abs(n * 2.0 - 1.0);
    return b * b;
  }

  float fbmBillow3D(vec3 p, float puffyMix) {
    float v = 0.0;
    float a = 0.54;
    for (int i = 0; i < 4; i++) {
      float n = noise3(p);
      float b = 1.0 - abs(n * 2.0 - 1.0);
      v += a * mix(n, b * b, puffyMix);
      p = p * 2.08 + vec3(13.7, -8.3, 9.5);
      a *= 0.48;
    }
    return v;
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

    // 1. Local Front-Coupled Swirl Advection (cyclonic comma & hurricane spiral curvature!)
    vec3 advU = u;
    for (int i = 0; i < 6; i++) {
      vec4 pc = uPressureCenters[i];
      if (pc.w >= -0.15) continue;
      float cosA = clamp(dot(u, pc.xyz), -1.0, 1.0);
      float ang = acos(cosA);
      if (ang > 0.70) continue;
      float falloff = exp(-pow(ang / 0.35, 2.0));
      float hemiSign = pc.y >= 0.0 ? 1.0 : -1.0;
      // Stronger spiral curl in tight storm cores without distorting distant calm air
      float twist = falloff * (-pc.w) * (1.35 + 0.12 * sin(uSimTime * 0.02)) * hemiSign;
      vec3 k = pc.xyz;
      float ct = cos(twist);
      float st = sin(twist);
      advU = advU * ct + cross(k, advU) * st + k * dot(k, advU) * (1.0 - ct);
    }

    // Smooth planetary detail drift (zero differential latitudinal shear -> zero streaking at 1200x!)
    float spinAng = -uCloudSpin;
    float cs = cos(spinAng);
    float sn = sin(spinAng);
    vec3 rotU = vec3(advU.x * cs - advU.z * sn, advU.y, advU.x * sn + advU.z * cs);

    // Subtle anvil horizontal shear at high altitudes (storm tops lean forward with jet stream)
    float jetLean = hNorm * hNorm * mix(0.042, 0.022, uOrbitBlend) * (0.4 + cloudType);
    rotU = normalize(rotU + vec3(rotU.z, 0.0, -rotU.x) * jetLean);

    // High-altitude icy Cirrus veil (hNorm 0.74..0.98) streaming off warm fronts & hurricane/storm anvils
    float cirrusDens = 0.0;
    if (hNorm > 0.72 && coverage > 0.18) {
      float cirBand = smoothstep(0.72, 0.85, hNorm) * smoothstep(0.99, 0.87, hNorm);
      float cirMask = max(smoothstep(0.52, 0.20, cloudType) * 0.65, smoothstep(0.68, 0.94, cloudType) * 0.85);
      // Domain-warped fibrous silk streaks
      vec3 cWarp = vec3(noise3(rotU * 14.0) - 0.5, 0.0, noise3(rotU * 14.0 + 7.1) - 0.5) * 0.16;
      vec3 cCoord = (rotU + cWarp) * vec3(24.0, 38.0, 24.0);
      float streak = noise3(cCoord) * 0.62 + noise3(cCoord * 2.3 + 4.1) * 0.38;
      cirrusDens = smoothstep(0.46, 0.82, streak) * cirBand * cirMask * smoothstep(0.18, 0.62, coverage) * 0.58;
    }

    if (heightProfile < 0.005) return cirrusDens;

    // Cloud scale adapts smoothly from dramatic navigable towers at sea level to crisp satellite resolution from space!
    float localFreq = mix(8.5, 13.8, smoothstep(0.15, 0.55, cloudType)) - smoothstep(0.65, 0.98, cloudType) * 2.0;
    float orbitFreq = mix(19.0, 31.0, smoothstep(0.15, 0.65, cloudType));
    float spatialFreq = mix(localFreq, orbitFreq, uOrbitBlend);

    // Subtle organic domain warp breaks up uniform grid/blob look from orbit into fibrous meteorological bands!
    vec3 wShift = vec3(
      noise3(rotU * 7.5 + vec3(1.7, 0.0, -2.3)) - 0.5,
      0.0,
      noise3(rotU * 7.5 + vec3(-4.1, 2.5, 3.2)) - 0.5
    ) * mix(0.025, 0.068, uOrbitBlend);
    vec3 warpedU = normalize(rotU + wShift);

    // Active updraft boiling inside storm towers & cumulus
    float updraft = uSimTime * (0.010 + cloudType * 0.022 + precip * 0.020) * (1.0 - uOrbitBlend * 0.55);
    vec3 sp = warpedU * spatialFreq + vec3(0.0, hNorm * mix(2.1, 1.35, uOrbitBlend) - updraft, 0.0);

    float puffyMix = clamp(0.18 + cloudType * 0.58, 0.15, 0.78);
    float baseShape = detailed ? fbmBillow3D(sp, puffyMix) : (noise3(sp) * 0.64 + billow3(sp * 2.05) * 0.36);

    // Coverage-driven density remap (from orbit, slightly crisper cutoff reveals distinct spiral arms & clear eyes!)
    float shaped = baseShape * heightProfile;
    float covEff = mix(coverage, pow(coverage, 1.08), uOrbitBlend);
    float threshold = mix(0.62, 0.12, pow(covEff, 0.86));
    float baseCloud = remap(shaped, threshold, threshold + mix(0.24, 0.34, covEff), 0.0, 1.0);
    if (baseCloud <= 0.002) return cirrusDens;

    // High-frequency cauliflower & wispy satellite erosion
    if (detailed) {
      float detailMul = mix(3.1, 2.6, uOrbitBlend);
      vec3 ep = warpedU * (spatialFreq * detailMul) + vec3(uSimTime * 0.016, hNorm * 3.8 - updraft * 1.3, -uSimTime * 0.012);
      float erodeN = mix(noise3(ep), billow3(ep * 1.45), 0.62);
      float erodeAmt = mix(0.40, 0.24, precip) * (0.38 + 0.62 * hNorm);
      baseCloud = remap(baseCloud, (1.0 - erodeN) * erodeAmt, 1.0, 0.0, 1.0);
    }

    // Thick optical density boost for dense cumulonimbus & rain-bearing storm cores
    float opticalBoost = mix(1.02, 2.45, clamp(precip * 0.68 + cloudType * 0.42, 0.0, 1.0));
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
      float sunDay = smoothstep(-0.16, 0.22, sunDotP);
      float sunTwi = smoothstep(-0.18, -0.01, sunDotP) * (1.0 - smoothstep(0.04, 0.28, sunDotP));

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

      // 1A. Visible Rain / Snow Squall Curtains & Visibility Fronts beneath dense storm cores!
      if (belowCloudTop && alt < 135.0 && localPrecip > 0.34 && t > 14.0 && t < 1550.0) {
        float localSnow = texture2D(uExtraWeatherTex, eqP).g;
        float rainBand = smoothstep(0.34, 0.80, localPrecip) * (1.0 - smoothstep(105.0, 135.0, alt));
        float streak = noise3(uP * 85.0 + vec3(0.0, alt * 0.015 + uSimTime * (0.24 - localSnow * 0.16), 0.0));
        float squallVeil = smoothstep(0.52, 0.92, localPrecip) * (0.0018 + localSnow * 0.0014);
        float rainDens = rainBand * (smoothstep(0.24, 0.78, streak) * 0.0021 + squallVeil);
        float rSigma = rainDens * atmoDt;
        float rStepT = exp(-rSigma);
        vec3 rainCol = mix(vec3(0.02, 0.03, 0.05), mix(vec3(0.24, 0.29, 0.35), vec3(0.72, 0.78, 0.86), localSnow), sunDay);
        rainScatter += rainTrans * rainCol * (1.0 - rStepT);
        rainTrans *= rStepT;
      }

      // 1B. Localized Marine Advection Sea-Fog Banks (warm air over cold Ekman upwelling water, 0..64m)!
      if (belowCloudTop && alt < 68.0 && localSeaFog > 0.08 && t > 8.0 && t < 1400.0) {
        float fogHeight = (1.0 - smoothstep(18.0, 64.0, alt)) * smoothstep(0.08, 0.65, localSeaFog);
        float wisp = noise3(uP * 42.0 + vec3(uSimTime * 0.014, alt * 0.04, -uSimTime * 0.011));
        float bankDens = fogHeight * (0.45 + 0.75 * smoothstep(0.22, 0.82, wisp)) * 0.0046;
        float fSigma = bankDens * atmoDt;
        float fStepT = exp(-fSigma);
        vec3 fogCol = mix(vec3(0.025, 0.04, 0.065), vec3(0.68, 0.75, 0.82), sunDay);
        fogCol = mix(fogCol, vec3(0.84, 0.54, 0.36), sunTwi * 0.55);
        rainScatter += rainTrans * fogCol * (1.0 - fStepT);
        rainTrans *= fStepT;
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

      const int CLOUD_STEPS = 44;
      float cDt = (cEnd - cStart) / float(CLOUD_STEPS);
      float shellThick = max(uCloudRMax - uCloudRMin, 1.0);
      // Forward silver-lining + warm back-scatter dual-lobe Henyey-Greenstein phase (per octave!)
      float pFwd0 = hgPhase(cosSun, 0.72);
      float pBck0 = hgPhase(cosSun, -0.26);
      float phase0 = mix(pFwd0, pBck0, 0.28);
      float phase1 = mix(hgPhase(cosSun, 0.36), 0.25 / PI, 0.45);
      float phase2 = 0.25 / PI;
      float fwdSun = smoothstep(-0.2, 0.85, cosSun);

      for (int i = 0; i < CLOUD_STEPS; i++) {
        float t = cStart + (float(i) + ign) * cDt;
        vec3 p = ro + rd * t;
        vec4 wx;
        vec4 ex;
        float dens = sampleSphericalCloud(p, true, wx, ex);

        if (dens > 0.004) {
          // Soft ray-entry/exit feathering eliminates grazing step-slice edges from Stratosphere & Orbit
          float edgeFade = smoothstep(cStart, cStart + cDt * 1.4, t) * smoothstep(cEnd, cEnd - cDt * 1.4, t);
          dens *= (0.35 + 0.65 * edgeFade);
          vec3 uP = normalize(p);
          float precip = wx.b;
          float cloudType = wx.g;
          float snowFrac = ex.g;
          float sunElev = dot(uP, uSunDir);
          float dayF = smoothstep(-0.14, 0.20, sunElev);
          float twiF = smoothstep(-0.18, -0.02, sunElev) * (1.0 - smoothstep(0.04, 0.26, sunElev));
          float moonF = smoothstep(-0.06, 0.22, dot(uP, uMoonDir)) * (1.0 - dayF * 0.85) * uMoonPhase;

          float hNorm = clamp((length(p) - uCloudRMin) / shellThick, 0.0, 1.0);

          // 5-step exponential sun light march scaled to shell thickness -> crisp 3D shadows on both
          // undersides (from sea level) AND overshooting storm-top turrets / spiral troughs (from Orbit!)
          vec3 keyDir = dayF > 0.05 ? uSunDir : uMoonDir;
          vec4 dWx;
          vec4 dEx;
          float lDens = sampleSphericalCloud(p + keyDir * (shellThick * 0.065), false, dWx, dEx) * 0.35
                      + sampleSphericalCloud(p + keyDir * (shellThick * 0.165), false, dWx, dEx) * 0.65
                      + sampleSphericalCloud(p + keyDir * (shellThick * 0.340), false, dWx, dEx) * 0.95
                      + sampleSphericalCloud(p + keyDir * (shellThick * 0.620), false, dWx, dEx) * 1.15
                      + sampleSphericalCloud(p + keyDir * (shellThick * 1.020), false, dWx, dEx) * 1.25;

          // Raindrop/graupel absorption inside active storm cores (Nubis/Frostbite storm-darkening physics!):
          //  - Fair cumulus (precip=0): high albedo (0.98), rich multi-scattering -> crisp white puffs
          //  - Overcast stratus (precip~0.4, low cloudType): cool pewter grey
          //  - Heavy rain/hurricane (precip~0.8-1.0): dark brooding charcoal/slate belly while sunlit anvil tips stay bright!
          float rainCore = clamp(precip * (1.0 - snowFrac * 0.42), 0.0, 1.0);
          float overcastF = clamp(smoothstep(0.45, 0.95, wx.r) * (1.0 - smoothstep(0.55, 0.85, cloudType)) * 0.55, 0.0, 0.65);
          float bellyWeight = 1.0 - smoothstep(0.28, 0.84, hNorm);

          // Optical depth toward the sun (higher extinction inside dense water-logged storm towers)
          float sigmaSun = mix(1.45, 3.65, clamp(rainCore * 0.85 + overcastF * 0.35, 0.0, 1.0));
          float tau = lDens * sigmaSun;

          // True 3-Octave Wrenninge / Hillaire Multi-Scattering Sum:
          // Multi-scatter energy retention aOct drops sharply inside dark rain-bearing storm cores!
          float aOct = mix(0.56, 0.24, rainCore * (0.45 + 0.55 * bellyWeight));
          float msDirect = exp(-tau) * (0.45 + 2.4 * phase0);
          float msOct1   = aOct * exp(-tau * 0.42) * (0.45 + 2.1 * phase1);
          float msOct2   = (aOct * aOct) * exp(-tau * 0.16) * (0.55 + 1.4 * phase2);
          float multiScatter = msDirect + msOct1 + msOct2;

          // Beer-Powder edge term (only brightens velvety backlit/cumulus ridges, never washes out dark storm bellies!)
          float powder = 1.0 - exp(-dens * 2.2);
          float powderMix = mix(0.18, 0.55, fwdSun) * (1.0 - rainCore * 0.65);
          float lightE = mix(multiScatter, multiScatter * (0.45 + 1.15 * powder), powderMix);

          // Weather-driven Cloud Albedo Tint (liquid rainstorms = bruised slate-charcoal; winter snow = misty pale grey-violet!)
          vec3 fairAlbedo  = vec3(0.98, 0.98, 0.99);
          vec3 stratAlbedo = vec3(0.72, 0.76, 0.82);
          vec3 stormBelly  = mix(vec3(0.24, 0.28, 0.36), vec3(0.56, 0.60, 0.68), snowFrac);
          vec3 stormTop    = mix(vec3(0.84, 0.86, 0.90), vec3(0.90, 0.92, 0.96), snowFrac);
          vec3 stormAlbedo = mix(stormBelly, stormTop, smoothstep(0.32, 0.86, hNorm));
          vec3 cloudAlbedo = mix(fairAlbedo, stratAlbedo, overcastF * (1.0 - rainCore));
          cloudAlbedo = mix(cloudAlbedo, stormAlbedo, rainCore * (0.55 + 0.45 * bellyWeight));

          // Calibrated HDR Sun/Moon irradiance so orbital cloud tops show sculpted 3D relief instead of blowing out flat white!
          float orbitLitScale = mix(1.0, 0.74, uOrbitBlend);
          vec3 sunLight = mix(vec3(1.0, 0.36, 0.11), vec3(1.0, 0.97, 0.93), smoothstep(-0.04, 0.34, sunElev))
                          * smoothstep(-0.10, 0.08, sunElev) * 1.18 * orbitLitScale;
          vec3 moonLight = vec3(0.22, 0.35, 0.62) * moonF * 0.65;

          // Sky-to-ground vertical ambient gradient with rich storm contrast:
          vec3 clearTop = vec3(0.56, 0.66, 0.80);
          vec3 stormAmbTop = vec3(0.34, 0.39, 0.46);
          vec3 ambTop = mix(vec3(0.018, 0.032, 0.068), mix(clearTop, stormAmbTop, clamp(rainCore * 0.8 + overcastF * 0.45, 0.0, 1.0)), dayF);
          ambTop = mix(ambTop, vec3(0.92, 0.42, 0.18), twiF * 0.78);

          vec3 clearBot = vec3(0.24, 0.32, 0.44);
          vec3 stormAmbBot = mix(vec3(0.038, 0.052, 0.082), vec3(0.16, 0.19, 0.25), snowFrac); // Deep moody storm belly!
          vec3 ambBot = mix(vec3(0.008, 0.013, 0.026), mix(clearBot, stormAmbBot, clamp(rainCore * 0.95 + overcastF * 0.55, 0.0, 1.0)), dayF);
          ambBot = mix(ambBot, vec3(0.22, 0.11, 0.18), twiF * 0.58);

          // Self-occlusion darkens crevices and lower cloud interiors even in diffuse ambient light
          float vertAO = mix(0.36, 1.0, smoothstep(0.0, 0.72, hNorm)) * exp(-lDens * mix(0.22, 0.55, rainCore));
          vec3 ambCol = mix(ambBot, ambTop, smoothstep(0.06, 0.80, hNorm)) * (0.48 + 0.52 * vertAO) * mix(1.0, 0.72, uOrbitBlend);

          // Extinction scales inversely with compressed orbital shell thickness so optical opacity stays physical at all altitudes!
          float thickComp = 264.0 / shellThick;
          float extCoeff = mix(0.028, 0.058, clamp(rainCore * 0.72 + cloudType * 0.32, 0.0, 1.0)) * mix(1.0, thickComp * 0.85, uOrbitBlend);
          float sigma = dens * cDt * extCoeff;
          float sTrans = exp(-sigma);

          // Intra-cloud & Cloud-to-Sea Volumetric Lightning Illumination (visible from sea level AND night orbit!)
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

          vec3 stepCol = cloudAlbedo * (ambCol * 0.74 + (sunLight + moonLight) * lightE) + lightningGlow;
          cloudScatter += cloudTrans * stepCol * (1.0 - sTrans);
          cloudTrans *= sTrans;
          if (cloudTrans < 0.018) {
            cloudTrans = 0.0;
            break;
          }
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
