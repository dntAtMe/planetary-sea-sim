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
  #define CLOUD_R_MIN ${(PLANET_RADIUS + CLOUD_ALT_MIN - 24.0).toFixed(1)}
  #define CLOUD_R_MAX ${(PLANET_RADIUS + CLOUD_ALT_MAX).toFixed(1)}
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
  float sampleSphericalCloud(vec3 p, bool detailed, out vec4 wxOut) {
    float r = length(p);
    float hNorm = (r - CLOUD_R_MIN) / (CLOUD_R_MAX - CLOUD_R_MIN);
    wxOut = vec4(0.0);
    if (hNorm <= 0.0 || hNorm >= 1.0) return 0.0;

    vec3 u = p / r;
    vec2 eqUV = dirToEquirectUV(u);
    vec4 wx = texture2D(uWeatherTex, eqUV);
    vec4 ex = texture2D(uExtraWeatherTex, eqUV);
    vec4 th = texture2D(uThermalTex, eqUV);
    wxOut = wx;
    float convBoost = smoothstep(0.55, 0.92, th.a) * 0.16 + ex.r * 0.08;
    float coverage = clamp(wx.r + convBoost, 0.0, 1.0);
    if (coverage < 0.025) return 0.0;

    float cloudType = clamp(wx.g + convBoost * 0.85, 0.0, 1.0);
    float precip = wx.b;
    float shelfCloud = ex.b;
    // Lowered Arcus Shelf Cloud along leading Cold Front gust edges (drops base ~24m lower!)
    float baseShift = mix(0.09, 0.0, clamp(shelfCloud * 1.4, 0.0, 1.0));
    float adjH = clamp((hNorm - baseShift) / max(1.0 - baseShift, 0.01), 0.0, 1.0);
    float heightProfile = cloudHeightGradient(adjH, cloudType);
    if (shelfCloud > 0.25 && hNorm < 0.22) {
      heightProfile = max(heightProfile, smoothstep(0.0, 0.07, hNorm) * smoothstep(0.24, 0.10, hNorm) * shelfCloud * 0.95);
    }
    if (heightProfile < 0.005) return 0.0;

    // 1. Local Front-Coupled Swirl & Zonal Wind Shear Advection (NEVER a single static global texture!)
    vec3 advU = u;
    for (int i = 0; i < 6; i++) {
      vec4 pc = uPressureCenters[i];
      if (pc.w >= -0.15) continue; // Only Low-pressure Cyclones swirl air cyclonically
      float cosA = clamp(dot(u, pc.xyz), -1.0, 1.0);
      float ang = acos(cosA);
      if (ang > 0.72) continue;
      float falloff = exp(-pow(ang / 0.38, 2.0));
      float hemiSign = pc.y >= 0.0 ? 1.0 : -1.0;
      // Swirl bands tighter near cyclone core + smoothly rotate with time!
      float twist = falloff * (-pc.w) * (1.25 + 0.14 * sin(uSimTime * 0.02)) * hemiSign;
      vec3 k = pc.xyz;
      float ct = cos(twist);
      float st = sin(twist);
      advU = advU * ct + cross(k, advU) * st + k * dot(k, advU) * (1.0 - ct);
    }

    // Smooth planetary billow drift (exact trade-wind westward vs westerly eastward transport is driven by uWeatherTex,
    // so rotating the 3D detail noise cleanly without differential latitudinal shear prevents barber-pole streaking at 1200x!)
    float spinAng = -uCloudSpin;
    float cs = cos(spinAng);
    float sn = sin(spinAng);
    vec3 rotU = vec3(advU.x * cs - advU.z * sn, advU.y, advU.x * sn + advU.z * cs);

    // Subtle anvil horizontal shear at high altitudes (storm tops lean forward with jet stream!)
    float jetLean = hNorm * hNorm * 0.045 * (0.4 + cloudType);
    rotU = normalize(rotU + vec3(rotU.z, 0.0, -rotU.x) * jetLean);

    // Cloud scale varies cleanly by cloud family:
    //  - Stratus: broad smooth sheets (freq ~ 8.5)
    //  - Cumulus: crisp puffy cells (freq ~ 14.0)
    //  - Cumulonimbus: towering convective columns (freq ~ 11.5)
    float spatialFreq = mix(8.5, 13.8, smoothstep(0.15, 0.55, cloudType)) - smoothstep(0.65, 0.98, cloudType) * 2.2;
    // Active updraft boiling inside storm towers & cumulus!
    float updraft = uSimTime * (0.010 + cloudType * 0.024 + precip * 0.022);
    vec3 sp = rotU * spatialFreq + vec3(0.0, hNorm * 2.1 - updraft, 0.0);

    float puffyMix = clamp(0.18 + cloudType * 0.62, 0.15, 0.82);
    float baseShape = detailed ? fbmBillow3D(sp, puffyMix) : (noise3(sp) * 0.64 + billow3(sp * 2.05) * 0.36);

    // Coverage-driven density remap (Nubis formula: higher coverage fills solid thick storm walls!)
    float shaped = baseShape * heightProfile;
    float threshold = mix(0.62, 0.10, pow(coverage, 0.85));
    float baseCloud = remap(shaped, threshold, threshold + mix(0.24, 0.34, coverage), 0.0, 1.0);
    if (baseCloud <= 0.002) return 0.0;

    // High-frequency cauliflower detail erosion (carves crisp billows on tops & edges, keeps flat storm bases!)
    if (detailed) {
      vec3 ep = rotU * (spatialFreq * 3.1) + vec3(uSimTime * 0.018, hNorm * 4.2 - updraft * 1.4, -uSimTime * 0.014);
      float erodeN = mix(noise3(ep), billow3(ep * 1.45), 0.64);
      // Crisp sculptural cauliflower carving on mid/upper cloud tops while keeping dense dark bases solid!
      float erodeAmt = mix(0.38, 0.22, precip) * (0.40 + 0.60 * hNorm);
      baseCloud = remap(baseCloud, (1.0 - erodeN) * erodeAmt, 1.0, 0.0, 1.0);
    }

    // Thick optical density boost for dense cumulonimbus & rain-bearing storm cores!
    float opticalBoost = mix(1.05, 2.35, clamp(precip * 0.65 + cloudType * 0.45, 0.0, 1.0));
    return max(0.0, baseCloud) * opticalBoost;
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
    bool belowCloudTop = rCam < CLOUD_R_MAX + 220.0;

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
    // 2. Dense Multi-Type 3D Spherical Volumetric Clouds [115m..355m]
    //    (Stratus sheets, puffy Cumulus, and towering dark-bellied Cumulonimbus!)
    // =========================================================================
    vec3 cloudScatter = vec3(0.0);
    float cloudTrans = 1.0;

    vec2 hitCMin = intersectSphere(ro, rd, CLOUD_R_MIN);
    vec2 hitCMax = intersectSphere(ro, rd, CLOUD_R_MAX);

    float cStart = -1.0;
    float cEnd = -1.0;

    if (rCam < CLOUD_R_MIN) {
      if (hitCMin.y > 0.0 && hitCMax.y > hitCMin.y) {
        cStart = max(0.0, hitCMin.y);
        cEnd = hitCMax.y;
      }
    } else if (rCam <= CLOUD_R_MAX) {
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

      const int CLOUD_STEPS = 42;
      float cDt = (cEnd - cStart) / float(CLOUD_STEPS);
      // Forward silver-lining + warm back-scatter dual-lobe Henyey-Greenstein phase
      float cPhase = mix(hgPhase(cosSun, 0.66), hgPhase(cosSun, -0.24), 0.30);

      for (int i = 0; i < CLOUD_STEPS; i++) {
        float t = cStart + (float(i) + ign) * cDt;
        vec3 p = ro + rd * t;
        vec4 wx;
        float dens = sampleSphericalCloud(p, true, wx);

        if (dens > 0.004) {
          // Soft ray-entry/exit feathering eliminates grazing step-slice edges from Stratosphere & Orbit!
          float edgeFade = smoothstep(cStart, cStart + cDt * 1.4, t) * smoothstep(cEnd, cEnd - cDt * 1.4, t);
          dens *= (0.35 + 0.65 * edgeFade);
          vec3 uP = normalize(p);
          float precip = wx.b;
          float cloudType = wx.g;
          float sunElev = dot(uP, uSunDir);
          float dayF = smoothstep(-0.14, 0.20, sunElev);
          float twiF = smoothstep(-0.18, -0.02, sunElev) * (1.0 - smoothstep(0.04, 0.26, sunElev));
          float moonF = smoothstep(-0.06, 0.22, dot(uP, uMoonDir)) * (1.0 - dayF * 0.85) * uMoonPhase;

          // 4-step sun light march through the 240m deep cloud tower for rich 3D volumetric self-shadowing!
          vec3 keyDir = dayF > 0.05 ? uSunDir : uMoonDir;
          vec4 dummyWx;
          float lDens = sampleSphericalCloud(p + keyDir * 18.0, false, dummyWx) * 0.45
                      + sampleSphericalCloud(p + keyDir * 52.0, false, dummyWx) * 0.85
                      + sampleSphericalCloud(p + keyDir * 115.0, false, dummyWx) * 1.15
                      + sampleSphericalCloud(p + keyDir * 205.0, false, dummyWx) * 1.25;

          // Rain-bearing storm cores absorb far more light -> genuinely dark, brooding storm bellies!
          float absorb = mix(1.55, 3.15, precip);
          float beerDirect = exp(-lDens * absorb);
          // Multi-scattering second octave keeps sunlit cauliflower cloud tops bright & crisp!
          float beerMulti = exp(-lDens * absorb * 0.28) * 0.46;
          float powder = 1.0 - exp(-dens * 3.4);
          float beer = max(beerDirect, beerMulti);
          float lightE = mix(beer, beer * (0.48 + 1.05 * powder), 0.46);

          vec3 sunLight = mix(vec3(1.0, 0.40, 0.14), vec3(1.0, 0.97, 0.94), smoothstep(-0.04, 0.34, sunElev))
                          * smoothstep(-0.10, 0.08, sunElev) * 1.48;
          vec3 moonLight = vec3(0.24, 0.36, 0.62) * moonF * 0.68;

          float hNorm = clamp((length(p) - CLOUD_R_MIN) / (CLOUD_R_MAX - CLOUD_R_MIN), 0.0, 1.0);

          // Dramatic top-vs-base ambient contrast: bright sunlit alabaster tops, cool moody slate storm bases!
          vec3 clearTop = vec3(0.76, 0.82, 0.90);
          vec3 stormTop = vec3(0.62, 0.66, 0.72);
          vec3 ambTop = mix(vec3(0.025, 0.042, 0.085), mix(clearTop, stormTop, precip * 0.7), dayF);
          ambTop = mix(ambTop, vec3(0.95, 0.46, 0.24), twiF * 0.74);

          vec3 clearBot = vec3(0.30, 0.37, 0.46);
          vec3 stormBot = vec3(0.08, 0.11, 0.16); // Ominous dark navy-slate storm belly!
          vec3 ambBot = mix(vec3(0.010, 0.016, 0.032), mix(clearBot, stormBot, clamp(precip * 0.95 + cloudType * 0.25, 0.0, 1.0)), dayF);
          ambBot = mix(ambBot, vec3(0.24, 0.13, 0.16), twiF * 0.50);

          // Base-darkening ambient occlusion inside dense cloud interiors
          float baseAO = mix(0.45, 1.0, smoothstep(0.0, 0.55, hNorm));
          vec3 ambCol = mix(ambBot, ambTop, smoothstep(0.05, 0.78, hNorm)) * (0.68 + 0.32 * baseAO);

          // Slightly higher extinction inside dense storm fronts -> genuinely opaque, thick volumetric clouds!
          float extCoeff = mix(0.029, 0.054, clamp(precip * 0.7 + cloudType * 0.35, 0.0, 1.0));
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
              float altDiff = abs((length(p) - PLANET_R) - lfB.x);
              float vertFall = exp(-pow(altDiff / 140.0, 2.0));
              lightningGlow += vec3(0.76, 0.88, 1.0) * (lfA.w * radialFall * vertFall * 3.8);
            }
          }

          vec3 stepCol = ambCol * 0.72 + (sunLight + moonLight) * lightE * (0.58 + cPhase * 1.85) + lightningGlow;
          cloudScatter += cloudTrans * stepCol * (1.0 - sTrans);
          cloudTrans *= sTrans;
          if (cloudTrans < 0.02) {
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
