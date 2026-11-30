import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { MAX_LIGHTNING_FLASHES } from '../sim/lightningEngine';
import { getCloudNoise3DTextures } from './cloudNoise3D';
import { QualitySettings } from './perfProfiler';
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
  compositeScene: THREE.Scene;
  compositeCamera: THREE.OrthographicCamera;
  compositeMaterial: THREE.ShaderMaterial;
  update: (
    sim: SeaSimulation,
    mainCamera: THREE.PerspectiveCamera,
    colorTex: THREE.Texture,
    depthTex: THREE.DepthTexture,
    weatherTex: THREE.DataTexture,
    extraWeatherTex: THREE.DataTexture,
    thermalTex: THREE.DataTexture,
    cloudDeckTex: THREE.DataTexture,
    cloudMetaTex: THREE.DataTexture,
    cloudSpinRad: number,
    quality: QualitySettings,
    splitOutput: boolean
  ) => void;
  updateComposite: (
    colorTex: THREE.Texture,
    depthTex: THREE.DepthTexture,
    volumetricTex: THREE.Texture,
    volWidth: number,
    volHeight: number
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
  precision highp sampler3D;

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
  uniform sampler2D uCloudDeckTex;    // R=lowCov, G=lowType(St/Sc/Cu/Cb), B=midCov, A=highCov
  uniform sampler2D uCloudMetaTex;    // R=midType(As/Ac/Len), G=highType(Ci/Cs/Cc/Incus), B=lclNorm, A=virga/mammatus
  uniform sampler3D uCloudShape3D;    // 64^3: R=PerlinWorley, G=Worley6, B=Worley10, A=PerlinFBM
  uniform sampler3D uCloudDetail3D;   // 32^3: R=Worley4, G=Worley8, B=Worley12, A=Perlin6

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
  uniform float uPressureRadii[6];
  uniform vec4 uLightningA[MAX_LIGHTNING]; // xyz=unit dir, w=liveIntensity
  uniform vec4 uLightningB[MAX_LIGHTNING]; // x=altM, y=isCloudToSea, z=radiusRad

  // Live performance / quality uniforms (zero shader recompilation!)
  uniform int uCloudSteps;
  uniform int uAtmoSteps;
  uniform int uNearSteps;
  uniform int uSunSteps;
  uniform float uEnableClouds;
  uniform float uEnableNearFog;
  uniform float uCloudDetail;
  uniform float uFastShadow;
  uniform float uSplitOutput;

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

  float remap(float val, float lo1, float hi1, float lo2, float hi2) {
    return lo2 + clamp((val - lo1) / max(hi1 - lo1, 0.0001), 0.0, 1.0) * (hi2 - lo2);
  }

  // Analytic geometric Earth-sphere shadow test for clouds at twilight:
  // High Cirrus & Cb anvils stay warmly backlit long after low Stratus/Cumulus drop into Earth's shadow!
  float earthShadowVisibility(vec3 p, vec3 lightDir) {
    float b = dot(p, lightDir);
    if (b >= 0.0) return 1.0;
    vec3 perp = p - lightDir * b;
    float dPerp = length(perp);
    // Soft atmospheric refraction penumbra (~18m on miniature planet)
    return smoothstep(PLANET_R - 14.0, PLANET_R + 18.0, dPerp);
  }

  // Vertical density profile for Low Deck (St / Sc / Cu / Cb) driven by real Espy LCL base height!
  float lowDeckHeightProfile(float hNorm, float lowType, float lclNorm, float shelfCloud) {
    // Dynamic LCL base shifts low cloud floor smoothly between ~0.02 (humid fog/stratus) and ~0.16 (dry air)
    float lclBase = mix(0.02, 0.16, lclNorm) * (1.0 - clamp(shelfCloud * 1.15, 0.0, 0.85));
    float h = clamp((hNorm - lclBase) / max(1.0 - lclBase, 0.05), 0.0, 1.0);
    if (h <= 0.0) return 0.0;

    // 4 distinct WMO Low-deck vertical profiles:
    float st = smoothstep(0.0, 0.08, h) * smoothstep(0.28, 0.14, h); // St: flat low sheet
    float sc = smoothstep(0.0, 0.09, h) * smoothstep(0.38, 0.22, h); // Sc: lumpy stratocumulus layer
    float cu = smoothstep(0.0, 0.08, h) * smoothstep(0.62, 0.30, h); // Cu: flat LCL base, billowing dome
    float cb = smoothstep(0.0, 0.07, h) * smoothstep(0.95, 0.62, h); // Cb: towering convective column

    float wSt = 1.0 - smoothstep(0.08, 0.30, lowType);
    float wSc = smoothstep(0.10, 0.32, lowType) * (1.0 - smoothstep(0.42, 0.64, lowType));
    float wCu = smoothstep(0.40, 0.64, lowType) * (1.0 - smoothstep(0.74, 0.94, lowType));
    float wCb = smoothstep(0.72, 0.94, lowType);
    float wSum = max(wSt + wSc + wCu + wCb, 0.001);
    float prof = (st * wSt + sc * wSc + cu * wCu + cb * wCb) / wSum;

    // Lowered Arcus Shelf Cloud apron along leading Cold Front gust edges
    if (shelfCloud > 0.22 && hNorm < 0.22) {
      float shelfProf = smoothstep(0.0, 0.06, hNorm) * smoothstep(0.22, 0.09, hNorm) * shelfCloud * 0.95;
      prof = max(prof, shelfProf);
    }
    return prof;
  }

  // Evaluate all 3 independent WMO cloud decks (Low, Mid, High — covering all 10 genera + Ac len + Virga + Mammatus)
  // using hardware WebGL2 3D Perlin-Worley textures!
  float sampleSphericalCloud(
    vec3 p,
    bool detailed,
    out vec4 wxOut,
    out vec4 exOut,
    out float csHaloWeight
  ) {
    float r = length(p);
    float shellThick = max(uCloudRMax - uCloudRMin, 1.0);
    float hNorm = (r - uCloudRMin) / shellThick;
    wxOut = vec4(0.0);
    exOut = vec4(0.0);
    csHaloWeight = 0.0;
    if (hNorm <= 0.0 || hNorm >= 1.0) return 0.0;

    vec3 u = p / r;
    vec2 eqUV = dirToEquirectUV(u);
    vec4 wx = texture2D(uWeatherTex, eqUV);
    vec4 ex = texture2D(uExtraWeatherTex, eqUV);
    vec4 th = texture2D(uThermalTex, eqUV);
    vec4 dk = texture2D(uCloudDeckTex, eqUV);
    vec4 mt = texture2D(uCloudMetaTex, eqUV);
    wxOut = wx;
    exOut = ex;

    float convBoost = (smoothstep(0.58, 0.94, th.a) * 0.11 + ex.r * 0.06) * (1.0 - uOrbitBlend * 0.65);
    float lowCov  = clamp(dk.r + convBoost, 0.0, 1.0);
    float lowType = clamp(dk.g + convBoost * 0.55, 0.0, 1.0);
    float midCov  = dk.b;
    float highCov = dk.a;
    if (max(lowCov, max(midCov, highCov)) < 0.025) return 0.0;

    float midType  = mt.r;
    float highType = mt.g;
    float lclNorm  = mt.b;
    float optFeat  = mt.a; // <0.48 Virga, >0.52 Mammatus
    float precip   = wx.b;
    float shelfCloud = ex.b;

    // 1. Radius-Matched Cyclone Spiral Advection (compact hurricanes vs wide extratropical lows!)
    vec3 advU = u;
    if (detailed || uFastShadow < 0.5) {
      for (int i = 0; i < 6; i++) {
        vec4 pc = uPressureCenters[i];
        if (pc.w >= -0.15) continue;
        float cosA = clamp(dot(u, pc.xyz), -1.0, 1.0);
        float ang = acos(cosA);
        float rad = max(uPressureRadii[i], 0.14);
        if (ang > rad * 1.95) continue;
        float falloff = exp(-pow(ang / (rad * 0.88), 2.0));
        float hemiSign = pc.y >= 0.0 ? 1.0 : -1.0;
        float twist = clamp(falloff * (-pc.w) * 0.72, 0.0, 0.94) * hemiSign;
        vec3 k = pc.xyz;
        float ct = cos(twist);
        float st = sin(twist);
        advU = advU * ct + cross(k, advU) * st + k * dot(k, advU) * (1.0 - ct);
      }
    }

    // Planetary cloud drift (gentle breeze overhead at sea level; locked to synoptic systems in Space Orbit)
    float spinAng = -uCloudSpin * mix(1.0, 0.06, uOrbitBlend);
    float cs = cos(spinAng);
    float sn = sin(spinAng);
    vec3 rotU = vec3(advU.x * cs - advU.z * sn, advU.y, advU.x * sn + advU.z * cs);

    // Upper-tropospheric jet shear leans high cirrus & Cb anvils eastward
    float jetLean = hNorm * hNorm * mix(0.036, 0.016, uOrbitBlend);
    vec3 shearedU = normalize(rotU + vec3(rotU.z, 0.0, -rotU.x) * jetLean);

    // Spatially constant 3D texture coordinates (zero contour rings!)
    float baseScale = mix(2.35, 4.90, uOrbitBlend);
    float updraft = uSimTime * 0.0018 * (1.0 - uOrbitBlend * 0.72);
    vec3 shapeCoord = shearedU * baseScale + vec3(0.0, hNorm * mix(0.45, 0.28, uOrbitBlend) - updraft, 0.0);
    vec4 s3 = texture(uCloudShape3D, shapeCoord);
    // s3.r = Perlin-Worley, s3.g = Worley6, s3.b = Worley10, s3.a = PerlinFBM

    float totalDens = 0.0;

    // -------------------------------------------------------------------------
    // DECK 1: LOW DECK (Stratus St, Stratocumulus Sc, Cumulus Cu, Cumulonimbus Cb)
    // -------------------------------------------------------------------------
    if (lowCov > 0.025) {
      float hProf = lowDeckHeightProfile(hNorm, lowType, lclNorm, shelfCloud);
      if (hProf > 0.005) {
        // Select morphology cleanly from 3D volume channels:
        //   St (0.00): smooth laminar Perlin (s3.a)
        //   Sc (0.33): cellular Worley6 + Perlin-Worley (mix s3.r, s3.g)
        //   Cu/Cb (0.66..1.0): billowing Perlin-Worley + cauliflower lobes (s3.r & s3.b)
        float stShape = mix(s3.a, s3.r, 0.25);
        float scShape = mix(s3.r, s3.g, 0.55);
        float cuShape = mix(s3.r, s3.b, 0.30);

        float wSt = 1.0 - smoothstep(0.08, 0.32, lowType);
        float wCu = smoothstep(0.42, 0.72, lowType);
        float wSc = clamp(1.0 - wSt - wCu, 0.0, 1.0);
        float lowShape = stShape * wSt + scShape * wSc + cuShape * wCu;

        float shaped = lowShape * hProf;
        float covEff = mix(lowCov, pow(lowCov, 1.04), uOrbitBlend);
        float thresh = mix(0.92, 0.10, pow(covEff, 0.72));
        float lowDens = remap(shaped, thresh, thresh + mix(0.16, 0.34, covEff), 0.0, 1.0);
        lowDens *= smoothstep(0.015, 0.18, lowCov);

        if (detailed && lowDens > 0.003) {
          vec3 dCoord = shearedU * (baseScale * 3.1) + vec3(uSimTime * 0.005, hNorm * 1.15 - updraft * 1.5, -uSimTime * 0.004);
          vec4 d3 = texture(uCloudDetail3D, dCoord);
          float detailFbm = d3.r * 0.55 + d3.g * 0.30 + d3.b * 0.15;
          // Crisp cauliflower erosion on Cu/Cb, soft wispy erosion on St/Sc
          float erodeAmt = mix(0.22, 0.42, smoothstep(0.20, 0.80, lowType)) * mix(1.0, 0.62, precip) * (0.35 + 0.65 * hNorm);
          lowDens = remap(lowDens, (1.0 - detailFbm) * erodeAmt, 1.0, 0.0, 1.0);
        }

        float optBoost = mix(1.02, 2.40, clamp(precip * 0.65 + smoothstep(0.55, 1.0, lowType) * 0.48, 0.0, 1.0));
        totalDens = max(totalDens, max(0.0, lowDens) * optBoost);
      }
    }

    // -------------------------------------------------------------------------
    // DECK 2: MID DECK (Altostratus As, Altocumulus Ac, Nimbostratus Ns, Ac lenticularis)
    // -------------------------------------------------------------------------
    if (midCov > 0.03 && hNorm > 0.28 && hNorm < 0.70) {
      float isLenti = smoothstep(0.75, 0.94, midType);
      float isAc    = smoothstep(0.32, 0.58, midType) * (1.0 - isLenti);
      float isAs    = clamp(1.0 - isAc - isLenti, 0.0, 1.0);

      // Vertical envelope: smooth lens stack for Ac lenticularis, wider sheet for As/Ns, thin rippled sheet for Ac
      float midProf = smoothstep(0.30, 0.41, hNorm) * smoothstep(0.68, 0.52, hNorm);
      float lentiStack = smoothstep(0.38, 0.46, hNorm) * smoothstep(0.60, 0.50, hNorm)
                       * (0.65 + 0.35 * cos((hNorm - 0.49) * 58.0));
      midProf = mix(midProf, lentiStack, isLenti);

      // Morphology from 3D texture: As=smooth Perlin, Ac=cellular Worley10 mackerel, Ac len=silky laminar lens
      vec4 m3 = texture(uCloudShape3D, shearedU * (baseScale * 1.45) + vec3(3.1, hNorm * 0.4, -1.7));
      float asShape = m3.a;
      float acShape = mix(m3.g, m3.b, 0.55);
      float lenShape = smoothstep(0.28, 0.78, s3.a); // ultra-smooth saucer dome
      float midShape = asShape * isAs + acShape * isAc + lenShape * isLenti;

      float mThresh = mix(0.84, 0.16, pow(midCov, 0.78));
      float midDens = remap(midShape * midProf, mThresh, mThresh + 0.24, 0.0, 1.0) * smoothstep(0.03, 0.22, midCov);
      float midOpt = mix(0.78, 1.45, clamp(precip * 0.5 + isLenti * 0.55, 0.0, 1.0));
      totalDens = max(totalDens, midDens * midOpt);
    }

    // -------------------------------------------------------------------------
    // DECK 3: HIGH DECK (Cirrus Ci, Cirrostratus Cs + 22° Halo, Cirrocumulus Cc, Cb Incus Anvil)
    // -------------------------------------------------------------------------
    if (highCov > 0.03 && hNorm > 0.62) {
      float isIncus = smoothstep(0.86, 0.97, highType);
      float isCc    = smoothstep(0.66, 0.84, highType) * (1.0 - isIncus);
      float isCs    = smoothstep(0.34, 0.54, highType) * (1.0 - smoothstep(0.64, 0.80, highType));
      float isCi    = clamp(1.0 - isIncus - isCc - isCs, 0.0, 1.0);

      float hiBand = smoothstep(0.68, 0.80, hNorm) * smoothstep(0.99, 0.87, hNorm);
      float incusBand = smoothstep(0.64, 0.78, hNorm) * smoothstep(0.99, 0.86, hNorm);
      float band = mix(hiBand, incusBand, isIncus);

      // Fibrous anisotropic stretch along upper-level zonal jet for Cirrus mare's tails!
      vec3 ciCoord = shearedU * vec3(baseScale * 1.15, baseScale * 2.6, baseScale * 1.15) + vec3(0.0, hNorm * 0.35, 0.0);
      vec4 h3 = texture(uCloudShape3D, ciCoord);
      vec4 hFine = texture(uCloudDetail3D, shearedU * (baseScale * 3.8) + vec3(1.3, 0.0, -2.1));

      float ciShape = mix(h3.a, hFine.a, 0.45);
      float csShape = 0.58 + 0.42 * h3.a; // broad uniform ice-crystal veil!
      float ccShape = hFine.g * 0.62 + hFine.b * 0.38; // crisp fine mackerel-sky ripples!
      float incusShape = mix(s3.r, s3.a, 0.50);
      float hiShape = ciShape * isCi + csShape * isCs + ccShape * isCc + incusShape * isIncus;

      float hiThresh = mix(0.76, 0.22, clamp(highCov * 0.85 + isCs * 0.25 + isIncus * 0.20, 0.0, 1.0));
      float hiDens = remap(hiShape * band, hiThresh, hiThresh + 0.28, 0.0, 1.0) * smoothstep(0.03, 0.26, highCov);
      float hiOpt = mix(0.46, 1.32, isIncus);
      totalDens = max(totalDens, hiDens * hiOpt);

      // Cirrostratus ice-crystal density drives the 22° Solar/Lunar Halo!
      csHaloWeight = (isCs * 0.92 + isCi * 0.28) * hiDens;
    }

    // -------------------------------------------------------------------------
    // OPTICAL FEATURES: Mammatus Anvil Pouches (optFeat > 0.52) & Virga (0.05..0.48)
    // -------------------------------------------------------------------------
    if (optFeat > 0.52 && hNorm > 0.54 && hNorm < 0.74) {
      float mammStr = smoothstep(0.52, 0.92, optFeat);
      float mammBand = smoothstep(0.54, 0.64, hNorm) * smoothstep(0.74, 0.65, hNorm);
      // Hanging bulbous inverted-Worley pouches beneath Cb Incus anvils
      vec4 mDet = texture(uCloudDetail3D, shearedU * (baseScale * 2.9) + vec3(0.0, -hNorm * 0.6, 0.0));
      float pouch = smoothstep(0.36, 0.84, mDet.r * 0.7 + mDet.g * 0.3) * mammBand * mammStr;
      totalDens = max(totalDens, pouch * 1.15);
    } else if (optFeat > 0.05 && optFeat < 0.49 && hNorm > 0.08 && hNorm < 0.42) {
      // Virga: slanted evaporating rain/ice wisps tapering smoothly to 0 before reaching sea level
      float virgaStr = smoothstep(0.05, 0.42, optFeat);
      float virgaBand = smoothstep(0.08, 0.30, hNorm) * smoothstep(0.42, 0.34, hNorm);
      vec3 vCoord = shearedU * vec3(baseScale * 4.5, baseScale * 1.2, baseScale * 4.5) + vec3(hNorm * 0.25, uSimTime * 0.012, 0.0);
      float streak = texture(uCloudDetail3D, vCoord).a;
      float vDens = smoothstep(0.42, 0.84, streak) * virgaBand * virgaStr * 0.42;
      totalDens = max(totalDens, vDens);
    }

    return totalDens;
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
      if (uSplitOutput > 0.5) {
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
      }
      gl_FragColor = vec4(sceneCol, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      return;
    }

    float tStart = max(0.0, hitAtmo.x);
    float tEnd = min(hitAtmo.y, sceneDist);

    if (tEnd <= tStart + 0.05) {
      if (uSplitOutput > 0.5) {
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
      }
      gl_FragColor = vec4(sceneCol, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      return;
    }

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

    // =========================================================================
    // 1. Crisp, Realistic Planetary Rayleigh/Mie Atmosphere (Locally Weather-Aware!)
    // =========================================================================
    int atmoStepCount = clamp(uAtmoSteps, 4, 12);
    float atmoDt = (tEnd - tStart) / float(atmoStepCount);
    float cosSun = dot(rd, uSunDir);
    float cosMoon = dot(rd, uMoonDir);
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

    for (int i = 0; i < 12; i++) {
      if (i >= atmoStepCount) break;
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
      float localCov = localWx.r;
      float localPrecip = localWx.b;

      float sunDotP = dot(uP, uSunDir);
      float sunDay = smoothstep(-0.20, 0.24, sunDotP);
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

    // 1C. Dedicated High-Resolution Near-Surface Volumetric March for Sea-Fog, Arctic Sea Smoke, Radiation Fog & Rain/Snow Curtains
    if (belowCloudTop && uEnableNearFog > 0.5) {
      vec2 hitNear = intersectSphere(ro, rd, PLANET_R + 142.0);
      if (hitNear.y > 0.0) {
        float nStart = max(tStart, max(0.0, hitNear.x));
        float nEnd = min(tEnd, min(hitNear.y, nStart + 1500.0));
        if (nEnd > nStart + 2.0) {
          int nearStepCount = clamp(uNearSteps, 4, 16);
          float nDt = (nEnd - nStart) / float(nearStepCount);
          for (int j = 0; j < 16; j++) {
            if (j >= nearStepCount) break;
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

            // Rain / Snow Squall Curtains beneath dense storm cores (using fast 3D detail volume!)
            if (altN < 135.0 && nearPrecip > 0.34 && tN > 10.0) {
              float localSnow = texture2D(uExtraWeatherTex, eqN).g;
              float rainBand = smoothstep(0.34, 0.80, nearPrecip) * (1.0 - smoothstep(105.0, 135.0, altN));
              float streak = texture(uCloudDetail3D, uN * 18.0 + vec3(0.0, altN * 0.004 + uSimTime * (0.06 - localSnow * 0.04), 0.0)).a;
              float squallVeil = smoothstep(0.52, 0.92, nearPrecip) * (0.0018 + localSnow * 0.0014);
              float rainDens = rainBand * (smoothstep(0.24, 0.78, streak) * 0.0021 + squallVeil);
              float rSigma = rainDens * nDt;
              float rStepT = exp(-rSigma);
              vec3 rainCol = mix(vec3(0.02, 0.03, 0.05), mix(vec3(0.24, 0.29, 0.35), vec3(0.72, 0.78, 0.86), localSnow), sunDayN);
              rainScatter += rainTrans * rainCol * (1.0 - rStepT);
              rainTrans *= rStepT;
            }

            // Marine Advection Sea-Fog, Arctic Sea Smoke & Pre-Dawn Land Radiation Fog Banks (0..64m)
            if (altN < 68.0 && nearSeaFog > 0.08 && tN > 6.0) {
              float fogHeight = (1.0 - smoothstep(18.0, 64.0, altN)) * smoothstep(0.08, 0.65, nearSeaFog);
              float wisp = texture(uCloudShape3D, uN * 10.5 + vec3(uSimTime * 0.004, altN * 0.012, -uSimTime * 0.003)).a;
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
    // 2. Multi-Scattering 3-Deck WMO Volumetric Clouds (3D Perlin-Worley + Earth Shadow + 22° Halo)
    // =========================================================================
    vec3 cloudScatter = vec3(0.0);
    float cloudTrans = 1.0;
    float csHaloAccum = 0.0;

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

    if (uEnableClouds > 0.5 && cEnd > cStart + 1.5 && cStart < tEnd) {
      cEnd = min(cEnd, tEnd);
      cEnd = min(cEnd, cStart + 1500.0);

      int cloudStepCount = clamp(uCloudSteps, 8, 48);
      float cDt = (cEnd - cStart) / float(cloudStepCount);
      float shellThick = max(uCloudRMax - uCloudRMin, 1.0);
      float pFwd0 = hgPhase(cosSun, 0.72);
      float pBck0 = hgPhase(cosSun, -0.26);
      float phase0 = mix(pFwd0, pBck0, 0.28);
      float phase1 = mix(hgPhase(cosSun, 0.36), 0.25 / PI, 0.45);
      float phase2 = 0.25 / PI;
      float fwdSun = smoothstep(-0.2, 0.85, cosSun);
      float moonPhaseFn = 0.45 + 1.15 * mix(hgPhase(cosMoon, 0.45), 0.25 / PI, 0.5);
      bool useDetail = uCloudDetail > 0.5;

      bool wasEmpty = true;

      for (int i = 0; i < 48; i++) {
        if (i >= cloudStepCount) break;
        float t = cStart + (float(i) + ign) * cDt;
        vec3 p = ro + rd * t;
        vec4 wx;
        vec4 ex;
        float stepHaloW;
        float dens = sampleSphericalCloud(p, useDetail, wx, ex, stepHaloW);

        if (dens > 0.004) {
          if (useDetail && wasEmpty && i > 0) {
            vec4 hWx;
            vec4 hEx;
            float dummyH;
            float midD = sampleSphericalCloud(p - rd * (cDt * 0.5), false, hWx, hEx, dummyH);
            dens = mix(dens, 0.5 * (dens + midD), 0.65);
          }
          wasEmpty = false;

          float edgeFade = smoothstep(cStart, cStart + cDt * 1.4, t) * smoothstep(cEnd, cEnd - cDt * 1.4, t);
          dens *= (0.35 + 0.65 * edgeFade);
          vec3 uP = normalize(p);
          float precip = wx.b;
          float cloudType = wx.g;
          float snowFrac = ex.g;
          float sunElev = dot(uP, uSunDir);
          float dayF = smoothstep(-0.20, 0.24, sunElev);
          float twiF = exp(-pow((sunElev - 0.01) / 0.105, 2.0)) * smoothstep(-0.26, -0.10, sunElev);
          // True geometric Earth-sphere shadow gates direct sunbeams on clouds at twilight!
          float earthSunVis = earthShadowVisibility(p, uSunDir);
          float sunVis = smoothstep(-0.18, 0.08, sunElev) * earthSunVis;
          float moonF = smoothstep(-0.08, 0.24, dot(uP, uMoonDir)) * (1.0 - dayF * 0.85) * uMoonPhase;

          float hNorm = clamp((length(p) - uCloudRMin) / shellThick, 0.0, 1.0);

          // Accumulate Cirrostratus ice-crystal optical weight for the 22° Solar/Lunar Halo
          csHaloAccum += stepHaloW * cloudTrans * (cDt / shellThick) * 3.8;

          // Raindrop/graupel absorption inside active storm cores (only low/mid decks darken; high ice decks stay luminous!)
          float rainCore = clamp(precip * (1.0 - snowFrac * 0.42) * (1.0 - smoothstep(0.68, 0.86, hNorm) * 0.72), 0.0, 1.0);
          float overcastF = clamp(smoothstep(0.45, 0.95, wx.r) * (1.0 - smoothstep(0.55, 0.85, cloudType)) * 0.55, 0.0, 0.65);
          float bellyWeight = 1.0 - smoothstep(0.28, 0.84, hNorm);
          float sigmaSun = mix(1.45, 3.65, clamp(rainCore * 0.85 + overcastF * 0.35, 0.0, 1.0));
          float aOct = mix(0.56, 0.24, rainCore * (0.45 + 0.55 * bellyWeight));

          vec4 dWx;
          vec4 dEx;
          float dH;
          float sunLightE = 0.0;
          if (sunVis > 0.002) {
            float lDensSun = 0.0;
            if (uSunSteps >= 5) {
              lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.065), false, dWx, dEx, dH) * 0.35
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.165), false, dWx, dEx, dH) * 0.65
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.340), false, dWx, dEx, dH) * 0.95
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.620), false, dWx, dEx, dH) * 1.15
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 1.020), false, dWx, dEx, dH) * 1.25;
            } else if (uSunSteps == 4) {
              lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.080), false, dWx, dEx, dH) * 0.65
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.220), false, dWx, dEx, dH) * 1.00
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.480), false, dWx, dEx, dH) * 1.25
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.900), false, dWx, dEx, dH) * 1.45;
            } else if (uSunSteps == 3) {
              lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.100), false, dWx, dEx, dH) * 1.00
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.360), false, dWx, dEx, dH) * 1.55
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.820), false, dWx, dEx, dH) * 1.80;
            } else if (uSunSteps == 2) {
              lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.140), false, dWx, dEx, dH) * 1.65
                       + sampleSphericalCloud(p + uSunDir * (shellThick * 0.580), false, dWx, dEx, dH) * 2.70;
            } else {
              lDensSun = sampleSphericalCloud(p + uSunDir * (shellThick * 0.280), false, dWx, dEx, dH) * 4.00;
            }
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
            float lDensMoon = sampleSphericalCloud(p + uMoonDir * (shellThick * 0.16), false, dWx, dEx, dH) * 0.85
                            + (uSunSteps >= 3 ? sampleSphericalCloud(p + uMoonDir * (shellThick * 0.52), false, dWx, dEx, dH) * 1.35 : dens * 0.85);
            float tauM = lDensMoon * sigmaSun * 0.85;
            moonLightE = (exp(-tauM) + 0.42 * exp(-tauM * 0.35)) * moonPhaseFn;
          }

          float upDens = useDetail
            ? sampleSphericalCloud(p + uP * (shellThick * 0.26), false, dWx, dEx, dH)
            : dens * 0.55;

          vec3 fairAlbedo  = vec3(0.98, 0.98, 0.99);
          vec3 stratAlbedo = vec3(0.62, 0.67, 0.74);
          vec3 stormBelly  = mix(vec3(0.18, 0.22, 0.30), vec3(0.50, 0.55, 0.64), snowFrac);
          vec3 stormTop    = mix(vec3(0.46, 0.51, 0.59), vec3(0.76, 0.80, 0.87), snowFrac);
          float peakHighlight = smoothstep(0.74, 0.96, hNorm) * smoothstep(0.10, 0.55, sunElev) * (1.0 - rainCore * 0.45);
          vec3 stormAlbedo = mix(stormBelly, stormTop, smoothstep(0.24, 0.84, hNorm)) + vec3(0.14, 0.14, 0.13) * peakHighlight;
          vec3 cloudAlbedo = mix(fairAlbedo, stratAlbedo, overcastF * (1.0 - rainCore * 0.65));
          cloudAlbedo = mix(cloudAlbedo, stormAlbedo, clamp(rainCore * (0.76 + 0.24 * bellyWeight), 0.0, 1.0));

          float orbitLitScale = mix(1.0, 0.72, uOrbitBlend);
          // Rich crimson-gold twilight tint when sun rays graze the limb onto high Cirrus & Cb anvils!
          vec3 sunLight = mix(vec3(1.0, 0.34, 0.10), vec3(1.0, 0.97, 0.93), smoothstep(-0.04, 0.34, sunElev))
                          * sunVis * 1.15 * orbitLitScale;
          vec3 moonLight = vec3(0.20, 0.33, 0.58) * moonF * 0.58 * orbitLitScale;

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

          float thickComp = 264.0 / shellThick;
          float extCoeff = mix(0.026, 0.052, clamp(rainCore * 0.70 + cloudType * 0.30, 0.0, 1.0)) * mix(1.0, thickComp * 0.46, uOrbitBlend);
          float sigma = dens * cDt * extCoeff;
          float sTrans = exp(-sigma);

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

      // 22° Hexagonal Ice-Crystal Solar & Lunar Halo through Cirrostratus (Cs) veil!
      if (csHaloAccum > 0.02 && !hitsGeom) {
        float haloWeight = clamp(csHaloAccum, 0.0, 1.0) * (1.0 - uOrbitBlend);
        vec3 uCam = normalize(ro);
        float sunUp = smoothstep(-0.04, 0.16, dot(uCam, uSunDir));
        if (sunUp > 0.01 && cosSun > 0.84) {
          float angDeg = acos(clamp(cosSun, -1.0, 1.0)) * 57.29578;
          // Sharp 22° refractive minimum deviation ring: warm red inner edge (21.6°) -> white-cyan outer fade (23.2°)
          float innerRed = exp(-pow((angDeg - 21.6) / 0.55, 2.0));
          float peakRing = exp(-pow((angDeg - 22.3) / 0.85, 2.0));
          float outerBlu = exp(-pow((angDeg - 23.4) / 1.35, 2.0));
          vec3 haloCol = vec3(1.0, 0.58, 0.32) * innerRed * 0.35
                       + vec3(1.0, 0.96, 0.90) * peakRing * 0.55
                       + vec3(0.75, 0.88, 1.0) * outerBlu * 0.25;
          cloudScatter += haloCol * haloWeight * sunUp * 0.42;
        }
        float moonUp = smoothstep(-0.04, 0.16, dot(uCam, uMoonDir)) * (1.0 - sunUp * 0.85) * uMoonPhase;
        if (moonUp > 0.04 && cosMoon > 0.84) {
          float mAngDeg = acos(clamp(cosMoon, -1.0, 1.0)) * 57.29578;
          float mRing = exp(-pow((mAngDeg - 22.2) / 1.1, 2.0));
          cloudScatter += vec3(0.55, 0.72, 0.95) * mRing * haloWeight * moonUp * 0.26;
        }
      }
    }

    float totalTrans = rainTrans * atmoTrans * cloudTrans;
    vec3 totalScatter = rainScatter * (atmoTrans * cloudTrans)
                      + cloudScatter
                      + atmoColor * (0.30 + 0.70 * cloudTrans) * nearClear;

    if (uSplitOutput > 0.5) {
      gl_FragColor = vec4(totalScatter, totalTrans);
      return;
    }

    vec3 finalCol = sceneCol * totalTrans + totalScatter;
    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const COMPOSITE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying vec2 vUv;

  uniform sampler2D tColor;
  uniform sampler2D tDepth;
  uniform sampler2D tVolumetric;
  uniform vec2 uVolTexel;

  void main() {
    vec3 sceneCol = texture2D(tColor, vUv).rgb;
    float centerDepth = texture2D(tDepth, vUv).r;
    bool centerSky = centerDepth >= 0.99998;

    // 4-tap depth-aware bilateral upsample prevents sky/cloud halos around foreground masts & landmarks!
    vec2 halfT = uVolTexel * 0.5;
    vec2 uv0 = clamp(vUv + vec2(-halfT.x, -halfT.y), vec2(0.001), vec2(0.999));
    vec2 uv1 = clamp(vUv + vec2( halfT.x, -halfT.y), vec2(0.001), vec2(0.999));
    vec2 uv2 = clamp(vUv + vec2(-halfT.x,  halfT.y), vec2(0.001), vec2(0.999));
    vec2 uv3 = clamp(vUv + vec2( halfT.x,  halfT.y), vec2(0.001), vec2(0.999));

    float d0 = texture2D(tDepth, uv0).r;
    float d1 = texture2D(tDepth, uv1).r;
    float d2 = texture2D(tDepth, uv2).r;
    float d3 = texture2D(tDepth, uv3).r;

    float w0 = exp(-abs(d0 - centerDepth) * (centerSky ? 1800.0 : 420.0)) + 0.001;
    float w1 = exp(-abs(d1 - centerDepth) * (centerSky ? 1800.0 : 420.0)) + 0.001;
    float w2 = exp(-abs(d2 - centerDepth) * (centerSky ? 1800.0 : 420.0)) + 0.001;
    float w3 = exp(-abs(d3 - centerDepth) * (centerSky ? 1800.0 : 420.0)) + 0.001;

    vec4 v0 = texture2D(tVolumetric, uv0);
    vec4 v1 = texture2D(tVolumetric, uv1);
    vec4 v2 = texture2D(tVolumetric, uv2);
    vec4 v3 = texture2D(tVolumetric, uv3);

    vec4 vol = (v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3) / (w0 + w1 + w2 + w3);
    vec3 finalCol = sceneCol * vol.a + vol.rgb;

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createAtmospherePostPass(): AtmospherePostPass {
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const noise3D = getCloudNoise3DTextures();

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
      uCloudDeckTex: { value: null },
      uCloudMetaTex: { value: null },
      uCloudShape3D: { value: noise3D.shapeTex },
      uCloudDetail3D: { value: noise3D.detailTex },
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
      uPressureRadii: { value: [0.36, 0.36, 0.36, 0.36, 0.36, 0.36] },
      uLightningA: {
        value: Array.from({ length: MAX_LIGHTNING_FLASHES }, () => new THREE.Vector4(0, 1, 0, 0)),
      },
      uLightningB: {
        value: Array.from({ length: MAX_LIGHTNING_FLASHES }, () => new THREE.Vector4(180, 0, 0.08, 0)),
      },
      uCloudSteps: { value: 24 },
      uAtmoSteps: { value: 8 },
      uNearSteps: { value: 8 },
      uSunSteps: { value: 3 },
      uEnableClouds: { value: 1.0 },
      uEnableNearFog: { value: 1.0 },
      uCloudDetail: { value: 1.0 },
      uFastShadow: { value: 1.0 },
      uSplitOutput: { value: 0.0 },
    },
  });

  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  scene.add(quad);

  const compositeScene = new THREE.Scene();
  const compositeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const compositeMaterial = new THREE.ShaderMaterial({
    vertexShader: POST_VERTEX_SHADER,
    fragmentShader: COMPOSITE_FRAGMENT_SHADER,
    depthWrite: false,
    depthTest: false,
    uniforms: {
      tColor: { value: null },
      tDepth: { value: null },
      tVolumetric: { value: null },
      uVolTexel: { value: new THREE.Vector2(1 / 640, 1 / 360) },
    },
  });
  const compositeQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), compositeMaterial);
  compositeQuad.frustumCulled = false;
  compositeScene.add(compositeQuad);

  return {
    scene,
    camera,
    material,
    compositeScene,
    compositeCamera,
    compositeMaterial,
    update(
      sim,
      mainCamera,
      colorTex,
      depthTex,
      weatherTex,
      extraWeatherTex,
      thermalTex,
      cloudDeckTex,
      cloudMetaTex,
      cloudSpinRad,
      quality,
      splitOutput
    ) {
      const u = material.uniforms;
      const atmo = sim.getAtmosphere();
      u.tColor.value = colorTex;
      u.tDepth.value = depthTex;
      u.uWeatherTex.value = weatherTex;
      u.uExtraWeatherTex.value = extraWeatherTex;
      u.uThermalTex.value = thermalTex;
      u.uCloudDeckTex.value = cloudDeckTex;
      u.uCloudMetaTex.value = cloudMetaTex;
      u.uInvProj.value.copy(mainCamera.projectionMatrixInverse);
      u.uCamWorld.value.copy(mainCamera.matrixWorld);
      u.uCamPos.value.copy(mainCamera.position);

      u.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      u.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      u.uMoonPhase.value = atmo.moonPhase;
      u.uHaze.value = atmo.haze;
      u.uCloudSpin.value = cloudSpinRad;
      u.uSimTime.value = sim.simTimeSec;

      u.uCloudSteps.value = quality.cloudSteps;
      u.uAtmoSteps.value = quality.atmoSteps;
      u.uNearSteps.value = quality.nearSteps;
      u.uSunSteps.value = quality.sunSteps;
      u.uEnableClouds.value = quality.enableClouds ? 1.0 : 0.0;
      u.uEnableNearFog.value = quality.enableNearVolumetrics ? 1.0 : 0.0;
      u.uCloudDetail.value = quality.cloudDetail ? 1.0 : 0.0;
      u.uFastShadow.value = quality.fastCloudShadow ? 1.0 : 0.0;
      u.uSplitOutput.value = splitOutput ? 1.0 : 0.0;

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
      const pRads = u.uPressureRadii.value as number[];
      const srcP = sim.pressure.gpuCenters;
      const srcR = sim.pressure.gpuCenterRadii;
      for (let i = 0; i < 6; i++) {
        const b = i * 4;
        pcs[i].set(srcP[b], srcP[b + 1], srcP[b + 2], srcP[b + 3]);
        pRads[i] = srcR[i];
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
    updateComposite(colorTex, depthTex, volumetricTex, volWidth, volHeight) {
      const cu = compositeMaterial.uniforms;
      cu.tColor.value = colorTex;
      cu.tDepth.value = depthTex;
      cu.tVolumetric.value = volumetricTex;
      (cu.uVolTexel.value as THREE.Vector2).set(1 / Math.max(1, volWidth), 1 / Math.max(1, volHeight));
    },
  };
}
