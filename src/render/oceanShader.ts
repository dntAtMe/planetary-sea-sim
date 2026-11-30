import * as THREE from 'three';
import { MAX_IMPULSES, WAVE_COUNT } from '../sim/oceanWaveEngine';
import { SeaSimulation } from '../sim/seaSimulation';
import { PLANET_RADIUS, dot3, getTangentFrame } from '../sim/planetMath';
import { generateOceanTextures } from './oceanTextures';

export interface OceanSystem {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  update: (
    sim: SeaSimulation,
    camera: THREE.PerspectiveCamera,
    weatherTex: THREE.DataTexture,
    extraWeatherTex: THREE.DataTexture,
    thermalTex: THREE.DataTexture,
    foamBufferTex: THREE.Texture,
    foamSpanM: number,
    rippleBufferTex: THREE.Texture,
    rippleSpanM: number,
    seabedColorTex: THREE.Texture,
    seabedDepthTex: THREE.DepthTexture,
    bufWidth: number,
    bufHeight: number,
    cloudSpinRad: number,
    dt: number,
    enableSeabed?: boolean,
    enableCaustics?: boolean
  ) => void;
}

function buildFocusClusteredSphere(angularSegs = 192, radialRings = 168): THREE.BufferGeometry {
  const ringCount = radialRings;
  const vertCount = 2 + ringCount * angularSegs;
  const positions = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  positions[0] = 0;
  positions[1] = 1;
  positions[2] = 0;

  let ptr = 3;
  for (let r = 0; r < ringCount; r++) {
    const t = (r + 1) / (ringCount + 1);
    const theta = Math.PI * Math.pow(t, 2.72);
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    for (let a = 0; a < angularSegs; a++) {
      const phi = (a / angularSegs) * Math.PI * 2;
      positions[ptr++] = sinT * Math.cos(phi);
      positions[ptr++] = cosT;
      positions[ptr++] = sinT * Math.sin(phi);
    }
  }

  const southIdx = vertCount - 1;
  positions[southIdx * 3 + 0] = 0;
  positions[southIdx * 3 + 1] = -1;
  positions[southIdx * 3 + 2] = 0;

  for (let a = 0; a < angularSegs; a++) {
    const next = (a + 1) % angularSegs;
    indices.push(0, 1 + next, 1 + a);
  }
  for (let r = 0; r < ringCount - 1; r++) {
    const row0 = 1 + r * angularSegs;
    const row1 = 1 + (r + 1) * angularSegs;
    for (let a = 0; a < angularSegs; a++) {
      const next = (a + 1) % angularSegs;
      const a0 = row0 + a;
      const b0 = row0 + next;
      const a1 = row1 + a;
      const b1 = row1 + next;
      indices.push(a0, b0, b1);
      indices.push(a0, b1, a1);
    }
  }
  const lastRow = 1 + (ringCount - 1) * angularSegs;
  for (let a = 0; a < angularSegs; a++) {
    const next = (a + 1) % angularSegs;
    indices.push(southIdx, lastRow + a, lastRow + next);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  return geo;
}

const OCEAN_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  #define WAVE_COUNT ${WAVE_COUNT}
  #define MAX_IMPULSES ${MAX_IMPULSES}
  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define PI 3.14159265359

  uniform vec4 uWaveA[WAVE_COUNT];
  uniform vec4 uWaveB[WAVE_COUNT];
  uniform vec4 uImpulseA[MAX_IMPULSES];
  uniform vec4 uImpulseB[MAX_IMPULSES];

  uniform sampler2D uGeoTex;
  uniform sampler2D uWeatherTex;
  uniform sampler2D uRippleTex;
  uniform float uRippleSpanM;
  uniform vec3 uFocusDir;
  uniform vec3 uFocusEast;
  uniform vec3 uFocusNorth;
  uniform float uCamAltitude;
  uniform float uTime;
  uniform float uSignificantHs;
  uniform float uSeaLevelM;
  uniform float uFocusWindMs;
  uniform vec3 uWindDir3D;

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec3 vWorldNormal;
  varying float vJacobian;
  varying float vWaveHeight;
  varying float vDepth;
  varying float vRawElev;
  varying float vCoastSdf;
  varying float vImpulseFoam;
  varying float vPlungeBreaker;
  varying float vSwashCrest;
  varying float vViewDepth;
  varying float vLeeShelter;
  varying float vShoalNonlin;

  vec2 dirToEquirectUV(vec3 u) {
    float lon = atan(u.x, u.z);
    float lat = asin(clamp(u.y, -1.0, 1.0));
    return vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
  }

  void main() {
    vec3 u = normalize((modelMatrix * vec4(position, 0.0)).xyz);
    vSphereDir = u;

    vec2 uv = dirToEquirectUV(u);
    vec4 geo = texture2D(uGeoTex, uv);
    float rawElev = geo.r;
    float depth = max(0.0, -rawElev + uSeaLevelM);
    vDepth = depth;
    vRawElev = rawElev;
    vCoastSdf = geo.g;

    vec3 baseWorld = u * (PLANET_R + uSeaLevelM);
    float distToCam = length(baseWorld - cameraPosition);

    float angFromFocus = acos(clamp(dot(u, uFocusDir), -1.0, 1.0));
    float regionalScale = 1.0;
    if (angFromFocus > 0.05) {
      float localWindMs = texture2D(uWeatherTex, uv).a * 24.0;
      float ratio = clamp(localWindMs / max(uFocusWindMs, 2.0), 0.16, 2.1);
      regionalScale = mix(1.0, ratio, smoothstep(0.05, 0.24, angFromFocus));
    }

    float shoreDamp = smoothstep(0.05, 8.5, depth) * regionalScale;
    float altFade = 1.0 - smoothstep(220.0, 950.0, uCamAltitude);
    float distFade = 1.0 - smoothstep(420.0, 1850.0, distToCam);
    float waveAtten = shoreDamp * altFade * distFade;

    vec3 east = normalize(vec3(u.z, 0.0, -u.x) + vec3(0.0001, 0.0, 0.0));
    vec3 north = normalize(cross(u, east));
    vec3 south = -north;

    // Surface current vector (Baltic basin circulation + coastal outflow + ±25° hemisphere Ekman wind drift)
    // Matched 1:1 with CPU OceanWaveEngine.sampleCurrentAtDir for Wave-Current Interaction!
    vec3 wTan = normalize(uWindDir3D - dot(uWindDir3D, u) * u + vec3(0.0001));
    float hemiSign = u.y >= 0.0 ? 1.0 : -1.0;
    vec3 wRight = normalize(cross(wTan, u) + vec3(0.0001));
    // Rotate wind vector +25° right in NH (-25° left in SH): cos(25°)=0.9063, sin(25°)=0.4226
    vec3 ekDir = normalize(wTan * 0.9063 + wRight * (0.4226 * hemiSign));
    float localWindEst = mix(uFocusWindMs, texture2D(uWeatherTex, uv).a * 24.0, smoothstep(0.05, 0.24, angFromFocus));
    float ekSpd = localWindEst * 0.026 * smoothstep(1.0, 12.0, depth);
    vec3 cur3D = east * geo.b + south * geo.a + ekDir * ekSpd;

    // Snell's Law Coastal Bathymetric Refraction + Local Coastal Lee Sheltering
    float refractBlend = (1.0 - smoothstep(3.0, 42.0, depth)) * 0.78;
    vec3 nShore = vec3(0.0);
    if (refractBlend > 0.01) {
      vec2 txStep = vec2(1.0 / 1024.0, 1.0 / 512.0);
      float sR = texture2D(uGeoTex, vec2(fract(uv.x + txStep.x), uv.y)).g;
      float sL = texture2D(uGeoTex, vec2(fract(uv.x - txStep.x), uv.y)).g;
      float sD = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y + txStep.y, 0.0, 1.0))).g;
      float sU = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y - txStep.y, 0.0, 1.0))).g;
      vec3 gradS = east * (sR - sL) - north * (sD - sU);
      float gLen = length(gradS);
      if (gLen > 0.0001) nShore = gradS / gLen;
    }

    // Offshore winds blowing from land onto water create a calm fetch-limited lee band behind beaches/headlands!
    float coastalLeeFactor = 1.0;
    if (refractBlend > 0.01 && geo.g < 0.0 && geo.g > -220.0 && length(nShore) > 0.5) {
      float offshoreAlign = clamp(-dot(nShore, wTan), 0.0, 1.0);
      float nearCoastBand = smoothstep(-220.0, -6.0, geo.g);
      coastalLeeFactor = 1.0 - offshoreAlign * nearCoastBand * 0.58;
    }
    vLeeShelter = coastalLeeFactor;
    waveAtten *= coastalLeeFactor;

    vec3 du = u - uFocusDir;
    float dispH = 0.0;
    vec3 dispT = vec3(0.0);
    vec3 slope = vec3(0.0);
    float compression = 0.0;
    float shoalNonlinMax = 0.0;

    float hsRef = max(0.12, uSignificantHs);
    float dSafe = max(0.35, depth);
    float breakerCap = depth < hsRef * 1.6 ? clamp((0.78 * dSafe) / max(hsRef * 0.85, 0.25), 0.12, 1.0) : 1.0;

    if (waveAtten > 0.002) {
      for (int i = 0; i < WAVE_COUNT; i++) {
        vec4 wa = uWaveA[i];
        vec4 wb = uWaveB[i];
        float amp = wb.x * waveAtten;
        if (amp < 0.0001) continue;

        vec3 d = wa.xyz;
        float kBase = wa.w;
        float Q = wb.y;
        float phase = wb.z;
        float omega = wb.w;

        // Green's Law Shoaling amplification Ks = sqrt(cg0/cg) before breaking + Miche/McCowan dissipation
        float kd = kBase * dSafe;
        float ks = 1.0;
        if (kd < 2.8) {
          float kde = max(0.18, kd);
          float th = tanh(kde);
          float sh2 = sinh(min(10.0, 2.0 * kde));
          float nFac = 0.5 * (1.0 + (2.0 * kde) / max(0.36, sh2));
          ks = clamp(inversesqrt(max(0.45, 2.0 * nFac * th)), 0.92, 1.34);
        }
        amp *= ks * breakerCap;

        vec3 tVec = d - dot(d, u) * u;
        float tLen = length(tVec);
        if (tLen < 0.08) continue;
        tVec /= tLen;

        // Doppler Wave-Current Interaction ("Wind Against Tide"):
        // Opposing current contracts wavelength (k > kBase) and steepens wave!
        float oppCurrent = -dot(tVec, cur3D);
        float cgEst = max(1.8, (0.5 * omega) / max(0.01, kBase));
        float k = kBase * clamp(1.0 + oppCurrent / cgEst, 0.78, 1.42);
        amp *= clamp(1.0 + oppCurrent * 0.42, 0.78, 1.48);
        Q *= clamp(1.0 + oppCurrent * 0.65, 0.72, 1.52);

        // Prevent steep Gerstner horizontal loops from self-intersecting in shallow shoaling water
        Q *= mix(0.42, 1.0, smoothstep(0.6, 6.5, depth));

        // WKB Snell's Law refracted cross-shore phase shift (1:1 matched to CPU OceanWaveEngine!)
        float refractPhaseShift = 0.0;
        if (refractBlend > 0.01 && length(nShore) > 0.5) {
          float alignShore = dot(tVec, nShore);
          amp *= 0.35 + 0.65 * smoothstep(-0.45, 0.35, alignShore);
          if (geo.g < 0.0 && geo.g > -120.0 && alignShore > 0.0) {
            float sNorm = clamp(-geo.g / 120.0, 0.0, 1.0);
            float refractDist = 18.0 * (1.0 - sNorm) * (1.0 - sNorm);
            float longWaveRefract = clamp(0.18 / max(k, 0.03), 0.35, 1.85);
            refractPhaseShift = k * refractDist * longWaveRefract * smoothstep(0.0, 0.38, alignShore);
          }
          vec3 refMix = mix(tVec, nShore, refractBlend);
          float refLen = length(refMix);
          if (refLen > 0.05) tVec = refMix / refLen;
        }

        float theta = k * PLANET_R * dot(d, du) + phase + refractPhaseShift;
        float s = sin(theta);
        float c = cos(theta);

        // Physical Nonlinear Wave Shaping (1:1 matched with CPU OceanWaveEngine!):
        // Deep water: Stokes 2nd-order crest sharpening + wind leeward pitch;
        // Shallow water: Ruessink (2012) Ursell-number Cnoidal flat-trough skewness -> forward-pitching asymmetry!
        float kdNL = max(0.18, k * dSafe);
        float ursell = (0.75 * amp * k) / (kdNL * kdNL * kdNL);
        float shallowB = 0.0;
        float psi = 0.0;
        if (ursell > 0.08 && dSafe < 26.0) {
          float log10Ur = log(ursell) * 0.43429448;
          shallowB = (0.28 / (1.0 + exp((-0.38 - log10Ur) / 0.62))) * (1.0 - smoothstep(1.8, 26.0, dSafe));
          psi = (PI * 0.5) * (1.0 - tanh(0.815 / pow(max(ursell, 0.05), 0.672)));
          shoalNonlinMax = max(shoalNonlinMax, shallowB * 3.5);
        }
        float stokesSkew = clamp(0.36 * k * amp, 0.0, 0.18);
        float windPush = clamp(0.14 * k * amp * smoothstep(5.0, 18.0, localWindEst) * max(0.0, dot(tVec, wTan)), 0.0, 0.12);

        float cos2 = 2.0 * c * c - 1.0;
        float sin2 = 2.0 * s * c;
        float harmSkew = stokesSkew + shallowB * cos(psi);
        float harmAsym = windPush + shallowB * sin(psi);
        float nlH = amp * (harmSkew * cos2 + harmAsym * sin2);
        float nlSlopeFactor = 2.0 * (harmSkew * sin2 - harmAsym * cos2);

        // Local shallow-water wavenumber slope contraction (waves steepen as c = sqrt(g*d) slows near shore!)
        float kSlope = k * clamp(inversesqrt(max(0.16, tanh(kdNL))), 1.0, 1.65);

        float qa = Q * amp;
        dispH += amp * c + nlH;
        dispT -= tVec * (qa * s);

        float comp = kSlope * qa * c + 1.15 * kSlope * nlH;
        float trochoidSlope = (kSlope * amp * (s + nlSlopeFactor)) / max(0.42, 1.0 - comp);
        slope += tVec * trochoidSlope;
        compression += comp;
      }
    }
    vShoalNonlin = clamp(shoalNonlinMax, 0.0, 1.0);

    // Shoaling Surf Bore & Rhythmic Beach Swash Run-Up (smooth, constant-omega dispersion -> ZERO phase-folding spikes!)
    // Real shoaling waves conserve angular frequency omega; spatially varying omega(depth)*uTime causes Nyquist aliasing.
    float swashCrest = 0.0;
    if (refractBlend > 0.02 && geo.g > -110.0 && geo.g < 18.0 && length(nShore) > 0.5 && altFade * distFade > 0.01) {
      float surfZone = smoothstep(-110.0, -18.0, geo.g) * (1.0 - smoothstep(-2.0, 16.0, geo.g)) * altFade * distFade;
      float shallowCap = 0.22 + 0.78 * smoothstep(0.0, 4.5, depth);
      float surfAmp = clamp(0.09 + uSignificantHs * 0.14, 0.08, 0.54) * surfZone * shallowCap;
      float kSurf = 0.115;
      float omegaSurf = 1.08;
      // Time-independent shoaling wavenumber compression (waves smoothly bunch closer near beach without ever folding!)
      float distFromShore = max(0.0, -geo.g);
      float shoalCoord = distFromShore + 2.4 * sqrt(distFromShore + 1.0);
      float surfPhase = kSurf * shoalCoord + omegaSurf * uTime;
      float swashEnv = 0.76 + 0.24 * sin(uTime * 0.29 + u.x * 14.0 + u.z * 14.0);
      float sS = sin(surfPhase);
      float cS = cos(surfPhase);
      float boreH = (cS + 0.14 * cos(2.0 * surfPhase - 0.45)) * 0.88;
      dispH += surfAmp * boreH * swashEnv;
      slope -= nShore * (kSurf * surfAmp * sS * swashEnv);
      compression += kSurf * surfAmp * 0.48 * cS * swashEnv;
      swashCrest = clamp((boreH * 0.55 + 0.45) * surfZone * swashEnv, 0.0, 1.0);
    }

    // Iribarren Surf-Similarity + Smooth McCowan H/d > 0.78 Breaking Shore Plungers (1:1 matched to CPU!)
    float plungeBreaker = 0.0;
    if (depth > 0.55 && depth < 15.0 && dispH > 0.10 && length(nShore) > 0.5) {
      float beachSlope = geo.g < 0.0 ? clamp(depth / max(8.0, -geo.g), 0.015, 0.35) : 0.04;
      float iribarren = beachSlope / sqrt(clamp(hsRef / 38.0, 0.006, 0.12));
      float plungeFac = smoothstep(0.28, 0.85, iribarren) * (1.0 - 0.55 * smoothstep(2.8, 4.2, iribarren));
      float depthEnv = smoothstep(0.55, 2.5, depth) * (1.0 - smoothstep(8.5, 14.5, depth));
      float crestEnv = smoothstep(0.10, 0.38, dispH);
      float hOverD = (2.0 * dispH) / max(depth, 0.85);
      plungeBreaker = smoothstep(0.68, 1.05, hOverD) * depthEnv * crestEnv * altFade * distFade;
      if (plungeBreaker > 0.01) {
        float curlPush = plungeBreaker * (0.45 + 0.75 * plungeFac) * min(dispH * 0.26, 0.38);
        dispT += nShore * curlPush;
        slope += nShore * (plungeBreaker * (0.24 + 0.18 * plungeFac));
        compression += plungeBreaker * 0.42;
      }
    }

    // 2D GPU Wave-Equation Interactive Ripples (wave-wave interference, clapotis collisions & shoreline/hull bounces!)
    float impulseFoam = 0.0;
    if (altFade > 0.05 && uRippleSpanM > 1.0) {
      vec3 relM = du * PLANET_R;
      vec2 vSeaCoord = vec2(dot(relM, uFocusEast), dot(relM, uFocusNorth));
      vec2 ripUV = vSeaCoord / uRippleSpanM + 0.5;
      if (ripUV.x > 0.03 && ripUV.x < 0.97 && ripUV.y > 0.03 && ripUV.y < 0.97) {
        vec4 rip = texture2D(uRippleTex, ripUV);
        float ripEdge = smoothstep(0.06, 0.18, ripUV.x) * smoothstep(0.94, 0.82, ripUV.x)
                      * smoothstep(0.06, 0.18, ripUV.y) * smoothstep(0.94, 0.82, ripUV.y);
        float ripWeight = ripEdge * altFade * smoothstep(0.05, 1.2, depth);
        dispH += rip.r * ripWeight;
        impulseFoam = clamp(rip.b * ripWeight, 0.0, 1.0);
      }
    }

    vec3 worldPos = u * (PLANET_R + uSeaLevelM + dispH) + dispT;
    vWorldPos = worldPos;
    vWorldNormal = normalize(u + slope);
    vJacobian = clamp(1.0 - compression, 0.08, 2.0);
    vWaveHeight = dispH;
    vImpulseFoam = clamp(impulseFoam, 0.0, 1.0);
    vPlungeBreaker = plungeBreaker;
    vSwashCrest = swashCrest;

    vec4 viewPos = viewMatrix * vec4(worldPos, 1.0);
    vViewDepth = -viewPos.z;
    gl_Position = projectionMatrix * viewPos;
  }
`;

const OCEAN_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define PI 3.14159265359

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec3 vWorldNormal;
  varying float vJacobian;
  varying float vWaveHeight;
  varying float vDepth;
  varying float vRawElev;
  varying float vCoastSdf;
  varying float vImpulseFoam;
  varying float vPlungeBreaker;
  varying float vSwashCrest;
  varying float vViewDepth;
  varying float vLeeShelter;
  varying float vShoalNonlin;

  uniform sampler2D uNormalMap;     // 256px periodic 96-mode spectral wave normal + height map
  uniform sampler2D uFoamMap;       // 256px periodic Worley cellular lacy foam + bubble-web map
  uniform sampler2D uWeatherTex;      // 128x64 Nubis Weather Map (R=cov, G=type, B=precip, A=windNorm)
  uniform sampler2D uExtraWeatherTex; // 128x64 Extra Weather Map (R=cape, G=snowFraction, B=shelfCloud, A=occluded)
  uniform sampler2D uThermalTex;      // 128x64 Thermal Map (R=SST, G=AirTemp, B=MarineFog, A=Instability)
  uniform float uLightningFlash;      // Live thunderstorm flash intensity near focusDir!
  uniform sampler2D uFoamBufferTex; // 512x512 Ping-Pong Persistent Foam & Wake Advection Buffer!
  uniform sampler2D uRippleTex;     // 256x256 2D Wave-Equation Interactive Ripple & Collision Buffer!
  uniform sampler2D uSeabedColorTex;// Pre-ocean rendered seabed color buffer for shallow refraction!
  uniform sampler2D uSeabedDepthTex;// Pre-ocean hardware DepthTexture for exact water column thickness!

  uniform mat4 uInvProj;
  uniform vec2 uResolution;
  uniform float uFoamSpanM;
  uniform float uRippleSpanM;

  uniform vec3 uFocusDir;
  uniform vec3 uFocusEast;
  uniform vec3 uFocusNorth;
  uniform vec2 uCascadeOff1;
  uniform vec2 uCascadeOff2;
  uniform vec2 uCascadeOff3;
  uniform vec2 uFoamOff;

  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;
  uniform float uTime;
  uniform float uSignificantHs;
  uniform float uSeaLevelM;
  uniform float uFocusWindMs;
  uniform vec3 uWindDir3D;
  uniform float uCloudSpin;
  uniform float uCamAltitude;

  uniform vec3 uBoatPos;
  uniform vec3 uBoatFwd;
  uniform float uBoatSpeedMs;
  uniform vec4 uBoatDims;
  uniform vec3 uBuoyPos;
  uniform float uEnableSeabed;
  uniform float uEnableCaustics;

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

  // Reconstruct linear eye-space depth from hardware depth buffer
  float linearizeSeabedDepth(vec2 screenUV, float rawDepth) {
    vec4 clip = vec4(screenUV * 2.0 - 1.0, rawDepth * 2.0 - 1.0, 1.0);
    vec4 viewP = uInvProj * clip;
    return -viewP.z / max(viewP.w, 0.00001);
  }

  // Dual-layer animated underwater sunlight caustics pattern
  float sampleCaustics(vec2 posM, float t) {
    vec2 p1 = posM * 0.24 + vec2(t * 0.22, -t * 0.16);
    vec2 p2 = posM * 0.31 + vec2(-t * 0.18, t * 0.25);
    float c1 = abs(noise3(vec3(p1, t * 0.32)) * 2.0 - 1.0);
    float c2 = abs(noise3(vec3(p2, -t * 0.28)) * 2.0 - 1.0);
    float net = pow(clamp(1.0 - min(c1, c2), 0.0, 1.0), 4.2);
    return net;
  }

  // Expanding concentric raindrop micro-rings on close water during heavy rain squalls
  // (strictly bounded inside each cell with smooth zero-edge window -> zero square grid artifacts!)
  vec2 rainRingSlope(vec2 posM, float t) {
    vec2 cell = floor(posM * 1.05);
    vec2 f = fract(posM * 1.05) - 0.5;
    float h = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
    float h2 = fract(sin(dot(cell, vec2(269.5, 183.3))) * 43758.5453);
    float phase = fract(t * (1.25 + 0.55 * h2) + h * 11.7);
    // Keep offset + max ring radius strictly inside ±0.45 so rings never clip cell borders
    vec2 off = (vec2(fract(h * 19.3), fract(h2 * 31.7)) - 0.5) * 0.30;
    vec2 d = f - off;
    float r = length(d);
    float ringR = 0.02 + phase * 0.27;
    float cellWindow = 1.0 - smoothstep(0.33, 0.49, max(abs(f.x), abs(f.y)));
    float spawnMask = smoothstep(0.28, 0.44, h);
    float env = exp(-pow((r - ringR) / 0.042, 2.0)) * sin(phase * PI) * (1.0 - phase * 0.45) * cellWindow * spawnMask;
    float wave = sin((r - ringR) * 44.0) * env;
    return (d / max(r, 0.001)) * wave * 0.11;
  }

  float computeFootprintVariance(vec3 worldPos) {
    vec3 ddx = dFdx(worldPos);
    vec3 ddy = dFdy(worldPos);
    float area = max(dot(ddx, ddx), dot(ddy, ddy));
    return clamp(area * 0.0018, 0.0, 0.24);
  }

  float ggxSpec(vec3 N, vec3 V, vec3 L, float rough) {
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float Gv = NdotV / (NdotV * (1.0 - k) + k);
    float Gl = NdotL / (NdotL * (1.0 - k) + k);
    return D * Gv * Gl / (4.0 * NdotV + 1e-4);
  }

  void main() {
    // Allow High Tide, Storm Surge & rhythmic beach swash to flood smoothly onto low coastal terrain!
    if (vRawElev > uSeaLevelM + 2.6 + uSignificantHs * 0.55) {
      discard;
    }

    vec3 U = normalize(vSphereDir);
    vec3 toCam = cameraPosition - vWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.001);

    vec2 eqUV = dirToEquirectUV(U);
    vec4 wx = texture2D(uWeatherTex, eqUV);
    vec4 ex = texture2D(uExtraWeatherTex, eqUV);
    vec4 th = texture2D(uThermalTex, eqUV);
    float localCloudCov = wx.r;
    float localPrecip = wx.b;
    float localSnow = ex.g;
    float texWindMs = wx.a * 24.0;
    float sstNorm = th.r; // 0 = icy 0°C, 0.5 = 15°C, 0.8 = 25°C

    float angFromFocus = acos(clamp(dot(U, uFocusDir), -1.0, 1.0));
    float localWindMs = mix(uFocusWindMs, texWindMs, smoothstep(0.06, 0.28, angFromFocus));

    vec3 geoEast = normalize(uFocusEast - dot(uFocusEast, U) * U + vec3(0.0001));
    vec3 geoNorth = normalize(cross(U, geoEast));
    vec3 wDir = normalize(uWindDir3D - dot(uWindDir3D, U) * U + vec3(0.0001));

    float windFactor = clamp(localWindMs / 15.0, 0.0, 1.65);
    float orbitBlend = smoothstep(320.0, 1350.0, uCamAltitude);

    // STATIC meter-scale East/North coordinates relative to uFocusDir (100% spin-free!)
    vec3 relPos = vWorldPos - uFocusDir * PLANET_R;
    vec2 seaCoord = vec2(dot(relPos, uFocusEast), dot(relPos, uFocusNorth));

    vec2 advMeters = uFoamOff * 31.3;
    vec2 wDir2D = normalize(vec2(dot(wDir, uFocusEast), dot(wDir, uFocusNorth)) + vec2(1e-4, 0.0));
    vec2 wPerp2D = vec2(-wDir2D.y, wDir2D.x);
    vec2 gustRel = seaCoord - advMeters * 0.72;
    vec2 gustWindCoord = vec2(dot(gustRel, wDir2D) * 0.010, dot(gustRel, wPerp2D) * 0.019);
    float gustWarp = (noise3(vec3(gustWindCoord * 1.45 + vec2(7.1, -4.3), uTime * 0.015)) - 0.5) * 1.35;
    float gustRaw = noise3(vec3(gustWindCoord + vec2(gustWarp * 0.35, gustWarp), -uTime * 0.022)) * 0.65
                  + noise3(vec3(gustWindCoord * 2.35 + vec2(-9.2, 5.4), uTime * 0.031)) * 0.35;
    float waveGroupMask = smoothstep(0.24, 0.80, noise3(vec3((seaCoord - advMeters * 0.45) * 0.0075, uTime * 0.015)));
    float gustPatch = smoothstep(0.30, 0.76, gustRaw);

    vec2 macroWarp = vec2(
      noise3(vWorldPos * 0.014 + vec3(3.1, 0.0, -5.2)) - 0.5,
      noise3(vWorldPos * 0.014 + vec3(-7.4, 2.1, 4.8)) - 0.5
    ) * 7.8;
    vec2 warpedSeaCoord = seaCoord + macroWarp;

    float hsNorm = max(0.35, uSignificantHs);
    float crestExposure = smoothstep(-0.95, 0.90, vWaveHeight / hsNorm);
    float windwardFace = clamp(0.50 + 0.50 * dot(vWorldNormal, -wDir), 0.22, 1.0);
    float troughSlickMod = mix(0.28, 1.18, crestExposure * windwardFace);

    // =========================================================================
    // 1. 4-Cascade Mipmapped Choppy Normals + Coastal Lee Glassiness + "Rain Killing the Chop"
    //    Uses mutually incommensurate scales + irrational rotations + domain warp -> zero tiling!
    // =========================================================================
    vec2 uv1 = warpedSeaCoord * (1.0 / 37.0) - uCascadeOff1;
    mat2 rot2 = mat2(0.883, -0.469, 0.469, 0.883);
    vec2 uv2 = (rot2 * warpedSeaCoord) * (1.0 / 12.3) - (rot2 * uCascadeOff2);
    mat2 rot3 = mat2(0.799, 0.602, -0.602, 0.799);
    vec2 uv3 = (rot3 * (seaCoord + macroWarp * 0.32)) * (1.0 / 4.1) - (rot3 * uCascadeOff3);
    mat2 rot4 = mat2(0.423, -0.906, 0.906, 0.423);
    vec2 uv4 = (rot4 * seaCoord) * (1.0 / 1.73) - (rot4 * uCascadeOff3 * 1.48);

    vec4 s1 = texture2D(uNormalMap, uv1);
    vec4 s2 = texture2D(uNormalMap, uv2);
    vec4 s3 = texture2D(uNormalMap, uv3);
    vec4 s4 = texture2D(uNormalMap, uv4);

    vec2 g1 = (s1.xy * 2.0 - 1.0);
    mat2 invRot2 = mat2(0.883, 0.469, -0.469, 0.883);
    mat2 invRot3 = mat2(0.799, -0.602, 0.602, 0.799);
    mat2 invRot4 = mat2(0.423, 0.906, -0.906, 0.423);
    vec2 g2 = invRot2 * (s2.xy * 2.0 - 1.0);
    vec2 g3 = invRot3 * (s3.xy * 2.0 - 1.0);
    vec2 g4 = invRot4 * (s4.xy * 2.0 - 1.0);

    float microW = (1.0 / (1.0 + dist * 0.045)) * (1.0 - orbitBlend);
    float nearW  = (1.0 / (1.0 + dist * 0.011)) * (1.0 - orbitBlend);
    float midW   = (1.0 / (1.0 + dist * 0.0014)) * (1.0 - orbitBlend);
    float leeCapillary = 0.28 + 0.72 * clamp(vLeeShelter, 0.0, 1.0);
    float stormChopGain = 1.0 + 0.58 * smoothstep(7.5, 20.0, localWindMs);
    float crestRoughBoost = 1.0 + 0.40 * smoothstep(0.0, 1.35, vWaveHeight / hsNorm + (1.0 - vJacobian) * 1.15);
    float windNormGain = smoothstep(0.35, 2.8, localWindMs)
                       * (0.30 + 0.72 * windFactor)
                       * stormChopGain
                       * crestRoughBoost
                       * (0.58 + 0.66 * gustPatch)
                       * (0.72 + 0.44 * waveGroupMask)
                       * leeCapillary;

    // Real marine effect: LIQUID rain flattens high-frequency capillary ripples ("rain killing the chop");
    // frozen snow falls gently without creating liquid raindrop splash craters!
    float rainKill = smoothstep(0.32, 0.88, localPrecip) * (1.0 - localSnow);
    float capillaryDamp = mix(1.0, 0.28, rainKill);
    vec2 rainMicro = vec2(0.0);
    if (uEnableCaustics > 0.5 && rainKill > 0.04 && dist < 30.0) {
      mat2 rainRot = mat2(0.731, -0.682, 0.682, 0.731);
      vec2 rain2 = rainRingSlope((rainRot * seaCoord) * 1.47 + vec2(17.3, -29.1), uTime * 1.23);
      vec2 rain1 = rainRingSlope(seaCoord, uTime);
      rainMicro = (rain1 + rain2 * 0.85) * rainKill * (1.0 - smoothstep(8.0, 28.0, dist));
    }

    vec2 combinedSlope = (
      g1 * 0.48 * midW
      + g2 * 0.44 * midW * (0.58 + 0.46 * troughSlickMod) * mix(1.0, 0.76, rainKill)
      + g3 * 0.42 * nearW * troughSlickMod * capillaryDamp
      + g4 * 0.30 * microW * troughSlickMod * capillaryDamp
    ) * windNormGain + rainMicro;
    float detailHeight = (s1.a * 0.44 + s2.a * 0.30 + s3.a * 0.16 + s4.a * 0.10) - 0.5;

    // Geometric Kelvin V-wake & bow-wave normal relief around the moving yacht (catches real sun glints!)
    vec3 kelvinSlope3D = vec3(0.0);
    if (orbitBlend < 0.35 && uBoatSpeedMs > 0.45) {
      vec3 relB = vWorldPos - uBoatPos;
      float bDistSq = dot(relB, relB);
      if (bDistSq < 1156.0) { // within 34m of yacht
        float halfLoa = max(uBoatDims.x, 2.5);
        float halfBeam = max(uBoatDims.y, 0.9);
        float leewayR = uBoatDims.w;
        vec3 bFwd = normalize(uBoatFwd);
        vec3 bRight = normalize(cross(bFwd, U));
        vec3 wFwd = normalize(bFwd * cos(leewayR) - bRight * sin(leewayR));
        vec3 wRight = normalize(cross(wFwd, U));
        float wAlong = dot(relB, wFwd);
        float wSideSigned = dot(relB, wRight);
        float wAcross = abs(wSideSigned);
        float spdGain = clamp((uBoatSpeedMs - 0.4) / 4.2, 0.0, 1.35);

        // Divergent 19.5° Kelvin cusp ridges behind bow
        float behindBow = max(0.0, halfLoa * 0.65 - wAlong);
        if (behindBow > 0.0 && behindBow < 30.0) {
          float kHalfW = halfBeam * 0.80 + behindBow * 0.3535;
          float dArm = wAcross - kHalfW;
          float env = exp(-pow(dArm / (0.85 + behindBow * 0.055), 2.0)) * smoothstep(0.0, 2.0, behindBow) * exp(-behindBow * 0.085);
          float cusp = sin(dArm * 2.45 - uTime * 3.2) * env * spdGain * 0.18;
          kelvinSlope3D += wRight * (sign(wSideSigned) * cusp) + wFwd * (cusp * 0.35);
        }
        // Bow shoulder wave hump right ahead/beside stem
        float along = dot(relB, bFwd);
        float dBowA = along - halfLoa * 0.88;
        float bowEnv = exp(-pow(dBowA / (halfLoa * 0.34), 2.0) - pow(wAcross / (halfBeam * 1.25), 2.0));
        kelvinSlope3D += (bFwd * (-dBowA * 0.22) + bRight * (sign(wSideSigned) * 0.14)) * bowEnv * spdGain;
      }
    }

    // Razor-sharp per-pixel 2D Wave-Equation Ripple Normals & Collision Burst Foam!
    vec2 rippleSlope = vec2(0.0);
    float rippleFragBurst = 0.0;
    if (orbitBlend < 0.65 && uRippleSpanM > 1.0) {
      vec2 ripUV = seaCoord / uRippleSpanM + 0.5;
      if (ripUV.x > 0.03 && ripUV.x < 0.97 && ripUV.y > 0.03 && ripUV.y < 0.97) {
        float ripEdge = smoothstep(0.03, 0.11, ripUV.x) * smoothstep(0.97, 0.89, ripUV.x)
                      * smoothstep(0.03, 0.11, ripUV.y) * smoothstep(0.97, 0.89, ripUV.y);
        float texStep = 1.0 / 256.0;
        float invTwoDx = 128.0 / uRippleSpanM; // 1 / (2 * dx)
        float hL = texture2D(uRippleTex, ripUV + vec2(-texStep, 0.0)).r;
        float hR = texture2D(uRippleTex, ripUV + vec2( texStep, 0.0)).r;
        float hD = texture2D(uRippleTex, ripUV + vec2(0.0, -texStep)).r;
        float hU = texture2D(uRippleTex, ripUV + vec2(0.0,  texStep)).r;
        float burstHere = texture2D(uRippleTex, ripUV).b;
        float fade = ripEdge * (1.0 - orbitBlend);
        // Normal tilts opposite to height gradient (-dh/dx, -dh/dy); amplified slightly for crisp optical glints
        rippleSlope = -vec2(hR - hL, hU - hD) * invTwoDx * 1.45 * fade;
        rippleFragBurst = burstHere * fade;
      }
    }

    vec3 N = normalize(vWorldNormal + geoEast * (combinedSlope.x + rippleSlope.x) + geoNorth * (combinedSlope.y + rippleSlope.y) + kelvinSlope3D);
    if (dot(N, V) < 0.025) {
      N = normalize(N + V * (0.045 - dot(N, V)));
    }

    // =========================================================================
    // 2. Per-Point Planetary 24h Lighting + Localized Weather Cloud Shadows
    // =========================================================================
    float sunElev = dot(U, uSunDir);
    float daylight = smoothstep(-0.10, 0.24, sunElev);
    float twilight = smoothstep(-0.18, -0.01, sunElev) * (1.0 - smoothstep(0.03, 0.26, sunElev));
    float moonElev = dot(U, uMoonDir);
    float moonVis = smoothstep(-0.04, 0.22, moonElev) * (0.35 + 0.65 * uMoonPhase) * (1.0 - daylight * 0.85);

    float localStormDark = clamp(localCloudCov * 0.65 + localPrecip * 0.45, 0.0, 0.94);
    float cloudDirect = 1.0 - localStormDark * 0.72;
    vec3 sunCol = mix(vec3(1.0, 0.38, 0.14), vec3(1.0, 0.96, 0.90), smoothstep(-0.02, 0.36, sunElev))
                  * smoothstep(-0.04, 0.07, sunElev) * cloudDirect * 2.15;
    vec3 moonCol = vec3(0.26, 0.38, 0.62) * moonVis;

    vec3 clearZenith = mix(vec3(0.010, 0.020, 0.046), vec3(0.085, 0.24, 0.50), daylight);
    vec3 stormZenith = mix(vec3(0.006, 0.010, 0.020), vec3(0.068, 0.095, 0.142), daylight);
    vec3 localZenith = mix(clearZenith, stormZenith, localStormDark * 0.88);

    vec3 clearHorizon = mix(vec3(0.018, 0.034, 0.068), vec3(0.42, 0.58, 0.74), daylight);
    vec3 stormHorizon = mix(vec3(0.012, 0.018, 0.030), vec3(0.35, 0.42, 0.49), daylight);
    vec3 localHorizon = mix(clearHorizon, stormHorizon, localStormDark * 0.84);
    localHorizon = mix(localHorizon, vec3(0.68, 0.34, 0.24), twilight * (1.0 - localCloudCov * 0.55) * 0.62);

    vec3 ambientSky = mix(vec3(0.024, 0.040, 0.072), localZenith * 0.50 + localHorizon * 0.50, daylight) + moonCol * 0.20;

    // Sun-parallaxed volumetric cloud shadow projection onto the sea surface (matches orbital cloud shell!)
    float shadowAlt = mix(175.0, 72.0, orbitBlend);
    vec3 sunTan = uSunDir - dot(uSunDir, U) * U;
    float sunSec = 1.0 / max(sunElev, 0.24);
    vec3 shadowU = normalize(U + sunTan * clamp((shadowAlt / PLANET_R) * sunSec, 0.0, 0.14));
    vec4 shWx = texture2D(uWeatherTex, dirToEquirectUV(shadowU));
    float shCov = shWx.r;
    float shPrecip = shWx.b;

    float cs = cos(-uCloudSpin);
    float sn = sin(-uCloudSpin);
    vec3 rotU = vec3(shadowU.x * cs - shadowU.z * sn, shadowU.y, shadowU.x * sn + shadowU.z * cs);
    float clFreq = mix(11.5, 22.0, orbitBlend);
    float clNoise = noise3(rotU * clFreq) * 0.65 + noise3(rotU * (clFreq * 2.0)) * 0.35;
    float clThr = mix(0.66, 0.14, shCov);
    float patchShadow = smoothstep(clThr, clThr + 0.24, clNoise) * smoothstep(0.05, 0.26, shCov);
    float cloudShadow = 1.0 - clamp(patchShadow * (0.42 + 0.44 * shCov) + shPrecip * 0.32, 0.0, 0.86);

    // =========================================================================
    // 3. Baltic/Global Sea Body Absorption + Deep Wave-Valley Shading + Seabed Refraction + SSS!
    // =========================================================================
    float depthM = max(vDepth, 0.0);
    // Subtle SST water color cue: cold upwelling water looks crisp dark steel-blue; warm shallows glow turquoise!
    float warmWaterT = smoothstep(0.20, 0.62, sstNorm);
    vec3 shallowSand = mix(vec3(0.07, 0.16, 0.17), vec3(0.11, 0.24, 0.20), warmWaterT);
    vec3 midBaltic   = mix(vec3(0.011, 0.062, 0.094), vec3(0.018, 0.092, 0.115), warmWaterT);
    vec3 deepBaltic  = vec3(0.004, 0.020, 0.044);
    float shelfT = 1.0 - exp(-depthM * 0.08);
    float deepT = 1.0 - exp(-depthM * 0.015);
    vec3 waterBody = mix(shallowSand, midBaltic, shelfT);
    waterBody = mix(waterBody, deepBaltic, deepT);

    // Normalized wave elevation for physical trough self-shadowing & dramatic storm 3D relief
    float relH = (vWaveHeight + detailHeight * (0.42 + 0.45 * windFactor)) / hsNorm;
    float troughAO = clamp(mix(0.30, 1.10, smoothstep(-1.10, 0.90, relH)), 0.28, 1.12);
    float skySlope = 0.62 + 0.38 * max(dot(N, U), 0.0);
    float NdotL = max(dot(N, uSunDir), 0.0);
    vec3 bodyLit = waterBody * troughAO * skySlope * (ambientSky * 0.96 + sunCol * (0.10 + 0.22 * NdotL) * cloudShadow + moonCol * 0.24);

    // Shallow-Water Seabed Refraction, Animated Caustics & Exact Hardware-Depth Shore/Seawall Contact!
    // Strictly gated to uCamAltitude < 640m (inside Pass 1A's 680m update cutoff) so stale frames are never sampled.
    float contactWaterThick = 99.0;
    vec3 contactBedCol = bodyLit;
    float hasContactSample = 0.0;
    float seabedAltFade = 1.0 - smoothstep(480.0, 640.0, uCamAltitude);

    if (uEnableSeabed > 0.5 && seabedAltFade > 0.01 && (depthM < 16.5 || dist < 280.0)) {
      vec2 screenUV = gl_FragCoord.xy / max(uResolution, vec2(1.0));
      float rawBedZ = texture2D(uSeabedDepthTex, screenUV).r;
      if (rawBedZ < 0.9999) {
        float bedLinZ = linearizeSeabedDepth(screenUV, rawBedZ);
        float waterThickness = max(0.0, bedLinZ - vViewDepth);
        if (waterThickness < 18.0) {
          contactWaterThick = waterThickness;
          hasContactSample = 1.0;

          // Perturb screen UV by surface wave slope for crisp Snell seabed refraction!
          float shallowFade = 1.0 - smoothstep(1.8, 13.5, waterThickness);
          vec2 refractShift = clamp(combinedSlope * 0.024 * shallowFade * smoothstep(0.05, 0.65, waterThickness), vec2(-0.032), vec2(0.032));
          vec2 refUV = clamp(screenUV + refractShift, vec2(0.002), vec2(0.998));
          // Safety check: only use refracted UV if that pixel is also underwater behind the wave!
          float refBedZ = linearizeSeabedDepth(refUV, texture2D(uSeabedDepthTex, refUV).r);
          vec2 safeUV = (refBedZ > vViewDepth + 0.02) ? refUV : screenUV;
          float safeThick = max(0.01, (refBedZ > vViewDepth + 0.02 ? refBedZ : bedLinZ) - vViewDepth);

          vec3 bedCol = texture2D(uSeabedColorTex, safeUV).rgb;
          contactBedCol = bedCol;

          // Project animated sunlight caustics onto the shallow sandy/rocky seabed!
          if (uEnableCaustics > 0.5) {
            float caust = sampleCaustics(seaCoord + combinedSlope * 2.5, uTime)
                        * smoothstep(-0.02, 0.30, sunElev) * cloudShadow * shallowFade
                        * smoothstep(0.04, 0.45, safeThick);
            bedCol += sunCol * caust * vec3(0.45, 0.62, 0.58) * 0.68;
          }

          // Physical Beer-Lambert RGB underwater light absorption
          vec3 waterTrans = exp(-safeThick * vec3(0.38, 0.14, 0.11));
          bodyLit = mix(bodyLit, bedCol * waterTrans + bodyLit * (vec3(1.0) - waterTrans), seabedAltFade * 0.92);
        }
      }
    }

    // =========================================================================
    // 4. Schlick Fresnel Reflection + Valley Sky Occlusion + Overcast-Aware Emerald SSS + GGX Specular
    // =========================================================================
    float cosTheta = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);
    float footprintVar = computeFootprintVariance(vWorldPos);
    float roughDamp = 1.0 - clamp(windFactor * 0.18 + footprintVar * 0.65 + orbitBlend * 0.52, 0.0, 0.72);
    // Cat's-paw wind-gust patches visibly darken & roughen ruffled sea lanes relative to calmer glassy water
    float gustDarken = 1.0 - 0.24 * gustPatch * smoothstep(1.8, 9.5, localWindMs);
    fresnel = clamp(fresnel * roughDamp * gustDarken, 0.015, 0.84);

    // Overcast-aware subsurface scattering: thin peaked & shoaling wave crests glow emerald/sea-green
    // from both direct sun backlight AND diffuse overcast skylight transmitted through steep crests!
    float crestThin = smoothstep(0.14, 1.55, relH * 1.05 + (1.0 - vJacobian) * 0.85 + vPlungeBreaker * 1.15 + vShoalNonlin * 0.55);
    vec3 sssHalf = normalize(uSunDir + N * 0.45);
    float backSSS = pow(clamp(dot(V, -sssHalf), 0.0, 1.0), 3.4);
    float wrapSSS = pow(cosTheta, 1.35) * smoothstep(-0.05, 0.45, sunElev) * 0.28;
    float steepSkySSS = pow(1.0 - max(dot(N, U), 0.0), 1.35) * (0.38 + 0.62 * (1.0 - cosTheta)) * 0.70;
    vec3 sssTint = mix(vec3(0.032, 0.34, 0.30), vec3(0.11, 0.58, 0.47), clamp((1.0 - deepT * 0.55) + vPlungeBreaker * 0.45 + vShoalNonlin * 0.35, 0.0, 1.0));
    vec3 sssLight = sunCol * cloudShadow * 1.15 + ambientSky * (0.72 + 0.46 * localStormDark);
    vec3 sss = sssTint * (backSSS * 1.45 + wrapSSS + steepSkySSS + vPlungeBreaker * 0.60 + vShoalNonlin * 0.22) * crestThin * sssLight * (1.0 - orbitBlend);

    vec3 R = reflect(-V, N);
    float reflUp = clamp(dot(R, U), 0.005, 1.0);
    // Wave valleys physically occlude low-angle bright horizon light -> deep dark troughs vs bright silver crests!
    float valleyReflOccl = mix(0.44, 1.0, smoothstep(-1.15, 0.50, relH));
    float sunSideLobe = pow(max(dot(R, uSunDir), 0.0), 5.0) * 0.22 * daylight * (0.45 + 0.55 * (1.0 - localStormDark));
    vec3 skyRefl = (mix(localZenith, localHorizon, pow(1.0 - reflUp, 2.0)) * 0.90 + localHorizon * sunSideLobe) * valleyReflOccl;

    vec3 color = mix(bodyLit + sss, skyRefl, fresnel);

    // Rain-damped capillary slick slightly sharpens broad specular; cat's-paw gusts roughen specular
    float gustRoughMod = mix(0.80, 1.24, gustPatch * smoothstep(2.0, 10.0, localWindMs));
    float specRoughSharp = clamp(mix(0.030, 0.13, clamp(windFactor * 0.6, 0.0, 1.0)) * gustRoughMod * mix(1.0, 0.82, rainKill) + sqrt(footprintVar) * 0.48 + orbitBlend * 0.18, 0.024, 0.50);
    float specRoughBroad = clamp(mix(0.20, 0.38, clamp(windFactor * 0.65, 0.0, 1.0)) + orbitBlend * 0.14, 0.18, 0.55);

    float sunSpec = ggxSpec(N, V, uSunDir, specRoughSharp) * 0.65 + ggxSpec(N, V, uSunDir, specRoughBroad) * 0.09;
    float orbitSpecAtten = mix(1.0, 0.22, orbitBlend);
    color += sunCol * sunSpec * cloudShadow * orbitSpecAtten * (0.40 + 0.60 * fresnel);

    float moonSpec = ggxSpec(N, V, uMoonDir, specRoughSharp * 1.4) * 0.78;
    color += moonCol * moonSpec * (1.0 - orbitBlend) * 1.4;

    // Electric Thunderstorm Lightning Specular & Crest Flash on the Ocean Surface!
    if (uLightningFlash > 0.01 && orbitBlend < 0.75) {
      vec3 flashSky = vec3(0.68, 0.84, 1.0) * uLightningFlash * (1.0 - orbitBlend);
      color += flashSky * (0.28 + 1.15 * fresnel + 0.45 * max(dot(N, U), 0.0));
    }

    // =========================================================================
    // 5. Persistent Ping-Pong Foam & Wake Buffer + Domain-Warped Organic Whitecaps + Plunging Breakers!
    // =========================================================================
    if (orbitBlend < 0.82) {
      // 3 rotated, domain-warped, incommensurate foam scales eliminate ALL repeating tile/grid patterns!
      mat2 foamRotA = mat2(0.799, -0.602, 0.602, 0.799);
      mat2 foamRotB = mat2(-0.454, -0.891, 0.891, -0.454);
      vec2 foamWarp = vec2(
        noise3(vec3(seaCoord * 0.042, uTime * 0.018)) - 0.5,
        noise3(vec3(seaCoord * 0.042 + vec2(19.4, -13.7), -uTime * 0.016)) - 0.5
      ) * 3.8;
      vec2 fCoord = warpedSeaCoord + foamWarp;
      vec3 fCoarse = texture2D(uFoamMap, fCoord * (1.0 / 31.3) - uFoamOff).rgb;
      vec3 fFine   = texture2D(uFoamMap, (foamRotA * fCoord) * (1.0 / 8.7) - (foamRotA * uFoamOff * 2.1)).rgb;
      vec3 fMicro  = texture2D(uFoamMap, (foamRotB * seaCoord) * (1.0 / 5.3) - (foamRotB * uFoamOff * 1.5)).rgb;

      float macroFoamBreak = noise3(vec3((seaCoord - advMeters * 0.55) * 0.026, uTime * 0.014)) * 0.62
                           + noise3(vec3((seaCoord - advMeters * 0.85) * 0.072 + vec2(11.3, -7.9), -uTime * 0.022)) * 0.38;

      float foamBody = fCoarse.r * 0.44 + fFine.r * 0.38 + fMicro.r * 0.18;
      float foamLace = fCoarse.g * 0.40 + fFine.g * 0.42 + fMicro.g * 0.18;
      float foamBubbles = fFine.b * 0.60 + fMicro.b * 0.40;

      // Sample Persistent Ping-Pong GPU Foam & Wake Buffer (delicate subsurface bubble veils + crisp boat wakes)
      vec2 bufUV = seaCoord / uFoamSpanM + 0.5;
      float persistentFresh = 0.0;
      float persistentLingering = 0.0;
      float persistentWakeTurb = 0.0;
      if (bufUV.x > 0.02 && bufUV.x < 0.98 && bufUV.y > 0.02 && bufUV.y < 0.98) {
        vec3 pFoam = texture2D(uFoamBufferTex, bufUV).rgb;
        float bufEdge = smoothstep(0.02, 0.10, bufUV.x) * (1.0 - smoothstep(0.90, 0.98, bufUV.x))
                      * smoothstep(0.02, 0.10, bufUV.y) * (1.0 - smoothstep(0.90, 0.98, bufUV.y));
        float freshErode = smoothstep(0.14, 0.78, pFoam.r * (0.64 + 0.58 * foamBody));
        float lingerVeil = smoothstep(0.14, 0.86, pFoam.g * (0.48 + 0.72 * foamLace) * (0.65 + 0.50 * macroFoamBreak)) * 0.58;
        persistentFresh = clamp(freshErode * pFoam.r * 1.15, 0.0, 0.94) * bufEdge;
        persistentLingering = clamp(lingerVeil, 0.0, 0.58) * bufEdge;
        persistentWakeTurb = pFoam.b * bufEdge;
      }

      // Turbulent aerated wake slicks gently brighten submerged turquoise bubble scatter beneath the wake!
      if (persistentWakeTurb > 0.02) {
        color += vec3(0.04, 0.12, 0.14) * persistentWakeTurb * (0.35 + 0.65 * daylight) * (1.0 - orbitBlend);
      }

      // Realistic Beaufort-Scaled Breaking White Tops & Spilling Leeward Crests:
      // Starts scattered white horses ~9-11 kt (4.5 m/s), builds into jagged frothy crests in gales/storms!
      float windFoamEnable = smoothstep(4.2, 14.5, localWindMs) * (0.58 + 0.66 * waveGroupMask);
      float galeFoamBoost = 1.0 + 0.70 * smoothstep(11.5, 22.0, localWindMs);
      float relCrest = (vWaveHeight + detailHeight * (0.55 + 0.45 * windFactor)) / hsNorm;
      float crestFold = 1.0 - smoothstep(0.18, 0.82, vJacobian);
      float slopeEnergy = smoothstep(0.040, 0.20, 1.0 - dot(vWorldNormal, U));
      float chopPeak = smoothstep(0.22, 0.92, relCrest);
      // Leeward face spilling (downwind side of wave crest tumbles into messy lacy whitewater!)
      float leeFace = smoothstep(-0.18, 0.45, dot(vWorldNormal, wDir));
      float spillSignal = chopPeak * (0.40 + 0.60 * leeFace) * (0.50 + 0.88 * slopeEnergy);

      // Irregular multi-scale breakup so whitecaps are jagged, patchy & uneven (never uniform bands!)
      float patchBreak = smoothstep(0.26, 0.78, foamBody * 0.50 + macroFoamBreak * 0.50 + (gustPatch - 0.5) * 0.30);
      float breakSignal = max(crestFold * 1.16, max(spillSignal * 1.22, slopeEnergy * chopPeak * 1.55))
                        * smoothstep(-0.06 * hsNorm, 0.42 * hsNorm, vWaveHeight + detailHeight * 0.60)
                        * galeFoamBoost;

      float denseCore = smoothstep(0.40, 0.78, breakSignal * 0.94 + foamBody * 0.28 + foamBubbles * 0.12)
                      * (0.38 + 0.62 * patchBreak) * windFoamEnable;
      float lacySkirt = smoothstep(0.32, 0.72, breakSignal * 0.78 + foamLace * 0.38)
                      * smoothstep(0.22, 0.74, foamLace) * (0.48 + 0.52 * leeFace) * windFoamEnable * 0.68;
      float whitecap = clamp(max(denseCore, lacySkirt), 0.0, 1.0);

      // Organic Meandering Langmuir Circulation Bubble Threads (domain-warped ridged FBM, ZERO periodic striping!)
      float langmuirEnable = smoothstep(9.0, 20.5, localWindMs);
      vec2 w2D = normalize(vec2(dot(wDir, uFocusEast), dot(wDir, uFocusNorth)) + vec2(0.0001, 0.0));
      vec2 wCross = vec2(-w2D.y, w2D.x);
      float alongW = dot(warpedSeaCoord, w2D) - uTime * (1.05 + 0.13 * localWindMs);
      float crossW = dot(warpedSeaCoord, wCross);
      // Dual-scale organic meander so windrows curve, fork & break across 15..90m instead of forming parallel bars
      float meander1 = (noise3(vec3(alongW * 0.014, crossW * 0.019, uTime * 0.012)) - 0.5) * 14.5;
      float meander2 = (noise3(vec3(alongW * 0.038 + 13.7, crossW * 0.045 - 8.2, -uTime * 0.018)) - 0.5) * 5.0;
      float wCrossCurved = crossW + meander1 + meander2;
      // Narrow intermittent ridged filaments at two incommensurate crosswind scales
      float filA = 1.0 - abs(noise3(vec3(alongW * 0.010, wCrossCurved * 0.044, uTime * 0.015)) * 2.0 - 1.0);
      float filB = 1.0 - abs(noise3(vec3(alongW * 0.023 + 31.1, wCrossCurved * 0.086 - 17.4, -uTime * 0.020)) * 2.0 - 1.0);
      float thinThread = pow(clamp(filA * 0.64 + filB * 0.36, 0.0, 1.0), 4.6);
      float threadPatch = smoothstep(0.42, 0.78, macroFoamBreak * 0.62 + gustPatch * 0.38);
      float streakMask = thinThread * threadPatch * smoothstep(0.22, 0.66, foamLace)
                       * langmuirEnable * (0.30 + 0.22 * smoothstep(15.0, 24.0, localWindMs));

      // Gale/Storm spindrift spray torn downwind off sharp high peaks (> 18 kt / 9.5 m/s), domain-warped & non-periodic
      float spindriftEnable = smoothstep(9.5, 21.5, localWindMs);
      float spinNoise = noise3(vec3(alongW * 0.026 - uTime * 0.35, wCrossCurved * 0.075, uTime * 0.045)) * 0.60
                      + noise3(vec3(alongW * 0.068 - uTime * 0.72, wCrossCurved * 0.16, -uTime * 0.06)) * 0.40;
      float spindrift = smoothstep(0.48, 0.84, spinNoise * 0.64 + foamBubbles * 0.46)
                      * smoothstep(0.32, 1.05, relCrest) * (0.35 + 0.65 * leeFace)
                      * spindriftEnable * (0.35 + 0.65 * gustPatch) * 0.56;

      // Aerated Subsurface Micro-Bubble Turquoise Glow right beneath breaking whitecaps & storm foam!
      float bubbleCloud = clamp(max(whitecap * 0.90, max(persistentLingering * 0.82, spindrift * 0.60)), 0.0, 1.0);
      if (bubbleCloud > 0.02) {
        vec3 aeratedJade = vec3(0.05, 0.26, 0.25) * (0.32 + 0.68 * daylight) * (0.72 + 0.28 * cloudShadow);
        color += aeratedJade * bubbleCloud * (1.0 - whitecap * 0.68) * (1.0 - orbitBlend);
      }

      // Refracted shoreline surf + TRUE H/d > 0.78 Plunging Breaker + Pixel-Exact Seawall/Beach Contact Foam!
      float shoreZone = (1.0 - smoothstep(0.0, 12.0, depthM)) * smoothstep(-55.0, 6.0, vCoastSdf);
      float surfPulse = 0.5 + 0.5 * sin((-vCoastSdf) * 0.24 + uTime * 1.65 + fCoarse.r * 2.5);
      float shoreFoam = shoreZone * (0.36 + 0.64 * max(surfPulse * surfPulse, vSwashCrest)) * smoothstep(0.14, 0.54, foamBody + 0.28);
      float plungeLipFoam = vPlungeBreaker * smoothstep(0.12, 0.62, foamBody * 0.65 + foamBubbles * 0.55 + 0.28);

      // Hardware-depth Contact Splash & Lacy Swash Meniscus right where water meets beaches, cliffs & 3D piers/seawalls!
      float contactFoam = 0.0;
      if (hasContactSample > 0.5 && contactWaterThick < 2.2) {
        float waveLap = 0.5 + 0.5 * sin(uTime * 2.1 + seaCoord.x * 0.35 + seaCoord.y * 0.28 + fCoarse.r * 4.2);
        float lapReach = 0.55 + clamp(uSignificantHs * 0.38, 0.0, 0.95) + waveLap * 0.28;
        // Frothy leading meniscus right along the 0..0.32m edge
        float edgeLip = (1.0 - smoothstep(0.02, 0.36, contactWaterThick)) * (0.58 + 0.42 * foamBubbles);
        // Broader lacy wash apron extending 0.3..1.6m off beaches & seawalls
        float washApron = (1.0 - smoothstep(0.10, lapReach, contactWaterThick))
                        * smoothstep(0.18, 0.64, foamLace * 0.65 + foamBody * 0.45 + waveLap * 0.24)
                        * (0.55 + 0.45 * max(vSwashCrest, waveLap));
        contactFoam = clamp(max(edgeLip * 0.92, washApron * 0.85), 0.0, 0.96);
      }

      float splashSig = max(vImpulseFoam, rippleFragBurst);
      float splashFoam = splashSig * smoothstep(0.10, 0.56, foamLace * 0.55 + foamBubbles * 0.55 + splashSig * 0.25) * 0.96;

      // Instant crisp sailboat bow/hull collar scaled to active boat class LOA, Beam & heel!
      float boatWake = 0.0;
      vec3 relBoat = vWorldPos - uBoatPos;
      float boatDist = length(relBoat);
      if (boatDist < 18.0) {
        float halfLoa = max(uBoatDims.x, 2.5);
        float halfBeam = max(uBoatDims.y, 0.9);
        vec3 boatFwd = normalize(uBoatFwd);
        vec3 boatRight = normalize(cross(boatFwd, U));
        float along = dot(relBoat, boatFwd);
        float signedAcross = dot(relBoat, boatRight);
        float across = abs(signedAcross);
        float ellipR = length(vec2(along / (halfLoa * 0.94), signedAcross / (halfBeam * 1.15)));
        float hullRing = exp(-pow((ellipR - 1.0) / 0.30, 2.0)) * 0.68;
        float bowWave = exp(-pow((along - halfLoa * 0.84) / (halfLoa * 0.36), 2.0) - pow(across / (halfBeam * 1.18), 2.0))
                      * clamp(uBoatSpeedMs / 2.2, 0.2, 1.1);
        boatWake = max(hullRing, bowWave) * (0.55 + 0.65 * foamBubbles);
      }

      float buoyDist = length(vWorldPos - uBuoyPos);
      float buoyFoam = exp(-pow((buoyDist - 1.65) / 0.75, 2.0)) * (0.45 + 0.55 * foamBubbles) * 0.72;

      float combinedFoam = max(
        max(max(whitecap, max(streakMask, spindrift)), max(persistentFresh, persistentLingering)),
        max(max(max(shoreFoam, contactFoam), plungeLipFoam), max(splashFoam, max(boatWake, buoyFoam)))
      );
      float totalFoam = clamp(combinedFoam * (1.0 - orbitBlend), 0.0, 0.97);
      totalFoam *= 1.0 - smoothstep(280.0, 1400.0, dist) * 0.58;

      // 3D frothy foam relief shading: thick breaking whitecaps stay bright crisp white even under dark storm clouds,
      // while delicate lingering bubble webs & windrows retain cool sea-tinted translucency!
      float foamPuff = 0.78 + 0.34 * smoothstep(0.18, 0.82, foamBody * 0.62 + foamBubbles * 0.38);
      float foamCrestLift = 0.76 + 0.24 * max(dot(N, U), 0.0);
      float foamSun = (0.52 + 0.48 * NdotL) * foamPuff;
      vec3 freshFoamTint = vec3(0.97, 0.99, 1.00);
      vec3 bubbleFoamTint = vec3(0.68, 0.86, 0.90);
      float isFresh = clamp(max(max(denseCore, max(spindrift, contactFoam)), max(persistentFresh, plungeLipFoam)) / max(combinedFoam, 0.01), 0.0, 1.0);
      vec3 foamAlbedo = mix(bubbleFoamTint, freshFoamTint, isFresh);

      vec3 stormDayLift = vec3(0.14, 0.16, 0.19) * daylight * (0.55 + 0.45 * isFresh);
      vec3 foamCol = foamAlbedo * foamPuff * foamCrestLift
                   * (ambientSky * (1.28 + 0.32 * isFresh) + stormDayLift + sunCol * (0.52 * foamSun * cloudShadow) + moonCol * 0.50 + vec3(0.04));
      color = mix(color, foamCol, totalFoam);

      // Soft millimeter shoreline feathering: eliminates razor-sharp Z-buffer clipping where water meets sand/rock/piers!
      if (hasContactSample > 0.5 && contactWaterThick < 0.28) {
        float softEdge = smoothstep(0.0, 0.26, contactWaterThick);
        // Keep the lacy foam lip visible right up to ~3cm thickness, then feather smoothly into the wet surface behind
        float finalMix = clamp(max(softEdge, contactFoam * smoothstep(0.0, 0.08, contactWaterThick) * 0.85), 0.0, 1.0);
        color = mix(contactBedCol, color, finalMix);
      }
    }

    gl_FragColor = vec4(color, 1.0);
  }
`;

export function createOceanSystem(geoTexture: THREE.DataTexture, _sim: SeaSimulation): OceanSystem {
  const geometry = buildFocusClusteredSphere(240, 210);
  const textures = generateOceanTextures();

  const waveAInit: THREE.Vector4[] = [];
  const waveBInit: THREE.Vector4[] = [];
  for (let i = 0; i < WAVE_COUNT; i++) {
    waveAInit.push(new THREE.Vector4(1, 0, 0, 0.1));
    waveBInit.push(new THREE.Vector4(0.01, 0.3, 0, 1.0));
  }

  const impAInit: THREE.Vector4[] = [];
  const impBInit: THREE.Vector4[] = [];
  for (let i = 0; i < MAX_IMPULSES; i++) {
    impAInit.push(new THREE.Vector4(0, 1, 0, 0));
    impBInit.push(new THREE.Vector4(999, 0, 0, 0));
  }

  const material = new THREE.ShaderMaterial({
    vertexShader: OCEAN_VERTEX_SHADER,
    fragmentShader: OCEAN_FRAGMENT_SHADER,
    uniforms: {
      uWaveA: { value: waveAInit },
      uWaveB: { value: waveBInit },
      uImpulseA: { value: impAInit },
      uImpulseB: { value: impBInit },
      uGeoTex: { value: geoTexture },
      uNormalMap: { value: textures.normalMap },
      uFoamMap: { value: textures.foamMap },
      uWeatherTex: { value: null },
      uExtraWeatherTex: { value: null },
      uThermalTex: { value: null },
      uLightningFlash: { value: 0.0 },
      uFoamBufferTex: { value: null },
      uRippleTex: { value: null },
      uSeabedColorTex: { value: null },
      uSeabedDepthTex: { value: null },
      uInvProj: { value: new THREE.Matrix4() },
      uResolution: { value: new THREE.Vector2(1280, 720) },
      uFoamSpanM: { value: 320.0 },
      uRippleSpanM: { value: 160.0 },
      uFocusDir: { value: new THREE.Vector3(0, 0.45, 0.89) },
      uFocusEast: { value: new THREE.Vector3(1, 0, 0) },
      uFocusNorth: { value: new THREE.Vector3(0, 1, 0) },
      uCascadeOff1: { value: new THREE.Vector2(0, 0) },
      uCascadeOff2: { value: new THREE.Vector2(0, 0) },
      uCascadeOff3: { value: new THREE.Vector2(0, 0) },
      uFoamOff: { value: new THREE.Vector2(0, 0) },
      uCamAltitude: { value: 30.0 },
      uSignificantHs: { value: 1.4 },
      uSeaLevelM: { value: 0.0 },
      uSunDir: { value: new THREE.Vector3(0.5, 0.4, 0.7) },
      uMoonDir: { value: new THREE.Vector3(-0.5, 0.3, -0.7) },
      uMoonPhase: { value: 0.8 },
      uTime: { value: 0.0 },
      uFocusWindMs: { value: 9.0 },
      uWindDir3D: { value: new THREE.Vector3(1, 0, 0) },
      uCloudSpin: { value: 0.0 },
      uBoatPos: { value: new THREE.Vector3(0, 0, 0) },
      uBoatFwd: { value: new THREE.Vector3(0, 0, -1) },
      uBoatSpeedMs: { value: 0.0 },
      uBoatDims: { value: new THREE.Vector4(3.75, 1.28, 0.0, 0.0) },
      uBuoyPos: { value: new THREE.Vector3(0, 0, 0) },
      uEnableSeabed: { value: 1.0 },
      uEnableCaustics: { value: 1.0 },
    },
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;

  const upAxis = new THREE.Vector3(0, 1, 0);
  const camDir = new THREE.Vector3();

  let prevFocus = { x: 0, y: 0.45, z: 0.89 };
  let hasPrevFocus = false;
  let off1E = 0, off1N = 0;
  let off2E = 0, off2N = 0;
  let off3E = 0, off3N = 0;
  let foamE = 0, foamN = 0;

  return {
    mesh,
    material,
    update(
      simInst,
      camera,
      weatherTex,
      extraWeatherTex,
      thermalTex,
      foamBufferTex,
      foamSpanM,
      rippleBufferTex,
      rippleSpanM,
      seabedColorTex,
      seabedDepthTex,
      bufWidth,
      bufHeight,
      cloudSpinRad,
      dt,
      enableSeabed = true,
      enableCaustics = true
    ) {
      camDir.copy(camera.position).normalize();
      mesh.quaternion.setFromUnitVectors(upAxis, camDir);

      const u = material.uniforms;
      const atmo = simInst.getAtmosphere();
      const wind = simInst.sampleWindAtDir(simInst.focusDir, 10.0);
      const safeDt = Math.max(0, Math.min(dt, 1.2));

      const wA = u.uWaveA.value as THREE.Vector4[];
      const wB = u.uWaveB.value as THREE.Vector4[];
      const srcA = simInst.ocean.gpuWaveDataA;
      const srcB = simInst.ocean.gpuWaveDataB;
      for (let i = 0; i < WAVE_COUNT; i++) {
        const b = i * 4;
        wA[i].set(srcA[b], srcA[b + 1], srcA[b + 2], srcA[b + 3]);
        wB[i].set(srcB[b], srcB[b + 1], srcB[b + 2], srcB[b + 3]);
      }

      const iA = u.uImpulseA.value as THREE.Vector4[];
      const iB = u.uImpulseB.value as THREE.Vector4[];
      const srcIA = simInst.ocean.gpuImpulseA;
      const srcIB = simInst.ocean.gpuImpulseB;
      for (let i = 0; i < MAX_IMPULSES; i++) {
        const b = i * 4;
        iA[i].set(srcIA[b], srcIA[b + 1], srcIA[b + 2], srcIA[b + 3]);
        iB[i].set(srcIB[b], srcIB[b + 1], srcIB[b + 2], srcIB[b + 3]);
      }

      const f = getTangentFrame(simInst.focusDir);

      if (hasPrevFocus) {
        const dFocus = {
          x: simInst.focusDir.x - prevFocus.x,
          y: simInst.focusDir.y - prevFocus.y,
          z: simInst.focusDir.z - prevFocus.z,
        };
        const moveE = dot3(dFocus, f.east) * PLANET_RADIUS;
        const moveN = dot3(dFocus, f.north) * PLANET_RADIUS;
        if (Math.hypot(moveE, moveN) < 300) {
          off1E -= moveE / 37.0;
          off1N -= moveN / 37.0;
          off2E -= moveE / 12.3;
          off2N -= moveN / 12.3;
          off3E -= moveE / 4.1;
          off3N -= moveN / 4.1;
          foamE -= moveE / 31.3;
          foamN -= moveN / 31.3;
        }
      }
      prevFocus = { x: simInst.focusDir.x, y: simInst.focusDir.y, z: simInst.focusDir.z };
      hasPrevFocus = true;

      const wDirE = Math.sin(wind.toRad);
      const wDirN = Math.cos(wind.toRad);
      const driftBase = 0.72 + 0.16 * wind.speedMs;

      off1E = (off1E + wDirE * 0.030 * driftBase * safeDt) % 100.0;
      off1N = (off1N + wDirN * 0.030 * driftBase * safeDt) % 100.0;
      off2E = (off2E + wDirE * 0.062 * driftBase * safeDt) % 100.0;
      off2N = (off2N + wDirN * 0.062 * driftBase * safeDt) % 100.0;
      off3E = (off3E + wDirE * 0.115 * driftBase * safeDt) % 100.0;
      off3N = (off3N + wDirN * 0.115 * driftBase * safeDt) % 100.0;

      const foamSpd = 0.014 + 0.008 * wind.speedMs;
      foamE = (foamE + wDirE * foamSpd * safeDt) % 100.0;
      foamN = (foamN + wDirN * foamSpd * safeDt) % 100.0;

      const alt = Math.max(0.5, camera.position.length() - PLANET_RADIUS);
      u.uWeatherTex.value = weatherTex;
      u.uExtraWeatherTex.value = extraWeatherTex;
      u.uThermalTex.value = thermalTex;
      u.uLightningFlash.value = simInst.lightning.focusFlashIntensity;
      u.uFoamBufferTex.value = foamBufferTex;
      u.uFoamSpanM.value = foamSpanM;
      u.uRippleTex.value = rippleBufferTex;
      u.uRippleSpanM.value = rippleSpanM;
      u.uSeabedColorTex.value = seabedColorTex;
      u.uSeabedDepthTex.value = seabedDepthTex;
      u.uInvProj.value.copy(camera.projectionMatrixInverse);
      u.uResolution.value.set(bufWidth, bufHeight);

      u.uFocusDir.value.set(simInst.focusDir.x, simInst.focusDir.y, simInst.focusDir.z);
      u.uFocusEast.value.set(f.east.x, f.east.y, f.east.z);
      u.uFocusNorth.value.set(f.north.x, f.north.y, f.north.z);
      u.uCascadeOff1.value.set(off1E, off1N);
      u.uCascadeOff2.value.set(off2E, off2N);
      u.uCascadeOff3.value.set(off3E, off3N);
      u.uFoamOff.value.set(foamE, foamN);

      u.uCamAltitude.value = alt;
      u.uSignificantHs.value = simInst.getSeaSummary().significantWaveHeightM;
      u.uSeaLevelM.value = simInst.ocean.seaLevelM;
      u.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      u.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      u.uMoonPhase.value = atmo.moonPhase;
      u.uTime.value = simInst.simTimeSec;
      u.uFocusWindMs.value = wind.speedMs;

      u.uWindDir3D.value.set(
        f.east.x * wDirE + f.north.x * wDirN,
        f.east.y * wDirE + f.north.y * wDirN,
        f.east.z * wDirE + f.north.z * wDirN
      ).normalize();
      u.uCloudSpin.value = cloudSpinRad;

      const hull = simInst.getTestHullState();
      const spec = simInst.getBoatSpec();
      const rHull = PLANET_RADIUS + hull.alt;
      u.uBoatPos.value.set(hull.dir.x * rHull, hull.dir.y * rHull, hull.dir.z * rHull);
      const hf = getTangentFrame(hull.dir);
      const sh = Math.sin(hull.headingRad);
      const ch = Math.cos(hull.headingRad);
      u.uBoatFwd.value.set(
        hf.east.x * sh + hf.north.x * ch,
        hf.east.y * sh + hf.north.y * ch,
        hf.east.z * sh + hf.north.z * ch
      ).normalize();
      u.uBoatSpeedMs.value = hull.speedThroughWaterKnots * 0.514444;
      (u.uBoatDims.value as THREE.Vector4).set(
        spec.loaM * 0.5,
        spec.beamM * 0.5,
        hull.roll,
        (hull.leewayDeg * Math.PI) / 180
      );

      const buoy = simInst.getBuoyState();
      const rBuoy = PLANET_RADIUS + buoy.alt;
      u.uBuoyPos.value.set(buoy.dir.x * rBuoy, buoy.dir.y * rBuoy, buoy.dir.z * rBuoy);
      u.uEnableSeabed.value = enableSeabed ? 1.0 : 0.0;
      u.uEnableCaustics.value = enableCaustics ? 1.0 : 0.0;
    },
  };
}
