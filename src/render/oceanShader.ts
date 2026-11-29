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
    cameraPos: THREE.Vector3,
    weatherTex: THREE.DataTexture,
    cloudSpinRad: number,
    dt: number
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
  uniform vec3 uFocusDir;
  uniform float uCamAltitude;
  uniform float uTime;
  uniform float uSignificantHs;
  uniform float uFocusWindMs;

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec3 vWorldNormal;
  varying float vJacobian;
  varying float vWaveHeight;
  varying float vDepth;
  varying float vCoastSdf;
  varying float vImpulseFoam;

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
    float depth = max(0.0, -geo.r);
    vDepth = depth;
    vCoastSdf = geo.g;

    vec3 baseWorld = u * PLANET_R;
    float distToCam = length(baseWorld - cameraPosition);

    // Regional wave scaling: smoothly modulate distant waves by local planetary weather map!
    float angFromFocus = acos(clamp(dot(u, uFocusDir), -1.0, 1.0));
    float regionalScale = 1.0;
    if (angFromFocus > 0.05) {
      float localWindMs = texture2D(uWeatherTex, uv).a * 24.0;
      float ratio = clamp(localWindMs / max(uFocusWindMs, 2.0), 0.16, 2.1);
      regionalScale = mix(1.0, ratio, smoothstep(0.05, 0.24, angFromFocus));
    }

    float shoreDamp = smoothstep(0.3, 18.0, depth) * regionalScale;
    float altFade = 1.0 - smoothstep(220.0, 950.0, uCamAltitude);
    float distFade = 1.0 - smoothstep(420.0, 1850.0, distToCam);
    float waveAtten = shoreDamp * altFade * distFade;

    // Snell's Law Coastal Bathymetric Refraction
    float refractBlend = smoothstep(42.0, 3.0, depth) * 0.78;
    vec3 nShore = vec3(0.0);
    if (refractBlend > 0.01) {
      vec2 txStep = vec2(1.0 / 512.0, 1.0 / 256.0);
      float sR = texture2D(uGeoTex, vec2(fract(uv.x + txStep.x), uv.y)).g;
      float sL = texture2D(uGeoTex, vec2(fract(uv.x - txStep.x), uv.y)).g;
      float sD = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y + txStep.y, 0.0, 1.0))).g;
      float sU = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y - txStep.y, 0.0, 1.0))).g;
      vec3 east = normalize(vec3(u.z, 0.0, -u.x) + vec3(0.0001, 0.0, 0.0));
      vec3 north = normalize(cross(u, east));
      vec3 gradS = east * (sR - sL) - north * (sD - sU);
      float gLen = length(gradS);
      if (gLen > 0.0001) nShore = gradS / gLen;
    }

    vec3 du = u - uFocusDir;
    float dispH = 0.0;
    vec3 dispT = vec3(0.0);
    vec3 slope = vec3(0.0);
    float compression = 0.0;

    if (waveAtten > 0.002) {
      for (int i = 0; i < WAVE_COUNT; i++) {
        vec4 wa = uWaveA[i];
        vec4 wb = uWaveB[i];
        float amp = wb.x * waveAtten;
        if (amp < 0.0001) continue;

        vec3 d = wa.xyz;
        float k = wa.w;
        float Q = wb.y;
        float phase = wb.z;

        vec3 tVec = d - dot(d, u) * u;
        float tLen = length(tVec);
        if (tLen < 0.08) continue;
        tVec /= tLen;

        if (refractBlend > 0.01 && length(nShore) > 0.5) {
          float alignShore = dot(tVec, nShore);
          amp *= 0.35 + 0.65 * smoothstep(-0.45, 0.35, alignShore);
          tVec = normalize(mix(tVec, nShore, refractBlend));
        }

        float theta = k * PLANET_R * dot(d, du) + phase;
        float s = sin(theta);
        float c = cos(theta);

        float qa = Q * amp;
        dispH += amp * c;
        dispT -= tVec * (qa * s);

        float comp = k * qa * c;
        float trochoidSlope = (k * amp * s) / max(0.42, 1.0 - comp);
        slope += tVec * trochoidSlope;
        compression += comp;
      }

      if (refractBlend > 0.02 && geo.g < 0.0 && geo.g > -120.0 && length(nShore) > 0.5) {
        float surfZone = smoothstep(-120.0, -22.0, geo.g) * smoothstep(0.4, 4.5, depth) * altFade * distFade;
        float surfAmp = clamp(uSignificantHs * 0.24, 0.08, 0.95) * surfZone;
        float kSurf = 0.26;
        float omegaSurf = sqrt(9.81 * kSurf * tanh(kSurf * max(depth, 1.2)));
        float surfPhase = kSurf * (-geo.g) + omegaSurf * uTime;
        float sS = sin(surfPhase);
        float cS = cos(surfPhase);
        dispH += surfAmp * cS;
        slope -= nShore * (kSurf * surfAmp * sS);
        compression += kSurf * surfAmp * 0.55 * cS;
      }
    }

    float impulseFoam = 0.0;
    if (altFade > 0.05) {
      for (int i = 0; i < MAX_IMPULSES; i++) {
        vec4 ia = uImpulseA[i];
        if (ia.w <= 0.001) continue;
        float age = uImpulseB[i].x;
        float cosAng = clamp(dot(u, ia.xyz), -1.0, 1.0);
        float r = PLANET_R * acos(cosAng);
        float ringR = age * 6.5;
        float bandW = 4.2 + age * 1.4;
        float diff = r - ringR;
        float env = exp(-(diff * diff) / (bandW * bandW)) * exp(-age * 0.28) / (1.0 + r * 0.045);
        if (env < 0.002) continue;

        float kRing = 0.72;
        float ph = kRing * diff;
        dispH += ia.w * env * cos(ph);

        vec3 rVec = u - cosAng * ia.xyz;
        float rLen = length(rVec);
        if (rLen > 0.0001) {
          rVec /= rLen;
          float dhdr = ia.w * env * (-kRing * sin(ph) - (2.0 * diff / (bandW * bandW)) * cos(ph));
          slope -= rVec * dhdr;
        }
        impulseFoam += env * ia.w * (0.65 + 0.55 * max(cos(ph), 0.0));
      }
    }

    vec3 worldPos = u * (PLANET_R + dispH) + dispT;
    vWorldPos = worldPos;
    vWorldNormal = normalize(u + slope);
    vJacobian = clamp(1.0 - compression, 0.08, 2.0);
    vWaveHeight = dispH;
    vImpulseFoam = clamp(impulseFoam, 0.0, 1.0);

    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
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
  varying float vCoastSdf;
  varying float vImpulseFoam;

  uniform sampler2D uNormalMap;   // 256px periodic 96-mode spectral wave normal + height map
  uniform sampler2D uFoamMap;     // 256px periodic Worley cellular lacy foam + bubble-web map
  uniform sampler2D uWeatherTex;  // 128x64 live planetary Nubis Weather Map (R=cov, G=type, B=precip, A=windNorm)

  uniform vec3 uFocusDir;
  uniform vec3 uFocusEast;        // STATIC geographic East tangent at uFocusDir (NEVER rotates with wind!)
  uniform vec3 uFocusNorth;       // STATIC geographic North tangent at uFocusDir (ZERO circular spinning!)
  uniform vec2 uCascadeOff1;      // Incrementally integrated UV advection offsets on CPU!
  uniform vec2 uCascadeOff2;
  uniform vec2 uCascadeOff3;
  uniform vec2 uFoamOff;

  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;
  uniform float uTime;
  uniform float uFocusWindMs;
  uniform vec3 uWindDir3D;
  uniform float uCloudSpin;
  uniform float uCamAltitude;

  uniform vec3 uBoatPos;
  uniform vec3 uBoatFwd;
  uniform float uBoatSpeedMs;
  uniform vec3 uBuoyPos;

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
    if (vCoastSdf > 6.0 && vDepth < 0.05) {
      discard;
    }

    vec3 U = normalize(vSphereDir);
    vec3 toCam = cameraPosition - vWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.001);

    // Sample LIVE localized planetary weather map at THIS exact pixel on the globe!
    vec4 wx = texture2D(uWeatherTex, dirToEquirectUV(U));
    float localCloudCov = wx.r;
    float localPrecip = wx.b;
    float texWindMs = wx.a * 24.0;

    // Blend exact focus wind nearby with per-pixel planetary weather wind farther away (and from orbit!)
    float angFromFocus = acos(clamp(dot(U, uFocusDir), -1.0, 1.0));
    float localWindMs = mix(uFocusWindMs, texWindMs, smoothstep(0.06, 0.28, angFromFocus));

    // STATIC geographic tangent basis at uFocusDir -> ZERO turntable circular spinning when wind turns!
    vec3 geoEast = normalize(uFocusEast - dot(uFocusEast, U) * U + vec3(0.0001));
    vec3 geoNorth = normalize(cross(U, geoEast));

    vec3 wDir = normalize(uWindDir3D - dot(uWindDir3D, U) * U + vec3(0.0001));

    float windFactor = clamp(localWindMs / 15.0, 0.0, 1.65);
    float orbitBlend = smoothstep(320.0, 1350.0, uCamAltitude);

    // STATIC meter-scale East/North tangent coordinates relative to uFocusDir (NEVER rotates with wind!)
    vec3 relPos = vWorldPos - uFocusDir * PLANET_R;
    vec2 seaCoord = vec2(dot(relPos, uFocusEast), dot(relPos, uFocusNorth));

    // Macro-scale non-uniformity (wave-group sets & sailing wind gusts) using static coordinates + integrated offset
    vec2 advMeters = uFoamOff * 26.0;
    float waveGroupMask = smoothstep(0.24, 0.80, noise3(vec3((seaCoord - advMeters * 0.45) * 0.0075, uTime * 0.015)));
    float gustPatch = smoothstep(0.26, 0.78, noise3(vec3((seaCoord - advMeters * 0.72) * 0.015, -uTime * 0.022)));

    vec2 macroWarp = vec2(
      noise3(vWorldPos * 0.014 + vec3(3.1, 0.0, -5.2)) - 0.5,
      noise3(vWorldPos * 0.014 + vec3(-7.4, 2.1, 4.8)) - 0.5
    ) * 7.5;
    vec2 warpedSeaCoord = seaCoord + macroWarp;

    float crestExposure = smoothstep(-1.5, 1.4, vWaveHeight);
    float windwardFace = clamp(0.55 + 0.45 * dot(vWorldNormal, -wDir), 0.25, 1.0);
    float troughSlickMod = mix(0.36, 1.12, crestExposure * windwardFace);

    // =========================================================================
    // 1. 3-Cascade Mipmapped Spectral Wave Normal Mapping (100% Spin-Free!)
    //    Offsets uCascadeOff1/2/3 integrate smoothly along wind vector every frame!
    // =========================================================================
    vec2 uv1 = warpedSeaCoord * (1.0 / 41.0) - uCascadeOff1;
    mat2 rot2 = mat2(0.883, -0.469, 0.469, 0.883);
    vec2 uv2 = (rot2 * warpedSeaCoord) * (1.0 / 13.7) - (rot2 * uCascadeOff2);
    mat2 rot3 = mat2(0.799, 0.602, -0.602, 0.799);
    vec2 uv3 = (rot3 * seaCoord) * (1.0 / 3.9) - (rot3 * uCascadeOff3);

    vec4 s1 = texture2D(uNormalMap, uv1);
    vec4 s2 = texture2D(uNormalMap, uv2);
    vec4 s3 = texture2D(uNormalMap, uv3);

    vec2 g1 = (s1.xy * 2.0 - 1.0);
    // Inverse-rotate the tangent slopes back into static (geoEast, geoNorth) space!
    mat2 invRot2 = mat2(0.883, 0.469, -0.469, 0.883);
    mat2 invRot3 = mat2(0.799, -0.602, 0.602, 0.799);
    vec2 g2 = invRot2 * (s2.xy * 2.0 - 1.0);
    vec2 g3 = invRot3 * (s3.xy * 2.0 - 1.0);

    float nearW = (1.0 / (1.0 + dist * 0.009)) * (1.0 - orbitBlend);
    float midW  = (1.0 / (1.0 + dist * 0.0016)) * (1.0 - orbitBlend * 0.92);
    float windNormGain = smoothstep(0.4, 3.0, localWindMs)
                       * (0.24 + 0.54 * windFactor)
                       * (0.68 + 0.50 * gustPatch)
                       * (0.76 + 0.38 * waveGroupMask);

    // Subtle rain-impact dimpling in heavy storm precipitation!
    float rainDimple = localPrecip * smoothstep(0.35, 0.85, localPrecip) * nearW * 0.12;
    vec2 combinedSlope = (g1 * 0.36 * midW + g2 * 0.34 * midW * (0.6 + 0.4 * troughSlickMod) + g3 * (0.34 * nearW * troughSlickMod + rainDimple)) * max(windNormGain, rainDimple * 2.0);
    float detailHeight = (s1.a * 0.5 + s2.a * 0.32 + s3.a * 0.18) - 0.5;

    vec3 N = normalize(vWorldNormal + geoEast * combinedSlope.x + geoNorth * combinedSlope.y);
    if (dot(N, V) < 0.025) {
      N = normalize(N + V * (0.045 - dot(N, V)));
    }

    // =========================================================================
    // 2. Per-Point Planetary 24h Lighting + True Localized Weather Cloud Shadows!
    // =========================================================================
    float sunElev = dot(U, uSunDir);
    float daylight = smoothstep(-0.10, 0.24, sunElev);
    float twilight = smoothstep(-0.18, -0.01, sunElev) * (1.0 - smoothstep(0.03, 0.26, sunElev));
    float moonElev = dot(U, uMoonDir);
    float moonVis = smoothstep(-0.04, 0.22, moonElev) * (0.35 + 0.65 * uMoonPhase) * (1.0 - daylight * 0.85);

    // Per-pixel sunlit clarity under Highs vs dark ominous gloom underneath Storm Fronts!
    float localStormDark = clamp(localCloudCov * 0.65 + localPrecip * 0.45, 0.0, 0.94);
    float cloudDirect = 1.0 - localStormDark * 0.72;
    vec3 sunCol = mix(vec3(1.0, 0.38, 0.14), vec3(1.0, 0.96, 0.90), smoothstep(-0.02, 0.36, sunElev))
                  * smoothstep(-0.04, 0.07, sunElev) * cloudDirect * 2.15;
    vec3 moonCol = vec3(0.26, 0.38, 0.62) * moonVis;

    vec3 clearZenith = mix(vec3(0.010, 0.020, 0.046), vec3(0.10, 0.26, 0.52), daylight);
    vec3 stormZenith = mix(vec3(0.008, 0.013, 0.024), vec3(0.13, 0.17, 0.22), daylight);
    vec3 localZenith = mix(clearZenith, stormZenith, localStormDark * 0.84);

    vec3 clearHorizon = mix(vec3(0.018, 0.034, 0.068), vec3(0.42, 0.58, 0.74), daylight);
    vec3 stormHorizon = mix(vec3(0.012, 0.018, 0.030), vec3(0.25, 0.30, 0.36), daylight);
    vec3 localHorizon = mix(clearHorizon, stormHorizon, localStormDark * 0.84);
    localHorizon = mix(localHorizon, vec3(0.68, 0.34, 0.24), twilight * (1.0 - localCloudCov * 0.55) * 0.62);

    vec3 ambientSky = mix(vec3(0.024, 0.040, 0.072), localZenith * 0.56 + localHorizon * 0.44, daylight) + moonCol * 0.20;

    // Fine moving cloud-patch shadows modulated by the localized weather map!
    float zonalRate = mix(-0.32, 1.05, smoothstep(0.14, 0.56, abs(U.y)));
    float cs = cos(-uCloudSpin * zonalRate);
    float sn = sin(-uCloudSpin * zonalRate);
    vec3 rotU = vec3(U.x * cs - U.z * sn, U.y, U.x * sn + U.z * cs);
    float clNoise = noise3(rotU * 11.5) * 0.65 + noise3(rotU * 22.0) * 0.35;
    float clThr = mix(0.68, 0.14, localCloudCov);
    float patchShadow = smoothstep(clThr, clThr + 0.26, clNoise) * smoothstep(0.04, 0.25, localCloudCov);
    float cloudShadow = 1.0 - clamp(patchShadow * (0.34 + 0.46 * localCloudCov) + localPrecip * 0.28, 0.0, 0.82);

    // =========================================================================
    // 3. Physical Baltic Sea Body Absorption + Rich Backlit Subsurface Scattering
    // =========================================================================
    float depthM = max(vDepth, 0.0);
    vec3 shallowSand = vec3(0.10, 0.22, 0.19);
    vec3 midBaltic   = vec3(0.016, 0.088, 0.112);
    vec3 deepBaltic  = vec3(0.005, 0.024, 0.048);
    float shelfT = 1.0 - exp(-depthM * 0.08);
    float deepT = 1.0 - exp(-depthM * 0.015);
    vec3 waterBody = mix(shallowSand, midBaltic, shelfT);
    waterBody = mix(waterBody, deepBaltic, deepT);

    float troughAO = clamp(0.62 + 0.38 * smoothstep(-2.2, 1.8, vWaveHeight + detailHeight * 0.6), 0.52, 1.0);
    float NdotL = max(dot(N, uSunDir), 0.0);
    vec3 bodyLit = waterBody * troughAO * (ambientSky * 0.92 + sunCol * (0.10 + 0.20 * NdotL) * cloudShadow + moonCol * 0.24);

    float crestThin = smoothstep(0.10, 1.90, vWaveHeight + detailHeight * 0.8 + (1.0 - vJacobian) * 0.9);
    vec3 sssHalf = normalize(uSunDir + N * 0.45);
    float backSSS = pow(clamp(dot(V, -sssHalf), 0.0, 1.0), 3.6);
    float wrapSSS = pow(clamp(dot(N, V), 0.0, 1.0), 1.4) * smoothstep(-0.05, 0.45, sunElev) * 0.28;
    vec3 sssTint = mix(vec3(0.025, 0.32, 0.28), vec3(0.08, 0.50, 0.42), 1.0 - deepT * 0.55);
    vec3 sss = sssTint * (backSSS * 1.45 + wrapSSS) * crestThin * (sunCol * cloudShadow + ambientSky * 0.32) * (1.0 - orbitBlend);

    // =========================================================================
    // 4. Schlick Fresnel Reflection + Bruneton Footprint-Anti-Aliased Specular BRDF
    // =========================================================================
    float cosTheta = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - cosTheta, 5.0);
    float footprintVar = computeFootprintVariance(vWorldPos);
    float roughDamp = 1.0 - clamp(windFactor * 0.20 + footprintVar * 0.65 + orbitBlend * 0.52, 0.0, 0.72);
    float gustDarken = 1.0 - 0.16 * gustPatch * smoothstep(2.0, 10.0, localWindMs);
    fresnel = clamp(fresnel * roughDamp * gustDarken, 0.015, 0.82);

    vec3 R = reflect(-V, N);
    float reflUp = clamp(dot(R, U), 0.01, 1.0);
    vec3 skyRefl = mix(localZenith, localHorizon, pow(1.0 - reflUp, 2.4)) * 0.84;

    vec3 color = mix(bodyLit + sss, skyRefl, fresnel);

    float specRoughSharp = clamp(mix(0.032, 0.13, clamp(windFactor * 0.6, 0.0, 1.0)) + sqrt(footprintVar) * 0.48 + orbitBlend * 0.18, 0.025, 0.48);
    float specRoughBroad = clamp(mix(0.20, 0.38, clamp(windFactor * 0.65, 0.0, 1.0)) + orbitBlend * 0.14, 0.18, 0.55);

    float sunSpec = ggxSpec(N, V, uSunDir, specRoughSharp) * 0.65 + ggxSpec(N, V, uSunDir, specRoughBroad) * 0.09;
    float orbitSpecAtten = mix(1.0, 0.22, orbitBlend);
    color += sunCol * sunSpec * cloudShadow * orbitSpecAtten * (0.40 + 0.60 * fresnel);

    float moonSpec = ggxSpec(N, V, uMoonDir, specRoughSharp * 1.4) * 0.78;
    color += moonCol * moonSpec * (1.0 - orbitBlend) * 1.4;

    // =========================================================================
    // 5. Lacy Cellular Worley Whitecaps + Langmuir Streaks + Sailboat Kelvin Wake!
    // =========================================================================
    if (orbitBlend < 0.82) {
      vec3 fCoarse = texture2D(uFoamMap, seaCoord * (1.0 / 26.0) - uFoamOff * 0.65).rgb;
      vec3 fFine   = texture2D(uFoamMap, seaCoord * (1.0 / 7.5) - uFoamOff * 1.45).rgb;

      float foamBody = fCoarse.r * 0.58 + fFine.r * 0.42;
      float foamLace = fCoarse.g * 0.45 + fFine.g * 0.55;
      float foamBubbles = fFine.b;

      float windFoamEnable = smoothstep(4.5, 16.5, localWindMs) * (0.55 + 0.65 * waveGroupMask);
      float crestFold = smoothstep(0.84, 0.22, vJacobian);
      float slopeEnergy = smoothstep(0.055, 0.26, 1.0 - dot(vWorldNormal, U));
      float crestElev = smoothstep(0.40, 2.05, vWaveHeight + detailHeight * 0.85);
      float breakSignal = max(crestFold * 1.04, slopeEnergy * crestElev * 1.48) * smoothstep(-0.35, 0.55, vWaveHeight);

      float denseCore = smoothstep(0.54, 0.84, breakSignal * 0.96 + foamBody * 0.42) * windFoamEnable;
      float lacySkirt = smoothstep(0.46, 0.80, breakSignal * 0.74 + foamLace * 0.50) * foamLace * windFoamEnable * 0.62;
      float whitecap = max(denseCore, lacySkirt);

      // Irregular organic Langmuir foam streaks using static coordinates (never spin!)
      float langmuirEnable = smoothstep(9.5, 21.5, localWindMs);
      vec2 streakUV = warpedSeaCoord * (1.0 / 48.0) - uFoamOff * 0.35;
      float streakCell = texture2D(uFoamMap, streakUV).g;
      float streakCluster = smoothstep(0.38, 0.80, waveGroupMask * 0.65 + gustPatch * 0.55);
      float streakMask = smoothstep(0.64, 0.91, streakCell * 0.78 + foamLace * 0.32) * streakCluster * langmuirEnable * 0.36;

      float shoreZone = (1.0 - smoothstep(0.2, 11.0, depthM)) * smoothstep(-45.0, 2.0, vCoastSdf);
      float surfPulse = 0.5 + 0.5 * sin((-vCoastSdf) * 0.26 + uTime * 1.7 + fCoarse.r * 2.5);
      float shoreFoam = shoreZone * (0.40 + 0.60 * surfPulse * surfPulse) * smoothstep(0.16, 0.58, foamBody + 0.26);

      float splashFoam = vImpulseFoam * smoothstep(0.14, 0.56, foamLace * 0.65 + foamBubbles * 0.55) * 0.95;

      float boatWake = 0.0;
      vec3 relBoat = vWorldPos - uBoatPos;
      float boatDist = length(relBoat);
      if (boatDist < 42.0) {
        vec3 boatFwd = normalize(uBoatFwd);
        vec3 boatRight = normalize(cross(boatFwd, U));
        float along = dot(relBoat, boatFwd);
        float across = abs(dot(relBoat, boatRight));

        float hullRing = exp(-pow((boatDist - 2.6) / 1.4, 2.0)) * 0.65;
        float bowWave = exp(-pow((along - 3.6) / 1.8, 2.0) - pow(across / 1.9, 2.0)) * clamp(uBoatSpeedMs / 2.2, 0.2, 1.0);
        float behind = clamp(-along - 2.0, 0.0, 36.0);
        float speedF = smoothstep(0.4, 3.2, uBoatSpeedMs);
        if (along < -1.5 && speedF > 0.02) {
          float kelvinHalfW = 1.2 + behind * 0.34;
          float vArm = exp(-pow((across - kelvinHalfW) / (0.85 + behind * 0.045), 2.0));
          float centerTrail = exp(-pow(across / (1.05 + behind * 0.06), 2.0)) * 0.72;
          float fadeTail = exp(-behind * 0.075);
          float wakePattern = (vArm + centerTrail) * fadeTail * speedF;
          boatWake = max(hullRing, max(bowWave, wakePattern * (0.45 + 0.85 * foamLace)));
        } else {
          boatWake = max(hullRing, bowWave) * (0.5 + 0.7 * foamBubbles);
        }
      }

      float buoyDist = length(vWorldPos - uBuoyPos);
      float buoyFoam = exp(-pow((buoyDist - 1.65) / 0.75, 2.0)) * (0.45 + 0.55 * foamBubbles) * 0.75;

      float totalFoam = clamp((max(max(whitecap, streakMask), max(shoreFoam, max(splashFoam, max(boatWake, buoyFoam))))) * (1.0 - orbitBlend), 0.0, 0.96);
      totalFoam *= 1.0 - smoothstep(260.0, 1300.0, dist) * 0.62;

      float foamSun = 0.55 + 0.45 * NdotL;
      vec3 foamCol = vec3(0.88, 0.92, 0.95) * (ambientSky * 0.95 + sunCol * (0.44 * foamSun * cloudShadow) + moonCol * 0.45 + vec3(0.06));
      color = mix(color, foamCol, totalFoam);
    }

    gl_FragColor = vec4(color, 1.0);
  }
`;

export function createOceanSystem(geoTexture: THREE.DataTexture, _sim: SeaSimulation): OceanSystem {
  const geometry = buildFocusClusteredSphere(192, 168);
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
      uFocusDir: { value: new THREE.Vector3(0, 0.45, 0.89) },
      uFocusEast: { value: new THREE.Vector3(1, 0, 0) },
      uFocusNorth: { value: new THREE.Vector3(0, 1, 0) },
      uCascadeOff1: { value: new THREE.Vector2(0, 0) },
      uCascadeOff2: { value: new THREE.Vector2(0, 0) },
      uCascadeOff3: { value: new THREE.Vector2(0, 0) },
      uFoamOff: { value: new THREE.Vector2(0, 0) },
      uCamAltitude: { value: 30.0 },
      uSignificantHs: { value: 1.4 },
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
      uBuoyPos: { value: new THREE.Vector3(0, 0, 0) },
    },
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;

  const upAxis = new THREE.Vector3(0, 1, 0);
  const camDir = new THREE.Vector3();

  // Incrementally integrated UV advection offsets in static (East, North) space -> ZERO circular spinning!
  let prevFocus = { x: 0, y: 0.45, z: 0.89 };
  let hasPrevFocus = false;
  let off1E = 0, off1N = 0;
  let off2E = 0, off2N = 0;
  let off3E = 0, off3N = 0;
  let foamE = 0, foamN = 0;

  return {
    mesh,
    material,
    update(simInst, cameraPos, weatherTex, cloudSpinRad, dt) {
      camDir.copy(cameraPos).normalize();
      mesh.quaternion.setFromUnitVectors(upAxis, camDir);

      const u = material.uniforms;
      const atmo = simInst.getAtmosphere();
      const wind = simInst.sampleWindAtDir(simInst.focusDir, 10.0);
      const safeDt = Math.min(dt, 0.08);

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

      // Compensate offsets smoothly when focusDir moves across the globe so ripples stay world-anchored!
      if (hasPrevFocus) {
        const dFocus = {
          x: simInst.focusDir.x - prevFocus.x,
          y: simInst.focusDir.y - prevFocus.y,
          z: simInst.focusDir.z - prevFocus.z,
        };
        const moveE = dot3(dFocus, f.east) * PLANET_RADIUS;
        const moveN = dot3(dFocus, f.north) * PLANET_RADIUS;
        if (Math.hypot(moveE, moveN) < 300) {
          off1E -= moveE / 41.0;
          off1N -= moveN / 41.0;
          off2E -= moveE / 13.7;
          off2N -= moveN / 13.7;
          off3E -= moveE / 3.9;
          off3N -= moveN / 3.9;
          foamE -= moveE / 26.0;
          foamN -= moveN / 26.0;
        }
      }
      prevFocus = { x: simInst.focusDir.x, y: simInst.focusDir.y, z: simInst.focusDir.z };
      hasPrevFocus = true;

      // Incrementally integrate UV ripple advection along wind direction (NEVER rotates coordinates!)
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

      const alt = Math.max(0.5, cameraPos.length() - PLANET_RADIUS);
      u.uWeatherTex.value = weatherTex;
      u.uFocusDir.value.set(simInst.focusDir.x, simInst.focusDir.y, simInst.focusDir.z);
      u.uFocusEast.value.set(f.east.x, f.east.y, f.east.z);
      u.uFocusNorth.value.set(f.north.x, f.north.y, f.north.z);
      u.uCascadeOff1.value.set(off1E, off1N);
      u.uCascadeOff2.value.set(off2E, off2N);
      u.uCascadeOff3.value.set(off3E, off3N);
      u.uFoamOff.value.set(foamE, foamN);

      u.uCamAltitude.value = alt;
      u.uSignificantHs.value = simInst.getSeaSummary().significantWaveHeightM;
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

      const buoy = simInst.getBuoyState();
      const rBuoy = PLANET_RADIUS + buoy.alt;
      u.uBuoyPos.value.set(buoy.dir.x * rBuoy, buoy.dir.y * rBuoy, buoy.dir.z * rBuoy);
    },
  };
}
