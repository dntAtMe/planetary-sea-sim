import * as THREE from 'three';
import { SeaSimulation } from '../sim/seaSimulation';
import { PLANET_RADIUS } from '../sim/planetMath';

export interface TerrainSystem {
  group: THREE.Group;
  update: (sim: SeaSimulation, weatherTex: THREE.DataTexture, cloudSpinRad: number) => void;
}

const TERRAIN_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define PI 3.14159265359

  uniform sampler2D uGeoTex;

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec2 vGeoUV;
  varying float vElevation;
  varying float vCoastSdf;
  varying vec3 vNormal;

  vec2 dirToEquirectUV(vec3 u) {
    float lon = atan(u.x, u.z);
    float lat = asin(clamp(u.y, -1.0, 1.0));
    return vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
  }

  void main() {
    vec3 u = normalize(position);
    vSphereDir = u;
    vec2 uv = dirToEquirectUV(u);
    vGeoUV = uv;

    vec4 geo = texture2D(uGeoTex, uv);
    float elev = geo.r;
    float sdf = geo.g;

    float radialElev = elev > -16.0 ? elev : -26.0;
    vec3 worldPos = u * (PLANET_R + radialElev);

    // High-res 1024x512 finite-difference terrain normal
    vec2 texel = vec2(1.0 / 1024.0, 1.0 / 512.0);
    float eR = texture2D(uGeoTex, vec2(fract(uv.x + texel.x), uv.y)).r;
    float eL = texture2D(uGeoTex, vec2(fract(uv.x - texel.x), uv.y)).r;
    float eD = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y + texel.y, 0.0, 1.0))).r;
    float eU = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y - texel.y, 0.0, 1.0))).r;

    vec3 east = normalize(vec3(u.z, 0.0, -u.x) + vec3(0.0001, 0.0, 0.0));
    vec3 north = normalize(cross(u, east));
    float stepM = 18.0;
    vec3 nrm = normalize(u + east * ((eL - eR) / (2.0 * stepM)) + north * ((eD - eU) / (2.0 * stepM)));

    vWorldPos = worldPos;
    vElevation = elev;
    vCoastSdf = sdf;
    vNormal = nrm;

    gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  #define PLANET_R ${PLANET_RADIUS.toFixed(1)}
  #define PI 3.14159265359

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec2 vGeoUV;
  varying float vElevation;
  varying float vCoastSdf;
  varying vec3 vNormal;

  uniform sampler2D uWeatherTex;
  uniform sampler2D uEarthDayTex;
  uniform sampler2D uEarthNightTex;
  uniform float uHasEarthTex;
  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;
  uniform float uCloudSpin;
  uniform float uTime;
  uniform float uSeaLevelM;
  uniform float uHighWaterMarkM;
  uniform float uSignificantHs;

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

  void main() {
    // Render real Earth land AND shallow underwater sandy/rocky seabed down to -15.5m for seabed refraction & caustics!
    if (vElevation < -15.5) {
      discard;
    }

    vec3 U = normalize(vSphereDir);
    float distToCam = length(cameraPosition - vWorldPos);
    float closeDetailW = 1.0 - smoothstep(180.0, 1200.0, distToCam);

    float n1 = noise3(U * 56.0);
    float n2 = noise3(U * 185.0);
    float detail = n1 * 0.62 + n2 * 0.38;

    float absLat = abs(U.y);
    float polarSnow = smoothstep(0.78, 0.91, absLat + (n1 - 0.5) * 0.12);
    float northRock = smoothstep(0.38, 0.74, absLat);

    // 1. Shallow Underwater Sandy/Rocky Seabed
    vec3 deepSeabed  = vec3(0.15, 0.20, 0.18);
    vec3 wetSandBed  = vec3(0.56, 0.50, 0.35);
    vec3 graniteRock = vec3(0.34, 0.36, 0.38);
    vec3 seabedCol = mix(deepSeabed, mix(wetSandBed, graniteRock * 0.92, northRock * 0.55), smoothstep(-13.0, -0.8, vElevation));
    float pebble = noise3(U * 380.0);
    seabedCol *= 0.78 + 0.42 * (detail * 0.6 + pebble * 0.4);

    // 2. Real NASA Blue Marble Satellite Imagery blended seamlessly with close-up biome & beach detail!
    vec3 satCol = texture2D(uEarthDayTex, vGeoUV).rgb;
    // Detect dark blue ocean leakage near 50m coastal edges in Blue Marble JPG and replace with warm coastal sand/grass!
    float isBlueLeak = smoothstep(0.02, 0.14, satCol.b - max(satCol.r, satCol.g)) * smoothstep(0.32, 0.08, satCol.r);
    vec3 fallbackCoast = mix(vec3(0.42, 0.44, 0.30), vec3(0.56, 0.51, 0.38), 1.0 - smoothstep(0.5, 8.0, vElevation));
    vec3 cleanSat = mix(satCol, fallbackCoast, isBlueLeak * 0.85);

    // Procedural fallback biome (used while texture loads + blended for crisp close-up shore beaches & rock cliffs!)
    vec3 sandShore = mix(vec3(0.60, 0.54, 0.40), graniteRock, northRock * 0.55);
    vec3 procLand = mix(sandShore, vec3(0.17, 0.30, 0.14), smoothstep(1.2, 10.0, vElevation));
    procLand = mix(procLand, vec3(0.09, 0.18, 0.10), smoothstep(10.0, 48.0, vElevation));
    procLand = mix(procLand, vec3(0.34, 0.33, 0.31), smoothstep(74.0, 118.0, vElevation));
    procLand = mix(procLand, vec3(0.88, 0.91, 0.95), max(polarSnow, smoothstep(105.0, 136.0, vElevation)));

    vec3 landAlbedo = mix(procLand, cleanSat * 1.18, uHasEarthTex);
    // Add crisp sandy coastal rim & mountain snow peaks up close
    float beachRim = (1.0 - smoothstep(0.8, 6.5, vElevation)) * (1.0 - polarSnow) * (0.45 + 0.40 * closeDetailW);
    landAlbedo = mix(landAlbedo, sandShore, beachRim);
    landAlbedo = mix(landAlbedo, vec3(0.88, 0.92, 0.96), smoothstep(108.0, 142.0, vElevation) * 0.85);
    landAlbedo *= mix(0.92 + 0.16 * detail, 0.78 + 0.42 * detail, closeDetailW);

    // Cliff highlights on steeper slopes
    float slope = 1.0 - clamp(dot(vNormal, U), 0.0, 1.0);
    landAlbedo = mix(landAlbedo, mix(vec3(0.52, 0.49, 0.44), graniteRock, northRock), smoothstep(0.10, 0.30, slope) * 0.75);

    vec3 albedo = mix(seabedCol, landAlbedo, smoothstep(uSeaLevelM - 0.65, uSeaLevelM + 0.45, vElevation));

    // Dynamic Shoreline Wet-Sand, Intertidal Darkening & Swash Sheen!
    // Responds live to Astronomical Tides, Storm Surge (uSeaLevelM) & Wave Swash Reach (uSignificantHs)
    float heightAboveWater = vElevation - uSeaLevelM;
    float wetReach = max(0.55 + uSignificantHs * 0.58, (uHighWaterMarkM - uSeaLevelM) + 0.35);
    float scallopN = noise3(U * 380.0);
    float swashPulse = sin(uTime * 1.15 + noise3(U * 140.0) * 6.283);
    float wetTop = wetReach + (scallopN - 0.5) * 0.42 + swashPulse * 0.14;
    float wetMask = (1.0 - smoothstep(-0.20, wetTop, heightAboveWater)) * (1.0 - polarSnow) * closeDetailW;
    // Active glossy swash sheen right above the current waterline (0..0.9m) where waves just receded!
    float swashSheen = smoothstep(-0.25, 0.05, heightAboveWater)
                     * (1.0 - smoothstep(0.15, wetTop * 0.85, heightAboveWater))
                     * (1.0 - polarSnow) * closeDetailW;
    // Wet sand & coastal rock darken ~44% and deepen saturation when saturated with seawater
    albedo = mix(albedo, albedo * vec3(0.52, 0.55, 0.58), wetMask * 0.86);

    // Per-pixel localized weather front lighting & cloud shadows
    vec4 wx = texture2D(uWeatherTex, vGeoUV);
    float localCloudCov = wx.r;
    float localPrecip = wx.b;

    float sunElev = dot(U, uSunDir);
    float daylight = smoothstep(-0.10, 0.24, sunElev);
    float moonElev = dot(U, uMoonDir);
    float moonVis = smoothstep(-0.04, 0.20, moonElev) * (0.35 + 0.65 * uMoonPhase) * (1.0 - daylight * 0.8);

    vec3 sunCol = mix(vec3(1.0, 0.40, 0.15), vec3(1.0, 0.96, 0.90), smoothstep(-0.02, 0.38, sunElev))
                  * smoothstep(-0.04, 0.06, sunElev) * (1.0 - localCloudCov * 0.50) * 2.2;
    vec3 moonCol = vec3(0.30, 0.42, 0.66) * moonVis;
    vec3 amb = mix(vec3(0.03, 0.045, 0.08), mix(vec3(0.26, 0.36, 0.48), vec3(0.18, 0.21, 0.25), localCloudCov * 0.65), daylight);

    // Sun-parallaxed volumetric cloud shadow projection onto continents & islands!
    float orbBlend = smoothstep(650.0, 2400.0, distToCam);
    float shadowAlt = mix(175.0, 72.0, orbBlend);
    vec3 sunTan = uSunDir - dot(uSunDir, U) * U;
    float sunSec = 1.0 / max(sunElev, 0.24);
    vec3 shadowU = normalize(U + sunTan * clamp((shadowAlt / PLANET_R) * sunSec, 0.0, 0.14));
    vec2 shUV = vec2(atan(shadowU.x, shadowU.z) / (2.0 * PI) + 0.5, 0.5 - asin(clamp(shadowU.y, -1.0, 1.0)) / PI);
    vec4 shWx = texture2D(uWeatherTex, shUV);
    float shCov = shWx.r;
    float shPrecip = shWx.b;

    float cs = cos(-uCloudSpin);
    float sn = sin(-uCloudSpin);
    vec3 rotU = vec3(shadowU.x * cs - shadowU.z * sn, shadowU.y, shadowU.x * sn + shadowU.z * cs);
    float clFreq = mix(11.5, 22.0, orbBlend);
    float clN = noise3(rotU * clFreq) * 0.65 + noise3(rotU * (clFreq * 2.0)) * 0.35;
    float clThr = mix(0.66, 0.14, shCov);
    float patchShadow = smoothstep(clThr, clThr + 0.24, clN) * smoothstep(0.05, 0.26, shCov);
    float cloudShadow = 1.0 - clamp(patchShadow * (0.42 + 0.44 * shCov) + shPrecip * 0.30, 0.0, 0.84);

    vec3 N = normalize(vNormal);
    float NdotL = max(dot(N, uSunDir), 0.0);
    float NdotM = max(dot(N, uMoonDir), 0.0);

    vec3 lit = albedo * (amb * 0.85 + sunCol * NdotL * 0.66 * cloudShadow + moonCol * NdotM * 0.38);

    // Glossy wet-sand Fresnel sky reflection + sunlit wet specular glint + subtle receding swash foam lace!
    if (swashSheen > 0.01) {
      vec3 V = normalize(cameraPosition - vWorldPos);
      float wetFres = 0.04 + 0.72 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 4.0);
      vec3 H = normalize(V + uSunDir);
      float wetSpec = pow(max(dot(N, H), 0.0), 64.0) * 0.65;
      lit = mix(lit, amb * 1.15 + sunCol * 0.16 * cloudShadow, wetFres * swashSheen * 0.58);
      lit += sunCol * wetSpec * swashSheen * cloudShadow * 0.55;

      // Subtle receding white foam lace right along the active swash wash line
      float laceBand = exp(-pow((heightAboveWater - (0.18 + 0.16 * swashPulse)) / 0.14, 2.0));
      float laceNoise = smoothstep(0.42, 0.78, noise3(U * 620.0));
      lit = mix(lit, vec3(0.86, 0.91, 0.95) * (amb * 0.9 + sunCol * 0.38 * cloudShadow + vec3(0.05)), laceBand * laceNoise * swashSheen * 0.52);
    }

    // 3. REAL NASA Black Marble Earth City Lights + Close-Up Harbor Pinpoint Sparkle on Night Hemisphere!
    float nightMask = 1.0 - smoothstep(-0.14, 0.06, sunElev);
    if (nightMask > 0.02 && vElevation > 0.3) {
      vec3 realLights = texture2D(uEarthNightTex, vGeoUV).rgb;
      float lightLuma = max(realLights.r, max(realLights.g, realLights.b));
      float cityGlow = smoothstep(0.06, 0.75, lightLuma);
      lit += vec3(1.0, 0.76, 0.38) * realLights * (1.25 + 1.15 * cityGlow) * nightMask * uHasEarthTex;

      // Extra fine close-up coastal harbor twinkle when flying near cities at night
      if (closeDetailW > 0.05 && polarSnow < 0.5) {
        float coastBand = smoothstep(2.0, 14.0, vCoastSdf) * (1.0 - smoothstep(18.0, 75.0, vCoastSdf));
        vec3 gPos = U * 280.0;
        vec3 gCell = floor(gPos);
        vec3 gFrac = fract(gPos) - 0.5;
        float citySeed = hash31(gCell);
        if (citySeed > 0.90) {
          vec3 off = (vec3(hash31(gCell + 1.3), hash31(gCell + 2.7), hash31(gCell + 4.1)) - 0.5) * 0.55;
          float d2 = dot(gFrac - off, gFrac - off);
          float pinpoint = exp(-d2 * 48.0);
          float blink = 0.78 + 0.22 * sin(uTime * 1.8 + citySeed * 90.0);
          lit += vec3(1.0, 0.74, 0.34) * pinpoint * coastBand * nightMask * blink * closeDetailW * 1.6;
        }
      }
    }

    gl_FragColor = vec4(lit, 1.0);
  }
`;

function createPlaceholderTexture(r: number, g: number, b: number): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array([r, g, b, 255]), 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

export function createTerrainSystem(geoTexture: THREE.DataTexture, _sim: SeaSimulation): TerrainSystem {
  const sphereGeo = new THREE.SphereGeometry(1.0, 384, 192);

  const dayFallback = createPlaceholderTexture(65, 92, 58);
  const nightFallback = createPlaceholderTexture(0, 0, 0);

  const material = new THREE.ShaderMaterial({
    vertexShader: TERRAIN_VERTEX_SHADER,
    fragmentShader: TERRAIN_FRAGMENT_SHADER,
    uniforms: {
      uGeoTex: { value: geoTexture },
      uWeatherTex: { value: null },
      uEarthDayTex: { value: dayFallback },
      uEarthNightTex: { value: nightFallback },
      uHasEarthTex: { value: 0.0 },
      uSunDir: { value: new THREE.Vector3(0.5, 0.4, 0.7) },
      uMoonDir: { value: new THREE.Vector3(-0.5, 0.3, -0.7) },
      uMoonPhase: { value: 0.8 },
      uCloudSpin: { value: 0.0 },
      uTime: { value: 0.0 },
      uSeaLevelM: { value: 0.0 },
      uHighWaterMarkM: { value: 0.6 },
      uSignificantHs: { value: 1.2 },
    },
  });

  // Load real public-domain NASA Blue Marble & Black Marble City Lights textures asynchronously
  const baseUrl = import.meta.env.BASE_URL || './';
  const loader = new THREE.TextureLoader();
  loader.load(`${baseUrl}assets/earth-blue-marble.jpg`, (tex) => {
    tex.flipY = false;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    tex.needsUpdate = true;
    material.uniforms.uEarthDayTex.value = tex;
    material.uniforms.uHasEarthTex.value = 1.0;
  });
  loader.load(`${baseUrl}assets/earth-night.jpg`, (tex) => {
    tex.flipY = false;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    material.uniforms.uEarthNightTex.value = tex;
  });

  const mesh = new THREE.Mesh(sphereGeo, material);
  mesh.frustumCulled = false;

  const group = new THREE.Group();
  group.add(mesh);

  return {
    group,
    update(simInst, weatherTex, cloudSpinRad) {
      const u = material.uniforms;
      const atmo = simInst.getAtmosphere();
      const sl = simInst.sampleSeaLevelAtDir(simInst.focusDir);
      u.uWeatherTex.value = weatherTex;
      u.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      u.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      u.uMoonPhase.value = atmo.moonPhase;
      u.uCloudSpin.value = cloudSpinRad;
      u.uTime.value = simInst.simTimeSec;
      u.uSeaLevelM.value = sl.seaLevelM;
      u.uHighWaterMarkM.value = sl.highWaterMarkM;
      u.uSignificantHs.value = simInst.getSeaSummary().significantWaveHeightM;
    },
  };
}
