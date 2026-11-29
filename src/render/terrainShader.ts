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

    vec2 texel = vec2(1.0 / 512.0, 1.0 / 256.0);
    float eR = texture2D(uGeoTex, vec2(fract(uv.x + texel.x), uv.y)).r;
    float eL = texture2D(uGeoTex, vec2(fract(uv.x - texel.x), uv.y)).r;
    float eD = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y + texel.y, 0.0, 1.0))).r;
    float eU = texture2D(uGeoTex, vec2(uv.x, clamp(uv.y - texel.y, 0.0, 1.0))).r;

    vec3 east = normalize(vec3(u.z, 0.0, -u.x) + vec3(0.0001, 0.0, 0.0));
    vec3 north = normalize(cross(u, east));
    float stepM = 28.0;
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

  varying vec3 vWorldPos;
  varying vec3 vSphereDir;
  varying vec2 vGeoUV;
  varying float vElevation;
  varying float vCoastSdf;
  varying vec3 vNormal;

  uniform sampler2D uWeatherTex;
  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;
  uniform float uCloudSpin;
  uniform float uTime;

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
    // Render land AND shallow underwater sandy/rocky seabed down to -15m so Ocean shader can refract real bathymetry + caustics!
    if (vElevation < -15.5) {
      discard;
    }

    vec3 U = normalize(vSphereDir);
    float n1 = noise3(U * 48.0);
    float n2 = noise3(U * 145.0);
    float detail = n1 * 0.65 + n2 * 0.35;

    float absLat = abs(U.y);
    float polarSnow = smoothstep(0.76, 0.90, absLat + (n1 - 0.5) * 0.14);
    float northRock = smoothstep(0.32, 0.72, absLat);

    vec3 deepSeabed  = vec3(0.16, 0.21, 0.18);
    vec3 wetSandBed  = vec3(0.56, 0.50, 0.35);
    vec3 sandShore   = vec3(0.58, 0.52, 0.39);
    vec3 graniteRock = vec3(0.34, 0.36, 0.38);
    vec3 shoreCol    = mix(sandShore, graniteRock, northRock);

    vec3 coastalGrass = vec3(0.18, 0.31, 0.14);
    vec3 borealPine   = vec3(0.085, 0.175, 0.105);
    vec3 mountainRock = vec3(0.32, 0.33, 0.31);
    vec3 snowCap      = vec3(0.86, 0.90, 0.95);

    vec3 seabedCol = mix(deepSeabed, mix(wetSandBed, graniteRock * 0.95, northRock * 0.65), smoothstep(-13.0, -0.8, vElevation));
    // Subtle sand-ripple & pebble variation on shallow seabed
    float pebble = noise3(U * 380.0);
    seabedCol *= 0.78 + 0.42 * (detail * 0.6 + pebble * 0.4);

    vec3 landAlbedo = mix(shoreCol, coastalGrass, smoothstep(1.2, 10.0, vElevation));
    landAlbedo = mix(landAlbedo, borealPine, smoothstep(10.0, 44.0, vElevation));
    landAlbedo = mix(landAlbedo, mountainRock, smoothstep(78.0, 118.0, vElevation));
    landAlbedo = mix(landAlbedo, snowCap, max(polarSnow, smoothstep(104.0, 132.0, vElevation)));
    landAlbedo *= 0.80 + 0.38 * detail;

    vec3 albedo = mix(seabedCol, landAlbedo, smoothstep(-0.6, 0.4, vElevation));

    float slope = 1.0 - clamp(dot(vNormal, U), 0.0, 1.0);
    albedo = mix(albedo, mix(vec3(0.62, 0.60, 0.54), graniteRock, northRock), smoothstep(0.08, 0.28, slope));

    // Per-pixel localized weather front lighting & cloud shadows!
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

    float zonalRate = mix(-0.32, 1.05, smoothstep(0.14, 0.56, abs(U.y)));
    float cs = cos(-uCloudSpin * zonalRate);
    float sn = sin(-uCloudSpin * zonalRate);
    vec3 rotU = vec3(U.x * cs - U.z * sn, U.y, U.x * sn + U.z * cs);
    float clN = noise3(rotU * 11.5) * 0.65 + noise3(rotU * 22.0) * 0.35;
    float clThr = mix(0.68, 0.14, localCloudCov);
    float patchShadow = smoothstep(clThr, clThr + 0.26, clN) * smoothstep(0.04, 0.25, localCloudCov);
    float cloudShadow = 1.0 - clamp(patchShadow * (0.34 + 0.46 * localCloudCov) + localPrecip * 0.26, 0.0, 0.80);

    vec3 N = normalize(vNormal);
    float NdotL = max(dot(N, uSunDir), 0.0);
    float NdotM = max(dot(N, uMoonDir), 0.0);

    vec3 lit = albedo * (amb * 0.85 + sunCol * NdotL * 0.64 * cloudShadow + moonCol * NdotM * 0.38);

    float nightMask = 1.0 - smoothstep(-0.14, 0.06, sunElev);
    if (nightMask > 0.02 && polarSnow < 0.5 && vElevation > 0.5) {
      float coastBand = smoothstep(2.0, 14.0, vCoastSdf) * (1.0 - smoothstep(18.0, 85.0, vCoastSdf));
      vec3 gPos = U * 260.0;
      vec3 gCell = floor(gPos);
      vec3 gFrac = fract(gPos) - 0.5;
      float citySeed = hash31(gCell);
      if (citySeed > 0.90) {
        vec3 off = (vec3(hash31(gCell + 1.3), hash31(gCell + 2.7), hash31(gCell + 4.1)) - 0.5) * 0.55;
        float d2 = dot(gFrac - off, gFrac - off);
        float pinpoint = exp(-d2 * 48.0);
        float warmGlow = exp(-d2 * 10.0) * 0.25;
        float blink = 0.78 + 0.22 * sin(uTime * 1.8 + citySeed * 90.0);
        lit += vec3(1.0, 0.74, 0.34) * (pinpoint + warmGlow) * coastBand * nightMask * blink * 2.1;
      }
    }

    gl_FragColor = vec4(lit, 1.0);
  }
`;

export function createTerrainSystem(geoTexture: THREE.DataTexture, _sim: SeaSimulation): TerrainSystem {
  const sphereGeo = new THREE.SphereGeometry(1.0, 320, 160);

  const material = new THREE.ShaderMaterial({
    vertexShader: TERRAIN_VERTEX_SHADER,
    fragmentShader: TERRAIN_FRAGMENT_SHADER,
    uniforms: {
      uGeoTex: { value: geoTexture },
      uWeatherTex: { value: null },
      uSunDir: { value: new THREE.Vector3(0.5, 0.4, 0.7) },
      uMoonDir: { value: new THREE.Vector3(-0.5, 0.3, -0.7) },
      uMoonPhase: { value: 0.8 },
      uCloudSpin: { value: 0.0 },
      uTime: { value: 0.0 },
    },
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
      u.uWeatherTex.value = weatherTex;
      u.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      u.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      u.uMoonPhase.value = atmo.moonPhase;
      u.uCloudSpin.value = cloudSpinRad;
      u.uTime.value = simInst.simTimeSec;
    },
  };
}
