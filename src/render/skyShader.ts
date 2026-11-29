import * as THREE from 'three';
import { AtmosphereState } from '../sim/types';

export interface SpaceSkySystem {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  update: (atmo: AtmosphereState) => void;
}

const SPACE_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldDir;

  void main() {
    vWorldDir = normalize(position);
    vec4 mvPos = viewMatrix * vec4(position + cameraPosition, 1.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const SPACE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying vec3 vWorldDir;

  uniform vec3 uSunDir;
  uniform vec3 uMoonDir;
  uniform float uMoonPhase;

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
    vec3 dir = normalize(vWorldDir);

    // Deep cosmic space background
    vec3 col = vec3(0.004, 0.007, 0.014);

    // Crisp multi-layer starfield
    vec3 grid = dir * 260.0;
    vec3 cell = floor(grid);
    vec3 f = fract(grid) - 0.5;
    float rnd = hash31(cell);
    if (rnd > 0.982) {
      vec3 off = (vec3(hash31(cell + 1.1), hash31(cell + 2.3), hash31(cell + 3.7)) - 0.5) * 0.65;
      float d = length(f - off);
      float bright = smoothstep(0.982, 1.0, rnd);
      vec3 starTint = mix(vec3(0.75, 0.86, 1.0), vec3(1.0, 0.92, 0.78), hash31(cell + 7.1));
      col += starTint * smoothstep(0.18, 0.015, d) * bright * bright * 2.8;
    }

    // Subtle Milky Way galactic band
    float band = exp(-pow(dot(dir, normalize(vec3(0.45, 0.62, -0.64))) * 4.2, 2.0));
    float dust = noise3(dir * 5.5) * 0.65 + noise3(dir * 12.0) * 0.35;
    col += vec3(0.045, 0.062, 0.105) * band * dust;

    // Blazing Solar disc & outer corona in space
    float sunDot = dot(dir, uSunDir);
    float sunDisc = smoothstep(0.9991, 0.9996, sunDot);
    float sunCorona = pow(max(sunDot, 0.0), 42.0) * 0.55 + pow(max(sunDot, 0.0), 6.0) * 0.06;
    col += vec3(1.0, 0.95, 0.85) * sunDisc * 9.0 + vec3(1.0, 0.86, 0.64) * sunCorona;

    // Orbiting Moon disc with subtle lunar maria & halo
    float moonDot = dot(dir, uMoonDir);
    float moonDisc = smoothstep(0.9988, 0.99935, moonDot);
    if (moonDisc > 0.001) {
      float maria = 0.78 + 0.22 * noise3(dir * 90.0);
      col += vec3(0.86, 0.91, 0.98) * moonDisc * maria * (0.65 + 0.85 * uMoonPhase);
    }
    col += vec3(0.26, 0.38, 0.60) * pow(max(moonDot, 0.0), 28.0) * 0.25 * uMoonPhase;

    gl_FragColor = vec4(col, 1.0);
  }
`;

export function createSpaceSkySystem(): SpaceSkySystem {
  const geo = new THREE.SphereGeometry(500, 48, 32);
  const material = new THREE.ShaderMaterial({
    vertexShader: SPACE_VERTEX_SHADER,
    fragmentShader: SPACE_FRAGMENT_SHADER,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    uniforms: {
      uSunDir: { value: new THREE.Vector3(0.5, 0.4, 0.7) },
      uMoonDir: { value: new THREE.Vector3(-0.5, 0.3, -0.7) },
      uMoonPhase: { value: 0.8 },
    },
  });

  const mesh = new THREE.Mesh(geo, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = -100;

  return {
    mesh,
    material,
    update(atmo) {
      material.uniforms.uSunDir.value.set(atmo.sunDir.x, atmo.sunDir.y, atmo.sunDir.z);
      material.uniforms.uMoonDir.value.set(atmo.moonDir.x, atmo.moonDir.y, atmo.moonDir.z);
      material.uniforms.uMoonPhase.value = atmo.moonPhase;
    },
  };
}
