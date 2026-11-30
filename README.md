# Planetary Sea Sim

**A real-time, physically grounded 3D Miniature Earth ocean, meteorology, 3-deck WMO cloud, and 6-DOF sailing simulator built with TypeScript, Three.js, and custom WebGL2 GLSL shaders.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-0ea5e9?style=for-the-badge&logo=github)](https://dntatme.github.io/planetary-sea-sim/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178c6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Three.js](https://img.shields.io/badge/Three.js-r181_WebGL2-000000?style=for-the-badge&logo=threedotjs)](https://threejs.org/)
[![Diagnostics](https://img.shields.io/badge/Physics_Diagnostics-ALL_PASSING-22c55e?style=for-the-badge)](#visualizations--physics-diagnostics)

> **Launch in your browser:** **[https://dntatme.github.io/planetary-sea-sim/](https://dntatme.github.io/planetary-sea-sim/)**

![Planetary Sea Sim Global Atmosphere, WMO Clouds, SST & Swell Atlas](docs/images/05-global-weather-ocean-map.png)
*Live headless snapshot directly from `SeaSimulation`: 3-deck WMO clouds & frontal polylines (top-left), 6 hPa sea-level pressure isobars & 300 hPa thermal-wind jet stream (top-right), global SST & ocean currents (bottom-left), and 2-band dispersive great-circle groundswell height (bottom-right).*

---

## Architecture

The simulation core ([`src/sim/`](src/sim/)) is **100% renderer-independent** (zero Three.js or DOM imports), enabling deterministic headless simulations, automated physics regression tests, and Node.js CLI diagnostics alongside the real-time WebGL2 globe renderer.

```mermaid
flowchart LR
  subgraph SIM["Renderer-Independent Physics Core (src/sim/)"]
    GEO["Earth Topography, Bathymetry<br/>& Ocean Currents"]
    ATMO["Pressure, Cyclones, Fronts,<br/>300 hPa Jet & 3-Deck WMO Clouds"]
    THERM["Air-Sea Thermodynamics,<br/>LCL/CAPE/CIN, Fog & Cold Wake"]
    MOIST["Advected PWAT Moisture<br/>& Convective Microburst Cells"]
    WIND["MABL Wind Engine<br/>(Monin-Obukhov, Ekman, Venturi)"]
    WAVE["48-Bin JONSWAP/TMA Waves,<br/>2-Band Geodesic Swell & Tides"]
    BOAT["6-DOF Sailing Yacht,<br/>ODAS Buoy & Drifters"]

    GEO --> ATMO & THERM & WIND & WAVE & BOAT
    ATMO <--> THERM
    ATMO <--> MOIST
    ATMO & THERM & MOIST --> WIND
    WIND <--> WAVE
    WAVE & WIND --> BOAT
  end

  subgraph OUT["Presentation, Audio & Diagnostics"]
    GPU["WebGL2 Shaders (src/render/)<br/>3D Perlin-Worley Clouds, Ocean & Wake"]
    HUD["Nautical HUD, Radar & Polar Charts<br/>(src/ui/)"]
    SFX["Procedural Storm & Sailing WebAudio<br/>(src/audio/)"]
    DIAG["Headless Diagnostics CLI<br/>(npm run diag)"]
  end

  SIM --> GPU & HUD & SFX & DIAG
```

---

## Key Simulation Systems

### 1. Planetary Meteorology, Sounding & 3-Deck WMO Clouds
- **Emergent Cyclogenesis & Storm Lifecycles ([`pressureField.ts`](src/sim/pressureField.ts)):** Extratropical cyclones evolve through *Incipient Wave → Mature Cyclone → Occluded & Filling → Dissipation* with Norwegian Cyclone Model comma heads, trailing cold fronts, warm fronts, occluded wraps, and dry slots. Warm-core tropical cyclones (Hurricanes / Typhoons / Cyclones) feature calm clear eyes, Holland-B radial profiles, eyewalls, spiral rainbands, trade-wind westward steering, mid-latitude recurvature, and weakening over land, cold water, or strong vertical wind shear.
- **Synoptic Balance & 300/500 hPa Thermal-Wind Jet Stream:** Latitude-true Coriolis scaling ($V_g \propto 1/\max(|\sin\phi|, 0.28)$), cyclostrophic gradient-wind curvature damping, Land vs. Ocean cross-isobar friction (15° / 0.94× over open sea vs. 33° / 0.62× over rough land), and an upper-level thermal-wind jet that steers mid-latitude cyclones and inhibits tropical cyclogenesis under high shear.
- **Thermodynamic Sounding & Fog Regimes ([`temperatureField.ts`](src/sim/temperatureField.ts)):** Espy LCL cloud base ($z_{\text{LCL}} = 125(T - T_d)$), 4-level parcel buoyancy integration for physical CAPE & CIN ($\text{J/kg}$), Ekman coastal upwelling, **Arctic Sea Smoke** (frigid air over unfrozen water), **Advection Sea Fog**, and **Pre-Dawn Land Radiation Fog**.
- **All 10 WMO Cloud Genera + `Ac len` ([`cloudNoise3D.ts`](src/render/cloudNoise3D.ts), [`atmosphereShell.ts`](src/render/atmosphereShell.ts)):** Independent Low (`St`, `Sc`, `Cu`, `Cb`), Mid (`As`, `Ac`, `Ns`, `Ac len`), and High (`Ci`, `Cs`, `Cc`, `Cb Incus`) decks raymarched through tileable WebGL2 `sampler3D` Perlin–Worley (`64³`) and detail erosion (`32³`) noise volumes—complete with **22° ice-crystal solar/lunar halos** through `Cs`, **Virga** rain streaks, **Mammatus** anvil pouches, and true geometric planet-sphere Earth twilight shadows.
- **Discrete Thunderstorm Cells & 360° Microbursts ([`convectiveCells.ts`](src/sim/convectiveCells.ts), [`lightningEngine.ts`](src/sim/lightningEngine.ts)):** 35–65 min developing/mature/dissipating convective cells with rain-cooled cold pools, arcus shelf clouds, daughter-cell squall propagation, radially divergent microburst outflows (active even in 0 kt ambient wind), and charge-gated lightning + delayed thunder.

### 2. Spectral Ocean Waves, 2-Band Swell, Tides & Air–Sea Coupling
- **48-Bin JONSWAP + TMA + Mitsuyasu Wave Engine ([`oceanWaveEngine.ts`](src/sim/oceanWaveEngine.ts)):** Fetch-limited directional wave energy with Bouws et al. (1985) TMA shallow-water attenuation, Mitsuyasu frequency-dependent directional spreading, physical wave-age wind-sea/swell partitioning, Green's Law shoaling ($K_s$), WKB Snell's Law coastal refraction, Doppler wave–current wavenumber contraction ("wind against tide"), finite-depth $\coth(kd)$ orbital velocities, explicit surface **Stokes drift**, and **Iribarren surf-similarity** ($\xi$) plunging/spilling breaker modulation—1:1 synchronized with the GPU ocean shader.
- **2-Band Dispersive Great-Circle Swell Grid ([`swellGrid.ts`](src/sim/swellGrid.ts)):** Fast ~13.5 s forerunner groundswell and ~8.5 s main storm swell advected along exact 3D spherical great-circle geodesics with zero polar distortion and clean continental/island lee shadowing.
- **Synodic Lunar Tides, Currents & Two-Way Feedback ([`seaLevelEngine.ts`](src/sim/seaLevelEngine.ts), [`windEngine.ts`](src/sim/windEngine.ts), [`moistureField.ts`](src/sim/moistureField.ts)):** 29.53-day synodic lunar Spring/Neap M2+S2 astronomical tides, flood/ebb tidal streams, inverse-barometer storm surges, Baltic Outflow & major global currents, persistent **Hurricane Cold-Wake** SST cooling, breaking-wave sea-spray evaporation boost, and wave-age **Charnock aerodynamic roughness** $z_0$.

### 3. Tactical MABL Wind & 6-DOF Sailing Simulator
- **Marine Atmospheric Boundary Layer ([`windEngine.ts`](src/sim/windEngine.ts)):** Full Businger–Dyer Monin–Obukhov similarity vertical wind profile $\psi_m(z/L)$, hemisphere-signed **Ekman directional veering/backing with altitude**, local-wind-advected gust cells synced with anisotropic ocean cat's-paw ripples, sea/land breeze fronts, and elevation-aware coastal cliff lee shadows, **Strait Venturi funneling**, and headland acceleration.
- **3D Strip-Theory Sails & 6-DOF Naval Architecture ([`src/sim/sailing/`](src/sim/sailing/)):**
  - Two distinct yacht classes: **Light Racer** (9.4 m) and **Heavy Offshore Cruiser** (12.8 m).
  - **5-strip Mainsail, 4-strip Jib, and 3-strip Asymmetric Gennaker** integrating height-sheared Ekman wind, $\omega \times r$ masthead roll/pitch damping, boom vang twist, outhaul camber, explicit induced drag $C_{Di}$, and Fossati/ORC jib–main slot interaction.
  - **10-station 3D spherical hull buoyancy**, Delft Systematic Yacht Hull Series (DSYHS) heeled residuary resistance with $C^1$ planing transition, inflow-normal keel & rudder foils with heel ventilation/broach stall, added-mass Coriolis & Munk yaw moment, lateral Froude–Krylov wave force, **Ochi–Motter bow slamming** with 3D spray particles, live tidal/wave-trough grounding, and anti-windup **PID Compass & Wind-Vane Autopilot**.
- **WebGL2 Optics & Procedural Acoustics ([`oceanShader.ts`](src/render/oceanShader.ts), [`stormAudio.ts`](src/audio/stormAudio.ts)):** 19.5° Kelvin V-wake normal relief, seabed depth-buffer refraction with animated underwater caustics, rain capillary damping ("rain killing the chop") + drop micro-rings, persistent ping-pong GPU foam & wake buffer, and synthesized rigging hum, luff flutter, hull rush, bow slams, surf, rain, and thunder.

---

## Visualizations & Physics Diagnostics

Every image below is generated directly from the headless simulation engine via `npm run diag` (Tier 1 motion, wave, flow & 6-DOF stability regression suite).

<table>
  <tr>
    <td width="50%">
      <img src="docs/images/01-waves-hovmoller.png" alt="Wave Hovmöller Space-Time Diagnostic" />
      <p align="center"><b>01 · Wave Hovmöller Space-Time Diagram</b><br/><sub>Offshore linear dispersion propagation and nearshore constant-ω shoaling with zero phase-folding spikes or discontinuities.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/02-yacht-6dof-skeleton.png" alt="Yacht 6-DOF Skeleton & Maneuver Trace" />
      <p align="center"><b>02 · 6-DOF Yacht Long-Exposure Skeleton</b><br/><sub>Light Racer 22 s reach → tack → broad reach in 20 kt breeze: heave tracks wave surface cleanly with 0/440 reversal artifacts.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/images/03-wind-cloud-flow.png" alt="Wind & Cloud-Deck Ekman Shear Streaklines" />
      <p align="center"><b>03 · Dual-Layer Wind & Cloud Ekman Shear</b><br/><sub>10 m surface wind (cyan, 30.7 kt) vs. 220 m cloud-deck flow (gold, 49.7 kt) across a cyclone front showing ~17° clockwise Ekman veering and 0 reversals.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/04-storm-cross-sea.png" alt="38 kt Storm Cross-Sea Heavy Cruiser Trace" />
      <p align="center"><b>04 · 38 kt Storm Cross-Sea Stress Test</b><br/><sub>Heavy Cruiser (Reef 2) under crossing swell & gale-force seas: stable heel (max 29.7°), clean water-surface tracking, and 0/360 motion reversals.</sub></p>
    </td>
  </tr>
</table>

Press **`F8`** in the live browser app to toggle the **Tier 2 WebGL Long-Exposure Split-View Debug Pass** (realtime live view vs. accumulated motion trails & high-pass jitter detector).

---

## Interactive Controls & Earth Locations

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| **`W` / `A` / `S` / `D`** | Free-fly movement or camera orbit/pan |
| **`Q` / `E`** | Steer yacht rudder (Port / Starboard) |
| **`1` – `4`** | Mainsail reefing (Full, Reef 1, Reef 2, Reef 3) |
| **`J`** | Toggle Jib furl / unfurl |
| **`G`** | Hoist / douse Asymmetric Gennaker |
| **`T`** | Toggle Auto-Trim (sheets, boom vang, outhaul) |
| **`V`** | Toggle 1st-Person Cockpit **Helm** ↔ **Sailboat Chase** camera |
| **`Space`** | Drop radial wave splash impulse ahead of camera |
| **`F8` / `F9` / `F10`** | Toggle WebGL long-exposure debug split-view / Save PNG snapshot / Clear trails |

### Built-In 3D Coastal Landmarks & Presets
Jump instantly anywhere on the globe via the interactive Globe Map or the 10 curated coastal presets:
**Gdańsk & Hel (Baltic)** · **New York City** · **San Francisco (California Upwelling)** · **Sydney Harbour** · **Rio de Janeiro** · **Tokyo & Mt. Fuji (Kuroshio)** · **Dubai Coast** · **Giza & Nile Delta** · **English Channel (Strong M2 Tides)** · **Cape Town (Roaring Forties Swell)**

---

## Headless Code Examples

Because [`src/sim/`](src/sim/) has zero browser or WebGL dependencies, you can import and run the entire planetary weather, ocean, and 6-DOF sailing engine directly in Node.js scripts or tests.

### Example 1 — Query Live Planetary Weather, Sounding & 3-Deck WMO Clouds

```ts
import { SeaSimulation } from './src/sim/seaSimulation';
import { latLonToDir } from './src/sim/planetMath';

const sim = new SeaSimulation({
  localizedWeather: true,
  dynamicWeather: true,
  dayOfYear: 235,      // Late August (peak Northern Hemisphere tropical season)
  windSpeedKnots: 20,
});

// Advance 10 simulated seconds
for (let i = 0; i < 100; i++) sim.step(0.1);

const pos = latLonToDir(55.25, 19.35); // Baltic Sea off Hel Peninsula
const wx = sim.sampleLocalWeatherAtDir(pos);
const th = sim.sampleThermalAtDir(pos);
const wind10 = sim.wind.sampleWindAtDir(pos, 10, sim.simTimeSec);
const wind15 = sim.wind.sampleWindAtDir(pos, 15, sim.simTimeSec);

console.log({
  pressureHpa: wx.pressureHpa.toFixed(1),
  regime: wx.regimeLabel,
  cloudGenus: wx.dominantCloudGenus,
  decks: { low: wx.lowDeckCov, mid: wx.midDeckCov, high: wx.highDeckCov },
  lclMeters: Math.round(th.lclMeters),
  capeJkg: Math.round(th.capeJkg),
  sstC: th.sstC.toFixed(1),
  wind10mKt: wind10.speedKnots.toFixed(1),
  wind15mKt: wind15.speedKnots.toFixed(1),
  upperJetMs: Math.hypot(wx.upperJetEastMs, wx.upperJetSouthMs).toFixed(1),
});
```

### Example 2 — Run a Headless 6-DOF Sailing Trial with PID Autopilot

```ts
import { SeaSimulation } from './src/sim/seaSimulation';

const sim = new SeaSimulation({
  localizedWeather: false,
  dynamicWeather: false,
  windSpeedKnots: 18,
  windFromDeg: 270, // Steady westerly breeze
});

sim.teleportToLatLon(57.5, 19.2);
sim.setBoatClass('light-racer');
sim.yacht.controls.autopilot = 'heading';
sim.yacht.controls.targetHeadingDeg = 35; // Broad reach
sim.yacht.controls.autoTrim = true;
sim.yacht.controls.gennakerUp = true;

for (let i = 0; i < 400; i++) {
  sim.step(0.05); // 20 simulated seconds
}

const y = sim.yacht.state;
console.log({
  headingDeg: sim.yacht.getHeadingDeg().toFixed(1),
  stwKnots: y.speedThroughWaterKnots.toFixed(2),
  vmgKnots: y.vmgKnots.toFixed(2),
  heelDeg: y.heelDeg.toFixed(1),
  leewayDeg: y.leewayDeg.toFixed(1),
  slotEfficiency: y.slotEfficiency.toFixed(2),
  bowSlam: y.slamIntensity.toFixed(2),
});
```

---

## Getting Started

### Prerequisites
- **Node.js 20+** (tested on Node 22)
- Modern browser with **WebGL2** support

### Local Development
```bash
git clone https://github.com/dntAtMe/planetary-sea-sim.git
cd planetary-sea-sim
npm install
npm run dev
```

### Scripts
| Command | Description |
| --- | --- |
| `npm run dev` | Start Vite dev server on `http://localhost:5173` |
| `npm run typecheck` | Run strict TypeScript check (`tsc --noEmit`) |
| `npm run build` | Typecheck and build production bundle into `dist/` |
| `npm run preview` | Preview the production build locally |
| `npm run diag` | Run Tier 1 headless motion/wave/flow diagnostics and emit PNGs + JSON report into `diagnostics-out/` |

---

## Project Structure

```text
src/
├── sim/                      # 100% renderer-independent physics & meteorology core
│   ├── seaSimulation.ts      # Master coupled simulation orchestrator
│   ├── pressureField.ts      # Cyclones, fronts, 300 hPa jet & 3-deck WMO cloud grids
│   ├── temperatureField.ts   # SST, LCL/CAPE/CIN sounding, fog regimes & hurricane cold wake
│   ├── moistureField.ts      # Advected PWAT & sea-spray evaporation
│   ├── convectiveCells.ts    # Discrete thunderstorm cells & 360° microburst outflows
│   ├── windEngine.ts         # Monin-Obukhov MABL, Ekman veering & Venturi/lee topography
│   ├── oceanWaveEngine.ts    # 48-bin JONSWAP/TMA/Mitsuyasu waves, Stokes drift & breakers
│   ├── swellGrid.ts          # 2-band dispersive great-circle spherical swell propagation
│   ├── seaLevelEngine.ts     # Synodic M2/S2 tides, tidal currents & storm surges
│   ├── balticGeography.ts    # Global Natural Earth bathymetry, topography & ocean currents
│   ├── sailing/              # 6-DOF yacht physics (sailAero, hullHydro, yachtPhysics, boatSpecs)
│   └── diagnostics/          # Space-time wave, 6-DOF skeleton & flow analyzers
├── render/                   # Three.js & custom WebGL2 GLSL shaders
│   ├── oceanShader.ts        # Spectral ocean, Kelvin V-wake, caustics & rain chop damping
│   ├── atmosphereShell.ts    # 3D Perlin-Worley multi-deck clouds, 22° halo & Earth shadow
│   ├── cloudNoise3D.ts       # Startup tileable 64³ & 32³ WebGL2 Data3DTexture generator
│   ├── terrainShader.ts      # NASA Blue/Black Marble planet surface & coastal bathymetry
│   ├── sailboatMesh.ts       # Animated 3D sloop rig, gennaker, bowsprit & telltales
│   └── motionDebugPass.ts    # Tier 2 F8 WebGL long-exposure split-view debug pass
├── audio/                    # Procedural WebAudio storm, surf & sailing soundscape
└── ui/                       # Nautical HUD, interactive globe radar & spectral charts
```

---

## GitHub Pages Deployment

This repository includes [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) to automatically typecheck, build, and publish `dist/` to GitHub Pages on every push to `main`:

- Live URL: **[https://dntatme.github.io/planetary-sea-sim/](https://dntatme.github.io/planetary-sea-sim/)**
- Vite is configured with `base: './'` and `import.meta.env.BASE_URL` asset resolution so all NASA Marble textures and bundles load reliably under any subpath or custom domain.
