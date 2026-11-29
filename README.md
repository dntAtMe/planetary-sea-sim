# Baltic Sea Globe — Physical Ocean, Atmosphere & Weather Simulation

A real-time, physically grounded 3D miniature planet sea & meteorology simulation built with TypeScript, Three.js, and custom GLSL WebGL2 shaders, designed with a strictly renderer-independent simulation core (`src/sim/`) ready for building a full sailing simulator on top.

## Key Systems
- **48-Bin Fixed-Azimuth JONSWAP Wave Engine** (`src/sim/oceanWaveEngine.ts`): Fetch-limited directional wave spectrum with finite-depth dispersion, Snell's Law coastal refraction, wave-current opposing steepening ("wind against tide"), $H/d > 0.78$ McCowan breaking shore plungers, and a **64×32 Spherical Wave Action / Swell Propagation Grid** (`src/sim/swellGrid.ts`).
- **Localized Planetary Weather Fronts** (`src/sim/pressureField.ts`): Drifting cyclones (`L`) with Norwegian Cyclone Model comma clouds, Cold Front cumulonimbus squall arcs, Warm Front nimbostratus shields, dry slots, and clear High-Pressure anticyclones (`H`) packed into a live Nubis RGBA Weather Map.
- **Air-Sea Thermodynamics, SST & Advection Fog** (`src/sim/temperatureField.ts`): Seasonal + diurnal Air Temperature, Sea Surface Temperature (SST), Ekman coastal upwelling cold patches, Monin-Obukhov boundary-layer thermal stability, temperature-driven sea-breeze fronts, and localized advection sea-fog banks.
- **Volumetric Clouds, Rain Squalls & Seabed Optics** (`src/render/atmosphereShell.ts`, `src/render/oceanShader.ts`, `src/render/foamBuffer.ts`): 42-step multi-scattering volumetric clouds (`115–355 m`), moving rain curtains & visibility fronts, "rain killing the chop" capillary damping, persistent ping-pong GPU foam & wake advection buffer, and shallow seabed refraction with animated sunlight caustics.
- **6-DOF Vessel & Buoy Physics** (`src/sim/testHullPhysics.ts`, `src/sim/buoyPhysics.ts`, `src/sim/driftBuoySystem.ts`): 9m Baltic test sailboat (`Q`/`E` rudder, hoistable sails), ODAS weather buoy, floating drifter buoys with trails, and pinned multi-point world probes.

## Running Locally
```bash
npm install
npm run dev
```
