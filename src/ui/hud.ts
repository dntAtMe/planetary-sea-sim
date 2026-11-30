import { SeaSimulation } from '../sim/seaSimulation';
import {
  CameraMode,
  InteractionTool,
  MotionDebugMode,
  QualityPresetId,
  QualitySettings,
  SceneManager,
} from '../render/sceneManager';
import { BALTIC_PRESETS } from '../sim/balticGeography';
import { BoatClassId, ReefLevel } from '../sim/sailing/boatSpecs';
import { AutopilotMode } from '../sim/sailing/yachtPhysics';
import { BalticChartView, GlobeMapLayer } from './balticChart';
import { SpectrumChartView } from './spectrumChart';
import { classifyBeaufort } from '../sim/windEngine';
import { normalizeAngleDeg } from '../sim/noise';
import { classifyAltitudeZone } from '../sim/planetMath';

const COMPASS_POINTS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];

function degToCompass(deg: number): string {
  const idx = Math.round(normalizeAngleDeg(deg) / 22.5) % 16;
  return COMPASS_POINTS[idx];
}

const MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

function formatDayOfYear(dayOfYear: number): string {
  let d = (((Math.round(dayOfYear) - 1) % 365) + 365) % 365 + 1;
  for (let m = 0; m < 12; m++) {
    if (d <= MONTH_DAYS[m]) return `${MONTH_NAMES[m]} ${d}`;
    d -= MONTH_DAYS[m];
  }
  return `Dec 31`;
}

function formatTime24(hours: number): string {
  const h = Math.floor(((hours % 24) + 24) % 24);
  const m = Math.floor((hours - Math.floor(hours)) * 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

export class NauticalHud {
  private sim: SeaSimulation;
  private sceneMgr: SceneManager;
  private chart: BalticChartView;
  private spectrum: SpectrumChartView;

  private root: HTMLElement;
  private controlsCollapsed = false;
  private chartExpanded = false;

  private els: Record<string, HTMLElement> = {};
  private inputs: Record<string, HTMLInputElement> = {};
  private compassArrowEl!: HTMLElement;
  private timeSliderActive = false;
  private sailTrimExpanded = true;
  private sheetSliderActive = false;
  private hudAccumSec = 0;
  private perfAccumSec = 0;
  private perfSweepRunning = false;
  private perfSparkCanvas: HTMLCanvasElement | null = null;
  private perfSparkCtx: CanvasRenderingContext2D | null = null;

  constructor(root: HTMLElement, sim: SeaSimulation, sceneMgr: SceneManager) {
    this.root = root;
    this.sim = sim;
    this.sceneMgr = sceneMgr;

    this.buildDom();
    this.chart = new BalticChartView(
      this.root.querySelector('#baltic-chart-canvas') as HTMLCanvasElement,
      sim,
      (lat, lon) => {
        this.sim.teleportToLatLon(lat, lon);
        this.sceneMgr.syncAfterTeleport();
        if (this.sceneMgr.cameraMode === 'planet') {
          this.sceneMgr.setCameraMode('orbit');
          this.syncCameraChips();
        }
      }
    );
    this.spectrum = new SpectrumChartView(
      this.root.querySelector('#spectrum-canvas') as HTMLCanvasElement
    );

    this.bindInteractions();
    this.syncControlsFromSim();
    this.syncQualityUi(this.sceneMgr.quality);
    this.sceneMgr.onQualityChange((q) => this.syncQualityUi(q));
  }

  private buildDom(): void {
    const presetShortNames: Record<string, string> = {
      gdansk: 'Gdańsk',
      nyc: 'New York',
      sf: 'San Fran',
      sydney: 'Sydney',
      rio: 'Rio',
      tokyo: 'Tokyo',
      dubai: 'Dubai',
      giza: 'Giza',
      paris: 'Channel',
      capetown: 'Cape Town',
    };
    const presetButtons = BALTIC_PRESETS.map((p) => {
      const short = presetShortNames[p.id] || p.name.split(' ')[0];
      return `<button class="chip-btn preset-loc-btn" data-preset="${p.id}" title="${p.subtitle}">${short}</button>`;
    }).join('');

    this.root.innerHTML = `
      <!-- Top Telemetry Bridge Strip -->
      <div class="hud-panel telemetry-bar">
        <div class="brand-badge">
          <div class="brand-dot"></div>
          <div>
            <div class="brand-title">Mini-Earth Sea Sim</div>
            <div class="brand-sub" id="tele-coords">55.3°N · 19.4°E</div>
          </div>
        </div>
        <div class="telemetry-grid">
          <div class="tele-item">
            <span class="tele-label">Altitude / Layer</span>
            <span class="tele-value accent" id="tele-alt">28m · SEA LEVEL</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">Planet Time</span>
            <span class="tele-value warm" id="tele-time">14:48 · +42°</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">True Wind (10m)</span>
            <span class="tele-value accent" id="tele-wind">18.0 kt · 245° WSW</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">Sea State (Hs / Tp)</span>
            <span class="tele-value" id="tele-waves">1.2m · 4.8s</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">Depth / Sea Level</span>
            <span class="tele-value" id="tele-fetch">28m · +0.20m ↗</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">Current / Barometer</span>
            <span class="tele-value emerald" id="tele-current">0.54 kt · 1013 hPa</span>
          </div>
          <div class="tele-item">
            <span class="tele-label">Air / Sea Temp (SST)</span>
            <span class="tele-value warm" id="tele-temp">18.2°C / 16.5°C</span>
          </div>
          <button class="perf-pill-btn" id="btn-perf-pill" title="Toggle Live Performance Profiler & Pass Isolation (F3)">
            <span id="tele-fps-val" class="perf-fps-good">-- FPS</span>
            <span class="perf-preset-tag" id="tele-quality-tag">MED</span>
          </button>
        </div>
      </div>

      <!-- Floating F3 Performance Profiler & Pass Isolation Overlay -->
      <div class="hud-panel perf-overlay" id="perf-overlay">
        <div class="perf-header">
          <div class="perf-title">⚡ Perf Profiler (F3)</div>
          <div style="display:flex;gap:4px;">
            <button class="icon-btn" id="btn-perf-sweep" title="Benchmark Low / Medium / High / Ultra presets (2s each)">Sweep</button>
            <button class="icon-btn" id="btn-perf-copy" title="Copy current profiler snapshot & quality settings as JSON">JSON</button>
            <button class="icon-btn" id="btn-perf-close" title="Hide profiler (F3)">✕</button>
          </div>
        </div>

        <div class="perf-summary-grid">
          <div class="perf-stat-box">
            <span class="perf-stat-label">FPS</span>
            <span class="perf-stat-val perf-fps-good" id="perf-fps">--</span>
          </div>
          <div class="perf-stat-box">
            <span class="perf-stat-label">1% Low</span>
            <span class="perf-stat-val" id="perf-1pct">--</span>
          </div>
          <div class="perf-stat-box">
            <span class="perf-stat-label">Frame</span>
            <span class="perf-stat-val" id="perf-frame-ms">-- ms</span>
          </div>
          <div class="perf-stat-box">
            <span class="perf-stat-label">p95</span>
            <span class="perf-stat-val" id="perf-p95-ms">-- ms</span>
          </div>
        </div>

        <div class="perf-sparkline-wrap">
          <canvas id="perf-sparkline"></canvas>
        </div>

        <div class="perf-meta-line">
          <span id="perf-res-main">Main: --</span>
          <span id="perf-res-cloud">Cloud: --</span>
        </div>
        <div class="perf-meta-line">
          <span id="perf-res-seabed">Seabed: --</span>
          <span id="perf-draw-stats">Calls: -- · Tris: --</span>
        </div>

        <table class="perf-table">
          <thead>
            <tr>
              <th>Pass / Stage</th>
              <th>CPU</th>
              <th>GPU</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>sim.step</td><td id="pt-cpu-sim">--</td><td style="color:var(--text-muted)">—</td></tr>
            <tr><td>Foam Buffer</td><td id="pt-cpu-foam">--</td><td id="pt-gpu-foam">--</td></tr>
            <tr><td>Pass 1A Seabed</td><td id="pt-cpu-seabed">--</td><td id="pt-gpu-seabed">--</td></tr>
            <tr><td>Pass 1B Scene+Ocean</td><td id="pt-cpu-scene">--</td><td id="pt-gpu-scene">--</td></tr>
            <tr><td>Pass 2 Clouds/Atmo</td><td id="pt-cpu-atmo">--</td><td id="pt-gpu-atmo">--</td></tr>
            <tr><td>Composite Upsample</td><td id="pt-cpu-comp">--</td><td id="pt-gpu-comp">--</td></tr>
            <tr><td>HUD &amp; Minimap</td><td id="pt-cpu-hud">--</td><td style="color:var(--text-muted)">—</td></tr>
            <tr class="perf-total-row"><td>Total</td><td id="pt-cpu-total">--</td><td id="pt-gpu-total">--</td></tr>
          </tbody>
        </table>
        <div class="perf-gpu-note" id="perf-gpu-note"></div>

        <div class="section-header" style="margin-top:2px;">
          <span>Pass Isolation Toggles</span>
          <span class="control-val" id="perf-iso-hint">Click to isolate cost</span>
        </div>
        <div class="perf-iso-grid">
          <button class="perf-iso-btn on" data-iso="enableClouds"><span>Clouds</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="enableNearVolumetrics"><span>Fog / Rain</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="enableSeabedPass"><span>Seabed 1A</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="enableFoamPass"><span>Foam Pass</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="enableOceanCaustics"><span>Caustics</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="cloudDetail"><span>Cloud Detail</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="fastCloudShadow"><span>Fast Shadow</span><span class="iso-dot"></span></button>
          <button class="perf-iso-btn on" data-iso="enableMinimap"><span>Minimap 2D</span><span class="iso-dot"></span></button>
        </div>

        <div class="perf-sweep-out" id="perf-sweep-out"></div>
      </div>

      <!-- Live Multi-Point Water & Wind Probes Card -->
      <div class="hud-panel probe-card" id="probe-card" style="min-width: 280px; max-width: 340px;">
        <div class="buoy-title" style="color: var(--accent);">◎ World Probes (Fixed on Globe)</div>
        <div id="probe-list" style="display: flex; flex-direction: column; gap: 5px; font-family: var(--font-mono); font-size: 10px;"></div>
      </div>

      <!-- Right Collapsible Controls Drawer -->
      <div class="controls-wrapper" id="controls-wrapper">
        <div class="hud-panel">
          <div class="controls-header" id="controls-toggle-btn">
            <div class="controls-title">Planet, Ocean & Flight</div>
            <button class="icon-btn" id="controls-collapse-label">Hide</button>
          </div>
          <div class="controls-body" id="controls-body">

            <!-- Graphics & Performance Quality Presets -->
            <div class="section">
              <div class="section-header">
                <span>Graphics &amp; Quality</span>
                <span class="control-val" id="val-quality-preset">Medium</span>
              </div>
              <div class="btn-group">
                <button class="chip-btn quality-preset-btn" data-preset="low" title="Fastest for MacBooks/iGPUs: 0.8x res, 0.35x clouds, 16 steps, no seabed pass">Low</button>
                <button class="chip-btn quality-preset-btn active" data-preset="medium" title="Balanced: 1.0x res, 0.5x clouds, 24 steps, half-res seabed refraction">Medium</button>
                <button class="chip-btn quality-preset-btn" data-preset="high" title="Crisp: 1.35x res, 0.7x clouds, 36 steps, 4 sun taps">High</button>
                <button class="chip-btn quality-preset-btn" data-preset="ultra" title="Original full Retina DPR, 1.0x clouds, 48 steps, 5 sun taps">Ultra</button>
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Render Scale</span>
                  <span class="control-val" id="val-render-scale">1.00×</span>
                </div>
                <input type="range" id="inp-render-scale" min="0.5" max="2.0" step="0.05" value="1.0" />
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Cloud Resolution</span>
                  <span class="control-val" id="val-cloud-res">50%</span>
                </div>
                <input type="range" id="inp-cloud-res" min="0.25" max="1.0" step="0.05" value="0.5" />
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Cloud Ray Steps</span>
                  <span class="control-val" id="val-cloud-steps">24</span>
                </div>
                <input type="range" id="inp-cloud-steps" min="8" max="48" step="2" value="24" />
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Cloud Sun Taps</span>
                  <span class="control-val" id="val-sun-steps">3</span>
                </div>
                <input type="range" id="inp-sun-steps" min="1" max="5" step="1" value="3" />
              </div>
              <div class="btn-group">
                <button class="chip-btn" id="btn-toggle-perf-panel" title="Show live FPS sparkline, CPU/GPU pass timings & pass-isolation toggles (F3)">Perf Profiler (F3)</button>
              </div>
            </div>

            <!-- Flight & Atmospheric Altitude Views -->
            <div class="section">
              <div class="section-header">
                <span>Camera & Atmospheric Flight</span>
              </div>
              <div class="btn-group">
                <button class="chip-btn cam-btn active" data-cam="orbit">Sea Orbit</button>
                <button class="chip-btn cam-btn" data-cam="hull">Sailboat</button>
                <button class="chip-btn cam-btn" data-cam="helm" title="1st-person Cockpit Helm camera (horizon-stabilized)">Helm</button>
                <button class="chip-btn cam-btn" data-cam="fly">Free Fly</button>
                <button class="chip-btn cam-btn" data-cam="clouds">In Clouds</button>
                <button class="chip-btn cam-btn" data-cam="stratosphere">Stratosphere</button>
                <button class="chip-btn cam-btn" data-cam="planet">Orbit Globe</button>
              </div>
              <div class="btn-group">
                ${presetButtons}
              </div>
            </div>

            <!-- 24h Full-Simulation Time Speed -->
            <div class="section">
              <div class="section-header">
                <span>Full-Sim Time Speed</span>
                <span class="control-val" id="val-time">14:48</span>
              </div>
              <div class="control-row">
                <input type="range" id="inp-time" min="0" max="24" step="0.05" value="14.8" />
              </div>
              <div class="btn-group">
                <button class="chip-btn speed-btn" data-speed="0">Pause</button>
                <button class="chip-btn speed-btn active" data-speed="1">1×</button>
                <button class="chip-btn speed-btn" data-speed="10">10×</button>
                <button class="chip-btn speed-btn" data-speed="60">60×</button>
                <button class="chip-btn speed-btn" data-speed="300">300×</button>
                <button class="chip-btn speed-btn" data-speed="1200">1200×</button>
              </div>
              <div class="btn-group">
                <button class="chip-btn season-btn active" data-day="172">Midsummer</button>
                <button class="chip-btn season-btn" data-day="265">Autumn</button>
                <button class="chip-btn season-btn" data-day="355">Winter</button>
              </div>
            </div>

            <!-- Wind & Localized Weather Fronts -->
            <div class="section">
              <div class="section-header">
                <span>Weather Fronts & Wind</span>
                <span class="control-val" id="val-wx-regime">Frontal Cumulus</span>
              </div>
              <div class="wind-compass-row">
                <div class="compass-dial" id="wind-compass" title="Click or drag to set synoptic wind bias (FROM)">
                  <span class="compass-cardinal n">N</span>
                  <span class="compass-cardinal e">E</span>
                  <span class="compass-cardinal s">S</span>
                  <span class="compass-cardinal w">W</span>
                  <svg class="compass-arrow" id="compass-arrow" viewBox="0 0 100 100">
                    <line x1="50" y1="16" x2="50" y2="82" stroke="#38bdf8" stroke-width="3" stroke-linecap="round"/>
                    <polygon points="50,86 43,72 57,72" fill="#38bdf8"/>
                    <circle cx="50" cy="18" r="4.5" fill="#f59e0b"/>
                  </svg>
                </div>
                <div class="compass-info">
                  <div class="beaufort-badge" id="val-beaufort">Bft 5 · Fresh Breeze</div>
                  <div class="control-label-line">
                    <span>From</span>
                    <span class="control-val" id="val-wind-dir">245° WSW</span>
                  </div>
                  <div class="control-label-line">
                    <span>Lee Shelter</span>
                    <span class="control-val" id="val-lee">Open Sea</span>
                  </div>
                  <div class="control-label-line">
                    <span>Thermal</span>
                    <span class="control-val" id="val-thermal">Mild Maritime</span>
                  </div>
                  <div class="control-label-line">
                    <span>Moisture</span>
                    <span class="control-val" id="val-pwat">28mm · 0mm/24h</span>
                  </div>
                  <div class="control-label-line">
                    <span>Sea Lvl</span>
                    <span class="control-val" id="val-sealevel">+0.20m · Flood</span>
                  </div>
                </div>
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Wind Vigor / Speed</span>
                  <span class="control-val" id="val-wind-spd">18 kt</span>
                </div>
                <input type="range" id="inp-wind-spd" min="0" max="55" step="0.5" value="18" />
              </div>
              <div class="btn-group">
                <button class="chip-btn wx-preset" data-kts="2" data-clouds="0.24" data-haze="0.14" title="Spawn Calm High-Pressure Anticyclone here (rest of globe stays varied)">Calm Here</button>
                <button class="chip-btn wx-preset" data-kts="11" data-clouds="0.38" data-haze="0.18" title="Position light sailing breeze edge here">Sail 11kt</button>
                <button class="chip-btn wx-preset active" data-kts="18" data-clouds="0.44" data-haze="0.24" title="Position fresh frontal breeze here">Fresh 18kt</button>
                <button class="chip-btn wx-preset" data-kts="34" data-clouds="0.62" data-haze="0.38" title="Spawn Gale Cyclone edge here">Gale 34kt</button>
                <button class="chip-btn wx-preset" data-kts="48" data-clouds="0.72" data-haze="0.48" title="Spawn fierce Cold Front Storm right here (while Highs stay clear elsewhere!)">Storm Here</button>
              </div>
              <div class="btn-group">
                <button class="chip-btn" id="btn-jump-storm" title="Teleport directly into the nearest active Cold Front Storm on the globe">⚡ Storm</button>
                <button class="chip-btn" id="btn-jump-hurricane" title="Teleport directly into an active warm-core Tropical Cyclone / Hurricane Eyewall!">🌀 Hurricane</button>
                <button class="chip-btn" id="btn-jump-calm" title="Teleport directly into the nearest sunny Calm High-Pressure zone on the globe">☀ Calm</button>
                <button class="chip-btn" id="btn-jump-fog" title="Teleport directly into an active cold-upwelling Marine Advection Sea-Fog Bank!">🌫 Fog</button>
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Moisture / Cloud Bias</span>
                  <span class="control-val" id="val-clouds">44%</span>
                </div>
                <input type="range" id="inp-clouds" min="0" max="1" step="0.02" value="0.44" />
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Atmospheric Haze</span>
                  <span class="control-val" id="val-haze">24%</span>
                </div>
                <input type="range" id="inp-haze" min="0" max="1" step="0.02" value="0.24" />
              </div>
              <div class="toggle-row" id="tog-localized-wx">
                <span>Localized Weather Fronts</span>
                <div class="toggle-switch on" id="sw-localized-wx"></div>
              </div>
              <div class="toggle-row" id="tog-dynamic-wx">
                <span>Dynamic Gusts & Sea-Breeze</span>
                <div class="toggle-switch on" id="sw-dynamic-wx"></div>
              </div>
              <div class="toggle-row" id="tog-audio">
                <span>Procedural Storm & Thunder Audio</span>
                <div class="toggle-switch" id="sw-audio"></div>
              </div>
            </div>

            <!-- Sailing Telemetry & Overlays -->
            <div class="section">
              <div class="section-header">
                <span>Sailing Telemetry & Overlays</span>
              </div>
              <div class="toggle-row" id="tog-hull">
                <span>6-DOF Sailing Yacht (A/D steer)</span>
                <div class="toggle-switch on" id="sw-hull"></div>
              </div>
              <div class="toggle-row" id="tog-buoy">
                <span>ODAS Weather Buoy</span>
                <div class="toggle-switch on" id="sw-buoy"></div>
              </div>
              <div class="toggle-row" id="tog-wind-streams">
                <span>3D Wind Shear & Gust Streams</span>
                <div class="toggle-switch" id="sw-wind-streams"></div>
              </div>
              <div class="toggle-row" id="tog-current-grid">
                <span>3D Surface Current Vectors</span>
                <div class="toggle-switch" id="sw-current-grid"></div>
              </div>
              <div class="spectrum-wrap">
                <canvas id="spectrum-canvas"></canvas>
              </div>
            </div>

            <!-- Motion Debug: Long Exposure & Rapid Reversals (F8) -->
            <div class="section">
              <div class="section-header">
                <span>Motion Debug (F8)</span>
                <span class="control-val" id="val-mdebug-status">Off</span>
              </div>
              <div class="btn-group">
                <button class="chip-btn mdebug-btn active" data-md="off">Off</button>
                <button class="chip-btn mdebug-btn" data-md="split" title="Split View: Left = Long Exposure | Right = 3D Skeleton Trails + Red Reversals">Split View</button>
                <button class="chip-btn mdebug-btn" data-md="exposure" title="Full-screen ping-pong long exposure (great for clouds & wave crests)">Exposure</button>
                <button class="chip-btn mdebug-btn" data-md="trails" title="Full-screen 3D skeleton trails & rapid reversals over dimmed scene">Trails</button>
              </div>
              <div class="control-row">
                <div class="control-label-line">
                  <span>Exposure Window</span>
                  <span class="control-val" id="val-exposure">1.2s</span>
                </div>
                <input type="range" id="inp-exposure" min="0.3" max="6.0" step="0.1" value="1.2" />
              </div>
              <div class="toggle-row" id="tog-chromatic-exp" title="Tint aging frames cool blue -> warm amber so cloud & wave drift direction is obvious in 1 image">
                <span>Chromatic Time-Tint (Clouds/Waves)</span>
                <div class="toggle-switch" id="sw-chromatic-exp"></div>
              </div>
              <div class="btn-group">
                <button class="chip-btn" id="btn-mdebug-clear" title="Clear accumulated exposure & motion trail history (F10)">Clear (F10)</button>
                <button class="chip-btn" id="btn-mdebug-snap" title="Download current view as a PNG snapshot (F9)">Save PNG (F9)</button>
              </div>
            </div>

          </div>
        </div>
      </div>

      <!-- Bottom-Left Interactive Planet Map -->
      <div class="hud-panel chart-panel" id="chart-panel">
        <div class="chart-header">
          <span>Globe</span>
          <div style="display:flex;gap:3px;">
            <button class="icon-btn map-layer-btn active" data-layer="radar" title="Clouds, Rain Radar, Hurricanes, Convective Cells & Fronts">Radar</button>
            <button class="icon-btn map-layer-btn" data-layer="sst" title="Sea Surface Temperature (SST), Ocean Currents & Sea-Fog">SST</button>
            <button class="icon-btn map-layer-btn" data-layer="pwat" title="Advected Atmospheric Water Vapor (PWAT), Atmospheric Rivers & 24h Rainfall">PWAT</button>
            <button class="icon-btn map-layer-btn" data-layer="swell" title="64x32 Propagating Basin Groundswell Energy">Swell</button>
            <button class="icon-btn" id="btn-expand-chart">Expand</button>
          </div>
        </div>
        <div class="chart-canvas-wrap" style="height: 154px;">
          <canvas id="baltic-chart-canvas"></canvas>
        </div>
        <div class="chart-footer">
          <span id="chart-loc-label">Gdańsk & Hel (Baltic)</span>
          <span id="chart-storm-counts" style="color: var(--accent-warm);">3L · 1🌀 · 9⚡</span>
        </div>
      </div>

      <!-- 6-DOF Sailing Instruments & Trim Console (stacked neatly above map) -->
      <div class="hud-panel buoy-card" id="buoy-card" style="bottom: 222px;">
        <div class="sail-header-row">
          <div class="buoy-title">⛵ Sailing Sim</div>
          <span class="sail-advice-pill" id="sail-advice">Optimal Trim</span>
          <button class="icon-btn" id="btn-toggle-trim" style="padding:1px 5px;font-size:9px;" title="Collapse / expand sail trim controls">Trim ▾</button>
        </div>

        <div class="sail-class-row">
          <button class="sail-mini-btn boat-class-btn active" data-class="light-racer" title="7.5m Sport Skiff (1.35t) — fast acceleration, lively heel, planes & surfs waves at 11-16+ kt">7.5m Light Racer</button>
          <button class="sail-mini-btn boat-class-btn" data-class="heavy-cruiser" title="11.4m Offshore Cruiser (7.4t) — deep lead ballast keel, tracks through chop, stiff 124° AVS">11.4m Heavy Cruiser</button>
        </div>

        <div class="sail-inst-row">
          <div class="sail-rose-wrap" title="Live Wind & Sail Trim Rose (Cyan=AWA, Gold=TWA, White=Main, Blue=Jib, Amber=Rudder)">
            <svg class="sail-rose-svg" viewBox="0 0 100 100">
              <circle cx="50" cy="50" r="44" fill="none" stroke="rgba(140,195,230,0.18)" stroke-width="1"/>
              <line x1="50" y1="6" x2="50" y2="14" stroke="rgba(245,158,11,0.75)" stroke-width="1.6"/>
              <line x1="94" y1="50" x2="88" y2="50" stroke="rgba(140,195,230,0.28)" stroke-width="1"/>
              <line x1="6" y1="50" x2="12" y2="50" stroke="rgba(140,195,230,0.28)" stroke-width="1"/>
              <line x1="50" y1="94" x2="50" y2="88" stroke="rgba(140,195,230,0.28)" stroke-width="1"/>
              <!-- Hull silhouette pointing UP -->
              <path d="M50 22 Q60 36 58 68 L55 76 L45 76 L42 68 Q40 36 50 22 Z" fill="rgba(200,225,245,0.16)" stroke="rgba(180,215,240,0.55)" stroke-width="1.3"/>
              <!-- Live Jib (pivots around forestay bow tack at 50,25) -->
              <g id="rose-jib" transform="rotate(0 50 25)">
                <line x1="50" y1="25" x2="50" y2="49" stroke="#7dd3fc" stroke-width="2.4" stroke-linecap="round"/>
              </g>
              <!-- Live Mainsail & Boom (pivots around mast at 50,43) -->
              <g id="rose-main" transform="rotate(0 50 43)">
                <line x1="50" y1="43" x2="50" y2="73" id="rose-main-line" stroke="#f8fafc" stroke-width="2.8" stroke-linecap="round"/>
              </g>
              <!-- Live Rudder blade (pivots at stern 50,76) -->
              <g id="rose-rudder" transform="rotate(0 50 76)">
                <line x1="50" y1="76" x2="50" y2="85" stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round"/>
              </g>
              <!-- True Wind (TWA) Gold Outer Marker -->
              <g id="rose-twa" transform="rotate(0 50 50)">
                <circle cx="50" cy="8" r="3.2" fill="#f59e0b"/>
              </g>
              <!-- Apparent Wind (AWA) Cyan Pointer -->
              <g id="rose-awa" transform="rotate(0 50 50)">
                <polygon points="50,15 46,6 54,6" fill="#38bdf8"/>
              </g>
            </svg>
          </div>
          <div class="buoy-metrics">
            <div><span>STW</span> <strong id="h-stw">0.0 kt</strong></div>
            <div><span>VMG</span> <strong id="h-vmg">0.0 kt</strong></div>
            <div><span>AWA</span> <strong id="h-awa">0°</strong></div>
            <div><span>AWS</span> <strong id="h-aws">0 kt</strong></div>
            <div><span>Heel</span> <strong id="h-heel">0.0°</strong></div>
            <div><span>UKC</span> <strong id="h-ukc">24m</strong></div>
            <div><span>SOG</span> <strong id="h-sog">0.0 kt</strong></div>
            <div><span>Lwy</span> <strong id="h-lwy">0.0°</strong></div>
          </div>
        </div>

        <div class="sail-trim-panel" id="sail-trim-panel">
          <div class="sail-btn-row">
            <button class="sail-mini-btn emerald active" id="btn-auto-trim" title="Toggle Auto-Trim (T) — manual sheets disable Auto-Trim automatically">Auto-Trim: ON</button>
            <button class="sail-mini-btn ap-btn active" data-ap="off" title="Manual helm steering (A/D or Q/E)">AP Off</button>
            <button class="sail-mini-btn ap-btn" data-ap="heading" title="Hold current compass heading">Hdg</button>
            <button class="sail-mini-btn ap-btn" data-ap="wind" title="Hold current Apparent Wind Angle (Wind Vane)">Wind</button>
          </div>

          <div class="sail-slider-row">
            <span class="sail-slider-label">Main</span>
            <input type="range" id="inp-main-sheet" min="0" max="1" step="0.01" value="0.35" title="Mainsheet trim (W tighten / S ease)" />
            <span class="sail-slider-val" id="val-main-sheet">35%</span>
          </div>

          <div class="sail-slider-row">
            <span class="sail-slider-label">Jib</span>
            <input type="range" id="inp-jib-sheet" min="0" max="1" step="0.01" value="0.35" title="Jib sheet trim ([ tighten / ] ease)" />
            <span class="sail-slider-val" id="val-jib-sheet">35%</span>
          </div>

          <div class="sail-btn-row">
            <span class="sail-row-tag">Reef</span>
            <button class="sail-mini-btn reef-btn active" data-reef="0" title="Full Mainsail (1)">Full</button>
            <button class="sail-mini-btn reef-btn" data-reef="1" title="Reef 1 — 72% area (2)">R1</button>
            <button class="sail-mini-btn reef-btn" data-reef="2" title="Reef 2 — 48% storm area (3)">R2</button>
            <button class="sail-mini-btn reef-btn warm" data-reef="3" title="Furl Mainsail (4)">Off</button>
            <button class="sail-mini-btn active" id="btn-jib-furl" title="Toggle Jib Roller-Furler (J)">Jib</button>
            <button class="sail-mini-btn warm" id="btn-gennaker" title="Hoist / Drop Asymmetric Downwind Gennaker (G)">Genn</button>
          </div>

          <div class="sail-slider-row">
            <span class="sail-slider-label" title="Boom Vang: ease to twist open sail head and spill gusts">Vang</span>
            <input type="range" id="inp-vang" min="0" max="1" step="0.02" value="0.55" title="Boom Vang twist control (0% twisted/depowered .. 100% tight leech)" />
            <span class="sail-slider-val" id="val-vang">55%</span>
          </div>

          <div class="sail-slider-row">
            <span class="sail-slider-label" title="Outhaul: ease for deep draft in light air, tighten to flatten in heavy breeze">Outh</span>
            <input type="range" id="inp-outhaul" min="0" max="1" step="0.02" value="0.45" title="Outhaul camber depth (0% full draft .. 100% flat blade)" />
            <span class="sail-slider-val" id="val-outhaul">45%</span>
          </div>

          <div class="sail-slider-row">
            <span class="sail-slider-label" id="lbl-engine" style="cursor:pointer;" title="Click to set auxiliary engine to Neutral (0%)">Eng</span>
            <input type="range" id="inp-engine" min="-0.4" max="1" step="0.05" value="0" title="Auxiliary diesel/outboard throttle (reverse -40% to full ahead +100%)" />
            <span class="sail-slider-val" id="val-engine">0%</span>
          </div>
        </div>
      </div>

      <!-- Bottom-Center Interactive Physics Testing Dock -->
      <div class="hud-panel physics-dock">
        <button class="dock-btn tool-btn active" data-tool="look" title="Orbit/Fly camera freely">Look</button>
        <button class="dock-btn tool-btn" data-tool="splash" title="Click water (or press Space) to drop a dispersive circular wave!">Splash Wave</button>
        <button class="dock-btn tool-btn" data-tool="drifter" title="Click water to drop floating drifter buoys with curved current trails">Drop Drifter</button>
        <button class="dock-btn tool-btn" data-tool="probe" title="Click water to measure exact wave height, orbital velocity & wind shear">Water Probe</button>
        <div class="dock-divider"></div>
        <button class="dock-btn warm" id="btn-cross-sea" title="Shift wind +75° while retaining old swell to create cross-seas">Cross-Sea +75°</button>
        <button class="dock-btn active" id="btn-sails-toggle" title="Toggle test hull mainsail hoist / bare poles">Sails: Up</button>
        <button class="dock-btn" id="btn-mdebug-dock" title="Toggle Split-View Long Exposure + Motion Trails + Reversals (F8)">Long Exp</button>
        <button class="dock-btn" id="btn-clear-drifters" title="Clear dropped drift markers">Clear</button>
      </div>

      <!-- Motion Debug Split-View Labels & Legend (visible only when Motion Debug is active) -->
      <div class="mdebug-split-headers" id="mdebug-split-headers">
        <div class="mdebug-pane-tag left" id="mdebug-left-tag">Game render + long exposure</div>
        <div class="mdebug-pane-tag right" id="mdebug-right-tag">Motion trails + rapid reversals</div>
      </div>

      <div class="hud-panel mdebug-legend-bar" id="mdebug-legend-bar">
        <span class="mdebug-meta" id="mdebug-meta-left">60 fps · 1.2s exposure</span>
        <span class="mdebug-legend-items">
          <span class="mdebug-dot cyan">Hull</span>
          <span class="mdebug-dot gold">Rig/Sails</span>
          <span class="mdebug-dot emerald">Water/Wind</span>
          <span class="mdebug-dot red" id="mdebug-rev-label">Reversals: 0</span>
        </span>
        <span class="mdebug-meta" id="mdebug-meta-time">0:00.00</span>
      </div>

      <div class="hud-panel controls-hint" id="tool-hint">
        Drag to look · Scroll or R/F to climb into Clouds & Stratosphere · WASD fly · Q/E steer boat · G gennaker · Space splash
      </div>
    `;

    const ids = [
      'tele-coords', 'tele-alt', 'tele-time', 'tele-wind', 'tele-waves', 'tele-fetch', 'tele-current', 'tele-temp',
      'val-time', 'val-wx-regime', 'val-wind-spd', 'val-beaufort', 'val-wind-dir', 'val-lee', 'val-thermal', 'val-pwat', 'val-sealevel', 'val-clouds', 'val-haze',
      'val-mdebug-status', 'val-exposure', 'sw-chromatic-exp', 'btn-mdebug-dock',
      'mdebug-split-headers', 'mdebug-left-tag', 'mdebug-right-tag', 'mdebug-legend-bar', 'mdebug-meta-left', 'mdebug-rev-label', 'mdebug-meta-time',
      'chart-loc-label', 'chart-storm-counts',
      'h-stw', 'h-sog', 'h-vmg', 'h-awa', 'h-aws', 'h-heel', 'h-ukc', 'h-lwy',
      'sail-advice', 'sail-trim-panel', 'btn-toggle-trim', 'btn-auto-trim', 'btn-jib-furl', 'btn-gennaker',
      'val-main-sheet', 'val-jib-sheet', 'val-vang', 'val-outhaul', 'val-engine', 'lbl-engine',
      'rose-main', 'rose-main-line', 'rose-jib', 'rose-rudder', 'rose-awa', 'rose-twa',
      'probe-card', 'probe-list', 'tool-hint',
      'controls-wrapper', 'controls-body', 'controls-collapse-label', 'chart-panel', 'buoy-card',
      'sw-localized-wx', 'sw-dynamic-wx', 'sw-audio', 'sw-hull', 'sw-buoy', 'sw-wind-streams', 'sw-current-grid', 'btn-sails-toggle',
      'btn-perf-pill', 'tele-fps-val', 'tele-quality-tag', 'perf-overlay', 'btn-perf-sweep', 'btn-perf-copy',
      'perf-fps', 'perf-1pct', 'perf-frame-ms', 'perf-p95-ms', 'perf-res-main', 'perf-res-cloud', 'perf-res-seabed', 'perf-draw-stats',
      'pt-cpu-sim', 'pt-cpu-foam', 'pt-gpu-foam', 'pt-cpu-seabed', 'pt-gpu-seabed', 'pt-cpu-scene', 'pt-gpu-scene',
      'pt-cpu-atmo', 'pt-gpu-atmo', 'pt-cpu-comp', 'pt-gpu-comp', 'pt-cpu-hud', 'pt-cpu-total', 'pt-gpu-total',
      'perf-gpu-note', 'perf-sweep-out',
      'val-quality-preset', 'val-render-scale', 'val-cloud-res', 'val-cloud-steps', 'val-sun-steps', 'btn-toggle-perf-panel',
    ];
    for (const id of ids) {
      const el = this.root.querySelector(`#${id}`) as HTMLElement | null;
      if (el) this.els[id] = el;
    }

    this.inputs.time = this.root.querySelector('#inp-time') as HTMLInputElement;
    this.inputs.windSpd = this.root.querySelector('#inp-wind-spd') as HTMLInputElement;
    this.inputs.clouds = this.root.querySelector('#inp-clouds') as HTMLInputElement;
    this.inputs.haze = this.root.querySelector('#inp-haze') as HTMLInputElement;
    this.inputs.exposure = this.root.querySelector('#inp-exposure') as HTMLInputElement;
    this.inputs.mainSheet = this.root.querySelector('#inp-main-sheet') as HTMLInputElement;
    this.inputs.jibSheet = this.root.querySelector('#inp-jib-sheet') as HTMLInputElement;
    this.inputs.vang = this.root.querySelector('#inp-vang') as HTMLInputElement;
    this.inputs.outhaul = this.root.querySelector('#inp-outhaul') as HTMLInputElement;
    this.inputs.engine = this.root.querySelector('#inp-engine') as HTMLInputElement;
    this.inputs.renderScale = this.root.querySelector('#inp-render-scale') as HTMLInputElement;
    this.inputs.cloudRes = this.root.querySelector('#inp-cloud-res') as HTMLInputElement;
    this.inputs.cloudSteps = this.root.querySelector('#inp-cloud-steps') as HTMLInputElement;
    this.inputs.sunSteps = this.root.querySelector('#inp-sun-steps') as HTMLInputElement;
    this.compassArrowEl = this.root.querySelector('#compass-arrow') as HTMLElement;
    this.perfSparkCanvas = this.root.querySelector('#perf-sparkline') as HTMLCanvasElement | null;
    this.perfSparkCtx = this.perfSparkCanvas ? this.perfSparkCanvas.getContext('2d') : null;
  }

  private bindInteractions(): void {
    this.root.querySelector('#controls-toggle-btn')?.addEventListener('click', () => {
      this.controlsCollapsed = !this.controlsCollapsed;
      this.els['controls-wrapper'].classList.toggle('collapsed', this.controlsCollapsed);
      this.els['controls-body'].style.display = this.controlsCollapsed ? 'none' : 'flex';
      this.els['controls-collapse-label'].textContent = this.controlsCollapsed ? 'Show' : 'Hide';
    });

    this.root.querySelector('#btn-expand-chart')?.addEventListener('click', (e) => {
      this.chartExpanded = !this.chartExpanded;
      const wrap = this.root.querySelector('.chart-canvas-wrap') as HTMLElement;
      this.els['chart-panel'].classList.toggle('expanded', this.chartExpanded);
      wrap.style.height = this.chartExpanded ? '240px' : '154px';
      this.els['buoy-card'].style.bottom = this.chartExpanded ? '308px' : '222px';
      (e.currentTarget as HTMLElement).textContent = this.chartExpanded ? 'Compact' : 'Expand';
    });

    this.inputs.time.addEventListener('pointerdown', () => { this.timeSliderActive = true; });
    window.addEventListener('pointerup', () => { this.timeSliderActive = false; });
    this.inputs.time.addEventListener('input', () => {
      this.sim.setTimeHours(parseFloat(this.inputs.time.value));
    });

    this.root.querySelectorAll('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spd = parseFloat((btn as HTMLElement).dataset.speed || '0');
        this.sim.config.timeScale = spd;
        this.root.querySelectorAll('.speed-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.root.querySelectorAll('.season-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const day = parseInt((btn as HTMLElement).dataset.day || '172', 10);
        this.sim.setDayOfYear(day);
        this.root.querySelectorAll('.season-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.inputs.windSpd.addEventListener('input', () => {
      this.sim.config.windSpeedKnots = parseFloat(this.inputs.windSpd.value);
      this.root.querySelectorAll('.wx-preset').forEach((b) => b.classList.remove('active'));
    });

    const compass = this.root.querySelector('#wind-compass') as HTMLElement;
    let draggingCompass = false;
    const updateCompassFromEvent = (e: PointerEvent) => {
      const rect = compass.getBoundingClientRect();
      const dx = e.clientX - (rect.left + rect.width * 0.5);
      const dy = e.clientY - (rect.top + rect.height * 0.5);
      let deg = (Math.atan2(dx, -dy) * 180) / Math.PI;
      if (deg < 0) deg += 360;
      this.sim.config.windFromDeg = Math.round(deg);
    };
    compass.addEventListener('pointerdown', (e) => {
      draggingCompass = true;
      compass.setPointerCapture(e.pointerId);
      updateCompassFromEvent(e);
    });
    compass.addEventListener('pointermove', (e) => { if (draggingCompass) updateCompassFromEvent(e); });
    compass.addEventListener('pointerup', () => { draggingCompass = false; });

    this.root.querySelectorAll('.wx-preset').forEach((btn) => {
      btn.addEventListener('click', () => {
        const el = btn as HTMLElement;
        const kts = parseFloat(el.dataset.kts || '18');
        const clouds = parseFloat(el.dataset.clouds || '0.44');
        const haze = parseFloat(el.dataset.haze || '0.24');

        if (this.sim.config.localizedWeather) {
          // LOCALIZED MODE: Spawn the requested front / calm high RIGHT HERE while keeping the rest of the planet varied!
          this.sim.config.haze = haze;
          if (kts <= 5) {
            this.sim.config.windSpeedKnots = 18;
            this.sim.config.cloudCover = 0.40;
            this.sim.spawnCalmHere();
            this.els['chart-loc-label'].textContent = 'Local Calm High-Pressure';
          } else if (kts >= 40) {
            this.sim.config.windSpeedKnots = 24;
            this.sim.config.cloudCover = 0.50;
            this.sim.spawnStormHere(1.1);
            this.els['chart-loc-label'].textContent = 'Local Cold Front Storm';
          } else if (kts >= 28) {
            this.sim.config.windSpeedKnots = 21;
            this.sim.config.cloudCover = 0.48;
            this.sim.spawnStormHere(0.72);
            this.els['chart-loc-label'].textContent = 'Local Gale Cyclone Edge';
          } else {
            this.sim.config.windSpeedKnots = 18;
            this.sim.config.cloudCover = 0.44;
            this.sim.spawnBreezeHere(kts);
            this.els['chart-loc-label'].textContent = 'Local Frontal Breeze';
          }
        } else {
          // GLOBAL UNIFORM MODE
          this.sim.config.windSpeedKnots = kts;
          this.sim.config.cloudCover = clouds;
          this.sim.config.haze = haze;
          this.sim.pressure.forceRefresh(this.sim.getAtmosphere().sunDir, this.sim.simTimeSec, clouds, false);
        }

        this.syncControlsFromSim();
        this.root.querySelectorAll('.wx-preset').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.root.querySelector('#btn-jump-storm')?.addEventListener('click', () => {
      this.sim.config.localizedWeather = true;
      this.sim.jumpToWeatherZone('L');
      this.sceneMgr.syncAfterTeleport();
      if (this.sceneMgr.cameraMode === 'planet') {
        this.sceneMgr.setCameraMode('orbit');
        this.syncCameraChips();
      }
      this.syncControlsFromSim();
      this.els['chart-loc-label'].textContent = 'Active Cyclone Cold Front';
    });

    this.root.querySelector('#btn-jump-hurricane')?.addEventListener('click', () => {
      this.sim.config.localizedWeather = true;
      this.sim.jumpToHurricane();
      this.sceneMgr.syncAfterTeleport();
      if (this.sceneMgr.cameraMode === 'planet') {
        this.sceneMgr.setCameraMode('orbit');
        this.syncCameraChips();
      }
      this.syncControlsFromSim();
      this.els['chart-loc-label'].textContent = 'Warm-Core Hurricane Eyewall';
    });

    this.root.querySelector('#btn-jump-calm')?.addEventListener('click', () => {
      this.sim.config.localizedWeather = true;
      this.sim.jumpToWeatherZone('H');
      this.sceneMgr.syncAfterTeleport();
      if (this.sceneMgr.cameraMode === 'planet') {
        this.sceneMgr.setCameraMode('orbit');
        this.syncCameraChips();
      }
      this.syncControlsFromSim();
      this.els['chart-loc-label'].textContent = 'Calm High-Pressure Zone';
    });

    this.root.querySelector('#btn-jump-fog')?.addEventListener('click', () => {
      this.sim.config.localizedWeather = true;
      this.sim.jumpToFogBank();
      this.sceneMgr.syncAfterTeleport();
      if (this.sceneMgr.cameraMode === 'planet') {
        this.sceneMgr.setCameraMode('orbit');
        this.syncCameraChips();
      }
      this.syncControlsFromSim();
      this.els['chart-loc-label'].textContent = 'Coastal Upwelling Sea-Fog Bank';
    });

    this.root.querySelectorAll('.map-layer-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const layer = (btn as HTMLElement).dataset.layer as GlobeMapLayer;
        this.chart.setLayer(layer);
        this.root.querySelectorAll('.map-layer-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.inputs.clouds.addEventListener('input', () => {
      this.sim.config.cloudCover = parseFloat(this.inputs.clouds.value);
      this.sim.pressure.forceRefresh(
        this.sim.getAtmosphere().sunDir,
        this.sim.simTimeSec,
        this.sim.config.cloudCover,
        this.sim.config.localizedWeather
      );
    });
    this.inputs.haze.addEventListener('input', () => {
      this.sim.config.haze = parseFloat(this.inputs.haze.value);
    });

    this.root.querySelector('#tog-localized-wx')?.addEventListener('click', () => {
      this.sim.config.localizedWeather = !this.sim.config.localizedWeather;
      this.els['sw-localized-wx'].classList.toggle('on', this.sim.config.localizedWeather);
      this.sim.pressure.forceRefresh(
        this.sim.getAtmosphere().sunDir,
        this.sim.simTimeSec,
        this.sim.config.cloudCover,
        this.sim.config.localizedWeather
      );
    });

    this.root.querySelector('#tog-dynamic-wx')?.addEventListener('click', () => {
      this.sim.config.dynamicWeather = !this.sim.config.dynamicWeather;
      this.els['sw-dynamic-wx'].classList.toggle('on', this.sim.config.dynamicWeather);
    });

    this.root.querySelector('#tog-audio')?.addEventListener('click', () => {
      const next = !this.sceneMgr.audio.enabled;
      this.sceneMgr.audio.setEnabled(next);
      this.els['sw-audio'].classList.toggle('on', next);
    });

    this.root.querySelectorAll('.cam-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = (btn as HTMLElement).dataset.cam as CameraMode;
        this.sceneMgr.setCameraMode(mode);
        this.syncCameraChips();
      });
    });

    this.root.querySelectorAll('.preset-loc-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = (btn as HTMLElement).dataset.preset;
        const preset = BALTIC_PRESETS.find((p) => p.id === id);
        if (!preset) return;
        this.sim.teleportToLatLon(preset.lat, preset.lon);
        this.sceneMgr.syncAfterTeleport();
        if (preset.cameraYawDeg !== undefined) {
          this.sceneMgr.setCameraYawDeg(preset.cameraYawDeg);
        }
        if (this.sceneMgr.cameraMode === 'planet') {
          this.sceneMgr.setCameraMode('orbit');
          this.syncCameraChips();
        }
        this.els['chart-loc-label'].textContent = preset.name;
      });
    });

    const toolHints: Record<InteractionTool, string> = {
      look: 'Drag to look · Scroll or R/F to climb into Clouds & Stratosphere · WASD fly · Q/E steer boat · Space splash',
      splash: 'SPLASH MODE: Click anywhere on the curved ocean to spawn dispersive circular ring waves!',
      drifter: 'DRIFTER MODE: Click anywhere on the sea to drop floating drifter buoys with curved current trails!',
      probe: 'PROBE MODE: Click anywhere on the sea to measure orbital water velocity & vertical wind shear!',
    };
    this.root.querySelectorAll('.tool-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tool = (btn as HTMLElement).dataset.tool as InteractionTool;
        this.sceneMgr.activeTool = tool;
        this.root.querySelectorAll('.tool-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.els['tool-hint'].textContent = toolHints[tool];
      });
    });

    this.root.querySelector('#btn-cross-sea')?.addEventListener('click', () => {
      this.sim.triggerCrossSea();
    });

    this.root.querySelector('#btn-sails-toggle')?.addEventListener('click', () => {
      const yc = this.sim.yacht.controls;
      const up = yc.mainReef < 3 || !yc.jibFurled;
      if (up) {
        yc.mainReef = 3;
        yc.jibFurled = true;
      } else {
        yc.mainReef = 0;
        yc.jibFurled = false;
      }
    });

    // 6-DOF Sailing Console interactions
    this.root.querySelector('#btn-toggle-trim')?.addEventListener('click', () => {
      this.sailTrimExpanded = !this.sailTrimExpanded;
      this.els['sail-trim-panel'].style.display = this.sailTrimExpanded ? 'flex' : 'none';
      this.els['btn-toggle-trim'].textContent = this.sailTrimExpanded ? 'Trim ▾' : 'Trim ▸';
    });

    this.root.querySelectorAll('.boat-class-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cls = (btn as HTMLElement).dataset.class as BoatClassId;
        this.sim.setBoatClass(cls);
        this.root.querySelectorAll('.boat-class-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        if (this.sceneMgr.cameraMode === 'hull') {
          this.sceneMgr.setCameraMode('hull');
        }
      });
    });

    this.root.querySelector('#btn-auto-trim')?.addEventListener('click', () => {
      this.sim.yacht.controls.autoTrim = !this.sim.yacht.controls.autoTrim;
    });

    this.root.querySelectorAll('.ap-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const ap = (btn as HTMLElement).dataset.ap as AutopilotMode;
        const yc = this.sim.yacht.controls;
        const ys = this.sim.getYachtState();
        yc.autopilot = ap;
        if (ap === 'heading') {
          yc.targetHeadingDeg = this.sim.yacht.getHeadingDeg();
        } else if (ap === 'wind') {
          yc.targetAwaDeg = ys.awaDeg;
        }
      });
    });

    const onSheetStart = () => { this.sheetSliderActive = true; };
    const onSheetEnd = () => { this.sheetSliderActive = false; };
    window.addEventListener('pointerup', onSheetEnd);

    this.inputs.mainSheet.addEventListener('pointerdown', onSheetStart);
    this.inputs.mainSheet.addEventListener('input', () => {
      this.sim.yacht.controls.autoTrim = false;
      this.sim.yacht.controls.mainSheet = parseFloat(this.inputs.mainSheet.value);
    });

    this.inputs.jibSheet.addEventListener('pointerdown', onSheetStart);
    this.inputs.jibSheet.addEventListener('input', () => {
      this.sim.yacht.controls.autoTrim = false;
      this.sim.yacht.controls.jibSheet = parseFloat(this.inputs.jibSheet.value);
    });

    this.root.querySelectorAll('.reef-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const reef = parseInt((btn as HTMLElement).dataset.reef || '0', 10) as ReefLevel;
        this.sim.yacht.controls.mainReef = reef;
      });
    });

    this.root.querySelector('#btn-jib-furl')?.addEventListener('click', () => {
      this.sim.yacht.controls.jibFurled = !this.sim.yacht.controls.jibFurled;
    });

    this.root.querySelector('#btn-gennaker')?.addEventListener('click', () => {
      this.sim.yacht.controls.gennakerUp = !this.sim.yacht.controls.gennakerUp;
    });

    this.inputs.vang.addEventListener('pointerdown', onSheetStart);
    this.inputs.vang.addEventListener('input', () => {
      this.sim.yacht.controls.autoTrim = false;
      this.sim.yacht.controls.vang = parseFloat(this.inputs.vang.value);
    });

    this.inputs.outhaul.addEventListener('pointerdown', onSheetStart);
    this.inputs.outhaul.addEventListener('input', () => {
      this.sim.yacht.controls.autoTrim = false;
      this.sim.yacht.controls.outhaul = parseFloat(this.inputs.outhaul.value);
    });

    this.inputs.engine.addEventListener('input', () => {
      this.sim.yacht.controls.engineThrottle = parseFloat(this.inputs.engine.value);
    });
    this.els['lbl-engine']?.addEventListener('click', () => {
      this.sim.yacht.controls.engineThrottle = 0;
      this.inputs.engine.value = '0';
    });

    this.root.querySelector('#btn-clear-drifters')?.addEventListener('click', () => {
      this.sim.drifters.clear();
      this.sim.clearProbes();
    });

    this.root.querySelector('#tog-hull')?.addEventListener('click', () => {
      this.sceneMgr.overlayFlags.showTestHull = !this.sceneMgr.overlayFlags.showTestHull;
      this.els['sw-hull'].classList.toggle('on', this.sceneMgr.overlayFlags.showTestHull);
    });
    this.root.querySelector('#tog-buoy')?.addEventListener('click', () => {
      this.sceneMgr.overlayFlags.showBuoy = !this.sceneMgr.overlayFlags.showBuoy;
      this.els['sw-buoy'].classList.toggle('on', this.sceneMgr.overlayFlags.showBuoy);
    });
    this.root.querySelector('#tog-wind-streams')?.addEventListener('click', () => {
      this.sceneMgr.overlayFlags.showWindStreams = !this.sceneMgr.overlayFlags.showWindStreams;
      this.els['sw-wind-streams'].classList.toggle('on', this.sceneMgr.overlayFlags.showWindStreams);
    });
    this.root.querySelector('#tog-current-grid')?.addEventListener('click', () => {
      this.sceneMgr.overlayFlags.showCurrentGrid = !this.sceneMgr.overlayFlags.showCurrentGrid;
      this.els['sw-current-grid'].classList.toggle('on', this.sceneMgr.overlayFlags.showCurrentGrid);
    });

    this.root.querySelectorAll('.mdebug-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = (btn as HTMLElement).dataset.md as MotionDebugMode;
        this.sceneMgr.motionDebug.setMode(mode);
      });
    });
    this.root.querySelector('#btn-mdebug-dock')?.addEventListener('click', () => {
      const md = this.sceneMgr.motionDebug;
      md.setMode(md.mode === 'off' ? 'split' : 'off');
    });
    this.inputs.exposure.addEventListener('input', () => {
      const sec = parseFloat(this.inputs.exposure.value);
      this.sceneMgr.motionDebug.setExposureSec(sec);
    });
    this.root.querySelector('#tog-chromatic-exp')?.addEventListener('click', () => {
      const md = this.sceneMgr.motionDebug;
      const next = md.tintMode === 'chromatic' ? 'natural' : 'chromatic';
      md.setTintMode(next);
    });
    this.root.querySelector('#btn-mdebug-clear')?.addEventListener('click', () => {
      this.sceneMgr.motionDebug.clear();
    });
    this.root.querySelector('#btn-mdebug-snap')?.addEventListener('click', () => {
      this.sceneMgr.requestSnapshotPng();
    });

    // Graphics Quality Presets & Fine-Grained Sliders
    this.root.querySelectorAll('.quality-preset-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = (btn as HTMLElement).dataset.preset as Exclude<QualityPresetId, 'custom'>;
        if (preset) {
          this.sceneMgr.applyQualityPreset(preset);
          this.sceneMgr.perf.resetHistory();
        }
      });
    });

    this.inputs.renderScale?.addEventListener('input', () => {
      const v = parseFloat(this.inputs.renderScale.value);
      this.sceneMgr.updateQuality({ renderScale: v });
    });
    this.inputs.cloudRes?.addEventListener('input', () => {
      const v = parseFloat(this.inputs.cloudRes.value);
      this.sceneMgr.updateQuality({ cloudResScale: v });
    });
    this.inputs.cloudSteps?.addEventListener('input', () => {
      const v = parseInt(this.inputs.cloudSteps.value, 10);
      this.sceneMgr.updateQuality({ cloudSteps: v });
    });
    this.inputs.sunSteps?.addEventListener('input', () => {
      const v = parseInt(this.inputs.sunSteps.value, 10);
      this.sceneMgr.updateQuality({ sunSteps: v });
    });

    // Perf Profiler Overlay (F3) & Pass Isolation Toggles
    const togglePerf = () => {
      this.sceneMgr.perf.visible = !this.sceneMgr.perf.visible;
      this.updatePerfUi(true);
    };
    this.root.querySelector('#btn-perf-pill')?.addEventListener('click', togglePerf);
    this.root.querySelector('#btn-toggle-perf-panel')?.addEventListener('click', togglePerf);
    this.root.querySelector('#btn-perf-close')?.addEventListener('click', () => {
      this.sceneMgr.perf.visible = false;
      this.updatePerfUi(true);
    });

    this.root.querySelectorAll('.perf-iso-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = (btn as HTMLElement).dataset.iso as keyof QualitySettings | undefined;
        if (!key) return;
        const cur = Boolean(this.sceneMgr.quality[key]);
        this.sceneMgr.updateQuality({ [key]: !cur } as Partial<QualitySettings>);
        this.sceneMgr.perf.resetHistory();
      });
    });

    this.root.querySelector('#btn-perf-copy')?.addEventListener('click', async () => {
      const payload = {
        timestamp: new Date().toISOString(),
        quality: this.sceneMgr.quality,
        perf: {
          ...this.sceneMgr.perf.getSnapshot(),
          historyFrameMs: undefined,
        },
      };
      try {
        await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
        const btn = this.els['btn-perf-copy'];
        if (btn) {
          btn.textContent = 'Copied!';
          setTimeout(() => { btn.textContent = 'JSON'; }, 1200);
        }
      } catch {
        console.log('Baltic Perf Snapshot:', payload);
      }
    });

    this.root.querySelector('#btn-perf-sweep')?.addEventListener('click', () => {
      void this.runInlinePerfSweep();
    });
  }

  private async runInlinePerfSweep(): Promise<void> {
    if (this.perfSweepRunning) return;
    this.perfSweepRunning = true;
    const btn = this.els['btn-perf-sweep'];
    const out = this.els['perf-sweep-out'];
    if (btn) btn.textContent = 'Running…';
    if (out) {
      out.classList.add('visible');
      out.textContent = 'Benchmarking Low -> Medium -> High -> Ultra (2s each)…';
    }

    const saved = { ...this.sceneMgr.quality };
    const presets: Array<Exclude<QualityPresetId, 'custom'>> = ['low', 'medium', 'high', 'ultra'];
    const rows: string[] = [];
    for (const p of presets) {
      this.sceneMgr.applyQualityPreset(p);
      this.sceneMgr.perf.resetHistory();
      if (out) out.textContent = `Testing ${p.toUpperCase()} preset…`;
      await new Promise((r) => setTimeout(r, 2000));
      const s = this.sceneMgr.perf.getSnapshot();
      rows.push(
        `<tr><td>${p.toUpperCase()}</td><td>${s.fps.toFixed(1)}</td><td>${s.p95FrameMs.toFixed(1)}ms</td><td>${s.mainBufWidth}×${s.mainBufHeight}</td></tr>`
      );
    }

    this.sceneMgr.updateQuality(saved);
    if (out) {
      out.innerHTML =
        `<table class="perf-table"><thead><tr><th>Preset</th><th>FPS</th><th>p95</th><th>Main Buf</th></tr></thead><tbody>${rows.join('')}</tbody></table>`;
    }
    if (btn) btn.textContent = 'Sweep';
    this.perfSweepRunning = false;
  }

  private syncQualityUi(q: QualitySettings): void {
    const labelMap: Record<QualityPresetId, string> = {
      low: 'Low',
      medium: 'Medium',
      high: 'High',
      ultra: 'Ultra',
      custom: 'Custom',
    };
    const tagMap: Record<QualityPresetId, string> = {
      low: 'LOW',
      medium: 'MED',
      high: 'HIGH',
      ultra: 'ULTRA',
      custom: 'CUST',
    };
    if (this.els['val-quality-preset']) this.els['val-quality-preset'].textContent = labelMap[q.preset];
    if (this.els['tele-quality-tag']) this.els['tele-quality-tag'].textContent = tagMap[q.preset];

    this.root.querySelectorAll('.quality-preset-btn').forEach((b) => {
      b.classList.toggle('active', (b as HTMLElement).dataset.preset === q.preset);
    });

    if (this.inputs.renderScale) this.inputs.renderScale.value = q.renderScale.toFixed(2);
    if (this.els['val-render-scale']) this.els['val-render-scale'].textContent = `${q.renderScale.toFixed(2)}×`;

    if (this.inputs.cloudRes) this.inputs.cloudRes.value = q.cloudResScale.toFixed(2);
    if (this.els['val-cloud-res']) this.els['val-cloud-res'].textContent = `${Math.round(q.cloudResScale * 100)}%`;

    if (this.inputs.cloudSteps) this.inputs.cloudSteps.value = String(q.cloudSteps);
    if (this.els['val-cloud-steps']) this.els['val-cloud-steps'].textContent = String(q.cloudSteps);

    if (this.inputs.sunSteps) this.inputs.sunSteps.value = String(q.sunSteps);
    if (this.els['val-sun-steps']) this.els['val-sun-steps'].textContent = String(q.sunSteps);

    this.root.querySelectorAll('.perf-iso-btn').forEach((b) => {
      const key = (b as HTMLElement).dataset.iso as keyof QualitySettings | undefined;
      if (key) b.classList.toggle('on', Boolean(q[key]));
    });
  }

  private drawPerfSparkline(history: Float32Array, head: number, count: number): void {
    const canvas = this.perfSparkCanvas;
    const ctx = this.perfSparkCtx;
    if (!canvas || !ctx) return;

    const w = Math.max(120, Math.floor(canvas.clientWidth || 300));
    const h = Math.max(40, Math.floor(canvas.clientHeight || 50));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);

    // Scale Y up to 66.7ms (15 FPS) or higher if frames exceed it
    let maxMs = 66.7;
    for (let i = 0; i < count; i++) {
      if (history[i] > maxMs) maxMs = Math.min(250, history[i]);
    }

    const yForMs = (ms: number) => h - Math.min(1, ms / maxMs) * (h - 4) - 2;

    // 60 FPS (16.7ms) and 30 FPS (33.3ms) reference lines
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.35)';
    const y60 = yForMs(16.67);
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
    const y30 = yForMs(33.33);
    ctx.beginPath();
    ctx.moveTo(0, y30);
    ctx.lineTo(w, y30);
    ctx.stroke();
    ctx.setLineDash([]);

    if (count < 2) return;
    const len = history.length;
    const startIdx = (head - count + len) % len;
    const barW = w / len;

    for (let i = 0; i < count; i++) {
      const ms = history[(startIdx + i) % len];
      const barH = Math.max(2, Math.min(h - 2, (ms / maxMs) * (h - 4)));
      ctx.fillStyle = ms <= 18 ? '#34d399' : ms <= 35 ? '#f59e0b' : '#f87171';
      ctx.fillRect((len - count + i) * barW, h - barH, Math.max(1, barW - 0.5), barH);
    }
  }

  private updatePerfUi(force = false): void {
    const visible = this.sceneMgr.perf.visible;
    this.els['perf-overlay']?.classList.toggle('visible', visible);
    this.els['btn-perf-pill']?.classList.toggle('active', visible);
    this.els['btn-toggle-perf-panel']?.classList.toggle('active', visible);

    if (!force && this.perfAccumSec < 0.14) return;
    this.perfAccumSec = 0;

    const s = this.sceneMgr.perf.getSnapshot();
    const fpsClass = s.fps >= 48 ? 'perf-fps-good' : s.fps >= 24 ? 'perf-fps-warn' : 'perf-fps-bad';

    const pillFps = this.els['tele-fps-val'];
    if (pillFps) {
      pillFps.textContent = `${Math.round(s.fps)} FPS`;
      pillFps.className = fpsClass;
    }

    if (!visible) return;

    const fpsEl = this.els['perf-fps'];
    if (fpsEl) {
      fpsEl.textContent = s.fps.toFixed(1);
      fpsEl.className = `perf-stat-val ${fpsClass}`;
    }
    if (this.els['perf-1pct']) this.els['perf-1pct'].textContent = s.onePercentLowFps.toFixed(0);
    if (this.els['perf-frame-ms']) this.els['perf-frame-ms'].textContent = `${s.frameMs.toFixed(1)} ms`;
    if (this.els['perf-p95-ms']) this.els['perf-p95-ms'].textContent = `${s.p95FrameMs.toFixed(1)} ms`;

    if (this.els['perf-res-main']) {
      this.els['perf-res-main'].textContent = `Main: ${s.mainBufWidth}×${s.mainBufHeight} (DPR ${s.dpr.toFixed(1)})`;
    }
    if (this.els['perf-res-cloud']) {
      this.els['perf-res-cloud'].textContent = `Cloud: ${s.cloudBufWidth}×${s.cloudBufHeight}`;
    }
    if (this.els['perf-res-seabed']) {
      this.els['perf-res-seabed'].textContent = this.sceneMgr.quality.enableSeabedPass
        ? `Seabed: ${s.seabedBufWidth}×${s.seabedBufHeight}`
        : `Seabed: OFF`;
    }
    if (this.els['perf-draw-stats']) {
      const trisK = (s.triangles / 1000).toFixed(0);
      this.els['perf-draw-stats'].textContent = `Calls: ${s.drawCalls} · Tris: ${trisK}k`;
    }

    const fmt = (v: number) => `${v.toFixed(2)}ms`;
    const fmtG = (v: number) => (s.gpuSupported ? `${v.toFixed(2)}ms` : 'n/a');

    if (this.els['pt-cpu-sim']) this.els['pt-cpu-sim'].textContent = fmt(s.cpuMs.sim);
    if (this.els['pt-cpu-foam']) this.els['pt-cpu-foam'].textContent = fmt(s.cpuMs.foam);
    if (this.els['pt-gpu-foam']) this.els['pt-gpu-foam'].textContent = fmtG(s.gpuMs.foam);
    if (this.els['pt-cpu-seabed']) this.els['pt-cpu-seabed'].textContent = fmt(s.cpuMs.seabed);
    if (this.els['pt-gpu-seabed']) this.els['pt-gpu-seabed'].textContent = fmtG(s.gpuMs.seabed);
    if (this.els['pt-cpu-scene']) this.els['pt-cpu-scene'].textContent = fmt(s.cpuMs.scene);
    if (this.els['pt-gpu-scene']) this.els['pt-gpu-scene'].textContent = fmtG(s.gpuMs.scene);
    if (this.els['pt-cpu-atmo']) this.els['pt-cpu-atmo'].textContent = fmt(s.cpuMs.atmo);
    if (this.els['pt-gpu-atmo']) this.els['pt-gpu-atmo'].textContent = fmtG(s.gpuMs.atmo);
    if (this.els['pt-cpu-comp']) this.els['pt-cpu-comp'].textContent = fmt(s.cpuMs.composite);
    if (this.els['pt-gpu-comp']) this.els['pt-gpu-comp'].textContent = fmtG(s.gpuMs.composite);
    if (this.els['pt-cpu-hud']) this.els['pt-cpu-hud'].textContent = fmt(s.cpuMs.hud);
    if (this.els['pt-cpu-total']) this.els['pt-cpu-total'].textContent = fmt(s.cpuMs.frameCpu);
    if (this.els['pt-gpu-total']) this.els['pt-gpu-total'].textContent = fmtG(s.gpuTotalMs);

    if (this.els['perf-gpu-note']) {
      this.els['perf-gpu-note'].textContent = s.gpuSupported
        ? 'WebGL2 GPU timer queries active (EXT_disjoint_timer_query_webgl2).'
        : 'Browser hides WebGL2 GPU timer queries on this GPU — use Pass Isolation toggles below to pinpoint GPU cost.';
    }

    this.drawPerfSparkline(s.historyFrameMs, s.historyHead, s.historyCount);
  }

  private syncCameraChips(): void {
    this.root.querySelectorAll('.cam-btn').forEach((b) => {
      const mode = (b as HTMLElement).dataset.cam;
      b.classList.toggle('active', mode === this.sceneMgr.cameraMode);
    });
  }

  private syncControlsFromSim(): void {
    this.inputs.windSpd.value = String(this.sim.config.windSpeedKnots);
    this.inputs.clouds.value = String(this.sim.config.cloudCover);
    this.inputs.haze.value = String(this.sim.config.haze);
    this.els['sw-localized-wx'].classList.toggle('on', this.sim.config.localizedWeather);
    this.els['sw-dynamic-wx'].classList.toggle('on', this.sim.config.dynamicWeather);
  }

  public update(dt: number): void {
    this.perfAccumSec += dt;
    this.updatePerfUi(false);

    const hudMaxHz = this.sceneMgr.quality.hudMaxHz;
    if (hudMaxHz > 0) {
      this.hudAccumSec += dt;
      if (this.hudAccumSec < 1 / hudMaxHz) return;
      dt = this.hudAccumSec;
      this.hudAccumSec = 0;
    }

    const ll = this.sim.getFocusLatLon();
    const atmo = this.sim.getAtmosphere();
    const wind = this.sim.sampleWindAtDir(this.sim.focusDir, 10.0);
    const sea = this.sim.getSeaSummary();
    const geo = this.sim.sampleGeographyAtDir(this.sim.focusDir);
    const cur = this.sim.sampleCurrentAtDir(this.sim.focusDir);
    const hull = this.sim.getYachtState();
    const yc = this.sim.yacht.controls;
    const camAlt = this.sceneMgr.getCameraAltitudeM();
    this.syncCameraChips();

    if (this.sceneMgr.activeTool === 'look') {
      if (this.sceneMgr.cameraMode === 'hull' || this.sceneMgr.cameraMode === 'helm') {
        this.els['tool-hint'].textContent =
          'A/D steer · W/S main sheet · [/] jib sheet · 1-4 reef · J jib · T auto-trim · V helm/chase · Drag to look';
      } else {
        this.els['tool-hint'].textContent =
          'Drag to look · Scroll or R/F to climb into Clouds & Stratosphere · WASD fly · Q/E steer boat · F3 perf · Space splash';
      }
    }

    if (this.sceneMgr.quality.enableMinimap) {
      this.chart.render(dt, this.sceneMgr.getCameraHeadingDeg());
      this.spectrum.render(sea);
    }

    const latStr = `${Math.abs(ll.lat).toFixed(1)}°${ll.lat >= 0 ? 'N' : 'S'}`;
    const lonStr = `${Math.abs(ll.lon).toFixed(1)}°${ll.lon >= 0 ? 'E' : 'W'}`;
    this.els['tele-coords'].textContent = `${latStr} · ${lonStr}`;

    const altStr = camAlt >= 1000 ? `${(camAlt / 1000).toFixed(2)} km` : `${camAlt.toFixed(0)} m`;
    this.els['tele-alt'].textContent = `${altStr} · ${classifyAltitudeZone(camAlt)}`;

    const dateStr = formatDayOfYear(atmo.dayOfYear);
    const timeStr = formatTime24(atmo.timeHours);
    const sunSign = atmo.sunAltitudeDeg >= 0 ? '+' : '';
    this.els['tele-time'].textContent = `${dateStr} · ${timeStr} (${sunSign}${atmo.sunAltitudeDeg.toFixed(0)}°)`;

    const windComp = degToCompass(wind.fromDeg);
    this.els['tele-wind'].textContent = `${wind.speedKnots.toFixed(1)} kt · ${String(Math.round(wind.fromDeg)).padStart(3, '0')}° ${windComp}`;
    this.els['tele-waves'].textContent = `${sea.significantWaveHeightM.toFixed(2)}m · ${sea.peakPeriodS.toFixed(1)}s`;
    const localSl = this.sim.sampleSeaLevelAtDir(this.sim.focusDir);
    const slSign = localSl.seaLevelM >= 0 ? '+' : '';
    const tideArrow =
      localSl.tideTrend === 'Rising' ? '↗' : localSl.tideTrend === 'Falling' ? '↘' : localSl.tideTrend === 'High' ? '▲' : '▼';
    const effDepthM = Math.max(0, geo.depth + localSl.seaLevelM);
    this.els['tele-fetch'].textContent = geo.isLand
      ? `LAND · ${slSign}${localSl.seaLevelM.toFixed(2)}m ${tideArrow}`
      : `${effDepthM.toFixed(0)}m · ${slSign}${localSl.seaLevelM.toFixed(2)}m ${tideArrow}`;

    const curKts = Math.hypot(cur.vx, cur.vz) * 1.943844;
    const localWx = this.sim.sampleLocalWeatherAtDir(this.sim.focusDir);
    const localTh = this.sim.sampleThermalAtDir(this.sim.focusDir);
    const localMoist = this.sim.sampleMoistureAtDir(this.sim.focusDir);
    const propSwell = this.sim.sampleSwellAtDir(this.sim.focusDir);
    const counts = this.sim.pressure.getActiveStormCounts();
    this.els['tele-current'].textContent = `${curKts.toFixed(2)} kt · ${Math.round(localWx.pressureHpa)} hPa`;
    const phaseTag =
      localWx.precipPhase === 'snow'
        ? ' · SNOW'
        : localWx.precipPhase === 'sleet'
        ? ' · SLEET'
        : localWx.precipPhase === 'rain' && localWx.cape > 0.35
        ? ' · T-STORM'
        : localWx.precipPhase === 'rain'
        ? ' · RAIN'
        : localTh.marineFogDensity > 0.25
        ? ' · FOG'
        : '';
    this.els['tele-temp'].textContent = `${localTh.airTempC.toFixed(1)}° / ${localTh.sstC.toFixed(1)}°C${phaseTag}`;
    const capeDisp = Math.round(Math.max(localTh.capeJkg, localWx.cape * 2400));
    const capeStr = capeDisp >= 450 ? ` · CAPE ${capeDisp}` : '';
    const genusTag = localWx.dominantCloudGenus !== 'Clear' ? ` [${localWx.dominantCloudGenus}]` : '';
    this.els['val-wx-regime'].textContent = `${localWx.regimeLabel}${genusTag}${capeStr}`;

    this.els['val-time'].textContent = timeStr;
    if (!this.timeSliderActive) {
      this.inputs.time.value = atmo.timeHours.toFixed(2);
    }

    const liveBft = classifyBeaufort(wind.speedKnots);
    this.els['val-wind-spd'].textContent = `${wind.speedKnots.toFixed(1)} kt live`;
    this.els['val-beaufort'].textContent = `Bft ${liveBft.force} · ${liveBft.label}`;
    this.els['val-wind-dir'].textContent = `${String(Math.round(wind.fromDeg)).padStart(3, '0')}° ${degToCompass(wind.fromDeg)} · Sw ${propSwell.swellHsM.toFixed(1)}m`;
    this.els['val-lee'].textContent =
      wind.leeFactor > 0.92 ? 'Open Sea (100%)' : `Sheltered (${Math.round(wind.leeFactor * 100)}%)`;
    const dSign = localTh.airSeaDeltaC >= 0 ? '+' : '';
    const shortThermal = localTh.thermalLabel
      .replace('Advection Sea Fog', 'Sea Fog')
      .replace('Arctic Sea Smoke', 'Sea Smoke')
      .replace('Unstable Convective', 'Convective')
      .replace('Thermal Inversion', 'Inversion')
      .replace('Cold Upwelling', 'Upwelling');
    this.els['val-thermal'].textContent = `${shortThermal} (${dSign}${localTh.airSeaDeltaC.toFixed(1)}°)`;
    this.els['val-pwat'].textContent = `${Math.round(localMoist.pwatMm)}mm · LCL ${Math.round(localTh.lclMeters)}m`;
    const surgeTotal = localSl.baroSurgeM + localSl.windSetupM;
    const shortSlRegime = localSl.regimeLabel
      .replace('Flood Tide', 'Flood')
      .replace('Ebb Tide', 'Ebb')
      .replace('High Tide', 'High')
      .replace('Low Tide', 'Low');
    const slDetail =
      Math.abs(surgeTotal) >= 0.25
        ? `S${surgeTotal >= 0 ? '+' : ''}${surgeTotal.toFixed(1)}m`
        : shortSlRegime;
    this.els['val-sealevel'].textContent = `${slSign}${localSl.seaLevelM.toFixed(2)}m · ${slDetail}`;
    this.els['chart-storm-counts'].textContent = `${counts.extratropical}L · ${counts.tropical}🌀 · ${counts.cells}⚡`;
    this.els['val-clouds'].textContent = `${Math.round(localWx.cloudCoverage * 100)}% · ${localWx.dominantCloudGenus}`;
    this.els['val-haze'].textContent = `${Math.round(this.sim.config.haze * 100)}%`;
    this.compassArrowEl.style.transform = `rotate(${wind.fromDeg.toFixed(1)}deg)`;

    // Live 6-DOF Sailing Instruments, SVG Wind/Sail Rose & Trim Controls Sync
    this.els['h-stw'].textContent = `${hull.speedThroughWaterKnots.toFixed(1)} kt`;
    this.els['h-sog'].textContent = `${hull.speedOverGroundKnots.toFixed(1)} kt`;
    this.els['h-vmg'].textContent = `${hull.vmgKnots.toFixed(1)} kt`;
    const awaSign = hull.awaDeg >= 0 ? 'S' : 'P';
    this.els['h-awa'].textContent = `${Math.round(Math.abs(hull.awaDeg))}°${awaSign}`;
    this.els['h-aws'].textContent = `${hull.awsKnots.toFixed(0)} kt`;
    this.els['h-heel'].textContent = `${hull.heelDeg.toFixed(0)}°`;
    this.els['h-lwy'].textContent = `${Math.abs(hull.leewayDeg).toFixed(1)}°`;
    this.els['h-ukc'].textContent = hull.isGrounded
      ? 'GRND'
      : hull.underKeelClearanceM > 99
      ? '>99m'
      : `${hull.underKeelClearanceM.toFixed(1)}m`;

    const adviceEl = this.els['sail-advice'];
    adviceEl.textContent = hull.trimAdvice;
    adviceEl.className = 'sail-advice-pill';
    if (hull.isGrounded || hull.isKnockedDown || hull.trimAdvice.includes('Reef') || hull.trimAdvice.includes('Broach')) {
      adviceEl.classList.add('danger');
    } else if (hull.isSurfing) {
      adviceEl.classList.add('surf');
    } else if (hull.trimAdvice.includes('Luff') || hull.trimAdvice.includes('Stall') || hull.trimAdvice.includes('Irons')) {
      adviceEl.classList.add('warn');
    }

    // Update live SVG Sail & Wind Rose (SVG +Y is aft/down, +X is starboard/right, so boomAngleRad < 0 swings to port/-X -> clockwise +deg in SVG!)
    const mainDegSvg = (-hull.boomAngleRad * 180) / Math.PI;
    const jibDegSvg = (-hull.jibAngleRad * 180) / Math.PI;
    const rudDegSvg = (-hull.rudderAngleRad * 180) / Math.PI;
    this.els['rose-main'].setAttribute('transform', `rotate(${mainDegSvg.toFixed(1)} 50 43)`);
    this.els['rose-main'].style.opacity = hull.mainReef === 3 ? '0.2' : '1';
    this.els['rose-main-line'].setAttribute(
      'stroke',
      hull.mainStall > 0.45 ? '#f87171' : hull.mainLuff > 0.35 ? '#f59e0b' : '#f8fafc'
    );
    this.els['rose-jib'].setAttribute('transform', `rotate(${jibDegSvg.toFixed(1)} 50 25)`);
    this.els['rose-jib'].style.opacity = hull.jibFurled ? '0.18' : '1';
    this.els['rose-rudder'].setAttribute('transform', `rotate(${rudDegSvg.toFixed(1)} 50 76)`);
    this.els['rose-awa'].setAttribute('transform', `rotate(${hull.awaDeg.toFixed(1)} 50 50)`);
    this.els['rose-twa'].setAttribute('transform', `rotate(${hull.twaDeg.toFixed(1)} 50 50)`);

    // Sync trim sliders & toggle chips cleanly without fighting user drag
    if (!this.sheetSliderActive) {
      this.inputs.mainSheet.value = yc.mainSheet.toFixed(2);
      this.inputs.jibSheet.value = yc.jibSheet.toFixed(2);
      this.inputs.vang.value = yc.vang.toFixed(2);
      this.inputs.outhaul.value = yc.outhaul.toFixed(2);
    }
    const mainTag = hull.mainReef === 3 ? 'OFF' : hull.mainLuff > 0.35 ? 'LUFF' : hull.mainStall > 0.45 ? 'STALL' : `${Math.round(yc.mainSheet * 100)}%`;
    const jibTag = hull.jibFurled ? 'FURL' : hull.jibLuff > 0.35 ? 'LUFF' : hull.jibStall > 0.45 ? 'STALL' : `${Math.round(yc.jibSheet * 100)}%`;
    this.els['val-main-sheet'].textContent = mainTag;
    this.els['val-jib-sheet'].textContent = jibTag;
    this.els['val-vang'].textContent = `${Math.round(yc.vang * 100)}%`;
    this.els['val-outhaul'].textContent = `${Math.round(yc.outhaul * 100)}%`;
    this.els['val-engine'].textContent = `${Math.round(yc.engineThrottle * 100)}%`;

    this.els['btn-auto-trim'].textContent = yc.autoTrim ? 'Auto-Trim: ON' : 'Manual Trim';
    this.els['btn-auto-trim'].classList.toggle('active', yc.autoTrim);

    this.root.querySelectorAll('.ap-btn').forEach((b) => {
      b.classList.toggle('active', (b as HTMLElement).dataset.ap === yc.autopilot);
    });
    this.root.querySelectorAll('.reef-btn').forEach((b) => {
      b.classList.toggle('active', parseInt((b as HTMLElement).dataset.reef || '0', 10) === yc.mainReef);
    });
    this.els['btn-jib-furl'].classList.toggle('active', !yc.jibFurled);
    this.els['btn-jib-furl'].textContent = yc.jibFurled ? 'Jib:Off' : 'Jib';
    this.els['btn-gennaker'].classList.toggle('active', yc.gennakerUp);
    this.els['btn-gennaker'].textContent = yc.gennakerUp ? 'Genn:Up' : 'Genn';

    this.els['btn-sails-toggle'].textContent = hull.sailsUp ? 'Sails: Up' : 'Sails: Down';
    this.els['btn-sails-toggle'].classList.toggle('active', hull.sailsUp);

    const hasProbes = this.sim.probes.length > 0;
    this.els['probe-card'].classList.toggle('visible', hasProbes);
    if (hasProbes) {
      const rows: string[] = [];
      for (const pin of this.sim.probes) {
        const ps = this.sim.sampleSurfaceAtDir(pin.dir);
        const pw10 = this.sim.sampleWindAtDir(pin.dir, 10.0);
        const pTh = this.sim.sampleThermalAtDir(pin.dir);
        const baro = this.sim.pressure.samplePressureHpa(pin.dir, atmo.sunDir);
        const pCur = Math.hypot(ps.currentX, ps.currentZ) * 1.943844;
        const eSign = ps.height >= 0 ? '+' : '';
        rows.push(
          `<div style="display:flex;justify-content:space-between;gap:6px;border-top:1px solid rgba(140,195,230,0.12);padding-top:3px;">` +
            `<span style="color:var(--accent)">P${pin.id}</span>` +
            `<span>Y:${eSign}${ps.height.toFixed(2)}m</span>` +
            `<span>W:${pw10.speedKnots.toFixed(0)}kt</span>` +
            `<span>C:${pCur.toFixed(2)}kt</span>` +
            `<span>${pTh.sstC.toFixed(0)}°/${pTh.airTempC.toFixed(0)}°</span>` +
            `<span>${Math.round(baro)}hPa</span>` +
          `</div>`
        );
      }
      this.els['probe-list'].innerHTML = rows.join('');
    }

    // Sync Motion Debug (Long Exposure & Rapid Reversals) HUD & Split-View Legend Overlay
    const md = this.sceneMgr.motionDebug.getTelemetry();
    const mdActive = md.mode !== 'off';
    const modeLabels: Record<MotionDebugMode, string> = {
      off: 'Off',
      split: 'Split View',
      exposure: 'Exposure',
      trails: 'Trails',
    };
    this.els['val-mdebug-status'].textContent = mdActive
      ? `${modeLabels[md.mode]} · ${md.activeReversalCount} rev`
      : 'Off';
    this.els['val-exposure'].textContent = `${md.exposureSec.toFixed(1)}s`;
    this.els['sw-chromatic-exp'].classList.toggle('on', md.tintMode === 'chromatic');
    this.els['btn-mdebug-dock'].classList.toggle('active', mdActive);
    this.root.querySelectorAll('.mdebug-btn').forEach((b) => {
      b.classList.toggle('active', (b as HTMLElement).dataset.md === md.mode);
    });

    this.els['mdebug-split-headers'].classList.toggle('visible', md.mode === 'split');
    this.els['mdebug-legend-bar'].classList.toggle('visible', mdActive);
    if (mdActive) {
      const tintTag = md.tintMode === 'chromatic' ? ' · chroma' : '';
      this.els['mdebug-meta-left'].textContent = `${md.fps} fps · ${md.exposureSec.toFixed(1)}s exposure${tintTag}`;
      const flagSuffix = md.activeFlags.length > 0 ? ` (${md.activeFlags[0]})` : '';
      this.els['mdebug-rev-label'].textContent = `Repeated reversals: ${md.activeReversalCount}${flagSuffix}`;
      this.els['mdebug-rev-label'].classList.toggle('alert', md.activeReversalCount > 0);
      const mins = Math.floor(md.simTimeSec / 60);
      const secs = md.simTimeSec % 60;
      this.els['mdebug-meta-time'].textContent = `${mins}:${secs.toFixed(2).padStart(5, '0')}`;
    }
  }
}
