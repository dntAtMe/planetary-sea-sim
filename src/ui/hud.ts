import { SeaSimulation } from '../sim/seaSimulation';
import { CameraMode, InteractionTool, SceneManager } from '../render/sceneManager';
import { BALTIC_PRESETS } from '../sim/balticGeography';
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
        </div>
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

            <!-- Flight & Atmospheric Altitude Views -->
            <div class="section">
              <div class="section-header">
                <span>Camera & Atmospheric Flight</span>
              </div>
              <div class="btn-group">
                <button class="chip-btn cam-btn active" data-cam="orbit">Sea Orbit</button>
                <button class="chip-btn cam-btn" data-cam="hull">Sailboat</button>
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
                <span>9m Sailboat Test Hull (Q/E steer)</span>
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

      <!-- 9m Test Sailboat 6-DOF Card (stacked neatly above map) -->
      <div class="hud-panel buoy-card" id="buoy-card" style="bottom: 222px;">
        <div class="buoy-title">⛵ 9m Test Hull · 6-DOF</div>
        <div class="buoy-metrics">
          <div><span>STW</span> <strong id="h-stw">0.0 kt</strong></div>
          <div><span>SOG</span> <strong id="h-sog">0.0 kt</strong></div>
          <div><span>Heel</span> <strong id="h-heel">0.0°</strong></div>
          <div><span>Pitch</span> <strong id="h-pitch">0.0°</strong></div>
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
        <button class="dock-btn" id="btn-clear-drifters" title="Clear dropped drift markers">Clear</button>
      </div>

      <div class="hud-panel controls-hint" id="tool-hint">
        Drag to look · Scroll or R/F to climb into Clouds & Stratosphere · WASD fly · Q/E steer boat · Space splash
      </div>
    `;

    const ids = [
      'tele-coords', 'tele-alt', 'tele-time', 'tele-wind', 'tele-waves', 'tele-fetch', 'tele-current', 'tele-temp',
      'val-time', 'val-wx-regime', 'val-wind-spd', 'val-beaufort', 'val-wind-dir', 'val-lee', 'val-thermal', 'val-pwat', 'val-sealevel', 'val-clouds', 'val-haze',
      'chart-loc-label', 'chart-storm-counts', 'h-stw', 'h-sog', 'h-heel', 'h-pitch',
      'probe-card', 'probe-list', 'tool-hint',
      'controls-wrapper', 'controls-body', 'controls-collapse-label', 'chart-panel', 'buoy-card',
      'sw-localized-wx', 'sw-dynamic-wx', 'sw-audio', 'sw-hull', 'sw-buoy', 'sw-wind-streams', 'sw-current-grid', 'btn-sails-toggle',
    ];
    for (const id of ids) {
      const el = this.root.querySelector(`#${id}`) as HTMLElement | null;
      if (el) this.els[id] = el;
    }

    this.inputs.time = this.root.querySelector('#inp-time') as HTMLInputElement;
    this.inputs.windSpd = this.root.querySelector('#inp-wind-spd') as HTMLInputElement;
    this.inputs.clouds = this.root.querySelector('#inp-clouds') as HTMLInputElement;
    this.inputs.haze = this.root.querySelector('#inp-haze') as HTMLInputElement;
    this.compassArrowEl = this.root.querySelector('#compass-arrow') as HTMLElement;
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
      const h = this.sim.testHull.state;
      h.sailsUp = !h.sailsUp;
      this.els['btn-sails-toggle'].textContent = h.sailsUp ? 'Sails: Up' : 'Sails: Down';
      this.els['btn-sails-toggle'].classList.toggle('active', h.sailsUp);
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
    const ll = this.sim.getFocusLatLon();
    const atmo = this.sim.getAtmosphere();
    const wind = this.sim.sampleWindAtDir(this.sim.focusDir, 10.0);
    const sea = this.sim.getSeaSummary();
    const geo = this.sim.sampleGeographyAtDir(this.sim.focusDir);
    const cur = this.sim.sampleCurrentAtDir(this.sim.focusDir);
    const hull = this.sim.getTestHullState();
    const camAlt = this.sceneMgr.getCameraAltitudeM();

    this.chart.render(dt, this.sceneMgr.getCameraHeadingDeg());
    this.spectrum.render(sea);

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
    const capeStr = localWx.cape > 0.32 ? ` · CAPE ${Math.round(localWx.cape * 2800)}` : '';
    this.els['val-wx-regime'].textContent = `${localWx.regimeLabel}${capeStr}`;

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
      .replace('Unstable Convective', 'Convective')
      .replace('Thermal Inversion', 'Inversion')
      .replace('Cold Upwelling', 'Upwelling');
    this.els['val-thermal'].textContent = `${shortThermal} (${dSign}${localTh.airSeaDeltaC.toFixed(1)}°)`;
    this.els['val-pwat'].textContent = `${Math.round(localMoist.pwatMm)}mm · ${localMoist.rainAccumMm.toFixed(0)}mm/24h`;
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
    this.els['val-clouds'].textContent = `${Math.round(localWx.cloudCoverage * 100)}% local`;
    this.els['val-haze'].textContent = `${Math.round(this.sim.config.haze * 100)}%`;
    this.compassArrowEl.style.transform = `rotate(${wind.fromDeg.toFixed(1)}deg)`;

    this.els['h-stw'].textContent = `${hull.speedThroughWaterKnots.toFixed(1)} kt`;
    this.els['h-sog'].textContent = `${hull.speedOverGroundKnots.toFixed(1)} kt`;
    this.els['h-heel'].textContent = `${hull.heelDeg.toFixed(1)}°`;
    this.els['h-pitch'].textContent = `${((hull.pitch * 180) / Math.PI).toFixed(1)}°`;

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
  }
}
