import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { SeaSimulation } from '../../src/sim/seaSimulation';
import { BALTIC_PRESETS } from '../../src/sim/balticGeography';
import { PLANET_RADIUS, dot3, getTangentFrame, latLonToDir, normalize3 } from '../../src/sim/planetMath';
import { clamp } from '../../src/sim/noise';
import {
  MotionReversalTracker,
  WaveHovmollerResult,
  WindCloudFlowResult,
  YachtSkeletonSample,
  analyzeWaveHovmoller,
  analyzeWindCloudFlow,
} from '../../src/sim/diagnostics/motionAnalyzer';
import { RGBA, RasterCanvas, waveHeightColor } from './raster';

export interface ScenarioSummary {
  id: string;
  title: string;
  imageFile: string;
  passed: boolean;
  metrics: Record<string, number | string | boolean>;
  anomalies: Record<string, number>;
}

export interface DiagnosticReport {
  generatedAt: string;
  allPassed: boolean;
  scenarios: ScenarioSummary[];
}

const C_BG: RGBA = [9, 14, 22, 255];
const C_PANEL: RGBA = [13, 20, 30, 255];
const C_BORDER: RGBA = [42, 66, 88, 255];
const C_TEXT: RGBA = [226, 238, 248, 255];
const C_MUTED: RGBA = [122, 152, 178, 255];
const C_CYAN: RGBA = [56, 189, 248, 255];
const C_GOLD: RGBA = [245, 180, 48, 255];
const C_EMERALD: RGBA = [52, 211, 153, 255];
const C_RED: RGBA = [255, 58, 58, 255];
const C_PASS: RGBA = [52, 211, 153, 255];
const C_FAIL: RGBA = [255, 78, 78, 255];

function drawHeader(
  canvas: RasterCanvas,
  title: string,
  subtitle: string,
  passed: boolean
): void {
  canvas.fillRect(0, 0, canvas.width, 46, [12, 20, 31, 255]);
  canvas.drawLine(0, 46, canvas.width, 46, C_BORDER, 1);
  canvas.drawText(16, 10, title, C_TEXT, 2);
  canvas.drawText(16, 30, subtitle, C_MUTED, 1);

  const badgeText = passed ? 'PASS' : 'WARN/FAIL';
  const badgeColor = passed ? C_PASS : C_FAIL;
  const bx = canvas.width - 118;
  canvas.fillRect(bx, 11, 102, 24, [badgeColor[0] >> 2, badgeColor[1] >> 2, badgeColor[2] >> 2, 255]);
  canvas.strokeRect(bx, 11, 102, 24, badgeColor);
  canvas.drawText(bx + (passed ? 27 : 11), 19, badgeText, badgeColor, 1);
}

function drawHovmollerPanel(
  canvas: RasterCanvas,
  res: WaveHovmollerResult,
  x0: number,
  y0: number,
  w: number,
  h: number,
  mode: 'elevation' | 'anomaly',
  title: string
): void {
  canvas.fillRect(x0, y0, w, h, C_PANEL);
  canvas.strokeRect(x0, y0, w, h, C_BORDER);
  canvas.drawText(x0 + 8, y0 + 7, title, C_TEXT, 1);

  const px0 = x0 + 8;
  const py0 = y0 + 22;
  const pw = w - 16;
  const ph = h - 42;
  const range = Math.max(0.25, res.maxEtaM - res.minEtaM);

  for (let py = 0; py < ph; py++) {
    const it = Math.min(res.nt - 1, Math.floor((py / ph) * res.nt));
    const rowOff = it * res.nx;
    for (let px = 0; px < pw; px++) {
      const ix = Math.min(res.nx - 1, Math.floor((px / pw) * res.nx));
      if (res.isLand[ix]) {
        canvas.blendPixel(px0 + px, py0 + py, 64, 54, 38, 255);
        continue;
      }
      const val = res.eta[rowOff + ix];
      const norm = (val - res.minEtaM) / range;
      const anom = res.anomalyMask[rowOff + ix];

      if (mode === 'elevation') {
        const col = waveHeightColor(norm);
        // Subtle red glint even on elevation view if extreme spike occurs
        if (anom > 0.65) {
          canvas.blendPixel(px0 + px, py0 + py, 255, 70, 70, 220);
        } else {
          canvas.blendPixel(px0 + px, py0 + py, col[0], col[1], col[2], 255);
        }
      } else {
        // Dark trace panel: highlight wave crests in crisp cyan & spikes/folds in bright red
        const crest = Math.pow(clamp(norm, 0, 1), 3.2);
        let r = Math.round(10 + crest * 45);
        let g = Math.round(16 + crest * 165);
        let b = Math.round(24 + crest * 225);
        if (anom > 0.05) {
          const a = clamp(anom, 0, 1);
          r = Math.round(r * (1 - a) + 255 * a);
          g = Math.round(g * (1 - a) + 38 * a);
          b = Math.round(b * (1 - a) + 38 * a);
        }
        canvas.blendPixel(px0 + px, py0 + py, r, g, b, 255);
      }
    }
  }

  canvas.strokeRect(px0, py0, pw, ph, [48, 72, 95, 255]);
  const footer =
    mode === 'elevation'
      ? `X: 0..${res.spanM.toFixed(0)}M | T: 0..${res.durationSec.toFixed(1)}S | ETA [${res.minEtaM.toFixed(2)}, ${res.maxEtaM.toFixed(2)}]M`
      : `MAX SLOPE ${res.maxSteepness.toFixed(2)} | SPIKES ${res.spikeCellCount} (${(res.spikeFraction * 100).toFixed(2)}%) | C=${res.dominantPhaseSpeedMs.toFixed(1)} M/S`;
  canvas.drawText(px0, py0 + ph + 6, footer, C_MUTED, 1);
}

/**
 * Finds a clean coastal water -> land transect near a given preset so nearshore shoaling
 * and shallow-water wave breaking are genuinely exercised.
 */
function findNearshoreTransect(sim: SeaSimulation, presetLat: number, presetLon: number): {
  startDir: { x: number; y: number; z: number };
  azimuthRad: number;
  minDepthM: number;
  maxDepthM: number;
} {
  const base = latLonToDir(presetLat, presetLon);
  const waterBase = sim.geography.clampDirToNearestWater(base);
  const frame = getTangentFrame(waterBase);

  // Probe 16 compass azimuths to find a clean offshore -> land shoaling ramp (~135m water + ~45m shore)
  let bestAz = 0;
  let bestStart = waterBase;
  let bestScore = -1;
  let bestMinD = 100;
  let bestMaxD = 0;

  for (let a = 0; a < 16; a++) {
    const az = (a / 16) * Math.PI * 2;
    const sa = Math.sin(az);
    const ca = Math.cos(az);
    const tang = {
      x: frame.east.x * sa + frame.north.x * ca,
      y: frame.east.y * sa + frame.north.y * ca,
      z: frame.east.z * sa + frame.north.z * ca,
    };

    for (let distM = 15; distM <= 1800; distM += 15) {
      const ang = distM / PLANET_RADIUS;
      const d = normalize3({
        x: waterBase.x * Math.cos(ang) + tang.x * Math.sin(ang),
        y: waterBase.y * Math.cos(ang) + tang.y * Math.sin(ang),
        z: waterBase.z * Math.cos(ang) + tang.z * Math.sin(ang),
      });
      const g = sim.geography.sampleDir(d);
      if (g.isLand) {
        // Step back 135 m from the shoreline hit along the same ray
        const backM = distM - 135;
        const backAng = backM / PLANET_RADIUS;
        const startDir = normalize3({
          x: waterBase.x * Math.cos(backAng) + tang.x * Math.sin(backAng),
          y: waterBase.y * Math.cos(backAng) + tang.y * Math.sin(backAng),
          z: waterBase.z * Math.cos(backAng) + tang.z * Math.sin(backAng),
        });
        const gStart = sim.geography.sampleDir(startDir);
        if (!gStart.isLand && gStart.depth > 2.5) {
          const score = 2000 - distM + Math.min(30, gStart.depth);
          if (score > bestScore) {
            bestScore = score;
            bestAz = az;
            bestStart = startDir;
            bestMinD = 0;
            bestMaxD = gStart.depth;
          }
        }
        break;
      }
    }
  }

  return { startDir: bestStart, azimuthRad: bestAz, minDepthM: bestMinD, maxDepthM: bestMaxD };
}

// ============================================================================
// Scenario 1: Offshore + Nearshore Wave Hovmöller & Phase-Folding Diagnostic
// ============================================================================
function runWavesScenario(outDir: string): ScenarioSummary {
  const sim = new SeaSimulation({
    windSpeedKnots: 22,
    windFromDeg: 245,
    localizedWeather: false,
    dynamicWeather: false,
    timeScale: 1,
  });

  // 1) True deep-water offshore transect in Mid-Atlantic (uninterrupted deep ocean across the full 180m mini-planet arc)
  sim.teleportToLatLon(35.0, -40.0);
  for (let i = 0; i < 40; i++) sim.step(0.05);

  const windToRad = (((sim.config.windFromDeg + 180) % 360) * Math.PI) / 180;
  const offshore = analyzeWaveHovmoller(sim, {
    startDir: sim.focusDir,
    azimuthRad: windToRad,
    spanM: 180,
    nx: 180,
    nt: 160,
    dtSec: 0.1,
  });

  // 2) Nearshore shoaling-to-beach transect near Gdańsk/Hel at t=600s (regression guard against late-time omega(depth)*t phase folding!)
  const gdansk = BALTIC_PRESETS[0];
  sim.teleportToLatLon(gdansk.lat, gdansk.lon);
  const shore = findNearshoreTransect(sim, gdansk.lat, gdansk.lon);
  sim.setFocusDir(shore.startDir);
  sim.simTimeSec = 600.0;
  for (let i = 0; i < 20; i++) sim.step(0.05);

  const nearshore = analyzeWaveHovmoller(sim, {
    startDir: shore.startDir,
    azimuthRad: shore.azimuthRad,
    spanM: 180,
    nx: 180,
    nt: 160,
    dtSec: 0.1,
  });

  const passed = offshore.passed && nearshore.passed;
  const W = 1280;
  const H = 800;
  const canvas = new RasterCanvas(W, H, C_BG);

  drawHeader(
    canvas,
    '01 WATER & WAVES - HOVMOLLER SPACE-TIME DIAGNOSTIC',
    'OFFSHORE PROPAGATION + NEARSHORE SHOALING/BREAKING PHASE-FOLDING CHECK (22 KT)',
    passed
  );

  const halfW = 616;
  const panelH = 342;
  drawHovmollerPanel(canvas, offshore, 16, 60, halfW, panelH, 'elevation', 'OFFSHORE HOVMOLLER ETA(X, T) - CLEAN DIAGONAL CRESTS');
  drawHovmollerPanel(canvas, offshore, 648, 60, halfW, panelH, 'anomaly', 'OFFSHORE CREST TRACES + SAWTOOTH / SPIKE DETECTOR (RED)');

  drawHovmollerPanel(canvas, nearshore, 16, 418, halfW, panelH, 'elevation', 'NEARSHORE SHOALING HOVMOLLER ETA(X, T) - WATER TO SHORE');
  drawHovmollerPanel(canvas, nearshore, 648, 418, halfW, panelH, 'anomaly', 'NEARSHORE PHASE-FOLD / BREAKER SPIKE DETECTOR (RED)');

  // Legend bar at bottom
  canvas.drawText(16, H - 22, 'LEGEND:  CYAN = PROPAGATING CRESTS   BROWN = LAND/SHORE   RED = SAWTOOTH CURVATURE / PHASE DISCONTINUITY', C_MUTED, 1);

  const imageFile = '01-waves-hovmoller.png';
  writeFileSync(join(outDir, imageFile), canvas.encodePng());

  return {
    id: 'waves',
    title: 'Water & Waves Hovmöller (Offshore + Nearshore)',
    imageFile,
    passed,
    metrics: {
      offshoreMaxEtaM: Number(offshore.maxEtaM.toFixed(3)),
      offshoreMinEtaM: Number(offshore.minEtaM.toFixed(3)),
      offshoreMaxSteepness: Number(offshore.maxSteepness.toFixed(3)),
      offshorePhaseSpeedMs: Number(offshore.dominantPhaseSpeedMs.toFixed(2)),
      offshoreSpikePct: Number((offshore.spikeFraction * 100).toFixed(3)),
      nearshoreMaxSteepness: Number(nearshore.maxSteepness.toFixed(3)),
      nearshoreSpikePct: Number((nearshore.spikeFraction * 100).toFixed(3)),
      nearshoreDiscontinuities: nearshore.discontinuityCount,
    },
    anomalies: {
      'offshore-wave-spike': offshore.spikeCellCount,
      'nearshore-wave-spike': nearshore.spikeCellCount,
      'wave-discontinuity': offshore.discontinuityCount + nearshore.discontinuityCount,
      'nan-samples': offshore.nanCount + nearshore.nanCount,
    },
  };
}

// ============================================================================
// Helper: Sparkline Renderer
// ============================================================================
function drawSparkline(
  canvas: RasterCanvas,
  x0: number,
  y0: number,
  w: number,
  h: number,
  title: string,
  series: Array<{ values: number[]; color: RGBA; label: string }>,
  anomalyMask: boolean[],
  yMinOverride?: number,
  yMaxOverride?: number
): void {
  canvas.fillRect(x0, y0, w, h, C_PANEL);
  canvas.strokeRect(x0, y0, w, h, C_BORDER);
  canvas.drawText(x0 + 6, y0 + 5, title, C_TEXT, 1);

  const px0 = x0 + 6;
  const py0 = y0 + 18;
  const pw = w - 12;
  const ph = h - 32;

  let vMin = yMinOverride ?? Infinity;
  let vMax = yMaxOverride ?? -Infinity;
  if (yMinOverride === undefined || yMaxOverride === undefined) {
    for (const s of series) {
      for (const v of s.values) {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
    }
    if (!Number.isFinite(vMin) || Math.abs(vMax - vMin) < 1e-4) {
      vMin = -1;
      vMax = 1;
    }
    const pad = (vMax - vMin) * 0.12;
    vMin -= pad;
    vMax += pad;
  }

  // Zero reference line if in range
  if (vMin < 0 && vMax > 0) {
    const zy = py0 + ph - ((0 - vMin) / (vMax - vMin)) * ph;
    canvas.drawLine(px0, zy, px0 + pw, zy, [38, 56, 74, 255], 1);
  }

  // Red vertical bands on anomaly samples
  const n = anomalyMask.length;
  for (let i = 0; i < n; i++) {
    if (!anomalyMask[i]) continue;
    const rx = px0 + (i / Math.max(1, n - 1)) * pw;
    canvas.drawLine(rx, py0, rx, py0 + ph, [255, 45, 45, 70], 2);
  }

  for (const s of series) {
    const m = s.values.length;
    for (let i = 1; i < m; i++) {
      const xA = px0 + ((i - 1) / Math.max(1, m - 1)) * pw;
      const xB = px0 + (i / Math.max(1, m - 1)) * pw;
      const yA = py0 + ph - clamp((s.values[i - 1] - vMin) / (vMax - vMin), 0, 1) * ph;
      const yB = py0 + ph - clamp((s.values[i] - vMin) / (vMax - vMin), 0, 1) * ph;
      canvas.drawLine(xA, yA, xB, yB, s.color, 2);
    }
  }

  canvas.drawText(px0, py0 + ph + 4, `MIN ${vMin.toFixed(1)}  MAX ${vMax.toFixed(1)}`, C_MUTED, 1);
}

// ============================================================================
// Scenario 2: 6-DOF Yacht Sailing & Tacking Skeleton + Reversal Trace
// ============================================================================
function renderYachtDiagnosticSheet(
  samples: YachtSkeletonSample[],
  tracker: MotionReversalTracker,
  title: string,
  subtitle: string,
  outFile: string,
  passed: boolean
): void {
  const W = 1280;
  const H = 820;
  const canvas = new RasterCanvas(W, H, C_BG);
  drawHeader(canvas, title, subtitle, passed);

  if (samples.length < 2) {
    writeFileSync(outFile, canvas.encodePng());
    return;
  }

  // Build a shared local tangent frame anchored at the midpoint of the run
  const mid = samples[Math.floor(samples.length / 2)];
  const originDir = normalize3(mid.hullCenter);
  const frame = getTangentFrame(originDir);
  const R0 = PLANET_RADIUS;

  const toLocalMeters = (p: { x: number; y: number; z: number }): { east: number; north: number; up: number } => {
    const dx = p.x - originDir.x * R0;
    const dy = p.y - originDir.y * R0;
    const dz = p.z - originDir.z * R0;
    return {
      east: dot3({ x: dx, y: dy, z: dz }, frame.east),
      north: dot3({ x: dx, y: dy, z: dz }, frame.north),
      up: dot3({ x: dx, y: dy, z: dz }, frame.up),
    };
  };

  // --- LEFT PANEL: Side-Elevation Long Exposure (time -> X, altitude -> Y) ---
  const lx = 16;
  const ly = 60;
  const lw = 616;
  const lh = 460;
  canvas.fillRect(lx, ly, lw, lh, C_PANEL);
  canvas.strokeRect(lx, ly, lw, lh, C_BORDER);
  canvas.drawText(lx + 8, ly + 8, 'LONG-EXPOSURE SKELETON PROFILE (HULL + MAST + BOOM + SEA SURFACE)', C_TEXT, 1);

  const plotX0 = lx + 12;
  const plotY0 = ly + 26;
  const plotW = lw - 24;
  const plotH = lh - 54;

  // Auto-fit altitude bounds so both 11.5m Light Racer & 16m+ Heavy Cruiser fit cleanly
  let altMin = -3.8;
  let altMax = 15.5;
  for (const s of samples) {
    const mUp = toLocalMeters(s.masthead).up;
    const kUp = toLocalMeters(s.keelTip).up;
    if (mUp + 1.2 > altMax) altMax = mUp + 1.2;
    if (kUp - 0.8 < altMin) altMin = kUp - 0.8;
  }
  const altToY = (alt: number): number => plotY0 + plotH - clamp((alt - altMin) / (altMax - altMin), 0, 1) * plotH;
  const idxToX = (i: number): number => plotX0 + (i / Math.max(1, samples.length - 1)) * plotW;

  // Waterline 0m grid
  const yZero = altToY(0);
  canvas.drawLine(plotX0, yZero, plotX0 + plotW, yZero, [36, 62, 82, 255], 1);

  // Draw sparse skeleton stick-figures along the time axis (like photographic stroboscopic long exposure!)
  const stride = Math.max(1, Math.floor(samples.length / 44));
  for (let i = 0; i < samples.length; i += stride) {
    const s = samples[i];
    const cx = idxToX(i);
    const alpha = Math.round(55 + (i / samples.length) * 165);

    const bowL = toLocalMeters(s.bow);
    const sternL = toLocalMeters(s.stern);
    const mastL = toLocalMeters(s.masthead);
    const keelL = toLocalMeters(s.keelTip);
    const boomL = toLocalMeters(s.boomTip);

    // Horizontal offset proportional to pitch/length around time slice cx
    const pxScale = 2.6;
    const xBow = cx + 3.8 * pxScale;
    const xStern = cx - 3.6 * pxScale;
    const xMast = cx + Math.sin((s.pitchDeg * Math.PI) / 180) * 10 * pxScale;

    const hullCol: RGBA = s.hasAnomaly ? [255, 65, 65, alpha] : [56, 189, 248, alpha];
    const rigCol: RGBA = s.hasAnomaly ? [255, 110, 65, alpha] : [245, 180, 48, alpha];

    // Hull bow-stern & keel
    canvas.drawLine(xStern, altToY(sternL.up), xBow, altToY(bowL.up), hullCol, 2);
    canvas.drawLine(cx, altToY(s.altM), cx, altToY(keelL.up), hullCol, 1);
    // Mast & boom
    canvas.drawLine(cx, altToY(s.altM), xMast, altToY(mastL.up), rigCol, 1);
    canvas.drawLine(cx, altToY(s.altM + 1.8), cx - 3.0 * pxScale, altToY(boomL.up), rigCol, 1);
  }

  // Continuous ribbon traces: sea surface (emerald), hull center (cyan), masthead (gold), boom (amber)
  for (let i = 1; i < samples.length; i++) {
    const a = samples[i - 1];
    const b = samples[i];
    const xA = idxToX(i - 1);
    const xB = idxToX(i);

    canvas.drawLine(xA, altToY(a.waterMidM), xB, altToY(b.waterMidM), [52, 211, 153, 210], 2);
    canvas.drawLine(xA, altToY(a.altM), xB, altToY(b.altM), b.hasAnomaly ? C_RED : C_CYAN, 2);
    canvas.drawLine(xA, altToY(toLocalMeters(a.masthead).up), xB, altToY(toLocalMeters(b.masthead).up), C_GOLD, 2);

    if (b.hasAnomaly) {
      canvas.drawCircle(xB, altToY(b.altM), 3.2, [255, 50, 50, 210]);
    }
  }
  canvas.drawText(plotX0, plotY0 + plotH + 8, 'EMERALD=SEA SURFACE  CYAN=HULL  GOLD=MASTHEAD/BOOM  RED=REVERSAL/DESYNC', C_MUTED, 1);

  // --- RIGHT PANEL: Top-Down Plan-View Motion Trails + Rapid Reversals ---
  const rx = 648;
  const ry = 60;
  const rw = 616;
  const rh = 460;
  canvas.fillRect(rx, ry, rw, rh, [10, 15, 22, 255]);
  canvas.strokeRect(rx, ry, rw, rh, C_BORDER);
  canvas.drawText(rx + 8, ry + 8, 'PLAN-VIEW MOTION TRAILS + RAPID REVERSALS (BOW/STERN/BOOM/JIB)', C_TEXT, 1);

  const rPlotX0 = rx + 14;
  const rPlotY0 = ry + 26;
  const rPlotW = rw - 28;
  const rPlotH = rh - 54;

  // Compute plan bounding box across all skeleton points
  let minE = Infinity, maxE = -Infinity, minN = Infinity, maxN = -Infinity;
  const projected = samples.map((s) => {
    const pts = {
      center: toLocalMeters(s.hullCenter),
      bow: toLocalMeters(s.bow),
      stern: toLocalMeters(s.stern),
      masthead: toLocalMeters(s.masthead),
      boom: toLocalMeters(s.boomTip),
      jib: toLocalMeters(s.jibClew),
      hasAnomaly: s.hasAnomaly,
    };
    for (const p of [pts.bow, pts.stern, pts.masthead, pts.boom, pts.jib]) {
      if (p.east < minE) minE = p.east;
      if (p.east > maxE) maxE = p.east;
      if (p.north < minN) minN = p.north;
      if (p.north > maxN) maxN = p.north;
    }
    return pts;
  });

  const spanE = Math.max(20, maxE - minE);
  const spanN = Math.max(20, maxN - minN);
  const scale = Math.min((rPlotW - 24) / spanE, (rPlotH - 24) / spanN);
  const midE = (minE + maxE) * 0.5;
  const midN = (minN + maxN) * 0.5;
  const mapPlan = (p: { east: number; north: number }): [number, number] => [
    rPlotX0 + rPlotW * 0.5 + (p.east - midE) * scale,
    rPlotY0 + rPlotH * 0.5 - (p.north - midN) * scale,
  ];

  // Subtle compass crosshairs
  canvas.drawLine(rPlotX0, rPlotY0 + rPlotH * 0.5, rPlotX0 + rPlotW, rPlotY0 + rPlotH * 0.5, [24, 36, 48, 255], 1);
  canvas.drawLine(rPlotX0 + rPlotW * 0.5, rPlotY0, rPlotX0 + rPlotW * 0.5, rPlotY0 + rPlotH, [24, 36, 48, 255], 1);
  canvas.drawText(rPlotX0 + rPlotW * 0.5 - 3, rPlotY0 + 4, 'N', C_MUTED, 1);

  // Draw trails with dim-to-bright exposure gradient
  for (let i = 1; i < projected.length; i++) {
    const a = projected[i - 1];
    const b = projected[i];
    const fade = 0.25 + 0.75 * (i / projected.length);
    const alpha = Math.round(fade * 235);

    const [bx0, by0] = mapPlan(a.bow);
    const [bx1, by1] = mapPlan(b.bow);
    const [sx0, sy0] = mapPlan(a.stern);
    const [sx1, sy1] = mapPlan(b.stern);
    const [mx0, my0] = mapPlan(a.masthead);
    const [mx1, my1] = mapPlan(b.masthead);
    const [bm0, bmy0] = mapPlan(a.boom);
    const [bm1, bmy1] = mapPlan(b.boom);

    // Cyan hull ribbons (bow + stern)
    canvas.drawLine(bx0, by0, bx1, by1, [56, 189, 248, alpha], 2);
    canvas.drawLine(sx0, sy0, sx1, sy1, [40, 140, 210, Math.round(alpha * 0.7)], 1);
    // Gold rig/sail ribbons (masthead + boom tip)
    canvas.drawLine(mx0, my0, mx1, my1, [245, 195, 70, Math.round(alpha * 0.85)], 1);
    canvas.drawLine(bm0, bmy0, bm1, bmy1, [255, 160, 40, alpha], 2);

    // Draw boat stick-frame every 12th sample
    if (i % 12 === 0 || i === projected.length - 1) {
      const [cx, cy] = mapPlan(b.center);
      const [jx, jy] = mapPlan(b.jib);
      canvas.drawLine(sx1, sy1, bx1, by1, [160, 230, 255, Math.round(alpha * 0.65)], 1);
      canvas.drawLine(cx, cy, bm1, bmy1, [255, 210, 90, Math.round(alpha * 0.75)], 1);
      canvas.drawLine(bx1, by1, jx, jy, [120, 210, 255, Math.round(alpha * 0.55)], 1);
    }

    // Bright red highlight on any anomaly/reversal
    if (b.hasAnomaly) {
      const [cx, cy] = mapPlan(b.center);
      canvas.drawCircle(cx, cy, 4.5, [255, 45, 45, 220]);
    }
  }

  canvas.drawText(
    rPlotX0,
    rPlotY0 + rPlotH + 8,
    `REVERSAL SAMPLES: ${tracker.totalReversalSamples}/${samples.length} | SCALE ${spanE.toFixed(0)}X${spanN.toFixed(0)}M`,
    tracker.totalReversalSamples > 0 ? C_RED : C_EMERALD,
    1
  );

  // --- BOTTOM ROW: 4 Time-Series Sparklines ---
  const sy = 536;
  const sw = 300;
  const sh = 250;
  const gap = 16;
  const anomMask = samples.map((s) => s.hasAnomaly);

  drawSparkline(
    canvas,
    16,
    sy,
    sw,
    sh,
    'HEAVE ALT (CYAN) VS WATER (EMERALD)',
    [
      { values: samples.map((s) => s.waterMidM), color: C_EMERALD, label: 'water' },
      { values: samples.map((s) => s.altM), color: C_CYAN, label: 'alt' },
    ],
    anomMask
  );

  drawSparkline(
    canvas,
    16 + (sw + gap),
    sy,
    sw,
    sh,
    'PITCH (CYAN) & HEEL ROLL (GOLD) DEG',
    [
      { values: samples.map((s) => s.pitchDeg), color: C_CYAN, label: 'pitch' },
      { values: samples.map((s) => s.rollDeg), color: C_GOLD, label: 'roll' },
    ],
    anomMask
  );

  drawSparkline(
    canvas,
    16 + (sw + gap) * 2,
    sy,
    sw,
    sh,
    'BOOM (GOLD) & RUDDER (CYAN) DEG',
    [
      { values: samples.map((s) => (s.boomAngleRad * 180) / Math.PI), color: C_GOLD, label: 'boom' },
      { values: samples.map((s) => (s.rudderAngleRad * 180) / Math.PI), color: C_CYAN, label: 'rudder' },
    ],
    anomMask
  );

  drawSparkline(
    canvas,
    16 + (sw + gap) * 3,
    sy,
    sw,
    sh,
    'STW KT (EMERALD) & RUDDER STALL (RED)',
    [
      { values: samples.map((s) => s.stwKnots), color: C_EMERALD, label: 'stw' },
      { values: samples.map((s) => s.rudderStall * 10), color: C_RED, label: 'stallx10' },
    ],
    anomMask
  );

  canvas.drawText(
    16,
    H - 20,
    `ANOMALY BREAKDOWN: ${Object.entries(tracker.anomalyCountsByKind).map(([k, v]) => `${k}=${v}`).join('  ') || 'NONE (CLEAN 6-DOF MOTION)'}`,
    tracker.totalReversalSamples === 0 ? C_EMERALD : C_GOLD,
    1
  );

  writeFileSync(outFile, canvas.encodePng());
}

function runYachtScenario(outDir: string): ScenarioSummary {
  const sim = new SeaSimulation({
    windSpeedKnots: 20,
    windFromDeg: 245,
    localizedWeather: false,
    dynamicWeather: false,
    timeScale: 1,
  });
  const gdansk = BALTIC_PRESETS[0];
  sim.teleportToLatLon(gdansk.lat, gdansk.lon);
  sim.setBoatClass('light-racer');
  sim.yacht.controls.autoTrim = true;
  sim.yacht.controls.autopilot = 'off';

  // Let yacht settle onto waves for 2s
  for (let i = 0; i < 40; i++) sim.step(0.05);

  const tracker = new MotionReversalTracker(600, 1.2);
  const dt = 0.05;
  const totalSteps = 440; // 22 seconds

  for (let i = 0; i < totalSteps; i++) {
    const t = i * dt;
    // Scripted sailing maneuver: 7s steady reach -> 6s smooth starboard turn/tack -> 9s broad reach
    if (t >= 7.0 && t < 13.0) {
      sim.yacht.controls.rudderInput = 0.55;
    } else if (t >= 13.0 && t < 14.5) {
      sim.yacht.controls.rudderInput = -0.15;
    } else {
      sim.yacht.controls.rudderInput = 0.0;
    }

    sim.step(dt);
    tracker.sample(sim);
  }

  const samples = tracker.yachtHistory;
  const maxDesync = samples.reduce((m, s) => Math.max(m, Math.abs(s.waterDesyncM)), 0);
  const maxHeel = samples.reduce((m, s) => Math.max(m, Math.abs(s.rollDeg)), 0);
  const maxStw = samples.reduce((m, s) => Math.max(m, s.stwKnots), 0);
  const reversalFrac = tracker.totalReversalSamples / Math.max(1, samples.length);
  const passed = reversalFrac < 0.08 && maxDesync < 2.2;

  const imageFile = '02-yacht-6dof-skeleton.png';
  renderYachtDiagnosticSheet(
    samples,
    tracker,
    '02 YACHT 6-DOF SKELETON & REVERSAL TRACE (LIGHT RACER)',
    '22S MANEUVER: STEADY REACH -> TACK/TURN -> BROAD REACH IN 20 KT BREEZE (AUTO-TRIM)',
    join(outDir, imageFile),
    passed
  );

  return {
    id: 'yacht',
    title: '6-DOF Yacht Sailing & Tacking Skeleton Trace',
    imageFile,
    passed,
    metrics: {
      samples: samples.length,
      maxStwKnots: Number(maxStw.toFixed(2)),
      maxHeelDeg: Number(maxHeel.toFixed(1)),
      maxWaterDesyncM: Number(maxDesync.toFixed(3)),
      reversalSamples: tracker.totalReversalSamples,
      reversalPct: Number((reversalFrac * 100).toFixed(2)),
    },
    anomalies: { ...tracker.anomalyCountsByKind },
  };
}

// ============================================================================
// Scenario 3: Wind, Cyclone & Cloud-Deck Lagrangian Streakline Diagnostic
// ============================================================================
function renderWindCloudSheet(flow: WindCloudFlowResult, outFile: string): void {
  const W = 1280;
  const H = 720;
  const canvas = new RasterCanvas(W, H, C_BG);

  drawHeader(
    canvas,
    '03 WIND & CLOUD-DECK ADVECTION STREAKLINES (CYCLONE FRONT)',
    `PATCH ${flow.patchSpanKm} KM | 10M SURFACE (${flow.meanSurfaceSpeedKt.toFixed(1)} KT) VS 220M CLOUDS (${flow.meanCloudSpeedKt.toFixed(1)} KT) | SHEAR ${flow.meanVerticalShearDeg.toFixed(1)} DEG`,
    flow.passed
  );

  const drawPatch = (x0: number, y0: number, w: number, h: number, mode: 'clouds' | 'streaks', title: string) => {
    canvas.fillRect(x0, y0, w, h, C_PANEL);
    canvas.strokeRect(x0, y0, w, h, C_BORDER);
    canvas.drawText(x0 + 8, y0 + 8, title, C_TEXT, 1);

    const px0 = x0 + 10;
    const py0 = y0 + 24;
    const pw = w - 20;
    const ph = h - 48;

    // Background weather heatmap
    const n = flow.gridN;
    for (let py = 0; py < ph; py++) {
      const iy = Math.min(n - 1, Math.floor((py / ph) * n));
      for (let px = 0; px < pw; px++) {
        const ix = Math.min(n - 1, Math.floor((px / pw) * n));
        const idx = iy * n + ix;
        const c = flow.cloudGrid[idx];
        const pr = flow.precipGrid[idx];
        if (mode === 'clouds') {
          const r = Math.round(14 + c * 155 + pr * 30);
          const g = Math.round(24 + c * 165 + pr * 60);
          const b = Math.round(42 + c * 175 + pr * 95);
          canvas.blendPixel(px0 + px, py0 + py, clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255), 255);
        } else {
          // Dimmed weather backdrop so streaklines & reversals pop
          const v = Math.round(12 + c * 32);
          canvas.blendPixel(px0 + px, py0 + py, v, v + 6, v + 14, 255);
        }
      }
    }

    // Draw Lagrangian wind streaklines (dim tail -> bright head!)
    for (const s of flow.streaks) {
      if (mode === 'clouds' && s.layer !== 'cloud-220m') continue;
      const pts = s.points;
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1];
        const b = pts[i];
        const xA = px0 + a.xNorm * pw;
        const yA = py0 + a.yNorm * ph;
        const xB = px0 + b.xNorm * pw;
        const yB = py0 + b.yNorm * ph;

        const frac = i / Math.max(1, pts.length - 1);
        const alpha = Math.round((0.18 + 0.82 * frac) * 255);

        let col: RGBA;
        if (b.isReversal) {
          col = [255, 45, 45, 255];
        } else if (s.layer === 'surface-10m') {
          col = [56, 189, 248, alpha];
        } else {
          col = [250, 185, 55, alpha];
        }
        canvas.drawLine(xA, yA, xB, yB, col, frac > 0.7 ? 2 : 1);

        if (b.isReversal) {
          canvas.drawCircle(xB, yB, 4, C_RED);
        }
      }
      // Bright dot at streak head to indicate flow direction
      if (pts.length > 0) {
        const head = pts[pts.length - 1];
        const hx = px0 + head.xNorm * pw;
        const hy = py0 + head.yNorm * ph;
        canvas.drawCircle(hx, hy, 2.2, s.layer === 'surface-10m' ? [180, 240, 255, 255] : [255, 235, 160, 255]);
      }
    }

    canvas.strokeRect(px0, py0, pw, ph, [48, 72, 95, 255]);
    const foot =
      mode === 'clouds'
        ? 'WHITE=CLOUD DECK   BLUE-TINT=RAIN   GOLD=220M CLOUD-ALTITUDE ADVECTION TRAILS'
        : `CYAN=10M SURFACE WIND   GOLD=220M CLOUD DECK   RED=SHARP REVERSAL (>55 DEG): ${flow.reversalCount}`;
    canvas.drawText(px0, py0 + ph + 8, foot, C_MUTED, 1);
  };

  drawPatch(16, 60, 616, 628, 'clouds', 'CLOUD COVER & PRECIPITATION + 220M ADVECTION LONG EXPOSURE');
  drawPatch(648, 60, 616, 628, 'streaks', 'DUAL-LAYER WIND STREAKLINES (10M VS 220M) + REVERSAL CHECK');

  writeFileSync(outFile, canvas.encodePng());
}

function runWindCloudScenario(outDir: string): ScenarioSummary {
  const sim = new SeaSimulation({
    windSpeedKnots: 24,
    windFromDeg: 240,
    localizedWeather: true,
    dynamicWeather: true,
    timeScale: 1,
  });
  const gdansk = BALTIC_PRESETS[0];
  sim.teleportToLatLon(gdansk.lat, gdansk.lon);
  sim.spawnStormHere(0.95);
  for (let i = 0; i < 10; i++) sim.step(0.1);

  const flow = analyzeWindCloudFlow(sim, sim.focusDir, 360, 8, 22, 240);
  const imageFile = '03-wind-cloud-flow.png';
  renderWindCloudSheet(flow, join(outDir, imageFile));

  return {
    id: 'wind-clouds',
    title: 'Wind, Cyclone & Cloud-Deck Advection Streaklines',
    imageFile,
    passed: flow.passed,
    metrics: {
      meanSurfaceSpeedKt: Number(flow.meanSurfaceSpeedKt.toFixed(2)),
      meanCloudSpeedKt: Number(flow.meanCloudSpeedKt.toFixed(2)),
      meanVerticalShearDeg: Number(flow.meanVerticalShearDeg.toFixed(2)),
      streakCount: flow.streaks.length,
      reversalCount: flow.reversalCount,
    },
    anomalies: {
      'flow-reversal': flow.reversalCount,
      'nan-samples': flow.nanCount,
    },
  };
}

// ============================================================================
// Scenario 4: Storm 38kt + Cross-Sea Shift Stress Test (Waves + Heavy Cruiser)
// ============================================================================
function runStormCrossSeaScenario(outDir: string): ScenarioSummary {
  const sim = new SeaSimulation({
    windSpeedKnots: 38,
    windFromDeg: 250,
    localizedWeather: false,
    dynamicWeather: false,
    timeScale: 1,
  });
  const gdansk = BALTIC_PRESETS[0];
  sim.teleportToLatLon(gdansk.lat, gdansk.lon);
  sim.setBoatClass('heavy-cruiser');
  sim.yacht.controls.autoTrim = true;
  sim.yacht.controls.mainReef = 2; // Storm reefed!

  for (let i = 0; i < 40; i++) sim.step(0.05);

  // Trigger sudden 70-deg wind shift -> true crossing sea!
  sim.triggerCrossSea();

  const tracker = new MotionReversalTracker(600, 1.2);
  const dt = 0.05;
  for (let i = 0; i < 360; i++) {
    sim.step(dt);
    tracker.sample(sim);
  }

  const samples = tracker.yachtHistory;
  const maxDesync = samples.reduce((m, s) => Math.max(m, Math.abs(s.waterDesyncM)), 0);
  const maxHeel = samples.reduce((m, s) => Math.max(m, Math.abs(s.rollDeg)), 0);
  const reversalFrac = tracker.totalReversalSamples / Math.max(1, samples.length);
  const passed = reversalFrac < 0.14 && maxDesync < 3.0;

  const imageFile = '04-storm-cross-sea.png';
  renderYachtDiagnosticSheet(
    samples,
    tracker,
    '04 STORM 38 KT + CROSS-SEA STRESS TEST (HEAVY CRUISER REEF 2)',
    'POST-SHIFT CROSSING SWELL + 18S HEAVY-WEATHER 6-DOF STABILITY & REVERSAL TRACE',
    join(outDir, imageFile),
    passed
  );

  return {
    id: 'storm-cross-sea',
    title: 'Storm 38 kt + Cross-Sea Heavy Cruiser Stability',
    imageFile,
    passed,
    metrics: {
      samples: samples.length,
      maxHeelDeg: Number(maxHeel.toFixed(1)),
      maxWaterDesyncM: Number(maxDesync.toFixed(3)),
      reversalSamples: tracker.totalReversalSamples,
      reversalPct: Number((reversalFrac * 100).toFixed(2)),
    },
    anomalies: { ...tracker.anomalyCountsByKind },
  };
}

export function runDiagnosticSuite(options?: { outDir?: string; filter?: string }): DiagnosticReport {
  const outDir = options?.outDir || join(process.cwd(), 'diagnostics-out');
  const filter = options?.filter?.toLowerCase().trim() || '';
  mkdirSync(outDir, { recursive: true });

  const runners: Array<{ id: string; fn: () => ScenarioSummary }> = [
    { id: 'waves', fn: () => runWavesScenario(outDir) },
    { id: 'yacht', fn: () => runYachtScenario(outDir) },
    { id: 'wind-clouds', fn: () => runWindCloudScenario(outDir) },
    { id: 'storm-cross-sea', fn: () => runStormCrossSeaScenario(outDir) },
  ];

  const selected = filter ? runners.filter((r) => r.id.includes(filter)) : runners;
  const scenarios: ScenarioSummary[] = [];

  for (const r of selected) {
    const t0 = performance.now();
    const res = r.fn();
    const elapsedMs = Math.round(performance.now() - t0);
    res.metrics.elapsedMs = elapsedMs;
    scenarios.push(res);
  }

  const report: DiagnosticReport = {
    generatedAt: new Date().toISOString(),
    allPassed: scenarios.every((s) => s.passed),
    scenarios,
  };

  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  return report;
}
