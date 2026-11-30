import { SeaSimulation } from '../sim/seaSimulation';
import { BALTIC_PRESETS } from '../sim/balticGeography';
import { clamp } from '../sim/noise';
import { dirToEquirectUV, dot3, equirectUVToDir, latLonToDir } from '../sim/planetMath';

export type GlobeMapLayer = 'radar' | 'sst' | 'pwat' | 'swell';

interface MapWindParticle {
  u: number;
  v: number;
  age: number;
  maxAge: number;
}

/**
 * Interactive Equirectangular Miniature Planet Weather, Thermal & Swell Chart:
 * - 'radar' mode: Live localized cloud & rain radar + Cold/Warm Fronts + L/H centers
 * - 'sst'   mode: Live Sea Surface Temperature (SST) heatmap + cold Ekman coastal upwelling & Sea-Fog banks!
 * - 'swell' mode: Live 64x32 Spherical Groundswell Energy propagation map + island wave shadows!
 */
export class BalticChartView {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private sim: SeaSimulation;
  private baseMapCanvas: HTMLCanvasElement;
  private wxCanvas: HTMLCanvasElement;
  private wxCtx: CanvasRenderingContext2D;
  private wxImgData: ImageData;
  private swellCanvas: HTMLCanvasElement;
  private swellCtx: CanvasRenderingContext2D;
  private swellImgData: ImageData;
  private moistureCanvas: HTMLCanvasElement;
  private moistureCtx: CanvasRenderingContext2D;
  private moistureImgData: ImageData;
  private lastWxVersion = -1;
  private lastThermalVersion = -1;
  private lastSwellVersion = -1;
  private lastMoistureVersion = -1;
  private particles: MapWindParticle[] = [];
  private onTeleportDir: (lat: number, lon: number) => void;

  public activeLayer: GlobeMapLayer = 'radar';

  constructor(
    canvas: HTMLCanvasElement,
    sim: SeaSimulation,
    onTeleportDir: (lat: number, lon: number) => void
  ) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
    this.sim = sim;
    this.onTeleportDir = onTeleportDir;

    this.baseMapCanvas = this.prerenderBaseMap();

    this.wxCanvas = document.createElement('canvas');
    this.wxCanvas.width = sim.pressure.texWidth;
    this.wxCanvas.height = sim.pressure.texHeight;
    this.wxCtx = this.wxCanvas.getContext('2d')!;
    this.wxImgData = this.wxCtx.createImageData(sim.pressure.texWidth, sim.pressure.texHeight);

    this.swellCanvas = document.createElement('canvas');
    this.swellCanvas.width = sim.swellGrid.width;
    this.swellCanvas.height = sim.swellGrid.height;
    this.swellCtx = this.swellCanvas.getContext('2d')!;
    this.swellImgData = this.swellCtx.createImageData(sim.swellGrid.width, sim.swellGrid.height);

    this.moistureCanvas = document.createElement('canvas');
    this.moistureCanvas.width = sim.moisture.width;
    this.moistureCanvas.height = sim.moisture.height;
    this.moistureCtx = this.moistureCanvas.getContext('2d')!;
    this.moistureImgData = this.moistureCtx.createImageData(sim.moisture.width, sim.moisture.height);

    for (let i = 0; i < 110; i++) {
      this.particles.push({
        u: Math.random(),
        v: 0.1 + Math.random() * 0.8,
        age: Math.random() * 60,
        maxAge: 35 + Math.random() * 55,
      });
    }

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const u = clamp((e.clientX - rect.left) / rect.width, 0.01, 0.99);
      const v = clamp((e.clientY - rect.top) / rect.height, 0.05, 0.95);
      const lon = (u - 0.5) * 360;
      const lat = (0.5 - v) * 180;
      this.onTeleportDir(lat, lon);
    });
  }

  public setLayer(layer: GlobeMapLayer): void {
    this.activeLayer = layer;
    this.lastWxVersion = -1;
    this.lastThermalVersion = -1;
    this.lastSwellVersion = -1;
    this.lastMoistureVersion = -1;
  }

  private prerenderBaseMap(): HTMLCanvasElement {
    const geo = this.sim.geography;
    const off = document.createElement('canvas');
    off.width = geo.width;
    off.height = geo.height;
    const octx = off.getContext('2d')!;
    const img = octx.createImageData(geo.width, geo.height);
    const data = img.data;

    for (let iy = 0; iy < geo.height; iy++) {
      const v = iy / (geo.height - 1);
      const absLat = Math.abs(90 - v * 180);
      for (let ix = 0; ix < geo.width; ix++) {
        const idx = iy * geo.width + ix;
        const elev = geo.elevationGrid[idx];
        const sdf = geo.sdfGrid[idx];
        const p = idx * 4;

        if (sdf >= 0) {
          const rim = Math.exp(-sdf / 24);
          const h = clamp(elev / 130, 0, 1);
          const polar = absLat > 74 ? 1 : 0;
          data[p + 0] = Math.round(polar ? 165 + rim * 40 : 28 + h * 26 + rim * 42);
          data[p + 1] = Math.round(polar ? 178 + rim * 40 : 48 + h * 30 + rim * 52);
          data[p + 2] = Math.round(polar ? 195 + rim * 30 : 40 + h * 18 + rim * 42);
          data[p + 3] = 255;
        } else {
          const depth = Math.max(0, -elev);
          const t1 = clamp(depth / 75, 0, 1);
          const t2 = clamp((depth - 75) / 180, 0, 1);
          data[p + 0] = Math.round(clamp(18 * (1 - t1) + 7 * t1 - 3 * t2, 4, 255));
          data[p + 1] = Math.round(clamp(76 * (1 - t1) + 34 * t1 - 14 * t2, 14, 255));
          data[p + 2] = Math.round(clamp(98 * (1 - t1) + 66 * t1 - 18 * t2, 28, 255));
          data[p + 3] = 255;
        }
      }
    }
    octx.putImageData(img, 0, 0);

    octx.strokeStyle = 'rgba(130, 195, 235, 0.13)';
    octx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      const x = (i / 6) * geo.width;
      octx.beginPath();
      octx.moveTo(x, 0);
      octx.lineTo(x, geo.height);
      octx.stroke();
    }
    for (let i = 1; i < 4; i++) {
      const y = (i / 4) * geo.height;
      octx.beginPath();
      octx.moveTo(0, y);
      octx.lineTo(geo.width, y);
      octx.stroke();
    }

    return off;
  }

  private refreshWeatherRadar(): void {
    const p = this.sim.pressure;
    const th = this.sim.temperature;
    if (p.weatherTexVersion === this.lastWxVersion && th.thermalTexVersion === this.lastThermalVersion) return;
    this.lastWxVersion = p.weatherTexVersion;
    this.lastThermalVersion = th.thermalTexVersion;

    const src = p.weatherData;
    const thSrc = th.thermalData;
    const dst = this.wxImgData.data;
    const count = p.texWidth * p.texHeight;

    for (let i = 0; i < count; i++) {
      const b = i * 4;
      const cov = src[b + 0] / 255;
      const precip = src[b + 2] / 255;
      const seaFog = thSrc[b + 2] / 255;

      if (cov < 0.16 && precip < 0.08 && seaFog < 0.15) {
        dst[b + 3] = 0;
        continue;
      }

      const cloudA = clamp((cov - 0.14) * 0.54, 0, 0.50);
      const rainA = clamp(precip * 0.72, 0, 0.68);
      const fogA = clamp((seaFog - 0.12) * 0.78, 0, 0.62);
      const alpha = Math.max(Math.max(cloudA, rainA), fogA);

      let r = 228, g = 240, bl = 252;
      if (fogA > cloudA && fogA > rainA) {
        // Luminous sea-foam mint-silver highlight for coastal Advection Sea-Fog Banks!
        r = 165;
        g = 243;
        bl = 232;
      } else if (precip > 0.25) {
        const pt = clamp((precip - 0.25) / 0.65, 0, 1);
        r = Math.round(228 * (1 - pt) + 56 * pt);
        g = Math.round(240 * (1 - pt) + 189 * pt);
        bl = Math.round(252 * (1 - pt) + 248 * pt);
        if (precip > 0.68) {
          const heavy = clamp((precip - 0.68) / 0.30, 0, 1);
          r = Math.round(r * (1 - heavy) + 245 * heavy);
          g = Math.round(g * (1 - heavy) + 158 * heavy);
          bl = Math.round(bl * (1 - heavy) + 11 * heavy);
        }
      }

      dst[b + 0] = r;
      dst[b + 1] = g;
      dst[b + 2] = bl;
      dst[b + 3] = Math.round(alpha * 255);
    }

    this.wxCtx.putImageData(this.wxImgData, 0, 0);
  }

  private refreshSstOverlay(): void {
    const th = this.sim.temperature;
    if (th.thermalTexVersion === this.lastThermalVersion) return;
    this.lastThermalVersion = th.thermalTexVersion;

    const src = th.thermalData;
    const dst = this.wxImgData.data;
    const W = th.texWidth;
    const H = th.texHeight;

    for (let iy = 0; iy < H; iy++) {
      const v = (iy + 0.5) / H;
      for (let ix = 0; ix < W; ix++) {
        const u = (ix + 0.5) / W;
        const idx = iy * W + ix;
        const b = idx * 4;
        const dir = equirectUVToDir(u, v);
        if (this.sim.geography.sampleDir(dir).isLand) {
          dst[b + 3] = 0;
          continue;
        }
        const sstNorm = src[b + 0] / 255; // ~0 = -2°C, 0.5 = 15°C, 0.85 = 27°C
        const seaFog = src[b + 2] / 255;

        // Crisp scientific SST palette: icy violet-blue -> cyan upwelling -> emerald -> warm gold -> coral!
        let r = 20, g = 60, bl = 175;
        if (sstNorm < 0.35) {
          const t = sstNorm / 0.35;
          r = Math.round(25 + t * 15);
          g = Math.round(65 + t * 130);
          bl = Math.round(185 + t * 50);
        } else if (sstNorm < 0.62) {
          const t = (sstNorm - 0.35) / 0.27;
          r = Math.round(40 + t * 145);
          g = Math.round(195 + t * 25);
          bl = Math.round(235 - t * 145);
        } else {
          const t = clamp((sstNorm - 0.62) / 0.30, 0, 1);
          r = Math.round(185 + t * 65);
          g = Math.round(220 - t * 125);
          bl = Math.round(90 - t * 50);
        }
        // Highlight dense marine advection fog banks with luminous frost-white tint
        if (seaFog > 0.22) {
          const f = clamp((seaFog - 0.22) * 1.15, 0, 0.78);
          r = Math.round(r * (1 - f) + 235 * f);
          g = Math.round(g * (1 - f) + 250 * f);
          bl = Math.round(bl * (1 - f) + 255 * f);
        }

        dst[b + 0] = r;
        dst[b + 1] = g;
        dst[b + 2] = bl;
        dst[b + 3] = 155;
      }
    }

    this.wxCtx.putImageData(this.wxImgData, 0, 0);
  }

  private refreshSwellOverlay(): void {
    const sg = this.sim.swellGrid;
    if (sg.swellMapVersion === this.lastSwellVersion) return;
    this.lastSwellVersion = sg.swellMapVersion;

    const src = sg.swellHeightMap;
    const dst = this.swellImgData.data;
    const count = sg.width * sg.height;

    for (let i = 0; i < count; i++) {
      const b = i * 4;
      const s = src[i] / 255;
      if (s < 0.04) {
        dst[b + 3] = 0;
        continue;
      }
      // Deep indigo -> electric turquoise -> amber/magenta high groundswell!
      const r = Math.round(clamp(s * 260, 15, 255));
      const g = Math.round(clamp(120 + Math.sin(s * Math.PI) * 125, 40, 245));
      const bl = Math.round(clamp(245 - s * 140, 70, 255));
      dst[b + 0] = r;
      dst[b + 1] = g;
      dst[b + 2] = bl;
      dst[b + 3] = Math.round(clamp(s * 0.92, 0.12, 0.78) * 255);
    }

    this.swellCtx.putImageData(this.swellImgData, 0, 0);
  }

  private refreshMoistureOverlay(): void {
    const mf = this.sim.moisture;
    if (mf.moistureVersion === this.lastMoistureVersion) return;
    this.lastMoistureVersion = mf.moistureVersion;

    const src = mf.moistureData;
    const dst = this.moistureImgData.data;
    const count = mf.width * mf.height;

    for (let i = 0; i < count; i++) {
      const b = i * 4;
      const pwatNorm = src[b + 0] / 255; // pwatMm / 68
      const conv = (src[b + 1] / 255) * 2.0 - 1.0; // [-1..+1]
      const rain24 = src[b + 2] / 255; // rainAccumMm / 100

      if (pwatNorm < 0.16 && rain24 < 0.05) {
        dst[b + 3] = 0;
        continue;
      }

      // Base atmospheric PWAT moisture palette: deep slate-blue -> humid teal -> bright cyan Atmospheric River
      const p = clamp((pwatNorm - 0.14) / 0.78, 0, 1);
      let r = Math.round(16 + p * 22);
      let g = Math.round(78 + p * 145);
      let bl = Math.round(145 + p * 105);
      let alpha = clamp(0.14 + p * 0.52, 0, 0.68);

      // Highlight active Moisture Convergence / Atmospheric Rivers with luminous aqua-white glow
      if (conv > 0.12 && pwatNorm > 0.36) {
        const ar = clamp((conv - 0.12) * 1.45 * pwatNorm, 0, 0.85);
        r = Math.round(r * (1 - ar) + 125 * ar);
        g = Math.round(g * (1 - ar) + 245 * ar);
        bl = Math.round(bl * (1 - ar) + 255 * ar);
        alpha = Math.max(alpha, 0.35 + ar * 0.45);
      }

      // Overlay 24h Cumulative Heavy Rainfall Accumulation in vibrant violet -> warm amber-gold!
      if (rain24 > 0.10) {
        const rf = clamp((rain24 - 0.10) / 0.72, 0, 1);
        const rr = rf < 0.55 ? 192 : 251;
        const rg = rf < 0.55 ? 92 : 191;
        const rb = rf < 0.55 ? 246 : 36;
        const mix = clamp(rf * 0.92, 0.25, 0.92);
        r = Math.round(r * (1 - mix) + rr * mix);
        g = Math.round(g * (1 - mix) + rg * mix);
        bl = Math.round(bl * (1 - mix) + rb * mix);
        alpha = Math.max(alpha, 0.42 + rf * 0.44);
      }

      dst[b + 0] = r;
      dst[b + 1] = g;
      dst[b + 2] = bl;
      dst[b + 3] = Math.round(alpha * 255);
    }

    this.moistureCtx.putImageData(this.moistureImgData, 0, 0);
  }

  private drawTropicalSpiralGlyph(
    ctx: CanvasRenderingContext2D,
    cx: number,
    cy: number,
    dpr: number,
    nhSpin: boolean,
    stageLabel: string
  ): void {
    const spin = nhSpin ? -1 : 1;
    const r = 4.6 * dpr;

    ctx.save();
    ctx.strokeStyle = 'rgba(244, 114, 182, 0.95)';
    ctx.lineWidth = 1.65 * dpr;
    ctx.lineCap = 'round';

    // Calm eye ring
    ctx.beginPath();
    ctx.arc(cx, cy, r * 0.62, 0, Math.PI * 2);
    ctx.stroke();

    // Two sweeping hurricane spiral arms
    for (let arm = 0; arm < 2; arm++) {
      const baseAng = arm * Math.PI + 0.4;
      ctx.beginPath();
      for (let k = 0; k <= 8; k++) {
        const t = k / 8;
        const ang = baseAng + spin * t * 1.65;
        const rad = r * (0.62 + t * 1.45);
        const px = cx + Math.cos(ang) * rad;
        const py = cy + Math.sin(ang) * rad;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Compact category badge (e.g. 'C3' or 'TS' or 'TD')
    const catMatch = stageLabel.match(/Cat\s*(\d)/i);
    const shortTag = catMatch
      ? `C${catMatch[1]}`
      : stageLabel.includes('Storm')
        ? 'TS'
        : 'TD';
    ctx.font = `800 ${Math.round(7.4 * dpr)}px JetBrains Mono, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#f472b6';
    ctx.fillText(shortTag, cx, cy + r * 1.65);
    ctx.restore();
  }

  private drawFrontPolyline(
    ctx: CanvasRenderingContext2D,
    pts: Array<{ lat: number; lon: number }>,
    w: number,
    h: number,
    dpr: number,
    kind: 'cold' | 'warm' | 'occluded'
  ): void {
    if (pts.length < 2) return;
    ctx.strokeStyle =
      kind === 'cold'
        ? 'rgba(56, 189, 248, 0.85)'
        : kind === 'occluded'
        ? 'rgba(192, 132, 252, 0.90)'
        : 'rgba(248, 113, 113, 0.78)';
    ctx.fillStyle =
      kind === 'cold'
        ? 'rgba(56, 189, 248, 0.90)'
        : kind === 'occluded'
        ? 'rgba(192, 132, 252, 0.92)'
        : 'rgba(248, 113, 113, 0.85)';
    ctx.lineWidth = 1.45 * dpr;

    const screenPts = pts.map((pt) => ({
      x: (pt.lon / 360 + 0.5) * w,
      y: (0.5 - pt.lat / 180) * h,
    }));

    ctx.beginPath();
    for (let i = 0; i < screenPts.length; i++) {
      const curr = screenPts[i];
      if (i === 0 || Math.abs(curr.x - screenPts[i - 1].x) > w * 0.35) {
        ctx.moveTo(curr.x, curr.y);
      } else {
        ctx.lineTo(curr.x, curr.y);
      }
    }
    ctx.stroke();

    for (let i = 1; i < screenPts.length - 1; i += 2) {
      const a = screenPts[i - 1];
      const b = screenPts[i];
      if (Math.abs(b.x - a.x) > w * 0.35) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy) + 1e-4;
      const tx = dx / len;
      const ty = dy / len;
      const nx = -ty;
      const ny = tx;
      const sz = 2.6 * dpr;

      const drawTri = kind === 'cold' || (kind === 'occluded' && i % 4 === 1);
      if (drawTri) {
        ctx.beginPath();
        ctx.moveTo(b.x - tx * sz, b.y - ty * sz);
        ctx.lineTo(b.x + tx * sz, b.y + ty * sz);
        ctx.lineTo(b.x + nx * sz * 1.45, b.y + ny * sz * 1.45);
        ctx.closePath();
        ctx.fill();
      } else {
        const ang = Math.atan2(ty, tx);
        ctx.beginPath();
        ctx.arc(b.x, b.y, sz * 0.85, ang, ang + Math.PI);
        ctx.fill();
      }
    }
  }

  public render(dt: number, cameraHeadingDeg: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width * dpr));
    const h = Math.max(80, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(this.baseMapCanvas, 0, 0, w, h);

    // Draw selected planetary layer: Radar (Clouds/Rain/Fog), SST + Upwelling Fog, PWAT + 24h Rain, or 64x32 Swell Grid!
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    if (this.activeLayer === 'radar') {
      this.refreshWeatherRadar();
      ctx.drawImage(this.wxCanvas, 0, 0, w, h);
    } else if (this.activeLayer === 'sst') {
      this.refreshSstOverlay();
      ctx.drawImage(this.wxCanvas, 0, 0, w, h);
    } else if (this.activeLayer === 'pwat') {
      this.refreshMoistureOverlay();
      ctx.drawImage(this.moistureCanvas, 0, 0, w, h);
    } else {
      this.refreshSwellOverlay();
      ctx.drawImage(this.swellCanvas, 0, 0, w, h);
    }
    ctx.restore();

    // Real 24h Day/Night Terminator Overlay
    const atmo = this.sim.getAtmosphere();
    const cols = 36;
    const rows = 18;
    const cw = w / cols;
    const ch = h / rows;
    for (let r = 0; r < rows; r++) {
      const v = (r + 0.5) / rows;
      for (let c = 0; c < cols; c++) {
        const u = (c + 0.5) / cols;
        const dir = equirectUVToDir(u, v);
        const sunDot = dot3(dir, atmo.sunDir);
        if (sunDot < 0.06) {
          const nightA = clamp((0.06 - sunDot) * 2.0, 0, 0.44);
          ctx.fillStyle = `rgba(3, 8, 20, ${nightA.toFixed(2)})`;
          ctx.fillRect(c * cw, r * ch, cw + 1, ch + 1);
        }
      }
    }

    // Animated planetary wind streamlines (cleanly paused at 0x and accelerated with timeScale!)
    const mapTimeMul = this.sim.config.timeScale <= 0 ? 0 : clamp(Math.pow(this.sim.config.timeScale, 0.35), 1, 6);
    const stepDt = Math.min(dt, 0.05) * mapTimeMul;
    ctx.lineCap = 'round';
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      const dir = equirectUVToDir(p.u, p.v);
      const wind = this.sim.sampleWindAtDir(dir, 10.0);

      const x0 = p.u * w;
      const y0 = p.v * h;
      p.u = (p.u + wind.vx * 0.0022 * stepDt + 1) % 1;
      p.v = clamp(p.v + wind.vz * 0.0022 * stepDt, 0.04, 0.96);
      p.age += 1;

      if (p.age > p.maxAge) {
        p.u = Math.random();
        p.v = 0.08 + Math.random() * 0.84;
        p.age = 0;
        continue;
      }

      const x1 = p.u * w;
      const y1 = p.v * h;
      if (Math.abs(x1 - x0) > w * 0.3) continue;
      const fade = Math.sin((p.age / p.maxAge) * Math.PI);
      const speedNorm = clamp(wind.speedKnots / 36, 0, 1);

      ctx.strokeStyle =
        speedNorm > 0.62
          ? `rgba(251, 191, 36, ${(0.62 * fade).toFixed(2)})`
          : `rgba(125, 211, 252, ${(0.52 * fade).toFixed(2)})`;
      ctx.lineWidth = (0.95 + speedNorm * 0.7) * dpr;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1 + (x1 - x0) * 2.5, y1 + (y1 - y0) * 2.5);
      ctx.stroke();
    }

    // Meteorological Cold/Warm/Occluded Fronts, Tropical Cyclone Spirals, Discrete Convective Cells & Pressure Centers
    if (this.sim.config.localizedWeather && (this.activeLayer === 'radar' || this.activeLayer === 'pwat')) {
      for (const c of this.sim.pressure.centers) {
        const uv = dirToEquirectUV(c.dir);
        const cx = uv.u * w;
        const cy = uv.v * h;

        if (c.kind === 'tropical') {
          // Warm-core Hurricane / Typhoon spiral glyph + eyewall halo (NO cold/warm fronts!)
          ctx.strokeStyle = 'rgba(244, 114, 182, 0.36)';
          ctx.lineWidth = 1.0 * dpr;
          ctx.setLineDash([2.5 * dpr, 2.5 * dpr]);
          ctx.beginPath();
          ctx.arc(cx, cy, 11 * dpr, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
          this.drawTropicalSpiralGlyph(ctx, cx, cy, dpr, c.lat >= 0, c.stageLabel);
          continue;
        }

        if (c.type === 'L' && this.activeLayer === 'radar') {
          const fronts = this.sim.pressure.getFrontPolylines(c);
          this.drawFrontPolyline(ctx, fronts.occluded, w, h, dpr, 'occluded');
          this.drawFrontPolyline(ctx, fronts.cold, w, h, dpr, 'cold');
          this.drawFrontPolyline(ctx, fronts.warm, w, h, dpr, 'warm');
        }

        const isLow = c.type === 'L';
        ctx.strokeStyle = isLow ? 'rgba(248, 113, 113, 0.36)' : 'rgba(56, 189, 248, 0.30)';
        ctx.lineWidth = 1.0 * dpr;
        ctx.setLineDash([3 * dpr, 3 * dpr]);
        ctx.beginPath();
        ctx.arc(cx, cy, 14 * dpr, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = `800 ${Math.round(9.5 * dpr)}px JetBrains Mono, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = isLow ? '#f87171' : '#38bdf8';
        ctx.fillText(c.type, cx, cy);
      }
      ctx.textBaseline = 'alphabetic';

      // Active Discrete 35-65 min Convective Thunderstorm Cells on Radar Map
      if (this.activeLayer === 'radar') {
        for (const cell of this.sim.convectiveCells.cells) {
          if (cell.liveIntensity < 0.14) continue;
          const uv = dirToEquirectUV(cell.dir);
          const x = uv.u * w;
          const y = uv.v * h;
          const isMature = cell.stage === 'mature';
          const rDot = (isMature ? 2.6 : 1.8) * dpr * (0.7 + 0.4 * cell.liveIntensity);
          ctx.fillStyle = isMature
            ? `rgba(251, 146, 60, ${(0.55 + 0.4 * cell.liveIntensity).toFixed(2)})`
            : cell.stage === 'developing'
              ? `rgba(125, 211, 252, ${(0.45 + 0.35 * cell.liveIntensity).toFixed(2)})`
              : `rgba(196, 181, 253, ${(0.32 + 0.25 * cell.liveIntensity).toFixed(2)})`;
          ctx.beginPath();
          ctx.arc(x, y, rDot, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Live Thunderstorm Lightning Strike Flashes on Radar Map!
      for (const bolt of this.sim.lightning.activeBolts) {
        const liveI = this.sim.lightning.getBoltLiveIntensity(bolt);
        if (liveI < 0.1) continue;
        const uv = dirToEquirectUV(bolt.dir);
        const lx = uv.u * w;
        const ly = uv.v * h;
        ctx.fillStyle = `rgba(254, 240, 138, ${clamp(liveI, 0.2, 1.0).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(lx, ly, (2.2 + liveI * 2.4) * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Iconic World City & Landmark Markers on the Miniature Earth Map
    ctx.font = `700 ${Math.round(7.4 * dpr)}px Inter, sans-serif`;
    ctx.textAlign = 'center';
    for (const preset of BALTIC_PRESETS) {
      const uv = dirToEquirectUV(latLonToDir(preset.lat, preset.lon));
      ctx.fillStyle = '#fbbf24';
      ctx.strokeStyle = 'rgba(8, 18, 30, 0.85)';
      ctx.lineWidth = 1.0 * dpr;
      ctx.beginPath();
      ctx.arc(uv.u * w, uv.v * h, 2.4 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    for (const pin of this.sim.probes) {
      const uv = dirToEquirectUV(pin.dir);
      ctx.fillStyle = '#38bdf8';
      ctx.strokeStyle = '#08131f';
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.arc(uv.u * w, uv.v * h, 3.2 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    const sunUV = dirToEquirectUV(atmo.sunDir);
    ctx.fillStyle = '#fde047';
    ctx.beginPath();
    ctx.arc(sunUV.u * w, sunUV.v * h, 3.4 * dpr, 0, Math.PI * 2);
    ctx.fill();

    const curUV = dirToEquirectUV(this.sim.focusDir);
    const px = curUV.u * w;
    const py = curUV.v * h;
    const hRad = (cameraHeadingDeg * Math.PI) / 180;
    ctx.fillStyle = 'rgba(56, 189, 248, 0.28)';
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.arc(px, py, 16 * dpr, hRad - Math.PI / 2 - 0.38, hRad - Math.PI / 2 + 0.38);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#38bdf8';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.arc(px, py, 4.0 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}
