import { SeaSimulation } from '../sim/seaSimulation';
import { BALTIC_PRESETS } from '../sim/balticGeography';
import { clamp } from '../sim/noise';
import { dirToEquirectUV, dot3, equirectUVToDir, latLonToDir } from '../sim/planetMath';

interface MapWindParticle {
  u: number;
  v: number;
  age: number;
  maxAge: number;
}

/**
 * Interactive Equirectangular Miniature Planet Weather & Sea Chart showing:
 * - Hero Baltic Sea basin + global archipelagos & polar caps
 * - Live localized planetary Cloud & Precipitation Radar layer (comma-shaped cyclones vs clear Highs!)
 * - Live meteorological Cold Front (blue triangles) & Warm Front (red semicircles) arcs + L/H centers
 * - Live animated 24h Day/Night Terminator shadow curve across the planet
 * - Animated wind streamlines & pinned world probes
 * - Click anywhere on the globe to jump straight into a Storm Front or Calm High!
 */
export class BalticChartView {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private sim: SeaSimulation;
  private baseMapCanvas: HTMLCanvasElement;
  private wxCanvas: HTMLCanvasElement;
  private wxCtx: CanvasRenderingContext2D;
  private wxImgData: ImageData;
  private lastWxVersion = -1;
  private particles: MapWindParticle[] = [];
  private onTeleportDir: (lat: number, lon: number) => void;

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
    if (p.weatherTexVersion === this.lastWxVersion) return;
    this.lastWxVersion = p.weatherTexVersion;

    const src = p.weatherData;
    const dst = this.wxImgData.data;
    const count = p.texWidth * p.texHeight;

    for (let i = 0; i < count; i++) {
      const b = i * 4;
      const cov = src[b + 0] / 255;
      const precip = src[b + 2] / 255;

      if (cov < 0.16 && precip < 0.08) {
        dst[b + 3] = 0;
        continue;
      }

      // Soft white clouds -> glowing cyan/amber storm rain cores on weather radar!
      const cloudA = clamp((cov - 0.14) * 0.56, 0, 0.52);
      const rainA = clamp(precip * 0.72, 0, 0.68);
      const alpha = Math.max(cloudA, rainA);

      let r = 228, g = 240, bl = 252;
      if (precip > 0.25) {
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

  private drawFrontPolyline(
    ctx: CanvasRenderingContext2D,
    pts: Array<{ lat: number; lon: number }>,
    w: number,
    h: number,
    dpr: number,
    kind: 'cold' | 'warm'
  ): void {
    if (pts.length < 2) return;
    ctx.strokeStyle = kind === 'cold' ? 'rgba(56, 189, 248, 0.85)' : 'rgba(248, 113, 113, 0.78)';
    ctx.fillStyle = kind === 'cold' ? 'rgba(56, 189, 248, 0.90)' : 'rgba(248, 113, 113, 0.85)';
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

    // Draw classic meteorological triangles (cold front) or semicircles (warm front) along the arc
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

      if (kind === 'cold') {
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

    // Live Localized Weather Radar (Comma-shaped cyclone cloud bands & storm precipitation cores!)
    this.refreshWeatherRadar();
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.wxCanvas, 0, 0, w, h);
    ctx.restore();

    // Real 24h Day/Night Terminator Overlay across the planet map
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
          const nightA = clamp((0.06 - sunDot) * 2.0, 0, 0.46);
          ctx.fillStyle = `rgba(3, 8, 20, ${nightA.toFixed(2)})`;
          ctx.fillRect(c * cw, r * ch, cw + 1, ch + 1);
        }
      }
    }

    // Animated planetary wind streamlines
    const stepDt = Math.min(dt, 0.05);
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

    // Meteorological Cold Fronts, Warm Fronts & Pressure Centers ('L' Cyclones & 'H' Anticyclones)
    if (this.sim.config.localizedWeather) {
      for (const c of this.sim.pressure.centers) {
        if (c.type === 'L') {
          const fronts = this.sim.pressure.getFrontPolylines(c);
          this.drawFrontPolyline(ctx, fronts.cold, w, h, dpr, 'cold');
          this.drawFrontPolyline(ctx, fronts.warm, w, h, dpr, 'warm');
        }

        const uv = dirToEquirectUV(c.dir);
        const cx = uv.u * w;
        const cy = uv.v * h;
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
    }

    // Hero Baltic Sea label
    ctx.font = `700 ${Math.round(8.0 * dpr)}px Inter, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(215, 238, 250, 0.78)';
    ctx.fillText('BALTIC SEA', w * 0.50, h * 0.34);

    // Preset location dots
    for (const preset of BALTIC_PRESETS) {
      const uv = dirToEquirectUV(latLonToDir(preset.lat, preset.lon));
      ctx.fillStyle = 'rgba(255, 255, 255, 0.48)';
      ctx.beginPath();
      ctx.arc(uv.u * w, uv.v * h, 2.0 * dpr, 0, Math.PI * 2);
      ctx.fill();
    }

    // Fixed World Probes pinned on the globe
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

    // Subsolar sun icon on map
    const sunUV = dirToEquirectUV(atmo.sunDir);
    ctx.fillStyle = '#fde047';
    ctx.beginPath();
    ctx.arc(sunUV.u * w, sunUV.v * h, 3.4 * dpr, 0, Math.PI * 2);
    ctx.fill();

    // Camera / Vessel focus marker + heading cone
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
