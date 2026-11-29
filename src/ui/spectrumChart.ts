import { SeaStateSummary } from '../sim/types';

/**
 * Renders the live JONSWAP wave energy density spectrum S(f) [m²/Hz] vs frequency f [Hz].
 */
export class SpectrumChartView {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D context unavailable');
    this.ctx = ctx;
  }

  public render(summary: SeaStateSummary): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(100, Math.round(rect.width * dpr));
    const h = Math.max(40, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);

    const freqs = summary.spectrumFreqHz;
    const dens = summary.spectrumDensity;
    const n = freqs.length;
    if (n < 2) return;

    let maxVal = 0.08;
    for (let i = 0; i < n; i++) {
      if (dens[i] > maxVal) maxVal = dens[i];
    }
    maxVal *= 1.15;

    const padL = 6 * dpr;
    const padR = 6 * dpr;
    const padT = 14 * dpr;
    const padB = 14 * dpr;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Subtle baseline grid
    ctx.strokeStyle = 'rgba(140, 195, 230, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.moveTo(padL, padT + plotH * 0.5);
    ctx.lineTo(padL + plotW, padT + plotH * 0.5);
    ctx.stroke();

    // Area fill under JONSWAP curve
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.48)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (n - 1)) * plotW;
      const y = padT + plotH - (dens[i] / maxVal) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.lineTo(padL, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Crisp curve stroke
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = padL + (i / (n - 1)) * plotW;
      const y = padT + plotH - (dens[i] / maxVal) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6 * dpr;
    ctx.stroke();

    // Labels
    ctx.fillStyle = 'rgba(142, 169, 190, 0.85)';
    ctx.font = `600 ${Math.round(8.5 * dpr)}px JetBrains Mono, monospace`;
    ctx.textAlign = 'left';
    ctx.fillText(`JONSWAP S(f) · Tp ${summary.peakPeriodS.toFixed(1)}s · Lp ${summary.peakWavelengthM.toFixed(0)}m`, padL, 10 * dpr);
    ctx.fillStyle = 'rgba(110, 140, 165, 0.7)';
    ctx.fillText('0.05Hz', padL, h - 3 * dpr);
    ctx.textAlign = 'right';
    ctx.fillText('0.65Hz', w - padR, h - 3 * dpr);
  }
}
