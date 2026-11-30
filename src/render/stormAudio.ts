import { clamp, smoothstep } from '../sim/noise';
import type { ThunderCue } from '../sim/lightningEngine';

interface BrowserAudioWindow {
  AudioContext?: typeof AudioContext;
  webkitAudioContext?: typeof AudioContext;
}

/**
 * Pure Web Audio API Procedural Marine & Thunderstorm Soundscape.
 *
 * Zero external audio assets required — muted by default until explicitly enabled by the user.
 * Synthesizes four physically-coupled acoustic layers:
 *  1. Wind Howl       — Bandpass-filtered pink noise (180..950 Hz) + slow gust LFO tracked to windKnots
 *  2. Ocean Wave Wash — Warm low-pass brown surf rumble + swell-period LFO tracked to waveHsM
 *  3. Rain Patter     — Crisp high-band droplet noise active when precip > 0.25 && snowFraction < 0.6,
 *                       fading smoothly to hushed silence during snowfall
 *  4. Booming Thunder — Distance-delayed (distM / 343 m/s) multi-rumble crack-and-roll thunderclaps,
 *                       with sharp close cracks (< 400m) and deep rolling bass for distant strikes
 */
export class StormAudioEngine {
  private _enabled = false;
  private disposed = false;

  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;

  // Procedural noise buffers (created once on AudioContext init)
  private pinkBuffer: AudioBuffer | null = null;
  private whiteBuffer: AudioBuffer | null = null;
  private brownBuffer: AudioBuffer | null = null;
  private rainBuffer: AudioBuffer | null = null;

  // Continuous ambient nodes
  private windSource: AudioBufferSourceNode | null = null;
  private windBandpass: BiquadFilterNode | null = null;
  private windLowpass: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private windBodyGain: GainNode | null = null;
  private windLfo: OscillatorNode | null = null;
  private windLfoGain: GainNode | null = null;

  private waveSource: AudioBufferSourceNode | null = null;
  private waveLowpass: BiquadFilterNode | null = null;
  private waveSwellGain: GainNode | null = null;
  private waveGain: GainNode | null = null;
  private waveLfo: OscillatorNode | null = null;
  private waveLfoGain: GainNode | null = null;

  private rainSource: AudioBufferSourceNode | null = null;
  private rainHighpass: BiquadFilterNode | null = null;
  private rainBandpass: BiquadFilterNode | null = null;
  private rainGain: GainNode | null = null;

  // Sailing acoustic layers (Hull water rush, Rigging hum, Sail luffing flutter)
  private hullWashSource: AudioBufferSourceNode | null = null;
  private hullWashBandpass: BiquadFilterNode | null = null;
  private hullWashGain: GainNode | null = null;

  private rigHumOsc: OscillatorNode | null = null;
  private rigHumGain: GainNode | null = null;

  private luffSource: AudioBufferSourceNode | null = null;
  private luffBandpass: BiquadFilterNode | null = null;
  private luffLfo: OscillatorNode | null = null;
  private luffLfoGain: GainNode | null = null;
  private luffGain: GainNode | null = null;
  private lastSlamTriggerTime = -10;

  // Active one-shot thunder sources for clean teardown
  private readonly activeThunderSources = new Set<AudioBufferSourceNode>();
  private lastThunderAltAtten = 1.0;

  public get enabled(): boolean {
    return this._enabled;
  }

  public set enabled(on: boolean) {
    this.setEnabled(on);
  }

  /**
   * Enables or disables procedural storm audio.
   * Lazily initializes AudioContext on first enable and safely no-ops in headless environments.
   */
  public setEnabled(on: boolean): void {
    if (this.disposed) {
      this._enabled = false;
      return;
    }

    const next = Boolean(on);
    if (next === this._enabled && (!next || this.ctx !== null)) {
      return;
    }

    this._enabled = next;

    if (next) {
      if (!this.ctx) {
        this.initAudioGraph();
      }
      if (this.ctx && this.masterGain) {
        try {
          if (this.ctx.state === 'suspended') {
            void this.ctx.resume().catch(() => {
              // Ignore autoplay/headless resume rejections safely
            });
          }
          const now = this.ctx.currentTime;
          this.masterGain.gain.cancelScheduledValues(now);
          this.masterGain.gain.setTargetAtTime(0.85, now, 0.14);
        } catch {
          // Safely ignore AudioContext errors in restricted environments
        }
      }
    } else if (this.ctx && this.masterGain) {
      try {
        const now = this.ctx.currentTime;
        this.masterGain.gain.cancelScheduledValues(now);
        this.masterGain.gain.setTargetAtTime(0.0, now, 0.08);
      } catch {
        // Ignore safely
      }
    }
  }

  /**
   * Updates continuous marine & sailing soundscape layers and dispatches newly queued thunder/slam cues.
   */
  public update(
    windKnots: number,
    waveHsM: number,
    precip: number,
    snowFraction: number,
    camAltM: number,
    timeScale: number,
    thunderCues: readonly ThunderCue[] = [],
    sailing?: {
      speedKnots: number;
      awsKnots: number;
      luff: number;
      isSurfing: boolean;
      slamIntensity: number;
      proximity: number; // 0..1 (1 = helm / close to yacht, 0 = far away)
    }
  ): void {
    if (this.disposed || !this._enabled || !this.ctx || !this.masterGain) {
      return;
    }

    try {
      const now = this.ctx.currentTime;

      // Smoothly mute when paused (timeScale === 0) without clicks
      if (timeScale === 0) {
        this.masterGain.gain.setTargetAtTime(0.0, now, 0.09);
        return;
      }

      // Fade entire atmosphere cleanly into serene orbital space silence above ~500m
      const spaceSilence = 1.0 - smoothstep(420.0, 680.0, camAltM);
      this.masterGain.gain.setTargetAtTime(0.85 * spaceSilence, now, 0.14);

      // Altitude attenuation profiles per acoustic layer
      const seaAtten = 1.0 - smoothstep(22.0, 260.0, camAltM);
      const rainAtten = 1.0 - smoothstep(280.0, 440.0, camAltM);
      const windAltAtten = 1.0 - smoothstep(380.0, 640.0, camAltM);
      this.lastThunderAltAtten = 1.0 - smoothstep(380.0, 660.0, camAltM);

      // 1. Wind Howl: filtered pink noise (180 Hz -> 950 Hz) + subtle gust modulation
      const windNorm = clamp(windKnots / 48.0, 0, 1.15);
      const windFreq = 180.0 + clamp(windNorm, 0, 1) * 770.0; // 180 Hz -> 950 Hz
      const windQ = 1.6 + clamp(windNorm, 0, 1) * 2.6;
      const windLevel = smoothstep(3.0, 42.0, windKnots) * 0.28 * windAltAtten;
      const windBodyLevel = smoothstep(4.0, 45.0, windKnots) * 0.14 * windAltAtten;

      if (this.windBandpass && this.windLowpass && this.windGain && this.windBodyGain && this.windLfoGain) {
        this.windBandpass.frequency.setTargetAtTime(windFreq, now, 0.25);
        this.windBandpass.Q.setTargetAtTime(windQ, now, 0.25);
        this.windLowpass.frequency.setTargetAtTime(220.0 + clamp(windNorm, 0, 1) * 380.0, now, 0.25);
        this.windGain.gain.setTargetAtTime(windLevel, now, 0.22);
        this.windBodyGain.gain.setTargetAtTime(windBodyLevel, now, 0.22);
        this.windLfoGain.gain.setTargetAtTime(28.0 + clamp(windNorm, 0, 1) * 95.0, now, 0.35);
      }

      // 2. Ocean Wave Wash: deep warm low-pass surf rumble tracked to significantWaveHeightM
      const waveNorm = clamp(waveHsM / 6.5, 0, 1.15);
      const waveCutoff = 95.0 + clamp(waveNorm, 0, 1) * 245.0; // 95 Hz -> 340 Hz
      const waveLevel = (0.04 + smoothstep(0.15, 5.5, waveHsM) * 0.30) * seaAtten;

      if (this.waveLowpass && this.waveGain && this.waveLfo) {
        this.waveLowpass.frequency.setTargetAtTime(waveCutoff, now, 0.28);
        this.waveGain.gain.setTargetAtTime(waveLevel, now, 0.25);
        const swellHz = 0.16 - clamp(waveNorm, 0, 1) * 0.055;
        this.waveLfo.frequency.setTargetAtTime(swellHz, now, 0.5);
      }

      // 3. Rain Patter: crisp high-band micro-patter when precip > 0.25 && snowFraction < 0.6
      let rainLevel = 0;
      if (precip > 0.25 && snowFraction < 0.6) {
        const precipFactor = smoothstep(0.25, 0.92, precip);
        const liquidFactor = 1.0 - smoothstep(0.32, 0.60, snowFraction);
        rainLevel = precipFactor * liquidFactor * 0.19 * rainAtten;
      }

      if (this.rainGain && this.rainBandpass) {
        this.rainGain.gain.setTargetAtTime(rainLevel, now, 0.22);
        this.rainBandpass.frequency.setTargetAtTime(2600.0 + clamp(precip, 0, 1) * 2100.0, now, 0.3);
      }

      // 4. Distance-Delayed Booming Thunder
      for (let i = 0; i < thunderCues.length; i++) {
        const cue = thunderCues[i];
        this.triggerThunder(cue.distM, cue.delaySec, cue.strength);
      }

      // 5. Sailing Acoustics (Hull Water Rush, Rigging Shroud Hum, Sail Luffing & Bow-Slam Thud)
      const prox = sailing ? clamp(sailing.proximity, 0, 1) * seaAtten : 0;
      if (this.hullWashGain && this.hullWashBandpass) {
        const spd = sailing ? sailing.speedKnots : 0;
        const surfBoost = sailing?.isSurfing ? 1.38 : 1.0;
        const hullLevel = smoothstep(1.2, 11.5, spd) * 0.22 * surfBoost * prox;
        const hullFreq = 320.0 + clamp(spd / 14.0, 0, 1.2) * 820.0 * (sailing?.isSurfing ? 1.18 : 1.0);
        this.hullWashGain.gain.setTargetAtTime(hullLevel, now, 0.14);
        this.hullWashBandpass.frequency.setTargetAtTime(hullFreq, now, 0.16);
      }
      if (this.rigHumOsc && this.rigHumGain) {
        const aws = sailing ? sailing.awsKnots : 0;
        const humLevel = smoothstep(16.0, 38.0, aws) * 0.032 * prox;
        const humFreq = 265.0 + clamp((aws - 16.0) / 26.0, 0, 1.2) * 240.0;
        this.rigHumGain.gain.setTargetAtTime(humLevel, now, 0.22);
        this.rigHumOsc.frequency.setTargetAtTime(humFreq, now, 0.25);
      }
      if (this.luffGain && this.luffLfo && this.luffBandpass) {
        const luff = sailing ? clamp(sailing.luff, 0, 1) : 0;
        const aws = sailing ? sailing.awsKnots : 0;
        const luffLevel = smoothstep(0.32, 0.95, luff) * smoothstep(3.5, 18.0, aws) * 0.14 * prox;
        this.luffGain.gain.setTargetAtTime(luffLevel, now, 0.12);
        this.luffLfo.frequency.setTargetAtTime(6.5 + clamp(aws / 22.0, 0, 1.2) * 8.5, now, 0.18);
      }
      if (sailing && sailing.slamIntensity > 0.30 && prox > 0.15 && now - this.lastSlamTriggerTime > 0.55) {
        this.triggerHullSlamThud(sailing.slamIntensity * prox);
        this.lastSlamTriggerTime = now;
      }
    } catch {
      // Never throw from audio parameter updates
    }
  }

  /** Synthesizes a crisp fiberglass bow-slam thud & water-burst splash when slamming into steep chop. */
  private triggerHullSlamThud(strength: number): void {
    if (!this.ctx || !this.masterGain || !this.brownBuffer || !this.whiteBuffer) return;
    try {
      const ctx = this.ctx;
      const now = ctx.currentTime;
      const amp = clamp(strength, 0.05, 1.0);

      // Deep hull fiberglass thud (~95 Hz -> 42 Hz)
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(105.0, now);
      osc.frequency.exponentialRampToValueAtTime(38.0, now + 0.18);

      const thudGain = ctx.createGain();
      thudGain.gain.setValueAtTime(0.001, now);
      thudGain.gain.linearRampToValueAtTime(0.32 * amp, now + 0.012);
      thudGain.gain.exponentialRampToValueAtTime(0.0008, now + 0.24);

      osc.connect(thudGain);
      thudGain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + 0.26);

      // Following bow-spray water splash hiss
      const spSrc = ctx.createBufferSource();
      spSrc.buffer = this.whiteBuffer;
      const spFilt = ctx.createBiquadFilter();
      spFilt.type = 'bandpass';
      spFilt.frequency.setValueAtTime(1450.0, now + 0.03);
      spFilt.frequency.exponentialRampToValueAtTime(520.0, now + 0.48);
      spFilt.Q.value = 0.7;
      const spGain = ctx.createGain();
      spGain.gain.setValueAtTime(0.0001, now + 0.02);
      spGain.gain.linearRampToValueAtTime(0.16 * amp, now + 0.07);
      spGain.gain.exponentialRampToValueAtTime(0.0008, now + 0.52);
      spSrc.connect(spFilt);
      spFilt.connect(spGain);
      spGain.connect(this.masterGain);
      this.trackAndStartThunderSource(spSrc, now + 0.02, 0.54, Math.random() * 2.0, [spFilt, spGain]);
    } catch {
      // Ignore safely
    }
  }

  /**
   * Schedules a procedural multi-rumble crack-and-roll thunderclap after `delaySec` seconds.
   * Close strikes (< 400m) produce a sharp snap/crack before the booming shockwave;
   * distant strikes roll smoothly as deep low-pass bass thunder.
   */
  public triggerThunder(distM: number, delaySec: number, strength: number): void {
    if (
      this.disposed ||
      !this._enabled ||
      !this.ctx ||
      !this.masterGain ||
      !this.brownBuffer ||
      !this.pinkBuffer ||
      !this.whiteBuffer
    ) {
      return;
    }

    const atten = this.lastThunderAltAtten;
    if (atten <= 0.01) return;

    const clampedStrength = clamp(strength, 0.08, 1.2) * atten;
    const clampedDist = Math.max(20, distM);
    const clampedDelay = clamp(delaySec, 0.02, 10.0);

    try {
      const ctx = this.ctx;
      const startTime = ctx.currentTime + clampedDelay;

      // A. Sharp Close Crack (< 400m)
      const closeFactor = 1.0 - smoothstep(120.0, 400.0, clampedDist);
      if (closeFactor > 0.02) {
        const crackSrc = ctx.createBufferSource();
        crackSrc.buffer = this.whiteBuffer;
        crackSrc.loop = true;

        const crackFilter = ctx.createBiquadFilter();
        crackFilter.type = 'bandpass';
        crackFilter.Q.value = 0.85;
        crackFilter.frequency.setValueAtTime(1550.0, startTime);
        crackFilter.frequency.exponentialRampToValueAtTime(280.0, startTime + 0.22);

        const crackGain = ctx.createGain();
        const crackPeak = clamp(0.52 * clampedStrength * closeFactor, 0.01, 0.65);
        crackGain.gain.setValueAtTime(0.0001, startTime);
        crackGain.gain.linearRampToValueAtTime(crackPeak, startTime + 0.012);
        crackGain.gain.exponentialRampToValueAtTime(0.0008, startTime + 0.28);

        crackSrc.connect(crackFilter);
        crackFilter.connect(crackGain);
        crackGain.connect(this.masterGain);

        this.trackAndStartThunderSource(
          crackSrc,
          startTime,
          0.32,
          Math.random() * Math.max(0.1, this.whiteBuffer.duration - 0.5),
          [crackFilter, crackGain]
        );
      }

      // B. Multi-Rumble Rolling Low-Pass Bass Thunder (3 staggered channel-echo bursts)
      const distNorm = smoothstep(80.0, 1400.0, clampedDist);
      const baseCutoffStart = 440.0 - distNorm * 285.0; // Close ~440 Hz, distant ~155 Hz
      const baseCutoffEnd = 68.0 - distNorm * 22.0;    // Sweeps down to deep 46..68 Hz rumble

      const burstConfigs = [
        {
          offsetSec: 0.0,
          attackSec: 0.035 + distNorm * 0.16,
          durationSec: 2.0 + distNorm * 1.6,
          gainMul: 0.72,
          cutoffMul: 1.0,
          usePink: closeFactor > 0.35,
        },
        {
          offsetSec: 0.28 + Math.random() * 0.34 + distNorm * 0.22,
          attackSec: 0.10 + distNorm * 0.18,
          durationSec: 2.2 + distNorm * 1.9,
          gainMul: 0.48,
          cutoffMul: 0.72,
          usePink: false,
        },
        {
          offsetSec: 0.82 + Math.random() * 0.52 + distNorm * 0.38,
          attackSec: 0.18 + distNorm * 0.22,
          durationSec: 2.5 + distNorm * 2.2,
          gainMul: 0.34,
          cutoffMul: 0.54,
          usePink: false,
        },
      ];

      for (let i = 0; i < burstConfigs.length; i++) {
        const cfg = burstConfigs[i];
        const t0 = startTime + cfg.offsetSec;
        const buf = cfg.usePink ? this.pinkBuffer : this.brownBuffer;

        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.loop = true;

        const lpf = ctx.createBiquadFilter();
        lpf.type = 'lowpass';
        lpf.Q.value = 0.75 + (1.0 - distNorm) * 0.45;
        const fStart = clamp(baseCutoffStart * cfg.cutoffMul, 65.0, 900.0);
        const fEnd = clamp(baseCutoffEnd * (0.85 + i * 0.05), 38.0, fStart);
        lpf.frequency.setValueAtTime(fStart, t0);
        lpf.frequency.exponentialRampToValueAtTime(fEnd, t0 + cfg.durationSec);

        const gain = ctx.createGain();
        const peak = clamp(clampedStrength * cfg.gainMul, 0.01, 0.85);
        gain.gain.setValueAtTime(0.0001, t0);
        gain.gain.linearRampToValueAtTime(peak, t0 + cfg.attackSec);
        gain.gain.exponentialRampToValueAtTime(0.0008, t0 + cfg.durationSec);

        src.connect(lpf);
        lpf.connect(gain);
        gain.connect(this.masterGain);

        this.trackAndStartThunderSource(
          src,
          t0,
          cfg.durationSec + 0.06,
          Math.random() * Math.max(0.1, buf.duration - 0.5),
          [lpf, gain]
        );
      }
    } catch {
      // Safely ignore scheduling errors
    }
  }

  /**
   * Stops all procedural audio nodes and releases the AudioContext.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this._enabled = false;

    for (const src of this.activeThunderSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // Ignore already-stopped nodes
      }
    }
    this.activeThunderSources.clear();

    const stopNode = (node: AudioScheduledSourceNode | null): void => {
      if (!node) return;
      try {
        node.stop();
        node.disconnect();
      } catch {
        // Ignore already-stopped nodes
      }
    };

    const disconnectNode = (node: AudioNode | null): void => {
      if (!node) return;
      try {
        node.disconnect();
      } catch {
        // Ignore
      }
    };

    stopNode(this.windSource);
    stopNode(this.windLfo);
    stopNode(this.waveSource);
    stopNode(this.waveLfo);
    stopNode(this.rainSource);

    disconnectNode(this.windBandpass);
    disconnectNode(this.windLowpass);
    disconnectNode(this.windGain);
    disconnectNode(this.windBodyGain);
    disconnectNode(this.windLfoGain);

    disconnectNode(this.waveLowpass);
    disconnectNode(this.waveSwellGain);
    disconnectNode(this.waveGain);
    disconnectNode(this.waveLfoGain);

    disconnectNode(this.rainHighpass);
    disconnectNode(this.rainBandpass);
    disconnectNode(this.rainGain);

    disconnectNode(this.masterGain);
    disconnectNode(this.compressor);

    if (this.ctx) {
      try {
        void this.ctx.close().catch(() => {
          // Ignore close rejections
        });
      } catch {
        // Ignore
      }
    }

    this.ctx = null;
    this.masterGain = null;
    this.compressor = null;
    this.pinkBuffer = null;
    this.whiteBuffer = null;
    this.brownBuffer = null;
    this.rainBuffer = null;
    this.windSource = null;
    this.windBandpass = null;
    this.windLowpass = null;
    this.windGain = null;
    this.windBodyGain = null;
    this.windLfo = null;
    this.windLfoGain = null;
    this.waveSource = null;
    this.waveLowpass = null;
    this.waveSwellGain = null;
    this.waveGain = null;
    this.waveLfo = null;
    this.waveLfoGain = null;
    this.rainSource = null;
    this.rainHighpass = null;
    this.rainBandpass = null;
    this.rainGain = null;
    this.hullWashSource = null;
    this.hullWashBandpass = null;
    this.hullWashGain = null;
    this.rigHumOsc = null;
    this.rigHumGain = null;
    this.luffSource = null;
    this.luffBandpass = null;
    this.luffLfo = null;
    this.luffLfoGain = null;
    this.luffGain = null;
  }

  private trackAndStartThunderSource(
    src: AudioBufferSourceNode,
    startTime: number,
    durationSec: number,
    offsetSec: number,
    nodesToDisconnect: AudioNode[]
  ): void {
    this.activeThunderSources.add(src);
    src.onended = () => {
      this.activeThunderSources.delete(src);
      try {
        src.disconnect();
        for (let i = 0; i < nodesToDisconnect.length; i++) {
          nodesToDisconnect[i].disconnect();
        }
      } catch {
        // Ignore
      }
    };
    src.start(startTime, offsetSec);
    src.stop(startTime + durationSec);
  }

  private initAudioGraph(): void {
    const AudioCtxCtor = this.resolveAudioContextCtor();
    if (!AudioCtxCtor) {
      return;
    }

    try {
      const ctx = new AudioCtxCtor();
      this.ctx = ctx;

      // Master bus with soft limiting compressor so close thunder + gale wind never clips
      this.masterGain = ctx.createGain();
      this.masterGain.gain.value = 0.0;

      this.compressor = ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -10;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 4;
      this.compressor.attack.value = 0.008;
      this.compressor.release.value = 0.22;

      this.masterGain.connect(this.compressor);
      this.compressor.connect(ctx.destination);

      // Synthesize seamless 4-second procedural noise buffers
      this.whiteBuffer = this.createWhiteNoiseBuffer(ctx, 4.0);
      this.pinkBuffer = this.createPinkNoiseBuffer(ctx, 4.0);
      this.brownBuffer = this.createBrownNoiseBuffer(ctx, 4.5);
      this.rainBuffer = this.createRainDropletBuffer(ctx, 4.0);

      // --- Layer 1: Wind Howl ---
      this.windSource = ctx.createBufferSource();
      this.windSource.buffer = this.pinkBuffer;
      this.windSource.loop = true;

      this.windBandpass = ctx.createBiquadFilter();
      this.windBandpass.type = 'bandpass';
      this.windBandpass.frequency.value = 260;
      this.windBandpass.Q.value = 2.0;

      this.windLowpass = ctx.createBiquadFilter();
      this.windLowpass.type = 'lowpass';
      this.windLowpass.frequency.value = 320;
      this.windLowpass.Q.value = 0.7;

      this.windGain = ctx.createGain();
      this.windGain.gain.value = 0.0;

      this.windBodyGain = ctx.createGain();
      this.windBodyGain.gain.value = 0.0;

      this.windLfo = ctx.createOscillator();
      this.windLfo.type = 'sine';
      this.windLfo.frequency.value = 0.19;
      this.windLfoGain = ctx.createGain();
      this.windLfoGain.gain.value = 40;
      this.windLfo.connect(this.windLfoGain);
      this.windLfoGain.connect(this.windBandpass.frequency);

      this.windSource.connect(this.windBandpass);
      this.windBandpass.connect(this.windGain);
      this.windGain.connect(this.masterGain);

      this.windSource.connect(this.windLowpass);
      this.windLowpass.connect(this.windBodyGain);
      this.windBodyGain.connect(this.masterGain);

      // --- Layer 2: Ocean Wave Wash ---
      this.waveSource = ctx.createBufferSource();
      this.waveSource.buffer = this.brownBuffer;
      this.waveSource.loop = true;

      this.waveLowpass = ctx.createBiquadFilter();
      this.waveLowpass.type = 'lowpass';
      this.waveLowpass.frequency.value = 160;
      this.waveLowpass.Q.value = 0.85;

      this.waveSwellGain = ctx.createGain();
      this.waveSwellGain.gain.value = 1.0;

      this.waveGain = ctx.createGain();
      this.waveGain.gain.value = 0.0;

      this.waveLfo = ctx.createOscillator();
      this.waveLfo.type = 'sine';
      this.waveLfo.frequency.value = 0.13;
      this.waveLfoGain = ctx.createGain();
      this.waveLfoGain.gain.value = 0.28;
      this.waveLfo.connect(this.waveLfoGain);
      this.waveLfoGain.connect(this.waveSwellGain.gain);

      this.waveSource.connect(this.waveLowpass);
      this.waveLowpass.connect(this.waveSwellGain);
      this.waveSwellGain.connect(this.waveGain);
      this.waveGain.connect(this.masterGain);

      // --- Layer 3: Rain Patter ---
      this.rainSource = ctx.createBufferSource();
      this.rainSource.buffer = this.rainBuffer;
      this.rainSource.loop = true;

      this.rainHighpass = ctx.createBiquadFilter();
      this.rainHighpass.type = 'highpass';
      this.rainHighpass.frequency.value = 1250;

      this.rainBandpass = ctx.createBiquadFilter();
      this.rainBandpass.type = 'bandpass';
      this.rainBandpass.frequency.value = 3400;
      this.rainBandpass.Q.value = 0.72;

      this.rainGain = ctx.createGain();
      this.rainGain.gain.value = 0.0;

      this.rainSource.connect(this.rainHighpass);
      this.rainHighpass.connect(this.rainBandpass);
      this.rainBandpass.connect(this.rainGain);
      this.rainGain.connect(this.masterGain);

      // --- Layer 5A: Sailing Hull Water Rush & Bow Burble ---
      this.hullWashSource = ctx.createBufferSource();
      this.hullWashSource.buffer = this.pinkBuffer;
      this.hullWashSource.loop = true;
      this.hullWashBandpass = ctx.createBiquadFilter();
      this.hullWashBandpass.type = 'bandpass';
      this.hullWashBandpass.frequency.value = 460;
      this.hullWashBandpass.Q.value = 0.85;
      this.hullWashGain = ctx.createGain();
      this.hullWashGain.gain.value = 0.0;
      this.hullWashSource.connect(this.hullWashBandpass);
      this.hullWashBandpass.connect(this.hullWashGain);
      this.hullWashGain.connect(this.masterGain);

      // --- Layer 5B: Standing Rigging / Shroud Aeolian Hum (>16 kt AWS) ---
      this.rigHumOsc = ctx.createOscillator();
      this.rigHumOsc.type = 'sine';
      this.rigHumOsc.frequency.value = 310;
      this.rigHumGain = ctx.createGain();
      this.rigHumGain.gain.value = 0.0;
      this.rigHumOsc.connect(this.rigHumGain);
      this.rigHumGain.connect(this.masterGain);

      // --- Layer 5C: Sailcloth Luffing Flutter ---
      this.luffSource = ctx.createBufferSource();
      this.luffSource.buffer = this.brownBuffer;
      this.luffSource.loop = true;
      this.luffBandpass = ctx.createBiquadFilter();
      this.luffBandpass.type = 'bandpass';
      this.luffBandpass.frequency.value = 240;
      this.luffBandpass.Q.value = 1.4;
      const luffAmpMod = ctx.createGain();
      luffAmpMod.gain.value = 0.55;
      this.luffLfo = ctx.createOscillator();
      this.luffLfo.type = 'sine';
      this.luffLfo.frequency.value = 9.0;
      this.luffLfoGain = ctx.createGain();
      this.luffLfoGain.gain.value = 0.45;
      this.luffLfo.connect(this.luffLfoGain);
      this.luffLfoGain.connect(luffAmpMod.gain);
      this.luffGain = ctx.createGain();
      this.luffGain.gain.value = 0.0;
      this.luffSource.connect(this.luffBandpass);
      this.luffBandpass.connect(luffAmpMod);
      luffAmpMod.connect(this.luffGain);
      this.luffGain.connect(this.masterGain);

      // Start continuous procedural sources
      const now = ctx.currentTime;
      this.windSource.start(now);
      this.windLfo.start(now);
      this.waveSource.start(now);
      this.waveLfo.start(now);
      this.rainSource.start(now);
      this.hullWashSource.start(now);
      this.rigHumOsc.start(now);
      this.luffSource.start(now);
      this.luffLfo.start(now);
    } catch {
      // Safely abort initialization if environment blocks Web Audio
      this.ctx = null;
      this.masterGain = null;
      this.compressor = null;
    }
  }

  private resolveAudioContextCtor(): typeof AudioContext | null {
    const scope = globalThis as unknown as BrowserAudioWindow;
    if (typeof scope.AudioContext === 'function') {
      return scope.AudioContext;
    }
    if (typeof scope.webkitAudioContext === 'function') {
      return scope.webkitAudioContext;
    }
    return null;
  }

  private createWhiteNoiseBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.applySeamlessLoopCrossfade(data, Math.min(2048, Math.floor(length * 0.05)));
    return buffer;
  }

  private createPinkNoiseBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);

    // Paul Kellet's pink noise filter (-3 dB/octave)
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;
    let peak = 1e-4;

    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      const sample = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
      b6 = white * 0.115926;
      data[i] = sample;
      const absS = Math.abs(sample);
      if (absS > peak) peak = absS;
    }

    const norm = 0.85 / peak;
    for (let i = 0; i < length; i++) {
      data[i] *= norm;
    }

    this.applySeamlessLoopCrossfade(data, Math.min(4096, Math.floor(length * 0.08)));
    return buffer;
  }

  private createBrownNoiseBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);

    let lastOut = 0;
    let peak = 1e-4;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      lastOut = (lastOut + 0.024 * white) / 1.024;
      data[i] = lastOut;
      const absS = Math.abs(lastOut);
      if (absS > peak) peak = absS;
    }

    const norm = 0.88 / peak;
    for (let i = 0; i < length; i++) {
      data[i] *= norm;
    }

    this.applySeamlessLoopCrossfade(data, Math.min(4096, Math.floor(length * 0.08)));
    return buffer;
  }

  private createRainDropletBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);

    // Layer crisp micro-droplet impulses over soft high-frequency rain hiss
    let prev = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      const hiss = (white - prev * 0.45) * 0.42;
      prev = white;
      const droplet = Math.random() < 0.0085 ? (Math.random() * 2 - 1) * 0.95 : 0;
      data[i] = clamp(hiss + droplet, -1, 1);
    }

    this.applySeamlessLoopCrossfade(data, Math.min(2048, Math.floor(length * 0.05)));
    return buffer;
  }

  private applySeamlessLoopCrossfade(data: Float32Array, fadeSamples: number): void {
    const n = data.length;
    if (fadeSamples <= 1 || fadeSamples * 2 >= n) return;
    for (let i = 0; i < fadeSamples; i++) {
      const t = i / fadeSamples;
      const tailIdx = n - fadeSamples + i;
      data[tailIdx] = data[tailIdx] * (1 - t) + data[i] * t;
    }
  }
}
