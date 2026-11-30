import './style.css';
import { SeaSimulation } from './sim/seaSimulation';
import { SceneManager } from './render/sceneManager';
import { NauticalHud } from './ui/hud';

function bootstrap(): void {
  const canvas = document.getElementById('sim-canvas') as HTMLCanvasElement;
  const hudRoot = document.getElementById('hud-root') as HTMLElement;

  const sim = new SeaSimulation();
  const sceneManager = new SceneManager(canvas, sim);
  const hud = new NauticalHud(hudRoot, sim, sceneManager);

  // Expose cleanly on window for debugging, benchmarking & future sailing module prototyping
  (window as unknown as Record<string, unknown>).__balticSim = {
    sim,
    sceneManager,
    motionDebug: sceneManager.motionDebug,
    perf: {
      getSnapshot: () => sceneManager.perf.getSnapshot(),
      getQuality: () => ({ ...sceneManager.quality }),
      setPreset: (preset: 'low' | 'medium' | 'high' | 'ultra') => sceneManager.applyQualityPreset(preset),
      updateQuality: (patch: Record<string, unknown>) => sceneManager.updateQuality(patch),
      toggleOverlay: () => {
        sceneManager.perf.visible = !sceneManager.perf.visible;
        return sceneManager.perf.visible;
      },
      runPresetSweep: async (durationMs = 2500) => {
        const presets: Array<'low' | 'medium' | 'high' | 'ultra'> = ['low', 'medium', 'high', 'ultra'];
        const original = { ...sceneManager.quality };
        const results: Array<Record<string, unknown>> = [];
        for (const p of presets) {
          sceneManager.applyQualityPreset(p);
          sceneManager.perf.resetHistory();
          await new Promise((r) => setTimeout(r, durationMs));
          const s = sceneManager.perf.getSnapshot();
          results.push({
            preset: p,
            fps: Number(s.fps.toFixed(1)),
            onePctLowFps: Number(s.onePercentLowFps.toFixed(1)),
            frameMs: Number(s.frameMs.toFixed(1)),
            p95Ms: Number(s.p95FrameMs.toFixed(1)),
            cpuMs: Number(s.cpuMs.frameCpu.toFixed(2)),
            gpuMs: s.gpuSupported ? Number(s.gpuTotalMs.toFixed(2)) : 'N/A',
            mainRes: `${s.mainBufWidth}x${s.mainBufHeight}`,
            cloudRes: `${s.cloudBufWidth}x${s.cloudBufHeight}`,
          });
        }
        sceneManager.updateQuality(original);
        console.table(results);
        return results;
      },
    },
  };

  let lastTime = performance.now();

  function frame(now: number): void {
    requestAnimationFrame(frame);
    const dt = Math.min((now - lastTime) / 1000, 0.08);
    lastTime = now;

    sceneManager.perf.beginFrame(now);

    sceneManager.perf.beginCpu('sim');
    sim.step(dt);
    sceneManager.perf.endCpu('sim');

    sceneManager.render(dt);

    sceneManager.perf.beginCpu('hud');
    hud.update(dt);
    sceneManager.perf.endCpu('hud');

    sceneManager.perf.endFrame(sceneManager.renderer);
  }

  requestAnimationFrame(frame);
}

bootstrap();
