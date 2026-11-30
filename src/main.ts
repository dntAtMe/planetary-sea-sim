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

  // Expose cleanly on window for debugging & future sailing module prototyping
  (window as unknown as Record<string, unknown>).__balticSim = {
    sim,
    sceneManager,
    motionDebug: sceneManager.motionDebug,
  };

  let lastTime = performance.now();

  function frame(now: number): void {
    requestAnimationFrame(frame);
    const dt = Math.min((now - lastTime) / 1000, 0.08);
    lastTime = now;

    sim.step(dt);
    sceneManager.render(dt);
    hud.update(dt);
  }

  requestAnimationFrame(frame);
}

bootstrap();
