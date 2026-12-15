import config from '../config.json';
import { createSim } from './sim.js';
import { createScene, loadGlb } from './scene.js';
import { createInteraction } from './interact.js';
import { createHud } from './hud.js';

const base = import.meta.env.BASE_URL;
const bar = document.querySelector('#loading .bar i'), msg = document.getElementById('loadmsg');
const say = (m) => { msg.textContent = m; };

async function main() {
  const canvas = document.getElementById('view');
  const meta = await (await fetch(`${base}parts.json`)).json();
  const T = { start: performance.now() };
  say('Loading apartment…');
  // GLB download/decode and the MuJoCo WASM start-up run in parallel
  const [sim, gltf] = await Promise.all([
    createSim(say, { timestep: config.physicsTimestep }).then((s) => { T.sim = performance.now() - T.start; return s; }),
    loadGlb(`${base}apartment_visual.glb`, (x) => { bar.style.width = `${Math.round(x * 100)}%`; }).then((g) => { T.glb = performance.now() - T.start; return g; }),
  ]);
  const view = await createScene({ canvas, gltf, sim, frame: meta.frame, config, onProgress: say });
  T.ready = performance.now() - T.start;
  document.addEventListener('gesturestart', (e) => e.preventDefault());   // iOS Safari: no page pinch-zoom
  const hud = createHud(sim);
  const ui = createInteraction({ canvas, sim, view, config, partsMeta: meta.parts, hud });
  document.getElementById('loading').remove();

  const maxSteps = config.maxSubstepsPerFrame, ts = sim.timestep;
  let last = performance.now(), acc = 0, settledFrames = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05); last = now;
    ui.update(dt);
    let n = 0;
    if (sim.settled() && !ui.active) { acc = 0; settledFrames++; } else settledFrames = 0;
    if (settledFrames < 3) {       // keep stepping for a few frames after things settle so the last bit of motion is simulated
      acc += dt;
      while (acc >= ts && n < maxSteps) { sim.step(); acc -= ts; n++; }
      if (n === maxSteps) acc = 0;   // too slow for real time: run in slow motion instead of spiralling
    }
    view.syncPoses();
    view.render();
    hud.tick();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // read-only debug/test hooks
  window.__apt = {
    sim, view, ui, hud, config, timings: T,
    state: () => Object.fromEntries(sim.parts.map((p) => [p.name, { q: sim.q(p), ctrl: p.ctrl, frac: sim.frac(p) }])),
    screenOf: (name) => view.project(sim.byName.get(name), 'centre'),
    /** test helper: orbit the camera to the first angle (8 azimuths x 3 elevations) from which the part's centre is the first thing hit */
    aimAt(name, dist = 4.5) {
      const p = sim.byName.get(name), c = view.centreOf(p);
      for (const el of [50, 62, 40, 72]) for (let k = 0; k < 8; k++) {
        const az = (k / 8) * Math.PI * 2, e = el * Math.PI / 180;
        view.camera.position.set(c.x + dist * Math.cos(e) * Math.cos(az), c.y + dist * Math.sin(e), c.z + dist * Math.cos(e) * Math.sin(az));
        view.controls.target.copy(c); view.controls.update(); view.camera.updateMatrixWorld(true);
        const s = view.project(p, 'centre');
        if (view.pick(s.x, s.y) === p) return { el, az: k, screen: s };
      }
      return null;
    },
  };
}
main().catch((e) => { console.error(e); document.getElementById('err').textContent = String(e?.message ?? e); });
