// Berkeley Humanoid Lite walking in the browser: MuJoCo WASM physics, the same ONNX policy through onnxruntime-web, three.js drawing.
// Port of robot/walker.py (see src/walk/walker.js). Test hooks on window.__walk.
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import * as ort from 'onnxruntime-web/wasm';   // wasm-only build: ort-wasm-simd-threaded.{mjs,wasm}, served from public/ort
import cfg from './policy_humanoid.json';
import { Walker, ortSession, CMD_LIMIT } from './walker.js';
import { createRobotView } from './robot_view.js';
import { createControls } from './controls.js';

const base = import.meta.env.BASE_URL, B = `${base}bhl/`;
const bar = document.querySelector('#loading .bar i'), msg = document.getElementById('loadmsg');
const say = (m) => { msg.textContent = m; };
const $ = (id) => document.getElementById(id);

async function main() {
  say('Starting physics…');
  const mj = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
  const xml = await (await fetch(`${B}mjcf/berkeley_humanoid_lite.xml`)).text();
  const files = [...new Set([...xml.matchAll(/file="([^"]+)"/g)].map((m) => m[1]))];
  mj.FS.mkdir('/bhl'); mj.FS.mkdir('/bhl/mjcf'); mj.FS.mkdir('/bhl/mjcf/assets'); mj.FS.mkdir('/bhl/mjcf/assets/merged');
  mj.FS.writeFile('/bhl/mjcf/berkeley_humanoid_lite.xml', xml);
  mj.FS.writeFile('/bhl/mjcf/bhl_scene.xml', await (await fetch(`${B}mjcf/bhl_scene.xml`)).text());
  let done = 0;
  await Promise.all(files.map(async (f) => {
    const r = await fetch(`${B}mjcf/assets/${f}`); if (!r.ok) throw new Error(`cannot fetch ${f}: ${r.status}`);
    mj.FS.writeFile(`/bhl/mjcf/assets/${f}`, new Uint8Array(await r.arrayBuffer()));
    bar.style.width = `${Math.round((++done / files.length) * 100)}%`; say(`Loading robot meshes ${done}/${files.length}…`);
  }));
  say('Building model…');
  const model = mj.MjModel.from_xml_path('/bhl/mjcf/bhl_scene.xml');
  model.opt.timestep = cfg.physics_dt;
  const data = new mj.MjData(model);

  say('Loading policy…');
  ort.env.wasm.wasmPaths = new URL(`${base}ort/`, location.href).href; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;   // single-thread build: no COOP/COEP headers needed
  const session = await ort.InferenceSession.create(`${B}policy_humanoid.onnx`, { executionProviders: ['wasm'] });
  const walker = new Walker(mj, model, data, cfg, ortSession(ort, session, cfg.num_observations));
  const view = createRobotView({ canvas: $('view'), mj, model, data, followBody: walker.torso });
  const controls = createControls({ onReset: () => { walker.reset(); controls.clear(); }, onStop: () => walker.stop() });
  $('reset').onclick = () => { walker.reset(); controls.clear(); };
  $('follow').onclick = (e) => { view.setFollow(!view.follow); e.target.classList.toggle('off', !view.follow); };
  $('sticks').onclick = (e) => { document.body.classList.toggle('sticks'); e.target.classList.toggle('off', !document.body.classList.contains('sticks')); };
  $('loading').remove();

  // pacing: run ticks until simulated time catches up with wall time (at most ~10 ms of work per frame, then slow motion)
  let wall = performance.now(), simT = 0, rtfT = performance.now(), rtfSim = 0, rtf = 0, busy = false;
  async function frame(now) {
    if (!busy) {
      busy = true;
      try {
        const a = controls.axes();
        if (a.x || a.y || a.w) walker.walk(a.x * CMD_LIMIT[0], a.y * CMD_LIMIT[1], a.w * CMD_LIMIT[2]); else walker.stop();
        const dt = Math.min((now - wall) / 1000, 0.1); wall = now; simT += dt;
        const t0 = performance.now();
        while (walker.d.time + walker.policyDt <= simT && performance.now() - t0 < 10) await walker.tick();
        if (walker.d.time + walker.policyDt <= simT) simT = walker.d.time;     // too slow for real time: drop the backlog
      } finally { busy = false; }
    }
    view.render(); hud(now);
    requestAnimationFrame(frame);
  }
  function hud(now) {
    if (now - rtfT > 500) { rtf = (walker.d.time - rtfSim) / ((now - rtfT) / 1000); rtfT = now; rtfSim = walker.d.time; }
    const s = walker.state();
    $('st').textContent = s.fallen ? 'FALLEN - press R / Reset' : 'walking'; $('st').classList.toggle('fallen', s.fallen);
    $('cmd').textContent = `cmd  ${s.command.map((v) => v.toFixed(2)).join('  ')}`;
    $('pos').textContent = `pos  ${s.pos[0].toFixed(2)}  ${s.pos[1].toFixed(2)}   tilt ${s.tiltDeg.toFixed(1)}°`;
    $('sim').textContent = `sim ${s.time.toFixed(1)} s   ${rtf.toFixed(2)}x real time`;
  }
  requestAnimationFrame((t) => { wall = t; frame(t); });
  window.__walk = { walker, view, mj, model, data, controls, state: () => walker.state() };
}
main().catch((e) => { console.error(e); $('err').textContent = String(e?.message ?? e); });
