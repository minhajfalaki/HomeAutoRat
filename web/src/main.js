import * as THREE from 'three';
import * as ort from 'onnxruntime-web/wasm';   // wasm-only build, served from public/ort (single thread: no COOP/COEP headers)
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import config from '../config.json';
import cfg from './walk/policy_humanoid.json';
import { createSim } from './sim.js';
import { createScene, loadGlb } from './scene.js';
import { createInteraction } from './interact.js';
import { createHud } from './hud.js';
import { connectRemote } from './remote.js';
import { createRobotMeshes, loadRobotModel } from './robot_mesh.js';
import { createNav } from './nav.js';
import { createSensors } from './sensors.js';
import { createEstimate } from './estimate.js';
import { createObstacles } from './obstacles.js';
import { Walker, ortSession, CMD_LIMIT } from './walk/walker.js';
import { createControls } from './walk/controls.js';

const base = import.meta.env.BASE_URL;
const bar = document.querySelector('#loading .bar i'), msg = document.getElementById('loadmsg');
const say = (m) => { msg.textContent = m; };
const $ = (id) => document.getElementById(id);

// Physics source: ?physics=local|remote (default local); ?ws= overrides the server URL. The switch in the top-right panel reloads with the other value.
// Scene (local physics): ?scene=robot (default: Berkeley Humanoid Lite in the apartment, keyboard/stick teleop) | test (door test page).
// In remote mode the scene is whatever the server runs (sim/server.py, default model/scene_bhl_apartment.xml).
const qs = new URLSearchParams(location.search);
const source = qs.get('physics') === 'remote' ? 'remote' : 'local';
const sceneKey = qs.get('scene') === 'test' ? 'test' : 'robot';
const wsUrl = qs.get('ws') || 'ws://localhost:8765';
const sel = $('source');
sel.value = source;
sel.addEventListener('change', () => { const u = new URL(location.href); u.searchParams.set('physics', sel.value); location.href = u; });

const getBytes = async (p) => { const r = await fetch(`${base}${p}`); if (!r.ok) throw new Error(`cannot fetch ${p}: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); };

async function main() {
  const canvas = $('view');
  const meta = await (await fetch(`${base}parts.json`)).json();
  const T = { start: performance.now() };
  say('Loading apartment…');
  // GLB download/decode and the MuJoCo WASM start-up run in parallel
  const makeSim = source === 'remote'
    ? () => { say(`Connecting to ${wsUrl}… start it with: uv run python -m sim.server`); return connectRemote(wsUrl, (s) => { if (s !== 'connected') say(`Waiting for ${wsUrl} (${s})… start it with: uv run python -m sim.server`); }); }
    : () => createSim(say, { timestep: config.physicsTimestep, scene: sceneKey });
  const [sim, gltf] = await Promise.all([
    makeSim().then((s) => { T.sim = performance.now() - T.start; return s; }),
    loadGlb(`${base}apartment_visual.glb`, (x) => { bar.style.width = `${Math.round(x * 100)}%`; }).then((g) => { T.glb = performance.now() - T.start; return g; }),
  ]);
  const view = await createScene({ canvas, gltf, sim, frame: meta.frame, config, onProgress: say });
  sim.endSetup?.();                              // offsets measured against the closed pose; now the starting state
  const hasRobot = !!sim.robot;
  document.body.classList.toggle('robot', hasRobot);
  document.addEventListener('gesturestart', (e) => e.preventDefault());   // iOS Safari: no page pinch-zoom
  const hud = createHud(sim);

  // ---- robot: meshes, driver (local walker or remote commands), controls, follow camera
  let robot = null;
  if (hasRobot) robot = await setupRobot({ sim, view });
  const nav = hasRobot ? createNav({ sim, view, canvas }) : null;   // Python mode only (null in the browser-only mode)
  if (hasRobot && sim.remote) createSensors({ sim, view });         // shown once the server sends sensor messages (--sensors)
  // ghost robot + covariance ellipse: shown once the server sends state.est (--pose estimate)
  const estimate = hasRobot && sim.remote ? createEstimate({ sim, view, makeMeshes: robot.makeMeshes }) : null;
  // what the robot found that is not in the house model (same mode)
  const obstacles = hasRobot && sim.remote ? createObstacles({ sim, view, canvas, nav }) : null;
  T.ready = performance.now() - T.start;
  const ui = hasRobot ? null : createInteraction({ canvas, sim, view, config, partsMeta: meta.parts, hud });
  $('loading').remove();

  const maxSteps = config.maxSubstepsPerFrame, ts = sim.timestep;
  let last = performance.now(), acc = 0, settledFrames = 0, busy = false, simT = 0;
  async function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.1); last = now;
    if (robot) {
      robot.command();
      if (robot.walker && !busy) {               // local: run policy ticks until sim time catches up with wall time (<= ~12 ms of work per frame)
        busy = true;
        try {
          const w = robot.walker; simT += dt; const t0 = performance.now();
          if (simT < w.d.time) simT = w.d.time;
          while (w.d.time + w.policyDt <= simT && performance.now() - t0 < 12) await w.tick();
          if (w.d.time + w.policyDt <= simT) simT = w.d.time;     // too slow for real time: slow motion, no backlog
        } finally { busy = false; }
      }
    } else {
      ui.update(Math.min(dt, 0.05));
      let n = 0;
      if (sim.remote) { /* the server steps the physics; we only draw what it sends */ }
      else if (sim.settled() && !ui.active) { acc = 0; settledFrames++; } else settledFrames = 0;
      if (!sim.remote && settledFrames < 3) {       // keep stepping for a few frames after things settle so the last bit of motion is simulated
        acc += Math.min(dt, 0.05);
        while (acc >= ts && n < maxSteps) { sim.step(); acc -= ts; n++; }
        if (n === maxSteps) acc = 0;   // too slow for real time: run in slow motion instead of spiralling
      }
    }
    view.syncPoses();
    robot?.draw();
    estimate?.draw();
    view.render();
    hud.tick();
    robot?.hud(now);
    nav?.hud();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame((t) => { last = t; frame(t); });

  // read-only debug/test hooks
  window.__apt = {
    sim, view, ui, hud, config, timings: T, robot, nav, estimate, obstacles,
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

/** Robot in the apartment: draws it, drives it from the keyboard / on-screen sticks, follow camera, HUD lines. */
async function setupRobot({ sim, view }) {
  const F = view.F;
  let meshes, walker = null, torsoPose, makeMeshes = null;
  if (sim.remote) {
    say('Loading robot meshes…');
    const mj = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
    const { model, rootBody } = await loadRobotModel(mj, getBytes, sim.robot.root);
    const nameOf = (b) => mj.mj_id2name(model, 1, b);
    makeMeshes = () => createRobotMeshes({ mj, model, rootBody, F, poseOf: (b) => sim.poseByName(nameOf(b)) });
    meshes = makeMeshes();
    torsoPose = () => sim.poseByName(sim.robot.torso);
  } else {
    say('Loading policy…');
    ort.env.wasm.wasmPaths = new URL(`${base}ort/`, location.href).href; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
    const session = await ort.InferenceSession.create(`${base}bhl/policy_humanoid.onnx`, { executionProviders: ['wasm'] });
    walker = new Walker(sim.mj, sim.model, sim.data, cfg, ortSession(ort, session, cfg.num_observations));   // spawn = robot_spawn (qpos0)
    const root = sim.model.body_rootid[walker.torso];
    meshes = createRobotMeshes({ mj: sim.mj, model: sim.model, rootBody: root, F, poseOf: (b) => sim.poseOf(b) });
    torsoPose = () => sim.poseOf(walker.torso);
  }
  view.scene.add(meshes.group);

  const reset = () => {
    if (walker) { sim.reset(); walker.reset(); } else sim.send({ type: 'reset' });
    controls.clear();
  };
  const controls = createControls({ onReset: reset, onStop: () => (walker ? walker.stop() : sim.send({ type: 'stop' })) });
  $('reset').onclick = reset;

  // follow camera: switching it on puts the camera behind the robot (60 deg down, 3 m from the torso); after that it keeps its offset
  // to the torso (translation only, so the view does not swing with every turn; orbit freely). While following, the dollhouse cut
  // drops to config.dollhouse.followClipY (walls above it are not drawn), so walls between the camera and the robot do not hide it.
  const torsoGltf = () => { const p = torsoPose(); return p ? new THREE.Vector3(p[0], p[1], p[2]).applyMatrix4(F) : null; };
  const lastT = new THREE.Vector3();
  let follow = false;
  function setFollow(on) {
    follow = on; $('follow').classList.toggle('off', !on);
    view.setCut(on ? config.dollhouse.followClipY : null);
    const t = torsoGltf(), p = torsoPose();
    if (on && t) {
      const yaw = 2 * Math.atan2(p[6], p[3]);                          // torso heading (MuJoCo frame, about z)
      const back = new THREE.Vector3(-Math.cos(yaw), -Math.sin(yaw), 0).transformDirection(F);   // behind the robot, in glTF
      const el = THREE.MathUtils.degToRad(60), d = 3.0;
      view.controls.target.copy(t);
      view.camera.position.copy(t).addScaledVector(back, d * Math.cos(el)); view.camera.position.y += d * Math.sin(el);
      view.controls.update(); lastT.copy(t);
    }
  }
  $('follow').onclick = () => setFollow(!follow);
  addEventListener('keydown', (e) => { if (e.key.toLowerCase() === 'f' && !e.ctrlKey && !e.metaKey && !e.altKey) setFollow(!follow); });
  $('sticks').onclick = (e) => { document.body.classList.toggle('sticks'); e.target.classList.toggle('off', !document.body.classList.contains('sticks')); };

  let lastSent = 'stop', lastSentT = 0;
  const st = $('rst'), cmdEl = $('rcmd'), posEl = $('rpos');
  const api = {
    walker, meshes, makeMeshes, controls, setFollow, get follow() { return follow; },
    /** keyboard / sticks -> walk(); remote: sent when it changes and re-sent every 0.5 s while moving. 'stop' is sent once, when
     *  the keys are released: the server cancels a navigation goal on stop, so it must not be repeated while the robot navigates */
    command() {
      const a = controls.axes(), moving = a.x || a.y || a.w;
      const v = [a.x * CMD_LIMIT[0], a.y * CMD_LIMIT[1], a.w * CMD_LIMIT[2]];
      if (walker) { if (moving) walker.walk(...v); else walker.stop(); return; }
      const key = moving ? v.map((x) => x.toFixed(3)).join(',') : 'stop', now = performance.now();
      if (key !== lastSent || (moving && now - lastSentT > 500)) {
        sim.send(moving ? { type: 'walk', vx: v[0], vy: v[1], wz: v[2] } : { type: 'stop' }); lastSent = key; lastSentT = now;
      }
    },
    draw() {
      meshes.sync();
      if (follow) { const t = torsoGltf(); if (t) { const d = t.clone().sub(lastT); view.camera.position.add(d); view.controls.target.add(d); lastT.copy(t); } }
    },
    /** robot state for the HUD and tests: local from the walker, remote from the server's state messages */
    state() {
      if (walker) { const s = walker.state(); return { fallen: s.fallen, cmd: s.command, pos: s.pos, tilt: s.tiltDeg, yaw: s.yaw, torsoHeight: s.torsoHeight, time: s.time }; }
      const s = sim.robotState, b = sim.poseByName(sim.robot.root);           // pose from the 30 Hz body stream, the rest from 'state' (5 Hz)
      if (!s || !b) return null;
      const yaw = Math.atan2(2 * (b[3] * b[6] + b[4] * b[5]), 1 - 2 * (b[5] * b[5] + b[6] * b[6]));
      return { fallen: s.fallen, cmd: s.cmd, pos: [b[0], b[1], b[2]], tilt: s.tilt, yaw, torsoHeight: s.torso_height, time: sim.time() };
    },
    hud() {
      const s = api.state(); if (!s) return;
      st.textContent = s.fallen ? 'FALLEN - press R / Reset' : 'Berkeley Humanoid Lite'; st.classList.toggle('fallen', s.fallen);
      cmdEl.textContent = `cmd  ${s.cmd.map((v) => v.toFixed(2)).join('  ')}`;
      posEl.textContent = `pos  ${s.pos[0].toFixed(2)}  ${s.pos[1].toFixed(2)}   tilt ${s.tilt.toFixed(1)}°`;
    },
  };
  setFollow(true);
  return api;
}

main().catch((e) => { console.error(e); $('err').textContent = String(e?.message ?? e); });
