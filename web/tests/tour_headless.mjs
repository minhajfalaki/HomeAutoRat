// Browser-mode room tour in Node: the page's own pieces (src/scene_files.js loading model/scene_bhl_apartment.xml + model/bhl with the
// starting state, src/walk/walker.js with the ONNX policy in onnxruntime-web) driven over the same waypoints as tools/tour_walk.py
// (exported to work/tour/routes.json), with the same driver (pure pursuit, look-ahead 0.4 m, vx 0.4, turn in place over 0.5 rad).
// PASS = no fall and every waypoint reached; contacts with anything but the floor are counted, as in Python.
//   npm run sync && (cd .. && .venv/Scripts/python.exe tools/tour_walk.py --export-routes) && node tests/tour_headless.mjs [name ...]
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import * as ort from 'onnxruntime-web';
import loadMujoco from '@mujoco/mujoco';
import { Walker, ortSession, CMD_LIMIT } from '../src/walk/walker.js';
import { writeSceneFiles, resetScene } from '../src/scene_files.js';

const here = dirname(fileURLToPath(import.meta.url)), pub = join(here, '../public'), root = join(here, '../..');
const cfg = JSON.parse(readFileSync(join(here, '../src/walk/policy_humanoid.json'), 'utf8'));
const R = JSON.parse(readFileSync(join(root, 'work/tour/routes.json'), 'utf8'));
const only = process.argv.slice(2);
const wrap = (a) => ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const mj = await loadMujoco();
const entry = await writeSceneFiles(mj, async (p) => readFileSync(join(pub, p)), 'robot');
const model = mj.MjModel.from_xml_path(entry);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(join(pub, 'bhl/policy_humanoid.onnx'), { executionProviders: ['wasm'] });
const OBJ = { body: 1, joint: 3, geom: 5 };
const floorish = new Set(); for (let g = 0; g < model.ngeom; g++) { const n = mj.mj_id2name(model, OBJ.geom, g) || ''; if (n.startsWith('floor') || n.startsWith('step')) floorish.add(g); }
const doors = ['door_01', 'door_02', 'door_03', 'door_04', 'door_05', 'door_06'].map((n) => [n, model.jnt_qposadr[mj.mj_name2id(model, OBJ.joint, n)]]);

async function runTour(t) {
  const data = new mj.MjData(model);
  resetScene(mj, model, data);
  const w = new Walker(mj, model, data, cfg, ortSession(ort, session, cfg.num_observations));   // spawn = robot_spawn, yaw 0
  const rootBody = model.body_rootid[w.torso];
  const robotGeom = (g) => model.body_rootid[model.geom_bodyid[g]] === rootBody;
  const st = { maxTilt: 0, minH: 9, contacts: {}, n: 0 };
  const d0 = doors.map(([, a]) => data.qpos[a]), dmax = doors.map(() => 0);
  async function tick() {
    await w.tick(); const s = w.state();
    st.maxTilt = Math.max(st.maxTilt, s.tiltDeg); st.minH = Math.min(st.minH, s.torsoHeight);
    for (let i = 0; i < data.ncon; i++) {
      const c = data.contact.get ? data.contact.get(i) : data.contact[i];
      const r1 = robotGeom(c.geom1), r2 = robotGeom(c.geom2); if (r1 === r2) continue;
      const [rg, og] = r1 ? [c.geom1, c.geom2] : [c.geom2, c.geom1]; if (floorish.has(og)) continue;
      const key = `${mj.mj_id2name(model, OBJ.body, model.geom_bodyid[rg])}->${mj.mj_id2name(model, OBJ.body, model.geom_bodyid[og]) || 'world'}`;
      st.contacts[key] = (st.contacts[key] || 0) + 1; st.n++;
    }
    doors.forEach(([, a], k) => { dmax[k] = Math.max(dmax[k], Math.abs(data.qpos[a] - d0[k]) * 180 / Math.PI); });
    return s;
  }
  async function segment(a, b, mode, limit = 30) {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / L, (b[1] - a[1]) / L], tEnd = data.time + limit;
    while (data.time < tEnd) {
      const s = await tick(); if (s.fallen) return 'fell';
      const along = (s.pos[0] - a[0]) * u[0] + (s.pos[1] - a[1]) * u[1];
      if (L - along < 0.15) return 'ok';
      const k = Math.min(L, Math.max(along, 0) + R.look_ahead), look = [a[0] + u[0] * k, a[1] + u[1] * k];
      const rev = mode === 'rev', want = Math.atan2(look[1] - s.pos[1], look[0] - s.pos[0]) + (rev ? Math.PI : 0);
      const err = wrap(want - s.yaw), wz = clip(2 * err, -CMD_LIMIT[2], CMD_LIMIT[2]);
      if (Math.abs(err) > 0.5) w.walk(0, 0, wz); else w.walk(rev ? -R.vx : R.vx, 0, wz);
    }
    return 'timeout';
  }
  async function settle(sec) { w.stop(); const tEnd = data.time + sec; while (data.time < tEnd) if ((await tick()).fallen) return 'fell'; return 'ok'; }
  const P = t.points, M = t.modes, legs = [], t0 = performance.now();
  let res = await settle(0.5);
  for (let i = 1; i < P.length && res === 'ok'; i++) { res = await segment(P[i - 1], P[i], M[i] === 'rev_back' ? 'fwd' : M[i]); legs.push(res); }
  if (res === 'ok') res = await settle(1.0);
  for (let i = P.length - 1; i > 0 && res === 'ok'; i--) { res = await segment(P[i], P[i - 1], M[i] === 'rev_back' ? 'rev' : M[i]); legs.push(res); }
  if (res === 'ok') res = await settle(1.0);
  const s = w.state();
  return { name: t.name, room: t.room, result: res === 'ok' ? 'PASS' : 'FAIL', why: res === 'ok' ? '' : res, legs, sim_s: +data.time.toFixed(1),
    wall_s: +((performance.now() - t0) / 1000).toFixed(1), max_tilt_deg: +st.maxTilt.toFixed(1), min_torso_height_m: +st.minH.toFixed(3),
    contact_ticks: st.n, contacts: st.contacts, end_error_m: +Math.hypot(s.pos[0] - P[0][0], s.pos[1] - P[0][1]).toFixed(3),
    doors_pushed_deg: Object.fromEntries(doors.map(([n], k) => [n, +dmax[k].toFixed(1)]).filter(([, v]) => v >= 1)) };
}

const out = {}; let allOk = true;
for (const t of R.tours) {
  if (only.length && !only.includes(t.name)) continue;
  const r = await runTour(t); out[t.name] = r; allOk &&= r.result === 'PASS';
  console.log(`${r.result}  ${r.name.padEnd(18)} ${r.why.padEnd(8)} tilt<=${r.max_tilt_deg} h>=${r.min_torso_height_m} contacts=${r.contact_ticks} doors pushed ${JSON.stringify(r.doors_pushed_deg)} (${r.sim_s} s sim, ${r.wall_s} s wall)`);
}
writeFileSync(join(root, 'work/tour/results_js.json'), JSON.stringify(out, null, 1));
process.exit(allOk ? 0 : 1);
