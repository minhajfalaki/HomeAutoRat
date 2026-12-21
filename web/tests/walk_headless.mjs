// The Phase 1 done-test in Node: MuJoCo WASM + onnxruntime-web + src/walk/walker.js, flat floor, random command every 3 s for 60 s.
//   node tests/walk_headless.mjs [seed] [seconds]      (needs  npm run sync  first, for public/bhl)
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, relative } from 'node:path';
import * as ort from 'onnxruntime-web';
import loadMujoco from '@mujoco/mujoco';
import { Walker, ortSession, CMD_LIMIT } from '../src/walk/walker.js';

const here = dirname(fileURLToPath(import.meta.url)), pub = join(here, '../public/bhl');
const cfg = JSON.parse(readFileSync(join(here, '../src/walk/policy_humanoid.json'), 'utf8'));
const seed = Number(process.argv[2] ?? 0), seconds = Number(process.argv[3] ?? 60), every = 3;
const rng = (a) => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const rand = rng(seed + 1);

const mj = await loadMujoco();
mj.FS.mkdir('/bhl'); mj.FS.mkdir('/bhl/mjcf');
(function copy(dir) {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f), rel = '/bhl/' + relative(pub, p).split('\\').join('/');
    if (statSync(p).isDirectory()) { mj.FS.mkdir(rel); copy(p); } else if (/\.(xml|stl)$/.test(f)) mj.FS.writeFile(rel, readFileSync(p));
  }
})(join(pub, 'mjcf'));
const model = mj.MjModel.from_xml_path('/bhl/mjcf/bhl_scene.xml');
model.opt.timestep = cfg.physics_dt;
const data = new mj.MjData(model);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(join(pub, 'policy_humanoid.onnx'), { executionProviders: ['wasm'] });
const w = new Walker(mj, model, data, cfg, ortSession(ort, session, cfg.num_observations));

let maxTilt = 0, minH = 9; const t0 = performance.now();
for (let i = 0; i < Math.floor(seconds / every); i++) {
  const cmd = CMD_LIMIT.map((l) => (2 * rand() - 1) * l); w.walk(...cmd);
  for (let k = 0; k < Math.round(every / w.policyDt); k++) {
    await w.tick(); const s = w.state(); maxTilt = Math.max(maxTilt, s.tiltDeg); minH = Math.min(minH, s.torsoHeight);
    if (s.fallen) { console.log(`FELL at t=${s.time.toFixed(2)}s during cmd #${i} [${cmd.map((v) => v.toFixed(2))}] tilt=${s.tiltDeg.toFixed(1)} height=${s.torsoHeight.toFixed(3)}`); process.exit(1); }
  }
}
const s = w.state(), wall = (performance.now() - t0) / 1000;
console.log(`seed ${seed}: ${seconds}s, no fall. max tilt ${maxTilt.toFixed(1)} deg, min torso height ${minH.toFixed(3)} m (limit ${w.fallHeight.toFixed(3)}), end pos [${s.pos.slice(0, 2).map((v) => v.toFixed(2))}], ${wall.toFixed(1)} s wall (${(seconds / wall).toFixed(2)}x real time)`);
