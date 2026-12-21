// Parity: replay the Python fixture (tests/data/parity_policy_humanoid.npz: upstream's observations and joint targets) through the
// JS PolicyRunner + onnxruntime-web, and compare actions. Node only, no browser.   node tests/walk_parity.mjs
import { readFileSync } from 'node:fs';
import { inflateRawSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import * as ort from 'onnxruntime-web';
import { PolicyRunner, ortSession, buildObservation } from '../src/walk/walker.js';

const here = dirname(fileURLToPath(import.meta.url));
const cfg = JSON.parse(readFileSync(join(here, '../src/walk/policy_humanoid.json'), 'utf8'));

/** minimal .npz reader (zip with stored or deflated .npy members, float32 C-order) */
function readNpz(path) {
  const b = readFileSync(path), out = {};
  let o = 0;
  while (o + 4 <= b.length && b.readUInt32LE(o) === 0x04034b50) {
    const method = b.readUInt16LE(o + 8), nlen = b.readUInt16LE(o + 26), xlen = b.readUInt16LE(o + 28);
    let csz = b.readUInt32LE(o + 18);
    if (csz === 0xffffffff) csz = Number(b.readBigUInt64LE(o + 30 + nlen + 4 + 8));   // zip64 extra: id, size, uncompressed, compressed
    const name = b.toString('utf8', o + 30, o + 30 + nlen).replace(/\.npy$/, '');
    const raw = b.subarray(o + 30 + nlen + xlen, o + 30 + nlen + xlen + csz);
    const npy = method === 0 ? raw : inflateRawSync(raw);
    const hlen = npy.readUInt16LE(8), header = npy.toString('latin1', 10, 10 + hlen);
    if (!header.includes("'<f4'")) throw new Error(`${name}: expected float32`);
    const shape = header.match(/'shape': \(([^)]*)\)/)[1].split(',').filter(Boolean).map(Number);
    const data = new Float32Array(npy.buffer.slice(npy.byteOffset + 10 + hlen, npy.byteOffset + npy.length));
    out[name] = { shape, data }; o += 30 + nlen + xlen + csz;
  }
  return out;
}

ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(join(here, '../public/bhl/policy_humanoid.onnx'), { executionProviders: ['wasm'] });
const runner = new PolicyRunner(cfg, ortSession(ort, session, cfg.num_observations));
const fx = readNpz(join(here, '../../tests/data/parity_policy_humanoid.npz'));
const refObs = readNpz(join(here, '../../tests/data/parity_obs_humanoid.npz')).obs.data;
const [T, W] = fx.obs.shape, A = fx.actions.data, N = 22;
const row = (t) => fx.obs.data.subarray(t * W, (t + 1) * W);   // quat 4, gyro 3, joint pos 22, joint vel 22, mode 1, command 3
const prevOf = (t) => Float32Array.from({ length: N }, (_, i) => t === 0 ? 0 : (A[(t - 1) * N + i] - runner.defaults[i]) / runner.scale);
let obsWorst = 0, tfWorst = 0, freeWorst = 0;
// (1) observation builder vs the Python one, previous action = upstream's own
for (let t = 0; t < T; t++) {
  const r = row(t), o = buildObservation(r.subarray(52, 55), r.subarray(4, 7), r.subarray(0, 4), r.subarray(7, 29), r.subarray(29, 51), prevOf(t), runner.defaults);
  for (let i = 0; i < 75; i++) obsWorst = Math.max(obsWorst, Math.abs(o[i] - refObs[t * 75 + i]));
}
// (2) teacher-forced targets vs upstream, and (3) free-running chain (our own previous actions)
for (const [mode, free] of [['tf', false], ['free', true]]) {
  runner.reset();
  for (let t = 0; t < T; t++) {
    const r = row(t);
    if (!free) runner.prev = prevOf(t);
    const { target } = await runner.act(r.subarray(52, 55), r.subarray(4, 7), r.subarray(0, 4), r.subarray(7, 29), r.subarray(29, 51));
    for (let i = 0; i < N; i++) { const e = Math.abs(target[i] - A[t * N + i]); if (mode === 'tf') tfWorst = Math.max(tfWorst, e); else freeWorst = Math.max(freeWorst, e); }
  }
}
console.log(`observation builder vs Python: max diff ${obsWorst.toExponential(2)} (limit 1e-6)`);
console.log(`targets, upstream's own previous action: max diff ${tfWorst.toExponential(2)} (limit 5e-5; onnxruntime-web vs native kernels)`);
console.log(`targets, free-running chain: max diff ${freeWorst.toExponential(2)} (informational: differences compound through the previous-action feedback)`);
const ok = obsWorst < 1e-6 && tfWorst < 5e-5;
console.log(`${ok ? 'PASS' : 'FAIL'}: ${T} ticks`);
process.exit(ok ? 0 : 1);
