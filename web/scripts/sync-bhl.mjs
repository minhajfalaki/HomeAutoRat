// Copies the Berkeley Humanoid Lite robot (MJCF + meshes, CC BY-SA 4.0) and the policy (.onnx, MIT) from the
// third_party submodule into public/bhl/, so the browser can load them. Same layout fix as tools/bhl/setup_upstream.py:
// the MJCF says meshdir="assets" and files "merged/*.stl", the repo keeps them in meshes/.
// Output is gitignored. The robot assets keep their licence file and an ATTRIBUTION.md in the same folder.
import { cpSync, mkdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const up = join(root, 'third_party/Berkeley-Humanoid-Lite');
const A = join(up, 'source/berkeley_humanoid_lite_assets');
const R = join(A, 'data/robots/berkeley_humanoid/berkeley_humanoid_lite');
const out = join(root, 'web/public/bhl');
const need = [join(R, 'mjcf/berkeley_humanoid_lite.xml'), join(R, 'mjcf/bhl_scene.xml'), join(up, 'checkpoints/policy_humanoid.onnx'), join(A, 'LICENCE')];
for (const f of need) if (!existsSync(f)) throw new Error(`missing ${f}: run  uv run python tools/bhl/setup_upstream.py  (fetches the submodules)`);
mkdirSync(join(out, 'mjcf/assets/merged'), { recursive: true });
cpSync(join(R, 'mjcf/berkeley_humanoid_lite.xml'), join(out, 'mjcf/berkeley_humanoid_lite.xml'));
cpSync(join(R, 'mjcf/bhl_scene.xml'), join(out, 'mjcf/bhl_scene.xml'));
// only the meshes the MJCF names
const files = new Set([...readFileSync(join(R, 'mjcf/berkeley_humanoid_lite.xml'), 'utf8').matchAll(/file="([^"]+)"/g)].map((m) => m[1]));
for (const f of files) cpSync(join(R, 'meshes', f.replace(/^merged\//, '')), join(out, 'mjcf/assets', f));
cpSync(join(up, 'checkpoints/policy_humanoid.onnx'), join(out, 'policy_humanoid.onnx'));
cpSync(join(A, 'LICENCE'), join(out, 'LICENCE'));
writeFileSync(join(out, 'ATTRIBUTION.md'),
  '# Attribution\n\nRobot model (mjcf/, STL meshes): Berkeley Humanoid Lite, HybridRobotics, CC BY-SA 4.0 (see LICENCE).\n' +
  'Source: https://github.com/HybridRobotics/Berkeley-Humanoid-Lite (assets submodule). Copied unmodified.\n' +
  'Policy (policy_humanoid.onnx): same repository, MIT licence. Copied unmodified.\n');
console.log(`synced bhl: ${files.size} meshes + 2 MJCF + policy into web/public/bhl`);
// onnxruntime-web runtime files, served locally (single-thread build: no COOP/COEP headers needed)
mkdirSync(join(out, '../ort'), { recursive: true });
for (const f of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) cpSync(join(root, 'web/node_modules/onnxruntime-web/dist', f), join(out, '../ort', f));
