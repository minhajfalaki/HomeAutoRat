// Copies the generated model files into public/ so Vite serves/bundles them. Runs before dev and build.
//   public/model/scene_bhl_apartment.xml + apartment.xml   the robot scene (default page)
//   public/model/scene_test.xml + apartment_test_actuators.xml   the door test scene (?scene=test)
//   public/model/bhl/   the robot MJCF + meshes from model/bhl/ (CC BY-SA 4.0, with LICENCE and ATTRIBUTION.md; built by
//                       tools/bhl/setup_upstream.py). The scene's <model file="bhl/..."> resolves against it. All gitignored.
import { cpSync, mkdirSync, existsSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const pub = join(root, 'web', 'public');
mkdirSync(join(pub, 'model'), { recursive: true });
const files = [
  ['assets/apartment_visual.glb', 'apartment_visual.glb'],
  ['model/scene_test.xml', 'model/scene_test.xml'],
  ['model/apartment.xml', 'model/apartment.xml'],
  ['model/apartment_test_actuators.xml', 'model/apartment_test_actuators.xml'],
  ['model/scene_bhl_apartment.xml', 'model/scene_bhl_apartment.xml'],
];
for (const [src, dst] of files) {
  if (!existsSync(join(root, src))) throw new Error('missing ' + src);
  cpSync(join(root, src), join(pub, dst));
}
const bhl = join(root, 'model/bhl');
if (!existsSync(join(bhl, 'berkeley_humanoid_lite.xml'))) throw new Error('missing model/bhl/: run  python tools/bhl/setup_upstream.py --mirror-only');
const list = [];                       // every file the browser has to put into MuJoCo's virtual file system, for sim.js
(function walk(dir, rel) {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f), r = rel ? `${rel}/${f}` : f;
    if (statSync(p).isDirectory()) walk(p, r);
    else if (/\.(xml|stl)$/i.test(f) || f === 'LICENCE' || f === 'ATTRIBUTION.md') { mkdirSync(join(pub, 'model/bhl', rel), { recursive: true }); cpSync(p, join(pub, 'model/bhl', r)); if (/\.(xml|stl)$/i.test(f)) list.push(r); }
  }
})(bhl, '');
writeFileSync(join(pub, 'model/bhl/files.json'), JSON.stringify(list));
console.log('synced', files.length, 'files + model/bhl (', list.length, 'robot files) into web/public');
