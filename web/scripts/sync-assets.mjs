// Copies the generated model files into public/ so Vite serves/bundles them. Runs before dev and build.
import { cpSync, mkdirSync, existsSync } from 'node:fs';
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
];
for (const [src, dst] of files) {
  if (!existsSync(join(root, src))) throw new Error('missing ' + src);
  cpSync(join(root, src), join(pub, dst));
}
console.log('synced', files.length, 'files into web/public');
