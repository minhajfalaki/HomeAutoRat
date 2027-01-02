// Copies the generated files of a house into public/ so Vite serves/bundles them. Runs before dev and build.
// The house: `node scripts/sync-assets.mjs --house <name or path>`, else the environment variable ROBORAT_HOUSE, else config/house.yaml. Its files come from
// houses/<name>/build/web (tools/house/build.py). A private house is not in the repository: where the package of the default house is missing (the GitHub Pages
// build), the files committed before there were packages are used.
//   public/model/scene_bhl_apartment.xml + apartment.xml   the robot scene (default page)
//   public/model/scene_test.xml + apartment_test_actuators.xml   the door test scene (?scene=test)
//   public/model/bhl/   the robot MJCF + meshes from model/bhl/ (CC BY-SA 4.0, with LICENCE and ATTRIBUTION.md; built by
//                       tools/bhl/setup_upstream.py). The scene's <model file="bhl/..."> resolves against it. All gitignored.
import { cpSync, mkdirSync, existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { basename, dirname, join, resolve } from 'node:path';
const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const pub = join(root, 'web', 'public');
mkdirSync(join(pub, 'model'), { recursive: true });
const at = process.argv.indexOf('--house');
const named = at > 0 ? process.argv[at + 1] : process.env.ROBORAT_HOUSE;
const house = named || /^house:\s*(\S+)/m.exec(readFileSync(join(root, 'config/house.yaml'), 'utf-8'))[1];
const pkg = basename(house) === house && !existsSync(join(house, 'house.yaml')) ? join(root, 'houses', house) : resolve(house);
const built = join(pkg, 'build', 'web'), fromHouse = existsSync(join(built, 'parts.json'));
if (!fromHouse && (named || existsSync(join(pkg, 'house.yaml')))) throw new Error(`${built} is missing: run  python tools/house/build.py ${house}`);
const files = fromHouse ? ['apartment_visual.glb', 'parts.json', 'model/scene_test.xml', 'model/apartment.xml', 'model/apartment_test_actuators.xml', 'model/scene_bhl_apartment.xml'].map((f) => [join(built, f), f]) : [
  ['assets/apartment_visual.glb', 'apartment_visual.glb'],
  ['model/scene_test.xml', 'model/scene_test.xml'],
  ['model/apartment.xml', 'model/apartment.xml'],
  ['model/apartment_test_actuators.xml', 'model/apartment_test_actuators.xml'],
  ['model/scene_bhl_apartment.xml', 'model/scene_bhl_apartment.xml'],
];
for (const [src, dst] of files) {
  const from = fromHouse ? src : join(root, src);
  if (!existsSync(from)) throw new Error('missing ' + from);
  cpSync(from, join(pub, dst));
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
console.log(fromHouse ? `house ${basename(pkg)}:` : 'no house package, the committed files:', 'synced', files.length, 'files + model/bhl (', list.length, 'robot files) into web/public');
