// Real-browser test of the apartment viewer with the robot (index.html, default scene), Local (WASM) or Remote (Python) physics.
// Loads the page, checks the robot is drawn and the parts are in their starting state, holds W then Q (keyboard, as a person would),
// checks the robot moved/turned without falling and that the follow camera kept the robot at the centre of the view.
//   npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome> BASE_URL=http://localhost:4173/ node tests/apartment_robot.mjs [local|remote] [screenshot.png]
//   (remote: start  uv run python -m sim.server  first)
import { chromium } from 'playwright-core';
const mode = process.argv[2] === 'remote' ? 'remote' : 'local';
const url = (process.env.BASE_URL || 'http://localhost:4173/') + (mode === 'remote' ? '?physics=remote' : '');
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1000, height: 700 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e))); pg.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
const t0 = Date.now();
await pg.goto(url); await pg.waitForFunction(() => window.__apt?.robot?.state(), null, { timeout: 240000, polling: 200 });
console.log(`${mode}: loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const st = () => pg.evaluate(() => window.__apt.robot.state());
const info = await pg.evaluate(() => {
  const a = window.__apt, open = a.sim.parts.filter((p) => a.sim.frac(p) > 0.5).map((p) => p.name);
  return { meshes: a.robot.meshes.count, follow: a.robot.follow, open, parts: a.sim.parts.length };
});
let ok = info.meshes > 0 && info.follow && info.open.length === 7;
console.log(`${ok ? 'ok  ' : 'FAIL'} robot meshes ${info.meshes}, follow ${info.follow}, ${info.parts} parts, open at start: ${info.open.join(' ')}`);
if (mode === 'remote') {                                 // the server keeps running between page loads: put the robot back at its spawn
  const tr = (await st()).time; await pg.keyboard.press('r');
  await pg.waitForFunction((t) => { const s = window.__apt.robot.state(); return s.time < t - 0.5 || Math.hypot(s.pos[0] - window.__apt.sim.spawn[0], s.pos[1] - window.__apt.sim.spawn[1]) < 0.05; }, tr, { timeout: 30000, polling: 100 });
}
{ const tw = (await st()).time; await pg.waitForFunction((t) => window.__apt.robot.state().time >= t, tw + 1.5, { timeout: 60000, polling: 100 }); }
for (const [key, label, want, hold] of [['w', 'forward', 0.4, 2.5], ['q', 'turn', 0.8, 2.0]]) {
  const s0 = await st(); await pg.keyboard.down(key);
  await pg.waitForFunction((t) => window.__apt.robot.state().time >= t, s0.time + hold, { timeout: 120000, polling: 100 });
  await pg.keyboard.up(key); await pg.keyboard.press(' ');
  const s1 = await st();
  const dist = Math.hypot(s1.pos[0] - s0.pos[0], s1.pos[1] - s0.pos[1]), dyaw = Math.abs(Math.atan2(Math.sin(s1.yaw - s0.yaw), Math.cos(s1.yaw - s0.yaw)));
  const moved = key === 'q' ? dyaw : dist, pass = moved >= want && !s1.fallen; ok &&= pass;
  console.log(`${pass ? 'ok  ' : 'FAIL'} ${label}: ${key === 'q' ? dyaw.toFixed(2) + ' rad' : dist.toFixed(2) + ' m'} in ${(s1.time - s0.time).toFixed(1)} sim s, fallen=${s1.fallen}, tilt ${s1.tilt.toFixed(1)}`);
}
// follow camera: the orbit target sits on the torso (glTF frame), within a few cm
const cam = await pg.evaluate(() => {
  const a = window.__apt, t = a.view.controls.target, s = a.robot.state(), F = a.view.F.elements;
  const p = [s.pos[0], s.pos[1], 0.6];                         // torso roughly 0.6 m above the base frame
  const g = [F[0] * p[0] + F[4] * p[1] + F[8] * p[2] + F[12], F[1] * p[0] + F[5] * p[1] + F[9] * p[2] + F[13], F[2] * p[0] + F[6] * p[1] + F[10] * p[2] + F[14]];
  return { horiz: Math.hypot(t.x - g[0], t.z - g[2]) };
});
const camOk = cam.horiz < 0.25; ok &&= camOk;
console.log(`${camOk ? 'ok  ' : 'FAIL'} follow camera target ${cam.horiz.toFixed(3)} m from the robot (horizontal)`);
if (process.argv[3]) await pg.screenshot({ path: process.argv[3] });
console.log(`hud: ${(await pg.locator('#simstat').textContent())} | ${(await pg.locator('#rpos').textContent())}`);
if (errors.length) { console.log('page errors:', errors.slice(0, 5)); ok = false; }
await b.close(); process.exit(ok ? 0 : 1);
