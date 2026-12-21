// Real-browser test of walk.html: loads the robot and policy, then holds W, A, Q in turn (after standing >1 s, the case that used to stall)
// and checks the robot moved and did not fall. Run against a served build:  npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome executable>  BASE_URL=http://localhost:4173/walk.html  node tests/walk_browser.mjs [screenshot.png]
import { chromium } from 'playwright-core';
const exe = process.env.CHROME_PATH, url = process.env.BASE_URL || 'http://localhost:4173/walk.html';
const b = await chromium.launch({ executablePath: exe, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 900, height: 600 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e))); pg.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
const t0 = Date.now();
await pg.goto(url); await pg.waitForFunction(() => window.__walk, null, { timeout: 180000 });
console.log(`loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const st = () => pg.evaluate(() => { const s = window.__walk.state(); return { t: s.time, pos: s.pos, yaw: s.yaw, fallen: s.fallen, tilt: s.tiltDeg }; });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await pg.waitForFunction(() => window.__walk.state().time >= 1.5, null, { timeout: 60000, polling: 100 });   // stand > 1 s
let ok = true;
// each key is held for N simulated seconds (the page can run slower than real time in headless software GL)
for (const [key, label, wantMove, hold] of [['w', 'forward', 1.0, 5], ['s', 'back', 1.0, 5], ['a', 'left', 0.6, 5], ['d', 'right', 0.6, 5], ['q', 'turn', 1.0, 2]]) {
  const s0 = await st(); await pg.keyboard.down(key);
  await pg.waitForFunction((t) => window.__walk.state().time >= t, s0.t + hold, { timeout: 120000, polling: 100 });
  await pg.keyboard.up(key); const s1 = await st();
  const dist = Math.hypot(s1.pos[0] - s0.pos[0], s1.pos[1] - s0.pos[1]), dyaw = Math.abs(Math.atan2(Math.sin(s1.yaw - s0.yaw), Math.cos(s1.yaw - s0.yaw)));
  const moved = key === 'q' ? dyaw : dist; const pass = moved >= wantMove && !s1.fallen; ok &&= pass;
  console.log(`${pass ? 'ok  ' : 'FAIL'} ${label}: moved ${key === 'q' ? dyaw.toFixed(2) + ' rad' : dist.toFixed(2) + ' m'} in ${(s1.t - s0.t).toFixed(1)} sim s, fallen=${s1.fallen}, tilt ${s1.tilt.toFixed(1)}`);
  await pg.keyboard.press(' ');                          // stop and stand again > 1 s (simulated) before the next key
  const ts = (await st()).t; await pg.waitForFunction((t) => window.__walk.state().time >= t, ts + 1.5, { timeout: 60000, polling: 100 });
}
if (process.argv[2]) await pg.screenshot({ path: process.argv[2] });
console.log(`hud: ${(await pg.locator('#sim').textContent())}`);
if (errors.length) { console.log('page errors:', errors.slice(0, 5)); ok = false; }
await b.close(); process.exit(ok ? 0 : 1);
