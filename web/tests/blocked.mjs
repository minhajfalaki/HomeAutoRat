// Browser check of 5e's blocked case: the robot is sent to a goal behind a box, reports 'blocked', the box is taken away with the viewer's own button, and the robot goes on.
//   python -m sim.server --box 2.7:5.88:0.4      (pose from the estimate: config/nav.yaml)
//   npx vite build; npx vite preview
//   CHROME_PATH=... node tests/blocked.mjs <out dir> <goal x:y> [seconds to wait before clearing]
// Saves frame_00001.jpg ... one every 0.2 s of the ROBOT's time (the simulation runs slower than real time), for a video:  ffmpeg -framerate 5 -i frame_%05d.jpg ...
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
const [out, goal, wait = '6'] = process.argv.slice(2); mkdirSync(out, { recursive: true }); const [gx, gy] = goal.split(':').map(Number);
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1000, height: 640 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e))); pg.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
let ok = true; const check = (pass, msg) => { ok &&= pass; console.log(`${pass ? 'ok  ' : 'FAIL'} ${msg}`); };
await pg.goto((process.env.BASE_URL || 'http://localhost:4173/') + '?physics=remote');
await pg.waitForFunction(() => window.__apt?.robot?.state() && window.__apt?.nav?.state && window.__apt?.obstacles?.data, null, { timeout: 240000, polling: 200 });
const get = () => pg.evaluate(() => { const a = window.__apt, s = a.robot.state(), n = a.nav.state; return { t: s.time, pos: [...s.pos], fallen: s.fallen, status: n.status, reason: n.reason, mode: n.mode, blocker: n.blocker, boxes: a.sim.boxes, line: document.getElementById('rnav').textContent }; });
const look = (x, y, h) => pg.evaluate(([x, y, h]) => { const v = window.__apt.view, V = v.camera.position.constructor, f = document.getElementById('follow'); if (f && !f.classList.contains('off')) f.click();
  v.camera.position.copy(new V(x, y - 0.25 * h, h).applyMatrix4(v.F)); v.controls.target.copy(new V(x, y, 0).applyMatrix4(v.F)); v.controls.update(); }, [x, y, h]);
let n = 0, next = -1, last = '';
const tick = async () => {
  const s = await get();
  if (s.t >= next) { next = Math.max(next, s.t) + 0.2; n += 1; await look((s.pos[0] + 2.7) / 2, (s.pos[1] + 5.6) / 2, 5.2); await pg.screenshot({ path: `${out}/frame_${String(n).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 80 }); }
  if (s.line !== last) { last = s.line; console.log(`  ${s.t.toFixed(1)} s  ${s.line}`); }
  return s;
};
const until = async (f, limit) => { const t0 = (await get()).t; let s; do { s = await tick(); await pg.waitForTimeout(30); } while (!f(s) && s.t - t0 < limit); return s; };
await pg.evaluate(([x, y]) => window.__apt.nav.setGoal(x, y, null), [gx, gy]);
let s = await until((s) => s.status === 'blocked', 70);
check(s.status === 'blocked', `reports blocked: ${s.reason}`); check(s.blocker?.type === 'object', `names an object at ${s.blocker?.centre?.map((v) => v.toFixed(2))}`);
const tb = s.t; s = await until((s) => s.t > tb + Number(wait), 20); check(s.status === 'blocked', 'still waiting before the box is cleared');
await pg.locator('#boxlist button').first().click(); s = await until((s) => !s.boxes[0].there, 5); check(!s.boxes[0].there, 'the button took the box away'); const tc = s.t;
s = await until((s) => s.status === 'walking', 40); check(s.status === 'walking', `goes on by itself ${(s.t - tc).toFixed(1)} s after the box was cleared`);
s = await until((s) => !['walking', 'planning'].includes(s.status), 60); check(s.status === 'arrived', `ends: ${s.status} ${s.reason}`); check(!s.fallen, 'robot upright');
const t1 = s.t; await until((s) => s.t > t1 + 1.5, 5);
check((await pg.locator('#boxlist button').first().textContent()).startsWith('Put back'), 'the button now offers to put the box back');
check(!errors.length, `no page errors ${errors.slice(0, 3)}`); console.log(`${n} frames`); await b.close(); process.exit(ok ? 0 : 1);
