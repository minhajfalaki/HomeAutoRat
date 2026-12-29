// Real-browser test of the obstacle layers (SPEC_CHANGING_HOME 5d) and the gate's screenshots. Python physics on the estimated pose, with boxes that the
// house model does not have:
//   npm run build && npx vite preview --port 4173
//   .venv/Scripts/python.exe -m sim.server --pose estimate --box X:Y:SIZE [--box ...]        (first)
//   CHROME_PATH=<chrome> BASE_URL=http://localhost:4173/ node tests/obstacles.mjs OUT_DIR x:y[:yaw_deg] [x:y[:yaw_deg] ...]
// Sends the goals one after the other. Saves live.png (first live cells), changes_N.png (each time a new change appears), end.png (after the last goal).
// Checks: every box ended up as a change within 0.25 m of its centre, no change is elsewhere, both check boxes hide their layer.
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
const [out, ...gs] = process.argv.slice(2); mkdirSync(out, { recursive: true });
const goals = gs.map((g) => g.split(':').map(Number));
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1200, height: 800 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e))); pg.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
let ok = true; const check = (pass, msg) => { ok &&= pass; console.log(`${pass ? 'ok  ' : 'FAIL'} ${msg}`); };
await pg.goto((process.env.BASE_URL || 'http://localhost:4173/') + '?physics=remote');
await pg.waitForFunction(() => window.__apt?.robot?.state() && window.__apt?.nav?.state && window.__apt?.obstacles?.data, null, { timeout: 240000, polling: 200 });
const get = () => pg.evaluate(() => { const a = window.__apt, s = a.robot.state(), d = a.obstacles.data; return { t: s.time, pos: [...s.pos], yaw: s.yaw, fallen: s.fallen, status: a.nav.state.status, reason: a.nav.state.reason, live: d.live.length, liveAt: d.live[0], changes: d.changes, boxes: a.sim.boxes }; });
/** look down on (x, y) from `h` metres above, slightly from the south */
const shot = async (name, x, y, h = 4) => {
  await pg.evaluate(([x, y, h]) => { const v = window.__apt.view, V = v.camera.position.constructor, f = document.getElementById('follow'); if (f && !f.classList.contains('off')) f.click();
    v.camera.position.copy(new V(x, y - 0.35 * h, h).applyMatrix4(v.F)); v.controls.target.copy(new V(x, y, 0).applyMatrix4(v.F)); v.controls.update(); }, [x, y, h]);
  await pg.waitForTimeout(1500); await pg.screenshot({ path: `${out}/${name}.png` }); console.log(`saved ${name}.png`);
};
let seen = 0, liveShot = false;
const watch = async () => {
  const s = await get();
  if (!liveShot && s.live >= 8) { liveShot = true; await shot('live', (s.pos[0] + s.liveAt[0]) / 2, (s.pos[1] + s.liveAt[1]) / 2, 3); }
  if (s.changes.length > seen) { seen = s.changes.length; const c = s.changes.at(-1); await shot(`changes_${seen}`, c.centre[0], c.centre[1], 3); }
  return s;
};
for (const [x, y, yaw] of goals) {
  const t0 = (await get()).t; let s;
  await pg.evaluate(([x, y, yaw]) => window.__apt.nav.setGoal(x, y, yaw), [x, y, yaw === undefined ? null : yaw * Math.PI / 180]);
  for (const w0 = Date.now(); Date.now() - w0 < 900000;) { await pg.waitForTimeout(400); s = await watch(); if (s.t > t0 + 1 && !['planning', 'walking'].includes(s.status)) break; }
  console.log(`goal ${x}, ${y}: ${s.status} ${s.reason ?? ''} after ${(s.t - t0).toFixed(1)} s, at ${s.pos.slice(0, 2).map((v) => v.toFixed(2))}; ${s.live} live cells, ${s.changes.length} changes`);
  const t1 = s.t; while ((await watch()).t < t1 + 4) await pg.waitForTimeout(300);          // stands a moment: what it sees can become a change
}
const e = await get(); const mid = [0, 1].map((i) => (Math.min(e.pos[i], ...e.changes.map((c) => c.centre[i])) + Math.max(e.pos[i], ...e.changes.map((c) => c.centre[i]))) / 2);
await shot('end', ...mid, 7);
for (const c of e.changes) console.log(`  change #${c.id} at ${c.centre.map((v) => v.toFixed(2))}, ${Math.round(100 * c.top)} cm high, first seen ${c.t_first} s`);
const near = (p, c) => Math.hypot(p[0] - c.centre[0], p[1] - c.centre[1]) < 0.25;
for (const x of e.boxes) check(e.changes.some((c) => near(x.pos, c)), `${x.name} at ${x.pos.slice(0, 2)} is on the map as a change`);
const extra = e.changes.filter((c) => !e.boxes.some((x) => near(x.pos, c))); check(!extra.length, `changes where nothing was added: ${extra.length}`);
const tog = await pg.evaluate(() => ['live', 'changes'].map((k) => { const cb = document.getElementById(`obs_${k}`); cb.click(); const v = window.__apt.obstacles.show[k]; cb.click(); return v; }));
check(tog.every((v) => v === false), 'the obstacle and change check boxes switch their layer off'); check(!e.fallen, 'robot upright');
check(!errors.length, `no page errors ${errors.slice(0, 3)}`); await b.close(); process.exit(ok ? 0 : 1);
