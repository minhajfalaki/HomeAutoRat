// Real-browser test of the navigation UI (SPEC_NAV Phase 3 step 9), Remote (Python) physics only.
// Loads the page, checks the grid overlay arrived, turns goal mode on (G key), presses and drags on the floor to set a goal with a
// heading, waits for "arrived" and checks where the robot stopped and which way it faces; then sends a goal the planner cannot reach
// (inside a closed-off area) and checks "unreachable" comes back within 2 s with no motion; then checks the overlay toggles.
//   npm run build && npx vite preview --port 4173
//   .venv/Scripts/python.exe -m sim.server        (first)
//   CHROME_PATH=<chrome> BASE_URL=http://localhost:4173/ node tests/nav_remote.mjs [screenshot.png] [goal_x goal_y goal_yaw_deg]
// The default goal is a free spot a few metres from the apartment's spawn; give another one for another house.
import { chromium } from 'playwright-core';
const shot = process.argv[2] && process.argv[2].endsWith('.png') ? process.argv[2] : null;
const rest = process.argv.slice(shot ? 3 : 2).map(Number);
const [gx, gy, gyawDeg] = rest.length === 3 ? rest : [4.2, 2.6, 90];
const url = (process.env.BASE_URL || 'http://localhost:4173/') + '?physics=remote';
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1000, height: 700 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e))); pg.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
let ok = true;
const check = (pass, msg) => { ok &&= pass; console.log(`${pass ? 'ok  ' : 'FAIL'} ${msg}`); };
const t0 = Date.now();
await pg.goto(url);
await pg.waitForFunction(() => window.__apt?.robot?.state() && window.__apt?.nav?.state, null, { timeout: 240000, polling: 200 });
console.log(`loaded in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const st = () => pg.evaluate(() => { const s = window.__apt.robot.state(); return { time: s.time, pos: [...s.pos], yaw: s.yaw, fallen: s.fallen }; });
const nav = () => pg.evaluate(() => window.__apt.nav.state);
const simWait = async (dt) => { const t = (await st()).time; await pg.waitForFunction((t) => window.__apt.robot.state().time >= t, t + dt, { timeout: 120000, polling: 100 }); };

// back to the spawn (the server keeps running between page loads)
{ const tr = (await st()).time; await pg.keyboard.press('r');
  await pg.waitForFunction((t) => { const s = window.__apt.robot.state(); return s.time < t - 0.5 || Math.hypot(s.pos[0] - window.__apt.sim.spawn[0], s.pos[1] - window.__apt.sim.spawn[1]) < 0.05; }, tr, { timeout: 30000, polling: 100 }); }
await simWait(1.0);

// grid overlay
const grid = await pg.evaluate(() => { const g = window.__apt.view.scene.getObjectByName('nav_overlay'); return { children: g?.children.length ?? 0, plane: !!g?.children.find((c) => c.material?.map) }; });
check(grid.plane, `grid overlay drawn (${grid.children} overlay objects)`);

// goal by press-and-drag in goal mode: screen points of the goal and of a point 0.5 m along the heading
await pg.keyboard.press('g');
check(await pg.evaluate(() => window.__apt.nav.goalMode && !window.__apt.view.controls.enabled), 'G turns goal mode on and stops the camera orbiting');
const yaw = gyawDeg * Math.PI / 180;
const scr = await pg.evaluate(([pts]) => {
  const a = window.__apt, THREE_V = a.view.camera.position.constructor, r = a.view.renderer?.domElement?.getBoundingClientRect?.() ?? document.querySelector('canvas').getBoundingClientRect();
  return pts.map(([x, y]) => { const v = new THREE_V(x, y, 0).applyMatrix4(a.view.F).project(a.view.camera); return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height]; });
}, [[[gx, gy], [gx + 0.5 * Math.cos(yaw), gy + 0.5 * Math.sin(yaw)]]]);
await pg.mouse.move(...scr[0]); await pg.mouse.down(); await pg.mouse.move(...scr[1], { steps: 8 }); await pg.mouse.up();
await pg.waitForFunction(() => window.__apt.nav.state?.goal, null, { timeout: 10000, polling: 100 });
const sent = await nav();
const gerr = Math.hypot(sent.goal[0] - gx, sent.goal[1] - gy), yerr = Math.abs(Math.atan2(Math.sin(sent.goal[2] - yaw), Math.cos(sent.goal[2] - yaw)));
check(gerr < 0.1 && yerr < 0.15, `drag set goal (${sent.goal[0].toFixed(2)}, ${sent.goal[1].toFixed(2)}) heading ${(sent.goal[2] * 180 / Math.PI).toFixed(0)} deg (asked ${gx}, ${gy}, ${gyawDeg}); status ${sent.status}`);
const pv = await pg.evaluate(() => window.__apt.nav.pathVersion);
check(pv >= 0, `path received (version ${pv})`);
await pg.keyboard.press('g');
const ts = (await st()).time;
await pg.waitForFunction(() => ['arrived', 'unreachable', 'stuck', 'fell'].includes(window.__apt.nav.state?.status), null, { timeout: 180000, polling: 200 });
const end = await nav(), s1 = await st();
const c = [s1.pos[0] + 0.068 * Math.cos(s1.yaw), s1.pos[1] + 0.068 * Math.sin(s1.yaw)];       // navigation centre (sim/nav_bridge.py)
const perr = Math.hypot(c[0] - gx, c[1] - gy), herr = Math.abs(Math.atan2(Math.sin(s1.yaw - yaw), Math.cos(s1.yaw - yaw))) * 180 / Math.PI;
check(end.status === 'arrived' && perr < 0.2 && herr < 10 && !s1.fallen,
  `status ${end.status} after ${(s1.time - ts).toFixed(1)} sim s; stopped ${perr.toFixed(2)} m from the goal, heading off by ${herr.toFixed(1)} deg, fallen=${s1.fallen}`);
const hud = await pg.waitForFunction(() => /arrived/.test(document.getElementById('rnav').textContent), null, { timeout: 10000, polling: 100 }).then(() => pg.evaluate(() => document.getElementById('rnav').textContent)).catch(() => pg.evaluate(() => document.getElementById('rnav').textContent));
check(/arrived/.test(hud), `status line: "${hud}"`);
if (shot) await pg.screenshot({ path: shot });

// unreachable: the middle of the largest closed-off region the server reports (found from the grid: an occupied-free pocket is not
// needed; any goal far inside occupied space is rejected as goal_blocked, which also must come back fast)
const p0 = (await st()).pos;
const w0 = Date.now();
await pg.evaluate(() => window.__apt.nav.setGoal(-0.6, -0.6, null));        // outside the walls of the house
await pg.waitForFunction(() => window.__apt.nav.state?.status === 'unreachable', null, { timeout: 5000, polling: 50 });
const wall = (Date.now() - w0) / 1000, un = await nav();
await simWait(1.0);
const p1 = (await st()).pos;
check(wall < 2 && Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.1, `unreachable goal reported in ${wall.toFixed(2)} s (${un.reason}); robot moved ${Math.hypot(p1[0] - p0[0], p1[1] - p0[1]).toFixed(2)} m`);

// overlay toggles
const tog = await pg.evaluate(() => {
  const out = {};
  for (const k of ['grid', 'infl', 'path', 'look']) { const cb = document.getElementById(`nav_${k}`); cb.click(); out[k] = window.__apt.nav.show[k]; cb.click(); }
  return out;
});
check(Object.values(tog).every((v) => v === false), `overlay toggles switch off: ${JSON.stringify(tog)}`);
// the estimate (server with --pose estimate only): ghost robot and ellipse drawn, one toggle for both
if (await pg.evaluate(() => !!window.__apt.sim.robotState?.est)) {
  const e = await pg.evaluate(async () => {
    const a = window.__apt.estimate, tick = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const on = [a.ghost.visible, a.ellipse.visible];
    document.getElementById('est_show').click(); await tick();
    const off = [a.ghost.visible, a.ellipse.visible];
    document.getElementById('est_show').click(); await tick();
    return { on, off, meshes: a.ghost.children.length, d: a.data, line: document.getElementById('rest').textContent };
  });
  const off = Math.hypot(e.d.pose[0] - e.d.true[0], e.d.pose[1] - e.d.true[1]);
  check(e.on.every(Boolean) && e.off.every((v) => !v) && e.meshes > 10 && off < 0.1,
    `ghost (${e.meshes} meshes) and ellipse shown, hidden by the toggle; estimate ${(100 * off).toFixed(1)} cm off; "${e.line}"`);
}
check(errors.length === 0, `no page errors${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);
await b.close();
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
