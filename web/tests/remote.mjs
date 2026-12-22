// Real-browser test of Remote mode. Needs the Python server and a served page:
//   uv run python -m sim.server            (repo root)
//   npx vite --port 5174                   (web/)
//   CHROME_PATH=<chrome exe> BASE_URL=http://localhost:5174/ node tests/remote.mjs
import { chromium } from 'playwright-core';
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: false, args: ['--ignore-gpu-blocklist'] });
const pg = await (await b.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
pg.on('pageerror', (e) => console.log('[pageerror]', e.message));
await pg.goto((process.env.BASE_URL || 'http://localhost:5174/') + '?physics=remote&scene=test');
await pg.waitForFunction(() => window.__apt, null, { timeout: 60000 });
let fails = 0; const check = (ok, m, e = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + m + (e ? '  ' + e : '')); if (!ok) fails++; };
const S = () => pg.evaluate(() => { const s = window.__apt.sim; return { remote: s.remote, status: s.status, t: s.time(), frames: s.frames, hud: document.getElementById('simstat').textContent }; });
await pg.waitForTimeout(1500);
const a = await S(); await pg.waitForTimeout(1500); const c = await S();
check(a.remote && c.status === 'connected', 'remote + connected', JSON.stringify(c));
check(c.frames - a.frames >= 30 && c.t > a.t, 'frames and sim time advance', `${a.frames}->${c.frames}, t ${a.t.toFixed(2)}->${c.t.toFixed(2)}`);
console.log('HUD:', c.hud);
// press and hold a door: the command goes to Python, the pose comes back
const name = 'door_01';
await pg.evaluate((n) => window.__apt.aimAt(n, 5), name); await pg.waitForTimeout(400);
const s = await pg.evaluate((n) => window.__apt.screenOf(n), name);
const f0 = await pg.evaluate((n) => window.__apt.sim.frac(window.__apt.sim.byName.get(n)), name);
await pg.mouse.move(s.x, s.y); await pg.mouse.down(); await pg.waitForTimeout(1200); await pg.screenshot({ path: 'remote_hold.png' });
await pg.mouse.up(); await pg.waitForTimeout(500);
const f1 = await pg.evaluate((n) => window.__apt.sim.frac(window.__apt.sim.byName.get(n)), name);
check(f1 > f0 + 0.2, `${name} opens through the Python server`, `frac ${f0.toFixed(2)} -> ${f1.toFixed(2)}`);
await b.close(); process.exit(fails ? 1 : 0);
