// Real-browser test (Playwright driving Chrome). Run against a served build:  npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome executable>  BASE_URL=http://localhost:4173/  node tests/touch.mjs
import { chromium } from 'playwright-core';
const exe = process.env.CHROME_PATH;
const URL_ = (process.env.BASE_URL || 'http://localhost:4173/') + '?scene=test';
const b = await chromium.launch({ executablePath: exe, headless: false, args: ['--ignore-gpu-blocklist'] });
const ctx = await b.newContext({ viewport: { width: 412, height: 800 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
const pg = await ctx.newPage();
pg.on('pageerror', e => console.log('[pageerror]', e.message));
const cdp = await ctx.newCDPSession(pg);
await pg.goto(URL_);
await pg.waitForFunction(() => window.__apt, null, { timeout: 120000 });
await pg.waitForTimeout(1000);
let fails = 0; const check = (ok, m, e = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + m + (e ? '  ' + e : '')); if (!ok) fails++; };
const name = 'door_01', T = 1.5;
const read = () => pg.evaluate((n) => { const a = window.__apt, p = a.sim.byName.get(n); const c = a.view.camera.position; return { f: a.sim.frac(p), cam: [c.x, c.y, c.z], d: a.view.camera.position.distanceTo(a.view.controls.target) }; }, name);
console.log('aim', JSON.stringify(await pg.evaluate((n) => window.__apt.aimAt(n, 5), name))); await pg.waitForTimeout(300);
const s = await pg.evaluate((n) => window.__apt.screenOf(n), name);
const touch = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts });
// 1) one finger held on the door
let c0 = await read();
await touch('touchStart', [{ x: s.x, y: s.y, id: 1 }]);
await pg.waitForTimeout(700);
await pg.screenshot({ path: 'touch_hold.png' });
// 2) a second finger lands while the first holds: must be ignored (no pinch zoom, no second part)
await touch('touchMove', [{ x: s.x, y: s.y, id: 1 }, { x: s.x + 120, y: s.y + 100, id: 2 }]).catch(() => {});
await touch('touchStart', [{ x: s.x, y: s.y, id: 1 }, { x: s.x + 120, y: s.y + 100, id: 2 }]).catch(() => {});
await pg.waitForTimeout(300);
await touch('touchEnd', []);
await pg.waitForTimeout(800);
let c1 = await read();
check(c1.f > 0.3 && c1.f < 1, 'touch hold on door opens it', `frac=${c1.f.toFixed(2)}`);
check(JSON.stringify(c0.cam) === JSON.stringify(c1.cam), 'touch on a part does not orbit or zoom the camera');
await pg.waitForTimeout(600);
const c2 = await read(); check(Math.abs(c2.f - c1.f) < 0.003, 'finger lift stops the door', `${c1.f.toFixed(3)} -> ${c2.f.toFixed(3)}`);
// 3) touchcancel acts as release
const s2 = await pg.evaluate((n) => window.__apt.screenOf(n), name);
await touch('touchStart', [{ x: s2.x, y: s2.y, id: 1 }]); await pg.waitForTimeout(250);
await touch('touchCancel', []); await pg.waitForTimeout(300);
const c3 = await read(); await pg.waitForTimeout(700); const c4 = await read();
check(Math.abs(c4.f - c3.f) < 0.003 && !(await pg.evaluate(() => !!window.__apt.ui.active)), 'touchcancel releases', `${c3.f.toFixed(3)} -> ${c4.f.toFixed(3)}`);
// 4) one-finger drag on empty space orbits; two-finger pinch zooms
const e0 = await read();
await touch('touchStart', [{ x: 40, y: 700, id: 1 }]);
for (let i = 1; i <= 8; i++) await touch('touchMove', [{ x: 40 + i * 20, y: 700 - i * 4, id: 1 }]);
await touch('touchEnd', []); await pg.waitForTimeout(400);
const e1 = await read(); check(JSON.stringify(e0.cam) !== JSON.stringify(e1.cam), 'one-finger drag on empty space orbits');
await touch('touchStart', [{ x: 100, y: 650, id: 1 }, { x: 160, y: 650, id: 2 }]);
for (let i = 1; i <= 8; i++) await touch('touchMove', [{ x: 100 - i * 8, y: 650, id: 1 }, { x: 160 + i * 8, y: 650, id: 2 }]);
await touch('touchEnd', []); await pg.waitForTimeout(500);
const e2 = await read(); check(Math.abs(e2.d - e1.d) > 0.2, 'two-finger pinch on empty space zooms', `dist ${e1.d.toFixed(2)} -> ${e2.d.toFixed(2)}`);
console.log(fails ? fails + ' FAILED' : 'ALL PASSED');
await b.close();
