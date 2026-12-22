// Real-browser test (Playwright driving Chrome). Run against a served build:  npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome executable>  BASE_URL=http://localhost:4173/  node tests/interaction.mjs <part> [<part> ...]
import { chromium } from 'playwright-core';
const exe = process.env.CHROME_PATH;
const URL_ = (process.env.BASE_URL || 'http://localhost:4173/') + '?scene=test';
const b = await chromium.launch({ executablePath: exe, headless: false, args: ['--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1280, height: 800 } });
pg.on('pageerror', e => console.log('[pageerror]', e.message));
await pg.goto(URL_);
await pg.waitForFunction(() => window.__apt, null, { timeout: 120000 });
await pg.waitForTimeout(1000);
let fails = 0;
const check = (ok, msg, extra = '') => { console.log((ok ? 'PASS ' : 'FAIL ') + msg + (extra ? '  ' + extra : '')); if (!ok) fails++; };
const parts = process.argv.slice(2);
for (const name of parts) {
  console.log('--- ' + name);
  const cls = await pg.evaluate((n) => window.__apt.sim.byName.get(n).hi, name);
  const T = /drawer|flap/.test(name) ? 0.8 : 1.5;
  const read = () => pg.evaluate((n) => { const a = window.__apt, p = a.sim.byName.get(n); const c = a.view.camera.position; return { f: a.sim.frac(p), q: a.sim.q(p), cam: [c.x, c.y, c.z] }; }, name);
  await pg.evaluate((n) => { const a = window.__apt, p = a.sim.byName.get(n); window.__mm = [1, 0]; (function f() { const x = a.sim.frac(p); window.__mm = [Math.min(window.__mm[0], x), Math.max(window.__mm[1], x)]; requestAnimationFrame(f); })(); }, name);
  async function press(ms, button = 'left', aim = true, settle = 700) {
    if (aim) { const r = await pg.evaluate((n) => window.__apt.aimAt(n), name); if (!r) throw new Error('cannot aim at ' + name); await pg.waitForTimeout(250); }
    const s = await pg.evaluate((n) => window.__apt.screenOf(n), name);
    await pg.mouse.move(s.x, s.y); await pg.waitForTimeout(80);
    const before = await read();
    await pg.mouse.down({ button }); await pg.waitForTimeout(ms); await pg.mouse.up({ button });
    await pg.waitForTimeout(settle);
    const after = await read();
    return { before, after, camSame: JSON.stringify(before.cam) === JSON.stringify(after.cam) };
  }
  const a1 = await press(T * 500);
  check(a1.after.f > 0.3 && a1.after.f < 0.65, `hold T/2 from closed opens about half`, `frac=${a1.after.f.toFixed(2)}`);
  check(a1.camSame, 'camera not moved by the press');
  const f1 = a1.after.f; await pg.waitForTimeout(800); const s1 = await read();
  check(Math.abs(s1.f - f1) < 0.003, 'release: part stays put', `${f1.toFixed(3)} -> ${s1.f.toFixed(3)}`);
  const a2 = await press(T * 250);
  check(a2.after.f < f1 - 0.1, 'press part-way: goes the opposite way (closes)', `${f1.toFixed(2)} -> ${a2.after.f.toFixed(2)}`);
  const a3 = await press(T * 2500);
  check(a3.after.f > 0.985, 'long hold after closing part-way: opens (opposite of last), clamps at open', `frac=${a3.after.f.toFixed(3)}`);
  const a4 = await press(T * 2500);
  check(a4.after.f < 0.015, 'press when fully open: closes, clamps at closed', `frac=${a4.after.f.toFixed(3)}`);
  const mm = await pg.evaluate(() => window.__mm);
  check(mm[0] > -0.02 && mm[1] < 1.02, 'never past the limits during any hold', `min=${mm[0].toFixed(3)} max=${mm[1].toFixed(3)}`);
  for (const btn of ['right', 'middle']) { const r = await press(T * 600, btn); check(Math.abs(r.after.f - r.before.f) < 0.002, `${btn} button ignored`); }
  // tap mode
  await pg.evaluate(() => { window.__apt.config.tapCompletes = true; });
  const t1 = await press(100, 'left', true, T * 1000 + 500); check(t1.after.f > 0.97, 'tapCompletes: 100 ms tap runs full stroke (opens)', `frac=${t1.after.f.toFixed(3)}`);
  const t2 = await press(100, 'left', true, T * 1000 + 500); check(t2.after.f < 0.03, 'tapCompletes: tap at open runs full stroke (closes)', `frac=${t2.after.f.toFixed(3)}`);
  await pg.evaluate(() => { window.__apt.config.tapCompletes = false; });
  const t3 = await press(100); check(t3.after.f < 0.2, 'tapCompletes=false: a 100 ms tap only nudges', `frac=${t3.after.f.toFixed(3)}`);
  await pg.evaluate(() => { document.getElementById('closeAll').click(); }); await pg.waitForTimeout(2500);
}
// empty-space drag orbits
const c0 = await pg.evaluate(() => { const c = window.__apt.view.camera.position; return [c.x, c.y, c.z]; });
await pg.mouse.move(60, 700); await pg.mouse.down(); await pg.mouse.move(220, 690, { steps: 8 }); await pg.mouse.up(); await pg.waitForTimeout(500);
const c1 = await pg.evaluate(() => { const c = window.__apt.view.camera.position; return [c.x, c.y, c.z]; });
check(JSON.stringify(c0) !== JSON.stringify(c1), 'drag on empty space orbits the camera');
console.log(fails ? `${fails} FAILED` : 'ALL PASSED');
await b.close();
