// Real-browser test (Playwright driving Chrome). Run against a served build:  npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome executable>  BASE_URL=http://localhost:4173/  node tests/frames.mjs
import { chromium } from 'playwright-core';
const exe = process.env.CHROME_PATH;
const URL_ = (process.env.BASE_URL || 'http://localhost:4173/') + '?scene=test';
const b = await chromium.launch({ executablePath: exe, headless: false, args: ['--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 800, height: 600 } });
await pg.goto(URL_); await pg.waitForFunction(() => window.__apt, null, { timeout: 120000 });
const rows = await pg.evaluate(async () => {
  const a = window.__apt, { sim, view } = a; const out = [];
  const V3 = view.camera.position.constructor, B3 = view.scene.constructor && null;
  for (const frac of [0, 0.5]) {
    for (const p of sim.parts) sim.setCtrl(p, p.lo + (p.hi - p.lo) * frac);
    for (let i = 0; i < 1500; i++) sim.step();           // settle (4 ms steps, 6 s)
    view.syncPoses(); view.scene.updateMatrixWorld(true);
    for (const p of sim.parts) {
      if (p.hi - p.lo < 1e-3) continue;
      const model = sim.model, data = sim.data, g = model.body_geomadr[p.body];
      const gp = new V3(data.geom_xpos[3 * g], data.geom_xpos[3 * g + 1], data.geom_xpos[3 * g + 2]).applyMatrix4(view.F);
      const c = view.centreOf(p);
      out.push({ frac, name: p.name, d: gp.distanceTo(c) });
    }
  }
  return out;
});
for (const frac of [0, 0.5]) { const r = rows.filter(x => x.frac === frac).sort((a, b) => b.d - a.d); const med = r[Math.floor(r.length / 2)].d;
  console.log(`frac ${frac}: n=${r.length} median ${med.toFixed(3)} m, worst 5:`, r.slice(0, 5).map(x => `${x.name} ${x.d.toFixed(2)}`).join(', ')); }
await b.close();
