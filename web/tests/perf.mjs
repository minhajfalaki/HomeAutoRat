// Real-browser test (Playwright driving Chrome). Run against a served build:  npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome executable>  BASE_URL=http://localhost:4173/  node tests/perf.mjs
import { chromium } from 'playwright-core';
const exe = process.env.CHROME_PATH;
const URL_ = (process.env.BASE_URL || 'http://localhost:4173/') + '?scene=test';
const b = await chromium.launch({ executablePath: exe, headless: false, args: ['--ignore-gpu-blocklist'] });
async function load(mbps, cpu) {
  const ctx = await b.newContext({ viewport: { width: 412, height: 800 }, deviceScaleFactor: 2 });
  const pg = await ctx.newPage(); const cdp = await ctx.newCDPSession(pg);
  await cdp.send('Network.enable'); await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
  if (mbps) await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 80, downloadThroughput: mbps * 125000, uploadThroughput: mbps * 125000 });
  if (cpu > 1) await cdp.send('Emulation.setCPUThrottlingRate', { rate: cpu });
  let bytes = 0; cdp.on('Network.loadingFinished', (e) => { bytes += e.encodedDataLength; });
  const t0 = Date.now(); await pg.goto(URL_);
  await pg.waitForFunction(() => window.__apt, null, { timeout: 300000 });
  const wall = Date.now() - t0;
  const T = await pg.evaluate(() => window.__apt.timings);
  return { pg, cdp, ctx, wall, T, bytes };
}
for (const [mbps, cpu] of [[0, 1], [20, 1], [10, 1], [10, 4]]) {
  const r = await load(mbps, cpu);
  console.log(`net ${mbps || 'unthrottled'} Mbps, cpu x${cpu}: ready in ${(r.wall / 1000).toFixed(1)} s (sim ${(r.T.sim/1000).toFixed(1)} s, glb ${(r.T.glb/1000).toFixed(1)} s, scene ${(r.T.ready/1000).toFixed(1)} s); transferred ${(r.bytes / 1e6).toFixed(1)} MB`);
  await r.ctx.close();
}
// fps under CPU throttle, idle and while a part is held (contacts active)
for (const cpu of [1, 4, 6]) {
  const r = await load(0, cpu); const pg = r.pg;
  await pg.waitForTimeout(2500);
  const idle = await pg.evaluate(() => window.__apt.hud.fps);
  // hold door_01 via actuator target ramp (same path as pointer) for a couple of seconds while measuring step cost
  await pg.evaluate(() => window.__apt.aimAt('door_01')); await pg.waitForTimeout(500);
  const sp = await pg.evaluate(() => window.__apt.screenOf('door_01'));
  await pg.mouse.move(sp.x, sp.y); await pg.mouse.down(); 
  const fpsSamples = []; for (let i = 0; i < 5; i++) { await pg.waitForTimeout(400); fpsSamples.push(await pg.evaluate(() => window.__apt.hud.fps)); }
  await pg.mouse.up();
  const res = await pg.evaluate(() => { const a = window.__apt; const t0 = performance.now(); for (let i = 0; i < 200; i++) a.sim.step(); return { stepMs: (performance.now() - t0) / 200, fps: 0, ncon: a.sim.ncon(), q: a.sim.frac(a.sim.byName.get('door_01')) }; });
  res.fps = Math.min(...fpsSamples); res.q = res.q.toFixed(2);
  console.log(`cpu x${cpu}: idle ${idle.toFixed(0)} fps; held press, min fps ${res.fps.toFixed(0)} (door at ${res.q}); mj_step ${res.stepMs.toFixed(3)} ms; ncon ${res.ncon}`);
  await r.ctx.close();
}
await b.close();
