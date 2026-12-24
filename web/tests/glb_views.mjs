// Screenshots of the viewer (three.js, the GLB as people see it) from fixed eye-height views, for before/after comparisons.
//   npm run build && npx vite preview --port 4173
//   CHROME_PATH=<chrome> BASE_URL=http://localhost:4173/ node tests/glb_views.mjs <views.json> <out_prefix>
// views.json: [{"name": "...", "eye": [x, y, z], "look": [x, y, z]}, ...] in glTF coordinates (Y up, metres).
// Camera: vertical FOV 58 deg, 1280 x 720. The follow camera is switched off; nothing else on the page changes.
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';
const [viewsPath, prefix] = process.argv.slice(2);
const views = JSON.parse(readFileSync(viewsPath, 'utf8'));
const b = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await b.newPage({ viewport: { width: 1280, height: 720 } });
const errors = []; pg.on('pageerror', (e) => errors.push(String(e)));
await pg.goto(process.env.BASE_URL || 'http://localhost:4173/');
await pg.waitForFunction(() => window.__apt?.robot?.state(), null, { timeout: 240000, polling: 200 });
if (await pg.evaluate(() => window.__apt.robot.follow)) await pg.click('#follow');
await pg.addStyleTag({ content: 'body * { visibility: hidden !important; } canvas { visibility: visible !important; }' });       // HUD off for the picture
for (const v of views) {
  await pg.evaluate((v) => {
    const { camera, controls } = window.__apt.view;
    camera.fov = 58; camera.updateProjectionMatrix();
    camera.position.set(...v.eye); controls.target.set(...v.look); controls.update();
  }, v);
  await pg.waitForTimeout(800);
  await pg.screenshot({ path: `${prefix}_${v.name}.png` });
}
console.log(`shot ${views.length} views` + (errors.length ? `; page errors: ${errors.join(' | ')}` : ''));
await b.close();
