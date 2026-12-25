// Sensor overlays (SPEC_PERCEPTION 4b step 10). Python mode with `python -m sim.server --sensors` only.
//  - camera image: the left IR image (picture in picture, bottom right), about 4 times a second;
//  - depth overlay: the stereo depth (colour, near = red, far = blue, none = clear) blended over the camera image;
//  - ToF zones: the 3 x 64 zone hits as points in the scene (one colour per sensor), with a line from each sensor;
//  - foot contacts: a dot at each heel and toe, green when the switch reads planted, grey otherwise, plus a line in the HUD.
// Messages: sensors, cam (see sim/server.py). Drawn in MuJoCo coordinates under one group with matrix F, as nav.js does.
import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const TOF_COL = [0x3a8bff, 0xffb13b, 0x2ec4a0];

export function createSensors({ sim, view }) {
  const group = new THREE.Group(); group.matrixAutoUpdate = false; group.matrix.copy(view.F); group.name = 'sensor_overlay';
  view.scene.add(group);
  const onTop = (m) => { m.depthTest = false; m.depthWrite = false; m.transparent = true; return m; };
  const show = { cam: true, depth: false, tof: true, feet: true };
  let seen = false;

  // ---- panel (built here so index.html stays as it was for pages without sensors)
  const panel = document.createElement('div'); panel.id = 'sensorpanel'; panel.className = 'panel';
  panel.style.cssText = 'right:12px;top:112px;padding:8px 10px;pointer-events:auto;font-size:13px;display:none';
  panel.innerHTML = 'sensors' + [['cam', 'camera'], ['depth', 'depth overlay'], ['tof', 'ToF zones'], ['feet', 'foot contacts']]
    .map(([k, l]) => `<label style="margin-left:8px"><input type="checkbox" id="sens_${k}" ${show[k] ? 'checked' : ''}/> ${l}</label>`).join('');
  document.body.appendChild(panel);
  const pip = document.createElement('div');
  pip.style.cssText = 'position:fixed;right:12px;bottom:calc(40px + env(safe-area-inset-bottom));width:min(424px,45vw);display:none;'
    + 'border:1px solid rgba(255,255,255,.25);border-radius:8px;overflow:hidden;background:#000;pointer-events:none';
  pip.innerHTML = '<div style="position:relative"><img id="sens_ir" style="display:block;width:100%"/>'
    + '<img id="sens_dp" style="position:absolute;inset:0;width:100%;height:100%;opacity:.55;mix-blend-mode:normal;display:none;image-rendering:pixelated"/></div>'
    + '<div id="sens_cap" style="font-size:11px;padding:3px 6px;color:#cfd6df;background:rgba(0,0,0,.6)"></div>';
  document.body.appendChild(pip);
  const footLine = document.createElement('div'); footLine.className = 'rline'; footLine.style.display = 'none';
  $('rpos')?.after(footLine);
  for (const k of Object.keys(show)) $(`sens_${k}`).onchange = (e) => { show[k] = e.target.checked; apply(); };

  // ---- ToF points
  const tof = new Map();
  function tofObj(name, i) {
    if (tof.has(name)) return tof.get(name);
    const col = TOF_COL[i % TOF_COL.length];
    const pts = new THREE.Points(new THREE.BufferGeometry(), onTop(new THREE.PointsMaterial({ color: col, size: 0.035 })));
    const rays = new THREE.LineSegments(new THREE.BufferGeometry(), onTop(new THREE.LineBasicMaterial({ color: col, opacity: 0.25 })));
    pts.renderOrder = rays.renderOrder = 14; group.add(pts); group.add(rays);
    const o = { pts, rays }; tof.set(name, o); return o;
  }
  // ---- feet
  const feet = new Map();
  const footMat = { on: onTop(new THREE.MeshBasicMaterial({ color: 0x3ddc84 })), off: onTop(new THREE.MeshBasicMaterial({ color: 0x8a909a, opacity: 0.6 })) };
  function footObj(site) {
    if (!feet.has(site)) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.025, 12, 8), footMat.off); m.renderOrder = 15; group.add(m); feet.set(site, m); }
    return feet.get(site);
  }

  function apply() {
    pip.style.display = seen && show.cam ? 'block' : 'none';
    $('sens_dp').style.display = show.depth ? 'block' : 'none';
    for (const o of tof.values()) o.pts.visible = o.rays.visible = show.tof;
    for (const m of feet.values()) m.visible = show.feet;
    footLine.style.display = seen && show.feet ? 'block' : 'none';
  }

  sim.onSensors = (msg) => {
    if (!seen) { seen = true; panel.style.display = 'block'; apply(); }
    if (msg.type === 'cam') {
      $('sens_ir').src = `data:image/jpeg;base64,${msg.ir}`;
      $('sens_dp').src = `data:image/png;base64,${msg.depth}`;
      $('sens_cap').textContent = `IR left ${msg.w}×${msg.h} · t ${msg.t.toFixed(2)} s · render ${msg.render_ms} ms · match ${msg.match_ms} ms · dropped ${msg.skipped}`;
      return;
    }
    msg.tof.forEach((t, i) => {
      const o = tofObj(t.name, i), P = [], L = [];
      for (const p of t.pts) if (p) { P.push(...p); L.push(...t.origin, ...p); }
      o.pts.geometry.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); o.pts.geometry.computeBoundingSphere();
      o.rays.geometry.setAttribute('position', new THREE.Float32BufferAttribute(L, 3)); o.rays.geometry.computeBoundingSphere();
    });
    const txt = [];
    for (const c of msg.contacts) {
      const m = footObj(c.site); m.position.set(...c.pos); m.material = c.planted ? footMat.on : footMat.off;
      txt.push(`${c.site.replace('foot_', '').replace('_', ' ')} ${c.planted ? '●' : '○'}`);
    }
    footLine.textContent = `feet  ${txt.join('  ')}`;
    apply();
  };
  return { show };
}
