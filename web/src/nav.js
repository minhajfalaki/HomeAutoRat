// Navigation UI (SPEC_NAV Phase 3 step 9). Python (remote) mode only: the server plans and drives (sim/server.py, nav/).
//  - Goal mode (G key or the Goal button): tap the floor to set a goal, or press and drag to set it with a heading. The camera does
//    not orbit while goal mode is on.
//  - Overlays: occupancy grid, inflation (with doorway zones), planned path, look-ahead point; each can be switched off.
//  - Status line: planning, walking, arrived, unreachable (reason), stuck, fell.
// Everything is drawn in MuJoCo coordinates under one group whose matrix is the frame conversion F (scene.js), so no second
// conversion exists. Messages: nav, nav_path, nav_grid (see sim/server.py); nav_obstacles goes to obstacles.js.
import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const COL = {            // RGBA per grid class: 0 free, 1 occupied, 2 inflated, 3 free in a doorway zone, 4 inflated in a zone
  grid: { 1: [20, 20, 24, 200] },
  infl: { 2: [120, 130, 170, 110], 3: [80, 200, 110, 70], 4: [230, 120, 120, 120] },
};
const DRAG_MIN = 0.15;   // m: a shorter drag is a tap (no heading)

export function createNav({ sim, view, canvas }) {
  const enabled = !!(sim.remote && sim.robot);
  document.body.classList.toggle('nav', enabled);
  if (!enabled) return null;
  const F = view.F, Finv = F.clone().invert();
  const group = new THREE.Group(); group.matrixAutoUpdate = false; group.matrix.copy(F); group.name = 'nav_overlay';
  view.scene.add(group);
  const onTop = (m) => { m.depthTest = false; m.depthWrite = false; m.transparent = true; return m; };

  // ---- grid texture
  let grid = null, tex = null, plane = null;
  const show = { grid: true, infl: true, path: true, look: true };
  function paintGrid() {
    if (!grid) return;
    const { nx, ny, cls } = grid, px = tex.image.data;
    for (let i = 0; i < nx * ny; i++) {
      const c = (show.grid && COL.grid[cls[i]]) || (show.infl && COL.infl[cls[i]]) || null;
      const o = 4 * i;
      if (c) { px[o] = c[0]; px[o + 1] = c[1]; px[o + 2] = c[2]; px[o + 3] = c[3]; } else px[o + 3] = 0;
    }
    tex.needsUpdate = true; plane.visible = show.grid || show.infl;
  }
  function setGrid(m) {
    const raw = atob(m.data), cls = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) cls[i] = raw.charCodeAt(i);
    if (!grid || grid.nx !== m.nx || grid.ny !== m.ny) {
      if (plane) { group.remove(plane); plane.geometry.dispose(); plane.material.dispose(); tex.dispose(); }
      tex = new THREE.DataTexture(new Uint8Array(4 * m.nx * m.ny), m.nx, m.ny, THREE.RGBAFormat);
      tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.NearestFilter;
      plane = new THREE.Mesh(new THREE.PlaneGeometry(m.nx * m.res, m.ny * m.res),
        onTop(new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide })));
      plane.position.set(m.x0 + m.nx * m.res / 2, m.y0 + m.ny * m.res / 2, 0.03); plane.renderOrder = 10;
      group.add(plane);
    }
    grid = { ...m, cls }; paintGrid();
  }

  // ---- path, look-ahead, goal marker
  const pathLine = new THREE.Line(new THREE.BufferGeometry(), onTop(new THREE.LineBasicMaterial({ color: 0x3a8bff })));
  pathLine.renderOrder = 12; group.add(pathLine);
  const look = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), onTop(new THREE.MeshBasicMaterial({ color: 0xffb13b })));
  look.renderOrder = 13; look.visible = false; group.add(look);
  function arrowMarker(color) {
    const g = new THREE.Group(), mat = onTop(new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
    g.add(new THREE.Mesh(new THREE.RingGeometry(0.12, 0.17, 32), mat));
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.16, 12), mat); head.rotation.z = -Math.PI / 2; head.position.x = 0.3;
    const shaft = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.03), mat); shaft.position.x = 0.2;
    const arrow = new THREE.Group(); arrow.add(head, shaft); g.add(arrow); g.userData.arrow = arrow;
    g.traverse((o) => { o.renderOrder = 14; }); g.visible = false; group.add(g); return g;
  }
  const goalMark = arrowMarker(0xd13bd1), dragMark = arrowMarker(0xffffff);
  const placeMarker = (mk, x, y, yaw) => {
    mk.position.set(x, y, 0.06); mk.visible = true;
    mk.userData.arrow.visible = yaw !== null && yaw !== undefined; mk.rotation.set(0, 0, yaw ?? 0);
  };

  // ---- messages from the server
  let state = null, pathVersion = -1;
  sim.onNav = (m) => {
    if (m.type === 'nav_grid') setGrid(m);
    else if (m.type === 'nav_obstacles') sim.onObstacles?.(m);          // obstacles.js
    else if (m.type === 'nav_path') {
      pathVersion = m.version;
      pathLine.geometry.dispose();
      pathLine.geometry = new THREE.BufferGeometry().setFromPoints(m.pts.map(([x, y]) => new THREE.Vector3(x, y, 0.05)));
    } else if (m.type === 'nav') {
      state = m; sim.onBlocker?.(m);                                    // obstacles.js
      if (m.goal) placeMarker(goalMark, m.goal[0], m.goal[1], m.goal[2]); else goalMark.visible = false;
      if (m.look && show.look) { look.position.set(m.look[0], m.look[1], 0.1); look.visible = true; } else look.visible = false;
      pathLine.visible = show.path && !!m.goal && (m.status === 'walking' || m.status === 'planning');
    }
  };
  sim.send({ type: 'nav_grid' });

  // ---- goal input: floor point under the pointer (MuJoCo z = 0 is glTF y = 0)
  const floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), ndc = new THREE.Vector2(), hit = new THREE.Vector3();
  function floorPoint(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    view.ray.setFromCamera(ndc, view.camera);
    if (!view.ray.ray.intersectPlane(floor, hit)) return null;
    const p = hit.clone().applyMatrix4(Finv);
    return [p.x, p.y];
  }
  let goalMode = false, down = null;
  function setGoalMode(on) {
    goalMode = on; $('navgoal').classList.toggle('off', !on); view.controls.enabled = !on;
    canvas.style.cursor = on ? 'crosshair' : '';
  }
  canvas.addEventListener('pointerdown', (e) => {
    if (!goalMode || e.button !== 0) return;
    const p = floorPoint(e); if (!p) return;
    down = { p, id: e.pointerId }; canvas.setPointerCapture(e.pointerId);
    placeMarker(dragMark, p[0], p[1], null); e.preventDefault(); e.stopImmediatePropagation();
  }, { capture: true });
  canvas.addEventListener('pointermove', (e) => {
    if (!down || e.pointerId !== down.id) return;
    const p = floorPoint(e); if (!p) return;
    const dx = p[0] - down.p[0], dy = p[1] - down.p[1];
    placeMarker(dragMark, down.p[0], down.p[1], Math.hypot(dx, dy) >= DRAG_MIN ? Math.atan2(dy, dx) : null);
  }, { capture: true });
  const finish = (e) => {
    if (!down || e.pointerId !== down.id) return;
    const p = floorPoint(e) ?? down.p, dx = p[0] - down.p[0], dy = p[1] - down.p[1];
    const yaw = Math.hypot(dx, dy) >= DRAG_MIN ? Math.atan2(dy, dx) : null;
    api.setGoal(down.p[0], down.p[1], yaw); down = null; dragMark.visible = false;
  };
  canvas.addEventListener('pointerup', finish, { capture: true });
  canvas.addEventListener('pointercancel', () => { down = null; dragMark.visible = false; }, { capture: true });

  // ---- controls: Goal button, overlay toggles, status line
  $('navgoal').onclick = () => setGoalMode(!goalMode);
  addEventListener('keydown', (e) => { if (e.key.toLowerCase() === 'g' && !e.ctrlKey && !e.metaKey && !e.altKey) setGoalMode(!goalMode); });
  for (const k of Object.keys(show)) {
    const cb = $(`nav_${k}`); cb.checked = show[k];
    cb.onchange = () => { show[k] = cb.checked; paintGrid(); if (!show.path) pathLine.visible = false; if (!show.look) look.visible = false; };
  }
  const line = $('rnav');
  let lastRs = null, lastContact = null, counted = 0, lastGoal = '';
  const api = {
    get state() { return state; }, get pathVersion() { return pathVersion; }, get goalMode() { return goalMode; }, show, setGoalMode,
    /** send a goal (MuJoCo x, y; yaw radians or null = arrive facing along the path) */
    setGoal(x, y, yaw = null) { placeMarker(goalMark, x, y, yaw); sim.send({ type: 'goal', x, y, yaw }); },
    hud() {
      if (!state) { line.textContent = 'nav: waiting for the server'; return; }
      const r = state.reason ? ` (${state.reason.replace('_', ' ')})` : '';
      // robot contacts (sent with each state message): the latest one stays on the line for 2 s; counted ones are tallied per goal
      const rs = sim.robotState, now = performance.now();
      if (rs && rs !== lastRs) {
        lastRs = rs;
        for (const c of rs.contacts || []) {
          lastContact = { c, at: now };
          if (!c.allowed) counted += 1;
        }
      }
      const goalKey = state.goal ? state.goal.join(',') : '';
      if (goalKey !== lastGoal) { lastGoal = goalKey; counted = 0; }
      const short = (n) => n.replace(/^(arm|leg)_/, '').replace(/_(roll|yaw|pitch)$/, '');
      const ct = lastContact && now - lastContact.at < 2000
        ? ` · contact ${short(lastContact.c.robot)}–${lastContact.c.other}: ${lastContact.c.allowed ? `allowed (${lastContact.c.zone})` : 'COUNTED'}` : '';
      line.textContent = `nav: ${state.status}${r}` + (state.status === 'walking' ? ` · ${state.mode || state.phase}${state.contact ? ' · tight doorway' : ''}${state.replans ? ` · replans ${state.replans}` : ''}` : state.status === 'blocked' && state.mode ? ` · ${state.mode}: clear it, or press Space to cancel` : '')
        + (counted ? ` · counted contacts ${counted}` : '') + ct;
      line.className = `rline nav-${state.status}`;
    },
  };
  return api;
}
