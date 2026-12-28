// What the robot has found that the house model does not have (SPEC_CHANGING_HOME 5d). Python mode with --pose estimate only.
//  - live cells near the robot: orange squares on the floor, forgotten when the robot moves on;
//  - changes, remembered across goals: magenta cells with an outline and a label (number, height, sim time it was first seen).
// Data: nav_obstacles (sim/server.py), handed over by nav.js. Boxes the server was started with (--box) are drawn too: they are not in the house's GLB.
import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const LIVE = 0xff8c1a, CHANGE = 0xe23bd8, MAX = 6000;

function label(text) {
  const c = document.createElement('canvas'); c.width = 640; c.height = 64;
  const g = c.getContext('2d'); g.fillStyle = 'rgba(40,10,40,0.85)'; g.fillRect(0, 0, 640, 64);
  g.fillStyle = '#ffd9fb'; g.font = '36px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 320, 34, 620);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  s.scale.set(0.8, 0.08, 1); s.renderOrder = 17; return s;
}

export function createObstacles({ sim, view }) {
  const root = new THREE.Group(); root.matrixAutoUpdate = false; root.matrix.copy(view.F); root.name = 'obstacles'; view.scene.add(root);
  const cells = (color, z, order) => {
    const m = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.8, depthTest: false, depthWrite: false, side: THREE.DoubleSide }), MAX);
    m.count = 0; m.frustumCulled = false; m.renderOrder = order; m.userData.z = z; root.add(m); return m;
  };
  const live = cells(LIVE, 0.035, 14), old = cells(CHANGE, 0.04, 15), marks = new THREE.Group(); root.add(marks);
  const M = new THREE.Matrix4();
  const fill = (mesh, pts, res) => {
    mesh.count = Math.min(pts.length, MAX);
    for (let i = 0; i < mesh.count; i++) mesh.setMatrixAt(i, M.makeScale(res, res, 1).setPosition(pts[i][0], pts[i][1], mesh.userData.z));
    mesh.instanceMatrix.needsUpdate = true;
  };
  for (const b of sim.boxes ?? []) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(...b.half.map((h) => 2 * h)), new THREE.MeshStandardMaterial({ color: 0x8c7359 }));
    m.position.set(...b.pos); m.name = b.name; root.add(m);
  }
  let last = null, key = '';
  const show = { live: true, changes: true };
  const apply = () => { live.visible = show.live; old.visible = marks.visible = show.changes; };
  for (const k of ['live', 'changes']) $(`obs_${k}`).onchange = (e) => { show[k] = e.target.checked; apply(); };
  sim.onObstacles = (m) => {
    last = m; fill(live, m.live, m.res); fill(old, m.cells, m.res);
    const k = JSON.stringify(m.changes); if (k === key) return;
    key = k;
    for (const o of [...marks.children]) { marks.remove(o); o.geometry?.dispose(); o.material.map?.dispose(); o.material.dispose(); }
    for (const c of m.changes) {
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(c.outline.map(([x, y]) => new THREE.Vector3(x, y, 0.05))),
        new THREE.LineBasicMaterial({ color: CHANGE, depthTest: false, transparent: true }));
      line.renderOrder = 16; marks.add(line);
      const t = label(`#${c.id} · ${Math.round(100 * c.top)} cm high · first seen ${c.t_first.toFixed(0)} s`); t.position.set(c.centre[0], Math.max(...c.outline.map((p) => p[1])) + 0.12, c.top + 0.05); marks.add(t);
    }
  };
  return { get data() { return last; }, show };
}
