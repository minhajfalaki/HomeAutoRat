// three.js drawing of a MuJoCo model: mesh geoms of the visual group plus the floor plane, posed from data.geom_xpos / geom_xmat each frame.
// Z-up, same as MuJoCo, so no frame conversion. Meshes come straight from the compiled model (model.mesh_vert / mesh_face).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const GEOM = { plane: 0, box: 6, mesh: 7 };

export function createRobotView({ canvas, mj, model, data, followBody }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x232830);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445066, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, -3, 5); scene.add(sun);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100); camera.up.set(0, 0, 1); camera.position.set(2.2, -2.2, 1.3);
  const controls = new OrbitControls(camera, canvas); controls.target.set(0, 0, 0.5); controls.enableDamping = true;

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ color: 0x3b4553, roughness: 1 }));
  scene.add(floor); const grid = new THREE.GridHelper(200, 200, 0x6b7686, 0x4a5465); grid.rotation.x = Math.PI / 2; grid.position.z = 0.001; scene.add(grid);

  const items = [];   // { geom, obj }
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_type[g] !== GEOM.mesh || model.geom_group[g] !== 2) continue;   // visual meshes only
    const id = model.geom_dataid[g], va = model.mesh_vertadr[id], vn = model.mesh_vertnum[id], fa = model.mesh_faceadr[id], fn = model.mesh_facenum[id];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(model.mesh_vert.subarray(3 * va, 3 * (va + vn))), 3));
    geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(model.mesh_face.subarray(3 * fa, 3 * (fa + fn))), 1));
    geo.computeVertexNormals();
    const rgba = model.geom_rgba.subarray(4 * g, 4 * g + 4);
    const col = rgba[0] === 0.5 && rgba[1] === 0.5 && rgba[2] === 0.5 ? new THREE.Color(0xc9ced6) : new THREE.Color(rgba[0], rgba[1], rgba[2]);
    const obj = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: col, roughness: 0.55, metalness: 0.1 }));
    obj.matrixAutoUpdate = false; scene.add(obj); items.push({ g, obj });
  }

  const m4 = new THREE.Matrix4();
  function sync() {
    const p = data.geom_xpos, R = data.geom_xmat;
    for (const { g, obj } of items) {
      const r = 9 * g;
      m4.set(R[r], R[r + 1], R[r + 2], p[3 * g], R[r + 3], R[r + 4], R[r + 5], p[3 * g + 1], R[r + 6], R[r + 7], R[r + 8], p[3 * g + 2], 0, 0, 0, 1);
      obj.matrix.copy(m4); obj.matrixWorldNeedsUpdate = true;
    }
  }
  let follow = true; const last = new THREE.Vector3();
  function render() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
    sync();
    if (follow) {   // keep the camera's offset to the robot while it walks
      const x = data.xpos[3 * followBody], y = data.xpos[3 * followBody + 1];
      const d = new THREE.Vector3(x - last.x, y - last.y, 0); camera.position.add(d); controls.target.add(d); last.set(x, y, 0);
    }
    controls.update(); renderer.render(scene, camera);
  }
  return { render, setFollow(v) { follow = v; last.set(data.xpos[3 * followBody], data.xpos[3 * followBody + 1], 0); }, get follow() { return follow; }, scene, camera, renderer };
}
