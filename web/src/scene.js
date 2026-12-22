// three.js side: renders the GLB, copies MuJoCo body poses onto the matching GLB nodes, picking and highlights.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { computeBoundsTree, disposeBoundsTree, acceleratedRaycast } from 'three-mesh-bvh';

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

/** The ONE glTF (Y-up) <-> MuJoCo (Z-up) conversion, from the manifest `frame`:
 *  x_gltf = X + x0,  y_gltf = Z,  z_gltf = y0 - Y   i.e.  F = T(x0, 0, y0) * Rx(-90deg).  Everything else is in glTF space. */
export function frameMatrix(frame) {
  return new THREE.Matrix4().makeTranslation(frame.x0, 0, frame.y0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
}

/** fetch + decode the GLB (meshopt, WebP via the browser); runs in parallel with the MuJoCo WASM start-up */
export function loadGlb(glbUrl, onProgress) {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  return loader.loadAsync(glbUrl, (e) => e.total && onProgress?.(e.loaded / e.total));
}

export async function createScene({ canvas, gltf, sim, frame, config, onProgress }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  const touch = matchMedia('(pointer: coarse)').matches;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, touch ? config.maxPixelRatioTouch : config.maxPixelRatio));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x20242b);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, config.ambientIntensity));
  const sun = new THREE.DirectionalLight(0xffffff, config.sunIntensity); sun.position.set(-20, 40, 15); scene.add(sun);

  const root = gltf.scene;
  // The GLB gives every material a full-strength emissive texture (baked light). On top of the lit base colour it washes everything out.
  root.traverse((o) => { if (o.isMesh) for (const m of [].concat(o.material)) if (m.emissiveMap) m.emissiveIntensity = config.emissiveIntensity; });
  scene.add(root);
  root.updateMatrixWorld(true);

  // ---- picking structures (before any overlay meshes exist)
  const meshes = [];
  const meshPart = new Map();            // Mesh -> part name (movable) | null (static)
  root.traverse((o) => { if (o.isMesh) { meshes.push(o); meshPart.set(o, null); } });
  for (const p of sim.parts) {
    const n = root.getObjectByName(p.name);
    if (!n) throw new Error(`GLB has no node named ${p.name}`);
    p.node = n;
    p.meshes = [];
    n.traverse((o) => { if (o.isMesh) { meshPart.set(o, p.name); p.meshes.push(o); } });
  }
  onProgress?.('Indexing geometry for picking…');
  // indirect BVH: does not reorder index buffers, which different geometries in this GLB share (accessor dedup)
  for (const g of new Set(meshes.map((m) => m.geometry))) g.computeBoundsTree({ strategy: 0, indirect: true });

  // ---- pose sync: node_world(t) = F * T_body(t) * O,   O = (F*T_body(0))^-1 * node_world(0)   (O is the fixed node-vs-body offset)
  const F = frameMatrix(frame);
  const tmpP = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
  const bodyMatrix = (pose, out) => {
    tmpP.set(pose[0], pose[1], pose[2]); tmpQ.set(pose[4], pose[5], pose[6], pose[3]); // mujoco quat is w,x,y,z
    return out.compose(tmpP, tmpQ, one).premultiply(F);
  };
  const B = new THREE.Matrix4(), W = new THREE.Matrix4(), PI = new THREE.Matrix4();
  for (const p of sim.parts) {
    p.offset = bodyMatrix(sim.bodyPose(p), new THREE.Matrix4()).invert().multiply(p.node.matrixWorld);
    p.node.matrixAutoUpdate = false;
    p.node.parent.updateWorldMatrix(true, false);
    p.parentInv = p.node.parent.matrixWorld.clone().invert();
  }
  function syncPoses() {
    for (const p of sim.parts) {
      W.multiplyMatrices(bodyMatrix(sim.bodyPose(p), B), p.offset);
      p.node.matrix.multiplyMatrices(p.parentInv, W);
      p.node.matrixWorldNeedsUpdate = true;
    }
  }
  syncPoses();

  // ---- highlights: translucent overlay meshes that share each part's geometry (materials are shared across the GLB, so never tint them)
  const mkMat = (hex) => new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: config.highlightOpacity, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, side: THREE.DoubleSide });
  const mats = { hover: mkMat(config.hoverColor), press: mkMat(config.pressColor) };
  const overlays = new Map();
  function overlayFor(p) {
    if (!overlays.has(p.name)) {
      const list = p.meshes.map((m) => { const o = new THREE.Mesh(m.geometry, mats.hover); o.visible = false; o.raycast = () => {}; o.renderOrder = 5; m.add(o); return o; });
      overlays.set(p.name, list);
    }
    return overlays.get(p.name);
  }
  let hl = { hover: null, press: null };
  function setHighlight(kind, p) {
    if (hl[kind] === p) return;
    hl[kind] = p;
    for (const [name, list] of overlays) for (const o of list) o.visible = false;
    const show = (part, mat) => { if (part) for (const o of overlayFor(part)) { o.material = mat; o.visible = true; } };
    show(hl.hover, mats.hover);
    show(hl.press, mats.press);   // pressed wins
  }

  // ---- camera + controls (our pointer handlers are registered first by main.js; OrbitControls respects controls.enabled)
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.12;
  controls.target.copy(centre); controls.target.y = 0.9;
  // start from the south-east at ~58 deg elevation, far enough that the whole footprint fits the narrower screen axis
  const fitDistance = () => {
    const R = 0.5 * Math.hypot(size.x, size.z) * 0.92, vf = THREE.MathUtils.degToRad(camera.fov) / 2;
    const hf = Math.atan(Math.tan(vf) * camera.aspect);
    return R / Math.sin(Math.min(vf, hf));
  };
  const home = () => {
    const d = fitDistance(), el = THREE.MathUtils.degToRad(58), az = THREE.MathUtils.degToRad(100);
    camera.position.set(controls.target.x + d * Math.cos(el) * Math.cos(az), controls.target.y + d * Math.sin(el), controls.target.z + d * Math.cos(el) * Math.sin(az));
  };
  camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight); home();
  controls.maxPolarAngle = Math.PI * 0.499;
  controls.update();

  // ---- spawn marker (robot_spawn site, MuJoCo frame -> glTF with the same F)
  let spawnMarker = null;
  if (sim.spawn && config.showSpawnMarker) {
    const g = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color: 0x31e07a, transparent: true, opacity: 0.8 });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.35, 40).rotateX(-Math.PI / 2), mat);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.2, 16).rotateX(Math.PI), mat);
    cone.position.y = 0.45; g.add(ring, cone);
    g.position.copy(new THREE.Vector3(...sim.spawn).applyMatrix4(F)); g.position.y += 0.01;
    g.name = 'robot_spawn_marker'; scene.add(g); spawnMarker = g;
  }

  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  /** returns the movable part under a client point, or null (a wall in front blocks the part behind it) */
  function pick(clientX, clientY) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const cutting = camera.position.y > config.dollhouse.whenCameraAbove;   // geometry above clipY is not drawn, so it must not be hit either
    const hit = ray.intersectObjects(meshes, false).find((h) => !cutting || h.point.y <= config.dollhouse.clipY);
    return hit ? sim.byName.get(meshPart.get(hit.object)) ?? null : null;
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize); resize();

  const clip = new THREE.Plane(new THREE.Vector3(0, -1, 0), config.dollhouse.clipY);
  /** dollhouse cut height (glTF y, metres); null = config.dollhouse.clipY. The robot follow camera cuts lower, so walls do not hide the robot */
  const setCut = (y) => { clip.constant = y ?? config.dollhouse.clipY; };
  const v3 = new THREE.Vector3();
  return {
    renderer, scene, camera, controls, ray, syncPoses, F, home: () => { home(); controls.update(); }, pick, setHighlight, spawnMarker, setCut,
    render: () => {
      controls.update();
      // dollhouse view: cut everything above clipY (ceiling slab, false ceiling) while the camera is above the roof
      const cut = camera.position.y > config.dollhouse.whenCameraAbove;
      if (cut !== (renderer.clippingPlanes.length > 0)) renderer.clippingPlanes = cut ? [clip] : [];
      renderer.render(scene, camera);
    },
    /** screen position (client px) of the centre of a part's visual bounds; for tests and debugging */
    debugHits(x, y) { const r = canvas.getBoundingClientRect(); ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1); ray.setFromCamera(ndc, camera); return ray.intersectObjects(meshes, false).slice(0, 6).map((h) => [h.object.name, meshPart.get(h.object), +h.point.y.toFixed(2), +h.distance.toFixed(2)]); },
    centreOf(p) { return new THREE.Box3().setFromObject(p.node).getCenter(new THREE.Vector3()); },
    project(p, where = 'top') {
      const bb = new THREE.Box3().setFromObject(p.node); bb.getCenter(v3);
      if (where === 'top') v3.y = bb.max.y;
      v3.project(camera);
      const c = v3;
      const r = canvas.getBoundingClientRect();
      return { x: r.left + (c.x + 1) / 2 * r.width, y: r.top + (1 - c.y) / 2 * r.height };
    },
    triangles: meshes.reduce((s, m) => s + (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3, 0),
  };
}
