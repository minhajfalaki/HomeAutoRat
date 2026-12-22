// Draws the robot (Berkeley Humanoid Lite, CC BY-SA 4.0) inside the apartment view: the visual mesh geoms (group 2) of one
// free-floating body tree, posed every frame from body poses in the MuJoCo frame and mapped to glTF with the frame matrix F.
// Local physics: the scene model itself (poses from its data). Remote physics: a robot-only model compiled from
// model/bhl/berkeley_humanoid_lite.xml just for its meshes and geom offsets; poses come by body name from the server stream.
import * as THREE from 'three';

const GEOM_MESH = 7, OBJ_BODY = 1;

/**
 * @param model     MjModel holding the robot
 * @param rootBody  body id of the robot's root in that model
 * @param F         THREE.Matrix4, MuJoCo -> glTF (scene.js frameMatrix)
 * @param poseOf    (bodyId in `model`) -> [x,y,z, w,x,y,z] world pose in the MuJoCo frame, or null (not known yet)
 */
export function createRobotMeshes({ mj, model, rootBody, F, poseOf }) {
  const group = new THREE.Group(); group.name = 'robot'; group.matrixAutoUpdate = false; group.matrix.copy(F);
  const items = [];
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_type[g] !== GEOM_MESH || model.geom_group[g] !== 2 || model.body_rootid[model.geom_bodyid[g]] !== rootBody) continue;
    const id = model.geom_dataid[g], va = model.mesh_vertadr[id], vn = model.mesh_vertnum[id], fa = model.mesh_faceadr[id], fn = model.mesh_facenum[id];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(model.mesh_vert.subarray(3 * va, 3 * (va + vn))), 3));
    geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(model.mesh_face.subarray(3 * fa, 3 * (fa + fn))), 1));
    geo.computeVertexNormals();
    const rgba = model.geom_rgba.subarray(4 * g, 4 * g + 4);
    const col = rgba[0] === 0.5 && rgba[1] === 0.5 && rgba[2] === 0.5 ? new THREE.Color(0xc9ced6) : new THREE.Color(rgba[0], rgba[1], rgba[2]);
    const obj = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: col, roughness: 0.55, metalness: 0.1 }));
    obj.matrixAutoUpdate = false; obj.raycast = () => {};        // never picked
    const local = new THREE.Matrix4().compose(
      new THREE.Vector3(...model.geom_pos.subarray(3 * g, 3 * g + 3)),
      new THREE.Quaternion(model.geom_quat[4 * g + 1], model.geom_quat[4 * g + 2], model.geom_quat[4 * g + 3], model.geom_quat[4 * g]),
      new THREE.Vector3(1, 1, 1));
    group.add(obj); items.push({ body: model.geom_bodyid[g], local, obj });
  }
  const bodies = [...new Set(items.map((i) => i.body))];
  const names = new Map(bodies.map((b) => [b, mj.mj_id2name(model, OBJ_BODY, b)]));
  const B = new THREE.Matrix4(), P = new THREE.Vector3(), Q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1);
  return {
    group, count: items.length, bodyNames: [...names.values()],
    sync() {
      const cache = new Map();
      for (const { body, local, obj } of items) {
        let m = cache.get(body);
        if (!m) {
          const p = poseOf(body);
          if (!p) { obj.visible = false; continue; }
          P.set(p[0], p[1], p[2]); Q.set(p[4], p[5], p[6], p[3]);
          m = B.clone().compose(P, Q, one); cache.set(body, m);
        }
        obj.visible = true; obj.matrix.multiplyMatrices(m, local); obj.matrixWorldNeedsUpdate = true;
      }
    },
  };
}

/** Robot-only model for the remote mode (meshes + geom offsets). get(path) -> Uint8Array, as in scene_files.js. */
export async function loadRobotModel(mj, get, rootName = 'base') {
  const list = JSON.parse(new TextDecoder().decode(await get('model/bhl/files.json')));
  const mk = (p) => { let c = ''; for (const s of p.split('/').filter(Boolean)) { c += '/' + s; try { mj.FS.mkdir(c); } catch { /* exists */ } } };
  await Promise.all(list.map(async (f) => { mk(`/robot/${f.split('/').slice(0, -1).join('/')}`); mj.FS.writeFile(`/robot/${f}`, await get(`model/bhl/${f}`)); }));
  const model = mj.MjModel.from_xml_path('/robot/berkeley_humanoid_lite.xml');
  return { model, rootBody: mj.mj_name2id(model, OBJ_BODY, rootName) };
}
