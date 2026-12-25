// Scene loading shared by the page (src/sim.js) and Node tests: no DOM, no Vite-only imports.
//   SCENES.robot  model/scene_bhl_apartment.xml: apartment.xml + the robot (model/bhl, CC BY-SA 4.0) attached at robot_spawn
//   SCENES.test   model/scene_test.xml: apartment.xml + the test actuators (the door test page)
// get(path) returns the file's bytes (Uint8Array) for a path relative to the served root (public/ in the page).
// The starting state is JS's copy of sim/scene.py: custom numerics `initial:<joint>` set qpos after mj_resetData; qpos0 stays
// the closed pose (MuJoCo measures joint displacement from qpos0).

export const SCENES = {
  robot: { entry: 'scene_bhl_apartment.xml', files: ['scene_bhl_apartment.xml', 'apartment.xml'], robot: true },
  test: { entry: 'scene_test.xml', files: ['scene_test.xml', 'apartment.xml', 'apartment_test_actuators.xml'], robot: false },
};
const OBJ = { joint: 3, numeric: 21 };   // mjtObj (mjOBJ_NUMERIC = 21 in this build)
const JNT = { slide: 2, hinge: 3 };
const PREFIX = 'initial:';

function mkdirs(mj, path) {
  let cur = '';
  for (const part of path.split('/').filter(Boolean)) { cur += '/' + part; try { mj.FS.mkdir(cur); } catch { /* exists */ } }
}

/** Write the scene (and for the robot scene model/bhl/*, listed in model/bhl/files.json) under /model. Returns the entry path. */
export async function writeSceneFiles(mj, get, sceneKey, onProgress = () => {}) {
  const sc = SCENES[sceneKey];
  if (!sc) throw new Error(`unknown scene ${sceneKey}`);
  mkdirs(mj, '/model');
  for (const f of sc.files) mj.FS.writeFile(`/model/${f}`, await get(`model/${f}`));
  if (sc.robot) {
    const list = JSON.parse(new TextDecoder().decode(await get('model/bhl/files.json')));
    let done = 0;
    await Promise.all(list.map(async (f) => {
      const data = await get(`model/bhl/${f}`);
      mkdirs(mj, `/model/bhl/${f.split('/').slice(0, -1).join('/')}`);
      mj.FS.writeFile(`/model/bhl/${f}`, data);
      onProgress(++done, list.length);
    }));
  }
  return `/model/${sc.entry}`;
}

/** [[qpos address, value], ...] from every `initial:<joint>` numeric (hinge/slide only, clamped to the joint range). */
export function initialState(mj, model) {
  const out = [];
  for (let i = 0; i < model.nnumeric; i++) {
    const name = mj.mj_id2name(model, OBJ.numeric, i) || '';
    if (!name.startsWith(PREFIX)) continue;
    const j = mj.mj_name2id(model, OBJ.joint, name.slice(PREFIX.length));
    if (j < 0 || (model.jnt_type[j] !== JNT.hinge && model.jnt_type[j] !== JNT.slide)) continue;
    let v = model.numeric_data[model.numeric_adr[i]];
    if (model.jnt_limited[j]) v = Math.min(Math.max(v, model.jnt_range[2 * j]), model.jnt_range[2 * j + 1]);
    out.push([model.jnt_qposadr[j], v]);
  }
  return out;
}

/** sim/scene.py reset_scene: mj_resetData, parts at their starting state, mj_forward. */
export function resetScene(mj, model, data) {
  mj.mj_resetData(model, data);
  for (const [adr, v] of initialState(mj, model)) data.qpos[adr] = v;
  mj.mj_forward(model, data);
}
