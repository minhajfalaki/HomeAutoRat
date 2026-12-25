// MuJoCo WASM side (Local physics). Two scenes (src/scene_files.js):
//   robot (default)  model/scene_bhl_apartment.xml: apartment + Berkeley Humanoid Lite. Parts are passive (no actuators), start in
//                    their starting state (initial:<joint> numerics, applied in endSetup() once the GLB offsets are measured
//                    against the closed pose), and the timestep stays the policy's physics_dt (the walker checks it).
//   test             model/scene_test.xml: apartment + test actuators, the press-and-hold door test page (?scene=test).
// Parts are found by name: joint name = body name = GLB node name; joints inside a free-floating body's tree (the robot) are not parts.
// The page never writes a part's qpos except for the starting state; motion goes through actuator ctrl (test) or contact (robot).
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import { SCENES, writeSceneFiles, resetScene } from './scene_files.js';

const OBJ = { body: 1, joint: 3, site: 6, actuator: 19 };
const JNT = { free: 0, slide: 2, hinge: 3 };

export async function createSim(onProgress = () => {}, { timestep, scene = 'robot' } = {}) {
  const base = import.meta.env.BASE_URL;
  const mj = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
  const get = async (p) => {
    const r = await fetch(`${base}${p}`);
    if (!r.ok) throw new Error(`cannot fetch ${p}: ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  };
  const entry = await writeSceneFiles(mj, get, scene, (k, n) => onProgress(`Loading robot meshes ${k}/${n}…`));
  onProgress('Building physics model…');
  const model = mj.MjModel.from_xml_path(entry);
  const robot = SCENES[scene].robot;
  if (timestep && !robot) model.opt.timestep = timestep;   // test page: override of the MJCF's 0.002 (config.json physicsTimestep)
  const data = new mj.MjData(model);
  mj.mj_forward(model, data);                              // closed pose (qpos0): scene.js measures the GLB node offsets against it

  const freeRoots = new Set();
  for (let j = 0; j < model.njnt; j++) if (model.jnt_type[j] === JNT.free) freeRoots.add(model.body_rootid[model.jnt_bodyid[j]]);
  const parts = [];
  const byName = new Map();
  for (let j = 0; j < model.njnt; j++) {
    const name = mj.mj_id2name(model, OBJ.joint, j);
    const type = model.jnt_type[j] === JNT.hinge ? 'hinge' : model.jnt_type[j] === JNT.slide ? 'slide' : null;
    if (!type || freeRoots.has(model.body_rootid[model.jnt_bodyid[j]])) continue;
    const body = mj.mj_name2id(model, OBJ.body, name);
    const act = mj.mj_name2id(model, OBJ.actuator, `${name}_act`);
    if (body < 0 || (!robot && act < 0)) throw new Error(`part ${name}: missing body or actuator`);
    const lo = model.jnt_range[2 * j], hi = model.jnt_range[2 * j + 1];
    const p = {
      name, type, joint: j, body, act,
      qadr: model.jnt_qposadr[j], dadr: model.jnt_dofadr[j], lo, hi,
      cLo: act >= 0 ? model.actuator_ctrlrange[2 * act] : lo, cHi: act >= 0 ? model.actuator_ctrlrange[2 * act + 1] : hi,
      ctrl: 0, lastDir: -1, // lastDir=-1: a part-way press before any movement would open it
    };
    parts.push(p); byName.set(name, p);
  }
  const siteId = mj.mj_name2id(model, OBJ.site, 'robot_spawn');
  const spawn = siteId >= 0 ? Array.from(data.site_xpos.slice(3 * siteId, 3 * siteId + 3)) : null;

  return {
    parts, byName, spawn, timestep: model.opt.timestep, robot, scene,
    q: (p) => data.qpos[p.qadr],
    /** 0 = closed, 1 = fully open */
    frac: (p) => { const r = p.hi - p.lo; return r < 1e-9 ? 0 : (data.qpos[p.qadr] - p.lo) / r; },
    setCtrl(p, v) { if (p.act < 0) return; p.ctrl = Math.min(p.cHi, Math.max(p.cLo, v)); data.ctrl[p.act] = p.ctrl; },
    /** body world pose in MuJoCo frame: [x,y,z, w,x,y,z] */
    bodyPose(p) { return poseOf(p.body); },
    poseOf,
    /** robot scene: parts to their starting state (call after the GLB offsets are measured) */
    endSetup() { if (robot) resetScene(mj, model, data); },
    reset() { resetScene(mj, model, data); },
    model, data, mj,
    time: () => data.time,
    send() {},
    status: 'local',
    /** true when no part is being driven and nothing is moving, so stepping can be skipped (test scene; the robot never settles) */
    settled() {
      if (robot) return false;
      const qv = data.qvel, qp = data.qpos;
      for (const p of parts) if (Math.abs(qv[p.dadr]) > 1e-3 || Math.abs(p.ctrl - qp[p.qadr]) > 5e-4) return false;
      return true;
    },
    step: () => mj.mj_step(model, data),
    forward: () => mj.mj_forward(model, data),
    ncon: () => data.ncon,
  };
  function poseOf(i) {
    const xp = data.xpos, xq = data.xquat;
    return [xp[3 * i], xp[3 * i + 1], xp[3 * i + 2], xq[4 * i], xq[4 * i + 1], xq[4 * i + 2], xq[4 * i + 3]];
  }
}
