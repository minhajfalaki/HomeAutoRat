// MuJoCo WASM side: loads model/scene_test.xml (apartment.xml + test actuators) and exposes per-part joint/actuator access.
// Parts are found by name: joint name = body name = GLB node name. Nothing writes qpos; motion only goes through actuator ctrl.
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';

const OBJ = { body: 1, joint: 3, site: 6, actuator: 19 };
const JNT = { slide: 2, hinge: 3 };

export async function createSim(onProgress = () => {}, { timestep } = {}) {
  const base = import.meta.env.BASE_URL;
  const mj = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
  mj.FS.mkdir('/model');
  for (const f of ['scene_test.xml', 'apartment.xml', 'apartment_test_actuators.xml']) {
    const r = await fetch(`${base}model/${f}`);
    if (!r.ok) throw new Error(`cannot fetch model/${f}: ${r.status}`);
    mj.FS.writeFile(`/model/${f}`, await r.text());
  }
  onProgress('Building physics model…');
  const model = mj.MjModel.from_xml_path('/model/scene_test.xml');
  if (timestep) model.opt.timestep = timestep;   // page-side override of the MJCF's 0.002 (see config.json physicsTimestep)
  const data = new mj.MjData(model);
  mj.mj_forward(model, data);

  const parts = [];
  const byName = new Map();
  for (let j = 0; j < model.njnt; j++) {
    const name = mj.mj_id2name(model, OBJ.joint, j);
    const type = model.jnt_type[j] === JNT.hinge ? 'hinge' : model.jnt_type[j] === JNT.slide ? 'slide' : null;
    if (!type) continue;
    const body = mj.mj_name2id(model, OBJ.body, name);
    const act = mj.mj_name2id(model, OBJ.actuator, `${name}_act`);
    if (body < 0 || act < 0) throw new Error(`part ${name}: missing body or actuator`);
    const p = {
      name, type, joint: j, body, act,
      qadr: model.jnt_qposadr[j], dadr: model.jnt_dofadr[j],
      lo: model.jnt_range[2 * j], hi: model.jnt_range[2 * j + 1],
      cLo: model.actuator_ctrlrange[2 * act], cHi: model.actuator_ctrlrange[2 * act + 1],
      ctrl: 0, lastDir: -1, // lastDir=-1: a part-way press before any movement would open it
    };
    parts.push(p); byName.set(name, p);
  }
  const siteId = mj.mj_name2id(model, OBJ.site, 'robot_spawn');
  const spawn = siteId >= 0 ? Array.from(data.site_xpos.slice(3 * siteId, 3 * siteId + 3)) : null;

  return {
    parts, byName, spawn, timestep: model.opt.timestep,
    q: (p) => data.qpos[p.qadr],
    /** 0 = closed, 1 = fully open */
    frac: (p) => { const r = p.hi - p.lo; return r < 1e-9 ? 0 : (data.qpos[p.qadr] - p.lo) / r; },
    setCtrl(p, v) { p.ctrl = Math.min(p.cHi, Math.max(p.cLo, v)); data.ctrl[p.act] = p.ctrl; },
    /** body world pose in MuJoCo frame: [x,y,z, w,x,y,z] */
    bodyPose(p) {
      const xp = data.xpos, xq = data.xquat, i = p.body;
      return [xp[3 * i], xp[3 * i + 1], xp[3 * i + 2], xq[4 * i], xq[4 * i + 1], xq[4 * i + 2], xq[4 * i + 3]];
    },
    model, data, mj,
    time: () => data.time,
    send() {},
    status: 'local',
    /** true when no part is being driven and nothing is moving, so stepping can be skipped (all joints are 1-dof hinge/slide) */
    settled() {
      const qv = data.qvel, qp = data.qpos;
      for (const p of parts) if (Math.abs(qv[p.dadr]) > 1e-3 || Math.abs(p.ctrl - qp[p.qadr]) > 5e-4) return false;
      return true;
    },
    step: () => mj.mj_step(model, data),
    forward: () => mj.mj_forward(model, data),
    ncon: () => data.ncon,
  };
}
