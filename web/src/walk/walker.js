// Browser/Node port of robot/walker.py: PolicyRunner (observation -> ONNX -> joint targets) and Walker (one loop on a MuJoCo model).
// Same contract as docs/policy_contract.md and the same behaviour as the Python walker; the Python parity fixture is replayed
// against PolicyRunner by web/tests/walk_parity.mjs. No DOM access here, so it runs in a page and in Node.
//
// ONNX in onnxruntime-web is async, so a tick is async: `await walker.tick()` = one policy step + 80 physics steps (25 Hz).
// `ort` and the MuJoCo module are passed in, which keeps this file loadable in both environments.

export const CMD_LIMIT = [0.4, 0.3, 1.2];             // |vx| m/s, |vy| m/s, |wz| rad/s  (robot/walker.py CMD_LIMIT)
export const CMD_RATE = [0.8, 0.8, 2.5];              // max change per second
export const KICK_IDLE_S = 0.2, KICK_S = 0.3, KICK_VX = 0.4;   // robot/walker.py (idle 1.0 -> 0.2 on 2026-12-22)
export const KICK_VX_MIN = -0.35, KICK_VX_BELOW = 0.35;        // kick only if the new command's vx lies in this open interval
export const STANDING_HEIGHT = 0.627, FALL_FRACTION = 0.6, FALL_TILT_DEG = 45;

const OBJ = { body: 1, joint: 3, sensor: 20, actuator: 19 };   // mjtObj
const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const f32 = Math.fround;

/** Identical to upstream RlController.quat_rotate_inverse (q = w,x,y,z). */
export function quatRotateInverse(q, v) {
  const w = q[0], qx = q[1], qy = q[2], qz = q[3];
  const k = 2 * w * w - 1;
  const cx = qy * v[2] - qz * v[1], cy = qz * v[0] - qx * v[2], cz = qx * v[1] - qy * v[0];
  const dot = qx * v[0] + qy * v[1] + qz * v[2];
  return [v[0] * k - cx * w * 2 + qx * dot * 2, v[1] * k - cy * w * 2 + qy * dot * 2, v[2] * k - cz * w * 2 + qz * dot * 2];
}

/** Observation order (upstream's): command(3), gyro(3), projected gravity(3), joint_pos - default(22), joint_vel(22), previous action(22). */
export function buildObservation(cmd, gyro, quat, jointPos, jointVel, prevAction, defaults) {
  const n = defaults.length, obs = new Float32Array(9 + 3 * n);
  const g = quatRotateInverse(Array.from(quat, f32), [0, 0, -1]);
  obs.set(cmd, 0); obs.set(gyro, 3); obs[6] = g[0]; obs[7] = g[1]; obs[8] = g[2];
  for (let i = 0; i < n; i++) { obs[9 + i] = jointPos[i] - defaults[i]; obs[9 + n + i] = jointVel[i]; obs[9 + 2 * n + i] = prevAction[i]; }
  return obs;
}

export class PolicyRunner {
  /** @param cfg  web/src/walk/policy_humanoid.json   @param session  { run(Float32Array obs) -> Promise<Float32Array> } */
  constructor(cfg, session) {
    if (cfg.num_actions !== cfg.num_joints || cfg.action_indices.some((v, i) => v !== i)) throw new Error('only full-joint policies are supported');
    this.cfg = cfg; this.n = cfg.num_joints; this.session = session;
    this.defaults = Float32Array.from(cfg.default_joint_positions);
    this.scale = cfg.action_scale; this.lo = cfg.action_limit_lower; this.hi = cfg.action_limit_upper;
    this.prev = new Float32Array(this.n);
  }
  reset() { this.prev.fill(0); }
  /** One policy tick. Returns { action, target } (Float32Array each). */
  async act(cmd, gyro, quat, jointPos, jointVel) {
    const obs = buildObservation(cmd, gyro, quat, jointPos, jointVel, this.prev, this.defaults);
    const out = await this.session.run(obs);
    const action = new Float32Array(this.n);
    for (let i = 0; i < this.n; i++) action[i] = clip(out[i], this.lo, this.hi);
    this.prev = action;
    const target = new Float32Array(this.n);
    for (let i = 0; i < this.n; i++) target[i] = action[i] * this.scale + this.defaults[i];
    return { action, target };
  }
}

/** Wrap an onnxruntime(-web/-node) InferenceSession. Input name must be 'obs', output the first output. */
export function ortSession(ort, session, numObs) {
  if (session.inputNames[0] !== 'obs') throw new Error(`unexpected policy input ${session.inputNames[0]}`);
  return { async run(obs) { const r = await session.run({ obs: new ort.Tensor('float32', obs, [1, numObs]) }); return r[session.outputNames[0]].data; } };
}

export class Walker {
  /**
   * @param mj MuJoCo module, @param model MjModel, @param data MjData, @param cfg policy json, @param policySession { run } (see ortSession)
   * @param opts { baseJoint, torsoBody, footBodySuffix, quatSensor, gyroSensor, standingHeight, spawnPos, spawnYaw }
   */
  constructor(mj, model, data, cfg, policySession, opts = {}) {
    this.mj = mj; this.m = model; this.d = data; this.cfg = cfg;
    this.policyDt = cfg.policy_dt; this.physicsDt = cfg.physics_dt;
    this.substeps = Math.round(this.policyDt / this.physicsDt);
    if (Math.abs(model.opt.timestep - this.physicsDt) > 1e-12) throw new Error(`model timestep ${model.opt.timestep} != ${this.physicsDt}`);
    this.policy = new PolicyRunner(cfg, policySession);
    const n = this.n = this.policy.n;
    const id = (type, name) => mj.mj_name2id(model, type, name);
    const j = cfg.joints.map((nm) => id(OBJ.joint, nm)), a = cfg.joints.map((nm) => id(OBJ.actuator, nm));
    if (Math.min(...j) < 0 || Math.min(...a) < 0) throw new Error('robot joints/actuators from the config are missing in the model');
    this.qadr = j.map((i) => model.jnt_qposadr[i]); this.dadr = j.map((i) => model.jnt_dofadr[i]); this.aid = a;
    const bj = id(OBJ.joint, opts.baseJoint ?? 'base_freejoint');
    if (bj < 0 || model.jnt_type[bj] !== 0) throw new Error('free joint not found');
    this.bq = model.jnt_qposadr[bj]; this.bd = model.jnt_dofadr[bj];
    this.kp = cfg.joint_kp; this.kd = cfg.joint_kd; this.effort = cfg.effort_limits;
    this.defaults = Array.from(this.policy.defaults);
    this.quatSl = this._sensor(opts.quatSensor ?? 'imu_quat', 4); this.gyroSl = this._sensor(opts.gyroSensor ?? 'imu_gyro', 3);
    this.torso = id(OBJ.body, opts.torsoBody ?? 'imu_2');
    const suffix = opts.footBodySuffix ?? 'ankle_roll';
    this.feet = [];
    for (let g = 0; g < model.ngeom; g++) {
      if (!model.geom_contype[g]) continue;
      const name = mj.mj_id2name(model, OBJ.body, model.geom_bodyid[g]);
      if (name && name.endsWith(suffix)) this.feet.push(g);
    }
    if (this.torso < 0 || !this.feet.length) throw new Error('torso body or foot geoms not found');
    this.fallHeight = FALL_FRACTION * (opts.standingHeight ?? STANDING_HEIGHT);
    const q = data.qpos;
    this.spawnPos = opts.spawnPos ?? [q[this.bq], q[this.bq + 1], q[this.bq + 2]];
    this.spawnYaw = opts.spawnYaw ?? this._yaw([q[this.bq + 3], q[this.bq + 4], q[this.bq + 5], q[this.bq + 6]]);
    this.targetCmd = [0, 0, 0]; this.cmd = [0, 0, 0];
    this.reset();
  }

  // ---- public API --------------------------------------------------------------------------------------------
  walk(vx, vy, wz) { if (!this.fallen) this.targetCmd = [vx, vy, wz].map((v, i) => clip(v, -CMD_LIMIT[i], CMD_LIMIT[i])); }
  stop() { this.targetCmd = [0, 0, 0]; }

  reset() {
    const { m, d, mj } = this;
    for (let i = 0; i < 3; i++) d.qpos[this.bq + i] = this.spawnPos[i];
    const h = 0.5 * this.spawnYaw;
    d.qpos[this.bq + 3] = Math.cos(h); d.qpos[this.bq + 4] = 0; d.qpos[this.bq + 5] = 0; d.qpos[this.bq + 6] = Math.sin(h);
    for (let i = 0; i < this.n; i++) { d.qpos[this.qadr[i]] = this.defaults[i]; d.qvel[this.dadr[i]] = 0; d.ctrl[this.aid[i]] = 0; }
    for (let i = 0; i < 6; i++) d.qvel[this.bd + i] = 0;
    mj.mj_forward(m, d);
    d.qpos[this.bq + 2] -= (this._lowestFootZ() - this.spawnPos[2]) - 0.001;   // feet 1 mm above the floor (see robot/walker.py)
    mj.mj_forward(m, d);
    this.targetCmd = [0, 0, 0]; this.cmd = [0, 0, 0];
    this.policy.reset(); this.target = this.defaults.slice();
    this.k = 0; this.fallen = false; this.idleT = 0; this.kickT = 0;
  }

  /** One policy tick (25 Hz): runs the policy, then `substeps` physics steps with PD torques against the held target. */
  async tick() {
    await this._policyTick();
    for (let s = 0; s < this.substeps; s++) this.physicsStep();
  }
  async run(seconds) { for (let i = 0, n = Math.round(seconds / this.policyDt); i < n; i++) await this.tick(); }

  physicsStep() {
    const d = this.d;
    for (let i = 0; i < this.n; i++) {
      const tau = this.kp[i] * (this.target[i] - d.qpos[this.qadr[i]]) + this.kd[i] * (-d.qvel[this.dadr[i]]);
      d.ctrl[this.aid[i]] = clip(tau, -this.effort[i], this.effort[i]);
    }
    this.mj.mj_step(this.m, this.d);
  }

  state() {
    const d = this.d, q = this._baseQuat();
    return {
      time: d.time, pos: [d.qpos[this.bq], d.qpos[this.bq + 1], d.qpos[this.bq + 2]], quat: q, yaw: this._yaw(q),
      velWorld: [d.qvel[this.bd], d.qvel[this.bd + 1], d.qvel[this.bd + 2]],
      torsoHeight: this._torsoHeight(), tiltDeg: this._tilt(q), command: this.cmd.slice(), fallen: this.fallen,
    };
  }

  // ---- internals ---------------------------------------------------------------------------------------------
  async _policyTick() {
    this._updateFallen();
    if (this.fallen) { this.targetCmd = [0, 0, 0]; this.cmd = [0, 0, 0]; this.target = this.defaults.slice(); return; }
    const step = CMD_RATE.map((r) => r * this.policyDt);
    // Two policy quirks, measured on the Python walker (docs/decisions.md items 17 and 18): a command that ramps up slowly after
    // ~1 s standing never starts walking, so an axis leaving zero jumps to its target; and sideways/turn commands from a settled
    // stand do nothing (nor slow |vx| <= 0.3 ones), so leaving idle (>= 0.2 s) with |vx| < 0.35 first sends a 0.3 s forward step.
    const prev = this.cmd;
    this.cmd = prev.map((c, i) => (Math.abs(c) < 0.05 && Math.abs(this.targetCmd[i]) > 0.05) ? this.targetCmd[i] : c + clip(this.targetCmd[i] - c, -step[i], step[i]));
    const moving = this.cmd.some((c) => Math.abs(c) > 0.05);
    if (!moving) this.idleT += this.policyDt;
    else { if (this.idleT >= KICK_IDLE_S) this.kickT = (this.cmd[0] > KICK_VX_MIN && this.cmd[0] < KICK_VX_BELOW) ? KICK_S : 0; this.idleT = 0; }
    let cmdIn = this.cmd;
    if (this.kickT > 0) { cmdIn = [KICK_VX, 0, 0]; this.kickT -= this.policyDt; }
    const d = this.d, gyro = Array.from(d.sensordata.subarray(this.gyroSl, this.gyroSl + 3)), quat = Array.from(d.sensordata.subarray(this.quatSl, this.quatSl + 4));
    const jp = this.qadr.map((i) => d.qpos[i]), jv = this.dadr.map((i) => d.qvel[i]);
    const { target } = await this.policy.act(cmdIn, gyro, quat, jp, jv);
    this.target = Array.from(target);
  }

  _updateFallen() {
    if (!this.fallen && (this._torsoHeight() < this.fallHeight || this._tilt(this._baseQuat()) > FALL_TILT_DEG)) this.fallen = true;
  }
  _sensor(name, dim) {
    const i = this.mj.mj_name2id(this.m, OBJ.sensor, name);
    if (i < 0 || this.m.sensor_dim[i] !== dim) throw new Error(`sensor ${name} missing or wrong size`);
    return this.m.sensor_adr[i];
  }
  _baseQuat() { const q = this.d.qpos, b = this.bq + 3; return [q[b], q[b + 1], q[b + 2], q[b + 3]]; }
  _lowestFootZ() {
    const d = this.d, m = this.m; let lo = Infinity;
    for (const g of this.feet) {
      const x = d.geom_xpos, R = d.geom_xmat, s = m.geom_size;
      for (let c = 0; c < 8; c++) {
        const sx = (c & 1 ? 1 : -1) * s[3 * g], sy = (c & 2 ? 1 : -1) * s[3 * g + 1], sz = (c & 4 ? 1 : -1) * s[3 * g + 2];
        const z = x[3 * g + 2] + R[9 * g + 6] * sx + R[9 * g + 7] * sy + R[9 * g + 8] * sz;
        if (z < lo) lo = z;
      }
    }
    return lo;
  }
  _torsoHeight() { return this.d.xpos[3 * this.torso + 2] - this._lowestFootZ(); }
  _tilt(q) { const g = quatRotateInverse(q, [0, 0, -1]); return Math.acos(clip(-g[2], -1, 1)) * 180 / Math.PI; }
  _yaw(q) { const [w, x, y, z] = q; return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); }
}
