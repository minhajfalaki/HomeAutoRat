"""Walker: runs the Berkeley Humanoid Lite ONNX policy inside a MuJoCo model. One loop, no UDP, no gamepad.

Public surface (SPEC_NAV): walk(vx, vy, wz), stop(), state(), reset(). Navigation uses only these.
Contract: docs/policy_contract.md. config/robot.yaml picks the policy: `humanoid` drives all 22 joints; `legs_tucked` drives the 12
leg joints and holds the arms at a fixed pose with their own PD. ROBOT=<name> overrides the choice for one process. Nothing here knows about a particular house; the robot is found by joint names.

Timing: step() advances ONE physics step. Every `substeps` physics steps (policy_dt / physics_dt = 80) the policy runs
(25 Hz); PD torques are recomputed every physics step against the held target, as upstream's MujocoSimulator does.
The caller owns the world: step() calls mj_step, so other things in the scene move too.
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

# Must come before onnxruntime is imported: importing it fixes the process's OpenGL GPU, and MuJoCo's offscreen renderer then
# stays on the integrated GPU whatever is set later (owner's Optimus laptop, 2026-12-24; see sensors/__init__.py).
if sys.platform == "win32":
    os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "Berkeley-Humanoid-Lite"
DEFAULT_CONFIG = UPSTREAM / "configs" / "policy_humanoid.yaml"
ROBOTS = REPO / "config" / "robot.yaml"

# Safe command envelope: 80% of the fully-surviving box measured in docs/envelope_sweep.csv (policy_contract.md section 7).
CMD_LIMIT = np.array([0.4, 0.3, 1.2])            # |vx| m/s, |vy| m/s, |wz| rad/s
KICK_IDLE_S, KICK_S, KICK_VX = 0.2, 0.3, 0.4      # idle-start kick, see Walker._policy_tick (idle 1.0 -> 0.2: decisions.md 2026-12-22)
KICK_VX_MIN, KICK_VX_BELOW = -0.35, 0.35          # kick only if the new command's vx lies in this open interval (was |vx| < 0.2)
CMD_RATE = np.array([0.8, 0.8, 2.5])             # max change per second (m/s^2, m/s^2, rad/s^2); validated by tools/bhl/walk_test.py
STANDING_HEIGHT = 0.627                          # torso above lowest foot corner, docs/robot_notes.md section 3
FALL_FRACTION, FALL_TILT_DEG = 0.6, 45.0


def robot_name(name: str | None = None) -> str:
    """The robot to use: the argument, else the environment variable ROBOT, else config/robot.yaml's `robot`."""
    return name or os.environ.get("ROBOT") or yaml.safe_load(open(ROBOTS, encoding="utf-8"))["robot"]


def robot_entry(name: str) -> dict:
    """One entry of config/robot.yaml: policy_config (absolute path), hold ({joint: rad}, joints the policy does not drive) and
    follower ({setting: value}, the speeds navigation must use with this robot)."""
    robots = yaml.safe_load(open(ROBOTS, encoding="utf-8"))["robots"]
    if name not in robots:
        raise ValueError(f"robot {name!r} is not in {ROBOTS}: {sorted(robots)}")
    e = robots[name]
    return dict(policy_config=REPO / e["policy_config"], hold=dict(e.get("hold") or {}), follower=dict(e.get("follower") or {}))


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Identical to upstream rl_controller.RlController.quat_rotate_inverse (q = w,x,y,z)."""
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * (np.dot(q_vec, v)) * 2.0
    return a - b + c


def build_observation(cmd, base_ang_vel, base_quat, joint_pos, joint_vel, prev_action, default_pos, gravity=(0.0, 0.0, -1.0)):
    """Observation exactly as upstream builds it (policy_contract.md section 6). Pure function; used by the parity test."""
    proj_g = quat_rotate_inverse(np.asarray(base_quat), np.asarray(gravity, dtype=np.float32))
    return np.concatenate([cmd, base_ang_vel, proj_g, joint_pos - default_pos, joint_vel, prev_action]).astype(np.float32)


class PolicyRunner:
    """Observation -> ONNX policy -> scaled joint targets. No MuJoCo: the parity test drives this class directly.

    Matches upstream RlController.update (policy_contract.md sections 6 and 8): previous action is the raw clipped
    policy output; target = clipped action * action_scale + default_joint_positions.
    A policy may drive a subset of the joints (`action_indices`): it then observes only those, and the others' target is their
    default position, or `hold` ({joint name: rad}) if given. Joint arrays in and out always cover every joint, in config order.
    """

    def __init__(self, config: str | Path = DEFAULT_CONFIG, policy: str | Path | None = None, hold: dict | None = None):
        cfg = yaml.safe_load(open(config))
        self.cfg = cfg
        self.n = int(cfg["num_joints"])
        self.act_idx = np.asarray(cfg["action_indices"], dtype=int)            # joints the policy observes and drives
        self.n_act = len(self.act_idx)
        if int(cfg["num_actions"]) != self.n_act or int(cfg["num_observations"]) != 9 + 3 * self.n_act:
            raise ValueError(f"{config}: num_actions, action_indices and num_observations do not fit together")
        self.default = np.array(cfg["default_joint_positions"], dtype=np.float32)
        for name, v in (hold or {}).items():
            i = list(cfg["joints"]).index(name)
            if i in self.act_idx:
                raise ValueError(f"{name} is driven by the policy: it cannot be held")
            self.default[i] = v
        self.scale = float(cfg["action_scale"])
        self.act_lo, self.act_hi = float(cfg["action_limit_lower"]), float(cfg["action_limit_upper"])
        path = Path(policy) if policy else UPSTREAM / cfg["policy_checkpoint_path"]
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 1     # a small network: a thread pool only slows parallel workers down
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        if self.in_name != "obs" or self.session.get_inputs()[0].shape != [1, int(cfg["num_observations"])]:
            raise ValueError(f"unexpected policy input {self.in_name} {self.session.get_inputs()[0].shape}")
        self.prev_action = np.zeros(self.n_act, dtype=np.float32)

    def reset(self) -> None:
        self.prev_action[:] = 0.0

    def act(self, cmd, gyro, quat, joint_pos, joint_vel):
        """One policy tick. Returns (raw clipped action, target positions of every joint), both float32."""
        k = self.act_idx
        obs = build_observation(np.asarray(cmd, np.float32), np.asarray(gyro, np.float32), np.asarray(quat, np.float32),
                                np.asarray(joint_pos, np.float32)[k], np.asarray(joint_vel, np.float32)[k], self.prev_action,
                                self.default[k])
        act = np.clip(self.session.run(None, {self.in_name: obs[None]})[0][0], self.act_lo, self.act_hi).astype(np.float32)
        self.prev_action = act
        target = self.default.copy(); target[k] = act * self.scale + self.default[k]
        return act, target


@dataclasses.dataclass
class WalkerState:
    time: float
    pos: np.ndarray            # base frame origin, world (x, y, z)
    quat: np.ndarray           # base orientation w, x, y, z
    yaw: float
    vel_world: np.ndarray      # base linear velocity, world
    vel_body: np.ndarray       # base linear velocity, body frame
    ang_vel_body: np.ndarray
    torso_height: float        # torso point above lowest foot corner (fall-rule quantity)
    tilt_deg: float
    command: np.ndarray        # rate-limited command currently fed to the policy
    fallen: bool


class Walker:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: str | Path | None = None,
                 policy: str | Path | None = None, base_joint: str = "base_freejoint", torso_body: str = "imu_2",
                 foot_body_suffix: str = "ankle_roll", quat_sensor: str = "imu_quat", gyro_sensor: str = "imu_gyro",
                 standing_height: float = STANDING_HEIGHT, spawn_pos=None, spawn_yaw: float | None = None,
                 robot: str | None = None):
        """robot: a name in config/robot.yaml (default: see robot_name). config: a policy config file instead, nothing held."""
        self.m, self.d = model, data
        self.robot = None if config else robot_name(robot)
        entry = robot_entry(self.robot) if self.robot else dict(policy_config=config, hold={}, follower={})
        config = entry["policy_config"]
        self.follower = entry["follower"]             # for sim.nav_bridge.SceneNav.nav_params
        cfg = yaml.safe_load(open(config))
        self.cfg = cfg
        self.policy_dt, self.physics_dt = float(cfg["policy_dt"]), float(cfg["physics_dt"])
        self.substeps = int(round(self.policy_dt / self.physics_dt))
        if abs(model.opt.timestep - self.physics_dt) > 1e-12:
            raise ValueError(f"model timestep {model.opt.timestep} != policy physics_dt {self.physics_dt}; set model.opt.timestep")
        self.policy = PolicyRunner(config, policy, entry["hold"])
        n = self.policy.n
        self.names = list(cfg["joints"])
        j = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in self.names]
        a = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm) for nm in self.names]
        if min(j) < 0 or min(a) < 0:
            raise ValueError("robot joints/actuators from the config are missing in the model")
        self.qadr = np.array([model.jnt_qposadr[i] for i in j]); self.dadr = np.array([model.jnt_dofadr[i] for i in j])
        self.aid = np.array(a)
        bj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, base_joint)
        if bj < 0 or model.jnt_type[bj] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"free joint {base_joint!r} not found")
        self.bq, self.bd = model.jnt_qposadr[bj], model.jnt_dofadr[bj]
        self.kp, self.kd = (np.asarray(cfg[k], dtype=np.float64) for k in ("joint_kp", "joint_kd"))
        self.effort = np.asarray(cfg["effort_limits"], dtype=np.float64)
        self.default = self.policy.default
        self.n = n
        # sensors
        self._quat_sl = self._sensor(quat_sensor, 4); self._gyro_sl = self._sensor(gyro_sensor, 3)
        # fall rule
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, torso_body)
        self.feet = [g for g in range(model.ngeom) if model.geom_contype[g] and
                     mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]).endswith(foot_body_suffix)]
        if self.torso < 0 or not self.feet:
            raise ValueError("torso body or foot geoms not found")
        self._corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
        self.fall_height = FALL_FRACTION * standing_height
        # spawn
        self.spawn_pos = np.array(data.qpos[self.bq:self.bq + 3] if spawn_pos is None else spawn_pos, dtype=np.float64)
        self.spawn_yaw = self._yaw(data.qpos[self.bq + 3:self.bq + 7]) if spawn_yaw is None else float(spawn_yaw)
        self._target_cmd = np.zeros(3); self.cmd = np.zeros(3)
        self.target = self.default.astype(np.float64).copy()
        self._k = 0; self.fallen = False; self._idle_t = 0.0; self._kick_t = 0.0
        self.reset()

    # ---- public API ------------------------------------------------------------------------------------------
    def walk(self, vx: float, vy: float, wz: float) -> None:
        """Set the commanded body-frame velocity (m/s, m/s, rad/s). Clamped to the safe envelope, rate-limited."""
        if not self.fallen:
            self._target_cmd = np.clip([vx, vy, wz], -CMD_LIMIT, CMD_LIMIT)

    def stop(self) -> None:
        self._target_cmd = np.zeros(3)

    def reset(self) -> None:
        """Stand the robot up at the spawn point (z = floor height there) with default joints, zero velocity, zero command."""
        m, d = self.m, self.d
        d.qpos[self.bq:self.bq + 3] = self.spawn_pos
        h = 0.5 * self.spawn_yaw
        d.qpos[self.bq + 3:self.bq + 7] = [np.cos(h), 0.0, 0.0, np.sin(h)]
        d.qpos[self.qadr] = self.default
        d.qvel[self.bd:self.bd + 6] = 0.0; d.qvel[self.dadr] = 0.0
        d.ctrl[self.aid] = 0.0
        mujoco.mj_forward(m, d)
        # spawn_pos z is the FLOOR height under the spawn point: lower the base until the lowest foot corner is 1 mm above it,
        # so the robot does not drop and bounce (upstream spawns at base z = 0, about 4 cm above the floor).
        d.qpos[self.bq + 2] -= (self._lowest_foot_z() - self.spawn_pos[2]) - 0.001
        mujoco.mj_forward(m, d)
        self._target_cmd[:] = 0.0; self.cmd[:] = 0.0
        self.policy.reset(); self.target = self.default.astype(np.float64).copy()
        self._k = 0; self.fallen = False; self._idle_t = 0.0; self._kick_t = 0.0

    def step(self) -> None:
        """Advance one physics step (policy runs every `substeps` steps)."""
        if self._k % self.substeps == 0:
            self._policy_tick()
        self._k += 1
        q = self.d.qpos[self.qadr]; qd = self.d.qvel[self.dadr]
        tau = np.clip(self.kp * (self.target - q) + self.kd * (-qd), -self.effort, self.effort)
        self.d.ctrl[self.aid] = tau
        mujoco.mj_step(self.m, self.d)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / self.physics_dt))):
            self.step()

    def state(self) -> WalkerState:
        d = self.d
        quat = np.array(d.qpos[self.bq + 3:self.bq + 7])
        vw = np.array(d.qvel[self.bd:self.bd + 3])
        R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
        height = self._torso_height()
        tilt = self._tilt(quat)
        return WalkerState(time=d.time, pos=np.array(d.qpos[self.bq:self.bq + 3]), quat=quat, yaw=self._yaw(quat),
                           vel_world=vw, vel_body=R.T @ vw, ang_vel_body=np.array(d.sensordata[self._gyro_sl]),
                           torso_height=height, tilt_deg=tilt, command=self.cmd.copy(), fallen=self.fallen)

    # ---- internals -------------------------------------------------------------------------------------------
    def _policy_tick(self) -> None:
        self._update_fallen()
        if self.fallen:
            self._target_cmd[:] = 0.0; self.cmd[:] = 0.0
            self.target = self.default.astype(np.float64).copy()      # limp at the default pose; no policy while fallen
            return
        step = CMD_RATE * self.policy_dt
        # The policy has a dead zone: after standing ~1 s, a command that ramps up slowly through small values
        # settles into a stable stand and never starts walking (measured: 0.0 m/s for vx 0.4). A command that steps
        # up from zero starts reliably. So an axis leaving zero jumps to its target; everything else is rate-limited.
        launch = (np.abs(self.cmd) < 0.05) & (np.abs(self._target_cmd) > 0.05)
        self.cmd = np.where(launch, self._target_cmd, self.cmd + np.clip(self._target_cmd - self.cmd, -step, step))
        # Second quirk: after ~1 s of standing the policy sits in a stable stand and ignores sideways/turn commands
        # (0.0 m/s, 0.0 rad/s; measured), and slow forward/backward ones (|vx| <= 0.3). A 0.3 s forward step breaks it out.
        # Applied when leaving idle (>= 0.2 s at zero command), if the command's vx is below 0.35 in size. The idle clock
        # only starts once the rate-limited command reaches zero (~0.5 s after stop()), so the 0.2 s threshold covers
        # pauses from ~0.7 s on; measured start-up grid in docs/decisions.md (2026-12-22). Costs about 0.1 m forward.
        moving = bool(np.any(np.abs(self.cmd) > 0.05))
        if not moving:
            self._idle_t += self.policy_dt
        elif self._idle_t >= KICK_IDLE_S:
            self._kick_t = KICK_S if KICK_VX_MIN < self.cmd[0] < KICK_VX_BELOW else 0.0
            self._idle_t = 0.0
        else:
            self._idle_t = 0.0
        cmd_in = self.cmd
        if self._kick_t > 0:
            cmd_in = np.array([KICK_VX, 0.0, 0.0]); self._kick_t -= self.policy_dt
        self._act(cmd_in)

    def _act(self, cmd_in) -> None:
        """Run the policy on this command and hold its joint targets until the next tick."""
        _, tgt = self.policy.act(cmd_in, self.d.sensordata[self._gyro_sl], self.d.sensordata[self._quat_sl],
                                 self.d.qpos[self.qadr], self.d.qvel[self.dadr])
        self.target = tgt.astype(np.float64)

    def _update_fallen(self) -> None:
        if not self.fallen and (self._torso_height() < self.fall_height or self._tilt(self.d.qpos[self.bq + 3:self.bq + 7]) > FALL_TILT_DEG):
            self.fallen = True

    def _sensor(self, name: str, dim: int) -> slice:
        i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if i < 0 or self.m.sensor_dim[i] != dim:
            raise ValueError(f"sensor {name!r} missing or wrong size")
        a = self.m.sensor_adr[i]
        return slice(a, a + dim)

    def _lowest_foot_z(self) -> float:
        d, m = self.d, self.m
        return float(min((d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ (s * m.geom_size[g]))[2]
                         for g in self.feet for s in self._corners))

    def _torso_height(self) -> float:
        return float(self.d.xpos[self.torso][2] - self._lowest_foot_z())

    @staticmethod
    def _tilt(quat) -> float:
        g = quat_rotate_inverse(np.asarray(quat, dtype=np.float64), np.array([0.0, 0.0, -1.0]))
        return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))

    @staticmethod
    def _yaw(q) -> float:
        w, x, y, z = q
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
