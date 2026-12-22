"""Diagnostic: same constant command through upstream's MujocoSimulator and through robot.walker.Walker; compare the gait.

    cd work/bhl_run && BHL_REPO=<upstream> ../../.venv/Scripts/python.exe ../../tools/bhl/gait_compare.py [vx vy wz] [seconds]

Metrics (last 2/3 of the run): base speed, steps/s (left-foot floor-contact onsets), left hip-pitch and knee swing
(p95-p5, rad), foot slip (horizontal foot speed while in floor contact, m/s), mean torso height above foot.
"""
import os, sys, types
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
UP = os.environ["BHL_REPO"]
for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
    sys.path.insert(0, os.path.join(UP, p))
import mujoco, mujoco.viewer
SCENE = "source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"
cmd = [float(x) for x in sys.argv[1:4]] if len(sys.argv) > 3 else [0.4, 0, 0]
secs = float(sys.argv[4]) if len(sys.argv) > 4 else 12


def metrics(name, m, d, ticks, lf, rf, hip, knee, foots):
    """ticks: list of per-tick tuples collected by the caller."""
    T = np.array(ticks); n = len(T); s = n // 3
    pos, ct, hp, kn, slip, h = T[s:, 0:2], T[s:, 2], T[s:, 3], T[s:, 4], T[s:, 5], T[s:, 6]
    dt = 0.04
    speed = np.linalg.norm(pos[-1] - pos[0]) / ((len(pos) - 1) * dt)
    onsets = np.sum((ct[1:] > 0.5) & (ct[:-1] < 0.5)) / (len(ct) * dt)
    print(f"{name:9s} speed={speed:.2f} m/s  steps/s(L)={onsets:.2f}  hip_swing={np.percentile(hp,95)-np.percentile(hp,5):.2f}  "
          f"knee_swing={np.percentile(kn,95)-np.percentile(kn,5):.2f}  slip={np.nanmean(slip):.3f} m/s  torso_h={h.mean():.3f}")


def collect(m, d, floor_geom, lgeoms, lbody, hip_q, knee_q, torso_h, base_q, prev):
    contact = any((c.geom1 == floor_geom and c.geom2 in lgeoms) or (c.geom2 == floor_geom and c.geom1 in lgeoms) for c in d.contact[:d.ncon])
    v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, lbody, v, 0)   # world-frame
    slip = np.linalg.norm(v[3:5]) if contact else np.nan
    return (d.qpos[0], d.qpos[1], float(contact), d.qpos[hip_q], d.qpos[knee_q], slip, torso_h)


# ---------- Walker
from robot.walker import Walker
m = mujoco.MjModel.from_xml_path(SCENE); m.opt.timestep = 0.0005; d = mujoco.MjData(m)
w = Walker(m, d)
floor = 0; lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "leg_left_ankle_roll")
lg = {g for g in range(m.ngeom) if m.geom_bodyid[g] == lb and m.geom_contype[g]}
hq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "leg_left_hip_pitch_joint")]
kq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "leg_left_knee_pitch_joint")]
T = []
w._target_cmd = np.array(cmd)                       # bypass clamp for a like-for-like comparison with upstream
w.cmd = np.array(cmd, float)
import robot.walker as RW
RW.CMD_RATE[:] = 1e9
for k in range(int(secs / w.policy_dt)):
    w.run(w.policy_dt); T.append(collect(m, d, floor, lg, lb, hq, kq, w.state().torso_height, 0, None))
    w.cmd = np.array(cmd, float)
metrics("Walker", m, d, T, 0, 0, 0, 0, 0)

# ---------- upstream
import importlib, torch
from omegaconf import OmegaConf
mujoco.viewer.launch_passive = lambda *a, **k: types.SimpleNamespace(sync=lambda: None)
env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
class Pad:
    commands = {"velocity_x": cmd[0], "velocity_y": cmd[1] / 0.5, "velocity_yaw": cmd[2], "mode_switch": 0}
    def run(self): pass
env.Se2Gamepad = Pad; env.time.sleep = lambda *_: None
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
cfg = OmegaConf.load("configs/policy_humanoid.yaml")
robot = env.MujocoSimulator(cfg); ctl = RlController(cfg); ctl.load_policy()
m2, d2 = robot.mj_model, robot.mj_data
lb2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "leg_left_ankle_roll")
lg2 = {g for g in range(m2.ngeom) if m2.geom_bodyid[g] == lb2 and m2.geom_contype[g]}
obs = robot.reset(); T = []
feet2 = [g for g in range(m2.ngeom) if m2.geom_contype[g] and mujoco.mj_id2name(m2, mujoco.mjtObj.mjOBJ_BODY, m2.geom_bodyid[g]).endswith("ankle_roll")]
corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
imu2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "imu_2")
for k in range(int(secs / cfg.policy_dt)):
    obs = robot.step(torch.tensor(ctl.update(obs.numpy())))
    low = min((d2.geom_xpos[g] + d2.geom_xmat[g].reshape(3, 3) @ (s * m2.geom_size[g]))[2] for g in feet2 for s in corners)
    T.append(collect(m2, d2, 0, lg2, lb2, hq, kq, d2.xpos[imu2][2] - low, 0, None))
metrics("upstream", m2, d2, T, 0, 0, 0, 0, 0)
