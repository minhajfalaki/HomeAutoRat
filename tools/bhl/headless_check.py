"""Headless run of upstream MujocoSimulator + RlController (no viewer, no real-time sleep).
Reports base height / tilt / distance for a constant command. Used to confirm the policy walks."""
import os, sys, time, types
UP = os.environ["BHL_REPO"]
for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
    sys.path.insert(0, os.path.join(UP, p))
import numpy as np, torch, mujoco, mujoco.viewer
mujoco.viewer.launch_passive = lambda *a, **k: types.SimpleNamespace(sync=lambda: None)
import importlib; env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")

class Const:
    def __init__(s, c): s.commands = {"velocity_x": c[0], "velocity_y": c[1], "velocity_yaw": c[2], "mode_switch": 0}
    def run(s): pass
cmd = [float(x) for x in sys.argv[2:5]] if len(sys.argv) > 4 else [0.5, 0, 0]
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 10
env.Se2Gamepad = lambda: Const(cmd)
env.time.sleep = lambda *_: None
from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
from berkeley_humanoid_lite_lowlevel.policy.config import Cfg
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
robot = env.MujocoSimulator(cfg); obs = robot.reset()
ctl = RlController(cfg); ctl.load_policy()
n = int(secs / cfg.policy_dt); minz = 9; maxtilt = 0
for i in range(n):
    a = ctl.update(obs.numpy())
    obs = robot.step(torch.tensor(a))
    q = robot.mj_data.qpos; minz = min(minz, q[2])
    g = ctl.quat_rotate_inverse(q[3:7], np.array([0, 0, -1.])); maxtilt = max(maxtilt, np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
q = robot.mj_data.qpos
print(f"{os.path.basename(sys.argv[1])} cmd={cmd} t={secs}s  final xyz={np.round(q[:3],2)} min_z={minz:.3f} max_tilt={maxtilt:.1f}deg")
