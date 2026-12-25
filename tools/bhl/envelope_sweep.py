"""Grid sweep of constant velocity commands on a flat floor: which (vx, vy, wz) does policy_humanoid survive?

    cd work/bhl_run && BHL_REPO=... ../../.venv/Scripts/python.exe ../../tools/bhl/envelope_sweep.py [seconds] [workers]

Uses upstream's own MujocoSimulator + RlController headless. Commands are POLICY-level (the vy x0.5 of upstream's
gamepad path is undone). Fall rule: torso (imu_2) height above lowest foot corner < 0.6 x standing, or tilt > 45 deg.
Writes docs/envelope_sweep.csv.
"""
import os, sys, types, itertools, csv
import numpy as np

UP = os.environ["BHL_REPO"]
for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
    sys.path.insert(0, os.path.join(UP, p))
CFG = "configs/policy_humanoid.yaml"
STAND = 0.627
VX = [-1, -.75, -.5, -.25, 0, .25, .5, .75, 1]
VY = [-.5, -.25, 0, .25, .5]
WZ = [-1.5, -1, -.5, 0, .5, 1, 1.5]


def worker(cmds):
    import torch, mujoco, mujoco.viewer, importlib
    torch.set_num_threads(1)
    mujoco.viewer.launch_passive = lambda *a, **k: types.SimpleNamespace(sync=lambda: None)
    env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
    class C:
        commands = {"velocity_x": 0., "velocity_y": 0., "velocity_yaw": 0., "mode_switch": 0}
        def run(self): pass
    env.Se2Gamepad = C
    env.time.sleep = lambda *_: None
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(CFG)
    robot = env.MujocoSimulator(cfg); ctl = RlController(cfg); ctl.load_policy()
    m, d = robot.mj_model, robot.mj_data
    imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "imu_2")
    feet = [g for g in range(m.ngeom) if m.geom_contype[g] and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).endswith("ankle_roll")]
    corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    def foot_z():
        return min((d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ (s * m.geom_size[g]))[2] for g in feet for s in corners)
    out = []
    for vx, vy, wz, secs in cmds:
        robot.command_controller.commands.update(velocity_x=vx, velocity_y=vy / 0.5, velocity_yaw=wz)
        ctl.prev_actions[:] = 0; ctl.policy_observations[:] = 0
        obs = robot.reset(); fell_t = None; vb = []
        for k in range(int(secs / cfg.policy_dt)):
            obs = robot.step(torch.tensor(ctl.update(obs.numpy())))
            q = d.qpos[3:7]; g = ctl.quat_rotate_inverse(q, np.array([0, 0, -1.]))
            tilt = np.degrees(np.arccos(np.clip(-g[2], -1, 1)))
            if d.xpos[imu][2] - foot_z() < 0.6 * STAND or tilt > 45:
                fell_t = k * cfg.policy_dt; break
            if k * cfg.policy_dt > secs / 2:
                R = np.zeros(9); mujoco.mju_quat2Mat(R, q); vb.append(np.r_[R.reshape(3, 3).T @ d.qvel[:3], d.qvel[5] if False else (R.reshape(3, 3).T @ d.qvel[3:6])[2]])
        vb = np.mean(vb, 0) if vb else np.full(4, np.nan)
        out.append((vx, vy, wz, fell_t is None, fell_t if fell_t is not None else -1, *vb[[0, 1, 3]]))
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 12
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    grid = [(a, b, c, secs) for a, b, c in itertools.product(VX, VY, WZ)]
    chunks = [grid[i::nw] for i in range(nw)]
    with mp.Pool(nw) as pool:
        res = [r for part in pool.map(worker, chunks) for r in part]
    res.sort()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "envelope_sweep.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["vx", "vy", "wz", "survived", "fell_at_s", "vx_actual", "vy_actual", "wz_actual"])
        for r in res: w.writerow([*r[:3], int(r[3]), f"{r[4]:.2f}", *[f"{x:.3f}" for x in r[5:]]])
    ok = sum(r[3] for r in res); print(f"{ok}/{len(res)} survived {secs}s; wrote {os.path.abspath(path)}")
