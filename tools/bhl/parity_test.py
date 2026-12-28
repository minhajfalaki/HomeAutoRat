"""Phase 1 step 6: our policy pipeline (robot.walker.PolicyRunner) vs upstream's (RlController), same recorded inputs.

  record (needs torch/omegaconf = the 'upstream' group, and the work/bhl_run mirror; run from work/bhl_run):
      cd work/bhl_run && BHL_REPO=<upstream> ../../.venv/Scripts/python.exe ../../tools/bhl/parity_test.py --record
  check  (numpy + onnxruntime only; uses the committed fixture):
      uv run python tools/bhl/parity_test.py            # both policies
  --policy policy_humanoid_legs records the legs policy (SPEC_CHANGING_HOME 5b); upstream holds its arms at 0, which that policy
  does not observe.

Fixture tests/data/parity_<policy>.npz holds, per policy tick, upstream's raw robot observation (quat 4, gyro 3, joint pos n,
joint vel n, mode 1, command 3; n = the policy's joints: 22, or the 12 leg joints) and the action upstream returned.
The recording uses 30 s of random commands inside the safe envelope (mostly upright walking) then 10 s of full-range
commands (larger, rougher inputs). The full-range segment happened not to fall. Tick 0 is an upstream quirk: it reads its IMU before the first physics
step, so the first observation has a zero quaternion; the pure function is still compared on it.
"""
import os, sys, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("policy_humanoid", "policy_humanoid_legs")
fix = lambda policy: ROOT / f"tests/data/parity_{policy}.npz"
TOL = 1e-5


def record(policy, seconds=40.0, seed=0):
    UP = os.environ["BHL_REPO"]
    for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
        sys.path.insert(0, os.path.join(UP, p))
    import importlib, torch, mujoco, mujoco.viewer
    from omegaconf import OmegaConf
    mujoco.viewer.launch_passive = lambda *a, **k: types.SimpleNamespace(sync=lambda: None)
    env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
    class Pad:
        commands = {"velocity_x": 0., "velocity_y": 0., "velocity_yaw": 0., "mode_switch": 0}
        def run(self): pass
    env.Se2Gamepad = Pad; env.time.sleep = lambda *_: None
    from berkeley_humanoid_lite_lowlevel.policy.rl_controller import RlController
    cfg = OmegaConf.load(f"configs/{policy}.yaml")
    robot = env.MujocoSimulator(cfg); ctl = RlController(cfg); ctl.load_policy()
    rng = np.random.default_rng(seed); obs = robot.reset(); O, A = [], []
    for k in range(int(seconds / cfg.policy_dt)):
        if k % 75 == 0:                                   # new random stick command every 3 s, full range
            lim = np.array([0.5, 0.5, 1.0]) if k * cfg.policy_dt < 30 else np.ones(3)   # 30 s inside the safe envelope, then full range
            c = rng.uniform(-lim, lim); robot.command_controller.commands.update(velocity_x=c[0], velocity_y=c[1], velocity_yaw=c[2])
        o = obs.numpy().copy()
        a = ctl.update(o)                                 # upstream's own pipeline: obs build, ONNX, scale, offset
        O.append(o); A.append(np.array(a, np.float32))
        obs = robot.step(torch.tensor(a))
    fix(policy).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fix(policy), obs=np.array(O, np.float32), actions=np.array(A, np.float32))
    print(f"recorded {len(O)} ticks -> {fix(policy)}")


def check(policy):
    sys.path.insert(0, str(ROOT))
    from robot.walker import PolicyRunner, UPSTREAM, quat_rotate_inverse
    z = np.load(fix(policy)); O, A = z["obs"], z["actions"]
    runner = PolicyRunner(UPSTREAM / f"configs/{policy}.yaml")
    n, k = runner.n_act, runner.act_idx
    full = lambda v: np.put_along_axis(f := np.full(runner.n, np.nan, np.float32), k, v, 0) or f     # NaN where the policy must not look
    worst = 0.0
    for o, a_up in zip(O, A):
        quat, gyro = o[0:4], o[4:7]
        jpos, jvel = o[7:7 + n], o[7 + n:7 + 2 * n]
        cmd = o[7 + 2 * n + 1:7 + 2 * n + 4]              # o[7+2n] is the unused 'mode'
        _, target = runner.act(cmd, gyro, quat, full(jpos), full(jvel))
        worst = max(worst, float(np.max(np.abs(target[k] - a_up))))
    ok = worst <= TOL
    tilt = [np.degrees(np.arccos(np.clip(-float(quat_rotate_inverse(o[:4].astype(float), np.array([0, 0, -1.]))[2]), -1, 1))) for o in O]
    print(f"coverage: {sum(t < 45 for t in tilt)} of {len(O)} ticks upright (tilt < 45 deg)")
    print(f"{policy}: {'PASS' if ok else 'FAIL'}: {len(O)} ticks, max |ours - upstream| = {worst:.3e} (tolerance {TOL:g})")
    return ok


if __name__ == "__main__":
    if "--record" in sys.argv:
        record(sys.argv[sys.argv.index("--policy") + 1] if "--policy" in sys.argv else POLICIES[0])
    else:
        sys.exit(0 if all([check(p) for p in POLICIES]) else 1)
