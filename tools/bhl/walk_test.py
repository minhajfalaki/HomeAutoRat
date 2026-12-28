"""Phase 1 done-test: random walk command every 3 s for 60 s on a flat floor, no fall. Headless, numpy+onnxruntime only.

    uv run python tools/bhl/walk_test.py [--seed N] [--seconds 60] [--scene PATH]      (ROBOT=legs_tucked: config/robot.yaml)

The scene defaults to the work/bhl_run mirror (python tools/bhl/setup_upstream.py builds it).
"""
import argparse, sys
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robot.walker import Walker, CMD_LIMIT

SCENE = Path(__file__).resolve().parents[2] / "work/bhl_run/source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"


def run(seed=0, seconds=60.0, every=3.0, scene=SCENE, robot=None) -> dict:
    m = mujoco.MjModel.from_xml_path(str(scene)); m.opt.timestep = 0.0005; d = mujoco.MjData(m)
    w = Walker(m, d, robot=robot)
    rng = np.random.default_rng(seed)
    out = dict(seed=seed, robot=w.robot, fell=False, max_tilt=0.0, min_height=9.0, limit=w.fall_height, walked=0.0); last = w.state().pos[:2]
    for i in range(int(seconds / every)):
        cmd = rng.uniform(-CMD_LIMIT, CMD_LIMIT); w.walk(*cmd)
        for _ in range(int(every / w.policy_dt)):
            w.run(w.policy_dt)
            s = w.state(); out["max_tilt"] = max(out["max_tilt"], s.tilt_deg); out["min_height"] = min(out["min_height"], s.torso_height)
            if s.fallen:
                return dict(out, fell=True, t=s.time, cmd=np.round(cmd, 2).tolist(), n=i)
        out["walked"] += float(np.hypot(*(w.state().pos[:2] - last))); last = w.state().pos[:2]        # straight line per command
    return dict(out, t=w.state().time, end=np.round(w.state().pos[:2], 2).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--every", type=float, default=3.0); ap.add_argument("--scene", default=str(SCENE))
    a = ap.parse_args()
    r = run(a.seed, a.seconds, a.every, a.scene)
    if r["fell"]:
        print(f"FELL at t={r['t']:.2f}s during cmd #{r['n']} {r['cmd']} tilt={r['max_tilt']:.1f} height={r['min_height']:.3f}"); sys.exit(1)
    print(f"seed {a.seed}: {a.seconds:.0f}s, no fall. max tilt {r['max_tilt']:.1f} deg, min torso height {r['min_height']:.3f} m (limit {r['limit']:.3f}), end pos {r['end']}")
