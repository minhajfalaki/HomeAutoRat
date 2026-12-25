"""Phase 1 done-test: random walk command every 3 s for 60 s on a flat floor, no fall. Headless, numpy+onnxruntime only.

    uv run python tools/bhl/walk_test.py [--seed N] [--seconds 60] [--scene PATH]

The scene defaults to the work/bhl_run mirror (python tools/bhl/setup_upstream.py builds it).
"""
import argparse, sys
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robot.walker import Walker, CMD_LIMIT

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--every", type=float, default=3.0)
ap.add_argument("--scene", default=str(Path(__file__).resolve().parents[2] / "work/bhl_run/source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"))
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(a.scene); m.opt.timestep = 0.0005; d = mujoco.MjData(m)
w = Walker(m, d)
rng = np.random.default_rng(a.seed)
dist = 0.0; last = w.state().pos.copy(); maxtilt = 0.0; minh = 9.0
for i in range(int(a.seconds / a.every)):
    cmd = rng.uniform(-CMD_LIMIT, CMD_LIMIT); w.walk(*cmd)
    for _ in range(int(a.every / w.policy_dt)):
        w.run(w.policy_dt)
        s = w.state(); maxtilt = max(maxtilt, s.tilt_deg); minh = min(minh, s.torso_height)
        if s.fallen:
            print(f"FELL at t={s.time:.2f}s during cmd #{i} {np.round(cmd,2)} tilt={s.tilt_deg:.1f} height={s.torso_height:.3f}"); sys.exit(1)
s = w.state()
print(f"seed {a.seed}: {a.seconds:.0f}s, no fall. max tilt {maxtilt:.1f} deg, min torso height {minh:.3f} m (limit {w.fall_height:.3f}), end pos {np.round(s.pos[:2],2)}")
