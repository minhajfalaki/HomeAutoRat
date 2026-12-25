"""Write tests/data/parity_obs_humanoid.npz: the 75-float observation our Python pipeline builds for each tick of the parity fixture,
with previous action = upstream's own previous action (teacher forced). The browser test (web/tests/walk_parity.mjs) compares its
own observation builder against these, which isolates observation parity from onnxruntime-web vs native numerical noise.

    uv run python tools/bhl/export_parity_obs.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from robot.walker import PolicyRunner, build_observation

z = np.load(ROOT / "tests/data/parity_policy_humanoid.npz"); O, A = z["obs"], z["actions"]
r = PolicyRunner(); n = 22; obs = []
for t, o in enumerate(O):
    prev = np.zeros(n, np.float32) if t == 0 else ((A[t - 1] - r.default) / r.scale).astype(np.float32)
    obs.append(build_observation(o[7 + 2 * n + 1:7 + 2 * n + 4], o[4:7], o[0:4], o[7:7 + n], o[7 + n:7 + 2 * n], prev, r.default))
np.savez(ROOT / "tests/data/parity_obs_humanoid.npz", obs=np.stack(obs).astype(np.float32))
print("wrote tests/data/parity_obs_humanoid.npz", np.stack(obs).shape)
