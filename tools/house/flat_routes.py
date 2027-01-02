"""The flat's map and routes as a fingerprint, to compare before and after a change of nav/ (SPEC_HOUSE_STANDARD 6c.4). No run of the robot.

    .venv/Scripts/python.exe tools/house/flat_routes.py --out work/house_6c/before.npz
    .venv/Scripts/python.exe tools/house/flat_routes.py --out work/house_6c/after.npz --against work/house_6c/before.npz

Compared bit for bit, strict and contact map, for several states of the doors: floor heights, step edges, occupied cells, and indoors blocked cells, cost, distance, and `--routes` routes between random free
places (squared at steps). Outdoors, beyond the outer walls, there is nothing to compare: there the change is meant to close the map."""
import argparse, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from nav.planner import plan  # noqa: E402
from nav.steps import square  # noqa: E402
from robot.walker import Walker  # noqa: E402
from nav.costmap import distance_field  # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.nav_bridge import SceneNav, largest_region  # noqa: E402
from sim.scene import load_scene  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--scene", default=str(HOUSE.sensors)); ap.add_argument("--out", required=True); ap.add_argument("--against"); ap.add_argument("--routes", type=int, default=300); a = ap.parse_args()
m, d = load_scene(ROOT / a.scene); w = Walker(m, d); sn = SceneNav(m, d, w); nm = sn.map; R = dict(floor=nm.floor_h, edges=nm.step_edges, slope=nm.step_slope, static=nm.static_occ, zone=nm.zone)
indoors = largest_region(distance_field(nm.static_occ, nm.spec.res, 0.3) >= nm.robot.r_zone); R["indoors"] = indoors
rng = np.random.default_rng(54); full = {x.name: float(max(x.q_range, key=abs)) for x in sn.doors}; states = [{}, full] + [{n: v * rng.random() for n, v in full.items()} for _ in range(3)]
for i, q in enumerate(states):
    for contact in (False, True):
        cm = nm.current(contact=contact, doors=q or None)[1]; k = f"{i}{'c' if contact else 's'}"; R |= {f"blocked_{k}": cm.blocked & indoors, f"cost_{k}": np.where(indoors, cm.cost, 0), f"dist_{k}": np.where(indoors, cm.dist, 0)}
        y, x = np.nonzero(~cm.blocked & indoors); P = np.stack(cm.spec.centre_of(y, x), 1); L = []; none = 0
        for _ in range(a.routes // 10):
            s, g = P[rng.integers(len(P), size=2)]; r = plan(cm, s, g); r = square(nm, cm, r) if r.ok else r; none += not r.ok; L += [np.array([[len(L), r.ok]]), *([r.path] if r.ok else [])]
        R[f"routes_{k}"] = np.vstack(L); print(k, "routes:", a.routes // 10 - none, "none:", none, "free m2:", round(float((~cm.blocked & indoors).sum() * cm.spec.res ** 2), 1), flush=True)
np.savez_compressed(ROOT / a.out, **R)
if a.against:
    B = np.load(ROOT / a.against); bad = [k for k in B.files if k not in R or B[k].shape != R[k].shape or not np.array_equal(B[k], R[k], equal_nan=B[k].dtype.kind == "f")]
    print("the same, bit for bit" if not bad else "DIFFERENT: " + ", ".join(bad)); sys.exit(bool(bad))
