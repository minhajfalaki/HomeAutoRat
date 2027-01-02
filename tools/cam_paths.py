"""Camera poses along the nav_eval paths, for the texture/camera evaluation (tools/cam_eval.py).

    .venv/Scripts/python.exe tools/cam_paths.py [--n 200] [--seed 0]   -> work/cam/poses.json

Re-plans every nav_eval case (named cases, doorway runs, the 100 seeded random pairs: same generators, same seed, same
starting state) with nav.planner.plan, joins the planned paths and takes N poses evenly spaced by arc length. Heading = path
tangent (the robot walks facing along its path). A run's `then` leg (doorway runs come back) is included.
Room label per pose: free-space components of the cost map with every passage door closed, each split between the
nav_eval room points it contains (nearest point wins); a pose in no labelled component (doorways) takes the nearest
room point. House-specific (room names, via tools/nav_eval.py), like the rest of tools/."""
import argparse, json, math, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import nav_eval as NE                                  # noqa: E402
from nav.planner import plan                           # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.scene import reset_scene                      # noqa: E402


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W = NE._world(); m, d, sn = W["m"], W["d"], W["sn"]
    reset_scene(m, d); mujoco.mj_forward(m, d)
    _, cm = sn.map.current()
    cases = [dict(c, kind="named") for c in NE.NAMED] + NE.doorway_cases(sn, cm) + NE.random_pairs(sn, cm, 100, a.seed)
    legs = []
    for c in cases:
        if c.get("skip"): continue
        reset_scene(m, d); NE.set_doors(m, d, c.get("doors")); mujoco.mj_forward(m, d); sn.new_start(c.get("doors"))
        _, cmc = sn.map.current()
        pts = [c["start"][:2], c["goal"][:2]] + [t[:2] for t in c.get("then", [])]
        for p, q in zip(pts[:-1], pts[1:]):
            r = plan(cmc, p, q)
            if r.ok and len(r.path) >= 2: legs.append((c["name"], np.asarray(r.path)))
    # room labels: all passage doors closed
    reset_scene(m, d)
    import yaml
    man = yaml.safe_load(open(HOUSE.yaml, encoding="utf-8"))
    shut = {p["name"]: 0.0 for p in man["parts"] if p.get("passage") and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p["name"]) >= 0}
    NE.set_doors(m, d, shut); sn.new_start(shut)
    mujoco.mj_forward(m, d); _, cmz = sn.map.current()
    # anchors: nav_eval's room points, plus every cabinet front's handle (manifest `room`), each snapped to the nearest free
    # cell within 1 m. Cabinets let an open-plan component be split by what is in it (the kitchen galley joins the hall).
    from nav.planner import nearest_free
    anchors = [(k, np.array(v, float)) for k, v in NE.ROOMS.items()]
    anchors += [(p["room"], np.array(p["handle_site"][:2], float)) for p in man["parts"]
                if p.get("handle_site") and p.get("room") not in (None, "unassigned") and not p.get("passage")]
    A = []
    for k, v in anchors:
        nf = nearest_free(cmz, v, 1.0)
        if nf is None: continue
        A.append((k, v, int(cmz.comp[nf[0], nf[1]])))

    def room_of(x, y):
        iy, ix = cmz.spec.cell_of(x, y)
        c = int(cmz.comp[iy, ix]) if cmz.spec.inside(iy, ix) else -1
        cand = [a_ for a_ in A if a_[2] == c and c >= 0] or A
        return min(cand, key=lambda a_: float(np.hypot(*(a_[1] - (x, y)))))[0]
    reset_scene(m, d); mujoco.mj_forward(m, d)
    seg = [(n, P[i], P[i + 1]) for n, P in legs for i in range(len(P) - 1)]
    L = np.array([np.hypot(*(b - a_)) for _, a_, b in seg]); cum = np.concatenate([[0], np.cumsum(L)])
    poses = []
    for k in range(a.n):
        s = (k + 0.5) / a.n * cum[-1]; i = int(np.searchsorted(cum, s, side="right") - 1); i = min(i, len(seg) - 1)
        n, p0, p1 = seg[i]; t = (s - cum[i]) / max(L[i], 1e-9); p = p0 + t * (p1 - p0)
        yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        poses.append(dict(i=k, case=n, x=round(float(p[0]), 4), y=round(float(p[1]), 4), yaw=round(yaw, 5), room=room_of(float(p[0]), float(p[1]))))
    out = ROOT / "work/cam"; out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(total_path_m=round(float(cum[-1]), 2), legs=len(legs), poses=poses), open(out / "poses.json", "w"), indent=1)
    from collections import Counter
    print(f"{len(legs)} legs, {cum[-1]:.1f} m of path, {a.n} poses;", dict(Counter(p["room"] for p in poses)))


if __name__ == "__main__":
    main()
