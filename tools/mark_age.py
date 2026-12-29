"""How long false marks live, against how long a real box needs to count: the choice of ObstacleParams.solid_s (SPEC_CHANGING_HOME 5e).

    .venv/Scripts/python.exe tools/mark_age.py work/changing_5c/cache/walk_slow_loop_*.pkl ... [--solid 0.4 1.0 ...]

Replays frame caches of the unchanged house (tools/obstacle_eval.py phantom explains them). Per solid_s: false cells the planner would have gone round (ever; and
those on the robot's way within the next 5 s, i.e. closer than its full radius to where its centre then passed).
"""
import argparse, math, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import obstacle_eval as OE
from door_eval import join_parts, load_frames
from sim.estimated import robot_model

ap = argparse.ArgumentParser(); ap.add_argument("caches", nargs="+"); ap.add_argument("--solid", nargs="+", default=["0:1", "1:1", "1:2", "1:3", "1:4", "1:6"], help="solid_s:solid_cells"); a = ap.parse_args()
H = OE.house(); robot = robot_model(); M = {x.name: x for x in H["models"]}
for f in join_parts(a.caches):
    D, O = OE.layers(H, {}); C = load_frames(f)
    for sq in C["seqs"]:
        ever = {s: {} for s in a.solid}; T = []
        def each(fr):
            T.append((fr["t"], *fr["p"][:2])); live = O.occupied(); c = np.argwhere(live)
            if not len(c):
                return
            P = O._points(c); door = np.zeros(len(c), bool)
            for n, q in fr["q"].items():                       # a door's true leaf is really there: not a false mark
                x = M[n]; ce, r, h = x.whole; R, t = x.pose(q); Y = (P - t) @ R
                for b in range(len(h)):
                    door |= np.all(np.abs((Y - ce[b]) @ r[b]) <= h[b] + 0.08, 1)
            i = tuple(c.T)
            for s in a.solid:
                O.k.solid_s, O.k.solid_cells = float(s.split(":")[0]), int(s.split(":")[1])
                for k in np.flatnonzero(~door & O.solid()[i]):
                    ever[s].setdefault((int(c[k, 0]), int(c[k, 1])), []).append(fr["t"])
        OE.play(sq, C["K"], D, O, robot, each); T = np.array(T); out = []
        for s in a.solid:
            way = 0
            for (iy, ix), ts in ever[s].items():
                x, y = H["spec"].centre_of(iy, ix); w = (T[:, 0] > ts[0]) & (T[:, 0] <= ts[-1] + 5.0); way += bool(w.any() and np.hypot(T[w, 1] - x, T[w, 2] - y).min() < H["r_full"])
            out.append(f"{s} {len(ever[s])} ever, {way} on the way")
        print(f"{sq['name']:14s} " + " | ".join(out), flush=True)
