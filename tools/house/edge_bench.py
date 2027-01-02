"""The robot walks close to edges it could fall over (SPEC_HOUSE_STANDARD 6c): the real map, planner and follower with the real walking policy, in small scenes. Position: the true one plus a slowly varying error.

    .venv/Scripts/python.exe tools/house/edge_bench.py --seeds 70 71 --err 0.1 --margin 0.1          # -> work/house_6c/edge_<scene>_<seed>_<err>_<margin>.json

  hole     a hole of 1.2 x 1.2 m in the middle of a room
  down     stairs down along a wall, open on the long side, with a passage beside them
  up       stairs up to a landing in a corner, open on the long side
  edge     a floor that ends 1 m lower along one side, without a railing
  corner   a diagonal edge, of a convex floor piece
Start and goal are free places at least 2 m apart, with a planned route that comes as near to an edge as the map lets it (within 15 cm of the limit). Per run: arrived, fell, and `clear_mm`, how near any part of a foot came to the edge (below 0: over it).
A finished file is kept and skipped."""
from __future__ import annotations

import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from ground import in_polygon, to_line  # noqa: E402
from nav.costmap import distance_field  # noqa: E402
from nav.ground import GroundParams  # noqa: E402
from nav.navigator import Navigator  # noqa: E402
from nav.navmap import MapConfig  # noqa: E402
from nav.planner import plan  # noqa: E402
from nav.pose import NoisyPose  # noqa: E402
from robot.walker import Walker  # noqa: E402
from sim.nav_bridge import SceneNav, geom_points  # noqa: E402
from step_bench import XML, box  # noqa: E402

OUT = ROOT / "work/house_6c"; W, D = 5.0, 4.0; PER_SEED = 4
WALLS = [(-.1, W + .1, -.1, 0), (-.1, W + .1, D, D + .1), (-.1, 0, 0, D), (W, W + .1, 0, D)]
rect = lambda a, b, c, d: [[a, c], [b, c], [b, d], [a, d]]


def floor(x0, x1, y0, y1):
    """The room's floor without a rectangle."""
    return "".join(box(*r, 0.0, 0.2) for r in ((0, W, 0, y0), (0, W, y1, D), (0, x0, y0, y1), (x1, W, y0, y1)) if r[1] - r[0] > 1e-6 and r[3] - r[2] > 1e-6)


def scene(name):
    """(floor shapes, stairs and drops of the house file, outline of the place one could fall into)"""
    if name == "hole": return floor(1.9, 3.1, 1.4, 2.6), {}, rect(1.9, 3.1, 1.4, 2.6)
    if name == "down":
        o = rect(1.2, 3.8, 0, 0.9); return floor(1.2, 3.8, 0, 0.9) + "".join(box(1.2 + .26 * k, 1.46 + .26 * k, 0, .9, -.18 * (k + 1), 0.1) for k in range(10)), dict(stairs=[{"name": "s", "from": "cellar", "to": "ground", "outline": o}]), o
    if name == "up":
        o = rect(1.0, 2.82, 0, 0.9); q = rect(2.82, 3.72, 0, 0.9)
        return box(0, W, 0, D, 0.0, 0.2) + "".join(box(1.0 + .26 * k, 1.26 + .26 * k, 0, .9, .18 * (k + 1), .18 * (k + 1)) for k in range(7)) + box(2.82, 3.72, 0, .9, 1.44, .15), dict(stairs=[{"name": "s", "from": "ground", "to": "l", "outline": o}], landings=[dict(name="l", z=1.44, outline=q)]), rect(1.0, 3.72, 0, 0.9)
    if name == "edge": return box(0, W, 0, 2.4, 0.0, 0.2) + box(0, W, 2.4, D, -1.0, 0.2), {}, rect(0, W, 2.4, D)
    P = [(0, 0), (W, 0), (W, 1.2), (2.2, D), (0, D)]; v = " ".join(f"{x} {y} {z}" for x, y in P for z in (-.2, 0)); return ("mesh", v), {}, [[W, 1.2], [W, D], [2.2, D]]


def world(name, margin):
    fl, house, void = scene(name); asset = ""
    if isinstance(fl, tuple): asset = f'<mesh name="piece" vertex="{fl[1]}"/>'; fl = '<geom type="mesh" mesh="piece" friction="0.8 0.01 0.001"/>'
    xml = XML.format(robot=(ROOT / "model/bhl/berkeley_humanoid_lite.xml").as_posix(), floor=fl + "".join(box(*w, 1.2, 1.2) for w in WALLS)).replace("<asset>", "<asset>" + asset)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); w = Walker(m, d, spawn_pos=[0.6, 1.2 if name in ("down", "up") else 0.6, 0.0], spawn_yaw=0.0)
    man = dict(house, parts=[], storeys=[dict(name="ground", floor_z=0.0)], start=dict(storey="ground")); return m, d, w, SceneNav(m, d, w, man, MapConfig(ground=GroundParams(margin=margin))), np.array(void, float)


def feet(m, d, w): return np.concatenate([geom_points(m, d, g) for g in w.feet])[:, :2]


def clear(P, void):
    s = to_line(void, P[:, 0], P[:, 1]); return float(np.where(in_polygon(void, P[:, 0], P[:, 1]), -s, s).min())


def case(job):
    name, seed, i, err, margin = job; rng = np.random.default_rng([seed, i, ["hole", "down", "up", "edge", "corner"].index(name)]); m, d, w, sn, void = world(name, margin); cm = sn.map.current()[1]
    y, x = np.nonzero(~cm.blocked & (cm.comp == np.bincount(cm.comp[cm.comp >= 0]).argmax())); P = np.stack(cm.spec.centre_of(y, x), 1); limit = sn.map.robot.r_full + margin
    for k in range(4000):
        a, b = P[rng.integers(len(P), size=2)]
        if np.hypot(*(b - a)) < 2: continue
        r = plan(cm, a, b)
        if r.ok and to_line(void, r.path[:, 0], r.path[:, 1]).min() < limit + (0.15 if k < 2000 else 0.4): break
    else: raise RuntimeError(f"{name}: no route near the edge")
    yaw = float(rng.uniform(-math.pi, math.pi)); bx, by = sn.base_pose_for(*a, yaw); w = Walker(m, d, spawn_pos=[bx, by, 0.0], spawn_yaw=yaw); sn.walker = w; w.run(0.5)
    pose = NoisyPose(sn.pose, lambda: d.time, sigma_xy=err, sigma_yaw=math.radians(2), tau=5.0, max_xy=max(err, 1e-9), seed=int(rng.integers(1 << 30))) if err else sn.pose
    nav = Navigator(sn.map, pose, sn.walk, sn.fallen, sn.nav_params()); nav.set_goal(*map(float, b), t=d.time); low = 9.0; t0 = d.time; end = t0 + 15 + 8 * r.length; centre = 9.0
    while nav.status == "walking" and d.time < end:
        w.run(w.policy_dt); nav.update(d.time, w.policy_dt); low = min(low, clear(feet(m, d, w), void)); centre = min(centre, clear(np.array([sn.pose.pose()[:2]]), void))
    for _ in range(25): w.run(w.policy_dt); low = min(low, clear(feet(m, d, w), void))                             # it rolls on after the stop
    return dict(scene=name, seed=seed, i=i, status=nav.status if nav.status != "walking" else "timeout", reason=nav.reason, fell=bool(w.fallen), clear_mm=round(1e3 * low), centre_mm=round(1e3 * centre), route_mm=round(1e3 * float(to_line(void, r.path[:, 0], r.path[:, 1]).min())), length=round(r.length, 2), t=round(d.time - t0, 1))


def run(job):
    for k in range(8):                                                 # as in step_bench.py: several processes opening the same files at once
        try: return case(job)
        except Exception as e:
            if not (isinstance(e, OSError) or "opening file" in str(e) or "Load model" in str(e)) or k == 7: raise
            time.sleep(0.2 + 0.3 * k)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes", nargs="+", default=["hole", "down", "up", "edge", "corner"]); ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--err", type=float, default=0.1); ap.add_argument("--margin", type=float, default=GroundParams().margin); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); F = lambda n, s: OUT / f"edge_{n}_{s}_{a.err:g}_{a.margin:g}.json"
    if any(200 <= s <= 209 for s in a.seeds): sys.exit("seeds 200-209 are reserved")
    with ProcessPoolExecutor(a.workers) as ex:
        todo = {(n, s): [ex.submit(run, (n, s, i, a.err, a.margin)) for i in range(PER_SEED)] for n in a.scenes for s in a.seeds if not F(n, s).exists()}
        for (n, s), fs in todo.items(): F(n, s).write_text(json.dumps([f.result() for f in fs]))
    print(f"error {a.err} m, margin {a.margin} m, {time.time() - t0:.0f} s\n{'scene':8}{'runs':>5}{'arrived':>9}{'fell':>6}{'foot over':>11}{'nearest foot, mm':>18}{'nearest centre':>16}")
    for n in a.scenes:
        R = [r for s in a.seeds for r in json.loads(F(n, s).read_text())]; print(f"{n:8}{len(R):5}{sum(r['status'] == 'arrived' for r in R):9}{sum(r['fell'] for r in R):6}{sum(r['clear_mm'] < 0 for r in R):11}{min(r['clear_mm'] for r in R):18}{min(r['centre_mm'] for r in R):16}  ", *(f"[{r['seed']}/{r['i']} {r['status']} {r['reason']}]" for r in R if r["status"] != "arrived"))


if __name__ == "__main__":
    main()
