"""Scenario generator for SPEC_CHANGING_HOME 5f: cases that change the house before or during a run. House-agnostic: it reads the scene, the manifest and the world made from
them by tools/scenario_world.py, and knows no room, door or coordinate.

    .venv/Scripts/python.exe tools/scenarios.py --scenario all --seed 30 --n 5 --out work/changing_5f/pilot/cases.json [--final]

  furniture   1-3 loose pieces moved 0.3-1.5 m or turned; the route in the unchanged house comes near one of them
  objects     1-5 boxes, 10-40 cm tall, on the route or beside it
  doors       every house door and the slider at a random value in its range; the route in the open house uses at least one
  mid_box     a box appears 1.5-2.5 m ahead during the walk
  mid_door    a door on the route swings partly shut during the walk
  blocked     a box closes the only route; it is taken away some time after the robot has said 'blocked'
  unchanged   nothing
  small       extra set beyond the spec: low, dark and thin things on the route
  chain       5 tasks in one run, with things added, moved and removed between them

Every case is checked against the true state before it is written, with the robot's own planner and clearances on a map that knows everything: a 'reachable' case has a route
(doors that may be pushed included: `needs_push`), a 'blocked' case has none, whatever the doors do. The true state is for making and scoring cases; the robot is never told.
A seed gives the same cases every time. Things stand only on free, level floor. `place` and `event` in a case are the whole record of what was changed.
The home place of a moved piece stays closed on the robot's map (it is in the house model): a route through it does not count.
"""
from __future__ import annotations

import argparse, json, math, os, sys, zlib
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import nav_eval as NE
import scenario_world as SW
from nav.grid import rasterise_boxes
from nav.navigator import Navigator
from nav.planner import _cell_free, nearest_free, plan
from nav.recovery import Recovery, Sight, Trouble
from sim.nav_bridge import SceneNav, geom_boxes
from sim.scene import reset_scene

RESERVED = range(200, 210)                 # seeds of the final test (docs/decisions.md 158)
SCENARIOS = ("furniture", "objects", "doors", "mid_box", "mid_door", "blocked", "unchanged", "small", "chain")
CLEAR_ROBOT = 0.50                         # m: nothing is put closer than this to where the robot stands or is sent
GROW = 1                                   # cells: a 'reachable' case still has a route with every changed thing this much bigger all round (2.5 cm); the robot never knows a place to the millimetre
TRIES = 400


def load_world() -> dict:
    """The world, once per process, in the form tools/nav_eval.py uses."""
    if not NE._W:
        from robot.walker import Walker
        if not (SW.OUT / "world.mjb").exists():
            SW.build()
        w = json.load(open(SW.OUT / "world.json")); m = mujoco.MjModel.from_binary_path(str(SW.OUT / "world.mjb")); d = mujoco.MjData(m); reset_scene(m, d); wk = Walker(m, d)
        NE._W.update(m=m, d=d, w=wk, sn=SceneNav(m, d, wk, new_bodies=[t["name"] for t in w["things"]], loose_bodies=[p["name"] for p in w["pieces"]]), info=w)
    return NE._W


class Truth:
    """The true state of a case, and what the planner would say if it knew it."""

    def __init__(self, W: dict):
        self.m, self.sn, self.info = W["m"], W["sn"], W["info"]; m = self.m; self.sp = self.sn.map.spec; self.k = mujoco.MjData(m); mujoco.mj_kinematics(m, self.k)
        self.home = {p["name"]: (*p["centre"][:2], 0.0) for p in self.info["pieces"]}; self.half = {t["name"]: t["size"][2] / 2 for t in self.info["things"]}
        self.kind = {t["name"]: t["kind"] for t in self.info["things"]}; self.size = {t["name"]: t["size"] for t in self.info["things"]}
        self.body = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in (*self.home, *self.half)}
        self.geoms = {n: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]] for n, b in self.body.items()}
        self.sn.new_start(); self.q0 = dict(self.sn.door_layer.q_map()); self.doors = {d.name: d for d in self.sn.map.doors}; self._cells: dict = {}

    def z(self, x: float, y: float) -> float:
        iy, ix = self.sp.cell_of(x, y); return float(self.sn.map.floor_h[iy, ix]) if self.sp.inside(iy, ix) else 0.0

    def pose_of(self, name: str, at) -> tuple[np.ndarray, np.ndarray]:
        x, y, yaw = at; return np.array([x, y, self.half.get(name, 0.0) + self.z(x, y)]), np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])

    def cells(self, name: str, at) -> np.ndarray:
        """Cells one thing or piece covers in the robot's height band."""
        key = (name, *np.round(at, 4))
        if key not in self._cells:
            i = self.m.body_mocapid[self.body[name]]; keep = self.k.mocap_pos[i].copy(), self.k.mocap_quat[i].copy(); self.k.mocap_pos[i], self.k.mocap_quat[i] = self.pose_of(name, at)
            mujoco.mj_kinematics(self.m, self.k); self._cells[key] = rasterise_boxes(self.sp, geom_boxes(self.m, self.k, self.geoms[name]), *self.sn.map.band)
            self.k.mocap_pos[i], self.k.mocap_quat[i] = keep
            if len(self._cells) > 200:
                self._cells.pop(next(iter(self._cells)))
        return self._cells[key]

    def new(self, place: dict) -> np.ndarray:
        out = np.zeros(self.sp.shape, bool)
        for n, at in place.items():
            out |= self.cells(n, at)
        return out

    def map(self, doors=None, place=None, contact=False, grow=0):
        """The planning map of a robot that knows the true state (and still has the house model). grow: cells added round every changed thing."""
        new = self.new(place or {}); new = cv2.dilate(new.astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)) > 0 if grow else new
        self.sn.map.set_obstacles(lambda: new)
        try:
            return self.sn.map.current(contact=contact, doors={**self.q0, **(doors or {})})[1]
        finally:
            self.sn.map.set_obstacles(self.sn.obstacles.solid)

    def route(self, a, b, doors=None, place=None, grow=0):
        for contact in (False, True):
            r = plan(self.map(doors, place, contact, grow), tuple(a[:2]), tuple(b[:2]), 0.3, 0.1)
            if r.ok:
                return r
        return None

    def reach(self, pairs, doors=None, place=None, grow=0) -> bool:
        """Is there a route for every (from, to)? The same answer as route(), without searching for the shortest one."""
        def one(cm, a, b):
            ok, sy, sx = _cell_free(cm, np.array(a[:2])); f = None if ok else nearest_free(cm, np.array(a[:2]), 0.3)
            if not ok and f is None:
                return False
            c = int(cm.comp[(sy, sx) if ok else f[:2]]); ok, gy, gx = _cell_free(cm, np.array(b[:2])); return bool(ok and cm.comp[gy, gx] == c) or nearest_free(cm, np.array(b[:2]), 0.3, c) is not None
        left = list(pairs)
        for contact in (False, True):
            cm = self.map(doors, place, contact, grow); left = [p for p in left if not one(cm, *p)]
            if not left:
                return True
        return False

    def all_open(self) -> dict:
        return {n: max(d.q_range, key=abs) for n, d in self.doors.items()}

    def verdict(self, a, b, doors=None, place=None) -> dict:
        """What the robot should be able to do: 'reachable' (needs_push: doors on the way it may push) or 'blocked' (by: what may be named). The push rules are those of nav/recovery.py,
        asked with the true state instead of the robot's layers."""
        doors = {**self.q0, **(doors or {})}; place = place or {}; pushed = []; sn = self.sn; cells = self.new(place)
        try:
            for _ in range(4):
                if self.route(a, b, doors, place) is not None:
                    return dict(expected="reachable", needs_push=pushed, by=[])
                sn.new_start(doors); sn.map.set_obstacles(lambda: cells); yaw = a[2] if len(a) > 2 else 0.0; at = (a[0], a[1], yaw)
                nav = Navigator(sn.map, type("P", (), dict(pose=lambda s: at))(), lambda *v: None, lambda: False, sn.nav_params()); nav.goal = (b[0], b[1], None); nav.refresh()
                rec = Recovery(nav, Sight(marks=lambda: cells, changes=dict, change_cells=lambda: np.zeros(self.sp.shape, int), part_cells=sn.part_cells, door_q=lambda n: doors[n]))
                rec.xy, rec.yaw, rec.t, rec.trouble = np.array(a[:2], float), yaw, 0.0, Trouble(tuple(a[:2]), 0.0, "")
                c = rec._pushable()
                if c is None or not rec._start_push(c, 0.0):
                    break
                n = c["door"].name; pushed.append(n); doors[n] = max(c["door"].q_range, key=abs)
            b_ = rec._blocker(); by = [] if b_ is None else [b_["name"]]
            return dict(expected="blocked", needs_push=pushed, by=by)
        finally:
            sn.map.set_obstacles(sn.obstacles.solid); sn.new_start()


class Maker:
    def __init__(self, W: dict, scenario: str, seed: int):
        self.T = Truth(W); self.sn, self.sp = W["sn"], W["sn"].map.spec; self.scenario, self.seed = scenario, seed; self.rng = np.random.default_rng([seed, zlib.crc32(scenario.encode())])
        cm = self.T.map(); inside = self.interior(cm); self.floor = inside; h = self.sn.map.floor_h; k = np.ones((3, 3), np.uint8)
        self.level = (cv2.dilate(h, k) - cv2.erode(h, k)) < 0.005; self.rejected: dict = {}

    def interior(self, cm) -> np.ndarray:
        """Free floor indoors: cells no wall or thing covers, joined to where the robot can stand."""
        iy, ix = NE.free_cells(self.sn, cm); n, lab = cv2.connectedComponents((~cm.occ).astype(np.uint8), connectivity=4)
        return np.isin(lab, np.unique(lab[iy, ix]))

    # ---- drawing ------------------------------------------------------------------------------------------------------------------------
    def no(self, why: str) -> None:
        self.rejected[why] = self.rejected.get(why, 0) + 1

    def pair(self, cm, least=1.0, near=None, comp=None):
        """Start and goal as tools/nav_eval.py draws them: free under full clearance, outside doorways. near: a cell mask the route must come within 0.5 m of."""
        iy, ix = NE.free_cells(self.sn, cm); cx, cy = self.sp.centre_of(iy, ix)
        a, b = self.rng.integers(len(iy), size=2); j = self.rng.uniform(-0.02, 0.02, 4)
        if math.hypot(cx[a] - cx[b], cy[a] - cy[b]) < least:
            return None
        return (float(cx[a] + j[0]), float(cy[a] + j[1]), float(self.rng.uniform(-math.pi, math.pi))), (float(cx[b] + j[2]), float(cy[b] + j[3]), float(self.rng.uniform(-math.pi, math.pi)))

    def fits(self, name, at, place, doors=None, keep=()) -> bool:
        """On free, level floor, clear of everything else and of the places in `keep`."""
        c = self.T.cells(name, at)
        if not c.any():
            return False
        g = cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; mine = self.T.home.get(name)
        floor = self.floor if doors is None else self.interior(self.T.map(doors))
        if mine is not None:                                                    # a piece may stand where it stood before
            floor = floor | (cv2.dilate(self.T.cells(name, mine).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if (g & ~floor).any() or (c & ~self.level).any() or any((g & self.T.cells(n, p)).any() for n, p in place.items() if n != name):
            return False
        y, x = np.nonzero(c); X, Y = self.sp.centre_of(y, x)
        return all(np.hypot(X - k[0], Y - k[1]).min() > CLEAR_ROBOT for k in keep)

    def thing(self, kinds, used) -> str:
        return str(self.rng.choice([n for n, k in self.T.kind.items() if k in kinds and n not in used]))

    @staticmethod
    def along(path, s):
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]); s = min(max(s, 0.0), d[-1])
        p = np.array([np.interp(s, d, path[:, i]) for i in (0, 1)]); q = np.array([np.interp(min(s + 0.15, d[-1]), d, path[:, i]) - np.interp(max(s - 0.15, 0), d, path[:, i]) for i in (0, 1)])
        return p, q / max(np.hypot(*q), 1e-9), d[-1]

    def beside(self, path, off, lo=0.8):
        """A place beside a route and in sight of it: (x, y, yaw) at a random distance along it, `off` m to the side."""
        L = self.along(path, 0)[2]
        if L < 2 * lo + 0.2:
            return None
        p, u, _ = self.along(path, self.rng.uniform(lo, L - lo)); q = p + off * np.array([-u[1], u[0]]); yaw = round(float(self.rng.uniform(-math.pi, math.pi)), 4); w = np.linspace(p, q, 40); iy, ix = self.sp.cell_of(w[:, 0], w[:, 1])
        return None if self.sn.map.static_occ[iy, ix].any() else (*q.round(4).tolist(), yaw)              # a wall in between: nobody on the route would ever see it

    def near(self, path, cells, r) -> bool:
        iy, ix = self.sp.cell_of(path[:, 0], path[:, 1]); jy, jx = np.nonzero(cells); return bool(len(jy) and (np.hypot(np.maximum(np.abs(iy[:, None] - jy) - 0.5, 0), np.maximum(np.abs(ix[:, None] - jx) - 0.5, 0)).min() * self.sp.res < r))      # to the edge of a cell

    def crossed(self, path) -> list[str]:
        """House doors whose doorway a route goes through."""
        k = self.sn.map.zone[self.sp.cell_of(path[:, 0], path[:, 1])]; return [z.name for i, z in enumerate(self.sn.map.zones, 1) if (k == i).any() and z.name in self.T.doors and
                                                                                 np.hypot(*(path - z.centre).T).min() < 0.35]

    # ---- one case per call, or None: try again ----------------------------------------------------------------------------------------------------
    def furniture(self):
        T = self.T; place = {}; names = list(T.home)
        for n in self.rng.permutation(names)[:self.rng.integers(1, 4)]:
            x, y, _ = T.home[n]
            for _ in range(40):
                turn = self.rng.random() < 0.35; r = 0.0 if turn else self.rng.uniform(0.3, 1.5); a = self.rng.uniform(-math.pi, math.pi); yaw = self.rng.uniform(math.radians(20), math.radians(160)) * self.rng.choice((-1, 1)) if turn or self.rng.random() < .5 else 0.0
                at = (round(x + r * math.cos(a), 4), round(y + r * math.sin(a), 4), round(float(yaw), 4))
                if self.fits(str(n), at, place):
                    place[str(n)] = at; break
        if not place:
            return self.no("no piece fits anywhere")
        p = self.pair(T.map(place=place), 1.5)
        if p is None:
            return self.no("too close together")
        r = T.route(*p)
        if r is None or not self.near(r.path, T.new(place), 0.5):
            return self.no("route not near the change")
        if T.route(*p, place=place, grow=GROW) is None:
            return self.no("no route left")
        return dict(start=p[0], goal=p[1], place=place, expected="reachable")

    def objects(self, kinds=("box",)):
        T = self.T; p = self.pair(T.map(), 1.8); r = p and T.route(*p)
        if not r:
            return self.no("no route in the unchanged house")
        place = {}; on = 0
        for k in range(self.rng.integers(1, 6)):
            is_on = k == 0 or self.rng.random() < 0.5; at = self.beside(r.path, self.rng.uniform(-0.15, 0.15) if is_on else self.rng.uniform(0.35, 0.8) * self.rng.choice((-1, 1))); n = self.thing(kinds, place)
            if at and self.fits(n, at, place, keep=p) and T.reach([p], place={**place, n: at}, grow=GROW):
                place[n] = at; on += is_on
        if not on:
            return self.no("no thing fits on the route")
        return dict(start=p[0], goal=p[1], place=place, expected="reachable")

    def small(self):
        return self.objects(("low", "dark", "thin"))

    def doors(self):
        T = self.T; q = {n: round(float(self.rng.uniform(*d.q_range)), 4) for n, d in T.doors.items()}; p = self.pair(T.map(q), 1.5); r = p and T.route(*p, doors=T.all_open())
        if not r or not (on := self.crossed(r.path)):
            return self.no("no door on the way")
        return dict(start=p[0], goal=p[1], doors=q, on_route=on, **T.verdict(*p, doors=q))

    def mid_box(self):
        T = self.T; p = self.pair(T.map(), 3.0); r = p and T.route(*p)
        if not r:
            return self.no("no route in the unchanged house")
        L = self.along(r.path, 0)[2]; ahead = float(self.rng.uniform(1.5, 2.5))
        if L < ahead + 1.6:
            return self.no("route too short")
        s = self.rng.uniform(ahead + 0.7, L - 0.8); c, u, _ = self.along(r.path, s); at = (*c.round(4).tolist(), round(math.atan2(u[1], u[0]), 4)); n = self.thing(("box",), ()); f = self.along(r.path, s - ahead)[0]
        q = np.linspace(f, c, 60); iy, ix = self.sp.cell_of(q[:, 0], q[:, 1])
        if self.sn.map.static_occ[iy, ix].any() or np.hypot(*(c - f)) < 1.3:
            return self.no("not in sight from there")
        if not self.fits(n, at, {}, keep=[p[1], f]):
            return self.no("does not fit there")
        if T.route(f, p[1], place={n: at}, grow=GROW) is None:
            return self.no("no route left")
        return dict(start=p[0], goal=p[1], expected="reachable", event=dict(type="appear", body=n, at=at, ahead=round(float(np.hypot(*(c - f))), 3)))

    def mid_door(self):
        T = self.T; p = self.pair(T.map(), 2.5); r = p and T.route(*p)
        if not r or not (on := [n for n in self.crossed(r.path) if T.doors[n].kind == "hinge"]):
            return self.no("no door on the way")
        n = on[0]; z = next(z for z in self.sn.map.zones if z.name == n); dist = float(self.rng.uniform(1.6, 2.6)); D = np.hypot(*(r.path - z.centre).T); k = int(np.argmin(D)); i = np.flatnonzero(D[:k + 1] > dist)
        if not len(i) or self.along(r.path[:i[-1] + 2], 0)[2] < 0.5:
            return self.no("starts too near the door")
        d = T.doors[n]; far = max(d.q_range, key=abs); q = round(float(far * self.rng.uniform(0.0, 0.7)), 4); f = r.path[i[-1]]; leaf = np.vstack([P for v in np.linspace(T.q0[n], q, 9) for P in d.leaf_at(v)])
        if np.hypot(*(leaf - f).T).min() < 0.9 or abs(q - T.q0[n]) < math.radians(15):
            return self.no("robot in the leaf's way, or hardly moves")
        yaw = math.atan2(*(z.centre - f)[::-1])
        return dict(start=p[0], goal=p[1], event=dict(type="door", door=n, to=q, dist=round(dist, 3), clear=0.8, dur=1.5), on_route=on, **T.verdict((*f, yaw), p[1], doors={n: q}))

    def blocked(self):
        T = self.T; p = self.pair(T.map(), 2.0); r = p and T.route(*p)
        if not r:
            return self.no("no route in the unchanged house")
        L = self.along(r.path, 0)[2]; big = [n for n, k in T.kind.items() if k == "box" and max(T.size[n][:2]) >= 0.3]; order = self.rng.permutation(np.arange(0.9, max(L - 0.7, 0.9), 0.1))
        iy, ix = self.sp.cell_of(r.path[:, 0], r.path[:, 1]); cm = T.map()
        for s in order:
            c, u, _ = self.along(r.path, s); jy, jx = self.sp.cell_of(*c)
            if cm.dist[jy, jx] > 0.55:                                          # the way is wide here: no box closes it
                continue
            n = str(self.rng.choice(big)); at = (*c.round(4).tolist(), round(math.atan2(u[1], u[0]), 4))
            if self.fits(n, at, {}, keep=p) and not any(T.reach([p], q, {n: at}) for q in (None, T.all_open())):
                return dict(start=p[0], goal=p[1], place={n: at}, expected="blocked", by=[n], event=dict(type="gone", body=n, after=round(float(self.rng.uniform(5, 15)), 1)))
        return self.no("no single box closes the way")

    def unchanged(self):
        T = self.T; p = self.pair(T.map(), 1.0)
        if p is None or T.route(*p) is None:
            return self.no("no route in the unchanged house")
        return dict(start=p[0], goal=p[1], expected="reachable")

    def chain(self):
        """5 tasks between three places. Before task 1: two boxes, a moved piece, a door half open. Then one change before each task: one box removed, one moved, one added, the piece moved again."""
        T = self.T; cm = T.map(); pts = [self.pair(cm, 2.5) for _ in range(3)]
        if None in pts:
            return self.no("too close together")
        a, b, c = pts[0][0], pts[0][1], pts[1][0]; stops = [a, b, a, b, c, a]
        if min(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in ((a, b), (b, c), (a, c))) < 2.5:
            return self.no("too close together")
        doors = {n: round(float(max(d.q_range, key=abs) * 0.55), 4) for n, d in T.doors.items() if d.kind == "hinge"}; R = [T.route(p, q) for p, q in zip(stops[:-1], stops[1:])]
        if None in R:
            return self.no("no route in the unchanged house")
        on = sorted({n for r in R for n in self.crossed(r.path)} & set(doors)); doors = {n: doors[n] for n in on[:1]}
        ok = lambda pl: T.reach(list(zip(stops[:-1], stops[1:])), doors, pl, GROW)
        def put(n, r, pl, off=(0.0, 0.5)):
            for _ in range(60 if n in T.home else 25):
                at = self.beside(r.path, self.rng.uniform(*off) * self.rng.choice((-1, 1)))
                if at and n in T.home and math.hypot(at[0] - T.home[n][0], at[1] - T.home[n][1]) > 1.5:       # furniture: no farther than in the spec
                    continue
                if at and self.fits(n, at, pl, doors, keep=stops) and ok({**pl, n: at}):
                    return at
        pl = {}; steps = []
        b1, b2, b3 = (str(x) for x in self.rng.permutation([n for n, k in T.kind.items() if k == "box"])[:3])
        for n, r in ((b1, R[0]), (b2, R[0])):
            at = put(n, r, pl)
            if at is None:
                return self.no("no room for the boxes")
            pl[n] = at
        P = [n for n in T.home if self.near(R[0].path, T.cells(n, T.home[n]), 1.5)]; pc = str(self.rng.choice(P)) if P else None
        if pc and (at := put(pc, R[0], pl, (0.3, 0.9))):
            pl[pc] = at
        else:
            return self.no("no piece near the way")
        steps.append(dict(pl))
        pl = {k: v for k, v in pl.items() if k != b1}; steps.append(dict(pl))                                   # removed
        at = put(b2, R[0], {k: v for k, v in pl.items() if k != b2}); 
        if at is None or math.hypot(at[0] - pl[b2][0], at[1] - pl[b2][1]) < 0.7:
            return self.no("no new place for a box")
        pl[b2] = at; steps.append(dict(pl))                                                                      # moved
        at = put(b3, R[3], pl)
        if at is None:
            return self.no("no room for the boxes")
        pl[b3] = at; steps.append(dict(pl))                                                                      # added
        at = put(pc, R[3], {k: v for k, v in pl.items() if k != pc}, (0.3, 0.9))
        if at is None or math.hypot(at[0] - pl[pc][0], at[1] - pl[pc][1]) < 0.5:
            return self.no("no new place for the piece")
        pl[pc] = at; steps.append(dict(pl))                                                                      # the piece again
        if not all(ok(s) for s in steps):
            return self.no("no route left")
        return dict(start=a, goal=stops[1], then=[list(s) for s in stops[2:]], doors=doors, place=steps[0], event=dict(type="chain", steps=steps), expected="reachable")

    def make(self, n: int) -> list[dict]:
        out = []
        for i in range(n):
            for _ in range(TRIES * (10 if self.scenario == "chain" else 1)):           # most tries of a chain end at once: its places are too close together
                c = getattr(self, self.scenario)()
                if c:
                    break
            else:
                raise RuntimeError(f"{self.scenario}: no case after {TRIES} tries: {self.rejected}")
            r = self.T.route(c["start"], c["goal"], c.get("doors"), None if c["expected"] == "blocked" else c.get("place")) or self.T.route(c["start"], c["goal"], self.T.all_open())
            out.append(dict(name=f"{self.scenario}_s{self.seed}_{i:03d}", kind=self.scenario, scenario=self.scenario, seed=self.seed, path_m=round(float(r.length), 2) if r else None, **c))
        return out


def check(T: Truth, c: dict) -> list[str]:
    """The promises of a case, asked again from its record alone. [] = all kept."""
    bad = []; pl, q = c.get("place") or {}, c.get("doors"); e = c.get("event") or {}
    if c["kind"] == "blocked":
        if any(T.route(c["start"], c["goal"], d, pl) is not None for d in (q, T.all_open())): bad.append("a route exists")
        if T.route(c["start"], c["goal"], q) is None: bad.append("no route once it is gone")
    elif c["kind"] == "chain":
        s = [c["start"], c["goal"], *c["then"]]
        bad += [f"task {i + 1} has no route" for i, (a, b) in enumerate(zip(s[:-1], s[1:])) if T.route(a, b, q, e["steps"][i], GROW) is None]
    elif c["expected"] == "reachable" and not c.get("needs_push") and e.get("type") != "door":
        if T.route(c["start"], c["goal"], q, {**pl, **({e["body"]: e["at"]} if e.get("type") == "appear" else {})}, GROW) is None: bad.append("no route")
    elif c["expected"] == "blocked" and T.route(c["start"], c["goal"], {**(q or {}), **({e["door"]: e["to"]} if e.get("type") == "door" else {})}, pl) is not None: bad.append("a route exists")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--scenario", nargs="+", default=["all"]); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--chains", type=int, default=1); ap.add_argument("--out", required=True); ap.add_argument("--final", action="store_true", help="allow the reserved seeds")
    a = ap.parse_args()
    if a.seed in RESERVED and not a.final:
        ap.error(f"seed {a.seed} is reserved for the final test (docs/decisions.md 158)")
    W = load_world(); out = []; T = Truth(W)
    for s in SCENARIOS if a.scenario == ["all"] else a.scenario:
        k = Maker(W, s, a.seed); cs = k.make(a.chains if s == "chain" else a.n); out += cs; print(f"{s}: {len(cs)} cases, tries refused: {k.rejected}", flush=True)
        for c in cs:
            if bad := check(T, c):
                raise RuntimeError(f"{c['name']}: {bad}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1); print(f"{len(out)} cases -> {a.out}")


if __name__ == "__main__":
    main()
