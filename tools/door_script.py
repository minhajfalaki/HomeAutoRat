"""What tools/sensor_record.py does with the doors when it records a door walk (SPEC_CHANGING_HOME, after 5c): random angles, a stop facing every door
the robot comes near, and one door moved while the camera cannot see it. It uses the simulator's true state throughout: this makes the recording,
no estimator runs here. House-agnostic apart from what tools/door_eval.py names.
"""
import math

import mujoco
import numpy as np

FACE_RANGE = (0.9, 2.3)      # m, robot centre to the leaf's centre, for a stop
MOVE_CLEAR = 1.3             # m, nobody closer than this to a door that moves
MOVE_S = 1.5


class DoorScript:
    def __init__(self, m, d, w, sn, K, shape, seed: int, hold: float):
        from nav_eval import set_doors
        self.m, self.d, self.w, self.sn, self.K, self.shape, self.hold = m, d, w, sn, K, shape, hold
        self.rng = np.random.default_rng([seed, 5]); self.set = set_doors; self.models = {x.name: x for x in sn.door_layer.models if x.tracked}
        self.passages = [p.name for p in sn.doors]; self.cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ir_left")
        self.faced: list = []; self.moved = None; self._leg_done: set = set(); self._moving = None

    # ---- angles --------------------------------------------------------------------------------------------------------------------
    def q(self) -> dict:
        return {n: float(self.d.qpos[self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]]) for n in self.models}

    def _passable(self, doors: dict, pts) -> bool:
        from nav.planner import plan
        self.sn.new_start(doors); _, cm = self.sn.map.current()
        return all(plan(cm, a, b).ok for a, b in zip(pts[:-1], pts[1:]))

    def draw(self, pts) -> dict:
        """Uniform angles, door by door in random order; an angle that would cut the route off is drawn again (so doors on the route are at least as
        far open as the robot needs). 30% of the tracked cupboard doors are opened too."""
        doors = self.q()
        for n in self.rng.permutation(sorted(self.models)):
            if n not in self.passages and self.rng.random() > 0.3:
                continue
            for _ in range(25):
                v = float(self.rng.uniform(*self.models[n].q_range))
                if len(pts) < 2 or self._passable({**doors, n: v}, pts):
                    doors[n] = v; break
        self.set(self.m, self.d, doors); mujoco.mj_forward(self.m, self.d); self.sn.new_start(doors)
        return doors

    def tell(self) -> None:
        """The recording robot's own map follows the true doors."""
        for n, v in self.q().items():
            if abs(v - self.sn.door_layer.q_map()[n]) > 0.03:
                self.sn.door_layer.tell(n, v)

    # ---- facing a door -----------------------------------------------------------------------------------------------------------------
    def _leaf(self, n: str) -> np.ndarray:
        x = self.models[n]; R, t = x.pose(self.q()[n]); c = x.pane[0] if x.pane is not None else x.centre
        return (c @ R.T + t).mean(0)

    def to_face(self):
        """Name of a house door to stop for now, or None: near, in the open, nothing between, once per leg and twice in all."""
        from sensors.raycast import cast
        x, y, _ = self.sn.pose.pose()
        if self.sn.map.zone_at(x, y) > 0 or bool(np.any(self.sn.map.near_step(np.array([[x, y]])))):
            return None
        for n in self.passages:
            moved = self.moved is not None and n == self.moved["door"]          # the moved door gets two more stops after its move
            seen = [f for f in self.faced if f["door"] == n and not (moved and f["t"] < self.moved["t"])]
            if n in self._leg_done or len(seen) >= 2:
                continue
            c = self._leaf(n); dist = math.hypot(c[0] - x, c[1] - y)
            if not FACE_RANGE[0] <= dist <= FACE_RANGE[1]:
                continue
            o = np.array([x, y, 1.0]); c = np.array([c[0], c[1], o[2]]); v = c - o; L = float(np.linalg.norm(v))
            _, gid, _ = cast(self.m, self.d, o, (v / L)[None], self.sn.robot.root, cutoff=6.0)
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if gid[0] >= 0 and self.m.body_weldid[self.m.geom_bodyid[gid[0]]] == self.m.jnt_bodyid[j]:
                return n
        return None

    def new_leg(self) -> None:
        self._leg_done = set()

    def face(self, n: str, tick) -> None:
        """Turn on the spot until the leaf's centre is ahead, then stand for `hold` seconds. tick(): one policy period."""
        self._leg_done.add(n); t0 = self.d.time; wz = self.sn.nav_params().follower.turn_wz_min; px = 0
        err = lambda: (lambda c, p: (math.atan2(c[1] - p[1], c[0] - p[0]) - p[2] + math.pi) % (2 * math.pi) - math.pi)(self._leaf(n), self.sn.pose.pose())
        while abs(err()) > math.radians(7) and self.d.time - t0 < 6 and not self.w.fallen:
            self.sn.walk(0.0, 0.0, math.copysign(wz, err())); tick()
        self.sn.walk(0.0, 0.0, 0.0); t1 = self.d.time
        while self.d.time - t1 < self.hold and not self.w.fallen:
            tick(); px = max(px, self.visible().get(n, 0)) if self.d.time - t1 > self.hold / 2 and px == 0 else px
        self.faced.append(dict(door=n, t=round(t1, 2), q=round(self.q()[n], 4), px=int(px), err_deg=round(math.degrees(err()), 1)))

    def visible(self) -> dict:
        from door_eval import visible_px
        mujoco.mj_camlight(self.m, self.d)
        return visible_px(self.m, self.d, list(self.models.values()), self.K, self.shape, self.cam)

    # ---- the door that moves unseen ---------------------------------------------------------------------------------------------------------
    def try_move(self, pts) -> None:
        """Once: a house door already faced, now out of view and away from the robot, gets a new angle at least 25 deg (slider 0.3 m) off, with
        the rest of the route (pts, from here) still passable. Only a door the rest of the route passes again, more than 2 m of walking from here:
        otherwise nobody could notice. With a single point (a robot turning on the spot) any door near it."""
        if self.moved or self._moving or not self.faced:
            return
        if self.d.time - getattr(self, "_t_try", -9.0) < 2.0:
            return
        self._t_try = float(self.d.time); vis = self.visible(); x, y, _ = self.sn.pose.pose(); q = self.q()
        cand = [n for n in dict.fromkeys(f["door"] for f in self.faced) if n not in vis and self._far(n, x, y)]
        if not cand:
            return
        from nav.planner import plan
        _, cm = self.sn.map.current(); legs = [plan(cm, a, b) for a, b in zip([(x, y), *pts[:-1]], pts)] if len(pts) > 1 or math.hypot(pts[0][0] - x, pts[0][1] - y) > 0.5 else []
        rest = np.concatenate([np.asarray(r.path) for r in legs if r.ok] or [np.array(pts, float)])
        if legs:
            far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rest, axis=0), axis=1))]) > 2.0; rest = rest[far]
        gap_to = {n: float(np.min(np.linalg.norm(rest - self.models[n].pivot[:2], axis=1))) if len(rest) else 9.0 for n in cand}
        cand = sorted((n for n in cand if gap_to[n] < (1.5 if legs else 3.0)), key=gap_to.get)
        for n in cand:
            lo, hi = self.models[n].q_range; gap = 0.3 if self.models[n].kind == "slide" else math.radians(25)
            for _ in range(20):
                v = float(self.rng.uniform(lo, hi))
                if abs(v - q[n]) > gap and self._passable({**q, n: v}, [(x, y), *pts]):
                    self._moving = (n, q[n], v, float(self.d.time)); self.sn.new_start(q)
                    self.moved = dict(door=n, t=round(float(self.d.time), 2), before=round(q[n], 4), after=round(v, 4), seen_while_moving=False); return
        self.sn.new_start(q)

    def _far(self, n, x, y) -> bool:
        x0 = self.models[n]; p = x0.pivot[:2] if x0.kind == "hinge" else self._leaf(n)[:2]
        return math.hypot(p[0] - x, p[1] - y) > MOVE_CLEAR + (0.9 if x0.kind == "hinge" else 0.0)

    def step(self) -> None:
        """Once per policy tick: carries a move on."""
        if self._moving is None:
            return
        n, a, b, t0 = self._moving; s = min(1.0, (self.d.time - t0) / MOVE_S); j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.d.qpos[self.m.jnt_qposadr[j]] = a + (b - a) * s; self.d.qvel[self.m.jnt_dofadr[j]] = 0.0
        self.moved["seen_while_moving"] |= n in self.visible()
        if s >= 1.0:
            self._moving = None; self.tell()
