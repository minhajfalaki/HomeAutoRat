"""What to do when the way is not free any more (SPEC_CHANGING_HOME 5e.5-8). Sits on nav.navigator.Navigator and drives the robot through walk() only.

    rec = Recovery(nav, sight)
    rec.goal_set(t)                       # after nav.set_goal
    rec.update(t, dt, cmd, front)         # instead of nav.update; front: the safety stop (forward ToF) says something is too close

Local check, every tick: the follower's next `look_s` seconds are simulated against the marks of new things. If the footprint would hit one soon, the
robot stops and thinks again; if later, it only slows down.

Ladder, when progress stops (no route, stopped by the local check or the safety stop, or stuck):
  1 replan        stand, look again, plan on the map as it is now
  2 look around   back up 0.3 m if the floor behind is free, turn left and right with pauses, plan again
  3 other route   the next-best route: one that does not use the place where it got stuck. If the forward range saw something there that neither the house nor the
                  marks explain, the place stays closed for this goal (until the robot is blocked and looks again)
  4 push          a house door that is the only way and swings away from the robot (see below)
  then 'blocked'  stand, name what is in the way (a change's number or a door), look again every 10 s, go on when there is a route
The count starts again once the robot is `clear_m` away from where the trouble began. If what is in the way is farther off than it can see, it first walks up to it.

Push: stand square to the door, walk against it at `v_push` holding the line. The door layer must see the angle grow; no growth for 3 s, a robot that no
longer gets ahead, or a tilt above 20 deg ends it, and that door is not pushed again until its angle has changed. Only hinged doors the
manifest calls passages; never one that swings toward the robot. The door swings on after the push, so it is followed at arm's length until the robot has left it.

Facing: a turn on the spot overshoots by about 15 deg, so a robot can end up looking at a door frame beside its way, too close to walk off. It then turns to its way first.

A stand is left with a short faster push-off (robot/walker.py, nav/follower.py), so from a stand the robot needs more room ahead than while walking: without it, it
backs up first.

House-agnostic; no simulator: `sight` is what the robot knows from its own sensors.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable

import numpy as np

from nav.costmap import distance_near
from nav.follower import wrap
from nav.planner import plan


@dataclasses.dataclass
class Sight:
    """The robot's own knowledge, as callables."""
    marks: Callable[[], np.ndarray]                     # cells of every new thing, the youngest marks too
    changes: Callable[[], dict]                         # {id: object with .centre, .outline, .top}: remembered changes
    change_cells: Callable[[], np.ndarray]              # int grid: id of the change on each cell, 0 = none
    part_cells: Callable[[], dict]                      # {movable part: cells it covers where it is believed to be}
    door_q: Callable[[str], float]                      # believed joint value
    watch: Callable[[set], None] = lambda s: None       # doors to follow at arm's length
    forget: Callable[[np.ndarray], None] = lambda m: None      # drop young marks under a mask
    front: Callable[[], float] = lambda: math.inf       # forward range, m
    tilt: Callable[[], float] = lambda: 0.0             # deg


@dataclasses.dataclass
class RecoveryParams:
    look_s: float = 1.5              # spec
    stop_s: float = 0.8              # tuning: a hit this soon stops the robot (it needs about 0.6 s to stop from 0.4 m/s)
    dt: float = 0.1
    half_long: float = 0.13          # m, footprint for the local check, from the robot's measured one (sim/nav_bridge.py)
    half_lat: float = 0.23
    radius: float = 0.235
    near_m: float = 1.0              # spec: slow within this of a new thing
    hold_s: float = 0.8              # stand this long before planning again ...
    doubt_s: float = 1.6             # ... and up to this long while marks ahead are too young to count
    front_ahead: float = 0.045       # m, that sensor ahead of the robot's centre
    start_front_m: float = 0.46      # forward range needed to walk off from a stand (stop range at the push-off speed)
    turn_front_m: float = 0.23       # ... and to turn on the spot from a stand: turning circle 0.222 + forward creep 0.04 (measured) + 0.01 - the sensor's 0.045 ahead of the centre
    back_m: float = 0.3              # spec
    back_s: float = 3.0
    kick_s: float = 0.3              # push-off of a turn from a stand
    scan_rad: float = math.radians(60)
    look_rad: float = math.radians(20)       # the same while waiting, to either side of what is in the way
    scan_pause_s: float = 0.7        # the door layer needs about half a second of rest (5c)
    near_goal: float = 0.15          # m: stopped this close to the goal, by something just beyond it, is arrived (the follower itself arrives within 0.10)
    face_tol: float = math.radians(20)       # farther off its way than this, a robot that cannot walk off straight ahead turns to it first
    face_tries: int = 3
    join_m: float = 0.35             # m: a route taken from a stand begins with one straight line to the point this far along it (0 = as planned), where that is free
    clear_m: float = 0.8
    avoid_r: float = 0.35
    felt_r: float = 0.60             # m round what only the forward range saw: a point is known, not how wide the thing is
    see_m: float = 1.6               # m: a blocker farther along the way than this is walked up to first ...
    stand_m: float = 1.0             # ... to this far from it
    relook_s: float = 10.0           # spec
    push_from: tuple = (0.7, 0.8, 0.6, 0.9, 1.0)   # m before the closed leaf, tried in turn
    push_past: float = 0.55          # m beyond it: through
    fall_m: float = 0.10             # m kept from where it could fall (nav/ground.py) in the moves that no route plans: backing off, pushing a door
    push_stall_s: float = 3.0        # spec
    push_tilt: float = 20.0          # spec, deg
    push_grow: float = math.radians(3)
    push_move: float = 0.06          # m of progress in push_stall_s
    push_max_s: float = 25.0
    watch_m: float = 0.6             # m beyond the reach of a pushed door's leaf: up to here it is still followed


@dataclasses.dataclass
class Trouble:
    xy: tuple
    t: float
    why: str
    yaw: float = 0.0
    rung: int = 0
    felt: tuple | None = None        # where the forward range saw something that neither the house nor the marks explain


class Recovery:
    def __init__(self, nav, sight: Sight, p: RecoveryParams | None = None):
        self.nav, self.see, self.p = nav, sight, p or RecoveryParams()
        self.beside = None                           # (door, its hinge, how far from the hinge it is followed) after a push
        self.state = "follow"; self.reset()
        self.log: list[tuple[float, str]] = []       # (t, step) of every ladder step
        self.pushed: dict = {}                       # door -> when the last push on it ended
        self.took: float | None = None               # s from the first sign of trouble to 'blocked'

    def reset(self) -> None:
        if self.pushing and self.push is not None:    # stopped or sent elsewhere in the middle of a push
            self._end_push()
        self.state = "follow"; self.trouble: Trouble | None = None; self.failed: dict = {}; self.near = False; self.push = None; self.faces = 0; self.felt = []
        self.t0 = 0.0; self.t_blocked = None
        if self.beside is None:
            self.see.watch(set())

    # ---- called by the supervisor ------------------------------------------------------------------------------------------
    def goal_set(self, t: float) -> None:
        """nav.set_goal has just planned (or found no route)."""
        self.reset(); self.nav.mode = ""
        if self.nav.status == "unreachable" and self._ideal(False, set())[0].ok:      # else: not even an empty house with open doors has a way
            self._trouble("no route", t)

    @property
    def pushing(self) -> bool:
        return self.state == "push"

    def update(self, t: float, dt: float, cmd, front: bool) -> None:
        nav = self.nav; x, y, yaw = nav.pose_src.pose()
        if nav._fallen():
            self.state = "follow"; return nav._end("fell", "", t)
        self.xy, self.yaw, self.t = np.array([x, y]), yaw, t
        if self.beside is not None and np.hypot(*(self.xy - self.beside[1])) > self.beside[2]:
            self.beside = None; self.see.watch(set())
        getattr(self, "_" + self.state)(t, dt, cmd, front)

    # ---- walking -----------------------------------------------------------------------------------------------------------
    def _follow(self, t, dt, cmd, front) -> None:
        nav = self.nav
        if self.trouble and nav.sub is None and np.hypot(*(self.xy - self.trouble.xy)) > self.p.clear_m:
            self.trouble = None; nav.avoid = list(self.felt)
        if front:
            return self._trouble("something close ahead", t)
        hit = self.hit_time(cmd); self.near = hit is not None or self._near_marks()
        if hit is not None and hit <= self.p.stop_s:
            return self._trouble("would touch something new", t)
        nav.update(t, dt)
        if nav.status == "unreachable":
            self._trouble("no route", t)
        elif nav.status == "stuck":
            self._trouble("no progress", t)
        elif nav.status == "arrived" and nav.sub is not None:
            nav.sub = None; nav.status = "walking"; then, self.then = self.then, None; then(t)

    def _near_marks(self) -> bool:
        return bool(len(self._marks(self.p.near_m)))

    def _marks(self, r: float, mask=None, at=None) -> np.ndarray:
        """Centres of marked cells within r of the robot (or of `at`)."""
        at = self.xy if at is None else at; sp = self.nav.cm.spec; iy, ix = sp.cell_of(*at); k = int(r / sp.res) + 1; a, b = max(0, iy - k), max(0, ix - k)
        m = self.see.marks() if mask is None else mask
        cy, cx = np.nonzero(m[a:iy + k + 1, b:ix + k + 1])
        if not len(cy):
            return np.zeros((0, 2))
        P = np.stack(sp.centre_of(cy + a, cx + b), 1)
        return P[np.hypot(*(P - at).T) <= r]

    def _inside(self, P: np.ndarray, x: float, y: float, yaw: float, grow: float = 0.0) -> np.ndarray:
        """Which points lie under the footprint at a pose."""
        p = self.p; d = P - [x, y]; c, s = math.cos(yaw), math.sin(yaw)
        return (np.abs(c * d[:, 0] + s * d[:, 1]) < p.half_long + grow) & (np.abs(-s * d[:, 0] + c * d[:, 1]) < p.half_lat + grow) & (np.hypot(*d.T) < p.radius + grow)

    def hit_time(self, cmd) -> float | None:
        """Seconds until the footprint would meet a mark if the robot does what the follower is going to say (None: not within look_s)."""
        f = self.nav.follower
        if f is None:
            return None
        P = self._marks(self.p.radius + 0.45 * self.p.look_s)
        if not len(P):
            return None
        x, y, yaw = *self.xy, self.yaw; P = P[~self._inside(P, x, y, yaw)]        # what it stands on already is no reason to stay
        g = copy.copy(f); g.cmd = f.cmd.copy(); g.hist = []; h = self.p.dt; vx, vy, wz = (float(v) for v in cmd)
        for i in range(int(round(self.p.look_s / h))):
            x += h * (math.cos(yaw) * vx - math.sin(yaw) * vy); y += h * (math.sin(yaw) * vx + math.cos(yaw) * vy); yaw += h * wz
            if self._inside(P, x, y, yaw).any():
                return (i + 1) * h
            vx, vy, wz = (float(v) for v in g.update(x, y, yaw, h))
        return None

    # ---- the ladder ---------------------------------------------------------------------------------------------------------
    def _say(self, t: float, what: str) -> None:
        self.log.append((round(t, 2), what)); self.nav.events.append((t, what))

    def _go(self, state: str, mode: str, t: float) -> None:
        self.state, self.t0 = state, t; self.nav.mode = mode; self.nav.status, self.nav.reason = "walking", ""

    def _trouble(self, why: str, t: float) -> None:
        nav = self.nav; nav._walk(0.0, 0.0, 0.0); nav.sub = None; self.push = None
        if self.trouble is None:
            x, y, yaw = nav.pose_src.pose(); self.trouble = Trouble((x, y), t, why, yaw); self.faces = 0
        if why == "something close ahead":
            q = self.xy + (self.see.front() + self.p.front_ahead) * np.array([math.cos(self.yaw), math.sin(self.yaw)])
            near = len(self._marks(0.15, self.nav.cm.occ | self.see.marks(), q))
            self.trouble.felt = None if near else (float(q[0] + 0.1 * math.cos(self.yaw)), float(q[1] + 0.1 * math.sin(self.yaw)), self.p.felt_r)
        self._say(t, f"stopped: {why}"); self._go("hold", "looking again", t)

    def _hold(self, t, dt, cmd, front) -> None:
        """Rung 1: stand, let the layers settle, plan again."""
        nav = self.nav; nav._walk(0.0, 0.0, 0.0); wait = t - self.t0
        if wait < self.p.hold_s:
            return
        x, y, yaw = nav.goal; there = np.hypot(x - self.xy[0], y - self.xy[1]) <= self.p.near_goal and (yaw is None or abs(wrap(yaw - self.yaw)) < math.radians(10))
        if there:
            self._say(t, "as near the goal as it gets"); self.state = "follow"; self.trouble = None; nav.mode = ""; nav.blocker = None
            return nav._end("arrived", "", t)
        nav.refresh(); r = nav.route()
        if self.trouble.rung < 1 and self._leave(r, t, "step 1: replanned"):
            self.trouble.rung = 1
            return
        young = self.see.marks() & ~nav.cm.occ
        if wait < self.p.doubt_s and len(self._marks(1.2, young)):
            return                                                      # marks that may still go, or become solid
        self.trouble.rung = max(self.trouble.rung, 1); self._climb(t)

    def _walk_on(self, r, t, mode: str = "") -> None:
        self._go("follow", mode, t); self.nav.blocker = None; self.nav.follow(self._joined(r[0], r[2]), *r[1:], t, "replanned"); self.nav.replans += 1

    def _joined(self, r, cm):
        """The route with its first `join_m` made one straight line, if that is free and no nearer to anything than the robot stands. A plan from a place off the middle of a doorway begins with a short step to the side;
        the push-off is too quick for it: the robot swung round after it and into the wall. The line is also the way the robot has turned to (`_bearing`)."""
        P = r.path; s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        if self.p.join_m <= 0 or s[-1] <= self.p.join_m or r.lines and np.hypot(*(r.lines[0][0] - self.xy)) < 2 * self.p.join_m:      # a floor step comes first: leave its run-in alone
            return r
        q = np.array([np.interp(self.p.join_m, s, P[:, i]) for i in (0, 1)]); line = self.xy + np.linspace(0, 1, 5)[:, None] * (q - self.xy)
        w = np.linspace(line[0], line[-1], 40); iy, ix = cm.spec.cell_of(w[:, 0], w[:, 1]); near = cm.dist[iy, ix]
        bad = cm.blocked[iy, ix] & (near < near[0] - cm.spec.res / 2) if cm.blocked[iy[0], ix[0]] else cm.blocked[iy, ix]      # it may stand too near something already: then no nearer
        return r if bad.any() else dataclasses.replace(r, path=np.vstack([line, P[s > self.p.join_m + 0.02]]))

    def _bearing(self, path: np.ndarray) -> float:
        """Where this path leads from here (0.35 m along it), world."""
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]); d = np.array([np.interp(0.35, s, path[:, i]) for i in (0, 1)]) - self.xy
        return self.yaw if np.hypot(*d) < 0.05 else math.atan2(d[1], d[0])

    def _leave(self, r, t: float, what: str, mode: str = "", avoid: list | None = None) -> bool:
        """Set off on a route, after turning to it if there is no room to set off as the robot stands. False: it cannot."""
        if not r[0].ok:
            return False
        if self._can_start(r[0].path):
            self.nav.avoid = avoid if avoid is not None else self.nav.avoid
            self._say(t, what); self.t_blocked = None; self._walk_on(r, t, mode)
            return True
        return self._turn_to(r[0].path, t, (what, mode, avoid))

    def _turn_to(self, path: np.ndarray, t: float, then: tuple | None) -> bool:
        """Turn on the spot to where a path leads, then set off with `then` (None: try the push again). False: no use, or no room."""
        to = self._bearing(path)
        if self.faces >= self.p.face_tries or abs(wrap(to - self.yaw)) < self.p.face_tol or (self.see.front() < self.p.turn_front_m and not self._behind_free(0.2)):
            return False
        self.faces += 1; self.face = (to, then); self.rest = t; self.t_push = None; self.spot = self.xy.copy(); self._say(t, "turning to the way")
        self._go("facing", "turning to the way", t)
        return True

    def _facing(self, t, dt, cmd, front) -> None:
        to, then = self.face; err = wrap(to - self.yaw)
        if self.rest == self.t0 and abs(err) > math.radians(12) and t - self.t0 < 5.0:
            return self._turn(err, t)
        self.nav._walk(0.0, 0.0, 0.0)
        if self.rest == self.t0:
            self.rest = t + self.p.scan_pause_s
        elif t >= self.rest and then is None:
            self.trouble.rung = 3; self.nav.refresh(); self._climb(t)
        elif t >= self.rest:
            what, mode, avoid = then; self.nav.refresh(); r = self.nav.route(avoid=avoid) if avoid is not None else self.nav.route()
            if not self._leave(r, t, what, mode, avoid):
                self._climb(t)

    def _can_start(self, path: np.ndarray) -> bool:
        """Room to leave the stand towards this path: straight on or, if it leads elsewhere, turning first."""
        a = abs(wrap(self._bearing(path) - self.yaw))
        turn = a > self.nav.p.follower.turn_enter                       # the push-off goes about 0.3 m straight on before it bends towards a way to the side
        if self.see.front() < (self.p.turn_front_m if turn else self.p.start_front_m + (0.3 if a > self.p.face_tol else 0.0)):
            return False
        P = self._marks(0.8, self.see.marks() | self.nav.map.fall); c, s = math.cos(self.yaw), math.sin(self.yaw)
        ahead = 0.12 if turn else 0.30                                  # m the push-off can carry it before the follower has a say
        return not any(self._inside(P, self.xy[0] + k * c, self.xy[1] + k * s, self.yaw).any() for k in np.linspace(0.04, ahead, 5)) if len(P) else True

    def _climb(self, t: float) -> None:
        """The next rung."""
        nav, tr = self.nav, self.trouble
        if tr.rung < 2:
            tr.rung = 2; b = self._blocker()
            if b is not None and b["along"] > self.p.see_m and self._walk_up(b, t):
                return
            return self._look_around(t)
        if tr.rung < 3:
            tr.rung = 3; c, s = math.cos(tr.yaw), math.sin(tr.yaw)
            spot = tr.felt or (*(np.array(tr.xy) + 0.45 * np.array([c, s])), self.p.avoid_r)
            if tr.felt:
                self.felt.append(spot)
            r = nav.route(avoid=[spot])
            if self._leave(r, t, "step 3: other route", "taking another route", [*self.felt, spot]):
                return
        if tr.rung < 4:
            tr.rung = 4; d = self._pushable()
            if d is not None and self._start_push(d, t):
                return
        self._block(t)

    def _walk_up(self, b: dict, t: float) -> bool:
        """Go to where the way ends, to see for itself."""
        nav = self.nav; P = b["path"]; s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        q = np.array([np.interp(max(0.0, b["along"] - self.p.stand_m), s, P[:, i]) for i in (0, 1)]); d = np.array(b["at"]) - q
        r = nav.route(goal=(*q, None))
        if not r[0].ok or not self._can_start(r[0].path):
            return False
        nav.sub = (float(q[0]), float(q[1]), math.atan2(d[1], d[0])); self.then = self._look_around
        self._say(t, f"going to look at {b['name']}"); self._go("follow", f"going to look at {b['name']}", t); nav.follow(*r, t, "planned to look")
        return True

    # rung 2
    def _look_around(self, t: float) -> None:
        free = self._behind_free(self.p.back_m)
        self._say(t, "step 2: " + ("backing up, then looking around" if free else "looking around (no room behind)"))
        x, y, self.heading0 = self.nav.pose_src.pose(); self.anchor = np.array([x, y]); self.scan = None
        self._go("backup" if free else "scanning", "backing up" if free else "looking around", t)

    def _to_blocker(self) -> float | None:
        b = self.nav.blocker
        if b is None:
            return None
        d = np.array(b.get("centre") or b["at"]) - self.xy
        return math.atan2(d[1], d[0]) if np.hypot(*d) > 0.3 else None

    def _behind_free(self, dist: float) -> bool:
        """Room to walk straight back. Beside a wall or an open leaf that it already stands closer to than the footprint allows, stepping back is no worse, as long as
        nothing on that side comes nearer to its line than it is now."""
        x, y, yaw = self.nav.pose_src.pose(); self.xy, self.yaw = np.array([x, y]), yaw
        cm = self.nav.cm; P = self._marks(1.0, cm.occ | self.see.marks()); c, s = math.cos(yaw), math.sin(yaw); i = self._inside(P, x, y, yaw); lat = c * (P[:, 1] - y) - s * (P[:, 0] - x)
        for side in (1.0, -1.0):
            if (now := i & (side * lat > 0)).any():
                i |= side * lat > (side * lat[now]).min() - cm.spec.res / 2
        P = P[~i]; E = self._marks(1.0, self.nav.map.step_edges); F = self._marks(1.0, self.nav.map.fall)
        return not any(self._inside(P, x - k * c, y - k * s, yaw, 0.01).any() or self._inside(E, x - k * c, y - k * s, yaw).any() or self._inside(F, x - k * c, y - k * s, yaw, self.p.fall_m).any()
                       for k in np.arange(0.05, dist + 0.05, 0.05))

    def _backup(self, t, dt, cmd, front) -> None:
        gone = float(np.hypot(*(self.xy - self.anchor)))
        if gone >= self.p.back_m - 0.05 or t - self.t0 > self.p.back_s or not self._behind_free(0.1):      # it rolls on for about 5 cm
            self.nav._walk(0.0, 0.0, 0.0); return self._go("scanning", "looking around", t)
        self.nav._walk(-self.nav.p.follower.v_back, 0.0, float(np.clip(1.5 * wrap(self.heading0 - self.yaw), -0.5, 0.5)))

    def _turn(self, err: float, t: float) -> None:
        """Turn on the spot. A turn from a stand begins with a push-off that carries the robot about 10 cm: backwards if there is more room there or it has
        crept forward, so that looking round again and again does not walk it into what it looks at."""
        f = self.nav.p.follower; wz = math.copysign(min(max(f.turn_gain * abs(err), f.turn_wz_min), f.turn_wz_max), err)
        if self.t_push is None:
            c, s = math.cos(self.yaw), math.sin(self.yaw); d = self.xy - self.spot
            self.t_push = t + self.p.kick_s if (c * d[0] + s * d[1] > 0.0 or self.see.front() < 0.6) and self._behind_free(0.2) else t
        self.nav._walk(-f.v_back if t < self.t_push else 0.0, 0.0, wz)

    def _scanning(self, t, dt, cmd, front) -> None:
        """Left, right and back, standing still a moment at each."""
        if self.scan is None:
            tight = bool(len(self._marks(self.p.radius + 0.02, self.nav.cm.occ | self.see.marks())))
            to = self._to_blocker() if self.t_blocked is not None else None
            if to is None:
                self.scan = [self.yaw + self.p.scan_rad, self.yaw - self.p.scan_rad, self.yaw]; self.spot = self.xy.copy()
            else:                                                       # waiting: what is in the way, seen from a few headings (the camera has a blind strip)
                self.scan = [to + self.p.look_rad, to - self.p.look_rad, to]
            if tight:
                self.scan = []
            self.rest = t + self.p.scan_pause_s; self.t_turn = self.rest; self.t_push = None
            if self.see.front() < self.p.turn_front_m and not self._behind_free(0.2):
                self.scan = []                                          # no room to start a turn: look straight ahead only
        if t < self.rest:
            return self.nav._walk(0.0, 0.0, 0.0)
        if self.scan:
            err = wrap(self.scan[0] - self.yaw)
            if abs(err) > math.radians(12) and t - self.t_turn < 5.0:
                return self._turn(err, t)
            self.scan.pop(0); self.rest = t + self.p.scan_pause_s; self.t_turn = self.rest; self.t_push = None
            return self.nav._walk(0.0, 0.0, 0.0)
        nav = self.nav; nav.refresh(); r = nav.route()
        if self.t_blocked is not None and not r[0].ok:
            return self._wait_on(t)
        if not self._leave(r, t, "way free after looking around" if self.t_blocked is None else "way free again"):
            self._climb(t)

    # ---- what is in the way ----------------------------------------------------------------------------------------------------
    def _ideal(self, keep_new: bool, shut: set) -> tuple:
        """The route if every passage door stood open (but those in `shut`) and, unless keep_new, nothing new stood about. Cupboards as closed unless keep_new."""
        nav = self.nav; m = nav.map
        q = {d.name: max(d.q_range, key=abs) for d in m.doors if d.name not in shut and (d.kind == "hinge" or not keep_new)}
        if not keep_new:
            q.update({n: 0.0 for n in self.see.part_cells() if n not in {d.name for d in m.doors}})
        cm = m.current(contact=True, doors=q, new=keep_new)[1]; x, y, _ = nav.pose_src.pose()
        return plan(cm, (x, y), nav.goal[:2], nav.p.snap, 0.05), cm

    def _first_block(self, path: np.ndarray, only=None) -> dict | None:
        """The first thing a route runs into: a change, a young mark, or a movable part."""
        nav = self.nav; sp = nav.cm.spec; r = nav.map.params.r_full; s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        cid = self.see.change_cells(); layers = [("", self.see.marks())] + ([] if only == "new" else list(self.see.part_cells().items()))
        best = None; iy, ix = sp.cell_of(path[:, 0], path[:, 1])
        shut = nav.map.current(contact=True)[1].blocked | (distance_near(self.see.marks(), sp.res, r + sp.res) < r)
        for name, cells in layers:
            if only is not None and only != "new" and name not in only:
                continue
            d = distance_near(cells, sp.res, r + sp.res)[iy, ix]; k = np.flatnonzero((d < r) & shut[iy, ix])
            if len(k) and (best is None or k[0] < best[0]):
                best = (int(k[0]), name, cells)
        if best is None:
            return None
        k, name, cells = best; out = dict(along=float(s[k]), at=[float(v) for v in path[k]], path=path, k=k)
        if name:
            return dict(out, type="door", name=name, id=name)
        cy, cx = np.nonzero(cells); x, y = sp.centre_of(cy, cx); near = np.hypot(x - path[k][0], y - path[k][1]) < r + sp.res
        ids = cid[cy[near], cx[near]]; ids = ids[ids > 0]; ch = self.see.changes().get(int(np.bincount(ids).argmax())) if len(ids) else None
        at = [float(x[near].mean()), float(y[near].mean())] if ch is None else [float(v) for v in ch.centre]
        return dict(out, type="object", name="something new" if ch is None else f"object #{ch.id}", id=None if ch is None else ch.id, centre=at)

    def _blocker(self) -> dict | None:
        """What keeps the way shut: the thing that would be enough to take away, or the one door that would be enough to open, with everything else as it is believed to be. A half-open
        door on the way is not to blame for a box behind it. Where no single one is enough: the first thing on the way through an empty house with open doors."""
        r, _ = self._ideal(False, set())
        if not r.ok:
            return None
        doors = {d.name for d in self.nav.map.doors}; on = [b for b in (self._first_block(r.path, only={n}) for n in doors) if b is not None]
        for one in (set(), *({b["name"]} for b in sorted(on, key=lambda b: b["k"]))):
            r1, _ = self._ideal(False, doors - one); b = self._first_block(r1.path) if r1.ok else None
            if b is not None:
                return b
        return self._first_block(r.path)

    def _swing(self, d) -> np.ndarray:
        """Unit vector through the opening, to the side its leaf swings to."""
        z = next(z for z in self.nav.map.zones if z.name == d.name); far = max(d.q_range, key=abs)
        v = np.vstack(d.leaf_at(far)).mean(0) - np.vstack(d.leaf_at(0.0)).mean(0)
        return z.normal * (1.0 if v @ z.normal > 0 else -1.0)

    def _pushable(self) -> dict | None:
        """The door to push: on the best route that new things and the other doors leave, reached from the side it swings away from."""
        doors = {d.name: d for d in self.nav.map.doors}; shut = {n for n, d in doors.items() if d.kind != "hinge"}
        for n, q in list(self.failed.items()):
            if abs(self.see.door_q(n) - q) > math.radians(10):
                del self.failed[n]                                       # it has moved since
        shut |= set(self.failed)
        for _ in range(len(doors) + 1):
            r, _ = self._ideal(True, shut)
            if not r.ok:
                return None
            b = self._first_block(r.path, only=set(doors) - shut)
            if b is None:
                return None
            # the route must meet the leaf from behind and go on the way the leaf swings, seen from where the leaf stands now
            d = doors[b["name"]]; q = self.see.door_q(d.name); far = max(d.q_range, key=abs); e = math.copysign(0.05, far - q); i = b["k"]; path = r.path
            a = np.vstack(d.leaf_at(q)).mean(0); m = np.vstack(d.leaf_at(q + e)).mean(0) - a; on = path[min(i + 6, len(path) - 1)] - path[max(0, i - 6)]
            if (path[i] - a) @ m < 0 < on @ m and on @ self._swing(d) > 0:
                return dict(door=d, n=self._swing(d), zone=next(z for z in self.nav.map.zones if z.name == d.name), blocker=b)
            shut.add(d.name)
        return None

    def _shut(self, name: str) -> bool:
        """Less than half open, as it is believed to be."""
        d = next((d for d in self.nav.map.doors if d.name == name), None)
        return d is not None and abs(self.see.door_q(name)) < 0.5 * max(abs(v) for v in d.q_range)

    # rung 4
    def _start_push(self, c: dict, t: float) -> bool:
        d, n, z = c["door"], c["n"], c["zone"]; P = np.vstack(d.leaf_at(0.0)); u = P.mean(0) - d.pivot; u = u - (u @ n) * n; u /= max(np.linalg.norm(u), 1e-9)
        line = z.centre - n * ((z.centre - P.mean(0)) @ n) + 0.04 * u            # through the leaf's middle, a little towards its free edge
        yaw = math.atan2(n[1], n[0]); nav = self.nav; F = self._marks(self.p.push_past + 1.0, nav.map.fall, at=line)
        safe = lambda back: not any(self._inside(F, *(line + k * n), yaw, self.p.fall_m).any() for k in np.arange(-back, self.p.push_past + 0.25, 0.05))      # no route plans the push, and it rolls on
        for back in self.p.push_from:
            q = line - back * n; r = nav.route(goal=(*q, yaw))
            if r[0].ok and r[0].goal_snapped < 0.05 and safe(back):
                break
        else:
            return False
        if not self._can_start(r[0].path) and np.hypot(*(q - self.xy)) > nav.p.follower.arrive_dist:
            return self._turn_to(r[0].path, t, None)
        self.push = dict(door=d, n=n, line=line, yaw=yaw, lat=np.array([-n[1], n[0]]), name=d.name)
        nav.sub = (float(q[0]), float(q[1]), yaw); self.then = self._push_now; nav.blocker = self._public(c["blocker"])
        self._say(t, f"step 4: pushing {d.name}"); self._go("follow", f"going up to {d.name}", t); nav.follow(*r, t, "planned to push")
        return True

    def _push_now(self, t: float) -> None:
        g = self.push; q = self.see.door_q(g["name"]); self.beside = None; self.see.watch({g["name"]}); g.update(t=t, t_ok=t, q=q, q0=q, s=None, s_ok=None, squared=False)
        self._go("push", f"pushing {g['name']}", t)

    def _push(self, t, dt, cmd, front) -> None:
        g, p, f = self.push, self.p, self.nav.p.follower
        if t - self.nav.t_last_check >= 1.0:                             # nothing here plans on it; the viewer shows the door give way
            self.nav.t_last_check = t; self.nav.refresh()
        d = self.xy - g["line"]; s, e = float(d @ g["n"]), float(d @ g["lat"]); turned = wrap(g["yaw"] - self.yaw)
        q = self.see.door_q(g["name"])
        if g["s"] is None:
            g["s"] = g["s_ok"] = s
        touching = s > -(p.half_long + 0.17)                             # nothing can move before the forearms reach the leaf
        if not touching:
            g["t_ok"] = t
        if abs(q) > abs(g["q"]) + p.push_grow:                           # the door gives way
            g["q"] = q; g["t_ok"] = t
        at_goal = np.hypot(self.nav.goal[0] - self.xy[0], self.nav.goal[1] - self.xy[1]) < f.arrive_dist       # a goal just behind the door: do not push past it
        if at_goal and s > 0.25 and self.nav.goal[2] is None:
            self._say(t, f"at the goal behind {g['name']}"); self._end_push(); self.reset(); self.nav.mode = ""; self.nav.blocker = None
            return self.nav._end("arrived", "", t)
        if s > p.push_past:
            return self._pushed(t, f"through {g['name']}, from {math.degrees(abs(g['q0'])):.0f} to {math.degrees(abs(q)):.0f} deg")
        moved = s - g["s_ok"] > p.push_move
        if moved:
            g["s_ok"] = s; g["t_s"] = t
        why = None
        if self.see.tilt() > p.push_tilt:
            why = f"tilt over {p.push_tilt:.0f} deg"
        elif abs(q) < 0.8 * max(abs(v) for v in g["door"].q_range) and t - g["t_ok"] > p.push_stall_s:
            why = "the door does not move"
        elif t - g.get("t_s", g["t"]) > p.push_stall_s:
            why = "the robot does not get ahead"
        elif t - g["t"] > p.push_max_s:
            why = "takes too long"
        if why:
            self._say(t, f"push stopped: {why}"); self.failed[g["name"]] = q; self._end_push(); self.nav._walk(0.0, 0.0, 0.0)
            self.trouble.rung = 2
            return self._look_around(t)
        v = max(f.launch_v, f.v_push) if t - g["t"] < f.launch_s else f.v_push
        self.nav._walk(v, 0.0, float(np.clip(1.5 * wrap(turned - np.clip(e, -0.3, 0.3)), -0.8, 0.8)))

    def _pushed(self, t: float, what: str) -> None:
        self._say(t, what); self._end_push(); self.trouble = None; nav = self.nav; nav.avoid = list(self.felt); nav.refresh(); r = nav.route()
        if r[0].ok:                                                      # still walking: no stand in between
            self._walk_on(r, t); nav.follower.cmd = np.array([nav.p.follower.v_push, 0.0, 0.0]); nav.follower.idle = 0.0
        else:
            self._trouble("no route", t)

    def _end_push(self) -> None:
        g = self.push; self.pushed[g["name"]] = self.t; sp = self.nav.cm.spec
        m = np.zeros(sp.shape, bool); iy, ix = np.mgrid[0:sp.ny, 0:sp.nx]; x, y = sp.centre_of(iy, ix); d = g["door"]
        reach = float(np.hypot(*(np.vstack(d.leaf_at(0.0)) - d.pivot).T).max()); self.beside = (g["name"], np.array(d.pivot[:2]), reach + self.p.watch_m)
        m |= np.hypot(x - d.pivot[0], y - d.pivot[1]) < reach + 0.15
        self.see.forget(m); self.push = None                             # the leaf went through these cells: what is really there is seen again

    # ---- blocked ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _public(b: dict) -> dict:
        return {k: b[k] for k in ("type", "name", "id", "at", "centre") if k in b}

    def _block(self, t: float) -> None:
        nav = self.nav; b = self._blocker(); nav._walk(0.0, 0.0, 0.0)
        if b is None and not self._ideal(False, set())[0].ok:            # not even an empty house with open doors has a way
            self._say(t, "unreachable"); self.state = "follow"; nav.mode = ""; nav.status, nav.reason = "unreachable", nav.route()[0].reason or "no_path"
            return
        nav.blocker = None if b is None else self._public(b)
        why = "cannot get past here" if b is None else b["name"] if b["type"] != "door" else f"{b['name']} {'closed' if self._shut(b['name']) else 'in the way'}"
        if self.t_blocked is None:
            self.t_blocked = t; self.took = t - self.trouble.t
        self._say(t, f"blocked: {why}"); self.why = why; self.t_look = t; self.faced = False; self.t_push = None; self.spot = np.array(nav.pose_src.pose()[:2]); self._wait_on(t)

    def _wait_on(self, t: float) -> None:
        self._go("wait", "waiting", t); self.nav.status, self.nav.reason = "blocked", self.why; self.t_check = t; self.nav._walk(0.0, 0.0, 0.0)

    def _wait(self, t, dt, cmd, front) -> None:
        nav = self.nav; to = self._to_blocker()
        if not self.faced and to is not None and abs(wrap(to - self.yaw)) > math.radians(12) and self.see.front() > self.p.turn_front_m and t - self.t0 < 6.0:
            self._turn(wrap(to - self.yaw), t)
        else:
            self.faced = True; nav._walk(0.0, 0.0, 0.0)
        if t - self.t_check >= nav.p.map_check_s:
            self.t_check = t; h = nav.map_hash; nav.refresh()
            if nav.map_hash != h:
                r = nav.route()
                if r[0].ok:
                    self.trouble = Trouble(tuple(self.xy), t, "was blocked", self.yaw, rung=1); nav.avoid = []; self.felt = []; self.faces = 0
                    return None if self._leave(r, t, "way free again") else self._climb(t)
        if t - self.t_look >= self.p.relook_s:
            self._say(t, "looking again"); self.t_look = t; self.scan = None; self.faces = 0; self.felt = []; nav.avoid = []; self.state, self.t0 = "scanning", t; nav.mode = "looking again"
