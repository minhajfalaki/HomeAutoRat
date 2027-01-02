"""nav/recovery.py (SPEC_CHANGING_HOME 5e) in a toy house: two rooms, a hinged door between them and, in some tests, a second opening. A point robot follows walk()
exactly; new boxes are "seen" within 2 m, count as solid after 1 s and as changes after 3 s; a pushed door turns as far as the robot's front forces it to.

    .venv/Scripts/python.exe tests/test_recovery.py       (or pytest)
"""
import dataclasses
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.follower import FollowerParams
from nav.grid import Boxes
from nav.navigator import Navigator, NavParams
from nav.navmap import MapConfig, NavMap, RobotFootprint
from nav.planner import plan
from nav.recovery import Recovery, Sight
from nav.zones import PassageDoor
from sim.supervisor import Rules, Supervisor

F = FollowerParams(v_min=0.3, turn_wz_min=1.0, turn_wz_max=1.1, launch_v=0.4, v_near=0.3, v_push=0.35, v_back=0.35)
DT = 0.04
HINGE, WIDTH = np.array([3.0, 1.0]), 0.8


def boxes(rects):
    """(x0, y0, x1, y1) rectangles, 1 m high."""
    r = np.array(rects, float).reshape(-1, 4); n = len(r)
    return Boxes(np.c_[(r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2, np.full(n, 0.5)], np.tile(np.eye(3), (n, 1, 1)),
                 np.c_[(r[:, 2] - r[:, 0]) / 2, (r[:, 3] - r[:, 1]) / 2, np.full(n, 0.5)])


class World:
    """The door's hinge is at (3, 1), its closed leaf runs to (3, 1.8) and opens toward +x."""

    def __init__(self, q=math.pi / 2, second=False, jam=None, start=(1.0, 1.4, 0.0), believed=None):
        walls = [(0, 0, 6, .1), (0, 3.9, 6, 4), (0, 0, .1, 4), (5.9, 0, 6, 4), (2.95, 0, 3.05, 1.0)]
        walls += [(2.95, 1.8, 3.05, 2.8), (2.95, 3.6, 3.05, 4)] if second else [(2.95, 1.8, 3.05, 4)]
        self.q, self.jam, self.believed = q, jam, q if believed is None else believed; self.start = start
        self.x, self.y, self.yaw = start; self.t = 0.0; self.cmd = np.zeros(3); self.box = {}; self.first = {}; self.known = {}; self.touched = False
        door = PassageDoor("door_a", "hinge", HINGE, np.array([-1.0]), (0.0, math.pi / 2), [np.array([[2.98, 1.0], [3.02, 1.0], [3.02, 1.8], [2.98, 1.8]])])
        self.door = door
        self.map = NavMap(boxes(walls), self.parts, [door], RobotFootprint(0.222, 0.137, 0.78), MapConfig(), plane=0.0); self.map.set_obstacles(lambda: self.cells(1.0)); sp = self.map.spec
        self.gy, self.gx = np.mgrid[0:sp.ny, 0:sp.nx]; self.gx, self.gy = sp.centre_of(self.gy, self.gx)
        self.nav = Navigator(self.map, self, self.walk, params=NavParams(follower=F))
        see = Sight(marks=lambda: self.cells(0.0), changes=lambda: {i: NS(id=i, centre=self.box_c(k), outline=None, top=.3) for i, k in enumerate(self.known, 1) if self.age(k) >= 3},
                    change_cells=self.ids, part_cells=lambda: {"door_a": self.leaf_cells(self.believed)}, door_q=lambda n: self.believed)
        self.rec = Recovery(self.nav, see); self.sup = Supervisor(self.nav, Rules(), sigma=lambda: 0.01, recovery=self.rec)

    def parts(self, suppose=None):
        q = (suppose or {}).get("door_a", self.believed); c, s = math.cos(q), math.sin(q); u = np.array([s, c]); m = HINGE + u * WIDTH / 2
        return np.array([q]), np.array([True]), Boxes(np.array([[*m, 0.5]]), np.array([[[u[0], -u[1], 0], [u[1], u[0], 0], [0, 0, 1.0]]]), np.array([[WIDTH / 2, 0.02, 0.5]]))

    def leaf_cells(self, q):
        u = np.array([math.sin(q), math.cos(q)]); a = (self.gx - HINGE[0]) * u[0] + (self.gy - HINGE[1]) * u[1]; b = -(self.gx - HINGE[0]) * u[1] + (self.gy - HINGE[1]) * u[0]
        return (a > 0) & (a < WIDTH) & (np.abs(b) < 0.03)

    pose = lambda self: (self.x, self.y, self.yaw)
    walk = lambda self, *v: self.cmd.__setitem__(slice(None), v)
    age = lambda self, k: self.t - self.known[k]
    box_c = lambda self, k: ((k[0] + k[2]) / 2, (k[1] + k[3]) / 2)
    in_box = lambda self, k: (self.gx > k[0]) & (self.gx < k[2]) & (self.gy > k[1]) & (self.gy < k[3])

    def cells(self, age):
        m = np.zeros(self.map.spec.shape, bool)
        for k in self.known:
            if self.age(k) >= age:
                m |= self.in_box(k)
        return m

    def ids(self):
        m = np.zeros(self.map.spec.shape, int)
        for i, k in enumerate(self.known, 1):
            if self.age(k) >= 3:
                m[self.in_box(k)] = i
        return m

    def step(self):
        self.sup.update(self.t, DT, self.cmd); vx, vy, w = self.cmd; c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx, ny = self.x + DT * (c * vx - s * vy), self.y + DT * (s * vx + c * vy); front = nx + 0.13        # the door: its leaf gives way to the robot's front
        if self.rec.pushing and front > 3.0 and 1.0 < ny < 1.8 and nx < 3.0 + WIDTH:
            need = math.atan2(front - 3.0, ny - 1.0)
            if need > self.q:
                if self.jam is not None and need > self.jam:
                    nx, ny = self.x, self.y
                else:
                    self.q = min(need, math.pi / 2)
        self.x, self.y = nx, ny; self.yaw = (self.yaw + DT * w + math.pi) % (2 * math.pi) - math.pi; self.t += DT
        if math.hypot(self.x - 3, self.y - 1.4) < 2.0 and (self.x < 3 or self.q < 1):
            self.believed = self.q
        for k in self.box:
            if math.hypot(self.x - self.box_c(k)[0], self.y - self.box_c(k)[1]) < 2.0:
                self.known.setdefault(k, self.t)
            dx, dy = max(k[0] - self.x, self.x - k[2], 0), max(k[1] - self.y, self.y - k[3], 0); self.touched |= math.hypot(dx, dy) < 0.13
        for k in [k for k in self.known if k not in self.box]:
            del self.known[k]

    def run(self, goal, limit=90.0, until=("arrived", "unreachable", "blocked", "stuck", "fell"), each=None):
        self.sup.set_goal(*goal, None, t=self.t); t0 = self.t
        while self.t - t0 < limit and self.nav.status not in until:
            self.step(); each and each(self)
        return self.nav.status

    said = lambda self, what: any(what in s for _, s in self.rec.log)


GOAL = (5.0, 1.4)


def test_free_way_needs_no_recovery():
    w = World(); assert w.run(GOAL) == "arrived" and not w.rec.log


def test_goes_round_a_box_at_the_slow_speed():
    w = World(second=True); w.box = {(1.9, 1.25, 2.2, 1.55): 1}; v = []
    assert w.run((2.5, 3.2), each=lambda w: v.append((bool(len(w.rec._marks(1.0))) if hasattr(w.rec, "xy") else False, w.cmd[0]))) == "arrived"
    assert not w.touched and max(c for n, c in v[25:] if n) <= 0.4 and np.median([c for n, c in v if n and c > 0]) <= 0.31


def test_other_way_when_a_box_fills_the_door():
    w = World(second=True); w.box = {(2.8, 1.1, 3.2, 1.7): 1}
    assert w.run(GOAL) == "arrived" and not w.touched


def test_blocked_names_the_object_and_goes_on_when_it_is_gone():
    w = World(); w.box = {(2.7, 1.1, 3.1, 1.7): 1}
    assert w.run(GOAL) == "blocked" and w.nav.reason == "object #1" and w.nav.blocker["type"] == "object" and w.t < 30 and not w.touched
    assert w.said("step 2") and not w.said("pushing")
    for _ in range(int(25 / DT)):
        w.step()
    assert w.nav.status == "blocked" and sum("looking again" in s for _, s in w.rec.log) >= 2 and not w.touched
    w.box.clear(); t0 = w.t
    while w.nav.status != "arrived" and w.t - t0 < 60:
        w.step()
    assert w.nav.status == "arrived" and w.said("way free again")


def test_a_half_open_door_is_not_blamed_for_the_box_behind_it():
    """6e, the reference house: with the door as it stands there is a way, but for the box. It named the door and never saw that the box was gone."""
    at = (5.0, 1.4, math.pi); goal = (1.0, 1.4); w = World(q=0.9, start=at); assert w.run(goal) == "arrived"
    w = World(q=0.9, start=at); w.box = {(2.3, 1.1, 2.8, 1.9): 1}
    assert w.run(goal) == "blocked" and w.nav.blocker["type"] == "object", w.nav.reason
    w.box = {}
    for _ in range(int(25 / DT)):
        w.step()
        if w.nav.status == "arrived": break
    assert w.nav.status == "arrived"


def test_cancel_while_blocked():
    w = World(); w.box = {(2.7, 1.1, 3.1, 1.7): 1}; w.run(GOAL); w.nav.cancel()
    for _ in range(300):
        w.step()
    assert w.nav.status == "idle" and not w.cmd.any()


def test_pushes_a_door_that_swings_away():
    for q in (0.0, 0.6):
        w = World(q=q, believed=math.pi / 2)                    # it still thinks the door is open
        assert w.run(GOAL) == "arrived", (q, w.nav.status, w.rec.log)
        assert w.said("pushing door_a") and w.said("through door_a"), w.rec.log


def test_turns_to_the_door_before_it_walks_up_to_push():
    """5e, the closed toilet door: the robot stood 30 deg off its way with a wall 0.7 m ahead, and gave up without pushing."""
    w = World(q=0.0, start=(1.0, 1.4, math.radians(-30))); f = lambda: 0.6 if abs(w.yaw) > math.radians(20) else 3.0; w.sup.tof = w.rec.see.front = f
    assert w.run(GOAL) == "arrived", w.rec.log
    assert w.said("turning to the way") and w.said("step 4: pushing door_a") and not w.said("blocked"), w.rec.log


def test_does_not_push_past_a_goal_just_behind_the_door():
    w = World(q=0.0); assert w.run((3.45, 1.4)) == "arrived", w.rec.log
    assert w.said("at the goal behind door_a") and math.hypot(w.x - 3.45, w.y - 1.4) < 0.15, (w.x, w.y, w.rec.log)


def test_follows_a_pushed_door_until_it_has_left_it():
    """The toilet door: it swung on after the push, but was no longer followed; the robot kept clear of a leaf that was not there, took the real one for a new thing and could not get out."""
    w = World(q=0.0); seen = []; w.rec.see.watch = lambda s: seen.append(set(s))
    assert w.run((3.45, 1.4)) == "arrived" and seen[-1] == {"door_a"}, seen
    w.believed = math.pi / 2; assert w.run(GOAL) == "arrived" and seen[-1] == set(), (seen, w.rec.log)
    w = World(q=0.0); seen = []; w.rec.see.watch = lambda s: seen.append(set(s)); w.sup.set_goal(*GOAL, None, t=0.0)
    while not (w.rec.pushing and w.q > 0.3):
        w.step()
    w.sup.set_goal(3.45, 1.4, None, t=w.t); assert seen[-1] == {"door_a"} and not w.rec.pushing      # a new goal in the middle of the push


def test_steps_back_along_what_it_stands_beside():
    """The toilet door: a wall 0.2 m ahead, the open leaf 0.2 m to the left. It could not turn, did not dare to step back along the leaf, and stayed there."""
    w = World(start=(1.5, 2.0, 0.0)); w.sup.set_goal(*GOAL, None, t=0.0); w.t = 9.0
    for boxes, free in (((1.0, 2.2, 1.6, 2.3),), True), (((1.0, 2.2, 1.6, 2.3), (1.0, 2.12, 1.3, 2.2)), False), (((1.1, 1.9, 1.3, 2.1),), False), (((1.0, 2.2, 1.6, 2.3), (1.1, 1.7, 1.3, 1.85)), False):
        w.known = {b: 0.0 for b in boxes}; w.nav.refresh(); assert w.rec._behind_free(0.2) == free, boxes      # beside it; coming nearer; behind it; also something on the other side


def test_never_pushes_a_door_that_swings_toward_it():
    w = World(q=0.0, start=(5.0, 1.4, math.pi))
    assert w.run((1.0, 1.4)) == "blocked" and w.nav.reason == "door_a closed" and not w.said("pushing") and w.t < 30, (w.nav.reason, w.rec.log)


def test_gives_up_on_a_door_that_does_not_move():
    w = World(q=0.0, jam=0.0)
    assert w.run(GOAL) == "blocked" and w.said("push stopped") and w.nav.reason == "door_a closed", w.rec.log
    assert sum("step 4: pushing" in s for _, s in w.rec.log) == 1


def test_other_way_before_pushing():
    w = World(q=0.0, second=True); assert w.run(GOAL) == "arrived" and not w.said("pushing")


def test_turns_to_its_way_when_it_looks_at_a_door_frame():
    """5e, the attached toilet: after a turn too far the robot faces the frame beside the way, too close to walk off."""
    w = World(); f = lambda: 0.35 if abs(w.yaw) > math.radians(20) else 3.0; w.sup.tof = w.rec.see.front = f; done = []
    def twist(w):
        if not done and w.x > 1.8:
            w.yaw = math.radians(45); done.append(1)
    assert w.run(GOAL, each=twist) == "arrived" and done, w.rec.log
    assert w.said("turning to the way") and not w.said("blocked") and not w.said("step 2"), w.rec.log


def test_another_route_when_something_cannot_be_seen():
    """Only the safety stop sees what stands in the door (black, or glass): no mark, so the map keeps offering the same way. Step 3 takes the other one."""
    w = World(second=True); k = (2.9, 1.3, 3.1, 1.5); gx, gy = np.meshgrid(np.linspace(k[0], k[2], 9), np.linspace(k[1], k[3], 9))
    def f():
        a, b = gx - w.x, gy - w.y; near = np.abs(np.arctan2(b, a) - w.yaw) < math.radians(22); return float(np.hypot(a, b)[near].min()) - 0.05 if near.any() else 3.0
    w.sup.tof = w.rec.see.front = f; close = []
    assert w.run(GOAL, limit=150, each=lambda w: close.append(float(np.hypot(gx - w.x, gy - w.y).min()))) == "arrived", w.rec.log
    assert w.said("step 3: other route") and min(close) > 0.24, (min(close), w.rec.log)


def test_stopped_just_before_the_goal_is_arrived():
    """5e, the attached toilet: something stands right behind the goal, and the safety stop halts the robot 12 cm short of it."""
    w = World(); f = lambda: 3.0 if w.x < GOAL[0] - 0.13 else 0.3; w.sup.tof = w.rec.see.front = f
    assert w.run(GOAL) == "arrived" and math.hypot(w.x - GOAL[0], w.y - GOAL[1]) <= 0.15 and not w.said("step"), w.rec.log


def test_unreachable_is_said_at_once():
    w = World(); w.sup.set_goal(3.0, 0.5, None, t=0.0)
    assert w.nav.status == "unreachable" and w.x == 1.0


def test_a_brief_mark_is_waited_out():
    w = World(); k = (1.75, 1.2, 1.85, 1.6)
    def blink(w):
        if 0.5 < w.t < 1.1: w.box[k] = 1
        else: w.box.pop(k, None)
    assert w.run(GOAL, each=blink) == "arrived" and not w.said("step 2") and w.nav.replans <= 1, w.rec.log


def test_a_new_route_starts_straight():
    """5f, the toilet doorway: a plan from a place off the middle began with a step to the side, and the push-off swung the robot into the frame."""
    w = World(start=(2.6, 1.32, 0.0)); w.sup.set_goal(*GOAL, None, t=0.0); w.step(); r = w.rec; r.xy = np.array([w.x, w.y]); cm = w.map.current()[1]
    jog = dataclasses.replace(plan(cm, tuple(r.xy), GOAL, 0.3, 0.1), path=np.array([[2.6, 1.32], [2.6, 1.40], [3.0, 1.40], [5.0, 1.40]])); P = r._joined(jog, cm).path
    a = np.abs(np.degrees(np.arctan2(*np.diff(P[:6], axis=0).T[::-1]))); assert a.max() < 25 and np.allclose(P[0], r.xy) and np.allclose(P[-1], jog.path[-1]), P
    r.xy = np.array([2.6, 0.75]); away = dataclasses.replace(jog, path=np.array([[2.6, 0.75], [2.6, 0.95], [3.3, 0.95], [5.0, 1.40]]))
    x, _ = cm.spec.centre_of(*np.indices(cm.dist.shape)); tight = dataclasses.replace(cm, blocked=np.ones_like(cm.blocked), dist=np.where(x > 2.65, 0.0, 1.0))
    assert r._joined(away, tight) is away                                        # the line comes nearer to something than the robot stands: left alone


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n, flush=True)
