"""nav/steps.py and the follower's straight pieces (SPEC_CHANGING_HOME 5f): floor steps are crossed squarely, on a toy map.

    .venv/Scripts/python.exe tests/test_steps.py       (or pytest)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.follower import FollowerParams, PurePursuit, wrap
from nav.grid import Boxes
from nav.navmap import MapConfig, NavMap, RobotFootprint
from nav.planner import plan
from nav.steps import square


def world(new=(), sill=True, wide=0.07):
    """Two rooms, 6 x 5 m, with a 1.4 m wide opening between them at y = 2.5 (x 2.3-3.7) and a 26 mm sill in it."""
    walls = [(0, 0, 6, .1), (0, 4.9, 6, 5), (0, 0, .1, 5), (5.9, 0, 6, 5), (0, 2.45, 2.3, 2.55), (3.7, 2.45, 6, 2.55)]
    r = [(*w, 1.0) for w in walls] + ([(2.3, 2.5 - wide, 3.7, 2.5 + wide, 0.026)] if sill else [])
    r = np.array(r, float); n = len(r); B = Boxes(np.c_[(r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2, r[:, 4] / 2], np.tile(np.eye(3), (n, 1, 1)), np.c_[(r[:, 2] - r[:, 0]) / 2, (r[:, 3] - r[:, 1]) / 2, r[:, 4] / 2])
    none = Boxes(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3))); m = NavMap(B, lambda suppose=None: (np.zeros(0), np.zeros(0, bool), none), [], RobotFootprint(0.30, 0.137, 0.78), MapConfig(), plane=0.0)
    if new:
        y, x = np.mgrid[0:m.spec.ny, 0:m.spec.nx]; X, Y = m.spec.centre_of(y, x); c = np.zeros(m.spec.shape, bool)
        for a, b, cc, d in new:
            c |= (X > a) & (X < cc) & (Y > b) & (Y < d)
        m.set_obstacles(lambda: c)
    return m


def route(m, a, b):
    cm = m.current()[1]; r = plan(cm, a, b); assert r.ok, r.reason
    return cm, r, square(m, cm, r)


def test_a_slanting_route_crosses_squarely():
    for a, b in (((0.8, 3.0), (5.2, 2.0)), ((5.2, 1.2), (0.6, 3.6)), ((1.0, 2.0), (1.0, 3.2))):
        m = world(); cm, r, s = route(m, a, b); assert len(s.lines) == 1, s.lines
        (p, q), = s.lines; u = (q - p) / np.hypot(*(q - p)); assert abs(u[0]) < 0.02 and u[1] * (b[1] - a[1]) > 0 and np.hypot(*(q - p)) > 0.55, (p, q)
        iy, ix = cm.spec.cell_of(s.path[:, 0], s.path[:, 1]); assert not cm.blocked[iy, ix].any() and np.allclose(s.path[0], a) and np.allclose(s.path[-1], b)


def test_a_wide_sill_is_crossed_squarely_too():
    """6e, the terrace of the reference house: a 24 cm sill got no straight piece at all, the robot crossed it in a bend and fell."""
    for wide in (0.10, 0.12, 0.14):
        m = world(wide=wide); _, r, s = route(m, (1.9, 1.0), (3.0, 4.2)); assert len(s.lines) == 1, wide
        (p, q), = s.lines; assert abs(p[0] - q[0]) < 0.02 and p[1] < 2.5 - wide - 0.2 and q[1] > 2.5 + wide + 0.2, (wide, p, q)


def test_the_landing_is_kept_clear():
    m = world(new=[(3.0, 1.75, 3.6, 2.05)]); _, r, s = route(m, (3.2, 4.0), (3.2, 0.8)); (p, q), = s.lines; assert q[0] < 2.75 and q[1] < 2.25, (p, q)         # beside the box, not at it


def test_no_step_no_change():
    m = world(sill=False); _, r, s = route(m, (0.8, 3.0), (5.2, 2.0)); assert s is r and not s.lines


def test_near_a_step_only_a_piece_already_begun_is_kept():
    m = world(); cm, r, s = route(m, (3.0, 2.2), (5.0, 4.0)); assert s is r                                                   # from a stand: as planned
    k = square(m, cm, r, on=np.array([3.0, 3.0])); (p, q), = k.lines; assert np.allclose(p, (3.0, 2.2)) and np.allclose(q, (3.0, 3.0)) and np.allclose(k.path[-1], (5.0, 4.0))


def test_close_to_the_wall_but_far_along_it_is_not_at_the_step():
    m = world(); _, r, s = route(m, (5.2, 2.15), (4.5, 4.0)); assert len(s.lines) == 1, s.lines


def test_the_follower_lines_up_first_and_never_turns_on_the_step():
    m = world(); rng = np.random.default_rng(0)
    for a, b in (((0.8, 3.0), (5.2, 2.0)), ((4.9, 3.2), (4.9, 1.8)), ((1.0, 1.9), (3.4, 4.2))):
        _, r, s = route(m, a, b); f = PurePursuit(s.path, 0.0, FollowerParams(v_min=0.3, turn_wz_min=1.0, turn_wz_max=1.1), fast=m.near_step(s.path), lines=s.lines); x, y = a; h = rng.uniform(-3, 3); worst = 0.0; turned = False
        for _ in range(2500):
            v = f.update(x, y, h, 0.04); on = abs(y - 2.5) < 0.2
            if on:
                worst = max(worst, abs(wrap(h - math.copysign(math.pi / 2, b[1] - a[1])))); turned |= f.phase == "turn" or v[0] < 0.38
            x += 0.04 * (math.cos(h) * v[0] - math.sin(h) * v[1]); y += 0.04 * (math.sin(h) * v[0] + math.cos(h) * v[1]); h = wrap(h + 0.04 * v[2])
            if f.phase == "done":
                break
        assert f.phase == "done" and not turned and worst < math.radians(12), (a, b, f.phase, turned, math.degrees(worst))


def test_no_room_to_roll_on_no_square_crossing():
    m = world(new=[(2.2, 1.45, 3.8, 1.75)]); _, r, s = route(m, (3.0, 4.0), (0.8, 0.8)); assert s is r                       # a wide thing right behind the sill: the route stays as planned


def test_after_the_piece_it_slows_down_before_it_turns():
    p = FollowerParams(v_min=0.3, turn_wz_min=1.0, turn_wz_max=1.1); path = np.array([[0, y] for y in np.arange(0, 1.01, 0.1)] + [[x, 1.0] for x in np.arange(0.1, 1.51, 0.1)]); f = PurePursuit(path, 0.0, p, lines=[(path[0], path[10])])
    x = y = 0.0; h = math.pi / 2; t = 0.0; end = turn = None
    for _ in range(1000):
        v = f.update(x, y, h, 0.04); t += 0.04; x += 0.04 * (math.cos(h) * v[0] - math.sin(h) * v[1]); y += 0.04 * (math.sin(h) * v[0] + math.cos(h) * v[1]); h = wrap(h + 0.04 * v[2])
        if end is None and f.phase == "turn":
            end = t
        if end is not None and turn is None and abs(v[2]) > 0.3:
            turn = t
        if f.phase == "done":
            break
    assert f.phase == "done" and turn - end >= p.line_settle - 0.05, (f.phase, end, turn)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n, flush=True)
