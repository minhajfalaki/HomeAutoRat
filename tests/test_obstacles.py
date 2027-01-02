"""perception/obstacles.py (SPEC_CHANGING_HOME 5d): a box on a flat floor in front of a wall, seen by a noise-free or noisy depth camera.

    .venv/Scripts/python.exe tests/test_obstacles.py       (or pytest)
"""
import ast
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.grid import GridSpec
from perception.doors import DoorLayer, DoorModel
from perception.obstacles import ObstacleLayer

K = np.array([[425.0, 0, 424], [0, 425.0, 240], [0, 0, 1]]); SHAPE = (480, 848)
A = math.radians(20); R_WC = np.array([[0.0, -math.sin(A), math.cos(A)], [-1, 0, 0], [0, -math.cos(A), -math.sin(A)]])      # along +x, 20 deg down
CAM = np.array([0.0, 0.0, 0.8]); SPEC = GridSpec(-3.0, -3.0, 0.025, 320, 240)
_v, _u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
RAYS = np.stack([(_u - K[0, 2]) / K[0, 0], (_v - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1).reshape(-1, 3) @ R_WC.T
yy, xx = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(-1, 3.5, 0.02)); wy, wz = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(0, 2, 0.02))
HOUSE = np.concatenate([np.stack([xx.ravel(), yy.ravel(), 0 * xx.ravel()], 1), np.stack([np.full(wy.size, 3.5), wy.ravel(), wz.ravel()], 1)])


def layer(doors=None, **kw):
    from perception.obstacles import ObstacleParams
    L = ObstacleLayer(SPEC, np.zeros(SPEC.shape), 0.9, doors, ObstacleParams(**kw)); L.set_static(HOUSE); return L


def hit(lo, hi, o):
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (np.array(lo) - o) / RAYS, (np.array(hi) - o) / RAYS
    n, f = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
    return np.where((f >= n) & (n > 0), n, np.inf)


def image(boxes=(), o=CAM, rng=None):
    with np.errstate(divide="ignore"):
        z = np.minimum(np.where(RAYS[:, 2] < 0, -o[2] / RAYS[:, 2], np.inf), (3.5 - o[0]) / RAYS[:, 0])
    for lo, hi in boxes:
        z = np.minimum(z, hit(lo, hi, o))
    if rng is not None:
        z = z + rng.normal(0, 0.004, z.shape) * z * z
    return np.where(z < 9, z, 0).reshape(SHAPE).astype(np.float32)


def cube(x, y, s):
    return ((x - s / 2, y - s / 2, 0.0), (x + s / 2, y + s / 2, s))


def near(L, x, y, r):
    iy, ix = np.nonzero(L.occupied()); cx, cy = SPEC.centre_of(iy, ix); return int((np.maximum(abs(cx - x), abs(cy - y)) < r).sum()), len(ix)


def look(L, n, boxes=(), t0=0.0, o=CAM, noise=True):
    rng = np.random.default_rng(0) if noise else None
    for i in range(n):
        L.update(t0 + 0.2 * i, image(boxes, o, rng), K, R_WC, o)
    return t0 + 0.2 * n


def test_empty_house_gives_nothing():
    L = layer(); look(L, 25); assert not L.occupied().any() and not L.changes


def test_boxes_from_10_cm_are_found_in_two_frames():
    for s in (0.10, 0.20, 0.40):
        L = layer(); look(L, 1, [cube(1.5, 0.2, s)]); assert near(L, 1.5, 0.2, s / 2 + 0.1)[0] == 0          # one frame is not enough (spec)
        look(L, 1, [cube(1.5, 0.2, s)], 0.2); a, b = near(L, 1.5, 0.2, s / 2 + 0.1); assert a > 0 and a == b, (s, a, b)


def test_a_box_becomes_a_change_after_3_s_and_goes_only_when_seen_through():
    B = [cube(1.5, 0.0, 0.2)]; L = layer(); t = look(L, 14, B); assert not L.changes
    t = look(L, 6, B, t); assert len(L.changes) == 1; c = next(iter(L.changes.values())); assert abs(c.centre[0] - 1.45) < 0.1 and abs(c.top - 0.2) < 0.05 and c.t_first < 0.5
    far = CAM + [-2.5, 0, 0]; t = look(L, 5, B, t, far); assert len(L.changes) == 1                              # out of the window and out of range: kept
    t = look(L, 5, [*B, ((0.8, -1, 0), (0.85, 1, 1.5))], t); assert 1 in L.changes                                # hidden behind a board: kept
    t = look(L, 12, [], t); assert 1 not in L.changes                                                             # looked through: gone


def test_the_hidden_rest_of_a_removed_box_goes_with_it():
    """A corner hides a third of the place where a box stood (5e, the blocked doorway): when the rest is seen to be gone, so is that third."""
    B = [cube(1.5, 0.0, 0.4)]; L = layer(); t = look(L, 22, B); assert 1 in L.changes
    post = ((0.8, -1.0, 0), (0.85, -0.035, 1.5))                                                                  # hides the box where y < -0.07
    keep = look(L, 22, [*B, post], t); assert 1 in L.changes                                                      # hidden in part, but there: kept
    t = look(L, 8, [post], keep); assert L.changes and L.changes[1].cells < 0.5 * L.changes[1].most, "the post must hide some of it"
    look(L, 14, [post], t); assert 1 not in L.changes and not (L.cid == 1).any()          # (the post is a change of its own)


def test_marks_at_its_edge_go_with_a_removed_box():
    """6e, the reference house: marks from the first look that never became part of the box stayed behind a door's edge for ever and kept the way shut."""
    B = [cube(1.5, 0.0, 0.4)]; L = layer(); t = look(L, 22, B); post = ((0.8, -1.0, 0), (0.85, -0.035, 1.5)); c = np.argwhere(L.cid == 1); edge = tuple(c[c[:, 0].argmin()] - [1, 0]); far = tuple(edge - np.array([12, 0]))
    for i in (edge, far): L.L[i], L.n[i], L.t0[i], L.t_hit[i], L.zm[i] = 2.0, 3, 0.0, 0.5, 0.2
    look(L, 22, [post], t); assert 1 not in L.changes and L.n[edge] == 0 and L.n[far] == 3


def test_a_low_box_seen_over_is_not_cleared():
    """The camera looks over a 10 cm box at the floor behind it: that is not 'through'."""
    B = [cube(1.2, 0.0, 0.1)]; L = layer(); look(L, 40, B); assert near(L, 1.2, 0, 0.15)[0] > 3 and L.changes


def test_live_cells_are_forgotten_outside_the_window():
    L = layer(); look(L, 3, [cube(1.5, 0.0, 0.2)]); assert L.occupied().any()
    L.update(1.0, np.zeros(SHAPE, np.float32), K, R_WC, CAM + [-1.5, 0, 0]); assert not L.occupied().any()


def test_a_door_leaf_is_no_obstacle_where_it_is_believed():
    leaf = DoorModel("leaf", "hinge", np.array([1.5, 0.4, 0.0]), np.array([0.0, 0, 1]), (-2.0, 0.0), np.array([[1.5, 0.0, 0.5]]), np.eye(3)[None], np.array([[0.02, 0.4, 0.5]]), q_init=0.0)
    D = DoorLayer([leaf], HOUSE); B = [((1.48, -0.4, 0), (1.52, 0.4, 1.0))]
    L = layer(D); look(L, 5, B); assert not L.occupied().any()
    D.tell("leaf", -1.5); L.reset(); t = look(L, 3, B); assert L.occupied().any()                     # seen before the door layer has caught up: marks ...
    D.tell("leaf", 0.0); look(L, 4, B, t); assert not L.occupied().any()                              # ... that go once it has, however few frames they had


def test_loose_stereo_streaks_are_ignored():
    z = image(); z[:200] = 0; z[::12, :] = np.where(z[::12, :] == 0, 1.2, z[::12, :]); L = layer()
    for i in range(10):
        L.update(0.2 * i, z, K, R_WC, CAM)
    assert not L.occupied().any()


def test_no_simulator():
    tree = ast.parse((ROOT / "perception/obstacles.py").read_text(encoding="utf-8")); mods = set()
    for n in ast.walk(tree):
        mods |= {a.name.split(".")[0] for a in n.names} if isinstance(n, ast.Import) else {n.module.split(".")[0]} if isinstance(n, ast.ImportFrom) else set()
    assert mods <= {"__future__", "dataclasses", "math", "cv2", "numpy"}, mods


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("ok  ", n)
            except AssertionError as e:
                bad += 1; print("FAIL", n, e)
    sys.exit(1 if bad else 0)
