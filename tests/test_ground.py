"""nav/ground.py (SPEC_HOUSE_STANDARD 6c): no route crosses a hole, a lower floor, a high ledge or a flight of stairs, and none comes nearer to an edge than the robot's full width plus the margin.

    .venv/Scripts/python.exe tests/test_ground.py       (or pytest)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.grid import Boxes, GridSpec
from nav.ground import Marks, _convex, _wide
from nav.navigator import Navigator
from nav.navmap import MapConfig, NavMap, RobotFootprint
from nav.planner import plan
from nav.recovery import Recovery, Sight
from nav.steps import square
from nav.zones import PassageDoor
from sim.nav_bridge import floor_pieces, house_marks

R = RobotFootprint(0.222, 0.137, 0.785)
KEEP = R.r_full + 0.10                          # what a route keeps from an edge
W, D = 6.0, 4.0
WALLS = [(-.1, 6.1, -.1, 0, 0, 1.2), (-.1, 6.1, 4, 4.1, 0, 1.2), (-.1, 0, 0, 4, 0, 1.2), (6, 6.1, 0, 4, 0, 1.2)]


def floor(x0, x1, y0, y1, z=0.0):
    """The room's floor without a rectangle."""
    return [(*r, z - .1, z) for r in ((0, W, 0, y0), (0, W, y1, D), (0, x0, y0, y1), (x1, W, y0, y1)) if r[1] - r[0] > 1e-6 and r[3] - r[2] > 1e-6]


def boxes(L):
    a = np.array(L, float).reshape(-1, 6)
    return Boxes(np.c_[(a[:, 0] + a[:, 1]) / 2, (a[:, 2] + a[:, 3]) / 2, (a[:, 4] + a[:, 5]) / 2], np.tile(np.eye(3), (len(a), 1, 1)), np.c_[a[:, 1] - a[:, 0], a[:, 3] - a[:, 2], a[:, 5] - a[:, 4]] / 2)


def world(shapes, doors=(), parts=None, **more):
    none = lambda suppose=None: (np.zeros(0), np.zeros(0, bool), Boxes.empty())
    return NavMap(boxes(WALLS + shapes), parts or none, list(doors), R, MapConfig(), **more)


def routes(nm, a, b):
    """Planned on both maps, with the straight pieces over steps."""
    out = []
    for contact in (False, True):
        cm = nm.current(contact=contact)[1]; r = plan(cm, a, b); out.append(square(nm, cm, r) if r.ok else r)
    return out


def near(path, x0, x1, y0, y1):
    p = np.vstack([a + (b - a) * np.linspace(0, 1, 12)[:, None] for a, b in zip(path[:-1], path[1:])])
    return float(np.hypot(np.maximum(np.maximum(x0 - p[:, 0], p[:, 0] - x1), 0), np.maximum(np.maximum(y0 - p[:, 1], p[:, 1] - y1), 0)).min())


HOLE = (2.4, 3.6, 1.2, 2.4)
A, B = (0.8, 1.8), (5.2, 1.8)


def test_a_route_goes_round_a_hole():
    nm = world(floor(*HOLE))
    for r in routes(nm, A, B):
        assert r.ok and near(r.path, *HOLE) > KEEP - 0.03, (r.reason, near(r.path, *HOLE))
    for r in routes(nm, A, (3.0, 1.8)): assert not r.ok                                   # nor does one end in it
    rng = np.random.default_rng(0); n = 0
    for _ in range(60):                                                                    # from anywhere to anywhere
        for r in routes(nm, rng.uniform(.4, 3.6, 2) * [1.45, 1], rng.uniform(.4, 3.6, 2) * [1.45, 1]):
            if r.ok: n += 1; assert near(r.path[1:-1] if len(r.path) > 3 else r.path, *HOLE) > 0.05, r.path
    assert n > 40, n


def test_no_way_across_a_trench():
    for r in routes(world(floor(2.6, 3.4, 0, D)), A, B): assert not r.ok and r.reason == "no_path"
    for r in routes(world(floor(2.95, 3.05, 0, D)), A, B): assert not r.ok                 # 10 cm wide is enough for a foot


def test_a_crack_in_the_floor_is_no_drop():
    for r in routes(world(floor(2.98, 3.02, 0, D)), A, B): assert r.ok


def test_no_floor_at_all_is_no_go():
    for r in routes(world([]), A, B): assert not r.ok
    for r in routes(world([], plane=0.0), A, B): assert r.ok


def test_stairs_down():
    F = (2.0, 4.6, 0.0, 0.9); S = floor(*F) + [(2 + .26 * k, 2.26 + .26 * k, 0, .9, -.18 * (k + 1) - .1, -.18 * (k + 1)) for k in range(10)]
    for marks in (Marks(), Marks(stairs=[[(2, 0), (4.6, 0), (4.6, .9), (2, .9)]])):          # the shapes are enough, and so are both together
        for r in routes(world(S, marks=marks), (1.2, 0.5), (5.3, 0.5)): assert r.ok and near(r.path, *F) > KEEP - 0.03
        for r in routes(world(S, marks=marks), (1.2, 0.5), (2.5, 0.45)): assert not r.ok


def test_stairs_up_and_a_landing():
    F, L = (1.0, 2.82, 0.0, 0.9), (2.82, 3.72, 0.0, 0.9); S = floor(0, 0, 0, 0) + [(1 + .26 * k, 1.26 + .26 * k, 0, .9, 0, .18 * (k + 1)) for k in range(7)] + [(*L, 1.29, 1.44)]
    house = dict(start=dict(storey="g"), storeys=[dict(name="g", floor_z=0)], stairs=[{"from": "g", "to": "l", "outline": [(1, 0), (2.82, 0), (2.82, .9), (1, .9)]}, {"from": "u", "to": "attic", "outline": [(4, 2), (5, 2), (5, 3), (4, 3)]}],
                 landings=[dict(name="l", z=1.44, outline=[(2.82, 0), (3.72, 0), (3.72, .9), (2.82, .9)]), dict(name="level", z=0.0, outline=[(0, 0), (1, 0), (1, .9), (0, .9)])])
    nm = world(S, marks=house_marks(house, R.step))
    for r in routes(nm, (0.6, 2.0), (4.6, 0.6)): assert r.ok and min(near(r.path, *F), near(r.path, *L)) > R.r_full - 0.03
    for g in ((1.6, .45), (3.3, .45)):                                                       # on the flight; under the landing
        for r in routes(nm, (0.6, 2.0), g): assert not r.ok, g
    for g in ((0.45, 0.45), (4.5, 2.5)):                                                     # a landing level with the floor is floor; a flight that starts on another storey is overhead
        for r in routes(nm, (0.6, 2.0), g): assert r.ok and r.goal_snapped == 0, g


def test_marked_stairs_and_edges_count_where_the_shapes_show_nothing():
    flat = floor(0, 0, 0, 0); turned = [(2, 0), (4, 0), (4, 2), (3, 2), (3, 1), (2, 1)]
    nm = world(flat, marks=Marks(stairs=[turned]))
    for r in routes(nm, (1.2, 0.5), (5, 0.5)): assert r.ok and near(r.path, 3, 4, 0, 2) > R.r_full - 0.03
    assert plan(nm.current()[1], (1.2, 2), (2.4, 1.6)).ok                                   # the inner corner of a flight that turns is free
    for r in routes(world(flat, marks=Marks(edges=[[(3, 0), (3, 4)]])), A, B): assert not r.ok


def test_ledges():
    side = lambda z: [(0, 3, 0, D, -.1, 0), (3, W, 0, D, z - .1, z)]
    for z in (0.02, 0.026, -0.02, -0.026): assert all(r.ok for r in routes(world(side(z)), A, B)), z       # steps it crosses
    for z in (0.035, -0.035, -0.1, -0.25, -0.5, -3.0): assert not any(r.ok for r in routes(world(side(z)), A, B) + routes(world(side(z)), B, A)), z


def test_a_wall_or_railing_needs_no_margin_but_a_kerb_does():
    room = [(0, W, 0, 2.0, -.1, 0)]; low = lambda nm: min(nm.spec.centre_of(*np.nonzero(~nm.current()[1].blocked & (nm.current()[1].comp == nm.current()[1].comp[nm.spec.cell_of(1, 1)])))[1].max(), 9)
    wall, rail, kerb, none = (low(world(room + k)) for k in ([(0, W, 2, 2.1, 0, 1.2)], [(0, W, 2, 2.04, .4, .45), (0, W, 2, 2.04, .8, .84)], [(0, W, 2, 2.1, 0, .1)], []))
    assert abs(wall - (2 - R.r_full)) < .03 and abs(rail - wall) < .03 and kerb < 2.1 - KEEP + .03 and abs(none - (2 - KEEP)) < .03, (wall, rail, kerb, none)


def test_doorways_do_not_narrow_the_margin():
    """A door zone lets the arms touch the frame on the contact map; at an edge the full margin stays."""
    d = PassageDoor("door_a", "hinge", np.array([3.0, 1.0]), np.array([-1.0]), (0.0, math.pi / 2), [np.array([[2.98, 1.0], [3.02, 1.0], [3.02, 1.8], [2.98, 1.8]])])
    nm = world(floor(3.5, 4.6, 0.8, 2.0) + [(2.95, 3.05, 0, 1.0, 0, 1.2), (2.95, 3.05, 1.8, 4, 0, 1.2)], doors=[d]); cm = nm.current(contact=True)[1]
    y, x = np.nonzero(~cm.blocked); X, Y = cm.spec.centre_of(y, x); assert np.hypot(np.maximum(np.maximum(3.5 - X, X - 4.6), 0), np.maximum(np.maximum(0.8 - Y, Y - 2.0), 0)).min() > KEEP - 0.03


def test_the_slanting_edge_of_a_convex_piece():
    P = [(0, 0), (6, 0), (6, 1), (3, 4), (0, 4)]; v = " ".join(f"{x} {y} {z}" for x, y in P for z in (-.1, 0))
    m = mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="p" vertex="{v}"/></asset><worldbody><geom type="mesh" mesh="p"/></worldbody></mujoco>'); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    nm = world([], floor=floor_pieces(m, d, [0], .05)); cm = nm.current()[1]; y, x = np.nonzero(~cm.blocked & (cm.comp == cm.comp[nm.spec.cell_of(1, 1)])); X, Y = nm.spec.centre_of(y, x)
    assert abs(((7 - X - Y) / math.sqrt(2)).min() - KEEP) < 0.04


def test_blind_moves_keep_off_the_edge():
    """Backing off and pushing a door are not planned routes. Neither goes towards a hole."""
    hinge, leaf = np.array([3.0, 1.0]), [np.array([[2.98, 1.0], [3.02, 1.0], [3.02, 1.8], [2.98, 1.8]])]
    d = PassageDoor("door_a", "hinge", hinge, np.array([-1.0]), (0.0, math.pi / 2), leaf); part = lambda s=None: (np.zeros(1), np.ones(1, bool), boxes([(2.98, 3.02, 1.0, 1.8, 0, 1)]))
    def rec(hole, at):
        nm = world(floor(*hole) + [(2.95, 3.05, 0, 1.0, 0, 1.2), (2.95, 3.05, 1.8, 4, 0, 1.2)], doors=[d], parts=part); none = lambda: np.zeros(nm.spec.shape, bool)
        nav = Navigator(nm, NS(pose=lambda: at), lambda *v: None); nav.refresh(); nav.goal = (5.0, 1.4, None); r = Recovery(nav, Sight(marks=none, changes=dict, change_cells=lambda: np.zeros(nm.spec.shape, int), part_cells=dict, door_q=lambda n: 0.0)); r.xy, r.yaw = np.array(at[:2]), at[2]; return nm, r
    _, r = rec((0.6, 1.2, 1.0, 2.0), (1.6, 1.4, 0.0)); assert not r._behind_free(0.3)
    _, r = rec((0.6, 1.2, 1.0, 2.0), (2.1, 1.4, 0.0)); assert r._behind_free(0.3)
    _, r = rec((5.0, 5.6, 3.0, 3.6), (2.0, 1.4, 0.0)); z = r.nav.map.zones[0]; push = dict(door=d, n=np.array([1.0, 0.0]), zone=z, blocker=dict(type="door", name="door_a", id="door_a", along=0, at=[3, 1.4])); assert r._start_push(push, 0.0)
    _, r = rec((3.6, 4.4, 1.0, 1.9), (2.0, 1.4, 0.0)); assert not r._start_push(push, 0.0)   # cellar stairs right behind the door


def test_helpers():
    g = np.zeros((20, 20), bool); g[:, 5:7] = True; g[:, 12:15] = True; w = _wide(g, 1); assert not w[:, 5:7].any() and w[:, 12:15].all()
    area = lambda P: abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(P, [*P[1:], P[0]]))) / 2
    for o, n in (([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], 3.0), ([(0, 0), (0, 1), (1, 1), (1, 0)], 1.0), ([(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)], 2.0)): assert abs(sum(area(t) for t in _convex(o)) - n) < 1e-9, o


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n, flush=True)
