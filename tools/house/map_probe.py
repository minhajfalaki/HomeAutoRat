"""What the navigation map makes of shapes this flat does not have (SPEC_HOUSE_STANDARD 6a): small made-up scenes, no robot, no simulation run.

    .venv/Scripts/python.exe tools/house/map_probe.py"""
import math, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from nav.grid import Boxes  # noqa: E402
from nav.navmap import NavMap, RobotFootprint  # noqa: E402
from nav.planner import plan  # noqa: E402
from sim.nav_bridge import geom_boxes  # noqa: E402

WALLS = [((3, -.05, .6), (3.1, .05, .6)), ((3, 2.05, .6), (3.1, .05, .6)), ((-.05, 1, .6), (.05, 1.1, .6)), ((6.05, 1, .6), (.05, 1.1, .6))]      # a corridor 6 x 2 m
FLOOR = ((3, 1, -.05), (3.2, 1.2, .05))
GEOM = lambda c, h, extra="": f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'


def nav(geoms, asset=""):
    m = mujoco.MjModel.from_xml_string(f'<mujoco><asset>{asset}</asset><worldbody>{"".join(GEOM(*w) for w in WALLS)}{geoms}</worldbody></mujoco>'); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    no = lambda *a: (np.zeros(0), np.zeros(0, bool), Boxes.empty())
    return NavMap(geom_boxes(m, d, range(m.ngeom)), no, [], RobotFootprint(half_full=0.24, half_noarm=0.18, height=0.8))


def route(nm):
    r = plan(nm.current()[1], (0.8, 1.0), (5.2, 1.0)); return f"route of {r.length:.2f} m" if r.ok else f"no route ({r.reason})"


def cells(nm, box):
    (x0, y0), (x1, y1) = box; iy, ix = np.mgrid[0:nm.spec.ny, 0:nm.spec.nx]; x, y = nm.spec.centre_of(iy, ix); k = (x > x0) & (x < x1) & (y > y0) & (y < y1); return float(nm.static_occ[k].sum() * nm.spec.res ** 2)


halves = GEOM((1.15, 1, -.05), (1.35, 1.2, .05)) + GEOM((4.85, 1, -.05), (1.35, 1.2, .05)); plain = GEOM(*FLOOR)
print("plain floor:                                   ", route(nav(plain)))
print("1 m of floor missing, wall to wall:            ", route(nav(halves)))
print("the same with stairs going down in it:         ", route(nav(halves + "".join(GEOM((2.6 + .2 * k, 1, -.17 * (k + 1) - .05), (.1, 1, .05)) for k in range(5)))))
print("stairs going up (5 steps of 17 cm):            ", route(nav(plain + "".join(GEOM((2.6 + .2 * k, 1, .085 * (k + 1)), (.1, 1, .085 * (k + 1))) for k in range(5)))))
print("floor behind an edge 10 cm lower:              ", route(nav(GEOM((1.4, 1, -.05), (1.6, 1.2, .05)) + GEOM((4.6, 1, -.15), (1.6, 1.2, .05)))))
a = math.radians(4); nm = nav(plain + GEOM((3, 1, .035 - .05 * math.cos(a)), (.5, 1, .05), f'euler="0 {-math.degrees(a)} 0"'))
print("a ramp 1 m long that rises 7 cm:               ", route(nm))
nm = nav(plain, ""); mesh = '<mesh name="p" vertex="0 0 0  1 0 0  0 1 0  0 0 1  1 0 1  0 1 1"/>'
nm = nav(plain + '<geom type="mesh" mesh="p" pos="3 0.6 0"/>', mesh); print(f"a triangular convex piece of 0.50 m2 covers      {cells(nm, ((1, .1), (5, 1.9))):.2f} m2 on the map")
nm = nav(plain + '<geom type="cylinder" size=".4 .3" pos="3 1 .3"/>'); print(f"a round table of 0.50 m2 covers                  {cells(nm, ((1, .1), (5, 1.9))):.2f} m2 on the map")
nm = nav(plain + GEOM((3, 1, .3), (.5, .05, .3), 'euler="0 0 30"')); print(f"a 30 deg wall piece of 0.10 m2 covers            {cells(nm, ((1, .1), (5, 1.9))):.2f} m2 on the map")
