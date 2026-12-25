"""Doorway zones (decision 45): where the robot may pass a door with the smaller, arms-excluded inflation.

A zone belongs to one passage door (a hinged or sliding door the robot can walk through; which joints these are comes from
the manifest, see sim/nav_bridge.py). It covers
  - the opening: the closed leaf's footprint, widened across the wall to the wall's measured thickness, and
  - for a hinge, the leaf's sweep about its pivot over the whole joint range (for a slide, its travel),
dilated by the full inflation radius: every robot-centre position from which the full-width robot could touch the door, its
frame or its leaf. Outside that set the spec's inflation already keeps the arms clear of them, so the two rules meet without a
gap. Built from geometry only; no names or coordinates.

A tight passage (decision 61) is a zone given by the house data instead: an axis-aligned box where the robot's centre may use
the doorway rules (smaller inflation, arm contact allowed) to get through a gap narrower than the arm span. No dilation: the box
is the set of centre positions. The house data, not this package, says where they are.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from nav.costmap import distance_field
from nav.grid import GridSpec, convex_hull, rasterise_polygons

WALL_HALF_CAP = 0.3        # sanity cap on the measured half wall thickness (a 0.6 m wall)
JAMB_PROBES = 7            # wall-thickness probes, one cell apart, going into the wall
JAMB_SEARCH = 0.2          # how far beyond the closed leaf's end the jamb is looked for


@dataclasses.dataclass
class PassageDoor:
    name: str                       # for reports only
    kind: str                       # "hinge" or "slide"
    pivot: np.ndarray               # (2,) hinge line / slide origin, world xy
    axis: np.ndarray                # hinge: [sign of rotation about +z]; slide: (2,) unit travel direction for +q
    q_range: tuple[float, float]
    leaf_closed: list[np.ndarray]   # footprint polygons of the moving part at q = 0 (closed), world xy
    q_now: float = 0.0

    def leaf_at(self, q: float) -> list[np.ndarray]:
        if self.kind == "hinge":
            a = float(self.axis[0]) * q; c, s = np.cos(a), np.sin(a); R = np.array([[c, -s], [s, c]])
            return [(P - self.pivot) @ R.T + self.pivot for P in self.leaf_closed]
        return [P + np.asarray(self.axis) * q for P in self.leaf_closed]

    def sweep(self, step_rad: float = np.radians(3), step_m: float = 0.04) -> list[np.ndarray]:
        lo, hi = self.q_range
        n = int(np.ceil((hi - lo) / (step_rad if self.kind == "hinge" else step_m))) + 1
        out = []
        qs = np.linspace(lo, hi, max(n, 2))
        for q0, q1 in zip(qs[:-1], qs[1:]):           # hull of consecutive poses: no gaps between samples
            for A, B in zip(self.leaf_at(q0), self.leaf_at(q1)):
                out.append(convex_hull(np.vstack([A, B])))
        return out


@dataclasses.dataclass
class TightPassage:
    name: str
    bbox: tuple[float, float, float, float]     # x0, y0, x1, y1 (world, metres)


@dataclasses.dataclass
class ZoneInfo:
    name: str
    centre: np.ndarray       # middle of the opening
    along: np.ndarray        # unit vector along the door line
    normal: np.ndarray       # unit vector through the opening
    opening_m: float
    wall_half_m: float
    cells: int = 0


def _opening(door: PassageDoor):
    P = np.vstack(door.leaf_closed)
    c = P.mean(0); C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C); u = V[:, int(np.argmax(w))]; n = np.array([-u[1], u[0]])
    a = (P - c) @ u; b = (P - c) @ n
    return c, u, n, (a.min(), a.max()), (b.min(), b.max())


def _run(spec: GridSpec, occ: np.ndarray, p: np.ndarray, v: np.ndarray, cap: float) -> float | None:
    """Length of the occupied run from p along v (None if p itself is free)."""
    s = 0.0; run = None
    while s <= cap:
        q = p + v * s
        iy, ix = spec.cell_of(q[0], q[1])
        if not spec.inside(iy, ix) or not occ[iy, ix]:
            break
        run = s; s += spec.res / 2
    return run


def _wall_half(spec: GridSpec, static_occ: np.ndarray, end: np.ndarray, u_out: np.ndarray, n: np.ndarray) -> float | None:
    """Half thickness of the wall at one end of the opening. The jamb is the first static cell found going outward along the door
    line (Step 1 carves the static boxes a few cm round a leaf's sweep). The wall's extent across the door line is measured at a
    few points into the wall and the smallest is kept, so a perpendicular wall meeting the jamb does not count. None if no jamb."""
    s = 0.0; jamb = None
    while s <= JAMB_SEARCH:
        q = end + u_out * s; iy, ix = spec.cell_of(q[0], q[1])
        if spec.inside(iy, ix) and static_occ[iy, ix]:
            jamb = s; break
        s += spec.res / 2
    if jamb is None:
        return None
    per_point = []
    for k in range(JAMB_PROBES):
        p = end + u_out * (jamb + k * spec.res)
        runs = [_run(spec, static_occ, p, sg * n, WALL_HALF_CAP) for sg in (1, -1)]
        if all(r is not None for r in runs):
            per_point.append(max(runs))
    return min(per_point) if per_point else None


def build_zones(spec: GridSpec, static_occ: np.ndarray, doors: list[PassageDoor], dilate: float,
                passages: list[TightPassage] = ()):
    """(int label grid, [ZoneInfo]); label k+1 for doors[k], then len(doors)+j+1 for passages[j]; where zones overlap, the
    first one wins the label."""
    lab = np.zeros(spec.shape, np.int32)
    infos = []
    for k, door in enumerate(doors):
        c, u, n, (a0, a1), (b0, b1) = _opening(door)
        mid = c + n * (b0 + b1) / 2
        ends = [h for h in (_wall_half(spec, static_occ, mid + u * a0, -u, n), _wall_half(spec, static_occ, mid + u * a1, u, n)) if h is not None]
        half = max(min(ends) if ends else 0.0, (b1 - b0) / 2)          # the thinner end: furniture or a cross wall can only add
        half += spec.res / 2
        rect = np.array([mid + u * a0 - n * half, mid + u * a1 - n * half, mid + u * a1 + n * half, mid + u * a0 + n * half])
        m = rasterise_polygons(spec, [rect] + door.sweep())
        z = distance_field(m, spec.res, dilate + spec.res) <= dilate
        z |= m
        lab[(lab == 0) & z] = k + 1
        infos.append(ZoneInfo(door.name, mid + u * (a0 + a1) / 2, u, n, float(a1 - a0), float(half), int(z.sum())))
    for tp in passages:
        x0, y0, x1, y1 = (float(v) for v in tp.bbox)
        rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        z = rasterise_polygons(spec, [rect])
        lab[(lab == 0) & z] = len(infos) + 1
        # described like an opening crossed along the box's long side: `along` is the short side, `normal` the way through
        long_x = (x1 - x0) >= (y1 - y0)
        normal = np.array([1.0, 0.0]) if long_x else np.array([0.0, 1.0]); along = np.array([-normal[1], normal[0]])
        w, h = (y1 - y0, x1 - x0) if long_x else (x1 - x0, y1 - y0)
        infos.append(ZoneInfo(tp.name, np.array([(x0 + x1) / 2, (y0 + y1) / 2]), along, normal, float(w), float(h / 2), int(z.sum())))
    return lab, infos
