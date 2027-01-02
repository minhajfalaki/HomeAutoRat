"""Where the robot could fall: missing floor, lower floor, ledges and stairs (SPEC_HOUSE_STANDARD 6c). House-agnostic: shapes and outlines in, masks on the map's grid out.

Three kinds of no-go area, each a pair (cells that are closed, cells the robot keeps its full width away from):
  drop     no floor, or floor more than `deep` lower. Its edge is where it meets floor with nothing in between that would hold the robot back. Around the edge a safety margin
           is added, because the robot's place on the map is only known to some centimetres. Behind a wall or a railing it is closed all the same, but needs no margin.
  step     a ledge higher than the robot can step (config/robot_limits.yaml), up or down, where its centre can get to both sides. The same margin.
  stairs   the whole outline of every flight the house data lists, up or down. Its treads are obstacles or drops besides.
Floor is only where a shape says so. A map that is told of no floor at all has none, and nothing on it can be reached."""
from __future__ import annotations

import dataclasses

import numpy as np

from nav.costmap import distance_field
from nav.grid import Boxes, GridSpec, rasterise_polygons

NEIGHBOURS = ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:, 1:], np.s_[:, :-1]))


@dataclasses.dataclass
class GroundParams:
    deep: float = 0.30          # m below the storey's floor: a drop, whatever is down there. Less is a ledge
    guard: float = 0.30         # m: what reaches this height above the floor holds the robot back (walls, railings); what is lower does not
    margin: float = 0.10        # m from an edge, on top of the robot's full width: the position error at which it already walks at half speed (config/nav.yaml half_speed_m)
    tol: float = 0.001          # m, on the step limit
    crack: int = 1              # cells: gaps in the floor up to 2 * crack wide (5 cm) are no drop


@dataclasses.dataclass
class Marks:
    """What the house data says about where one can fall; the shapes alone would not always show it."""
    stairs: list = dataclasses.field(default_factory=list)       # outlines (n, 2) of flights and of landings between them
    edges: list = dataclasses.field(default_factory=list)        # lines (n, 2) of unguarded drops


def pieces_of(boxes: Boxes, z_max: float) -> list[tuple[np.ndarray, float]]:
    """(outline, height of its top) of every box one can walk on: its top is not above z_max."""
    top = boxes.z_range()[1]; k = top <= z_max
    return list(zip(boxes.footprints(k), top[k]))


def heights(spec: GridSpec, pieces, plane: float | None = None) -> np.ndarray:
    """Height of the floor per cell, -inf where there is none. plane: height of a floor without end, if there is one."""
    H = np.full(spec.shape, -np.inf if plane is None else float(plane))
    for P, t in pieces:
        m = rasterise_polygons(spec, [P]); H[m] = np.maximum(H[m], t)
    return H


def _line_cells(spec: GridSpec, lines) -> np.ndarray:
    M = np.zeros(spec.shape, bool)
    for L in lines:
        for a, b in zip(np.asarray(L, float)[:-1], np.asarray(L, float)[1:]):
            P = a + (b - a) * np.linspace(0, 1, int(np.hypot(*(b - a)) / spec.res * 2) + 2)[:, None]; iy, ix = spec.cell_of(P[:, 0], P[:, 1]); k = spec.inside(iy, ix); M[iy[k], ix[k]] = True
    return M


def _wide(M: np.ndarray, k: int) -> np.ndarray:
    """The mask without what is 2k cells wide or less (the grid's border counts as more of the same)."""
    def grow(a, border):
        a = np.pad(a, k, constant_values=border); out = np.zeros((a.shape[0] - 2 * k, a.shape[1] - 2 * k), bool)
        for i in range(2 * k + 1):
            for j in range(2 * k + 1):
                out |= a[i:i + out.shape[0], j:j + out.shape[1]]
        return out
    return grow(~grow(~M, False), False)


def no_go(spec: GridSpec, H: np.ndarray, guard: np.ndarray, reach: np.ndarray, step: float, marks: Marks, p: GroundParams = GroundParams()) -> tuple[dict, dict]:
    """H: heights(). guard: cells of things that hold the robot back. reach: cells its centre can get to, as far as walls and furniture go. step: the highest it steps.
    Returns ({kind: (closed cells, cells to keep the full width away from)}, {kind: the edge itself, without margin})."""
    low = _wide(~guard & (H < -p.deep), p.crack); drop = np.zeros(spec.shape, bool); ledge = drop.copy()
    for a, b in NEIGHBOURS:                                      # a: where one stands, b: the cell beside it
        stand = ~guard[a] & (H[a] >= -p.deep); drop[b] |= stand & low[b]
        with np.errstate(invalid="ignore"):
            hit = stand & ~guard[b] & (H[b] >= -p.deep) & (H[a] - H[b] > step + p.tol) & reach[a] & reach[b]
        ledge[a] |= hit; ledge[b] |= hit
    drop |= _line_cells(spec, marks.edges); st = rasterise_polygons(spec, [hull for o in marks.stairs for hull in _convex(o)])
    wide = lambda M: distance_field(M, spec.res, p.margin + spec.res) <= p.margin if M.any() else M
    return dict(drop=(low | drop, wide(drop)), step=(ledge, wide(ledge)), stairs=(st, st)), dict(drop=low | drop, step=ledge, stairs=st)


def _convex(outline) -> list[np.ndarray]:
    """An outline as triangles, counter-clockwise (ear clipping): flights may turn, and rasterise_polygons takes convex pieces only."""
    P = [np.asarray(q, float) for q in outline]; cross = lambda a, b, c: float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    if sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(P, P[1:] + P[:1])) < 0:
        P = P[::-1]
    out = []
    while len(P) > 3:
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]; rest = [q for q in P if q is not a and q is not b and q is not c]
            if cross(a, b, c) > 1e-12 and not any(min(cross(a, b, q), cross(b, c, q), cross(c, a, q)) > -1e-12 for q in rest):
                out.append(np.array([a, b, c])); del P[i]; break
        else:                                                   # points on one line, or an outline that crosses itself: drop one and go on
            i = min(range(len(P)), key=lambda i: abs(cross(P[i - 1], P[i], P[(i + 1) % len(P)]))); del P[i]
    return [*out, np.array(P)] if cross(*P[:3]) > 1e-12 else out
