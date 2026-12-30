"""Global planner (SPEC_NAV Phase 3 steps 3-4): goal snapping, 8-connected A* on the cost map, cost-aware line-of-sight
shortcutting, resampling every 0.1 m. Failures carry a reason: start_blocked, goal_blocked or no_path.

Snapping: a goal (or start) inside the inflated area moves to the nearest free cell within `snap` (0.3 m). The start may sit in
the inflated band while the robot follows a path that brushes it (it drifts); the goal must be reachable from the start, so
both snap within the start's connected component when they can. Reachability is decided by component labels before any search,
so an unreachable goal is reported in milliseconds.
"""
from __future__ import annotations

import dataclasses
import heapq
import math

import numpy as np

from nav.costmap import CostMap, components

SQRT2 = math.sqrt(2.0)
STEPS = [(-1, -1, SQRT2), (-1, 0, 1.0), (-1, 1, SQRT2), (0, -1, 1.0), (0, 1, 1.0), (1, -1, SQRT2), (1, 0, 1.0), (1, 1, SQRT2)]


@dataclasses.dataclass
class PlanResult:
    ok: bool
    reason: str = ""                     # "", start_blocked, goal_blocked, no_path
    path: np.ndarray | None = None       # (n, 2) resampled path, world xy, from the robot to the goal
    raw: np.ndarray | None = None        # A* cell-centre path before shortcutting
    astar_length: float = 0.0
    length: float = 0.0
    goal: np.ndarray | None = None       # the goal actually used (after snapping)
    goal_snapped: float = 0.0            # how far the goal moved
    start_snapped: float = 0.0
    expanded: int = 0
    lines: list = dataclasses.field(default_factory=list)      # straight pieces (from, to) over floor steps, to be walked squarely (nav/steps.py)


def nearest_free(cm: CostMap, p, radius: float, comp: int | None = None):
    """Nearest non-blocked cell centre to p within radius (optionally only in component comp). (iy, ix, distance) or None."""
    sp = cm.spec
    iy, ix = sp.cell_of(p[0], p[1]); k = int(math.ceil(radius / sp.res)) + 1
    y0, y1, x0, x1 = max(iy - k, 0), min(iy + k + 1, sp.ny), max(ix - k, 0), min(ix + k + 1, sp.nx)
    if y1 <= y0 or x1 <= x0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ok = ~cm.blocked[y0:y1, x0:x1]
    if comp is not None:
        ok &= cm.comp[y0:y1, x0:x1] == comp
    cx, cy = sp.centre_of(ys, xs)
    d = np.hypot(cx - p[0], cy - p[1]); d[~ok] = np.inf
    i = np.unravel_index(int(np.argmin(d)), d.shape)
    if not np.isfinite(d[i]) or d[i] > radius:
        return None
    return int(ys[i]), int(xs[i]), float(d[i])


def without(cm: CostMap, discs, start) -> CostMap:
    """The map with discs (x, y, r) taken out as if blocked. A disc never covers the 0.3 m around the start."""
    if not discs:
        return cm
    iy, ix = np.mgrid[0:cm.spec.ny, 0:cm.spec.nx]; x, y = cm.spec.centre_of(iy, ix); blocked = cm.blocked.copy()
    for a, b, r in discs:
        blocked |= (np.hypot(x - a, y - b) < r) & (np.hypot(x - start[0], y - start[1]) > 0.3)
    return dataclasses.replace(cm, blocked=blocked, cost=np.where(blocked, np.inf, cm.cost), comp=components(blocked))


def _cell_free(cm: CostMap, p) -> tuple[bool, int, int]:
    iy, ix = cm.spec.cell_of(p[0], p[1])
    if not cm.spec.inside(iy, ix):
        return False, int(iy), int(ix)
    return (not cm.blocked[iy, ix]), int(iy), int(ix)


def astar(cm: CostMap, s: tuple[int, int], g: tuple[int, int]):
    ny, nx = cm.spec.shape
    cost = cm.cost; blocked = cm.blocked
    sid, gid = s[0] * nx + s[1], g[0] * nx + g[1]
    best = {sid: 0.0}; parent = {sid: -1}
    gy, gx = g
    def h(y, x):
        dy, dx = abs(y - gy), abs(x - gx)
        return (dy + dx) + (SQRT2 - 2) * min(dy, dx)
    openq = [(h(*s), 0.0, sid)]; closed = set(); expanded = 0
    while openq:
        f, gc, c = heapq.heappop(openq)
        if c in closed:
            continue
        closed.add(c); expanded += 1
        if c == gid:
            break
        y, x = divmod(c, nx); cc = cost[y, x]
        for dy, dx, L in STEPS:
            yy, xx = y + dy, x + dx
            if not (0 <= yy < ny and 0 <= xx < nx) or blocked[yy, xx]:
                continue
            if dy and dx and (blocked[y, xx] or blocked[yy, x]):
                continue
            n = yy * nx + xx
            ng = gc + L * 0.5 * (cc + cost[yy, xx])
            if ng < best.get(n, math.inf):
                best[n] = ng; parent[n] = c
                heapq.heappush(openq, (ng + h(yy, xx), ng, n))
    if gid not in parent:
        return None, expanded
    out = []; c = gid
    while c != -1:
        out.append(divmod(c, nx)); c = parent[c]
    return out[::-1], expanded


def _samples(a, b, step):
    L = float(np.hypot(*(b - a))); n = max(int(math.ceil(L / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)
    return a + (b - a) * t[:, None], L / n


def segment_cost(cm: CostMap, a, b) -> float:
    """Integrated cost along a straight segment (inf if it touches a blocked cell)."""
    pts, ds = _samples(np.asarray(a, float), np.asarray(b, float), cm.spec.res / 4)
    iy, ix = cm.spec.cell_of(pts[:, 0], pts[:, 1])
    if not np.all(cm.spec.inside(iy, ix)):
        return math.inf
    c = cm.cost[iy, ix]
    if not np.all(np.isfinite(c)):
        return math.inf
    return float(c.sum() * ds)


def shortcut(cm: CostMap, pts: np.ndarray, slack: float = 1.0) -> np.ndarray:
    """Greedy line-of-sight shortcutting that never raises the cost: a jump i->j is taken only if the straight segment stays on
    free cells and costs no more than the path it replaces (so the cost gradient keeps doorways and corridors centred)."""
    seg = np.array([segment_cost(cm, pts[k], pts[k + 1]) for k in range(len(pts) - 1)])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = [pts[0]]; i = 0; n = len(pts)
    while i < n - 1:
        best = i + 1; fails = 0
        for j in range(i + 2, n):
            c = segment_cost(cm, pts[i], pts[j])
            if math.isfinite(c) and c <= slack * (cum[j] - cum[i]) + 1e-9:
                best = j; fails = 0
            else:
                fails += 1
                if fails > 12:
                    break
        out.append(pts[best]); i = best
    return np.array(out)


def resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return pts[:1].copy()
    q = np.arange(0.0, s[-1], step)
    q = np.append(q, s[-1]) if s[-1] - q[-1] > 1e-6 else q
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def path_length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def plan(cm: CostMap, start, goal, snap: float = 0.3, step: float = 0.1) -> PlanResult:
    start = np.asarray(start, float)[:2]; goal = np.asarray(goal, float)[:2]
    sp = cm.spec
    ok, sy, sx = _cell_free(cm, start)
    s_snap = 0.0
    if not ok:
        nf = nearest_free(cm, start, snap)
        if nf is None:
            return PlanResult(False, "start_blocked")
        sy, sx, s_snap = nf
    comp = int(cm.comp[sy, sx])
    ok, gy, gx = _cell_free(cm, goal)
    g_snap = 0.0
    if not ok or cm.comp[gy, gx] != comp:
        nf = nearest_free(cm, goal, snap, comp)
        if nf is None:
            if nearest_free(cm, goal, snap) is None:
                return PlanResult(False, "goal_blocked", start_snapped=s_snap)
            return PlanResult(False, "no_path", start_snapped=s_snap)
        gy, gx, g_snap = nf
    cells, expanded = astar(cm, (sy, sx), (gy, gx))
    if cells is None:
        return PlanResult(False, "no_path", start_snapped=s_snap, expanded=expanded)
    raw = np.array([sp.centre_of(y, x) for y, x in cells], float)
    core = raw.copy()
    # use the true start/goal instead of their cell centres where the joining segment stays on free cells
    if s_snap == 0.0 and (len(core) == 1 or math.isfinite(segment_cost(cm, start, core[min(1, len(core) - 1)]))):
        core[0] = start
    if g_snap == 0.0 and (len(core) == 1 or math.isfinite(segment_cost(cm, core[-2] if len(core) > 1 else core[0], goal))):
        core[-1] = goal
    sc = shortcut(cm, core) if len(core) > 2 else core
    if s_snap > 0.0:
        sc = np.vstack([start, sc])            # the robot stands in the inflated band: first step out to the snapped cell
    path = resample(sc, step)
    return PlanResult(True, "", path, raw, path_length(raw), path_length(path), np.asarray(core[-1], float), g_snap, s_snap, expanded)
