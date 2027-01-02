"""Distance field, zone-aware inflation, cost gradient and connected components.

dist[c] is the distance from the centre of cell c to the nearest occupied cell's square (not its centre), so it never
overestimates the clearance to the true obstacle, which lies inside occupied squares. It is exact up to `max_dist` and
`inf` beyond.

Inflation (SPEC_NAV Phase 3 step 2, decision 45): a cell is blocked if dist < r(c), with r = r_zone inside a doorway zone and
r_full elsewhere. Cost per metre:
  - the spec's gradient everywhere: 1 + weight * t^2, t falling from 1 at r_full to 0 at r_full + gradient, so paths keep to
    the middle;
  - inside a zone, the band r_zone <= dist < r_full (the arms can touch something there) costs a further
    arm_weight * (r_full - dist) / (r_full - r_zone): A* uses that band only where a doorway forces it, and crosses it at its
    middle (decision 48); plus movable_weight times the same ramp measured to movable parts only, because an arm brushing a
    passive door leaf moves it (Phase 2 saw one dragged shut), so a gap between a leaf and something static is crossed
    nearer the static side;
  - centring (SPEC_PERCEPTION 4a): outside zones, where the passage is narrow (the largest clearance within `centre_window` of a
    cell, M, is below r_full + gradient, i.e. a corridor under ~1.24 m wide), a further centre_weight * ((M - dist) / (M - r_full))^2:
    zero on the passage's centre line, centre_weight at the inflation edge. The gradient alone is flat near its outer end, so in a
    corridor a few cm wider than the robot it barely cares where the path runs; this term does, and it falls to nothing where
    the passage opens out.

Since SPEC_CHANGING_HOME 5e zones use r_zone only on a map built with `contact=True`, which is planned on when no route exists without it. Things
that are not in the house model (`new`) always get r_full, on both maps. So do the places where the robot could fall (`fall`, nav/ground.py): no zone narrows them.
"""
from __future__ import annotations

import dataclasses
from collections import deque

import numpy as np

from nav.grid import GridSpec


def distance_field(occ: np.ndarray, res: float, max_dist: float) -> np.ndarray:
    ny, nx = occ.shape
    k = int(np.ceil(max_dist / res)) + 1
    di, dj = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij")
    d = res * np.hypot(np.maximum(np.abs(di) - 0.5, 0), np.maximum(np.abs(dj) - 0.5, 0))
    sel = d <= max_dist
    order = np.argsort(d[sel], kind="stable")
    offs = np.stack([di[sel], dj[sel]], 1)[order]; dd = d[sel][order]
    pad = np.zeros((ny + 2 * k, nx + 2 * k), bool); pad[k:k + ny, k:k + nx] = occ
    out = np.full(occ.shape, np.inf)
    todo = np.ones(occ.shape, bool)
    for (a, b), v in zip(offs, dd):
        hit = todo & pad[k + a:k + a + ny, k + b:k + b + nx]
        if hit.any():
            out[hit] = v; todo &= ~hit
            if not todo.any():
                break
    return out


@dataclasses.dataclass
class InflationParams:
    r_full: float          # robot radius, arms included, + margin (spec)
    r_zone: float          # inside doorway zones: half-width without arms + margin (decision 45)
    gradient: float = 0.3  # cost gradient width beyond r_full (spec)
    weight: float = 8.0    # extra cost per metre at the inflation edge
    arm_weight: float = 30.0  # extra cost per metre where only the arms-excluded inflation holds (zones)
    movable_weight: float = 30.0  # the same again, measured to movable parts only: brushing a passive door moves it
    movable_soft: float = 0.05    # m beyond r_full over which movable_weight falls to nothing (5e.2: full inflation plus a contact cost)
    centre_weight: float = 0.0    # extra cost per metre at the inflation edge of a narrow passage (0 = off)
    centre_window: float = 0.35   # m: how far the passage's centre line is looked for


@dataclasses.dataclass
class CostMap:
    spec: GridSpec
    occ: np.ndarray
    dist: np.ndarray
    zone: np.ndarray        # int: 0 = no zone, k = zone k (1-based)
    blocked: np.ndarray
    cost: np.ndarray        # >= 1 per metre on free cells, inf on blocked
    comp: np.ndarray        # connected component id of free cells (8-connected, no corner cutting), -1 on blocked
    params: InflationParams

    def classes(self) -> np.ndarray:
        """uint8 per cell for display: 0 free, 1 occupied, 2 inflated (blocked), 3 free inside a doorway zone, 4 blocked in a zone."""
        c = np.zeros(self.spec.shape, np.uint8)
        c[self.zone > 0] = 3
        c[self.blocked & (self.zone > 0)] = 4
        c[self.blocked & (self.zone == 0)] = 2
        c[self.occ] = 1
        return c


def max_filter(a: np.ndarray, k: int) -> np.ndarray:
    """Maximum over a (2k+1) x (2k+1) square window (edges padded with -inf), separable."""
    out = a.copy()
    for axis in (0, 1):
        src = out; out = src.copy()
        n = src.shape[axis]
        for s in range(1, k + 1):
            if s >= n:
                break
            sl_a = [slice(None)] * 2; sl_b = [slice(None)] * 2
            sl_a[axis] = slice(s, None); sl_b[axis] = slice(None, -s)
            np.maximum(out[tuple(sl_a)], src[tuple(sl_b)], out=out[tuple(sl_a)])
            np.maximum(out[tuple(sl_b)], src[tuple(sl_a)], out=out[tuple(sl_b)])
    return out


def distance_near(occ: np.ndarray, res: float, max_dist: float) -> np.ndarray:
    """distance_field for a few occupied cells: computed only in the window they can reach. The field of a union is the smaller of the two fields,
    so new obstacles are merged with the house without computing the house again."""
    out = np.full(occ.shape, np.inf); iy, ix = np.nonzero(occ)
    if len(iy):
        k = int(np.ceil(max_dist / res)) + 2
        w = np.s_[max(0, iy.min() - k):iy.max() + k + 1, max(0, ix.min() - k):ix.max() + k + 1]
        out[w] = distance_field(occ[w], res, max_dist)
    return out


def build_costmap(spec: GridSpec, occ: np.ndarray, zone: np.ndarray, p: InflationParams, occ_movable: np.ndarray | None = None,
                  new: np.ndarray | None = None, contact: bool = True, dist: np.ndarray | None = None, dist_movable: np.ndarray | None = None,
                  fall: tuple[np.ndarray, np.ndarray] | None = None) -> CostMap:
    """occ: the house, movable parts included. new: cells of things that are not in the house model. contact: zones use r_zone. dist, dist_movable: the
    distance fields of occ and occ_movable, if already known. fall: (closed cells, distance to where the robot keeps its full width away from)."""
    r_out = p.r_full + p.gradient
    if dist is None:
        dist = distance_field(occ, spec.res, r_out + spec.res)
    r = np.where(zone > 0, p.r_zone, p.r_full) if contact else p.r_full
    blocked = occ | (dist < r)
    if new is not None and new.any():
        dn = distance_near(new, spec.res, r_out + spec.res)
        blocked |= new | (dn < p.r_full); occ = occ | new; dist = np.minimum(dist, dn)
    if fall is not None:                                    # not occupied, but not to be walked on either
        blocked |= fall[0] | (fall[1] < p.r_full); dist = np.minimum(dist, fall[1])
    t = np.clip((r_out - dist) / max(r_out - p.r_full, 1e-9), 0.0, 1.0)
    cost = 1.0 + p.weight * t * t
    ramp = lambda dd: np.clip((p.r_full - dd) / max(p.r_full - p.r_zone, 1e-9), 0.0, 1.0)
    cost += p.arm_weight * ramp(dist)
    if p.centre_weight > 0:
        dd = np.where(np.isfinite(dist), dist, r_out + spec.res)
        M = max_filter(np.where(occ, -np.inf, dd), int(np.ceil(p.centre_window / spec.res)))
        narrow = (zone == 0) & (M < r_out) & (M > p.r_full)
        off = np.clip((M - dd) / np.maximum(M - p.r_full, 1e-9), 0.0, 1.0)
        cost += np.where(narrow, p.centre_weight * off * off, 0.0)
    if occ_movable is not None and occ_movable.any() and p.movable_weight > 0:
        reach = p.r_full + p.movable_soft
        dm = distance_field(occ_movable, spec.res, reach + spec.res) if dist_movable is None else dist_movable
        cost += p.movable_weight * np.clip((reach - dm) / max(reach - p.r_zone, 1e-9), 0.0, 1.0)
    cost[blocked] = np.inf
    return CostMap(spec, occ, dist, zone, blocked, cost, components(blocked), p)


NBR8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def components(blocked: np.ndarray) -> np.ndarray:
    """Label free cells (-1 = blocked). A diagonal step needs both orthogonal neighbours free (as the planner), so the 8-connected
    components without corner cutting are exactly the 4-connected ones: label runs of free cells per row and merge runs that
    overlap in neighbouring rows (union-find over runs, a few thousand of them, not over cells)."""
    ny, nx = blocked.shape
    f = np.zeros((ny, nx + 2), np.int8); f[:, 1:-1] = ~blocked
    d = np.diff(f, axis=1)
    ry, rx0 = np.nonzero(d == 1); _, rx1 = np.nonzero(d == -1)          # run starts and (exclusive) ends, row-major order
    n = len(ry)
    lab = np.full(blocked.shape, -1, np.int32)
    if n == 0:
        return lab
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    row = np.searchsorted(ry, np.arange(ny + 1))
    x0, x1 = rx0.tolist(), rx1.tolist()
    for y in range(ny - 1):
        i, i1, k, k1 = int(row[y]), int(row[y + 1]), int(row[y + 1]), int(row[y + 2])
        while i < i1 and k < k1:
            if x0[i] < x1[k] and x0[k] < x1[i]:
                a, b = find(i), find(k)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if x1[i] < x1[k]:
                i += 1
            else:
                k += 1
    roots = np.array([find(a) for a in range(n)])
    _, compact = np.unique(roots, return_inverse=True)
    for r in range(n):
        lab[ry[r], rx0[r]:rx1[r]] = compact[r]
    return lab
