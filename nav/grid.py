"""Occupancy grid: oriented collision boxes in a height band, rasterised onto a square-cell grid.

Cells are indexed [iy, ix]; cell (iy, ix) covers x in [x0 + ix*res, x0 + (ix+1)*res), likewise y. A cell is occupied if the
horizontal footprint of any box that reaches into the height band overlaps it (separating-axis test, so thin door leaves
never fall between cell centres). The footprint is the box's full horizontal shadow: conservative for tilted boxes.
"""
from __future__ import annotations

import dataclasses

import numpy as np

EPS = 1e-6


@dataclasses.dataclass
class Boxes:
    """N oriented boxes: centre (N, 3), rot (N, 3, 3) local->world, half sizes (N, 3)."""
    centre: np.ndarray
    rot: np.ndarray
    half: np.ndarray

    @staticmethod
    def empty() -> "Boxes":
        return Boxes(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)))

    def __len__(self) -> int:
        return len(self.centre)

    def z_range(self) -> tuple[np.ndarray, np.ndarray]:
        ext = np.einsum("nij,nj->ni", np.abs(self.rot), self.half)[:, 2]
        return self.centre[:, 2] - ext, self.centre[:, 2] + ext

    def in_band(self, z_lo: float, z_hi: float) -> np.ndarray:
        lo, hi = self.z_range()
        return (hi > z_lo) & (lo < z_hi)

    def footprints(self, mask: np.ndarray | None = None) -> list[np.ndarray]:
        """Horizontal shadow of each box as a convex polygon (k, 2), counter-clockwise."""
        idx = np.arange(len(self)) if mask is None else np.flatnonzero(mask)
        signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T          # 8 corners
        out = []
        for i in idx:
            pts = self.centre[i, :2] + (signs * self.half[i]) @ self.rot[i, :2, :].T
            out.append(convex_hull(pts))
        return out


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; returns CCW hull without repeated points."""
    p = np.unique(np.round(pts, 9), axis=0)
    if len(p) <= 2:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and np.cross(h[-1] - h[-2], q - h[-2]) <= 1e-12:
                h.pop()
            h.append(q)
        return h
    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


@dataclasses.dataclass(frozen=True)
class GridSpec:
    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @staticmethod
    def covering(xmin: float, ymin: float, xmax: float, ymax: float, res: float, pad: float) -> "GridSpec":
        x0 = np.floor((xmin - pad) / res) * res
        y0 = np.floor((ymin - pad) / res) * res
        nx = int(np.ceil((xmax + pad - x0) / res)); ny = int(np.ceil((ymax + pad - y0) / res))
        return GridSpec(float(x0), float(y0), float(res), nx, ny)

    def cell_of(self, x, y):
        """(iy, ix) of world points (unclipped ints)."""
        return (np.floor((np.asarray(y) - self.y0) / self.res).astype(int), np.floor((np.asarray(x) - self.x0) / self.res).astype(int))

    def centre_of(self, iy, ix):
        return self.x0 + (np.asarray(ix) + 0.5) * self.res, self.y0 + (np.asarray(iy) + 0.5) * self.res

    def inside(self, iy, ix):
        return (iy >= 0) & (iy < self.ny) & (ix >= 0) & (ix < self.nx)


def rasterise_polygons(spec: GridSpec, polys: list[np.ndarray], out: np.ndarray | None = None) -> np.ndarray:
    """Mark every cell a convex polygon overlaps (open overlap: touching an edge does not count)."""
    grid = np.zeros(spec.shape, bool) if out is None else out
    r = spec.res; h = r / 2
    for P in polys:
        if len(P) == 0:
            continue
        lo, hi = P.min(0), P.max(0)
        ix0 = max(int(np.floor((lo[0] - spec.x0) / r + EPS)), 0); ix1 = min(int(np.ceil((hi[0] - spec.x0) / r - EPS)), spec.nx)
        iy0 = max(int(np.floor((lo[1] - spec.y0) / r + EPS)), 0); iy1 = min(int(np.ceil((hi[1] - spec.y0) / r - EPS)), spec.ny)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if len(P) == 4 and _axis_aligned(P):
            grid[iy0:iy1, ix0:ix1] = True                      # the common case: axis-aligned voxel boxes
            continue
        cx, cy = np.broadcast_arrays(*spec.centre_of(np.arange(iy0, iy1)[:, None], np.arange(ix0, ix1)[None, :]))
        ok = np.ones(cx.shape, bool)
        if len(P) >= 3:
            for k in range(len(P)):
                e = P[(k + 1) % len(P)] - P[k]
                n = np.array([e[1], -e[0]]); L = np.hypot(*n)
                if L < 1e-12:
                    continue
                n /= L                                          # outward normal of a CCW polygon
                pmax = (P @ n).max(); pmin = (P @ n).min()
                c = cx * n[0] + cy * n[1]; ext = h * (abs(n[0]) + abs(n[1]))
                ok &= (c - ext < pmax - EPS) & (c + ext > pmin + EPS)
        grid[iy0:iy1, ix0:ix1] |= ok
    return grid


def _axis_aligned(P: np.ndarray) -> bool:
    return len(np.unique(np.round(P[:, 0], 9))) == 2 and len(np.unique(np.round(P[:, 1], 9))) == 2


def rasterise_boxes(spec: GridSpec, boxes: Boxes, z_lo: float, z_hi: float, out: np.ndarray | None = None) -> np.ndarray:
    return rasterise_polygons(spec, boxes.footprints(boxes.in_band(z_lo, z_hi)), out)


def floor_heights(spec: GridSpec, boxes: Boxes, z_max: float) -> np.ndarray:
    """Highest walkable top per cell: boxes whose top is at most z_max (below the obstacle band). Cells with none are 0."""
    h = np.zeros(spec.shape)
    top = boxes.z_range()[1]
    sel = top <= z_max
    for P, t in zip(boxes.footprints(sel), top[sel]):
        m = rasterise_polygons(spec, [P])
        h[m] = np.maximum(h[m], t)
    return h
