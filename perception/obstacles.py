"""Things that are not in the house model (SPEC_CHANGING_HOME 5d): a live map around the robot and the changes it remembers.

Input: stereo depth frames and ToF frames, each with the estimated pose at its stamp; the house's surfaces; the door layer. No simulator.

  candidate  a point between `band_lo` and the top of the robot's height band above the floor under it, that is not explained by the house
             (a surface within `tol_m`, looking along the point's ray as far as the range noise reaches), by a movable part at its believed
             position, or by the robot itself.
  live       log-odds per cell. A frame with enough candidate points in a cell raises it. A frame that looks through a cell lowers it: the cell's
             remembered height is projected into the depth image, and something farther away is seen there. (Testing the cell's own height matters:
             a camera 0.8 m up looks over a 10 cm box without the box being gone.) Occupied: above `l_occ` and hit in at least `min_frames` frames.
             Forgotten when it leaves the `window_m` square around the robot.
  changes    cells occupied for `change_s`, joined into numbered objects. They stay when the robot walks away and across tasks, and go only
             when frames look through them. Once more than half of one has been looked through and nothing of the rest has been hit for `rest_s`,
             the rest goes too: it is the part a corner hides from here, and an object does not leave half of itself behind.

All on one grid: change cells are live cells that are not forgotten outside the window.
"""
from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np


@dataclasses.dataclass
class ObstacleParams:                # tuning: the runs are in docs/report.md, 5d
    every_s: float = 0.2                     # frames wanted at most this often
    stride: int = 3                          # every n-th pixel, both ways
    z_min: float = 0.3
    z_max: float = 3.0                       # spec: 0.3-3 m
    band_lo: float = 0.05                    # spec
    tol_m: float = 0.05                      # spec: within 5 cm of the house model's surfaces
    voxel: float = 0.025
    sigma0: float = 0.015                    # m, range noise: pose and model error ...
    sigma_z2: float = 0.010                  # ... plus stereo noise at 1 m, growing with the distance squared (as in perception/doors.py)
    z_short: float = 0.003                   # stereo reads short by this x distance squared (perception/doors.py)
    explain_sig: float = 2.0                 # how far along the ray, in sigma, a surface still explains a point
    floor_sig: float = 1.0                   # the same for the floor below `band_lo`: seen at a slant, its error is mostly not in height
    part_tol_m: float = 0.05                 # the same tolerance around movable parts
    fill_px: int = 15                        # neighbourhood (in strided pixels) that must be ...
    fill_min: float = 0.95                  # ... filled this much: stereo on a dark window or the sky gives loose streaks
    rough_sig: float = 1.0                   # and a point this many sigma off its neighbours' median is dropped
    min_points: int = 4                      # candidate points in the 3 x 3 cells around a hit cell
    l_hit: float = 0.9
    l_free: float = 0.6
    l_max: float = 3.5
    l_occ: float = 1.5                       # two hits
    min_frames: int = 2                      # spec
    free_m: float = 0.02                     # seen through: this much plus this many sigma farther than the cell
    free_sig: float = 1.5
    window_m: float = 4.0                    # spec
    tof_max: float = 1.0                     # m: a ToF zone is 10 cm wide there; farther ones place nothing well enough
    tof_every_s: float = 0.1
    l_tof: float = 0.5
    change_s: float = 3.0                    # spec
    change_frames: int = 5
    change_cells: int = 3
    gone_share: float = 0.5                  # an object is gone when less than this much of it is left ...
    rest_s: float = 2.0                      # ... and no frame has hit the rest for this long
    join_m: float = 0.075                    # cells this close belong to one object
    solid_s: float = 1.0                     # a live cell must have stood this long before a route is planned round it (`solid`) ...
    solid_cells: int = 4                     # ... among this many such cells within join_m of each other; fewer must first become a change


@dataclasses.dataclass
class Change:
    id: int
    t_first: float
    cells: int = 0
    centre: tuple = (0.0, 0.0)
    outline: np.ndarray | None = None        # (k, 2) convex, world
    top: float = 0.0                         # m above the floor
    most: int = 0                            # cells at its largest
    widest: np.ndarray | None = None         # its outline then


class ObstacleLayer:
    def __init__(self, spec, floor_h: np.ndarray, height: float, doors=None, params: ObstacleParams | None = None):
        """spec: the map's grid (x0, y0, res, shape, cell_of). floor_h: height of the walkable floor per cell (house model). height: top of the
        robot's height band above the floor. doors: the DoorLayer, for where the movable parts are believed to be."""
        self.k = params or ObstacleParams(); self.spec, self.floor_h, self.height, self.doors = spec, floor_h.astype(np.float32), height, doors
        self._vox = None; self.version = 0
        self.reset()

    def reset(self) -> None:
        s = self.spec.shape
        self.L = np.zeros(s, np.float32); self.n = np.zeros(s, np.int16); self.top = np.zeros(s, np.float32); self.zm = np.zeros(s, np.float32)
        self.cam = np.zeros(s, bool); self.t0 = np.full(s, np.inf); self.t_hit = np.full(s, -np.inf); self.cid = np.zeros(s, np.int32)
        self.changes: dict[int, Change] = {}; self._next = 1; self._t_tof: dict = {}; self._t_join = -1e9; self.version += 1; self.t_now = 0.0

    def set_static(self, P: np.ndarray) -> None:
        """The house's surface points. A voxel is 'house' if one lies within tol_m of its centre (to half a voxel). The floor itself is left out: `band_lo`
        above it is its own rule, and 5 cm around it would hide half of a 10 cm object."""
        h, *_ , ok = self._above(P); P = P[~(ok & (np.abs(h) < 0.02))]
        v = self.k.voxel; r = int(math.ceil(self.k.tol_m / v)); self._lo = P.min(0) - (r + 2) * v
        i = np.floor((P - self._lo) / v).astype(int); g = np.zeros(i.max(0) + r + 3, np.uint8); g[tuple(i.T)] = 1
        out = np.zeros_like(g)
        for dz in range(-r, r + 1):                                                 # a ball, slice by slice
            rad = math.sqrt(max(0.0, (r + 0.5) ** 2 - dz * dz)); a = np.arange(-r, r + 1)
            ker = ((a[:, None] ** 2 + a[None] ** 2) <= rad * rad).astype(np.uint8)
            lo, hi = max(0, dz), g.shape[2] + min(0, dz)
            for z in range(lo, hi):
                if g[:, :, z - dz].any():
                    out[:, :, z] |= cv2.dilate(g[:, :, z - dz], ker)
        self._vox = out.astype(bool)

    # ---- queries -----------------------------------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._vox is not None

    def tof_due(self, t: float, sensor: str) -> bool:
        return not 0 <= t - self._t_tof.get(sensor, -1e9) < self.k.tof_every_s - 1e-6

    def occupied(self) -> np.ndarray:
        """Live cells and changes: everything known to stand there that the house model does not have."""
        return ((self.L >= self.k.l_occ) & (self.n >= self.k.min_frames)) | (self.cid > 0)

    def solid(self) -> np.ndarray:
        """What the planner goes round: changes, and live cells that have stood for `solid_s`. A mark that is younger only slows or stops the robot, which
        gives the sensors time to look again (most false marks are gone by then; docs/report.md, 5e)."""
        k = self.k; old = (self.L >= k.l_occ) & (self.n >= k.min_frames) & (self.t_now - self.t0 >= k.solid_s); r = int(round(k.join_m / self.spec.res))
        if old.any() and k.solid_cells > 1:
            old &= cv2.boxFilter(old.astype(np.float32), -1, (2 * r + 1, 2 * r + 1), normalize=False, borderType=cv2.BORDER_CONSTANT) >= k.solid_cells - 0.5
        return old | (self.cid > 0)

    def forget(self, mask: np.ndarray) -> None:
        """Drop the live cells (not the changes) under a mask, to be seen again: after a door was pushed through them."""
        self._drop(np.argwhere(mask & (self.n > 0) & (self.cid == 0)))

    # ---- what explains a point ---------------------------------------------------------------------------------------------
    def _house(self, P: np.ndarray) -> np.ndarray:
        i = np.floor((P - self._lo) / self.k.voxel).astype(int); ok = np.all((i >= 0) & (i < self._vox.shape), 1); out = np.zeros(len(P), bool)
        out[ok] = self._vox[tuple(i[ok].T)]
        return out

    def _above(self, P: np.ndarray):
        """(height above the floor under each point, cell indices, inside the grid)."""
        iy, ix = self.spec.cell_of(P[:, 0], P[:, 1]); ok = (iy >= 0) & (iy < self.spec.shape[0]) & (ix >= 0) & (ix < self.spec.shape[1])
        h = np.full(len(P), -1.0, np.float32); h[ok] = P[ok, 2] - self.floor_h[iy[ok], ix[ok]]
        return h, iy, ix, ok

    def _candidates(self, o, D, r, sig, own=None):
        """Points o + r D (range noise sig along D) that nothing known explains -> (iy, ix, height)."""
        P = o + r[:, None] * D; h, iy, ix, ok = self._above(P); k = self.k
        s = np.flatnonzero(ok & (h > k.band_lo) & (h < self.height))
        for e in np.linspace(0, k.explain_sig, 5):                      # the house, or the floor, on the ray within the noise
            for sg in ((1.0,) if e == 0 else (1.0, -1.0)):
                if not len(s):
                    return iy[s], ix[s], h[s]
                Q = o + (r[s] + sg * e * sig[s])[:, None] * D[s]; hq, *_ , okq = self._above(Q)
                s = s[~(self._house(Q) | (okq & (hq <= k.band_lo) & (e <= k.floor_sig + 1e-9)))]
        if own is not None and len(s):
            s = s[~own(P[s])]
        if self.doors is not None and len(s):
            s = s[~self.doors.explains(P[s], k.part_tol_m, D[s], k.explain_sig * sig[s])]
        return iy[s], ix[s], h[s]

    # ---- updates -------------------------------------------------------------------------------------------------------
    def update(self, t: float, depth: np.ndarray, K, R_wc, p_wc, own=None) -> int:
        """One projector-on depth frame (m, 0 = invalid) at the estimated camera pose. own(P world) -> on the robot itself. Returns the number of
        candidate points."""
        k = self.k; K = np.asarray(K, float); R_wc = np.asarray(R_wc, float); p_wc = np.asarray(p_wc, float); s = k.stride; self.t_now = t
        z = depth[::s, ::s].astype(np.float32); n = int(k.fill_px)
        ok = (z > k.z_min) & (z < k.z_max) & (cv2.boxFilter((z > 0).astype(np.float32), -1, (n, n), borderType=cv2.BORDER_REPLICATE) >= k.fill_min)
        ok &= np.abs(z - cv2.medianBlur(z, 5)) < k.rough_sig * (k.sigma0 + k.sigma_z2 * z * z)
        vv, uu = np.nonzero(ok); zz = z[vv, uu].astype(np.float64); zz = zz + k.z_short * zz * zz
        D = np.stack([(uu * s - K[0, 2]) / K[0, 0], (vv * s - K[1, 2]) / K[1, 1], np.ones(len(vv))], 1) @ R_wc.T
        iy, ix, h = self._candidates(p_wc, D, zz, k.sigma0 + k.sigma_z2 * zz * zz, own)
        hit = self._hits(t, iy, ix, h, k.l_hit, k.min_points, True)
        self._look_through(depth, K, R_wc, p_wc, hit)
        self._forget(p_wc[:2]); self._join(t)
        return len(iy)

    def update_tof(self, t: float, sensor: str, o, D, r) -> int:
        """One ToF frame: origin, unit zone directions (N, 3), ranges (N,), NaN = nothing or the robot itself."""
        k = self.k
        if not self.tof_due(t, sensor):
            return 0
        self._t_tof[sensor] = t; self.t_now = max(self.t_now, t); ok = np.isfinite(r) & (r < k.tof_max); r1 = r[ok]
        iy, ix, h = self._candidates(np.asarray(o, float), D[ok], r1, 0.02 + 0.05 * r1)           # noise and the zone's own width
        hit = self._hits(t, iy, ix, h, k.l_tof, 1, False)
        # a zone that reads farther looks through the cells only ToF has seen (a camera cell may be too small to turn a whole zone)
        c = np.argwhere((self.L > 0) & ~self.cam & ~hit)
        if len(c):
            X = self._points(c) - o; d = np.linalg.norm(X, axis=1); best = (X / d[:, None]) @ D.T; j = best.argmax(1)
            rj = np.where(np.isfinite(r[j]), r[j], 0.0); thru = (best[np.arange(len(j)), j] > math.cos(math.radians(3.0))) & (rj > d + 0.10 + 0.05 * d)
            self._lower(c[thru], k.l_tof)
        return len(iy)

    def _hits(self, t, iy, ix, h, dl, min_points, cam) -> np.ndarray:
        hit = np.zeros(self.spec.shape, bool)
        if len(iy):
            a, b, c, d = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1; sh = (b - a, d - c); j = (iy - a) * sh[1] + (ix - c); N = sh[0] * sh[1]
            cnt = np.bincount(j, minlength=N).reshape(sh).astype(np.float32); hs = np.bincount(j, weights=h, minlength=N).reshape(sh)
            hh = (cnt > 0) & (cv2.boxFilter(cnt, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) >= min_points)
            hit[a:b, c:d] = hh; i = np.nonzero(hit); m = (hs[hh] / cnt[hh]).astype(np.float32); first = self.n[i] == 0
            self.zm[i] = np.where(first, m, 0.7 * self.zm[i] + 0.3 * m); np.maximum.at(self.top, (iy, ix), h.astype(np.float32))
            self.t_hit[i] = t; self.n[i] += 1; self.L[i] = np.minimum(self.L[i] + dl, self.k.l_max); self.cam[i] |= cam
            new = hit & np.isinf(self.t0) & (self.L >= self.k.l_occ) & (self.n >= self.k.min_frames); self.t0[new] = t
        return hit

    def _points(self, c: np.ndarray) -> np.ndarray:
        """A point per cell at the mean height it was hit at, world."""
        x, y = self.spec.centre_of(c[:, 0], c[:, 1]); i = (c[:, 0], c[:, 1])
        return np.stack([x, y, self.floor_h[i] + self.zm[i]], 1)

    def _look_through(self, depth, K, R, p, hit) -> None:
        k = self.k; c = np.argwhere((self.L > 0) & ~hit)
        if not len(c):
            return
        X = (self._points(c) - p) @ R; z = X[:, 2]; ok = (z > k.z_min) & (z < k.z_max)
        u = np.round(K[0, 0] * X[:, 0] / np.maximum(z, 0.1) + K[0, 2]).astype(int); v = np.round(K[1, 1] * X[:, 1] / np.maximum(z, 0.1) + K[1, 2]).astype(int)
        H, W = depth.shape; ok &= (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2); c, z, u, v = c[ok], z[ok], u[ok], v[ok]
        if not len(c):
            return
        q = np.stack([depth[v + a, u + b] for a in (-2, 0, 2) for b in (-2, 0, 2)], 1); q = np.where(q > 0, q, np.nan)
        near = np.nanmin(np.where(np.isfinite(q), q, np.inf), 1); valid = np.isfinite(q).sum(1) >= 5
        self._lower(c[valid & (near > z + k.free_m + k.free_sig * (k.sigma0 + k.sigma_z2 * z * z))], k.l_free)

    def _lower(self, c, dl) -> None:
        i = (c[:, 0], c[:, 1]); self.L[i] -= dl
        self._drop(c[self.L[i] <= 0])

    def _drop(self, c) -> None:
        i = (c[:, 0], c[:, 1])
        if len(c):
            self.version += bool((self.cid[i] > 0).any())
            self.L[i] = 0; self.n[i] = 0; self.t0[i] = np.inf; self.cid[i] = 0; self.cam[i] = False; self.top[i] = 0

    def _forget(self, xy) -> None:
        iy, ix = self.spec.cell_of(*xy); r = int(self.k.window_m / 2 / self.spec.res); far = np.ones(self.spec.shape, bool)
        far[max(0, iy - r):max(0, iy + r + 1), max(0, ix - r):max(0, ix + r + 1)] = False
        self._drop(np.argwhere(far & (self.n > 0) & (self.cid == 0)))

    # ---- changes ------------------------------------------------------------------------------------------------------------
    def _join(self, t: float) -> None:
        k = self.k
        if 0 <= t - self._t_join < 0.5:
            return
        self._t_join = t; old = self.cid > 0
        ripe = (self.L >= k.l_occ) & (t - self.t0 >= k.change_s) & (self.n >= k.change_frames) & ~old
        # a movable part's believed place may have moved onto cells seen before: those are the part, neither a change nor a live mark
        if self.doors is not None and (self.n > 0).any():
            c = np.argwhere(self.n > 0); gone = self.doors.explains(self._points(c), k.part_tol_m); self._drop(c[gone]); i = tuple(c[gone].T)
            ripe[i] = False; old[i] = False
        if ripe.any() or old.any():
            r = max(1, int(round(k.join_m / self.spec.res / 2))); ker = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
            n, lab = cv2.connectedComponents(cv2.dilate((ripe | old).astype(np.uint8), ker), connectivity=8)
            for j in np.unique(lab[ripe]):
                new = ripe & (lab == j); ids = np.unique(self.cid[(lab == j) & old])
                if not len(ids):
                    if new.sum() < k.change_cells:
                        continue
                    ids = [self._next]; self.changes[self._next] = Change(self._next, float(self.t0[new].min())); self._next += 1
                self.cid[new] = ids[0]; self.version += 1                                       # joins the oldest object it touches
        for i in list(self.changes):
            c = np.argwhere(self.cid == i); ch = self.changes[i]
            ch.most = max(ch.most, len(c))
            if len(c) < 2 or (len(c) < k.gone_share * ch.most and t - self.t_hit[tuple(c.T)].max() >= k.rest_s):
                self._drop(c); del self.changes[i]; self.version += 1
                if ch.widest is not None:                       # with it the marks at its edge that never became part of it: hidden now, nothing would ever clear them (6e)
                    c = np.argwhere((self.n > 0) & (self.cid == 0) & (t - self.t_hit >= k.rest_s)); x, y = self.spec.centre_of(c[:, 0], c[:, 1])
                    self._drop(c[[cv2.pointPolygonTest(ch.widest, (float(a), float(b)), True) > -k.join_m for a, b in zip(x, y)]] if len(c) else c)
                continue
            if len(c) != ch.cells:
                x, y = self.spec.centre_of(c[:, 0], c[:, 1]); h = self.spec.res / 2
                P = np.concatenate([np.stack([x + a, y + b], 1) for a in (-h, h) for b in (-h, h)]).astype(np.float32)
                ch.cells = len(c); ch.centre = (float(x.mean()), float(y.mean())); ch.outline = cv2.convexHull(P)[:, 0]; ch.widest = ch.outline if len(c) >= ch.most else ch.widest; ch.top = float(self.top[tuple(c.T)].max())
                self.version += 1
