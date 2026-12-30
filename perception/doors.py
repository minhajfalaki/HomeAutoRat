"""Door state tracking: each door's joint value worked out from the robot's own depth images (SPEC_CHANGING_HOME 5c).

    layer = DoorLayer(models, static_points)                 # DoorModel list from the house model (sim/nav_bridge.py)
    layer.update(stamp, depth, K, R_wc, p_wc, own=mask)      # a depth frame and the ESTIMATED camera pose at its stamp
    layer.q_map()                                            # joint values for the navigation map
    layer.state(name, t)                                     # DoorState: value, sigma, confidence, support, when last seen

House-agnostic; no simulator, no true pose, no true joint value (tests/test_perception_no_truth.py, tests/test_doors.py).

Fit. A door is one number q (angle or slide), so its belief is a histogram over the joint's range. A frame's rays that cross
the door's swept volume are intersected with the leaf (its opaque boxes) at every q, and each measured depth z is compared with the
depth d(q) the leaf would have on that ray:
  z ~ d(q)      the leaf explains the point: log-likelihood -r^2 / 2 sigma^2, never below `ll_miss`;
  z beyond d(q) the ray went through where the leaf would be: `ll_miss`;
  z before d(q), or the ray misses the leaf: q says nothing about it. The point is explained by the static house if the house map has a
                surface there, or another door's leaf stands there as far as the layer knows (0); it is unexplained otherwise (`ll_unknown`).
So a hidden door gains and loses nothing, and seeing through an empty doorway rules the closed door out. Pixels are not independent and share
the pose error, hence the cap on what one frame may say (`px_per_sample`, `max_samples`). That shared error (the pose, and stereo reading short far
away) shifts the whole leaf, so a frame's likelihood is blurred by it (`bias0`, `bias_z2`, over the lever arm of the points seen: a far view, or a
sliver next to the hinge, says less than a near one). It stays the same while the camera stays where it is, so a frame counts in full only after the camera has moved by `fresh_m`.
Glass is seen through by the stereo camera, so only a door's opaque parts are fitted to depth. A door whose leaf is glass (`pane`) is fitted
to the ToF ranges instead (`update_tof`), by the same rule on the whole pane.

Between updates the belief leaks towards uniform (`forget_per_s`): someone may have moved the door. The reported value is kept while out of view,
and its sigma grows with time.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass
class DoorModel:
    """From the house model: the moving part at q = 0, turned about (or slid along) `axis` by q."""
    name: str
    kind: str                       # "hinge" | "slide"
    pivot: np.ndarray               # (3,) a point on the hinge line, world
    axis: np.ndarray                # (3,) unit, world
    q_range: tuple[float, float]
    centre: np.ndarray              # (B, 3) opaque boxes at q = 0, world
    rot: np.ndarray                 # (B, 3, 3)
    half: np.ndarray                # (B, 3)
    q_init: float = 0.0             # last known state, from the house model
    tracked: bool = True            # False: stays at its last known state
    pane: tuple | None = None       # (centre, rot, half) of the whole leaf where it is see-through: fitted to ToF, not to depth
    whole: tuple | None = None      # (centre, rot, half) of every visible or solid piece, handles too: what the part can explain (perception/obstacles.py)

    def pose(self, q: float) -> tuple[np.ndarray, np.ndarray]:
        """(rotation, translation) of the moving part at q relative to q = 0: x -> R x + t."""
        if self.kind == "slide":
            return np.eye(3), self.axis * q
        x, y, z = self.axis; c, s = math.cos(q), math.sin(q); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        R = np.eye(3) + s * K + (1 - c) * K @ K
        return R, self.pivot - R @ self.pivot


@dataclasses.dataclass
class DoorParams:                    # all tuning; the runs they were tuned on are in docs/report.md, 5c
    step_rad: float = math.radians(1.5)      # histogram step
    step_m: float = 0.01
    every_s: float = 0.2                     # at most this often a frame is asked for and fitted
    z_max: float = 3.3                       # m, the leaf is fitted up to here (the camera's ideal range is 3 m)
    max_rays: int = 1200                     # per door and frame
    sigma0: float = 0.02                     # m, depth residual: pose error and model error ...
    sigma_z2: float = 0.010                  # ... plus stereo noise, m at 1 m, growing with the distance squared (0.2 px of disparity)
    z_short: float = 0.003                   # stereo reads short by this much x distance squared (m at 1 m)
    ll_miss: float = -4.0
    ll_unknown: float = -3.0
    px_per_sample: float = 20.0              # this many leaf pixels count as one independent sample ...
    max_samples: float = 60.0                # ... up to this many per frame
    tof_sigma0: float = 0.02                 # m, a ToF zone's residual; its noise is a share of the range
    tof_sigma_r: float = 0.02
    tof_weight: float = 0.4                  # samples one zone counts for
    tof_every_s: float = 0.1                 # per sensor
    tof_min_support: int = 3                 # zones on the pane
    bias0: float = 0.015                     # m, error shared by all points of a frame ...
    bias_z2: float = 0.008                   # ... plus this at 1 m, growing with the distance squared
    tof_bias: float = 0.01                   # m, the same for a ToF frame
    max_bias_rad: float = 0.16               # a frame whose shared error could turn the leaf by more than this adds to the belief but publishes no value
    fresh_m: float = 0.5                     # m the camera must move for a frame to be new evidence in full ...
    stale_weight: float = 0.3                # ... and what it counts for without any movement (exponent of its likelihood)
    min_support: int = 300                   # pixels on the leaf for a frame to count as seeing the door ...
    min_match: float = 0.6                   # ... and this share of the leaf's unhidden pixels must be where the leaf is
    min_shown: float = 0.25                  # ... and at least this share of its rays must not be stopped by something in front: past another door's edge, a few stray pixels fit any angle
    forget_per_s: float = 0.02
    p_floor: float = math.exp(-12.0)         # no bin falls further below the best one: a moved door is picked up in a few frames
    prior_known: float = 0.5                 # weight of the last known state in the first belief; the rest is uniform
    prior_sigma_steps: float = 3.0
    window_steps: int = 6                    # the value is the mean over the best bin +- this many
    conf_min: float = 0.8                    # share of the belief in that window to accept the value
    left_mass: float = 0.1                   # with less than this around the value held ...
    left_any: bool = True                    # any point on the leaf then counts as support, also where the closed leaf is part of the house
    conf_left: float = 0.6                   # ... this is enough for a new one
    sigma_floor_rad: float = math.radians(1.0)
    sigma_floor_m: float = 0.01
    grow_rad: float = math.radians(0.3)      # sigma growth out of view, per sqrt(s)
    grow_m: float = 0.002
    map_step_rad: float = math.radians(2.0)  # the map's copy moves only by more than this (no replanning on jitter)
    map_step_m: float = 0.015
    other_leaf_m: float = 0.04               # a point this close to a neighbouring door's believed leaf is explained by it
    explain_sig: float = 2.0                 # a point this many sigma of its range from a mapped surface, along its ray, is explained by it (camera only)
    static_voxel: float = 0.03               # a point within 1-2 of these of a mapped surface is explained by the house


@dataclasses.dataclass
class DoorState:
    q: float
    sigma: float
    conf: float
    support: int                 # pixels on the leaf in the last frame that saw it
    t_seen: float | None         # None: never seen, q is the house model's value


class _Door:
    def __init__(self, mdl: DoorModel, k: DoorParams):
        self.m = mdl
        lo, hi = mdl.q_range; hinge = mdl.kind == "hinge"
        self.qs = np.linspace(lo, hi, max(2, int(math.ceil((hi - lo) / (k.step_rad if hinge else k.step_m))) + 1))
        self.step = self.qs[1] - self.qs[0]
        T = [mdl.pose(q) for q in self.qs]
        c, r, h = mdl.pane if mdl.pane is not None else (mdl.centre, mdl.rot, mdl.half)
        self.rot = np.stack([R @ r for R, _ in T]).astype(np.float32)                             # (Q, B, 3, 3)
        self.cen = np.stack([c @ R.T + t for R, t in T]).astype(np.float32)                       # (Q, B, 3)
        self.half = h.astype(np.float32)
        s = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        pick = np.unique(np.linspace(0, len(self.qs) - 1, 9).astype(int))
        self.corners = np.concatenate([self.cen[i, b] + (s * h[b]) @ self.rot[i, b].T for i in pick for b in range(len(h))])
        self.floor = k.sigma_floor_rad if hinge else k.sigma_floor_m
        self.grow = k.grow_rad if hinge else k.grow_m
        self.map_step = k.map_step_rad if hinge else k.map_step_m
        self.tell(mdl.q_init, k)

    def tell(self, q: float, k: DoorParams) -> None:
        g = np.exp(-0.5 * ((self.qs - q) / (k.prior_sigma_steps * self.step)) ** 2)
        self.p = k.prior_known * g / g.sum() + (1 - k.prior_known) / len(self.qs)
        self.q = self.q_map = float(q); self.sigma = k.prior_sigma_steps * self.step; self.conf = k.prior_known
        self.support = 0; self.t_seen = None; self.t_upd = None; self.o_upd = None; self.t_tof = {}


class DoorLayer:
    def __init__(self, models: list[DoorModel], static_points: np.ndarray | None = None, params: DoorParams | None = None):
        self.k = params or DoorParams()
        self.models = models
        self.doors = {m.name: _Door(m, self.k) for m in models if m.tracked and len(m.half) and m.q_range[1] > m.q_range[0]}
        self._fixed = {m.name: float(m.q_init) for m in models if m.name not in self.doors}
        # doors whose swept volumes touch: one's leaf must not be taken for the other's (double doors)
        box = {m.name: self._sweep_box(m) for m in models if len(m.half)}
        self._near = {n: [m for m in models if m.name != n and m.name in box and np.all(box[m.name][0] < box[n][1] + 0.05) and np.all(box[m.name][1] > box[n][0] - 0.05)]
                      for n in self.doors}
        self.watch: set = set(); self._reach: dict = {}; self._grid = None; self.extra_static = np.zeros((0, 3))       # house surfaces the map file leaves out (fixed panes)
        if static_points is not None:
            self.set_static(static_points)

    @staticmethod
    def _boxes(m: DoorModel):
        return m.pane if m.pane is not None else (m.centre, m.rot, m.half)

    def _sweep_box(self, m: DoorModel):
        c, r, h = self._boxes(m); s = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        P = np.concatenate([c[b] + (s * h[b]) @ r[b].T for b in range(len(h))])
        A = np.concatenate([P @ R.T + t for R, t in (m.pose(q) for q in np.linspace(*m.q_range, 13))])
        return A.min(0), A.max(0)

    # ---- set-up ------------------------------------------------------------------------------------------------------
    def set_static(self, P: np.ndarray) -> None:
        """The house map's surface points: what explains a depth point without any door."""
        P = np.concatenate([P, self.extra_static])
        v = self.k.static_voxel; self._lo = P.min(0) - 2 * v
        i = np.floor((P - self._lo) / v).astype(int); g = np.zeros(i.max(0) + 3, bool); g[tuple(i.T)] = True
        for ax in range(3):
            g = g | np.roll(g, 1, ax) | np.roll(g, -1, ax)
        self._grid = g

    def reset(self) -> None:
        """Back to the house model's states: a new start, not a new task."""
        for d in self.doors.values():
            d.tell(d.m.q_init, self.k)
        self._fixed.update({m.name: float(m.q_init) for m in self.models if m.name in self._fixed})

    def tell(self, name: str, q: float) -> None:
        """Set a door's last known state from outside (a test's stated starting condition, or the owner)."""
        if name in self.doors:
            self.doors[name].tell(q, self.k)
        else:
            self._fixed[name] = float(q)

    # ---- queries -----------------------------------------------------------------------------------------------------
    def q_map(self) -> dict[str, float]:
        return {**self._fixed, **{n: d.q_map for n, d in self.doors.items()}}

    def state(self, name: str, t: float | None = None) -> DoorState:
        d = self.doors[name]
        gap = 0.0 if t is None or d.t_seen is None else max(0.0, t - d.t_seen)
        return DoorState(d.q, math.hypot(d.sigma, d.grow * math.sqrt(gap)), d.conf, d.support, d.t_seen)

    def in_view(self, K, shape, R_wc, p_wc) -> list[str]:
        """Doors any part of whose swept volume could be in this view (walls are not considered)."""
        return [n for n, d in self.doors.items() if d.m.pane is None and self._rect(d, K, shape, R_wc, p_wc) is not None]

    def _rect(self, d: _Door, K, shape, R_wc, p_wc):
        """Pixel rectangle (u0, v0, u1, v1) of the swept volume, None if out of view or range. Camera axes: x right, y down, z ahead."""
        c = (d.corners - p_wc) @ R_wc
        z = c[:, 2]
        if z.max() < 0.2 or z.min() > self.k.z_max:
            return None
        h, w = shape
        if z.min() < 0.1:                    # reaches behind the camera: clip the corners to just in front of it (a wide rectangle)
            z = np.maximum(z, 0.1)
        u = K[0, 0] * c[:, 0] / z + K[0, 2]; v = K[1, 1] * c[:, 1] / z + K[1, 2]
        u0, u1 = max(0, int(u.min())), min(w, int(u.max()) + 1); v0, v1 = max(0, int(v.min())), min(h, int(v.max()) + 1)
        return (u0, v0, u1, v1) if u1 - u0 > 2 and v1 - v0 > 2 else None

    # ---- the fit -----------------------------------------------------------------------------------------------------
    def update(self, t: float, depth: np.ndarray, K, R_wc, p_wc, own=None) -> list[str]:
        """One depth frame (m, 0 = invalid) with the estimated camera pose at its stamp. own(P_cam) -> bool mask of points on the robot
        itself (camera frame). Returns the names of the doors it saw."""
        K = np.asarray(K, float); R_wc = np.asarray(R_wc, float); p_wc = np.asarray(p_wc, float)
        return [n for n, d in self.doors.items() if d.m.pane is None and self._fit(d, t, depth, K, R_wc, p_wc, own)]

    def update_tof(self, t: float, sensor: str, o, D, r) -> list[str]:
        """One ToF frame at the estimated pose: origin (3,), unit zone directions (N, 3), ranges (N,) with NaN where nothing came back (no
        evidence). Only doors with a see-through leaf use it, and those in `watch`: a door the robot pushes is too close for the camera."""
        k = self.k; out = []; ok = np.isfinite(r)
        for n, d in self.doors.items():
            if (d.m.pane is None and n not in self.watch) or t - d.t_tof.get(sensor, -1e9) < k.tof_every_s - 1e-6 or not ok.any():
                continue
            o32, D32, z = np.asarray(o, np.float32), np.asarray(D, np.float32)[ok], np.asarray(r, np.float32)[ok]
            dl = self._leaf_depth(d, o32, D32); dl[dl > k.z_max] = np.inf
            use = np.isfinite(dl).any(0)
            if not use.any():
                continue
            d.t_tof[sensor] = t
            if self._bayes(d, t, o32, D32[use], z[use], dl[:, use], np.hypot(k.tof_sigma0, k.tof_sigma_r * z[use]), lambda _: k.tof_weight, 1, k.tof_min_support, lambda _: k.tof_bias):
                out.append(n)
        return out

    def _fit(self, d: _Door, t, depth, K, R_wc, p_wc, own) -> bool:
        k = self.k
        r = self._rect(d, K, depth.shape, R_wc, p_wc)
        if r is None:
            return False
        u0, v0, u1, v1 = r
        s = max(1, int(math.ceil(math.sqrt((u1 - u0) * (v1 - v0) / k.max_rays))))
        z = depth[v0:v1:s, u0:u1:s]; vv, uu = np.nonzero(z > 0)
        if len(vv) < 5:
            return False
        z = z[vv, uu].astype(np.float32)
        Dc = np.stack([(uu * s + u0 - K[0, 2]) / K[0, 0], (vv * s + v0 - K[1, 2]) / K[1, 1], np.ones(len(vv))], 1)
        if own is not None:
            near = z < 1.0                                        # the robot's own parts are all closer than this
            if near.any():
                keep = np.ones(len(z), bool); keep[near] = ~own(Dc[near] * z[near, None])
                z, Dc = z[keep], Dc[keep]
        z = z + k.z_short * z * z
        Dw = (Dc @ R_wc.T).astype(np.float32)
        dl = self._leaf_depth(d, p_wc.astype(np.float32), Dw)     # (Q, N): depth of the leaf on each ray, inf = missed
        dl[dl > k.z_max] = np.inf
        use = np.isfinite(dl).any(0)
        if use.sum() < 5:
            return False
        z, Dw, dl = z[use], Dw[use], dl[:, use]
        # px: pixels the leaf can cover in this view -> weight of one ray
        weight = lambda n_hit: min((px := n_hit * s * s) / k.px_per_sample, k.max_samples) / px * s * s
        return self._bayes(d, t, p_wc, Dw, z, dl, np.hypot(k.sigma0, k.sigma_z2 * z * z), weight, s * s, k.min_support, lambda zm: math.hypot(k.bias0, k.bias_z2 * zm * zm))

    def _bayes(self, d: _Door, t, o, D, z, dl, sig, weight, unit: int, min_support: int, bias) -> bool:
        """Rays (origin o, directions D, measured z) and the leaf's distance dl (Q, N) along them -> belief and estimate."""
        k = self.k
        # explained: the house has a surface on the ray within the noise of the range (far off, a wall's points scatter by more than a voxel)
        known = np.zeros(len(z), bool)
        for e in (np.linspace(-k.explain_sig, k.explain_sig, 9) if d.m.pane is None and k.explain_sig > 0 else (0.0,)):
            known[~known] = self._explained(o + D[~known] * (z + e * sig)[~known, None], d.m.name)
        base = np.where(known, 0.0, k.ll_unknown).astype(np.float32)
        hit = np.isfinite(dl); res = np.where(hit, z - dl, 0.0)
        g = np.maximum(-0.5 * (res / sig) ** 2, k.ll_miss)
        ll = np.where(hit, np.where(res >= 0, g, np.maximum(g, base)), base) - base
        L = weight(float(hit.sum(1).max())) * ll.sum(1)
        # leak since the last update, then Bayes
        n = len(d.qs); dt = 0.0 if d.t_upd is None else max(0.0, t - d.t_upd)
        lam = 1 - math.exp(-k.forget_per_s * dt)
        p = (1 - lam) * d.p + lam / n
        f = np.maximum(np.exp(L - L.max()), k.p_floor); best = int(L.argmax()); on = hit[best] & (np.abs(res[best]) < 3 * sig)
        w = bias(float(np.median(z[on])) if on.any() else k.z_max) / d.step
        if d.m.kind == "hinge":            # the lever arm: how far from the hinge line the points on the leaf are (a sliver at the hinge says little)
            a = o + D[on] * z[on, None] - d.m.pivot; a = a - np.outer(a @ d.m.axis, d.m.axis)
            w /= max(0.05, float(np.sqrt((a ** 2).sum(1).mean()))) if on.any() else 0.05
        moved = np.inf if d.o_upd is None or t - d.t_upd > 5.0 else float(np.linalg.norm(o - d.o_upd))
        weight_t = min(1.0, k.stale_weight + moved / k.fresh_m); d.o_upd = np.array(o, float)
        vague = d.m.kind == "hinge" and w * d.step > k.max_bias_rad
        r = int(math.ceil(3 * w))
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / max(w, 1e-3)) ** 2)
        f = np.convolve(np.pad(f, r, mode="edge"), g / g.sum(), mode="valid")
        p = p * (f / f.max()) ** weight_t
        p /= p.max(); p = np.maximum(p, k.p_floor); d.p = p / p.sum(); d.t_upd = t
        i = int(d.p.argmax()); a, b = max(0, i - k.window_steps), min(n, i + k.window_steps + 1)
        pw = d.p[a:b]; conf = float(pw.sum()); q = float(pw @ d.qs[a:b] / conf)
        # the belief has left the value held: a less certain new one is better than a wrong old one
        left = float(d.p[np.abs(d.qs - d.q) <= (k.window_steps + 0.5) * d.step].sum()) < k.left_mass
        on = hit[i] & (np.abs(res[i]) < 3 * sig); support = int((on if left and k.left_any else on & (base < 0)).sum()) * unit   # points only the leaf explains (a closed front is part of the house: any point, once the old value is ruled out)
        shown = hit[i] & (res[i] > -3 * sig)                      # leaf rays that nothing in front stopped
        match = int(on.sum()) / max(1, int(shown.sum()))
        hidden = d.m.pane is None and unit > 1 and shown.sum() < k.min_shown * hit[i].sum()      # camera only: a ToF zone on a watched door is close by
        if vague or conf < (k.conf_left if left else k.conf_min) or support < min_support or match < k.min_match or hidden:
            d.conf = conf if support >= min_support else d.conf
            return False
        d.q, d.conf, d.support, d.t_seen = q, conf, support, t
        d.sigma = math.hypot(math.sqrt(float(pw @ (d.qs[a:b] - q) ** 2) / conf), d.floor)
        if abs(q - d.q_map) > d.map_step:
            d.q_map = q
        return True

    @staticmethod
    def _leaf_depth(d: _Door, o: np.ndarray, D: np.ndarray) -> np.ndarray:
        """Depth along the optical axis at which each ray o + z D (N, 3) enters the leaf, at every q: (Q, N), inf where it misses."""
        out = np.full((len(d.qs), len(D)), np.inf, np.float32)
        for b, h in enumerate(d.half):
            R = d.rot[:, b]
            ol = np.einsum("qij,qi->qj", R, o - d.cen[:, b])[:, None]          # origin and directions in the box's axes
            Dl = np.matmul(D[None], R)
            Dl = np.where(np.abs(Dl) < 1e-9, np.float32(1e-9), Dl)
            t1, t2 = (-h - ol) / Dl, (h - ol) / Dl
            lo = np.minimum(t1, t2).max(-1); hi = np.maximum(t1, t2).min(-1)
            out = np.minimum(out, np.where((hi >= lo) & (lo > 0.05), lo, np.inf))
        return out

    def explains(self, P: np.ndarray, tol: float, D: np.ndarray | None = None, reach: np.ndarray | None = None) -> np.ndarray:
        """Which world points lie within `tol` of a movable part at its believed position (for a tracked door also 2 sigma, at most 10 deg or 10 cm, to
        either side). D, reach: also within `reach` along the ray directions D."""
        out = np.zeros(len(P), bool)
        Q = [P] if D is None else [P + (f * reach)[:, None] * D for f in (-1.0, -0.5, 0.0, 0.5, 1.0)]
        for m in self.models:
            c, r, h = m.whole if m.whole is not None else self._boxes(m)
            if m.name not in self._reach:
                self._reach[m.name] = self._sweep_box(dataclasses.replace(m, pane=(c, r, h)))
            lo, hi = self._reach[m.name]; pad = tol + (0.0 if reach is None or not len(reach) else float(reach.max())) + 0.02
            s = np.flatnonzero(~out & np.all((P > lo - pad) & (P < hi + pad), 1))
            if not len(s):
                continue
            d = self.doors.get(m.name); q = d.q if d else self._fixed[m.name]
            w = 0.0 if d is None else min(2 * d.sigma, math.radians(10) if m.kind == "hinge" else 0.10)
            for qq in ((q,) if w == 0 else (q - w, q - w / 2, q, q + w / 2, q + w)):
                R, t = m.pose(qq)
                for X in Q:
                    Y = (X[s] - t) @ R
                    for b in range(len(h)):
                        out[s] |= np.all(np.abs((Y - c[b]) @ r[b]) <= h[b] + tol, 1)
        return out

    def _explained(self, P: np.ndarray, name: str) -> np.ndarray:
        by_door = np.zeros(len(P), bool)
        for m in self._near[name]:
            c, r, h = self._boxes(m); T, t = m.pose(self.doors[m.name].q if m.name in self.doors else self._fixed[m.name]); X = (P - t) @ T
            for b in range(len(h)):
                by_door |= np.all(np.abs((X - c[b]) @ r[b]) <= h[b] + self.k.other_leaf_m, 1)
        if self._grid is None:
            return by_door
        i = np.floor((P - self._lo) / self.k.static_voxel).astype(int)
        ok = np.all((i >= 0) & (i < self._grid.shape), 1); out = np.zeros(len(P), bool)
        out[ok] = self._grid[tuple(i[ok].T)]
        return out | by_door
