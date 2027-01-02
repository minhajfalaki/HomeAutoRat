"""Map matching: depth from the stereo camera aligned against the known house map (SPEC_PERCEPTION 4e).

    ref = ReferenceMap.load("map/reference_cloud.ply")          # points + normals on the static surfaces (tools/build_reference_map.py)
    mm = MapMatcher(ref, robot.cam, MatchParams())
    q = mm.live_cloud(depth, K)                                  # camera-frame cloud: 0.3-3 m, 2.5 cm voxels, outliers removed
    r = mm.match(stamp, q, p_base, R_base, sigma_xy, sigma_yaw)  # ICP seeded with the filter's pose at the frame's stamp
    if r.ok: ekf.pose_fix(r.t, r.p, r.R, r.cov)                  # the base pose and its 6x6 covariance (filter convention)

House-agnostic: the map is a file; nothing here knows rooms or coordinates.

Steps (each value is in MatchParams, all tuning unless the spec gives it):
  live cloud   stereo depth between 0.3 and 3 m (spec), every `pixel_step`-th pixel, back-projected with the camera's
               intrinsics; 2.5 cm voxels (spec: 2-3 cm, the centroid of each voxel); statistical outlier removal (a point whose
               mean distance to its `outlier_nb` neighbours is more than `outlier_std` standard deviations above the mean).
  glass        points at or behind a fixed glass pane of the house model (`set_glass`), seen from the filter's pose, are left out: the map has no
               glass, stereo looks through it, and what it returns for the open air behind a railing or a window is made up. Without this a view
               out over a glass railing failed every match, and the robot was called lost while it was 1 cm off (SPEC_CHANGING_HOME 5f).
  doors        points on a door or another moving part, where it is believed to be (`set_moving`), that find nothing in the map are no misses: the map has no doors. They are left
               out of the two shares below, not of the alignment. Without this a robot beside a half-open door, its leaf filling the picture, was called lost while it was 2 cm
               off (SPEC_HOUSE_STANDARD 6e). Not while the filter is unsure of the pose: then it is not known what is a door.
  seed         the cloud in the world with the filter's pose at the frame's stamp: q_w = R_b (R_bc q + p_bc) + p_b.
  ICP          Open3D point-to-plane ICP against the map's points near the cloud (its bounding box + `crop_margin`), with the
               correspondence distance shrinking 20 -> 10 -> 5 cm (spec) and a Tukey biweight kernel on the point-to-plane
               residual (scale `tukey_frac` x the stage's distance): a point on an open door or on furniture missing from the map
               finds no plane within the distance, or is down-weighted to zero, instead of pulling the result (spec: robust kernel).
               While the filter is unsure (start-up: sigma above `wide_sigma_xy` / `wide_sigma_yaw`), the search widens: seeds at
               several headings across +-3 sigma and wider first stages (`wide_dists`), the best fitness kept.
  covariance   from the Gauss-Newton information of the final alignment, H = sum w J^T J with J = [n^T, ((q - p_b) x n)^T]
               (a correction dt, dphi about the base: q -> p_b + exp(dphi)(q - p_b) + dt), normalised by the total weight, times
               the residual variance / `n_eff`. The thousands of points are not independent: one match's error is mostly a bias
               shared by all its points (the stereo depth's few-mm shortfall at 1.25-2 m, the voxels' centroids at edges), so it
               does not shrink with the point count; `n_eff` (tuning, on the walks' fix NEES) is the effective number of
               independent points. And the bias stays while the view stays similar: at 2 Hz the filter would average
               consecutive fixes as if independent, and it came out overconfident in position (NEES of x, y, heading 8.3-8.6
               against 3 with n_eff = 1). So each fix's covariance is also multiplied by `seq_inflate`, the number of fixes
               that share one bias (decision 98).
  weak axes    the information's eigen-decomposition in scaled units (rotation times `lever_m`), divided by the number of points:
               an eigenvalue below `weak_frac` means the scene does not pin that direction down (a corridor: along it; a wall
               ahead: sideways along the wall). Along such a direction the correction is dropped ("solution remapping", Zhang,
               Kaess & Singh, "On degeneracy of optimization-based state estimation problems", ICRA 2016) and the covariance
               set to `weak_sigma` (inflated), so the filter keeps its own estimate there.
  accept       fitness (share of points with a map point within 5 cm) >= `fitness_min`; the same share among the points that
               are not on the floor (those not matched to a horizontal map surface) >= `struct_min`: the floor matches at any
               x, y, so a wrong alignment that keeps the floor can still reach a high overall fitness (a synthetic room, seeded
               0.5 m off, stopped 0.45 m off at fitness 0.61); inlier RMSE <= `rmse_max`, at least
               `min_points`, and a plausible correction: under 0.3 m and 10 deg (spec), or 3 sigma of the filter's own
               uncertainty when that is larger (start-up).
The filter's chi-square gate then checks the fix against its own state.

Output pose and covariance in the filter's convention (perception/ekf.py pose_fix): position in world axes, orientation
R = R_hat exp(dth) with dth in base axes.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

DEG = math.pi / 180.0


# ---- PLY (binary, points + normals) ------------------------------------------------------------------------------
def write_ply(path, P, N, comments=()) -> None:
    P = np.asarray(P, np.float32); N = np.asarray(N, np.float32)
    hdr = ["ply", "format binary_little_endian 1.0"] + [f"comment {c}" for c in comments] + [
        f"element vertex {len(P)}", "property float x", "property float y", "property float z",
        "property float nx", "property float ny", "property float nz", "end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode("ascii"))
        f.write(np.hstack([P, N]).astype("<f4").tobytes())


def read_ply(path):
    """(points (n, 3) float32, normals (n, 3) float32, header comments) of a file written by write_ply."""
    with open(path, "rb") as f:
        comments, n = [], None
        line = f.readline().decode("ascii").strip()
        if line != "ply":
            raise ValueError(f"{path}: not a PLY file")
        props = []
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("comment "):
                comments.append(line[8:])
            elif line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        if props != ["x", "y", "z", "nx", "ny", "nz"] or n is None:
            raise ValueError(f"{path}: expected float x y z nx ny nz")
        a = np.frombuffer(f.read(n * 24), "<f4").reshape(n, 6)
    return a[:, :3].copy(), a[:, 3:].copy(), comments


# ---- the map -----------------------------------------------------------------------------------------------------------
class ReferenceMap:
    """The reference cloud, bucketed into `tile` x `tile` m columns so the points near a live cloud are found quickly."""

    def __init__(self, P, N, tile: float = 1.0, z_max: float | None = None):
        P = np.asarray(P, np.float64); N = np.asarray(N, np.float64)
        if z_max is not None:
            k = P[:, 2] <= z_max; P, N = P[k], N[k]
        self.tile = float(tile)
        key = np.floor(P[:, :2] / self.tile).astype(np.int64)
        order = np.lexsort((key[:, 1], key[:, 0]))
        self.P, self.N, key = P[order], N[order], key[order]
        uk, start, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
        self.cells = {(int(a), int(b)): (int(s), int(s + c)) for (a, b), s, c in zip(uk, start, cnt)}
        self.lo, self.hi = self.P.min(0), self.P.max(0)

    @classmethod
    def load(cls, path, **kw) -> "ReferenceMap":
        P, N, _ = read_ply(path)
        return cls(P, N, **kw)

    def crop(self, lo, hi):
        """Points and normals inside the axis-aligned box [lo, hi]."""
        i0 = np.floor(np.asarray(lo[:2]) / self.tile).astype(int); i1 = np.floor(np.asarray(hi[:2]) / self.tile).astype(int)
        sl = [self.cells[(a, b)] for a in range(i0[0], i1[0] + 1) for b in range(i0[1], i1[1] + 1) if (a, b) in self.cells]
        if not sl:
            return np.zeros((0, 3)), np.zeros((0, 3))
        idx = np.concatenate([np.arange(s, e) for s, e in sl])
        P = self.P[idx]
        k = np.all((P >= lo) & (P <= hi), axis=1)
        return P[k], self.N[idx][k]


# ---- parameters and result -----------------------------------------------------------------------------------------
@dataclasses.dataclass
class MatchParams:
    z_range: tuple = (0.3, 3.0)            # m, depth used (spec 4e step 2)
    voxel: float = 0.025                   # m (spec: 2-3 cm)
    pixel_step: int = 2                    # every 2nd pixel in each direction before the voxels (speed; tuning)
    outlier_nb: int = 16                   # statistical outlier removal (tuning)
    outlier_std: float = 2.0
    min_points: int = 300                  # fewer: no match (tuning)
    glass_m: float = 0.10                  # m: this close before a glass pane counts as on it (stereo noise at 3 m; set by hand)
    glass_min_points: int = 1500           # with points left out for glass, fewer than this is no match: a lost robot's 439 points "fitted" (tuning,
                                           # on two recordings looking out through glass, noise seed 20)
    dists: tuple = (0.20, 0.10, 0.05)      # m, correspondence distance per stage (spec: 20 cm -> 5 cm)
    iters: tuple = (12, 10, 10)            # ICP iterations per stage (tuning)
    tukey_frac: float = 0.5                # Tukey scale = this x the stage's distance (tuning)
    crop_margin: float = 0.5               # m around the live cloud's bounding box (tuning: > the largest correction)
    fitness_min: float = 0.6               # share of points with a map point within the last distance (tuning)
    struct_min: float = 0.35               # the same share among points not matched to a horizontal surface (tuning: good
                                           # matches 0.69 median, 1st percentile 0.28-0.46 on the walks; the synthetic stuck
                                           # match 0.21)
    struct_n_min: int = 100                # fewer such points: the view is all floor, the test is skipped (weak axes then)
    horiz_nz: float = 0.9                  # |normal z| above this: a horizontal map surface
    rmse_max: float = 0.03                 # m, inlier RMSE at the last stage (tuning; 18-23 mm on good matches: depth noise)
    max_dp: float = 0.30                   # m, plausible correction (spec)
    max_dth: float = 10.0 * DEG            # (spec)
    lever_m: float = 1.0                   # m: rotation x this, to compare it with translation (weak-axis test)
    weak_frac: float = 0.01                # normalised information below this along an eigenvector = weak (tuning)
    weak_sigma: float = 1.0                # sigma along a weak direction (m, or rad x lever_m): no information
    n_eff: float = 1.0                     # effective independent points of one match (tuning: fix NEES 1.7-2.6 vs 6)
    seq_inflate: float = 10.0              # fixes that share one bias: 2 Hz x about 5 s (tuning, on the filter's NEES)
    pos_floor: float = 0.002               # m, added in quadrature per axis (tuning)
    rot_floor: float = 0.05 * DEG          # rad
    wide_sigma_xy: float = 0.10            # m: above this (or the yaw below), the wide start-up search (tuning)
    wide_sigma_yaw: float = 3.0 * DEG
    wide_dists: tuple = (0.6, 0.35, 0.20)  # m, its first stages before `dists`
    wide_step: float = 5.0 * DEG           # heading step of its seeds across +-3 sigma
    wide_max: float = 30.0 * DEG           # at most +- this
    wide_xy: float = 0.25                  # m, position offsets of the second pass (tuning)
    wide_thin: int = 4                     # its wide stages use every 4th live and map point (speed: a start-up match must
                                           # finish well inside the filter's 1 s history)


@dataclasses.dataclass
class MatchResult:
    t: float
    ok: bool
    reason: str                    # '' accepted; few_points, no_map, fitness, rmse, implausible
    p: np.ndarray | None = None    # measured base position (world)
    R: np.ndarray | None = None    # measured base orientation (base -> world)
    cov: np.ndarray | None = None  # 6x6: position (world), orientation (base axes, right perturbation); for the filter
    cov_single: np.ndarray | None = None   # the same without seq_inflate: one fix's own error (the innovation test)
    fitness: float = 0.0
    fitness_struct: float = float("nan")   # fitness among points not matched to a horizontal surface
    rmse: float = float("nan")
    n_points: int = 0
    n_map: int = 0
    dp: float = 0.0                # applied correction: translation (m) and rotation (rad), weak directions dropped
    dth: float = 0.0
    dp_raw: float = 0.0            # before the weak directions were dropped
    dth_raw: float = 0.0
    eig: np.ndarray | None = None  # normalised information eigenvalues (scaled units), ascending
    weak: list = dataclasses.field(default_factory=list)   # weak directions: 6-vectors (dt, lever x dphi) in world axes
    wide: bool = False             # the start-up search ran
    compute_s: float = 0.0
    seed_p: np.ndarray | None = None     # the seed (the filter's pose at the frame's stamp)
    seed_R: np.ndarray | None = None
    corr_raw: np.ndarray | None = None   # ICP's own correction (dt, dphi; world axes, about the base) before the weak drop
    applied: bool = False          # set by perception.estimate: the filter accepted the fix ...
    filter_reason: str = ""        # ... or why not (innovation, chi2, late)
    nis_single: float = float("nan")   # the innovation test's NIS (6 dof)
    nis: float = float("nan")


def _o3d():
    import open3d as o3d
    return o3d


# ---- the matcher ----------------------------------------------------------------------------------------------------------
class MapMatcher:
    def __init__(self, ref: ReferenceMap, cam_mount, params: MatchParams | None = None):
        self.ref = ref; self.k = params or MatchParams()
        self.R_bc = np.asarray(cam_mount.R, float); self.p_bc = np.asarray(cam_mount.p, float)
        self._grid = None; self._glass = None; self._moving = None

    def set_glass(self, T) -> None:
        """T (n, 3, 3): world triangles of the house's fixed see-through surfaces."""
        T = np.asarray(T, np.float32); self._glass = None
        if len(T):
            o3d = _o3d(); self._glass = o3d.t.geometry.RaycastingScene(nthreads=1)
            self._glass.add_triangles(T.reshape(-1, 3).copy(), np.arange(3 * len(T), dtype=np.uint32).reshape(-1, 3))

    def set_moving(self, on_part) -> None:
        """on_part(world points) -> which of them lie on a moving part of the house, where it is believed to be (perception/doors.py: explains)."""
        self._moving = on_part

    def before_glass(self, q_w: np.ndarray, eye: np.ndarray) -> np.ndarray:
        """Which world points lie clearly in front of any glass on their ray from `eye`."""
        if self._glass is None or not len(q_w):
            return np.ones(len(q_w), bool)
        v = q_w - eye; r = np.linalg.norm(v, axis=1)
        rays = np.hstack([np.broadcast_to(eye, v.shape), v / np.maximum(r, 1e-9)[:, None]]).astype(np.float32)
        return r < self._glass.cast_rays(rays, nthreads=1)["t_hit"].numpy() - self.k.glass_m

    # -- live cloud (camera frame; independent of the filter, so it can be cached)
    def live_cloud(self, depth: np.ndarray, K) -> np.ndarray:
        o3d = _o3d(); k = self.k
        Km = np.asarray(K.K() if hasattr(K, "K") else K, float)
        h, w = depth.shape
        s = k.pixel_step
        if self._grid is None or self._grid[0] != (h, w, s):
            v, u = np.mgrid[0:h:s, 0:w:s]
            self._grid = ((h, w, s), u.astype(np.float32), v.astype(np.float32))
        _, u, v = self._grid
        z = depth[::s, ::s]
        ok = (z >= k.z_range[0]) & (z <= k.z_range[1])
        z, u, v = z[ok], u[ok], v[ok]
        q = np.stack([(u - Km[0, 2]) * z / Km[0, 0], (v - Km[1, 2]) * z / Km[1, 1], z], 1).astype(np.float64)
        if len(q) == 0:
            return np.zeros((0, 3))
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).voxel_down_sample(k.voxel)
        if len(pc.points) > k.outlier_nb:
            pc, _ = pc.remove_statistical_outlier(k.outlier_nb, k.outlier_std)
        return np.asarray(pc.points)

    # -- alignment
    def match(self, t: float, q_cam: np.ndarray, p_b, R_b, sigma_xy: float = 0.0, sigma_yaw: float = 0.0) -> MatchResult:
        o3d = _o3d(); k = self.k
        c0 = time.perf_counter()
        p_b = np.asarray(p_b, float); R_b = np.asarray(R_b, float)
        res = MatchResult(t, False, "", n_points=len(q_cam), seed_p=p_b.copy(), seed_R=R_b.copy())
        if len(q_cam) < k.min_points:
            res.reason = "few_points"; res.compute_s = time.perf_counter() - c0; return res
        q_w = (q_cam @ self.R_bc.T + self.p_bc) @ R_b.T + p_b
        q_w = q_w[self.before_glass(q_w, R_b @ self.p_bc + p_b)]; res.n_points = len(q_w)
        if len(q_w) < (k.min_points if len(q_w) == len(q_cam) else k.glass_min_points):
            res.reason = "few_points"; res.compute_s = time.perf_counter() - c0; return res
        wide = sigma_xy > k.wide_sigma_xy or sigma_yaw > k.wide_sigma_yaw
        margin = k.crop_margin + (3 * sigma_xy + 3 * sigma_yaw * 3.0 if wide else 0.0)
        M, Nm = self.ref.crop(q_w.min(0) - margin, q_w.max(0) + margin)
        res.n_map = len(M)
        if len(M) < k.min_points:
            res.reason = "no_map"; res.compute_s = time.perf_counter() - c0; return res
        tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(M)); tgt.normals = o3d.utility.Vector3dVector(Nm)
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q_w))
        reg = o3d.pipelines.registration
        crit = lambda n: reg.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=n)

        def run(T, dists, iters, s_=src, t_=tgt):
            r = None
            for dmax, n in zip(dists, iters):
                est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=k.tukey_frac * dmax))
                r = reg.registration_icp(s_, t_, dmax, T, est, crit(n)); T = r.transformation
            return r

        if wide:
            # every heading seed is refined down to the last distance on thinned clouds and scored by its structure
            # fitness: at 20 cm the floor dominates the fitness, and a wrong heading 8-10 deg off won (decision 102)
            res.wide = True
            th = k.wide_thin
            src_c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q_w[::th]))
            Mc, Nc = M[::th], Nm[::th]
            tgt_c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Mc)); tgt_c.normals = o3d.utility.Vector3dVector(Nc)
            span = min(k.wide_max, max(3 * sigma_yaw, k.wide_step))

            def coarse(T0):
                rc = run(T0, k.wide_dists + k.dists[-2:], (15, 12, 10, 8, 8), src_c, tgt_c)
                return _struct_fit(rc, len(src_c.points), Nc, k.horiz_nz), rc

            # pass 1: headings across +-3 sigma; pass 2: around the best two, position offsets of wide_xy along x and y (from
            # one view, 0.3 m and 20 deg together did not come back from heading seeds alone, decision 102)
            cands = [coarse(_about(p_b, _rz(a), np.zeros(3))) for a in np.arange(-span, span + 1e-9, k.wide_step)]
            cands.sort(key=lambda c: -c[0])
            d = k.wide_xy if sigma_xy > k.wide_sigma_xy else 0.0
            if d > 0:
                for _, rc in cands[:2]:
                    T1 = np.asarray(rc.transformation)
                    for off in ((d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0)):
                        T2 = T1.copy(); T2[:3, 3] += off
                        cands.append(coarse(T2))
                cands.sort(key=lambda c: -c[0])
            # the best two at full resolution, longer; the better structure fitness wins
            # (each on the map cropped around the candidate with the normal margin: the wide crop's k-d tree is large)
            fine = []
            for _, rc in cands[:2]:
                T1 = np.asarray(rc.transformation); qc = q_w @ T1[:3, :3].T + T1[:3, 3]
                Mf, Nf = self.ref.crop(qc.min(0) - k.crop_margin, qc.max(0) + k.crop_margin)
                tf = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Mf)); tf.normals = o3d.utility.Vector3dVector(Nf)
                rf = run(T1, k.dists, (30, 30, 30), src, tf)
                fine.append((_struct_fit(rf, len(q_w), Nf, k.horiz_nz), rf, Mf, Nf))
            _, r, M, Nm = max(fine, key=lambda c: c[0])
            res.n_map = len(M)
        else:
            r = run(np.eye(4), k.dists, k.iters)
        T = np.asarray(r.transformation)
        res.fitness = float(r.fitness); res.rmse = float(r.inlier_rmse)
        # correction about the base: q -> p_b + R_T (q - p_b) + dt
        R_T = T[:3, :3]; dt = R_T @ p_b + T[:3, 3] - p_b; dphi = _log(R_T)
        res.dp_raw, res.dth_raw = float(np.linalg.norm(dt)), float(np.linalg.norm(dphi))
        res.corr_raw = np.concatenate([dt, dphi])
        # information at the final alignment (last stage's correspondences, Tukey weights)
        cs = np.asarray(r.correspondence_set)
        n_part = 0
        if self._moving is not None and not wide and len(cs) < len(q_w):
            miss = np.ones(len(q_w), bool); miss[cs[:, 0]] = False
            n_part = int(self._moving(q_w[miss] @ R_T.T + T[:3, 3]).sum())
        if n_part:
            res.n_points = len(q_w) - n_part
            if res.n_points < k.glass_min_points:
                res.reason = "few_points"; res.compute_s = time.perf_counter() - c0; return res
            res.fitness = len(cs) / res.n_points
        if len(cs) < k.min_points:
            res.reason = "fitness" if res.fitness < k.fitness_min else "few_points"
            res.compute_s = time.perf_counter() - c0; return res
        qa = q_w[cs[:, 0]] @ R_T.T + T[:3, 3]; m = M[cs[:, 1]]; n = Nm[cs[:, 1]]
        horiz = np.abs(n[:, 2]) > k.horiz_nz
        n_rest = len(q_w) - n_part - int(horiz.sum())
        res.fitness_struct = float((~horiz).sum() / n_rest) if n_rest >= k.struct_n_min else float("nan")
        rr = np.sum(n * (qa - m), 1)
        kt = k.tukey_frac * k.dists[-1]
        wgt = np.where(np.abs(rr) < kt, (1 - (rr / kt) ** 2) ** 2, 0.0)
        L = k.lever_m
        J = np.hstack([n, np.cross(qa - (p_b + dt), n) / L])         # scaled units: (dt, L dphi)
        H = (J * wgt[:, None]).T @ J
        sw = float(wgt.sum())
        s2 = float(np.sum(wgt * rr * rr) / max(sw, 1e-9))
        lam, V = np.linalg.eigh(H / max(sw, 1e-9))
        res.eig = lam
        weak = lam < k.weak_frac
        x = np.concatenate([dt, L * dphi])
        x_kept = V[:, ~weak] @ (V[:, ~weak].T @ x)                     # drop the correction along weak directions
        res.weak = [V[:, i].copy() for i in np.flatnonzero(weak)]
        dt_k, dphi_k = x_kept[:3], x_kept[3:] / L
        res.dp, res.dth = float(np.linalg.norm(dt_k)), float(np.linalg.norm(dphi_k))
        # covariance in scaled units: Gauss-Newton along the strong directions, weak_sigma along the weak ones
        D = np.diag([1, 1, 1, 1 / L, 1 / L, 1 / L])
        B = np.zeros((6, 6)); B[:3, :3] = np.eye(3); B[3:, 3:] = R_b.T   # filter convention: R' = R_b exp(R_b^T dphi)
        for inflate, attr in ((k.seq_inflate, "cov"), (1.0, "cov_single")):
            c = np.where(weak, k.weak_sigma ** 2, inflate * s2 / (np.maximum(lam, 1e-12) * k.n_eff))
            Cs = (V * c) @ V.T
            C = D @ Cs @ D + np.diag([k.pos_floor ** 2] * 3 + [k.rot_floor ** 2] * 3)
            setattr(res, attr, B @ C @ B.T)
        res.p = p_b + dt_k
        res.R = _exp(dphi_k) @ R_b
        # accept or reject
        lim_p = max(k.max_dp, 3 * sigma_xy); lim_th = max(k.max_dth, 3 * sigma_yaw)
        if res.fitness < k.fitness_min or res.fitness_struct < k.struct_min:     # (nan: all floor, skipped)
            res.reason = "fitness"
        elif res.rmse > k.rmse_max:
            res.reason = "rmse"
        elif res.dp > lim_p or res.dth > lim_th:          # the applied correction (weak directions dropped)
            res.reason = "implausible"
        else:
            res.ok = True
        res.compute_s = time.perf_counter() - c0
        return res


# ---- small helpers -----------------------------------------------------------------------------------------------------
def _struct_fit(r, n_src, Nm, horiz_nz):
    """Share of the source points not matched to a horizontal surface that found a map surface (0 if none)."""
    cs = np.asarray(r.correspondence_set)
    if len(cs) == 0:
        return 0.0
    horiz = np.abs(Nm[cs[:, 1], 2]) > horiz_nz
    rest = n_src - int(horiz.sum())
    return float((~horiz).sum() / rest) if rest > 0 else 0.0


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _about(c, R, t):
    """4x4 of q -> c + R (q - c) + t."""
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = c - R @ c + t
    return T


def _exp(w):
    from perception.geometry import exp_so3
    return exp_so3(w)


def _log(R):
    from perception.geometry import log_so3
    return log_so3(R)
