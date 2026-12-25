"""Stereo visual odometry, written from scratch (SPEC_PERCEPTION 4c step 2).

    vo = VisualOdometry(robot, K)                     # perception.robot.RobotModel; K: 3x3 intrinsics of the left imager
    vo.set_start(R_wb, p_wb)                          # start pose of the base (given by the caller)
    vo.gyro(sample)                                   # camera_imu/gyro Samples (camera clock), as they come
    res = vo.frame(sample)                            # 'd435i' Sample (left image + stereo depth) -> VOResult or None
    vo.base_pose()                                    # chained pose of the base: (R_wb, p_wb)

Per frame:
 1. Track: the previous frame's corners are tracked into this frame with pyramidal Lucas-Kanade. The camera gyro's rotation
    since the previous frame predicts where each corner moved (rotation-only homography K R^T K^-1), which is the tracker's
    starting guess, so fast turns don't lose the features. A forward-backward check drops bad tracks.
 2. Depth: each tracked corner's 3D point in the previous frame comes from that frame's stereo depth (median of the 3x3
    neighbourhood; dropped where the neighbourhood disagrees, i.e. on depth edges).
 3. Motion: PnP with RANSAC (OpenCV, seeded with the gyro rotation) on 3D (previous) <-> 2D (this frame), then Levenberg-
    Marquardt on the inliers. Outliers leave the track.
 4. Covariance: sigma^2 (J^T J)^-1 from the reprojection Jacobian of the inliers (sigma: their RMS residual, at least
    `sigma_px_floor`), carried to the camera's motion (rotation vector, translation) numerically. Depth noise is not in it:
    the filter (4d) checks consistency (NEES) and scales it if needed.
 5. Quality: `ok` needs `min_inliers` inliers making up `min_ratio` of the tracks with depth; otherwise the result is flagged
    with the reason (few_tracks, few_depth, pnp_failed, few_inliers, gap). The chained pose (base_pose) then takes the gyro's
    rotation over that frame and no translation: without it, every turn made during bad frames would be lost.
 6. New corners (Shi-Tomasi) are added when fewer than `min_tracks` survive, away from the existing ones.

Projector: with the emitter on, the image carries the projector's dots. They move with the camera, not with the scene, so a
corner on a dot is a false feature. `frames="passive"` (default) uses only the emitter-off frames of an `alternate` recording;
"all" uses every frame (to show the effect).
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import cv2
import numpy as np

from perception.geometry import exp_so3, log_so3
from perception.robot import RobotModel


@dataclasses.dataclass
class VOParams:
    frames: str = "passive"        # passive | all | active
    max_corners: int = 500
    min_tracks: int = 250          # top up below this
    quality: float = 0.01
    min_dist_px: int = 12
    lk_win: int = 21
    lk_levels: int = 3
    fb_px: float = 1.0             # forward-backward error limit
    depth_m: tuple = (0.25, 4.0)
    depth_spread: float = 0.04     # relative spread of the 3x3 depth neighbourhood allowed
    ransac_px: float = 2.0
    ransac_iters: int = 200
    min_inliers: int = 25
    min_ratio: float = 0.4
    sigma_px_floor: float = 0.5
    max_gap_s: float = 0.25        # longer between used frames = start over
    border_px: int = 8


@dataclasses.dataclass
class VOResult:
    t: float                       # stamp of this frame (camera clock)
    t_prev: float
    R: np.ndarray                  # camera motion: R_prev_cur (this frame's axes -> previous frame's axes)
    p: np.ndarray                  # this frame's origin in the previous frame, m
    cov: np.ndarray                # (6, 6) over (rotation vector of R, p)
    ok: bool
    reason: str
    tracks: int
    with_depth: int
    inliers: int
    rmse_px: float
    gyro_R: np.ndarray             # the gyro's rotation prediction, for comparison


class VisualOdometry:
    def __init__(self, robot: RobotModel, K: np.ndarray, params: VOParams | None = None):
        self.p = params or VOParams()
        self.K = np.asarray(K, float); self.Kinv = np.linalg.inv(self.K)
        self.R_cg = robot.R_cam_camimu                   # camera IMU axes -> camera axes
        self.R_bc, self.p_bc = robot.cam.R, robot.cam.p   # camera in the base frame
        self.gyros: list = []                            # (stamp, w in camera axes)
        self.prev = None                                 # (stamp, grey, pts (n,2) float32, xyz (n,3))
        self.R_wc = np.eye(3); self.p_wc = np.zeros(3)
        self.lk = dict(winSize=(self.p.lk_win, self.p.lk_win), maxLevel=self.p.lk_levels,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.n_frames = 0; self.n_bad = 0

    # ---- inputs -------------------------------------------------------------------------------------------
    def set_start(self, R_wb, p_wb) -> None:
        R_wb = np.asarray(R_wb, float)
        self.R_wc = R_wb @ self.R_bc; self.p_wc = np.asarray(p_wb, float) + R_wb @ self.p_bc

    def base_pose(self):
        R_wb = self.R_wc @ self.R_bc.T
        return R_wb, self.p_wc - R_wb @ self.p_bc

    def gyro(self, s) -> None:
        self.gyros.append((s.stamp, self.R_cg @ np.asarray(s.data, float)))
        if len(self.gyros) > 400:
            del self.gyros[:200]

    def _gyro_rotation(self, t0: float, t1: float) -> np.ndarray:
        R = np.eye(3); tp = t0
        for t, w in self.gyros:
            if t <= t0:
                continue
            if t > t1:
                R = R @ exp_so3(w * (t1 - tp)); tp = t1
                break
            R = R @ exp_so3(w * (t - tp)); tp = t
        return R

    # ---- per frame ----------------------------------------------------------------------------------------
    def frame(self, s) -> VOResult | None:
        fr = s.data
        if self.p.frames != "all" and fr.mode and fr.mode != self.p.frames:
            return None
        grey, depth, t = fr.left, fr.depth, s.stamp
        if grey is None or depth is None:
            return None
        res = None
        if self.prev is not None and t - self.prev[0] > self.p.max_gap_s:
            res = self._fail(t, self.prev[0], "gap", 0, 0, np.eye(3)); self.prev = None
        if self.prev is None:
            pts = self._detect(grey, np.zeros((0, 2), np.float32))
            self.prev = (t, grey, pts, self._lift(pts, depth))
            return res
        t0, g0, p0, x0 = self.prev
        Rg = self._gyro_rotation(t0, t)
        p1, good = self._track(g0, grey, p0, Rg)
        p0, x0, p1 = p0[good], x0[good], p1[good]
        has_d = np.isfinite(x0[:, 2])
        n_tr, n_d = len(p1), int(has_d.sum())
        keep = np.ones(len(p1), bool)
        if n_tr < self.p.min_inliers:
            res = self._fail(t, t0, "few_tracks", n_tr, n_d, Rg)
        elif n_d < self.p.min_inliers:
            res = self._fail(t, t0, "few_depth", n_tr, n_d, Rg)
        else:
            res, inl = self._pnp(x0[has_d], p1[has_d], Rg, t, t0, n_tr, n_d)
            if inl is not None:
                keep[np.flatnonzero(has_d)[~inl]] = False       # RANSAC outliers leave the track
        if res.ok:
            self.p_wc = self.p_wc + self.R_wc @ res.p; self.R_wc = self.R_wc @ res.R
        else:                          # bridge a bad frame with the gyro's rotation (no translation), so a turn isn't lost
            self.R_wc = self.R_wc @ res.gyro_R
        p1 = p1[keep]
        pts = self._detect(grey, p1) if len(p1) < self.p.min_tracks else p1
        self.prev = (t, grey, pts, self._lift(pts, depth))
        self.n_frames += 1; self.n_bad += 0 if res.ok else 1
        return res

    def _fail(self, t, t0, why, n_tr, n_d, Rg) -> VOResult:
        return VOResult(t, t0, np.eye(3), np.zeros(3), np.eye(6) * 1e6, False, why, n_tr, n_d, 0, float("nan"), Rg)

    def _detect(self, grey, have: np.ndarray) -> np.ndarray:
        mask = np.zeros(grey.shape, np.uint8); b = self.p.border_px
        mask[b:-b, b:-b] = 255
        for x, y in have:
            cv2.circle(mask, (int(x), int(y)), self.p.min_dist_px, 0, -1)
        n = self.p.max_corners - len(have)
        if n <= 0:
            return have
        new = cv2.goodFeaturesToTrack(grey, n, self.p.quality, self.p.min_dist_px, mask=mask, blockSize=5)
        if new is None:
            return have
        return np.vstack([have.reshape(-1, 2), new.reshape(-1, 2)]).astype(np.float32)

    def _lift(self, pts: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """3D points (camera frame) of pixels from the stereo depth; NaN where there is no reliable depth."""
        xyz = np.full((len(pts), 3), np.nan)
        if len(pts) == 0:
            return xyz
        h, w = depth.shape
        u = np.clip(np.round(pts[:, 0]).astype(int), 1, w - 2); v = np.clip(np.round(pts[:, 1]).astype(int), 1, h - 2)
        nb = np.stack([depth[v + dv, u + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
        nb = np.where((nb > self.p.depth_m[0]) & (nb < self.p.depth_m[1]), nb, np.nan)
        cnt = np.isfinite(nb).sum(1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN neighbourhoods (no depth there)
            z = np.nanmedian(nb, 1)
            spread = (np.nanmax(nb, 1) - np.nanmin(nb, 1)) / z
        ok = (cnt >= 5) & (spread <= self.p.depth_spread)
        ray = (self.Kinv @ np.vstack([pts.T, np.ones(len(pts))])).T
        xyz[ok] = ray[ok] * z[ok, None]
        return xyz

    def _track(self, g0, g1, p0, Rg):
        if len(p0) == 0:
            return p0, np.zeros(0, bool)
        H = self.K @ Rg.T @ self.Kinv                           # rotation-only prediction of where each corner went
        ph = np.hstack([p0, np.ones((len(p0), 1))]) @ H.T
        guess = (ph[:, :2] / ph[:, 2:3]).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0.reshape(-1, 1, 2), guess.reshape(-1, 1, 2),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, p0.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        p1 = p1.reshape(-1, 2); fb = np.linalg.norm(pb.reshape(-1, 2) - p0, axis=1)
        h, w = g1.shape
        inside = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
        good = st.ravel().astype(bool) & st2.ravel().astype(bool) & (fb < self.p.fb_px) & inside
        return p1, good

    def _pnp(self, X0, u1, Rg, t, t0, n_tr, n_d):
        rv0, _ = cv2.Rodrigues(Rg.T); tv0 = np.zeros((3, 1))
        ok, rv, tv, inl = cv2.solvePnPRansac(X0.astype(np.float64), u1.astype(np.float64), self.K, None, rvec=rv0.copy(),
                                             tvec=tv0.copy(), useExtrinsicGuess=True, iterationsCount=self.p.ransac_iters,
                                             reprojectionError=self.p.ransac_px, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < 6:
            return self._fail(t, t0, "pnp_failed", n_tr, n_d, Rg), None
        idx = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(X0[idx], u1[idx].astype(np.float64), self.K, None, rv, tv)
        proj, J = cv2.projectPoints(X0[idx], rv, tv, self.K, None)
        r = proj.reshape(-1, 2) - u1[idx]
        n = len(idx)
        rmse = float(np.sqrt(np.mean(np.sum(r * r, 1))))
        sig2 = max(float(np.sum(r * r)) / max(2 * n - 6, 1), self.p.sigma_px_floor ** 2)
        J6 = J[:, :6]
        try:
            C_pnp = sig2 * np.linalg.inv(J6.T @ J6)
        except np.linalg.LinAlgError:
            C_pnp = np.eye(6) * 1e6
        R_cp, _ = cv2.Rodrigues(rv)                            # previous-frame points -> this frame: X1 = R_cp X0 + t
        R = R_cp.T; p = (-R_cp.T @ tv).ravel()
        A = self._motion_jacobian(rv.ravel(), tv.ravel(), R, p)
        cov = A @ C_pnp @ A.T
        mask = np.zeros(len(X0), bool); mask[idx] = True
        good = n >= self.p.min_inliers and n >= self.p.min_ratio * n_d
        return VOResult(t, t0, R, p, cov, good, "" if good else "few_inliers", n_tr, n_d, n, rmse, Rg), mask

    @staticmethod
    def _motion_jacobian(rv, tv, R, p, eps=1e-6) -> np.ndarray:
        """d(rotation vector of R_nominal^T R, p) / d(rvec, tvec), numerically."""
        A = np.zeros((6, 6))
        for k in range(6):
            dr, dt = rv.copy(), tv.copy()
            (dr if k < 3 else dt)[k % 3] += eps
            Rc, _ = cv2.Rodrigues(dr)
            Rk = Rc.T; pk = -Rc.T @ dt
            A[:3, k] = log_so3(R.T @ Rk) / eps
            A[3:, k] = (pk - p) / eps
        return A
