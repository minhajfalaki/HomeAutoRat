"""EstimatedPose: the fused estimate as a Phase 3 PoseSource (SPEC_PERCEPTION 4d step 7).

    est = EstimatedPose(robot, p0, yaw0, K=K, offset=centre_offset)   # start pose of the base from the caller; K: left imager
    est = EstimatedPose(robot, p0, yaw0, R0=R_wb0, ...)               # ... with the full start attitude (known spawn pose)
    est.feed(sample)                                  # every sensor Sample, live from the rig or from sensors.replay, in t_ready order
    x, y, yaw = est.pose()                            # navigation centre, world frame (the PoseSource interface, nav/pose.py)
    est.cov()                                         # 3x3 covariance of (x, y, yaw)

It runs the 4c sources and feeds the filter (perception/ekf.py):
  torso_imu/gyro + torso_imu/accel   paired by stamp, the filter's prediction at the IMU's full rate. With R0 the filter
                                     starts at the first sample; without it the first `align_n` accelerometer samples give
                                     the start tilt (the robot must stand still then: the recorded walks begin with the
                                     robot dropping onto its feet, so they are run with R0).
  contact/*, encoders                perception.legs: base velocity -> filter.legs, at most every `leg_every_s`. The legs get
                                     the torso gyro with the filter's bias estimate taken off (their w x c term) and the
                                     filter's attitude (the sole's lowest corners); held velocities reach the filter late,
                                     at their own stamps.
                                     Zero-velocity update instead when both feet are planted and every joint's encoder speed
                                     has stayed under `still_rads` for `still_s`; at most every `zupt_every_s`, with the mean
                                     raw gyro since the last one (zero turn rate).
  (every `height_every_s`)          the height prior: the base near its start height, `height_sigma` (single-level home).
                                     Only without a map matcher: the floor in the map match gives height (4e).
  camera_imu/gyro, d435i             perception.vo (emitter-off frames) -> filter.vo. Its stamps are on the camera clock:
                                     `cam_clock_offset_s` (calibration, 0 unless known) is taken off.
  d435i (projector-on frames)       map matching (perception/mapmatch.py, 4e), at most every `map_every_s`: the live cloud,
                                     ICP seeded with the filter's pose at the frame's stamp (from a 2 s pose history), and an
                                     accepted match -> filter.pose_fix at the frame's stamp (a late measurement, 1 s history).
A map fix older than the filter's 1 s history (a start-up match can take a few seconds) is carried forward to now (`_carry`).
A VOResult computed elsewhere (tools/fusion_eval.py replays cached ones) goes in through `vo_result`; a camera-frame cloud built
elsewhere (tools/mapmatch_eval.py) through `map_cloud` (match) and `map_apply` (into the filter), so the eval can deliver the
result as late as its compute time makes it.

Status (`status()`): 'ok', or 'lost' once map matching has failed `lost_min_fail` times in a row (low fitness, high RMSE, an
implausible correction, or the filter's chi-square gate rejecting the fix: a large innovation) and no match has been accepted for
`lost_after_s`. 'lost' is kept until `reset`: a lost robot stops (spec 4e step 6). A view with too few points or no map
around it is no evidence either way and does not count. Nor does a low fitness or high RMSE from a view of under
`lost_min_points` points (`lost_evidence`): looking out of the house's mapped surfaces leaves little to match.

`offset` is the navigation centre in the base frame (xy), as nav/pose.py's GroundTruthPose takes it.
No truth is read here: tests/test_perception_no_truth.py checks the package.
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque

import numpy as np

from perception.ekf import EKFParams, ErrorStateEKF, IP, ITH, N_FULL, chi2_ppf
from perception.geometry import log_so3, skew, yaw_of
from perception.legs import LegOdometry, LegParams
from perception.robot import RobotModel


# leg odometry as the filter uses it (decision 88): the sole's lowest corners as the contact point, 40 ms hold to drop the
# velocities from just before a lift-off, a wider vertical sigma, and a smaller foot-switch gain (its NEES during switches was
# 0.4 against 3 with 4). perception.legs' own defaults stay those of 4c.
LEGS_4D = LegParams(contact_point="sole", hold_s=0.04, switch_gain=2.0, sigma_vz=0.1)


@dataclasses.dataclass
class EstParams:
    align_n: int = 100                 # accelerometer samples averaged for the start tilt (as perception.imu.Strapdown)
    leg_every_s: float = 0.01          # at most 100 Hz: the legs' errors stay correlated for about 10 ms (tuning)
    use_legs: bool = True
    use_vo: bool = True
    use_zupt: bool = True
    still_rads: float = 0.05           # rad/s, every joint's encoder speed below this = joints still (tuning)
    still_s: float = 0.1               # for this long (tuning)
    zupt_every_s: float = 0.05         # (tuning)
    cam_clock_offset_s: float = 0.0    # camera clock minus IMU clock, if calibrated
    height_sigma: float = 0.05         # m, the height prior (0 = off): the base stays near its start height (tuning)
    height_every_s: float = 1.0        # (tuning)
    use_map: bool = True               # map matching, when a matcher is given
    map_every_s: float = 0.5           # 2 Hz (spec: 1-2 Hz)
    map_modes: tuple = ("active", "")  # emitter states whose frames are matched: projector-on (full depth; '' = old logs).
                                       # A camera in passive mode: ("passive",)
    lost_min_fail: int = 5             # consecutive failed matches ... (tuning)
    lost_after_s: float = 3.0          # ... with no accepted match for this long -> lost (tuning)
    hist_every_s: float = 0.005        # pose history step, for seeding ICP at a frame's stamp
    lost_min_points: int = 10000       # a low-fitness / high-RMSE match of a live cloud under this many points is not
                                       # counted towards 'lost' (tuning, decision 114; good views give 14,000-17,000)
    innov_gate_p: float = 0.999        # innovation test of each map fix, chi-square 6 dof (as the filter's gate, decision 90)
    carry_margin_s: float = 0.1        # a fix older than the filter's history minus this is carried forward (decisions 101, 103)
    carry_drift_frac: float = 0.01     # odometry error per metre walked while a fix is carried forward: 4d's fused RPE over
                                       # 1 m is 0.5-0.8% (docs/report.md, 4d), rounded up
    carry_drift_dpm: float = 1.0       # heading drift, deg/min: 4d's fused heading drift is 0.16-0.88 deg/min, rounded up
    hist_s: float = 15.0               # pose history kept: a start-up (wide) match takes up to about 10 s here


def lost_evidence(r, min_points: int) -> bool:
    """Does a match the filter did not take count towards 'lost'? An accepted-by-ICP fix the filter rejected, or an
    implausible correction, contradicts the estimate: it counts. A low fitness or high RMSE only counts when the view had
    enough points to have matched well. Too few points or no map never counts."""
    if r.ok or r.reason == "implausible":
        return True
    return r.reason in ("fitness", "rmse") and r.n_points >= min_points


class EstimatedPose:
    def __init__(self, robot: RobotModel, p0, yaw0: float, K=None, offset=(0.0, 0.0), ekf: EKFParams | None = None,
                 legs: LegParams | None = None, params: EstParams | None = None, vo_params=None, cfg=None, R0=None,
                 matcher=None):
        self.robot = robot; self.k = params or EstParams()
        if ekf is None:
            if cfg is None:
                from sensors.config import SensorConfig
                cfg = SensorConfig()
            ekf = EKFParams.from_config(cfg)
        self.f = ErrorStateEKF(robot.imu, ekf, robot.cam)
        self.lo = LegOdometry(robot, legs or LEGS_4D)
        self.vo = None
        self.K = K
        self.mm = matcher if self.k.use_map else None
        if K is not None and self.k.use_vo:
            from perception.vo import VisualOdometry
            self.vo = VisualOdometry(robot, K, vo_params)
        self.p0 = np.asarray(p0, float); self.yaw0 = float(yaw0)
        self.R0 = None if R0 is None else np.asarray(R0, float)
        self.offset = np.array([offset[0], offset[1], 0.0])
        self._gyro: dict[float, np.ndarray] = {}; self._acc: dict[float, np.ndarray] = {}
        self._acc0: list = []
        self._wsum = np.zeros(3); self._wn = 0
        self._t_moving = -1e9; self._t_zupt = -1e9; self._t_leg = -1e9; self._t_height = -1e9; self._t_map = -1e9
        self.n_zupt = 0
        self._hist: deque = deque()                       # (t, p, R, path length so far) of the filter, every hist_every_s
        self._odo = 0.0                                   # the filter's horizontal path length (m), for the carry-forward
        self.matches: list = []                           # every MatchResult, with .applied (filter accepted it)
        self._status = "ok"; self.lost_t = None; self._fails = 0; self._t_ok = None; self._t0 = None
        self.vision_t = None              # filter time when a camera result (VO or a map fix) last went into the filter

    # ---- inputs ---------------------------------------------------------------------------------------------------------
    def feed(self, s) -> None:
        nm = s.sensor
        if nm == "torso_imu/gyro":
            self._imu(s.stamp, gyro=np.asarray(s.data, float))
        elif nm == "torso_imu/accel":
            self._imu(s.stamp, acc=np.asarray(s.data, float))
        elif nm.startswith("contact/"):
            self.lo.contact(s)
        elif nm == "encoders":
            self._encoders(s)
        elif nm == "camera_imu/gyro":
            if self.vo is not None:
                self.vo.gyro(s)
        elif nm == "d435i":
            if self.vo is not None:
                r = self.vo.frame(s)
                if r is not None:
                    self.vo_result(r)
            fr = s.data
            if self.mm is not None and fr.depth is not None and fr.mode in self.k.map_modes \
                    and s.stamp - self._t_map >= self.k.map_every_s - 1e-6 and self.K is not None:
                self._t_map = s.stamp
                r = self.map_cloud(s.stamp, self.mm.live_cloud(fr.depth, self.K))
                if r is not None:
                    self.map_apply(r)

    def _imu(self, stamp, gyro=None, acc=None) -> None:
        if gyro is not None:
            self._gyro[stamp] = gyro
            bg = self.f.bg if self.f.started else np.zeros(3)
            self.lo.w = self.lo.Rbi @ (gyro - bg)
            self._wsum += gyro; self._wn += 1
        if acc is not None:
            self._acc[stamp] = acc
        if stamp in self._gyro and stamp in self._acc:
            w, a = self._gyro.pop(stamp), self._acc.pop(stamp)
            if not self.f.started:
                if self.R0 is not None:
                    self.f.start(stamp, self.p0, self.yaw0, R0=self.R0); self._t0 = stamp
                    return
                self._acc0.append(a)
                if len(self._acc0) >= self.k.align_n:
                    self.f.start(stamp, self.p0, self.yaw0, np.mean(self._acc0, 0)); self._t0 = stamp
            else:
                self.f.imu(stamp, w, a)
                if not self._hist or stamp - self._hist[-1][0] >= self.k.hist_every_s:
                    if self._hist:
                        self._odo += float(np.hypot(*(self.f.p[:2] - self._hist[-1][1][:2])))
                    self._hist.append((stamp, self.f.p.copy(), self.f.R.copy(), self._odo))
                    while self._hist and self._hist[0][0] < stamp - self.k.hist_s:
                        self._hist.popleft()
                if self.mm is None and self.k.height_sigma > 0 and stamp - self._t_height >= self.k.height_every_s:
                    self.f.height(stamp, self.p0[2], self.k.height_sigma); self._t_height = stamp
        if len(self._gyro) > 50 or len(self._acc) > 50:          # an unpaired sample (dropped partner): forget the old
            for d in (self._gyro, self._acc):
                for t in sorted(d)[:-10]:
                    del d[t]

    def _encoders(self, s) -> None:
        if self.f.started:
            self.lo.set_attitude(self.f.R)
        lvs = self.lo.update(s)
        _, vel = s.data
        t = s.stamp
        if np.max(np.abs(vel)) >= self.k.still_rads:
            self._t_moving = t
        if not self.f.started:
            return
        both = len(self.lo.planted()) == 2
        if self.k.use_zupt and both and t - self._t_moving >= self.k.still_s:
            if t - self._t_zupt >= self.k.zupt_every_s and self._wn:
                self.f.zupt(t, self._wsum / self._wn)
                self._t_zupt = t; self.n_zupt += 1
                self._wsum[:] = 0; self._wn = 0
            return
        if t - self._t_zupt >= self.k.zupt_every_s:
            self._wsum[:] = 0; self._wn = 0
        if self.k.use_legs:
            for lv in lvs:
                if lv.t - self._t_leg >= self.k.leg_every_s:
                    self.f.legs(lv.t, lv.v, lv.cov); self._t_leg = lv.t

    def vo_result(self, r) -> None:
        if self.f.started and self.k.use_vo:
            o = self.k.cam_clock_offset_s
            seq = self.f._seq
            self.f.vo(r.t - o, r.t_prev - o, r.R, r.p, r.cov, r.ok, r.reason)
            u = self.f.log.get(seq)
            if u is not None and u.accepted:
                self.vision_t = self.f.t

    # ---- map matching (4e) -------------------------------------------------------------------------------------------
    def _hist_i(self, t):
        ts = [h[0] for h in self._hist]
        import bisect
        i = min(max(bisect.bisect_left(ts, t), 0), len(ts) - 1)
        if i > 0 and abs(ts[i - 1] - t) < abs(ts[i] - t):
            i -= 1
        return i

    def pose_at(self, t):
        """The filter's base pose (p, R) at time t, from the history (the nearest entry; now if t is newer)."""
        if not self._hist or t >= self._hist[-1][0]:
            return self.f.p.copy(), self.f.R.copy()
        h = self._hist[self._hist_i(t)]
        return h[1].copy(), h[2].copy()

    def walked_since(self, t) -> float:
        """Horizontal distance (m) the filter's base has moved along its path since time t."""
        if not self._hist or t >= self._hist[-1][0]:
            return 0.0
        return self._odo - self._hist[self._hist_i(t)][3]

    def sigmas(self) -> tuple[float, float]:
        """(horizontal position sigma: the larger axis of the x, y ellipse, m; heading sigma, rad) of the base, now."""
        P = self.f.P
        sxy = math.sqrt(max(np.linalg.eigvalsh(P[0:2, 0:2]).max(), 0.0))
        z = self.f.R[2]                                    # heading error ~ (R dth)_z
        return sxy, math.sqrt(max(float(z @ P[6:9, 6:9] @ z), 0.0))

    def map_cloud(self, stamp, q_cam):
        """Match a camera-frame cloud of the frame at `stamp`: a MatchResult (not yet applied), or None before start."""
        if self.mm is None or not self.f.started:
            return None
        p, R = self.pose_at(stamp)
        sxy, syaw = self.sigmas()
        return self.mm.match(stamp, q_cam, p, R, sxy, syaw)

    def innovation(self, r) -> float:
        """NIS (6 dof) of a match against the filter's pose at the frame's stamp, with the filter's covariance plus the fix's
        own single-fix covariance (cov_single: without seq_inflate, which is there for fusing correlated fixes, not for
        judging one)."""
        p, R = self.pose_at(r.t)
        y = np.concatenate([r.p - p, log_so3(R.T @ r.R)])
        P = self.f.P[np.ix_([0, 1, 2, 6, 7, 8], [0, 1, 2, 6, 7, 8])]
        try:
            return float(y @ np.linalg.solve(P + r.cov_single, y))
        except np.linalg.LinAlgError:
            return float("inf")

    def fix_cov(self, r) -> np.ndarray:
        """The covariance a fix goes into the filter with. `seq_inflate` (k) is there because consecutive fixes share one
        bias, so k of them together know about as much as one. That only matters once the filter's estimate comes from such
        fixes, i.e. once the filter is about as sure as one fix. While it is much less sure (after a start, or a long gap),
        the fix is its best information and goes in near its own single-fix covariance.
        The rule: lam = the smallest ratio of fix variance to filter variance over the 6 pose directions (the generalised
        eigenvalue of cov_single against the filter's pose covariance), and the inflation is 1 + (k - 1) min(1, lam): full
        once the filter is as sure as one fix in every direction, near 1 when it is far less sure in some direction."""
        P = self.f.P[np.ix_([0, 1, 2, 6, 7, 8], [0, 1, 2, 6, 7, 8])]
        k = self.mm.k.seq_inflate if self.mm is not None else 1.0
        try:
            lam = float(np.min(np.linalg.eigvals(np.linalg.solve(P, r.cov_single)).real))
        except np.linalg.LinAlgError:
            lam = 1.0
        r.inflate = 1.0 + (k - 1.0) * min(1.0, max(lam, 0.0))
        if k <= 1.0:
            return r.cov_single
        # cov and cov_single differ only by k on the strong directions (weak ones and the floors are the same in both)
        return r.cov_single + (r.inflate - 1.0) / (k - 1.0) * (r.cov - r.cov_single)

    def _carry(self, r) -> None:
        """A fix older than the filter's history (a slow start-up match): its correction is a rigid motion of the world
        frame, T_c = T_meas T_seed^-1, and the estimate's error changes little over a few seconds of odometry, so the same
        correction is applied to the pose now: T' = T_c T_now, stamped now, its covariance grown by the odometry's drift
        over the gap: a share of the distance walked in position, a rate in heading (4d's measured drift)."""
        R_m = r.R
        R_c = R_m @ r.seed_R.T; t_c = r.p - R_c @ r.seed_p
        gap = self.f.t - r.t
        dist = self.walked_since(r.t)
        d = R_c @ (self.f.p - r.seed_p)                    # the carried displacement, in the corrected world frame
        r.p = R_c @ self.f.p + t_c; r.R = R_c @ self.f.R; r.t = self.f.t; r.carried_s = gap
        # the fix's own error carried along: p' = p_m + R_c (p_now - p_seed), R' = R_c R_now. A rotation error dphi_w (world
        # axes) of the fix turns d with it: dp' = dp_m - [d]x dphi_w, and dphi_w = R_m dth (base axes, filter convention);
        # the orientation error in R''s base axes is R'^T R_m dth. Without this lever term a 1-2 deg heading error carried
        # over 3 m (5-10 cm) was left out, and the filter took start-up fixes 4-15 cm off as accurate to 2-3 cm.
        J = np.zeros((6, 6)); J[:3, :3] = np.eye(3)
        J[:3, 3:] = -skew(d) @ R_m; J[3:, 3:] = r.R.T @ R_m
        sp = self.k.carry_drift_frac * dist; sa = math.radians(self.k.carry_drift_dpm * gap / 60.0)
        add = np.diag([sp ** 2] * 3 + [sa ** 2] * 3)
        r.cov = J @ r.cov @ J.T + add; r.cov_single = J @ r.cov_single @ J.T + add

    def map_apply(self, r) -> bool:
        """An accepted match -> the filter's pose_fix at the frame's stamp; then the lost check. True if the filter took it.
        First the innovation test: a fix whose NIS against its own single-fix covariance exceeds the chi-square gate
        (`innov_gate_p`) is not applied and counts as a large innovation (spec 4e step 6)."""
        r.applied = False; r.filter_reason = ""; r.carried_s = 0.0
        if r.ok and self.f.t - r.t > self.f.k.history_s - self.k.carry_margin_s:
            self._carry(r)
        if r.ok:
            r.nis_single = self.innovation(r)
            if not r.nis_single <= chi2_ppf(self.k.innov_gate_p, 6):
                r.filter_reason = "innovation"
        if r.ok and not r.filter_reason:
            seq = self.f._seq
            self.f.pose_fix(r.t, r.p, r.R, self.fix_cov(r))
            u = self.f.log.get(seq)
            r.applied = bool(u is not None and u.accepted)
            r.filter_reason = "" if u is None else u.reason
            r.nis = float("nan") if u is None else u.nis
        self.matches.append(r)
        if r.applied:
            self._fails = 0; self._t_ok = r.t
            self.vision_t = self.f.t
        elif lost_evidence(r, self.k.lost_min_points):
            self._fails += 1                                 # a failed match, or a large innovation
        t_ok = self._t_ok if self._t_ok is not None else self._t0
        if self._status == "ok" and self._fails >= self.k.lost_min_fail and r.t - t_ok >= self.k.lost_after_s:
            self._status = "lost"; self.lost_t = r.t
        return r.applied

    def status(self) -> str:
        return self._status

    def vision_age(self) -> float:
        """Seconds since visual odometry or map matching last gave the filter something it accepted (counted from the filter's
        start until the first one; 0 before that)."""
        if not self.f.started or self._t0 is None:
            return 0.0
        return self.f.t - (self._t0 if self.vision_t is None else self.vision_t)

    def reset_status(self) -> None:
        self._status = "ok"; self.lost_t = None; self._fails = 0; self._t_ok = None

    # ---- outputs (PoseSource) -------------------------------------------------------------------------------------
    def pose(self) -> tuple[float, float, float]:
        if not self.f.started:
            c = self.p0 + np.array([math.cos(self.yaw0) * self.offset[0] - math.sin(self.yaw0) * self.offset[1],
                                    math.sin(self.yaw0) * self.offset[0] + math.cos(self.yaw0) * self.offset[1], 0.0])
            return float(c[0]), float(c[1]), self.yaw0
        R, p = self.f.R, self.f.p
        c = p + R @ self.offset
        return float(c[0]), float(c[1]), float(yaw_of(R))

    def cov(self) -> np.ndarray:
        """3x3 covariance of (x, y, yaw) of the navigation centre."""
        if not self.f.started:
            return np.diag([self.f.k.pos0 ** 2] * 2 + [self.f.k.yaw0 ** 2])
        R = self.f.R; P = self.f.P
        # centre = p + R c, R = R_hat exp(dth): d centre = dp - R [c]x dth; d yaw ~ (R dth)_z
        J = np.zeros((3, N_FULL))
        J[0:2, IP] = np.eye(3)[:2]
        J[0:2, ITH] = (-R @ skew(self.offset))[:2]
        J[2, ITH] = R[2]
        return J @ P @ J.T

    @property
    def t(self) -> float:
        return self.f.t if self.f.started else float("nan")
