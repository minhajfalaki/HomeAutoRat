"""Error-state extended Kalman filter fusing the torso IMU, leg odometry and visual odometry (SPEC_PERCEPTION 4d).

    f = ErrorStateEKF(robot.imu, EKFParams.from_config(cfg))
    f.start(t, p0, yaw0, f_mean | R0=...)           # base position and heading from the caller; tilt from the mean accel
                                                    # at rest, or the caller's full start attitude
    f.imu(stamp, w_meas, f_meas)                    # torso IMU, raw (IMU axes, rad/s and m/s^2), at its full rate
    f.legs(stamp, v_base, cov)                      # leg odometry: base velocity in base axes
    f.zupt(stamp, w_meas_mean)                      # both feet planted, joints still: zero velocity and zero turn rate
    f.vo(stamp, stamp_prev, R_prev_cur, p, cov6, ok, reason)   # visual odometry relative motion of the camera
    f.height(stamp, z, sigma)                       # height prior: the base's height (start height, single-level home)
    f.pose_fix(stamp, p, R, cov6)                   # an absolute pose (4e's map matching), not used before 4e
    f.p, f.v, f.R, f.bg, f.ba, f.P                  # the estimate now (base origin in the world, base -> world)

State. Nominal: base position p (world), base velocity v in BASE axes (what leg odometry measures), orientation R
(base -> world), gyro bias bg and accelerometer bias ba
(both in IMU axes), and bl, a bias of leg odometry's velocity along the world vertical (decision 88: the planted foot's
contact point is not quite still, and the legs read the base as sinking by 0.01-0.03 m/s; a random walk, observable only with
VO), and cx, a pitch misalignment of the camera (R_bc' = R_bc exp(cx e_x)): VO reads about 0.8% of the camera's forward
motion as vertical motion, as a 0.5 deg error in the camera's mounting pitch would (decision 88); a real mount has such a
tolerance, so it is estimated online as visual-inertial filters estimate their extrinsics. Error state (17): dp, dv, dth
(R = R_hat exp(dth), base axes), dbg, dba, dbl, dcx. Visual odometry measures the camera's motion between two frames, so the
pose at the previous VO frame is kept as a clone (dp_c, dth_c: 6 more error states, "stochastic cloning", Roumeliotis &
Burdick, ICRA 2002). The covariance is 23 x 23.

Predict (every IMU sample). With w = Rbi (w_m - bg) and f = Rbi (f_m - ba) in base axes, and the IMU at r in the base frame:
    a_base = f - dw x r - w x (w x r)        (dw from successive gyro samples; the lever arm is 0.69 m on this robot)
    world velocity u = R v, a = R a_base + g:  p += u dt + a dt^2 / 2,  R' = R exp(w dt),  v = R'^T (u + a dt)
    error dynamics: dp' = R dv - R [v]x dth;  dv' = -[w]x dv + [R^T g]x dth - Rbi dba - [v]x Rbi dbg;
                    dth' = -[w]x dth - Rbi dbg;  biases: random walks
Why the velocity is in base axes: with a world velocity, the legs' update ties heading to velocity, and the EKF's
linearisation then 'observes' heading that the legs and IMU cannot give (its gyro z bias walked to -0.6 deg/s against a true
+0.17 on the fast loop, decision 88). In base axes gravity enters only through roll and pitch ([R^T g]x has no component about
the vertical), and the legs' update does not touch heading.
Process noise: the datasheet white noise of each sensor (config/sensors.yaml torso_imu) plus `accel_model` / `gyro_model`
(tuning: what the IMU model leaves out), and the bias random walks. The dw x r noise is left out of Q: it is the difference of
two gyro samples, so it telescopes in the velocity instead of adding up.

Updates, each with its own covariance and a chi-square gate on the normalised innovation (`gate_p`); every rejection is logged
with its source and reason (`log`). Lock-out guard: after `relock_n[source]` rejections in a row, that source's next
measurement is applied with its covariance inflated just enough to pass the gate (logged 'inflated'): a filter that has drifted
would otherwise reject every measurement that could correct it.
    legs   y = v_base - (v + bl R^T z)           H_v = I,  H_bl = R^T z,  H_th = [bl R^T z]x
    zupt   y = -v, and y = -Rbi (w_m_mean - bg)   (zero turn rate: makes every gyro bias axis observable at rest)
    vo     y = -( log(R_meas^T R_pred), p_pred - p_meas ), the camera's relative motion predicted from the clone and the
           current pose; H numerically (central differences). Skipped when VO's quality flag is bad. Each VO frame
           re-clones the pose at its own stamp, so the next frame is measured against it (also after a skipped frame).
    height y = z0 - p_z: a weak prior that the base stays near its start height (a single-level home; decision 88).
           Both vertical channels are biased (legs, VO), so without it the height drifts while its covariance does
           not show it. 4e's map matching (the floor) replaces it.
    pose   absolute position and orientation (map matching, 4e)

Late measurements (step 3): every input is an event at its own stamp. The filter keeps the events and a checkpoint of the state
before each for `history_s` (1 s). An event older than the newest one is inserted at its stamp: the filter goes back to the
checkpoint there, applies it, and runs every later event again (IMU predictions and the other updates). A measurement is
applied at the state of the last IMU sample at or before its stamp (1 ms at 1 kHz). Older than the history: rejected ('late').
"""
from __future__ import annotations

import bisect
import dataclasses
import math
from collections import Counter

import numpy as np

from perception.geometry import GRAVITY, exp_so3, log_so3, rot_z, skew, tilt_from_accel

N_BASE, N_FULL = 17, 23
IP, IV, ITH, IBG, IBA, ICP, ICT = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(17, 20),
                                   slice(20, 23))
IBL = 15                                                # leg odometry's vertical velocity bias (world z, m/s)
ICX = 16                                                # camera pitch misalignment: rotation about the camera's x axis, rad
CLONE_SRC = [0, 1, 2, 6, 7, 8]                          # dp, dth: what a clone copies
DEG = math.pi / 180.0
G0 = 9.80665


# ---- chi-square quantiles (no scipy here) ------------------------------------------------------------------------
def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) (Numerical Recipes 6.2: series below a + 1, continued fraction above)."""
    if x <= 0:
        return 0.0
    lg = math.lgamma(a)
    if x < a + 1:
        s = term = 1.0 / a; ap = a
        for _ in range(500):
            ap += 1; term *= x / ap; s += term
            if abs(term) < abs(s) * 1e-14:
                break
        return s * math.exp(-x + a * math.log(x) - lg)
    b = x + 1 - a; c = 1e300; d = 1 / b; h = d
    for i in range(1, 500):
        an = -i * (i - a); b += 2
        d = an * d + b; d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c; c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d; de = d * c; h *= de
        if abs(de - 1) < 1e-14:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - lg) * h


def chi2_cdf(x: float, k: float) -> float:
    return _gammainc_lower(k / 2.0, x / 2.0)


_PPF: dict = {}


def chi2_ppf(p: float, k: float) -> float:
    key = (round(p, 12), k)
    if key not in _PPF:
        lo, hi = 0.0, max(10.0, k + 20 * math.sqrt(2 * k) + 40)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if chi2_cdf(mid, k) < p else (lo, mid)
        _PPF[key] = 0.5 * (lo + hi)
    return _PPF[key]


def _nis(y, H, P, Rm) -> float:
    return float(y @ np.linalg.solve(H @ P @ H.T + Rm, y))


# ---- parameters -----------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EKFParams:
    # IMU noise: from config/sensors.yaml torso_imu (datasheet white noise; bias walks are tuning values there)
    gyro_noise: float = 0.0028 * DEG          # rad/s/sqrt(Hz)
    accel_noise: float = 70e-6 * G0           # m/s^2/sqrt(Hz)
    gyro_walk: float = 0.0002 * DEG           # rad/s/sqrt(s)
    accel_walk: float = 10e-6 * G0            # m/s^2/sqrt(s)
    # initial bias uncertainty: the datasheet's +- offset tolerance as a uniform distribution, sigma = tol / sqrt(3)
    gyro_bias0: float = 0.5 * DEG / math.sqrt(3)
    accel_bias0: float = 20e-3 * G0 / math.sqrt(3)
    # tuning (decisions 88-92; tuned on the recorded walks with tools/fusion_eval.py)
    accel_model: float = 0.02                 # m/s^2/sqrt(Hz), added to accel_noise: what the IMU model leaves out (bias
                                              # error, vibration, lever-arm terms); 0 let VO lose to the IMU (decision 90)
    gyro_model: float = 0.0                   # rad/s/sqrt(Hz), added to gyro_noise
    tilt0: float = 2.0 * DEG                  # roll and pitch from a standing (swaying) robot's accelerometer
    yaw0: float = 0.5 * DEG                   # the caller's start heading
    pos0: float = 0.01                        # m, the caller's start position
    vel0: float = 0.05                        # m/s at start
    history_s: float = 1.0                    # spec step 3
    gate_p: float = 0.999                     # chi-square gate on each update's normalised innovation
    leg_bias0: float = 0.03                   # m/s, initial sigma of the legs' vertical bias
    leg_bias_walk: float = 0.01               # m/s/sqrt(s), its random walk (it changes in turns)
    cam_pitch0: float = 1.0 * DEG             # initial sigma of the camera's pitch misalignment (a constant)
    late_tol_s: float = 0.0011                # newer than (newest - this) counts as on time: no rewind for an IMU period
    zupt_sigma_v: float = 0.01                # m/s, zero-velocity update
    zupt_sigma_w: float = 1.0 * DEG           # rad/s, zero turn rate: a standing robot still sways, 0.5-0.6 deg/s RMS in
                                              # yaw (up to 0.9) in the stand windows of the walks (decision 91)
    vo_cov_scale: float = 2.0                 # VO covariance multiplier (it leaves out depth noise: 4c decision 85); with
    vo_rot_floor: float = 0.02 * DEG          # the floors (rad, m; added in quadrature per axis) VO's own NEES is 1.5-3.7
    vo_pos_floor: float = 0.0005              # against 6 on the walks: a little cautious (decision 89)
    leg_cov_scale: float = 2.0                # leg covariance multiplier (tuning): leg errors stay correlated, at 10 Hz the
                                              # mean error is 0.028 m/s, not the 0.012 independent samples would give;
                                              # with 1, IMU + legs was overconfident in x, y (decision 94)
    clone_tol_s: float = 0.002                # VO frame's previous stamp must match the clone's within this
    relock_n: dict = dataclasses.field(default_factory=lambda: {"vo": 5, "legs": 20})   # lock-out guard (tuning)

    @classmethod
    def from_config(cls, cfg, **over) -> "EKFParams":
        g = lambda k: cfg.get(f"torso_imu.{k}")
        kw = dict(gyro_noise=g("gyro_noise_density_dps_rthz") * DEG, accel_noise=g("accel_noise_density_ug_rthz") * 1e-6 * G0,
                  gyro_walk=g("gyro_bias_walk_dps_rthz") * DEG, accel_walk=g("accel_bias_walk_ug_rthz") * 1e-6 * G0,
                  gyro_bias0=g("gyro_bias_dps") * DEG / math.sqrt(3), accel_bias0=g("accel_bias_mg") * 1e-3 * G0 / math.sqrt(3))
        kw.update(over)
        return cls(**kw)


@dataclasses.dataclass
class Update:
    """One update's outcome (the rejection log, and NIS for consistency checks)."""
    t: float
    source: str
    accepted: bool
    reason: str               # '' accepted; chi2, flag:<VO reason>, no_clone, late, not_started
    nis: float
    dof: int


class _State:
    __slots__ = ("t", "p", "v", "R", "bg", "ba", "bl", "cx", "P", "w_prev", "pc", "Rc", "tc")

    def copy(self) -> "_State":
        s = _State()
        s.t, s.tc, s.bl, s.cx = self.t, self.tc, self.bl, self.cx
        s.p, s.v, s.R, s.bg, s.ba, s.P = self.p.copy(), self.v.copy(), self.R.copy(), self.bg.copy(), self.ba.copy(), self.P.copy()
        s.w_prev = None if self.w_prev is None else self.w_prev.copy()
        s.pc = None if self.pc is None else self.pc.copy()
        s.Rc = None if self.Rc is None else self.Rc.copy()
        return s


class ErrorStateEKF:
    def __init__(self, imu_mount, params: EKFParams | None = None, cam_mount=None):
        self.k = params or EKFParams()
        self.Rbi, self.r = np.asarray(imu_mount.R, float), np.asarray(imu_mount.p, float)
        self.R_bc = None if cam_mount is None else np.asarray(cam_mount.R, float)
        self.p_bc = None if cam_mount is None else np.asarray(cam_mount.p, float)
        self.s: _State | None = None
        self._ev: list = []           # (stamp, seq, kind, payload), stamp order
        self._ck: list = []           # checkpoint before each event
        self._seq = 0
        self.log: dict[int, Update] = {}      # by event seq: a re-run event overwrites its own entry
        self._seq_upd = None
        self.n_rewinds = 0; self.n_rerun = 0
        self._streak: dict = {}       # consecutive chi-square rejections per source (lock-out guard)
        self.trace = None             # set to a list to keep every update's (stamp, source, y, sqrt diag S, sqrt diag R)
        k = self.k
        q = np.zeros(N_FULL)
        q[IV] = k.accel_noise ** 2 + k.accel_model ** 2
        q[ITH] = k.gyro_noise ** 2 + k.gyro_model ** 2
        q[IBG] = k.gyro_walk ** 2
        q[IBA] = k.accel_walk ** 2
        q[IBL] = k.leg_bias_walk ** 2
        self._qc = q                                  # continuous-time spectral densities (per axis)

    # ---- start ------------------------------------------------------------------------------------------------------
    def start(self, t: float, p0, yaw0: float, f_mean=None, v0=(0.0, 0.0, 0.0), R0=None) -> None:
        """Start from the caller's base position and heading. Tilt: from the caller's full attitude R0 if given (a known
        spawn pose), else from the mean specific force f_mean of a robot standing still."""
        k = self.k; s = _State()
        s.t = float(t); s.p = np.array(p0, float)
        s.R = np.asarray(R0, float).copy() if R0 is not None else rot_z(yaw0) @ tilt_from_accel(self.Rbi @ np.asarray(f_mean, float))
        s.v = s.R.T @ np.array(v0, float)
        s.bg = np.zeros(3); s.ba = np.zeros(3); s.bl = 0.0; s.cx = 0.0; s.w_prev = None; s.pc = s.Rc = s.tc = None
        P = np.zeros((N_FULL, N_FULL))
        P[IP, IP] = np.eye(3) * k.pos0 ** 2
        P[IV, IV] = np.eye(3) * k.vel0 ** 2
        P[ITH, ITH] = np.diag([k.tilt0 ** 2, k.tilt0 ** 2, k.yaw0 ** 2])       # base axes; at start the base is near level
        P[IBG, IBG] = np.eye(3) * k.gyro_bias0 ** 2
        P[IBA, IBA] = np.eye(3) * k.accel_bias0 ** 2
        P[IBL, IBL] = k.leg_bias0 ** 2
        P[ICX, ICX] = k.cam_pitch0 ** 2
        P[ICP, ICP] = np.eye(3) * 1e6; P[ICT, ICT] = np.eye(3) * 1e6           # no clone yet
        s.P = P
        self.s = s

    @property
    def started(self) -> bool:
        return self.s is not None

    # nominal state, read-only views of now
    p = property(lambda self: self.s.p)
    v = property(lambda self: self.s.R @ self.s.v)       # world velocity
    vb = property(lambda self: self.s.v)                  # base-frame velocity (the state)
    R = property(lambda self: self.s.R)
    bg = property(lambda self: self.s.bg)
    ba = property(lambda self: self.s.ba)
    bl = property(lambda self: self.s.bl)
    cx = property(lambda self: self.s.cx)
    P = property(lambda self: self.s.P)
    t = property(lambda self: self.s.t)

    # ---- public inputs: each becomes an event ---------------------------------------------------------------------------
    def imu(self, stamp, w_meas, f_meas) -> None:
        self._event(float(stamp), "imu", (np.asarray(w_meas, float), np.asarray(f_meas, float)))

    def legs(self, stamp, v_base, cov) -> None:
        self._event(float(stamp), "legs", (np.asarray(v_base, float), np.asarray(cov, float)))

    def zupt(self, stamp, w_meas_mean) -> None:
        self._event(float(stamp), "zupt", np.asarray(w_meas_mean, float))

    def vo(self, stamp, stamp_prev, R_rel, p_rel, cov, ok: bool, reason: str = "") -> None:
        self._event(float(stamp), "vo", (float(stamp_prev), np.asarray(R_rel, float), np.asarray(p_rel, float),
                                         np.asarray(cov, float), bool(ok), reason))

    def height(self, stamp, z, sigma) -> None:
        self._event(float(stamp), "height", (float(z), float(sigma)))

    def pose_fix(self, stamp, p, R, cov) -> None:
        self._event(float(stamp), "pose", (np.asarray(p, float), np.asarray(R, float), np.asarray(cov, float)))

    # ---- event machinery (late measurements) -----------------------------------------------------------------------
    def _event(self, stamp: float, kind: str, payload) -> None:
        seq = self._seq; self._seq += 1
        if self.s is None:
            if kind != "imu":
                self.log[seq] = Update(stamp, kind, False, "not_started", float("nan"), 0)
            return
        newest = self._ev[-1][0] if self._ev else self.s.t
        if stamp >= newest - self.k.late_tol_s:
            self._ck.append(self.s.copy()); self._ev.append((stamp, seq, kind, payload))
            self._apply(stamp, seq, kind, payload)
        elif stamp < newest - self.k.history_s or (self._ev and stamp < self._ev[0][0]):
            self.log[seq] = Update(stamp, kind, False, "late", float("nan"), 0)
            return
        else:
            i = bisect.bisect_right(self._ev, (stamp, float("inf")))
            self.s = self._ck[i].copy()
            self._ev.insert(i, (stamp, seq, kind, payload)); self._ck.insert(i, None)
            self.n_rewinds += 1
            for j in range(i, len(self._ev)):
                self._ck[j] = self.s.copy()
                self._apply(*self._ev[j])
                self.n_rerun += j > i
        cut = self._ev[-1][0] - self.k.history_s
        if self._ev and self._ev[0][0] < cut:
            n = bisect.bisect_left(self._ev, (cut, -1))
            del self._ev[:n]; del self._ck[:n]

    def _apply(self, stamp, seq, kind, payload) -> None:
        self._seq_upd = seq
        if kind == "imu":
            self._predict(stamp, *payload)
        elif kind == "legs":
            self._upd_legs(stamp, *payload)
        elif kind == "zupt":
            self._upd_zupt(stamp, payload)
        elif kind == "vo":
            self._upd_vo(stamp, *payload)
        elif kind == "pose":
            self._upd_pose(stamp, *payload)
        elif kind == "height":
            self._upd_height(stamp, *payload)

    # ---- predict ---------------------------------------------------------------------------------------------------------
    def _predict(self, stamp, wm, fm) -> None:
        s = self.s
        dt = stamp - s.t
        w = self.Rbi @ (wm - s.bg)
        if dt <= 0:
            s.w_prev = w
            return
        f = self.Rbi @ (fm - s.ba)
        dw = (w - s.w_prev) / dt if s.w_prev is not None else np.zeros(3)
        r = self.r
        ab = f - np.cross(dw, r) - np.cross(w, np.cross(w, r))
        R0 = s.R; vb = s.v
        vw = R0 @ vb
        a = R0 @ ab + GRAVITY
        s.p = s.p + vw * dt + 0.5 * a * dt * dt
        E = exp_so3(w * dt)
        s.R = R0 @ E
        s.v = s.R.T @ (vw + a * dt)
        F = np.eye(N_FULL)
        F[IP, IV] = R0 * dt
        F[IP, ITH] = -R0 @ skew(vb) * dt
        F[IV, IV] = np.eye(3) - skew(w) * dt
        F[IV, ITH] = skew(R0.T @ GRAVITY) * dt
        F[IV, IBA] = -self.Rbi * dt
        F[IV, IBG] = -skew(vb) @ self.Rbi * dt
        F[ITH, ITH] = E.T
        F[ITH, IBG] = -self.Rbi * dt
        P = F @ s.P @ F.T
        P[np.diag_indices(N_FULL)] += self._qc * dt
        s.P = P
        s.w_prev = w; s.t = stamp

    # ---- update ------------------------------------------------------------------------------------------------------------
    def _update(self, stamp, source, y, H, Rm) -> bool:
        s = self.s; P = s.P
        PHt = P @ H.T
        S = H @ PHt + Rm
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            self._log(stamp, source, False, "singular", float("nan"), len(y)); return False
        nis = float(y @ Si @ y)
        if self.trace is not None:
            self.trace.append((stamp, source, y.copy(), np.sqrt(np.diag(S)), np.sqrt(np.diag(Rm))))
        gate = chi2_ppf(self.k.gate_p, len(y))
        reason = ""
        if not math.isfinite(nis):
            self._log(stamp, source, False, "nan", nis, len(y)); return False
        if nis > gate:
            n = self._streak.get(source, 0) + 1
            limit = self.k.relock_n.get(source, 0)
            if not limit or n < limit:
                self._streak[source] = n
                self._log(stamp, source, False, "chi2", nis, len(y)); return False
            # lock-out guard: this source has been rejected `limit` times in a row, so the state is more likely wrong
            # than the measurement. Apply it with its covariance inflated just enough to pass the gate.
            lo, hi = 1.0, 2.0
            while _nis(y, H, P, Rm * hi) > gate and hi < 1e8:
                lo, hi = hi, hi * 4
            for _ in range(40):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if _nis(y, H, P, Rm * mid) > gate else (lo, mid)
            Rm = Rm * hi
            S = H @ PHt + Rm; Si = np.linalg.inv(S)
            reason = "inflated"
        self._streak[source] = 0
        K = PHt @ Si
        dx = K @ y
        IKH = np.eye(N_FULL) - K @ H
        P = IKH @ P @ IKH.T + K @ Rm @ K.T
        s.P = 0.5 * (P + P.T)
        s.p = s.p + dx[IP]; s.v = s.v + dx[IV]; s.R = s.R @ exp_so3(dx[ITH])
        s.bg = s.bg + dx[IBG]; s.ba = s.ba + dx[IBA]; s.bl = s.bl + float(dx[IBL]); s.cx = s.cx + float(dx[ICX])
        if s.pc is not None:
            s.pc = s.pc + dx[ICP]; s.Rc = s.Rc @ exp_so3(dx[ICT])
        self._log(stamp, source, True, reason, nis, len(y))
        return True

    def _log(self, t, source, ok, reason, nis, dof) -> None:
        self.log[self._seq_upd] = Update(t, source, ok, reason, nis, dof)

    def _upd_legs(self, stamp, v_b, cov) -> None:
        s = self.s
        zb = s.R.T[:, 2]                                   # world up, in base axes
        u = s.v + zb * s.bl
        H = np.zeros((3, N_FULL)); H[:, IV] = np.eye(3); H[:, IBL] = zb; H[:, ITH] = skew(zb * s.bl)
        self._update(stamp, "legs", v_b - u, H, cov * self.k.leg_cov_scale)

    def _upd_zupt(self, stamp, wm_mean) -> None:
        s = self.s; k = self.k
        H = np.zeros((6, N_FULL)); H[:3, IV] = np.eye(3); H[3:, IBG] = self.Rbi
        y = np.concatenate([-s.v, self.Rbi @ (wm_mean - s.bg)])
        Rm = np.diag([k.zupt_sigma_v ** 2] * 3 + [k.zupt_sigma_w ** 2] * 3)
        self._update(stamp, "zupt", y, H, Rm)

    def _upd_height(self, stamp, z, sigma) -> None:
        H = np.zeros((1, N_FULL)); H[0, 2] = 1.0
        self._update(stamp, "height", np.array([z - self.s.p[2]]), H, np.array([[sigma * sigma]]))

    def _upd_pose(self, stamp, p, R, cov) -> None:
        s = self.s
        H = np.zeros((6, N_FULL)); H[:3, IP] = np.eye(3); H[3:, ITH] = np.eye(3)
        y = np.concatenate([p - s.p, log_so3(s.R.T @ R)])
        self._update(stamp, "pose", y, H, cov)

    def _clone(self, stamp) -> None:
        s = self.s
        s.pc, s.Rc, s.tc = s.p.copy(), s.R.copy(), stamp
        P = s.P
        P[ICP.start:ICT.stop, :] = P[CLONE_SRC, :]
        P[:, ICP.start:ICT.stop] = P[:, CLONE_SRC]

    def _vo_pred(self, p0, R0, p1, R1, cx):
        R_bc = self.R_bc @ exp_so3(np.array([cx, 0.0, 0.0]))
        Rwc0 = R0 @ R_bc; Rwc1 = R1 @ R_bc
        return Rwc0.T @ Rwc1, Rwc0.T @ (p1 + R1 @ self.p_bc - p0 - R0 @ self.p_bc)

    def _upd_vo(self, stamp, stamp_prev, R_m, p_m, cov, ok, reason) -> None:
        s = self.s; k = self.k
        if s.pc is None or abs(s.tc - stamp_prev) > k.clone_tol_s:
            self._log(stamp, "vo", False, "no_clone", float("nan"), 6)
        elif not ok:
            self._log(stamp, "vo", False, f"flag:{reason}", float("nan"), 6)
        else:
            def g(d):            # d: dp1, dth1, dp0, dth0, dcx (13) -> residual (6)
                Rr, pr = self._vo_pred(s.pc + d[6:9], s.Rc @ exp_so3(d[9:12]), s.p + d[0:3], s.R @ exp_so3(d[3:6]),
                                       s.cx + d[12])
                return np.concatenate([log_so3(R_m.T @ Rr), pr - p_m])
            g0 = g(np.zeros(13))
            J = np.zeros((6, 13)); eps = 1e-6
            for i in range(13):
                d = np.zeros(13); d[i] = eps
                gp = g(d); d[i] = -eps
                J[:, i] = (gp - g(d)) / (2 * eps)
            H = np.zeros((6, N_FULL))
            H[:, IP] = J[:, 0:3]; H[:, ITH] = J[:, 3:6]; H[:, ICP] = J[:, 6:9]; H[:, ICT] = J[:, 9:12]; H[:, ICX] = J[:, 12]
            Rm = cov * k.vo_cov_scale + np.diag([k.vo_rot_floor ** 2] * 3 + [k.vo_pos_floor ** 2] * 3)
            self._update(stamp, "vo", -g0, H, Rm)
        self._clone(stamp)

    # ---- results ---------------------------------------------------------------------------------------------------
    def counts(self) -> dict:
        """{source: {accepted: n, <reason>: n}}."""
        out: dict = {}
        for u in self.log.values():
            c = out.setdefault(u.source, Counter())
            c[("accepted" if not u.reason else f"accepted_{u.reason}") if u.accepted else u.reason] += 1
        return {k: dict(v) for k, v in out.items()}
