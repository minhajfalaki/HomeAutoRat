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
  (every `height_every_s`)          the height prior: the base near its start height, `height_sigma` (single-level home)
  camera_imu/gyro, d435i             perception.vo (emitter-off frames) -> filter.vo. Its stamps are on the camera clock:
                                     `cam_clock_offset_s` (calibration, 0 unless known) is taken off.
A VOResult computed elsewhere (tools/fusion_eval.py replays cached ones) goes in through `vo_result`.

`offset` is the navigation centre in the base frame (xy), as nav/pose.py's GroundTruthPose takes it.
No truth is read here: tests/test_perception_no_truth.py checks the package.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from perception.ekf import EKFParams, ErrorStateEKF, IP, ITH, N_FULL
from perception.geometry import skew, yaw_of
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


class EstimatedPose:
    def __init__(self, robot: RobotModel, p0, yaw0: float, K=None, offset=(0.0, 0.0), ekf: EKFParams | None = None,
                 legs: LegParams | None = None, params: EstParams | None = None, vo_params=None, cfg=None, R0=None):
        self.robot = robot; self.k = params or EstParams()
        if ekf is None:
            if cfg is None:
                from sensors.config import SensorConfig
                cfg = SensorConfig()
            ekf = EKFParams.from_config(cfg)
        self.f = ErrorStateEKF(robot.imu, ekf, robot.cam)
        self.lo = LegOdometry(robot, legs or LEGS_4D)
        self.vo = None
        if K is not None and self.k.use_vo:
            from perception.vo import VisualOdometry
            self.vo = VisualOdometry(robot, K, vo_params)
        self.p0 = np.asarray(p0, float); self.yaw0 = float(yaw0)
        self.R0 = None if R0 is None else np.asarray(R0, float)
        self.offset = np.array([offset[0], offset[1], 0.0])
        self._gyro: dict[float, np.ndarray] = {}; self._acc: dict[float, np.ndarray] = {}
        self._acc0: list = []
        self._wsum = np.zeros(3); self._wn = 0
        self._t_moving = -1e9; self._t_zupt = -1e9; self._t_leg = -1e9; self._t_height = -1e9
        self.n_zupt = 0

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
                    self.f.start(stamp, self.p0, self.yaw0, R0=self.R0)
                    return
                self._acc0.append(a)
                if len(self._acc0) >= self.k.align_n:
                    self.f.start(stamp, self.p0, self.yaw0, np.mean(self._acc0, 0))
            else:
                self.f.imu(stamp, w, a)
                if self.k.height_sigma > 0 and stamp - self._t_height >= self.k.height_every_s:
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
            self.f.vo(r.t - o, r.t_prev - o, r.R, r.p, r.cov, r.ok, r.reason)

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
