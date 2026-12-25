"""IMU strapdown (SPEC_PERCEPTION 4c step 4): integrate the torso IMU alone, with no corrections.

    sd = Strapdown(robot.imu, p0, yaw0)             # start: base position and heading, given by the caller
    sd.gyro(sample); sd.accel(sample)               # torso_imu/gyro and torso_imu/accel Samples, any order
    sd.R, sd.p, sd.v                                # base orientation (base -> world), position, velocity

Start-up: the base's roll and pitch come from the mean of the first `align_n` accelerometer samples (the robot is standing; a
standing humanoid sways, so this is a few-degree estimate), heading and position from the caller. Gravity is the standard
9.80665 m/s^2 along world -z. The gyro is integrated with the exponential map at its own sample times; the accelerometer's
specific force is rotated to the world, gravity added back, and integrated twice. Nothing removes the biases: this is the
drift the filter (4d) has to correct.

The IMU sits off the base origin (robot.imu.p): the base's acceleration differs from the IMU's by the lever-arm terms
(w x (w x r) + dw x r). Those are kept: a_base = a_imu - (dw x r + w x (w x r)), with dw from successive gyro samples.
"""
from __future__ import annotations

import numpy as np

from perception.geometry import GRAVITY, exp_so3, rot_z, tilt_from_accel
from perception.robot import Mount


class Strapdown:
    def __init__(self, mount: Mount, p0, yaw0: float, v0=(0.0, 0.0, 0.0), align_n: int = 100):
        self.Rbi, self.r = mount.R, mount.p          # IMU axes -> base axes; IMU position in the base frame
        self.p = np.array(p0, float); self.v = np.array(v0, float)
        self.yaw0 = float(yaw0)
        self.R = rot_z(self.yaw0)                    # replaced by the aligned attitude once align_n accel samples are in
        self.align_n = align_n; self._acc0: list = []
        self.aligned = False
        self.t_gyro = None; self.w = np.zeros(3); self.dw = np.zeros(3)
        self.t_acc = None
        self.t = None

    def gyro(self, s) -> None:
        w = self.Rbi @ np.asarray(s.data, float)
        if self.t_gyro is not None:
            dt = s.stamp - self.t_gyro
            if dt > 0:
                if self.aligned:
                    self.R = self.R @ exp_so3(0.5 * (self.w + w) * dt)
                self.dw = (w - self.w) / dt
        self.w = w; self.t_gyro = s.stamp; self.t = s.stamp

    def accel(self, s) -> None:
        f = self.Rbi @ np.asarray(s.data, float)
        if not self.aligned:
            self._acc0.append(f)
            if len(self._acc0) >= self.align_n:
                self.R = rot_z(self.yaw0) @ tilt_from_accel(np.mean(self._acc0, 0))
                self.aligned = True; self.t_acc = s.stamp
            return
        f_base = f - (np.cross(self.dw, self.r) + np.cross(self.w, np.cross(self.w, self.r)))
        a = self.R @ f_base + GRAVITY
        dt = s.stamp - self.t_acc if self.t_acc is not None else 0.0
        if dt > 0:
            self.p = self.p + self.v * dt + 0.5 * a * dt * dt
            self.v = self.v + a * dt
        self.t_acc = s.stamp
