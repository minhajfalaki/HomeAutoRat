"""Leg odometry (SPEC_PERCEPTION 4c step 3): the base's velocity from a planted foot, by forward kinematics of the encoders.

    lo = LegOdometry(robot)                          # perception.robot.RobotModel
    lo.contact(sample); lo.gyro(sample)              # contact/<site> and torso_imu/gyro Samples, as they come
    out = lo.encoders(sample)                        # 'encoders' Sample -> LegVelocity or None (no foot planted)

A foot counts as planted when its heel or toe switch is on. While planted, its contact point c (the planted switches' sites;
both = the sole's middle) is taken as fixed in the world, so in the base frame
    0 = v + w x c + dc/dt   ->   v = -(w x c + dc/dt)
with w the base's angular rate (torso gyro, in base axes) and dc/dt from the forward kinematics of two successive encoder
samples (same switches planted in both). With both feet planted, the two estimates are averaged; their difference is the
slip signal.

Covariance (diagonal, base axes; all tuning values, LegParams): sigma_v per axis, x `switch_gain` within `switch_s` of any
switch changing (heel strike / toe-off: the contact point moves), plus the two feet's disagreement when both are planted.
`slip` is flagged when the disagreement exceeds `slip_mps`.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from perception.robot import FEET, RobotModel


@dataclasses.dataclass
class LegParams:
    sigma_v: float = 0.03          # m/s per axis, steady stance (tuning)
    switch_s: float = 0.05         # s after a switch change that counts as a foot switch (tuning)
    switch_gain: float = 4.0       # sigma multiplier during a foot switch (tuning)
    slip_mps: float = 0.10         # both feet planted and disagreeing by more than this = slip (tuning)


@dataclasses.dataclass
class LegVelocity:
    t: float                       # stamp of the encoder sample
    v: np.ndarray                  # base velocity, base axes, m/s
    cov: np.ndarray                # (3, 3)
    feet: tuple                    # which feet were used
    switching: bool
    slip: bool
    disagreement: float            # m/s, both feet planted; 0 otherwise


class LegOdometry:
    def __init__(self, robot: RobotModel, params: LegParams | None = None):
        self.robot = robot; self.p = params or LegParams()
        self.Rbi = robot.imu.R
        self.sites = {s: f for f, ss in FEET.items() for s in ss}
        self.on = {s: False for s in self.sites}
        self.t_switch = -1e9
        self.w = np.zeros(3)
        self.prev = None                                # (t, fk, planted sets)
        self.names = list(robot.encoder_names)          # encoder order (same MJCF as the rig's)

    def contact(self, s) -> None:
        site = s.sensor.split("/", 1)[1]
        st = bool(s.data[0])
        if site in self.on and st != self.on[site]:
            self.on[site] = st; self.t_switch = s.stamp

    def gyro(self, s) -> None:
        self.w = self.Rbi @ np.asarray(s.data, float)

    def planted(self) -> dict[str, tuple]:
        out = {}
        for f, (heel, toe) in FEET.items():
            idx = tuple(i for i, sname in enumerate((heel, toe)) if self.on[sname])
            if idx:
                out[f] = idx
        return out

    def encoders(self, s) -> LegVelocity | None:
        pos, _ = s.data
        fk = self.robot.feet(self.names, pos)
        pl = self.planted()
        out = None
        if self.prev is not None:
            t0, fk0, pl0 = self.prev
            dt = s.stamp - t0
            vs, used = [], []
            for f, idx in pl.items():
                if pl0.get(f) != idx or dt <= 0:
                    continue                            # contact point changed between the samples: skip this foot now
                c = fk[f][list(idx)].mean(0); c0 = fk0[f][list(idx)].mean(0)
                vs.append(-(np.cross(self.w, c) + (c - c0) / dt)); used.append(f)
            if vs:
                v = np.mean(vs, 0)
                dis = float(np.linalg.norm(vs[0] - vs[1])) if len(vs) == 2 else 0.0
                switching = s.stamp - self.t_switch < self.p.switch_s
                sig = self.p.sigma_v * (self.p.switch_gain if switching else 1.0) + dis
                out = LegVelocity(s.stamp, v, np.eye(3) * sig * sig, tuple(used), switching, dis > self.p.slip_mps, dis)
        self.prev = (s.stamp, fk, pl)
        return out
