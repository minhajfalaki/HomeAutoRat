"""Leg odometry (SPEC_PERCEPTION 4c step 3): the base's velocity from a planted foot, by forward kinematics of the encoders.

    lo = LegOdometry(robot)                          # perception.robot.RobotModel
    lo.contact(sample); lo.gyro(sample)              # contact/<site> and torso_imu/gyro Samples, as they come
    out = lo.encoders(sample)                        # 'encoders' Sample -> LegVelocity or None (no foot planted)
    outs = lo.update(sample)                         # the same, as a list (with hold_s > 0: the velocities that are now final)
    lo.set_attitude(R_wb)                            # contact_point="sole" only: the base's current attitude (tilt)

A foot counts as planted when its heel or toe switch is on. While planted, its contact point c is taken as fixed in the world,
so in the base frame
    0 = v + w x c + dc/dt   ->   v = -(w x c + dc/dt)
with w the base's angular rate (torso gyro, in base axes) and dc/dt from the forward kinematics of two successive encoder
samples. With both feet planted, the two estimates are averaged; their difference is the slip signal.

Contact point (`contact_point`):
  sites  (4c) the planted switches' sites (both = their middle), same switches planted in both samples.
  sole   (4d) the lowest corners of the sole box (within `sole_tol_m` of the lowest, in the world's vertical from the given
         attitude), the same corners in both samples. The foot rolls over its heel edge at touch-down and its toe edge at
         toe-off, and the switch sites sit mid-foot: the robot's 'heel' and 'toe' zones split the sole across its width, not
         along it (decision 88), so they cannot say which edge carries the foot.
Hold (`hold_s`, 4d): the switch reports a foot planted for its debounce time and hysteresis after the foot starts to rise.
Its velocities from the last few tens of ms before lift-off are wrong (base appears to sink by 0.07-0.13 m/s). With hold_s > 0
each foot's velocity is kept that long and dropped if the foot lifts off within it; the rest come out hold_s late, at their own
stamps (the filter applies late measurements at their stamp).

Covariance (diagonal, base axes; all tuning values, LegParams): sigma_v per horizontal axis and sigma_vz vertical, x
`switch_gain` within `switch_s` of any switch changing (heel strike / toe-off: the contact point moves), plus the two feet's
disagreement when both are planted. `slip` is flagged when the disagreement exceeds `slip_mps`.
"""
from __future__ import annotations

import dataclasses
from collections import deque

import numpy as np

from perception.robot import FEET, RobotModel


@dataclasses.dataclass
class LegParams:
    sigma_v: float = 0.03          # m/s per axis, steady stance (tuning)
    switch_s: float = 0.05         # s after a switch change that counts as a foot switch (tuning)
    switch_gain: float = 4.0       # sigma multiplier during a foot switch (tuning)
    slip_mps: float = 0.10         # both feet planted and disagreeing by more than this = slip (tuning)
    sigma_vz: float | None = None  # m/s vertical (None: sigma_v) (tuning)
    contact_point: str = "sites"   # sites (4c) | sole (4d)
    sole_tol_m: float = 0.003      # corners this close to the lowest count as the contact (tuning)
    hold_s: float = 0.0            # 0: every velocity at once (4c) (tuning)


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
        self.R_wb = np.eye(3)
        self.prev = None                                # (t, fk, planted sets)
        self.names = list(robot.encoder_names)          # encoder order (same MJCF as the rig's)
        self.pending: deque = deque()                   # (t, {foot: v}, switching), hold_s > 0
        self.n_dropped = 0

    def contact(self, s) -> None:
        site = s.sensor.split("/", 1)[1]
        st = bool(s.data[0])
        if site in self.on and st != self.on[site]:
            self.on[site] = st; self.t_switch = s.stamp

    def gyro(self, s) -> None:
        self.w = self.Rbi @ np.asarray(s.data, float)

    def set_attitude(self, R_wb) -> None:
        self.R_wb = np.asarray(R_wb, float)

    def planted(self) -> dict[str, tuple]:
        out = {}
        for f, (heel, toe) in FEET.items():
            idx = tuple(i for i, sname in enumerate((heel, toe)) if self.on[sname])
            if idx:
                out[f] = idx
        return out

    def encoders(self, s) -> LegVelocity | None:
        out = self.update(s)
        return out[-1] if out else None

    def update(self, s) -> list[LegVelocity]:
        pos, _ = s.data
        sole = self.p.contact_point == "sole"
        fk = self.robot.soles(self.names, pos) if sole else self.robot.feet(self.names, pos)
        pl = self.planted()
        vs = {}
        if self.prev is not None:
            t0, fk0, pl0 = self.prev
            dt = s.stamp - t0
            for f, idx in pl.items():
                if dt <= 0 or f not in pl0:
                    continue
                if sole:
                    h = (fk0[f] @ self.R_wb.T)[:, 2]
                    sel = h <= h.min() + self.p.sole_tol_m
                else:
                    if pl0[f] != idx:
                        continue                        # contact point changed between the samples: skip this foot now
                    sel = list(idx)
                c = fk[f][sel].mean(0); c0 = fk0[f][sel].mean(0)
                vs[f] = -(np.cross(self.w, c) + (c - c0) / dt)
            lifted = [f for f in pl0 if f not in pl]
        else:
            lifted = []
        switching = s.stamp - self.t_switch < self.p.switch_s
        self.prev = (s.stamp, fk, pl)
        if self.p.hold_s <= 0:
            return [self._combine(s.stamp, vs, switching)] if vs else []
        for f in lifted:                                # drop this foot's last hold_s of velocities
            for t, d, _ in self.pending:
                if t >= s.stamp - self.p.hold_s and f in d:
                    del d[f]; self.n_dropped += 1
        if vs:
            self.pending.append((s.stamp, vs, switching))
        out = []
        while self.pending and self.pending[0][0] <= s.stamp - self.p.hold_s:
            t, d, sw = self.pending.popleft()
            if d:
                out.append(self._combine(t, d, sw))
        return out

    def _combine(self, t, vs: dict, switching: bool) -> LegVelocity:
        v = np.mean(list(vs.values()), 0)
        dis = float(np.linalg.norm(vs["left"] - vs["right"])) if len(vs) == 2 else 0.0
        g = self.p.switch_gain if switching else 1.0
        sig = self.p.sigma_v * g + dis
        sz = (self.p.sigma_v if self.p.sigma_vz is None else self.p.sigma_vz) * g + dis
        return LegVelocity(t, v, np.diag([sig * sig, sig * sig, sz * sz]), tuple(vs), switching, dis > self.p.slip_mps, dis)
