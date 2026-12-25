"""Pose sources (SPEC_NAV Phase 3 step 7). The navigator asks a PoseSource for (x, y, yaw) of the robot's navigation centre
and nothing else, so Phase 4 can swap in an estimator without touching the rest.
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class PoseSource(Protocol):
    def pose(self) -> tuple[float, float, float]:
        """(x, y, yaw) of the navigation centre, world frame."""
        ...


class GroundTruthPose:
    """Reads the simulator's true pose from qpos: a free joint at `adr` (x y z qw qx qy qz). The navigation centre sits at a fixed
    `offset` (xy, metres) in the base frame, measured once from the robot model (the free-joint frame is not the footprint's middle)."""

    def __init__(self, qpos: np.ndarray, adr: int, offset=(0.0, 0.0)):
        self.qpos, self.adr, self.offset = qpos, int(adr), np.asarray(offset, float)

    def pose(self) -> tuple[float, float, float]:
        q = self.qpos[self.adr:self.adr + 7]
        w, x, y, z = q[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = math.cos(yaw), math.sin(yaw)
        return (float(q[0] + c * self.offset[0] - s * self.offset[1]), float(q[1] + s * self.offset[0] + c * self.offset[1]), yaw)


class NoisyPose:
    """Test mode (SPEC_PERCEPTION 4a step 4): another PoseSource's pose plus a slowly varying error, as a localisation estimate
    would have. Per axis an Ornstein-Uhlenbeck process (stationary std `sigma_xy`, `sigma_yaw`; correlation time `tau` s), then
    the position error is clipped to a length of `max_xy` and the heading error to +-`max_yaw`. With sigma = max the error sits
    near its bound most of the time: a worst case for a 5 cm, 2 deg estimate, not an average one. `clock()` gives the sim time;
    the error moves only when time moves, so several calls in one tick agree."""

    def __init__(self, src: PoseSource, clock, sigma_xy: float = 0.05, sigma_yaw: float = math.radians(2.0), tau: float = 1.0,
                 max_xy: float = 0.05, max_yaw: float = math.radians(2.0), seed: int = 0):
        self.src, self.clock = src, clock
        self.sig = np.array([sigma_xy, sigma_xy, sigma_yaw]); self.tau = float(tau)
        self.max_xy, self.max_yaw = float(max_xy), float(max_yaw)
        self.rng = np.random.default_rng(seed)
        self.e = self.rng.normal(0.0, 1.0, 3) * self.sig        # start in the stationary distribution
        self.t = None

    def error(self) -> np.ndarray:
        """Current (dx, dy, dyaw) after clipping."""
        t = float(self.clock())
        if self.t is not None and t > self.t:
            a = math.exp(-(t - self.t) / self.tau)
            self.e = a * self.e + math.sqrt(1.0 - a * a) * self.sig * self.rng.normal(0.0, 1.0, 3)
        self.t = t
        e = self.e.copy()
        n = math.hypot(e[0], e[1])
        if n > self.max_xy:
            e[:2] *= self.max_xy / n
        e[2] = min(max(e[2], -self.max_yaw), self.max_yaw)
        return e

    def pose(self) -> tuple[float, float, float]:
        x, y, yaw = self.src.pose()
        e = self.error()
        return float(x + e[0]), float(y + e[1]), float((yaw + e[2] + math.pi) % (2 * math.pi) - math.pi)
