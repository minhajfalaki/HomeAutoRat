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
