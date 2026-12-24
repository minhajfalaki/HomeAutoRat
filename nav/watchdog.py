"""Progress watchdog (SPEC_NAV Phase 3 step 8): if the robot moves less than 0.1 m in 5 s it is stuck.

Turning in place counts as progress while it turns at least `yaw_progress` in the window (an in-place turn to a heading or
a path direction moves the centre only a few cm); decision 50.
"""
from __future__ import annotations

import math
from collections import deque


class Watchdog:
    def __init__(self, window: float = 5.0, min_move: float = 0.1, yaw_progress: float = 0.5):
        self.window, self.min_move, self.yaw_progress = window, min_move, yaw_progress
        self.hist: deque = deque()

    def reset(self) -> None:
        self.hist.clear()

    def update(self, t: float, x: float, y: float, yaw: float) -> bool:
        """Record a pose; True if stuck."""
        self.hist.append((t, x, y, yaw))
        while len(self.hist) > 2 and self.hist[1][0] <= t - self.window:
            self.hist.popleft()
        t0, x0, y0, yaw0 = self.hist[0]
        if t - t0 < self.window - 1e-9:
            return False
        moved = math.hypot(x - x0, y - y0)
        turned = abs((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        return moved < self.min_move and turned < self.yaw_progress
