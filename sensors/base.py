"""Timing shared by every sensor (SPEC_PERCEPTION 4b step 8).

A sensor samples the simulation at its own rate. Each sample carries
  t_sample  the sim time it was taken (true time);
  stamp     the time the sensor's own clock puts on it: t_sample + clock_offset (a camera clock may run ahead of the IMU's);
  t_ready   when a consumer may see it: t_sample + latency.
Consumers get samples in t_ready order from `ready(t)`, so a time-sync bug (using `stamp` as if it were true time, or ignoring
latency) shows up in simulation as it would on the robot.
"""
from __future__ import annotations

import dataclasses
import heapq
import itertools
from typing import Any


@dataclasses.dataclass
class Sample:
    sensor: str
    t_sample: float
    stamp: float
    t_ready: float
    data: Any


class Sensor:
    name = "sensor"

    def __init__(self, rate_hz: float, latency_s: float = 0.0, clock_offset_s: float = 0.0):
        self.period = 1.0 / float(rate_hz)
        self.latency, self.clock_offset = float(latency_s), float(clock_offset_s)
        self.t_next = 0.0

    def due(self, t: float) -> bool:
        return t + 1e-9 >= self.t_next

    def poll(self, m, d) -> Sample | None:
        """Sample if due (call every physics step). Keeps the sample grid fixed: t_next advances by whole periods."""
        t = float(d.time)
        if not self.due(t):
            return None
        while self.t_next <= t + 1e-9:
            self.t_next += self.period
        return Sample(self.name, t, t + self.clock_offset, t + self.latency, self.measure(m, d, t))

    def measure(self, m, d, t: float):
        raise NotImplementedError


class ReadyQueue:
    """Samples ordered by t_ready; ready(t) pops everything a consumer may see at time t."""

    def __init__(self):
        self._q: list = []; self._n = itertools.count()

    def push(self, s: Sample) -> None:
        heapq.heappush(self._q, (s.t_ready, next(self._n), s))

    def ready(self, t: float) -> list[Sample]:
        out = []
        while self._q and self._q[0][0] <= t + 1e-12:
            out.append(heapq.heappop(self._q)[2])
        return out

    def __len__(self) -> int:
        return len(self._q)
