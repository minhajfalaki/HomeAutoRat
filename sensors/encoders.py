"""Joint encoders (SPEC_PERCEPTION 4b step 7): the upstream jointpos sensors quantised to the joint-side resolution (motor-shaft
counts per revolution x gear ratio), velocity by finite difference between samples, as the robot computes it."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from sensors.base import Sensor
from sensors.config import SensorConfig


class Encoders(Sensor):
    name = "encoders"

    def __init__(self, m, cfg: SensorConfig, rng: np.random.Generator):
        super().__init__(cfg.get("encoders.rate_hz"), cfg.get("encoders.latency_s"))
        self.q = 2 * math.pi / (cfg.get("encoders.cpr_motor") * abs(cfg.get("encoders.gear_ratio")))
        self.noise = cfg.get("encoders.noise_counts")
        self.rng = rng
        self.names, self.adr = [], []
        for s in range(m.nsensor):
            if m.sensor_type[s] == mujoco.mjtSensor.mjSENS_JOINTPOS:
                self.names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.sensor_objid[s])))
                self.adr.append(int(m.sensor_adr[s]))
        self.adr = np.array(self.adr)
        self.offset = self.rng.uniform(-0.5, 0.5, len(self.adr)) * self.q       # where the count boundaries fall
        self.prev = None

    def measure(self, m, d, t):
        q = d.sensordata[self.adr] + self.offset
        if self.noise > 0:
            q = q + self.rng.normal(0.0, self.noise * self.q, len(q))
        pos = np.round(q / self.q) * self.q - self.offset
        vel = np.zeros_like(pos) if self.prev is None else (pos - self.prev[1]) / max(t - self.prev[0], 1e-9)
        self.prev = (t, pos)
        return pos, vel
