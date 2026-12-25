"""Foot contact (SPEC_PERCEPTION 4b step 6): a MuJoCo touch sensor per sole half, turned into on/off with a force threshold,
hysteresis and a debounce delay (all configurable: the part is open). Output: (planted bool, force N)."""
from __future__ import annotations

import mujoco

from sensors.base import Sensor
from sensors.config import SensorConfig


class FootSwitch(Sensor):
    def __init__(self, m, cfg: SensorConfig, site: str):
        super().__init__(cfg.get("foot_contact.rate_hz"), cfg.get("foot_contact.latency_s"))
        self.name = f"contact/{site}"
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, site)
        if sid < 0:
            raise KeyError(f"model has no touch sensor {site}")
        self.adr = int(m.sensor_adr[sid])
        self.on_n, self.off_n = cfg.get("foot_contact.on_n"), cfg.get("foot_contact.off_n")
        self.debounce = cfg.get("foot_contact.debounce_s")
        self.state = False; self.t_change = None              # when the raw reading first disagreed with the state

    def measure(self, m, d, t):
        f = float(d.sensordata[self.adr])
        raw = f >= self.on_n if not self.state else f > self.off_n
        if raw != self.state:
            if self.t_change is None:
                self.t_change = t
            if t - self.t_change >= self.debounce - 1e-9:
                self.state = raw; self.t_change = None
        else:
            self.t_change = None
        return self.state, f
