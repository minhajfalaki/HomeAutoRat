"""IMUs (SPEC_PERCEPTION 4b step 4): a MuJoCo gyro or accelerometer read at the part's rate, plus
  white noise     std per sample = noise density * sqrt(rate)  (density in rad/s/sqrt(Hz) or m/s^2/sqrt(Hz));
  constant bias   drawn once per run, uniformly within the datasheet's +- offset tolerance, per axis;
  bias walk       b += walk * sqrt(dt) * N(0, 1) per sample (density of the bias random walk).
Units in config: deg/s, deg/s/sqrt(Hz), mg, ug/sqrt(Hz); converted here. Output: 3-vector in the IMU site's frame, rad/s or m/s^2
(the accelerometer measures specific force, gravity included, as a real one does).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from sensors.base import Sensor
from sensors.config import SensorConfig

G = 9.80665
DEG = math.pi / 180.0


class ImuChannel(Sensor):
    """One MuJoCo sensor (gyro or accelerometer) with its noise model."""

    def __init__(self, m, name: str, mj_sensor: str, rate_hz: float, white: float, bias: float, walk: float,
                 latency_s: float = 0.0, clock_offset_s: float = 0.0, rng: np.random.Generator | None = None):
        super().__init__(rate_hz, latency_s, clock_offset_s)
        self.name = name
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, mj_sensor)
        if sid < 0:
            raise KeyError(f"model has no sensor {mj_sensor}")
        self.adr = int(m.sensor_adr[sid])
        self.rng = rng or np.random.default_rng()
        self.sig_white = white * math.sqrt(rate_hz)
        self.walk = walk
        self.bias = self.rng.uniform(-bias, bias, 3) if bias > 0 else np.zeros(3)   # datasheet +- tolerance, not a sigma
        self.bias0 = self.bias.copy()

    def truth(self, d) -> np.ndarray:
        return np.array(d.sensordata[self.adr:self.adr + 3])

    def measure(self, m, d, t):
        if self.walk > 0:
            self.bias = self.bias + self.walk * math.sqrt(self.period) * self.rng.normal(0.0, 1.0, 3)
        return self.truth(d) + self.bias + self.rng.normal(0.0, self.sig_white, 3)


def imu_pair(m, cfg: SensorConfig, section: str, gyro_sensor: str, acc_sensor: str, rng: np.random.Generator,
             clock_offset_s: float = 0.0) -> tuple[ImuChannel, ImuChannel]:
    """(gyro, accel) channels of one IMU from its config section (torso_imu, camera_imu)."""
    g = lambda k: cfg.get(f"{section}.{k}")
    if section == "torso_imu":
        rg = ra = g("rate_hz")
    else:
        rg, ra = g("gyro_rate_hz"), g("accel_rate_hz")
    lat = g("latency_s")
    gyro = ImuChannel(m, f"{section}/gyro", gyro_sensor, rg, g("gyro_noise_density_dps_rthz") * DEG, g("gyro_bias_dps") * DEG,
                      g("gyro_bias_walk_dps_rthz") * DEG, lat, clock_offset_s, rng)
    acc = ImuChannel(m, f"{section}/accel", acc_sensor, ra, g("accel_noise_density_ug_rthz") * 1e-6 * G, g("accel_bias_mg") * 1e-3 * G,
                     g("accel_bias_walk_ug_rthz") * 1e-6 * G, lat, clock_offset_s, rng)
    return gyro, acc


def allan_deviation(x: np.ndarray, rate_hz: float, n_tau: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a rate signal x (n,) or (n, k): (tau s, adev per column)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    dt = 1.0 / rate_hz; n = len(x)
    theta = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0) * dt])
    ms = np.unique(np.logspace(0, math.log10(max(n // 9, 2)), n_tau).astype(int))
    taus, out = [], []
    for mm in ms:
        d2 = theta[2 * mm:] - 2 * theta[mm:-mm] + theta[:-2 * mm]
        out.append(np.sqrt(0.5 * np.mean(d2 * d2, 0)) / (mm * dt))
        taus.append(mm * dt)
    return np.array(taus), np.array(out)
