"""Multizone ToF (SPEC_PERCEPTION 4b step 5), VL53L5CX: zones x zones over a square FoV, looking along the site's +x.

Per zone a small grid of rays over the zone's own solid angle; the zone's range is the median hit (along the ray, as the sensor
reports), plus Gaussian noise from the datasheet accuracy (2.7 sigma figures: +-15 mm up to 200 mm, +-5 % beyond). A zone whose
rays mostly find nothing within the maximum range is invalid (NaN), as the sensor flags it. Rows go top to bottom and columns
left to right as seen from behind the sensor (the datasheet's flipped zone order is a driver detail; noted, not copied).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from sensors.base import Sensor
from sensors.config import SensorConfig
from sensors.raycast import cast


def zone_dirs(cfg: SensorConfig) -> np.ndarray:
    """Unit direction of each zone's centre in the site frame (rows * cols, 3), in the order of the flattened range frame."""
    zr, zc = cfg.get("tof.zones"); fh, fv = (math.radians(a) for a in cfg.get("tof.fov_deg"))
    el = fv / 2 - (np.arange(zr) + 0.5) * fv / zr; az = fh / 2 - (np.arange(zc) + 0.5) * fh / zc
    v = np.stack([np.ones((zr, zc)), np.tan(np.broadcast_to(az, (zr, zc))), np.tan(np.broadcast_to(el[:, None], (zr, zc)))], -1).reshape(-1, 3)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class ToF(Sensor):
    def __init__(self, m, cfg: SensorConfig, site: str, rng: np.random.Generator):
        super().__init__(cfg.get("tof.rate_hz"), cfg.get("tof.latency_s"))
        self.name = f"tof/{site}"
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.sid < 0:
            raise KeyError(f"model has no site {site}")
        self.body = int(m.site_bodyid[self.sid])
        zr, zc = cfg.get("tof.zones"); rr, rc = cfg.get("tof.rays_per_zone")
        fh, fv = (math.radians(a) for a in cfg.get("tof.fov_deg"))
        self.zones = (zr, zc); self.k = rr * rc
        self.r_min, self.r_max = cfg.get("tof.range_m")
        self.r_max = min(self.r_max, cfg.get("tof.max_range_8x8_dark_white_m"))
        self.acc_near = cfg.get("tof.accuracy_near_mm") / 1000.0; self.acc_far = cfg.get("tof.accuracy_far_frac")
        self.k_sigma = cfg.get("tof.sigma_from_accuracy")
        self.rng = rng
        # ray directions in the site frame: x forward, y left, z up; zone (i, j), i = row from the top, j = column from the left
        dirs = []
        for i in range(zr):
            for j in range(zc):
                for a in range(rr):
                    for b in range(rc):
                        el = fv / 2 - (i + (a + 0.5) / rr) * fv / zr          # elevation, + up
                        az = fh / 2 - (j + (b + 0.5) / rc) * fh / zc          # azimuth, + left
                        v = np.array([1.0, math.tan(az), math.tan(el)])
                        dirs.append(v / np.linalg.norm(v))
        self.dirs_site = np.array(dirs)                                         # (zones * k, 3)

    def measure(self, m, d, t):
        R = d.site_xmat[self.sid].reshape(3, 3)
        dist, _, _ = cast(m, d, d.site_xpos[self.sid], self.dirs_site @ R.T, self.body, cutoff=self.r_max)
        dist = dist.reshape(self.zones[0] * self.zones[1], self.k)
        hit = (dist >= self.r_min) & (dist <= self.r_max)
        out = np.full(len(dist), np.nan)
        ok = hit.sum(1) * 2 > self.k                                            # most rays of the zone found something
        if ok.any():
            r = np.array([np.median(row[h]) for row, h in zip(dist[ok], hit[ok])])
            sig = np.where(r <= 0.2, self.acc_near, self.acc_far * r) / self.k_sigma
            out[ok] = r + self.rng.normal(0.0, 1.0, len(r)) * sig
        return out.reshape(self.zones)
