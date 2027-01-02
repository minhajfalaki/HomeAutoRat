"""Stereo depth (SPEC_PERCEPTION 4b step 2): OpenCV StereoSGBM on the IR pair (rectified by construction in simulation),
disparity -> depth z = fx * baseline / disparity. Invalid pixels (no match, nothing to match, or outside the configured range) are 0.
Nothing to match: a patch without any contrast (a black night sky). The matcher carries the depth of the surroundings across it; a real D435i drops such pixels by a texture threshold too.

Also the scoring helpers used by tools/sensor_eval.py: depth error against MuJoCo's true depth, binned by true distance, and the
fill rate (share of pixels with a valid depth among those where something lies within range).
"""
from __future__ import annotations

import cv2
import numpy as np

from sensors.camera import Intrinsics
from sensors.config import SensorConfig


class StereoDepth:
    def __init__(self, cfg: SensorConfig, K: Intrinsics, baseline: float):
        g = lambda k: cfg.get(f"d435i.sgbm.{k}")
        bs = int(g("block_size")); nd = int(g("num_disparities"))
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs,
                                          disp12MaxDiff=1, uniquenessRatio=int(g("uniqueness_ratio")),
                                          speckleWindowSize=int(g("speckle_window")), speckleRange=int(g("speckle_range")),
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.K, self.b = K, baseline; self.win, self.contrast = int(g("contrast_window")), float(g("contrast_min"))
        self.z_min = max(cfg.get("d435i.min_depth_m"), K.fx * baseline / (nd - 1))
        self.z_max = cfg.get("d435i.ideal_range_m")[1] * 3.0      # computed out to 3x the ideal range; scoring bins say how good

    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        disp = self.sgbm.compute(left, right).astype(np.float32) / 16.0
        z = np.zeros_like(disp)
        ok = disp > 0.5
        z[ok] = self.K.fx * self.b / disp[ok]
        z[(z < self.z_min) | (z > self.z_max)] = 0.0
        if self.contrast > 0:
            g = left.astype(np.float32); k = (self.win, self.win); mean = cv2.blur(g, k)
            empty = (cv2.blur(g * g, k) - mean * mean < self.contrast ** 2).astype(np.uint8)
            z[cv2.dilate(empty, np.ones(k, np.uint8)) > 0] = 0.0      # the whole patch, up to the edge that ends it
        return z


def error_by_distance(z: np.ndarray, z_true: np.ndarray, edges=np.arange(0.25, 4.01, 0.25)):
    """Per true-distance bin: (bin centres, RMS error, median |error|, fill rate, pixel count). Pixels with true depth 0 are skipped."""
    zt = z_true.ravel(); ze = z.ravel()
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (zt >= a) & (zt < b)
        n = int(sel.sum())
        if n == 0:
            rows.append(((a + b) / 2, np.nan, np.nan, np.nan, 0)); continue
        v = sel & (ze > 0)
        e = ze[v] - zt[v]
        rows.append(((a + b) / 2, float(np.sqrt(np.mean(e * e))) if v.any() else np.nan,
                     float(np.median(np.abs(e))) if v.any() else np.nan, float(v.sum() / n), n))
    return np.array(rows, dtype=float)


def fill_rate(z: np.ndarray, z_true: np.ndarray, lo: float, hi: float) -> float:
    sel = (z_true >= lo) & (z_true <= hi)
    return float((z[sel] > 0).sum() / max(sel.sum(), 1))
