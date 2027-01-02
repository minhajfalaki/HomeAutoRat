"""sensors/depth.py: no depth where there is nothing to match (SPEC_HOUSE_STANDARD 6e).

    .venv/Scripts/python.exe tests/test_depth.py       (or pytest)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sensors.camera import Intrinsics  # noqa: E402
from sensors.config import SensorConfig  # noqa: E402
from sensors.depth import StereoDepth  # noqa: E402


def pair(grey, noise=2.0):
    """A textured wall 20 px apart in the two pictures; its upper part is an empty patch of one grey level."""
    rng = np.random.default_rng(0); big = cv2.GaussianBlur(rng.uniform(30, 220, (480, 900)).astype(np.float32), (0, 0), 1.2); big = (big - big.mean()) * 2 + 120
    L, R = big[:, 20:868].copy(), big[:, 40:888].copy()
    if grey is not None: L[:120] = R[:120] = grey
    return [np.clip(a + rng.normal(0, noise, a.shape), 0, 255).astype(np.uint8) for a in (L, R)]


def depth(grey, **over):
    c = SensorConfig(overrides=over); return StereoDepth(c, Intrinsics.from_fovy(848, 480, c.get("d435i.depth_fov_deg")[1]), 0.05).compute(*pair(grey))


def test_an_empty_black_patch_has_no_depth():
    z = depth(0.0); assert (z[:120, 150:] > 0).mean() < 0.001, (z[:120, 150:] > 0).mean()
    assert (z[135:, 150:] > 0).mean() > 0.95


def test_a_wall_with_texture_keeps_all_its_depth():
    with_, without = depth(None), depth(None, **{"d435i.sgbm.contrast_min": 0.0}); assert np.array_equal(with_, without) and (with_[:, 150:] > 0).mean() > 0.95


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok  ", k)
