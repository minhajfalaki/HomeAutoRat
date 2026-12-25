"""Simulated sensors (SPEC_PERCEPTION 4b). House-agnostic: they read a MuJoCo model/data pair and config/sensors.yaml, nothing
about any particular house. Every value comes from config/sensors.yaml (a datasheet citation or a tuning value)."""
import os as _os
import sys as _sys

# Windows laptops with NVIDIA Optimus: MuJoCo's offscreen OpenGL runs on the integrated GPU unless this is set before the first
# GL context is made, and before onnxruntime is imported (robot/walker.py sets it there too). The Windows per-app GPU setting
# has no effect on it (owner's machine, 2026-12-24). setdefault: an explicit value in the environment wins.
if _sys.platform == "win32":
    _os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")
