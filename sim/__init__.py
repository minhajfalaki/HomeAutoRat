"""Scene loading, the nav bridge and the viewer backend."""
import os as _os
import sys as _sys

# Windows laptops with NVIDIA Optimus: MuJoCo's offscreen OpenGL runs on the integrated GPU unless this is set before the first
# GL context is made, and before onnxruntime is imported (robot/walker.py sets it there too). The Windows per-app GPU setting
# has no effect on it (owner's machine, 2026-12-24). setdefault: an explicit value in the environment wins.
if _sys.platform == "win32":
    _os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")
