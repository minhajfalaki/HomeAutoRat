"""Run upstream scripts/sim2sim/play_mujoco.py unchanged, with the gamepad swapped for the keyboard.

Run from work/bhl_run (see tools/bhl/README.md): the upstream MJCF paths do not resolve as shipped,
so that directory mirrors the files the way the script expects them.
    python tools/bhl/play_keyboard.py --config ./configs/policy_humanoid.yaml
"""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
UP = os.environ["BHL_REPO"]
for p in ("source/berkeley_humanoid_lite", "source/berkeley_humanoid_lite_lowlevel"):
    sys.path.insert(0, os.path.join(UP, p))
import importlib; env = importlib.import_module("berkeley_humanoid_lite.environments.mujoco")
from keyboard_se2 import KeyboardSe2
env.Se2Gamepad = KeyboardSe2          # the only change: input reader
runpy.run_path(os.path.join(UP, "scripts/sim2sim/play_mujoco.py"), run_name="__main__")
