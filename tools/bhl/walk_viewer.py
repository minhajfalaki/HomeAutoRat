"""Watch robot.walker.Walker walk in MuJoCo's viewer, driven from the terminal keyboard (Windows console).

    uv run python tools/bhl/walk_viewer.py [--scene PATH]

W/S forward/back, A/D left/right, Q/E turn left/right (tap again to release), SPACE stop, R reset, X quit.
Click the TERMINAL (not the viewer) so keys reach it. Commands are scaled to the walker's clamp (see --scale)
(vx 0.4, vy 0.2, wz 1.2), so a held key is a full safe command. Status line shows time, command and fall state.
"""
import argparse, contextlib, sys, threading, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
import robot.walker as RW
from robot.walker import Walker, CMD_LIMIT
from keyboard_se2 import KeyboardSe2

DEFAULT_SCENE = ROOT / "work/bhl_run/source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"


class Keys(KeyboardSe2):
    """KeyboardSe2 plus R (reset) and X (quit) flags."""
    def __init__(self):
        super().__init__(); self.reset_req = False; self.quit = False
    def press(self, ch):
        c = ch.lower()
        if c == "r": self.reset_req = True
        elif c == "x": self.quit = True
        else: super().press(ch)


def run(viewer, walker, keys, max_seconds=None, realtime=True):
    t_wall = time.perf_counter(); last_print = 0.0
    while viewer.is_running() and not keys.quit:
        if keys.reset_req:
            walker.reset(); keys.reset_req = False
            for k in ("velocity_x", "velocity_y", "velocity_yaw"): keys.commands[k] = 0.0
        c = keys.commands
        walker.walk(*(np.array([c["velocity_x"], c["velocity_y"], c["velocity_yaw"]]) * CMD_LIMIT))
        with (viewer.lock() if hasattr(viewer, "lock") else contextlib.nullcontext()):   # no half-updated frames in the render thread
            for _ in range(walker.substeps):
                walker.step()
        viewer.sync()
        s = walker.state()
        if time.perf_counter() - last_print > 0.5:
            last_print = time.perf_counter()
            print(f"\r t={s.time:6.1f}s  cmd=({s.command[0]:+.2f},{s.command[1]:+.2f},{s.command[2]:+.2f})  "
                  f"vel_body=({s.vel_body[0]:+.2f},{s.vel_body[1]:+.2f})  tilt={s.tilt_deg:4.1f}  "
                  f"{'FALLEN - press R' if s.fallen else 'walking       '}", end="", flush=True)
        if max_seconds is not None and s.time >= max_seconds:
            break
        if realtime:                                    # hold real time
            ahead = walker.d.time - (time.perf_counter() - t_wall)
            if ahead > 0: time.sleep(ahead)
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", default=str(DEFAULT_SCENE))
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply the walker's safe command limits (1.0 = 0.4/0.2/1.2). >1 is OUTSIDE the measured safe envelope "
                         "(2.0 = 0.8 m/s: bigger strides, but may fall; press R). For comparison only.")
    a = ap.parse_args()
    RW.CMD_LIMIT[:] = RW.CMD_LIMIT * a.scale
    if a.scale > 1: print(f"WARNING: --scale {a.scale}: limits now {RW.CMD_LIMIT}, beyond the measured safe envelope")
    m = mujoco.MjModel.from_xml_path(a.scene); m.opt.timestep = 0.0005; d = mujoco.MjData(m)
    w = Walker(m, d); keys = Keys(); keys.run()
    print("W/S fwd/back  A/D left/right  Q/E turn  SPACE stop  R reset  X quit  (tap a key again to release it)")
    with mujoco.viewer.launch_passive(m, d) as v:
        run(v, w, keys)
