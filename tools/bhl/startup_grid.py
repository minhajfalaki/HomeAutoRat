"""Start-up grid for the walker's command layer (decisions.md, 2026-12-22): does a command start the robot moving after a pause?

    .venv/Scripts/python.exe tools/bhl/startup_grid.py [--out docs/startup_grid.csv]

For each command (pure turns, pure sidesteps, slow and full forward/backward) and each pause (0 to 3 s), from two starting
states (a) after 3 s of walking at vx 0.4 then stop(), (b) straight after reset(): wait `pause`, send the command for 3 s,
and record how far it got. "started" = turned > 45 deg, or moved > 0.15 m along the commanded axis (the failure mode is
~0.01-0.05 m: the policy stays in its stand). Flat floor (upstream bhl_scene via the work/bhl_run mirror).
"""
import argparse, csv, math, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from robot.walker import Walker  # noqa: E402

SCENE = ROOT / "work/bhl_run/source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"
CMDS = [(0, 0, 1.2), (0, 0, -1.2), (0, 0.3, 0), (0, -0.3, 0), (0.4, 0, 0), (0.3, 0, 0), (0.2, 0, 0), (-0.4, 0, 0), (-0.3, 0, 0), (-0.2, 0, 0)]
PAUSES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 3.0]


def trial(pause, cmd, after_walk):
    m = mujoco.MjModel.from_xml_path(str(SCENE)); m.opt.timestep = 0.0005; d = mujoco.MjData(m)
    w = Walker(m, d, spawn_pos=[0, 0, 0], spawn_yaw=0)
    if after_walk:
        w.walk(0.4, 0, 0); w.run(3.0); w.stop()
    w.run(pause)
    s0 = w.state(); w.walk(*cmd); w.run(3.0); s = w.state()
    c, sn = math.cos(s0.yaw), math.sin(s0.yaw)
    dp = np.array([[c, sn], [-sn, c]]) @ (s.pos[:2] - s0.pos[:2])           # displacement in the start heading frame
    turned = math.degrees(math.atan2(math.sin(s.yaw - s0.yaw), math.cos(s.yaw - s0.yaw)))
    if cmd[2]: started = abs(turned) > 45                                       # 3 s at 1.2 rad/s ~ 206 deg, wraps to ~ -154
    elif cmd[1]: started = dp[1] * np.sign(cmd[1]) > 0.15
    else: started = dp[0] * np.sign(cmd[0]) > 0.15
    return dict(start="after_walk" if after_walk else "after_reset", vx=cmd[0], vy=cmd[1], wz=cmd[2], pause_s=pause,
                dx=round(float(dp[0]), 3), dy=round(float(dp[1]), 3), dyaw_deg=round(turned, 1), fallen=s.fallen,
                started=bool(started and not s.fallen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "docs/startup_grid.csv")); a = ap.parse_args()
    rows = []
    for after in (True, False):
        for cmd in CMDS:
            r = [trial(p, cmd, after) for p in PAUSES]; rows += r
            print(f"{'after walk ' if after else 'after reset'} {str(cmd):16s} " + " ".join(f"{x['pause_s']}:{'ok' if x['started'] else 'NO'}" for x in r), flush=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    bad = [r for r in rows if not r["started"]]
    print(f"{len(rows) - len(bad)}/{len(rows)} started; written {a.out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
