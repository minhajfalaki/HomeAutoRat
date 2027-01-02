"""Foot-floor check (SPEC_NAV Phase 2, step 6): do the feet sink into the floor or slide on it?

    .venv/Scripts/python.exe tools/foot_check.py
Friction is not tuned here: the robot keeps its own geom defaults (foot friction 1.0, upstream's value) and MuJoCo takes the
max of the pair, so foot-floor friction is 1.0 on every floor geom (decision 22). This script measures the result.

Runs, each 0.5 s stand + walk segments (forward 6 s at vx 0.4, turn in place 3 s at wz 1.2, sideways 3 s at vy 0.3):
  apartment_floor   model/scene_bhl_apartment.xml, the main floor box (living room, x 3.75 north: the clear line west of the dining table)
  apartment_exact   the same scene, on the +16 mm floor_exact boxes of the open bathroom (forward 1.5 s and the turn only: small room)
  bench_plane       a flat plane, upstream-like (reference)
Per physics step and foot: penetration (-contact distance) and, while the foot carries load (normal force > 30 N, stance),
the horizontal speed of the foot's contact point. Slip per stance = integral of that speed over the stance.
Writes work/s/foot_check.json and prints a table.
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from robot.walker import Walker                      # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.scene import load_scene, reset_scene        # noqa: E402
import floor_walk as FW                              # noqa: E402

LOAD_N = 30.0
CASES = [dict(name="apartment_floor", scene="apartment", pos=(3.75, 3.4), yaw=math.pi / 2),
         dict(name="apartment_exact", scene="apartment", pos=(1.65, 6.36), yaw=math.pi),
         dict(name="bench_plane", scene="bench", pos=(0.0, 0.0), yaw=0.0)]
PROGRAM = [((0.0, 0.0, 0.0), 0.5), ((0.4, 0.0, 0.0), 6.0), ((0.0, 0.0, 0.0), 1.0), ((0.0, 0.0, 1.2), 3.0), ((0.0, 0.0, 0.0), 1.0),
           ((0.0, 0.3, 0.0), 3.0), ((0.0, 0.0, 0.0), 1.0)]


def run(case):
    if case["scene"] == "apartment":
        m, d = load_scene(HOUSE.robot)
    else:
        m, d = FW.bench_model(dict(steps=[]), 0.0005)
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    z0 = FW.floor_z(m, d, *case["pos"], root)
    w = Walker(m, d, spawn_pos=[*case["pos"], z0], spawn_yaw=case["yaw"])
    if case["scene"] == "apartment": reset_scene(m, d); w.reset()
    if case["name"] == "apartment_exact":
        PROG = [p if p[0] != (0.4, 0.0, 0.0) else ((0.4, 0.0, 0.0), 1.5) for p in PROGRAM if p[0][1] == 0.0]   # bathroom: ~0.6 m free ahead, no room to side-step
    else:
        PROG = PROGRAM
    feet = list(w.feet); fb = {g: m.geom_bodyid[g] for g in feet}
    pen, slip_v, stance, slips, floors = [], [], {g: 0.0 for g in feet}, [], set()
    f6 = np.zeros(6); v6 = np.zeros(6)
    for cmd, dur in PROG:
        if cmd == (0.0, 0.0, 0.0): w.stop()
        else: w.walk(*cmd)
        for _ in range(int(round(dur / w.physics_dt))):
            w.step()
            load = {g: 0.0 for g in feet}; pt = {}
            for i in range(d.ncon):
                c = d.contact[i]
                for g, og in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if g in load and m.body_rootid[m.geom_bodyid[og]] != root:
                        mujoco.mj_contactForce(m, d, i, f6); load[g] += abs(f6[0]); pen.append(-c.dist); pt[g] = c.pos.copy()
                        floors.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, og) or f"geom{og}")
            for g in feet:
                if load[g] > LOAD_N:
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, fb[g], v6, 0)      # world frame, at the body origin
                    r = pt[g] - d.xpos[fb[g]]; v = v6[3:] + np.cross(v6[:3], r)                # velocity of the contact point
                    sp = float(np.hypot(v[0], v[1])); slip_v.append(sp); stance[g] += sp * w.physics_dt
                elif stance[g] > 0:
                    slips.append(stance[g]); stance[g] = 0.0
            if w.fallen: break
    slips += [v for v in stance.values() if v > 0]
    pen = np.array(pen) * 1000; sv = np.array(slip_v); sl = np.array(slips) * 1000
    r = lambda x: round(float(x), 2)
    return dict(name=case["name"], fell=bool(w.fallen), floor_geoms=sorted(floors)[:6],
                penetration_mm=dict(mean=r(pen.mean()), p99=r(np.percentile(pen, 99)), max=r(pen.max())),
                stance_slip_speed_mm_s=dict(median=r(np.median(sv) * 1000), p95=r(np.percentile(sv, 95) * 1000), max=r(sv.max() * 1000)),
                slip_per_stance_mm=dict(n=len(sl), median=r(np.median(sl)), p95=r(np.percentile(sl, 95)), max=r(sl.max())))


def main():
    HOUSE.only("flat")
    out = [run(c) for c in CASES]
    json.dump(out, open(ROOT / "work/s/foot_check.json", "w"), indent=1)
    print("| run | fell | penetration mean / p99 / max (mm) | stance slip speed median / p95 / max (mm/s) | slip per stance n, median / p95 / max (mm) |")
    for o in out:
        p, s, q = o["penetration_mm"], o["stance_slip_speed_mm_s"], o["slip_per_stance_mm"]
        print(f"| {o['name']} | {o['fell']} | {p['mean']} / {p['p99']} / {p['max']} | {s['median']} / {s['p95']} / {s['max']} | {q['n']}, {q['median']} / {q['p95']} / {q['max']} |")
        print("   floor geoms touched:", o["floor_geoms"])


if __name__ == "__main__":
    main()
