"""Floor walk test (SPEC_NAV Phase 2, step 4): drive the robot over every listed height change and back, using only
Walker.walk(). Two kinds of case:

  apartment  the real scene, model/scene_bhl_apartment.xml (whatever the collision model has at that spot);
  bench      a flat test floor with a step of the TRUE height measured from the visual mesh (tools/floor_scan.py),
             or of the height the collision voxels round it to. Same timestep, integrator and floor friction as the scene.

    .venv/Scripts/python.exe tools/floor_walk.py [--only NAME ...] [--no-record]

Pass = no fall, every waypoint reached within its time limit, and no robot geom other than a foot touches anything
that is not the floor or the step (walls, furniture, door leaves). Recordings (GIF, tracking camera above the walls) go to
work/floor_walk/; failures are also copied to docs/renders/floor_walk/. Results: work/floor_walk/results.json.
Routes and coordinates here are this apartment's (tools/ is house-specific; robot/ and sim/ are not).
"""
from __future__ import annotations

import os, sys
if sys.platform == "win32":
    os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")   # NVIDIA GPU for offscreen OpenGL (see sensors/__init__.py)
import argparse, json, math, shutil, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot.walker import Walker, CMD_LIMIT          # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.scene import load_scene, reset_scene       # noqa: E402

OUT = ROOT / "work/floor_walk"; DOC = ROOT / "docs/renders/floor_walk"
VX = float(CMD_LIMIT[0])                             # full keyboard command (0.4 m/s): what teleop sends

# route: list of (x, y) waypoints; the robot starts at the first, facing the second. back: 'turn' = turn round at the
# far end and walk forward back to the start; 'reverse' = walk backwards back to the start (cramped spaces).
APARTMENT = [
    dict(name="bath_step", feature="open bathroom raised floor (+16 mm), through door_01", route=[(2.6, 6.36), (1.1, 6.36)], back="turn"),
    dict(name="toilet_step", feature="attached toilet raised floor (+16 mm), through door_06", route=[(8.2, 5.28), (8.2, 6.25)], back="reverse"),
    dict(name="balcony_sill", feature="balcony sill (19/26/19 mm, 13 cm deep), through the open slider", route=[(4.07, 2.9), (4.07, 1.3)], back="turn"),
    dict(name="balcony_sill_x415", feature="balcony sill, crossing 0.08 m further east", route=[(4.15, 2.9), (4.15, 1.3)], back="turn"),
    dict(name="balcony_sill_x430", feature="balcony sill, crossing 0.23 m further east", route=[(4.30, 2.9), (4.30, 1.3)], back="turn"),
    dict(name="kids_platform", feature="kids_room storage platform (+54 mm)", route=[(1.6, 9.2), (1.6, 10.0)], back="reverse"),
]
# bench steps: (start x, end x, height) boxes; the robot starts at x = 0 facing +x.
BENCH = [
    dict(name="bench_raised16_turn", feature="+16 mm raised floor, true height (bath/toilet), turn on top", steps=[(0.6, 3.0, 0.016)], route=[(0, 0), (1.6, 0)], back="turn"),
    dict(name="bench_raised16_reverse", feature="+16 mm raised floor, true height, back off it backwards", steps=[(0.6, 3.0, 0.016)], route=[(0, 0), (1.1, 0)], back="reverse"),
    dict(name="bench_sill_true", feature="balcony sill, true profile 19/26/19 mm over 13 cm", steps=[(0.8, 0.85, 0.019), (0.85, 0.88, 0.026), (0.88, 0.93, 0.019)], route=[(0, 0), (1.8, 0)], back="turn"),
    dict(name="bench_sill_collision", feature="balcony sill as the collision voxels have it: one 40 mm box, 8 cm deep", steps=[(0.8, 0.88, 0.04)], route=[(0, 0), (1.8, 0)], back="turn"),
    dict(name="bench_platform54", feature="+54 mm platform, true height (kids_room)", steps=[(0.6, 1.6, 0.054)], route=[(0, 0), (1.1, 0)], back="reverse"),
    dict(name="bench_platform80", feature="+80 mm step: the kids_room platform as the collision voxels have it", steps=[(0.6, 1.6, 0.08)], route=[(0, 0), (1.1, 0)], back="reverse"),
]

BENCH_XML = """<mujoco model="step_bench">
  <option timestep="{dt}" integrator="Euler"/>
  <default><default class="bench"><geom friction="0.8 0.01 0.001" rgba="0.55 0.6 0.65 1"/></default></default>
  <asset><model name="bhl" file="{robot}"/></asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <geom name="floor" class="bench" type="plane" size="0 0 0.05" rgba="0.75 0.75 0.75 1"/>
    {steps}
    <frame pos="0 0 0"><attach model="bhl" body="base" prefix=""/></frame>
  </worldbody>
</mujoco>
"""


def bench_model(case, dt):
    steps = "\n    ".join(f'<geom name="step{i}" class="bench" type="box" pos="{(a + b) / 2} 0 {h / 2}" size="{(b - a) / 2} 1.0 {h / 2}" rgba="0.85 0.55 0.2 1"/>'
                           for i, (a, b, h) in enumerate(case["steps"]))
    xml = BENCH_XML.format(dt=dt, robot=(ROOT / "model/bhl/berkeley_humanoid_lite.xml").as_posix(), steps=steps)
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m)


def floor_z(m, d, x, y, robot_root):
    """Collision floor height under (x, y): ray down from 0.5 m, ignoring the robot (house-agnostic)."""
    geomid = np.zeros(1, np.int32)
    pnt = np.array([x, y, 0.5]); vec = np.array([0.0, 0.0, -1.0])
    dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, robot_root, geomid)
    return 0.0 if dist < 0 else 0.5 - dist


class Recorder:
    def __init__(self, m, d, torso, heading, w=320, h=240, fps=8):
        self.m, self.d, self.fps, self.frames = m, d, fps, []
        self.r = mujoco.Renderer(m, h, w)
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[3] = 1          # apartment collision boxes are group 3
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; self.cam.trackbodyid = torso
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.0, -55.0, math.degrees(heading) + 25
        m.vis.headlight.ambient[:] = 0.55; m.vis.headlight.diffuse[:] = 0.6     # rendering only: the grey boxes read better
        root = m.body_rootid[torso]
        for g in range(m.ngeom):          # rendering only: hide the robot's collision primitives and anything above 2 m (lintels, ceiling)
            top = d.geom_xpos[g][2]
            if (m.body_rootid[m.geom_bodyid[g]] == root and m.geom_group[g] == 3) or (m.geom_bodyid[g] == 0 and top > 2.0):
                m.geom_rgba[g, 3] = 0.0
        self.next_t = 0.0

    def maybe(self):
        if self.d.time + 1e-9 >= self.next_t:
            self.next_t += 1.0 / self.fps
            self.r.update_scene(self.d, self.cam, self.opt); self.frames.append(self.r.render().copy())

    def save(self, path):
        from PIL import Image
        ims = [Image.fromarray(f).quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in self.frames]
        path.parent.mkdir(parents=True, exist_ok=True)
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / self.fps), loop=0, optimize=True)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run_case(case, kind, record=True):
    if kind == "apartment":
        m, d = load_scene(HOUSE.robot)
    else:
        m, d = bench_model(case, 0.0005)
    robot_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    route = [np.array(p, float) for p in case["route"]]
    heading = math.atan2(*(route[1] - route[0])[::-1])
    z0 = floor_z(m, d, *route[0], robot_root)
    w = Walker(m, d, spawn_pos=[route[0][0], route[0][1], z0], spawn_yaw=heading)
    if kind == "apartment":
        reset_scene(m, d); w.reset()                       # parts in their starting state, robot at the route start
    robot_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root}
    feet = set(w.feet)
    floorish = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("floor", "step"))}
    rec = Recorder(m, d, w.torso, heading) if record else None
    stats = dict(max_tilt=0.0, min_height=9.0, body_contacts=0, touched=set(), foot_on=set(), by=set()); trace = []

    def tick():
        w.run(w.policy_dt)
        s = w.state(); stats["max_tilt"] = max(stats["max_tilt"], s.tilt_deg); stats["min_height"] = min(stats["min_height"], s.torso_height)
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            if (g1 in robot_geoms) == (g2 in robot_geoms): continue
            rg, og = (g1, g2) if g1 in robot_geoms else (g2, g1)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[og]) or "world"
            if rg in feet:
                if og not in floorish: stats["foot_on"].add(name)
            elif og not in floorish:
                stats["body_contacts"] += 1; stats["touched"].add(name)
                stats["by"].add(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[rg])}->{name}")
        trace.append((round(d.time, 3), *np.round(s.pos[:2], 3), round(s.yaw, 3), round(s.torso_height, 3), round(s.tilt_deg, 1),
                      round(w._lowest_foot_z(), 4), *np.round(s.command, 2)))
        if rec: rec.maybe()
        return s

    def go_to(target, reverse=False, limit=20.0):
        t_end = d.time + limit
        while d.time < t_end:
            s = tick()
            if s.fallen: return "fell"
            delta = target - s.pos[:2]; dist = float(np.hypot(*delta))
            if dist < 0.20: w.stop(); return "ok"           # 0.2 m: closer than that the 0.33 m turning circle orbits the point
            want = math.atan2(delta[1], delta[0]) + (math.pi if reverse else 0.0)
            err = wrap(want - s.yaw); wz = float(np.clip(2.0 * err, -CMD_LIMIT[2], CMD_LIMIT[2]))
            if abs(err) > 0.5: w.walk(0.0, 0.0, wz)                    # turn in place first
            else: w.walk(-VX if reverse else VX, 0.0, wz)
        return "timeout"

    def settle(sec):
        w.stop(); t_end = d.time + sec
        while d.time < t_end:
            if tick().fallen: return "fell"
        return "ok"

    t0 = time.perf_counter(); legs = []
    res = settle(0.5)
    if res == "ok": res = go_to(route[1]); legs.append(("there", res))
    if res == "ok": res = settle(1.0)
    if res == "ok":
        res = go_to(route[0], reverse=(case["back"] == "reverse")); legs.append(("back", res))
    if res == "ok": res = settle(1.0)
    s = w.state()
    passed = res == "ok" and stats["body_contacts"] == 0
    out = dict(name=case["name"], kind=kind, feature=case["feature"], result="PASS" if passed else "FAIL", why=res if res != "ok" else ("body contact" if not passed else ""),
               legs=legs, back=case["back"], sim_s=round(d.time, 1), wall_s=round(time.perf_counter() - t0, 1),
               max_tilt_deg=round(stats["max_tilt"], 1), min_torso_height_m=round(stats["min_height"], 3), fall_limit_m=round(w.fall_height, 3),
               body_contacts=stats["body_contacts"], touched=sorted(stats["touched"]), contact_pairs=sorted(stats["by"]), feet_touched=sorted(stats["foot_on"]),
               end_pos=[round(float(v), 3) for v in s.pos[:2]])
    with open(OUT / f"{case['name']}_trace.csv", "w") as fh:
        fh.write("t,x,y,yaw,torso_height,tilt_deg,lowest_foot_z,cmd_vx,cmd_vy,cmd_wz\n"); fh.writelines(",".join(map(str, r)) + "\n" for r in trace)
    if rec:
        gif = OUT / f"{case['name']}.gif"; rec.save(gif); out["recording"] = str(gif.relative_to(ROOT)).replace("\\", "/")
        if not passed:
            DOC.mkdir(parents=True, exist_ok=True); shutil.copy2(gif, DOC / gif.name); out["recording"] = str((DOC / gif.name).relative_to(ROOT)).replace("\\", "/")
    return out


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    cases = [(c, "apartment") for c in APARTMENT] + [(c, "bench") for c in BENCH]
    if a.only: cases = [(c, k) for c, k in cases if c["name"] in a.only]
    OUT.mkdir(parents=True, exist_ok=True)
    prev = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else {}
    for c, k in cases:
        r = run_case(c, k, record=not a.no_record); prev[c["name"]] = r
        print(f"{r['result']}  {r['name']:24s} {r['why']:12s} legs={r['legs']} tilt<={r['max_tilt_deg']} h>={r['min_torso_height_m']} "
              f"body_contacts={r['body_contacts']} {r['touched']} feet_on={r['feet_touched']}  ({r['sim_s']} s sim, {r['wall_s']} s wall)", flush=True)
    json.dump(prev, open(OUT / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
