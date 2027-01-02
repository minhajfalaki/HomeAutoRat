"""Simulation speed against the number of collision shapes (SPEC_HOUSE_STANDARD 6a). Run it alone: it measures wall time.

    .venv/Scripts/python.exe tools/house/shape_speed.py

The robot walks in a circle on a made-up floor of 10 x 11 m; N boxes of 4 to 60 cm stand round it, none within 1.2 m of its way. Then the owner's flat."""
from __future__ import annotations

import sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from robot.walker import Walker  # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.nav_bridge import SceneNav  # noqa: E402
from sim.scene import reset_scene  # noqa: E402

XML = """<mujoco><option timestep="0.0005" integrator="Euler"/><asset><model name="bhl" file="{robot}"/></asset><worldbody>
<geom name="floor" type="box" pos="0 0 -.05" size="6 6 .05" friction="0.8 0.01 0.001"/>{boxes}<frame><attach model="bhl" body="base" prefix=""/></frame></worldbody></mujoco>"""


def speed(m, d, w, secs=3.0, rounds=3):
    w.run(0.5); w.walk(0.3, 0, 0.6); best = 1e9                          # a circle of 0.5 m radius
    for _ in range(rounds):
        t = time.perf_counter(); w.run(secs); best = min(best, (time.perf_counter() - t) / secs)
    return best


def flat(what: str):
    """The flat, or a copy built without its static shapes or without the joints of its parts. (Switching shapes off at run time does not take their cost away.)"""
    s = mujoco.MjSpec.from_file(str(HOUSE.robot))
    if "static" in what:
        for g in [g for g in s.worldbody.geoms if g.name != "floor"]: s.delete(g)
    if "joints" in what:
        for j in [j for b in s.worldbody.bodies if b.name != "base" for j in b.joints]: s.delete(j)
    m = s.compile(); d = mujoco.MjData(m); reset_scene(m, d); w = Walker(m, d); v = speed(m, d, w)
    print(f"{what}: {m.ngeom} geoms, {m.nv} degrees of freedom, {1 / v:.1f} x real time{' (fell)' if w.fallen else ''}", flush=True)


def main():
    rng = np.random.default_rng(0); print("shapes   load s   x real time   ms of work per simulated ms   navigation map s")
    for n in (0, 500, 1000, 2000, 5000, 10000, 20000, 40000):
        P = []
        while len(P) < n:
            x, y = rng.uniform(-5, 5), rng.uniform(-5.5, 5.5)
            if np.hypot(x, y - 0.5) > 1.7: P.append((x, y, rng.uniform(0, 2.4), *rng.uniform(.02, .3, 3)))
        t = time.perf_counter(); m = mujoco.MjModel.from_xml_string(XML.format(robot=(ROOT / "model/bhl/berkeley_humanoid_lite.xml").as_posix(), boxes="".join(
            f'<geom type="box" pos="{x:.3f} {y:.3f} {z:.3f}" size="{a:.3f} {b:.3f} {c:.3f}"/>' for x, y, z, a, b, c in P))); load = time.perf_counter() - t
        d = mujoco.MjData(m); w = Walker(m, d); s = speed(m, d, w); t = time.perf_counter()
        if n: SceneNav(m, d, w, manifest={})
        print(f"{n:6d}   {load:6.1f}   {1 / s:11.1f}   {s:27.3f}   {time.perf_counter() - t:16.1f}{'   (fell)' if w.fallen else ''}", flush=True)
    for what in ("the flat", "without static shapes", "without joints"): flat(what)


if __name__ == "__main__":
    main()
