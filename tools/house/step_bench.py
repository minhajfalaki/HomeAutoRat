"""How high a step the robot crosses, up and down, and how uneven a floor it stands (SPEC_HOUSE_STANDARD 6a). Physics only, on the true pose.

    .venv/Scripts/python.exe tools/house/step_bench.py --test up down patchy --seeds 50 51 --workers 8        # -> work/house_6a/steps_<test>_<seed>.json

  up, down   one edge of the given height, met at 0.3 or 0.4 m/s, up to 30 deg off square, at a random distance (so at any phase of the gait).
             Pass: no fall, and 0.8 m beyond the edge within the time limit.
  square     up, but nearly square (10 deg) and at 0.4 m/s, as the robot meets a step its map knows (nav/steps.py): the access report's limit.
  patchy     tiles of 0.3 m whose heights differ at random by up to the given value: walk 1.5 m, turn round on the spot, walk back.
The planner's rule for floor steps (nav/steps.py) is not used: this is what the robot does when the map does not know the step, or has its height wrong.
A finished seed is kept and skipped, so an interrupted run goes on where it stopped."""
from __future__ import annotations

import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from robot.walker import Walker, CMD_LIMIT  # noqa: E402

OUT = ROOT / "work/house_6a"
MM = dict(up=(0, 5, 10, 16, 20, 26, 30, 35, 40, 45, 50, 55), down=(5, 10, 16, 26, 35, 45, 50, 55, 65, 80, 100), patchy=(0, 5, 10, 15, 20, 30), square=(26, 30, 35, 40, 45, 50))
PER_SEED = 6          # runs per height and seed
XML = """<mujoco><option timestep="0.0005" integrator="Euler"/><default><default class="b"><geom type="box" friction="0.8 0.01 0.001"/></default></default>
<asset><model name="bhl" file="{robot}"/></asset><worldbody>{floor}<frame><attach model="bhl" body="base" prefix=""/></frame></worldbody></mujoco>"""


def box(x0, x1, y0, y1, top, thick=0.3):
    return f'<geom class="b" pos="{(x0 + x1) / 2} {(y0 + y1) / 2} {top - thick / 2}" size="{(x1 - x0) / 2} {(y1 - y0) / 2} {thick / 2}"/>'


def run(job):
    """Several processes that open the same mesh or policy files at once sometimes fail to on Windows; the files are fine (sim/estimated.py). The case itself is fixed by its seed."""
    for k in range(8):
        try:
            return case(job)
        except Exception as e:
            if not (isinstance(e, OSError) or "opening file" in str(e) or "Load model" in str(e)) or k == 7:
                raise
            time.sleep(0.2 + 0.3 * k)


def case(job):
    test, mm, seed, i = job
    rng = np.random.default_rng([seed, i, mm, list(MM).index(test)]); h = mm / 1000
    if test == "patchy":
        n = 14; H = rng.uniform(0, h, (n, n)); H[n // 2 - 4:n // 2 - 2, n // 2 - 1:n // 2 + 1] = 0.0                        # level where it starts
        floor = "".join(box((a - n / 2) * .3, (a - n / 2 + 1) * .3, (b - n / 2) * .3, (b - n / 2 + 1) * .3, H[a, b]) for a in range(n) for b in range(n))
        start, ang, v, goals = np.array([-0.9, 0.0]), 0.0, 0.4, [np.array([0.7, 0.0]), np.array([-0.8, 0.0])]
    else:
        gap = rng.uniform(0.6, 1.0); ang = math.radians(rng.uniform(-30, 30) if test != "square" else rng.uniform(-10, 10)); v = float(rng.choice([0.3, 0.4])) if test != "square" else 0.4; z = -h if test == "down" else h
        floor = box(-3, gap, -4, 4, 0.0) + box(gap, 5, -4, 4, z)
        start = np.zeros(2); goals = [np.array([math.cos(ang), math.sin(ang)]) * (gap + 1.0) / math.cos(ang)]
    m = mujoco.MjModel.from_xml_string(XML.format(robot=(ROOT / "model/bhl/berkeley_humanoid_lite.xml").as_posix(), floor=floor)); d = mujoco.MjData(m)
    w = Walker(m, d, spawn_pos=[*start, 0.0], spawn_yaw=ang); w.run(0.5); tilt = 0.0; why = ""
    for g in goals:
        t1 = d.time + (12.0 if test != "patchy" else 20.0)
        while True:
            w.run(w.policy_dt); s = w.state(); tilt = max(tilt, s.tilt_deg); r = g - s.pos[:2]
            if s.fallen: why = "fell"; break
            if (test != "patchy" and s.pos[0] > gap + 0.8) or np.hypot(*r) < 0.2: break
            if d.time > t1: why = "no progress"; break
            e = (math.atan2(r[1], r[0]) - s.yaw + math.pi) % (2 * math.pi) - math.pi; wz = float(np.clip(2 * e, -CMD_LIMIT[2], CMD_LIMIT[2]))
            w.walk(0.0 if abs(e) > 0.5 else v, 0.0, wz)
        if why: break
    return dict(test=test, mm=mm, seed=seed, i=i, why=why, angle=round(math.degrees(ang)), v=v, tilt=round(float(tilt), 1), t=round(float(d.time), 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test", nargs="+", default=["up", "down", "patchy", "square"], choices=list(MM)); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if any(200 <= s <= 209 for s in a.seeds):
        sys.exit("seeds 200-209 are reserved")
    todo = [(t, s) for t in a.test for s in a.seeds if not (OUT / f"steps_{t}_{s}.json").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for t, s in todo:
            R = list(ex.map(run, [(t, mm, s, i) for mm in MM[t] for i in range(PER_SEED)])); (OUT / f"steps_{t}_{s}.json").write_text(json.dumps(R))
    for t in a.test:
        R = [r for s in a.seeds for r in json.loads((OUT / f"steps_{t}_{s}.json").read_text())]
        print(f"{t} (seeds {a.seeds}):", flush=True)
        for mm in MM[t]:
            q = [r for r in R if r["mm"] == mm]; print(f"  {mm:3d} mm: passed {sum(not r['why'] for r in q)}/{len(q)}, fell {sum(r['why'] == 'fell' for r in q)}, no progress {sum(r['why'] == 'no progress' for r in q)}, largest tilt {max(r['tilt'] for r in q)} deg")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
