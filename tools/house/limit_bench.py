"""Are the places the access report calls out of reach really out of reach (SPEC_HOUSE_STANDARD 6e)? In the reference house the robot is walked straight at each of them, without map or planner.

    .venv/Scripts/python.exe tools/house/limit_bench.py --seeds 110 111        # 6 walks per place and seed, true pose, no camera

The planner never goes there, so a normal run only shows that the map and the report agree. This asks the physics: walls, steps and doors as they are. `in` counts how often its middle got past the obstacle. The last two places are said to be passable and serve as a cross-check."""
from __future__ import annotations

import argparse, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("ROBORAT_HOUSE", "reference")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]
import nav_eval as NE  # noqa: E402
from sim.house import HOUSE  # noqa: E402

# start x, y, heading in degrees, metres to the far side of the obstacle, what the report says
PLACES = dict(corridor_38cm=(3.6, 2.21, 0, 1.0, "too narrow"), step_12cm=(4.45, .95, 0, .85, "step too high"), utility_door=(-3.45, -1.75, 90, .95, "door swings towards the robot"), stairs_up=(1.19, 4.75, -90, .9, "stairs"),
              slider_sill=(4.69, -2.6, -90, 1.1, "reachable"), study_step=(-1.44, 2.61, 125.3, 1.0, "reachable"))
N = 6


def walk(job) -> dict:
    from sim.scene import reset_scene
    n, seed, i = job; x, y, deg, far, _ = PLACES[n]; rng = np.random.default_rng([seed, i, list(PLACES).index(n)]); W = NE._world(); m, d, w, sn = W["m"], W["d"], W["w"], W["sn"]; reset_scene(m, d); u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))]); left = np.array([-u[1], u[0]])
    p0 = np.array([x, y]) + left * rng.uniform(-.03, .03) - u * rng.uniform(0, .1); yaw = math.radians(deg) + rng.uniform(-.08, .08); w.spawn_pos = np.array([*sn.base_pose_for(*p0, yaw), 0.0]); w.spawn_yaw = yaw; w.reset(); v = rng.uniform(.2, .35); best = 0.0
    for k in range(int(12 / w.policy_dt)):
        px, py, a = sn.pose.pose(); r = np.array([px, py]) - [x, y]; e = (math.radians(deg) - 1.2 * float(r @ left) - a + math.pi) % (2 * math.pi) - math.pi
        if k * w.policy_dt > .5: w.walk(float(v), float(np.clip(-1.0 * (r @ left), -.1, .1)), float(np.clip(2 * e, -.6, .6)))
        w.run(w.policy_dt); best = max(best, float(r @ u))
        if w.fallen or best > far: break
    return dict(place=n, far=round(best, 2), got_in=best > far and not w.fallen, fell=bool(w.fallen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); HOUSE.only("reference"); t = time.time()
    if any(200 <= s <= 209 for s in a.seeds): sys.exit("seeds 200-209 are reserved")
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(walk, [(n, s, i) for n in PLACES for s in a.seeds for i in range(N)]))
    for n, q in PLACES.items(): r = [x for x in R if x["place"] == n]; print(f"{n:16}{q[4]:32} in {sum(x['got_in'] for x in r)}/{len(r)}  fell {sum(x['fell'] for x in r)}  furthest {max(x['far'] for x in r):.2f} of {q[3]} m")
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
