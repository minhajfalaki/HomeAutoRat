"""How far the robot goes after a stop command: braking, latency and reach for the forward ToF stop (SPEC_CHANGING_HOME 5a.4).

    .venv/Scripts/python.exe tools/stop_bench.py [--phases 12] [--workers 6]

On the flat scene (model/scene_bhl_sensors_flat.xml, sensor masses included) the robot walks straight at each speed and is told
to stop, `phases` times per speed at different points of its gait. Measured along the heading at the stop command:
  travel   how far the forward ToF moves on, at its furthest
  nose     how far the robot's foremost collision geom is ahead of the ToF, at the moment of furthest reach
  reach    travel + nose: what the range must be at the stop command for nothing to touch
The largest travel per speed is fitted with v * t_react + v^2 / (2 * braking), v = the commanded speed.
House-agnostic. Output: docs/renders/changing_5a/stop_bench.json and a table on stdout.
"""
from __future__ import annotations

import argparse, json, math, multiprocessing as mp, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCENE = ROOT / "model/scene_bhl_sensors_flat.xml"
OUT = ROOT / "docs/renders/changing_5a"
_W: dict = {}
SPEEDS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4)


def trial(job):
    v, k, n = job
    import mujoco
    import numpy as np
    from robot.walker import Walker
    from sim.nav_bridge import geom_points
    from sim.scene import load_scene, reset_scene
    if not _W:                                              # one model per process
        m, d = load_scene(SCENE); _W.update(m=m, d=d, w=Walker(m, d))
    m, d, w = _W["m"], _W["d"], _W["w"]
    reset_scene(m, d); w.reset()
    root = m.body_rootid[w.torso]
    geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g])]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tof_front")
    w.run(0.5); w.walk(v, 0.0, 0.0)
    w.run(3.0 + 0.8 * k / n)                               # 0.8 s: at least one full gait cycle
    p1 = d.qpos[w.bq:w.bq + 2].copy(); w.run(1.0); p2 = d.qpos[w.bq:w.bq + 2].copy()
    yaw = w.state().yaw; u = np.array([math.cos(yaw), math.sin(yaw)])
    s0 = d.site_xpos[sid][:2] @ u; t0 = d.time
    w.walk(0.0, 0.0, 0.0)
    travel = reach = nose = 0.0; t_far = 0.0; part = ""
    while d.time - t0 < 2.5:
        w.run(0.01)
        s = d.site_xpos[sid][:2] @ u - s0
        fr = [(float((geom_points(m, d, g)[:, :2] @ u).max()), g) for g in geoms]
        f, g = max(fr); f -= s0
        if s > travel:
            travel, t_far = float(s), d.time - t0
        if f > reach:
            reach, nose = f, float(f - s)
            part = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
    return dict(v=v, k=k, speed=float(np.hypot(*(p2 - p1))), travel=travel, reach=float(reach), nose=nose, t_far=t_far, part=part, fell=bool(w.fallen))


def main():
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", type=int, default=12); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT, help="folder for stop_bench.json")
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        R = pool.map(trial, [(v, k, a.phases) for v in SPEEDS for k in range(a.phases)], chunksize=2)
    rows = []
    for v in SPEEDS:
        r = [x for x in R if x["v"] == v]
        rows.append(dict(v=v, walked_mps=float(np.mean([x["speed"] for x in r])), travel_mean=float(np.mean([x["travel"] for x in r])),
                         travel_max=max(x["travel"] for x in r), nose_max=max(x["nose"] for x in r), reach_mean=float(np.mean([x["reach"] for x in r])),
                         reach_max=max(x["reach"] for x in r), t_far_max=max(x["t_far"] for x in r), falls=sum(x["fell"] for x in r),
                         foremost=sorted({x["part"] for x in r})))
    used = [r for r in rows if r["walked_mps"] > 0.5 * r["v"]]         # below that the policy does not really walk
    A = np.array([[r["v"], r["v"] ** 2 / 2] for r in used]); y = np.array([r["travel_max"] for r in used])
    (t, inv), *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = dict(t_react_s=float(t), braking_mps2=float(1 / inv) if inv > 0 else None, resid_max_m=float(np.abs(A @ [t, inv] - y).max()))
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows, fit=fit, trials=R), open(a.out / "stop_bench.json", "w"), indent=1)
    print("| command m/s | walked m/s | travel mean / max m | nose max m | reach mean / max m | furthest after s | falls | foremost |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['v']} | {r['walked_mps']:.3f} | {r['travel_mean']:.3f} / {r['travel_max']:.3f} | {r['nose_max']:.3f} | {r['reach_mean']:.3f} / "
              f"{r['reach_max']:.3f} | {r['t_far_max']:.2f} | {r['falls']} | {', '.join(r['foremost'])} |")
    print(fit)


if __name__ == "__main__":
    main()
