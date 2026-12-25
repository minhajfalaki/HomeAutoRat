"""Record a walk with every simulated sensor to an MCAP log (SPEC_PERCEPTION 4b steps 9, 11).

    .venv/Scripts/python.exe tools/sensor_record.py --route living,hall,kids_room --out logs/walk_kids.mcap
        [--seed 0] [--mode active|passive] [--no-lockstep] [--no-images] [--scene model/scene_bhl_sensors.xml]
        [--stand 20]           # stand still N s instead of walking (IMU Allan test)

The robot drives itself with the Phase 3 stack (planner, follower, watchdog) on the TRUE pose: this is a recording, the
estimators come later and run on the log. Route = room names of tools/nav_eval.py (ROOMS) or x,y pairs ("4.4:3.1").
Prints and stores (log metadata 'run') the real-time factor: sim time / wall time, with the share spent in physics, rendering,
matching and the other sensors. House-specific (room names), like the rest of tools/.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="living,hall")
    ap.add_argument("--out", default="logs/walk.mcap")
    ap.add_argument("--scene", default=str(ROOT / "model/scene_bhl_sensors.xml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["active", "passive"])
    ap.add_argument("--no-lockstep", action="store_true")
    ap.add_argument("--no-images", action="store_true", help="don't log the IR images (stereo depth still logged)")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--stand", type=float, default=0.0)
    ap.add_argument("--limit", type=float, default=240.0, help="sim seconds at most")
    a = ap.parse_args()

    import nav_eval as NE
    from nav.navigator import Navigator, TERMINAL
    from robot.walker import Walker
    from sensors.config import SensorConfig
    from sensors.mcaplog import McapLog
    from sensors.rig import SensorRig
    from sim.nav_bridge import SceneNav
    from sim.scene import load_scene, reset_scene

    m, d = load_scene(a.scene)
    w = Walker(m, d); sn = SceneNav(m, d, w)
    pts = []
    for tok in a.route.split(","):
        pts.append(NE.ROOMS[tok] if tok in NE.ROOMS else tuple(float(v) for v in tok.split(":")))
    reset_scene(m, d); mujoco.mj_forward(m, d)
    sx, sy = pts[0]
    syaw = math.atan2(pts[1][1] - sy, pts[1][0] - sx) if len(pts) > 1 else 0.0
    bx, by = sn.base_pose_for(sx, sy, syaw)
    w.spawn_pos = np.array([bx, by, NE.floor_z(m, d, sx, sy, sn.robot.root)]); w.spawn_yaw = syaw
    w.reset()

    cfg = SensorConfig()
    rig = SensorRig(m, cfg, seed=a.seed, camera=not a.no_camera, mode=a.mode, lockstep=not a.no_lockstep)
    log = McapLog(ROOT / a.out if not Path(a.out).is_absolute() else a.out, images=not a.no_images)
    if rig.cam is not None:
        log.camera_info(rig.cam.K)
    nav = Navigator(sn.map, sn.pose, sn.walk, sn.fallen)
    truth_every = max(1, int(round(1 / 200 / m.opt.timestep)))
    k = 0; phys_s = 0.0; log_s = 0.0

    def substeps(n):
        nonlocal k, phys_s, log_s
        for _ in range(n):
            t0 = time.perf_counter(); w.step(); phys_s += time.perf_counter() - t0
            smp = rig.step(m, d)
            t1 = time.perf_counter()
            for s in smp:
                log.sample(s, rig.enc.names)
            if k % truth_every == 0:
                log.truth_pose(d.time, d.qpos[w.bq:w.bq + 3], d.qpos[w.bq + 3:w.bq + 7])
                log.truth_command(d.time, w.cmd)
            log_s += time.perf_counter() - t1
            k += 1

    wall0 = time.perf_counter()
    legs = []
    substeps(int(round(NE.SETTLE_S / m.opt.timestep)))
    if a.stand > 0:
        substeps(int(round(a.stand / m.opt.timestep)))
    else:
        for gx, gy in pts[1:]:
            nav.set_goal(gx, gy, None, t=d.time); t_leg = d.time
            while nav.status not in TERMINAL and d.time < a.limit:
                nav.update(d.time, w.policy_dt)
                substeps(w.substeps)
            legs.append(dict(goal=[gx, gy], status=nav.status if nav.status in TERMINAL else "timeout", reason=nav.reason,
                             sim_s=round(d.time - t_leg, 2)))
            if nav.status != "arrived":
                break
        substeps(int(round(NE.AFTER_S / m.opt.timestep)))
    wall = time.perf_counter() - wall0
    rig.timing.sim_s = phys_s; tm = rig.timing.summary()
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        rev = ""
    run = dict(scene=str(Path(a.scene).resolve().relative_to(ROOT)) if Path(a.scene).resolve().is_relative_to(ROOT) else a.scene,
               route=a.route, seed=a.seed, mode=rig.cam.mode if rig.cam else "none", lockstep=not a.no_lockstep, stand_s=a.stand,
               legs=legs, fell=bool(w.fallen), sim_s=round(d.time, 3), wall_s=round(wall, 2), rtf=round(d.time / wall, 4),
               logging_s=round(log_s, 2), timing=tm, git=rev, clock_offset_s=rig.clock_offset,
               gl_renderer=rig.cam.gl_renderer if rig.cam else None)
    log.metadata("run", run)
    log.metadata("config", dict(path=str(cfg.path.relative_to(ROOT)), used_pending=cfg.used_pending, raw=cfg.raw))
    log.metadata("truth_biases", rig.biases())
    log.close()
    run["counts"] = log.counts
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
