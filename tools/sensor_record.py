"""Record a walk with every simulated sensor to an MCAP log (SPEC_PERCEPTION 4b steps 9, 11).

    .venv/Scripts/python.exe tools/sensor_record.py --route living,hall,kids_room --out logs/walk_kids.mcap
        [--seed 0] [--mode active|passive|alternate] [--no-lockstep] [--no-images] [--scene model/scene_bhl_sensors.xml]
        [--stand 20]           # stand still N s instead of walking (IMU Allan test)
        [--spin 0.8:50,0:5,-0.8:50]   # instead of a route: wz (rad/s) : seconds, in turn, from the route's first point
        [--vmax 0.25 --a-lat 0.06]    # follower top speed and lateral-acceleration limit (defaults: nav/follower.py)
        [--no-right] [--no-truth-depth]   # leave the right IR image / MuJoCo's true depth out of the log (size)

        [--door-seed N]   # a door walk (tools/door_script.py): random door angles, a stop of --face s facing each door near the route,
                          # one door moved while out of view, true angles logged in /truth/doors (10 Hz)

The robot drives itself with the Phase 3 stack (planner, follower, watchdog) on the TRUE pose: this is a recording, the
estimators come later and run on the log. Route = room names of tools/nav_eval.py (ROOMS) or points "x:y" or "x:y:yaw_deg" (yaw: the heading to arrive with).
Prints and stores (log metadata 'run') the real-time factor: sim time / wall time, with the share spent in physics, rendering,
matching and the other sensors. House-specific (room names), like the rest of tools/.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP_V = 0.4          # m/s: legs that cross a floor step are walked at least this fast (nav/follower.py default top speed)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="living,hall")
    ap.add_argument("--out", default="logs/walk.mcap")
    ap.add_argument("--scene", default=str(HOUSE.sensors))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["active", "passive", "alternate"])
    ap.add_argument("--no-lockstep", action="store_true")
    ap.add_argument("--no-images", action="store_true", help="don't log the IR images (stereo depth still logged)")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--stand", type=float, default=0.0)
    ap.add_argument("--limit", type=float, default=240.0, help="sim seconds at most")
    ap.add_argument("--spin", default="", help="wz:seconds,... in place of the route")
    ap.add_argument("--vmax", type=float); ap.add_argument("--a-lat", type=float)
    ap.add_argument("--no-right", action="store_true"); ap.add_argument("--no-truth-depth", action="store_true")
    ap.add_argument("--door-seed", type=int); ap.add_argument("--face", type=float, default=1.5)
    a = ap.parse_args()

    import nav_eval as NE
    import dataclasses
    from nav.navigator import Navigator, NavParams, TERMINAL
    from robot.walker import Walker
    from sensors.config import SensorConfig
    from sensors.mcaplog import McapLog
    from sensors.rig import SensorRig
    from sim.nav_bridge import SceneNav
    from sim.scene import load_scene, reset_scene

    m, d = load_scene(a.scene)
    w = Walker(m, d); sn = SceneNav(m, d, w)
    pts, yaws = [], []
    for tok in a.route.split(","):
        if tok in NE.ROOMS:
            pts.append(NE.ROOMS[tok]); yaws.append(None)
        else:
            v = [float(x) for x in tok.split(":")]
            pts.append((v[0], v[1])); yaws.append(math.radians(v[2]) if len(v) > 2 else None)
    reset_scene(m, d); mujoco.mj_forward(m, d)
    sx, sy = pts[0]
    syaw = yaws[0] if yaws[0] is not None else (math.atan2(pts[1][1] - sy, pts[1][0] - sx) if len(pts) > 1 else 0.0)
    bx, by = sn.base_pose_for(sx, sy, syaw)
    w.spawn_pos = np.array([bx, by, NE.floor_z(m, d, sx, sy, sn.robot.root)]); w.spawn_yaw = syaw
    w.reset()

    cfg = SensorConfig()
    rig = SensorRig(m, cfg, seed=a.seed, camera=not a.no_camera, mode=a.mode, lockstep=not a.no_lockstep)
    log = McapLog(ROOT / a.out if not Path(a.out).is_absolute() else a.out, images=not a.no_images,
                  truth_depth=not a.no_truth_depth, right=not a.no_right)
    ds = None
    if a.door_seed is not None:
        from door_script import DoorScript
        ds = DoorScript(m, d, w, sn, rig.cam.K.K(), (rig.cam.K.h, rig.cam.K.w), a.door_seed, a.face); doors0 = ds.draw(pts)
    if rig.cam is not None:
        log.camera_info(rig.cam.K)
    passages = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(("door_", "balcony_slider"))]

    def door_angles():
        """Each door's opening (deg; the slider in m) at the end of a leg: a passive leaf pushed shut shows here."""
        out = {}
        for n in passages:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); v = float(d.qpos[m.jnt_qposadr[j]])
            out[n] = round(v, 3) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else round(math.degrees(v), 1)
        return out

    fp = sn.nav_params().follower
    if a.vmax is not None:
        fp = dataclasses.replace(fp, v_max=a.vmax, v_min=min(fp.v_min, a.vmax))
    if a.a_lat is not None:
        fp = dataclasses.replace(fp, a_lat=a.a_lat)
    nav = Navigator(sn.map, sn.pose, sn.walk, sn.fallen, NavParams(follower=fp))
    truth_every = max(1, int(round(1 / 200 / m.opt.timestep)))
    doors_every = max(1, int(round(0.1 / m.opt.timestep)))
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
            if ds is not None and k % doors_every == 0:
                log.truth_doors(d.time, ds.q())
            log_s += time.perf_counter() - t1
            k += 1
        if ds is not None:
            ds.step()

    wall0 = time.perf_counter()
    legs = []
    substeps(int(round(NE.SETTLE_S / m.opt.timestep)))
    if a.stand > 0:
        substeps(int(round(a.stand / m.opt.timestep)))
    elif a.spin:
        for i_s, tok in enumerate(a.spin.split(",")):
            wz, secs = (float(v) for v in tok.split(":"))
            sn.walk(0.0, 0.0, wz); t_leg = d.time
            while d.time - t_leg < secs and d.time < a.limit and not w.fallen:
                substeps(w.substeps)
                if ds is not None and wz == 0.0 and i_s:           # standing between two spins: face what is near, then move one of them
                    if (n := ds.to_face()):
                        ds.face(n, lambda: substeps(w.substeps)); sn.walk(0.0, 0.0, 0.0)
                    else:
                        ds.try_move(pts)
            if ds is not None:
                ds.new_leg()
            legs.append(dict(spin_wz=wz, sim_s=round(d.time - t_leg, 2), fell=bool(w.fallen)))
        sn.walk(0.0, 0.0, 0.0)
        substeps(int(round(NE.AFTER_S / m.opt.timestep)))
    else:
        for i_g, ((gx, gy), gyaw) in enumerate(zip(pts[1:], yaws[1:])):
            if ds is not None:
                ds.new_leg(); ds.tell()
            nav.p.follower = fp
            nav.set_goal(gx, gy, gyaw, t=d.time); t_leg = d.time
            v_leg = fp.v_max
            if fp.v_max < STEP_V and nav.result is not None and nav.result.path is not None \
                    and bool(np.any(sn.map.near_step(nav.result.path))):
                # this leg crosses a floor step: the follower crosses steps at its top speed, and below ~0.35-0.4 m/s the
                # policy stalls on the edge (decisions 43, 57), so a slow walk takes such legs at the default top speed
                nav.p.follower = dataclasses.replace(fp, v_max=STEP_V); v_leg = STEP_V
                nav.set_goal(gx, gy, gyaw, t=d.time)
            while nav.status not in TERMINAL and d.time < a.limit:
                nav.update(d.time, w.policy_dt)
                substeps(w.substeps)
                if ds is not None and round(d.time / w.policy_dt) % 5 == 0 and nav.status not in TERMINAL:
                    if i_g >= (len(pts) - 1) // 3:                  # from the second third on
                        ds.try_move(pts[i_g + 1:])
                    if (n := ds.to_face()):
                        ds.face(n, lambda: substeps(w.substeps)); ds.tell(); nav.set_goal(gx, gy, gyaw, t=d.time)
            legs.append(dict(goal=[gx, gy], v_max=v_leg, doors=door_angles(), status=nav.status if nav.status in TERMINAL else "timeout", reason=nav.reason,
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
               route=a.route, spin=a.spin, vmax=fp.v_max, a_lat=fp.a_lat, seed=a.seed, mode=rig.cam.mode if rig.cam else "none", lockstep=not a.no_lockstep, stand_s=a.stand,
               legs=legs, fell=bool(w.fallen), sim_s=round(d.time, 3), wall_s=round(wall, 2), rtf=round(d.time / wall, 4),
               logging_s=round(log_s, 2), timing=tm, git=rev, clock_offset_s=rig.clock_offset,
               gl_renderer=rig.cam.gl_renderer if rig.cam else None)
    if ds is not None:
        run.update(door_seed=a.door_seed, doors_start=doors0, faced=ds.faced, moved=ds.moved)
    run["robot"] = str(w.robot)
    log.metadata("run", run)
    log.metadata("config", dict(path=str(cfg.path.relative_to(ROOT)), used_pending=cfg.used_pending, raw=cfg.raw))
    log.metadata("truth_biases", rig.biases())
    log.close()
    run["counts"] = log.counts
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
