"""Lost detection (SPEC_PERCEPTION 4e step 6): teleport the robot mid-walk, live in the simulator, and check that the estimator
reports 'lost' and the robot stops.

    .venv/Scripts/python.exe tools/lost_test.py                         # every case below
    .venv/Scripts/python.exe tools/lost_test.py --case far              # one case
    .venv/Scripts/python.exe tools/lost_test.py --case none             # control: the same walk, no teleport (must stay 'ok')

The robot walks a route with the Phase 3 stack on the TRUE pose (as the recordings do; 4f swaps navigation to the estimate).
perception.estimate.EstimatedPose runs live on every sensor sample (IMU, legs, VO on the projector-off frames, map matching on
the projector-on frames at 2 Hz) and never sees the truth. At `t_teleport` the base is moved: its position and heading jump,
joint angles and the body-frame velocities are kept (the policy's inputs do not change, so it keeps walking), and the floor
height under the new spot is respected. When the estimator's status becomes 'lost', the test stops the robot as navigation would
(the goal is cancelled and a zero command sent) and measures the base speed over the next 2 s.

Cases (house-specific points, like the rest of tools/):
  far     to another room (kitchen), turned 90 deg: the view no longer matches the map anywhere near the estimate
  near    0.6 m sideways and 30 deg, inside the same room: beyond the plausible-correction limit (0.3 m, 10 deg)
  none    no teleport (control: the walk must end 'ok')
  balcony_far, balcony_near, balcony_none    the same three, but the robot is on its way out onto the balcony, looking over the glass railing, where the
          map matcher leaves out what is behind glass (SPEC_CHANGING_HOME 5f): that must not hide a robot that is lost

Output: docs/renders/map_4e/lost_<case>.json, lost_<case>.png, and lost_test.json (all cases); prints a summary.
"""
import argparse, dataclasses, json, math, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402
REN = ROOT / "docs/renders/map_4e"

ROUTE = ["living", "hall", "kids_room"]
T_TELEPORT = 20.0           # sim s after the start of walking
CASES = {"far": dict(to="kitchen", dyaw=90.0), "near": dict(shift=(0.0, 0.6), dyaw=30.0), "none": None,
         "balcony_far": dict(to="kitchen", dyaw=90.0), "balcony_near": dict(shift=(0.0, 0.6), dyaw=30.0), "balcony_none": None}
BALCONY = ["living", "balcony", "living"]; T_BALCONY = 5.5
GLASS = True
STOP_WATCH_S = 2.0          # after 'lost': measure the base speed for this long
LIMIT_S = 60.0


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def run_case(case: str, seed: int = 21, a_out: Path | None = None) -> dict:
    import nav_eval as NE
    from nav.navigator import Navigator, TERMINAL
    from perception.estimate import EstimatedPose
    from perception.geometry import quat_to_mat, wrap, yaw_of
    from perception.mapmatch import MapMatcher, MatchParams, ReferenceMap
    from perception.robot import RobotModel
    from robot.walker import Walker
    from sensors.config import SensorConfig
    from sensors.rig import SensorRig
    from sim.nav_bridge import SceneNav, fixed_glass
    from sim.scene import load_scene, reset_scene
    import mapmatch_eval as ME

    spec = CASES[case]
    NE.SCENE = HOUSE.sensors; m, d = NE._load(load_scene)       # NAV_EVAL_MJB: compiled before, for less memory
    w = Walker(m, d); sn = SceneNav(m, d, w)
    route, t_tele = (BALCONY, T_BALCONY) if case.startswith("balcony") else (ROUTE, T_TELEPORT); pts = [NE.ROOMS[r] for r in route]
    reset_scene(m, d); mujoco.mj_forward(m, d)
    sx, sy = pts[0]; syaw = math.atan2(pts[1][1] - sy, pts[1][0] - sx)
    bx, by = sn.base_pose_for(sx, sy, syaw)
    w.spawn_pos = np.array([bx, by, NE.floor_z(m, d, sx, sy, sn.robot.root)]); w.spawn_yaw = syaw
    w.reset(); mujoco.mj_forward(m, d)
    cfg = SensorConfig()
    rig = SensorRig(m, cfg, seed=seed, camera=True, mode="alternate", lockstep=True)
    robot = RobotModel()
    mm = MapMatcher(ReferenceMap.load(ME.MAP, z_max=ME.MAP_Z_MAX), robot.cam, MatchParams()); mm.set_glass(fixed_glass(m) if GLASS else [])
    sn.door_layer.set_static(mm.ref.P); mm.set_moving(lambda P: sn.door_layer.explains(P, 0.05))      # as in sim/estimated.py; nobody moves a door here
    # the known spawn pose (as on the recorded walks): the base pose after reset
    p0 = d.qpos[w.bq:w.bq + 3].copy(); R0 = quat_to_mat(d.qpos[w.bq + 3:w.bq + 7].copy())
    est = EstimatedPose(robot, p0, yaw_of(R0), K=rig.cam.K.K(), R0=R0, cfg=cfg, matcher=mm)
    nav = Navigator(sn.map, sn.pose, sn.walk, sn.fallen, sn.nav_params())
    track = []; teleported = None; lost_at = None; stopped = None; speeds = []
    t_walk0 = None; goal_i = 1
    nav.set_goal(*pts[goal_i], None, t=d.time)
    wall0 = time.perf_counter()

    def truth():
        return d.qpos[w.bq:w.bq + 3].copy(), quat_to_mat(d.qpos[w.bq + 3:w.bq + 7].copy())

    def step_policy():
        for _ in range(w.substeps):
            w.step()
            for s in rig.step(m, d):
                est.feed(s)

    for _ in range(int(round(NE.SETTLE_S / w.policy_dt))):
        step_policy()
    t_walk0 = d.time
    while d.time - t_walk0 < LIMIT_S and not w.fallen:
        t_rel = d.time - t_walk0
        if spec is not None and teleported is None and t_rel >= t_tele:
            teleported = dict(t=d.time, t_rel=t_rel, **teleport(m, d, w, sn, NE, spec))
        if lost_at is None and est.status() == "lost":
            lost_at = dict(t=d.time, t_rel=t_rel, est_lost_t=est.lost_t)
            nav.cancel()
            sn.walk(0.0, 0.0, 0.0)
        if lost_at is None:
            if nav.status in TERMINAL:
                if nav.status == "arrived" and goal_i + 1 < len(pts):
                    goal_i += 1; nav.set_goal(*pts[goal_i], None, t=d.time)
                elif spec is None:
                    break
            else:
                nav.update(d.time, w.policy_dt)
        else:
            sn.walk(0.0, 0.0, 0.0)
            v = float(np.linalg.norm(d.qvel[w.bd:w.bd + 2]))
            speeds.append((d.time - lost_at["t"], v))
            if d.time - lost_at["t"] >= STOP_WATCH_S:
                break
        step_policy()
        pt, Rt = truth()
        x, y, yaw = est.pose()
        track.append((d.time, pt.copy(), yaw_of(Rt), est.f.p.copy(), yaw_of(est.f.R), est.status()))
    sp = np.array(speeds) if speeds else np.zeros((0, 2))
    tail = sp[sp[:, 0] >= STOP_WATCH_S - 0.5, 1] if len(sp) else np.array([])
    M = est.matches
    after = [r for r in M if teleported and r.t >= teleported["t"]]
    out = dict(case=case, seed=seed, route=route, teleport=teleported, lost=lost_at, fell=bool(w.fallen),
               status_end=est.status(), sim_s=round(d.time - t_walk0, 2), wall_s=round(time.perf_counter() - wall0, 1),
               detect_delay_s=round(lost_at["t"] - teleported["t"], 2) if (lost_at and teleported) else None,
               speed_after_stop_mps=round(float(tail.mean()), 3) if len(tail) else None,
               speed_at_lost_mps=round(float(sp[0, 1]), 3) if len(sp) else None,
               matches_before=dict(n=sum(1 for r in M if not teleported or r.t < teleported["t"]),
                                   applied=sum(1 for r in M if r.applied and (not teleported or r.t < teleported["t"]))),
               matches_after=[dict(t_rel=round(r.t - teleported["t"], 2), ok=r.ok, reason=r.reason, applied=r.applied, n_points=r.n_points,
                                   filter_reason=r.filter_reason, fitness=round(r.fitness, 3), dp=round(r.dp, 3),
                                   dth_deg=round(math.degrees(r.dth), 2)) for r in after],
               max_err_before_m=None)
    if track:
        te = np.array([x[0] for x in track]); pt = np.array([x[1] for x in track]); pe = np.array([x[3] for x in track])
        k = te < (teleported["t"] if teleported else te[-1] + 1)
        err = np.linalg.norm(pt[:, :2] - pe[:, :2], axis=1)
        out["max_err_before_m"] = round(float(err[k].max()), 3)
        out["max_heading_err_before_deg"] = round(float(np.max(np.abs(np.degrees(wrap(
            np.array([x[2] for x in track]) - np.array([x[4] for x in track]))))[k])), 2)
    import pickle
    (ROOT / "work/map_4e").mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(out=out, track=track, speeds=speeds), open(ROOT / f"work/map_4e/lost_{case}__s{seed}.pkl", "wb"))
    plot(out, track, speeds, REN / f"lost_{case}.png" if a_out is None else a_out / f"lost_{case}__s{seed}.png")
    return out


def teleport(m, d, w, sn, NE, spec) -> dict:
    """Move the base: new xy and heading, same joints, body-frame velocities kept, same height above the floor."""
    from perception.geometry import quat_to_mat
    q = d.qpos; v = d.qvel
    p = q[w.bq:w.bq + 3].copy(); quat = q[w.bq + 3:w.bq + 7].copy()
    z_floor0 = NE.floor_z(m, d, p[0], p[1], sn.robot.root)
    if "to" in spec:
        nx, ny = NE.ROOMS[spec["to"]]
    else:
        R = quat_to_mat(quat); fwd = R[:2, 0] / np.linalg.norm(R[:2, 0]); left = np.array([-fwd[1], fwd[0]])
        nx, ny = p[:2] + spec["shift"][0] * fwd + spec["shift"][1] * left
    a = math.radians(spec["dyaw"])
    dq = np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])
    R_old = quat_to_mat(quat)
    q[w.bq:w.bq + 2] = [nx, ny]
    q[w.bq + 2] = p[2] - z_floor0 + NE.floor_z(m, d, nx, ny, sn.robot.root)
    q[w.bq + 3:w.bq + 7] = quat_mul(dq, quat)
    # free joint: qvel linear part is world-frame, angular part body-frame. Keep the body-frame linear velocity.
    vb = R_old.T @ v[w.bd:w.bd + 3]
    v[w.bd:w.bd + 3] = quat_to_mat(q[w.bq + 3:w.bq + 7]) @ vb
    mujoco.mj_forward(m, d)
    return dict(from_xy=[round(float(p[0]), 3), round(float(p[1]), 3)], to_xy=[round(float(nx), 3), round(float(ny), 3)],
                dyaw_deg=spec["dyaw"], jump_m=round(float(np.hypot(nx - p[0], ny - p[1])), 3))


def plot(out, track, speeds, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not track:
        return
    te = np.array([x[0] for x in track]); t0 = te[0]
    pt = np.array([x[1] for x in track]); pe = np.array([x[3] for x in track])
    err = np.linalg.norm(pt[:, :2] - pe[:, :2], axis=1)
    step = np.linalg.norm(np.diff(pt[:, :2], axis=0), axis=1)
    jump = np.flatnonzero(step > 0.2)                       # the teleport: break the true path and the speed there
    ptp = pt[:, :2].copy().astype(float)
    if len(jump):
        ptp = np.insert(ptp, jump + 1, np.nan, axis=0)
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0.05, 0.1, 0.42, 0.8]); a1 = fig.add_axes([0.56, 0.55, 0.42, 0.35]); a2 = fig.add_axes([0.56, 0.1, 0.42, 0.35])
    ax.plot(ptp[:, 0], ptp[:, 1], color="#191919", lw=2, label="true path")
    ax.plot(pe[:, 0], pe[:, 1], color="#f2a600", lw=1.5, label="estimate")
    if out["teleport"]:
        ax.annotate("", xy=out["teleport"]["to_xy"], xytext=out["teleport"]["from_xy"], arrowprops=dict(arrowstyle="->", color="#d03b3b", lw=1.5))
        ax.text(*out["teleport"]["to_xy"], " teleport", color="#d03b3b", fontsize=9)
    ax.set_aspect("equal"); ax.legend(fontsize=8, loc="best"); ax.set_title(f"lost test, case '{out['case']}'", fontsize=11, loc="left")
    a1.semilogy(te - t0, np.maximum(err, 1e-3), color="#f2a600", lw=1.3)
    a1.set_ylabel("position error, xy (m)", fontsize=8)
    st = np.array([x[5] == "lost" for x in track])
    for a in (a1, a2):
        if out["teleport"]:
            a.axvline(out["teleport"]["t"] - t0, color="#d03b3b", lw=1, ls="--")
        if st.any():
            a.axvspan(te[st][0] - t0, te[-1] - t0, color="#f4cccc", alpha=0.6, lw=0)
        a.spines[["top", "right"]].set_visible(False); a.grid(True, color="#e6e6e6", lw=0.6)
    # base speed: from the truth track
    sp = step / np.maximum(np.diff(te), 1e-9)
    sp[jump] = np.nan
    w = 25; sm = np.array([np.nanmean(sp[max(0, i - w // 2): i + w // 2 + 1]) for i in range(len(sp))])
    a2.plot(te[1:] - t0, sm, color="#191919", lw=1.2)
    a2.set_ylabel("true base speed (m/s, 0.1 s mean)", fontsize=8); a2.set_xlabel("time (s); dashed: teleport; shaded: 'lost'", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), action="append")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--no-glass", action="store_true", help="without the matcher's glass rule, to compare")
    ap.add_argument("--out", help="another folder; one lost_<case>__s<seed>.json per run")
    a = ap.parse_args()
    global GLASS
    GLASS = not a.no_glass
    REN.mkdir(parents=True, exist_ok=True)
    for c in a.case or list(CASES):
        r = run_case(c, a.seed, None if a.out is None else Path(a.out))
        if a.out:
            json.dump(r, open(Path(a.out) / f"lost_{c}__s{a.seed}.json", "w"), indent=1); print(f"{c} s{a.seed}: status {r['status_end']} delay {r['detect_delay_s']} fell {r['fell']}", flush=True); continue
        print(json.dumps({k: v for k, v in r.items() if k != "matches_after"}, indent=1), flush=True)
        json.dump(r, open(REN / f"lost_{c}.json", "w"), indent=1)          # one file per case (cases run in parallel)
    if a.out:
        return
    res = {c: json.load(open(REN / f"lost_{c}.json")) for c in CASES if (REN / f"lost_{c}.json").exists()}
    json.dump(res, open(REN / "lost_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
