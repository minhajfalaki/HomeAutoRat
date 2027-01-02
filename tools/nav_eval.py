"""Navigation test suite (SPEC_NAV Phase 3 step 10). Headless, faster than real time, several worker processes.

    .venv/Scripts/python.exe tools/nav_eval.py [--pairs 100] [--seed 0] [--workers 12] [--only NAME ...] [--no-pairs] [--no-gif]

Runs the real stack: sim.nav_bridge.SceneNav (scene + manifest -> nav map) and nav.navigator.Navigator driving
robot.walker.Walker through walk() only. Each run starts from the scene's starting state (sim.scene.reset_scene) with the
robot stood at the start for 0.5 s.

The pose navigation sees is picked by config/nav.yaml (`pose_source`), or --pose here:
  truth     nav.pose.GroundTruthPose;
  estimate  perception/estimate.py on the simulated sensors (sim/estimated.py), with the rules of sim/supervisor.py (half
            speed, 'uncertain', 'lost', the ToF safety stop), on the house's scene_sensors.xml. Slow: a few workers, about 0.1x
            real time each. --noise-seed seeds the sensors.
Scoring (contacts, success, falls, final error) always uses the true pose.

Cases
  pairs     100 random start/goal pairs in free space (fixed seed): cells free under the full inflation, outside doorway zones,
            not in a component touching the grid border (outside the apartment), at least 1 m apart; random headings.
            "Reachable" = same connected component in the starting state; an unreachable pair must be reported within 2 s.
  named     room to room, through every doorway (both ways, points found from the zones), around the largest furniture, the
            narrowest corridor, a goal behind a closed door, a goal inside furniture (and one on its edge, which snaps).
            Coordinates are this apartment's (tools/ is house-specific; nav/ is not).

Per run: outcome, time, walked length vs A* length, contacts, fall, final position and heading error.
Contacts (decision 45): a contact between a robot geom and anything that is not walkable floor is
  allowed  if the robot geom is an arm geom and the robot's centre is inside a doorway zone;
  counted  otherwise (legs, feet, torso anywhere; arms outside the zones).
Repeats (SPEC_CHANGING_HOME 5a.3): live runs do not repeat exactly, so every case runs --repeats times (3), each with its own
sensor noise, and is reported as passes out of 3.
Contact classes (5a.6, sim/contacts.py): new obstacles, static house, movable parts (with how far each part was moved), checked at
every physics step and reported beside the counted / allowed rule of decision 45. Touching a new obstacle always fails the run.
Flight recorder (5a.2, sim/flight.py): the last 30 s before any failure, in <out>/flights/<case>__r<repeat>__<failure>.mcap.
Comparing robots (5b): --robot picks one from config/robot.yaml. The random pairs and doorway points depend on the robot's width, so write
the list once (--save-cases F) and give it to both (--cases F). A true-pose run repeats exactly, so --start-jitter moves the start of
repeats 1, 2, ... a little (seeded by case and repeat, the same for every robot). --follower v_min=0.3 ... overrides nav.follower settings.
--tof-stop: with --pose truth, also runs the forward ToF and its safety stop (fast check for false stops).

Outputs: work/nav_eval/results.csv, summary.json, summary.md (with --only: work/nav_eval/only/, pictures included); top-down plots of every failure in docs/renders/nav_eval/;
GIFs of failures in docs/renders/nav_eval/ unless --no-gif.
Every failed walk gets a picture sheet, and a video where the failure is a movement: <out>/pictures/, all on pictures/index.html (tools/failure_pictures.py).
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # numpy otherwise reserves ~600 MB per worker for its thread buffers
import argparse, csv, json, math, multiprocessing as mp, shutil, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

from sim.supervisor import STOPS

OUT = ROOT / "work/nav_eval"; DOC = ROOT / "docs/renders/nav_eval"
SCENE = Path(_os.environ.get("NAV_EVAL_SCENE") or HOUSE.robot)
SETTLE_S, AFTER_S = 0.5, 1.0
UNREACHABLE_LIMIT_S = 2.0
BLOCKED_LIMIT_S = 30.0

# ---- the named cases of one house, houses/flat (world metres; yaw radians or None = arrive facing along the path) --------------------
SPAWN = (4.43, 3.07)
HALL = (3.75, 6.5)
ROOMS = dict(living=SPAWN, balcony=(4.2, 1.3), hall=HALL, guest_bedroom=(2.72, 4.4), open_bathroom=(1.1, 6.37),
             master_bedroom=(7.05, 4.0), attached_toilet=(8.22, 6.35), kitchen=(8.45, 8.3), kids_room=(2.05, 9.3))
NAMED = [
    dict(name="room_guest_to_master", start=(*ROOMS["guest_bedroom"], math.pi / 2), goal=(*ROOMS["master_bedroom"], -math.pi / 2)),
    dict(name="room_bath_to_toilet", start=(*ROOMS["open_bathroom"], 0.0), goal=(*ROOMS["attached_toilet"], None)),
    dict(name="room_kitchen_to_guest", start=(*ROOMS["kitchen"], math.pi), goal=(*ROOMS["guest_bedroom"], -math.pi / 2)),
    dict(name="room_toilet_to_hall", start=(*ROOMS["attached_toilet"], -math.pi / 2), goal=(*ROOMS["hall"], math.pi)),
    dict(name="room_living_to_hall", start=(*ROOMS["living"], 0.0), goal=(*ROOMS["hall"], None)),
    dict(name="room_living_to_balcony", start=(*ROOMS["living"], 0.0), goal=(*ROOMS["balcony"], -math.pi / 2)),
    dict(name="room_hall_to_kids", start=(*ROOMS["hall"], 0.0), goal=(*ROOMS["kids_room"], None)),
    # around the master bed (the largest piece of furniture): its west side then its foot
    dict(name="around_master_bed", start=(7.05, 4.5, -math.pi / 2), goal=(8.0, 2.7, 0.0)),
    # the narrowest corridor the planner can use: the kitchen galley, 0.395 m clearance on its centre line (smallest clearance
    # on any ridge of the free space, apart from the two dead ends of the blocked passage west of the dining table)
    dict(name="narrowest_corridor", start=(7.3, 9.8, 0.0), goal=(9.0, 9.8, 0.0)),
    # goal behind a closed door: guest bedroom with door_03 shut; attached toilet with door_06 shut
    dict(name="closed_door_guest", start=(*ROOMS["hall"], math.pi), goal=(*ROOMS["guest_bedroom"], None), doors={"door_03": 0.0}, on_estimate="reachable"),
    dict(name="closed_door_toilet", start=(6.0, 5.6, 0.0), goal=(*ROOMS["attached_toilet"], None), doors={"door_06": 0.0}, on_estimate="reachable"),
    # the same doors from the side they swing toward: never pushed (5e)
    dict(name="closed_door_guest_out", start=(*ROOMS["guest_bedroom"], math.pi / 2), goal=(*ROOMS["hall"], None), doors={"door_03": 0.0}, on_estimate="blocked"),
    dict(name="closed_door_toilet_out", start=(*ROOMS["attached_toilet"], math.pi / 2), goal=(*ROOMS["master_bedroom"], None), doors={"door_06": 0.0}, on_estimate="blocked"),
    # goal inside furniture: the middle of the master bed (must be rejected), and 0.15 m into its inflated edge (must snap)
    dict(name="goal_in_bed", start=(7.1, 4.6, -math.pi / 2), goal=(8.5, 4.0, None)),
    dict(name="goal_bed_edge", start=(7.1, 4.6, -math.pi / 2), goal=(7.32, 3.6, None)),
]
if HOUSE.name != "flat":                    # its places mean nothing in another house: doorways and random pairs only
    ROOMS, NAMED = {}, []

_W: dict = {}


def _load(load_scene):
    """The scene as compiled by the parent process (NAV_EVAL_MJB) if there is one: compiling the XML leaves ~900 MB behind per worker."""
    from sim.scene import reset_scene
    f = _os.environ.get("NAV_EVAL_MJB")
    if not f:
        return load_scene(HOUSE.need(SCENE))
    m = mujoco.MjModel.from_binary_path(f); d = mujoco.MjData(m); reset_scene(m, d)
    return m, d


def _world():
    """Per-process scene, walker, nav map (built once)."""
    if not _W:
        from robot.walker import Walker
        from sim.scene import load_scene
        from sim.nav_bridge import SceneNav
        for k in range(6):          # Windows: a dozen workers opening the same mesh or ONNX files at once sometimes fail to read them
            try:
                m, d = _load(load_scene); w = Walker(m, d); sn = SceneNav(m, d, w); break
            except Exception:
                if k == 5:
                    raise
                time.sleep(0.5 + 0.5 * k)
        _W.update(m=m, d=d, w=w, sn=sn)
    return _W


def floor_z(m, d, x, y, root):
    g = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 0.5]), np.array([0.0, 0.0, -1.0]), None, 1, root, g)
    return 0.0 if dist < 0 else 0.5 - dist


def set_doors(m, d, doors: dict):
    for n, v in (doors or {}).items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        d.qpos[m.jnt_qposadr[j]] = v


def run_case(case: dict, record: bool = False) -> dict:
    """One run. The flight recorder writes to case["flight"] (default logs/flights; None: off), also when the run crashes."""
    box: dict = {}
    try:
        return _run_case(case, record, box)
    except Exception as e:
        if box.get("fr") is not None:
            box["fr"].trigger("error", float(_W["d"].time), f"{run_name(case)}: {type(e).__name__}: {e}")
        raise
    finally:
        if box.get("fr") is not None:
            box["fr"].close()
        if box.get("stack") is not None:
            box["stack"].close()


def run_name(c: dict) -> str:
    return c["name"] + (f"__r{c['rep']}" if c.get("rep") is not None else "")


def _run_case(case: dict, record: bool, box: dict) -> dict:
    from nav.navigator import Navigator, TERMINAL
    from failure_pictures import Film
    from sim.contacts import ContactLog
    from sim.flight import FlightRecorder
    from sim.scene import reset_scene
    W = _world(); m, d, w, sn = W["m"], W["d"], W["w"], W["sn"]
    reset_scene(m, d); set_doors(m, d, case.get("doors"))
    if case.get("setup"):                    # tools/scenario_eval.py, in this process only: what stands elsewhere than in the house model
        case["setup"](m, d, sn)
    mujoco.mj_forward(m, d)
    # the map draws doors from the door layer. Without the camera (true pose) nothing can see them, so the case states them at the start
    sn.new_start(case.get("doors") if case.get("est") is None else None)
    wall_case = time.perf_counter()
    sx, sy, syaw = case["start"]
    bx, by = sn.base_pose_for(sx, sy, syaw)
    w.spawn_pos = np.array([bx, by, floor_z(m, d, sx, sy, sn.robot.root)]); w.spawn_yaw = syaw
    w.reset()
    rec = None
    if record:
        from floor_walk import Recorder
        rec = Recorder(m, d, w.torso, syaw); rec.cam.distance, rec.cam.elevation = 3.4, -72.0
    pose_src = sn.pose
    nz = case.get("noise")
    if nz:                                   # localisation-error mode: navigation sees a noisy pose; scoring uses the true one
        from nav.pose import NoisyPose
        pose_src = NoisyPose(sn.pose, lambda: d.time, sigma_xy=nz["xy"], sigma_yaw=math.radians(nz["yaw_deg"]), tau=nz["tau"],
                             max_xy=nz["xy"], max_yaw=math.radians(nz["yaw_deg"]), seed=nz["seed"])
    stack = sup = tof = rec_ = None
    ec = case.get("est")
    if ec is not None:                       # navigation on the estimate; scoring below stays on the true pose
        from sim.estimated import EstimateStack
        from sim.supervisor import Rules, Supervisor
        stack = EstimateStack(m, d, w, sn.robot.centre_offset, seed=ec["seed"], overrides=ec.get("overrides"), emitter=ec.get("emitter"),
                              doors=sn.door_layer, obstacles=sn.obstacles)
        pose_src = box["stack"] = stack
    elif case.get("tof_stop"):
        from sim.estimated import TofOnly
        from sim.supervisor import Rules, Supervisor
        tof = TofOnly(m, d, seed=case.get("tof_seed", 0))
    nav = Navigator(sn.map, pose_src, sn.walk, sn.fallen, sn.nav_params())
    if stack is not None:
        sup = Supervisor(nav, Rules.from_config(stack.cfg, stack.sensor_cfg), sigma=stack.sigma, lost=stack.lost, tof=stack.tof_range,
                         vision_age=stack.vision_age, recovery=sn.recovery(nav, stack))
        rec_ = sup.recovery
    elif tof is not None:
        sup = Supervisor(nav, Rules.from_config(tof.cfg, tof.sensor_cfg), sigma=lambda: 0.0, tof=tof.tof_range)
    if case.get("v_max"):
        import dataclasses
        nav.p.follower = dataclasses.replace(nav.p.follower, v_max=case["v_max"], v_min=min(nav.p.follower.v_min, case["v_max"]))
    if case.get("follower"):
        import dataclasses
        nav.p.follower = dataclasses.replace(nav.p.follower, **case["follower"])
    classes = ContactLog(sn)
    film = W["film"] = Film(m, d, sn, w, case); film.stack = stack; film.nav = nav      # for the picture sheet of a failed walk (tools/failure_pictures.py)
    fr = None
    fdir = case.get("flight", str(ROOT / "logs/flights"))
    if fdir:
        rig = stack.rig if stack is not None else tof.rig if tof is not None else None
        cfg = stack.sensor_cfg if stack is not None else tof.sensor_cfg if tof is not None else None
        fr = box["fr"] = FlightRecorder(
            fdir, run_name(case), meta=dict(case={k: v for k, v in case.items() if k not in ("hook", "setup")}, scene=str(SCENE)),
            enc_names=rig.enc.names if rig else None, K=stack.rig.cam.K if stack is not None else None,
            config=None if cfg is None else dict(raw=cfg.raw, overrides=cfg.overrides), biases=rig.biases() if stack is not None else None)
    n_ev = 0

    def say(what: str) -> str:
        """The flight recorder's one-line summary."""
        x, y, yaw = sn.pose.pose(); s = w.state(); f = nav.follower
        last = f"; last contact {last_touch[0]:.2f} s: {', '.join(last_touch[1])}" if last_touch else "; no contact"
        est = "" if stack is None else f"; estimate off {100 * loc[-1][1]:.1f} cm, sigma {100 * loc[-1][3]:.1f} cm, camera age {stack.vision_age():.1f} s"
        return (f"{run_name(case)}: {what} at {d.time:.2f} s, at ({x:.2f}, {y:.2f}) heading {math.degrees(yaw):.0f} deg, nav {nav.status}"
                f"{'' if f is None else '/' + f.phase}, cmd ({w.cmd[0]:.2f}, {w.cmd[1]:.2f}, {w.cmd[2]:.2f}), tilt {s.tilt_deg:.0f} deg" + est + last)
    last_touch = None                        # (t, pairs) of the last contact with anything but floor
    loc = []                                 # per tick: (t, position error, heading error, sigma) of the estimate
    def done():
        if nav.status == "blocked" and rec_ is not None and rec_.t_blocked is not None and d.time - rec_.t_blocked < case.get("wait_blocked", 0.0):
            return False                     # someone may still clear the way (tools/recovery_demo.py)
        return nav.status in TERMINAL or (sup is not None and nav.status in STOPS)
    def set_goal(*g):
        return sup.set_goal(*g, t=d.time) if sup is not None else nav.set_goal(*g, t=d.time)
    trace, contacts = [], dict(allowed=0, counted=0, allowed_by={}, counted_by={}, counted_at=[], allowed_at=[])
    counted_ev = []                          # per tick with a counted contact: when, where the robot was, what it was doing

    def tick(navigate: bool):
        nonlocal last_touch, n_ev
        if navigate:
            if sup is not None:
                sup.update(d.time, w.policy_dt, w.cmd)
            else:
                nav.update(d.time, w.policy_dt)
        if stack is None:
            for _ in range(w.substeps):
                w.step(); classes.step()
                got = tof.step() if tof is not None else (); film.step()
                if fr is not None:
                    fr.samples(got); fr.truth(d, w)
        else:
            for _ in range(w.substeps):
                w.step(); classes.step(); got = stack.step(); film.step(got)
                if fr is not None:
                    fr.samples(got); fr.truth(d, w)
        x, y, yaw = sn.pose.pose()
        if stack is not None:
            ex, ey, eyaw = stack.pose()
            loc.append((round(d.time, 2), math.hypot(ex - x, ey - y), (eyaw - yaw + math.pi) % (2 * math.pi) - math.pi, stack.sigma(),
                        ex, ey))
        trace.append((round(d.time, 2), round(x, 3), round(y, 3), round(yaw, 3)))
        seen = {"allowed": set(), "counted": set()}
        for rb, ob, allowed, zname, pos in sn.contacts():         # the rule of decision 45, shared with sim/server.py
            pushed = rec_ is not None and ((rec_.pushing and rec_.push["name"] == ob) or d.time - rec_.pushed.get(ob, -9.0) < 2.0)      # a deliberate push (5e)
            kind = "allowed" if allowed or pushed else "counted"
            key = f"{rb}->{ob}" + (f" in {zname}" if allowed else "")
            if key in seen[kind]:
                continue
            seen[kind].add(key)
            contacts[f"{kind}_by"][key] = contacts[f"{kind}_by"].get(key, 0) + 1
            if len(contacts[f"{kind}_at"]) < 400:
                contacts[f"{kind}_at"].append([round(float(pos[0]), 3), round(float(pos[1]), 3)])
        for k in ("allowed", "counted"):
            contacts[k] += 1 if seen[k] else 0
        touched = classes.tick(); film.tick(nav, touched, seen["counted"])
        if touched:
            last_touch = (d.time, sorted(p for _, p in touched))
        if fr is not None:
            f = nav.follower
            if nav.result is not None and nav.result.ok:
                fr.path = nav.result.path.round(3).tolist()
            fr.tick(float(d.time), est=None if stack is None else dict(
                        x=ex, y=ey, yaw=eyaw, cov=[float(v) for v in stack.cov().ravel()], sigma=stack.sigma(),
                        status="lost" if stack.lost() else "ok", vision_age=stack.vision_age()),
                    nav=dict(status=nav.status, reason=nav.reason, phase=None if f is None else f.phase, slow=bool(sup is not None and sup.slow),
                             tof_range=float(sup.tof()) if sup is not None else None,
                             stop_range=sup.rules.stop_range(math.hypot(w.cmd[0], w.cmd[1])) if sup is not None else None,
                             e_lat=None if f is None else float(f.e_lat), progress=None if f is None else float(f.progress),
                             replans=nav.replans, path_version=nav.path_version, vx=float(w.cmd[0]), vy=float(w.cmd[1]), wz=float(w.cmd[2])),
                    contacts=[f"{c}: {p}" for c, p in touched], events=[e for _, e in nav.events[n_ev:]])
            n_ev = len(nav.events)
            if w.fallen:
                fr.trigger("fell", float(d.time), say("fell"))
            if seen["counted"] or any(c == "new_obstacle" for c, _ in touched):
                fr.trigger("contact", float(d.time), say("contact"))
        if seen["counted"] and len(counted_ev) < 80:
            f = nav.follower
            counted_ev.append(dict(t=round(d.time, 2), x=round(x, 3), y=round(y, 3), yaw=round(yaw, 3),
                                   phase=None if f is None or not navigate else f.phase, status=nav.status,
                                   e_lat=None if f is None else round(f.e_lat, 3), progress=None if f is None else round(f.progress, 2),
                                   cmd=None if f is None else [round(float(v), 2) for v in f.cmd], pairs=sorted(seen["counted"])))
        if rec:
            rec.maybe()
        if case.get("hook"):                     # tools/loc_eval.py, in this process only: fault injection, recording
            case["hook"](d=d, stack=stack, nav=nav, sup=sup, walker=w, sn=sn)

    for _ in range(int(round(SETTLE_S / w.policy_dt))):
        tick(False)
    t0 = film.t0 = d.time
    gx, gy, gyaw = case["goal"]
    wall0 = time.perf_counter()
    status = set_goal(gx, gy, gyaw)
    cm_plan = nav.cm                                             # the map the first plan was made on
    report_wall = time.perf_counter() - wall0
    res = nav.result
    astar_len = res.astar_length if res is not None and res.ok else float("nan")
    plan_len = res.length if res is not None and res.ok else float("nan")
    first_path = None if res is None or not res.ok else res.path.copy()
    limit = case.get("limit") or (30.0 + 6.0 * (astar_len if np.isfinite(astar_len) else 0.0))
    paths = [first_path] if first_path is not None else []
    last_ver = nav.path_version
    legs = list(case.get("then") or []); leg_log = []
    while d.time - t0 < limit:
        if done():
            leg_log.append(dict(goal=[gx, gy], status=nav.status, reason=nav.reason, t=round(d.time - t0, 2)))
            if nav.status == "arrived" and legs:                # next leg: plan at once from where the robot stands
                gx, gy, gyaw = legs.pop(0)
                set_goal(gx, gy, gyaw)
                if nav.result is not None and nav.result.ok:
                    astar_len += nav.result.astar_length; paths.append(nav.result.path.copy()); last_ver = nav.path_version
                limit += 30.0 + 6.0 * (nav.result.astar_length if nav.result is not None and nav.result.ok else 0.0)
                continue
            break
        tick(True)
        if nav.path_version != last_ver and nav.result is not None and nav.result.ok:
            paths.append(nav.result.path.copy()); last_ver = nav.path_version
    timed_out = not done()
    if timed_out:
        nav.cancel()
    t_nav = d.time - t0
    end = "timeout" if timed_out else nav.status
    if fr is not None and (end in ("stuck", "timeout") + STOPS or (end == "unreachable" and case.get("expected") != "unreachable")):
        fr.trigger(end, float(d.time), say(end + (f" ({nav.reason})" if nav.reason else "")))
    for _ in range(int(round(AFTER_S / w.policy_dt))):          # stand still, then measure where it ended up
        tick(False)
    x, y, yaw = sn.pose.pose()
    gyaw_used = gyaw if gyaw is not None else (nav.follower.goal_yaw if nav.follower else float("nan"))
    tr = np.array([r[1:3] for r in trace if r[0] >= t0])
    walked = float(np.hypot(*np.diff(tr[::10], axis=0).T).sum()) if len(tr) > 10 else 0.0     # sampled every 0.4 s: gait sway left out
    moved = float(np.hypot(*(tr - tr[0]).T).max()) if len(tr) else 0.0
    fin = nav.result
    goal_used = np.array([gx, gy])                             # the goal as given, or where the plan snapped it to (not a stop on the way, such as the stand before a door)
    if fin is not None and fin.ok and np.hypot(*(np.asarray(fin.goal) - goal_used)) <= nav.p.snap + 0.05:
        goal_used = np.asarray(fin.goal)
    out = dict(name=case["name"], rep=case.get("rep"), kind=case.get("kind", "named"), start=list(case["start"]), goal=[gx, gy, gyaw],
               doors=case.get("doors") or {}, expected=case.get("expected", ""),
               status="timeout" if timed_out else nav.status, reason=nav.reason, plan_ms=round(1000 * nav.plan_wall_s, 1),
               report_wall_s=round(report_wall, 3), sim_s=round(t_nav, 2),
               astar_m=round(astar_len, 3), plan_m=round(plan_len, 3), walked_m=round(walked, 3), moved_m=round(moved, 3),
               goal_snap_m=round(res.goal_snapped, 3) if res is not None and res.ok else None,
               final_err_m=round(float(np.hypot(x - goal_used[0], y - goal_used[1])), 3),
               final_yaw_err_deg=round(abs(math.degrees((yaw - gyaw_used + math.pi) % (2 * math.pi) - math.pi)), 1) if np.isfinite(gyaw_used) else None,
               fell=bool(w.fallen), contacts_counted=contacts["counted"], contacts_allowed=contacts["allowed"],
               counted_by=contacts["counted_by"], allowed_by=contacts["allowed_by"], replans=nav.replans, restarts=nav.follower.restarts if nav.follower else 0, legs=leg_log,
               events=[(round(t - t0, 2), e) for t, e in nav.events][:40])
    # clearance (distance from the navigation centre to the nearest occupied cell) along the first plan (on the map it was planned
    # on) and along the walk (on the final map: a brushed cupboard door may have moved); and the robot's position when it ended
    _, cm_end = sn.map.current()
    def clear_at(pts, cm_end=cm_end):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            return np.zeros(0)
        iy, ix = cm_end.spec.cell_of(pts[:, 0], pts[:, 1]); ok = cm_end.spec.inside(iy, ix)
        c = np.zeros(len(pts)); c[ok] = cm_end.dist[iy[ok], ix[ok]]
        return c
    walk_pts = np.array([r[1:3] for r in trace if t0 <= r[0] <= t0 + t_nav]) if trace else np.zeros((0, 2))
    out["path_clear_min_m"] = round(float(clear_at(first_path, cm_plan).min()), 3) if first_path is not None and len(first_path) else None
    out["walk_clear_min_m"] = round(float(clear_at(walk_pts).min()), 3) if len(walk_pts) else None
    out["end_xy"] = [round(x, 3), round(y, 3)]
    out["end_phase"] = nav.follower.phase if nav.follower else None
    out["counted_ev"] = counted_ev
    out["ladder"] = [(round(t - t0, 2), e) for t, e in rec_.log] if rec_ is not None else []
    out["blocked_after_s"] = None if rec_ is None or rec_.took is None else round(rec_.took, 1)
    out["blocker"] = nav.blocker
    out["noise"] = nz or None
    out["wall_s"] = round(time.perf_counter() - wall_case, 1)
    out["contact_classes"] = classes.summary()
    if fr is not None:
        fr.close(); out["flights"] = fr.saved
    if stack is not None:
        L = np.array(loc)
        out["loc"] = dict(n=len(L), max_m=round(float(L[:, 1].max()), 4), rmse_m=round(float(np.sqrt(np.mean(L[:, 1] ** 2))), 4),
                          max_yaw_deg=round(float(np.degrees(np.abs(L[:, 2]).max())), 2),
                          rmse_yaw_deg=round(float(np.degrees(np.sqrt(np.mean(L[:, 2] ** 2)))), 2),
                          max_sigma_m=round(float(L[:, 3].max()), 3), slow_s=round(sup.slow_s, 1), seed=ec["seed"],
                          matches=len(stack.est.matches), applied=sum(r.applied for r in stack.est.matches))
        out["_loc"] = loc
    out["_trace"] = trace; out["_paths"] = [p.tolist() for p in paths]; out["_counted_at"] = contacts["counted_at"]; out["_allowed_at"] = contacts["allowed_at"]
    out["_doors_end"] = {j: float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]]) for j in [dd.name for dd in sn.doors]}
    if rec:
        out["_rec"] = rec
    return out


def judge(r: dict) -> tuple[bool, str]:
    """Pass rule. Reachable: arrived, no counted contact, no fall. Unreachable: reported 'unreachable' within 2 s, no motion."""
    if r["expected"] == "blocked":             # on the estimate: the robot has to see the door first, then says so within 30 s (5e, decision 150)
        ok = r["status"] == "blocked" and any(n in r["reason"] for n in r["doors"]) and (r["blocked_after_s"] or 99) <= BLOCKED_LIMIT_S and not r["contacts_counted"] and not r["fell"]
        return ok, "" if ok else f"expected blocked by {', '.join(r['doors'])}, got {r['status']} {r['reason']} after {r['blocked_after_s']} s, {r['contacts_counted']} contact ticks"
    if r["expected"] == "unreachable":
        ok = r["status"] == "unreachable" and r["report_wall_s"] <= UNREACHABLE_LIMIT_S and r["moved_m"] < 0.1
        return ok, "" if ok else f"expected unreachable, got {r['status']} in {r['report_wall_s']} s"
    why = []
    if r["status"] != "arrived":
        why.append(r["status"] + (f" ({r['reason']})" if r["reason"] else ""))
    if r["status"] == "arrived" and r["final_err_m"] is not None and r["final_err_m"] > 0.5:
        why.append(f"says arrived {r['final_err_m']} m from the goal")
    if r["fell"]:
        why.append("fell")
    if r["contacts_counted"]:
        why.append(f"{r['contacts_counted']} contact ticks")
    new = r.get("contact_classes", {}).get("ticks", {}).get("new_obstacle", 0)
    if new:
        why.append(f"touched a new obstacle ({new} ticks)")
    return not why, ", ".join(why)


# ---- case generation ---------------------------------------------------------------------------------------------
def free_cells(sn, cm):
    """Cells free under the full inflation, outside zones, not in a component touching the grid border."""
    border = set(np.unique(np.concatenate([cm.comp[0], cm.comp[-1], cm.comp[:, 0], cm.comp[:, -1]]))) - {-1}
    ok = (~cm.blocked) & (cm.zone == 0) & ~np.isin(cm.comp, list(border))
    iy, ix = np.nonzero(ok)
    return iy, ix


def random_pairs(sn, cm, n: int, seed: int):
    rng = np.random.default_rng(seed)
    iy, ix = free_cells(sn, cm)
    cx, cy = cm.spec.centre_of(iy, ix)
    out = []
    while len(out) < n:
        a, b = rng.integers(len(iy), size=2)
        if math.hypot(cx[a] - cx[b], cy[a] - cy[b]) < 1.0:
            continue
        j = rng.uniform(-0.02, 0.02, 4)                         # off the cell centres
        out.append(dict(name=f"pair_{len(out):03d}", kind="pair", start=(float(cx[a] + j[0]), float(cy[a] + j[1]), float(rng.uniform(-math.pi, math.pi))),
                        goal=(float(cx[b] + j[2]), float(cy[b] + j[3]), float(rng.uniform(-math.pi, math.pi)))))
    return out


def doorway_cases(sn, cm):
    """For every doorway zone, one run through it and back. "The other side" is found by cutting the opening (door line +- the
    measured wall half-thickness) out of the free space and recomputing components. On each side: the nearest cell to the
    opening's middle that is clear by the full inflation radius (the robot can stand and turn there) and only reachable
    through this opening; failing that on one side, the farthest free cell along the door normal before an obstacle (marked
    'tight': the robot cannot turn in place there). The run starts on a clear side, walks to the other side, then back."""
    from nav.costmap import components
    from nav.grid import rasterise_polygons
    from nav.planner import nearest_free
    out = []
    sp = cm.spec
    ys, xs = np.mgrid[0:sp.ny, 0:sp.nx]; cx, cy = sp.centre_of(ys, xs)
    for z in sn.map.zones:
        nf = nearest_free(cm, z.centre, 0.3)
        if nf is None:
            out.append(dict(name=f"door_{z.name}", kind="doorway", start=(*z.centre, 0.0), goal=(*z.centre, None), skip=f"opening of {z.name} blocked")); continue
        comp = cm.comp[nf[0], nf[1]]
        h = z.wall_half_m + sp.res; L = z.opening_m / 2 + sp.res
        rect = np.array([z.centre + sa * z.along * L + sb * z.normal * h for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        cut = components(cm.blocked | rasterise_polygons(sp, [rect]))
        side = (cx - z.centre[0]) * z.normal[0] + (cy - z.centre[1]) * z.normal[1]
        r = np.hypot(cx - z.centre[0], cy - z.centre[1])
        ends = []
        for sg in (1, -1):
            # the cut components touching this side of the opening
            near = (cut >= 0) & (sg * side > h) & (sg * side < h + 3 * sp.res) & (np.abs((cx - z.centre[0]) * z.along[0] + (cy - z.centre[1]) * z.along[1]) < L)
            mine = set(np.unique(cut[near])) - {-1}
            ok = np.isin(cut, list(mine)) & (cm.comp == comp) & (cm.dist >= cm.params.r_full)
            if ok.any():
                k = np.unravel_index(int(np.argmin(np.where(ok, r, np.inf))), r.shape)
                ends.append((np.array([cx[k], cy[k]]), True)); continue
            best = None
            for s in np.arange(0.0, 2.5, 0.05):
                p = z.centre + sg * z.normal * s; iy, ix = sp.cell_of(*p)
                if not sp.inside(iy, ix) or cm.blocked[iy, ix] or cm.comp[iy, ix] != comp:
                    if best is not None:
                        break
                    continue
                best = p
            ends.append(None if best is None else (best, False))
        if any(e is None for e in ends) or not (ends[0][1] or ends[1][1]):
            out.append(dict(name=f"door_{z.name}", kind="doorway", start=(*z.centre, 0.0), goal=(*z.centre, None), skip=f"no usable point on both sides of {z.name}"))
            continue
        (a, _), (b, b_clear) = ends if ends[0][1] else ends[::-1]
        ya = math.atan2(*(b - a)[::-1])
        out.append(dict(name=f"door_{z.name}" + ("" if b_clear else "_tight"), kind="doorway", start=(float(a[0]), float(a[1]), ya),
                        goal=(float(b[0]), float(b[1]), None), then=[(float(a[0]), float(a[1]), None)]))
    return out


def expectation(sn, cases):
    """Reachable or not, from a plan on the case's own starting map (door overrides applied)."""
    from nav.planner import plan
    from sim.scene import reset_scene
    W = _world(); m, d = W["m"], W["d"]
    for c in cases:
        if c.get("skip"):
            c["expected"] = "skip"; continue
        reset_scene(m, d); set_doors(m, d, c.get("doors")); mujoco.mj_forward(m, d); sn.new_start(c.get("doors"))
        r = next((r for k in (False, True) if (r := plan(sn.map.current(contact=k)[1], c["start"][:2], c["goal"][:2])).ok), None) or plan(sn.map.current()[1], c["start"][:2], c["goal"][:2])
        c["expected"] = "reachable" if r.ok else "unreachable"
        c["expected_reason"] = r.reason
    reset_scene(m, d); sn.new_start()


# ---- plots -------------------------------------------------------------------------------------------------------
def plot_run(r: dict, path: Path):
    from nav_plot import MapPicture
    from sim.scene import reset_scene
    W = _world(); m, d, sn = W["m"], W["d"], W["sn"]
    reset_scene(m, d)
    for j, v in r["_doors_end"].items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = v
    mujoco.mj_forward(m, d); sn.new_start(r["_doors_end"])
    _, cm = sn.map.current()
    xs = [p[0] for p in [r["start"], r["goal"]]] + [t[1] for t in r["_trace"]]
    ys = [p[1] for p in [r["start"], r["goal"]]] + [t[2] for t in r["_trace"]]
    pic = MapPicture(cm, 12, crop=(min(xs) - 1.2, min(ys) - 1.2, max(xs) + 1.2, max(ys) + 1.2))
    for p in r["_paths"]:
        pic.polyline(p, (60, 120, 255), 2)
    pic.polyline([t[1:3] for t in r["_trace"]], (230, 120, 0), 2)
    for p in r["_allowed_at"]:
        pic.dot(p, (255, 200, 0), 2)
    for p in r["_counted_at"]:
        pic.dot(p, (220, 0, 0), 3)
    pic.dot(r["start"], (0, 160, 0), 6); pic.arrow(r["start"], r["start"][2], (0, 160, 0))
    pic.dot(r["goal"], (200, 0, 200), 6)
    if r["goal"][2] is not None:
        pic.arrow(r["goal"], r["goal"][2], (200, 0, 200))
    pic.title(f"{r['name']}: {r['status']} {r['reason']}  {r['why']}  (blue plan, orange walked, red counted contact, yellow allowed)")
    pic.save(path)
    reset_scene(m, d)


def _init():
    _world()


def each_result(todo: list[dict], workers: int, init=None, run=None):
    """Results as they come. A worker process that dies (out of memory, usually) breaks the pool at once instead of hanging the run: what was not finished
    goes to a new pool with one worker fewer; a run that was under way in three broken pools is reported as lost."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    left = {run_name(c): c for c in todo}; tries = dict.fromkeys(left, 0)
    while left:
        ex = ProcessPoolExecutor(max(1, min(workers, len(left))), mp_context=mp.get_context("spawn"), initializer=init or _init)
        fs = {ex.submit(run or _run, c): n for n, c in left.items()}
        try:
            for f in as_completed(fs):
                r = f.result(); left.pop(fs[f]); yield r
        except BrokenProcessPool:
            for n in list(left)[:max(1, workers)]:              # those under way, near enough: they are handed out in order
                tries[n] += 1
            workers = max(1, workers - 1); print(f"A WORKER DIED; {len(left)} runs left, going on with {workers} worker(s)", flush=True); time.sleep(5)
            for n in [n for n in left if tries[n] >= 3]:
                c = left.pop(n); yield lost(c, "worker process died 3 times")
        finally:
            ex.shutdown(wait=False, cancel_futures=True)


def lost(case: dict, why: str, trace=()) -> dict:
    """The result of a run that produced none."""
    return dict(name=case["name"], rep=case.get("rep"), kind=case.get("kind", ""), start=list(case["start"]), goal=list(case["goal"]), doors=case.get("doors") or {},
                expected=case.get("expected", ""), status="error", reason=why, plan_ms=0, report_wall_s=0, sim_s=0,
                astar_m=float("nan"), plan_m=float("nan"), walked_m=0, moved_m=0, goal_snap_m=None, final_err_m=None, final_yaw_err_deg=None, blocked_after_s=None,
                fell=False, contacts_counted=0, contacts_allowed=0, counted_by={}, allowed_by={}, replans=0, restarts=0, legs=[], events=list(trace))


def pictures(r: dict, case: dict) -> None:
    """Sheet and video of the walk this process has just finished and judged failed, into case["pictures"] (None: off)."""
    film = _W.pop("film", None)
    if case.get("pictures") and not r["pass"]:
        import failure_pictures as FP
        r["pictures"] = FP.draw(film, r, Path(case["pictures"]), HOUSE.name, run_name(case))


def _run_judged(case):
    r = _run(case); r["pass"], r["why"] = judge(r) if r["status"] != "error" else (False, f"error: {r['reason']}"); pictures(r, case); return r


def _run(case):
    _W.pop("film", None)
    try:
        try:
            r = run_case(case)
        except (OSError, ImportError):                       # the same transient file-open failure, once more
            time.sleep(1.0); r = run_case(case)
    except Exception as e:                                   # a crash is a failed run, reported, not the end of the suite
        import traceback
        r = lost(case, f"{type(e).__name__}: {e}", [traceback.format_exc()[-800:]])
    r.pop("_rec", None)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-pairs", action="store_true"); ap.add_argument("--no-named", action="store_true")
    ap.add_argument("--no-gif", action="store_true"); ap.add_argument("--list", action="store_true", help="print the cases and exit")
    ap.add_argument("--pose-noise", nargs=2, type=float, metavar=("XY_M", "YAW_DEG"),
                    help="localisation-error mode: navigation sees the true pose plus a slowly varying error up to XY_M and YAW_DEG (nav.pose.NoisyPose)")
    ap.add_argument("--noise-tau", type=float, default=1.0, help="correlation time of that error, s (default 1)")
    ap.add_argument("--noise-seed", type=int, default=0, help="seed of --pose-noise, or of the sensors with --pose estimate")
    ap.add_argument("--pose", choices=("truth", "estimate"), help="what navigation sees (default: config/nav.yaml pose_source)")
    ap.add_argument("--emitter", choices=("alternate", "active", "passive"), help="estimate: the projector (default: config/nav.yaml)")
    ap.add_argument("--clock-offset", type=float, help="estimate: camera clock minus IMU clock, s (robustness run)")
    ap.add_argument("--scene", help="scene MJCF (default: scene_robot.xml of the house; e.g. houses/<name>/build/scene_sensors_nav.xml for the sensor masses)")
    ap.add_argument("--out", help="output folder (results, summary, failure plots in <out>/plots); default work/nav_eval + docs/renders/nav_eval")
    ap.add_argument("--repeats", type=int, default=3, help="runs per case (spec 5a.3: 3)")
    ap.add_argument("--tof-stop", action="store_true", help="with --pose truth: run the forward ToF and its safety stop")
    ap.add_argument("--robot", help="a robot of config/robot.yaml (default: that file's choice)")
    ap.add_argument("--save-cases", help="write the case list to this file and exit"); ap.add_argument("--cases", help="run the case list of this file")
    ap.add_argument("--start-jitter", nargs=2, type=float, metavar=("XY_M", "YAW_DEG"), help="move the start of repeats 1, 2, ... by up to this much")
    ap.add_argument("--follower", nargs="*", default=[], metavar="KEY=VALUE", help="override nav.follower.FollowerParams, all runs")
    a = ap.parse_args()
    global OUT, DOC, SCENE
    if a.robot:                     # before the first Walker; the workers read it from the environment
        _os.environ["ROBOT"] = a.robot
    from sim.estimated import SCENE as SENSOR_SCENE, nav_config
    pose = a.pose or ("truth" if a.pose_noise else nav_config()["pose_source"])
    if pose == "estimate":
        if a.pose_noise:
            ap.error("--pose-noise is a test mode on the true pose: use it with --pose truth")
        a.no_gif = True             # a GIF re-runs the case: too slow on the estimate
        a.scene = a.scene or str(SENSOR_SCENE)
    if a.tof_stop:
        if pose != "truth":
            ap.error("--tof-stop is for --pose truth (the estimate always has it)")
        a.scene = a.scene or str(SENSOR_SCENE)
    if a.scene:                     # workers are spawned processes: they read it from the environment
        import os
        SCENE = Path(a.scene).resolve(); os.environ["NAV_EVAL_SCENE"] = str(SCENE)
    if a.out:
        OUT = Path(a.out).resolve(); DOC = OUT / "plots"
    if a.only:                      # a partial run keeps the full run's results and pictures: it writes to work/nav_eval/only/
        OUT = DOC = OUT / "only"
    OUT.mkdir(parents=True, exist_ok=True); DOC.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    W = _world(); sn = W["sn"]
    _, cm = sn.map.current()
    cases = []
    if not a.no_named:
        cases += [dict(c, kind="named") for c in NAMED] + doorway_cases(sn, cm)
    if not a.no_pairs:
        cases += random_pairs(sn, cm, a.pairs, a.seed)
    if a.save_cases:
        json.dump(cases, open(a.save_cases, "w"), indent=1); print(f"{len(cases)} cases -> {a.save_cases}"); return
    if a.cases:
        cases = json.load(open(a.cases))
    if a.only:
        cases = [c for c in cases if c["name"] in a.only]
    expectation(sn, cases)
    if pose == "estimate":          # a closed door is found out on the way, then pushed or reported (5e, decision 150); on the true pose it is known at once
        cases = [dict(c, expected=c.get("on_estimate", c["expected"])) for c in cases]
    cases = [dict(c, rep=k) for c in cases for k in range(a.repeats if c["expected"] != "skip" else 1)]
    for c in cases:
        c["flight"] = str(OUT / "flights"); c["pictures"] = str(OUT / "pictures"); c["tof_stop"] = a.tof_stop
    import zlib
    def seed_of(c):                         # by case name and repeat (repeat 0: the seed used before 5a)
        return a.noise_seed * 100003 + zlib.crc32(c["name"].encode()) + 7919 * c["rep"]
    if a.tof_stop:
        for c in cases:
            c["tof_seed"] = seed_of(c)
    follower = {k: float(v) for k, v in (f.split("=") for f in a.follower)}
    for c in cases:
        c["follower"] = follower
        if a.start_jitter and c["rep"]:
            j = np.random.default_rng(seed_of(c)).uniform(-1, 1, 3) * [a.start_jitter[0], a.start_jitter[0], math.radians(a.start_jitter[1])]
            c["start"] = tuple(float(v + e) for v, e in zip(c["start"], j))
    if a.pose_noise:
        for c in cases:                     # seeded by the case's name, so --only replays the same noise as the full run
            c["noise"] = dict(xy=a.pose_noise[0], yaw_deg=a.pose_noise[1], tau=a.noise_tau, seed=seed_of(c))
    if pose == "estimate":
        over = {} if a.clock_offset is None else {"camera_imu.clock_offset_s": a.clock_offset}
        for c in cases:                     # sensor noise seeded by the case's name, so --only replays a case
            c["est"] = dict(seed=seed_of(c), overrides=over, emitter=a.emitter)
    if a.list:
        for c in cases:
            if c["rep"]:
                continue
            print(c["name"], c["kind"], np.round(c["start"][:2], 2), np.round(c["goal"][:2], 2), c["expected"], c.get("expected_reason", ""), c.get("skip", ""))
        return
    todo = [c for c in cases if c["expected"] != "skip"]
    print(f"{len(todo)} runs on {a.workers} workers (robot r_full {sn.robot.footprint.r_full:.3f}, r_zone {sn.robot.footprint.r_zone:.3f})", flush=True)
    results = []
    mjb = OUT / "scene.mjb"; mujoco.mj_saveModel(W["m"], str(mjb), None); _os.environ["NAV_EVAL_MJB"] = str(mjb)
    for r in each_result(todo, a.workers, run=_run_judged):
        if "pass" not in r:                                    # a run whose worker died
            r["pass"], r["why"] = judge(r)
        results.append(r)
        print(f"{'PASS' if r['pass'] else 'FAIL'} {run_name(r):32s} {r['expected']:11s} {r['status']:11s} {r['reason']:13s} "
                  f"sim {r['sim_s']:6.1f}s walked {r['walked_m']:5.2f} A* {r['astar_m']:5.2f} counted {r['contacts_counted']:3d} "
                  f"allowed {r['contacts_allowed']:3d} replans {r['replans']} err {r['final_err_m']} yaw {r['final_yaw_err_deg']} {r['why']}", flush=True)
    mjb.unlink()
    results.sort(key=lambda r: (r["kind"] != "named", r["kind"] != "doorway", r["name"], r["rep"]))
    for c in cases:
        if c["expected"] == "skip":
            results.append(dict(name=c["name"], kind=c["kind"], expected="skip", status="skipped", reason=c["skip"], **{"pass": False, "why": c["skip"]}))
    a.pose = pose
    write_outputs(results, a, time.perf_counter() - t_all)
    from failure_pictures import index
    page = index(OUT, results, f"Failed walks, house {HOUSE.name}")
    fails = [r for r in results if not r["pass"] and r.get("_trace")]
    if not a.only:                                             # a full run replaces the failure pictures of the last one
        for f in list(DOC.glob("*.png")) + list(DOC.glob("*.gif")):
            f.unlink()
    for r in fails:
        plot_run(r, DOC / f"{run_name(r)}.png")
    if fails and not a.no_gif:
        for r in fails:
            c = next(c for c in cases if c["name"] == r["name"] and c["rep"] == r["rep"])
            rr = run_case(dict(c, flight=None), record=True)
            rr["_rec"].save(DOC / f"{run_name(r)}.gif")
    print(f"done in {time.perf_counter() - t_all:.0f} s; see {OUT / 'summary.md'}" + (f"\nPictures of every failed walk: {page}" if page else ""))


def write_outputs(results, a, wall):
    cols = ["name", "rep", "kind", "expected", "status", "reason", "pass", "why", "plan_ms", "report_wall_s", "sim_s", "astar_m", "plan_m", "walked_m", "moved_m",
            "goal_snap_m", "final_err_m", "final_yaw_err_deg", "path_clear_min_m", "walk_clear_min_m", "end_phase", "fell", "contacts_counted", "contacts_allowed", "replans", "restarts", "start", "goal", "doors"]
    with open(OUT / "results.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, cols, extrasaction="ignore"); wr.writeheader()
        for r in results:
            wr.writerow({k: r.get(k) for k in cols})
    json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in results], open(OUT / "results.json", "w"), indent=1, default=str)
    ran = [r for r in results if r["expected"] in ("reachable", "unreachable")]
    reach = [r for r in ran if r["expected"] == "reachable"]; unreach = [r for r in ran if r["expected"] == "unreachable"]
    pairs = [r for r in reach if r["kind"] == "pair"]
    def rate(rs):
        return f"{sum(r['pass'] for r in rs)}/{len(rs)}" + (f" ({100 * sum(r['pass'] for r in rs) / len(rs):.0f}%)" if rs else "")
    arrived = [r for r in reach if r["status"] == "arrived"]
    ratio = [r["walked_m"] / r["astar_m"] for r in arrived if r["astar_m"] and r["astar_m"] > 0.3]
    S = dict(
        robot=_W["w"].robot, robot_follower=_W["w"].follower, follower=a.follower, cases_file=a.cases, start_jitter=a.start_jitter,
        runs=len(ran), wall_s=round(wall), seed=a.seed, pose=a.pose, noise_seed=a.noise_seed, emitter=a.emitter,
        clock_offset_s=a.clock_offset, pose_noise=a.pose_noise, noise_tau=a.noise_tau if a.pose_noise else None,
        pairs_reachable=len([r for r in ran if r["kind"] == "pair" and r["expected"] == "reachable"]),
        pairs_unreachable=len([r for r in ran if r["kind"] == "pair" and r["expected"] == "unreachable"]),
        success_pairs_reachable=rate(pairs), success_all_reachable=rate(reach), unreachable_reported=rate(unreach),
        unreachable_report_wall_s_max=max([r["report_wall_s"] for r in unreach], default=None),
        arrived=len(arrived), falls=sum(r["fell"] for r in ran),
        runs_with_counted_contact=sum(1 for r in ran if r["contacts_counted"]), counted_contact_ticks=sum(r["contacts_counted"] for r in ran),
        runs_with_allowed_contact=sum(1 for r in ran if r["contacts_allowed"]), allowed_contact_ticks=sum(r["contacts_allowed"] for r in ran),
        walked_over_astar_median=round(float(np.median(ratio)), 3) if ratio else None,
        walked_over_astar_p90=round(float(np.percentile(ratio, 90)), 3) if ratio else None,
        sim_s_per_m_median=round(float(np.median([r["sim_s"] / r["walked_m"] for r in arrived if r["walked_m"] > 0.3])), 2) if arrived else None,
        final_err_m_max=max([r["final_err_m"] for r in arrived], default=None),
        final_yaw_err_deg_max=max([r["final_yaw_err_deg"] or 0 for r in arrived], default=None),
        replans_total=sum(r["replans"] for r in ran), restarts_total=sum(r.get("restarts", 0) for r in ran),
    )
    agg_c, agg_a = {}, {}
    for r in ran:
        for k, v in r["counted_by"].items():
            agg_c[k] = agg_c.get(k, 0) + v
        for k, v in r["allowed_by"].items():
            agg_a[k] = agg_a.get(k, 0) + v
    by_case: dict = {}
    for r in ran:
        by_case.setdefault(r["name"], []).append(r)
    n_pass = {k: sum(r["pass"] for r in v) for k, v in by_case.items()}
    S["repeats"] = a.repeats
    S["cases_by_passes"] = {f"{k}/{a.repeats}": sum(v == k for v in n_pass.values()) for k in range(a.repeats, -1, -1)}
    S["stops"] = {k: sum(r["status"] == k for r in ran) for k in STOPS}
    from sim.contacts import CLASSES
    cc = [r["contact_classes"] for r in ran if r.get("contact_classes")]
    S["contact_classes"] = {c: dict(runs=sum(x["ticks"][c] > 0 for x in cc), ticks=sum(x["ticks"][c] for x in cc)) for c in CLASSES}
    parts: dict = {}
    for x in cc:
        for n, v in x["moved"].items():
            p = parts.setdefault(n, dict(unit=v["unit"], runs=0, max=0.0)); p["runs"] += 1; p["max"] = max(p["max"], v["max"])
    S["parts_moved"] = dict(sorted(parts.items()))
    S["flights"] = sum(len(r.get("flights") or []) for r in ran)
    est = [r for r in ran if r.get("loc")]
    if est:
        n = sum(r["loc"]["n"] for r in est)
        S["loc"] = dict(max_m=max(r["loc"]["max_m"] for r in est),
                        rmse_m=round(math.sqrt(sum(r["loc"]["rmse_m"] ** 2 * r["loc"]["n"] for r in est) / n), 4),
                        max_yaw_deg=max(r["loc"]["max_yaw_deg"] for r in est),
                        rmse_yaw_deg=round(math.sqrt(sum(r["loc"]["rmse_yaw_deg"] ** 2 * r["loc"]["n"] for r in est) / n), 2),
                        runs_over_5cm=sum(r["loc"]["max_m"] > 0.05 for r in est), runs_over_2deg=sum(r["loc"]["max_yaw_deg"] > 2.0 for r in est),
                        max_sigma_m=max(r["loc"]["max_sigma_m"] for r in est),
                        stops={k: sum(r["status"] == k for r in ran) for k in STOPS},
                        worker_wall_s=round(sum(r["wall_s"] for r in est)), sim_s=round(sum(r["sim_s"] for r in est)))
    S["counted_by"] = dict(sorted(agg_c.items(), key=lambda kv: -kv[1])); S["allowed_by"] = dict(sorted(agg_a.items(), key=lambda kv: -kv[1]))
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    L = ["# nav_eval summary", ""] + [f"![{run_name(r)}](pictures/{Path(f).name})\n" for r in results for f in r.get("pictures") or [] if f.endswith(".png")] + ["```", json.dumps({k: v for k, v in S.items() if k not in ('counted_by', 'allowed_by')}, indent=1), "```", "",
         f"Passes per case ({a.repeats} runs each); cases not listed passed every run:", "", "| case | kind | passes | failures |", "|---|---|---|---|"]
    for k, v in by_case.items():
        if n_pass[k] < len(v):
            L.append(f"| {k} | {v[0]['kind']} | {n_pass[k]}/{len(v)} | {'; '.join(r['why'] for r in v if not r['pass'])} |")
    L += ["", "| part touched | runs | furthest moved |", "|---|---|---|"] + [f"| {n} | {p['runs']} | {p['max']} {p['unit']} |" for n, p in S["parts_moved"].items()]
    L += ["", "Flight recordings:", ""] + [f"- `{Path(f['file']).name}` ({f['mb']} MB): {f['summary']}" for r in ran for f in r.get("flights") or []]
    L += ["", "| case | kind | expected | status | pass | why | sim s | walked / A* m | counted / allowed contact ticks | final err m / deg |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["expected"] == "skip":
            L.append(f"| {r['name']} | {r['kind']} | skip | - | - | {r['why']} | | | | |"); continue
        L.append(f"| {run_name(r)} | {r['kind']} | {r['expected']} | {r['status']} {r['reason']} | {'yes' if r['pass'] else '**no**'} | {r['why']} | {r['sim_s']} | "
                 f"{r['walked_m']} / {r['astar_m']} | {r['contacts_counted']} / {r['contacts_allowed']} | {r['final_err_m']} / {r['final_yaw_err_deg']} |")
    L += ["", "Counted contacts by body pair (ticks):", ""] + [f"- {k}: {v}" for k, v in S["counted_by"].items()]
    L += ["", "Allowed contacts by body pair (ticks):", ""] + [f"- {k}: {v}" for k, v in S["allowed_by"].items()]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: v for k, v in S.items() if k not in ('counted_by', 'allowed_by')}, indent=1))


if __name__ == "__main__":
    main()
