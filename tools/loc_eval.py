"""Navigation on the estimate, evaluated (SPEC_PERCEPTION 4f). Every run is live and closed-loop (sim/estimated.py): the sensors
are simulated, the estimator reads only them, navigation reads the estimate; the true pose is used for scoring only.

    .venv/Scripts/python.exe tools/loc_eval.py walks   [--workers 3]     # the walk through every room, 3 sensor-noise seeds
    .venv/Scripts/python.exe tools/loc_eval.py robust  [--workers 3]     # passive projector, 5 ms clock offset, plainest walls
    .venv/Scripts/python.exe tools/loc_eval.py nav     [--workers 8]     # nav_eval, 100 pairs: true pose, then 3 seeds
    .venv/Scripts/python.exe tools/loc_eval.py rules   [--workers 2] [--only tof camera uncertain flight | tofonly]   # the safety rules, shown working
    .venv/Scripts/python.exe tools/loc_eval.py record                    # video of a tap-to-go trip on the estimate
    .venv/Scripts/python.exe tools/loc_eval.py report                    # tables (docs/renders/loc_4f/loc_eval.md)

A walk is a tools/nav_eval.py case with one goal per leg, so it is scored the same way (contacts, falls, arrival), plus the
estimate's error at every policy tick (25 Hz): horizontal position of the navigation centre and heading.
House-specific (routes, points in this flat), like the rest of tools/.
Outputs: work/changing_5a/ (full data and flight recordings, not committed), docs/renders/changing_5a/ (tables, plots, the video).
"""
from __future__ import annotations

import argparse, copy, json, math, multiprocessing as mp, os, subprocess, sys, time, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

import mujoco
import numpy as np

import nav_eval as NE
import odom_walks as OW
from sim.estimated import SCENE

TAG = os.environ.get("LOC_EVAL_TAG", "changing_5a")            # output folders; an environment variable so worker processes see it
WORK = ROOT / "work" / TAG
REN = ROOT / "docs/renders" / TAG           # 4f's evidence stays in docs/renders/loc_4f
SEEDS = (0, 1, 2)
PY = sys.executable


def waypoints(route: str) -> list[tuple]:
    """A tools/odom_walks.py route ("room,x:y:yaw_deg,...") as (x, y, yaw or None)."""
    out = []
    for tok in route.split(","):
        if tok in NE.ROOMS:
            out.append((*NE.ROOMS[tok], None))
        else:
            v = [float(x) for x in tok.split(":")]
            out.append((v[0], v[1], math.radians(v[2]) if len(v) > 2 else None))
    return out


def walk_case(name: str, route: str, seed: int, **est) -> dict:
    p = waypoints(route)
    yaw0 = math.atan2(p[1][1] - p[0][1], p[1][0] - p[0][0])
    return dict(name=name, kind="walk", expected="reachable", start=(p[0][0], p[0][1], yaw0), goal=p[1], then=p[2:],
                flight=str(WORK / "flights"), est=dict(seed=seed * 100003 + zlib.crc32(name.split("__")[0].encode()), **est))


def walk_cases() -> list[dict]:
    loop = OW.WALKS["slow_loop"]["args"][1]                       # every room and back (tools/odom_walks.py)
    return [walk_case(f"every_room__seed{k}", loop, k) for k in SEEDS]


def robust_cases() -> list[dict]:
    loop = OW.WALKS["slow_loop"]["args"][1]
    plain = OW.WALKS["plain_walls"]["args"][1]
    return [walk_case("passive__every_room", loop, 0, emitter="passive"),
            walk_case("clock_5ms__every_room", loop, 0, overrides={"camera_imu.clock_offset_s": 0.005}),
            walk_case("plain_walls__nominal", plain, 0)]


def repeats(cases: list[dict], n: int = 3) -> list[dict]:
    """Each case n times with its own sensor noise (SPEC_CHANGING_HOME 5a.3)."""
    return [dict(c, rep=k, est=dict(c["est"], seed=c["est"]["seed"] + 7919 * k)) for c in cases for k in range(n)]


def run_walk(case: dict) -> dict:
    NE.SCENE = SCENE
    r = NE._run(case)
    r["pass"], r["why"] = NE.judge(r)
    WORK.mkdir(parents=True, exist_ok=True); REN.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(WORK / f"{NE.run_name(case)}.json", "w"), default=str)
    if r.get("_loc"):
        plot_walk(r, REN / f"{NE.run_name(case)}.png")
    return r


def walks(cases: list[dict], workers: int) -> None:
    os.environ["NAV_EVAL_SCENE"] = str(SCENE)
    cases = repeats(cases)
    with mp.get_context("spawn").Pool(min(workers, len(cases))) as pool:
        for r in pool.imap_unordered(run_walk, cases):
            L = r.get("loc") or {}
            print(f"{NE.run_name(r):30s} {r['status']:10s} {r['why']}  legs {sum(g['status'] == 'arrived' for g in r['legs'])}  sim {r['sim_s']} s"
                  f"  max {100 * L.get('max_m', math.nan):.1f} cm  rmse {100 * L.get('rmse_m', math.nan):.1f} cm"
                  f"  heading {L.get('max_yaw_deg')} deg  contacts {r['contacts_counted']}  fell {r['fell']}  wall {r.get('wall_s')} s", flush=True)


def plot_walk(r: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = np.array(r["_loc"]); tr = np.array(r["_trace"])[-len(L):]
    t = L[:, 0] - L[0, 0]
    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0.05, 0.09, 0.40, 0.83]); a1 = fig.add_axes([0.53, 0.55, 0.45, 0.37]); a2 = fig.add_axes([0.53, 0.09, 0.45, 0.37])
    ax.plot(tr[:, 1], tr[:, 2], color="#191919", lw=2, label="true path")
    ax.plot(L[:, 4], L[:, 5], color="#f2a600", lw=1.2, label="estimate (navigation reads this)")
    ax.set_aspect("equal"); ax.legend(fontsize=8); ax.set_title(f"{r['name']}: {r['status']}", fontsize=11, loc="left")
    a1.plot(t, 100 * L[:, 1], color="#f2a600", lw=1); a1.axhline(5, color="#d03b3b", lw=1, ls="--")
    a1.plot(t, 100 * L[:, 3], color="#888888", lw=1)
    a1.set_ylabel("cm: position error (orange), sigma (grey)", fontsize=8)
    a2.plot(t, np.degrees(L[:, 2]), color="#f2a600", lw=1)
    for v in (-2, 2):
        a2.axhline(v, color="#d03b3b", lw=1, ls="--")
    a2.set_ylabel("heading error (deg)", fontsize=8); a2.set_xlabel("sim time (s); dashed: the 5 cm / 2 deg target", fontsize=8)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False); a.grid(True, color="#e6e6e6", lw=0.6)
    fig.savefig(path, dpi=110); plt.close(fig)


# ---- nav_eval, true pose beside the estimate ------------------------------------------------------------------------------
def nav(workers: int, seeds) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENCV_FOR_THREADS_NUM="2")
    runs = [("truth", ["--pose", "truth", "--scene", str(SCENE), "--workers", "12", "--no-gif"], os.environ)]
    runs += [(f"seed{k}", ["--pose", "estimate", "--noise-seed", str(k), "--workers", str(workers)], env) for k in seeds]
    for name, args, e in runs:
        out = WORK / f"nav_{name}"
        if (out / "summary.json").exists():
            print(f"{name}: {out / 'summary.json'} exists, skipped (delete the folder to run it again)", flush=True); continue
        print(f"nav_eval {name}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "log.txt", "w") as fh:
            subprocess.run([PY, str(ROOT / "tools/nav_eval.py"), *args, "--out", str(out)], cwd=ROOT, env=e, check=True,
                           stdout=fh, stderr=subprocess.STDOUT)
        print((out / "summary.md").read_text(encoding="utf-8").split("```")[1], flush=True)


# ---- the rules, shown working ---------------------------------------------------------------------------------------------
def rule_uncertain() -> dict:
    """The camera dies mid-walk (the estimator gets no frames and no camera IMU): no VO, no map matching. 1 s later the leg
    sensors die too (encoders, foot contacts), because on IMU + legs the position sigma grows too slowly to reach 20 cm on this
    route. (Since 5a the camera's own rule stops the robot after 10 s, so the legs die 1 s after the camera here.) Expected: half speed above 10 cm, stop with 'uncertain' above 20 cm."""
    case = walk_case("rule_uncertain", OW.WALKS["slow_loop"]["args"][1], 0)
    log = []
    def hook(d, stack, nav, sup, walker, sn):
        if d.time >= 8.0 and not stack.dead:
            stack.dead = ("d435i", "camera_imu"); log.append(("camera dies", round(d.time, 2)))
        if d.time >= 9.0 and "encoders" not in stack.dead:
            stack.dead += ("encoders", "contact/"); log.append(("legs die", round(d.time, 2)))
        x, y, _ = sn.pose.pose()
        log.append((round(d.time, 2), x, y, sup.slow, nav.status, float(walker.cmd[0])))
    case["hook"] = hook; case["limit"] = 150.0
    r = run_walk(case)
    ticks = [e for e in log if len(e) == 6]
    died = log[[i for i, e in enumerate(log) if e[0] == "camera dies"][0]][1]
    slow = [e for e in ticks if e[3] and e[4] == "walking"]
    stop = next((e for e in ticks if e[4] == "uncertain"), None)
    after = [e for e in ticks if stop and e[0] >= stop[0]]
    def speed(sel):
        v = [math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(sel[::25], sel[25::25]) if b[0] > a[0]]
        return round(float(np.mean(v)), 3) if v else None
    L = np.array(r["_loc"])
    at = lambda t, col: float(L[np.searchsorted(L[:, 0], t).clip(0, len(L) - 1), col])
    legs_died = next((e[1] for e in log if e[0] == "legs die"), None)
    out = dict(camera_dies_t=died, leg_sensors_die_t=legs_died, half_speed_from_t=slow[0][0] if slow else None, stop_t=stop[0] if stop else None,
               status_end=r["status"], sigma_at_half_cm=round(100 * at(slow[0][0], 3), 1) if slow else None,
               sigma_at_stop_cm=round(100 * at(stop[0], 3), 1) if stop else None,
               error_at_stop_cm=round(100 * at(stop[0], 1), 1) if stop else None,
               mean_cmd_vx_before=round(float(np.mean([e[5] for e in ticks if e[0] < died and e[5] > 0.05])), 3),
               mean_cmd_vx_half=round(float(np.mean([e[5] for e in slow if e[5] > 0.05])), 3) if slow else None,
               speed_after_stop_mps=speed(after), fell=r["fell"], counted_contacts=r["contacts_counted"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    a1.plot(L[:, 0], 100 * L[:, 3], color="#888888", label="position sigma"); a1.plot(L[:, 0], 100 * L[:, 1], color="#f2a600", label="true error")
    for v in (10, 20):
        a1.axhline(v, color="#d03b3b", lw=1, ls="--")
    a1.set_ylabel("cm"); a1.legend(fontsize=8)
    a2.plot([e[0] for e in ticks], [e[5] for e in ticks], color="#191919", lw=0.8); a2.set_ylabel("commanded vx (m/s)"); a2.set_xlabel("sim time (s)")
    for a in (a1, a2):
        a.axvline(died, color="#3a8bff", lw=1)
        if legs_died:
            a.axvline(legs_died, color="#3a8bff", lw=1, ls=":")
        if stop:
            a.axvline(stop[0], color="#d03b3b", lw=1)
    a1.set_title("camera dies (blue), leg sensors die (dotted): half speed above 10 cm, 'uncertain' stop above 20 cm (red)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(REN / "rule_uncertain.png", dpi=110); plt.close(fig)
    return out


_BOX: dict = {}


def _box_world(half) -> dict:
    """The sensor scene plus one box that is not part of the house, parked under the floor."""
    from robot.walker import Walker
    from sim.nav_bridge import SceneNav
    from sim.scene import reset_scene
    spec = mujoco.MjSpec.from_file(str(SCENE))
    box = spec.worldbody.add_body(name="obstacle", mocap=True, pos=[0.0, 0.0, -5.0])
    box.add_geom(name="obstacle_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), rgba=[0.8, 0.3, 0.2, 1.0],
                 group=1)     # a visual group: what the sensors see (sensors/raycast.py)
    m = spec.compile(); d = mujoco.MjData(m)
    reset_scene(m, d)
    w = Walker(m, d)
    return dict(m=m, d=d, w=w, sn=SceneNav(m, d, w, new_bodies=("obstacle",)))


def rule_tof(v: float = 0.4, rep: int = 0, live: bool = True) -> dict:
    """The 4f box test at a given top speed (SPEC_CHANGING_HOME 5a.4): a box that is in no map is put 0.8 m ahead of the walking
    robot. Expected: stop with 'blocked', no touch (checked at every physics step). Repeats differ in sensor noise and in where
    the box appears, so in the gait phase at the stop. live: the whole estimator; else the true pose with the forward ToF alone."""
    half = (0.05, 0.25, 0.45)
    if not _BOX:                                  # one model per process
        for k in range(6):                        # Windows: a mesh file another process is opening sometimes fails to open
            try:
                _BOX.update(_box_world(half)); break
            except (ValueError, OSError):
                if k == 5:
                    raise
                time.sleep(0.5 + 0.5 * k)
    m, d, w, sn = (_BOX[k] for k in ("m", "d", "w", "sn"))
    d.mocap_pos[0] = [0.0, 0.0, -5.0]
    NE._W.clear(); NE._W.update(m=m, d=d, w=w, sn=sn)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_box")
    from sim.nav_bridge import geom_points
    case = walk_case(f"rule_tof_{v:g}{'' if live else '_tofonly'}", "living,balcony", 0)
    case.update(v_max=v, rep=rep, then=[])
    if live:
        case["est"]["seed"] += 7919 * rep
    else:
        case.pop("est"); case.update(tof_stop=True, tof_seed=rep)
    log = dict(v=v, rep=rep, live=live, placed_t=None, stop_t=None)
    start = np.array(case["start"][:2]); xs = []
    def gap():
        """True distance from the robot's foremost point to the box's near face, along the box's x axis."""
        ax = d.geom_xmat[gid].reshape(3, 3)[:, 0]; face = float(d.geom_xpos[gid] @ ax) - half[0]
        return face - max(float((geom_points(m, d, g) @ ax).max()) for g in sn.robot.geoms)
    def hook(d, stack, nav, sup, walker, sn):
        x, y, yaw = sn.pose.pose(); xs.append((d.time, x, y))
        if log["placed_t"] is None and nav.status == "walking" and math.hypot(x - start[0], y - start[1]) > 0.3 + 0.008 * rep and walker.cmd[0] > 0.15:
            d.mocap_pos[0] = [x + 0.8 * math.cos(yaw), y + 0.8 * math.sin(yaw), half[2]]
            d.mocap_quat[0] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            mujoco.mj_kinematics(m, d)
            log["placed_t"] = round(d.time, 2)
        if log["placed_t"] is not None:
            g = gap(); log["gap_min_m"] = round(min(g, log.get("gap_min_m", 9.0)), 3); log["gap_end_m"] = round(g, 3)
            if log["stop_t"] is None and nav.status == "blocked":
                a = xs[-26] if len(xs) > 26 else xs[0]
                log.update(stop_t=round(d.time, 2), tof_range_at_stop_m=round(sup.tof(), 3), gap_at_stop_m=round(g, 3),
                           speed_before_mps=round(math.hypot(x - a[1], y - a[2]) / (d.time - a[0]), 3), cmd_before=round(log["cmd"], 2))
            log["cmd"] = float(walker.cmd[0])
    case["hook"] = hook
    r = run_walk(case)
    NE._W.clear(); log.pop("cmd", None)
    return dict(log, touched_ticks=r.get("contact_classes", {}).get("ticks", {}).get("new_obstacle"), status_end=r["status"], fell=r["fell"],
                reason=r.get("reason"))


def rule_camera(rep: int = 0, floor: str = "open") -> dict:
    """The camera dies 8 s into the walk (no frames, no camera IMU), nothing else does (SPEC_CHANGING_HOME 5a.5). Expected: half
    speed 2 s later, stop with 'degraded' 10 s later, whatever sigma says. floor 'open': a route without floor steps, where half speed
    shows; 'sill': the camera dies just before a sill, which is crossed at full speed all the same (sim/supervisor.py)."""
    case = walk_case(f"rule_camera_{floor}", "hall,kitchen,hall" if floor == "open" else OW.WALKS["slow_loop"]["args"][1], 0)
    case["rep"] = rep; case["est"]["seed"] += 7919 * rep; case["limit"] = 40.0
    T, log = 2.2 + 0.3 * rep if floor == "open" else 8.0 + 0.7 * rep, []
    def hook(d, stack, nav, sup, walker, sn):
        if d.time >= T and not stack.dead:
            stack.dead = ("d435i", "camera_imu")
        log.append((float(d.time), sup.slow, nav.status, float(walker.cmd[0]), stack.vision_age(), bool(nav.follower and nav.follower.near_step())))
    case["hook"] = hook
    r = run_walk(case); L = np.array(r["_loc"])
    slow = next((e for e in log if e[1] and e[0] > T), None); stop = next((e for e in log if e[2] == "degraded"), None)
    at = lambda t, col: round(100 * float(L[np.searchsorted(L[:, 0], t).clip(0, len(L) - 1), col]), 1)
    blind = [e for e in log if slow and slow[0] + 0.5 <= e[0] and e[2] == "walking"]        # 0.5 s: the command's own ramp
    out = dict(rep=rep, floor=floor, camera_dies_t=T, half_speed_after_s=round(slow[0] - T, 2) if slow else None, top_cmd_before=round(max(e[3] for e in log if e[0] < T), 2),
               top_cmd_half_speed=round(max([e[3] for e in blind if not e[5]], default=0.0), 2),
               s_at_full_speed_near_step=round(0.04 * sum(e[5] and e[3] > 0.25 for e in blind), 1),
               stop_after_s=round(stop[0] - T, 2) if stop else None, status_end=r["status"],
               longest_camera_gap_before_s=round(max(e[4] for e in log if e[0] < T), 2),
               sigma_at_stop_cm=at(stop[0], 3) if stop else None, error_at_stop_cm=at(stop[0], 1) if stop else None, fell=r["fell"])
    if rep == 0 and floor == "open":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        a1.plot(L[:, 0], 100 * L[:, 3], color="#888888", label="position sigma"); a1.plot(L[:, 0], 100 * L[:, 1], color="#f2a600", label="true error")
        a1.set_ylabel("cm"); a1.legend(fontsize=8); a1.set_title("Camera cut: half speed after 2 s, 'degraded' stop after 10 s", fontsize=10, loc="left")
        a2.plot([e[0] for e in log], [e[3] for e in log], color="#191919", lw=0.8); a2.set_ylabel("commanded vx (m/s)"); a2.set_xlabel("sim time (s)")
        for a in (a1, a2):
            for t, c in ((T, "#3a8bff"), (slow and slow[0], "#888888"), (stop and stop[0], "#d03b3b")):
                if t:
                    a.axvline(t, color=c, lw=1)
        fig.tight_layout(); fig.savefig(REN / "rule_camera.png", dpi=110); plt.close(fig)
    return out


def rule_flight() -> dict:
    """A deliberate failure for the flight recorder (SPEC_CHANGING_HOME 5a.2): the robot is shoved sideways late enough in a walk
    that the recorder's 30 s have rolled over, and falls."""
    case = walk_case("deliberate_fall", OW.WALKS["slow_loop"]["args"][1], 0)
    case["limit"] = 60.0; T = 36.0; done = []
    def hook(d, stack, nav, sup, walker, sn):
        if d.time >= T and not done:
            done.append(float(d.time)); yaw = sn.pose.pose()[2]
            d.qvel[walker.bd:walker.bd + 2] += 2.5 * np.array([-math.sin(yaw), math.cos(yaw)])
    case["hook"] = hook
    r = run_walk(case)
    return dict(shoved_t=done[0] if done else None, status_end=r["status"], fell=r["fell"], flights=r.get("flights"))


def _rule(job):
    os.environ["NAV_EVAL_SCENE"] = str(SCENE)
    REN.mkdir(parents=True, exist_ok=True)
    name, kw = job
    t0 = time.perf_counter()
    r = globals()[f"rule_{name}"](**kw)
    try:
        import psutil
        r["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6)
    except (ImportError, AttributeError):
        pass
    return name, dict(r, wall_s=round(time.perf_counter() - t0))


def rules(workers: int = 2, only=None, speeds=(0.25, 0.4)) -> None:
    """Every rule test as its own job; results are merged into rules.json."""
    jobs = [("tof", dict(v=v, rep=k)) for v in speeds for k in range(3)] + [("camera", dict(rep=k, floor=f)) for f in ("open", "sill") for k in range(3)] \
        + [("uncertain", {}), ("flight", {})]
    if only == ["tofonly"]:
        jobs = [("tof", dict(v=v, rep=k, live=False)) for v in speeds for k in range(12)]
    elif only:
        jobs = [j for j in jobs if j[0] in only]
    REN.mkdir(parents=True, exist_ok=True); f = REN / "rules.json"
    got: dict = {}
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), maxtasksperchild=4) as pool:
        for name, r in pool.imap_unordered(_rule, jobs):
            print(name, json.dumps(r), flush=True); got.setdefault(name + ("_tofonly" if r.get("live") is False else ""), []).append(r)
    out = json.load(open(f)) if f.exists() else {}            # read now: another run may have added its tests meanwhile
    out.update({k: sorted(v, key=lambda r: (r.get("v", 0), r.get("floor", ""), r.get("rep", 0))) for k, v in got.items()})
    json.dump(out, open(f, "w"), indent=1)


# ---- the recording --------------------------------------------------------------------------------------------------------
class Video:
    """A follow view of the true robot with a ghost at the estimate and the 3-sigma ellipse, beside a top-down map with both
    trails. One frame per policy tick (25 Hz), so the video plays at simulation speed."""
    W, H, MAPW = 960, 720, 480

    def __init__(self, path: Path):
        self.path = path; self.r = None; self.out = None; self.frames = 0
        self.trail = []; self.goal = None

    def _setup(self, m, d, walker, sn):
        import cv2
        rm = copy.copy(m)                          # rendering only, on a copy: the sensors render from the live model
        for g in range(rm.ngeom):                  # hide anything above 2 m (lintels, ceiling), as tools/floor_walk.py does
            if rm.geom_bodyid[g] == 0 and d.geom_xpos[g][2] > 2.0:
                rm.geom_rgba[g, 3] = 0.0
        rm.vis.map.znear = 1.8 / rm.stat.extent   # and clip what is within 1.8 m of the camera: the ceiling is one mesh
        self.r = mujoco.Renderer(rm, self.H, self.W)
        self.d2 = mujoco.MjData(m)
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; self.cam.trackbodyid = walker.torso
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.8, -62.0, 90.0
        _, cm = sn.map.current()
        sp = cm.spec
        rgb = np.array([[245, 245, 245], [40, 40, 40], [215, 215, 225], [215, 240, 220], [240, 215, 215]], np.uint8)[cm.classes()]
        self.scale = min(self.MAPW / (sp.nx * sp.res), self.H / (sp.ny * sp.res))
        size = (int(sp.nx * sp.res * self.scale), int(sp.ny * sp.res * self.scale))
        self.map = cv2.resize(rgb[::-1, :, ::-1], size, interpolation=cv2.INTER_NEAREST)
        self.x0, self.y0 = sp.x0, sp.y0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (self.W + self.MAPW, self.H))

    def px(self, x, y):
        return (int((x - self.x0) * self.scale), int(self.map.shape[0] - (y - self.y0) * self.scale))

    def __call__(self, d, stack, nav, sup, walker, sn):
        import cv2
        if self.r is None:
            self._setup(walker.m, d, walker, sn)
        m = walker.m
        tx, ty, tyaw = sn.pose.pose(); ex, ey, eyaw = stack.pose(); C = stack.cov()[:2, :2]
        self.r.update_scene(d, self.cam, self.opt)
        scn = self.r.scene
        # the ghost: the same joints, the base moved by the planar difference of the two navigation centres
        self.d2.qpos[:] = d.qpos
        a = eyaw - tyaw; c, s = math.cos(a), math.sin(a)
        b = walker.bq
        rx, ry = d.qpos[b] - tx, d.qpos[b + 1] - ty
        self.d2.qpos[b] = ex + c * rx - s * ry; self.d2.qpos[b + 1] = ey + s * rx + c * ry
        dq = np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]); q = np.zeros(4)
        mujoco.mju_mulQuat(q, dq, d.qpos[b + 3:b + 7]); self.d2.qpos[b + 3:b + 7] = q
        mujoco.mj_forward(m, self.d2)
        root = sn.robot.root
        for gi in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[gi]] != root or m.geom_group[gi] != 2 or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_MESH, np.zeros(3), self.d2.geom_xpos[gi], self.d2.geom_xmat[gi],
                                np.array([1.0, 0.65, 0.15, 0.4], np.float32))
            g.dataid = 2 * m.geom_dataid[gi]
            scn.ngeom += 1
        val, vec = np.linalg.eigh(C); ang = math.atan2(vec[1, 1], vec[0, 1])
        big, small = (3 * math.sqrt(max(v, 0.0)) for v in (val[1], val[0]))
        ca, sa = math.cos(ang), math.sin(ang)
        ring = [np.array([ex + ca * big * math.cos(u) - sa * small * math.sin(u), ey + sa * big * math.cos(u) + ca * small * math.sin(u),
                          0.02]) for u in np.linspace(0, 2 * math.pi, 33)]
        for p0, p1 in zip(ring[:-1], ring[1:]):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                np.array([1.0, 0.55, 0.0, 1.0], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, p0, p1)
            scn.ngeom += 1
        view = self.r.render()[:, :, ::-1].copy()
        self.trail.append((self.px(tx, ty), self.px(ex, ey)))
        mp_ = self.map.copy()
        for k, col, th in ((0, (20, 20, 20), 3), (1, (0, 150, 255), 1)):
            cv2.polylines(mp_, [np.array([t[k] for t in self.trail], np.int32)], False, col, th, cv2.LINE_AA)
        if nav.goal is not None:
            cv2.circle(mp_, self.px(*nav.goal[:2]), 7, (200, 60, 200), 2, cv2.LINE_AA)
        side = np.full((self.H, self.MAPW, 3), 255, np.uint8)
        side[:mp_.shape[0], :mp_.shape[1]] = mp_
        lines = [f"t {d.time:5.1f} s   nav: {nav.status}   (simulation speed)",
                 f"navigation reads the estimate (orange ghost)",
                 f"sigma {100 * stack.sigma():.1f} cm   off the truth {100 * math.hypot(ex - tx, ey - ty):.1f} cm",
                 "ellipse: 3 sigma"]
        cv2.rectangle(view, (0, 0), (520, 116), (30, 30, 30), -1)
        for i, t in enumerate(lines):
            cv2.putText(view, t, (14, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self.out.write(np.hstack([view, side])); self.frames += 1

    def close(self):
        if self.out is not None:
            self.out.release()


def record() -> None:
    case = walk_case("tap_to_go", "living,kitchen,kids_room", 0)     # two taps: across the flat, then on to another room
    video = Video(REN / "tap_to_go.mp4")
    case["hook"] = video
    r = run_walk(case)
    video.close()
    out = dict(video=str((REN / "tap_to_go.mp4").relative_to(ROOT)), frames=video.frames, seconds=round(video.frames / 25, 1),
               status=r["status"], legs=r["legs"], loc=r["loc"], counted_contacts=r["contacts_counted"], fell=r["fell"])
    json.dump(out, open(REN / "tap_to_go.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ---- tables ---------------------------------------------------------------------------------------------------------------
def report() -> None:
    L = ["# loc_eval (SPEC_PERCEPTION 4f)", "", "## Walks", "",
         "| run | end | legs | sim s | max error cm | RMSE cm | max heading deg | heading RMSE deg | max sigma cm | counted contact ticks | fell |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in repeats(walk_cases() + robust_cases()):
        f = WORK / f"{NE.run_name(c)}.json"
        if not f.exists():
            continue
        r = json.load(open(f)); e = r.get("loc") or {}
        L.append(f"| {NE.run_name(r)} | {r['status']} {r.get('reason', '')} | {sum(g['status'] == 'arrived' for g in r['legs'])}/{1 + len(c['then'])} "
                 f"| {r['sim_s']} | {100 * e.get('max_m', math.nan):.1f} | {100 * e.get('rmse_m', math.nan):.1f} | {e.get('max_yaw_deg')} "
                 f"| {e.get('rmse_yaw_deg')} | {100 * e.get('max_sigma_m', math.nan):.1f} | {r['contacts_counted']} | {'yes' if r['fell'] else 'no'} |")
    L += ["", "## nav_eval, 100 pairs and the named and doorway cases", "",
          "| pose | pairs | all reachable | unreachable reported | falls | runs with counted contact | stops (lost / uncertain / blocked) "
          "| max error cm | RMSE cm | max heading deg |", "|---|---|---|---|---|---|---|---|---|---|"]
    found = sorted(int(p.name[len("nav_seed"):]) for p in WORK.glob("nav_seed*") if (p / "summary.json").exists())
    for name in ["truth"] + [f"seed{k}" for k in found]:
        f = WORK / f"nav_{name}" / "summary.json"
        if not f.exists():
            continue
        s = json.load(open(f)); e = s.get("loc")
        L.append(f"| {'true' if name == 'truth' else 'estimate, ' + name} | {s['success_pairs_reachable']} | {s['success_all_reachable']} "
                 f"| {s['unreachable_reported']} | {s['falls']} | {s['runs_with_counted_contact']} | "
                 + (f"{' / '.join(str(e['stops'][k]) for k in ('lost', 'uncertain', 'blocked'))} | {100 * e['max_m']:.1f} | "
                    f"{100 * e['rmse_m']:.1f} | {e['max_yaw_deg']} |" if e else "- | - | - | - |"))
    REN.mkdir(parents=True, exist_ok=True)
    (REN / "loc_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("walks", "robust", "nav", "rules", "record", "report"))
    ap.add_argument("--workers", type=int, help="processes (default: 3 for walks, 8 for nav)")
    ap.add_argument("--only", nargs="*", help="rules: which tests (tof, camera, uncertain, flight; or tofonly: 24 box stops without the estimator)")
    ap.add_argument("--speeds", type=float, nargs="*", default=[0.25, 0.4], help="rules: top speeds of the box test (the legs robot does not walk at 0.25)")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = ap.parse_args()
    if a.what == "walks":
        walks([c for c, k in zip(walk_cases(), SEEDS) if k in a.seeds], a.workers or 3)
    elif a.what == "robust":
        walks(robust_cases(), a.workers or 3)
    elif a.what == "nav":
        nav(a.workers or 8, a.seeds)
    elif a.what == "rules":
        rules(a.workers or 2, a.only, a.speeds)
    elif a.what == "record":
        record()
    if a.what != "nav" and a.what != "report":
        return
    report()


if __name__ == "__main__":
    main()
