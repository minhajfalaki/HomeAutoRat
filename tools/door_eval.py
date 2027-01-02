"""Door state tracking, developed and scored (SPEC_CHANGING_HOME 5c). The true joint values and poses are read here for scoring only.

    .venv/Scripts/python.exe tools/door_eval.py synth --seed 900 --n 40      # posed views with random doors -> frame cache (no walking)
    .venv/Scripts/python.exe tools/door_eval.py walks                       # the 5 recorded walks -> frame caches (one process each)
    .venv/Scripts/python.exe tools/door_eval.py fit CACHE... [--set sigma0=0.03]    # run the layer over caches and score it
    .venv/Scripts/python.exe tools/door_eval.py live --seeds 0 1 2 [--routes ...] [--workers 1]   # live walks, doors at random values
    .venv/Scripts/python.exe tools/door_eval.py report                      # the gate tables from the live results

"In view": at least VIEW_PX pixels of the door's fitted surface are really visible (rays against the true scene) at 0.3-3 m, right of
the image's first 128 columns, where stereo matching gives no depth (config/sensors.yaml, sgbm.num_disparities). For the glass slider, which
only the ToF sensors see: at least 3 of 10 points along its free edge are inside a ToF field of view, within 3 m and not hidden. The error of
a frame is |layer value - true value|; "good after" is the time from the door coming into view until the error is within the target
and stays there for 1 s (or until the door leaves the view). House-specific (routes), like the rest of tools/.
Outputs: work/changing_5c/ (not committed).
"""
from __future__ import annotations

import argparse, json, math, os, pickle, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE as THIS  # noqa: E402

import cv2
import mujoco
import numpy as np

WORK = ROOT / "work/changing_5c"
PY = sys.executable
VIEW_PX = {"hinge": 1500, "slide": 3}          # pixels of 848 x 480; for the slider points of its edge (see above)
BLIND = 128
TARGET = {"hinge": math.radians(5), "slide": 0.03}
HOUSE = ("door_01", "door_02", "door_03", "door_04", "door_05", "door_06", "balcony_slider_a")
SPIN = 1.05                                    # rad/s, looking round (config/robot.yaml: turns start reliably from 1.0)


# ---- scoring helpers (these read the truth) ----------------------------------------------------------------------------------
def true_q(m, d, models) -> dict:
    return {x.name: float(d.qpos[(a := m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, x.name)])] - m.qpos0[a]) for x in models if x.tracked}


def visible_px(m, d, models, K, shape, cam_id) -> dict:
    """{door: pixels of its fitted boxes truly visible at 0.3-3 m}, from rays against the true scene. Doors with none are left out."""
    from sensors.raycast import cast
    R = d.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]); p = d.cam_xpos[cam_id]
    s8 = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T; q = true_q(m, d, models); out = {}
    for x in models:
        if not x.tracked:
            continue
        Rq, tq = x.pose(q[x.name])
        if x.pane is not None:
            if (n := edge_points(m, d, x, tq)):
                out[x.name] = n
            continue
        c = np.concatenate([(x.centre[b] + (s8 * x.half[b]) @ x.rot[b].T) @ Rq.T + tq for b in range(len(x.half))])
        c = (c - p) @ R; z = c[:, 2]
        if z.max() < 0.2 or z.min() > 3.0:
            continue
        z = np.maximum(z, 0.1)
        u = K[0, 0] * c[:, 0] / z + K[0, 2]; v = K[1, 1] * c[:, 1] / z + K[1, 2]
        u0, u1, v0, v1 = max(BLIND, int(u.min())), min(shape[1], int(u.max()) + 1), max(0, int(v.min())), min(shape[0], int(v.max()) + 1)
        if u1 - u0 < 2 or v1 - v0 < 2:
            continue
        s = max(1, int(math.sqrt((u1 - u0) * (v1 - v0) / 500)))
        vv, uu = np.mgrid[v0:v1:s, u0:u1:s]
        D = np.stack([(uu.ravel() - K[0, 2]) / K[0, 0], (vv.ravel() - K[1, 2]) / K[1, 1], np.ones(uu.size)], 1); L = np.linalg.norm(D, axis=1)
        dist, gid, _ = cast(m, d, p, D @ R.T / L[:, None], int(m.cam_bodyid[cam_id]), cutoff=6.0)
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, x.name)
        zz = dist / L
        P = p + (D @ R.T / L[:, None]) * dist[:, None]; loc = (P - tq) @ Rq           # the hit in the closed door's place: on a fitted box?
        on = np.zeros(len(P), bool)
        for b in range(len(x.half)):
            on |= np.all(np.abs((loc - x.centre[b]) @ x.rot[b]) <= x.half[b] + 0.005, 1)
        n = int(((dist > 0) & (m.geom_bodyid[np.maximum(gid, 0)] == m.jnt_bodyid[j]) & on & (zz >= 0.3) & (zz <= 3.0)).sum()) * s * s
        if n:
            out[x.name] = n
    return out


def edge_points(m, d, x, tq) -> int:
    """Points (of 10) along the free edge of a sliding pane that some ToF sensor truly sees."""
    from sensors.raycast import cast
    c, r, h = (v[0] for v in x.pane); ext = float(np.abs(r.T @ x.axis) @ h)
    z = np.linspace(0.1, 1.2, 10); P = np.repeat((c + tq - x.axis * (ext - 0.02))[None], 10, 0); P[:, 2] = z
    seen = np.zeros(10, bool)
    for i in range(m.nsite):
        if not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "").startswith("tof_"):
            continue
        v = P - d.site_xpos[i]; L = np.linalg.norm(v, axis=1); loc = v @ d.site_xmat[i].reshape(3, 3)
        t = math.tan(math.radians(22.5)); fov = (loc[:, 0] > 0) & (np.abs(loc[:, 1]) < t * loc[:, 0]) & (np.abs(loc[:, 2]) < t * loc[:, 0]) & (L < 3.0)
        if fov.any():
            dist, gid, _ = cast(m, d, d.site_xpos[i], v / L[:, None], int(m.site_bodyid[i]), cutoff=6.0)
            seen |= fov & (np.abs(dist - L) < 0.03)
    return int(seen.sum())


def score(rows: list, kinds: dict) -> dict:
    """rows: one sequence's [(t, {door: (true, layer value, sigma, conf, visible px, seen by the layer)})]. Per door: errors of every
    in-view frame, and one entry per time it came into view."""
    out = {}
    for n in {n for _, r in rows for n in r}:
        tgt = TARGET[kinds[n]]; T = [(t, *r[n]) for t, r in rows if n in r]
        view = np.array([e[5] >= VIEW_PX[kinds[n]] for e in T]); err = np.array([abs(e[1] - e[2]) for e in T]); t = np.array([e[0] for e in T])
        ep = []; i = 0
        while i < len(T):
            if not view[i]:
                i += 1; continue
            j = i
            while j + 1 < len(T) and (view[j + 1] or (t[j + 1] - t[i] and view[j + 1:j + 4].any())) and t[j + 1] - t[j] < 1.0:     # short gaps do not end a view
                j += 1
            ok = err[i:j + 1] <= tgt; good = None
            for a in range(len(ok)):
                b = np.searchsorted(t[i:j + 1], t[i + a] + 1.0, side="right")
                if ok[a:max(b, a + 1)].all():
                    good = float(t[i + a] - t[i]); break
            ep.append(dict(t0=float(t[i]), dur=float(t[j] - t[i]), good_after=good, q=float(T[i][1]), start_err=float(err[max(i - 1, 0)]), end_err=float(err[j]),
                           px=int(max(e[5] for e in T[i:j + 1])), seen=bool(any(e[6] for e in T[i:j + 1]))))
            i = j + 1
        out[n] = dict(err=err[view].tolist(), sigma=[T[i][3] for i in np.flatnonzero(view)], q=[T[i][1] for i in np.flatnonzero(view)],
                      t_in=[float(t[i] - max(e["t0"] for e in ep if e["t0"] <= t[i])) for i in np.flatnonzero(view)], episodes=ep)
    return out


def merge(scores: list) -> dict:
    out = {}
    for s in scores:
        for n, v in s.items():
            o = out.setdefault(n, {k: [] for k in v})
            for k in v:
                o[k] += v[k]
    return out


def table(S: dict, kinds: dict) -> str:
    L = ["| door | in-view frames | median error | 95% | max | within target | views | end within target | good after, median | 90% | never good |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    def row(nm, vs, k):
        f = (lambda v: f"{math.degrees(v):.1f} deg") if k == "hinge" else (lambda v: f"{100 * v:.1f} cm")
        e = np.array([x for v in vs for x in v["err"]]); ep = [x for v in vs for x in v["episodes"]]
        if not len(e):
            return
        g = np.array([x["good_after"] if x["good_after"] is not None else np.inf for x in ep])
        q = lambda p: (lambda v: f"{v:.1f} s" if np.isfinite(v) else "never")(np.sort(g)[min(len(g) - 1, int(p * len(g)))])
        L.append(f"| {nm} | {len(e)} | {f(np.median(e))} | {f(np.percentile(e, 95))} | {f(e.max())} | {100 * np.mean(e <= TARGET[k]):.0f}% | {len(ep)} | "
                 f"{sum(x['end_err'] <= TARGET[k] for x in ep)} | {q(0.5)} | {q(0.9)} | {int(np.isinf(g).sum())} |")
    for n in HOUSE:
        if n in S:
            row(n, [S[n]], kinds[n])
    row("**all hinged house doors**", [S[n] for n in S if n in HOUSE and kinds[n] == "hinge"], "hinge")
    row("cupboard doors", [S[n] for n in S if n not in HOUSE], "hinge")
    return "\n".join(L)


# ---- caches: frames any version of the layer can be run on ---------------------------------------------------------------------
def pack(depth) -> bytes:
    return cv2.imencode(".png", np.round(1000 * depth).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def world():
    os.environ.setdefault("NAV_EVAL_SCENE", str(THIS.sensors))
    import nav_eval as NE
    W = NE._world()
    return NE, W["m"], W["d"], W["w"], W["sn"]


def random_doors(models, rng, share_cupboards=0.3) -> dict:
    """Every house door uniform over its range; some of the tracked cupboard doors too, the rest closed."""
    return {x.name: float(rng.uniform(*x.q_range)) for x in models if x.tracked and (x.name in HOUSE or rng.random() < share_cupboards)}


def synth(seed: int, n: int, only=None) -> Path:
    """n short sequences: the robot stands (no physics) 0.6-2.6 m from a door, looks towards it and pans, with a constant pose error (2 cm and
    0.6 deg, 1 sigma) as the estimator would have."""
    from perception.robot import RobotModel
    from sensors.camera import StereoCamera
    from sensors.config import SensorConfig
    from sensors.depth import StereoDepth
    from sim.scene import reset_scene
    NE, m, d, w, sn = world(); rng = np.random.default_rng(seed); cfg = SensorConfig(); robot = RobotModel()
    models = sn.door_layer.models; tr = [x for x in models if x.tracked]
    from sensors.tof import ToF, zone_dirs
    tofs = [ToF(m, cfg, mt["name"], rng) for mt in cfg.section("tof")["mounts"]]; zd = zone_dirs(cfg)
    cam = StereoCamera(m, cfg, rng, mode="active"); st = StereoDepth(cfg, cam.K, cam.baseline); K = cam.K.K()
    w.reset(); w.stop(); w.run(1.0); stand = d.qpos.copy()
    free = ~sn.map.static_occ; spec = sn.map.spec; seqs = []
    for k in range(n):
        x = tr[k % len(tr)] if only is None else next(z for z in tr if z.name == only[k % len(only)])
        reset_scene(m, d); a = w.bq
        doors = random_doors(models, rng)
        hq = d.qpos.copy(); d.qpos[:] = stand
        for j in sn.house_joints:
            d.qpos[m.jnt_qposadr[j]] = hq[m.jnt_qposadr[j]]
        NE.set_doors(m, d, doors)
        Rq, tq = x.pose(doors.get(x.name, 0.0)); c = Rq @ x.centre[0] + tq
        for _ in range(500):
            r, b = rng.uniform(0.6, 2.6), rng.uniform(-math.pi, math.pi); X = c[:2] + r * np.array([math.cos(b), math.sin(b)])
            iy, ix = spec.cell_of(*X); w2 = int(0.25 / spec.res)
            if spec.inside(iy, ix) and free[max(iy - w2, 0):iy + w2, max(ix - w2, 0):ix + w2].all():
                break
        yaw0 = math.atan2(c[1] - X[1], c[0] - X[0]) + rng.uniform(-0.9, 0.9); wz = rng.uniform(-0.4, 0.4); v = rng.uniform(0, 0.3)
        off = rng.normal(0, 0.02, 2); dy = rng.normal(0, math.radians(0.6)); frames = []
        for i in range(12):
            t = 0.2 * i; yaw = yaw0 + wz * t
            P = X + v * t * np.array([math.cos(yaw0), math.sin(yaw0)]) * (r > 1.4)
            z0 = stand[a + 2]; d.qpos[a:a + 3] = [P[0], P[1], z0]; d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            mujoco.mj_forward(m, d); f = cam.measure(m, d, t); z = st.compute(f.left, f.right)
            cid = cam.cams[0]; R = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1, -1]); p = d.cam_xpos[cid]
            Rz = np.array([[math.cos(dy), -math.sin(dy), 0], [math.sin(dy), math.cos(dy), 0], [0, 0, 1]])
            pe = np.array([*P, 0]) + Rz @ (p - np.array([*P, 0])) + [*off, 0]
            tf = [(t, s.name, np.array([*P, 0]) + Rz @ (d.site_xpos[s.sid] - np.array([*P, 0])) + [*off, 0], zd @ (Rz @ d.site_xmat[s.sid].reshape(3, 3)).T,
                   s.measure(m, d, t).ravel()) for s in tofs]
            frames.append(dict(tof=tf, t=t, depth=pack(z), R=Rz @ R, p=pe, enc=None, q=true_q(m, d, models), px=visible_px(m, d, models, K, z.shape, cid)))
        seqs.append(dict(name=f"synth{seed}_{k}_{x.name}", frames=frames))
    out = WORK / "cache" / f"synth_{seed}.pkl"; out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(K=K, seqs=seqs), open(out, "wb")); return out


def walk(name: str, part: int = 0, parts: int = 1, logs: str = "logs/walks") -> Path:
    """One time slice of a recorded walk: projector-on depth frames, 5 a second, with the estimate of its 4e replay. The recordings hold the doors'
    true values only at the end of each leg: frames of a leg in which a door moved more than 1 deg carry no truth for that door. The door walks (logs/walks_doors) log it 10 times a second."""
    from mcap.reader import make_reader
    from perception.robot import RobotModel
    from sensors.config import SensorConfig
    from sensors.replay import _img, calibration, metadata
    from sensors.tof import zone_dirs
    from sim.scene import reset_scene
    NE, m, d, w, sn = world(); models = sn.door_layer.models; path = ROOT / logs / f"{name}.mcap"
    robot = RobotModel(); K = calibration(path); run = metadata(path)["run"]; zd = zone_dirs(SensorConfig())
    tr = pickle.load(open(ROOT / f"work/map_4e/runs/{name}.pkl", "rb"))["map"]["track"]; te = np.array([e[0] for e in tr])
    est = lambda t: tr[int(np.clip(np.searchsorted(te, t), 0, len(te) - 1))]
    reset_scene(m, d); q0 = true_q(m, d, models); q0 = {n: q0[n] for n in HOUSE}; legs = []; t = NE.SETTLE_S; prev = q0
    for g in run.get("legs", []):
        now = {n: (math.radians(v) if n != HOUSE[6] else v) for n, v in g.get("doors", {}).items()} or prev
        legs.append((t, t + g["sim_s"], prev, now)); t += g["sim_s"]; prev = now
    T = run["sim_s"]; lo, hi = T * part / parts, T * (part + 1) / parts
    frames = []; tp = -1.0; enc = truth = qd = None; tof = []; cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ir_left"); a = w.bq
    mounts = {f"/tof/{n}": robot.site(n) for n in ("tof_front", "tof_left", "tof_right")}
    with open(path, "rb") as fh:
        for _, ch, msg in make_reader(fh).iter_messages(topics=["/cam/depth", "/encoders", "/truth/pose", "/truth/doors", *mounts], starting_at=int(1e9 * max(0, lo - 0.1)), ending_before=int(1e9 * hi)):
            if ch.topic == "/encoders":
                enc = msg; continue
            if ch.topic == "/truth/pose":
                truth = msg; continue
            if ch.topic == "/truth/doors":
                qd = json.loads(msg.data)["q"]; continue
            j = json.loads(msg.data); st = j.get("stamp", msg.publish_time / 1e9)
            if ch.topic in mounts:
                if st >= te[0]:
                    _, p, R = est(st)[:3]; mt = mounts[ch.topic]
                    tof.append((st, ch.topic[1:], p + R @ mt.p, zd @ (R @ mt.R).T, np.array([np.nan if v is None else v for v in j["range_m"]], float)))
                continue
            st = msg.publish_time / 1e9
            if j.get("emitter") != "active" or st - tp < 0.2 - 1e-6 or enc is None or truth is None or st < max(te[0], lo):
                continue
            tp = st; _, pb, Rb = est(st)[:3]; z = _img(j).astype(np.float32) / 1000; e = json.loads(enc.data)["pos"]; po = json.loads(truth.data)["pose"]
            lg = next((g for g in legs if g[0] <= st < g[1]), (0, 0, prev, prev) if legs and st >= legs[-1][1] else (0, 0, q0, q0))
            moved = {n for n in HOUSE if abs(lg[3][n] - lg[2][n]) > (math.radians(1) if n != HOUSE[6] else 0.01)}
            if qd is not None:
                moved = set()
            reset_scene(m, d); NE.set_doors(m, d, lg[2] if qd is None else qd); d.qpos[a:a + 3] = [po["position"][c] for c in "xyz"]; d.qpos[a + 3:a + 7] = [po["orientation"][c] for c in "wxyz"]
            for nme, v in zip(robot.encoder_names, e):
                d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nme)]] = v
            mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
            q = true_q(m, d, models)
            frames.append(dict(t=st, depth=pack(z), R=Rb @ robot.cam.R, p=pb + Rb @ robot.cam.p, enc=np.array(e), tof=tof, q={n: v for n, v in q.items() if n not in moved},
                               px=visible_px(m, d, models, K, z.shape, cid))); tof = []
    out = WORK / "cache" / f"walk_{name}_{part}.pkl"; out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(K=K, seqs=[dict(name=f"{name}_{part}", frames=frames)]), open(out, "wb")); return out


def models_file() -> Path:
    """The door models and the house map, saved once: fitting then needs no simulator."""
    f = WORK / "cache/models.pkl"
    if not f.exists():
        from sim.estimated import nav_config, reference_map
        _, m, d, w, sn = world(); f.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(models=sn.door_layer.models, static=reference_map(nav_config()).P.astype(np.float32), fixed=sn.door_layer.extra_static), open(f, "wb"))
    return f


def load_frames(f) -> dict:
    """A frame cache; "a.pkl+b.pkl": the parts of one walk as one sequence, as the robot lived it."""
    C = [pickle.load(open(p, "rb")) for p in str(f).split("+")]
    return C[0] if len(C) == 1 else dict(K=C[0]["K"], seqs=[dict(name=C[0]["seqs"][0]["name"].rsplit("_", 1)[0], frames=[x for c in C for s in c["seqs"] for x in s["frames"]])])


def join_parts(paths) -> list:
    """walk_X_0.pkl, walk_X_1.pkl -> "walk_X_0.pkl+walk_X_1.pkl"; other files as they are."""
    g = {}
    for p in sorted(map(str, paths)):
        g.setdefault(p.rsplit("_", 1)[0] if Path(p).name.startswith("walk_") else p, []).append(p)
    return ["+".join(v) for v in g.values()]


def fit(paths, params: dict, wrong: bool = False) -> tuple[dict, dict, list]:
    from perception.doors import DoorLayer, DoorParams
    from sim.estimated import robot_model
    M = pickle.load(open(models_file(), "rb")); models = M["models"]; kinds = {x.name: x.kind for x in models}
    layer = DoorLayer(models, np.concatenate([M["static"], M["fixed"]]), DoorParams(**params)); robot = robot_model(); S = []; detail = []; ms = []
    for f in paths:
        C = load_frames(f)
        for sq in C["seqs"]:
            layer.reset(); rows = []
            if wrong:                    # start from the far end of each door's range: a recording whose doors stand where the house model says proves nothing
                for x in models:
                    if x.tracked and sq["frames"] and x.name in sq["frames"][0]["q"]:
                        layer.tell(x.name, x.q_range[0] if sq["frames"][0]["q"][x.name] > np.mean(x.q_range) else x.q_range[1])
            for fr in sq["frames"]:
                seen = [n for f in fr["tof"] for n in layer.update_tof(*f)]
                z = cv2.imdecode(np.frombuffer(fr["depth"], np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                own = None if fr["enc"] is None else (lambda P, e=fr["enc"]: robot.own_points(robot.encoder_names, e, P))
                w0 = time.perf_counter(); seen += layer.update(fr["t"], z, C["K"], fr["R"], fr["p"], own=own); ms.append(1000 * (time.perf_counter() - w0))
                rows.append((fr["t"], {n: (q, (s := layer.state(n, fr["t"])).q, s.sigma, s.conf, fr["px"].get(n, 0), n in seen) for n, q in fr["q"].items()}))
            s = score(rows, kinds); S.append(s); detail.append((sq["name"], rows, s))
    return merge(S), kinds, detail


# ---- live walks -------------------------------------------------------------------------------------------------------------------
# Short routes, each past two or three doors and never relying on the two doorways with the known false stops: at the start and after every leg, however it
# ended, the robot looks round on the spot, and a leg that does not arrive is followed by the next one.
ROUTES = {
    "hall_bath_kids": ("hall", "open_bathroom", "hall", "kids_room", "hall"),
    "hall_guest_master": ("hall", "guest_bedroom", "hall", "master_bedroom"),
    "master_toilet": ("master_bedroom", "attached_toilet", "master_bedroom", "hall"),
    "corridor_kitchen": ((6.65, 6.95), "kitchen", (6.65, 6.95)),
    "living_balcony": ("living", "balcony", "living"),
}


def live(route: str, seed: int, out: Path, cache: bool = False, limit: float = 90.0, legs_max: int = 9) -> dict:
    """One live walk on the estimated pose with the default robot and the ToF stop on. Doors: uniform over their range (every house door, 30% of
    the cupboard doors); the robot starts with the house model's states. Scored 5 times a second."""
    from nav.navigator import TERMINAL, Navigator
    from sim.contacts import ContactLog
    from sim.estimated import EstimateStack
    from sim.scene import reset_scene
    from sim.supervisor import STOPS, Rules, Supervisor
    wall0 = time.time(); NE, m, d, w, sn = world(); models = sn.door_layer.models; kinds = {x.name: x.kind for x in models}
    rng = np.random.default_rng([seed, sorted(ROUTES).index(route)]); doors = random_doors(models, rng)
    pts = [NE.ROOMS[p] if isinstance(p, str) else p for p in ROUTES[route]][:legs_max + 1]
    reset_scene(m, d); NE.set_doors(m, d, doors); mujoco.mj_forward(m, d); sn.new_start()
    yaw = float(rng.uniform(-math.pi, math.pi)); bx, by = sn.base_pose_for(*pts[0], yaw)
    w.spawn_pos = np.array([bx, by, NE.floor_z(m, d, *pts[0], sn.robot.root)]); w.spawn_yaw = yaw; w.reset()
    stack = EstimateStack(m, d, w, sn.robot.centre_offset, seed=seed * 1009 + 17, doors=sn.door_layer); layer = sn.door_layer
    nav = Navigator(sn.map, stack, sn.walk, sn.fallen, sn.nav_params())
    sup = Supervisor(nav, Rules.from_config(stack.cfg, stack.sensor_cfg), sigma=stack.sigma, lost=stack.lost, tof=stack.tof_range, vision_age=stack.vision_age)
    K = stack.rig.cam.K.K(); shape = (stack.rig.cam.K.h, stack.rig.cam.K.w); cid = stack.rig.cam.cams[0]
    contacts = ContactLog(sn); rows, legs, loc, frames, tof = [], [], [], [], []; seen: set = set(); n = 0
    up, ut = layer.update, layer.update_tof
    def update(t, z, K_, R, p, own=None):
        s_ = up(t, z, K_, R, p, own=own); seen.update(s_)
        if cache:
            frames.append(dict(t=t, depth=pack(z), R=R, p=p, enc=stack._enc.data[0].copy(), tof=list(tof), q=true_q(m, d, models), px=None)); tof.clear()
        return s_
    def update_tof(t, name, o, D, r):
        s_ = ut(t, name, o, D, r); seen.update(s_)
        if cache:
            tof.append((t, name, o, D, r.copy()))
        return s_
    layer.update, layer.update_tof = update, update_tof
    every = max(1, round(0.2 / w.policy_dt))
    def tick():
        nonlocal n
        for _ in range(w.substeps):
            w.step(); contacts.step(); stack.step()
        contacts.tick(); n += 1
        if n % every == 0:
            t = float(d.time); px = visible_px(m, d, models, K, shape, cid)
            rows.append((t, {k: (q, (s := layer.state(k, t)).q, s.sigma, s.conf, px.get(k, 0), k in seen) for k, q in true_q(m, d, models).items()})); seen.clear()
            x, y, a = sn.pose.pose(); ex, ey, ea = stack.pose()
            loc.append((t, math.hypot(ex - x, ey - y), abs((ea - a + math.pi) % (2 * math.pi) - math.pi), x, y))
            if cache and frames and frames[-1]["px"] is None:
                frames[-1]["px"] = px
    def look():
        t = d.time; wz = SPIN * (1 if rng.random() < 0.5 else -1); sn.walk(0.0, 0.0, wz)
        while d.time - t < 2 * math.pi / SPIN and not w.fallen:
            tick()
        sn.walk(0.0, 0.0, 0.0)
        for _ in range(10):
            tick()
    for _ in range(12):
        tick()
    look()
    for g in pts[1:]:
        if w.fallen or d.time > limit:
            break
        t0 = d.time; sup.set_goal(*g, None, t=d.time)
        while nav.status not in TERMINAL + STOPS and d.time - t0 < 45 and d.time < limit + 20:
            sup.update(d.time, w.policy_dt, w.cmd); tick()
        st = nav.status if nav.status in TERMINAL + STOPS else "timeout"; x, y, _ = sn.pose.pose()
        legs.append(dict(goal=list(g), status=st, reason=nav.reason, s=round(d.time - t0, 1), at=[round(x, 2), round(y, 2)], tof=round(min(stack.tof_range(), 9), 2)))
        nav.cancel(); look()
    stack.close(); sc = score(rows, kinds); L = np.array(loc)
    res = dict(route=route, seed=seed, robot=w.robot if isinstance(w.robot, str) else str(w.robot), doors=doors, legs=legs, fell=bool(w.fallen), sim_s=round(float(d.time), 1), wall_s=round(time.time() - wall0),
               est_err_cm=[round(100 * float(np.median(L[:, 1])), 1), round(100 * float(L[:, 1].max()), 1)], est_yaw_deg=round(math.degrees(L[:, 2].max()), 2), contacts=contacts.summary(),
               doors_s=round(stack.wall["doors_s"], 1), kinds=kinds, score=sc)
    out.mkdir(parents=True, exist_ok=True); pickle.dump(dict(res, rows=rows, loc=loc), open(out / f"{route}_{seed}.pkl", "wb"))
    if cache:
        frames[:] = [f for f in frames if f["px"] is not None]
        pickle.dump(dict(K=K, seqs=[dict(name=f"{route}_{seed}", frames=frames)]), open(WORK / "cache" / f"live_{route}_{seed}.pkl", "wb"))
    return res


def bad(detail, kinds, limit=200):
    """The in-view frames' worst sequences, one line per view that ended off target."""
    rows = [(e["end_err"] / TARGET[kinds[n]], nm, n, e) for nm, _, s in detail for n, v in s.items() for e in v["episodes"] if e["end_err"] > TARGET[kinds[n]]]
    for _, nm, n, e in sorted(rows, key=lambda r: -r[0])[:limit]:
        k = kinds[n]; u = (lambda v: f"{math.degrees(v):.0f} deg") if k == "hinge" else (lambda v: f"{100 * v:.0f} cm")
        print(f"  {nm:28s} {n:24s} true {u(e['q'])} end error {u(e['end_err'])}  view {e['dur']:.1f} s  max px {e['px']}  layer saw it {e['seen']}")


def main():
    THIS.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("synth"); p.add_argument("--seed", type=int, default=900); p.add_argument("--n", type=int, default=40); p.add_argument("--only", nargs="*")
    p = sub.add_parser("walks"); p.add_argument("names", nargs="*"); p.add_argument("--one"); p.add_argument("--jobs", type=int, default=3); p.add_argument("--parts", type=int, default=2); p.add_argument("--part", type=int, default=0); p.add_argument("--logs", default="logs/walks")
    p = sub.add_parser("fit"); p.add_argument("caches", nargs="+"); p.add_argument("--set", nargs="*", default=[]); p.add_argument("--bad", action="store_true"); p.add_argument("--jobs", type=int, default=5); p.add_argument("--join", action="store_true", help="the parts of a walk as one sequence"); p.add_argument("--wrong", action="store_true", help="start every belief at the wrong end")
    p = sub.add_parser("live"); p.add_argument("--seeds", type=int, nargs="+", default=[0]); p.add_argument("--routes", nargs="*", default=list(ROUTES)); p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="live"); p.add_argument("--cache", action="store_true"); p.add_argument("--one", action="store_true"); p.add_argument("--legs", type=int, default=9)
    p = sub.add_parser("report"); p.add_argument("--dir", default="live")
    a = ap.parse_args(); t0 = time.time()
    if a.cmd == "synth":
        print(synth(a.seed, a.n, a.only), f"{time.time() - t0:.0f} s")
    elif a.cmd == "walks":
        if a.one:
            print(walk(a.one, a.part, a.parts, a.logs), f"{time.time() - t0:.0f} s", flush=True); return
        run_jobs([[PY, __file__, "walks", "--one", n, "--part", str(i), "--parts", str(a.parts), "--logs", a.logs] for n in a.names or ("doorways", "fast_loop", "plain_walls", "slow_loop", "spin")
                  for i in range(a.parts)], a.jobs)
    elif a.cmd == "fit":
        prm = {k: float(v) for k, v in (x.split("=") for x in a.set if x)}; models_file(); a.caches = join_parts(a.caches) if a.join else a.caches
        with ProcessPoolExecutor(min(a.jobs, len(a.caches))) as ex:                       # a worker that dies raises here: no silent wait
            got = list(ex.map(fit, [[c] for c in a.caches], [prm] * len(a.caches), [a.wrong] * len(a.caches)))
        kinds = got[0][1]; det = [x for g in got for x in g[2]]; S = merge([x[2] for x in det])
        print(table(S, kinds))
        if a.bad:
            bad(det, kinds)


    elif a.cmd == "live":
        if a.one:
            r = live(a.routes[0], a.seeds[0], WORK / a.out, a.cache, legs_max=a.legs)
            print(f"{r['route']} seed {r['seed']}: legs {[g['status'] for g in r['legs']]} fell {r['fell']} sim {r['sim_s']} s wall {r['wall_s']} s estimate {r['est_err_cm']} cm", flush=True); return
        jobs = [(q, k) for k in a.seeds for q in a.routes if not (WORK / a.out / f"{q}_{k}.pkl").exists()]
        codes = run_jobs([[PY, __file__, "live", "--one", "--routes", q, "--seeds", str(k), "--out", a.out, "--legs", str(a.legs)] + ["--cache"] * a.cache for q, k in jobs], a.workers)
        lost = [j for j, c in zip(jobs, codes) if c != 0]
        print(f"{len(jobs) - len(lost)} of {len(jobs)} walks finished; lost: {lost or 'none'}; {time.time() - t0:.0f} s")
    elif a.cmd == "report":
        rs = [pickle.load(open(f, "rb")) for f in sorted((WORK / a.dir).glob("*.pkl"))]; kinds = rs[0]["kinds"]
        det = [(f"{r['route']}_{r['seed']}", r["rows"], score(r["rows"], kinds)) for r in rs]
        print(table(merge([x[2] for x in det]), kinds)); bad(det, kinds)
        for r in rs:
            print(f"{r['route']}_{r['seed']}: {[(g['status'], g['reason'], g['at']) for g in r['legs']]} fell {r['fell']} estimate median/max {r['est_err_cm']} cm, {r['est_yaw_deg']} deg; contacts {r['contacts'].get('ticks')}")


def run_jobs(cmds, jobs: int, timeout: float = 1800.0) -> list:
    """Commands in up to `jobs` processes at once. A process that dies or hangs is reported and the rest goes on: nothing here can wait forever.
    Returns the exit codes (None: killed at the timeout)."""
    todo = list(enumerate(cmds)); run = {}; codes = [None] * len(cmds)
    while todo or run:
        while todo and len(run) < jobs:
            i, c = todo.pop(0); run[i] = (subprocess.Popen(c, cwd=ROOT), time.time())
        time.sleep(0.5)
        for i, (p, t) in list(run.items()):
            if p.poll() is not None:
                codes[i] = p.returncode; del run[i]
                if p.returncode:
                    print(f"DIED (exit {p.returncode}): {' '.join(map(str, cmds[i][2:]))}", flush=True)
            elif time.time() - t > timeout:
                p.kill(); del run[i]; print(f"KILLED after {timeout:.0f} s: {' '.join(map(str, cmds[i][2:]))}", flush=True)
    return codes


if __name__ == "__main__":
    main()
