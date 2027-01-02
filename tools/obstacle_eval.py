"""Live obstacle map and changes layer (SPEC_CHANGING_HOME 5d): phantoms in the unchanged house, and the detection rate of boxes.

    .venv/Scripts/python.exe tools/obstacle_eval.py phantom work/changing_5c/cache/walk_*.pkl [--set k=v ...] [--jobs 5] [--where]
    .venv/Scripts/python.exe tools/obstacle_eval.py boxes --seed 0 [--n 5]            # posed views of boxes in every room -> work/changing_5d/boxes_<seed>.pkl
    .venv/Scripts/python.exe tools/obstacle_eval.py detect work/changing_5d/boxes_0.pkl [--set k=v]

phantom reads the frame caches of tools/door_eval.py (depth, ToF, the replayed estimate). Nothing was added to the house in those runs, so every occupied
cell is false, except the true leaf of a door the door layer has not caught up with, which is counted apart. A phantom blocks if the robot, whose
centre later passed within its full radius of the cell, would have been stopped by it. "On the way" also counts cells that had gone up to 5 s before the
robot came there: they would not stop it, but could make a planner go round.
"""
import argparse, math, os, pickle, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from sim.house import HOUSE  # noqa: E402
WORK = ROOT / "work/changing_5d"


def house() -> dict:
    """What the layers need from the scene, saved once (delete work/changing_5d/house.pkl when the scene or door_models change)."""
    f = WORK / "house.pkl"
    if not f.exists():
        from door_eval import world
        from sim.estimated import nav_config, reference_map
        _, m, d, w, sn = world(); f.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(models=sn.door_layer.models, static=reference_map(nav_config()).P.astype(np.float32), fixed=sn.door_layer.extra_static, spec=sn.map.spec,
                         floor_h=sn.map.floor_h, height=sn.map.band[1], r_full=sn.robot.footprint.r_full, occ=sn.map.static_occ), open(f, "wb"))
    return pickle.load(open(f, "rb"))


def layers(H, prm):
    from perception.doors import DoorLayer
    from perception.obstacles import ObstacleLayer, ObstacleParams
    static = np.concatenate([H["static"], H["fixed"]]); D = DoorLayer(H["models"], static); O = ObstacleLayer(H["spec"], H["floor_h"], H["height"], D, ObstacleParams(**prm))
    O.set_static(static)
    return D, O


def play(sq, K, D, O, robot, each=None):
    """Feed one sequence to both layers, as sim/estimated.py does."""
    ms = []
    for fr in sq["frames"]:
        z = cv2.imdecode(np.frombuffer(fr["depth"], np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000; R, p = fr["R"], fr["p"]
        own = None if fr["enc"] is None else (lambda P, e=fr["enc"]: robot.own_points(robot.encoder_names, e, P))
        ownw = None if own is None else (lambda P: own((P - p) @ R))
        for t, name, o, dr, r in fr["tof"]:
            D.update_tof(t, name, o, dr, r); r = np.array(r, float)
            if ownw is not None and np.isfinite(r).any():
                ok = np.flatnonzero(np.isfinite(r)); r[ok[ownw(o + dr[ok] * r[ok, None])]] = np.nan
            O.update_tof(t, name, o, dr, r)
        D.update(fr["t"], z, K, R, p, own=own); w0 = time.perf_counter(); O.update(fr["t"], z, K, R, p, own=ownw); ms.append(1000 * (time.perf_counter() - w0))
        if each:
            each(fr)
    return ms


def phantom(f, prm):
    from door_eval import load_frames
    from sim.estimated import robot_model
    H = house(); D, O = layers(H, prm); robot = robot_model(); C = load_frames(f); out = []
    M = {x.name: x for x in H["models"]}; r_full = H["r_full"]
    for sq in C["seqs"]:
        D.reset(); O.reset(); T = []; first = {}; ahead = []
        for n, q in sq["frames"][0]["q"].items():
            D.tell(n, q) if prm.get("_told") else None
        def each(fr):
            occ = O.occupied(); c = np.argwhere(occ); P = O._points(c) if len(c) else np.zeros((0, 3)); door = np.zeros(len(c), bool)
            for n, q in fr["q"].items():                   # the true leaf of a tracked door is really there
                x = M[n]; ce, r, h = x.whole; R, t = x.pose(q); Y = (P - t) @ R
                for b in range(len(h)):
                    door |= np.all(np.abs((Y - ce[b]) @ r[b]) <= h[b] + 0.08, 1)
            for (iy, ix), dd in zip(c, door):
                first.setdefault((int(iy), int(ix)), [fr["t"], fr["t"], bool(dd), 0.0])[1] = fr["t"]
            T.append((fr["t"], fr["p"][:2], int((~door).sum()), int(door.sum()), len(O.changes)))
        ms = play(sq, C["K"], D, O, robot, each)
        XY = np.array([a[1] for a in T]); tt = np.array([a[0] for a in T]); block = []
        for (iy, ix), (a, b, dd, _) in first.items():
            x, y = H["spec"].centre_of(iy, ix); later = (tt > a + 1.0) & (tt <= b + 0.2)        # while it stood on the map, the robot walked over it
            if not dd and later.any() and np.hypot(*(XY[later] - [x, y]).T).min() < r_full:
                block.append((iy, ix))
            soon = (tt > a) & (tt <= b + 5.0)                   # it was gone before the robot came, but stood on its way in the 5 s before
            if not dd and soon.any() and np.hypot(*(XY[soon] - [x, y]).T).min() < r_full:
                ahead.append((iy, ix))
        ch = [(c.id, round(c.centre[0], 2), round(c.centre[1], 2), c.cells, round(c.top, 2), round(c.t_first, 1)) for c in O.changes.values()]
        ph = [k for k, v in first.items() if not v[2]]
        out.append(dict(name=sq["name"], frames=len(T), mean=np.mean([a[2] for a in T]), max=max(a[2] for a in T), door=np.mean([a[3] for a in T]), cells=len(ph), block=len(block), ahead=len(ahead), aheadc=ahead,
                        blocked=block, changes=ch, max_changes=max(a[4] for a in T), ms=ms, first=first))
    return out


# ---- boxes in every room ---------------------------------------------------------------------------------------------------------------
SIZES = (0.10, 0.15, 0.20, 0.40)
N_IN, N_OUT = 26, 10            # frames with the box (approaching, then standing), then without it


def boxes(room: str, seed: int, n: int) -> Path:
    """n views per size in one room, no physics: the robot comes from up to 2.6 m to about 0.9 m of a cube standing on free floor, stands, then the cube is
    taken away. Real stereo rendering; constant pose error per view (1 cm and 0.3 deg, 1 sigma: 5c's live walks had 0.7 cm)."""
    import mujoco
    import nav_eval as NE
    from door_eval import pack
    from robot.walker import Walker
    from sensors.camera import StereoCamera
    from sensors.config import SensorConfig
    from sensors.depth import StereoDepth
    from sensors.raycast import cast
    from sensors.tof import ToF, zone_dirs
    from sim.estimated import SCENE
    from sim.nav_bridge import SceneNav
    from sim.scene import reset_scene
    ms = mujoco.MjSpec.from_file(str(SCENE)); b = ms.worldbody.add_body(name="obstacle", mocap=True, pos=[0.0, 0.0, -5.0])
    b.add_geom(name="obstacle_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], rgba=[0.55, 0.45, 0.35, 1.0], group=1)
    m = ms.compile(); d = mujoco.MjData(m); w = Walker(m, d); sn = SceneNav(m, d, w, new_bodies=("obstacle",)); g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_box")
    rng = np.random.default_rng([seed, sorted(NE.ROOMS).index(room)]); cfg = SensorConfig(); cam = StereoCamera(m, cfg, rng, mode="active"); st = StereoDepth(cfg, cam.K, cam.baseline)
    tofs = [ToF(m, cfg, mt["name"], rng) for mt in cfg.section("tof")["mounts"]]; zd = zone_dirs(cfg); cid = cam.cams[0]
    w.reset(); w.stop(); w.run(1.0); stand = d.qpos.copy(); reset_scene(m, d); hq = d.qpos.copy(); a = w.bq; hq[a:a + 7] = stand[a:a + 7]
    for j in range(m.njnt):
        if m.body_rootid[m.jnt_bodyid[j]] == sn.robot.root and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            hq[m.jnt_qposadr[j]] = stand[m.jnt_qposadr[j]]
    from sim.estimated import robot_model
    enc = np.array([hq[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)]] for nm in robot_model().encoder_names])
    from nav.costmap import distance_field
    _, cm = sn.map.current(); sp = sn.map.spec; free = ~sn.map.static_occ & ~(sn.map.current()[1].classes() == 1); dist = distance_field(~free, sp.res, 1.0); C = np.array(NE.ROOMS[room]); seqs = []
    for size in SIZES:
        got = tries = 0
        while got < n and tries < 4000:
            tries += 1; X = C + rng.uniform(-1.3, 1.3, 2); iy, ix = sp.cell_of(*X)
            if not sp.inside(iy, ix) or dist[iy, ix] < size * 0.72 + 0.03:
                continue
            th = rng.uniform(-math.pi, math.pi); u = np.array([math.cos(th), math.sin(th)]); near = 0.75 + size / 2; r = near
            while r < 2.6:                                       # how far back the robot can stand in the clear
                jy, jx = sp.cell_of(*(X - (r + 0.1) * u))
                if not sp.inside(jy, jx) or dist[jy, jx] < 0.25:
                    break
                r += 0.1
            jy, jx = sp.cell_of(*(X - near * u))
            if r < near + 0.3 or dist[jy, jx] < 0.25:
                continue
            fl = float(sn.map.floor_h[iy, ix]); m.geom_size[g] = size / 2; m.geom_rbound[g] = size / 2 * math.sqrt(3); m.geom_aabb[g][3:] = size / 2; yb = rng.uniform(0, math.pi)
            off = rng.normal(0, 0.01, 2); dy = rng.normal(0, math.radians(0.3)); Rz = np.array([[math.cos(dy), -math.sin(dy), 0], [math.sin(dy), math.cos(dy), 0], [0, 0, 1]]); fr = []
            bias = rng.uniform(-0.35, 0.35)                     # the box is not in the middle of the picture
            for i in range(N_IN + N_OUT):
                box = i < N_IN; d.mocap_pos[0] = [*X, fl + size / 2] if box else [0, 0, -5]; d.mocap_quat[0] = [math.cos(yb / 2), 0, 0, math.sin(yb / 2)]
                q = r - min(i / 18, 1.0) * (r - near); P = X - q * u; jy, jx = sp.cell_of(*P); yaw = th + bias + 0.05 * math.sin(i)
                d.qpos[:] = hq; bx, by = sn.base_pose_for(*P, yaw); d.qpos[a:a + 2] = bx, by; d.qpos[a + 2] = stand[a + 2] + float(sn.map.floor_h[jy, jx])
                d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]; mujoco.mj_forward(m, d)
                f = cam.measure(m, d, 0.2 * i); z = st.compute(f.left, f.right); R = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1, -1]); p = d.cam_xpos[cid].copy(); O = np.array([*P, 0])
                shift = lambda v: O + Rz @ (v - O) + [*off, 0]
                tf = [(0.2 * i, s.name, shift(d.site_xpos[s.sid]), zd @ (Rz @ d.site_xmat[s.sid].reshape(3, 3)).T, s.measure(m, d, 0.2 * i).ravel()) for s in tofs]
                px = 0                                            # box pixels truly visible at 0.3-3 m, right of the strip stereo has no depth in
                if box:
                    vv, uu = np.mgrid[2:cam.K.h:6, 128:cam.K.w:6]; D = np.stack([(uu.ravel() - cam.K.K()[0, 2]) / cam.K.K()[0, 0], (vv.ravel() - cam.K.K()[1, 2]) / cam.K.K()[1, 1], np.ones(uu.size)], 1)
                    L = np.linalg.norm(D, axis=1); ds, gid, _ = cast(m, d, p, D @ R.T / L[:, None], int(m.cam_bodyid[cid]), cutoff=5.0); px = int(((gid == g) & (ds / L < 3.0)).sum()) * 36
                fr.append(dict(t=0.2 * i, depth=pack(z), R=Rz @ R, p=shift(p), enc=enc, tof=tf, q={}, px=px, box=box, dist=float(q)))
            seqs.append(dict(name=f"{room}_{size:.2f}_{got}", room=room, size=size, xy=X, yaw=yb, frames=fr)); got += 1
        if got < n:
            print(f"{room} {size}: only {got} of {n} places found", flush=True)
    out = WORK / f"boxes_{seed}" / f"{room}.pkl"; out.parent.mkdir(parents=True, exist_ok=True); pickle.dump(dict(K=cam.K.K(), seqs=seqs), open(out, "wb")); return out


def detect(f, prm):
    """Per view: seen (some frame has the box visible), first frame it was on the live map, its distance then, whether it became a change, and
    whether both are gone after it was taken away. On the map: an occupied cell within 10 cm of the cube's footprint."""
    from sim.estimated import robot_model
    robot = robot_model(); H = house(); D, O = layers(H, prm); C = pickle.load(open(f, "rb")); out = []; sp = H["spec"]; cy, cx = np.mgrid[0:sp.shape[0], 0:sp.shape[1]]; gx, gy = sp.centre_of(cy, cx)
    for sq in C["seqs"]:
        D.reset(); O.reset(); c, s = math.cos(sq["yaw"]), math.sin(sq["yaw"]); dx, dy = gx - sq["xy"][0], gy - sq["xy"][1]; h = sq["size"] / 2
        near = np.maximum(np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)) <= h + 0.10; e = dict(room=sq["room"], size=sq["size"], t_vis=None, t_det=None, dist=None, change=False, other=0, d_vis=None)
        def each(fr):
            occ = O.occupied()
            if fr["box"]:
                if fr["px"] >= 150 and e["t_vis"] is None:
                    e["t_vis"] = fr["t"]; e["d_vis"] = fr["dist"]
                if e["t_det"] is None and (occ & near).any():
                    e["t_det"] = fr["t"]; e["dist"] = fr["dist"]
                e["change"] = bool(((O.cid > 0) & near).any()); e["cells"] = int((occ & near).sum()); e["other"] = max(e["other"], int((occ & ~near).sum()))
            else:
                e["left"] = int((occ & near).sum())
        play(sq, C["K"], D, O, robot, each); out.append(e)
    return out


def group(cells, spec, join=4):
    """Cells -> [(x, y, n)] of clusters."""
    g = np.zeros(spec.shape, np.uint8); i = tuple(np.array(cells).T); g[i] = 1; n, lab = cv2.connectedComponents(cv2.dilate(g, np.ones((join, join), np.uint8)))
    l = lab[i]; A = np.array(cells); out = []
    for k in np.unique(l):
        c = A[l == k]; x, y = spec.centre_of(c[:, 0], c[:, 1]); out.append((round(float(x.mean()), 2), round(float(y.mean()), 2), len(c)))
    return sorted(out, key=lambda e: -e[2])


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("phantom"); p.add_argument("caches", nargs="+"); p.add_argument("--set", nargs="*", default=[]); p.add_argument("--jobs", type=int, default=5); p.add_argument("--where", action="store_true")
    p = sub.add_parser("boxes"); p.add_argument("--seed", type=int, default=0); p.add_argument("--n", type=int, default=5); p.add_argument("--room"); p.add_argument("--jobs", type=int, default=2)
    p = sub.add_parser("detect"); p.add_argument("caches", nargs="+"); p.add_argument("--set", nargs="*", default=[]); p.add_argument("--jobs", type=int, default=5); p.add_argument("--short", action="store_true")
    a = ap.parse_args()
    if a.cmd == "boxes":
        if a.room:
            print(boxes(a.room, a.seed, a.n), flush=True); return
        import nav_eval as NE
        from door_eval import PY, run_jobs
        todo = [r for r in sorted(NE.ROOMS) if not (WORK / f"boxes_{a.seed}" / f"{r}.pkl").exists()]
        codes = run_jobs([[PY, __file__, "boxes", "--room", r, "--seed", str(a.seed), "--n", str(a.n)] for r in todo], a.jobs); print("lost:", [r for r, c in zip(todo, codes) if c] or "none"); return
    if a.cmd == "detect":
        house(); prm = {k: (int(v) if v.isdigit() else float(v)) for k, v in (x.split("=") for x in a.set)}
        with ProcessPoolExecutor(min(a.jobs, len(a.caches))) as ex:
            E = [e for g in ex.map(detect, a.caches, [prm] * len(a.caches)) for e in g if e["t_vis"] is not None]
        rooms = sorted({e["room"] for e in E}); f = lambda v: f"{sum(e['t_det'] is not None for e in v)}/{len(v)}" if v else "-"
        if not a.short:
            print("| room | " + " | ".join(f"{100 * s:.0f} cm" for s in SIZES) + " |\n|---|" + "---|" * len(SIZES))
            for r in rooms:
                print(f"| {r} | " + " | ".join(f([e for e in E if e["room"] == r and e["size"] == s]) for s in SIZES) + " |")
        for nm, fn in (("detected", f), ("became a change", lambda v: f"{sum(e['change'] for e in v)}/{len(v)}"), ("gone after removal", lambda v: f"{sum(e['left'] == 0 for e in v)}/{len(v)}"),
                       ("first on the map at, median m", lambda v: "%.2f" % np.median([e["dist"] for e in v if e["dist"] is not None] or [np.nan])),
                       ("s after coming into view, median / 90%", lambda v: "%.1f / %.1f" % tuple(np.percentile([e["t_det"] - e["t_vis"] for e in v if e["t_det"] is not None] or [np.nan], [50, 90]))),
                       ("false cells elsewhere, mean of the worst frame", lambda v: "%.1f" % np.mean([e["other"] for e in v]))):
            print(f"| **{nm}** | " + " | ".join(fn([e for e in E if e["size"] == s]) for s in SIZES) + " |")
        return
    if a.cmd == "phantom":
        from door_eval import join_parts
        a.caches = join_parts(a.caches); H = house(); prm = {k: (int(v) if v.isdigit() else float(v)) for k, v in (x.split("=") for x in a.set)}
        with ProcessPoolExecutor(min(a.jobs, len(a.caches))) as ex:
            res = [r for g in ex.map(phantom, a.caches, [prm] * len(a.caches)) for r in g]
        print("| walk | frames | phantom cells, mean | max | leaf cells, mean | cells ever | blocking cells | on the way up to 5 s before | changes at the end | most | ms/frame |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for r in res:
            print(f"| {r['name']} | {r['frames']} | {r['mean']:.1f} | {r['max']} | {r['door']:.1f} | {r['cells']} | {r['block']} | {r['ahead']} | {len(r['changes'])} | {r['max_changes']} | {np.median(r['ms']):.0f} |")
            if a.where:
                print("   changes (id, x, y, cells, top, t):", r["changes"])
                if r["blocked"]:
                    print("   blocking:", group(r["blocked"], H["spec"])[:8])
                if r["aheadc"]:
                    print("   on the way:", group(r["aheadc"], H["spec"])[:8])
                ph = [k for k, v in r["first"].items() if not v[2]]
                if ph:
                    print("   phantoms:", group(ph, H["spec"])[:10])


if __name__ == "__main__":
    main()
