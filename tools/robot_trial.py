"""Two robots, the same bench tests (SPEC_CHANGING_HOME 5b): every entry of config/robot.yaml through identical code, commands,
floors and seeds.

    .venv/Scripts/python.exe tools/robot_trial.py [width envelope clamp response walk60 sills] [--robots humanoid legs_tucked] [--workers 6]

  width     widest extent, collision geoms and visual meshes: standing, 8 s straight at 0.4 m/s, 10 s turning on the spot each way.
            Height band and definition as tools/doorway_widths.py (Phase 2: 0.644 m), but measured across the heading
  envelope  315 constant commands (docs/envelope_sweep.csv's grid), 12 s each, straight into the policy: no clamp, ramp or kick
  clamp     the 26 corner, edge and face mixes of the walker's clamp (+-0.4, +-0.3, +-1.2), 20 s each, also straight into the policy
  response  what navigation commands really give, through walk() from a 1.5 s stand: speed, turn rate, drift
  walk60    tools/bhl/walk_test.py, 60 s of random commands, seeds 0-9, without and with the sensor masses
  sills     tools/floor_walk.py's crossings and its approach-distance sweep, no recordings
The navigation runs are tools/nav_eval.py with ROBOT=<name>. Output: work/changing_5b/bench/<test>.json (merged by robot).
"""
from __future__ import annotations

import argparse, itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "tools/bhl"):
    sys.path.insert(0, str(p))
from robot.walker import CMD_LIMIT, Walker          # noqa: E402

OUT = ROOT / "work/changing_5b/bench"
BARE = ROOT / "work/bhl_run/source/berkeley_humanoid_lite_assets/data/mjcf/bhl_scene.xml"
SENSORS = ROOT / "model/scene_bhl_sensors_flat.xml"
VX, VY, WZ = [-1, -.75, -.5, -.25, 0, .25, .5, .75, 1], [-.5, -.25, 0, .25, .5], [-1.5, -1, -.5, 0, .5, 1, 1.5]      # envelope_sweep.py's
TESTS = ("width", "envelope", "clamp", "response", "walk60", "sills")


class RawWalker(Walker):
    """Constant command straight into the policy, as upstream's own loop gives it."""
    raw = np.zeros(3)

    def _policy_tick(self):
        self._update_fallen()
        if not self.fallen:
            self._act(self.raw)


_M: dict = {}


def flat(cls, robot, scene=BARE):
    for k in range(6):                       # Windows: several workers opening the same mesh files at once sometimes get "error opening file"
        try:
            m = _M.get(scene) or _M.setdefault(scene, mujoco.MjModel.from_xml_path(str(scene))); break
        except (ValueError, OSError):
            if k == 5:
                raise
            time.sleep(0.5 + 0.5 * k)
    m.opt.timestep = 0.0005; d = mujoco.MjData(m)
    return cls(m, d, robot=robot, spawn_pos=[0, 0, 0], spawn_yaw=0.0)


def self_touch(w) -> bool:
    """An arm touching another part of the robot."""
    m, d = w.m, w.d; root = m.body_rootid[w.torso]
    arm = lambda b: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "").startswith("arm")
    pairs = m.geom_bodyid[d.contact.geom] if d.ncon else ()
    return any(m.body_rootid[x] == root and m.body_rootid[y] == root and (arm(x) or arm(y)) for x, y in pairs)


def constant(robot, cmd, secs):
    w = flat(RawWalker, robot); w.raw = np.array(cmd, np.float32); v = []; touch = 0; tilt = 0.0
    for k in range(int(secs / w.policy_dt)):
        w.run(w.policy_dt); s = w.state(); touch += self_touch(w); tilt = max(tilt, s.tilt_deg)
        w._update_fallen()
        if w.fallen:
            return dict(cmd=list(cmd), ok=False, t=round(k * w.policy_dt, 2), touch=touch)
        if k * w.policy_dt > secs / 2:
            v.append([*s.vel_body[:2], s.ang_vel_body[2]])
    return dict(cmd=list(cmd), ok=True, t=-1, v=np.mean(v, 0).round(3).tolist(), touch=touch, tilt=round(tilt, 1))


def response(robot, cmd):
    w = flat(Walker, robot); w.run(1.5); w.walk(*cmd); w.run(3.0)
    s0 = w.state(); yaw = [s0.yaw]; p = [s0.pos[:2]]; t0 = s0.time
    while w.d.time - t0 < 6.0:
        w.run(w.policy_dt); s = w.state(); yaw.append(s.yaw); p.append(s.pos[:2])
    yaw = np.unwrap(yaw); p = np.array(p); T = w.d.time - t0
    fwd = np.array([math.cos(np.mean(yaw)), math.sin(np.mean(yaw))]); go = (p[-1] - p[0]) / T
    out = dict(cmd=list(cmd), fell=bool(w.fallen), turn=round(float(yaw[-1] - yaw[0]) / T, 3), roam=round(float(np.hypot(*(p - p[0]).T).max()), 3))
    if cmd[2] == 0:
        out.update(fwd=round(float(go @ fwd), 3), left=round(float(go @ [-fwd[1], fwd[0]]), 3))
    return out


def width(robot):
    import doorway_widths as DW
    w = flat(Walker, robot); m, d = w.m, w.d; root = m.body_rootid[w.torso]
    mine = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root]
    coll = [g for g in mine if m.geom_contype[g] or m.geom_conaffinity[g]]
    mesh = [g for g in mine if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    D = np.random.default_rng(0).normal(size=(200, 3)); V = {}
    for g in mesh:                                          # the outermost vertices in 200 directions are enough for an extent
        i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        V[g] = v[np.unique((v @ D.T).argmax(0))]

    def pts():
        return dict(coll=np.concatenate([DW.geom_points(m, d, g) for g in coll]),
                    mesh=np.concatenate([d.geom_xpos[g] + V[g] @ d.geom_xmat[g].reshape(3, 3).T for g in mesh]))

    def lateral(P):                                         # across the heading, about the torso, 0.15-0.95 m
        y = w.state().yaw; q = P[(P[:, 2] >= .15) & (P[:, 2] < .95), :2] - d.xpos[w.torso][:2]
        return -math.sin(y) * q[:, 0] + math.cos(y) * q[:, 1]
    out = {}; touch = 0; w.run(1.5)
    for k, P in pts().items():
        out[f"stand_{k}"] = round(float(np.ptp(lateral(P))), 3)
        out[f"stand_{k}_ahead_of_torso"] = round(float(P[:, 0].max() - d.xpos[w.torso][0]), 3)
    w.walk(float(CMD_LIMIT[0]), 0, 0); t1 = d.time + 8.0; t_skip = d.time + 1.5
    acc = dict(coll=[9., -9.], mesh=[9., -9.]); path = []
    while d.time < t1:
        w.run(w.policy_dt); touch += self_touch(w)
        if d.time < t_skip:
            continue
        for k, P in pts().items():
            y = lateral(P); acc[k] = [min(acc[k][0], y.min()), max(acc[k][1], y.max())]
        path.append(d.xpos[w.torso][:2].copy())
    path = np.array(path); u = path[-1] - path[0]; u /= np.hypot(*u); ty = (path - path[0]) @ [-u[1], u[0]]
    n = int(round(1 / w.policy_dt)); sm = np.convolve(ty, np.ones(n) / n, "valid")
    sway = float(np.abs(ty[n // 2:n // 2 + len(sm)] - sm).max()); out["sway"] = round(sway, 3)
    for k, (a, b) in acc.items():
        out[f"walk_{k}"] = round(float(b - a), 3); out[f"walk_need_{k}"] = round(float(2 * (max(-a, b) + sway)), 3)
    out["fell"] = bool(w.fallen)
    for sg, side in ((1, "left"), (-1, "right")):
        w.reset(); w.run(1.5); c0 = d.xpos[w.torso][:2].copy(); t1 = d.time + 10.0; w.walk(0, 0, 0.8 * sg)
        W = dict(coll=0., mesh=0.); R = dict(W); S = dict(W); yaw = [w.state().yaw]; roam = 0.
        while d.time < t1:
            w.run(w.policy_dt); touch += self_touch(w); yaw.append(w.state().yaw)
            c = d.xpos[w.torso][:2]; roam = max(roam, float(np.hypot(*(c - c0))))
            for k, P in pts().items():
                R[k] = max(R[k], float(np.hypot(*(P[:, :2] - c).T).max())); S[k] = max(S[k], float(np.hypot(*(P[:, :2] - c0).T).max()))
                W[k] = max(W[k], float(np.ptp(lateral(P))))
        yaw = np.unwrap(yaw); out["fell"] |= bool(w.fallen)
        out[f"turn_{side}"] = dict(width=round(W["coll"], 3), width_mesh=round(W["mesh"], 3), radius=round(R["coll"], 3), radius_mesh=round(R["mesh"], 3),
                                   swept_radius=round(S["coll"], 3), roam=round(roam, 3), turned_deg=round(float(np.degrees(yaw[-1] - yaw[0]))))
    out["arm_touches_body_ticks"] = touch
    return out


def walk60(robot, seed, body):
    import walk_test
    r = walk_test.run(seed, scene=BARE if body == "bare" else SENSORS, robot=robot)
    return dict(body=body, **{k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def sill(robot, kind, case):
    import floor_walk as FW
    os.environ["ROBOT"] = robot; FW.OUT = OUT / f"sills_{robot}"; FW.OUT.mkdir(parents=True, exist_ok=True)
    r = FW.run_case(case, kind, record=False)
    return {k: r[k] for k in ("name", "kind", "result", "why", "max_tilt_deg", "min_torso_height_m", "body_contacts", "contact_pairs", "sim_s")}


def jobs(test):
    if test == "width":
        return [(width, ())]
    if test == "envelope":
        return [(constant, (c, 12.0)) for c in itertools.product(VX, VY, WZ)]
    if test == "clamp":
        return [(constant, (c, 20.0)) for c in itertools.product(*[(-float(v), 0.0, float(v)) for v in CMD_LIMIT]) if any(c)]
    if test == "response":
        C = [(v, 0, 0) for v in (-.3, .2, .25, .3, .35, .4)] + [(0, s * .3, 0) for s in (1, -1)] + [(0, 0, s * t) for t in (.5, .6, .7, .8, 1., 1.2) for s in (1, -1)]
        return [(response, (c,)) for c in C]
    if test == "walk60":
        return [(walk60, (s, b)) for b in ("bare", "sensors") for s in range(10)]
    import floor_walk as FW, floor_walk_sweep as FS
    return [(sill, ("apartment", c)) for c in FW.APARTMENT] + [(sill, ("bench", c)) for c in FW.BENCH + FS.cases()]


def _go(j):
    f, robot, args = j
    for k in range(6):
        try:
            return f(robot, *args)
        except Exception as e:               # the same for the tools that load their own scene, and for the ONNX file
            if k == 5 or not any(t in str(e) for t in ("opening file", "is empty", "Load model")):
                raise
            time.sleep(0.5 + 0.5 * k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*"); ap.add_argument("--robots", nargs="*", default=["humanoid", "legs_tucked"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    J = [(t, r, f, x) for t in (a.tests or TESTS) for r in a.robots for f, x in jobs(t)]
    print(f"{len(J)} runs on {a.workers} workers", flush=True); t0 = time.perf_counter(); res = {}
    with mp.get_context("spawn").Pool(min(a.workers, len(J))) as pool:
        for (t, r, _, _), x in zip(J, pool.imap(_go, [(f, r, x) for _, r, f, x in J], chunksize=1)):
            res.setdefault(t, {}).setdefault(r, []).append(x)
    for t, by in res.items():
        f = OUT / f"{t}.json"; old = json.loads(f.read_text()) if f.exists() else {}
        old.update(by); f.write_text(json.dumps(old, indent=1))
        for r, xs in by.items():
            print(f"== {t} {r}", report(t, xs), sep="\n", flush=True)
    print(f"{time.perf_counter() - t0:.0f} s")


def box(xs):
    """The largest box |vx| <= a, |vy| <= b, |wz| <= c in which every command of the grid survives (largest a*b*c)."""
    best = (0,)
    for a, b, c in itertools.product(*[sorted({abs(v) for v in V}) for V in (VX, VY, WZ)]):
        if all(x["ok"] for x in xs if abs(x["cmd"][0]) <= a and abs(x["cmd"][1]) <= b and abs(x["cmd"][2]) <= c):
            best = max(best, (a * b * c, a, b, c))
    return best[1:]


def report(t, xs) -> str:
    if t == "width":
        return json.dumps(xs[0], indent=1)
    if t in ("envelope", "clamp"):
        s = f"{sum(x['ok'] for x in xs)}/{len(xs)} survive; arm touching the body in {sum(x['touch'] > 0 for x in xs)} runs"
        if t == "clamp":
            return s + f"; falls {[x['cmd'] for x in xs if not x['ok']]}"
        for i, (n, V) in enumerate((("vx", VX), ("vy", VY), ("wz", WZ))):
            s += f"\n  survive by {n}: " + "  ".join(f"{v}: {sum(x['ok'] for x in xs if x['cmd'][i] == v)}/{sum(x['cmd'][i] == v for x in xs)}" for v in V)
        return s + f"\n  largest safe box {box(xs)}"
    if t == "response":
        return "\n".join(str(x) for x in xs)
    if t == "walk60":
        L = []
        for b in ("bare", "sensors"):
            ys = [x for x in xs if x["body"] == b]
            L.append(f"{b}: falls {sum(x['fell'] for x in ys)}/{len(ys)}, max tilt {max(x['max_tilt'] for x in ys):.1f} deg "
                     f"(median {np.median([x['max_tilt'] for x in ys]):.1f}), min height {min(x['min_height'] for x in ys):.3f}")
            L += [f"  FELL seed {x['seed']} at {x['t']:.1f} s, cmd {x['cmd']}" for x in ys if x["fell"]]
        return "\n".join(L)
    return "\n".join(f"{x['result']} {x['name']:36s} {x['why']:12s} tilt {x['max_tilt_deg']} {x['contact_pairs']}" for x in xs)


if __name__ == "__main__":
    main()
