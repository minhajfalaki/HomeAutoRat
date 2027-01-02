"""Runs the cases of tools/scenarios.py live on the estimated pose and scores them (SPEC_CHANGING_HOME 5f).

    .venv/Scripts/python.exe tools/scenario_eval.py run CASES.json --out DIR --noise-seed 30 [--repeats 1] [--workers 0] [--only NAME ...] [--final]
    .venv/Scripts/python.exe tools/scenario_eval.py report DIR [--base DIR]             # tables from what is finished, at any time

The run itself is tools/nav_eval.py's (robot, estimate, recovery, contacts, flight recorder, dead workers). Added here: the changes and events of a case, scripted with the true state,
and the measures of the spec. The robot is told nothing. Every finished run is one line in DIR/results.jsonl; started again with the same command, only what is missing is run.
--workers 0: as many as fit in the free memory now (at most 3). A flight recording is kept for a failed run only,
and every failed run gets a picture sheet and perhaps a video in DIR/pictures (tools/failure_pictures.py).

Pass: reachable  arrived within 0.5 m, no fall, no counted contact, no new thing touched, no door moved more than 5 deg (3 cm) but by a deliberate push
      blocked    'blocked' within 30 s of the first trouble and naming what is in the way; if that is then taken away, it goes on and arrives; none of the contacts above
Phantom stop: the robot stopped although no changed thing was within 1 m of it (true state), and for no other true cause: "no route" while there truly is none, or "something
close ahead" with a wall or furniture of the house truly within 0.6 m ahead. The last are counted apart, as stops at the house.
Chain memory, at the end of each task: a thing the camera had really seen for 1 s or more must be on the changes layer; a place that something left, and that the camera has
since looked at for 1 s, must be off it. What it had no chance to see is counted apart.
"""
from __future__ import annotations

import argparse, ctypes, json, math, os, sys, time, zlib
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import nav_eval as NE
import scenarios as SC
from failure_pictures import index
from sim.estimated import SCENE
from sim.house import HOUSE

DOOR_DEG, DOOR_M, SEEN_S, NEAR_M = 5.0, 0.03, 1.0, 0.10
RUN_GB, SPARE_GB = 2.1, 1.0      # peak memory of a worker (measured, precompiled scene), and what is left for everything else


def free_gb() -> float:
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tot", "free", "a", "b", "c", "d", "e")]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free / 2 ** 30


class Script:
    """Sets a case up, plays its event, watches. All of it on the true state."""

    def __init__(self, W: dict, case: dict):
        self.W, self.c, self.T = W, case, W.setdefault("truth", None) or SC.Truth(W); W["truth"] = self.T; self.m, self.d, self.sn = W["m"], W["d"], W["sn"]
        self.place = dict(case.get("place") or {}); self.e = dict(case.get("event") or {}); self.log = []; self.fired = None; self.leg = 0; self.goal = None
        self.stops = []; self.states = []; self.blocked = None; self.n_log = 0; self.xy0 = None; self.t0 = None; self.mem = {}; self.memory = []; self.t_see = -9.0
        geoms = {g for n in self.moved() for g in self.T.geoms[n]}                  # what stands elsewhere than in the house model is a new obstacle, not house
        sn = self.sn; W.setdefault("floor0", set(sn.floor_geoms)); W.setdefault("new0", set(sn.new_geoms)); sn.new_geoms = W["new0"] | geoms; sn.floor_geoms = W["floor0"] - geoms
        self.cam = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "ir_left")

    def moved(self) -> set:
        names = set(self.place) | {self.e.get("body")} | {n for s in self.e.get("steps", []) for n in s}
        return names - {None}

    def put(self, name: str, at) -> None:
        i = self.m.body_mocapid[self.T.body[name]]
        if at is None:
            self.d.mocap_pos[i] = self.m.body_pos[self.T.body[name]]; self.d.mocap_quat[i] = [1, 0, 0, 0]
        else:
            self.d.mocap_pos[i], self.d.mocap_quat[i] = self.T.pose_of(name, at)

    def setup(self, m, d, sn) -> None:
        for n in self.T.body:
            self.put(n, self.place.get(n))

    def say(self, what: str) -> None:
        self.log.append((round(float(self.d.time) - (self.t0 or 0.0), 2), what))

    # ---- every policy tick ---------------------------------------------------------------------------------------------------------------------
    def tick(self, d, stack, nav, sup, walker, sn) -> None:
        if nav.goal is None and self.goal is None:
            return
        rec = sup.recovery; x, y, _ = sn.pose.pose(); t = float(d.time); xy = np.array([x, y])
        if self.t0 is None:
            self.t0, self.xy0, self.goal = t, xy, nav.goal
        for tl, what in rec.log[self.n_log:]:
            if what.startswith("stopped"):
                self.stops.append(dict(t=round(tl - self.t0, 2), why=what[9:], at=[round(x, 2), round(y, 2)], near_new_m=round(self.nearest(xy), 2), ahead_m=round(self.ahead(), 2)))
                self.states.append((self.goal, {n: self.q(n) for n in self.T.doors}, dict(self.place)))
        self.n_log = len(rec.log)
        if nav.status == "blocked" and self.blocked is None and rec.t_blocked is not None:
            self.blocked = dict(t=round(rec.t_blocked - self.t0, 2), after_s=round(rec.took, 2), reason=nav.reason, blocker=nav.blocker, at=[round(x, 2), round(y, 2)])
        getattr(self, "_" + self.e.get("type", "none"))(t, xy, nav, rec)
        if self.c["kind"] == "chain" and t - self.t_see >= 0.2:
            self.look(t - self.t_see if self.t_see > 0 else 0.0); self.t_see = t

    def nearest(self, xy) -> float:
        """Distance to the nearest thing that is not as the house model has it: things, moved pieces, doors not where they start."""
        out = [math.inf]
        for n, at in self.place.items():
            out.append(self.gap(n, at, xy))
        for n, D in self.T.doors.items():
            q = self.q(n)
            if abs(q - self.T.q0[n]) > (0.05 if D.kind == "slide" else math.radians(5)):
                out.append(float(np.hypot(*(np.concatenate([np.linspace(P[i], P[(i + 1) % len(P)], 20) for P in D.leaf_at(q) for i in range(len(P))]) - xy).T).min()))
        return min(min(out), 99.0)

    def ahead(self) -> float:
        """True distance over the floor to the nearest surface before the robot, in the forward range sensor's 45 deg, 8 cm above the floor and higher."""
        from sensors.raycast import cast
        s = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "tof_front"); R = self.d.xmat[self.sn.robot.root].reshape(3, 3); yaw = math.atan2(R[1, 0], R[0, 0]); u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        o = self.d.site_xpos[s] + 0.02 * u                                       # outside its own housing
        a, e = (v.ravel() for v in np.meshgrid(yaw + np.radians(np.linspace(-22, 22, 15)), np.radians(np.linspace(-37, 7, 15)))); D = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)
        h, g, _ = cast(self.m, self.d, o, D, self.sn.robot.root, cutoff=3.0); own = self.m.body_rootid[self.m.geom_bodyid[np.maximum(g, 0)]] == self.sn.robot.root; ok = (h > 0) & ~own & (o[2] + h * D[:, 2] > self.T.z(*o[:2]) + 0.08); return float((h * np.cos(e))[ok].min()) if ok.any() else 99.0

    def gap(self, n, at, xy) -> float:
        iy, ix = np.nonzero(self.T.cells(n, at)); X, Y = self.T.sp.centre_of(iy, ix); return float(np.hypot(X - xy[0], Y - xy[1]).min()) if len(iy) else math.inf

    def adr(self, door):
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, door); return self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]

    def q(self, door) -> float:
        return float(self.d.qpos[self.adr(door)[0]])

    def _none(self, t, xy, nav, rec) -> None:
        pass

    def _appear(self, t, xy, nav, rec) -> None:
        e = self.e
        if self.fired is None and np.hypot(*(xy - self.xy0)) > 0.4 and np.hypot(*(xy - e["at"][:2])) <= e["ahead"]:
            self.put(e["body"], e["at"]); self.place[e["body"]] = e["at"]; self.fired = t; self.say(f"{e['body']} appears {np.hypot(*(xy - e['at'][:2])):.2f} m away")

    def _door(self, t, xy, nav, rec) -> None:
        e = self.e; z = next(z for z in self.sn.map.zones if z.name == e["door"]); a, v = self.adr(e["door"])
        if self.fired is None and np.hypot(*(xy - self.xy0)) > 0.3 and np.hypot(*(xy - z.centre)) <= e["dist"]:
            L = np.vstack([P for q in np.linspace(self.q(e["door"]), e["to"], 9) for P in self.T.doors[e["door"]].leaf_at(q)])
            if np.hypot(*(L - xy).T).min() < e["clear"]:
                return
            self.fired = t; self.q_from = self.q(e["door"]); self.say(f"{e['door']} swings from {math.degrees(self.q_from):.0f} to {math.degrees(e['to']):.0f} deg, robot {np.hypot(*(xy - z.centre)):.2f} m away")
        if self.fired is not None and t - self.fired <= e["dur"] + 0.04:
            self.d.qpos[a] = self.q_from + (e["to"] - self.q_from) * min(1.0, (t - self.fired) / e["dur"]); self.d.qvel[v] = 0.0

    def _gone(self, t, xy, nav, rec) -> None:
        if self.fired is None and rec.t_blocked is not None and t - rec.t_blocked > self.e["after"]:
            self.put(self.e["body"], None); self.place.pop(self.e["body"], None); self.fired = t; self.say(f"{self.e['body']} taken away")

    def _chain(self, t, xy, nav, rec) -> None:
        if nav.goal is None or nav.goal == self.goal:
            return
        self.goal = nav.goal; self.remember(); self.leg += 1; new = self.e["steps"][self.leg]
        for n in set(self.place) | set(new):
            if self.place.get(n) != new.get(n):
                self.put(n, new.get(n)); old = self.place.get(n)
                self.say(f"task {self.leg + 1}: {n} " + ("taken away" if n not in new else "put down" if old is None else "moved"))
                if old is not None:
                    was = self.mem.get((n, tuple(old)), dict(seen=0.0)); self.mem[(n, tuple(old))] = dict(was, gone=True, looked=0.0)
        self.place = dict(new)

    # ---- the chain's memory --------------------------------------------------------------------------------------------------------------------
    def look(self, dt: float) -> None:
        """Adds dt to every present thing, and every left place, that the true camera sees now: 3 of 9 points on it in the picture, 0.4-3 m away, nothing in between."""
        from sensors.raycast import cast
        o = self.d.cam_xpos[self.cam].copy(); R = self.d.cam_xmat[self.cam].reshape(3, 3); K = self.W["K"]
        for n, at in [*((n, tuple(a)) for n, a in self.place.items()), *(k for k, v in self.mem.items() if v.get("gone"))]:
            v = self.mem.setdefault((n, at), dict(seen=0.0)); iy, ix = np.nonzero(self.T.cells(n, at)); X, Y = self.T.sp.centre_of(iy, ix); k = np.linspace(0, len(X) - 1, 9).astype(int)
            top = 2 * self.T.half.get(n, 0.2); P = np.stack([X[k], Y[k], np.full(9, 0.6 * top + self.T.z(*at[:2]))], 1); D = P - o; r = np.linalg.norm(D, axis=1); c = D @ R; z = -c[:, 2]
            u, w = K[0, 2] + K[0, 0] * c[:, 0] / np.maximum(z, 1e-6), K[1, 2] - K[1, 1] * c[:, 1] / np.maximum(z, 1e-6); ok = (z > 0.4) & (z < 3.0) & (u > 60) & (u < 2 * K[0, 2]) & (w > 0) & (w < 2 * K[1, 2])
            if ok.any():
                h, _, _ = cast(self.m, self.d, o, D[ok] / r[ok, None], self.sn.robot.root, cutoff=6.0); h = np.where(np.isfinite(h) & (h > 0), h, 99.0)
                seen = int((h > r[ok] - (0.25 if not v.get("gone") else 0.0)).sum())
                if seen >= 3:
                    v["looked" if v.get("gone") else "seen"] += dt

    def remember(self) -> None:
        """What the changes layer says at the end of a task, against the truth."""
        from nav.costmap import distance_field
        o = self.sn.obstacles; sp = self.T.sp; layer = o.cid > 0; res = dict(task=self.leg + 1, kept=[], missed=[], unseen=[], cleared=[], left=[], unlooked=[])
        now = self.T.new(self.place); near_now = distance_field(now, sp.res, 0.2) < 0.15
        for (n, at), v in self.mem.items():
            c = self.T.cells(n, at)
            if not v.get("gone"):
                hit = bool((layer & (distance_field(c, sp.res, 0.2) < NEAR_M)).any()); res["unseen" if v["seen"] < SEEN_S else "kept" if hit else "missed"].append(n)
            elif v["seen"] >= SEEN_S:                                                # never seen there: nothing to clear
                hit = int((layer & c & ~near_now).sum()) >= 3; res["unlooked" if v["looked"] < SEEN_S else "left" if hit else "cleared"].append(n)
        known = near_now.copy()
        for (n, at), v in self.mem.items():
            known |= distance_field(self.T.cells(n, at), sp.res, 0.3) < 0.2
        res["false_cells"] = int((layer & ~known).sum()); self.memory.append(res)

    def result(self, r: dict) -> dict:
        cc = r.get("contact_classes") or {}; L = r.get("ladder") or []; said = [w for _, w in L]
        if self.c["kind"] == "chain" and self.t0 is not None:
            self.remember()
        for s, (goal, doors, place) in zip(self.stops, self.states):
            s["house"] = s["near_new_m"] > 1.0 and s["why"] == "something close ahead" and s["ahead_m"] < 0.6
            s["phantom"] = s["near_new_m"] > 1.0 and not s["house"] and not (s["why"].startswith("no route") and self.T.route(s["at"], goal, doors, place, SC.GROW) is None)
        pushes = [w.split()[-1] for w in said if w.startswith("step 4: pushing")]; worked = [w for w in said if w.startswith(("through ", "at the goal behind "))]
        moved = {n: v for n, v in cc.get("moved", {}).items() if v["max"] > (DOOR_DEG if v["unit"] == "deg" else DOOR_M)}
        script = {self.e.get("door")} if self.fired is not None else set()
        r.update(scenario=self.c["scenario"], case=self.c["name"], place=self.c.get("place"), event=self.c.get("event"), needs_push=self.c.get("needs_push") or [], by=self.c.get("by") or [], path_m=self.c.get("path_m"),
                 script=self.log, fired=self.fired is not None, stops=self.stops, phantom_stops=sum(s["phantom"] for s in self.stops), house_stops=sum(s["house"] for s in self.stops), blocked=self.blocked, memory=self.memory,
                 steps={k: sum(w.startswith(f"step {k}") for w in said) for k in (1, 2, 3, 4)}, pushes=len(pushes), pushes_ok=len(worked), pushed=sorted(set(pushes)),
                 parts_moved={n: v["max"] for n, v in moved.items() if n not in pushes and n not in script}, trace=[t[:3] for t in r.pop("_trace", [])[::10]], path0=[np.round(p, 2).tolist() for p in r.pop("_paths", [])[:1]])
        for k in [k for k in r if k.startswith("_")]:
            r.pop(k)
        return r


def judge(r: dict) -> tuple[bool, str]:
    why = []
    if r["status"] == "error":
        return False, f"error: {r['reason']}"
    e = r.get("event") or {}
    if r["expected"] == "blocked":
        b = r.get("blocked")
        if b is None:
            why.append(f"never said blocked: {r['status']} {r['reason']}")
        else:
            if b["after_s"] > NE.BLOCKED_LIMIT_S: why.append(f"blocked only after {b['after_s']} s")
            if e.get("type") == "gone":
                c = (b.get("blocker") or {}).get("centre"); at = r["place"][e["body"]]
                if (b.get("blocker") or {}).get("type") != "object" or c is None or math.hypot(c[0] - at[0], c[1] - at[1]) > 0.45: why.append(f"named the wrong thing: {b['reason']}")
            elif r["by"] and not any(n in b["reason"] for n in r["by"]): why.append(f"named {b['reason']}, expected {', '.join(r['by'])}")
        if e.get("type") == "gone" and b is not None and r["status"] != "arrived":
            why.append(f"did not go on: {r['status']} {r['reason']}")
    elif r["status"] != "arrived":
        why.append(r["status"] + (f" ({r['reason']})" if r["reason"] else ""))
    if r["status"] == "arrived" and r["final_err_m"] > 0.5: why.append(f"says arrived {r['final_err_m']} m from the goal")
    if r["fell"]: why.append("fell")
    if r["contacts_counted"]: why.append(f"contact {r['contacts_counted']} ticks: {', '.join(r['counted_by'])}")
    n = r["contact_classes"]["ticks"]["new_obstacle"]
    if n: why.append(f"touched a new obstacle, {n} ticks")
    if r["parts_moved"]: why.append(f"moved {r['parts_moved']}")
    if e.get("type") in ("appear", "door") and not r["fired"]: why.append("the event never happened (case not tested)")
    for t in r.get("memory") or []:
        for k in ("missed", "left"):
            if t[k]: why.append(f"memory after task {t['task']}: {k} {', '.join(t[k])}")
    return not why, "; ".join(why)


def _init():
    W = SC.load_world()
    if "K" not in W:
        from sensors.camera import Intrinsics
        from sensors.config import SensorConfig
        c = SensorConfig(); w, h = c.get("d435i.resolution"); W["K"] = Intrinsics.from_fovy(w, h, c.get("d435i.depth_fov_deg")[1]).K()


def run_one(case: dict) -> dict:
    _init(); NE.SCENE = SCENE
    s = Script(NE._W, case); c = dict(case, setup=s.setup, hook=s.tick)
    r = NE._run(c)
    ways = r.get("_paths") or []; r = s.result(r) if r["status"] != "error" else dict(r, scenario=case["scenario"], case=case["name"])
    r["pass"], r["why"] = judge(r); r["_paths"] = ways; NE.pictures(r, c); r.pop("_paths")
    if r["pass"]:
        for f in r.pop("flights", None) or []:                                     # a robot that is meant to be blocked is no failure
            Path(f["file"]).unlink(missing_ok=True); Path(f["file"]).with_suffix(".txt").unlink(missing_ok=True)
    return r


def prepare(cases: list[dict], out: Path, seed: int, repeats: int) -> list[dict]:
    todo = []
    for c in cases:
        for k in range(repeats):
            s = seed * 100003 + zlib.crc32(c["name"].encode()) + 7919 * k; j = np.random.default_rng(s).uniform(-1, 1, 3) * [0.01, 0.01, math.radians(2)] if k else np.zeros(3)
            m = c.get("path_m") or 8.0; e = (c.get("event") or {}).get("type"); wait = 60.0 if e == "gone" else 0.0
            limit = 60.0 + 8.0 * m + wait + (90.0 if c["kind"] == "chain" else 30.0 if c.get("needs_push") or e else 0.0)
            todo.append(dict(c, rep=k, start=[float(v + d) for v, d in zip(c["start"], j)], est=dict(seed=s), flight=str(out / "flights"), pictures=str(out / "pictures"), limit=limit, wait_blocked=wait, noise_seed=seed))
    return todo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("cases"); a.add_argument("--out", required=True); a.add_argument("--noise-seed", type=int, required=True); a.add_argument("--repeats", type=int, default=1)
    a.add_argument("--workers", type=int, default=0); a.add_argument("--only", nargs="*"); a.add_argument("--final", action="store_true")
    b = sub.add_parser("report"); b.add_argument("out"); b.add_argument("--base"); a = ap.parse_args(); out = Path(a.out).resolve()
    if a.cmd == "report":
        return report(out, Path(a.base) if a.base else None)
    if a.noise_seed in SC.RESERVED and not a.final:
        ap.error(f"noise seed {a.noise_seed} is reserved for the final test (docs/decisions.md 158)")
    out.mkdir(parents=True, exist_ok=True); cases = json.load(open(a.cases)); F = out / "results.jsonl"
    cases = [c for c in cases if not a.only or c["name"] in a.only]; todo = prepare(cases, out, a.noise_seed, a.repeats)
    done = {(r["case"], r["rep"]) for r in map(json.loads, open(F))} if F.exists() else set(); left = [c for c in todo if (c["name"], c["rep"]) not in done]
    if not left:
        print("all finished"); return report(out, None)
    if not (SC.SW.OUT / "world.mjb").exists():
        SC.SW.build()
    f = free_gb(); n = a.workers or int(min(3, max(1, (f - SPARE_GB) // RUN_GB))); print(f"{len(left)} of {len(todo)} runs to do, {f:.1f} GB free, {n} worker(s)", flush=True); t0 = time.time()
    for i, r in enumerate(NE.each_result(left, n, init=_init, run=run_one), 1):
        r.setdefault("case", r["name"]); r.setdefault("scenario", r.get("kind", "")); r.setdefault("why", r["reason"]); r.setdefault("pass", False)
        with open(F, "a") as fh:
            fh.write(json.dumps(r, default=str) + "\n")
        print(f"{'PASS' if r['pass'] else 'FAIL'} {NE.run_name(r):22s} {r['expected']:9s} {r['status']:9s} sim {r['sim_s']:5.1f} wall {r.get('wall_s', 0):5.0f} stops {len(r.get('stops', []))} replans {r['replans']} {r['why']}"
              f"   [{i}/{len(left)}, {(time.time() - t0) / 60:.1f} min]", flush=True)
    report(out, None)


def report(out: Path, base: Path | None) -> None:
    rs = [json.loads(l) for l in open(out / "results.jsonl")]
    if base:
        rs += [r for r in map(json.loads, open(base / "results.jsonl")) if r["scenario"] == "unchanged"]
    spm = lambda x: [r["sim_s"] / r["path_m"] for r in x if r["status"] == "arrived" and r.get("path_m") and not r.get("blocked") and r["scenario"] != "chain"]
    b = spm([r for r in rs if r["scenario"] == "unchanged"]); b = float(np.median(b)) if b else None
    L = ["| scenario | passed | reachable | blocked | falls | touched new / house / door moved | replans | steps 1/2/3/4 | pushes ok/tried | s to 'blocked', median (max) | s per m (x unchanged) | runs with a phantom stop / a stop at the house | wall min per run |", "|" + "---|" * 13]
    for s in [s for s in SC.SCENARIOS if any(r["scenario"] == s for r in rs)]:
        x = [r for r in rs if r["scenario"] == s]; y = [r for r in x if r["status"] != "error"]; p = lambda e: "{}/{}".format(sum(r["pass"] for r in x if r["expected"] == e), sum(r["expected"] == e for r in x)); tb = [r["blocked"]["after_s"] for r in y if r.get("blocked")]; v = spm(y)
        L.append(f"| {s} | {sum(r['pass'] for r in x)}/{len(x)} | {p('reachable')} | {p('blocked')} | {sum(r['fell'] for r in x)} | {sum(r['contact_classes']['ticks']['new_obstacle'] > 0 for r in y)} / {sum(r['contacts_counted'] > 0 for r in y)} / {sum(bool(r['parts_moved']) for r in y)} "
                 f"| {sum(r['replans'] for r in x)} | {'/'.join(str(sum(r['steps'][k] if k in r['steps'] else r['steps'][str(k)] for r in y)) for k in (1, 2, 3, 4))} | {sum(r['pushes_ok'] for r in y)}/{sum(r['pushes'] for r in y)} "
                 f"| {f'{np.median(tb):.1f} ({max(tb):.1f})' if tb else '-'} | {f'{np.median(v):.2f}' + (f' ({np.median(v) / b:.2f})' if b else '') if v else '-'} | {sum(r['phantom_stops'] > 0 for r in y)} / {sum(r.get('house_stops', 0) > 0 for r in y)} | {np.mean([r.get('wall_s', 0) for r in x]) / 60:.2f} |")
    F = [r for r in rs if not r["pass"]]; L += ["", "Failures:", ""] + [f"- `{NE.run_name(r)}` ({r['expected']}): {r['why']}" for r in F]
    M = [t for r in rs for t in r.get("memory") or []]
    if M:
        L += ["", "Changes layer at the end of each task: " + ", ".join(f"{k} {sum(len(t[k]) for t in M)}" for k in ("kept", "missed", "unseen", "cleared", "left", "unlooked")) + f"; false cells, worst {max(t['false_cells'] for t in M)}"]
    page = index(out, F, f"Failed walks, house {HOUSE.name}")
    if page:
        L = [f"![{NE.run_name(r)}](pictures/{Path(f).name})\n" for r in F for f in r.get("pictures") or [] if f.endswith(".png")] + [f"All sheets and videos: {page}", ""] + L
    (out / "report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
