"""The recovery steps of SPEC_CHANGING_HOME 5e, live on the estimate, as videos for people to watch.

    .venv/Scripts/python.exe tools/recovery_demo.py list
    .venv/Scripts/python.exe tools/recovery_demo.py run blocked_box [--seed 0] [--no-video] [--limit 90]      # one process, about 3 GB, about 0.2x real time
    .venv/Scripts/python.exe tools/recovery_demo.py all [--jobs 1] [--seed 0]                                 # every case, each in its own process; says which one died

Each frame: the robot in the flat (left), the robot's own map (right: dark = house and doors as it believes them, orange = marks of new things, magenta = remembered
changes, light grey = too close for its centre, blue = route), and below what it is doing. One second of video is one second of the robot's time.
Boxes appear, and are taken away, by script; the robot is never told. Runs go through tools/nav_eval.py, so contacts, falls and the flight recorder are the same.
House-specific (places in this flat), like the rest of tools/. Output: work/changing_5e/demo/<case>__s<seed>.mp4 and .json
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, math, pickle, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from sim.house import HOUSE  # noqa: E402
import cv2
import mujoco
import numpy as np

import nav_eval as NE
from sim.estimated import SCENE

OUT = ROOT / "work/changing_5e/demo"
R = NE.ROOMS
N_BOX = 3
# boxes: size, and either `at` (stands there from the start) or `ahead` (put on the robot's route this far ahead, once it has walked `after` m). gone_after: taken away
# this long after the robot reported 'blocked'.
CASES = {
    "replan": dict(start=(*R["hall"], 0.0), goal=(*R["kitchen"], None), boxes=[dict(size=.3, ahead=1.5, after=0.45)], shows="step 1: a box appears 1.5 m ahead; it plans round it"),
    "look_around": dict(start=(*R["hall"], 0.0), goal=(*R["kitchen"], None), boxes=[dict(size=.3, ahead=0.75, after=1.2)], shows="a box appears 0.75 m ahead; it stops, turns away and goes round it"),
    "corridor": dict(start=(*R["living"], 0.0), goal=(*R["hall"], None), boxes=[dict(size=.3, ahead=0.75, after=1.2, gone_after=12.0)], wait=40.0,
                     shows="blocked: a box appears in the gap beside the dining table, 0.75 m ahead; no other way"),
    "other_route": dict(start=(*R["hall"], 0.0), goal=(*R["kitchen"], None), boxes=[dict(size=.3, tall=1.0, ahead=1.5, after=0.45)], blind=True,
                        shows="step 3: a post that the camera map misses (map switched off here); only the safety stop sees it"),
    "push": dict(start=(*R["hall"], math.pi), goal=(*R["guest_bedroom"], None), doors={"door_03": 0.0}, shows="step 4: a closed door that swings away is pushed open"),
    "push_half": dict(start=(*R["hall"], math.pi), goal=(*R["guest_bedroom"], None), doors={"door_03": 0.6}, shows="step 4: a half-closed door"),
    "door_toward": dict(start=(*R["guest_bedroom"], math.pi / 2), goal=(*R["hall"], None), doors={"door_03": 0.0}, shows="blocked: a closed door that swings toward the robot is never pushed"),
    "blocked_box": dict(start=(*R["hall"], math.pi), goal=(*R["guest_bedroom"], None), boxes=[dict(size=.4, at=(2.7, 5.88), gone_after=14.0)], wait=40.0,
                        shows="blocked: a box fills the only doorway; it goes on once the box is taken away"),
    # the doorways with false stops in 5a-5c: nothing is in the way
    "toilet": dict(start=(*R["master_bedroom"], math.pi / 2), goal=(*R["attached_toilet"], None), then=[(*R["master_bedroom"], None)], limit=100.0, shows="attached toilet and back"),
    "bathroom": dict(start=(*R["hall"], math.pi), goal=(*R["open_bathroom"], None), then=[(*R["hall"], None)], limit=100.0, shows="bathroom and back"),
    "balcony": dict(start=(*R["living"], 0.0), goal=(*R["balcony"], None), then=[(*R["living"], None)], doors={"balcony_slider_a": 0.75}, limit=100.0, shows="balcony and back, slider half open"),
}
GATE = ("replan", "look_around", "other_route", "corridor", "push", "push_half", "door_toward", "blocked_box")


def world(boxes: list) -> dict:
    from robot.walker import Walker
    from sim.nav_bridge import SceneNav
    from sim.scene import reset_scene
    spec = mujoco.MjSpec.from_file(str(SCENE)); names = []
    for i, b in enumerate(boxes):
        s = b["size"] / 2; e = spec.worldbody.add_body(name=f"new_box_{i + 1}", mocap=True, pos=[0, 0, -5 - i]); names.append(e.name)
        e.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s, s, b.get("tall", b["size"]) / 2], rgba=[0.85, 0.35, 0.15, 1], group=1)       # a visual group: what the sensors see
    m = spec.compile(); d = mujoco.MjData(m); reset_scene(m, d); w = Walker(m, d)
    return dict(m=m, d=d, w=w, sn=SceneNav(m, d, w, new_bodies=names))


class Film:
    W, H, FPS = 640, 480, 12.5

    def __init__(self, path: Path, W: dict, heading: float, title: str):
        self.path, self.heading, self.torso, self.shots = path, heading, W["w"].torso, []
        self.m, self.d, self.sn, self.title = W["m"], W["d"], W["sn"], title
        self.n = -1

    def draw(self) -> None:
        """The video, after the run: a second renderer beside the robot's camera crashed the process once."""
        from floor_walk import Recorder
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, self.W); self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, self.H)
        self.rec = Recorder(self.m, self.d, self.torso, self.heading, w=self.W, h=self.H)
        self.rec.cam.distance, self.rec.cam.elevation, self.rec.cam.azimuth = 3.8, -80.0, 90.0      # north up, as the map; from the side walls hide it
        self.rec.opt.geomgroup[3] = 0                                    # the textured house, not its collision boxes
        self.out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, (self.W + self.H, self.H + 90))
        for q, mp, *mq, png, texts in self.shots:
            self.d.qpos[:] = q; self.d.mocap_pos[:] = mp; self.d.mocap_quat[:] = mq[0] if mq else self.d.mocap_quat; mujoco.mj_forward(self.m, self.d); self.rec.r.update_scene(self.d, self.rec.cam, self.rec.opt)
            img = np.full((self.H + 90, self.W + self.H, 3), 28, np.uint8); img[:self.H, :self.W] = cv2.cvtColor(self.rec.r.render(), cv2.COLOR_RGB2BGR); img[:self.H, self.W:] = cv2.imdecode(png, 1)
            for s, x, y, k, c in texts:
                cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, c, 1, cv2.LINE_AA)
            self.out.write(img)
        self.out.release(); self.rec.r.close()

    def frame(self, nav, rec, cmd) -> None:
        self.n += 1
        if self.n % 2:                                                   # 25 policy ticks a second
            return
        doing = nav.mode or {"walking": "walking" if nav.follower is None or nav.follower.phase == "track" else "turning"}.get(nav.status, nav.status)
        text = f"{nav.status.upper()}" + (f": {nav.reason}" if nav.reason else "") + (f"  -  {doing}" if doing != nav.status else ""); last = rec.log[-1][1] if rec.log else ""
        col = (90, 90, 255) if nav.status == "blocked" else (120, 230, 130) if nav.status == "arrived" else (235, 235, 235); texts = []; put = lambda *a: texts.append(a)
        put(text, 12, self.H + 26, .65, col); put(f"last step: {last}", 12, self.H + 52, .5, (170, 170, 170)); put(f"{self.d.time:5.1f} s   {np.hypot(*cmd[:2]):.2f} m/s", self.W + self.H - 210, self.H + 26, .6, (200, 200, 200))
        put(self.title, 12, self.H + 78, .5, (255, 255, 255))
        self.shots.append((self.d.qpos.copy(), self.d.mocap_pos.copy(), self.d.mocap_quat.copy(), cv2.imencode(".png", self.map(nav, rec))[1], texts))

    def map(self, nav, rec, half=2.4) -> np.ndarray:
        cm = nav.cm; sp = self.sn.map.spec; x, y, yaw = nav.pose_src.pose(); k = self.H / (2 * half); o = self.sn.obstacles
        to = lambda px, py: (int((px - x + half) * k), int((half - (py - y)) * k))
        img = np.full((self.H, self.H, 3), 250, np.uint8)
        if cm is None:
            return img
        base = np.full((*sp.shape, 3), 250, np.uint8); base[cm.blocked] = (222, 222, 222); base[cm.occ] = (70, 60, 60); base[o.occupied()] = (30, 140, 255); base[o.cid > 0] = (210, 60, 220)
        M = np.array([[sp.res * k, 0, (sp.x0 - x + half) * k], [0, -sp.res * k, (half - (sp.y0 - y)) * k]]); img = cv2.warpAffine(base, M, (self.H, self.H), flags=cv2.INTER_NEAREST, borderValue=(250, 250, 250))
        if nav.follower is not None and nav.status == "walking" and rec.state == "follow":
            cv2.polylines(img, [np.array([to(*p) for p in nav.follower.path], np.int32)], False, (255, 130, 40), 2, cv2.LINE_AA)
        if nav.goal:
            cv2.circle(img, to(*nav.goal[:2]), 7, (180, 40, 180), 2, cv2.LINE_AA)
        if nav.blocker:
            cv2.circle(img, to(*(nav.blocker.get("centre") or nav.blocker["at"])), int(.35 * k), (60, 60, 255), 2, cv2.LINE_AA)
        cv2.circle(img, to(x, y), int(.22 * k), (60, 160, 60), 2, cv2.LINE_AA); cv2.line(img, to(x, y), to(x + .35 * math.cos(yaw), y + .35 * math.sin(yaw)), (60, 160, 60), 2, cv2.LINE_AA)
        return img


def run(name: str, seed: int, video: bool, limit: float | None) -> dict:
    C = CASES[name]; OUT.mkdir(parents=True, exist_ok=True); tag = f"{name}__s{seed}"; boxes = [dict(b) for b in C.get("boxes", [])]
    NE.SCENE = SCENE; W = world(boxes); NE._W.update(W); m, d, sn = W["m"], W["d"], W["sn"]; notes = []; film = Film(OUT / f"{tag}.mp4", W, C["start"][2], C["shows"]) if video else None
    case = dict(name=tag, kind="demo", expected="blocked" if name == "door_toward" else "reachable", start=C["start"], goal=C["goal"], doors=C.get("doors"), then=C.get("then"),
                est=dict(seed=seed * 100003 + zlib.crc32(name.encode())), flight=str(OUT / "flights"), wait_blocked=C.get("wait", 30.0), limit=limit or C.get("limit", 110.0)); walked = [0.0, None]

    def put(i, xy, z):
        d.mocap_pos[i] = [*xy, z]; mujoco.mj_kinematics(m, d)

    if C.get("blind"):
        sn.obstacles.update = sn.obstacles.update_tof = lambda *a, **k: 0

    def hook(d, stack, nav, sup, walker, sn):
        rec = sup.recovery; x, y, _ = sn.pose.pose(); walked[0] += 0 if walked[1] is None else math.hypot(x - walked[1][0], y - walked[1][1]); walked[1] = (x, y)
        for i, b in enumerate(boxes):
            if "there" not in b and ("at" in b or (walked[0] > b["after"] and nav.status == "walking" and nav.follower is not None and nav.follower.phase == "track" and not nav.mode)):
                if "at" in b:
                    xy = b["at"]
                else:
                    f = nav.follower; xy = f._point_at(f.progress + b["ahead"])
                put(i, xy, b.get("tall", b["size"]) / 2); b["there"] = True; b["xy"] = [round(float(v), 3) for v in xy]; notes.append((round(d.time, 2), f"box {i + 1} appears at {b['xy']}"))
            elif b.get("there") and "gone_after" in b and rec.t_blocked is not None and d.time - rec.t_blocked > b["gone_after"]:
                put(i, (0, 0), -5 - i); b["there"] = False; notes.append((round(d.time, 2), f"box {i + 1} taken away"))
        if film:
            film.frame(nav, rec, walker.cmd)
    for i, b in enumerate(boxes):                                        # not under the robot when the scene is reset
        put(i, (0, 0), -5 - i)
    case["hook"] = hook
    r = NE._run(case)
    r["pass"], r["why"] = NE.judge(r); r["notes"] = notes; r["shows"] = C["shows"]; json.dump(r, open(OUT / f"{tag}.json", "w"), default=str)
    cc = r.get("contact_classes", {})
    print(f"{'PASS' if r['pass'] else 'FAIL'} {tag}: {r['status']} {r['reason']} {r['why']} | sim {r['sim_s']} s, wall {r.get('wall_s')} s | contact ticks {cc.get('ticks')} moved {cc.get('moved')} | blocked after {r.get('blocked_after_s')} s", flush=True)
    for t, e in sorted([(a - NE.SETTLE_S, "* " + b) for a, b in notes] + [tuple(e) for e in r.get("ladder", [])]):
        print(f"   {t:6.1f}  {e}")
    if r["status"] == "error":
        print(r["events"][-1])
    if film:
        pickle.dump(dict(shots=film.shots, heading=film.heading), open(OUT / f"{tag}.shots", "wb")); film.draw()
    return r


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd", choices=("list", "run", "all", "redraw")); ap.add_argument("name", nargs="?")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-video", action="store_true"); ap.add_argument("--limit", type=float); ap.add_argument("--jobs", type=int, default=1); a = ap.parse_args()
    if a.cmd == "list":
        for n, c in CASES.items():
            print(f"{n:14s} {c['shows']}")
    elif a.cmd == "run":
        run(a.name, a.seed, not a.no_video, a.limit)
    elif a.cmd == "redraw":
        C = CASES[a.name]; tag = f"{a.name}__s{a.seed}"; S = pickle.load(open(OUT / f"{tag}.shots", "rb")); film = Film(OUT / f"{tag}.mp4", world(C.get("boxes", [])), S["heading"], C["shows"]); film.shots = S["shots"]; film.draw()
    else:
        from door_eval import run_jobs
        codes = run_jobs([[sys.executable, __file__, "run", n, "--seed", str(a.seed)] + (["--no-video"] if a.no_video else []) for n in GATE], a.jobs)
        print("died or failed to finish:", [n for n, c in zip(GATE, codes) if c] or "none")


if __name__ == "__main__":
    main()
