"""A picture sheet of every failed walk and, where the failure is a movement, a short video (docs/decisions.md 240, 241). For any house.

Used by tools/nav_eval.py, tools/house/room_eval.py and tools/scenario_eval.py by themselves. They keep a Film of the walk under way; when a walk is judged failed, draw() makes
    <out>/pictures/<walk>.png      the sheet
    <out>/pictures/<walk>.mp4      the video: falls, touched or moved things, robots that stop or get stuck
and index() makes <out>/pictures/index.html, all of them on one page. An earlier walk is drawn from its flight recording
    .venv/Scripts/python.exe tools/failure_pictures.py --house NAME RESULTS.jsonl FLIGHTS_DIR --out DIR [--only NAME ...]
or by running it again into a new folder (--only, same seed).

A walk does not repeat exactly, so the picture is made of the walk that failed, not of a repeat. The film keeps the joint positions 100 times a second and the last camera views the robot compared
with its map; the scene is rebuilt from them afterwards.
This file reads the true state of the simulation. It only reports: nothing on the robot may use it (tests/test_perception_no_truth.py).
What a sheet says is counted from the walk. Where the cause is not known it says so."""
from __future__ import annotations

import dataclasses, html, math, shutil, subprocess
from collections import deque
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FILM_HZ = 100
VIEWS = 10                                    # camera views kept
W, H = 1640, 1180                             # sheet
INK, SOFT, LINE = (30, 32, 36), (90, 94, 100), (210, 212, 216)
GREEN, RED, ORANGE, BLUE, TEAL, PURPLE, BROWN = (30, 150, 70), (215, 45, 45), (245, 150, 0), (25, 90, 200), (0, 120, 140), (130, 60, 170), (150, 95, 40)
WALL, NARROW = (150, 154, 160), (231, 233, 237)
MOVING = ("fell", "touched", "moved")         # shown as a row of pictures; these, and the next ones, also as a video
STOPPED = ("blocked", "stuck", "timeout")


def font(size: int, bold: bool = False):
    for f in (("C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def plain(name: str) -> str:
    return "the house" if name in ("world", "static") else str(name).replace("_", " ")


# ---- recording ---------------------------------------------------------------------------------------------------------------------------------------
class Film:
    """Kept while a walk runs. step() after every physics step, tick() after every control step."""

    def __init__(self, m, d, sn, walker, case: dict):
        self.m, self.d, self.sn, self.w, self.case = m, d, sn, walker, case; self.every = max(1, round(1 / FILM_HZ / m.opt.timestep)); self.k = 0
        self.T: list = []; self.Q: list = []; self.P: list = []; self.A: list = []; self.ticks: list = []; self.views = deque(maxlen=VIEWS); self.frames = deque(maxlen=6)
        self.stack = None; self.t_map = None; self.t0 = None; self.nav = None; self.cm = None; self.note = ""

    def step(self, got=()) -> None:
        if self.k % self.every == 0:
            self.keep()
        self.k += 1
        if self.stack is None:
            return
        for s in got:
            if s.sensor == "d435i" and s.data.depth is not None and s.data.mode in self.stack.map_modes:
                self.frames.append((s.stamp, float(self.d.time), s.data.left.copy(), (1000 * np.clip(s.data.depth, 0, 60)).astype(np.uint16)))
        if self.stack._t_map != self.t_map:                       # a view has just been compared with the map
            self.t_map = self.stack._t_map; f = next((f for f in self.frames if f[0] == self.t_map), None)
            if f is not None:
                self.views.append((*f, *self.stack._cam_pose(self.t_map), float(self.d.time)))

    def keep(self) -> None:
        d = self.d; self.T.append(float(d.time)); self.Q.append(d.qpos.astype(np.float32)); self.P.append(d.mocap_pos.astype(np.float32)); self.A.append(d.mocap_quat.astype(np.float32))

    def tick(self, nav, touched, counted) -> None:
        e = None if self.stack is None else tuple(float(v) for v in self.stack.pose()); s = self.w.state()
        self.nav = nav; self.cm = nav.cm if getattr(nav, "cm", None) is not None else self.cm
        self.ticks.append(dict(t=float(self.d.time), xy=self.sn.pose.pose(), est=e, touched=set(touched), counted=set(counted), fallen=bool(self.w.fallen), tilt=float(s.tilt_deg), status=nav.status))

    # ---- what was where -------------------------------------------------------------------------------------------------------------------------------
    def at(self, t: float):
        """The scene at that time, rebuilt. One scratch copy, used again by the next call."""
        if not hasattr(self, "_d"):
            self._d = mujoco.MjData(self.m)
        i = int(np.clip(np.searchsorted(self.T, t), 0, len(self.T) - 1)); d = self._d
        d.qpos[:] = self.Q[i]; d.mocap_pos[:] = self.P[i]; d.mocap_quat[:] = self.A[i]; mujoco.mj_forward(self.m, d); return d

    def joint(self, name: str, t) -> np.ndarray:
        a = self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)]; return np.array([self.Q[int(np.clip(np.searchsorted(self.T, x), 0, len(self.T) - 1))][a] for x in np.atleast_1d(t)])

    def tick_at(self, t: float) -> dict:
        return min(self.ticks, key=lambda k: abs(k["t"] - t))

    def jumps(self) -> list[float]:
        """Times at which the robot was moved by hand: no walk goes 30 cm in one control step."""
        x = np.array([k["xy"][:2] for k in self.ticks]); return [self.ticks[i + 1]["t"] for i in np.flatnonzero(np.hypot(*np.diff(x, axis=0).T) > 0.3)] if len(x) > 1 else []


# ---- what went wrong, when and where -----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Event:
    kind: str
    t: float
    part: str | None = None                   # what was touched or moved
    limb: str | None = None
    point: np.ndarray | None = None
    first: float | None = None                # start of the trouble


def what_happened(film: Film, r: dict) -> Event:
    K = film.ticks; end = K[-1]["t"]; status = r.get("status", "error"); t0 = film.t0 or K[0]["t"]
    if r.get("fell") or any(k["fallen"] for k in K):
        t = next((k["t"] for k in K if k["fallen"]), end); return Event("fell", t)
    new = [k for k in K if k["t"] >= t0 and any(c == "new_obstacle" for c, _ in k["touched"])]; cnt = [k for k in K if k["counted"]]
    if new or cnt:
        k = (new or cnt)[0]; pair = next(p for c, p in k["touched"] if c == "new_obstacle") if new else sorted(k["counted"])[0]
        return contact(film, Event("touched", k["t"], pair.split("->")[1].split(" in ")[0], pair.split("->")[0]))
    if status not in ("arrived", "error"):
        s = next((i for i in range(len(K) - 1, -1, -1) if K[i]["status"] != status), len(K) - 2); t = end if status == "timeout" else K[min(s + 1, len(K) - 1)]["t"]
        first = next((a for a, w in r.get("ladder") or [] if w.startswith("stopped")), None); return Event(status, t, first=None if first is None else t0 + first)
    moved = r.get("parts_moved") or {}
    if moved:
        n = max(moved, key=lambda n: moved[n]); k = next((k for k in K if any(p.endswith("->" + n) for _, p in k["touched"])), None)
        if k is not None:
            return contact(film, Event("moved", k["t"], n, next(p for _, p in k["touched"] if p.endswith("->" + n)).split("->")[0]))
    return Event("error" if status == "error" else "other", end)


def part_geoms(m, name: str) -> list[int]:
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name); j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    b = int(m.jnt_bodyid[j]) if j >= 0 else b; return [] if b <= 0 else [g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == b or m.geom_bodyid[g] == b]


def contact(film: Film, e: Event) -> Event:
    """Where the touch was: the contact point in the 0.06 s before the control step that noted it; if none of the kept moments has it, the limb."""
    m = film.m; limb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, e.limb); rob = film.sn.robot.geoms; floor = film.sn.floor_geoms; mine = set(part_geoms(m, e.part))
    for t in np.arange(e.t - 0.06, e.t + 0.005, 1 / FILM_HZ):
        d = film.at(t)
        for i in range(d.ncon):
            g = {int(d.contact[i].geom1), int(d.contact[i].geom2)}; o = g - rob
            if len(o) == 1 and not o & floor and (not mine or o <= mine):
                e.point = np.array(d.contact[i].pos); return e
    e.point = film.at(e.t).xpos[limb].copy() if limb >= 0 else None; return e


# ---- views from outside ------------------------------------------------------------------------------------------------------------------------------
class Stage:
    """Renders the rebuilt scene for people, brighter than the robot's camera has it. The model's lights are put back afterwards."""

    def __init__(self, film: Film, w: int, h: int):
        self.film, self.m = film, film.m; m = self.m; G = m.vis.global_; size = G.offwidth, G.offheight; G.offwidth, G.offheight = max(G.offwidth, w), max(G.offheight, h); self.r = mujoco.Renderer(m, h, w); G.offwidth, G.offheight = size; self.rob = np.zeros(m.ngeom, bool); self.rob[[g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == film.sn.robot.root]] = True
        self.keep = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy(), m.light_active.copy()); m.vis.headlight.ambient[:] = 0.42; m.vis.headlight.diffuse[:] = 0.45
        bare = not any(m.geom_group[g] < 3 and not self.rob[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE for g in range(m.ngeom))      # a scene without looks: its solid shapes are shown
        self.groups = np.array([1, 1, 1, bare, bare, bare], np.uint8); self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = self.groups; self._g = np.zeros(1, np.int32)

    def close(self) -> None:
        m = self.m; m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.light_active[:] = self.keep; self.r.close()

    def clear(self, d, eye, P) -> bool:
        """Can P be seen from eye? Glass does not count, nor the robot itself within half a metre."""
        v = P - eye; L = float(np.linalg.norm(v)); v = v / L; a = 0.0
        for _ in range(4):
            f = mujoco.mj_ray(self.m, d, eye + a * v, v, self.groups, 1, -1, self._g); g = int(self._g[0])
            if f < 0 or a + f > L - 0.06 or (self.rob[g] and a + f > L - 0.5):
                return True
            alpha = self.m.mat_rgba[self.m.geom_matid[g]][3] if self.m.geom_matid[g] >= 0 else self.m.geom_rgba[g][3]
            if alpha >= 0.5:
                return False
            a += f + 1e-3
        return True

    def body_points(self, d) -> np.ndarray:
        p = d.xpos[self.film.w.torso]; lo = min(float(d.geom_xpos[g][2]) for g in self.film.w.feet); return np.array([[p[0], p[1], z] for z in (p[2] + 0.12, p[2], (p[2] + lo) / 2, lo + 0.05)])

    def find(self, moments, look, extra=(), dists=(1.5, 1.9, 1.2), facing: float | None = None):
        """The best place to look from: sees the most of the robot, and of the extra points, over all the moments. -> (azimuth, elevation, distance)"""
        best = (-9.0, None)
        D = [(t, look(t)) for t in moments]; n = len(D); S: dict = {}
        for t, c in D:
            d = self.film.at(t); pts = np.vstack([self.body_points(d), *[np.atleast_2d(p) for p in extra for _ in range(2)]]) if len(extra) else self.body_points(d)
            for el in (12, 22, 35, 50, 65):
                for dist in dists:
                    for az in range(0, 360, 20):
                        a, b = math.radians(az), math.radians(el); eye = c - dist * np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), -math.sin(b)])
                        S[az, el, dist] = S.get((az, el, dist), 0.0) + np.mean([self.clear(d, eye, p) for p in pts]) / n
        for (az, el, dist), s in S.items():
            s = 3 * s - 0.25 * dists.index(dist) / len(dists) - 0.02 * abs(el - 25) + (0 if facing is None else 0.25 * abs(math.sin(math.radians(az) - facing)))
            if s > best[0]:
                best = (s, (az, el, dist))
        return best[1]

    def shot(self, d, at, view, tint: dict | None = None, ring=None) -> np.ndarray:
        m = self.m; cam = mujoco.MjvCamera(); cam.lookat = np.asarray(at, float); cam.azimuth, cam.elevation, cam.distance = view[0], -view[1], view[2]
        if m.nlight > 8:
            m.light_active[:] = 0; m.light_active[np.argsort(np.linalg.norm(d.light_xpos - cam.lookat, axis=1))[:8]] = 1
        self.r.update_scene(d, cam, self.opt); s = self.r.scene
        if tint:
            for i in range(s.ngeom):
                g = s.geoms[i]
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in tint:
                    g.rgba = np.array(tint[g.objid], np.float32); g.matid = -1
        if ring is not None and s.ngeom < s.maxgeom:
            mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.022), np.asarray(ring, float), np.eye(3).ravel(), np.array([0.9, 0.1, 0.1, 0.95], np.float32)); s.ngeom += 1
        return self.r.render().copy()


# ---- the plan from above -----------------------------------------------------------------------------------------------------------------------------
class Plan:
    """Floor plan with the house, drawn around the given points."""

    def __init__(self, film: Film, w: int, h: int, pts, pad=0.5, least=2.4, cm=None, tight=True, region=None):
        P = np.asarray([np.asarray(p, float)[:2] for p in pts]); lo, hi = P.min(0) - pad, P.max(0) + pad; c = (lo + hi) / 2; s = min(w / max(hi[0] - lo[0], least * w / max(w, h)), h / max(hi[1] - lo[1], least * h / max(w, h)))
        self.film, self.w, self.h, self.s, self.c = film, w, h, s, c; sp = film.sn.map.spec; cm = cm or film.cm
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5); X = c[0] + (u - w / 2) / s; Y = c[1] - (v - h / 2) / s; iy, ix = sp.cell_of(X, Y); ok = sp.inside(iy, ix); iy, ix = np.clip(iy, 0, sp.ny - 1), np.clip(ix, 0, sp.nx - 1)
        img = np.full((h, w, 3), 255, np.uint8)
        if region is not None:
            img[region[iy, ix] & ok] = (190, 232, 202)
        if cm is not None and tight:
            img[cm.blocked[iy, ix] & ok] = NARROW
        nm = film.sn.map; img[nm.static_occ[iy, ix] & ok] = WALL; F = nm.fall[iy, ix] & ok; img[F] = np.where(nm.static_occ[iy, ix][F][:, None], (225, 110, 110), (246, 205, 205)); self.edge = bool(F.any())
        self.im = Image.fromarray(img); self.d = ImageDraw.Draw(self.im)

    def px(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))[:, :2]; return np.stack([self.w / 2 + (X[:, 0] - self.c[0]) * self.s, self.h / 2 - (X[:, 1] - self.c[1]) * self.s], 1)

    def sees(self, X) -> bool:
        a, b = self.px(X)[0]; return 0 <= a <= self.w and 0 <= b <= self.h

    def line(self, P, colour, width=4, dash=False) -> None:
        P = self.px(P); q = [tuple(p) for p in P]
        if len(q) < 2:
            return
        if not dash:
            return self.d.line(q, fill=colour, width=width, joint="curve")
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        for a in np.arange(0, L[-1], 16):
            b = np.linspace(a, min(a + 9, L[-1]), 4); self.d.line([(float(np.interp(k, L, P[:, 0])), float(np.interp(k, L, P[:, 1]))) for k in b], fill=colour, width=width)

    def poly(self, P, fill=None, outline=None, width=2) -> None:
        q = [tuple(p) for p in self.px(P)]
        if fill:
            self.d.polygon(q, fill=fill)
        if outline:
            self.d.line(q + q[:1], fill=outline, width=width)

    def cells(self, M, colour) -> None:
        y, x = np.nonzero(M); r = self.film.sn.map.spec.res * self.s / 2 + 0.5
        for a, b in self.px(np.stack(self.film.sn.map.spec.centre_of(y, x), 1)) if len(y) else []:
            self.d.rectangle((a - r, b - r, a + r, b + r), fill=colour)

    def tag(self, X, t: str, colour, r=9) -> None:
        a, b = self.px(X)[0]; self.d.ellipse((a - r, b - r, a + r, b + r), fill=colour, outline="white", width=2); self.used = getattr(self, "used", []) + [(a - r, a + r, b)]; self.label(a + r + 4, b, t, colour)

    def label(self, a, b, t, colour) -> None:
        if not t:
            return
        f = font(18, True); tw = self.d.textlength(t, f); a = min(max(a, 4), self.w - tw - 6); b = min(max(b, 14), self.h - 14); hit = lambda q: any(abs(q - y) < 24 and a < x1 and x0 < a + tw for x0, x1, y in self.used)
        self.used = getattr(self, "used", []); b = next((q for q in (b, b + 25, b - 25, b + 50, b - 50) if 12 < q < self.h - 12 and not hit(q)), b); self.used.append((a, a + tw, b))
        self.d.rectangle((a - 3, b - 12, a + tw + 3, b + 13), fill="white"); self.d.text((a, b - 13), t, colour, f)

    def doors(self, t: float, colour=BROWN) -> None:
        for D in self.film.sn.map.doors:
            for P in D.leaf_at(float(self.film.joint(D.name, t)[0])):
                self.poly(P, colour, colour, 2)

    def things(self, d, skip=()) -> None:
        """What stands in the house and is not in its model, where it truly is."""
        from nav.grid import convex_hull
        from sim.nav_bridge import geom_points
        m = self.film.m; by: dict = {}
        for g in self.film.sn.new_geoms:
            if d.geom_xpos[g][2] > -0.5:
                by.setdefault(int(m.geom_bodyid[g]), []).append(geom_points(m, d, g))
        for b, P in by.items():
            self.poly(convex_hull(np.concatenate(P)[:, :2]), None, PURPLE, 3); n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if n not in skip:
                a, c = self.px(np.concatenate(P).mean(0))[0]
                if 0 < a < self.w and 0 < c < self.h:
                    self.label(a + 14, c, thing(self.film, n), PURPLE)

    def robot(self, xy, yaw, name="robot", colour=BLUE, size=False) -> None:
        u = np.array([math.cos(yaw), math.sin(yaw)]); xy = np.asarray(xy, float)[:2]
        if size:
            f = self.film.sn.robot.detail["full"]; n = np.array([-u[1], u[0]]); self.poly([xy + a * f["half_long"] * u + b * f["half_lat"] * n for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))], (200, 216, 245), colour, 3)
        a, b = self.px(xy)[0], self.px(xy + (0.25 if size else 0.35) * u)[0]; self.d.line((*a, *b), fill=colour, width=5); self.tag(xy, name, colour)


def thing(film: Film, n: str) -> str:
    n0 = n.split("_")[0]; return f"moved {n0}" if n in film.sn.part_names_home else n0


# ---- where a way ends ---------------------------------------------------------------------------------------------------------------------------------
def narrowest(film: Film, cm, a, b) -> dict | None:
    """The best way from a to b if the robot could squeeze through, and its tightest place: free width there, and the width the robot wants. None: no way at all, not even through walls."""
    from nav.planner import astar
    p = cm.params; sp = cm.spec; (sy, sx), (gy, gx) = sp.cell_of(a[0], a[1]), sp.cell_of(b[0], b[1])
    if not (sp.inside(sy, sx) and sp.inside(gy, gx)):
        return None
    need = np.where(cm.zone > 0, p.r_zone, p.r_full); short = np.where(cm.blocked, np.maximum(need - np.minimum(cm.dist, need), 1e-3), 0.0); short[cm.occ] = need[cm.occ] + 0.05
    lo, hi = 0.0, float(short.max())
    def joined(s):
        _, lab = cv2.connectedComponents((short <= s + 1e-9).astype(np.uint8), connectivity=4); return lab[sy, sx] > 0 and lab[sy, sx] == lab[gy, gx]
    if not joined(hi):
        return None
    for _ in range(14):
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if joined(mid) else (mid, hi)
    ok = short <= hi + 1e-9; c, _ = astar(dataclasses.replace(cm, blocked=~ok, cost=np.where(ok, 1 + 400 * short, np.inf)), (int(sy), int(sx)), (int(gy), int(gx)))
    if c is None:
        return None
    c = np.array(c); s = short[c[:, 0], c[:, 1]]; i = int(np.argmax(s)); y, x = c[i]
    return dict(path=np.stack(sp.centre_of(c[:, 0], c[:, 1]), 1), at=np.array(sp.centre_of(y, x), float), short=float(s[i]), closed=bool(cm.occ[y, x]), free=2 * float(cm.dist[y, x]), need=2 * float(need[y, x]), fall=bool(film.sn.map.no_go and any(k[0][y, x] for k in film.sn.map.no_go.values())))


def true_map(film: Film, d, contact: bool):
    """The planning map of a robot that knows where everything truly is."""
    from nav.grid import rasterise_boxes
    from sim.nav_bridge import geom_boxes
    sn = film.sn; new = rasterise_boxes(sn.map.spec, geom_boxes(film.m, d, sorted(sn.new_geoms)), *sn.map.band); q = {n: float(d.qpos[a]) for n, a in zip(sn.joint_names, sn.q_adr)}; sn.map.set_obstacles(lambda: new)
    try:
        return sn.map.current(contact=contact, doors=q)[1]
    finally:
        sn.map.set_obstacles(sn.obstacles.solid)


def true_route(film: Film, d, a, b):
    from nav.planner import plan
    for contact in (False, True):
        r = plan(true_map(film, d, contact), a[:2], b[:2])
        if r.ok:
            return r
    return None


def near_what(film: Film, d, at, r=0.45) -> str | None:
    """The nearest door, or thing that is not in the house model, at a place."""
    from sim.nav_bridge import geom_points
    best = (r, None)
    for D in film.sn.map.doors:
        for P in D.leaf_at(float(film.joint(D.name, film.T[-1])[0])):
            e = np.concatenate([np.linspace(P[i], P[(i + 1) % len(P)], 12) for i in range(len(P))]); q = float(np.hypot(*(e - at).T).min()); best = min(best, (q, "the " + plain(D.name)), key=lambda x: x[0])
    for g in film.sn.new_geoms:
        q = float(np.hypot(*(geom_points(film.m, d, g)[:, :2] - at).T).min()); n = mujoco.mj_id2name(film.m, mujoco.mjtObj.mjOBJ_BODY, int(film.m.geom_bodyid[g])); best = min(best, (q, "the " + thing(film, n)), key=lambda x: x[0])
    return best[1]


def room_of(at) -> str | None:
    from sim.nav_bridge import house_data
    y = house_data(); s = (y.get("start") or {}).get("storey")
    for q in y.get("rooms") or []:
        if q.get("storey", s) == s and cv2.pointPolygonTest(np.array(q["outline"], np.float32).reshape(-1, 1, 2), (float(at[0]), float(at[1])), False) >= 0:
            return plain(q["name"])
    return None


# ---- the sheet ---------------------------------------------------------------------------------------------------------------------------------------
class Sheet:
    def __init__(self, title: str, sub: str):
        self.im = Image.new("RGB", (W, H), "white"); self.d = ImageDraw.Draw(self.im); self.d.text((30, 18), title, INK, font(34, True)); self.d.text((30, 64), sub, SOFT, font(21))

    def head(self, x, y, t) -> None:
        self.d.text((x, y), t, INK, font(22, True))

    def put(self, img, x, y, w, h) -> None:
        im = img if isinstance(img, Image.Image) else Image.fromarray(img); self.im.paste(im if im.size == (w, h) else fill(im, w, h), (x, y)); self.d.rectangle((x, y, x + w, y + h), outline=LINE)

    def key(self, x, y, rows) -> int:
        """rows: (colour, text), or (None, text) for a bold line. Long lines are broken."""
        for c, t in rows:
            f = font(20, c is None); x0 = x if c is None else x + 30
            if c is not None:
                self.d.ellipse((x + 4, y + 6, x + 20, y + 22), fill=c)
            for l in wrap(self.d, t, f, W - 30 - x0):
                self.d.text((x0, y), l, INK, f); y += 27
        return y


def wrap(d, t, f, w) -> list[str]:
    out = [""]
    for q in t.split():
        n = (out[-1] + " " + q).strip()
        if d.textlength(n, f) > w and out[-1]:
            out.append(q)
        else:
            out[-1] = n
    return out


def fill(im: Image.Image, w, h) -> Image.Image:
    """Cut to the shape w x h round the middle, then scaled."""
    a, b = im.size; s = max(w / a, h / b); cw, ch = w / s, h / s; return im.resize((w, h), Image.LANCZOS, box=((a - cw) / 2, (b - ch) / 2, (a + cw) / 2, (b + ch) / 2))


def walked(film: Film, upto=math.inf) -> list[np.ndarray]:
    """The true way of the robot, cut where it was moved by hand."""
    K = [k for k in film.ticks if k["t"] <= upto]; J = film.jumps(); out = []; cut = [-math.inf, *J, math.inf]
    return [np.array([k["xy"][:2] for k in K if a <= k["t"] < b]) for a, b in zip(cut[:-1], cut[1:])]


def compared(film: Film, t: float) -> dict | None:
    """The last view the robot compared with its map before t: its points in the world at the position the robot believed in, and which of them fit the map."""
    import open3d as o3d
    V = [v for v in film.views if v[6] <= t + 1e-6] or list(film.views)[:1]
    if not V or film.stack is None:
        return None
    _, taken, left, depth, R, p, _ = V[-1]; mm = film.stack.matcher; K = film.stack.rig.cam.K; q = mm.live_cloud(depth.astype(np.float32) / 1000, K)
    out = dict(left=left, K=K, q=q, t=taken, W=np.zeros((0, 3)), hit=np.zeros(0, bool))
    if len(q):
        X = q @ R.T + p; n = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(mm.ref.P)); n.knn_index(); _, d2 = n.knn_search(o3d.core.Tensor(X), 1); out.update(W=X, hit=d2.numpy()[:, 0] < 0.05 ** 2)
    return out


def camera_picture(v: dict | None, w, h, colours=None):
    if v is None:
        im = Image.new("RGB", (w, h), (248, 248, 248)); ImageDraw.Draw(im).text((20, 20), "no camera picture in this walk", SOFT, font(20)); return im
    L = cv2.cvtColor(v["left"], cv2.COLOR_GRAY2RGB)
    if colours is not None and len(v["q"]):
        q, K = v["q"], v["K"]; o = L.copy(); a, b = q[:, 0] / q[:, 2] * K.fx + K.cx, q[:, 1] / q[:, 2] * K.fy + K.cy
        for i in colours[1]:
            cv2.circle(o, (int(a[i]), int(b[i])), max(2, L.shape[1] // 260), tuple(int(c) for c in colours[0][i]), -1)
        L = cv2.addWeighted(o, 0.65, L, 0.35, 0)
    return fill(Image.fromarray(L), w, h)


def graph(w, h, t, y, unit: str, marks=(), spans=(), limit=None) -> Image.Image:
    """One line over time; seconds before and after the event on the axis."""
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im); f = font(17); L, R, T, B = 74, w - 20, 34, h - 38; hi = max(float(np.max(y)) * 1.15, limit[0] * 1.15 if limit else 0, 1e-6); lo = min(0.0, float(np.min(y)) * 1.15)
    X = lambda v: L + (v - t[0]) / max(t[-1] - t[0], 1e-6) * (R - L); Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    for a, b, c in spans:
        d.rectangle((X(a), T, max(X(b), X(a) + 4), B), fill=c)
    step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if (hi - lo) / s <= 5)
    for v in np.arange(math.ceil(lo / step) * step, hi, step):
        d.line((L, Y(v), R, Y(v)), fill=(232, 234, 238)); s = f"{v:g} {unit}"; d.text((L - 8 - d.textlength(s, f), Y(v) - 12), s, SOFT, f)
    n = next(n for n in (1, 2, 5, 10, 20, 60) if (t[-1] - t[0]) / n <= 9)
    for v in range(math.ceil(t[0] / n) * n, math.floor(t[-1]) + 1, n):
        s = f"{v:+d} s" if v else "0"; d.text((X(v) - d.textlength(s, f) / 2, B + 8), s, SOFT, f); d.line((X(v), B, X(v), B + 5), fill=SOFT)
    if limit:
        d.line((L, Y(limit[0]), R, Y(limit[0])), fill=RED, width=2); d.text((L + 8, Y(limit[0]) - 25), limit[1], RED, f)
    d.line([(X(a), Y(b)) for a, b in zip(t, y)], fill=BLUE, width=4, joint="curve"); d.line((L, B, R, B), fill=INK, width=2)
    for v, s in marks:
        d.line((X(v), T, X(v), B), fill=INK, width=2); q = d.textlength(s, f); d.text((min(max(X(v) - q / 2, L), R - q), T - 28), s, INK, f)
    return im


def side_view(w, h, v, pt, yaw, colour, order) -> Image.Image:
    B = Image.new("RGB", (w, h), (248, 248, 248)); d = ImageDraw.Draw(B); X = v["W"]; r = (X[:, :2] - pt[:2]) @ np.array([math.cos(yaw), math.sin(yaw)]); gx = lambda q: 60 + q * w / 3.6; gz = lambda q: h - 85 - q * 170
    for i in order:
        a, b = gx(r[i]), gz(X[i, 2]); d.ellipse((a - 1.5, b - 1.5, a + 1.5, b + 1.5), fill=tuple(int(c) for c in colour[i]))
    d.line((0, gz(0), w, gz(0)), fill=INK, width=3); d.rectangle((gx(0) - 14, gz(0.55), gx(0) + 14, gz(0)), fill=BLUE); d.text((gx(0) - 26, gz(0.55) - 26), "robot", BLUE, font(18, True)); d.text((w - 160, gz(0) + 50), "under the floor", SOFT, font(18)); return B


def measure_of(film: Film, part: str) -> tuple[str, float]:
    """('cm' or 'deg', factor) of a moving part."""
    j = mujoco.mj_name2id(film.m, mujoco.mjtObj.mjOBJ_JOINT, part); return ("cm", 100.0) if film.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else ("deg", math.degrees(1))


def limb_name(n: str | None) -> str:
    n = n or ""; side = "left " if "left" in n else "right " if "right" in n else ""; return "its " + side + ("arm" if "arm" in n else "foot" if "ankle" in n else "leg" if "leg" in n else "body")


LADDER = (("stopped: ", "stops: "), ("step 1: replanned", "takes another way"), ("step 1", "looks for another way"), ("step 2: looking around", "looks around"), ("step 2: backing up", "backs up"), ("step 2", "looks around"), ("step 3", "tries another way"),
          ("step 4: pushing", "pushes"), ("blocked: ", 'says "blocked": '))


def said(w: str) -> str:
    for a, b in LADDER:
        if w.startswith(a):
            return (b + w[len(a):]).replace("_", " ").replace("object #", "new thing ")
    return w.replace("_", " ")


class Story:
    """Everything the sheet and the video need of one failed walk."""

    def __init__(self, film: Film, r: dict, house: str):
        sn = film.sn; home = set() if film.case.get("place") is None else set(film.case["place"]); m = film.m; moc = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in sn.static_geoms if m.geom_bodyid[g] and m.body_mocapid[m.geom_bodyid[g]] >= 0}; sn.part_names_home = moc
        self.film, self.r, self.house = film, r, house; self.e = e = what_happened(film, r); self.J = film.jumps(); self.t0 = film.t0 or film.ticks[0]["t"]; self.k = film.tick_at(e.t); self.goal = np.array(r["goal"][:2], float); self.pt = np.array(self.k["xy"][:2]); self.yaw = float(self.k["xy"][2])
        self.off = None if self.k["est"] is None else 100 * math.hypot(self.k["est"][0] - self.pt[0], self.k["est"][1] - self.pt[1]); self.room = room_of(self.pt); self.to = room_of(self.goal)
        self.paths = r.get("_paths") or []; self.hand = [j for j in self.J if j <= e.t]; self.part = None if e.part is None else plain(e.part); self.tint = {}
        if e.kind in ("touched", "moved"):
            self.tint = {g: (0.95, 0.55, 0.1, 0.55) for g in part_geoms(m, e.part)}
        if e.kind == "moved" or e.kind == "touched" and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, e.part) >= 0:
            self.unit, self.f = measure_of(film, e.part); self.q0 = float(film.joint(e.part, e.t - 0.1)[0]); T = np.array(film.T); q = self.f * np.abs(film.joint(e.part, T[T >= e.t - 0.1]) - self.q0); self.far = float(q.max()); self.t_far = float(T[T >= e.t - 0.1][int(np.argmax(q >= 0.98 * self.far))])
        else:
            self.unit = None
        self.title, self.sub = self.words()

    def words(self) -> tuple[str, str]:
        e, s = self.e, e_time(self.e.t - self.t0); inn = f" (room: {self.room})" if self.room else "" if self.film.sn.map.zone_at(*self.pt) else " (outside every room)"; r = self.r
        t = {"fell": f"The robot falls{inn}", "touched": f"The robot touches {the(self.part, self.film, e.part)}{inn}", "moved": f"The robot's {limb_name(e.limb)[4:]} moves {the(self.part, self.film, e.part)}{inn}", "lost": f'The robot says "lost"{inn}',
             "blocked": f'The robot says "blocked"{inn}', "stuck": f"The robot is stuck{inn}", "unreachable": f"The robot says there is no way to its goal" + (f" (room: {self.to})" if self.to else ""), "timeout": f"The robot runs out of time{inn}",
             "uncertain": f"The robot is too unsure of its position{inn}", "degraded": f"The robot's camera gives nothing{inn}", "error": "The test program broke off", "other": "The walk ended, but not as it should"}.get(e.kind, e.kind)
        a = {"unreachable": "It does not set off." if r.get("moved_m", 0) < 0.3 else f"{s} after it set off.", "moved": "It reached its goal, but this should not have moved." if r["status"] == "arrived" else ""}.get(e.kind, f"{s} after it set off.")
        return t, f"{a} House: {self.house}. Walk: {r['name']}{', repeat ' + str(r['rep']) if r.get('rep') else ''}."

    # ---- the rows of text, all counted ---------------------------------------------------------------------------------------------------------------
    def also(self) -> list:
        out = []
        if self.off is not None and self.e.kind not in ("unreachable",) and not self.hand:
            out.append((None, ("It was not really lost: its" if self.e.kind == "lost" and self.off < 10 else "Its") + (f" idea of its own position was {self.off:.0f} cm off." if self.off >= 1 else " idea of its own position was less than 1 cm off.")))
        if self.off is not None and self.hand:
            out.append((None, f"The test had lifted it and put it down somewhere else {self.e.t - self.hand[-1]:.0f} s before. It did not know: its idea of its own position was {self.off / 100:.1f} m off."))
        if self.e.kind == "other" or self.e.kind == "error":
            out.append((None, f"Result: {self.r.get('why') or self.r.get('reason')}"))
        return out


def far(s: Story, t: float) -> str:
    q = s.f * abs(float(s.film.joint(s.e.part, t)[0]) - s.q0); return f"{q:.1f} {s.unit}" if q < 3 else f"{q:.0f} {s.unit}"


def e_time(s: float) -> str:
    return f"{s:.1f} seconds" if s < 10 else f"{s:.0f} seconds"


def the(t, film: Film, raw) -> str:
    return t if t is None or t.startswith("the ") else "the " + (thing(film, raw) if any(raw == mujoco.mj_id2name(film.m, mujoco.mjtObj.mjOBJ_BODY, int(film.m.geom_bodyid[g])) for g in film.sn.new_geoms) else t)


def sheet(s: Story) -> tuple[Image.Image, tuple | None]:
    return (moving_sheet if s.e.kind in MOVING else still_sheet)(s)


def route_plan(s: Story, w, h, span=None, more=(), **kw) -> Plan:
    """The whole walk from above; with span, the part of it between two times."""
    film = s.film; tr = walked(film, math.inf if s.e.kind in ("moved", "touched") else s.e.t); pts = [s.r["start"][:2], s.goal, s.pt, *[p for t in tr for p in t[::20]], *[q for p in s.paths[:1] for q in p[::5]], *more]
    if span is not None:
        pts = [s.pt, *[k["xy"][:2] for k in film.ticks if span[0] <= k["t"] <= span[1]]]; kw = dict(pad=0.7, least=2.6, **kw)
    p = Plan(film, w, h, pts, **kw); d = film.at(s.e.t); p.doors(s.e.t); p.things(d)
    for q in s.paths[-1:]:
        p.line(q, (120, 165, 235), 4, dash=True)
    for t in tr:
        p.line(t, BLUE, 4)
    p.tag(s.r["start"], "start", SOFT) if np.hypot(*(np.array(s.r["start"][:2]) - s.pt)) > 0.3 and p.sees(s.r["start"]) else None; p.tag(s.goal, "goal", TEAL) if p.sees(s.goal) else None
    return p


def moving_sheet(s: Story):
    """Four pictures in a row, the way from above, and how the movement went over time."""
    film, e = s.film, s.e; S = Sheet(s.title, s.sub); iw = 385; ih = 350; st = Stage(film, 660, 600)
    try:
        start = max([film.T[0], *[j + 0.02 for j in s.hand]])
        if e.kind == "fell":
            T = [max(start, e.t - 1.0), max(start, e.t - 0.45), e.t, min(film.T[-1], e.t + 0.5)]
        elif s.unit:
            T = [max(start, e.t - 0.6), e.t, min(e.t + 1.0, (e.t + s.t_far) / 2) if s.t_far - e.t > 0.15 else e.t + 0.1, min(film.T[-1], max(s.t_far, e.t + 0.25) + 0.3)]
        else:
            T = [max(start, e.t - 0.8), max(start, e.t - 0.3), e.t, min(film.T[-1], e.t + 0.5)]
        T = list(np.maximum.accumulate(T)); mid = look_at(s); view = st.find([e.t, *([T[0], min(e.t + 0.5, film.T[-1])] if e.kind == "fell" else [T[0]])], mid, extra=() if e.point is None else (e.point,), facing=s.yaw, dists=(1.5, 1.25, 1.9))
        lab = {"fell": ("", "", "counted as fallen", ""), "moved": ("before", "the arm touches it", "", "afterwards")}.get(e.kind, ("before", "", "the touch", "afterwards")) if not (e.kind == "touched" and s.unit) else ("before", "the touch", "", "afterwards")
        S.head(30, 106, "1  What happened")
        for i, t in enumerate(T):
            x = 30 + i * (iw + 13); d = film.at(t); S.put(st.shot(d, mid(t), view, s.tint, e.point if e.kind != "fell" and abs(t - e.t) < 0.15 else None), x, 140, iw, ih); dt = t - e.t; w = f"{abs(dt):.1f} s {'before' if dt < 0 else 'later'}" if abs(dt) > 0.04 else "the moment"
            extra = f", moved {far(s, t)}" if s.unit and dt > 0.04 else ""; S.d.text((x, 140 + ih + 6), (w if not lab[i] else f"{lab[i][0].upper()}{lab[i][1:]} ({w})" if w != "the moment" else f"{lab[i][0].upper()}{lab[i][1:]}") + extra, INK, font(18, True))
    finally:
        st.close()
    y = 546; S.head(30, y, "2  The whole way from above"); p = route_plan(s, 780, 560)
    p.robot(s.pt, s.yaw)
    if e.point is not None:
        p.tag(e.point, "touched here", RED)
    S.put(p.im, 30, y + 34, 780, 560)
    t = np.array(film.T); k = (t >= max(start, e.t - 3)) & (t <= min(film.T[-1], max(e.t + 2.5, getattr(s, "t_far", 0) + 1))); tt = t[k]
    if s.unit:
        S.head(830, y, f"3  How far {the(s.part, film, e.part)} moved"); g = graph(780, 270, tt - e.t, s.f * np.abs(film.joint(e.part, tt) - s.q0), s.unit, marks=[(0, "first touch")], spans=[(q["t"] - 0.04 - e.t, q["t"] - e.t, (255, 205, 160)) for q in film.ticks if tt[0] <= q["t"] <= tt[-1] and any(p.endswith("->" + e.part) for _, p in q["touched"])])
    else:
        S.head(830, y, "3  How far the robot leans over"); K = [q for q in film.ticks if tt[0] <= q["t"] <= tt[-1]]; g = graph(780, 270, np.array([q["t"] - e.t for q in K]), np.array([q["tilt"] for q in K]), "deg", marks=[(0, "fallen" if e.kind == "fell" else "first touch")])
    S.put(g, 830, y + 34, 780, 270); S.key(830, y + 322, [*s.rows_moving(), (BLUE, "blue line: the way it really walked; dashed: the last way it planned"), (BROWN, "brown: doors as they stood")]); return S.im, view


def rows_moving(s: Story) -> list:
    e, film = s.e, s.film; out = []
    if s.unit:
        n = sum(any(p.endswith("->" + e.part) for _, p in q["touched"]) for q in film.ticks); over = max((q["t"] for q in film.ticks if any(p.endswith("->" + e.part) for _, p in q["touched"])), default=e.t); free = film.m.dof_frictionloss[film.m.jnt_dofadr[mujoco.mj_name2id(film.m, mujoco.mjtObj.mjOBJ_JOINT, e.part)]] == 0
        out += [(None, f"{limb_name(e.limb).capitalize()} touched it and it moved {s.far:.0f} {s.unit}. It was touched for {0.04 * n:.2f} s." + (f" Then it went on by itself for {s.t_far - over:.0f} s" + (": this house model gives it no friction." if free else ".") if s.t_far - over > 0.5 else "")), (ORANGE, "orange in the pictures: the part that moved; red dot: where it was touched")]
    elif e.kind == "touched":
        out += [(None, f"Touched with {limb_name(e.limb)}."), (ORANGE, "orange in the pictures: what it touched; red dot: where")]
    if e.kind == "fell":
        if s.hand:
            out.append((None, f"The test lifted the robot {e.t - s.hand[-1]:.1f} s before and put it down somewhere else, in the middle of a step."))
        near = [(c, p) for q in film.ticks if (s.hand[-1] if s.hand else e.t - 1.5) <= q["t"] <= e.t for c, p in q["touched"]]; parts = sorted({p.split("->")[1] for _, p in near})
        out.append((None, f"Before it fell it touched: {', '.join(the(plain(p), film, p) for p in parts)}." if parts else "Before it fell it touched nothing but the floor."))
    return out + (s.also() if not s.hand else [])


Story.rows_moving = rows_moving


def look_at(s: Story):
    """Where the outside view points: between the robot and the touch, at the moment itself."""
    at = lambda t: s.film.stagepoint(s.film.at(t)).copy(); p = at(s.e.t)
    if s.e.kind == "fell" and at(max([s.e.t - 1.0, *[j + 0.02 for j in s.hand]]))[2] - p[2] > 0.5:
        return at                              # it drops off an edge: the camera goes down with it
    c = p if s.e.point is None else 0.6 * p + 0.4 * s.e.point
    return lambda t: c                         # the camera stands still: one that walks along goes through walls and doors


def _stagepoint(self, d) -> np.ndarray:
    p = d.xpos[self.w.torso].copy(); lo = min(float(d.geom_xpos[g][2]) for g in self.w.feet); return np.array([p[0], p[1], (p[2] + lo) / 2 + 0.05])


Film.stagepoint = _stagepoint


def still_sheet(s: Story):
    """The robot at that moment, its camera (or the place where the way ends), the way from above, and a close look."""
    film, e, pt = s.film, s.e, s.pt; S = Sheet(s.title, s.sub); d = film.at(e.t); lost = e.kind in ("lost", "uncertain", "degraded"); v = compared(film, e.t); bot = None; rows: list = []; free_way = None
    if not lost:
        cm = film.sn.map.current(contact=True)[1]; bot = None if s.hand else narrowest(film, cm, pt, s.goal); region = None; here = cm.spec.cell_of(*pt)
        if not cm.blocked[here]:
            region = cm.comp == cm.comp[here]
        else:
            from nav.planner import nearest_free
            f = nearest_free(cm, pt, 0.3); region = None if f is None else cm.comp == cm.comp[f[:2]]
        if film.stack is not None and not s.hand:
            free_way = true_route(film, d, pt, s.goal); film.sn.map.current()
    from nav.planner import plan
    open_ = not lost and plan(cm, pt, s.goal).ok; edge = None
    if bot is not None and not open_ and not bot["closed"]:      # does the way only end because the robot keeps its distance from an edge?
        full = ("drop", "step", "stairs"); edge = next((k for k in full if plan(film.sn.map.current(contact=True, no_go=tuple(q for q in full if q != k))[1], pt, s.goal).ok), None); film.sn.map.current()
    S.head(30, 112, "1  The robot at that moment"); st = Stage(film, 1170, 660)
    try:
        mid = look_at(s); view = st.find([e.t], mid, facing=s.yaw); S.put(st.shot(film.at(e.t), mid(e.t), view), 30, 146, 780, 440)
        if e.kind == "unreachable" and bot is not None and not open_:
            S.head(830, 112, "2  The place where the way ends (red dot)"); P = np.array([*bot["at"], 0.12 + film.sn.map.floor_h[film.sn.map.spec.cell_of(*bot["at"])]]); v2 = spot_view(st, film.at(e.t), P); S.put(st.shot(film.at(e.t), P, v2, None, P), 830, 146, 780, 440)
    finally:
        st.close()
    if lost and v is not None and len(v["W"]):
        X, hit = v["W"], v["hit"]; below = X[:, 2] < -0.06; stand = X[:, 2] > 0.10; col = np.where(below[:, None], ORANGE, np.where(hit[:, None], GREEN, RED)); order = np.argsort(below * 1 + (~hit) * 1, kind="stable")
        S.head(830, 112, "2  What its camera measured"); S.put(camera_picture(v, 780, 440, (col, order)), 830, 146, 780, 440); S.head(830, 606, "4  From the side"); S.put(side_view(780, 300, v, pt, s.yaw, col, order), 830, 640, 780, 300)
        near = [q for q in X[np.hypot(*(X[:, :2] - pt).T) < 4][::40]]; p = Plan(film, 780, 480, [pt, s.goal, s.r["start"], *near], tight=False); p.doors(e.t)
        for i in order:
            if stand[i] or below[i]:
                a, b = p.px(X[i])[0]; p.d.ellipse((a - 2, b - 2, a + 2, b + 2), fill=tuple(int(c) for c in col[i]))
        p.things(film.at(e.t)); p.tag(s.r["start"], "start", SOFT); p.tag(s.goal, "goal", TEAL); p.robot(pt, s.yaw); S.head(30, 606, "3  From above"); S.put(p.im, 30, 640, 780, 480)
        a, b = int((stand & hit).sum()), int(stand.sum()); n = len(X)
        rows = [(GREEN, "green: fits the map"), (RED, "red: does not fit the map"), (ORANGE, "orange: under the floor, so it cannot be real"),
                (None, f"Of {n:,} measured points {b:,} stand up from the floor; {100 * a / max(b, 1):.0f} in 100 of those fit the map." if b else f"Of {n:,} measured points none stands up from the floor.")]
        S.key(830, 952, rows + s.also()); return S.im, view
    if e.kind != "unreachable" or bot is None or open_:
        S.head(830, 112, "2  What its camera saw (white dots: its own light)" if v is not None else "2  What its camera saw"); S.put(camera_picture(v, 780, 440), 830, 146, 780, 440)
    S.head(30, 606, "3  From above"); p = route_plan(s, 780, 480, more=[] if bot is None or open_ else [bot["at"]], region=region if not lost else None)
    marks = film.sn.obstacles.occupied() if film.stack is not None else None
    if marks is not None and marks.any():
        p.cells(marks, ORANGE)
    spot = None
    if bot is not None and not open_:
        p.tag(bot["at"], "the way ends here", RED); spot = bot["at"]
    if free_way is not None and e.kind != "unreachable":
        p.line(free_way.path, GREEN, 4, dash=True)
    p.robot(pt, s.yaw); S.put(p.im, 30, 640, 780, 480)
    S.head(830, 606, "4  The same, close up"); c = pt if spot is None or e.kind != "unreachable" else spot; q = Plan(film, 780, 300, [c], pad=0.1, least=2.9, region=region if not lost else None); q.doors(e.t); q.things(film.at(e.t))
    if marks is not None and marks.any():
        q.cells(marks, ORANGE)
    if free_way is not None and e.kind != "unreachable":
        q.line(free_way.path, GREEN, 4, dash=True)
    if spot is not None:
        q.tag(spot, "", RED)
    q.robot(pt, s.yaw, size=True) if np.hypot(*(pt - c)) < 1.6 else None
    if e.kind == "unreachable" and spot is not None:
        bar = max(bot["free"], 0.02); q.d.line((20, 280, 20 + bot["need"] * q.s, 280), fill=BLUE, width=6); q.label(26 + bot["need"] * q.s, 280, f"width the robot needs, {100 * bot['need']:.0f} cm", BLUE)
    S.put(q.im, 830, 640, 780, 300); gap = None if bot is None else near_what(film, film.at(e.t), bot["at"])
    L = list(dict.fromkeys(said(w) for _, w in s.r.get("ladder") or []))
    if L and e.kind in STOPPED:
        rows.append((None, "It " + ", then ".join(L[-4:]) + "."))
    if not lost and e.kind in STOPPED and cm.blocked[here]:
        rows.append((None, f"It stood {100 * float(cm.dist[here]):.0f} cm from the nearest thing, measured from its middle; it wants {100 * cm.params.r_full:.0f} cm."))
    if open_ and e.kind == "unreachable":
        rows.append((None, "From where it really stood a way was free on its map. This sheet cannot tell why it gave up."))
    elif open_ or s.hand:
        pass
    elif bot is None:
        rows.append((None, "On its map nothing leads to the goal."))
    elif not open_ and e.kind in ("unreachable", *STOPPED):
        rows.append((None, ("At the red dot the way is closed" if bot["closed"] else f"At the red dot the robot keeps its safety distance from {dict(drop='a drop', step='a step too high for it', stairs='the stairs')[edge]}; what is left is too narrow. Without that distance there would be a way" if edge else "At the red dot there is a drop, a step or a stair" if bot["fall"] else f"At the red dot about {100 * bot['free']:.0f} cm are free; the robot wants {100 * bot['need']:.0f} cm") + (f", beside {gap}." if gap else ".")))
    if s.hand:
        pass
    elif free_way is not None and e.kind != "unreachable":
        rows.append((None, "Green dashes: a way was still free, with everything drawn where it really stood."))
    elif film.stack is not None and not lost:
        rows.append((None, "Also with everything drawn where it really is, there is a way." if free_way is not None else "Also with everything drawn where it really is, there is no way."))
    key = [((190, 232, 202), "light green: where it can get to on its map")] + ([(PURPLE, "purple: things that are not in the house model")] if film.sn.new_geoms and any(d.geom_xpos[g][2] > -0.5 for g in film.sn.new_geoms) else []) + ([(ORANGE, "orange: new things the robot has noticed")] if marks is not None and marks.any() else []) + ([((225, 110, 110), "red and pink areas: edges and places it could fall")] if p.edge else [])
    S.key(830, 950, rows[:4] + s.also()[:1] * (len(rows) < 3 or bool(s.hand)) + key[:max(1, 6 - len(rows))] + ([(SOFT, film.note)] if film.note else [])); return S.im, view


def spot_view(st: Stage, d, P):
    """Looks at a place from where nothing stands between."""
    best = (-9.0, (0, 50, 2.2)); tops = [P + [0, 0, z] for z in (0.0, 0.3)] + [P + [0.25 * math.cos(a), 0.25 * math.sin(a), 0] for a in np.arange(0, 2 * math.pi, 1.05)]
    for el in (35, 50, 65):
        for dist in (2.2, 1.7):
            for az in range(0, 360, 20):
                a, b = math.radians(az), math.radians(el); eye = P - dist * np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), -math.sin(b)]); q = np.mean([st.clear(d, eye, t) for t in tops]) - 0.002 * abs(el - 45) - 0.05 * (dist < 2)
                if q > best[0]:
                    best = (q, (az, el, dist))
    return best[1]


# ---- the video ---------------------------------------------------------------------------------------------------------------------------------------
class Writer:
    """H.264 by ffmpeg where it is installed (plays everywhere), else what OpenCV can do."""

    def __init__(self, path: Path, w: int, h: int, fps: int):
        f = shutil.which("ffmpeg"); self.p = self.v = None
        if f:
            self.p = subprocess.Popen([f, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def add(self, a: np.ndarray) -> None:
        self.p.stdin.write(a.tobytes()) if self.p else self.v.write(a[:, :, ::-1])

    def close(self) -> None:
        if self.p:
            self.p.stdin.close()
            if self.p.wait():
                raise RuntimeError("ffmpeg failed")
        else:
            self.v.release()


def video(s: Story, path: Path, fps: int = 25) -> None:
    """Outside view and plan side by side: once at real speed, a fall or a touch then again four times slower."""
    film, e = s.film, s.e; end = film.T[-1]; first = max([film.T[0], *[j + 0.01 for j in s.hand]])
    if e.kind in STOPPED:
        a, b = max(first, (e.first or e.t - 4) - 3, e.t - 14), min(end, e.t + 1)
    else:
        a, b = max(first, e.t - 3), min(end, max(e.t, getattr(s, "t_far", e.t)) + 1.5, e.t + 5)
    parts = [(a, b, 1)] + ([(max(first, e.t - 0.5), min(b, max(e.t + 0.5, min(getattr(s, "t_far", 0) + 0.2, e.t + 1.2))), 4)] if e.kind in MOVING else [])
    VW, VH, top, foot, vw = 1280, 720, 56, 64, 800; vh = VH - top - foot; st = Stage(film, vw, vh); out = Writer(path, VW, VH, fps); base = route_plan(s, VW - vw, vh, span=(a, b))
    if e.point is not None:
        base.tag(e.point, "touched here", RED)
    mid = look_at(s); view = st.find([max(a, e.t - 0.6), e.t, min(b, e.t + 0.6)] if e.kind in MOVING else list(np.linspace(max(a, e.t - 5), b, 4)), mid, extra=() if e.point is None else (e.point,), facing=s.yaw, dists=(1.9, 1.5, 2.3)); L = [(s.t0 + t, said(w)) for t, w in s.r.get("ladder") or []]; last = None
    word = {"fell": "the fall", "touched": "the touch", "moved": "the touch"}.get(e.kind, "it gives up")
    try:
        for a_, b_, slow in parts:
            for t in np.arange(a_, b_, 1 / fps / slow):
                d = film.at(t); at = mid(t)
                im = Image.new("RGB", (VW, VH), "white"); D = ImageDraw.Draw(im); D.text((16, 9), s.title, INK, font(26, True)); im.paste(Image.fromarray(st.shot(d, at, view, s.tint, e.point if e.kind != "fell" and 0 <= t - e.t < 0.4 else None)), (0, top))
                q = Plan.__new__(Plan); q.__dict__.update(base.__dict__, im=base.im.copy(), used=[]); q.d = ImageDraw.Draw(q.im); k = film.tick_at(t); q.robot(k["xy"][:2], k["xy"][2]); im.paste(q.im, (vw, top)); D.line((vw, top, vw, top + vh), fill=LINE, width=2)
                now = [w for u, w in L if u <= t]; dt = t - e.t; txt = f"{abs(dt):.1f} s {'before ' + word if dt < 0 else 'after ' + word}" if abs(dt) >= 0.05 else word[0].upper() + word[1:]
                txt += f"   |   the test put it down here {t - s.hand[-1]:.1f} s ago" if s.hand and dt < 0 else f"   |   it {now[-1]}" if now and e.kind in STOPPED else f"   |   door moved {far(s, t)}" if s.unit and dt >= 0 else ""
                D.text((16, VH - foot + 15), txt, RED if 0 <= dt < 0.4 else INK, font(24, True)); sp = "real speed" if slow == 1 else f"slow motion, {slow} times slower"; D.text((VW - 16 - D.textlength(sp, font(22)), VH - foot + 17), sp, SOFT, font(22)); last = np.asarray(im); out.add(last)
            for _ in range(fps // 2):
                out.add(last)
    finally:
        st.close(); out.close()


# ---- from a flight recording ---------------------------------------------------------------------------------------------------------------------------
def from_flight(f: Path, r: dict) -> Film:
    """The film of an earlier walk, from its flight recording (sim/flight.py: the last 30 s). r: its line in the results. What the robot had noticed of new things is not in a recording:
    they are drawn where they truly stood."""
    import json
    from types import SimpleNamespace as NS
    from mcap.reader import make_reader
    import nav_eval as NE
    from nav.grid import rasterise_boxes
    from perception.mapmatch import MapMatcher, MatchParams
    from sensors.camera import Intrinsics
    from sensors.config import SensorConfig
    from sensors.replay import metadata, replay
    from sim.estimated import nav_config, reference_map, robot_model
    from sim.nav_bridge import fixed_glass, geom_boxes
    fl = metadata(f)["flight"]; g = lambda k: json.loads(fl[k]) if isinstance(fl[k], str) else fl[k]; case, t_end = g("case"), float(g("t")); script = None
    if "scenario" in r:
        import scenario_eval as SE
        NE.SCENE = SE.SCENE; SE._init(); script = SE.Script(NE._W, case); script.setup(None, None, None)
    else:
        from sim.house import HOUSE
        NE.SCENE = HOUSE.sensors
    w = NE._world(); m, d, sn, wk = w["m"], w["d"], w["sn"], w["w"]; sn.new_start(); film = Film(m, d, sn, wk, case); film.t0 = t_end - r["sim_s"]; ev = (case.get("event") or {}) if script else {}
    when = {k: film.t0 + t for t, k in r.get("script") or []}; change = min(when.values(), default=math.inf); now: dict = {}; c = sn.robot.centre_offset; last = {}; near = lambda a, t: a[min(a, key=lambda q: abs(q - t))] if a else None
    with open(f, "rb") as fh:
        for _, ch, msg in make_reader(fh).iter_messages(topics=["/truth/state", "/nav/state", "/estimate", "/truth/contacts"], log_time_order=True):
            q = json.loads(msg.data); t = q["stamp"]
            if ch.topic == "/truth/state":
                if script and t >= change and ev.get("type") in ("appear", "gone"):
                    script.put(ev["body"], ev["at"] if ev["type"] == "appear" else None); change = math.inf
                d.qpos[:] = q["qpos"]; d.time = t; film.keep()
            else:
                now.setdefault(t, {})[ch.topic] = q
    def true_pose(t):
        q = film.Q[int(np.clip(np.searchsorted(film.T, t), 0, len(film.T) - 1))][wk.bq:wk.bq + 7].astype(float); R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:] / np.linalg.norm(q[3:])); return q[:3], R.reshape(3, 3)
    for t, q in sorted(now.items()):
        if "/nav/state" in q:
            p, R = true_pose(t); xy = p[:2] + (R[:2, :2] @ c); yaw = math.atan2(R[1, 0], R[0, 0]); e = q.get("/estimate"); pairs = [tuple(x.split(": ", 1)) for x in (q.get("/truth/contacts") or {}).get("pairs", [])]; tilt = math.degrees(math.acos(min(1.0, R[2, 2])))
            last[t] = e; film.ticks.append(dict(t=t, xy=(*xy, yaw), est=None if e is None else (e["x"], e["y"], e["yaw"]), touched=set(pairs), counted=set(), fallen=q["/nav/state"]["status"] == "fell", tilt=tilt, status=q["/nav/state"]["status"]))
    sc = SensorConfig(); a, b = sc.get("d435i.resolution"); rb = robot_model(); mm = MapMatcher(reference_map(nav_config()), rb.cam, MatchParams()); mm.set_glass(fixed_glass(m)); film.stack = NS(matcher=mm, map_modes=("active",), rig=NS(cam=NS(K=Intrinsics.from_fovy(a, b, sc.get("d435i.depth_fov_deg")[1]))))
    for s in replay(f, topics=["/cam/ir_left", "/cam/depth"]):           # the camera's place: the true one, moved by the error of the estimate at that time
        if s.sensor == "d435i" and s.data.depth is not None and s.data.mode == "active" and s.stamp > t_end - 1.5:
            p, R = true_pose(s.stamp); k = film.tick_at(s.stamp)
            if k["est"] is None:
                continue
            x, y, yaw = k["est"]; da = yaw - k["xy"][2]; Z = np.array([[math.cos(da), -math.sin(da), 0], [math.sin(da), math.cos(da), 0], [0, 0, 1]]); R2 = Z @ R; p2 = np.array([x, y, p[2]]) + np.array([*(-(R2[:2, :2] @ c)), 0.0])
            film.views.append((s.stamp, s.stamp, s.data.left, (1000 * np.clip(s.data.depth, 0, 60)).astype(np.uint16), R2 @ rb.cam.R, p2 + R2 @ rb.cam.p, s.stamp + 0.15))
    new = rasterise_boxes(sn.map.spec, geom_boxes(m, film.at(t_end), sorted(sn.new_geoms)), *sn.map.band); sn.map.set_obstacles(lambda: new); film.cm = sn.map.current()[1]; film.note = "Drawn from the recording of the walk; what the robot itself had noticed is not in it." if sn.new_geoms else ""
    r["_paths"] = [g("path")] if fl.get("path") and g("path") else []; return film


def main():
    """Draws earlier failures from their flight recordings:  failure_pictures.py --house NAME RESULTS.jsonl FLIGHTS_DIR --out DIR [--only NAME ...]"""
    import argparse, json, sys
    ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]
    from sim.house import HOUSE
    ap = argparse.ArgumentParser(description=main.__doc__); ap.add_argument("results"); ap.add_argument("flights"); ap.add_argument("--out", required=True); ap.add_argument("--only", nargs="*"); a = ap.parse_args(); done = []
    for r in map(json.loads, open(a.results)):
        if r.get("pass") or a.only and r["name"] not in a.only:
            continue
        n = r["name"] + (f"__r{r['rep']}" if r.get("rep") is not None else ""); f = next(iter(sorted(Path(a.flights).glob(f"{n}__*.mcap"))), None)
        if f is None:
            print(f"{n}: no recording"); continue
        r["pictures"] = draw(from_flight(f, r), r, Path(a.out) / "pictures", HOUSE.name, n); done.append(r); print(n, r.get("picture_title"), r["pictures"], flush=True)
    print(index(Path(a.out), done, f"Failed walks, house {HOUSE.name}"))


# ---- for the test programs ---------------------------------------------------------------------------------------------------------------------------
def draw(film: Film | None, r: dict, out: Path, house: str, name: str) -> list[str]:
    """Sheet and video of a failed walk. A picture that cannot be drawn must not cost the result: the error is reported instead."""
    if film is None or not film.ticks:
        return []
    out = Path(out); out.mkdir(parents=True, exist_ok=True); done = []
    try:
        film.keep(); s = Story(film, r, house); im, _ = sheet(s); im.save(out / f"{name}.png"); done.append(str(out / f"{name}.png"))
        if s.e.kind in MOVING + STOPPED and film.ticks[-1]["t"] - film.ticks[0]["t"] > 1.0:
            video(s, out / f"{name}.mp4"); done.append(str(out / f"{name}.mp4"))
        r["picture_title"], r["picture_sub"] = s.title, s.sub
    except Exception as ex:
        import traceback
        r["picture_error"] = traceback.format_exc()[-1500:]; print(f"NO PICTURE of {name}: {type(ex).__name__}: {ex}", flush=True)
    return done


def index(out: Path, results: list[dict], head: str) -> Path | None:
    """One page with all sheets and videos of a test. results: finished runs with `pictures`."""
    out = Path(out) / "pictures"; R = [r for r in results if r.get("pictures")]
    if not R:
        return None
    L = [f"<!DOCTYPE html><meta charset='utf-8'><title>{html.escape(head)}</title><style>body{{font:18px 'Segoe UI',sans-serif;max-width:1240px;margin:30px auto;padding:0 20px;color:#1e2024}}img,video{{width:100%;border:1px solid #d2d4d8}}h2{{margin-top:56px}}</style><h1>{html.escape(head)}</h1>"]
    for r in R:
        L.append(f"<h2>{html.escape(r.get('picture_title') or r['name'])}</h2><p>{html.escape(r.get('picture_sub') or '')}</p>")
        for f in sorted(r["pictures"], key=lambda f: f.endswith(".png"), reverse=True):
            n = html.escape(Path(f).name); L.append(f"<a href='{n}'><img src='{n}'></a>" if f.endswith(".png") else f"<video src='{n}' controls loop muted></video>")
    f = out / "index.html"; f.write_text("\n".join(L), encoding="utf-8"); return f


if __name__ == "__main__":
    main()
