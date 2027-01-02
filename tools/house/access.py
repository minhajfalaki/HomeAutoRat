"""The access report: which rooms the robot reaches from the start, by which door it has to push, and why it does not reach the others (docs/house/STANDARD.md section 11). A house with unreachable rooms passes.

It uses the map and the inflation of the navigation itself (nav/navmap.py), on the house as the package describes it, and the robot's limits from config/robot_limits.yaml. Drops
and stairs are the no-go areas of that map (nav/ground.py). Only steps are worked out here, to say how high the one in the way is. It says where there is room to get to, not how often the robot succeeds."""
from __future__ import annotations

import json

import numpy as np
import yaml

from ground import DEEP, RES, UP, Ground, in_polygon, patches
from package import ROOT, House
from nav.costmap import components, distance_field
from nav.grid import Boxes, rasterise_boxes
from nav.navmap import MapConfig, NavMap, RobotFootprint
from sim.nav_bridge import floor_pieces, geom_boxes, house_marks, passage_doors

AREA = 0.25                 # m2 of places for the robot's centre from which a cut-off area is worth a line
ROOM = 0.05                 # m2 of a room it has to get to for "reachable"
CRACK = 0.02                # m: what is narrower is a wall, not a passage


def limits(path=ROOT / "config/robot_limits.yaml") -> dict: return yaml.safe_load(open(path, encoding="utf-8"))


class Access:
    def __init__(self, h: House, g: Ground, lim: dict):
        self.h, self.g, self.lim = h, g, lim; m = h.model; self.robot = r = RobotFootprint(**lim["footprint"], step=lim["step_m"]); band = (0.05, r.height + 0.1); flights = {f["name"] for f in h.y["stairs"]}; self.shut = [n for n, p in h.parts.items() if p["kind"] == "fixed" and p.get("passage")]
        self.names = list(h.moving); tread = lambda s: any(s.name.startswith(f"{f}_step_") for f in flights); raised = lambda s: s.owner == "static" and s.role in ("floor", "step") and s.V[:, 2].max() <= g.z + UP
        self.fix, self.move, self.lids, lifted = [], [], {n: [] for n in self.shut}, ([], [])
        for k, i in enumerate(h.geom_shape):                          # treads and raised floors are not walls here: they have a layer of their own
            s = h.shapes[i]
            if s.owner in self.lids: self.lids[s.owner].append(k)
            elif s.owner in h.moving: self.move.append(k)
            else: (lifted[1] if tread(s) else lifted[0] if raised(s) else self.fix).append(k)
        man = dict(parts=h.y["parts"]); self.doors = passage_doors(m, man, band); self.open = {n: float(max(h.moving[n]["range"], key=abs)) for n in self.names}; self.q0 = {n: float(h.moving[n]["initial_value"]) for n in self.names}
        self.nm = NavMap(geom_boxes(m, h.pose(), self.fix), self._movable, self.doors, r, MapConfig(), floor=floor_pieces(m, h.pose(), [k for k, i in enumerate(h.geom_shape) if h.shapes[i].owner == "static" and h.shapes[i].role not in ("furniture", "wall", "ceiling")], g.z + UP), marks=house_marks(h.y, r.step)); sp = self.nm.spec; iy, ix = np.mgrid[0:sp.ny, 0:sp.nx]; self.X, self.Y = sp.centre_of(iy, ix); a, b = g.cells(self.X + 1e-6, self.Y + 1e-6); ok = g.spec.inside(a, b)
        put = lambda M, fill: np.where(ok, M[np.clip(a, 0, g.spec.ny - 1), np.clip(b, 0, g.spec.nx - 1)], fill); H = put(np.where(g.solid, np.nan, g.H), -np.inf); H = np.where(put(g.covered, False), np.nan, H); self.stairs = self.nm.no_go["stairs"][0]; self.outline = put(g.inside, False)
        void = np.nan_to_num(H, nan=0.0, neginf=-1e3) < g.z - UP; self.void = self.nm.no_go["drop"][0] & ~self.stairs; near = lambda M, d: distance_field(M, RES, d + RES) <= d if M.any() else M
        S = np.zeros(sp.shape, bool); low = np.zeros(sp.shape, bool); self.step_h = np.zeros(sp.shape); F = np.where(np.isfinite(H) & ~void, H, np.nan)
        for ax in (0, 1):
            d = np.abs(np.diff(F, axis=ax)); d = np.nan_to_num(d); hit = d > lim["step_m"] + 1e-3; lo, hi = [slice(None)] * 2, [slice(None)] * 2; lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            for s in (tuple(lo), tuple(hi)): S[s] |= hit; self.step_h[s] = np.maximum(self.step_h[s], np.where(hit, d, 0))
        self.S = near(S & ~self.stairs, RES); self.S0 = S; self.ramp = np.zeros(sp.shape, bool)                  # each shape has one height on the robot's map, so it cannot use a ramp
        for c in g.mine("level_changes"):
            if c["kind"] == "ramp" and abs(c["height_m"]) > lim["step_m"]: self.ramp |= in_polygon(c["outline"], self.X, self.Y)
        # what the robot keeps its width away from: to its map, floor above the foot band is an obstacle like any other, and a lower ledge has the margin of nav/ground.py on top
        self.high, treads = (rasterise_boxes(sp, geom_boxes(m, h.pose(), L), *self.nm.band) for L in lifted); solid = self.high | treads
        self.edge = self.nm.no_go["step"][0] & ~self.ramp & (distance_field(solid, RES, 1.0) >= r.r_zone if solid.any() else True)
        self.start = h.y["start"]["pos"]

    def _movable(self, suppose=None):
        q = {**self.q0, **{k: v for k, v in (suppose or {}).items() if not k.startswith("!")}}; gone = {k[1:] for k in (suppose or {}) if k.startswith("!")}; d = self.h.pose(q); L = self.move + [k for n in self.shut if n not in gone for k in self.lids[n]]
        v = np.array([np.radians(q[n]) if self.h.moving[n]["kind"] == "hinge" else q[n] for n in self.names] + [float(n in gone) for n in self.shut]); hinge = np.array([self.h.moving[n]["kind"] == "hinge" for n in self.names] + [False] * len(self.shut), bool)
        return v, hinge, geom_boxes(self.h.model, d, L)

    def free(self, doors=(), relax=(), contact=True, r=None) -> np.ndarray:
        """Where the robot's centre may be. doors: opened as far as they go. relax: limits left out, of step, ramp, drop, stairs, narrow. r: instead of the robot's own width, any."""
        cm = self.nm.current(contact=contact, doors={("!" + n if n in self.lids else n): self.open.get(n, 1.0) for n in doors} or None, no_go=tuple(k for k in ("drop", "stairs") if k not in relax))[1]; any_width = "narrow" in relax or r is not None; r = CRACK if r is None else r; f = ~cm.occ & (cm.dist > r) if any_width else ~cm.blocked
        high, ledge = np.zeros_like(self.S), np.zeros_like(self.S)
        if "step" not in relax: f = f & ~(self.S & ~self.ramp); high |= self.high & self.S & ~self.ramp; ledge |= self.edge & (self.S | self.stairs)
        if "ramp" not in relax: f = f & ~self.ramp; high |= self.ramp
        full = self.robot.r_full
        if high.any(): d = distance_field(high, RES, full + RES); f = f & (d > r if any_width else d >= (np.where(cm.zone > 0, self.robot.r_zone, full) if contact else full))
        if ledge.any(): d = distance_field(ledge, RES, full + 1.0); f = f & (d > r if any_width else d >= full + self.nm.cfg.ground.margin)
        return f & (self.outline | self.stairs)

    def reach(self, f) -> np.ndarray:
        """What of it hangs together with the start."""
        near = f & (np.hypot(self.X - self.start[0], self.Y - self.start[1]) < 0.3)
        if not near.any(): return np.zeros_like(f)
        c = components(~f); d = np.where(near, np.hypot(self.X - self.start[0], self.Y - self.start[1]), np.inf); return c == c[np.unravel_index(np.argmin(d), d.shape)]

    def pushes(self, d, R) -> bool:
        """nav/recovery.py pushes hinged doors that swing away from it: is there room to do so on this side, from the reached places R?"""
        if d.kind != "hinge": return False
        z = next(z for z in self.nm.zones if z.name == d.name); far = max(d.q_range, key=abs); v = np.vstack(d.leaf_at(far)).mean(0) - np.vstack(d.leaf_at(0.0)).mean(0); n = z.normal * (1 if v @ z.normal > 0 else -1); p = z.centre - 0.6 * n
        return bool((R & (np.hypot(self.X - p[0], self.Y - p[1]) < 0.3) & ((self.X - z.centre[0]) * n[0] + (self.Y - z.centre[1]) * n[1] < -0.2)).any())

    def why(self, T, pushed) -> list[dict]:
        """The fewest limits that together keep the robot from a target. A door it can push but that leads nowhere because of something else is not one of them."""
        pushed = [*pushed, *(d.name for d in self.doors if d.name not in pushed and abs(self.q0[d.name] - self.open[d.name]) > 0.1 * abs(self.open[d.name]) and self.pushes(d, self.R))]
        shut = [d.name for d in self.doors if d.name not in pushed and abs(self.q0[d.name] - self.open[d.name]) > 0.1 * abs(self.open[d.name])] + self.shut; items = ["narrow", "stairs", "drop", "ramp", "step"] + shut
        ok = lambda L, r=None: bool((self.reach(self.free([*pushed, *(x for x in L if x in shut)], [x for x in L if x not in shut], r=r)) & T).any())
        if not ok(items): return [dict(reason="no way there")]
        for x in list(items):
            if ok([y for y in items if y != x]): items.remove(x)
        out = []
        for x in items:
            if x == "narrow":
                rest = [y for y in items if y != x]; lo, hi = 0.0, self.robot.r_full
                for _ in range(7): mid = (lo + hi) / 2; lo, hi = (mid, hi) if ok(rest, mid) else (lo, mid)
                # the map measures from the middle of a cell and so up to one cell short
                out.append(dict(reason="too narrow", gap_m=round(min(2 * lo + RES, 2 * self.robot.r_full - 0.01), 2), needs_m=round(2 * self.robot.r_full, 2), needs_in_doorways_m=round(2 * self.robot.r_zone, 2)))
            elif x == "step":                                                # the lowest step limit that would be enough
                hs = np.unique(self.step_h[self.S0].round(3)); S = self.S; need = None; rest = [y for y in items if y != x]
                for k in hs:
                    M = self.S0 & (self.step_h > k + 5e-4); self.S = distance_field(M, RES, 2 * RES) <= RES if M.any() else M
                    if ok(rest): need = float(k); break
                self.S = S; out.append(dict(reason="step too high", step_m=need, crosses_m=self.lim["step_m"]))
            elif x in shut: out.append(dict(reason="door does not open" if x in self.lids else "sliding door, which the robot cannot open" if self.h.moving[x]["kind"] == "slide" else "door swings towards the robot", door=x))
            else: out.append(dict(reason="ramp, which the robot's map cannot use yet" if x == "ramp" else x))
        return out

    def run(self) -> dict:
        h, y = self.h, self.h.y; pushed: list = []; R0 = R = self.reach(self.free()); sp = self.nm.spec
        while True:                                                         # push what can be pushed, as long as it leads somewhere
            for d in self.doors:
                if d.name in pushed or abs(self.q0[d.name] - self.open[d.name]) <= 0.1 * abs(self.open[d.name]) or not self.pushes(d, R): continue
                N = self.reach(self.free([*pushed, d.name]))
                if (N & ~R).sum() * RES ** 2 > ROOM: pushed.append(d.name); R = R | N; break
            else: break
        strict = self.reach(self.free(pushed, contact=False)); free = self.free(pushed); self.R0, self.R, self.cut = R0, R, []; rooms = []; used = lambda T: [n for n in pushed if not (self.reach(self.free([k for k in pushed if k != n])) & T).any()]
        for r in y["rooms"]:
            e = dict(room=r["name"], storey=r["storey"])
            if r["storey"] != self.g.st["name"]: rooms.append({**e, "status": "not reachable", "why": [dict(reason="stairs")] if y["stairs"] else [dict(reason="no way there")]}); continue
            I = in_polygon(r["outline"], self.X, self.Y); a = lambda M: round(float((M & I).sum() * RES ** 2), 2); e.update(area_m2=a(I), robot_centre_m2=a(R))
            if a(R) < ROOM:
                T = I & (free if a(free) >= ROOM else self.free(pushed, ("narrow", "step", "ramp", "drop", "stairs"))); w = [dict(reason="too narrow", needs_m=round(2 * self.robot.r_full, 2))] if not T.any() else self.why(T, pushed); rooms.append({**e, "status": "not reachable", "why": w})
            elif a(R0) >= ROOM: rooms.append({**e, "status": "reachable", **({"arms_may_touch": True} if a(strict) < ROOM else {})})
            else: rooms.append({**e, "status": "reachable by pushing a door", "doors": used(I & R)})
        for p in patches(free & ~R & self.outline, AREA):
            c = np.argwhere(p); i = tuple(c[np.argmin(np.hypot(*(c - c.mean(0)).T))]); at = [round(float(self.X[i]), 2), round(float(self.Y[i]), 2)]; self.cut.append((p, at, dict(at=at, room=next((r["name"] for r in y["rooms"] if r["storey"] == self.g.st["name"] and in_polygon(r["outline"], *at)), None), robot_centre_m2=round(float(p.sum() * RES ** 2), 2), why=self.why(p, pushed))))
        return dict(robot=self.lim["robot"], limits=dict(width_m=round(2 * self.robot.r_full, 3), width_in_doorways_m=round(2 * self.robot.r_zone, 3), step_m=self.lim["step_m"], climbs_stairs=self.lim["climbs_stairs"]), start_free=bool(R0.any()), pushed_doors=pushed, rooms=rooms, cut_off=[c for _, _, c in self.cut],
                    note="Room to get there, on the described house. Not a success rate: that is measured by letting the robot walk (6e).")

    def plan(self, rep: dict, path) -> None:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import ListedColormap; from matplotlib.patches import Patch, Polygon
        cm = self.nm.current(contact=True)[1]; inside = self.outline; C = np.zeros(inside.shape, int); C[inside] = 1; C[self.R & self.R0 & inside] = 2; C[self.R & ~self.R0 & inside] = 3
        for p, _, _ in self.cut: C[p] = 4
        C[(self.stairs | self.void) & (inside | self.stairs)] = 5; C[self.nm.static_occ] = 6; C[cm.occ & ~self.nm.static_occ] = 7
        col = ["#ffffff", "#e9e9e6", "#0aac23", "#fbb315", "#dc3c3d", "#ffffff", "#474747", "#9a9a96"]; name = {1: "too close to something, or an edge", 2: "reachable", 3: "reachable by pushing a door", 4: "cut off", 5: "stairs or drop: no-go", 6: "walls and furniture", 7: "doors as they start"}
        P = np.vstack([r["outline"] for r in self.h.y["storeys"] if r["name"] == self.g.st["name"]]); lo, hi = P.min(0) - 0.4, P.max(0) + 0.4; w = 8.0; ht = w * (hi[1] - lo[1]) / (hi[0] - lo[0]); fig, ax = plt.subplots(figsize=(w, min(max(ht, 3.5), 14) + 1.2)); sp = self.nm.spec
        ax.imshow(C, origin="lower", extent=(sp.x0, sp.x0 + sp.nx * RES, sp.y0, sp.y0 + sp.ny * RES), cmap=ListedColormap(col), vmin=-0.5, vmax=7.5, interpolation="nearest"); plt.rcParams["hatch.linewidth"] = 0.6
        for k, ha in ((3, ".."), (4, "//"), (5, "xx")):
            if (C == k).any(): ax.contourf(self.X, self.Y, (C == k).astype(float), levels=[0.5, 1.5], colors="none", hatches=[ha])
        def label(r):
            I = in_polygon(r["outline"], self.X, self.Y) & ~cm.occ; c = np.asarray(r["outline"], float).mean(0) if not I.any() else np.array([self.X[I].mean(), self.Y[I].mean()]); return c
        for r, e in zip(self.h.y["rooms"], rep["rooms"]):
            if r["storey"] != self.g.st["name"]: continue
            ax.add_patch(Polygon(r["outline"], fill=False, ec="#0b0b0b", lw=0.8, ls=(0, (4, 3)))); t = {"reachable": "✓ reachable", "not reachable": "✗ " + "\n".join(said(w) for w in e.get("why", [])), "reachable by pushing a door": "↦ push " + ", ".join(e.get("doors", []))}[e["status"]]
            ax.text(*label(r), f"{r['name']}\n{t}", ha="center", va="center", fontsize=7.5, color="#0b0b0b", bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#c2c2c2", lw=0.6, alpha=0.92))
        for d in self.mark(): ax.plot(*np.asarray(d["line"], float).T, color="#dc3c3d", lw=2.5)
        ax.plot(*self.start, marker="o", ms=9, mfc="#ffffff", mec="#0b0b0b", mew=2); ax.annotate("start", self.start, xytext=(8, 6), textcoords="offset points", fontsize=8, color="#0b0b0b", bbox=dict(fc="#ffffff", ec="none", alpha=0.8, pad=1)); ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal"); ax.set_title(f"{self.h.y['name']}, storey {self.g.st['name']}: where {rep['robot']} can get to", loc="left", fontsize=11, color="#0b0b0b")
        ax.tick_params(labelsize=7, color="#c2c2c2"); ax.set_xlabel("x, m", fontsize=8); ax.set_ylabel("y, m", fontsize=8); [s.set_color("#c2c2c2") for s in ax.spines.values()]
        ax.legend(handles=[Patch(fc=col[k], ec="#0b0b0b", lw=0.5, hatch={3: "...", 4: "///", 5: "xxx"}.get(k), label=name[k]) for k in (2, 3, 4, 5, 1, 6, 7) if (C == k).any()], loc="upper left", bbox_to_anchor=(0, -0.09), ncol=3, fontsize=7.5, frameon=False); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)

    def mark(self): return self.g.mine("drops")


def said(w: dict) -> str:
    """A reason in words."""
    r = w["reason"]
    if r == "too narrow": return f"too narrow: {100 * w['gap_m']:.0f} cm free, needs {100 * w['needs_m']:.0f} cm" if "gap_m" in w else f"too narrow everywhere: needs {100 * w['needs_m']:.0f} cm"
    if r == "step too high": return f"step too high{': ' + format(1e3 * w['step_m'], '.0f') + ' mm' if w['step_m'] else ''}, crosses {1e3 * w['crosses_m']:.0f} mm"
    return f"{r}: {w['door']}" if "door" in w else r
