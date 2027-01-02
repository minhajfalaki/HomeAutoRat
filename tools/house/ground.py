"""The floor of a house package, looked at from above: where there is one, how high it is, and every edge one could fall down (rules S2 to S5, T4, T5)."""
from __future__ import annotations

import numpy as np
import open3d as o3d

from nav.costmap import components, distance_field
from nav.grid import GridSpec

RES = 0.025                       # m, the cells of the navigation map
UP = 0.30                         # m above the storey floor the look down starts: what is lower can be floor, what is higher stands in the way
CLEAR = 1.15                      # m of free height that makes a place one can stand on
DEEP = 4.0                        # m: nothing found within this counts as no floor at all
FLOOR_TOL, DROP, WALL = 0.005, 0.03, 1.6      # m: S2, S3; a barrier at least WALL high cannot be fallen over
OUTLINE_TOL = 0.05
BARRIER = (0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4, WALL)      # m above the floor where a barrier is looked for


def in_polygon(P, X, Y) -> np.ndarray:
    P = np.asarray(P, float); r = np.zeros(np.shape(X), bool)
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):
        if y0 != y1: r ^= ((y0 > Y) != (y1 > Y)) & (X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    return r


def to_line(P, X, Y, closed=True) -> np.ndarray:
    """Distance to a polyline or outline."""
    P = np.asarray(P, float); Q = np.roll(P, -1, 0) if closed else P[1:]; best = np.full(np.shape(X), np.inf)
    for a, b in zip(P if closed else P[:-1], Q):
        u = b - a; L = max(u @ u, 1e-12); t = np.clip(((X - a[0]) * u[0] + (Y - a[1]) * u[1]) / L, 0, 1); best = np.minimum(best, np.hypot(X - a[0] - t * u[0], Y - a[1] - t * u[1]))
    return best


class Scene:
    """Triangles with an owner index each, for ray casting. Solid shapes: faces turned outwards, so that a ray that first meets a back face started inside one."""
    def __init__(self, items, solid=True):
        self.s = o3d.t.geometry.RaycastingScene(); V, F, own, n = [], [], [], 0
        for k, v, f in items:
            f = np.asarray(f)
            if solid:
                T = v[f]; out = np.einsum("ij,ij->i", np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), T.mean(1) - v.mean(0)) < 0; f = np.where(out[:, None], f[:, ::-1], f)
            V.append(v); F.append(f + n); own.append(np.full(len(f), k)); n += len(v)
        self.own = np.concatenate(own) if own else np.zeros(0, int); self.n = len(self.own)
        if self.n: self.s.add_triangles(np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.uint32))

    def cast(self, O, D):
        """(distance, owner or -1, started inside)"""
        O = np.asarray(O, np.float32); D = np.broadcast_to(np.asarray(D, np.float32), O.shape)
        if not self.n: return np.full(len(O), np.inf), np.full(len(O), -1), np.zeros(len(O), bool)
        r = self.s.cast_rays(np.concatenate([O, D], 1)); t = r["t_hit"].numpy().astype(float); p = r["primitive_ids"].numpy().astype(np.int64); hit = np.isfinite(t); own = np.full(len(O), -1); own[hit] = self.own[p[hit]]
        return t, own, hit & (np.einsum("ij,ij->i", r["primitive_normals"].numpy(), D) > 0)

    def within(self, P) -> np.ndarray:
        """Whether points lie inside a solid shape. One direction can be misled where shapes overlap; a back face met first is proof in any."""
        return np.logical_or.reduce([self.cast(P, d)[2] for d in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))])


def opened(M: np.ndarray, r: float) -> np.ndarray:
    """What is left of a mask when a disc of radius r has to fit into it."""
    if not M.any(): return M
    core = distance_field(~M, RES, r + RES) > r
    return M & (distance_field(core, RES, r + RES) <= r) if core.any() else np.zeros_like(M)


def patches(M: np.ndarray, least: float):
    """Connected pieces of a mask with at least `least` m2, largest first."""
    if not M.any(): return []
    c = components(~M); n = np.bincount(c[M]); return [c == k for k in np.argsort(-n) if n[k] * RES ** 2 >= least]


class Ground:
    """One storey."""
    def __init__(self, h, storey: dict):
        self.h, self.st = h, storey; self.z = z = storey["floor_z"]; P = np.asarray(storey["outline"], float); self.spec = sp = GridSpec.covering(*P.min(0), *P.max(0), RES, 0.6)
        iy, ix = np.mgrid[0:sp.ny, 0:sp.nx]; self.X, self.Y = X, Y = sp.centre_of(iy, ix); self.inside = in_polygon(P, X, Y); self.holes = np.zeros(sp.shape, bool)
        for q in storey.get("holes", []): self.holes |= in_polygon(q, X, Y)
        fixed = [s for s in h.shapes if s.owner == "static" or h.parts.get(s.owner, {}).get("kind") == "fixed"]; things = {p["name"] for k in ("furniture", "objects") for p in h.y.get(k, [])}
        self.can_be_floor = {s.i for s in fixed if s.owner == "static" and s.role not in ("furniture", "wall", "ceiling")}; self.scene = Scene([(s.i, s.V, s.F) for s in fixed + [s for s in h.shapes if s.owner in things]])
        O = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z + UP)], 1); t, own, self_in = self.scene.cast(O, [0, 0, -1]); t[t > UP + DEEP] = np.inf; self_in |= self.scene.within(O)
        self.solid = self_in.reshape(sp.shape); self.H = np.where(np.isfinite(t), z + UP - t, -np.inf).reshape(sp.shape); self.top = own.reshape(sp.shape)          # H: height of what one would land on; -inf: nothing
        self.H[self.solid] = np.nan; self.covered = ~self.solid & np.isfinite(self.H) & ~np.isin(self.top, list(self.can_be_floor)) & (self.H > z + 0.001)          # furniture stands on it
        Z = np.where(np.isfinite(self.H), self.H, z) + 0.05; up, _, i2 = self.scene.cast(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), [0, 0, 1]); self.roomy = ((up >= CLEAR) & ~i2).reshape(sp.shape)
        self.floor = ~self.solid & ~self.covered & np.isfinite(self.H) & (self.H > z - UP); self.stand = opened(self.floor & self.roomy & self.inside, 0.10)
        # low things without a role could be furniture or a raised floor: only what is said to be floor, or lies at floor height, counts as one
        said = {s.i for s in fixed if s.role in ("floor", "step")}; self.said = np.isin(self.top, list(said))
        self.stairs = np.zeros(sp.shape, bool); self.landing = np.zeros(sp.shape, bool)
        for f in h.y["stairs"]:
            if self.touches(f): self.stairs |= in_polygon(f["outline"], X, Y)
        for l in h.y.get("landings", []):
            if abs(l["z"] - z) < 2.0: self.landing |= in_polygon(l["outline"], X, Y)
        self.want = np.full(sp.shape, float(z)); self.loose = np.zeros(sp.shape, bool); self.named = np.zeros(sp.shape, bool)      # the described height; where it is not exact; within a level change
        for c in self.mine("level_changes"):
            I = in_polygon(c["outline"], X, Y); self.loose |= to_line(c["outline"], X, Y) <= OUTLINE_TOL + RES; self.named |= I
            if c["kind"] == "ramp": self.loose |= I
            else: self.want[I] = z + c["height_m"]
        self.level = self.said | (np.abs(self.H - self.want) <= DROP) | (np.abs(self.H - z) <= DROP) | (self.loose & (self.H <= np.maximum(self.want, z) + DROP))

    def mine(self, key): return [c for c in self.h.y.get(key, []) if c.get("storey") == self.st["name"]]

    def touches(self, f) -> bool:
        """Whether a flight starts or ends on this storey."""
        return self.st["name"] in (f["from"], f["to"])

    def cells(self, x, y): return self.spec.cell_of(x, y)

    def place(self, M) -> list[float]:
        """A cell of the mask near its middle."""
        c = np.argwhere(M); q = c[np.argmin(np.hypot(*(c - c.mean(0)).T))]; return [round(float(self.X[tuple(q)]), 2), round(float(self.Y[tuple(q)]), 2), round(float(self.z), 2)]

    def missing(self) -> np.ndarray:
        """Inside the outline, outside its holes, and no floor there."""
        core = self.inside & (to_line(self.st["outline"], self.X, self.Y) > OUTLINE_TOL); near = np.zeros_like(core)
        for q in self.st.get("holes", []): near |= to_line(q, self.X, self.Y) <= OUTLINE_TOL
        return opened(core & ~self.holes & ~near & ~self.solid & ~self.stairs & ~self.landing & ~(self.H > np.minimum(self.want, self.z) - UP), 0.05)

    def edges(self, gone: np.ndarray):
        """Every place where one can stand and that has something more than 3 cm lower, or nothing, within reach: (mask, depth or inf, barrier height, 0 for none). gone: missing floor, reported by S2."""
        A = opened(self.floor & self.inside & self.level & self.roomy, 0.10); D = np.zeros(A.shape); B = np.full(A.shape, np.nan); n = int(round(0.35 / RES)); H = np.where(self.solid, np.nan, self.H)
        def shift(a, dy, dx, k, fill):
            r = np.full(a.shape, fill, a.dtype); s0 = slice(max(dy * k, 0), a.shape[0] + min(dy * k, 0)), slice(max(dx * k, 0), a.shape[1] + min(dx * k, 0)); s1 = slice(max(-dy * k, 0), a.shape[0] + min(-dy * k, 0)), slice(max(-dx * k, 0), a.shape[1] + min(-dx * k, 0)); r[s1] = a[s0]; return r
        lost = gone | (distance_field(gone, RES, 0.1) <= 0.1) if gone.any() else gone
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            go = A.copy(); depth = np.zeros(A.shape); far = np.zeros(A.shape)
            for k in range(1, n + 1):
                sol = shift(self.solid, dy, dx, k, False); hk = shift(H, dy, dx, k, -np.inf); land = go & ~sol & ~shift(self.covered, dy, dx, k, False) & ~shift(lost, dy, dx, k, False)
                d = np.where(land, np.nan_to_num(self.H, neginf=0.0) - np.where(np.isnan(hk), 0, hk), 0); hit = d > DROP; depth[hit] = d[hit]; far[hit] = k * RES; go &= sol
                if not go.any(): break
            iy, ix = np.nonzero(depth)
            if not len(iy): continue
            bar = np.zeros(len(iy))                                        # level rays outwards find thin barriers too, such as glass, that fall between the cells
            for z in BARRIER:
                t, _, i = self.scene.cast(np.stack([self.X[iy, ix], self.Y[iy, ix], self.H[iy, ix] + z], 1), [dx, dy, 0]); bar[(t <= far[iy, ix] + 0.15) | i] = z
            ok = (bar < WALL) & (depth[iy, ix] > D[iy, ix]); D[iy[ok], ix[ok]] = depth[iy[ok], ix[ok]]; B[iy[ok], ix[ok]] = bar[ok]
        return D > DROP, D, B

    def near_flight(self) -> np.ndarray:
        M = np.zeros(self.spec.shape, bool)
        for f in self.h.y["stairs"]:
            if self.touches(f): M |= in_polygon(f["outline"], self.X, self.Y) | (to_line(f["outline"], self.X, self.Y) <= OUTLINE_TOL + 3 * RES)
        return M

    def marked(self) -> tuple[np.ndarray, list]:
        """Cells near a mark of S3, and the drops of this storey with the cells near their lines."""
        tol = OUTLINE_TOL + 3 * RES; M = np.zeros(self.spec.shape, bool); L = []
        for d in self.mine("drops"): L.append((d, to_line(d["line"], self.X, self.Y, closed=False) <= 0.35 if d["guard"] != "none" else to_line(d["line"], self.X, self.Y, closed=False) <= tol)); M |= L[-1][1]
        for c in self.mine("level_changes"): M |= in_polygon(c["outline"], self.X, self.Y) | (to_line(c["outline"], self.X, self.Y) <= tol)
        for f in self.h.y["stairs"]:
            if self.touches(f) or any(f[k] == l["name"] for l in self.h.y.get("landings", []) for k in ("from", "to")): M |= in_polygon(f["outline"], self.X, self.Y) | (to_line(f["outline"], self.X, self.Y) <= tol)
        return M, [(d, near & ~self.near_flight()) if d["guard"] != "none" else (d, near) for d, near in L]
