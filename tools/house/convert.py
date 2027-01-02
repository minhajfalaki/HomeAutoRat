"""What a conversion script needs to turn a raw 3D model into a house package (docs/house/CONVERT.md). Knows no house.

    src = Source("raw.glb", scale=.01, origin=(3.2, -1.0), z0=0, turn=0)    # raw file -> house frame: metres, Z up, floor at 0
    h = Package(src, "houses/x")
    h.part("hall_door", leaf=[12], more=[13, 14], ...)                      # a moving part: its pieces get a node, shapes and an entry
    h.solid(ids, role="wall"); h.slab(outline, z=0, holes=[...])            # collision of what stands still; the floor is always made by hand
    h.write(house={...})                                                     # house.yaml, collision.json, visual.glb

A *piece* is a loose part of the raw mesh: triangles joined by shared edges. Its number is the one `look.py list` prints; it changes only if the raw file does."""
from __future__ import annotations

import dataclasses, json, math, struct, sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package import ROOT, hull  # noqa: E402,F401  (first: it sets the import path)
from glb_read import GLB  # noqa: E402

# kg per m2 of leaf, damping, friction loss: STANDARD.md section 6
LEAF = dict(wood=(12., .5, .5), glass=(25., .5, 1.), cupboard=(10., .5, .2), metal=(20., .5, 1.)); DRAWER = (2., .5, 1.5); SLIDING = .2       # SLIDING: N per kg of a sliding door


@dataclasses.dataclass
class Piece:
    id: int
    node: str
    V: np.ndarray                 # (n, 3) house frame
    F: np.ndarray                 # (m, 3)
    mat: np.ndarray               # (m,) material of each triangle
    uv: np.ndarray                # (n, 2)
    N: np.ndarray                 # (n, 3)

    @property
    def lo(self): return self.V[self.F].min((0, 1))
    @property
    def hi(self): return self.V[self.F].max((0, 1))
    @property
    def area(self): T = self.V[self.F]; return float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2)

    def weld(self) -> np.ndarray:
        """Triangles on corners joined by position (0.1 mm)."""
        return np.unique(np.round(self.V, 4), axis=0, return_inverse=True)[1].ravel()[self.F]

    @property
    def closed(self) -> bool:
        W = self.weld(); E = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1); E = E[E[:, 0] != E[:, 1]]; return bool(len(E)) and bool((np.unique(E, axis=0, return_counts=True)[1] % 2 == 0).all())

    @property
    def volume(self) -> float: T = self.V[self.F] - self.V.mean(0); return abs(float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6))


def labels(n: int, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Connected groups of n things joined by the pairs A-B."""
    p = np.arange(n)
    while True:
        q = p.copy(); m = np.minimum(p[A], p[B]); np.minimum.at(q, A, m); np.minimum.at(q, B, m); np.minimum.at(q, p[A], m); np.minimum.at(q, p[B], m); q = q[q]
        if (q == p).all(): return p
        p = q


def joined(T: np.ndarray, W: np.ndarray) -> np.ndarray:
    """A label per triangle: same label, same loose part. T: corners, W: numbers of the corners joined by position. Where solids touch, more than two triangles share an edge: there each is joined to the one on
    the other side of its own solid (normals point outwards), so two boxes with a common face stay two boxes."""
    D = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]); E = np.sort(D, 1); t = np.tile(np.arange(len(W)), 3); third = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); ok = E[:, 0] != E[:, 1]; D, E, t, third = D[ok], E[ok], t[ok], third[ok]
    o = np.lexsort((E[:, 1], E[:, 0])); D, E, t, third = D[o], E[o], t[o], third[o]; st = np.flatnonzero(np.r_[True, (E[1:] != E[:-1]).any(1)]); n = np.diff(np.r_[st, len(E)]); two = st[n == 2]; A, B = [t[two]], [t[two + 1]]; first = D[:, 0] == E[:, 0]
    P = np.zeros((int(W.max()) + 1, 3)); P[W.ravel()] = T.reshape(-1, 3)
    for i, k in zip(st[n > 2], n[n > 2]):
        q = np.arange(i, i + k); a = P[E[i, 0]]; e = P[E[i, 1]] - a; e = e / max(np.linalg.norm(e), 1e-12); u = third[q] - a; u = u - (u @ e)[:, None] * e; x = u[0] / max(np.linalg.norm(u[0]), 1e-12); g = np.arctan2(u @ np.cross(e, x), u @ x); f = first[q]
        for j in np.flatnonzero(f):
            m = np.flatnonzero(~f)
            if len(m): w = (g[j] - g[m]) % (2 * np.pi); w[w < 1e-4] += 2 * np.pi; A.append(t[q[j:j + 1]]); B.append(t[q[m[np.argmin(w)]:][:1]])
    return labels(len(W), np.concatenate(A), np.concatenate(B))


class Source:
    def __init__(self, path, scale: float = 1.0, origin=(0.0, 0.0), z0: float = 0.0, turn: float = 0.0, lying: bool = False):
        """House frame = turn (degrees about Z) of the scaled model with Z up, then minus origin and z0. lying: the file has Z up although glTF says Y."""
        self.glb = g = GLB(path); self.path = Path(path); self.materials = [dict(m) for m in g.materials] or [dict(name="none")]; self.pieces: dict[int, Piece] = {}; self.doubled = 0; c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        for i, m in enumerate(self.materials): m.setdefault("name", f"material_{i}")
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ (np.eye(3) if lying else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])); off = np.array([*origin, z0]); k = 0
        for i, name, W in g.mesh_nodes():
            V, F, M, U, N = [], [], [], [], []; n = 0; A = R @ W[:3, :3] * scale; B = np.linalg.inv(A).T; flip = np.linalg.det(A) < 0
            for p in g.primitives(i):
                if not len(p["idx"]): continue
                P = (p["pos"] @ W[:3, :3].T + W[:3, 3]) @ R.T * scale - off; f = np.asarray(p["idx"]).reshape(-1, 3); f = f[:, ::-1] if flip else f; V.append(P); F.append(f + n); n += len(P); M.append(np.full(len(f), p["material"] if p["material"] is not None else 0)); U.append(p["uv0"] if p["uv0"] is not None else np.zeros((len(P), 2)))
                if p["nrm"] is not None: q = p["nrm"] @ B.T
                else: q = np.zeros((len(P), 3)); T = P[f]; fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); [np.add.at(q, f[:, j], fn) for j in range(3)]
                N.append(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12))
            if not V: continue
            V, F, M, U, N = map(np.concatenate, (V, F, M, U, N)); W_ = np.unique(np.round(V, 4), axis=0, return_inverse=True)[1].ravel()[F]
            r = np.argmin(W_, 1)[:, None]; same = np.take_along_axis(W_, (r + np.arange(3)) % 3, 1); _, keep = np.unique(same, axis=0, return_index=True); keep = np.sort(keep); self.doubled += len(F) - len(keep); F, M, W_ = F[keep], M[keep], W_[keep]      # the same triangle twice
            L = joined(V[F], W_)
            for l in np.unique(L): self._add(name or f"node{i}", V, F[L == l], M[L == l], U, N)

    def _add(self, node, V, F, M, U, N) -> int:
        u, r = np.unique(F, return_inverse=True); i = max(self.pieces, default=-1) + 1; self.pieces[i] = Piece(i, node, V[u].copy(), r.reshape(-1, 3), M, U[u], N[u]); return i

    def find(self, lo=(-1e9,) * 3, hi=(1e9,) * 3, node: str | None = None, material: str | None = None, whole=True) -> list[int]:
        """Pieces that lie within a box (whole=False: that reach into it), filtered by parts of a node or material name."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float); out = []
        for i, p in self.pieces.items():
            ok = (p.lo >= lo).all() and (p.hi <= hi).all() if whole else (p.hi >= lo).all() and (p.lo <= hi).all()
            if ok and (node is None or node in p.node) and (material is None or any(material in self.materials[m]["name"] for m in np.unique(p.mat))): out.append(i)
        return out

    def cut(self, ids, lo, hi) -> int:
        """Takes the triangles whose middle lies in a box out of these pieces and makes them one new piece: for a leaf that is joined to its frame."""
        G = []
        for i in list(ids):
            p = self.pieces[i]; c = p.V[p.F].mean(1); k = ((c >= lo) & (c <= hi)).all(1)
            if k.any(): G.append((p, k))
        if not G: raise ValueError("no triangle has its middle in this box")
        V, U, N = (np.concatenate([getattr(p, a) for p, _ in G]) for a in ("V", "uv", "N")); n = np.cumsum([0] + [len(p.V) for p, _ in G]); new = self._add(G[0][0].node, V, np.concatenate([p.F[k] + o for (p, k), o in zip(G, n)]), np.concatenate([p.mat[k] for p, k in G]), U, N)
        for p, k in G:
            if k.all(): del self.pieces[p.id]
            else: p.F, p.mat = p.F[~k], p.mat[~k]
        return new

    def bodies(self, ids, tol: float = .001) -> list[int]:
        """Joins pieces whose corners agree to `tol`: for a mesh that lies in scraps. Returns the new numbers, the largest body first."""
        ids = list(ids); P = [self.pieces[i] for i in ids]; C = np.concatenate([p.V[np.unique(p.F)] for p in P]); own = np.repeat(np.arange(len(P)), [len(np.unique(p.F)) for p in P]); A, B = [], []
        for shift in np.stack(np.meshgrid(*[[0, .5]] * 3), -1).reshape(-1, 3): k = np.unique(np.floor(C / (2 * tol) + shift), axis=0, return_inverse=True)[1].ravel(); o = np.argsort(k, kind="stable"); same = k[o][1:] == k[o][:-1]; A.append(own[o][1:][same]); B.append(own[o][:-1][same])
        L = labels(len(P), np.concatenate(A), np.concatenate(B)); new = []
        for l in np.unique(L):
            G = [P[i] for i in np.flatnonzero(L == l)]; n = np.cumsum([0] + [len(p.V) for p in G]); new.append(self._add(G[0].node, np.concatenate([p.V for p in G]), np.concatenate([p.F + o for p, o in zip(G, n)]), np.concatenate([p.mat for p in G]), np.concatenate([p.uv for p in G]), np.concatenate([p.N for p in G])))
        for i in ids: del self.pieces[i]
        return sorted(new, key=lambda i: -self.pieces[i].area)

    def trim(self, ids, z0: float = -1e9, z1: float = 1e9) -> None:
        """Ends pieces at these heights: a leaf that the model sinks into the floor."""
        for i in ids: self.pieces[i].V[:, 2] = np.clip(self.pieces[i].V[:, 2], z0, z1)

    def turn(self, ids, pivot, degrees: float) -> None:
        """Turns pieces about an upright line: closes a door that the model shows open."""
        a = math.radians(degrees); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); o = np.array([pivot[0], pivot[1], 0.0])
        for i in ids: p = self.pieces[i]; p.V, p.N = (p.V - o) @ R.T + o, p.N @ R.T

    def move(self, ids, by) -> None:
        for i in ids: self.pieces[i].V = self.pieces[i].V + np.asarray(by, float)


# ---- meshes to solid shapes ----------------------------------------------------------------------------------------------------------------------
def rect(P: np.ndarray) -> tuple:
    """Smallest upright box round points: middle, half sizes, angle (radians, within 45 degrees of the axes)."""
    (_, _), (_, _), a = cv2.minAreaRect((P[:, :2] - P[0, :2]).astype(np.float32)); best = None
    for a in (0.0, math.radians(a)):
        a = (a + math.pi / 4) % (math.pi / 2) - math.pi / 4; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); q = P[:, :2] @ R; lo, hi = q.min(0), q.max(0); s = float(np.prod(hi - lo + 1e-4))
        if best is None or s < best[0] * .995: best = s, [*(R @ (lo + hi) / 2), (P[:, 2].min() + P[:, 2].max()) / 2], [*((hi - lo) / 2), np.ptp(P[:, 2]) / 2], a
    return best[1:]


def boxed(P: np.ndarray, least: float = .004) -> dict:
    c, h, a = rect(P); s = dict(type="box", pos=[float(v) for v in c], half_size=[max(float(v), least / 2) for v in h])
    return s if abs(a) < 1e-4 else {**s, "quat": [math.cos(a / 2), 0, 0, math.sin(a / 2)]}


def prism(P: np.ndarray, z0: float, z1: float) -> dict:
    """An upright solid with the level outline P (convex)."""
    P = np.asarray(P, float); lo, hi = P.min(0), P.max(0)
    if len(P) == 4 and (np.minimum(np.abs(P - lo), np.abs(P - hi)) < 1e-6).all(): return dict(type="box", pos=[*((lo + hi) / 2).tolist(), (z0 + z1) / 2], half_size=[*((hi - lo) / 2).tolist(), (z1 - z0) / 2])
    c = P.mean(0); return dict(type="convex", pos=[*c.tolist(), (z0 + z1) / 2], points=[[float(x - c[0]), float(y - c[1]), z] for z in ((z0 - z1) / 2, (z1 - z0) / 2) for x, y in P])


def area_pieces(outline, holes=()) -> list[np.ndarray]:
    """An outline of any form without its holes, as four-cornered and three-cornered pieces."""
    E = [(np.array(p[i], float), np.array(p[(i + 1) % len(p)], float)) for p in (outline, *holes) for i in range(len(p))]; ys = sorted({round(float(v[1]), 6) for e in E for v in e}); out = []
    for a, b in zip(ys, ys[1:]):
        if b - a < 1e-5: continue
        m = (a + b) / 2; X = sorted((tuple(p[0] + (y - p[1]) / (q[1] - p[1]) * (q[0] - p[0]) for y in (m, a, b)) for p, q in E if min(p[1], q[1]) < m < max(p[1], q[1])))
        for l, r in zip(X[::2], X[1::2]):
            P = [(l[1], a), (r[1], a), (r[2], b), (l[2], b)]; out.append(np.array([p for i, p in enumerate(P) if math.dist(p, P[i - 1]) > 1e-6]))
    return [p for p in out if len(p) > 2]


def inside(V, F, lo, n, res) -> np.ndarray:
    """Cells whose middle is inside the solids of a mesh, by counting surfaces entered and left along x, y and z (two of three have to agree). Needs normals that point outwards."""
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(V.astype(np.float32), F.astype(np.uint32)); T = V[F]; nr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); vote = np.zeros(n, np.int8)
    for ax in range(3):
        o = [k for k in range(3) if k != ax]; A, B = np.meshgrid(*(lo[k] + (np.arange(n[k]) + .5) * res + 1.3e-5 for k in o), indexing="ij"); O = np.zeros((A.size, 6), np.float32); O[:, o[0]], O[:, o[1]], O[:, ax], O[:, 3 + ax] = A.ravel(), B.ravel(), lo[ax] - 1, 1
        r = s.list_intersections(o3d.core.Tensor(O)); t, ray, tri = (r[k].numpy() for k in ("t_hit", "ray_ids", "primitive_ids")); D = np.zeros((A.size, n[ax] + 1), np.int32); np.add.at(D, (ray.astype(int), np.clip(np.ceil((t - 1) / res - .5), 0, n[ax]).astype(int)), np.where(nr[tri, ax] < 0, 1, -1))
        vote += np.moveaxis((np.cumsum(D, 1)[:, :-1] > 0).reshape(n[o[0]], n[o[1]], n[ax]), 2, ax)
    return vote >= 2


def cells(pieces: list[Piece], res: float = .02, fill: bool = True, z: tuple = (-1e9, 1e9)) -> list[dict]:
    """Boxes along the axes that follow any mesh, no more than `res` off it. The last resort: many shapes. z: only between these heights."""
    V = np.concatenate([p.V for p in pieces]); F = np.concatenate([p.F + o for p, o in zip(pieces, np.cumsum([0] + [len(p.V) for p in pieces]))]); T = V[F]; L = np.stack([np.linalg.norm(T[:, (i + 1) % 3] - T[:, i], axis=1) for i in range(3)], 1); T = np.take_along_axis(T, ((np.argmax(L, 1)[:, None] + np.arange(3)) % 3)[:, :, None], 1); S = []; step = res / 4
    long = L.max(1); high = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / np.maximum(long, 1e-9); N = (2 ** np.ceil(np.log2(np.maximum(np.stack([long, high], 1) / step, 1)))).astype(int)
    for nu, nv in np.unique(N, axis=0):                                      # a lattice on each triangle, along its longest side and across it
        q = T[(N == (nu, nv)).all(1)]; u, v = np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv, indexing="ij"); u = u * (1 - v); u, v = u.ravel(), v.ravel(); m = max(1, int(3e6 / len(u)))
        for k in range(0, len(q), m): w = q[k:k + m]; S.append((w[:, None, 0] + u[None, :, None] * (w[:, None, 1] - w[:, None, 0]) + v[None, :, None] * (w[:, None, 2] - w[:, None, 0])).reshape(-1, 3))
    S = np.concatenate(S); S = S[(S[:, 2] >= z[0]) & (S[:, 2] <= z[1])]
    if not len(S): return []
    lo = S.min(0) - 1e-4; n = tuple((np.ceil((S.max(0) + 1e-4 - lo) / res)).astype(int)); ix = tuple(np.minimum(((S - lo) / res).astype(int), np.array(n) - 1).T); occ = np.zeros(n, bool); occ[ix] = True
    k = np.ravel_multi_index(ix, n); o = np.argsort(k); st = np.flatnonzero(np.r_[True, np.diff(k[o]) > 0]); row = np.zeros(n, np.int32); row.reshape(-1)[k[o][st]] = np.arange(1, len(st) + 1); A, B = (np.concatenate([[[e] * 3], f.reduceat(S[o], st)]) for e, f in ((np.inf, np.minimum), (-np.inf, np.maximum)))
    if fill: full = inside(V, F, lo, n, res) & ~occ; occ |= full
    left = occ.copy(); flat = left.reshape(-1); out = []; at = 0
    while True:
        at += int(flat[at:].argmax())
        if not flat[at]: break
        c = np.array(np.unravel_index(at, n)); best = None
        for order in ((0, 1, 2), (1, 0, 2), (2, 0, 1), (2, 1, 0)):
            e = c + 1
            for ax in order:
                sl = [slice(c[j], e[j]) for j in range(3)]; sl[ax] = slice(c[ax], n[ax]); q = left[tuple(sl)].all(axis=tuple(j for j in range(3) if j != ax)); e[ax] = c[ax] + (len(q) if q.all() else int(np.argmin(q)))
            if best is None or np.prod(e - c) > np.prod(best - c): best = e.copy()
        sl = tuple(slice(c[j], best[j]) for j in range(3)); left[sl] = False; a, b = lo + c * res, lo + best * res; k = np.unique(row[sl]); p, q = A[k].min(0), B[k].max(0)
        for j in range(3):                                                # the outer faces go back to where the surface really is, unless the neighbour goes on there
            if np.isfinite(p[j]): a[j], b[j] = max(a[j], p[j]), min(b[j], q[j])
        h = np.maximum((b - a) / 2, .002); out.append(dict(type="box", pos=((a + b) / 2).tolist(), half_size=h.tolist()))
    return out


def layers(pieces: list[Piece], least: float = .004) -> list[dict] | None:
    """Exact upright solids for what is an extrusion: walls at any angle, with their openings, sills and lintels. Cuts at every height where something changes, each layer into pieces with straight sides.
    None if more than 2% of the surface is neither upright nor level, or the surface is not closed."""
    T = np.concatenate([p.V[p.F] for p in pieces]); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); ok = a > 1e-10; T, n, a = T[ok], n[ok] / a[ok, None], a[ok]; slant = (np.abs(n[:, 2]) > .03) & (np.abs(n[:, 2]) < .999)
    if a[slant].sum() > .02 * a.sum() or not all(p.closed for p in pieces): return None
    if not len(T): return None
    zs = np.unique(np.round(T[:, :, 2], 4)); zs = zs[np.r_[True, np.diff(zs) > least]]; zs[-1] = T[:, :, 2].max(); best = None
    for ax in (1, 0):                                                          # swept along y, then along x: the one with fewer pieces counts
        out = []; run: dict = {}
        for z0, z1 in zip(zs, zs[1:]):
            z = (z0 + z1) / 2; d = T[:, :, 2] - z; k = (d.min(1) < 0) & (d.max(1) > 0); t, e, m = T[k], d[k], n[k]; P = np.zeros((len(t), 2, 2)); c = np.zeros(len(t), int)
            for i, j in ((0, 1), (1, 2), (2, 0)):
                q = (e[:, i] < 0) != (e[:, j] < 0); f = e[q, i] / (e[q, i] - e[q, j]); P[q, c[q]] = (t[q, i] + f[:, None] * (t[q, j] - t[q, i]))[:, :2]; c[q] += 1
            if ax == 0: P = P[:, :, ::-1]; m = m[:, [1, 0, 2]]
            P = np.round(P, 5); up = np.abs(P[:, 0, 1] - P[:, 1, 1]) > 1e-5; P, m = P[up], m[up]; ys = np.unique(P[:, :, 1]); ys = ys[np.r_[True, np.diff(ys) > .0005]] if len(ys) else ys; now = []; open_: list = []
            for a_, b_ in zip(ys, ys[1:]):
                y = (a_ + b_) / 2; q = (P[:, :, 1].min(1) < y) & (P[:, :, 1].max(1) > y); E = P[q]; X = lambda v: E[:, 0, 0] + (v - E[:, 0, 1]) / (E[:, 1, 1] - E[:, 0, 1]) * (E[:, 1, 0] - E[:, 0, 0]); o = np.argsort(X(y)); xa, xb = X(a_)[o], X(b_)[o]; s = np.where(m[q][o, 0] < 0, 1, -1); deep = np.cumsum(s); was = np.r_[0, deep[:-1]]; L, R = np.flatnonzero((deep > 0) & (was <= 0)), np.flatnonzero((deep <= 0) & (was > 0)); nxt = []
                for l, r in zip(L, R):
                    if xb[r] - xb[l] + xa[r] - xa[l] < .002: continue
                    g = [a_, b_, xa[l], xa[r], xb[l], xb[r]]
                    for w in open_:                                            # goes straight on from the strip before: one piece
                        h = w[1] - w[0]; g_ = b_ - a_
                        if w[1] == a_ and max(abs(w[4] - g[2]), abs(w[5] - g[3]), abs((w[4] - w[2]) / h - (g[4] - g[2]) / g_) * g_, abs((w[5] - w[3]) / h - (g[5] - g[3]) / g_) * g_) < 1e-3: w[1], w[4], w[5] = b_, g[4], g[5]; g = w; break
                    else: now.append(g)
                    nxt.append(g)
                open_ = nxt
            keep: dict = {}
            for g in now:                                                      # the same piece in the layer below: one piece
                key = tuple(np.round(g, 3))
                if key in run: run[key][2] = z1; keep[key] = run[key]
                else: keep[key] = [g, z0, z1]; out.append(keep[key])
            run = keep
        if best is None or len(out) < len(best[1]): best = ax, out
    S = []
    for (y0, y1, a0, a1, b0, b1), z0, z1 in best[1]:
        C = [(a0, y0), (a1, y0), (b1, y1), (b0, y1)]; Q = [q for i, q in enumerate(C) if math.dist(q, C[i - 1]) > 1e-4]; S.append(prism([q[::-1] for q in Q][::-1] if best[0] == 0 else Q, z0, z1))
    return S


def fit(pieces: list[Piece], res: float = .02, fill: bool = True) -> tuple[list[dict], dict]:
    """The fewest shapes that follow these pieces: a box where a piece is one, its hull where it is convex, upright solids where it is an extrusion, else cells. Also how many of each."""
    out, rest, walls = [], [], 0
    for p in pieces:
        if p.area < 1e-5: continue                                            # a fold or a line
        P = p.V[np.unique(p.F)]; c, h, a = rect(P); box = 8 * np.prod(np.maximum(h, 1e-5))
        if p.closed and min(h) > .002 and p.volume > .985 * box: out.append(boxed(P)); continue
        if min(h) < .005 and p.area > .0001:                                  # a flat sheet: one box if it is a full rectangle
            k = int(np.argmin(h)); full = 4 * np.prod([max(v, 1e-5) for j, v in enumerate(h) if j != k])
            if p.area / (2 if p.closed else 1) > .985 * full and p.area < 2.05 * full: out.append(boxed(P)); continue
        elif p.closed and min(h) > .002:
            U = np.unique(np.round(P, 5), axis=0); H = hull(U); k = np.unique(H); T = U[H] - U.mean(0); hv = abs(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))).sum() / 6
            if len(k) <= 64 and p.volume > .97 * hv: m = U[k].mean(0); out.append(dict(type="convex", pos=m.tolist(), points=(U[k] - m).tolist())); continue
        if p.closed and (S := layers([p])): out += S; walls += len(S); continue
        rest.append(p)
    n = dict(whole=len(out) - walls, upright=walls, pieces_as_cells=len(rest)); C = cells(rest, res, fill) if rest else []; return out + C, {**n, "cells": len(C), "cell_ids": [p.id for p in rest]}


# ---- the package ---------------------------------------------------------------------------------------------------------------------------------
class Package:
    def __init__(self, src: Source, path):
        self.src, self.path = src, Path(path); self.shapes: list[dict] = []; self.parts: list[dict] = []; self.furniture: list[dict] = []; self.objects: list[dict] = []; self.node: dict[int, str] = {}; self.gone: dict[int, str] = {}; self.extra: dict = {}; self.solids: set = set(); self.bare: dict[int, str] = {}

    def _p(self, ids): return [self.src.pieces[i] for i in ids]

    def add(self, shape: dict, owner="static", role=None, name=None) -> None:
        self.shapes.append({"owner": owner, **shape, **({"role": role} if role else {}), **({"name": name} if name else {})})

    def box(self, x0, x1, y0, y1, z0, z1, role=None, name=None, owner="static", show=None) -> None:
        """A box by hand. show: also make it visible, in this material of the raw file or of `colour`."""
        self.add(dict(type="box", pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], half_size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]), owner, role, name)
        if show: self.show(self.shapes[-1], show)

    def colour(self, name: str, rgba) -> None:
        """A new plain material, colour linear 0..1, alpha below 0.5 for glass."""
        self.src.materials.append(dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=list(map(float, rgba)), metallicFactor=0, roughnessFactor=.8), **(dict(alphaMode="BLEND") if rgba[3] < 1 else {})))

    def show(self, shape: dict, material: str) -> None:
        """Makes a shape visible, below the node of its owner."""
        from package import solid
        V, F = solid(shape); T = V[F]; flip = np.einsum("ij,ij->i", np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), T.mean(1) - V.mean(0)) < 0; T[flip] = T[flip][:, ::-1]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.extra.setdefault(shape["owner"], []).append((next(i for i, m in enumerate(self.src.materials) if m["name"] == material), T.reshape(-1, 3), np.repeat(n, 3, 0), np.zeros((len(T) * 3, 2))))

    def solid(self, ids, role="wall", owner="static", name=None, res=.02, fill=True) -> dict:
        """Collision that follows these pieces, by itself. Says how many shapes it took."""
        S, n = fit(self._p(ids), res, fill); self.solids |= set(ids)
        if n["cells"]: print(f"solid: {n['pieces_as_cells']} of {len(list(ids))} pieces are open or crooked and became {n['cells']} small boxes, up to {100 * res:.0f} cm off; look at pieces {n['cell_ids'][:12]}")
        for k, s in enumerate(S): self.add(s, owner, role if owner == "static" else None, name if name and len(S) == 1 else f"{name}_{k + 1}" if name else None)
        return n

    def block(self, ids, role="furniture", owner="static", name=None) -> None:
        """One box round all these pieces together: for a cupboard or machine whose inside does not matter."""
        self.solids |= set(ids); self.add(boxed(np.concatenate([p.V[np.unique(p.F)] for p in self._p(ids)])), owner, role if owner == "static" else None, name)

    def frame(self, ids, leaf, gap: float = .003, role="other", name=None) -> None:
        """A door frame as two posts and a lintel that stay `gap` off the leaf: for frames that are a little crooked. Call it while the leaf is closed."""
        P, L = (np.concatenate([p.V[np.unique(p.F)] for p in self._p(q)]) for q in (ids, leaf)); _, _, a = rect(L); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); P, L = P @ R, L @ R; lo, hi, l, h = P.min(0), P.max(0), L.min(0), L.max(0); k = int(np.argmax((h - l)[:2])); self.solids |= set(ids)
        for n, (s0, s1, z0, z1) in enumerate(((lo[k], l[k] - gap, lo[2], hi[2]), (h[k] + gap, hi[k], lo[2], hi[2]), (l[k] - gap, h[k] + gap, h[2] + gap, hi[2]))):
            if s1 - s0 < .002 or z1 - z0 < .002: continue
            A, B = lo.copy(), hi.copy(); A[k], B[k], A[2], B[2] = s0, s1, z0, z1; q = dict(type="box", pos=(R @ ((A + B) / 2)).tolist(), half_size=((B - A) / 2).tolist()); self.add(q if abs(a) < 1e-4 else {**q, "quat": [math.cos(a / 2), 0, 0, math.sin(a / 2)]}, "static", role, f"{name}_{n + 1}" if name else None)

    def slab(self, outline, z=0.0, holes=(), thick=.1, role="floor", name=None) -> None:
        """A level floor of any outline, its top at exactly z."""
        for k, P in enumerate(area_pieces(outline, holes)): self.add(prism(P, z - thick, z), "static", role, f"{name}_{k + 1}" if name else None)

    def stairs(self, name, start, up_dir, steps, rise, going, width, z0=0.0) -> list:
        """Treads 1 .. steps - 1 as solid blocks. start: middle of the front edge of the first tread. Returns the outline of the flight."""
        u = np.array(up_dir, float) / np.linalg.norm(up_dir); w = np.array([-u[1], u[0]]) * width / 2; o = np.array(start, float)
        for k in range(1, steps): a, b = o + u * going * (k - 1), o + u * going * k; self.add(prism([a - w, b - w, b + w, a + w] if abs(u[0]) < 1e-9 or abs(u[1]) < 1e-9 else [a - w, b - w, b + w, a + w], z0, z0 + k * rise), "static", "step", f"{name}_step_{k}")
        e = o + u * going * (steps - 1); return [[round(float(v), 4) for v in p] for p in (o - w, e - w, e + w, o + w)]

    def part(self, name, leaf, kind="hinge", more=(), room="", storey="ground", pivot=None, axis=(0, 0, 1), open_sign=1, range=(0, 90), start=0.0, material="wood", weight="", handle=None, passage=False, mass=None, swing="needs_review", evidence="", **fields) -> None:
        """A moving part. leaf: the pieces of the leaf or front, which become its first shape; more: handle, panes, drawer box. weight: wood | glass | cupboard | metal (default: `material`), drawer.
        swing: `proven` if the model itself shows hinge and side, `approved` if the owner said so, else `needs_review`; evidence: what shows it."""
        L = np.concatenate([p.V[np.unique(p.F)] for p in self._p(leaf)]); b = boxed(L); self.add(b, name); h = np.array(b["half_size"]) * 2; thin = int(np.argmin(h)); w = [float(v) for k, v in enumerate(h) if k != thin]
        for i in (*leaf, *more): self.node[i] = name; self.solids.add(i)
        for s in fit(self._p(more))[0] if more else []: self.add(s, name)
        d, damp, fric = DRAWER if weight == "drawer" else LEAF[weight or (material if material in LEAF else "wood")]; given = [k for k, v in (("mass", mass),) if v is None] + ["damping", "frictionloss"]; r = lambda v: [round(float(a), 5) for a in v]
        kg = round(float(mass if mass is not None else d if weight == "drawer" else max(.3, d * w[0] * w[1])), 2); fric = round(SLIDING * kg, 1) if kind == "slide" and weight != "drawer" else fric
        if kind != "fixed" and pivot is None and kind == "slide": pivot = b["pos"]
        e = dict(name=name, room=room, storey=storey, kind=kind, **({"passage": True} if passage else {}))
        if kind != "fixed": e.update(pivot=r(pivot), axis=[float(a) for a in axis], open_sign=open_sign, range=[float(a) for a in range], initial_value=float(start))
        e.update(material=material, size_wh_m=r(w), thickness_m=round(float(h[thin]), 4), **({"handle_site": r(handle)} if handle is not None else {}), mass=kg, damping=damp, frictionloss=fric, defaults=given, latch=None, closer=None, break_force=None, swing=dict(status=swing, **({"evidence": evidence} if evidence else {})), **fields); self.parts.append(e)

    def thing(self, name, ids, kind="furniture", storey="ground", mass=3.0, friction=.5) -> None:
        """A loose piece of furniture, or with kind='objects' a small object."""
        for i in ids: self.node[i] = name; self.solids.add(i)
        for s in fit(self._p(ids))[0]: self.add(s, name)
        e = dict(name=name, storey=storey, mass=mass, friction=friction, defaults=["mass", "friction"])
        if kind == "objects": P = np.concatenate([p.V for p in self._p(ids)]); lo, hi = P.min(0), P.max(0); e.update(size_m=[round(float(v), 4) for v in hi - lo], pos=[round(float(v), 4) for v in (lo + hi) / 2])
        getattr(self, kind).append(e)

    def drop(self, ids, why: str) -> None:
        """Leaves pieces out of the picture too."""
        for i in ids: self.gone[i] = why

    def no_solid(self, ids, why: str) -> None:
        """Visible, but on purpose without collision: cloth, cables, something the floor slab already carries."""
        for i in ids: self.bare[i] = why

    def write(self, house: dict) -> dict:
        """house: the fields of house.yaml except parts, furniture and objects. Returns what was forgotten."""
        self.path.mkdir(parents=True, exist_ok=True); y = {**house, "parts": self.parts, "furniture": [*house.get("furniture", []), *self.furniture], "objects": [*house.get("objects", []), *self.objects]}
        clean = lambda v: {k: clean(a) for k, a in v.items()} if isinstance(v, dict) else [clean(a) for a in v] if isinstance(v, (list, tuple)) else round(float(v), 6) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v
        (self.path / "collision.json").write_text('{"schema": 2, "shapes": [\n' + ",\n".join(json.dumps(clean(s)) for s in self.shapes) + "\n]}\n", encoding="utf-8")
        with open(self.path / "house.yaml", "w", encoding="utf-8") as f: yaml.safe_dump(clean(y), f, sort_keys=False, width=200, allow_unicode=True)
        self._glb(); left = [i for i in self.src.pieces if i not in self.gone and i not in self.solids and i not in self.bare]; print(f"{self.path}: {len(self.shapes)} shapes, {len(self.parts)} parts, {len(self.furniture)} furniture, {len(self.objects)} objects; visible but without collision and without a reason: {len(left)} pieces {left[:40]}"); return dict(no_collision=left)

    def _glb(self) -> None:
        g = self.src.glb; blob = bytearray(); views, accs, meshes, N = [], [], [], []
        def view(b, **more):
            while len(blob) % 4: blob.append(0)
            views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(b), **more)); blob.extend(b); return len(views) - 1
        def acc(a, target, kind):
            q = dict(bufferView=view(a.tobytes(), target=target), componentType=5126 if a.dtype == np.float32 else 5125, count=len(a), type=kind)
            if kind == "VEC3": q.update(min=a.min(0).tolist(), max=a.max(0).tolist())
            accs.append(q); return len(accs) - 1
        up = lambda P: np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1).astype(np.float32); by: dict = {}
        for i, p in self.src.pieces.items():
            if i in self.gone: continue
            for m in np.unique(p.mat): u, r = np.unique(p.F[p.mat == m], return_inverse=True); by.setdefault(self.node.get(i, "house"), {}).setdefault(int(m), []).append((p.V[u], p.N[u], p.uv[u], r.reshape(-1, 3)))
        for o, L in self.extra.items():
            for m, V, n, uv in L: by.setdefault("house" if o == "static" else o, {}).setdefault(m, []).append((V, n, uv, np.arange(len(V)).reshape(-1, 3)))
        for name, M in by.items():
            P = []
            for m, L in M.items():
                o = np.cumsum([0] + [len(l[0]) for l in L]); V, n, uv = (np.concatenate([l[k] for l in L]) for k in range(3)); P.append(dict(attributes=dict(POSITION=acc(up(V), 34962, "VEC3"), NORMAL=acc(up(n), 34962, "VEC3"), TEXCOORD_0=acc(uv.astype(np.float32), 34962, "VEC2")), indices=acc(np.concatenate([l[3] + k for l, k in zip(L, o)]).astype(np.uint32).ravel(), 34963, "SCALAR"), material=m))
            meshes.append(dict(name=name, primitives=P)); N.append(dict(name=name, mesh=len(meshes) - 1))
        images = []
        for k, im in enumerate(g.j.get("images", [])): b, mime = g.image_bytes(k); images.append(dict(bufferView=view(bytes(b)), mimeType=mime or "image/png", **({"name": im["name"]} if "name" in im else {})))
        more = {k: v for k, v in (("images", images), ("samplers", g.j.get("samplers", [])), ("textures", g.j.get("textures", []))) if v}; used = [e for e in g.j.get("extensionsUsed", []) if "compression" not in e and "quantization" not in e]; more.update(extensionsUsed=used) if used else None
        while len(blob) % 4: blob.append(0)
        j = json.dumps(dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(N))))], nodes=N, meshes=meshes, materials=self.src.materials, accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(blob))], **more)).encode(); j += b" " * (-len(j) % 4)
        (self.path / "visual.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
