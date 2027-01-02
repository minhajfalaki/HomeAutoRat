"""Looks at a raw 3D model or a finished house package: lists, floor plans and pictures, for the conversion (docs/house/CONVERT.md). Positions are in the house frame.

    P=.venv/Scripts/python.exe
    $P tools/house/look.py list raw.glb [--all] [--near X Y [R]]             # size, nodes, materials, loose pieces with what they could be
    $P tools/house/look.py plan raw.glb --z 1.0 --out plan.png [--ids 12 13] [--window X0 X1 Y0 Y1]      # cut at a height, 1 m grid, piece numbers
    $P tools/house/look.py view raw.glb --eye X Y Z --at X Y Z --out a.png [--ids 12 13] [--hide 5]     # a picture; --ids are drawn red, glass light blue
    $P tools/house/look.py part houses/x hall_door --out door.png            # closed, half open, open: from above and from the front, blue: collision
A raw file takes --scale --origin X Y --z0 --turn --lying, as Source in convert.py does. Any picture also works on houses/<name>/visual.glb."""
from __future__ import annotations

import argparse, io, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import Source  # noqa: E402
from package import House, rot, to_mj  # noqa: E402,F401


def alpha(m: dict) -> float:
    t = m.get("extensions", {}).get("KHR_materials_transmission", {}).get("transmissionFactor", 0); a = m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3] if m.get("alphaMode") == "BLEND" else 1; return min(a, 1 - t)


def guess(src: Source, p) -> str:
    """What a piece could be by its size alone. A hint, never a proof."""
    from convert import rect
    c, h, a = rect(p.V[np.unique(p.F)]); w, t, z = 2 * max(h[:2]), 2 * min(h[:2]), 2 * h[2]; lo = c[2] - h[2]; g = [] if abs(a) < .01 else [f"turned {np.degrees(a):.0f} deg"]
    if any(alpha(src.materials[m]) < .5 for m in np.unique(p.mat)): g.append("GLASS")
    full = p.volume / max(w * t * z, 1e-9) if p.closed else None                          # how much of its box it fills
    if 1.8 < z < 2.75 and .45 < w < 1.35 and .005 < t < .12: g.append("frame?" if full is not None and full < .5 else "DOOR LEAF?" if lo < .1 else "")
    elif full is not None and full < .97 and p.area > .05: g.append(f"not a box ({100 * full:.0f}% full)")
    if z < .25 and .6 < w < 2.5 and .2 < t < .45 and lo > .02: g.append("stair tread?")
    if z < .2 and w < .35 and t < .12 and .3 < c[2] < 1.8: g.append("handle or small fitting?")
    if z < .05 and w > 1.5 and t > 1.5: g.append("floor or ceiling?")
    return ", ".join(v for v in g if v)


def listing(src: Source, every: bool, near) -> None:
    P = list(src.pieces.values()); lo, hi = np.min([p.lo for p in P], 0), np.max([p.hi for p in P], 0); f = lambda v: "(" + ", ".join(f"{x:.2f}" for x in v) + ")"
    print(f"{src.path.name}: {f(hi - lo)} m, from {f(lo)} to {f(hi)}; {len({p.node for p in P})} nodes, {len(P)} loose pieces, {sum(len(p.F) for p in P)} triangles ({src.doubled} exact copies left out)\n\nMaterials (m2, alpha, colour texture):")
    A = np.zeros(len(src.materials))
    for p in P: T = p.V[p.F]; np.add.at(A, p.mat, np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2)
    for i in np.argsort(-A):
        m = src.materials[i]
        if A[i] > 0: print(f"  {m['name'][:40]:40s} {A[i]:8.2f}  {alpha(m):.2f}  {'yes' if 'baseColorTexture' in m.get('pbrMetallicRoughness', {}) else 'no':3s} colour {[round(v, 2) for v in m.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])]}")
    by: dict = {}
    for p in P: by.setdefault(p.node, []).append(p)
    if len(by) > 1: print("\nNodes:\n" + "\n".join(f"  {n[:40]:40s} {len(q):6d} pieces  {f(np.min([p.lo for p in q], 0))} -> {f(np.max([p.hi for p in q], 0))}" for n, q in by.items()))
    if (heap := [n for n, q in by.items() if len(q) > 500]) and not near and not every: print(f"\nIn scraps, left out below: {', '.join(heap)}. Join them in the script: src.bodies(src.find(node=...)); --bodies does it here"); P = [p for p in P if p.node not in heap]
    if near: x, y, r = (*near, 1.0)[:3]; P = [p for p in P if (p.hi[:2] > [x - r, y - r]).all() and (p.lo[:2] < [x + r, y + r]).all()]
    Q = sorted(P, key=lambda p: -p.area); show = Q if every or near else [p for p in Q if guess(src, p) and p.area > .004][:120] + [p for p in Q[:40] if not guess(src, p)]
    print(f"\nPieces ({len(show)} of {len(P)}; --all for all):   id  size x, y, z   from -> to   triangles, C: closed   node | material   could be")
    for p in show: print(f"  {p.id:5d}  {f(p.hi - p.lo):20s} {f(p.lo)} -> {f(p.hi)}  {len(p.F)}{' C' if p.closed else ''}  {p.node[:28]} | {','.join(src.materials[m]['name'][:18] for m in np.unique(p.mat)[:3])}  {guess(src, p)}")


def cut(T: np.ndarray, z: float) -> list:
    """[(which triangle, from, to)]: the lines where triangles T (m, 3, 3) cross height z, seen from above."""
    d = T[:, :, 2] - z; k = np.flatnonzero((d.min(1) < 0) & (d.max(1) > 0)); out = []
    for i, t, e in zip(k, T[k], d[k]):
        q = [t[a] + (t[b] - t[a]) * (e[a] / (e[a] - e[b])) for a, b in ((0, 1), (1, 2), (2, 0)) if (e[a] < 0) != (e[b] < 0)]; out.append((i, q[0][:2], q[1][:2]))
    return out


def plan(src: Source, z: float, out, ids=(), window=None, px=0) -> None:
    """The outlines of everything that height z cuts."""
    S = [(p.id, a, b) for p in src.pieces.values() for _, a, b in cut(p.V[p.F], z)]
    lo = np.min([p.lo[:2] for p in src.pieces.values()], 0) - .3 if window is None else np.array([window[0], window[2]]); hi = np.max([p.hi[:2] for p in src.pieces.values()], 0) + .3 if window is None else np.array([window[1], window[3]])
    px = px or min(150 if window is None else 1000, 1700 / max(hi - lo)); W, H = ((hi - lo) * px).astype(int); I = np.full((H, W, 3), 255, np.uint8); at = lambda q: (int((q[0] - lo[0]) * px), int((hi[1] - q[1]) * px)); step = 1 if max(hi - lo) > 4 else .5
    for k, n in ((0, W), (1, H)):
        for v in np.arange(np.ceil(lo[k] / step) * step, hi[k], step):
            a, b = (at((v, lo[1])), at((v, hi[1]))) if k == 0 else (at((lo[0], v)), at((hi[0], v))); cv2.line(I, a, b, (225, 225, 225), 1); cv2.putText(I, f"{v:g}", (a[0] + 2, H - 4) if k == 0 else (2, a[1] - 2), 0, .42, (150, 110, 60), 1)
    seen: dict = {}
    for i, a, b in S:
        red = i in ids; cv2.line(I, at(a), at(b), (0, 0, 255) if red else (60, 60, 60), 3 if red else 2, cv2.LINE_AA); seen.setdefault(i, []).append((a + b) / 2)
    big = sorted(seen, key=lambda i: -np.ptp(np.array(seen[i]), 0).sum())
    for i in (big[:150] if not ids else [i for i in big if i in ids]): q = np.array(seen[i]); m = at(q[np.argmin(np.linalg.norm(q - q.mean(0), axis=1))]); cv2.putText(I, str(i), (m[0] + 3, m[1] - 3), 0, .4, (0, 0, 200) if i in ids else (170, 80, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), I); print(f"{out}: cut at z = {z} m, {len(seen)} pieces, grid {step} m, x to the right, y up")


class Eye:
    """Renders triangles with their textures; no graphics card."""

    def __init__(self, V, F, mat, uv, materials, glb=None, tint=None):
        import open3d as o3d
        from PIL import Image
        self.s = o3d.t.geometry.RaycastingScene(); self.s.add_triangles(V.astype(np.float32), F.astype(np.uint32)); self.V, self.F, self.mat, self.uv, self.tint = V, F, mat, uv, tint; self.pic = {}; self.col = np.array([m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[:3] for m in materials]) ** (1 / 2.2); self.glass = np.array([alpha(m) < .5 for m in materials])
        for i, m in enumerate(materials):
            t = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if glb is not None and t is not None and (mat == i).any(): im = Image.open(io.BytesIO(bytes(glb.image_bytes(glb.texture_image(t["index"]))[0]))).convert("RGB"); im.thumbnail((1024, 1024)); self.pic[i] = np.asarray(im) / 255.

    def shot(self, eye, at, w=900, h=650, fov=70, up=(0, 0, 1), level=False, size=None) -> np.ndarray:
        """level: straight projection, `size` metres wide, as a drawing."""
        eye, at = np.asarray(eye, float), np.asarray(at, float); f = at - eye; f /= np.linalg.norm(f); r = np.cross(f, up); r = np.array([1., 0, 0]) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r); u = np.cross(r, f); X, Y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
        if level: O = eye + X[..., None] * r * size / 2 + Y[..., None] * u * size / 2 * h / w; D = np.broadcast_to(f, O.shape)
        else: k = np.tan(np.radians(fov) / 2); D = f + X[..., None] * k * r + Y[..., None] * k * h / w * u; D = D / np.linalg.norm(D, axis=2, keepdims=True); O = np.broadcast_to(eye, D.shape)
        O, D = O.reshape(-1, 3).copy(), D.reshape(-1, 3); I = np.ones((len(D), 3)); veil = np.ones((len(D), 1)); todo = np.arange(len(D))
        for _ in range(4):                                                    # through up to four panes of glass
            if not len(todo): break
            a = self.s.cast_rays(np.c_[O[todo], D[todo]].astype(np.float32)); t, pr, bc, n = (a[k].numpy() for k in ("t_hit", "primitive_ids", "primitive_uvs", "primitive_normals")); ok = np.isfinite(t); i, pr, bc, n, t = todo[ok], pr[ok].astype(int), bc[ok], n[ok], t[ok]; m = self.mat[pr]; C = self.col[m].copy()
            for k, im in self.pic.items():
                q = m == k
                if q.any(): c = self.uv[self.F[pr[q]]]; p = c[:, 0] * (1 - bc[q].sum(1))[:, None] + c[:, 1] * bc[q][:, :1] + c[:, 2] * bc[q][:, 1:]; x, y = (p[:, 0] % 1 * im.shape[1]).astype(int) % im.shape[1], (p[:, 1] % 1 * im.shape[0]).astype(int) % im.shape[0]; C[q] *= im[y, x]
            if self.tint is not None: q = self.tint[pr] > 0; C[q] = .35 * C[q] + .65 * np.array([[0, 0, 0], [1, .05, .05], [.1, .3, 1]])[self.tint[pr][q]]
            C *= (.45 + .55 * np.abs(n @ [.35, .5, .79]))[:, None]; g = self.glass[m] & (True if self.tint is None else self.tint[pr] == 0); I[i[~g]] = C[~g] * veil[i[~g]]; I[i[g]] = veil[i[g]]; veil[i[g]] = veil[i[g]] * [.72]; I[i[g]] = [.6, .85, 1.]; O[i[g]] += D[i[g]] * (t[g] + 1e-3)[:, None]; todo = i[g]
        return (np.clip(I, 0, 1) * 255).astype(np.uint8).reshape(h, w, 3)[:, :, ::-1].copy()


def gather(src: Source, ids=(), hide=()) -> Eye:
    P = [p for p in src.pieces.values() if p.id not in hide]; o = np.cumsum([0] + [len(p.V) for p in P]); return Eye(np.concatenate([p.V for p in P]), np.concatenate([p.F + k for p, k in zip(P, o)]), np.concatenate([p.mat for p in P]), np.concatenate([p.uv for p in P]), src.materials, src.glb, np.concatenate([np.full(len(p.F), int(p.id in ids)) for p in P]))


def part(path, name: str, out) -> None:
    h = House(path); h.load_geometry(); p = h.parts[name]; mats = [dict(name=s) for s in {s.material for v in h.nodes.values() for s in v}]; M = {m["name"]: i for i, m in enumerate(mats)}; real = {m.get("name"): m for m in h.materials}; mats = [real.get(m["name"], m) for m in mats]
    def scene(v, solid):
        L = []; a = np.array(p.get("axis", [0, 0, 1]), float) * p.get("open_sign", 1)
        def go(V):
            if p["kind"] == "fixed" or not v: return V
            if p["kind"] == "slide": return V + a * v
            r = np.radians(v) / 2; return (V - p["pivot"]) @ rot([np.cos(r), *(np.sin(r) * a)]).T + p["pivot"]
        for o, S in ({} if solid else h.nodes).items():
            for s in S: L.append((go(s.V) if o == name else s.V, s.F, M[s.material], int(o == name)))
        for s in h.shapes if solid else []: L.append((go(s.V) if s.owner == name else s.V, s.F, 0, 1 if s.owner == name else 2))
        k = np.cumsum([0] + [len(l[0]) for l in L]); return Eye(np.concatenate([l[0] for l in L]), np.concatenate([l[1] + i for l, i in zip(L, k)]), np.concatenate([np.full(len(l[1]), l[2]) for l in L]), np.zeros((k[-1], 2)), mats, None, np.concatenate([np.full(len(l[1]), l[3]) for l in L]))
    V = np.concatenate([s.V for s in h.shapes if s.owner == name]); c = (V.min(0) + V.max(0)) / 2; R = rot(h.c["shapes"][next(s.i for s in h.shapes if s.owner == name)].get("quat", [1, 0, 0, 0])); e = np.ptp(V @ R, axis=0); n = R[:, int(np.argmin(e))]; z = V[:, 2].min(); r = p.get("range", [0, 0]); far = max(r, key=abs); size = max(1.6, 2.2 * e.max() if e[2] < 1 else 2.4); rows = []; shut = scene(0, False); others = [k for k, i in enumerate(shut.tint) if i != 1]; import open3d as o3d; room = o3d.t.geometry.RaycastingScene(); room.add_triangles(shut.V.astype(np.float32), shut.F[others].astype(np.uint32)); eyes = []
    for s_ in (1, -1):                                                        # the farthest place up to 1.9 m away from which nothing hides the closed part
        D = np.array([s_ * n * np.cos(t) + np.cross(n, [0, 0, 1]) * np.sin(t) + [0, 0, u] for t in np.radians([25, -25, 45, -45, 0, 60, -60]) for u in (.15, .5, -.1)]); D /= np.linalg.norm(D, axis=1, keepdims=True); o = c + s_ * n * (e.min() / 2 + .03); free = np.minimum(room.cast_rays(np.c_[np.broadcast_to(o, D.shape), D].astype(np.float32))["t_hit"].numpy() - .05, 1.9); k = int(np.argmax(free - .002 * np.arange(len(free)))); eyes.append(o + D[k] * max(float(free[k]), .1))
    for v in (0, far / 2, far) if p["kind"] != "fixed" else (0,):
        a, b = scene(v, False), scene(v, True); top = [*c[:2], z + min(.95, e[2] * .9)]; side, back = eyes
        q = [a.shot(top, [*c[:2], top[2] - 1], 420, 420, level=True, size=size, up=(0, 1, 0)), b.shot(top, [*c[:2], top[2] - 1], 420, 420, level=True, size=size, up=(0, 1, 0)), a.shot(side, c, 420, 420, fov=85), a.shot(back, c, 420, 420, fov=85)]
        for im, sc in ((q[0], a), (q[1], b)):
            at = lambda u: (int(210 + (u[0] - c[0]) * 420 / size), int(210 - (u[1] - c[1]) * 420 / size))
            for i, u, w in cut(sc.V[sc.F], top[2]): cv2.line(im, at(u), at(w), (0, 0, 220) if sc.tint[i] == 1 else (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(q[0], f"{name} at {v:g}", (8, 20), 0, .55, (0, 0, 0), 2); rows.append(np.hstack(q))
    cv2.imwrite(str(out), np.vstack(rows)); print(f"{out}: rows closed, half, open; from above (x right, y up), the same as collision, from both sides; red: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["list", "plan", "view", "part"]); ap.add_argument("file"); ap.add_argument("name", nargs="?"); ap.add_argument("--out", default="look.png"); ap.add_argument("--all", action="store_true"); ap.add_argument("--near", type=float, nargs="+")
    ap.add_argument("--z", type=float, default=1.0); ap.add_argument("--window", type=float, nargs=4); ap.add_argument("--ids", type=int, nargs="+", default=[]); ap.add_argument("--hide", type=int, nargs="+", default=[]); ap.add_argument("--eye", type=float, nargs=3); ap.add_argument("--at", type=float, nargs=3); ap.add_argument("--fov", type=float, default=70)
    ap.add_argument("--px", type=float, default=0, help="pixels per metre of a plan"); ap.add_argument("--bodies", action="store_true", help="join the scraps of every node with more than 500 pieces, as src.bodies does")
    ap.add_argument("--scale", type=float, default=1); ap.add_argument("--origin", type=float, nargs=2, default=(0, 0)); ap.add_argument("--z0", type=float, default=0); ap.add_argument("--turn", type=float, default=0); ap.add_argument("--lying", action="store_true"); a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8"); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.what == "part": return part(a.file, a.name, a.out)
    src = Source(a.file, a.scale, a.origin, a.z0, a.turn, a.lying)
    if a.bodies:
        for n in {p.node for p in src.pieces.values()}:
            if len(q := [i for i, p in src.pieces.items() if p.node == n]) > 500: src.bodies(q)
    if a.what == "list": listing(src, a.all, a.near)
    elif a.what == "plan": plan(src, a.z, a.out, a.ids, a.window, a.px)
    else: cv2.imwrite(a.out, gather(src, a.ids, a.hide).shot(a.eye, a.at, fov=a.fov)); print(a.out)


if __name__ == "__main__": main()
