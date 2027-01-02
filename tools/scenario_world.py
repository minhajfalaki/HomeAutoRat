"""A test world for SPEC_CHANGING_HOME 5f: the sensor scene with its loose furniture cut free, and a store of things to put on the floor. House-agnostic.

    .venv/Scripts/python.exe tools/scenario_world.py [--check]        # -> work/changing_5f/world/{world.mjb, world.json, *.obj}

In the scene all furniture is part of the static house: one visual mesh per material and one set of 4 cm collision boxes. Nothing in it can be moved. The model files are left
alone; this makes a copy in memory:
  pieces     the connected pieces of the static meshes, joined where they touch, that stand on the floor, are the size of a chair, a stool or a small table (`SIZE`), and touch
             nothing else that stands or hangs there, and do not stand with a side against a wall. Found by shape: the scene has no names for them.
  cut        a piece's triangles leave the static meshes and become the meshes of a mocap body of its own; the 4 cm collision cubes nearest to its surface go with it.
  things     mocap bodies kept far below the floor until a case puts them somewhere: boxes 10-40 cm, and low, dark and thin ones for the extra set.
The house model that navigation uses (map, reference cloud) still has every piece where it stood: that is the point of the test.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from sim.estimated import SCENE
from sim.house import HOUSE
from sim.nav_bridge import geom_boxes, house_data

OUT = ROOT / "work" / ("changing_5f/world" if HOUSE.name == "flat" else f"worlds/{HOUSE.name}")
SIZE = dict(height=(0.30, 1.25), long=(0.30, 1.10), short=(0.25, 1.0))      # m, bounding box
GAP = 0.004                       # m, true distance to anything else, or the piece is not loose
BACKED, WALL = 0.4, 0.06          # more than this share of a side with something within WALL m behind it: built in, not loose
CUBE = 0.04                       # m, the collision model's cubes
WOOD, DARK = [0.72, 0.52, 0.32, 1], [0.03, 0.03, 0.03, 1]
# name, kind, size x, y, z in m, colour
THINGS = [(f"box_{int(100 * h)}{t}", "box", w, dd, h, c) for h, w, dd in ((.10, .15, .20), (.15, .20, .20), (.20, .30, .20), (.25, .25, .30), (.30, .30, .30), (.40, .40, .40))
          for t, c in (("a", WOOD), ("b", [0.20, 0.42, 0.62, 1]))] + \
         [("low_10", "low", .30, .20, .10, [0.8, 0.8, 0.78, 1]), ("low_14", "low", .20, .14, .14, WOOD), ("low_20", "low", .25, .25, .20, WOOD), ("low_34", "low", .25, .20, .34, WOOD),
          ("dark_10", "dark", .30, .20, .10, DARK), ("dark_20", "dark", .25, .20, .20, DARK), ("dark_34", "dark", .25, .25, .34, DARK),
          ("thin_post", "thin", .03, .03, .34, WOOD), ("thin_board", "thin", .50, .02, .25, WOOD), ("thin_bar", "thin", .60, .05, .10, WOOD), ("thin_dark", "thin", .03, .03, .30, DARK)]


def read_obj(path: Path):
    """(v, vt, vn, faces (n, 3, 3) of v / vt / vn indices, -1 where missing)."""
    v, vt, vn, f = [], [], [], []
    for l in open(path):
        p = l.split()
        if not p:
            continue
        if p[0] == "v": v.append(p[1:4])
        elif p[0] == "vt": vt.append(p[1:3])
        elif p[0] == "vn": vn.append(p[1:4])
        elif p[0] == "f":
            q = [[int(x) - 1 if x else -1 for x in (c.split("/") + ["", ""])[:3]] for c in p[1:]]
            f += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)]
    return np.array(v, float).reshape(-1, 3), np.array(vt, float).reshape(-1, 2), np.array(vn, float).reshape(-1, 3), np.array(f, int).reshape(-1, 3, 3)


def write_obj(path: Path, M, keep: np.ndarray, shift=np.zeros(3)) -> None:
    v, vt, vn, f = M; f = f[keep]; out = []; g = f.copy()
    for k, (tag, a) in enumerate((("v", v - shift), ("vt", vt), ("vn", vn))):
        u = np.unique(f[:, :, k]); u = u[u >= 0]
        if len(u):
            out += [tag + " " + " ".join(f"{x:.6f}" for x in a[i]) for i in u]; new = np.full(len(a), 0); new[u] = np.arange(1, len(u) + 1); g[:, :, k] = np.where(f[:, :, k] >= 0, new[f[:, :, k]], 0)
    s = lambda c: "/".join(str(x) if x else "" for x in c).rstrip("/")
    out += ["f " + " ".join(s(c) for c in t) for t in g]
    path.write_text("\n".join(out) + "\n")


def components(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Component number per triangle; triangles are connected where they share a corner position."""
    k = np.unique(np.round(V, 4), axis=0, return_inverse=True)[1].ravel(); F = k[F]; p = np.arange(k.max() + 1)
    while True:
        q = p.copy(); np.minimum.at(q, F.ravel(), np.repeat(p[F].min(1), 3)); q = q[q]
        if (q == p).all():
            return np.unique(p[F[:, 0]], return_inverse=True)[1]
        p = q


def surface(T: np.ndarray, step: float, rng) -> np.ndarray:
    """Points on triangles (n, 3, 3), about one per step^2, and all corners."""
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; n = rng.poisson(a / step ** 2); i = np.repeat(np.arange(len(T)), n)
    u, v = np.sqrt(rng.random((len(i), 1))), rng.random((len(i), 1))
    return np.vstack([(1 - u) * T[i, 0] + u * (1 - v) * T[i, 1] + u * v * T[i, 2], T.reshape(-1, 3)])


def dist_to(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Distance from points to the nearest triangle."""
    import open3d as o3d
    if not len(T):
        return np.full(len(P), np.inf)
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(T.reshape(-1, 3).astype(np.float32), np.arange(3 * len(T), dtype=np.uint32).reshape(-1, 3))
    return s.compute_distance(P.astype(np.float32)).numpy()


def backed(lo, hi, T) -> float:
    """The largest share of one side of a box that has something right behind it: 1 for a cabinet against a wall."""
    import open3d as o3d
    if not len(T):
        return 0.0
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(T.reshape(-1, 3).astype(np.float32), np.arange(3 * len(T), dtype=np.uint32).reshape(-1, 3)); worst = 0.0
    for ax in (0, 1):
        for sg, at in ((-1, lo[ax]), (1, hi[ax])):
            u, z = np.meshgrid(np.linspace(lo[1 - ax], hi[1 - ax], 15)[1:-1], np.linspace(max(lo[2], 0.1), hi[2], 15)[1:-1]); R = np.zeros((u.size, 6), np.float32)
            R[:, ax] = at - sg * 0.03; R[:, 1 - ax] = u.ravel(); R[:, 2] = z.ravel(); R[:, 3 + ax] = sg
            worst = max(worst, float((s.cast_rays(R)["t_hit"].numpy() < 0.03 + WALL).mean()))
    return worst


def find_pieces(meshes: dict) -> tuple[list[dict], np.ndarray]:
    """[{mesh name: triangle mask}, ...] of the loose furniture."""
    parts, rng = [], np.random.default_rng(0)                                 # (mesh, component, lo, hi)
    comp = {n: components(M[0], M[3][:, :, 0]) for n, M in meshes.items()}
    for n, M in meshes.items():
        T = M[0][M[3][:, :, 0]]; c = comp[n]; lo = np.full((c.max() + 1, 3), np.inf); hi = -lo
        np.minimum.at(lo, c, T.min(1)); np.maximum.at(hi, c, T.max(1)); parts += [(n, k, lo[k], hi[k]) for k in range(len(lo))]
    lo, hi = np.array([p[2] for p in parts]), np.array([p[3] for p in parts])
    small = np.flatnonzero(((hi - lo)[:, :2].max(1) < SIZE["long"][1]) & (hi[:, 2] < SIZE["height"][1]) & (hi[:, 2] > 0.02))
    group = {i: i for i in small}
    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]; i = group[i]
        return i
    for a, i in enumerate(small):
        j = small[a + 1:]
        for k in j[((lo[j] - GAP <= hi[i]) & (hi[j] + GAP >= lo[i])).all(1)]:
            group[root(k)] = root(i)
    G: dict = {}
    for i in small:
        G.setdefault(root(i), []).append(i)
    allT = {n: M[0][M[3][:, :, 0]] for n, M in meshes.items()}; out = []
    for v in G.values():
        l, h = lo[v].min(0), hi[v].max(0); s = h - l; a, b = sorted(s[:2])
        if not (l[2] < 0.06 and SIZE["height"][0] < s[2] < SIZE["height"][1] and SIZE["long"][0] <= b <= SIZE["long"][1] and SIZE["short"][0] <= a <= SIZE["short"][1]):
            continue
        mask = {}
        for i in v:
            n, k = parts[i][:2]; mask.setdefault(n, np.zeros(len(allT[n]), bool)); mask[n] |= comp[n] == k
        mine = np.concatenate([allT[n][q] for n, q in mask.items()])
        near = []
        for n, T in allT.items():                                             # everything else that reaches into its box, but for the floor and what lies flat on it
            q = ~mask.get(n, np.zeros(len(T), bool)) & (T.max(1) > l - 0.05).all(1) & (T.min(1) < h + 0.05).all(1) & (T[:, :, 2].max(1) > 0.06); near.append(T[q])
        P = surface(mine, 0.015, rng); gap = float(dist_to(P[P[:, 2] > 0.06], np.concatenate(near)).min())
        if gap >= GAP and backed(l, h, np.concatenate(near)) < BACKED:
            out.append(dict(mask=mask, lo=l, hi=h, gap=gap, tris=mine))
    out.sort(key=lambda p: tuple(np.round(p["lo"], 2)))
    return out


def merge(cubes: set) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy boxes (index lo, hi exclusive) over a set of cube indices."""
    left = set(cubes); out = []
    while left:
        a = min(left); b = [x + 1 for x in a]
        for ax in (2, 1, 0):
            while True:
                r = [range(a[i], b[i]) for i in range(3)]; r[ax] = range(b[ax], b[ax] + 1)
                lay = [(x, y, z) for x in r[0] for y in r[1] for z in r[2]]
                if not all(c in left for c in lay):
                    break
                b[ax] += 1
        for x in range(a[0], b[0]):
            for y in range(a[1], b[1]):
                for z in range(a[2], b[2]):
                    left.discard((x, y, z))
        out.append((np.array(a), np.array(b)))
    return out


def key() -> str:
    """Of everything the world is made from: a house that was changed needs a new one."""
    h = hashlib.sha1()
    for f in [Path(__file__), ROOT / "model/bhl_sensors.xml", HOUSE.yaml, *sorted(HOUSE.build.glob("*.xml"))]:
        if f.exists(): h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def ensure(out: Path = OUT) -> None:
    """Builds the world if there is none, or if it is of the house as it was before."""
    k = out / "world.key"; now = key()
    if (out / "world.mjb").exists() and k.exists() and k.read_text() == now: return
    k.unlink(missing_ok=True); build(out); k.write_text(now)


def build(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True); spec = mujoco.MjSpec.from_file(str(SCENE)); W = spec.worldbody
    m0 = m1 = spec.compile(); d1 = mujoco.MjData(m1); mujoco.mj_kinematics(m1, d1); stat = {k: np.copy(getattr(m0.stat, k)) for k in ("extent", "center", "meansize")}; del m0      # what lies parked under the floor must not change the camera's clipping planes
    seen = {me.name for me in spec.meshes if me.file}; vis = [g for g in W.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in seen]; files = {me.name: (SCENE.parent / me.file).resolve() for me in spec.meshes if me.name in {g.meshname for g in vis}}
    meshes = {n: read_obj(f) for n, f in files.items()}; listed = [q["name"] for q in house_data().get("furniture") or []]; pieces = [] if listed else find_pieces(meshes); rng = np.random.default_rng(0)
    boxes = [g for g in W.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX and not g.name]                # the 4 cm collision model; named boxes are floors
    P0 = np.array([g.pos for g in boxes]); H0 = np.array([g.size for g in boxes]); org = (P0 - H0)[0] if len(boxes) else np.zeros(3); info = []; gone = {n: np.zeros(len(M[3]), bool) for n, M in meshes.items()}
    dead, rest = set(), {}
    for n in listed:                                             # a house that names its loose furniture (STANDARD.md, O1): those are the pieces, each with a body of its own already
        b = next(b for b in W.bodies if b.name == n); spec.delete(b.joints[0]); b.mocap = True; g = [i for i in range(m1.ngeom) if m1.geom_bodyid[i] == m1.body(n).id and m1.geom_contype[i]]; q = geom_boxes(m1, d1, g); lo, hi = np.vstack([np.c_[f, np.full(len(f), z)] for f, z in zip(q.footprints(), q.z_range()[0])]).min(0), np.array([*np.vstack(q.footprints()).max(0), q.z_range()[1].max()])
        info.append(dict(name=n, centre=np.round(b.pos, 4).tolist(), size=(hi - lo).round(3).tolist(), gap_m=0.0, triangles=0, cubes=0))
    T_all = {n: M[0][M[3][:, :, 0]] for n, M in meshes.items()}
    taken = []
    for k, p in enumerate(pieces):
        for n, q in p["mask"].items():
            gone[n] |= q
    for k, p in enumerate(pieces):
        lo, hi = p["lo"], p["hi"]; c = np.array([*(lo + hi)[:2] / 2, 0.0]); hit = np.flatnonzero(((P0 - H0 < hi + CUBE) & (P0 + H0 > lo - CUBE)).all(1) & (P0[:, 2] + H0[:, 2] > 0.001)); mine = set()
        near = np.concatenate([T[~p["mask"].get(n, np.zeros(len(T), bool)) & (T.max(1) > lo - .1).all(1) & (T.min(1) < hi + .1).all(1)] for n, T in T_all.items()])
        for i in hit:
            a = np.round((P0[i] - H0[i] - org) / CUBE).astype(int); b = np.round((P0[i] + H0[i] - org) / CUBE).astype(int)
            idx = np.stack(np.meshgrid(*[np.arange(a[j], b[j]) for j in range(3)], indexing="ij"), -1).reshape(-1, 3); C = org + (idx + .5) * CUBE
            d = dist_to(C, p["tris"]); own = (d < CUBE) & (d < dist_to(C, near)) & (C > lo - CUBE).all(1) & (C < hi + CUBE).all(1)
            if own.any():
                left = rest.pop(i, None); left = set(map(tuple, idx)) if left is None else left; o = set(map(tuple, idx[own])) & left; mine |= o; rest[i] = left - o; dead.add(i)
        body = W.add_body(name=f"piece_{k + 1}", mocap=True, pos=c)
        for n, q in p["mask"].items():
            f = out / f"piece_{k + 1}__{n}.obj"; write_obj(f, meshes[n], q, c); src = next(g for g in vis if g.meshname == n)
            spec.add_mesh(name=f"piece_{k + 1}__{n}", file=str(f), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"piece_{k + 1}__{n}", material=src.material, group=1, contype=0, conaffinity=0, density=0)
        for a, b in merge(mine):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=org + (a + b) / 2 * CUBE - c, size=(b - a) / 2 * CUBE, group=3, rgba=[.5, .5, .55, 1], condim=3, friction=[.8, .01, .001])
        info.append(dict(name=body.name, centre=c.round(4).tolist(), size=(hi - lo).round(3).tolist(), gap_m=round(p["gap"], 4), triangles=int(len(p["tris"])), cubes=len(mine)))
    for i in sorted(dead):
        for a, b in merge(rest[i]):
            W.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=org + (a + b) / 2 * CUBE, size=(b - a) / 2 * CUBE, group=3, rgba=[.5, .5, .55, 1], condim=3, friction=[.8, .01, .001])
    for i in dead:
        spec.delete(boxes[i])
    for me in spec.meshes:
        if me.name in gone and gone[me.name].any():
            if gone[me.name].all():
                spec.delete(next(g for g in vis if g.meshname == me.name)); continue
            f = out / f"rest__{me.name}.obj"; write_obj(f, meshes[me.name], ~gone[me.name]); me.file = str(f)
    for i, (n, kind, x, y, z, c) in enumerate(THINGS):
        W.add_body(name=n, mocap=True, pos=[0, 0, -5 - i]).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[x / 2, y / 2, z / 2], rgba=c, group=1)        # seen and solid
    m = spec.compile(); m.stat.extent, m.stat.meansize = float(stat["extent"]), float(stat["meansize"]); m.stat.center[:] = stat["center"]; mujoco.mj_saveModel(m, str(out / "world.mjb"), None)
    w = dict(scene=str(SCENE.name), pieces=info, things=[dict(name=n, kind=k, size=[x, y, z]) for n, k, x, y, z, _ in THINGS])
    json.dump(w, open(out / "world.json", "w"), indent=1)
    return w


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.parse_args()
    for p in build()["pieces"]:
        print(p)
