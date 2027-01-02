"""The conversion tools (docs/house/CONVERT.md): a house squashed into one nameless mesh, in centimetres and moved, comes back as a package the checker passes."""
import sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "tools/house"), str(ROOT)]
import check, sample_houses as SH  # noqa: E402
from convert import Package, Source, area_pieces, cells, fit  # noqa: E402
from mash import mash  # noqa: E402


def write_sample(d: Path) -> Path:
    SH.save(d, *SH.sound()); return d


def test_a_squashed_house_comes_back():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); raw = mash(write_sample(t / "sample"), t / "raw.glb"); src = Source(raw, .01, (3.5, -2.1), .37); assert len({p.node for p in src.pieces.values()}) == 1
        y, _ = SH.sound(); h = Package(src, t / "back"); at = lambda *b: src.find(b[:3], b[3:])
        leaf, front, grip = at(3.9, .9, .014, 4.1, 2, 2.06), at(.95, .4, 0, 1.85, .422, .9), at(1.7, .42, .3, 1.8, .45, .6); assert list(map(len, (leaf, front, grip))) == [1, 1, 1], (leaf, front, grip)
        h.part("hall_door", leaf, room="hall", pivot=[4.02, 1.005, 0], open_sign=-1, passage=True, handle=[4, 1.84, 1.03], swing="approved"); h.part("hall_cupboard", front, more=grip, room="hall", weight="cupboard", pivot=[1.003, .421, 0], handle=[1.75, .43, .475], swing="approved")
        h.thing("stool", at(2.4, 2.7, 0, 2.8, 3.1, .5)); h.thing("cup", at(1.3, .1, .85, 1.5, .3, 1.1), "objects", mass=.2); low = [i for i, p in src.pieces.items() if p.hi[2] < .001 or abs(p.hi[2] - 2.7) < 1e-3]; h.no_solid(low, "floor: the slabs carry it")
        h.slab(SH.GROUND, holes=[SH.HOLE]); h.slab(SH.LOFT, 2.7); treads = sorted((i for i in at(.2, 4.05, 0, 4, 5.05, 2.6)), key=lambda i: src.pieces[i].hi[2]); assert len(treads) == 14
        for k, i in enumerate(treads): h.solid([i], "step", name=f"loft_stairs_step_{k + 1}")
        sill = at(3.9, .9, 0, 4.1, 2, .013); h.solid(sill, "floor"); rest = [i for i in src.pieces if i not in h.solids and i not in h.bare]; n = h.solid(rest, "wall"); assert n["cells"] == 0, n
        house = {k: v for k, v in y.items() if k not in ("parts", "furniture", "objects")}; house["surfaces"]["glass"] = [m["name"] for m in src.materials if m.get("alphaMode") == "BLEND"]
        assert h.write(house)["no_collision"] == []; r = check.check(t / "back", draw=False); assert r["result"] == "passed", [(f["rule"], f["what"], f["message"]) for f in r["findings"] if f["level"] == "error"]; assert r["level"] == 2, r["next_level_lacks"]


def test_floor_of_any_outline_keeps_its_area():
    L = [[0, 0], [5, 0], [5, 2], [3, 4], [0, 4]]; hole = [[1, 1], [2, 1], [1.5, 2]]; area = lambda P: abs(sum(P[i][0] * P[i - 1][1] - P[i - 1][0] * P[i][1] for i in range(len(P)))) / 2; got = sum(area(p) for p in area_pieces(L, [hole])); assert abs(got - (area(L) - area(hole))) < 1e-9


def test_cells_follow_a_mesh_that_is_no_box():
    """A wall with a slanted end and a sphere-like lump, as one mesh."""
    import open3d as o3d
    b = o3d.geometry.TriangleMesh.create_sphere(.3, 12); V = np.asarray(b.vertices) + [0, 0, 1]
    import types; p = types.SimpleNamespace(V=V, F=np.asarray(b.triangles)); S = cells([p]); s = o3d.t.geometry.RaycastingScene(); s.add_triangles(V.astype(np.float32), p.F.astype(np.uint32)); C = np.array([np.array(q["pos"]) + np.array(q["half_size"]) * k for q in S for k in np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), -1).reshape(-1, 3)], np.float32)
    far = s.compute_signed_distance(C).numpy(); assert far.max() < .035; vol = sum(8 * np.prod(q["half_size"]) for q in S); assert abs(vol / (4 / 3 * np.pi * .3 ** 3) - 1) < .15, vol


def test_a_sheet_that_is_in_the_file_twice_counts_once():
    from glb_write import write
    with tempfile.TemporaryDirectory() as t:
        V = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], float); F = np.array([[0, 1, 2], [0, 2, 3]]); write(Path(t) / "a.glb", {"n": [("m", V, np.concatenate([F, F, F[:, ::-1]]))]}, {"m": (1, 1, 1, 1)}); s = Source(Path(t) / "a.glb"); assert len(s.pieces) == 1 and s.doubled == 2, (len(s.pieces), s.doubled)


def test_boxes_that_share_a_face_stay_whole():
    from glb_write import write
    from package import solid
    with tempfile.TemporaryDirectory() as t:
        B = [solid(SH.box(*b, "m")) for b in ((0, 1, 0, 1, 0, 1), (1, 2, 0, 1, 0, 1), (0, 1, 0, 1, 1, 1.3), (1, 1.5, 1, 2, 0, 1))]; V = np.concatenate([v for v, _ in B]); F = []
        for k, (v, f) in enumerate(B): q = v[f]; bad = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q.mean(1) - v.mean(0)) < 0; f = f.copy(); f[bad] = f[bad][:, ::-1]; F.append(f + 8 * k)
        write(Path(t) / "a.glb", {"n": [("m", V, np.concatenate(F))]}, {"m": (1, 1, 1, 1)}); s = Source(Path(t) / "a.glb"); S, n = fit(list(s.pieces.values())); assert len(s.pieces) == 4 and n["whole"] == 4 and n["cells"] == 0, (len(s.pieces), n)


def test_scraps_become_one_body():
    from glb_write import write
    from package import solid
    with tempfile.TemporaryDirectory() as t:
        V, F = solid(SH.box(0, 1, 0, .3, 0, .05, "m")); T = V[F]; T = T + np.random.default_rng(0).uniform(-2e-4, 2e-4, T.shape); far = T + [0, 2, 0]; A = np.concatenate([T, far]).reshape(-1, 3); write(Path(t) / "a.glb", {"n": [("m", A, np.arange(len(A)).reshape(-1, 3))]}, {"m": (1, 1, 1, 1)}); s = Source(Path(t) / "a.glb"); assert len(s.pieces) > 10
        assert len(s.bodies(list(s.pieces))) == 2 and len(s.pieces) == 2


def test_closed_double_door_has_no_gap_in_the_middle():
    """Two leaves that meet: the checker used to report the other leaf as a gap."""
    with tempfile.TemporaryDirectory() as t:
        y, S = SH.sound(); d = next(s for s in S if s["owner"] == "hall_door"); a, b = d["pos"][1] - d["half_size"][1], d["pos"][1] + d["half_size"][1]; m = (a + b) / 2; S.remove(d); p = y["parts"][0]
        for n, u, v, piv, sg in (("leaf_1", a, m - .002, a, -1), ("leaf_2", m + .002, b, b, 1)): S.append(SH.box(3.98, 4.02, u, v, .017, 2.055, "wood", owner=n)); y["parts"].append({**p, "name": n, "pivot": [4.02, piv, 0], "open_sign": sg, "size_wh_m": [v - u, 2.038], "handle_site": [4, (u + v) / 2, 1.03]})
        y["parts"].remove(p); y["frame"]["scale_check"][0]["what"] = "height of leaf_1"; SH.save(Path(t), y, S); r = check.check(t, draw=False); assert r["result"] == "passed", r["findings"]; assert not [f for f in r["findings"] if f["rule"] == "D4"], r["findings"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
