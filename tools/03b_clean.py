"""Step 1a.6 clean (geometry): drop zero-area and duplicate faces, merge duplicate vertices, make closed solids face outward.
Run: blender -b -P tools/03b_clean.py -- work/apartment_closed.glb work/apartment_clean.glb
Open (single-sided) surfaces such as wall quads are NOT re-oriented: their facing is authored and a 'recalculate' could flip them."""
import bpy, bmesh, sys, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "tools"))
from islands import label_islands
src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
rows = []; tot = dict(faces0=0, zero=0, dup=0, flipped_faces=0, flipped_islands=0, v0=0, v1=0, faces1=0)
for obj in [o for o in bpy.data.objects if o.type == "MESH"]:
    me = obj.data; nf = len(me.polygons)
    if nf == 0: continue
    # world-space corner positions (objects keep their joint origin; rotation is identity, location only)
    fv = np.empty(nf * 3, np.int64); me.polygons.foreach_get("vertices", fv)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); P = co.reshape(-1, 3)[fv].reshape(nf, 3, 3)
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    zero = area < 1e-10
    mat = np.empty(nf, np.int64); me.polygons.foreach_get("material_index", mat)
    key = np.round(np.sort(np.round(P.reshape(nf, 9) / 1e-5), axis=1)).astype(np.int64)   # order-insensitive-ish vertex-set key (coarse)
    # exact duplicate faces: same material and same three vertex positions (any order/orientation)
    srt = np.sort(np.round(P / 1e-5).astype(np.int64).reshape(nf, 3, 3).view([("", np.int64)] * 3).reshape(nf, 3), axis=1)
    kk = np.c_[mat, srt.view(np.int64).reshape(nf, 9)]
    _, first = np.unique(kk, axis=0, return_index=True)
    dup = np.ones(nf, bool); dup[first] = False
    # closed islands with negative signed volume -> flip outward
    finv, lo, hi = label_islands(me); ni = finv.max() + 1
    vol = np.bincount(finv, np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])) / 6, ni)
    # closed test on welded edges
    ids = np.round(P / 1e-4).astype(np.int64); _, uid = np.unique(ids.reshape(-1, 3), axis=0, return_inverse=True); u = uid.reshape(nf, 3)
    a = np.r_[u[:, 0], u[:, 1], u[:, 2]]; b = np.r_[u[:, 1], u[:, 2], u[:, 0]]
    ek = np.minimum(a, b) * (uid.max() + 1) + np.maximum(a, b); ue, einv, cnt = np.unique(ek, return_inverse=True, return_counts=True)
    bad = cnt[einv] != 2; openi = np.bincount(finv[np.tile(np.arange(nf), 3)[bad]], minlength=ni) > 0
    bbv = np.prod(np.maximum(hi - lo, 1e-9), axis=1)
    consistent = (np.abs(vol) > 0.3 * bbv) & (np.abs(vol) < 1.05 * bbv)      # a consistently wound solid fills a sensible share of its bbox
    flip_isl = (~openi) & (vol < -1e-9) & consistent; flip = flip_isl[finv] & ~zero & ~dup
    tot["mixed"] = tot.get("mixed", 0) + int(((~openi) & (vol < -1e-9) & ~consistent).sum())
    for k in np.where(flip_isl)[0]:
        d = hi[k] - lo[k]; fi = np.where(finv == k)[0][0]
        print(f"FLIP {obj.name:22s} mat={me.materials[int(mat[fi])].name[:40]:40s} faces={int((finv==k).sum()):5d} size={np.round(d,2).tolist()} vol={vol[k]:.3f}")
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    v0 = len(bm.verts)
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.where(zero | dup)[0]], context="FACES")
    bm.faces.ensure_lookup_table()
    # re-map flipped faces: surviving faces keep order, so recompute mask on survivors
    keep = np.where(~(zero | dup))[0]; fl = flip[keep]
    if fl.any(): bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.where(fl)[0]])
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    tot["v0"] += v0; tot["v1"] += len(bm.verts)
    bm.to_mesh(me); bm.free(); me.update()
    tot["faces0"] += nf; tot["zero"] += int(zero.sum()); tot["dup"] += int((dup & ~zero).sum()); tot["flipped_faces"] += int(flip.sum()); tot["flipped_islands"] += int(flip_isl.sum()); tot["faces1"] += len(me.polygons)
# decorative high-poly furniture only (never doors, cupboards, drawers, walls): collapse-decimate to fit the 15 MB budget
DECIMATE = {"Apartment_106": 0.35}      # carved dark-wood dining chairs: 165k faces
for name, ratio in DECIMATE.items():
    o = bpy.data.objects.get(name)
    if o is None: continue
    n0 = len(o.data.polygons); bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    m = o.modifiers.new("dec", "DECIMATE"); m.ratio = ratio; m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier="dec"); tot["faces1"] += len(o.data.polygons) - n0
    tot.setdefault("decimated", []).append((name, n0, len(o.data.polygons)))
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB")
msg = f"""
## Clean (Blender, tools/03b_clean.py)

- faces {tot['faces0']} -> {tot['faces1']}: removed {tot['zero']} zero-area and {tot['dup']} duplicate faces
- vertices (Blender mesh data) {tot['v0']} -> {tot['v1']} after merging duplicates (1 micron)
- closed solids with inward winding flipped outward: {tot['flipped_islands']} islands ({tot['flipped_faces']} faces)
- closed solids with mixed/inconsistent winding left untouched: {tot.get('mixed',0)} islands (tiny hardware boxes; flagged, not guessed)
- decimated (decorative only): {tot.get('decimated')}
- open single-sided surfaces (walls etc.) deliberately not re-oriented; hidden-face culling limited to exact duplicates (no occlusion test)
"""
open(os.path.join(ROOT, "docs", "clean_log.md"), "w", encoding="utf-8").write(msg); print("CLEAN DONE", tot)
