"""Step 1a.3 crop. Run: blender -b -P tools/02_crop.py -- raw/<in>.glb work/apartment_cropped.glb
Keeps loose parts inside tools/boundary.json, drops those outside, bisects the few that cross.
The source GLB groups geometry by material (one node, 134 primitives), so the "bbox centre inside polygon" test
is applied per loose part (spec step 4 fallback), not per node. Writes docs/crop_log.md."""
import bpy, bmesh, sys, os, json, re
import numpy as np
from mathutils import Vector

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, "tools", "boundary.json")))
P_GL = np.array(B["polygon_xz"], float)
POLY = np.c_[P_GL[:, 0], -P_GL[:, 1]]          # glTF (X,Z) -> Blender (X,Y=-Z)
LONG, SLIVER = B["long_island_m"], B["sliver_m"]
log = []; L = log.append

def pip(px, py):
    res = np.zeros(len(px), bool); n = len(POLY)
    for i in range(n):
        x1, y1 = POLY[i]; x2, y2 = POLY[(i + 1) % n]
        c = (y1 > py) != (y2 > py)
        xi = (x2 - x1) * (py - y1) / ((y2 - y1) if y2 != y1 else 1e-30) + x1
        res ^= c & (px < xi)
    return res

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src, merge_vertices=False)
objs = [o for o in bpy.data.objects if o.type == "MESH"]
L(f"# Crop log\n\nsource `{os.path.basename(src)}`; mesh objects after import: {len(objs)}; polygon (glTF X,Z): {P_GL.tolist()}\n")
tot_before = tot_after = 0
crossing_rows = []; per_mat = {}

for obj in objs:
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    me = obj.data
    nf = len(me.polygons); tot_before += nf
    assert all(p.loop_total == 3 for p in me.polygons), "non-triangle faces"
    fv = np.empty(nf * 3, np.int64); me.polygons.foreach_get("vertices", fv)
    mat = np.empty(nf, np.int64); me.polygons.foreach_get("material_index", mat)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    cc = co[fv]                                           # corner positions (3nf,3)
    # --- loose parts: weld by (material, position), then connected components
    key = np.c_[np.repeat(mat, 3), np.round(cc / 1e-4)].astype(np.int32)
    _, uid = np.unique(key.view([("", key.dtype)] * 4).ravel(), return_inverse=True)
    uid = uid.reshape(-1); nu = uid.max() + 1
    u = uid.reshape(nf, 3); a = np.r_[u[:, 0], u[:, 1], u[:, 2]]; b = np.r_[u[:, 1], u[:, 2], u[:, 0]]
    lab = np.arange(nu)
    while True:
        la, lb = lab[a], lab[b]
        if (la == lb).all(): break
        m = np.minimum(la, lb); np.minimum.at(lab, la, m); np.minimum.at(lab, lb, m)
        while True:
            nl = lab[lab]
            if (nl == lab).all(): break
            lab = nl
    fl = lab[u[:, 0]]; isl, finv = np.unique(fl, return_inverse=True); ni = len(isl)
    cinv = np.repeat(finv, 3)
    lo = np.full((ni, 3), np.inf); hi = np.full((ni, 3), -np.inf)
    np.minimum.at(lo, cinv, cc); np.maximum.at(hi, cinv, cc)
    ins = pip(cc[:, 0], cc[:, 1])
    nin = np.bincount(cinv, ins, ni); ntot = np.bincount(cinv, minlength=ni)
    # closed-surface test per island (every welded edge shared by exactly 2 faces)
    ek = np.minimum(a, b).astype(np.int64) * nu + np.maximum(a, b)
    ue, einv, ecnt = np.unique(ek, return_inverse=True, return_counts=True)
    ef = np.tile(np.arange(nf), 3); bad = ecnt[einv] != 2
    open_isl = np.bincount(finv[ef[bad]], minlength=ni) > 0
    cen = (lo + hi) / 2; cen_in = pip(cen[:, 0], cen[:, 1])
    pb_lo, pb_hi = POLY.min(0), POLY.max(0)
    overlap = ~((hi[:, 0] < pb_lo[0]) | (lo[:, 0] > pb_hi[0]) | (hi[:, 1] < pb_lo[1]) | (lo[:, 1] > pb_hi[1]))
    ext = np.maximum(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1])
    allin = nin == ntot; none = (nin == 0) & ~overlap
    cross = ~allin & ~none
    keep_cross = cross & (cen_in | (ext > LONG))
    drop = none | (cross & ~keep_cross)
    L(f"## object `{obj.name}`: faces {nf}, loose parts {ni}: inside {int(allin.sum())}, outside {int(none.sum())}, crossing {int(cross.sum())} (bisected {int(keep_cross.sum())}, dropped {int((cross & ~keep_cross).sum())})\n")
    mname = lambda k: me.materials[int(mat[np.where(finv == k)[0][0]])].name
    for k in np.where(cross)[0]:
        crossing_rows.append(f"| {mname(k)} | {int((finv == k).sum())} | x {lo[k,0]:.2f}..{hi[k,0]:.2f}, z {-hi[k,1]:.2f}..{-lo[k,1]:.2f} | {'open' if open_isl[k] else 'closed'} | {'bisect' if keep_cross[k] else 'drop'} |")
    # per-material stats
    for mi in np.unique(mat):
        sel = mat == mi; nm = me.materials[int(mi)].name
        kf = sel & ~drop[finv]
        per_mat[nm] = (int(sel.sum()), int(kf.sum()), len(np.unique(finv[sel])), len(np.unique(finv[kf])))
    # --- apply
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    cross_faces = {int(k): [bm.faces[i] for i in np.where(finv == k)[0]] for k in np.where(keep_cross)[0]}
    del_faces = [bm.faces[i] for i in np.where(drop[finv])[0]]
    planes = [((pb_lo[0], 0, 0), (-1, 0, 0)), ((pb_hi[0], 0, 0), (1, 0, 0)), ((0, pb_lo[1], 0), (0, -1, 0)), ((0, pb_hi[1], 0), (0, 1, 0))]
    for k, fs in cross_faces.items():
        vs = list({v for f in fs for v in f.verts})
        if not open_isl[k]:
            bmesh.ops.remove_doubles(bm, verts=vs, dist=1e-5)
        fs = [f for f in fs if f.is_valid]
        geom = list({*fs, *[e for f in fs for e in f.edges], *[v for f in fs for v in f.verts]})
        for co_, no_ in planes:
            geom = [g for g in geom if g.is_valid]
            r = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=Vector(co_), plane_no=Vector(no_), clear_outer=True)
            geom = [g for g in r["geom"] if g.is_valid]
            if not open_isl[k]:
                cut = [g for g in r["geom_cut"] if isinstance(g, bmesh.types.BMEdge) and g.is_valid]
                try: bmesh.ops.holes_fill(bm, edges=cut, sides=0)
                except Exception as ex: L(f"- cap failed island {k}: {ex}")
        fk = [g for g in geom if isinstance(g, bmesh.types.BMFace) and g.is_valid]
        if fk:
            xs = [v.co.x for f in fk for v in f.verts]; ys = [v.co.y for f in fk for v in f.verts]
            if min(max(xs) - min(xs), max(ys) - min(ys)) < SLIVER:
                L(f"- dropped sliver left by bisect: island {k}, {len(fk)} faces, plan {max(xs)-min(xs):.3f} x {max(ys)-min(ys):.3f} m")
                bmesh.ops.delete(bm, geom=fk, context="FACES")
    bmesh.ops.delete(bm, geom=[f for f in del_faces if f.is_valid], context="FACES")
    # notch fallback: faces wholly inside the balcony-side notches
    notch = []
    for f in bm.faces:
        c = f.calc_center_median()
        if not pip(np.array([c.x]), np.array([c.y]))[0]: notch.append(f)
    if notch:
        L(f"- removed {len(notch)} faces whose centre lies outside the polygon after bisect (notch/overhang fallback)")
        bmesh.ops.delete(bm, geom=notch, context="FACES")
    bm.to_mesh(me); bm.free(); me.update()
    tot_after += len(me.polygons)

L(f"\nfaces before {tot_before}, after {tot_after}\n")
L("## Crossing loose parts\n\n| material | faces | extent | surface | decision |\n|---|---|---|---|---|")
log.extend(crossing_rows)
L("\n## Per material (faces before/after, loose parts before/after)\n\n| material | faces | kept | parts | kept parts |\n|---|---|---|---|---|")
for nm, v in per_mat.items():
    if v[1]: L(f"| {nm} | {v[0]} | {v[1]} | {v[2]} | {v[3]} |")
# --- split by material and name objects Apartment_<N>
for obj in [o for o in bpy.data.objects if o.type == "MESH"]:
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL"); bpy.ops.object.mode_set(mode="OBJECT")
for o in [o for o in bpy.data.objects if o.type == "MESH"]:
    if not len(o.data.polygons): bpy.data.objects.remove(o); continue
    mn = o.material_slots[o.data.polygons[0].material_index].material.name
    m = re.search(r"#(\d+)", mn); o.name = f"Apartment_{int(m.group(1)) + 1}" if m else mn
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB")
open(os.path.join(ROOT, "docs", "crop_log.md"), "w", encoding="utf-8").write("\n".join(log))
print("CROP DONE", tot_before, "->", tot_after)
