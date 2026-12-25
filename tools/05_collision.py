"""Step 05a (Blender): per-part collision boxes + measured depths + surface voxels of the static scene (05b_boxes.py turns the voxels into boxes).
blender -b -P tools/05_collision.py -- <abs articulated.glb> <abs manifest.json> <abs out parts.json> <abs out surface_voxels.npz>

Output coordinates are the manifest frame (MuJoCo Z-up, origin moved): MJ = (bx - X0, by + Y0, bz) from Blender world.
  * static scene: surface of every static mesh -> 4 cm voxels (closed small objects filled) -> greedy boxes. Floor is one box.
    Geometry above 2.4 m (ceiling, lights, fan) and below 2 cm (floor surface) is left out.
  * each articulated cabinet part: door/drawer slab box (shrunk for a gap), handle box, and the cell behind it
    (measured depth D by ray cast) becomes an open box of five thin walls; static voxels inside the cell are carved out.
  * house door leaves / balcony panel: leaf box (shrunk 3 mm) + handle box from the mesh.
  * robot_spawn: the point in the living area with the largest clearance."""
import bpy, sys, json, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, __file__.rsplit("tools", 1)[0] + "tools")
from islands import label_islands
src, man_path, out_json, out_vox = sys.argv[sys.argv.index("--") + 1:][:4]
man = json.load(open(man_path)); X0, Y0 = man["frame"]["origin_gltf_xz"]; parts = man["parts"]
V = 0.04; TOPCUT = 2.4; SLAB_T = 0.02; GAP = 0.003; WALL = 0.012
to_mj = lambda p: [round(float(p[0] - X0), 4), round(float(p[1] + Y0), 4), round(float(p[2]), 4)]
from_mj = lambda p: Vector((p[0] + X0, p[1] - Y0, p[2]))
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
names = {p["name"] for p in parts if p.get("pivot") is not None}
objs = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
part_objs = {n: objs[n] for n in names if n in objs}
static = [o for n, o in objs.items() if n not in part_objs and len(o.data.polygons)]

def world_tris(o):
    me = o.data; me.calc_loop_triangles(); M = np.array(o.matrix_world)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = (np.c_[co.reshape(-1, 3), np.ones(len(me.vertices))] @ M.T)[:, :3]
    t = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t)
    return co, t.reshape(-1, 3)

def world_verts(o):
    me = o.data; M = np.array(o.matrix_world)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    return (np.c_[co.reshape(-1, 3), np.ones(len(me.vertices))] @ M.T)[:, :3]

# ---- BVH of the static scene (for depth measurement)
allv, allf, off = [], [], 0
for o in static:
    co, t = world_tris(o); allv.append(co); allf.append(t + off); off += len(co)
SV = np.concatenate(allv); SF = np.concatenate(allf)
bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in SV], [tuple(map(int, f)) for f in SF])

# ---- parts
derived = {"parts": {}, "frame": man["frame"]}
cells = []        # carve boxes in Blender coords (lo, hi)
for p in parts:
    n = p["name"]
    if n not in part_objs and n != "main_door": continue
    o = part_objs.get(n)
    if o is None: continue
    d = {}
    if p.get("front"):
        fr = p["front"]; c = from_mj(fr["centre"]); outv = Vector((fr["outward"][0], fr["outward"][1], 0)).normalized()
        tax = 1 if abs(outv.x) > 0.5 else 0; oa = 1 - tax; sg = 1 if outv[oa] > 0 else -1
        w, h = p["size_wh_m"]; plane = c[oa]
        # depth behind the front: ray from just behind the pocket filler, inward, median of 5 points
        ds = []
        for dt, dz in ((0, 0), (0.3, 0.3), (-0.3, 0.3), (0.3, -0.3), (-0.3, -0.3)):
            q = Vector(c); q[tax] += dt * w / 2; q[2] += dz * h / 2; q[oa] = plane - sg * (SLAB_T + 0.004)
            dv = Vector((0, 0, 0)); dv[oa] = -sg
            hit = bvh.ray_cast(q, dv, 1.0)
            if hit[0] is not None and hit[3] > 0.03: ds.append(hit[3])
        D = float(np.median(ds)) if ds else 0.4
        if p.get("depth_m"): D = float(p["depth_m"])   # owner/manual override of the ray-cast depth
        D = min(max(D, 0.12), 0.65) + SLAB_T + 0.004
        d["measured_depth_m"] = round(D, 3); d["depth_samples"] = len(ds)
        # slab box (outline shrunk by the gap; thickness SLAB_T)
        lo = Vector((0, 0, 0)); hi = Vector((0, 0, 0))
        lo[tax] = c[tax] - w / 2 + GAP; hi[tax] = c[tax] + w / 2 - GAP; lo[2] = fr["bottom_z"] + GAP; hi[2] = fr["top_z"] - GAP
        a, b = plane - sg * (SLAB_T - GAP), plane - sg * GAP; lo[oa], hi[oa] = min(a, b), max(a, b)
        d["slab"] = [to_mj((lo + hi) / 2), [round(float(v), 4) for v in ((hi - lo) / 2)]]
        # handle box: vertices of the part standing proud of the front by > 4 mm, near the handle site
        V3 = world_verts(o); proud = V3[(V3[:, oa] - plane) * sg > 0.004]
        hs = None
        if p.get("handle_site") is not None and len(proud):
            hp = from_mj(p["handle_site"]); near = proud[np.linalg.norm(proud - np.array(hp), axis=1) < 0.12]
            if len(near): hs = (near.min(0), near.max(0))
        if hs is not None:
            hl, hh = hs; hhalf = np.clip((hh - hl) / 2, 0.004, 0.2)
            d["handle"] = [to_mj((hl + hh) / 2), [round(float(v), 4) for v in hhalf]]
        # cell volume (carved from the static voxels, hollowed into five thin walls)
        a, b = plane - sg * D, plane
        cl = Vector((0, 0, 0)); ch = Vector((0, 0, 0)); cl[tax] = c[tax] - w / 2; ch[tax] = c[tax] + w / 2; cl[2] = fr["bottom_z"]; ch[2] = fr["top_z"]
        cl[oa], ch[oa] = min(a, b), max(a, b)
        d["cell"] = dict(lo=to_mj(cl), hi=to_mj(ch), tax=int(tax), oa=int(oa), sign=int(sg), plane=round(float(plane - X0 if oa == 0 else plane + Y0), 4))
        ce = np.array(ch); cf = np.array(cl)
        if sg > 0: ce[oa] += 0.10
        else: cf[oa] -= 0.10          # also carve the 10 cm in front of the door so voxel snapping cannot touch the handle
        cells.append((cf, ce, 0.5 * V + 0.006, n))
        d["kind"] = "cabinet"
    elif n.startswith("balcony_slider"):
        V3 = world_verts(o); lo, hi = V3.min(0), V3.max(0)
        d["slab"] = [to_mj((lo + hi) / 2), [round(float(v - GAP), 4) for v in ((hi - lo) / 2)]]; d["kind"] = "panel"
        cells.append((lo, hi, 0.5 * V + 0.03, n))
    else:
        # house door leaf: slab = big loose parts, handle = small parts away from the hinge
        me = o.data; finv, ilo, ihi = label_islands(me); M = np.array(o.matrix_world)
        def wb(i):
            cs = np.array([[x, y, z, 1] for x in (ilo[i][0], ihi[i][0]) for y in (ilo[i][1], ihi[i][1]) for z in (ilo[i][2], ihi[i][2])]) @ M.T
            return cs[:, :3].min(0), cs[:, :3].max(0)
        piv = np.array(o.matrix_world.translation)
        big = [wb(i) for i in range(len(ilo)) if (ihi[i] - ilo[i]).max() > 0.3]
        small = [wb(i) for i in range(len(ilo)) if (ihi[i] - ilo[i]).max() <= 0.3 and np.linalg.norm(((wb(i)[0] + wb(i)[1]) / 2 - piv)[:2]) > 0.3 * p["size_wh_m"][0]]
        lo = np.min([b[0] for b in big], 0); hi = np.max([b[1] for b in big], 0)
        d["slab"] = [to_mj((lo + hi) / 2), [round(float(v - GAP), 4) for v in ((hi - lo) / 2)]]; d["kind"] = "leaf"
        if small:
            hl = np.min([b[0] for b in small], 0); hh = np.max([b[1] for b in small], 0)
            d["handle"] = [to_mj((hl + hh) / 2), [round(float(max(v, 0.004)), 4) for v in ((hh - hl) / 2)]]
        cells.append((lo, hi, 0.5 * V + 0.06, n))
    derived["parts"][n] = d

# ---- static surface voxels (per object), saved for 05b_boxes.py
V = 0.04; TOPCUT = 2.4
G0 = np.array([-55.6, -8.7, 0.0]); dims = np.ceil((np.array([-45.3, 2.9, TOPCUT]) - G0) / V).astype(int)
def sample(co, t):
    A, B_, C = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]
    ne = np.maximum(np.linalg.norm(B_ - A, axis=1), np.maximum(np.linalg.norm(C - A, axis=1), np.linalg.norm(C - B_, axis=1)))
    n = np.maximum(1, np.ceil(ne / (V * 0.6)).astype(int)); out = [A, B_, C, (A + B_ + C) / 3]
    for k in np.unique(n[n > 1]):
        m = n == k; ii, jj = np.meshgrid(np.arange(k + 1), np.arange(k + 1)); sel = (ii + jj) <= k
        u = (ii[sel] / k)[None, :, None]; v = (jj[sel] / k)[None, :, None]
        P = A[m][:, None, :] + u * (B_[m] - A[m])[:, None, :] + v * (C[m] - A[m])[:, None, :]
        out.append(P.reshape(-1, 3))
    return np.concatenate(out)
save = {}
for k, o in enumerate(static):
    co, t = world_tris(o)
    if len(t) == 0: continue
    P = sample(co, t); P = P[(P[:, 2] > 0.02) & (P[:, 2] < TOPCUT)]
    if len(P) == 0: continue
    idx = np.floor((P - G0) / V).astype(int); ok = ((idx >= 0) & (idx < dims)).all(1); idx = np.unique(idx[ok], axis=0)
    if len(idx) == 0: continue
    save["v%d" % k] = idx.astype(np.int16); save["e%d" % k] = np.array([co[:, 0].max() - co[:, 0].min(), co[:, 1].max() - co[:, 1].min()])
cells_out = [dict(lo=[float(v) for v in lo], hi=[float(v) for v in hi], margin=float(m), name=n) for lo, hi, m, n in cells]
derived["carve"] = cells_out; derived["grid"] = dict(G0=[float(v) for v in G0], dims=[int(v) for v in dims], V=V, X0=X0, Y0=Y0)
np.savez_compressed(out_vox, **save)
json.dump(derived, open(out_json, "w"))
print("PARTS", len(derived["parts"]), "static objects voxelised", len(save) // 2)
