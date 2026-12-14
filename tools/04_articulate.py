"""Step 1b/1c mesh surgery (Blender): give every articulated part its own node with its origin at the joint.
blender -b -P tools/04_articulate.py -- <abs in.glb> <abs manifest.json (python tools/manifest_json.py)> <abs out.glb> [<abs log.md>]

For each hinge/slide part in the manifest that has a pivot:
  * loose parts (islands) lying inside the part's front box (door/drawer panel + its handle) move to the part as they are;
  * a front that is fused into a bigger mesh (no separate panel) is cut out with bisect planes on the box outline; the cut-out
    sheet becomes a closed slab (extruded back SLAB_T) and the carcass gets a recessed pocket behind it, so a closed door
    looks exactly as before and an open one shows a closed box front;
  * the part is renamed to its manifest name and its origin set exactly on the pivot.
House door leaves are renamed to their manifest names (door_01_leaf -> door_01).
Parts without a pivot (hinge side unknown, flaps) are left in the static mesh and reported."""
import bpy, bmesh, sys, json, numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, __file__.rsplit("tools", 1)[0] + "tools")
from islands import label_islands
src, man_path, dst = sys.argv[sys.argv.index("--") + 1:][:3]
log_path = sys.argv[sys.argv.index("--") + 4] if len(sys.argv) > sys.argv.index("--") + 4 else None
X0, Y0 = json.load(open(man_path))["frame"]["origin_gltf_xz"]
SLAB_T = 0.02; MARG = 0.012; COVER = 0.6
B = lambda p: Vector((p[0] + X0, p[1] - Y0, p[2]))          # manifest (MuJoCo, shifted) -> Blender world == glTF (x, -z, y)
man = json.load(open(man_path))["parts"]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
LOG = []
def log(s): print(s); LOG.append(s)

# 1. house doors / balcony: rename leaf nodes to manifest names
for o in list(bpy.data.objects):
    if o.name.endswith("_leaf"): o.name = o.name[:-5]; o.data.name = o.name
movable_existing = {o.name for o in bpy.data.objects if o.name.startswith(("door_0", "main_door", "balcony_slider"))}

# 2. bake object transforms of static meshes into the mesh so everything is in world coordinates
statics = []
for o in list(bpy.data.objects):
    if o.type != "MESH" or o.name in movable_existing: continue
    mw = o.matrix_world.copy(); o.parent = None; o.data.transform(mw); o.matrix_world = Matrix.Identity(4)
    if len(o.data.polygons): statics.append(o)

def bbox(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); return co.min(0), co.max(0)

def build_slab(bm, S, sheet, out):
    """Closed slab for the part (back copy + sides) and pocket for the carcass (recessed filler + sides). Returns (partfaces, carcassfaces)."""
    Sset = set(S); edges = {e for f in sheet for e in f.edges}
    boundary = [e for e in edges if sum(1 for lf in e.link_faces if lf in Sset) == 1]
    vb, vc = {}, {}
    def nv(d, v):
        if v not in d: d[v] = bm.verts.new(v.co - out * SLAB_T)
        return d[v]
    def mk(vs, srcf, srcmap):
        f = bm.faces.new(vs); f.material_index = srcf.material_index
        for l in f.loops:
            sl = srcmap.get(l.vert)
            if sl is not None: l.copy_from(sl)
        return f
    P, C = [], []
    for f in sheet:
        m = {l.vert: l for l in f.loops}
        mp = {nv(vb, v): m[v] for v in f.verts}; P.append(mk([nv(vb, v) for v in f.verts][::-1], f, mp))
        mc = {nv(vc, v): m[v] for v in f.verts}; C.append(mk([nv(vc, v) for v in f.verts], f, mc))
    for e in boundary:
        f = next(lf for lf in e.link_faces if lf in set(sheet)); a = b = None
        for l in f.loops:
            if l.edge is e: a, b = l.vert, l.link_loop_next.vert
        m = {l.vert: l for l in f.loops}
        P.append(mk([nv(vb, a), nv(vb, b), b, a], f, {nv(vb, a): m[a], nv(vb, b): m[b], b: m[b], a: m[a]}))
        C.append(mk([a, b, nv(vc, b), nv(vc, a)], f, {nv(vc, a): m[a], nv(vc, b): m[b], b: m[b], a: m[a]}))
    return P, C

def take(o, part, box, out, tax, fused_ok):
    """Move the part's faces out of static object o. Returns the new temp object or None."""
    me = o.data
    if len(me.vertices) == 0 or len(me.polygons) == 0: return None
    lo, hi = bbox(me)
    (bt0, bt1), (bz0, bz1), (bd0, bd1) = box
    # quick reject: object bbox vs expanded box (depth axis is the outward axis)
    ax = [0, 1] if tax == 1 else [1, 0]; ta, oa = tax, 1 - tax
    if hi[ta] < bt0 - MARG or lo[ta] > bt1 + MARG or hi[2] < bz0 - MARG or lo[2] > bz1 + MARG or hi[oa] < bd0 or lo[oa] > bd1: return None
    finv, ilo, ihi = label_islands(me)
    inside = [i for i in range(len(ilo)) if ilo[i][ta] >= bt0 - MARG and ihi[i][ta] <= bt1 + MARG and ilo[i][2] >= bz0 - MARG and ihi[i][2] <= bz1 + MARG
              and ilo[i][oa] >= bd0 and ihi[i][oa] <= bd1]
    over = [i for i in range(len(ilo)) if i not in set(inside) and ihi[i][ta] > bt0 + 0.01 and ilo[i][ta] < bt1 - 0.01 and ihi[i][2] > bz0 + 0.01 and ilo[i][2] < bz1 - 0.01
            and ihi[i][oa] >= bd0 - 0.002 and ilo[i][oa] <= bd1]
    cover = sum((ihi[i][ta] - ilo[i][ta]) * (ihi[i][2] - ilo[i][2]) for i in inside if min(ihi[i] - ilo[i]) < 0.07 and (ihi[i][ta] - ilo[i][ta]) > 0.1 and (ihi[i][2] - ilo[i][2]) > 0.1)
    need_cut = fused_ok and cover < COVER * (bt1 - bt0) * (bz1 - bz0) and bool(over)
    if not inside and not (need_cut and over): return None
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    lay = bm.faces.layers.int.new("isl"); sel = bm.faces.layers.int.new("sel")
    for f in bm.faces: f[lay] = int(finv[f.index])
    cut_ids = set(over) if need_cut else set()
    if cut_ids:
        planes = []
        n = [0, 0, 0]; n[ta] = 1; c = [0, 0, 0]; c[ta] = bt0; planes.append((tuple(c), tuple(n)))
        c = [0, 0, 0]; c[ta] = bt1; planes.append((tuple(c), tuple(n)))
        c = [0, 0, bz0]; planes.append((tuple(c), (0, 0, 1))); c = [0, 0, bz1]; planes.append((tuple(c), (0, 0, 1)))
        for co, no in planes:
            fs = [f for f in bm.faces if f[lay] in cut_ids]
            es = list({e for f in fs for e in f.edges}); vs = list({v for f in fs for v in f.verts})
            bmesh.ops.bisect_plane(bm, geom=vs + es + fs, dist=1e-6, plane_co=co, plane_no=no)
        bm.faces.ensure_lookup_table()
    S = []
    for f in bm.faces:
        i = f[lay]
        if i in inside: S.append(f)
        elif i in cut_ids:
            c = f.calc_center_median()
            if bt0 - 1e-4 <= c[ta] <= bt1 + 1e-4 and bz0 - 1e-4 <= c[2] <= bz1 + 1e-4 and out_depth(c, oa, out) >= -0.004 and bd0 <= c[oa] <= bd1: S.append(f)
    if not S: bm.free(); return None
    Cf = []
    if cut_ids:
        sheet = [f for f in S if f[lay] in cut_ids and f.normal.dot(out) > 0.98 and abs(out_depth(f.calc_center_median(), oa, out)) < 0.002]
        if sheet:
            P, Cf = build_slab(bm, S, sheet, out); S = S + P
    for f in bm.faces: f.tag = False
    for f in S: f[sel] = 1
    nS = len(S); bm2 = bm.copy(); l2 = bm2.faces.layers.int.get("sel")
    bmesh.ops.delete(bm2, geom=[f for f in bm2.faces if f[l2] != 1], context="FACES")
    bmesh.ops.delete(bm2, geom=[v for v in bm2.verts if not v.link_faces], context="VERTS")
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[sel] == 1], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.triangulate(bm, faces=list(bm.faces)); bmesh.ops.triangulate(bm2, faces=list(bm2.faces))
    for b_ in (bm, bm2):
        for nm_ in ("isl", "sel"):
            ly = b_.faces.layers.int.get(nm_)
            if ly is not None: b_.faces.layers.int.remove(ly)
    bm.to_mesh(me); bm.free(); me.update()
    nm = bpy.data.meshes.new("tmp")
    for m in me.materials: nm.materials.append(m)
    bm2.to_mesh(nm); bm2.free()
    t = bpy.data.objects.new("tmp_" + part["name"], nm); bpy.context.scene.collection.objects.link(t)
    return t

box_plane = 0.0
def out_depth(c, oa, out): return (c[oa] - box_plane) * (1 if out[oa] > 0 else -1)

results = {}
for part in man:
    if part["name"] in movable_existing or part["kind"] not in ("hinge", "slide") or not part.get("front"): continue
    if part.get("pivot") is None or part.get("axis") is None:
        results[part["name"]] = "static (no pivot/axis: hinge side or flap axis unknown)"; continue
    fr = part["front"]; c = B(fr["centre"]); outv = Vector((fr["outward"][0], fr["outward"][1], 0)).normalized()
    tax = 1 if abs(outv.x) > 0.5 else 0; oa = 1 - tax
    w, h = part["size_wh_m"]
    box_plane = c[oa]
    sgn = 1 if outv[oa] > 0 else -1
    # depth range along the outward axis in world coordinates: from SLAB_T+0.04 behind the front to 0.12 in front
    d_a, d_b = box_plane - sgn * 0.07, box_plane + sgn * 0.12
    bd0, bd1 = min(d_a, d_b), max(d_a, d_b)
    box = ((c[tax] - w / 2, c[tax] + w / 2), (fr["bottom_z"], fr["top_z"]), (bd0, bd1))
    fused = part["source"].startswith("depth")
    parts_objs = []
    for o in list(statics):
        t = take(o, part, box, outv, tax, True)
        if t: parts_objs.append(t)
    if not parts_objs: results[part["name"]] = "FAILED: no geometry in front box"; log(f"FAILED {part['name']}"); continue
    bpy.ops.object.select_all(action="DESELECT")
    for t in parts_objs: t.select_set(True)
    bpy.context.view_layer.objects.active = parts_objs[0]
    if len(parts_objs) > 1: bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active; ob.name = part["name"]; ob.data.name = part["name"]
    bpy.context.scene.cursor.location = B(part["pivot"]); bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    results[part["name"]] = f"ok ({len(ob.data.polygons)} faces, from {len(parts_objs)} source meshes)"
    log(f"{part['name']}: {results[part['name']]}")

# drop emptied static meshes
for o in list(statics):
    if not len(o.data.polygons): bpy.data.objects.remove(o)
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB")
bad = [k for k, v in results.items() if v.startswith("FAILED")]
log(f"DONE: {sum(1 for v in results.values() if v.startswith('ok'))} articulated, {sum(1 for v in results.values() if v.startswith('static'))} left static, {len(bad)} failed")
if log_path: open(log_path, "w").write("\n".join(f"- {k}: {v}" for k, v in results.items()) + "\n")
