"""Step 1a.4-5 (doors): split each door leaf (+handle) out of the shared meshes by LOOSE PARTS, then rotate it about
its real hinge (vertical axis through the leaf's hinge-end, thickness centre) to the closed position.
Run: blender -b -P tools/03_close.py -- work/apartment_cropped.glb work/apartment_closed.glb
Writes work/doors_found.json and docs/doors_log.md. glTF axes in comments: (x, y-up, z); Blender is (x, -z, y)."""
import bpy, bmesh, sys, os, json, math
import numpy as np
from mathutils import Matrix, Vector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "tools"))
from islands import label_islands
src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
log = []; L = log.append
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
def obj_of(n):
    o = bpy.data.objects.get(n); assert o is not None and o.type == "MESH", n; return o
def to_gl(lo, hi):   # Blender bbox -> glTF (x,y,z) bbox
    return np.c_[lo[:, 0], lo[:, 2], -hi[:, 1]], np.c_[hi[:, 0], hi[:, 2], -lo[:, 1]]

doors_obj, hw_obj = obj_of("Apartment_62"), obj_of("Apartment_34")
finv, lo_b, hi_b = label_islands(doors_obj.data); lo, hi = to_gl(lo_b, hi_b); n = len(lo)
hf, hlo_b, hhi_b = label_islands(hw_obj.data); hlo, hhi = to_gl(hlo_b, hhi_b)
# cluster door parts by touching bboxes (3 cm tolerance)
par = list(range(n))
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
tol = 0.03
for i in range(n):
    ov = np.where(((lo[i] - tol <= hi) & (hi[i] + tol >= lo)).all(1))[0]
    for j in ov: par[find(j)] = find(i)
roots = {}
for i in range(n): roots.setdefault(find(i), []).append(i)
L(f"# Doors log\n\nMethod used to separate parts: **loose parts** (worked; leaf = one closed 4.5 cm slab (welded by position in Blender), frame strips are separate loose parts, handles are loose parts in `Apartment_34`).\n\n`Apartment_62`: {n} loose parts -> {len(roots)} clusters\n")
doors = []
for r, idx in roots.items():
    idx = np.array(idx); d = hi[idx] - lo[idx]
    pe = np.sort(d[:, [0, 2]], axis=1)    # per part: (short, long) plan extent
    skins = idx[(d[:, 1] > 2.0) & (d[:, 1] < 2.1) & (pe[:, 0] > 0.03) & (pe[:, 0] < 0.06) & (pe[:, 1] > 0.5) & (pe[:, 1] < 1.1)]
    if len(skins) != 1:
        L(f"- cluster of {len(idx)} part(s) at x {lo[idx,0].min():.2f}, z {lo[idx,2].min():.2f}: {len(skins)} leaf slabs (not a door; left in place)"); continue
    LB_lo, LB_hi = lo[skins].min(0), hi[skins].max(0)
    inbox = [int(i) for i in idx if (lo[i, [0, 2]] >= LB_lo[[0, 2]] - 0.003).all() and (hi[i, [0, 2]] <= LB_hi[[0, 2]] + 0.003).all() and lo[i, 1] > -0.002 and hi[i, 1] < 2.082]   # slab + its detached bottom plate
    frame = [i for i in idx if i not in inbox]
    F_lo, F_hi = lo[frame].min(0), hi[frame].max(0)
    Fd = F_hi - F_lo; aw = 0 if Fd[0] > Fd[2] else 2          # wall runs along axis aw (0=x, 2=z); thickness axis = the other
    al = 2 - aw                                                    # leaf long axis must be the wall-thickness axis when open
    Ld = LB_hi - LB_lo
    note = ""
    if Ld[al] < Ld[aw]: note = "needs_review: leaf is not perpendicular to wall (not 90 deg open)"
    cwall = (F_lo[al] + F_hi[al]) / 2
    e_lo, e_hi = LB_lo[al], LB_hi[al]
    pend = e_lo if abs(e_lo - cwall) < abs(e_hi - cwall) else e_hi
    herr = abs(pend - cwall)
    if herr > 0.02: note += f" needs_review: hinge end {herr*100:.1f} cm from wall centre line"
    s_open = 1 if pend == e_lo else -1
    pivot = np.zeros(3); pivot[al] = pend; pivot[aw] = (LB_lo[aw] + LB_hi[aw]) / 2; pivot[1] = 0.0
    sw = 1 if (F_lo[aw] + F_hi[aw]) / 2 > pivot[aw] else -1
    u = np.zeros(2); u[0 if al == 0 else 1] = 0     # placeholder
    uv = np.zeros(3); uv[al] = s_open; wv = np.zeros(3); wv[aw] = sw     # glTF (x,y,z) unit vectors: open direction, closed direction
    ub = np.array([uv[0], -uv[2]]); wb = np.array([wv[0], -wv[2]])      # to Blender XY
    ang = math.atan2(wb[1], wb[0]) - math.atan2(ub[1], ub[0]); ang = (ang + math.pi) % (2 * math.pi) - math.pi
    # handle parts: Apartment_34 parts around the leaf (both faces), y 0.6..1.4, small
    hd = hhi - hlo
    hsel = np.where((hlo[:, aw] >= LB_lo[aw] - 0.12) & (hhi[:, aw] <= LB_hi[aw] + 0.12) & (hlo[:, al] >= LB_lo[al] - 0.03) & (hhi[:, al] <= LB_hi[al] + 0.03)
                    & (hlo[:, 1] > 0.6) & (hhi[:, 1] < 1.4) & (hd.max(1) < 0.25))[0]
    doors.append(dict(leaf=[int(i) for i in inbox], handle=[int(i) for i in hsel], frame=[int(i) for i in frame], pivot=pivot, ang=ang, aw=aw, al=al, sw=sw, s_open=s_open,
                      note=note.strip(), leaf_box=(LB_lo, LB_hi), F=(F_lo, F_hi), width=float(Ld[al]), thick=float(Ld[aw])))
# provisional names: entrance = door whose frame sits on the north boundary (z < -2.3); the rest sorted west->east, north->south
def key(d): return (d["pivot"][0], d["pivot"][2])
main = [d for d in doors if d["F"][0][2] < -2.3]
others = sorted([d for d in doors if d not in main], key=key)
for d in main: d["name"] = "main_door"
for i, d in enumerate(others, 1): d["name"] = f"door_{i:02d}"
def sep(obj, parts, fi):
    """Move faces whose loose part is in `parts` into a new object (edit-mode separate)."""
    before = set(bpy.data.objects.keys()); mask = np.isin(fi, parts)
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT"); bm = bmesh.from_edit_mesh(obj.data); bm.faces.ensure_lookup_table()
    bpy.ops.mesh.select_all(action="DESELECT")
    for i in np.where(mask)[0]: bm.faces[int(i)].select_set(True)
    bm.select_flush(True); bmesh.update_edit_mesh(obj.data)
    bpy.ops.mesh.separate(type="SELECTED"); bpy.ops.object.mode_set(mode="OBJECT")
    new = [bpy.data.objects[k] for k in set(bpy.data.objects.keys()) - before]; assert len(new) == 1; return new[0]
# separate all first (face indices change after each separate -> recompute labels per source after every op)
found = []
for d in sorted(doors, key=lambda d: d["name"]):
    fi62, _, _ = label_islands(doors_obj.data)
    # island ids differ after each op; re-match by bbox of the original loose parts
    flo, fhi = [np.array(x) for x in to_gl(*label_islands(doors_obj.data)[1:])]
    pick = [j for j in range(len(flo)) if any(np.allclose(flo[j], lo[i], atol=1e-4) and np.allclose(fhi[j], hi[i], atol=1e-4) for i in d["leaf"])]
    leaf = sep(doors_obj, pick, label_islands(doors_obj.data)[0])
    fi34, h_lo_b, h_hi_b = label_islands(hw_obj.data); h_lo, h_hi = to_gl(h_lo_b, h_hi_b)
    hp = [j for j in range(len(h_lo)) if any(np.allclose(h_lo[j], hlo[i], atol=1e-4) and np.allclose(h_hi[j], hhi[i], atol=1e-4) for i in d["handle"])]
    parts = [leaf]
    if hp: parts.append(sep(hw_obj, hp, fi34))
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = leaf; bpy.ops.object.join()
    leaf.name = leaf.data.name = f"{d['name']}_leaf"
    # origin at the hinge, then rotate the mesh about it to the closed position (no drift: pure rotation about the vertical hinge line)
    pv = Vector((d["pivot"][0], -d["pivot"][2], 0.0))
    leaf.data.transform(Matrix.Translation(-pv)); leaf.location = pv
    leaf.data.transform(Matrix.Rotation(d["ang"], 4, "Z")); leaf.data.update()
    d["n_leaf_parts"], d["n_handle_parts"] = len(pick), len(hp)
    # check: closed leaf bbox must not overlap any frame part of this door
    vs = np.array([v.co[:] for v in leaf.data.vertices]) + np.array(pv[:])
    cl_lo = np.array([vs[:, 0].min(), vs[:, 2].min(), -vs[:, 1].max()]); cl_hi = np.array([vs[:, 0].max(), vs[:, 2].max(), -vs[:, 1].min()])
    hits = [i for i in d["frame"] if (lo[i] + 0.001 < cl_hi).all() and (hi[i] - 0.001 > cl_lo).all()]
    gap = []
    for ax in (d["aw"],):
        gap = [float(cl_lo[ax] - d["F"][0][ax]), float(d["F"][1][ax] - cl_hi[ax])]
    d["closed_box"] = (cl_lo, cl_hi); d["frame_hits"] = len(hits)
    L(f"- **{d['name']}**: leaf {d['n_leaf_parts']} loose parts + handle {d['n_handle_parts']} parts; leaf {d['width']:.3f} x {d['thick']:.3f} m; hinge pivot (x,z) = ({d['pivot'][0]:.3f}, {d['pivot'][2]:.3f}); closing rotation {math.degrees(d['ang']):+.0f} deg about vertical (Blender +Z); was open into the {'+' if d['s_open']>0 else '-'}{'xz'[d['al']//2]} side; closed leaf overlaps {len(hits)} frame parts; frame box x[{d['F'][0][0]:.3f},{d['F'][1][0]:.3f}] z[{d['F'][0][2]:.3f},{d['F'][1][2]:.3f}] ({len(d['frame'])} islands){'; ' + d['note'] if d['note'] else ''}")

# ---- balcony slider: two 1.45 m glass panels stacked in the east half of a 2.94 m opening -> slide the room-side panel (a) west to close.
# ASSUMPTION (needs_review): panel a (room side, z=6.255) is the one that moves; panel b (z=6.311) stays at the east end.
g67, g18 = obj_of("Apartment_67"), obj_of("Apartment_18")
f67, l67, h67 = label_islands(g67.data); gl67, gh67 = to_gl(l67, h67)
f18, l18, h18 = label_islands(g18.data); gl18, gh18 = to_gl(l18, h18)
TRACK_W = -51.953          # west end of the track (from the track-rail island x-range)
panels = {}
for tag, zc in (("a", 6.255), ("b", 6.311)):
    gi = [j for j in range(len(gl67)) if abs(gl67[j, 2] - zc) < 0.01 and gl67[j, 0] > -51 and gh67[j, 0] < -48.9 and (gh67[j, 1] - gl67[j, 1]) > 2.0]
    hi_ = [j for j in range(len(gl18)) if -50.6 < gl18[j, 0] and gh18[j, 0] < -50.4 and 6.2 < gl18[j, 2] and gh18[j, 2] < 6.3 and 1.0 < gl18[j, 1] and gh18[j, 1] < 1.3
           and ((tag == "a" and gh18[j, 2] < 6.24) or (tag == "b" and gl18[j, 2] > 6.26))]
    assert len(gi) == 1, (tag, gi)
    panels[tag] = (gi, hi_)
dx_close = {}
for tag in ("a", "b"):
    gi, hi_ = panels[tag]
    glo, ghi = gl67[gi[0]], gh67[gi[0]]
    pivot = np.array([(glo[0] + ghi[0]) / 2, 0.0, (glo[2] + ghi[2]) / 2])
    dx = (TRACK_W + 0.006 - glo[0]) if tag == "a" else 0.0
    p1 = sep(g67, gi, label_islands(g67.data)[0]); fi18 = label_islands(g18.data)
    # re-match handle islands by bbox after earlier separate ops
    gl_, gh_ = to_gl(fi18[1], fi18[2])
    hp = [j for j in range(len(gl_)) if any(np.allclose(gl_[j], gl18[i], atol=1e-4) and np.allclose(gh_[j], gh18[i], atol=1e-4) for i in hi_)]
    parts = [p1] + ([sep(g18, hp, fi18[0])] if hp else [])
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = p1; bpy.ops.object.join()
    p1.name = p1.data.name = f"balcony_slider_{tag}"
    pv = Vector((pivot[0], -pivot[2], 0.0))
    p1.data.transform(Matrix.Translation(-pv)); p1.location = pv + Vector((dx, 0, 0)); p1.data.update()
    dx_close[tag] = dx
    L(f"- **balcony_slider_{tag}**: glass {glo[0]:.3f}..{ghi[0]:.3f} (width {ghi[0]-glo[0]:.3f}) + {len(hp)} handle part(s); slid {dx:+.3f} m along x to close; closed span x {glo[0]+dx:.3f}..{ghi[0]+dx:.3f}; **needs_review: which panel moves is assumed (a = room-side panel)**")
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB")
out = [dict(name=d["name"], pivot_xz=[round(float(d["pivot"][0]), 4), round(float(d["pivot"][2]), 4)], closing_rotation_deg=round(math.degrees(d["ang"]), 1),
            width=round(d["width"], 3), leaf_parts=d["n_leaf_parts"], handle_parts=d["n_handle_parts"], frame_overlaps=d["frame_hits"], open_side_axis="xz"[d["al"] // 2],
            leaf_open_box=[np.round(d["leaf_box"][0], 3).tolist(), np.round(d["leaf_box"][1], 3).tolist()], leaf_closed_box=[np.round(d["closed_box"][0], 3).tolist(), np.round(d["closed_box"][1], 3).tolist()], note=d["note"]) for d in sorted(doors, key=lambda d: d["name"])]
json.dump(out, open(os.path.join(ROOT, "work", "doors_found.json"), "w"), indent=1)
open(os.path.join(ROOT, "docs", "doors_log.md"), "w", encoding="utf-8").write("\n".join(log))
print("DOORS DONE", len(doors))
