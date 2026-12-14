"""Step 1c scan (Blender): every loose part of every static mesh -> JSON (glTF Y-up world metres).
blender -b -P tools/07_scan_islands.py -- <abs in.glb> <abs out.json>"""
import bpy, sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("tools", 1)[0] + "tools")
from islands import label_islands
src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
res = []
for o in bpy.data.objects:
    if o.type != "MESH" or o.name.startswith(("balcony_slider", "main_door", "door_0")): continue
    me = o.data
    if not len(me.polygons): continue
    finv, lo, hi = label_islands(me)
    M = np.array(o.matrix_world)
    nf = len(me.polygons)
    mat = np.empty(nf, np.int64); me.polygons.foreach_get("material_index", mat)
    area = np.empty(nf); me.polygons.foreach_get("area", area)
    for i in range(len(lo)):
        sel = finv == i
        corners = np.array([[x, y, z, 1] for x in (lo[i][0], hi[i][0]) for y in (lo[i][1], hi[i][1]) for z in (lo[i][2], hi[i][2])])
        w = (corners @ M.T)[:, :3]
        # Blender world is Z-up; convert to glTF Y-up: (x, z, -y)
        g = np.c_[w[:, 0], w[:, 2], -w[:, 1]]
        m = int(mat[sel][0]); mn = me.materials[m].name if m < len(me.materials) else ""
        res.append(dict(obj=o.name, i=i, mat=mn, faces=int(sel.sum()), area=round(float(area[sel].sum()), 5),
                        lo=g.min(0).round(4).tolist(), hi=g.max(0).round(4).tolist()))
json.dump(res, open(out, "w"))
print("ISLANDS", len(res))
