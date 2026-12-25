"""Step 1b evidence: where are hinge barrels and handle on each door leaf? (Blender)
blender -b -P tools/07_door_hardware.py -- <abs in.glb> <abs out.json>   -> per door: parts along the leaf axis from the pivot"""
import bpy, sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("tools", 1)[0] + "tools")
from islands import label_islands
src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
res = {}
for o in bpy.data.objects:
    if o.type != "MESH" or not (o.name.endswith("_leaf")): continue
    me = o.data; finv, lo, hi = label_islands(me)
    M = np.array(o.matrix_world); piv = M[:3, 3]            # node origin = hinge (Blender coords)
    parts = []
    for i in range(len(lo)):
        c = (lo[i] + hi[i]) / 2; w = (np.append(c, 1) @ M.T)[:3] - piv
        parts.append(dict(size=(hi[i] - lo[i]).round(3).tolist(), rel=[round(float(w[0]), 3), round(float(-w[1])*0 + w[1], 3), round(float(w[2]), 3)]))
    big = max(parts, key=lambda p: max(p["size"]))
    res[o.name] = dict(pivot_blender=piv.round(4).tolist(), leaf=big, small=[p for p in parts if max(p["size"]) < 0.3])
json.dump(res, open(out, "w"), indent=1)
for k, v in res.items():
    print(k, "leaf size", v["leaf"]["size"], "rel", v["leaf"]["rel"])
    for p in sorted(v["small"], key=lambda p: p["rel"][2]): print("    small", p["size"], p["rel"])
