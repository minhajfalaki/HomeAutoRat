"""Depth + object-id grids on an orthographic grid, for cabinet-front detection (uses Blender's BVH only; no import).
blender -b -P tools/07_depth.py -- <abs geom.npz> <abs views.json> <abs out.npz> [step_m=0.005]
views.json is the same format as 07_render_elev.py; rows run top->bottom (y), columns left->right (screen-right coordinate s)."""
import sys, json, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
a = sys.argv[sys.argv.index("--") + 1:]
geom, vj, out = a[:3]; step = float(a[3]) if len(a) > 3 else 0.005
d = np.load(geom); V, F, O = d["V"], d["F"], d["O"]
Vb = np.c_[V[:, 0], -V[:, 2], V[:, 1]]                     # glTF Y-up -> Blender Z-up
bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in Vb], [tuple(map(int, f)) for f in F])
res = {}
for v in json.load(open(vj)):
    s0, s1 = v["u"]; y0, y1 = v["y"]; c = v["cam"]; L = v["look"]; far = v.get("depth", 1.5)
    ss = np.arange(s0 + step / 2, s1, step); yy = np.arange(y1 - step / 2, y0, -step)
    D = np.full((len(yy), len(ss)), np.nan, np.float32); I = np.full((len(yy), len(ss)), -1, np.int32)
    # glTF axis of looking and mapping s -> world
    ax = {"-z": (2, -1, 0, 1), "+z": (2, 1, 0, -1), "+x": (0, 1, 2, 1), "-x": (0, -1, 2, -1)}[L]
    la, lsign, sa, ssign = ax
    for j, y in enumerate(yy):
        for i, s in enumerate(ss):
            p = [0.0, y, 0.0]; p[la] = c; p[sa] = ssign * s
            dr = [0.0, 0.0, 0.0]; dr[la] = lsign
            o = Vector((p[0], -p[2], p[1])); dv = Vector((dr[0], -dr[2], dr[1]))
            h = bvh.ray_cast(o, dv, far)
            if h[0] is not None: D[j, i] = h[3]; I[j, i] = O[h[2]]
    res[v["name"] + "_D"] = D; res[v["name"] + "_I"] = I
    res[v["name"] + "_meta"] = np.array([s0, s1, y0, y1, c, step, la, lsign, sa, ssign], dtype=np.float64)
    print("depth", v["name"], D.shape, flush=True)
res["names"] = d["names"]
np.savez_compressed(out, **res)
