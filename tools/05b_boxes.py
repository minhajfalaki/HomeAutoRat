"""Step 05b (plain Python): surface voxels -> filled -> carved around the articulated parts -> greedy boxes; floor; robot spawn.
python tools/05b_boxes.py <parts.json> <surface_voxels.npz> <out collision_derived.json> <out static_boxes.obj>"""
import json, sys, numpy as np
from scipy import ndimage as ndi
parts_json, vox_npz, out_json, out_obj = sys.argv[1:5]
D = json.load(open(parts_json)); Z = np.load(vox_npz); g = D["grid"]; G0 = np.array(g["G0"]); dims = np.array(g["dims"]); V = g["V"]; X0, Y0 = g["X0"], g["Y0"]
to_mj = lambda p: [round(float(p[0] - X0), 4), round(float(p[1] + Y0), 4), round(float(p[2]), 4)]
occ = np.zeros(dims, bool); wallocc = np.zeros(dims, bool); nfilled = 0
for key in Z.files:
    if not key.startswith("v"): continue
    idx = Z[key].astype(int); ext = Z["e" + key[1:]]
    lo, hi = idx.min(0), idx.max(0) + 1; sub = np.zeros(hi - lo, bool); sub[tuple((idx - lo).T)] = True
    if ext.max() < 2.5 and (hi - lo).min() > 2:      # small closed objects (furniture) are filled; walls/shell are left as surfaces
        f = ndi.binary_fill_holes(np.pad(sub, 1))[1:-1, 1:-1, 1:-1]; nfilled += int(f.sum() - sub.sum()); sub = f
    occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= sub
    if ext.max() >= 2.5: wallocc[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= sub
cx = (np.arange(dims[0]) + 0.5) * V + G0[0]; cy = (np.arange(dims[1]) + 0.5) * V + G0[1]; cz = (np.arange(dims[2]) + 0.5) * V + G0[2]
for c in D["carve"]:
    lo, hi, m = np.array(c["lo"]), np.array(c["hi"]), c["margin"]
    ix = np.where((cx >= lo[0] - m) & (cx <= hi[0] + m))[0]; iy = np.where((cy >= lo[1] - m) & (cy <= hi[1] + m))[0]; iz = np.where((cz >= lo[2] - m) & (cz <= hi[2] + m))[0]
    if len(ix) and len(iy) and len(iz): occ[np.ix_(ix, iy, iz)] = False
# ---- greedy merge into boxes: runs along x, then merge rows along y (Blender), then layers along z
boxes = []
runs = {}
xs, ys, zs = np.nonzero(occ)
order = np.lexsort((xs, ys, zs)); xs, ys, zs = xs[order], ys[order], zs[order]
i = 0; n = len(xs); rl = []
while i < n:
    j = i
    while j + 1 < n and ys[j + 1] == ys[i] and zs[j + 1] == zs[i] and xs[j + 1] == xs[j] + 1: j += 1
    rl.append((zs[i], ys[i], xs[i], xs[j] + 1)); i = j + 1
byrow = {}
for z, y, x0, x1 in rl: byrow.setdefault((z, x0, x1), []).append(y)
rects = []   # (z, x0, x1, y0, y1)
for (z, x0, x1), yl in byrow.items():
    yl.sort(); s = yl[0]; prev = s
    for y in yl[1:] + [None]:
        if y is not None and y == prev + 1: prev = y; continue
        rects.append((z, x0, x1, s, prev + 1))
        if y is not None: s = prev = y
bylayer = {}
for z, x0, x1, y0, y1 in rects: bylayer.setdefault((x0, x1, y0, y1), []).append(z)
for (x0, x1, y0, y1), zl in bylayer.items():
    zl.sort(); s = zl[0]; prev = s
    for z in zl[1:] + [None]:
        if z is not None and z == prev + 1: prev = z; continue
        boxes.append((x0, x1, y0, y1, s, prev + 1))
        if z is not None: s = prev = z
sb = []
for x0, x1, y0, y1, z0, z1 in boxes:
    lo = G0 + np.array([x0, y0, z0]) * V; hi = G0 + np.array([x1, y1, z1]) * V
    sb.append([to_mj((lo + hi) / 2), [round(float(v), 4) for v in (hi - lo) / 2]])
D["static_boxes"] = sb
D["voxel_m"] = V; D["stats"] = dict(voxels=int(occ.sum()), boxes=len(sb), filled_extra=nfilled)
# floor: one box under the whole footprint of the static geometry (+0.3 m margin), top face at z = 0
_lo = np.min([np.subtract(c, h) for c, h in sb], 0); _hi = np.max([np.add(c, h) for c, h in sb], 0)
D["floor"] = [[round(float((_lo[0] + _hi[0]) / 2), 4), round(float((_lo[1] + _hi[1]) / 2), 4), -0.05],
              [round(float((_hi[0] - _lo[0]) / 2 + 0.3), 4), round(float((_hi[1] - _lo[1]) / 2 + 0.3), 4), 0.05]]

# ---- robot spawn: >= 1 m from walls (shell objects), then the most room from furniture
wp = wallocc[:, :, 1:45].any(2); fp = occ[:, :, 1:45].any(2)
dw = ndi.distance_transform_edt(~wp) * V; df = ndi.distance_transform_edt(~fp) * V
X, Yg = np.meshgrid(cx, cy, indexing="ij")
reg = (X > -52.0) & (X < -49.2) & (Yg < -2.7) & (Yg > -6.2)       # glTF z 2.7..6.2 = Blender y -6.2..-2.7 (living area)
score = np.where(reg & (dw >= 1.0), df, -1.0)
if score.max() < 0: score = np.where(reg, dw, -1.0)
k = np.unravel_index(score.argmax(), score.shape)
D["robot_spawn"] = dict(pos=to_mj((cx[k[0]], cy[k[1]], 0.0)), wall_clearance_m=round(float(dw[k]), 3), furniture_clearance_m=round(float(df[k]), 3))
print("SPAWN", D["robot_spawn"], "STATS", D["stats"])
D.pop("carve"); D.pop("grid"); json.dump(D, open(out_json, "w"))
# OBJ of the static boxes for viewing
with open(out_obj, "w") as f:
    f.write("# static collision boxes (MuJoCo frame, metres)\n"); k = 1
    for c, h in sb:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1): f.write("v %.4f %.4f %.4f\n" % (c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]))
        for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)): f.write("f " + " ".join(str(k + i) for i in q) + "\n")
        k += 8
