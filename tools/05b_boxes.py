"""Step 05b (plain Python): surface voxels -> filled -> carved around the articulated parts -> greedy boxes; floor; robot spawn.
python tools/05b_boxes.py <parts.json> <surface_voxels.npz> <out collision_derived.json> <out static_boxes.obj> [<articulated GLB>]
The GLB (default work/apartment_articulated.glb, needs trimesh) is read only for the manifest's `floor_exact` regions:
their exact low boxes go to `floor_boxes` in the JSON (and the OBJ), separate from the voxel `static_boxes`."""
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
# ---- exact low floor (manifest `floor_exact`, decision 31): in each listed region, voxels below 0.16 m go where nothing stands
# above them (walls and jambs keep theirs), and the visual mesh's own heights (1 cm raster, 1 mm steps) become boxes from z = 0.
import yaml
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
_man = yaml.safe_load(open(_ROOT / "model/articulations.yaml", encoding="utf-8"))
FE = _man.get("floor_exact") or {}
floor_boxes, fe_log = [], []
if FE.get("regions"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from floor_raster import floor_triangles, height_map, rect_boxes
    glb = sys.argv[5] if len(sys.argv) > 5 else str(_ROOT / "work/apartment_articulated.glb")
    T = floor_triangles(glb, X0, Y0, exclude=[p["name"] for p in _man["parts"]])      # movable parts are not floor
    res, zmax = float(FE.get("res_m", 0.01)), float(FE.get("max_height", 0.15))
    kz, kz_hi = int(round(0.16 / V)), int(round(0.52 / V))
    mx, my = cx - X0, cy + Y0                                                           # voxel centres in the MuJoCo frame
    for r in FE["regions"]:
        bx0, by0, bx1, by1 = r["bbox"]
        ix = np.where((mx >= bx0) & (mx <= bx1))[0]; iy = np.where((my >= by0) & (my <= by1))[0]
        nclr = 0
        if len(ix) and len(iy):
            sub = occ[np.ix_(ix, iy)]
            low_only = ~sub[:, :, kz:kz_hi].any(2)
            nclr = int((sub[:, :, :kz] & low_only[:, :, None]).sum())
            sub[:, :, :kz] &= ~low_only[:, :, None]; occ[np.ix_(ix, iy)] = sub
        Wr, Hr = int(round((bx1 - bx0) / res)), int(round((by1 - by0) / res))
        hq = np.round(np.nan_to_num(height_map(T, bx0, by0, Wr, Hr, res), nan=0.0) * 1000).astype(int)
        rb = rect_boxes(hq, (hq > 5) & (hq <= zmax * 1000))
        for j0, j1, i0, i1, v in rb:
            h = v / 1000
            floor_boxes.append([[round(bx0 + (i0 + i1) / 2 * res, 4), round(by0 + (j0 + j1) / 2 * res, 4), round(h / 2, 4)],
                                [round((i1 - i0) / 2 * res, 4), round((j1 - j0) / 2 * res, 4), round(h / 2, 4)]])
        hs = sorted({v for *_, v in rb})
        fe_log.append(dict(name=r["name"], voxels_removed=nclr, boxes=len(rb), heights_mm=hs))
        print(f"floor_exact {r['name']}: {nclr} low voxels removed, {len(rb)} boxes, heights {hs} mm")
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
D["floor_boxes"] = floor_boxes; D["floor_exact_log"] = fe_log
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
    for c, h in sb + floor_boxes:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1): f.write("v %.4f %.4f %.4f\n" % (c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]))
        for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)): f.write("f " + " ".join(str(k + i) for i in q) + "\n")
        k += 8
