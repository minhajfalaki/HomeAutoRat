"""Floor height scan (SPEC_NAV Phase 2, step 4): every walkable height change over 5 mm, from the VISUAL mesh, compared with
what the COLLISION model (model/collision_derived.json) has at the same place.

    py -3.12 tools/floor_scan.py [work/apartment_articulated.glb] [--rescan]
Needs trimesh + pillow (the Step 1 Python). Input is the cropped, articulated Step 1 GLB (closed pose, no neighbouring
units); the committed assets/apartment_visual.glb is meshopt-compressed, which trimesh cannot decode.
Outputs: work/s/floor_scan.json (regions, used by tools/bhl/floor_walk.py) and docs/renders/floor_heights.png.

Method: rasterise every upward-facing (normal z > 0.95), flat (< 3 mm z spread) triangle lying within 0.25 m of z = 0 onto a
1 cm grid, keeping the highest surface per cell (so a rug or tile layer wins over the slab under it). A cell is walkable unless a
geom of model/scene_bhl_apartment.xml (doors at their starting state) that rises above 0.15 m covers it (walls, furniture, closed fronts). Walkable cells more than 5 mm above or below 0 are grouped
into connected regions (8-connected, regions under 25 cm2 dropped as edge slivers and reported as a count). Regions narrower than
6 cm (skirting-board tops in the gap between a wall's voxel collision and its visual face) are tagged edge_strip.
"""
import json, sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent.parent
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
GLB = Path(_args[0]) if _args else ROOT / "work/apartment_articulated.glb"
RES, THRESH, MIN_AREA = 0.01, 0.005, 0.0025
man_frame = json.load(open(ROOT / "model/collision_derived.json"))
import yaml
X0, Z0 = yaml.safe_load(open(ROOT / "model/articulations.yaml", encoding="utf-8"))["frame"]["origin_gltf_xz"]

CACHE = ROOT / "work/s/floor_scan.npz"
if CACHE.exists() and "--rescan" not in sys.argv and CACHE.stat().st_mtime > GLB.stat().st_mtime:
    hm = np.load(CACHE)["hm"]; print("height map from cache", CACHE.relative_to(ROOT), "(--rescan to rebuild)")
else:
    hm = None
mesh = trimesh.load(GLB).to_geometry() if hm is None else None
fl_c, fl_h = man_frame["floor"]
x0, y0 = fl_c[0] - fl_h[0], fl_c[1] - fl_h[1]
W, H = int(round(2 * fl_h[0] / RES)), int(round(2 * fl_h[1] / RES))
if hm is None:
    hm = np.full((H, W), np.nan)
    V = mesh.vertices
    P = np.stack([V[:, 0] - X0, Z0 - V[:, 2], V[:, 1]], 1)            # glTF Y-up -> MuJoCo Z-up (manifest frame)
    T = P[mesh.faces]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a2 = np.linalg.norm(n, axis=1)
    keep = (n[:, 2] / (a2 + 1e-12) > 0.95) & (np.abs(T[:, :, 2].mean(1)) < 0.25) & (np.ptp(T[:, :, 2], 1) < 0.003)
    T = T[keep]
    for t in T:                                                        # max-height rasterisation, cell centres
        i0, i1 = max(int((t[:, 0].min() - x0) / RES), 0), min(int((t[:, 0].max() - x0) / RES) + 1, W)
        j0, j1 = max(int((t[:, 1].min() - y0) / RES), 0), min(int((t[:, 1].max() - y0) / RES) + 1, H)
        if i1 <= i0 or j1 <= j0: continue
        gx, gy = np.meshgrid(x0 + (np.arange(i0, i1) + .5) * RES, y0 + (np.arange(j0, j1) + .5) * RES)
        a, b, c = t[:, :2]; v0, v1 = c - a, b - a; px, py = gx - a[0], gy - a[1]
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1; den = d00 * d11 - d01 * d01
        if abs(den) < 1e-14: continue
        d20, d21 = px * v0[0] + py * v0[1], px * v1[0] + py * v1[1]
        u = (d11 * d20 - d01 * d21) / den; v = (d00 * d21 - d01 * d20) / den
        ins = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        z = float(t[:, 2].mean()); sub = hm[j0:j1, i0:i1]; cur = sub[ins]
        sub[ins] = np.where(np.isnan(cur) | (cur < z), z, cur)

blocked = np.zeros((H, W), bool)                                   # any scene geom (doors at their starting state) rising above 0.15 m
sys.path.insert(0, str(ROOT))
import mujoco
from sim.scene import load_scene
mm, dd = load_scene(ROOT / "model/scene_bhl_apartment.xml")
robot_root = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "base")
corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
for g in range(mm.ngeom):
    if mm.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or mm.body_rootid[mm.geom_bodyid[g]] == robot_root or mm.geom_contype[g] == 0: continue
    pts = dd.geom_xpos[g] + (corners * mm.geom_size[g]) @ dd.geom_xmat[g].reshape(3, 3).T
    lo, hi = pts.min(0), pts.max(0)
    if hi[2] <= 0.15 or lo[2] > 0.9 or (hi[2] - lo[2] > 0.05 and lo[2] < -0.01): continue      # low boxes, high boxes, the floor slab
    i0, i1 = max(int((lo[0] - x0) / RES), 0), min(int(np.ceil((hi[0] - x0) / RES)), W)
    j0, j1 = max(int((lo[1] - y0) / RES), 0), min(int(np.ceil((hi[1] - y0) / RES)), H)
    if i1 <= i0 or j1 <= j0: continue
    hull = pts[ConvexHull(pts[:, :2]).vertices, :2]                # true footprint (a swung door leaf is a rotated rectangle, not its AABB)
    gx, gy = np.meshgrid(x0 + (np.arange(i0, i1) + .5) * RES, y0 + (np.arange(j0, j1) + .5) * RES)
    inside = np.ones(gx.shape, bool)
    for k in range(len(hull)):                                     # hull vertices are counter-clockwise: inside = left of every edge
        (ax, ay), (bx, by) = hull[k], hull[(k + 1) % len(hull)]
        inside &= (bx - ax) * (gy - ay) - (by - ay) * (gx - ax) >= -RES * 0.71 * np.hypot(bx - ax, by - ay)
    blocked[j0:j1, i0:i1] |= inside
coll = np.zeros((H, W))                                            # collision height of low boxes (what the robot actually steps on)
for c, h in man_frame["static_boxes"]:
    top = c[2] + h[2]
    if c[2] - h[2] > 0.01 or top > 0.15: continue
    i0, i1 = max(int((c[0] - h[0] - x0) / RES), 0), min(int(np.ceil((c[0] + h[0] - x0) / RES)), W)
    j0, j1 = max(int((c[1] - h[1] - y0) / RES), 0), min(int(np.ceil((c[1] + h[1] - y0) / RES)), H)
    coll[j0:j1, i0:i1] = np.maximum(coll[j0:j1, i0:i1], top)

walk = ~blocked & ~np.isnan(hm)
off = walk & (np.abs(np.nan_to_num(hm)) > THRESH)
sp = man_frame["robot_spawn"]["pos"]
lab_w, _ = ndimage.label(walk, structure=np.ones((3, 3)))          # walkable area connected to the spawn point (walls separate the rest)
reach = lab_w == lab_w[int((sp[1] - y0) / RES), int((sp[0] - x0) / RES)]
lab, nl = ndimage.label(off, structure=np.ones((3, 3)))
regions, slivers = [], 0
for k in range(1, nl + 1):
    msk = lab == k; area = msk.sum() * RES * RES
    if area < MIN_AREA: slivers += 1; continue
    js, is_ = np.nonzero(msk); hs = hm[msk]
    vals, cnt = np.unique(np.round(hs, 3), return_counts=True)
    ring = ndimage.binary_dilation(msk, np.ones((5, 5))) & ~msk & walk & ~off   # neighbouring base floor: is it reachable?
    regions.append(dict(id=len(regions) + 1, area_m2=round(area, 3),
                        bbox=[round(x0 + is_.min() * RES, 2), round(y0 + js.min() * RES, 2), round(x0 + (is_.max() + 1) * RES, 2), round(y0 + (js.max() + 1) * RES, 2)],
                        height_m=round(float(np.median(hs)), 4), height_min=round(float(hs.min()), 4), height_max=round(float(hs.max()), 4),
                        levels={f"{v:.3f}": round(c * RES * RES, 3) for v, c in zip(vals, cnt) if c * RES * RES >= 0.002},
                        collision_top_max=round(float(coll[msk].max()), 3), collision_cover=round(float((coll[msk] > 0.005).mean()), 2),
                        touches_floor=bool(ring.any()), reachable=bool((reach[msk]).mean() > 0.5),
                        width_m=round(2 * RES * float(ndimage.distance_transform_edt(np.pad(msk, 1))[1:-1, 1:-1].max()), 3)))
for r in regions:   # a foot box is 7.2 cm x 22 cm: a strip narrower than 6 cm can only be clipped, not stood on (skirting tops, edges)
    r["kind"] = "enclosed" if not r["reachable"] else ("edge_strip" if r["width_m"] < 0.06 else "surface")
regions.sort(key=lambda r: (["surface", "edge_strip", "enclosed"].index(r["kind"]), -r["area_m2"]))
for i, r in enumerate(regions): r["id"] = i + 1
out = dict(source=str(GLB.relative_to(ROOT)) if GLB.is_relative_to(ROOT) else str(GLB), res_m=RES, threshold_m=THRESH, min_area_m2=MIN_AREA,
           grid=dict(x0=x0, y0=y0, W=W, H=H), slivers_dropped=slivers, regions=regions)
(ROOT / "work/s").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "work/s/floor_scan.json", "w"), indent=1)
clear = ndimage.distance_transform_edt(~blocked) * RES               # metres to the nearest blocked cell (route checks)
np.savez_compressed(ROOT / "work/s/floor_scan.npz", hm=hm, blocked=blocked, coll=coll, clear=clear, reach=reach)

# picture: grey = base floor, blocked = dark, colours = height bands of walkable surfaces
col = np.zeros((H, W, 3), np.uint8) + 25
col[walk & ~off] = (205, 205, 205); col[walk & ~reach] = (95, 95, 100)
band = lambda lo, hi: walk & off & (hm >= lo) & (hm < hi)
col[band(-1, -THRESH)] = (170, 60, 200); col[band(THRESH, 0.03)] = (40, 150, 255); col[band(0.03, 0.07)] = (20, 190, 60); col[band(0.07, 1)] = (255, 120, 0)
col[blocked] = (60, 64, 72); col[walk & off & ~reach] = (95, 95, 100)
S = 1
img = Image.fromarray(col[::-1]); d = ImageDraw.Draw(img)
for k in range(int(np.ceil(x0)), int(x0 + W * RES) + 1):
    x = int((k - x0) / RES); d.line([(x, 0), (x, H)], fill=(110, 110, 110)); d.text((x + 3, 3), f"x={k}", fill=(255, 230, 0))
for k in range(int(np.ceil(y0)), int(y0 + H * RES) + 1):
    y = H - int((k - y0) / RES); d.line([(0, y), (W, y)], fill=(110, 110, 110)); d.text((3, y + 3), f"y={k}", fill=(255, 230, 0))
for r in regions:
    if r["kind"] != "surface": continue
    bx = r["bbox"]; d.rectangle([(bx[0] - x0) / RES, H - (bx[3] - y0) / RES, (bx[2] - x0) / RES, H - (bx[1] - y0) / RES], outline=(255, 0, 0), width=2)
    d.text(((bx[0] - x0) / RES + 4, H - (bx[3] - y0) / RES + 4), f"R{r['id']} {r['height_m']*1000:+.0f}mm", fill=(255, 255, 255))
sx, sy = (sp[0] - x0) / RES, H - (sp[1] - y0) / RES
d.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], outline=(255, 0, 255), width=3)
d.text((10, H - 60), "grey: base floor z=0   blue: +5..30 mm   green: +30..70 mm   orange: >70 mm   purple: below -5 mm\n"
                     "dark: covered by collision above 0.15 m   mid-grey: not connected to the spawn (inside walls/furniture)   magenta ring: robot_spawn   red box: region > 5 mm",
       fill=(255, 255, 255))
img.save(ROOT / "docs/renders/floor_heights.png")
print(f"{len(regions)} regions off the base floor by > {THRESH*1000:.0f} mm ({slivers} slivers < {MIN_AREA*1e4:.0f} cm2 dropped)")
print("kinds:", {k: sum(r["kind"] == k for r in regions) for k in ("surface", "edge_strip", "enclosed")})
for r in regions:
    if r["kind"] == "enclosed": continue
    print(f"R{r['id']:<2} {r['area_m2']:7.3f} m2  bbox {r['bbox']}  h {r['height_m']*1000:+.1f} mm [{r['height_min']*1000:+.1f}..{r['height_max']*1000:+.1f}]  "
          f"collision top {r['collision_top_max']*1000:.0f} mm on {r['collision_cover']*100:.0f}%  reach={r['touches_floor']}  width {r['width_m']*100:.0f} cm  {r['kind']}")
