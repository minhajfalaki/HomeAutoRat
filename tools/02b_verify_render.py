"""Verify crop independently (trimesh) and render before/after plans. usage: python tools/02b_verify_render.py raw/x.glb work/cropped.glb"""
import sys, json, numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
raw, crop = sys.argv[1:3]
poly = np.array(json.load(open("tools/boundary.json"))["polygon_xz"]); path = Path(poly)
def load(p):
    sc = trimesh.load(p, force="scene"); out = []
    for nn in sc.graph.nodes_geometry:
        T, gn = sc.graph.get(nn); m = sc.geometry[gn].copy(); m.apply_transform(T); out.append((nn, m))
    return out
R, C = load(raw), load(crop)
rf = sum(len(m.faces) for _, m in R); cf = sum(len(m.faces) for _, m in C)
cent = lambda m: m.triangles_center[:, [0, 2]]
raw_in = sum(int(path.contains_points(cent(m), radius=-1e-6).sum()) for _, m in R)
allv = np.vstack([m.vertices for _, m in C])
print(f"raw faces {rf}; raw faces with centroid in polygon {raw_in}; cropped faces {cf}")
print("cropped bounds (glTF xyz):", np.round(allv.min(0), 3).tolist(), np.round(allv.max(0), 3).tolist())
print("cropped vertices outside polygon (xz):", int((~path.contains_points(allv[:, [0, 2]], radius=1e-3)).sum()), "of", len(allv))
print("cropped nodes:", len(C), " names sample:", [n for n, _ in C][:5])
print("nodes with faces in raw:", len(R))
cm = plt.get_cmap("tab20")
def draw(ax, items, title, lab):
    for i, (nn, m) in enumerate(items):
        c = m.bounds.mean(0)
        if not (-57.5 <= c[0] <= -44 and -3.2 <= c[2] <= 9.2) or m.extents[0] > 30: continue
        ax.add_collection(PolyCollection(m.vertices[m.faces][:, :, [0, 2]], facecolors=cm(i % 20), edgecolors='none', alpha=.45))
        if lab: ax.text(c[0], c[2], nn.replace("Apartment_", "A"), fontsize=6, ha='center', weight='bold')
    ax.set_xlim(-57.5, -44); ax.set_ylim(9.2, -3.2); ax.set_aspect('equal'); ax.grid(True, lw=.3); ax.set_title(title)
    ax.plot(*np.vstack([poly, poly[:1]]).T, 'r--', lw=1)
fig, ax = plt.subplots(1, 2, figsize=(26, 15), dpi=90)
draw(ax[0], R, "BEFORE: raw floor (region view), red = crop boundary", False)
draw(ax[1], C, "AFTER: cropped apartment + balcony", False)
fig.savefig("docs/renders/crop_before_after.png", bbox_inches='tight')
fig, ax = plt.subplots(figsize=(15, 20), dpi=100); draw(ax, C, "Cropped plan (X right, Z down, m), labels = original node number", True)
fig.savefig("docs/renders/plan_cropped.png", bbox_inches='tight')
