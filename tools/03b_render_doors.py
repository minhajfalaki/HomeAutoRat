"""Render door leaves before (open, orange) and after (closed, red) on the plan + print closed boxes. usage: python tools/03b_render_doors.py"""
import json, numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
D = json.load(open("work/doors_found.json"))
sc = trimesh.load("work/apartment_closed.glb", force="scene")
fig, ax = plt.subplots(figsize=(15, 20), dpi=100)
for nn in sc.graph.nodes_geometry:
    T, gn = sc.graph.get(nn); m = sc.geometry[gn].copy(); m.apply_transform(T)
    if m.extents[0] > 12 or m.bounds[0][1] > 2.5: continue          # skip big slabs and ceiling-level items for clarity
    lf = "_leaf" in nn
    ax.add_collection(matplotlib.collections.PolyCollection(m.vertices[m.faces][:, :, [0, 2]], facecolors=("crimson" if lf else "0.75"), edgecolors='none', alpha=.95 if lf else .3, zorder=5 if lf else 1))
for d in D:
    lo, hi = np.array(d["leaf_open_box"][0]), np.array(d["leaf_open_box"][1])
    ax.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fill=False, ec="orange", lw=2, ls="--"))
    c = np.array(d["leaf_closed_box"][0]); ch = np.array(d["leaf_closed_box"][1])
    ax.text((c[0] + ch[0]) / 2, (c[2] + ch[2]) / 2 - 0.12, d["name"], color="navy", fontsize=10, ha="center", weight="bold")
    ax.plot(*d["pivot_xz"], "k+", ms=14)
    print(d["name"], "closed leaf x[%.3f,%.3f] z[%.3f,%.3f]" % (c[0], ch[0], c[2], ch[2]), "| frame overlaps", d["frame_overlaps"])
ax.set_xlim(-55.5, -45.4); ax.set_ylim(6.5, -2.8); ax.set_aspect("equal"); ax.grid(True, lw=.3)
ax.set_title("Door leaves: orange dashed = original (open) footprint, red = closed leaf, + = hinge pivot")
fig.savefig("docs/renders/doors_closed.png", bbox_inches="tight")
