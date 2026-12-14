"""Step 1a.1 inspect: dump inventory + top-down plan render. Pure Python (trimesh), no Blender needed.
usage: python -I tools/01_inspect.py raw/<file>.glb"""
import sys, json, struct, collections
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

path = sys.argv[1]
with open(path, "rb") as f:
    _, _, _ = struct.unpack("<III", f.read(12))
    n, _ = struct.unpack("<II", f.read(8)); gj = json.loads(f.read(n))
sc = trimesh.load(path, force="scene")
g = sc.graph
out = []
P = out.append
P(f"# Raw inventory: {path}\n")
P(f"- asset: {gj.get('asset')}\n- extensionsUsed: {gj.get('extensionsUsed')}\n- nodes: {len(gj['nodes'])}, meshes: {len(gj.get('meshes',[]))}, materials: {len(gj.get('materials',[]))}, textures: {len(gj.get('textures',[]))}, images: {len(gj.get('images',[]))}")
P(f"- units: glTF is metres, Y-up (no unit metadata in file)")
b = sc.bounds
P(f"- scene bounds (m, Y-up) min {np.round(b[0],2).tolist()} max {np.round(b[1],2).tolist()} size {np.round(b[1]-b[0],2).tolist()}\n")

rows = []
for nn in g.nodes_geometry:
    T, gname = g.get(nn)
    m = sc.geometry[gname].copy(); m.apply_transform(T)
    bb = m.bounds; c = bb.mean(0)
    rows.append(dict(node=nn, geom=gname, v=len(m.vertices), f=len(m.faces), min=bb[0], max=bb[1], c=c,
                     comps=None, mat=getattr(m.visual,'material',None) and getattr(m.visual.material,'name',None), mesh=m))
P(f"## Geometry nodes: {len(rows)}  (total verts {sum(r['v'] for r in rows)}, faces {sum(r['f'] for r in rows)})\n")
P("| node | verts | faces | size x,y,z (m) | centre x,y,z | material |\n|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: -r['f']):
    P(f"| {r['node']} | {r['v']} | {r['f']} | {np.round(r['max']-r['min'],2).tolist()} | {np.round(r['c'],2).tolist()} | {r['mat']} |")
P("\n## Materials\n")
for i, mt in enumerate(gj.get('materials', [])): P(f"- {i}: {mt.get('name')}")
P("\n## Node tree (non-geometry nodes included)\n")
def walk(i, d=0):
    nd = gj['nodes'][i]; P("  "*d + f"- {nd.get('name', i)}" + (f" [mesh {nd['mesh']}]" if 'mesh' in nd else ""))
    for c in nd.get('children', []): walk(c, d+1)
for s in gj['scenes'][gj.get('scene',0)]['nodes']: walk(s)
open("docs/inventory_raw.md","w",encoding="utf-8").write("\n".join(out))

# top-down plan (Y-up -> plot X vs Z, flip Z so it reads like a plan)
fig, ax = plt.subplots(figsize=(24,24), dpi=100)
cmap = plt.get_cmap("tab20")
for i, r in enumerate(rows):
    m = r['mesh']; tri = m.vertices[m.faces][:, :, [0, 2]]
    if len(tri) > 20000: tri = tri[np.random.default_rng(0).choice(len(tri), 20000, replace=False)]
    ax.add_collection(PolyCollection(tri, facecolors=cmap(i%20), edgecolors='none', alpha=0.35))
    ax.text(r['c'][0], r['c'][2], r['node'], fontsize=5, ha='center')
ax.set_xlim(b[0][0], b[1][0]); ax.set_ylim(b[1][2], b[0][2]); ax.set_aspect('equal'); ax.grid(True, lw=.3)
ax.set_title("Top-down plan (X right, Z down), metres")
fig.savefig("docs/renders/plan_raw.png"); print("done", len(rows))
