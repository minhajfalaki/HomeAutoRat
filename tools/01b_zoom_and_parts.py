"""Zoomed plan of the furnished region + loose-part analysis per mesh. usage: python tools/01b_zoom_and_parts.py raw/x.glb"""
import sys, numpy as np, trimesh, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
sc = trimesh.load(sys.argv[1], force="scene"); g = sc.graph
X0,X1,Z0,Z1 = -57.5,-44,-3.2,9.2
rows=[]
for nn in g.nodes_geometry:
    T,gn = g.get(nn); m = sc.geometry[gn].copy(); m.apply_transform(T); rows.append((nn,m))
def comps(m):
    m = m.copy(); m.merge_vertices()
    f = m.faces; n=len(m.vertices)
    a = sp.coo_matrix((np.ones(len(f)*3),(np.r_[f[:,0],f[:,1],f[:,2]],np.r_[f[:,1],f[:,2],f[:,0]])),shape=(n,n))
    k,lab = connected_components(a,directed=False); fl = lab[f[:,0]]
    out=[]
    for i in np.unique(fl):
        v = m.vertices[f[fl==i]].reshape(-1,3); out.append((int((fl==i).sum()), v.min(0), v.max(0)))
    return out
fig,ax = plt.subplots(figsize=(15,22),dpi=100); cm = plt.get_cmap("tab20")
lines=["# Loose-part analysis (apartment region only)\n","| node | material | faces | loose parts | largest part faces | extent (m) |\n|---|---|---|---|---|---|"]
for i,(nn,m) in enumerate(rows):
    c = m.bounds.mean(0); sz = m.extents
    if not (X0<=c[0]<=X1 and Z0<=c[2]<=Z1) or sz[0]>30: continue
    tri = m.vertices[m.faces][:,:,[0,2]]
    ax.add_collection(PolyCollection(tri,facecolors=cm(i%20),edgecolors='none',alpha=.45))
    ax.text(c[0],c[2],nn.replace("Apartment_","A"),fontsize=7,ha='center',weight='bold')
    cs = comps(m)
    lines.append(f"| {nn} | {getattr(m.visual.material,'name','?')} | {len(m.faces)} | {len(cs)} | {max(x[0] for x in cs)} | {np.round(sz,2).tolist()} |")
ax.set_xlim(X0,X1); ax.set_ylim(Z1,Z0); ax.set_aspect('equal'); ax.grid(True,lw=.3); ax.set_title("Top-down plan, furnished region (X right, Z down, m); labels = node number")
fig.savefig("docs/renders/plan_raw_zoom.png",bbox_inches='tight')
open("docs/loose_parts.md","w").write("\n".join(lines)); print("\n".join(lines))
