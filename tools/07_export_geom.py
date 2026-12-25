"""Export plain triangle geometry (no textures) of the cleaned GLB, glTF Y-up world metres -> .npz for ray casting.
blender -b -P tools/07_export_geom.py -- <abs in.glb> <abs out.npz>"""
import bpy, sys, numpy as np
src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
V, F, O, names = [], [], [], []
off = 0
for o in bpy.data.objects:
    if o.type != "MESH": continue
    me = o.data; me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    M = np.array(o.matrix_world); w = (np.c_[co, np.ones(len(co))] @ M.T)[:, :3]
    g = np.c_[w[:, 0], w[:, 2], -w[:, 1]]
    t = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", t)
    V.append(g.astype(np.float32)); F.append(t.reshape(-1, 3) + off); O.append(np.full(len(t) // 3, len(names), np.int32))
    names.append(o.name); off += len(g)
np.savez(out, V=np.concatenate(V), F=np.concatenate(F), O=np.concatenate(O), names=np.array(names))
print("GEOM", off, sum(len(f) for f in F))
