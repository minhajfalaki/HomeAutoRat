"""Floor height raster of the visual mesh, shared by tools/05b_boxes.py (exact low collision, decision 31) and tools/floor_scan.py.

floor_triangles(glb, X0, Z0, exclude=())  -> (n, 3, 3) up-facing (normal z > 0.95), flat (< 3 mm z spread) triangles within
                                            `zmax` of z = 0, in the MuJoCo frame of the manifest (X = x - X0, Y = Z0 - z, Z = y).
                                            Geometry under a scene node named in `exclude` (movable parts) is left out.
height_map(T, x0, y0, W, H, res)          -> (H, W) array, highest such surface per cell centre, NaN where there is none.
Needs trimesh (the Step 1 Python)."""
import numpy as np


def floor_triangles(glb, X0, Z0, exclude=(), zmax=0.25):
    import trimesh
    sc = trimesh.load(glb)
    if exclude:
        g = sc.graph; ex = set(exclude); keep = []
        for node in g.nodes_geometry:
            a, skip = node, False
            while a is not None and a != g.base_frame:                 # skip if the node or any ancestor is a movable part
                if a in ex: skip = True; break
                a = g.transforms.parents.get(a)
            if not skip: keep.append(node)
        mesh = trimesh.util.concatenate([sc.geometry[g[n][1]].copy().apply_transform(g[n][0]) for n in keep])
    else:
        mesh = sc.to_geometry()
    V = mesh.vertices
    P = np.stack([V[:, 0] - X0, Z0 - V[:, 2], V[:, 1]], 1)                # glTF Y-up -> MuJoCo Z-up (manifest frame)
    T = P[mesh.faces]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a2 = np.linalg.norm(n, axis=1)
    keep = (n[:, 2] / (a2 + 1e-12) > 0.95) & (np.abs(T[:, :, 2].mean(1)) < zmax) & (np.ptp(T[:, :, 2], 1) < 0.003)
    return T[keep]


def height_map(T, x0, y0, W, H, res):
    hm = np.full((H, W), np.nan)
    for t in T:                                                        # max-height rasterisation at cell centres
        i0, i1 = max(int((t[:, 0].min() - x0) / res), 0), min(int((t[:, 0].max() - x0) / res) + 1, W)
        j0, j1 = max(int((t[:, 1].min() - y0) / res), 0), min(int((t[:, 1].max() - y0) / res) + 1, H)
        if i1 <= i0 or j1 <= j0: continue
        gx, gy = np.meshgrid(x0 + (np.arange(i0, i1) + .5) * res, y0 + (np.arange(j0, j1) + .5) * res)
        a, b, c = t[:, :2]; v0, v1 = c - a, b - a; px, py = gx - a[0], gy - a[1]
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1; den = d00 * d11 - d01 * d01
        if abs(den) < 1e-14: continue
        d20, d21 = px * v0[0] + py * v0[1], px * v1[0] + py * v1[1]
        u = (d11 * d20 - d01 * d21) / den; v = (d00 * d21 - d01 * d20) / den
        ins = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        z = float(t[:, 2].mean()); sub = hm[j0:j1, i0:i1]; cur = sub[ins]
        sub[ins] = np.where(np.isnan(cur) | (cur < z), z, cur)
    return hm


def rect_boxes(hq, valid):
    """Greedy merge of equal-valued cells (integer grid hq, mask valid) into rectangles: [(j0, j1, i0, i1, value)]."""
    H, W = hq.shape; used = ~valid.copy(); out = []
    for j in range(H):
        i = 0
        while i < W:
            if used[j, i]: i += 1; continue
            v = hq[j, i]; i1 = i
            while i1 + 1 < W and not used[j, i1 + 1] and hq[j, i1 + 1] == v: i1 += 1
            j1 = j
            while j1 + 1 < H and (~used[j1 + 1, i:i1 + 1]).all() and (hq[j1 + 1, i:i1 + 1] == v).all(): j1 += 1
            used[j:j1 + 1, i:i1 + 1] = True; out.append((j, j1 + 1, i, i1 + 1, int(v))); i = i1 + 1
    return out
