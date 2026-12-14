"""Shared helper for Blender scripts: loose-part labelling of a mesh (weld by material + position)."""
import numpy as np

def label_islands(me, eps=1e-4):
    """Return (finv, lo, hi): face -> island index, per-island bbox min/max in the mesh's own coordinates."""
    nf = len(me.polygons)
    fv = np.empty(nf * 3, np.int64); me.polygons.foreach_get("vertices", fv)
    mat = np.empty(nf, np.int64); me.polygons.foreach_get("material_index", mat)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    cc = co[fv]
    key = np.c_[np.repeat(mat, 3), np.round(cc / eps)].astype(np.int32)
    _, uid = np.unique(key.view([("", key.dtype)] * 4).ravel(), return_inverse=True)
    uid = uid.reshape(-1); nu = uid.max() + 1; u = uid.reshape(nf, 3)
    a = np.r_[u[:, 0], u[:, 1], u[:, 2]]; b = np.r_[u[:, 1], u[:, 2], u[:, 0]]
    lab = np.arange(nu)
    while True:
        la, lb = lab[a], lab[b]
        if (la == lb).all(): break
        m = np.minimum(la, lb); np.minimum.at(lab, la, m); np.minimum.at(lab, lb, m)
        while True:
            nl = lab[lab]
            if (nl == lab).all(): break
            lab = nl
    _, finv = np.unique(lab[u[:, 0]], return_inverse=True); ni = finv.max() + 1
    cinv = np.repeat(finv, 3)
    lo = np.full((ni, 3), np.inf); hi = np.full((ni, 3), -np.inf)
    np.minimum.at(lo, cinv, cc); np.maximum.at(hi, cinv, cc)
    return finv, lo, hi
