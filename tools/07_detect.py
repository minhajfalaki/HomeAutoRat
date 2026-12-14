"""Step 1c detection: cabinet fronts (doors, drawers, flaps) and handles from depth grids.
python tools/07_detect.py <depth.npz> <regions.json> <out candidates.json>

A depth grid is a front orthographic ray cast (07_depth.py). Cells are the connected regions of continuous
depth (neighbouring pixels within TOL of each other); grooves between panels break them apart. A cell is a
candidate if its bounding box is panel-sized and it is mostly filled once the smaller things nested inside it
(inner raised/recessed panel, handles) are counted. Handles are the nearer, small nested components.
Coordinates written are screen-space (s = screen-right axis, y up, depth along the look axis); see meta."""
import sys, json, numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TOL = 0.0018           # max depth step between neighbouring pixels of one smooth surface
MIN_SIDE, MIN_AREA = 0.10, 0.03
MAX_W, MAX_H = 1.45, 2.55
MIN_FILL = 0.80
SLACK = 2              # pixels
COARSE_TOL = 0.008     # grooves between panels are deeper than this; rims, mouldings and inner panels are not
GROW_MAX = 0.045       # m, a cell found at fine TOL is grown outwards to its groove/neighbour (same coarse region)
FLAT_MAX = 0.012       # m, front must be flat: 5-95 percentile depth spread, ignoring nested handles
SKIP_OBJECTS = {"Apartment_67", "Apartment_18"}   # window glass and tracks: out of scope per owner notes



def components(D, tol=TOL):
    h, w = D.shape; ok = ~np.isnan(D); idx = np.arange(h * w).reshape(h, w)
    a = ok[:, :-1] & ok[:, 1:] & (np.abs(D[:, :-1] - D[:, 1:]) < tol)
    b = ok[:-1] & ok[1:] & (np.abs(D[:-1] - D[1:]) < tol)
    r = np.r_[idx[:, :-1][a], idx[:-1][b]]; c = np.r_[idx[:, 1:][a], idx[1:][b]]
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(h * w, h * w))
    _, lab = connected_components(g, directed=False)
    lab = lab.reshape(h, w); lab[~ok] = -1
    return lab


def inside(o, c):
    return (o["r0"] >= c["r0"] - SLACK and o["r1"] <= c["r1"] + SLACK and
            o["c0"] >= c["c0"] - SLACK and o["c1"] <= c["c1"] + SLACK)


def grow(cells, coarse, lab, step):
    """Grow each cell outward (<= GROW_MAX per side) while the new strip stays in the same coarse region and
    does not run into another cell. The fine cell is usually the inner panel of a door; its groove-bounded
    outline is a few cm larger."""
    H, W = coarse.shape; n = int(GROW_MAX / step)
    for c in cells:
        cl = np.bincount(coarse[c["r0"]:c["r1"], c["c0"]:c["c1"]][lab[c["r0"]:c["r1"], c["c0"]:c["c1"]] >= 0]).argmax()
        c["gr0"], c["gr1"], c["gc0"], c["gc1"] = c["r0"], c["r1"], c["c0"], c["c1"]
        c["coarse"] = cl
    for _ in range(n):
        for side in ("gr0", "gr1", "gc0", "gc1"):
            for c in cells:
                r0, r1, c0, c1 = c["gr0"], c["gr1"], c["gc0"], c["gc1"]
                if side == "gr0": r0 -= 1; strip = (slice(r0, r0 + 1), slice(c0, c1))
                elif side == "gr1": r1 += 1; strip = (slice(r1 - 1, r1), slice(c0, c1))
                elif side == "gc0": c0 -= 1; strip = (slice(r0, r1), slice(c0, c0 + 1))
                else: c1 += 1; strip = (slice(r0, r1), slice(c1 - 1, c1))
                if r0 < 0 or c0 < 0 or r1 > H or c1 > W: continue
                if (coarse[strip] == c["coarse"]).mean() < 0.85: continue
                if any(o is not c and r0 < o["gr1"] and r1 > o["gr0"] and c0 < o["gc1"] and c1 > o["gc0"] for o in cells): continue
                c[side] = {"gr0": r0, "gr1": r1, "gc0": c0, "gc1": c1}[side]
    return cells


def detect(name, D, I, meta, names):
    s0, s1, y0, y1, cam, step, la, lsign, sa, ssign = meta
    lab = components(D); coarse = components(D, COARSE_TOL)
    cnt = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.zeros(0, int)
    sl = ndi.find_objects(lab + 1)           # entry i-1 holds label i of (lab+1), i.e. our label i-1
    comps = []
    for li, s in enumerate(sl):
        if s is None: continue
        lbl = li                              # find_objects index li == label (li+1) of lab+1 == our label li
        if lbl >= len(cnt) or cnt[lbl] * step * step < 0.0004: continue
        sub = lab[s] == lbl; ids = I[s][sub]; ids = ids[ids >= 0]
        comps.append(dict(r0=s[0].start, r1=s[0].stop, c0=s[1].start, c1=s[1].stop, n=int(cnt[lbl]),
                          d=float(np.median(D[s][sub])), obj=int(np.bincount(ids).argmax()) if len(ids) else -1))
    area_px = lambda c: (c["r1"] - c["r0"]) * (c["c1"] - c["c0"])
    box = lambda c: ((c["c1"] - c["c0"]) * step, (c["r1"] - c["r0"]) * step)
    cand = []
    for c in comps:
        w, h = box(c)
        if w < MIN_SIDE or h < MIN_SIDE or w * h < MIN_AREA or w > MAX_W or h > MAX_H: continue
        c["nested"] = [o for o in comps if o is not c and inside(o, c)]
        c["fill"] = (c["n"] + sum(o["n"] for o in c["nested"])) / area_px(c)
        if c["fill"] < MIN_FILL: continue
        if c["obj"] >= 0 and names[c["obj"]] in SKIP_OBJECTS: continue
        own = lab[c["r0"]:c["r1"], c["c0"]:c["c1"]]; dd = D[c["r0"]:c["r1"], c["c0"]:c["c1"]]
        vals = dd[(~np.isnan(dd)) & (np.abs(dd - c["d"]) < 0.02)]
        if len(vals) < 20 or np.percentile(vals, 95) - np.percentile(vals, 5) > FLAT_MAX: continue
        cand.append(c)
    # containers: a cell holding two or more other candidate cells is a carcass/frame/wall, not a door
    keep = [c for c in cand if sum(1 for o in cand if o is not c and inside(o, c) and abs(o["d"] - c["d"]) < 0.08) < 2]
    # an inner panel of a door (candidate nested in a bigger kept candidate) is not a separate door
    final = [c for c in keep if not any(o is not c and inside(c, o) and area_px(o) > area_px(c) for o in keep)]
    final = grow(final, coarse, lab, step)
    out = []
    sx = lambda col: s0 + col * step
    yy = lambda row: y1 - row * step
    for c in final:
        handles = []
        for o in c["nested"]:
            ow, oh = box(o)
            if o["d"] < c["d"] - 0.004 and max(ow, oh) <= 0.5 and ow * oh <= 0.03:
                handles.append(dict(s=(sx(o["c0"]) + sx(o["c1"])) / 2, y=(yy(o["r0"]) + yy(o["r1"])) / 2, d=o["d"], w=ow, h=oh))
        out.append(dict(region=name, sL=sx(c["gc0"]), sR=sx(c["gc1"]), yB=yy(c["gr1"]), yT=yy(c["gr0"]), depth=c["d"],
                        fill=round(c["fill"], 3), handles=handles, obj=names[c["obj"]] if c["obj"] >= 0 else ""))
    return out


if __name__ == "__main__":
    dz = np.load(sys.argv[1]); regs = json.load(open(sys.argv[2])); res = []
    names = dz["names"]
    for r in regs:
        n = r["name"]; meta = dz[n + "_meta"]
        cs = detect(n, dz[n + "_D"], dz[n + "_I"], meta, names)
        for c in cs: c["meta"] = meta.tolist(); c["room"] = r.get("room", "")
        print(n, len(cs)); res += cs
    json.dump(res, open(sys.argv[3], "w"))
