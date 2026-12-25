"""Step 1b + 1c: assemble the draft manifest model/articulations.yaml from detections.
python tools/07_candidates.py   (reads work/s/cand.json, work/s/islands.json, work/s/depth_all.npz, work/doors_found.json)

Writes: model/articulations.yaml, work/s/records.json (for the review sheet), docs/articulation_log.md.
Frames: detections are glTF Y-up metres. The manifest is MuJoCo Z-up with the origin moved to the apartment's
south-west outer corner:   X = x_gltf - X0,  Y = Y0 - z_gltf,  Z = y_gltf   (see FRAME below)."""
import json, math, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "work"
# Apartment shell extents (glTF), from the cleaned GLB: x -55.35..-45.56, z -2.66..8.387. Origin = west face, south end.
X0, Y0 = -55.35, 8.387
FRAME = dict(origin_gltf_xz=[X0, Y0], note="X = x_gltf - X0; Y = Y0 - z_gltf; Z = y_gltf (glTF Y-up -> MuJoCo Z-up, metres)")
mj = lambda x, y, z: [round(x - X0, 4), round(Y0 - z, 4), round(y, 4)]      # glTF point -> manifest point
IOU_MIN = 0.4
MIN_CONF = 0.4          # fronts below this are logged in docs/articulation_log.md, not written to the manifest
# Source meshes (Apartment_N in the cleaned GLB) whose material is cabinetry: carcasses, doors, drawer fronts.
# Found from material names + where their panels sit (see docs/articulation_log.md). Everything else (window glass and frames,
# door frames, beds, sports wall, chairs, wall tiles) is not a cabinet front and is dropped.
CABINET_OBJS = {f"Apartment_{n}" for n in (8, 10, 11, 21, 27, 28, 37, 39, 44, 46, 80, 85, 95, 96, 98, 101, 108, 111, 113, 115)}


STATS = {}


def load():
    cand = json.load(open(W / "s/cand.json")); isl = json.load(open(W / "s/islands.json"))
    dz = np.load(W / "s/depth_all.npz"); regs = json.load(open(ROOT / "tools/07_regions.json"))
    return cand, isl, dz, {r["name"]: r for r in regs}


def depth_records(cand):
    """Depth-grid candidates -> world records (plane normal axis na, outward sign, plane, tangent t0..t1, y0..y1)."""
    out = []
    for c in cand:
        s0, s1, y0, y1, cam, step, la, lsign, sa, ssign = c["meta"]
        la, lsign, sa, ssign = int(la), int(lsign), int(sa), int(ssign)
        t = sorted([ssign * c["sL"], ssign * c["sR"]])
        hs = [dict(t=ssign * h["s"], y=h["y"], p=cam + lsign * h["d"], w=h["w"], h=h["h"]) for h in c["handles"]]
        out.append(dict(na="x" if la == 0 else "z", out=-lsign, plane=cam + lsign * c["depth"], t0=t[0], t1=t[1], y0=c["yB"], y1=c["yT"],
                        handles=hs, src="depth", room=c["room"], region=c["region"], obj=c["obj"], fill=c["fill"]))
    return out


def island_records(isl, dz, regs):
    """Thin vertical panel islands that are visible from the front of a search window -> world records."""
    out = []
    for x in isl:
        lo, hi = np.array(x["lo"]), np.array(x["hi"]); d = hi - lo
        if x["faces"] < 8 or x["obj"] in ("Apartment_67", "Apartment_18"): continue
        for na, ia, ta in (("x", 0, 2), ("z", 2, 0)):
            th, w, h = d[ia], d[ta], d[1]
            if not (0.010 <= th <= 0.05 and 0.10 <= w <= 1.45 and 0.10 <= h <= 2.55 and w * h >= 0.03): continue
            for name, r in regs.items():
                L = r["look"]
                if L[1] != na: continue
                lsign = 1 if L[0] == "+" else -1; cam = r["cam"]
                s0, s1 = r["u"]; y0, y1 = r["y"]; ssign = {"-z": 1, "+z": -1, "+x": 1, "-x": -1}[L]
                t0, t1 = lo[ta], hi[ta]
                st = sorted([ssign * t0, ssign * t1])
                if st[0] < s0 - 0.02 or st[1] > s1 + 0.02 or lo[1] < y0 - 0.02 or hi[1] > y1 + 0.02: continue
                near = min((lo[ia] - cam) * lsign, (hi[ia] - cam) * lsign)
                if not (0 < near < r.get("depth", 1.5)): continue
                # visible from the front: the first thing the grid sees at the panel centre is this panel's front face
                Dg = dz[name + "_D"]; meta = dz[name + "_meta"]; stp = meta[5]
                sc_, yc_ = ssign * (t0 + t1) / 2, (lo[1] + hi[1]) / 2
                i, j = int((meta[3] - yc_) / stp), int((sc_ - meta[0]) / stp)
                if not (0 <= i < Dg.shape[0] and 0 <= j < Dg.shape[1]): continue
                if np.isnan(Dg[i, j]) or abs(Dg[i, j] - near) > 0.02: continue
                plane = (lo[ia] if lsign > 0 else hi[ia])
                out.append(dict(na=na, out=-lsign, plane=float(plane), t0=float(t0), t1=float(t1), y0=float(lo[1]), y1=float(hi[1]),
                                handles=[], src="island", room=r.get("room", ""), region=name, obj=x["obj"], fill=1.0, thick=float(th)))
                break
    return out


def iou(a, b):
    if a["na"] != b["na"] or a["out"] != b["out"] or abs(a["plane"] - b["plane"]) > 0.06: return 0
    it = max(0, min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])) * max(0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    un = (a["t1"] - a["t0"]) * (a["y1"] - a["y0"]) + (b["t1"] - b["t0"]) * (b["y1"] - b["y0"]) - it
    return it / un if un > 0 else 0


def merge(depth, isl):
    """Island panels give exact outlines; depth cells fill in fused fronts. Same panel seen twice -> keep the island one."""
    allr = list(isl)
    for d in depth:
        if any(iou(d, i) > IOU_MIN for i in isl):
            i = max(isl, key=lambda i: iou(d, i)); i["handles"] += d["handles"]; i["src"] = "island+depth"; continue
        allr.append(d)
    # the same front reached from two search windows
    keep = []
    for r in sorted(allr, key=lambda r: (r["src"] == "depth", -(r["t1"] - r["t0"]) * (r["y1"] - r["y0"]))):
        if any(iou(r, k) > 0.6 for k in keep): continue
        keep.append(r)
    return keep


def attach_handles(recs, isl):
    """Small loose parts standing proud of a front, inside its outline = handles/knobs."""
    for r in recs:
        ia, ta = (0, 2) if r["na"] == "x" else (2, 0)
        found = []
        for x in isl:
            lo, hi = np.array(x["lo"]), np.array(x["hi"]); d = hi - lo
            if max(d) > 0.45 or max(d) < 0.008 or x["faces"] < 4: continue
            c = (lo + hi) / 2
            off = (c[ia] - r["plane"]) * r["out"]            # distance in front of the front face
            if not (-0.004 <= off <= 0.09): continue
            if not (r["t0"] - 0.01 <= c[ta] <= r["t1"] + 0.01 and r["y0"] - 0.01 <= c[1] <= r["y1"] + 0.01): continue
            found.append(dict(t=float(c[ta]), y=float(c[1]), p=float(c[ia]), w=float(d[ta]), h=float(d[1])))
        if found: r["handles"] = found
        else:                                               # fall back to depth blobs, minus jars (large, round) on shelves
            r["handles"] = [h for h in r["handles"] if max(h["w"], h["h"]) <= 0.45]
        # a long pair of bars or knobs: cluster handles closer than 4 cm into one grasp point
        hs = sorted(r["handles"], key=lambda h: (h["t"], h["y"])); cl = []
        for h in hs:
            if cl and abs(h["t"] - cl[-1][-1]["t"]) < 0.04 and abs(h["y"] - cl[-1][-1]["y"]) < 0.3: cl[-1].append(h)
            else: cl.append([h])
        r["handles"] = [dict(t=float(np.mean([h["t"] for h in g])), y=float(np.mean([h["y"] for h in g])), p=float(np.max([h["p"] for h in g]) if r["out"] > 0 else np.min([h["p"] for h in g])),
                             w=float(max(h["w"] for h in g)), h=float(max(h["h"] for h in g))) for g in cl]


def split_pairs(recs):
    """A wide front whose two handles sit symmetrically about the centre is a pair of doors meeting at the middle."""
    out = []
    for r in recs:
        w = r["t1"] - r["t0"]; hs = r["handles"]; mid = (r["t0"] + r["t1"]) / 2
        if w > 0.55 and len(hs) == 2 and (r["y1"] - r["y0"]) > 0.35 and hs[0]["t"] < mid < hs[1]["t"] and abs((hs[0]["t"] - mid) + (hs[1]["t"] - mid)) < 0.25 * w \
           and max(mid - hs[0]["t"], hs[1]["t"] - mid) < 0.3 * w:
            for k, (a, b) in enumerate(((r["t0"], mid), (mid, r["t1"]))):
                n = dict(r); n["t0"], n["t1"] = a, b; n["handles"] = [hs[k]]; n["split"] = True; n["pair_side"] = "left" if k == 0 else "right"; out.append(n)
        else: out.append(r)
    return out


def classify(recs):
    """kind, axis, hinge side, confidence for each front."""
    for r in recs:
        w, h = r["t1"] - r["t0"], r["y1"] - r["y0"]; r["w"], r["h"] = w, h
        hs = r["handles"]; notes = []; conf = 0.35
        if hs: conf += 0.25
        if r["src"].startswith("island"): conf += 0.15
        if r["fill"] >= 0.95: conf += 0.05
        r["flap"] = False
        if (h <= 0.30 and w >= 0.25) or (w / h >= 1.3 and h <= 0.55 and r["y1"] < 1.15):
            r["kind"] = "drawer"; notes.append("drawer: wide low front; slide range assumes %0.2f m depth (checked at the collision step)" % 0.45)
            if hs and abs(hs[0]["t"] - (r["t0"] + r["t1"]) / 2) > 0.25 * w: notes.append("handle is off-centre"); conf -= 0.1
        elif w / h >= 1.5 and r["y0"] > 1.15 and h <= 0.55:
            r["kind"] = "flap"; r["flap"] = True; conf -= 0.1; notes.append("flap: wide upper front; top vs bottom hinge not known")
        else:
            r["kind"] = "hinge"; mid = (r["t0"] + r["t1"]) / 2
            side = None
            if hs:
                ht = np.mean([x["t"] for x in hs])
                if abs(ht - mid) > 0.18 * w: side = "t0" if ht > mid else "t1"          # hinge on the edge away from the handle
                else: notes.append("handle is near the centre: hinge side not provable from the handle")
            r["hinge_side"] = side
            if side is None: conf -= 0.2
            else: notes.append("hinge side inferred from handle position")
            if r.get("split"): notes.append("pair of doors split at the middle between two handles (no groove found)"); r["hinge_side"] = "t0" if r["pair_side"] == "left" else "t1"; conf += 0.1 if side else 0.15
        if h > 2.0 and r["kind"] == "hinge" and w > 0.9: notes.append("very wide tall front: may be two doors"); conf -= 0.1
        r["conf"] = round(min(max(conf, 0.05), 0.95), 2); r["notes"] = notes
    return recs


def neighbours_hint(recs):
    """Where no handle tells the hinge side, use an adjacent front in the same plane: the hinge is on the outer edge."""
    for r in recs:
        if r["kind"] != "hinge" or r.get("hinge_side"): continue
        for o in recs:
            if o is r or o["na"] != r["na"] or o["out"] != r["out"] or abs(o["plane"] - r["plane"]) > 0.03: continue
            if min(o["y1"], r["y1"]) - max(o["y0"], r["y0"]) < 0.6 * min(o["h"], r["h"]): continue
            if abs(o["t0"] - r["t1"]) < 0.03: r["hinge_side"] = "t0"; r["notes"].append("hinge guessed on the outer edge of a door pair"); r["conf"] = round(r["conf"] + 0.1, 2); break
            if abs(o["t1"] - r["t0"]) < 0.03: r["hinge_side"] = "t1"; r["notes"].append("hinge guessed on the outer edge of a door pair"); r["conf"] = round(r["conf"] + 0.1, 2); break


def material_of(obj):
    return {"Apartment_98": "steel", "Apartment_96": "glass"}.get(obj, "wood")


def to_entry(r, name):
    """World record -> manifest entry (MuJoCo Z-up frame, origin shifted)."""
    na = r["na"]; ia, ta = (0, 2) if na == "x" else (2, 0)
    def pt(t, y, p):
        g = [0, y, 0]; g[ia] = p; g[ta] = t
        return mj(*g)
    mid_t, mid_y = (r["t0"] + r["t1"]) / 2, (r["y0"] + r["y1"]) / 2
    n_g = [0, 0, 0]; n_g[ia] = r["out"]
    n_mj = [n_g[0], -n_g[2], 0]
    e = dict(name=name, room=r["room"], kind="slide" if r["kind"] == "drawer" else "hinge", status="needs_review", confidence=r["conf"])
    e["material"] = material_of(r["obj"])
    p = r["plane"]
    if r["kind"] == "drawer":
        e["axis"] = [float(v) for v in n_mj]; e["pivot"] = pt(mid_t, mid_y, p); e["range"] = [0.0, round(0.8 * 0.45, 3)]; e["open_sign"] = 1
    elif r["flap"]:
        e["axis"] = None; e["pivot"] = None; e["range"] = [0, 90]; e["open_sign"] = 1; e["kind"] = "hinge"
    else:
        side = r.get("hinge_side")
        if side:
            tp = r["t0"] if side == "t0" else r["t1"]; pivot = pt(tp, 0.0, p)
            pivot[2] = round(r["y0"], 4)                       # axis point at the bottom edge of the door; axis is vertical
            # opening sign: +Z rotation takes the free edge e (pivot->free edge) towards Z x e; opening = toward the outward normal
            free = pt(r["t1"] if side == "t0" else r["t0"], 0, p); ev = np.array([free[0] - pivot[0], free[1] - pivot[1], 0.0])
            cross = np.cross([0, 0, 1], ev); e["open_sign"] = 1 if float(np.dot(cross, n_mj)) > 0 else -1
            e["axis"] = [0, 0, 1]; e["pivot"] = pivot
            nev = ev / (np.linalg.norm(ev) or 1.0)
            e["closed_dir"] = [round(float(nev[0]), 3), round(float(nev[1]), 3)]; e["open_dir"] = [float(n_mj[0]), float(n_mj[1])]
        else:
            e["axis"] = [0, 0, 1]; e["pivot"] = None; e["open_sign"] = None
        e["range"] = [0, 110]
    e["size_wh_m"] = [round(r["w"], 3), round(r["h"], 3)]
    e["front"] = dict(centre=pt(mid_t, mid_y, p), outward=[float(v) for v in n_mj], bottom_z=round(r["y0"], 4), top_z=round(r["y1"], 4))
    if r["handles"]:
        hh = r["handles"][0] if len(r["handles"]) == 1 else min(r["handles"], key=lambda x: abs(x["t"] - mid_t))
        e["handle_site"] = pt(hh["t"], hh["y"], hh["p"])
        e["handle_count"] = len(r["handles"])
    else: e["handle_site"] = None
    e.update(damping=0.5, frictionloss=0.0, armature=0.01, stiffness=0.0, springref=0.0, mass="estimate", latch=None, closer=None, break_force=None)
    e["source"] = r["src"] + (":" + r["obj"] if r["obj"] else "") + f" (window {r['region']})"
    e["notes"] = "; ".join(r["notes"])
    return e


def main():
    cand, isl, dz, regs = load()
    depth = depth_records(cand); isls = island_records(isl, dz, regs)
    recs = merge(depth, isls); attach_handles(recs, isl); recs = split_pairs(recs)
    n_all = len(recs)
    recs = [r for r in recs if r["obj"] in CABINET_OBJS]; n_cab = len(recs)
    for r in recs: r["handles"] = [h for h in r["handles"] if 0.01 <= max(h["w"], h["h"]) <= 0.45]
    sib = lambda r, o: (o is not r and o["na"] == r["na"] and o["out"] == r["out"] and abs(o["plane"] - r["plane"]) < 0.06
                        and (abs(o["t0"] - r["t1"]) < 0.05 or abs(o["t1"] - r["t0"]) < 0.05 or abs(o["y0"] - r["y1"]) < 0.05 or abs(o["y1"] - r["y0"]) < 0.05)
                        and min(o["y1"], r["y1"]) - max(o["y0"], r["y0"]) > -0.05 and min(o["t1"], r["t1"]) - max(o["t0"], r["t0"]) > -0.05)
    ok = lambda r: 1 <= len(r["handles"]) <= 3 or r["src"].startswith("island")
    recs = [r for r in recs if ok(r) or any(sib(r, o) and ok(o) for o in recs)]
    for r in recs:
        if len(r["handles"]) > 3: r["handles"] = []
    classify(recs); neighbours_hint(recs)
    low = [r for r in recs if r["conf"] < MIN_CONF]; recs = [r for r in recs if r["conf"] >= MIN_CONF]
    STATS.update(all=n_all, cabinet_objects=n_cab, after_evidence=len(recs) + len(low), low=len(low))
    # stable naming: <room>_<wall>_<kind>_<NN> sorted along the wall, left to right
    wall = lambda r: ("e" if r["out"] < 0 else "w") if r["na"] == "x" else ("s" if r["out"] < 0 else "n")
    # outward -x faces west?  outward points into the room: out=-1 on axis x means the front faces west.
    face = lambda r: {("x", -1): "faces_w", ("x", 1): "faces_e", ("z", -1): "faces_n", ("z", 1): "faces_s"}[(r["na"], r["out"])]
    recs.sort(key=lambda r: (r["room"], face(r), round(r["y0"] < 0.9) * -1, r["t0"], r["y0"]))
    cnt = {}
    entries = []
    for r in recs:
        k = (r["room"], r["kind"] if r["kind"] != "flap" else "flap"); cnt[k] = cnt.get(k, 0) + 1
        nm = f"{r['room']}_{'drawer' if r['kind']=='drawer' else ('flap' if r['flap'] else 'door')}_{cnt[k]:02d}"
        e = to_entry(r, nm); e["_rec"] = r; entries.append(e)
    json.dump([dict(name=e["name"], rec=e["_rec"]) for e in entries], open(W / "s/records.json", "w"), default=float)
    for e in entries: e.pop("_rec")
    return entries, low


def door_entries():
    """Step 1b: 7 hinged leaves + 2 balcony panels from work/doors_found.json, door_hw.json (hardware evidence)."""
    dj = {d["name"]: d for d in json.load(open(W / "doors_found.json"))}
    hw = json.load(open(W / "s/door_hw.json")); out = []
    for nm in sorted(dj):
        d = dj[nm]; px, pz = d["pivot_xz"]; cb = np.array(d["leaf_closed_box"]); ob = np.array(d["leaf_open_box"])
        cc = (cb[0] + cb[1]) / 2; oc = (ob[0] + ob[1]) / 2
        ev = np.array([cc[0] - px, -(cc[2] - pz), 0.0]); ev /= np.linalg.norm(ev)         # closed leaf direction, MJ frame
        ov = np.array([oc[0] - px, -(oc[2] - pz), 0.0]); ov /= np.linalg.norm(ov)         # leaf direction as found open
        sgn = 1 if float(np.dot(np.cross([0, 0, 1], ev), ov)) > 0 else -1
        h = hw[nm + "_leaf"]; piv_b = np.array(h["pivot_blender"])
        # handle bars: small parts far from the pivot along the leaf (beyond 60 % of width)
        far = [p for p in h["small"] if abs(p["rel"][0]) + abs(p["rel"][1]) > 0.6 * d["width"] and p["size"][2] > 0.1 or (abs(p["rel"][0]) + abs(p["rel"][1]) > 0.6 * d["width"])]
        hs = np.mean([p["rel"] for p in far], axis=0) if far else None
        near = [p for p in h["small"] if abs(p["rel"][0]) + abs(p["rel"][1]) < 0.05]
        e = dict(name=nm, room="unassigned", kind="fixed" if nm == "main_door" else "hinge", status="needs_review", confidence=0.85)
        e["axis"] = [0, 0, 1]; e["pivot"] = [round(px - X0, 4), round(Y0 - pz, 4), 0.0]
        e["range"] = [0, 90]; e["open_sign"] = sgn if nm != "main_door" else None
        e["material"] = "wood"; e["size_wh_m"] = [d["width"], 2.08]
        e["closed_dir"] = [round(float(ev[0]), 3), round(float(ev[1]), 3)]; e["open_dir"] = [round(float(ov[0]), 3), round(float(ov[1]), 3)]
        e["handle_site"] = [round(float(piv_b[0] + hs[0] - X0), 4), round(float(Y0 + piv_b[1] + hs[1]), 4), round(float(hs[2]), 4)] if hs is not None else None
        e.update(damping=0.5, frictionloss=0.0, armature=0.01, stiffness=0.0, springref=0.0, mass="estimate", latch=None, closer=None, break_force=None)
        e["hinge"] = dict(status="proven", evidence="pivot found from the leaf's open pose; handle is on the opposite edge (%d handle parts at %.2f-%.2f m from the pivot, hinge hardware at the pivot)" % (len(far), min(abs(p['rel'][0]) + abs(p['rel'][1]) for p in far), max(abs(p['rel'][0]) + abs(p['rel'][1]) for p in far)) if far else "pivot from open pose")
        e["swing"] = dict(status="needs_review", proposed="as found open in the source (the side the open leaf lay on)", note="swing direction cannot be proven from geometry; owner floor-plan photo needed")
        e["notes"] = ("main entrance door: kept as its own node with no joint (kind: fixed); flip to hinge to make it openable. " if nm == "main_door" else "") + "numbering is provisional, west to east; room names not yet supplied"
        e["source"] = "work/doors_found.json (Step 1a/1b)"
        if nm == "main_door": e.pop("open_sign"); e["open_sign"] = None; e["range"] = None; e["axis"] = None; e["notes"] += "; open pose/hinge kept for later: hinge_if_enabled below"; e["hinge_if_enabled"] = dict(axis=[0, 0, 1], range=[0, 90], open_sign=sgn)
        out.append(e)
    # balcony panels
    nodes = {"balcony_slider_a": (-51.2200, 6.2555), "balcony_slider_b": (-49.7433, 6.3115)}
    wid = 1.454
    a = dict(name="balcony_slider_a", room="balcony", kind="slide", status="needs_review", confidence=0.85, axis=[1, 0, 0], pivot=[round(nodes["balcony_slider_a"][0] - X0, 4), round(Y0 - nodes["balcony_slider_a"][1], 4), 0.0],
             range=[0, round(0.9 * wid, 3)], open_sign=1, material="glass", size_wh_m=[wid, None], source="work/doors_found.json (Step 1a)")
    a.update(damping=0.5, frictionloss=0.0, armature=0.01, stiffness=0.0, springref=0.0, mass="estimate", latch=None, closer=None, break_force=None)
    a["notes"] = "owner confirmed (Dec 14) that panel a (room side) is the moving one; opens toward +x (east), the way it was found; range = 0.9 x panel width; no contact with balcony_slider_b (parallel tracks)"
    a["ignore_contact_with"] = ["balcony_slider_b"]; a["handle_site"] = None
    b = dict(name="balcony_slider_b", room="balcony", kind="fixed", status="needs_review", confidence=0.85, axis=None, pivot=[round(nodes["balcony_slider_b"][0] - X0, 4), round(Y0 - nodes["balcony_slider_b"][1], 4), 0.0],
             range=None, open_sign=None, material="glass", source="work/doors_found.json (Step 1a)", notes="fixed panel (the owner confirmed panel a is the moving one)")
    return out + [a, b]


def write_yaml(entries, ents_door, low):
    import yaml
    hdr = dict(schema=1, units="metres / degrees", frame=FRAME,
               conventions=dict(kind="hinge | slide | fixed", axis="in the part's local frame (part axes = world axes, origin at pivot), Z-up", open_sign="+1/-1: a positive joint value always means opening (for every part)",
                                range="degrees for hinge, metres for slide", status="needs_review | approved", confidence="0..1, detector's own estimate"),
               parts=ents_door + entries)
    class D(yaml.SafeDumper): pass
    D.add_representer(type(None), lambda d, v: d.represent_scalar("tag:yaml.org,2002:null", "null"))
    path = ROOT / "model/articulations.yaml"; path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        f.write("# DRAFT manifest (review gate 2). Hand-edit this file only. Frame: see `frame`. Every part is status: needs_review until approved.\n")
        yaml.dump(hdr, f, Dumper=D, sort_keys=False, default_flow_style=None, width=140)


def write_log(ents, dents, low):
    from collections import Counter
    L = ["# Articulation detection log (Steps 1b + 1c)", "",
         "Generated by `tools/07_candidates.py`. Draft only: every part is `status: needs_review` until the owner approves it.", "",
         "## Method (what ran, in order)",
         "1. `tools/07_scan_islands.py`: loose parts (welded by material + position) of every static mesh -> `work/s/islands.json`.",
         "2. `tools/07_export_geom.py` + `tools/07_depth.py`: orthographic front ray casts (5 mm grid) over 24 wall-facing search windows (`tools/07_regions.json`, one or more per wall of each room, camera 0.3-3 m in front of the wall).",
         "3. `tools/07_detect.py`: a front is a cell of continuous depth (neighbours within 1.8 mm); grooves between panels split cells. A cell is a candidate if it is panel-sized (0.10-1.45 m x 0.10-2.55 m), >= 80 % filled once nested inner panels/handles are counted, and flat (5-95 percentile depth spread <= 12 mm). Cells holding two or more other cells (carcass, wall) are dropped; inner panels of a bigger cell are merged into it. Cells are grown up to 4.5 cm to their groove-bounded outline. Handles are nearer small blobs inside the cell.",
         "4. `tools/07_candidates.py`: thin vertical panel islands (1-5 cm thick, visible from a window) give exact outlines for separate-mesh fronts and are preferred over depth cells (IoU > 0.4). Fronts are kept only if their source mesh is cabinetry (list `CABINET_OBJS`), and only with evidence: 1-3 handles on the front, or a separate-mesh panel, or an adjacent coplanar front that has one. Handles = small loose parts standing 0-9 cm proud of the front inside its outline (fallback: depth blobs).",
         "5. Classification: drawer = wide low front (h <= 0.30 m, or w/h >= 1.3 and h <= 0.55 and below 1.15 m); flap = wide upper front; otherwise a side-hinged door. Hinge side = the edge away from the handle (handle must be > 18 % of the width off centre); for a door pair with two handles near the centre the front is split at the middle (no groove exists) and the outer edges hinge; a front with no handle but a coplanar neighbour hinges on the outer edge of the pair.",
         "6. Confidence: 0.35 base, +0.25 handle, +0.15 separate mesh, +0.05 full fill, +0.10/+0.15 pair split or outer-edge hint, -0.20 hinge side unknown, -0.10 off-centre drawer handle or flap. Fronts below **0.40** are not written (listed below).",
         "", f"Counts: {STATS.get('all')} fronts before filtering; {STATS.get('cabinet_objects')} on cabinetry meshes; {len(ents)} in the manifest; {len(low)} below the 0.40 confidence floor.",
         "", "## Manifest summary", "", "| room (provisional tag) | hinged doors | drawers | flaps | needs hinge side |", "|---|---|---|---|---|"]
    rooms = sorted({e["room"] for e in ents})
    for rm in rooms:
        E = [e for e in ents if e["room"] == rm]
        L.append(f"| {rm} | {sum(1 for e in E if e['kind']=='hinge' and e.get('axis'))} | {sum(1 for e in E if e['kind']=='slide')} | {sum(1 for e in E if e['kind']=='hinge' and not e.get('axis'))} | {sum(1 for e in E if e['kind']=='hinge' and e.get('axis') and e.get('pivot') is None)} |")
    L += ["", "## House doors and balcony (Step 1b)", "", "| part | kind | width m | open_sign | hinge | swing |", "|---|---|---|---|---|---|"]
    for e in dents:
        w = (e.get("size_wh_m") or [None])[0]
        L.append(f"| {e['name']} | {e['kind']} | {w if w else ''} | {e['open_sign']} | {e.get('hinge', {}).get('status', '')} | {e.get('swing', {}).get('status', '')} |")
    L += ["", "## Dropped below the confidence floor", ""] + [f"- {r['room']} {r['kind']} {r['w']:.2f} x {r['h']:.2f} m at y {r['y0']:.2f} (window {r['region']}, conf {r['conf']}): {'; '.join(r['notes'])}" for r in low]
    L += ["", "## Known limits (check these on the review sheet)",
          "- Outlines of fused fronts (no separate mesh) are good to about +-3 cm; the exact cut planes come with the mesh surgery after approval.",
          "- Wardrobe and cabinet door pairs with no groove are split at the middle between two handles; real door widths may differ.",
          "- Drawer slide range assumes 0.45 m deep (0.8 x 0.45 = 0.36 m); the real depth is measured at the collision step.",
          "- Glass-front kitchen uppers: whether the 'glass' panels are doors or open shelves is not provable from the mesh; hinge side unknown (marked ?).",
          "- Windows (sliders), door frames, the sports wall, beds and chairs are not cabinet fronts and are excluded by the mesh whitelist.",
          "- Fridge (`Apartment_98`): the upper door is a separate mesh and is in the manifest; the freezer drawer front below it was found but fell under the 0.40 floor (see the dropped list), so it needs the owner's call. No oven, dishwasher or washing-machine fronts were found as separate meshes.",
          "- Search windows only cover wall-facing fronts reachable from the room side; fronts hidden behind furniture (e.g. back sides of freestanding units) are not seen.",
          "- Room tags are provisional positional labels; the owner supplies the real names (the room with a toilet and vanity is tagged `mid_east`)."]
    (ROOT / "docs/articulation_log.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ents, low = main(); dents = door_entries(); write_yaml(ents, dents, low); write_log(ents, dents, low); print(len(ents), "fronts;", len(low), "dropped (confidence < 0.4)")
    from collections import Counter
    print(Counter((e["room"], e["kind"]) for e in ents))
