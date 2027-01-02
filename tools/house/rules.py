"""The rules of docs/house/STANDARD.md, each as a check that returns findings. Read by check.py; the access report is in access.py."""
from __future__ import annotations

import collections, dataclasses, json, re

import mujoco
import numpy as np

from ground import CLEAR, DROP, FLOOR_TOL, OUTLINE_TOL, RES, WALL, Ground, Scene, in_polygon, opened, patches, to_line
from package import House, ROOT, Surface, rot
from schema import errors

ERROR, WARNING, NOTE = "error", "warning", "note"
TOUCH, SWEEP, STEPS = 0.001, 0.002, 60          # m a closed part may overlap, a moving one, and poses over its range
SEE_MUST, SEE_SHOULD, SEE_NONE = 0.05, 0.02, 0.15
BY_EYE = ["C5: whether a gap in the walls or furniture is also in the real house", "F2: whether the known size is right", "O1: whether a chair or small table is hidden in the static shapes", "R2: whether source and licence are true",
          "D8: whether a swing marked approved is the real one", "C2: whether thin things without collision are really cloth, cable or leaves"]


@dataclasses.dataclass
class Finding:
    rule: str
    level: str
    what: str                         # the object
    message: str
    fix: str
    at: list | None = None            # x, y, z in the house frame
    more_at: list = dataclasses.field(default_factory=list)      # further places of the same fault


# ---- the text files ------------------------------------------------------------------------------------------------------------------------------
FIELD = [(r"^visibility", "R3"), (r"^sources", "R2"), (r"^rooms", "R1"), (r"^frame\.scale_check|^units", "F2"), (r"^frame", "F3"), (r"^start", "F4"), (r"^storeys", "S1"), (r"^level_changes", "S4"), (r"^drops", "S5"), (r"^landings", "T5"),
         (r"^stairs\S*\.treads", "T6"), (r"^stairs\S*\.(going_m|width_m|outline|up_dir)", "T3"), (r"^stairs\S*\.(steps|rise_m)", "T2"), (r"^stairs", "T1"), (r"^surfaces", "A1"), (r"^furniture", "O1"), (r"^objects", "O2"),
         (r"^parts\S*\.(pivot|axis|open_sign|range|initial_value)", "D3"), (r"^parts\S*\.(mass|damping|frictionloss|defaults)", "D6"), (r"^parts\S*\.kind", "D2"), (r"^parts\S*\.swing", "D8"), (r"^parts\S*\.passage", "D5"), (r"^parts\S*\.(size_wh_m|thickness_m)", "D7")]
FIX = dict(D3="Give the hinge line: `pivot` (a point on it), `axis`, `open_sign`, `range` and `initial_value`. If it is not known, set `kind: fixed` and ask the owner.", D6="Fill it in; table of defaults in STANDARD.md section 6, and list it in `defaults`.",
           R3="Ask the owner whether the house is `public` or `private`.", R2="Say where it comes from and under which licence. `unknown` is only allowed with `visibility: private`.", F2="Measure one thing of known size, for example the leaf of a door.")


def text(h: House, schemas=ROOT / "docs/house") -> list[Finding]:
    out = []
    for doc, v in (("house", h.y), ("collision", h.c)):
        for at, msg in errors(v, json.load(open(schemas / f"{doc}.schema.json", encoding="utf-8"))):
            m = re.match(r"field '(\w+)' is missing", msg); full = f"{at}.{m[1]}" if m and at else m[1] if m else at
            rule = "C1" if doc == "collision" else next((r for p, r in FIELD if re.search(p, full)), "P1")
            if "unknown field" in msg or m and m[1] in ("name",): rule = "P1"
            if doc == "house" and at.startswith("frame") and m and m[1] == "scale_check": rule = "F2"
            out.append(Finding(rule, ERROR, at or f"{doc} file", msg, FIX.get(rule, f"See docs/house/{doc}.schema.json and rule {rule} in STANDARD.md.")))
    return out


def names(h: House) -> list[Finding]:
    y, out = h.y, []; F = lambda *a: out.append(Finding(*a)); kinds = ("storeys", "rooms", "level_changes", "drops", "stairs", "landings", "parts", "furniture", "objects")
    seen = collections.Counter(e["name"] for k in kinds for e in y.get(k, [])); shapes = collections.Counter(s["name"] for s in h.c["shapes"] if "name" in s)
    for n, c in list(seen.items()) + list(shapes.items()):
        if c > 1: F("P3", ERROR, n, f"the name is used {c} times", "Give each thing its own name.")
    st = {s["name"]: s for s in y["storeys"]}; ends = {**{n: s["floor_z"] for n, s in st.items()}, **{l["name"]: l["z"] for l in y.get("landings", [])}}
    for k in kinds:
        for e in y.get(k, []):
            if "storey" in e and e["storey"] not in st: F("S1", ERROR, e["name"], f"names the storey '{e['storey']}', which does not exist", f"Use one of: {', '.join(st)}.")
    if y["start"]["storey"] not in st: F("F4", ERROR, "start", f"names the storey '{y['start']['storey']}', which does not exist", f"Use one of: {', '.join(st)}.")
    elif abs(st[y["start"]["storey"]]["floor_z"]) > 1e-6: F("F1", ERROR, "start", f"the floor of the start storey is at z = {st[y['start']['storey']]['floor_z']}, not 0", "Move the whole house so that this floor is z = 0.")
    for f in y["stairs"]:
        for k in ("from", "to"):
            if f[k] not in ends and f[k] != "outside": F("T1", ERROR, f["name"], f"`{k}` names '{f[k]}', which is neither a storey nor a landing", "Name a storey, a landing, or `outside`.")
        if f["from"] in ends and f["to"] in ends:
            d = ends[f["to"]] - ends[f["from"]]; s = f["steps"] * f["rise_m"]
            if d <= 0: F("T1", ERROR, f["name"], f"`from` is not lower than `to` ({d:.2f} m)", "`from` is the lower end.")
            elif abs(d - s) > 0.01: F("T2", ERROR, f["name"], f"{f['steps']} rises of {f['rise_m']} m make {s:.3f} m, but the two ends are {d:.3f} m apart", "`steps` counts the rises, including the last one onto the upper floor.")
    owners = {s["owner"] for s in h.c["shapes"]} - {"static"}; mine = {e["name"]: k for k in ("parts", "furniture", "objects") for e in y.get(k, [])}
    for o in sorted(owners - set(mine)): F("P4", ERROR, o, "owns collision shapes but is not described in house.yaml", "Add it to `parts`, `furniture` or `objects`, or use owner `static`.")
    for n, k in mine.items():
        if n not in owners: F("P4", ERROR, n, f"is in `{k}` but has no collision shape", f"Give it its own shapes with owner `{n}`.")
    parts = {p["name"] for p in y["parts"]}
    for p in y["parts"]:
        if p["kind"] != "fixed":
            if not p["range"][0] - 1e-6 <= p["initial_value"] <= p["range"][1] + 1e-6: F("D3", ERROR, p["name"], f"starts at {p['initial_value']}, outside its range {p['range']}", "Correct `initial_value` or `range`.")
            if abs(np.linalg.norm(p["axis"]) - 1) > 0.01: F("D3", ERROR, p["name"], f"`axis` {p['axis']} is not of length 1", "Divide it by its length.")
            if p.get("passage") and p["kind"] == "hinge" and abs(p["axis"][2]) < 0.99: F("D3", ERROR, p["name"], "is a door one walks through, but its hinge line is not upright", "Check `axis`; upright is [0, 0, 1].")
        if "parent" in p: F("D1", WARNING if p["parent"] in parts else ERROR, p["name"], f"hangs on '{p['parent']}'" + ("; the code cannot move folding doors yet" if p["parent"] in parts else ", which does not exist"), "Name an existing part." if p["parent"] not in parts else "Nothing to do now; it is treated as a door of its own.")
        if (p.get("swing") or {}).get("status") == "needs_review": F("D8", WARNING, p["name"], "its swing has not been confirmed", "Ask the owner which way it opens; do not guess.")
    for c in y["frame"]["scale_check"]:
        if abs(c["measured_m"] / c["expected_m"] - 1) > 0.05: F("F2", ERROR, c["what"], f"measures {c['measured_m']:g} m, expected {c['expected_m']:g} m ({c['measured_m'] / c['expected_m']:.3g} times)", "The model is not in metres or not to scale: scale the whole house by the inverse.")
    X = np.array([[0.0]])
    for k in ("storeys", "rooms", "level_changes", "stairs", "landings"):
        for e in y.get(k, []):
            for P in [e["outline"]] + e.get("holes", []):
                if crosses(P): F("S1" if k == "storeys" else "R1" if k == "rooms" else "S4" if k == "level_changes" else "T3", ERROR, e["name"], "its outline crosses itself or has no area", "List the corners in order, once round.")
    for r in y["rooms"]:
        if r["storey"] in st:
            P = np.asarray(r["outline"], float); Q = np.asarray(st[r["storey"]]["outline"], float); bad = ~in_polygon(Q, P[:, 0], P[:, 1]) & (to_line(Q, P[:, 0], P[:, 1]) > OUTLINE_TOL + 1e-9)
            if bad.any(): F("R1", ERROR, r["name"], f"reaches outside the outline of storey '{r['storey']}' at {P[bad][0].tolist()}", "Correct one of the two outlines.")
    return out


def crosses(P) -> bool:
    P = np.asarray(P, float); n = len(P); c = lambda a, b, p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); A = 0.5 * abs(sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n)))
    if A < 1e-4: return True
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1: continue
            a, b, p, q = P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]
            if c(a, b, p) * c(a, b, q) < 0 and c(p, q, a) * c(p, q, b) < 0: return True
    return False


# ---- the visible model ---------------------------------------------------------------------------------------------------------------------------
def visual_file(h: House) -> list[Finding]:
    """Before the geometry is read: a fault here means it cannot be."""
    f = h.path / "visual.glb"; F = lambda m, x: [Finding("P2", ERROR, "visual.glb", m, x)]
    if not f.exists(): return F("is missing", "Export the house as one binary glTF file.")
    b = f.read_bytes()
    if b[:4] != b"glTF": return F("is not a binary glTF file", "Export as GLB, not as .gltf or another format.")
    j = json.loads(b[20:20 + int.from_bytes(b[12:16], "little")]); need = [e for e in j.get("extensionsRequired", []) if "compression" in e or "draco" in e]
    if need: return F(f"is compressed ({', '.join(need)}), which the checker cannot read", "Decompress it first: tools/decode_glb.cjs for meshopt.")
    ext = [x.get("name", x["uri"]) for k in ("images", "buffers") for x in j.get(k, []) if "uri" in x and not x["uri"].startswith("data:")]
    if ext: return F(f"needs other files: {', '.join(ext[:5])}", "Pack the textures into the file.")
    return []


def see_through(t: dict) -> bool:
    return t.get("alphaMode") == "BLEND" and t.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3] < 0.5


def materials(h: House) -> list[Finding]:
    out = []; F = lambda *a: out.append(Finding(*a)); M = {t.get("name", f"material {i}"): t for i, t in enumerate(h.materials)}; glass, mirror = h.y["surfaces"]["glass"], h.y["surfaces"].get("mirror", []); used = {s.material for v in h.nodes.values() for s in v}
    for n, t in M.items():
        if n not in used: continue
        a = t.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3]; trans = t.get("extensions", {}).get("KHR_materials_transmission", {}).get("transmissionFactor", 0) > 0.5
        if n in glass and not see_through(t): F("A1", ERROR, n, f"is listed as glass, but the visible material is not see-through (alphaMode {t.get('alphaMode', 'OPAQUE')}, alpha {a:g})", "Set `alphaMode: BLEND` and an alpha below 0.5, or take it off the list.")
        elif n not in glass and (see_through(t) or trans): F("A1", ERROR, n, f"is see-through (alpha {a:g}) but not listed in `surfaces.glass`", "Add it to `surfaces.glass`: the depth camera does not see glass. If it is not glass, make it opaque.")
        elif n not in glass + mirror and (t.get("alphaMode") == "BLEND" or re.search(r"glass|mirror", n, re.I)): F("A1", WARNING, n, f"could be glass or a mirror ({'blended, alpha ' + format(a, 'g') if t.get('alphaMode') == 'BLEND' else 'by its name'}), but is not listed", "Look at it: list it in `surfaces`, or make it opaque.")
    for n in glass + mirror:
        if n not in M: F("A1", ERROR, n, "is listed in `surfaces`, but visual.glb has no such material", f"Use the name in the file. It has {len(M)}, for example: {', '.join(list(M)[:5])}.")
    plain = [(n, round(a, 1), None if d is None else round(d)) for n, (a, d) in texture(h).items() if a >= 4 and n not in glass + mirror and (d is None or d < 500)]
    for n, a, d in sorted(plain, key=lambda x: -x[1]): F("A3", WARNING, n, f"covers {a} m2 " + ("without a texture" if d is None else f"with only {d} pixels per metre"), "Give it a fine natural texture, about 1000 pixels per metre.")
    return out


def texture(h: House) -> dict:
    """{material: (m2, pixels per metre of its colour texture or None)}"""
    import io
    from PIL import Image
    g = h.glb; A, U = collections.Counter(), collections.Counter(); size = {}
    for i, _, W in g.mesh_nodes():
        for p in g.primitives(i):
            if p["material"] is None: continue
            t = g.materials[p["material"]]; n = t.get("name", f"material {p['material']}"); T = (p["pos"] @ W[:3, :3].T)[p["idx"]]; A[n] += float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2); tx = t.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if tx is None or p.get(f"uv{tx.get('texCoord', 0)}") is None: continue
            k = g.texture_image(tx["index"])
            if k not in size: size[k] = np.prod(Image.open(io.BytesIO(g.image_bytes(k)[0])).size, dtype=float)
            q = p[f"uv{tx.get('texCoord', 0)}"][p["idx"]]; s = tx.get("extensions", {}).get("KHR_texture_transform", {}).get("scale", [1, 1]); e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; U[n] += float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2 * size[k] * abs(s[0] * s[1]))
    return {n: (a, float(np.sqrt(U[n] / a)) if U[n] > 0 and a > 0 else None) for n, a in A.items()}


def nodes(h: House) -> list[Finding]:
    return [Finding("P4", ERROR, e["name"], f"is in `{k}` but visual.glb has no node of that name with something visible below it", f"Name its node `{e['name']}` and put all that moves with it below.") for k in ("parts", "furniture", "objects") for e in h.y.get(k, []) if e["name"] not in h.nodes]


# ---- size and place ------------------------------------------------------------------------------------------------------------------------------
def scale(h: House) -> list[Finding]:
    """The size of the shapes themselves, whatever scale_check says. After a finding here no other measure means anything."""
    V = np.concatenate([s.V for s in h.shapes]); G = np.concatenate([s.V for v in h.nodes.values() for s in v]); out = []
    for p in h.y["parts"]:
        if p.get("passage"):
            Q = np.concatenate([s.V for s in h.shapes if s.owner == p["name"]]); k = np.ptp(Q[:, 2])
            if not 1.7 <= k <= 3.2: out.append(Finding("F2", ERROR, p["name"], f"this door is {k:.3g} m high; doors are about 2.0 to 2.1 m", "The model is not in metres, or lies on its side: scale or turn the whole house."))
    a, b = np.ptp(V, 0), np.ptp(G, 0)
    if not out and not 2 < a[:2].max() < 200: out.append(Finding("F2", ERROR, "house", f"the collision shapes measure {a[0]:.3g} x {a[1]:.3g} x {a[2]:.3g} m", "The model is not in metres: scale the whole house."))
    if not out and (b.max() / a.max() > 5 or a.max() / b.max() > 5): out.append(Finding("F2", ERROR, "visual.glb", f"is {b.max():.3g} m large, the collision shapes {a.max():.3g} m: different units", "Export visual.glb in metres."))
    return out


def frames(h: House) -> list[Finding]:
    """Whether visual.glb lies where the collision is: at the right place, and not mirrored or turned."""
    V = np.concatenate([s.V for s in h.shapes if s.role != "floor"] or [s.V for s in h.shapes]); s = Scene([(s.i, s.V, s.F) for s in h.shapes]); G = np.concatenate([q.V[q.F].mean(1) for v in h.nodes.values() for q in v]); G = G[(G[:, 2] > 0.1) & (G[:, 2] < 1.8)]
    if len(G) < 20: return []
    G = G[np.random.default_rng(0).permutation(len(G))[:20000]].astype(np.float32); far = lambda P: float(np.median(np.minimum(s.s.compute_distance(P.astype(np.float32)).numpy(), 1))); now = far(G); lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2
    if now < 0.1: return []
    tries = {"moved": G + np.r_[(c - (G.min(0) + G.max(0)) / 2)[:2], 0], "mirrored in Y": np.c_[G[:, 0], 2 * c[1] - G[:, 1], G[:, 2]], "mirrored in X": np.c_[2 * c[0] - G[:, 0], G[:, 1:]]}; best = min(tries, key=lambda k: far(tries[k]))
    return [Finding("F3", ERROR, "visual.glb", f"half of what one sees is more than {100 * now:.0f} cm from any collision shape" + (f"; it looks {best}" if far(tries[best]) < now / 3 else ""), "Check `frame.origin_gltf_xz`: X = x - X0, Y = Y0 - z, Z = y.")]


# ---- floor, drops, stairs ------------------------------------------------------------------------------------------------------------------------
def visible(h: House) -> tuple[Scene, list]:
    S = [(n, s) for n, v in h.nodes.items() for s in v]; return Scene([(k, s.V, s.F) for k, (_, s) in enumerate(S)], solid=False), S


def ground(h: House, g: Ground, vis: Scene) -> list[Finding]:
    out = []; a = RES ** 2; n = g.st["name"]; F = lambda *q: out.append(Finding(*q)); gone = g.missing()
    for p in patches(gone, 0.02): F("S2", ERROR, n, f"{p.sum() * a:.2f} m2 of floor are missing in the collision shapes", "Add floor there. If the floor is really open, list it in `holes` of the storey and mark its edge in `drops`.", g.place(p))
    hole = g.holes & np.logical_and.reduce([to_line(q, g.X, g.Y) > OUTLINE_TOL for q in g.st.get("holes", [])] or [np.ones_like(g.holes)])
    for p in patches(opened(hole & ~g.stairs & ~g.solid & (np.abs(g.H - g.z) < 0.1), 0.05), 0.05): F("S2", ERROR, n, f"{p.sum() * a:.2f} m2 of floor inside a hole of the storey", "Take the floor away there, or the hole out of `holes`.", g.place(p))
    beyond = ~g.inside & (to_line(g.st["outline"], g.X, g.Y) > 0.30) & (np.abs(g.H - g.z) < 0.1) & np.isin(g.top, list(g.can_be_floor)); lots = patches(opened(beyond, 0.10), 0.1)
    if lots: F("S2", ERROR, n, f"{sum(p.sum() for p in lots) * a:.1f} m2 of floor more than 30 cm outside the outline, in {len(lots)} place(s): there is no floor in the real house, and an edge beside it is not noticed as a drop", "Cut the floor shapes off at the outline, or correct the outline.", g.place(lots[0]))
    dev = np.where(np.isfinite(g.H), g.H, g.want) - g.want
    for p in patches(opened(g.stand & g.level & ~g.loose & ~g.stairs & ~g.landing & ~g.named & (np.abs(dev) > FLOOR_TOL + 5e-4) & (dev > -DROP), 0.05), 0.02):
        F("S2", ERROR, n, f"the floor is {1e3 * float(np.median(dev[p])):+.0f} mm off the height house.yaml gives, on {p.sum() * a:.2f} m2", "Correct the shape or the height, or describe it as a `level_change`.", g.place(p))
    for c in g.mine("level_changes"):
        if c["kind"] == "ramp": continue
        I = in_polygon(c["outline"], g.X, g.Y); k = to_line(c["outline"], g.X, g.Y); q = I & g.floor & g.roomy & (k >= min(OUTLINE_TOL, 0.5 * float(k[I].max(initial=0))))       # its middle: outlines are true to 5 cm
        if not q.any(): F("S4", WARNING, c["name"], "no floor one can stand on was found within its outline", "Check the outline."); continue
        if c["kind"] in ("sill", "threshold"):                             # they have a profile: the highest point counts
            top = float(g.H[q].max()) - g.z
            if abs(top - c["height_m"]) > FLOOR_TOL + 5e-4: F("S2", ERROR, c["name"], f"its highest point is {1e3 * top:.0f} mm above the storey, `height_m` says {1e3 * c['height_m']:.0f} mm", "Correct the shape or `height_m`.", g.place(q))
            continue
        for p in patches(q & (np.abs(g.H - g.z - c["height_m"]) > FLOOR_TOL + 5e-4), 0.25 * q.sum() * a): F("S2", ERROR, c["name"], f"its floor is {1e3 * float(np.median(g.H[p]) - g.z):.0f} mm above the storey, `height_m` says {1e3 * c['height_m']:.0f} mm", "Correct the shape or `height_m`.", g.place(p))
    t, _, _ = vis.cast(np.stack([g.X.ravel(), g.Y.ravel(), np.full(g.X.size, g.z + 0.3)], 1), [0, 0, -1]); seen = (g.z + 0.3 - t).reshape(g.X.shape); d = np.where(np.isfinite(g.H), seen - np.where(np.isfinite(g.H), g.H, 0), 0); at = g.stand & g.level & ~g.stairs
    for p in patches(opened(at & (d < -0.05), 0.10), 0.05): F("C4", ERROR, n, f"{p.sum() * a:.2f} m2 of floor are solid but nothing is to be seen there", "Add the visible floor, or take the shape away.", g.place(p))
    for p in patches(opened(at & (np.abs(d) > FLOOR_TOL + 5e-4) & (d >= -0.05), 0.05), 0.05): F("S2", ERROR, n, f"the visible floor is {1e3 * float(np.median(d[p])):+.0f} mm off the solid floor, on {p.sum() * a:.2f} m2", "Make both the same height.", g.place(p))
    for p in patches(opened(g.stand & ~g.level & ~g.stairs, 0.15), 0.25): F("C7", WARNING, n, f"something flat, {1e2 * float(np.median(g.H[p]) - g.z):.0f} cm high and {p.sum() * a:.2f} m2 large: furniture or a raised floor?", "Give its shapes `role: furniture`, or `role: floor` and a `level_change`.", g.place(p))
    E, D, B = g.edges(gone); M, L = g.marked()
    for p in patches(distance(E & ~M, 0.06), 0.001):
        q = p & E & ~M
        if q.sum() < 4: continue
        dep = float(np.median(D[q])); bar = float(np.median(B[q])); deep = "nothing below" if dep > 1e6 else f"{100 * dep:.0f} cm deep"
        F("S3", ERROR, n, f"an edge of about {q.sum() * RES:.1f} m that one could fall down ({deep}{', with a barrier ' + format(bar, '.1f') + ' m high' if bar > 0 else ''}) is not marked", "Mark it in `drops` with its line, depth and guard; if stairs are there, describe the flight; a low step is a `level_change`.", g.place(q))
    for d, near in L:
        q = near & E; got = B[q]
        if not q.any() and any(to_line(l["outline"], *np.asarray(d["line"], float).mean(0)[:, None])[0] < 0.10 for l in h.y.get("landings", [])): continue      # the edge of a landing: this map is at the height of the storey
        if not q.any(): F("S5", WARNING, d["name"], "no edge was found along this line", "Check the line and the storey, or whether a floor shape covers the drop."); continue
        dep = float(np.median(D[q])); bar = float(np.median(got))
        if d["guard"] != "none" and bar < 0.3: F("S5", ERROR, d["name"], f"says it is guarded by a {d['guard']}, but there is nothing solid beside the edge", "Add the collision of the guard, or set `guard: none`.", g.place(q))
        if d["guard"] == "none" and bar > 0.3: F("S5", WARNING, d["name"], f"says it is not guarded, but a barrier {bar:.1f} m high stands there", "Set `guard: railing` or `wall`.", g.place(q))
        if d["depth_m"] is not None and dep < 1e6 and abs(dep - d["depth_m"]) > 0.05: F("S5", ERROR, d["name"], f"is {dep:.2f} m deep in the model, but `depth_m` says {d['depth_m']}", "Correct the depth.", g.place(q))
    return out


def distance(M, r):
    from nav.costmap import distance_field
    return distance_field(M, RES, r + RES) <= r if M.any() else M


def stairs(h: House) -> list[Finding]:
    out = []; F = lambda *a: out.append(Finding(*a)); y = h.y; z0 = {**{s["name"]: s["floor_z"] for s in y["storeys"]}, **{l["name"]: l["z"] for l in y.get("landings", [])}}; by = {s.name: s for s in h.shapes}; sc = Scene([(s.i, s.V, s.F) for s in h.shapes if s.owner == "static"])
    for f in y["stairs"]:
        n = f["name"]; k = f["steps"] - 1; low = z0.get(f["from"], z0.get(f["to"], 0) - f["steps"] * f["rise_m"]); tread = f.get("treads"); miss = [i for i in range(1, k + 1) if f"{n}_step_{i}" not in by]
        if miss: F("T4", ERROR, n, f"{len(miss)} of its {k} treads have no collision shape of their own (first: {n}_step_{miss[0]})", f"One shape per tread, named {n}_step_1 to {n}_step_{k}. No ramp.")
        if tread is not None and len(tread) != k: F("T6", ERROR, n, f"`treads` lists {len(tread)}, but {f['steps']} rises have {k} treads", "List every tread once.")
        for i in range(1, k + 1):
            s = by.get(f"{n}_step_{i}")
            if s is None: continue
            want = tread[i - 1]["z"] if tread and len(tread) == k else low + i * f["rise_m"]; top = float(s.V[:, 2].max()); P = s.V[:, :2]; o = f["outline"]
            if abs(top - want) > FLOOR_TOL + 1e-6: F("T4", ERROR, s.name, f"its top is at {top:.3f} m, it should be at {want:.3f} m", "Correct the shape, or `rise_m`.", [round(float(v), 2) for v in s.V.mean(0)])
            if (~in_polygon(o, P[:, 0], P[:, 1]) & (to_line(o, P[:, 0], P[:, 1]) > OUTLINE_TOL + 1e-6)).any(): F("T3", ERROR, s.name, f"reaches outside the outline of {n}", "Correct the outline or the shape.", [round(float(v), 2) for v in s.V.mean(0)])
        if f["kind"] == "straight":
            u = np.array(f["up_dir"], float); u /= max(np.linalg.norm(u), 1e-9); P = np.asarray(f["outline"], float); L, W = np.ptp(P @ u), np.ptp(P @ [-u[1], u[0]])
            if abs(L - k * f["going_m"]) > 0.05 + 1e-6 and abs(L - f["steps"] * f["going_m"]) > 0.05 + 1e-6: F("T3", ERROR, n, f"its outline is {L:.2f} m long, but {k} treads of {f['going_m']} m make {k * f['going_m']:.2f} m", "Correct `going_m`, `steps` or the outline.")
            if abs(W - f["width_m"]) > 0.05 + 1e-6: F("T3", ERROR, n, f"its outline is {W:.2f} m wide, `width_m` says {f['width_m']}", "Correct one of the two.")
            a, b = by.get(f"{n}_step_1"), by.get(f"{n}_step_{k}")
            if a and b and k > 1 and (b.V.mean(0) - a.V.mean(0))[:2] @ u < 0: F("T3", ERROR, n, "`up_dir` points down the stairs", "Turn it round.")
    for l in y.get("landings", []):
        P = np.asarray(l["outline"], float); c = P.mean(0); q = c + (P - c) * 0.8; t, _, _ = sc.cast(np.c_[q, np.full(len(q), l["z"] + 0.3)], [0, 0, -1])
        if (np.abs(t - 0.3) > FLOOR_TOL + 1e-6).any(): F("T5", ERROR, l["name"], f"has no floor at {l['z']} m over its whole outline", "Add its floor shape or correct z.", [*c.round(2).tolist(), l["z"]])
    return out


def start(h: House, g: Ground, r: float) -> list[Finding]:
    x, y = h.y["start"]["pos"]; iy, ix = g.cells(x, y); F = lambda m: [Finding("F4", ERROR, "start", m, "Choose a free place on level floor.", [x, y, g.z])]
    if not (g.spec.inside(iy, ix) and g.inside[iy, ix]): return F("is outside the outline of its storey")
    near = np.hypot(g.X - x, g.Y - y) <= r; b = next(iter(patches(near & (g.solid | g.covered), 0)), None)
    if not (g.floor & g.roomy)[iy, ix] or b is not None: return F(f"is not free: something stands within {100 * r:.0f} cm")
    return F("is not on level floor") if np.ptp(g.H[near]) > FLOOR_TOL or not np.isfinite(g.H[near]).all() else []


# ---- collision against what one sees -----------------------------------------------------------------------------------------------------------------
def surfaces(h: House, grounds: list[Ground], vis: Scene, S: list, stats: dict) -> list[Finding]:
    """Level rays from every place one can stand, against the visible and against the solid house; then the nearest distance from what they hit to the other."""
    out = []; F = lambda *a: out.append(Finding(*a)); sol = Scene([(s.i, s.V, s.F) for s in h.shapes]); an = np.linspace(0, 2 * np.pi, 120, endpoint=False); D = np.stack([np.cos(an), np.sin(an), 0 * an], 1); T = dict(bare=[], unseen=[]); clear = {t.get("name") for t in h.materials if see_through(t)}; thin = collections.Counter()
    for g in grounds:
        iy, ix = np.nonzero(g.stand); k = (iy % 8 == 0) & (ix % 8 == 0)
        for z in (0.10, 0.25, 0.40, 0.60, 0.80, 1.00, 1.19):
            O = np.stack([g.X[iy[k], ix[k]], g.Y[iy[k], ix[k]], np.full(k.sum(), g.z + z)], 1); O, R = np.repeat(O, len(D), 0), np.tile(D, (len(O), 1))
            for name, a, b in (("bare", vis, sol), ("unseen", sol, vis)):
                t, own, _ = a.cast(O, R); ok = t < 8; P = O[ok] + R[ok] * t[ok, None]; own, dr = own[ok], R[ok]; _, u = np.unique(np.floor(P / 0.02).astype(int), axis=0, return_index=True); P, own, dr = P[u], own[u], dr[u]
                if not len(P) or not b.n: continue
                e = b.s.compute_distance(P.astype(np.float32)).numpy().astype(float)
                if name == "bare":
                    e[b.within(P)] = 0; far = np.flatnonzero(e > SEE_MUST)
                    if len(far):                                          # C2 leaves out what is thinner than 1 cm, unless it is glass or a door
                        r = a.s.cast_rays(np.concatenate([P[far] + dr[far] * 1e-4, dr[far]], 1).astype(np.float32))["t_hit"].numpy(); q = np.array([S[o][0] == "static" and S[o][1].material not in clear for o in own[far]]) & (r < 0.01)
                        for o in own[far[q]]: thin[S[o][1].material] += 1
                        e[far[q]] = 0
                T[name].append(np.c_[P, e, own])
    for name, L in T.items():
        if not L: continue
        A = np.concatenate(L); e = A[:, 3]; stats[name] = dict(points=len(e), within_2cm=round(100 * float((e <= SEE_SHOULD + 1e-4).mean()), 1), within_5cm=round(100 * float((e <= SEE_MUST + 1e-4).mean()), 1))
        Q = A[e > SEE_MUST + 1e-4]; key = np.c_[np.floor(Q[:, :2] / 0.5), Q[:, 4] if name == "bare" else np.zeros(len(Q))]; U, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True) if len(Q) else (np.zeros((0, 3)), np.zeros(0, int), [])
        for k in np.argsort(-np.asarray(cnt)):
            q = Q[inv.ravel() == k]; c = float(np.percentile(q[:, 3], 90)); at = q[np.argmin(np.linalg.norm(q[:, :3] - q[:, :3].mean(0), axis=1)), :3].round(2).tolist()
            if len(q) < 4: continue
            if name == "bare":
                o, s = S[int(q[0, 4])]; F("C4" if c > SEE_NONE else "C2", ERROR, o if o != "static" else s.material or "visual.glb", f"is visible up to {1e3 * c:.0f} mm away from the nearest collision shape: one could walk or reach into it", "Add collision there" + (", also for glass." if s.material in clear else ". If it is cloth, a cable or leaves, make it thinner than 1 cm or list it in `notes`."), at)
            else:
                s = h.shapes[int(np.median(q[:, 4]))]; F("C4" if c > SEE_NONE else "C2", ERROR, s.name if s.owner == "static" else s.owner, f"is solid up to {1e3 * c:.0f} mm away from anything visible: the robot is stopped by nothing one can see", "Shrink or remove the shape, or add what is missing in visual.glb.", at)
        if stats[name]["within_2cm"] < 99.5: F("C3", WARNING, "house", f"{100 - stats[name]['within_2cm']:.1f}% of the {'visible surface has no collision' if name == 'bare' else 'collision surface has nothing visible'} within 2 cm", "Finer shapes give more room in narrow places. Not needed to use the house.")
    one = {}
    for f in out:                                                         # worst place first; the others of the same object go with it
        k = (f.rule, f.what, "solid" in f.message)
        if f.at is None or k not in one: one[k if f.at else id(f)] = f
        else: one[k].more_at.append(f.at)
    out[:] = list(one.values())
    if thin: F("C2", NOTE, ", ".join(n or "(no material)" for n, _ in thin.most_common(6)), "thinner than 1 cm and without collision, so left out", "Right for cloth, cables and leaves. A thin board needs collision.")
    return out


# ---- moving parts --------------------------------------------------------------------------------------------------------------------------------
def overlaps(h: House, d, tol: float) -> list:
    """[(shape, shape, depth, place)] of a pose, the deepest per pair of owners."""
    m = h.model; mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d); best = {}
    for c in d.contact[:d.ncon] if d.ncon else []:
        if c.dist < -tol:
            a, b = sorted((h.shapes[h.geom_shape[c.geom1]], h.shapes[h.geom_shape[c.geom2]]), key=lambda s: (s.owner == "static", s.owner)); k = a.owner, b.owner
            if k not in best or -c.dist > best[k][2]: best[k] = (a, b, -float(c.dist), [round(float(v), 2) for v in c.pos])
    return list(best.values())


def parts(h: House, grounds: list[Ground]) -> list[Finding]:
    out = []; F = lambda *a: out.append(Finding(*a)); m = h.model; mov = h.moving; stay = {p["name"] for p in h.y["parts"] if p["kind"] == "fixed"} | {"static"}; things = {e["name"] for k in ("furniture", "objects") for e in h.y.get(k, [])}
    skip = lambda a, b: b in h.parts.get(a, {}).get("ignore_contact_with", []) or a in h.parts.get(b, {}).get("ignore_contact_with", []); where = lambda s: s.owner if s.owner != "static" else s.name; bad = set()
    size = lambda L: (lambda V: (V.min(0), V.max(0)))(np.concatenate([s.V for s in L]))
    for a, b, dep, at in overlaps(h, h.pose(), TOUCH):
        if skip(a.owner, b.owner): continue
        if a.owner in mov or b.owner in mov:
            if a.owner not in mov: a, b = b, a
            bad.add(a.owner); F("D4", ERROR, a.owner, f"closed, it sticks {1e3 * dep:.0f} mm into {where(b)}", "Closed parts touch nothing: move the part or trim the shape beside it. Leave a gap of about 3 mm.", at)
        elif a.owner in things or b.owner in things: F("O2" if a.owner in {o["name"] for o in h.y.get("objects", [])} else "O1", WARNING, a.owner, f"stands {1e3 * dep:.0f} mm inside {where(b)}", "Move it so that it only touches what it stands on.", at)
    con, aff = m.geom_contype.copy(), m.geom_conaffinity.copy()
    for g in range(m.ngeom): m.geom_contype[g], m.geom_conaffinity[g] = (1, 2) if h.shapes[h.geom_shape[g]].owner in mov else (2, 1)      # in motion parts meet only what does not move
    first = {}
    for k in range(1, STEPS + 1):
        for side in (0, 1):
            v = {n: p["range"][side] * k / STEPS for n, p in mov.items() if p["range"][side]}
            if not v: continue
            for a, b, dep, at in overlaps(h, h.pose(v), SWEEP):
                if a.owner not in mov: a, b = b, a
                if a.owner in v and a.owner not in bad and not skip(a.owner, b.owner) and (a.owner, b.owner) not in first: first[a.owner, b.owner] = (v[a.owner], dep, b, at)
    m.geom_contype[:], m.geom_conaffinity[:] = con, aff
    for (n, o), (v, dep, b, at) in first.items():
        u = "deg" if mov[n]["kind"] == "hinge" else "m"; F("D4", ERROR if o in stay else WARNING, n, f"runs into {where(b)} at {v:.3g} {u} of its range {mov[n]['range']}", f"Shorten `range` to just below {v:.3g} {u}, or correct the shapes." if o in stay else "Loose things may be in the way; shorten nothing.", at)
    for n, p in h.parts.items():
        # measured along the leaf itself, which need not lie along x or y: `own` turns points of the house into the leaf's directions, T is its axes
        mine = [s for s in h.shapes if s.owner == n]; T = rot(h.c["shapes"][mine[0].i].get("quat", [1, 0, 0, 0])); own = lambda L: [Surface("", s.V @ T, s.F) for s in L]; lo, hi = size(own(mine)); e = hi - lo; big = np.argsort(-e)[:2]; at = (T @ (lo + hi) / 2).round(2).tolist()
        if p["kind"] == "slide" and not p.get("passage"):                  # a drawer: its front, and how deep its body is
            k = int(np.argmax(np.abs(np.asarray(p["axis"], float) @ T))); big = np.delete(np.arange(3), k)
            if n in h.nodes and (deep := e[k] - np.ptp(np.concatenate([s.V @ T for s in h.nodes[n]])[:, k])) > SEE_MUST: F("C4", ERROR, n, f"behind its front it is solid for {100 * deep:.0f} cm with nothing to be seen: pulled out, the robot runs into something invisible", "Add the visible drawer box below its node, or leave its collision out.", at)
        off = 0.0
        if n in h.nodes:
            vlo, vhi = size(own(h.nodes[n])); off = np.maximum(np.abs(vlo - lo), np.abs(vhi - hi))[big].max()
            if off > SEE_SHOULD: F("D7", ERROR if off > SEE_MUST else WARNING, n, f"its collision leaf and its visible leaf differ by {100 * off:.0f} cm in width or height", "Give the collision the size of the leaf.", at)
        if p["kind"] == "fixed": continue
        w = [v for v in p.get("size_wh_m", []) if v]
        if len(w) == 2 and off <= SEE_SHOULD and (d := np.abs(np.sort(w) - np.sort(e[big])).max()) > SEE_SHOULD: F("D7", ERROR if d > SEE_MUST else WARNING, n, f"`size_wh_m` says {w[0]:g} x {w[1]:g} m, its shapes are {100 * d:.0f} cm different", "Correct the one that is wrong.")
        P = np.array(p["pivot"], float) @ T; ax = np.array(p["axis"], float) @ T; q = np.clip(P, lo, hi) - P; dist = float(np.linalg.norm(q - (q @ ax) * ax)) if p["kind"] == "hinge" else float(np.linalg.norm(q))
        if p["kind"] == "hinge":
            t = np.linspace(-3, 3, 601)[:, None] * ax + P; dist = float(np.linalg.norm(np.maximum(np.maximum(lo - t, t - hi), 0), axis=1).min())
        if dist > 0.06: F("D3", ERROR, n, f"its {'hinge line' if p['kind'] == 'hinge' else 'pivot'} is {100 * dist:.0f} cm away from the part", "Put `pivot` on the hinge line, at the edge of the leaf." if p["kind"] == "hinge" else "Put `pivot` in the middle of the part.", np.round(p["pivot"], 2).tolist())
        if p.get("handle_site") is None and p.get("handle_count", 1): F("D9", WARNING, n, "`handle_site` is not given", "Give the middle of the handle, or `handle_count: 0`.")
        up = abs(ax[2]) > 0.99 if p["kind"] == "hinge" else False; wide = int(np.argmax(e[:2])); g = next((g for g in grounds if abs(lo[2] - g.z) < 0.10), None)
        if g and up and e[2] > 1.8 and e[wide] > 0.6 or p.get("passage"):
            c = T @ (lo + hi) / 2; nrm = T[:, 1 - wide]; along = T[:2, wide]
            if not p.get("passage") and g is not None:
                ok = [g.spec.inside(*g.cells(*(c + s * 0.4 * nrm)[:2])) and bool(g.stand[g.cells(*(c + s * 0.4 * nrm)[:2])]) for s in (1, -1)]
                if all(ok): F("D5", WARNING, n, "looks like a door one can walk through (floor on both sides), but has no `passage: true`", "Set `passage: true`, or `false` if it is none.", c.round(2).tolist())
            elif p["kind"] == "hinge" and n not in bad:
                O = np.array([[*(c[:2] + s * (e[wide] / 2 - 0.01) * along), c[2]] for s in (1, -1)]); near = Scene([(s.i, s.V, s.F) for s in h.shapes if s.owner != n and (s.owner in stay or h.parts.get(s.owner, {}).get("passage"))]); t = np.array([near.cast(O[i:i + 1], [*(s * along), 0])[0][0] for i, s in enumerate((1, -1))]) - 0.01
                if t.max() > 0.06: F("D4", WARNING, n, f"closed, it leaves a gap of {'more than 1 m' if t.max() > 1 else format(100 * t.max(), '.0f') + ' cm'} between leaf and wall or frame", "Correct the width of the leaf, or give the frame its collision.", c.round(2).tolist())
    for o in h.y.get("objects", []):
        L = [s for s in h.shapes if s.owner == o["name"]]
        if not L: continue
        lo, hi = size(L); c = np.array([[*((lo + hi) / 2)[:2], lo[2] + 0.005]]); t = Scene([(s.i, s.V, s.F) for s in h.shapes if s.owner != o["name"]]).cast(c, [0, 0, -1])[0][0]
        if t > 0.03: F("O2", WARNING, o["name"], f"hangs {'in the air' if t > 5 else format(100 * t, '.0f') + ' cm above what is below it'}", "Set `pos` so that it rests on something.", c[0].round(2).tolist())
        if (d := np.abs(np.sort(o["size_m"]) - np.sort(hi - lo)).max()) > 0.02: F("O2", WARNING, o["name"], f"`size_m` and its shapes differ by {100 * d:.0f} cm", "Correct the one that is wrong.")
    return out


def amounts(h: House) -> list[Finding]:
    n = len(h.shapes); out = []; s = sum(1 for s in h.shapes if s.owner == "static" and not s.role); t = sum(1 for s in h.shapes if s.owner == "static")
    if n > 5000: out.append(Finding("C6", WARNING, "collision.json", f"{n} shapes; 5000 is the recommended limit, more makes the simulation slow", "Merge boxes that lie side by side."))
    if s: out.append(Finding("C7", WARNING, "collision.json", f"{s} of {t} static shapes have no `role`", "Say what they are: floor, wall, ceiling, step, furniture, other."))
    return out


def level(h: House, F: list[Finding]) -> tuple[int, list[str]]:
    """The highest level whose needs are met, and what the next one lacks."""
    if any(f.level == ERROR for f in F): return 0, ["the errors above"]
    if "furniture" not in h.y: return 1, ["O1: a `furniture` list (empty if there really is none)"]
    miss = []; mov = h.moving.values()
    if not any(not p.get("passage") for p in mov): miss.append("cupboards and drawers as parts")
    if any(f.rule == "O2" for f in F) or not h.y.get("objects"): miss.append("O2: objects, resting on something")
    if k := sum(p.get("handle_site") is None and p.get("handle_count", 1) != 0 for p in mov): miss.append(f"D9: the handles of {k} parts")
    if k := sum(p.get("latch") is None for p in mov): miss.append(f"D10: `latch` of {k} parts")
    if k := sum("mass" in p.get("defaults", []) for p in mov): miss.append(f"D6: the real mass of {k} parts")
    return (2, miss) if miss else (3, [])
