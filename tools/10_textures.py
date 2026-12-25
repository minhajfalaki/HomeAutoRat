"""Step 10: model/materials.yaml -> tileable textures + a per-material plan for tools/10b_apply_textures.cjs.

    py -3.12 tools/10_textures.py [work/apartment_articulated.glb]
        -> work/tex/out/*.png, work/tex/plan.json, docs/textures.md

1. Resolve every material of the GLB: an explicit entry in materials.yaml, else the first matching rule (hard / leave / texture).
2. Fetch missing sources into raw/textures_src/<id>/ (Poly Haven API; ambientCG zip, only the *_Color.jpg member is read).
3. Build each texture (all maths in linear light):
     detail  crop size_m of the source, resample to px, keep luminance detail finer than highpass_m (ratio to a Gaussian
             blur), made seamless by a cross-fade with its half-period shift (variance-preserving), grey, mean 0.965 linear (white ceilings need a factor <= 1; peaks above 1 clip, ~2% of pixels)
     tiles   grid of tiles, each a different region of the source turned by a random multiple of 90 deg, grout lines
             grout_m wide (half at each edge, so tiling gives full width) at grout_tone x the tile mean
     colour  the whole (seamless) source resampled to px: covers size_m
   then, with contrast_cv: deviations from the mean colour scaled to that luminance contrast (std / mean, linear)
4. Per textured material: target = its current mean colour (linear: baseColorFactor x mean of its old texture). factor =
   target / texture mean; if a channel would exceed 1 (glTF limit), the gain is baked into a per-material copy instead.
   CIEDE2000 (skimage, D65) between target and result means; texel density = px / metres per texture repeat.
UVs are not touched here: the plan says box (world metres, manifest frame) or keep x scale; 10b applies it.
"""
import io, json, math, os, re, shutil, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
import cv2
from skimage.color import rgb2lab, deltaE_ciede2000
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_read import GLB, to_mj, lin2srgb, srgb2lin

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "raw/textures_src"; OUT = ROOT / "work/tex/out"
LOW_WALL_Z = 1.2          # "lower wall": vertical faces whose centre is below this height
DETAIL_MEAN = 0.965


# ---------------------------------------------------------------- sources
def fetch(sid, s):
    d = SRC_DIR / sid; img = next(iter(sorted(d.glob("*.jpg"))), None) if d.exists() else None
    if img: return img
    d.mkdir(parents=True, exist_ok=True)
    asset = sid.split("_", 1)[1]
    if s["library"] == "Poly Haven":
        files = json.load(urllib.request.urlopen(f"https://api.polyhaven.com/files/{asset}", timeout=60))
        url = files["Diffuse"]["4k"]["jpg"]["url"]; out = d / "diff_4k.jpg"
        out.write_bytes(urllib.request.urlopen(url, timeout=300).read()); return out
    if s["library"] == "ambientCG":
        z = d / "pack.zip"
        req = urllib.request.Request(f"https://ambientcg.com/get?file={asset}_4K-JPG.zip", headers={"User-Agent": "texture-build"})
        z.write_bytes(urllib.request.urlopen(req, timeout=600).read())
        with zipfile.ZipFile(z) as f:
            col = [n for n in f.namelist() if re.fullmatch(r"[A-Za-z0-9_-]+_Color\.jpg", n)]
            out = d / "color_4k.jpg"; out.write_bytes(f.read(col[0]))
        z.unlink(); return out
    raise ValueError(sid)


def load_lin(path):
    return srgb2lin(np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0).astype(np.float32)


def save_lin(a, path):
    Image.fromarray((lin2srgb(np.clip(a, 0, 1)) * 255 + 0.5).astype(np.uint8)).save(path)


def resize(a, w, h):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------- texture kinds
def make_detail(t, src, size_m_src):
    px = t["px"]; H, W = src.shape[:2]
    cw = int(round(W * t["size_m"] / size_m_src[0])); ch = int(round(H * t["size_m"] / size_m_src[1]))
    crop = src[(H - ch) // 2:(H + ch) // 2, (W - cw) // 2:(W + cw) // 2]
    L = resize(crop, px, px) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sig = t["highpass_m"] / t["size_m"] * px
    r = L / np.maximum(cv2.GaussianBlur(L, (0, 0), sig, borderType=cv2.BORDER_REFLECT), 1e-4) - 1.0
    r *= t.get("amplitude", 1.0)
    y, x = np.mgrid[0:px, 0:px] / px
    w = np.clip(np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) * 4, 0, 1)          # 1 inside, 0 at the edges
    B = np.roll(np.roll(r, px // 2, 0), px // 2, 1)
    s = (w * r + (1 - w) * B) / np.sqrt(w ** 2 + (1 - w) ** 2)
    out = np.clip(DETAIL_MEAN * (1 + s), 0, 1)
    return np.repeat(out[..., None], 3, 2), dict(rms_contrast=round(float(s.std()), 4), metres_per_repeat=t["size_m"], px_h=px)


def make_tiles(t, src):
    gx, gy = t["grid"]; px = t["px"]; tp = px // gx
    H, W = src.shape[:2]; rng = np.random.default_rng(t.get("seed", 0))
    canvas = np.zeros((tp * gy, tp * gx, 3), np.float32)
    regions = [(i, j) for j in range(gy) for i in range(gx)]; rng.shuffle(regions)
    for k, (i, j) in enumerate(regions):
        reg = src[j * H // gy:(j + 1) * H // gy, i * W // gx:(i + 1) * W // gx]
        reg = np.rot90(resize(reg, tp, tp), int(rng.integers(4)))
        if rng.random() < 0.5: reg = reg[:, ::-1]
        ty, tx = divmod(k, gx); canvas[ty * tp:(ty + 1) * tp, tx * tp:(tx + 1) * tp] = reg
    canvas = resize(canvas, px, px)
    mpp = t["tile_m"] * gx / px; g = t["grout_m"] / mpp / 2                     # half the grout width each side, px
    c = np.arange(px) + 0.5; edge = np.minimum(c % (px / gx), (px / gx) - c % (px / gx))
    cov = np.clip(g + 0.5 - edge, 0, 1)                                          # antialiased line coverage per row/column
    m = np.maximum(cov[None, :], cov[:, None])[..., None]
    grout = canvas.reshape(-1, 3).mean(0) * t["grout_tone"]
    return canvas * (1 - m) + grout * m, dict(metres_per_repeat=t["tile_m"] * gx, grout_px=round(2 * g, 2), px_h=px)


def make_colour(t, src):
    """The whole source (seamless) over size_m. With height_m: only a band that high, cut on the source's darkest rows (plank
    joints) so it still tiles; the result is px x (px * height_m / size_m)."""
    if not t.get("height_m"):
        return resize(src, t["px"], t["px"]), dict(metres_per_repeat=t["size_m"], px_h=t["px"])
    H = src.shape[0]; rows = cv2.GaussianBlur(src.mean(axis=(1, 2)).reshape(-1, 1), (1, 0), 2).ravel()
    band = int(round(H * t["height_m"] / t["size_m"])); w = max(4, H // 50)
    a = int(np.argmin(rows[H // 4 - w:H // 4 + w])) + H // 4 - w                     # a joint near a quarter of the height
    b = a + band; b = int(np.argmin(rows[b - w:b + w])) + b - w                       # the joint nearest one band further
    h_m = (b - a) / H * t["size_m"]; ph = int(round(t["px"] * h_m / t["size_m"]))
    return resize(src[a:b], t["px"], ph), dict(metres_per_repeat=t["size_m"], px_h=ph, height_m=round(h_m, 3))


# ---------------------------------------------------------------- materials
def material_stats(g, x0, y0):
    st = {}
    for ni, name, W in g.mesh_nodes():
        for p in g.primitives(ni):
            P = to_mj((W @ np.c_[p["pos"], np.ones(len(p["pos"]))].T).T[:, :3], x0, y0); t = P[p["idx"]]
            cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(cr, axis=1) / 2
            hz = np.abs(cr[:, 2]) / np.maximum(2 * a, 1e-12) > 0.9; zc = t[:, :, 2].mean(1)
            s = st.setdefault(p["material"], dict(area=0.0, floor=0.0, lowwall=0.0, uva=0.0, wa=0.0))
            s["area"] += a.sum(); s["floor"] += a[hz & (zc < 0.6)].sum(); s["lowwall"] += a[~hz & (zc < LOW_WALL_Z)].sum()
            if p["uv0"] is not None:
                u = p["uv0"][p["idx"]]; ua = np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1])) / 2
                ok = a > 1e-6; s["uva"] += ua[ok].sum(); s["wa"] += a[ok].sum()
    return st


def tex_mean_lin(g, mt):
    pb = mt.get("pbrMetallicRoughness", {}); f = np.array(pb.get("baseColorFactor", [1, 1, 1, 1])[:3], float)
    bt = pb.get("baseColorTexture")
    if bt is None: return f, None
    b, _ = g.image_bytes(g.texture_image(bt["index"])); im = Image.open(io.BytesIO(bytes(b))).convert("RGB")
    a = srgb2lin(np.asarray(im, np.float32) / 255.0)
    return f * a.reshape(-1, 3).mean(0), im.size


def match(rule, mt, s):
    pb = mt.get("pbrMetallicRoughness", {}); textured = "baseColorTexture" in pb
    for k, v in rule["if"].items():
        if k == "alpha" and mt.get("alphaMode", "OPAQUE") != v: return False
        if k == "metallic_min" and pb.get("metallicFactor", 1.0) < v: return False
        if k == "roughness_max" and pb.get("roughnessFactor", 1.0) > v: return False
        if k == "textured" and textured != v: return False
        if k == "area_max_m2" and s["area"] > v: return False
    return True


def lab(lin):
    return rgb2lab(lin2srgb(np.asarray(lin, float)).reshape(1, 1, 3))[0, 0]


def main():
    src_glb = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "work/apartment_articulated.glb"
    Y = yaml.safe_load(open(ROOT / "model/materials.yaml", encoding="utf-8"))
    man = yaml.safe_load(open(ROOT / "model/articulations.yaml", encoding="utf-8")); x0, y0 = man["frame"]["origin_gltf_xz"]
    g = GLB(src_glb); st = material_stats(g, x0, y0)
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    photos = ROOT / "raw/photos"
    have_photos = photos.exists() and any(photos.iterdir())
    names = {mt.get("name"): i for i, mt in enumerate(g.materials)}
    missing = [n for n in Y["materials"] if n not in names]
    if missing: raise SystemExit(f"materials.yaml names not in the GLB: {missing}")

    # textures
    T = {}
    for tn, t in Y["textures"].items():
        s = Y["sources"][t["source"]]; path = fetch(t["source"], s); src = load_lin(path)
        a, info = {"detail": lambda: make_detail(t, src, s["size_m"]), "tiles": lambda: make_tiles(t, src), "colour": lambda: make_colour(t, src)}[t["kind"]]()
        if t.get("contrast_cv"):                                   # scale deviations from the mean to a luminance contrast (std / mean)
            mu = a.reshape(-1, 3).mean(0); Lm = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            cv0 = float(Lm.std() / Lm.mean()); a = np.clip(mu + (a - mu) * (t["contrast_cv"] / cv0), 0, 1); info["contrast_cv_from"] = round(cv0, 3)
        fn = OUT / f"{tn}.png"; save_lin(a, fn)
        T[tn] = dict(file=str(fn), mean=a.reshape(-1, 3).mean(0), px=t["px"], **info, source=t["source"])
        print(f"texture {tn}: {t['px']} px over {info['metres_per_repeat']} m = {t['px'] / info['metres_per_repeat']:.0f} px/m, from {t['source']}", {k: v for k, v in info.items() if k != "metres_per_repeat"})

    plan = []; rows = []
    for mi, mt in enumerate(g.materials):
        name = mt.get("name", f"material{mi}"); s = st.get(mi)
        if s is None: continue                                       # not on any mesh
        e = Y["materials"].get(name)
        if e is None:
            e = next(dict(r) for r in Y["rules"] if match(r, mt, s)); e.pop("if"); e["by_rule"] = True
        target, old_res = tex_mean_lin(g, mt)
        row = dict(mi=mi, name=name, area=s["area"], floor=s["floor"], lowwall=s["lowwall"], by_rule=e.get("by_rule", False))
        if "texture" not in e:
            row.update(action="hard" if "hard" in e else "leave", why=e.get("hard") or e.get("leave"), de=0.0)
            if old_res and s["wa"] > 0:
                row["pxm"] = math.sqrt(s["uva"] / s["wa"]) * old_res[0]
                row["need"] = Y["targets"]["texel_px_per_m"]["floor_and_lower_wall" if (s["floor"] + s["lowwall"]) > 0.2 * s["area"] else "other"]
            rows.append(row); continue
        t = T[e["texture"]]; f = target / t["mean"]; png = t["file"]
        if f.max() > 1.0:                                             # bake the gain into a per-material copy
            img = load_lin(t["file"]) * f.astype(np.float32); f_b = np.ones(3)
            png = str(OUT / f"{e['texture']}__m{mi}.png"); save_lin(img, png); res_mean = np.clip(img, 0, 1).reshape(-1, 3).mean(0)
            f = f_b
        else:
            res_mean = f * t["mean"]
        if e.get("uv") == "box":
            mpr = t["metres_per_repeat"]; pxm = t["px"] / mpr
        else:
            sc = e.get("scale", 1.0)
            k = math.sqrt(s["uva"] / s["wa"]) if s["wa"] > 0 else None       # old UV units per metre (isotropic UVs assumed)
            if sc == "auto":                                                   # one repeat = the texture's real size, from the old UV scale
                su, sv = 1 / k / t["metres_per_repeat"], 1 / k / t.get("height_m", t["metres_per_repeat"])
            else:
                su, sv = (sc, sc) if not isinstance(sc, list) else sc
            e = dict(e, scale=[su, sv])
            mpr = None; pxm = min(t["px"] * su, t["px_h"] * sv) * k if k else None
        de = float(deltaE_ciede2000(lab(target), lab(res_mean)))
        need = Y["targets"]["texel_px_per_m"]["floor_and_lower_wall" if (s["floor"] + s["lowwall"]) > 0.2 * s["area"] else "other"]
        row.update(action="texture", texture=e["texture"], cls=e.get("class", ""), de=de, pxm=pxm, need=need, source=t["source"],
                   target=lin2srgb(target), result=lin2srgb(res_mean))
        rows.append(row)
        alpha = mt.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[3]
        plan.append(dict(material=name, image=png, factor=[float(x) for x in f] + [float(alpha)], uv=e.get("uv", "box"),
                         size_m=mpr, scale=e.get("scale", 1.0)))
    json.dump(dict(frame=dict(x0=x0, y0=y0), materials=plan), open(ROOT / "work/tex/plan.json", "w"), indent=1)
    with open(ROOT / "work/tex/webp_quality.txt", "w") as fo:                 # read by tools/03c_compress.sh: "<name glob> <quality>"
        for tn, t in Y["textures"].items():
            if t.get("webp_quality"): fo.write(f"{tn}* {t['webp_quality']}\n")

    # ---- docs/textures.md
    tx = [r for r in rows if r["action"] == "texture"]
    D = ["# Surface textures (generated by tools/10_textures.py from model/materials.yaml; do not edit)", "",
         f"Photos in raw/photos/: {'used' if have_photos else 'none present, so source (a) was not used'}. Sources are CC0 (below); no procedural texture was needed.", "",
         "## Textures", "", "| texture | source | licence | repeat (m) | px | px/m | notes |", "|---|---|---|---|---|---|---|"]
    for tn, t in T.items():
        s = Y["sources"][t["source"]]
        notes = ", ".join(f"{k} {v}" for k, v in t.items() if k in ("rms_contrast", "grout_px", "height_m", "contrast_cv_from"))
        D.append(f"| {tn} | [{t['source']}]({s['url']}) ({s['library']}) | {s['licence']} | {t['metres_per_repeat']} | {t['px']} | {t['px'] / t['metres_per_repeat']:.0f} | {notes} |")
    D += ["", "## Textured materials: colour kept (CIEDE2000) and texel density", "",
          "| material | class | texture | area m² | old sRGB mean | new sRGB mean | ΔE2000 | px/m (target) |", "|---|---|---|---|---|---|---|---|"]
    hx = lambda c: "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c)
    for r in sorted(tx, key=lambda r: -r["area"]):
        D.append(f"| {r['name']} | {r['cls']}{' (rule)' if r['by_rule'] else ''} | {r['texture']} | {r['area']:.1f} | {hx(r['target'])} | {hx(r['result'])} | "
                 f"{r['de']:.2f} | {r['pxm']:.0f} ({r['need']}) |")
    D += ["", f"Largest ΔE2000: {max(r['de'] for r in tx):.2f} (limit {Y['targets']['delta_e_max']}).", "",
          "## Hard surfaces, left as they are", "", "| material | why | area m² |", "|---|---|---|"]
    D += [f"| {r['name']} | {r['why']} | {r['area']:.2f} |" for r in sorted(rows, key=lambda r: -r["area"]) if r["action"] == "hard"]
    D += ["", "## Left as they are (not hard)", "",
          "px/m now: the existing texture's density (target in brackets; **below** = under the target). Target 1000 when more than 20% of the",
          f"material's area is floor (horizontal, below 0.6 m) or lower wall (vertical, centre below {LOW_WALL_Z} m), else 500.", "",
          "| material | why | area m² | px/m now (target) |", "|---|---|---|---|"]
    D += [f"| {r['name']} | {r['why']} | {r['area']:.2f} | " + (f"{r['pxm']:.0f} ({r['need']}){' **below**' if r['pxm'] < r['need'] else ''}" if r.get("pxm") else "") + " |"
          for r in sorted(rows, key=lambda r: -r["area"]) if r["action"] == "leave"]
    (ROOT / "docs/textures.md").write_text("\n".join(D) + "\n", encoding="utf-8")
    bad = [r["name"] for r in tx if r["de"] >= Y["targets"]["delta_e_max"]]
    low = [(r["name"], round(r["pxm"])) for r in tx if r["pxm"] and r["pxm"] < r["need"]]
    low_left = [(r["name"], round(r["pxm"]), r["need"]) for r in rows if r["action"] == "leave" and r.get("pxm") and r["pxm"] < r["need"]]
    print(f"left as they are, below the texel target: {low_left}")
    print(f"{len(tx)} textured, {sum(r['action'] == 'hard' for r in rows)} hard, {sum(r['action'] == 'leave' for r in rows)} left; "
          f"max dE {max(r['de'] for r in tx):.2f}; dE >= limit: {bad}; below texel target: {low}")


if __name__ == "__main__":
    main()
