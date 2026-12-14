"""Step 1c review sheet: docs/renders/articulation_review.png
python tools/07_review_sheet.py
Reads work/s/records.json (fronts), model/articulations.yaml (doors, sliders), work/elev/<window>.png elevation
renders and work/elev/plan_low.png. Every part opens TOWARD THE VIEWER in the elevation pages; the plan page shows
swing arcs and slide arrows from above."""
import json, math, yaml
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "work/elev"
recs = json.load(open(ROOT / "work/s/records.json"))
regs = {r["name"]: r for r in json.load(open(ROOT / "tools/07_regions.json"))}
man = yaml.safe_load(open(ROOT / "model/articulations.yaml"))
try: F = ImageFont.truetype("arial.ttf", 22); FS = ImageFont.truetype("arial.ttf", 17); FB = ImageFont.truetype("arialbd.ttf", 30)
except Exception: F = FS = FB = ImageFont.load_default()
COL = {"hinge": (230, 120, 0), "drawer": (0, 90, 220), "flap": (150, 40, 190), "unknown": (90, 90, 90)}
PX = 400


def ssign(look): return {"-z": 1, "+z": -1, "+x": 1, "-x": -1}[look]


def conf_txt(c): return f"{c:.2f}"


def draw_region(name, items, width=1000):
    im = Image.open(E / f"{name}.png").convert("RGB"); d = ImageDraw.Draw(im, "RGBA"); r = regs[name]
    s0 = r["u"][0]; y1 = r["y"][1]; sg = ssign(r["look"])
    X = lambda t: (sg * t - s0) * PX
    Y = lambda y: (y1 - y) * PX
    for it in items:
        e, rec = it["e"], it["rec"]
        k = rec["kind"]; col = COL.get(k, COL["unknown"]); hs = rec.get("hinge_side")
        xa, xb = sorted([X(rec["t0"]), X(rec["t1"])]); ya, yb = Y(rec["y1"]), Y(rec["y0"])
        lowc = e["confidence"] < 0.5
        d.rectangle([xa, ya, xb, yb], outline=col + (255,), width=4 if not lowc else 2, fill=col + (28,))
        # axis
        if k == "hinge" and hs:
            hx = X(rec["t0"] if hs == "t0" else rec["t1"]); d.line([hx, ya, hx, yb], fill=(220, 0, 0, 255), width=9)
            fx = X(rec["t1"] if hs == "t0" else rec["t0"]); cx, cy = fx + (-1 if hs == "t0" else 1) * 14, (ya + yb) / 2
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(0, 0, 0, 255), width=3); d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(0, 0, 0, 255))
        elif k == "hinge":
            d.text(((xa + xb) / 2 - 6, (ya + yb) / 2 - 12), "?", font=FB, fill=(220, 0, 0, 255))
        elif k == "drawer":
            cx, cy = (xa + xb) / 2, (ya + yb) / 2 + 10
            d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], outline=(0, 0, 0, 255), width=3); d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(0, 0, 0, 255))
        elif k == "flap":
            d.line([xa, ya, xb, ya], fill=(220, 0, 0, 255), width=6)
        for h in rec["handles"]:
            hx, hy = X(h["t"]), Y(h["y"]); d.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], outline=(255, 230, 0, 255), width=3)
        lab = e["name"].replace(e["room"] + "_", "") + f" {conf_txt(e['confidence'])}"
        tw = d.textlength(lab, font=FS); d.rectangle([xa + 2, ya + 2, xa + tw + 8, ya + 24], fill=(255, 255, 255, 215)); d.text((xa + 5, ya + 3), lab, font=FS, fill=(0, 0, 0, 255))
    xs = [v for it in items for v in (X(it["rec"]["t0"]), X(it["rec"]["t1"]))]; ys = [v for it in items for v in (Y(it["rec"]["y0"]), Y(it["rec"]["y1"]))]
    m = 0.25 * PX
    box = (int(max(0, min(xs) - m)), int(max(0, min(ys) - m)), int(min(im.width, max(xs) + m)), int(min(im.height, max(ys) + m)))
    im = im.crop(box); sc = min(width / im.width, 1.6)
    return im.resize((int(im.width * sc), int(im.height * sc)))


def plan_page(width=1500):
    im = Image.open(E / "plan_low.png").convert("RGB"); d = ImageDraw.Draw(im, "RGBA"); P = 120
    X = lambda x: (x + 55.4) * P; Z = lambda z: (z + 2.7) * P
    X0, Y0 = man_frame
    gx = lambda mx: mx + X0                      # MJ X -> glTF x
    gz = lambda my: Y0 - my                      # MJ Y -> glTF z
    for e in man["parts"]:
        if e["kind"] not in ("hinge", "slide"): continue
        piv = e.get("pivot")
        if e["name"].startswith(("door_", "main_")) or e["name"].startswith("balcony"):
            col = (200, 0, 100)
        else: col = COL["hinge"] if e["kind"] == "hinge" else COL["drawer"]
        if e["kind"] == "hinge" and piv and e.get("open_sign") and e.get("closed_dir"):
            w = e["size_wh_m"][0]
            px_, pz_ = X(gx(piv[0])), Z(gz(piv[1]))
            # free edge direction (closed): from front.centre to pivot reversed; for doors use closed leaf vector stored in 'closed_dir'
            cd = e["closed_dir"]; od = e["open_dir"]
            a0 = math.atan2(-cd[1], cd[0]); a1 = math.atan2(-od[1], od[0])            # image y points down (= -MJ Y)
            L = w * P
            # arc from closed to open
            da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            pts = [(px_ + L * math.cos(a0 + da * k / 24), pz_ + L * math.sin(a0 + da * k / 24)) for k in range(25)]
            d.line(pts, fill=col + (255,), width=3)
            d.line([(px_, pz_), pts[0]], fill=col + (255,), width=4); d.line([(px_, pz_), pts[-1]], fill=col + (140,), width=2)
            d.ellipse([px_ - 5, pz_ - 5, px_ + 5, pz_ + 5], fill=(220, 0, 0, 255))
        elif e["kind"] == "slide" and piv:
            ax = e["axis"]; sg = e.get("open_sign") or 1
            rg = e["range"][1]
            px_, pz_ = X(gx(piv[0])), Z(gz(piv[1]))
            ex, ez = px_ + ax[0] * sg * rg * P, pz_ - ax[1] * sg * rg * P
            d.line([(px_, pz_), (ex, ez)], fill=col + (255,), width=4)
            ang = math.atan2(ez - pz_, ex - px_)
            d.polygon([(ex, ez), (ex - 12 * math.cos(ang - 0.4), ez - 12 * math.sin(ang - 0.4)), (ex - 12 * math.cos(ang + 0.4), ez - 12 * math.sin(ang + 0.4))], fill=col + (255,))
    sc = width / im.width
    return im.resize((width, int(im.height * sc)))


if __name__ == "__main__":
    man_frame = man["frame"]["origin_gltf_xz"]
    byname = {e["name"]: e for e in man["parts"]}
    by_region = {}
    for r in recs:
        e = byname.get(r["name"])
        if e is None: continue
        by_region.setdefault(r["rec"]["region"], []).append(dict(e=e, rec=r["rec"]))
    pages = []
    plan = plan_page()
    for name, items in by_region.items():
        pg = draw_region(name, items, 980); H = pg.height + 40
        c = Image.new("RGB", (pg.width, H), "white"); ImageDraw.Draw(c).text((8, 6), f"window {name}  (looking {regs[name]['look']}, room tag: {regs[name].get('room')})  -  {len(items)} candidates", font=F, fill=(0, 0, 0)); c.paste(pg, (0, 40)); pages.append(c)
    W2 = 1000; cols = 2
    # two-column layout, greedy by height
    colsH = [0] * cols; place = []
    for p in sorted(pages, key=lambda p: -p.height):
        k = colsH.index(min(colsH)); place.append((k, colsH[k], p)); colsH[k] += p.height + 10
    top = 70 + plan.height + 150
    sheet = Image.new("RGB", (W2 * cols + 10, top + max(colsH)), "white"); dd = ImageDraw.Draw(sheet)
    dd.text((10, 10), "Articulation review sheet (draft, all needs_review). Part names are provisional: <room>_<kind>_NN.", font=FB, fill=(0, 0, 0))
    leg = ["Orange box = hinged door  |  blue = drawer (slides out)  |  purple = flap  |  magenta (plan) = house doors and balcony panels",
           "Red thick line = hinge axis (vertical)  |  black dot-in-circle = free edge / front moves TOWARD YOU when opening  |  ? = hinge side unknown",
           "Yellow circle = detected handle (grasp site)  |  label = part, confidence. Thin outline = confidence < 0.5.  Plan page: arc = door swing as proposed, arrow = slide."]
    for i, t in enumerate(leg): dd.text((10, 48 + i * 24), t, font=F, fill=(0, 0, 0))
    sheet.paste(plan, (10, 130)); y = 130 + plan.height + 12
    for k, yy, p in place: sheet.paste(p, (k * W2 + (10 if k else 0), y + yy))
    out = ROOT / "docs/renders/articulation_review.png"; sheet.save(out)
    print("wrote", out, sheet.size)
