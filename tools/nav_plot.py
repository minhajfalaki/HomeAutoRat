"""Top-down pictures of the navigation cost map, with paths, traces and labels (PIL only). Used by tools/nav_eval.py.

Colours: black occupied, grey inflated (blocked), white free, light green free inside a doorway zone, pink blocked inside a zone
(between the arms-excluded and the full inflation), thin lines every metre.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAL = np.array([[255, 255, 255], [35, 35, 35], [175, 175, 195], [205, 240, 205], [235, 180, 180]], np.uint8)


class MapPicture:
    def __init__(self, cm, scale: int = 4, crop=None):
        self.cm, self.s = cm, scale
        cls = cm.classes()
        img = PAL[cls]
        self.spec = cm.spec
        self.iy0, self.iy1, self.ix0, self.ix1 = 0, cls.shape[0], 0, cls.shape[1]
        if crop is not None:                                   # (xmin, ymin, xmax, ymax) world
            a, b = self.spec.cell_of(crop[0], crop[1]); c, e = self.spec.cell_of(crop[2], crop[3])
            self.iy0, self.ix0 = max(int(a), 0), max(int(b), 0); self.iy1, self.ix1 = min(int(c) + 1, cls.shape[0]), min(int(e) + 1, cls.shape[1])
        img = img[self.iy0:self.iy1, self.ix0:self.ix1][::-1]
        self.im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
        self.dr = ImageDraw.Draw(self.im)
        try:
            self.font = ImageFont.truetype("arial.ttf", 12)
        except OSError:
            self.font = ImageFont.load_default()
        sp = self.spec
        for x in range(int(np.ceil(sp.x0)), int(sp.x0 + sp.nx * sp.res) + 1):
            px = self.px(x, 0)[0]; self.dr.line([(px, 0), (px, self.im.height)], fill=(225, 225, 235), width=1)
            self.dr.text((px + 2, self.im.height - 14), str(x), fill=(120, 120, 140), font=self.font)
        for y in range(int(np.ceil(sp.y0)), int(sp.y0 + sp.ny * sp.res) + 1):
            py = self.px(0, y)[1]; self.dr.line([(0, py), (self.im.width, py)], fill=(225, 225, 235), width=1)
            self.dr.text((2, py + 1), str(y), fill=(120, 120, 140), font=self.font)

    def px(self, x, y):
        sp = self.spec
        return ((x - sp.x0) / sp.res - self.ix0) * self.s, (self.iy1 - (y - sp.y0) / sp.res) * self.s

    def polyline(self, pts, colour, width=2):
        pts = [self.px(*p[:2]) for p in pts]
        if len(pts) >= 2:
            self.dr.line(pts, fill=colour, width=width)

    def dot(self, p, colour, r=4, outline=None):
        x, y = self.px(*p[:2]); self.dr.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=outline)

    def arrow(self, p, yaw, colour, length=0.3):
        q = (p[0] + length * np.cos(yaw), p[1] + length * np.sin(yaw)); self.polyline([p, q], colour, 2); self.dot(q, colour, 2)

    def text(self, p, s, colour=(0, 0, 0)):
        x, y = self.px(*p[:2]); self.dr.text((x + 4, y - 6), s, fill=colour, font=self.font)

    def title(self, s):
        self.dr.rectangle([0, 0, self.im.width, 16], fill=(255, 255, 255)); self.dr.text((4, 2), s, fill=(0, 0, 0), font=self.font)

    def save(self, path):
        self.im.save(path)
