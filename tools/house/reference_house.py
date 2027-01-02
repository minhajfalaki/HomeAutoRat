"""The reference house: a small two-storey home with the awkward places real homes have (SPEC_HOUSE_STANDARD 6e).

    .venv/Scripts/python.exe tools/house/reference_house.py            # writes houses/reference/ (house.yaml, collision.json, visual.glb)
    .venv/Scripts/python.exe tools/house/build.py reference            # then everything the programs need

Everything in it is made here, textures too, so it is free of rights (CC0). It describes a house and knows nothing about a robot. What is where, ground floor, x to the east, y to the north:

    west   kitchen (closed door; cupboards, drawers), utility (its door swings into the kitchen), bath (60 cm door), study (floor 18 mm higher, behind a wall and a door that are not at right angles)
    middle hall: front door in the south, stairs up along the east wall, an open stair hole down in the north-west corner
    east   living room (door half open; sofa with a gap behind it), sun corner (floor 12 cm higher), sliding glass door with a sill to the terrace; bedroom, a corridor 38 cm wide to the dressing room,
           and a walled-up closet that nobody can get into
    above  a landing and an attic room over the south-west part."""
from __future__ import annotations

import io, json, math, sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_write import write  # noqa: E402
from package import solid  # noqa: E402
from sample_houses import box, floor  # noqa: E402

H1, Z2, H2 = 2.6, 2.72, 5.1                      # top of the ground floor's walls, floor of the upper storey, its ceiling
GAP = 0.005                                      # m around a door leaf
WOOD, GLASS = 12.0, 25.0                         # kg per m2 of leaf
S: list = []; PARTS: list = []; LOOSE: list = []; OBJ: list = []; LAMPS: list = []

MAT = dict(plaster=(.80, .78, .72, 1), plaster_blue=(.42, .55, .66, 1), ceiling=(.86, .86, .84, 1), oak_floor=(.46, .29, .16, 1), tile_floor=(.55, .55, .52, 1), carpet=(.33, .36, .30, 1), stone=(.42, .40, .36, 1), birch=(.66, .50, .32, 1), white_wood=(.78, .77, .73, 1), dark_wood=(.16, .09, .05, 1),
           fabric_grey=(.23, .25, .28, 1), fabric_red=(.42, .10, .07, 1), linen=(.72, .70, .64, 1), steel=(.45, .46, .48, 1), ceramic=(.85, .86, .86, 1), pane=(.70, .85, .90, .2), slider_pane=(.70, .85, .90, .2), lamp_proxy=(1, 1, .9, 1))


# ---- textures: grey detail around 1, coloured by the material -----------------------------------------------------------------------------------
def noise(rng, px, cell, n=1024):
    """Noise that repeats without a seam, with details of about `cell` pixels."""
    f = np.fft.fftfreq(n); r = np.hypot(*np.meshgrid(f, f)); a = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(r * cell * 2.2) ** 2)).real; return a / a.std()


def textures() -> dict:
    rng = np.random.default_rng(6); n = 1024; y, x = np.mgrid[0:n, 0:n]
    def jpg(d, cv): d = 0.93 * (1 + cv * d / d.std()); return cv2.imencode(".jpg", (255 * np.clip(d, 0, 1) ** (1 / 2.2)).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    plaster = noise(rng, n, 1.5) + noise(rng, n, 5) + 0.8 * noise(rng, n, 24)
    streak = lambda k: np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-(np.fft.fftfreq(n)[:, None] * k * 2.2) ** 2 - (np.fft.fftfreq(n)[None] * 260) ** 2)).real
    grain = sum(v / v.std() for v in (streak(1.5), streak(6), streak(20)))
    plank = grain.copy(); w = n // 8
    for i in range(8): plank[i * w:(i + 1) * w] = np.roll(grain[i * w:(i + 1) * w], rng.integers(n), 1) + rng.normal() * 0.9; plank[i * w:i * w + 3] -= 5; e = rng.integers(n); plank[i * w:(i + 1) * w, e:e + 3] -= 5
    tile = 0.7 * plaster; g = n // 4; tile += np.kron(rng.normal(size=(4, 4)), np.ones((g, g))) * 0.6; tile[(y % g < 6) | (x % g < 6)] -= 7
    weave = 1.5 * np.sin(2 * np.pi * x / 8) * np.sin(2 * np.pi * y / 8) + noise(rng, n, 3) + noise(rng, n, 14); stone = noise(rng, n, 2) + 1.5 * noise(rng, n, 9) + 1.5 * noise(rng, n, 40)
    P, G, K, T, W, R = jpg(plaster, .035), jpg(grain, .088), jpg(plank, .08), jpg(tile, .07), jpg(weave, .09), jpg(stone, .09)
    return dict(plaster=(P, 1.0), plaster_blue=(P, 1.0), ceiling=(P, 1.0), oak_floor=(K, 1.0), tile_floor=(T, 1.0), carpet=(W, .8), stone=(R, 1.2), birch=(G, 1.0), white_wood=(G, 1.0), dark_wood=(G, 1.0), fabric_grey=(W, .7), fabric_red=(W, .7), linen=(W, .7), steel=(G, 1.0), ceramic=(P, 1.0))


# ---- pieces ------------------------------------------------------------------------------------------------------------------------------------
def put(*b): S.extend(b)


def bar(p, q, thick, s0, s1, z0, z1, mat, role=None, owner="static", name=None, off=0.0) -> dict:
    """A box along the line p-q, from s0 to s1 metres on it; off: moved to its left."""
    p, q = np.array(p, float), np.array(q, float); u = (q - p) / np.linalg.norm(q - p); c = p + u * (s0 + s1) / 2 + off * np.array([-u[1], u[0]]); a = math.atan2(u[1], u[0])
    if abs(u[0]) > 1 - 1e-9 or abs(u[1]) > 1 - 1e-9:
        h = (s1 - s0) / 2 * np.abs(u) + thick / 2 * np.abs(u[::-1]); return box(c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], z0, z1, mat, role, owner, name)
    b = box(-(s1 - s0) / 2, (s1 - s0) / 2, -thick / 2, thick / 2, z0, z1, mat, role, owner, name); b["pos"][:2] = c.tolist(); b["quat"] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]; return b


def wall(p, q, thick, z0, z1, *openings, mat="plaster") -> None:
    """openings: (from, to, bottom, top[, material of a pane]) along the line p-q."""
    L = float(np.hypot(q[0] - p[0], q[1] - p[1])); s = 0.0
    for a, b, lo, hi, *pane in sorted(openings):
        if a > s: put(bar(p, q, thick, s, a, z0, z1, mat, "wall"))
        if lo > z0: put(bar(p, q, thick, a, b, z0, lo, mat, "wall"))
        if hi < z1: put(bar(p, q, thick, a, b, hi, z1, mat, "wall"))
        if pane: put(bar(p, q, .012, a, b, lo, hi, pane[0], "other"))
        s = b
    if L > s: put(bar(p, q, thick, s, L, z0, z1, mat, "wall"))


def part(name, room, kind, pivot, axis, sign, rng, start, wh, t, site, mass, material="wood", storey="ground", latch="none", **more):
    r = lambda v: [round(float(a), 5) for a in v]
    loss = (.5 if more.get("passage") else .2) if kind == "hinge" else round(.2 * mass, 1) if more.get("passage") else 1.5      # STANDARD.md section 6
    PARTS.append(dict(name=name, room=room, storey=storey, kind=kind, **more, pivot=r(pivot), axis=axis, open_sign=sign, range=rng, initial_value=start, material=material, size_wh_m=r(wh), thickness_m=t, handle_site=r(site), mass=round(mass, 1), damping=.5, frictionloss=loss, defaults=["damping", "frictionloss"], latch=latch, closer=None, break_force=None, swing=dict(status="approved")))


def door(name, room, hinge, end, side, wall_t, top, rng, start, z=0.0, thick=.04, mat="birch", storey="ground", latch="lever") -> None:
    """A door one walks through. hinge, end: the two edges of its opening on the middle of the wall; side: a point on the side it swings to. The leaf lies flush with that side."""
    p, q = np.array(hinge, float), np.array(end, float); u = (q - p) / np.linalg.norm(q - p); left = np.array([-u[1], u[0]]); s = 1 if (np.array(side, float) - p) @ left > 0 else -1; w = float(np.linalg.norm(q - p)); d = s * (wall_t / 2 - thick / 2)
    put(bar(p, q, thick, GAP, w - GAP, z + GAP, top - GAP, mat, owner=name, off=d)); h = w - GAP - .07
    for k in (1, -1): put(bar(p, q, .045, h - .06, h + .06, z + 1.02, z + 1.045, "steel", owner=name, off=d + k * (thick / 2 + .0225)))
    leaf = w - 2 * GAP, top - z - 2 * GAP; part(name, room, "hinge", [*(p + u * GAP + left * s * wall_t / 2), z], [0, 0, 1], s, rng, start, leaf, thick, [*(p + u * h + left * d), z + 1.03], WOOD * leaf[0] * leaf[1], storey=storey, latch=latch, passage=True)


def cupboard(room, x0, x1, back, dep, face, z0, z1, fronts, mat="white_wood", top=None, storey="ground") -> None:
    """Boards 18 mm thick with fronts. face: +1, it opens to the north, -1 to the south. fronts: (kind, name, x0, x1, z0, z1), kind left | right (hinge side as one looks along +y) | drawer."""
    t = .018; Y = lambda a, b: sorted((back + face * a, back + face * b)); b = lambda xa, xb, da, db, za, zb, m=mat, own="static", role="furniture": put(box(xa, xb, *Y(da, db), za, zb, m, role if own == "static" else None, own))
    b(x0, x0 + t, 0, dep, z0, z1); b(x1 - t, x1, 0, dep, z0, z1); b(x0 + t, x1 - t, 0, t, z0, z1); b(x0 + t, x1 - t, t, dep, z0, z0 + t); b(x0 + t, x1 - t, t, dep, z1 - t, z1)
    if top: b(x0, x1, 0, dep + .03, z1, z1 + .03, top)
    for kind, name, xa, xb, za, zb in fronts:
        g = .003; xa, xb, za, zb = xa + g, xb - g, za + g, zb - g; b(xa, xb, dep + g, dep + g + t, za, zb, mat, name); f = dep + g + t; zm = (za + zb) / 2; xm = (xa + xb) / 2; area = (xb - xa) * (zb - za)
        if kind == "drawer":
            b(xm - .06, xm + .06, f, f + .025, zm - .006, zm + .006, "steel", name); w = [(xa + .03, xa + .042, .04, dep + g), (xb - .042, xb - .03, .04, dep + g), (xa + .042, xb - .042, .04, .052)]
            for q in w: b(*q, za + .03, zb - .03, mat, name)
            b(xa + .042, xb - .042, .052, dep + g, za + .03, za + .04, mat, name); part(name, room, "slide", [xm, back + face * (dep + g + t / 2), zm], [0, 1, 0], face, [0, round(dep * .75, 3)], 0, (xb - xa, zb - za), t, [xm, back + face * (f + .02), zm], 10 * area + 2.5, storey=storey)
        else:
            left = kind == "left"; hx, k = (xa, xb - .04) if left else (xb, xa + .04); b(k - .006, k + .006, f, f + .025, zm - .06, zm + .06, "steel", name)
            part(name, room, "hinge", [hx, back + face * f, z0], [0, 0, 1], face * (1 if left else -1), [0, 85], 0, (xb - xa, zb - za), t, [k, back + face * (f + .02), zm], 11 * area, storey=storey, latch="magnet")


def table(x, y, w, d, h, mat, owner, leg=.05, top=.03, role="furniture"):
    r = role if owner == "static" else None; put(box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, h - top, h, mat, r, owner))
    for a in (-1, 1):
        for b in (-1, 1): cx, cy = x + a * (w / 2 - leg / 2), y + b * (d / 2 - leg / 2); put(box(cx - leg / 2, cx + leg / 2, cy - leg / 2, cy + leg / 2, 0, h - top, mat, r, owner))


def loose(name, mass, z=0.0, friction=.5): LOOSE.append(dict(name=name, storey="ground", mass=mass, friction=friction))


def chair(name, x, y, face):
    """face: direction in which one sits, one of the four."""
    table(x, y, .42, .42, .45, "birch", name, .035, .025); a, b = face; c = (x - a * .195, y - b * .195); w = (.015, .21) if a else (.21, .015); put(box(c[0] - w[0], c[0] + w[0], c[1] - w[1], c[1] + w[1], .45, .88, "birch", None, name)); loose(name, 4.5)


def thing(name, x, y, z, size, mass, mat, friction=.5, round_=False):
    put(dict(owner=name, type="cylinder", pos=[x, y, z + size[2] / 2], radius=size[0] / 2, half_height=size[2] / 2, mat=mat) if round_ else box(x - size[0] / 2, x + size[0] / 2, y - size[1] / 2, y + size[1] / 2, z, z + size[2], mat, None, name))
    OBJ.append(dict(name=name, storey="ground", size_m=list(size), mass=mass, friction=friction, pos=[x, y, round(z + size[2] / 2, 4)]))


# ---- the house ---------------------------------------------------------------------------------------------------------------------------------
X0, X1, Y0, Y1 = -4.2, 6.6, -3.1, 5.3; OUT = .24; IN = .12
OUTLINE = [[X0, Y0], [2.2, Y0], [2.2, -5.2], [6.2, -5.2], [6.2, Y0], [X1, Y0], [X1, Y1], [X0, Y1]]
CELLAR = [[-1.14, 3.3], [-.24, 3.3], [-.24, 5.3], [-1.14, 5.3]]; FLIGHT = [[.74, .3], [1.64, .3], [1.64, 4.2], [.74, 4.2]]
SLANT = (-2.7, 2.46), (-1.2, 3.5); WELL = [[.74, .3], [1.64, .3], [1.64, 4.2], [.74, 4.2]]; UPPER = [[X0, Y0], [1.64, Y0], [1.64, .3], [X0, .3]]
STUDY = [[X0, 1.82], [-2.7, 1.82], [-2.7, 2.46], [-1.2, 3.5], [-1.2, Y1], [X0, Y1]]


def shell() -> None:
    w, e, s, n = X0 - OUT / 2, X1 + OUT / 2, Y0 - OUT / 2, Y1 + OUT / 2; rect = lambda a, b, c, d: [[a, c], [b, c], [b, d], [a, d]]
    # floors: one slab with the stair hole left out, with a covering by room on it (the covering is the floor: 0 is its top)
    for a, b, c, d, m in ((X0 - OUT, -1.2, Y0 - OUT, 1.76, "tile_floor"), (X0 - OUT, -1.2, 1.76, Y1 + OUT, "oak_floor"), (1.7, X1 + OUT, Y0 - OUT, 1.96, "oak_floor"), (1.7, X1 + OUT, 1.96, Y1 + OUT, "carpet")): put(box(a, b, c, d, -.1, 0, m, "floor"))
    for q in floor(rect(-1.2, 1.7, Y0 - OUT, Y1 + OUT), [CELLAR], 0): put({**q, "mat": "tile_floor"})
    put(box(2.2, 6.2, -5.2, Y0 - OUT, -.1, 0, "stone", "floor"))
    for k, pts in enumerate(([[X0, 1.82], [-2.7, 1.82], [-2.7, Y1], [X0, Y1]], [[-2.7, 2.46], [-1.2, 3.5], [-1.2, Y1], [-2.7, Y1]])):
        c = np.mean(pts, 0); put(dict(owner="static", type="convex", pos=[*c, .009], points=[[x - c[0], y - c[1], z] for z in (-.009, .009) for x, y in pts], role="floor", name=f"study_floor_{k + 1}", mat="oak_floor"))
    put(box(5.0, X1, .3, 1.9, 0, .12, "stone", "floor", name="sun_corner_floor"), box(3.0, 5.2, Y0 - OUT, Y0, 0, .02, "steel", "floor", name="slider_sill_top"))
    # outer walls. Windows: from, to, bottom, top along the wall
    wall((w, Y0 - OUT), (w, Y1 + OUT), OUT, 0, H1, (.9, 1.9, 1.0, 2.1, "pane"), (6.4, 7.6, .9, 2.1, "pane")); wall((e, Y0 - OUT), (e, Y1 + OUT), OUT, 0, H1, (1.1, 3.1, .8, 2.1, "pane"), (3.9, 5.0, .4, 2.2, "pane"))
    wall((X0, n), (X1, n), OUT, 0, H1, (6.7, 7.9, .9, 2.1, "pane")); wall((X0, s), (X1, s), OUT, 0, H1, (3.9, 4.81, 0, 2.08), (7.2, 9.4, 0, 2.12))
    # inner walls
    v1, v2 = -1.2, 1.7; wall((v1, Y0), (v1, 1.82), IN, 0, H1, (2.2, 3.01, 0, 2.05), (3.9, 4.51, 0, 2.05)); wall((v1, 3.5), (v1, Y1), IN, 0, H1); wall((v2, Y0), (v2, Y1), IN, 0, H1, (1.2, 2.11, 0, 2.05), (7.5, 8.31, 0, 2.05))
    wall((X0, .26), (v1 - .06, .26), IN, 0, H1); wall((X0, 1.76), (v1 - .06, 1.76), IN, 0, H1); wall((-2.7, 1.82), (-2.7, 2.47), IN, 0, H1); wall(*SLANT, IN, 0, H1, (.5, 1.31, 0, 2.05), mat="plaster_blue")
    wall((X0, -1.1), (-2.84, -1.1), IN, 0, H1, (.4, 1.11, 0, 2.05)); wall((-2.9, -1.04), (-2.9, .2), IN, 0, H1)
    wall((v2 + .06, 1.96), (X1, 1.96), IN, 0, H1); wall((4.16, 2.4), (4.16, Y1), IN, 0, H1, mat="plaster_blue"); wall((4.22, 2.46), (5.28, 2.46), IN, 0, H1); wall((5.34, 2.4), (5.34, Y1), IN, 0, H1)
    # ceiling, upper storey over the south-west, the stair well beside it
    for q in floor(rect(X0 - OUT, X1 + OUT, Y0 - OUT, Y1 + OUT), [rect(X0, 1.64, Y0, .3), WELL], Z2, Z2 - H1): put({**q, "mat": "ceiling", "role": "ceiling"})
    put(box(X0, 1.64, Y0, .3, H1, Z2, "oak_floor", "floor", name="upper_floor"))
    wall((w, Y0 - OUT), (w, .42), OUT, Z2, H2, (1.4, 2.6, Z2 + .9, Z2 + 1.9, "pane")); wall((X0, s), (1.64, s), OUT, Z2, H2); wall((X0, .36), (.74, .36), IN, Z2, H2); wall((1.70, Y0 - OUT), (1.70, 4.32), IN, Z2, H2); wall((.68, .42), (.68, 4.32), IN, Z2, H2); wall((.74, 4.26), (1.64, 4.26), IN, Z2, H2)
    wall((v1, Y0), (v1, .3), IN, Z2, H2, (1.0, 1.81, Z2, Z2 + 2.05)); put(box(X0 - OUT, 1.76, Y0 - OUT, 4.32, H2, H2 + .08, "ceiling", "ceiling"))
    # stairs: 16 rises up, 9 down to the cellar, which is not part of the model
    for k in range(1, 16): put(box(.74, 1.64, 4.2 - .26 * k, 4.2 - .26 * (k - 1), .17 * (k - 1), .17 * k, "birch", "step", name=f"stairs_up_step_{k}"))
    for k in range(1, 9): put(box(-1.14, -.24, 5.3 - .25 * k, 5.3 - .25 * (k - 1), -1.8 + .2 * k - .2, -1.8 + .2 * k, "stone", "step", name=f"stairs_down_step_{k}"))
    put(box(-.24, -.14, 3.2, 5.4, -2.0, -.1, "plaster", "wall"), box(-1.24, -1.14, 3.2, 5.4, -2.0, -.1, "plaster", "wall"), box(-1.14, -.24, 3.2, 3.3, -2.0, -.1, "plaster", "wall"), box(-1.14, -.24, 5.3, 5.4, -2.0, -.1, "plaster", "wall"))
    # terrace: a railing on its three open sides
    for q in ((2.2, 2.24, -5.2, Y0 - OUT), (6.16, 6.2, -5.2, Y0 - OUT), (2.24, 6.16, -5.2, -5.16)): put(box(*q, 0, .95, "steel", "other"))


def doors() -> None:
    v1, v2 = -1.2, 1.7; p, q = map(np.array, SLANT); u = (q - p) / np.linalg.norm(q - p)
    door("front_door", "hall", (.61, Y0 - OUT / 2), (-.3, Y0 - OUT / 2), (0, 0), OUT, 2.08, [0, 100], 0, thick=.06, mat="dark_wood", latch="lock")
    door("kitchen_door", "kitchen", (v1, -.09), (v1, -.9), (-3, -.5), IN, 2.05, [0, 95], 0); door("bath_door", "bath", (v1, 1.41), (v1, .8), (-3, 1), IN, 2.05, [0, 90], 90, mat="white_wood")
    door("living_door", "living_room", (v2, -1.9), (v2, -.99), (4, -1), IN, 2.05, [0, 110], 45); door("bedroom_door", "bedroom", (v2, 5.21), (v2, 4.4), (4, 5), IN, 2.05, [0, 90], 90, mat="white_wood")
    door("study_door", "study", p + .5 * u, p + 1.31 * u, (-2.5, 4), IN, 2.05, [0, 100], 90, z=.018, mat="dark_wood"); door("utility_door", "utility", (-3.8, -1.1), (-3.09, -1.1), (-3.5, -2), IN, 2.05, [0, 90], 0, mat="white_wood")
    door("attic_door", "attic", (v1, Y0 + 1.0), (v1, Y0 + 1.81), (-3, -2), IN, Z2 + 2.05, [0, 90], 60, z=Z2, storey="upper")
    # sliding glass door: a fixed panel outside, the moving one inside
    a, b = -3.25, -3.18; put(box(3.0, 4.13, a - .015, a + .015, .02, 2.12, "slider_pane", "other", name="slider_fixed_panel")); n = "terrace_slider"; x0, x1, z0, z1 = 4.08, 5.195, .025, 2.115; put(box(x0, x1, b - .015, b + .015, z0, z1, "slider_pane", None, n))
    for own, xa, xb, y, lo, hi in (("static", 3.0, 4.13, a, .02, 2.12), (n, x0, x1, b, z0, z1)):
        for q in ((xa, xa + .05, lo, hi), (xb - .05, xb, lo, hi), (xa + .05, xb - .05, lo, lo + .06), (xa + .05, xb - .05, hi - .05, hi)): put(box(q[0], q[1], y - .02, y + .02, q[2], q[3], "steel", "other" if own == "static" else None, own))
    put(box(5.13, 5.15, b + .02, b + .05, .95, 1.15, "steel", None, n)); part(n, "living_room", "slide", [(x0 + x1) / 2, b, (z0 + z1) / 2], [1, 0, 0], -1, [0, 1.0], 1.0, (x1 - x0, z1 - z0), .03, [5.14, b + .05, 1.05], GLASS * (x1 - x0) * (z1 - z0), material="glass", latch="hook", passage=True)


def things() -> None:
    f = lambda *a, **k: put(box(*a, "furniture", **k)); y = Y0 + .6
    # kitchen
    cupboard("kitchen", -4.2, -3.6, Y0, .58, 1, .0, .87, [("left", "kitchen_cupboard_1", -4.2, -3.6, 0.02, .87)], top="dark_wood"); cupboard("kitchen", -3.6, -3.0, Y0, .58, 1, .0, .87, [("drawer", f"kitchen_drawer_{k + 1}", -3.6, -3.0, a, b) for k, (a, b) in enumerate(((.60, .87), (.32, .60), (.02, .32)))], top="dark_wood")
    f(-3.0, -2.4, Y0, y, 0, .9, "steel", name="oven"); cupboard("kitchen", -2.4, -1.8, Y0, .58, 1, .0, .87, [("right", "kitchen_cupboard_2", -2.4, -1.8, .02, .87)], top="dark_wood"); f(-1.8, -1.26, Y0, y, 0, 1.8, "steel", name="fridge")
    f(X0, -3.6, -.4, .2, 0, .85, "ceramic", name="washing_machine")
    # bath
    f(X0, -3.5, .32, 1.7, 0, .55, "ceramic", name="bath_tub"); f(-3.1, -2.72, .32, 1.0, 0, .42, "ceramic", name="toilet"); f(-3.1, -2.72, .32, .5, .42, .82, "ceramic", name="toilet_tank"); cupboard("bath", -2.5, -1.95, .32, .38, 1, 0, .78, [("left", "bath_cupboard", -2.5, -1.95, .02, .78)], top="ceramic")
    # hall
    f(1.32, 1.64, -2.9, -2.1, 0, .8, "birch", name="shoe_cabinet")
    # living room
    f(2.11, 3.0, -.6, 1.4, 0, .42, "fabric_grey", name="sofa_seat"); f(2.11, 2.33, -.6, 1.4, .42, .82, "fabric_grey", name="sofa_back"); f(2.33, 3.0, -.6, -.4, .42, .6, "fabric_grey", name="sofa_arm_1"); f(2.33, 3.0, 1.2, 1.4, .42, .6, "fabric_grey", name="sofa_arm_2"); f(3.3, 4.7, 1.5, 1.9, 0, .45, "dark_wood", name="tv_bench")
    table(5.75, -1.3, .8, 1.2, .74, "birch", "static"); chair("chair_1", 5.1, -1.6, (1, 0)); chair("chair_2", 5.1, -1.0, (1, 0)); chair("chair_3", 5.75, -.35, (0, -1))
    put(dict(owner="coffee_table", type="cylinder", pos=[3.75, .3, .2], radius=.35, half_height=.2, mat="dark_wood")); loose("coffee_table", 9)
    put(dict(owner="flower_pot", type="cylinder", pos=[5.7, -4.7, .2], radius=.17, half_height=.2, mat="fabric_red")); loose("flower_pot", 7)
    # bedroom and dressing room
    f(2.7, 4.1, 2.95, 4.95, 0, .3, "birch", name="bed_frame"); f(2.74, 4.06, 2.97, 4.93, .3, .5, "linen", name="mattress")
    cupboard("dressing_room", 5.5, 6.5, Y1, .58, -1, 0, 2.0, [("left", "wardrobe_door_1", 5.5, 6.0, .02, 2.0), ("right", "wardrobe_door_2", 6.0, 6.5, .02, 2.0)], mat="birch")
    # study, on its raised floor
    z = .018; f(X0, -3.92, 2.1, 3.7, z, 1.9, "dark_wood", name="bookcase"); f(-3.6, -2.2, 4.7, 5.3, z + .71, z + .74, "birch", name="desk_top"); f(-3.6, -3.56, 4.7, 5.3, z, z + .71, "birch", name="desk_side_1"); f(-2.24, -2.2, 4.7, 5.3, z, z + .71, "birch", name="desk_side_2")
    put(dict(owner="study_stool", type="cylinder", pos=[-1.7, 4.8, z + .23], radius=.18, half_height=.23, mat="fabric_red")); loose("study_stool", 4)
    thing("cup", -3.9, -2.8, .9, (.08, .08, .1), .25, "ceramic", round_=True); thing("bowl", -2.1, -2.8, .9, (.18, .18, .07), .5, "ceramic", round_=True); thing("bottle", 5.7, -1.2, .74, (.07, .07, .26), .8, "fabric_red", round_=True)
    thing("book", -3.2, 5.0, z + .74, (.15, .22, .03), .4, "fabric_red"); thing("parcel", 1.48, -2.5, .8, (.25, .35, .2), 1.2, "birch"); thing("remote_control", 3.9, 1.7, .45, (.05, .17, .02), .12, "dark_wood")
    LAMPS.extend([(-2.7, -1.9, 2.5), (-3.6, -.5, 2.5), (-2.7, 1.0, 2.5), (-2.9, 3.9, 2.5), (0, -1.6, 2.5), (0, 2.2, 2.5), (.7, 4.8, 2.5), (3.3, -1.4, 2.5), (5.4, -.6, 2.5), (3.0, 3.6, 2.5), (6.0, 3.4, 2.5), (4.4, -4.4, 2.5), (-2.7, -1.4, 5.0), (.2, -1.4, 5.0), (1.2, 2.4, 5.0)])


def house() -> dict:
    r = lambda n, *q, storey="ground": dict(name=n, storey=storey, outline=[list(a) for a in q]); R = lambda n, a, b, c, d, **k: r(n, (a, c), (b, c), (b, d), (a, d), **k)
    leaf = next(p for p in PARTS if p["name"] == "kitchen_door")["size_wh_m"][1]; rail = [[2.2, Y0 - OUT], [2.2, -5.2], [6.2, -5.2], [6.2, Y0 - OUT]]
    return dict(schema=2, name="reference", title="The reference house of Roborat: a small two-storey home", visibility="public", sources=[dict(what=w, **{"from": "tools/house/reference_house.py, made for this project"}, licence="CC0-1.0") for w in ("model", "textures", "measurements")], units="metres / degrees",
        frame=dict(origin_gltf_xz=[0, 0], scale_check=[dict(what="height of the leaf of kitchen_door", expected_m=2.04, measured_m=leaf)]), start=dict(storey="ground", pos=[.1, -1.6], yaw=115),
        storeys=[dict(name="ground", floor_z=0, ceiling_z=H1, outline=OUTLINE, holes=[CELLAR]), dict(name="upper", floor_z=Z2, ceiling_z=H2, outline=UPPER)],
        rooms=[R("kitchen", X0, -1.26, Y0, .2) | dict(outline=[[X0, Y0], [-1.26, Y0], [-1.26, .2], [-2.84, .2], [-2.84, -1.16], [X0, -1.16]]), R("utility", X0, -2.96, -1.04, .2), R("bath", X0, -1.26, .32, 1.7), r("study", *STUDY), r("hall", (-1.14, Y0), (1.64, Y0), (1.64, Y1), (-1.14, Y1), (-1.14, 3.5), (-2.64, 2.46), (-2.64, 1.82), (-1.14, 1.82)),
               r("living_room", (1.76, Y0), (X1, Y0), (X1, .3), (5.0, .3), (5.0, 1.9), (1.76, 1.9)), R("sun_corner", 5.0, X1, .3, 1.9), R("terrace", 2.24, 6.16, -5.16, Y0 - OUT), R("bedroom", 1.76, 4.1, 2.02, Y1), R("closet", 4.22, 5.28, 2.52, Y1), R("dressing_room", 5.4, X1, 2.02, Y1), R("landing", -1.14, 1.64, Y0, .3, storey="upper"), R("attic", X0, -1.26, Y0, .3, storey="upper")],
        level_changes=[dict(name="study_floor", storey="ground", kind="raised", outline=STUDY, height_m=.018), dict(name="sun_corner_step", storey="ground", kind="raised", outline=[[5.0, .3], [X1, .3], [X1, 1.9], [5.0, 1.9]], height_m=.12), dict(name="slider_sill", storey="ground", kind="sill", outline=[[3.0, Y0 - OUT], [5.2, Y0 - OUT], [5.2, Y0], [3.0, Y0]], height_m=.02)],
        drops=[dict(name="terrace_edge", storey="ground", line=rail, depth_m=None, guard="railing")],
        stairs=[dict(name="stairs_up", **{"from": "ground"}, to="upper", kind="straight", outline=FLIGHT, up_dir=[0, -1], steps=16, rise_m=.17, going_m=.26, width_m=.9, open_risers=False, railings=[]), dict(name="stairs_down", **{"from": "outside"}, to="ground", kind="straight", outline=CELLAR, up_dir=[0, -1], steps=9, rise_m=.2, going_m=.25, width_m=.9, open_risers=False, railings=[])],
        parts=PARTS, surfaces=dict(glass=["pane", "slider_pane"], mirror=[], floor_friction=.8), furniture=LOOSE, objects=OBJ, notes="Weights and latches are set by design; no real house stands behind them.")


def make(path) -> Path:
    for q in (S, PARTS, LOOSE, OBJ, LAMPS): q.clear()
    shell(); doors(); things(); y = house(); p = Path(path); p.mkdir(parents=True, exist_ok=True); by: dict = {}
    for s in S: V, F = solid(s); m = by.setdefault(s["owner"], {}).setdefault(s["mat"], [[], [], 0]); m[0].append(V); m[1].append(np.asarray(F) + m[2]); m[2] += len(V)
    N = {n: [(m, np.concatenate(v), np.concatenate(f)) for m, (v, f, _) in q.items()] for n, q in by.items()}; V, F, k = [], [], 0
    for x, yy, z in LAMPS: v, f = solid(box(x - .06, x + .06, yy - .06, yy + .06, z - .02, z + .02, "lamp_proxy")); V.append(v); F.append(np.asarray(f) + k); k += len(v)
    N["lamps"] = [("lamp_proxy", np.concatenate(V), np.concatenate(F))]; write(p / "visual.glb", N, MAT, textures()); strip = lambda s: {k: (np.round(v, 6).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in s.items() if k != "mat"}
    (p / "collision.json").write_text('{"schema": 2, "shapes": [\n' + ",\n".join(json.dumps(strip(s)) for s in S) + "\n]}\n", encoding="utf-8")
    with open(p / "house.yaml", "w", encoding="utf-8") as fh: fh.write("# GENERATED by tools/house/reference_house.py. Change the house there.\n"); yaml.safe_dump(json.loads(json.dumps(y, default=float)), fh, sort_keys=False, width=200)
    return p


if __name__ == "__main__":
    p = make(sys.argv[1] if len(sys.argv) > 1 else ROOT / "houses/reference"); print(f"{p}: {len(S)} shapes, {len(PARTS)} parts, {len(LOOSE)} pieces of furniture, {len(OBJ)} objects, visual.glb {(p / 'visual.glb').stat().st_size / 1e6:.1f} MB")
