"""A small sound house and copies of it with one fault each, for testing the checker (SPEC_HOUSE_STANDARD 6b).

    .venv/Scripts/python.exe tools/house/sample_houses.py work/house_6b/samples          # writes them all
    tests/test_house_check.py builds them itself.

Hall and study with a closed door between them, a stairwell hole in the study, 15 rises up to a loft with a railing, a window, a cupboard, a stool and a cup. The visible model is made of the same shapes as the collision."""
from __future__ import annotations

import copy, json, sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_write import write  # noqa: E402
from package import solid  # noqa: E402

GROUND = [[0, 0], [8, 0], [8, 5], [0, 5]]; HOLE = [[6.5, 0.4], [7.7, 0.4], [7.7, 1.4], [6.5, 1.4]]; LOFT = [[3.94, 0], [8, 0], [8, 5], [3.94, 5]]
MAT = dict(floor=(.62, .52, .42, 1), wall=(.86, .85, .82, 1), wood=(.5, .36, .24, 1), window_pane=(.7, .85, .9, .2), metal=(.4, .4, .42, 1), cloth=(.3, .4, .6, 1))


def box(x0, x1, y0, y1, z0, z1, mat, role=None, owner="static", name=None) -> dict:
    s = dict(owner=owner, type="box", pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], half_size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], mat=mat)
    return {**s, **({"role": role} if role else {}), **({"name": name} if name else {})}


def floor(outline, holes, z, thick=0.1) -> list:
    """A rectangle without some rectangles, as boxes."""
    R = [(p[0][0], p[2][0], p[0][1], p[2][1]) for p in [outline, *holes]]; xs, ys = sorted({v for r in R for v in r[:2]}), sorted({v for r in R for v in r[2:]}); out = []
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            x, y = (a + b) / 2, (c + d) / 2; inside = [r[0] < x < r[1] and r[2] < y < r[3] for r in R]
            if inside[0] and not any(inside[1:]): out.append(box(a, b, c, d, z - thick, z, "floor", "floor"))
    return out


def sound() -> tuple[dict, list]:
    """(house.yaml, shapes with the material `mat` of their visible twin)"""
    top = 5.1; S = floor(GROUND, [HOLE], 0) + floor(LOFT, [], 2.7) + [
        box(-.1, 8.1, -.1, 0, 0, top, "wall", "wall"), box(-.1, 8.1, 5, 5.1, 0, top, "wall", "wall"), box(-.1, 0, 0, 5, 0, top, "wall", "wall"),
        box(8, 8.1, 0, 2, 0, top, "wall", "wall"), box(8, 8.1, 3.5, 5, 0, top, "wall", "wall"), box(8, 8.1, 2, 3.5, 0, .9, "wall", "wall"), box(8, 8.1, 2, 3.5, 2.1, top, "wall", "wall"), box(8.045, 8.055, 2, 3.5, .9, 2.1, "window_pane", "other", name="window"),
        box(3.95, 4.05, 0, 1, 0, 2.6, "wall", "wall"), box(3.95, 4.05, 1.9, 5, 0, 2.6, "wall", "wall"), box(3.95, 4.05, 1, 1.9, 2.06, 2.6, "wall", "wall", name="lintel"), box(3.95, 4.05, 1, 1.9, 0, .012, "wood", "floor", name="sill_top"),
        box(3.95, 3.99, 0, 4.1, 2.7, 3.7, "metal", "other", name="railing"),
        box(1, 1.02, 0, .4, 0, .9, "wood", "furniture"), box(1.78, 1.8, 0, .4, 0, .9, "wood", "furniture"), box(1.02, 1.78, 0, .02, 0, .9, "wood", "furniture"), box(1.02, 1.78, .02, .4, .88, .9, "wood", "furniture"), box(1.02, 1.78, .02, .4, 0, .02, "wood", "furniture"),
        box(3.98, 4.02, 1.005, 1.895, .017, 2.055, "wood", owner="hall_door"), box(1.003, 1.797, .403, .421, .003, .897, "wood", owner="hall_cupboard"), box(1.74, 1.76, .421, .441, .4, .55, "metal", owner="hall_cupboard"),
        dict(owner="stool", type="cylinder", pos=[2.6, 2.9, .225], radius=.17, half_height=.225, mat="cloth"), dict(owner="cup", type="cylinder", pos=[1.4, .2, .95], radius=.04, half_height=.05, mat="metal")]
    S += [box(.3 + .26 * k, .3 + .26 * (k + 1), 4.1, 5, 0, .18 * (k + 1), "wood", "step", name=f"loft_stairs_step_{k + 1}") for k in range(14)]
    part = lambda n, room, w, h, t, piv, sign, mass, site, **more: dict(name=n, room=room, storey="ground", kind="hinge", **more, pivot=piv, axis=[0, 0, 1], open_sign=sign, range=[0, 90], initial_value=0, material="wood", size_wh_m=[w, h], thickness_m=t, handle_site=site, mass=mass, damping=.5, frictionloss=.5 if more.get("passage") else .2,
                                                                  defaults=["mass", "damping", "frictionloss"], latch=None, closer=None, break_force=None, swing=dict(status="approved"))
    y = dict(schema=2, name="sample", title="Sample house for the checker", visibility="public", sources=[{"what": "model", "from": "tools/house/sample_houses.py", "licence": "CC0-1.0"}], units="metres / degrees",
             frame=dict(origin_gltf_xz=[0, 0], scale_check=[dict(what="height of the leaf of hall_door", expected_m=2.04, measured_m=2.038)]), start=dict(storey="ground", pos=[2, 1.6], yaw=0),
             storeys=[dict(name="ground", floor_z=0, outline=GROUND, holes=[HOLE]), dict(name="loft", floor_z=2.7, outline=LOFT)],
             rooms=[dict(name="hall", storey="ground", outline=[[0, 0], [4, 0], [4, 5], [0, 5]]), dict(name="study", storey="ground", outline=[[4, 0], [8, 0], [8, 5], [4, 5]]), dict(name="attic", storey="loft", outline=LOFT)],
             level_changes=[dict(name="study_sill", storey="ground", kind="sill", outline=[[3.95, 1], [4.05, 1], [4.05, 1.9], [3.95, 1.9]], height_m=.012)],
             drops=[dict(name="study_hole", storey="ground", line=HOLE + HOLE[:1], depth_m=None, guard="none"), dict(name="loft_edge", storey="loft", line=[[3.94, 0], [3.94, 4.1]], depth_m=2.7, guard="railing")],
             stairs=[dict(name="loft_stairs", **{"from": "ground"}, to="loft", kind="straight", outline=[[.3, 4.1], [3.94, 4.1], [3.94, 5], [.3, 5]], up_dir=[1, 0], steps=15, rise_m=.18, going_m=.26, width_m=.9, open_risers=False, railings=[])],
             parts=[part("hall_door", "hall", .89, 2.038, .04, [4.02, 1.005, 0], -1, 21.8, [4, 1.84, 1.03], passage=True), part("hall_cupboard", "hall", .794, .894, .018, [1.003, .421, 0], 1, 7.1, [1.75, .43, .475])],
             surfaces=dict(glass=["window_pane"], mirror=[], floor_friction=.8), furniture=[dict(name="stool", storey="ground", mass=3, friction=.5, defaults=["mass", "friction"])],
             objects=[dict(name="cup", storey="ground", size_m=[.08, .08, .1], mass=.2, friction=.5, pos=[1.4, .2, .95], defaults=["mass", "friction"])])
    return copy.deepcopy(y), S


def save(path, y: dict, S: list, mats=MAT, visual=None, seen=None) -> Path:
    """seen: the visible shapes, if not the solid ones. visual: a function on their corners."""
    p = Path(path); p.mkdir(parents=True, exist_ok=True); strip = lambda s: {k: (np.round(v, 6).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in s.items() if k != "mat"}; N: dict = {}
    for s in S if seen is None else seen: V, F = solid(s); N.setdefault(s["owner"], []).append((s["mat"], V if visual is None else visual(V), F))
    write(p / "visual.glb", N, mats); (p / "collision.json").write_text('{"schema": 2, "shapes": [\n' + ",\n".join(json.dumps(strip(s)) for s in S) + "\n]}\n"); yaml.safe_dump(json.loads(json.dumps(y)), open(p / "house.yaml", "w", encoding="utf-8"), sort_keys=False, width=200); return p


# ---- one fault each ------------------------------------------------------------------------------------------------------------------------------
FAULTS: dict = {}          # name: (the rule that has to refuse it, function (path) -> None)


def fault(rule):
    def add(f): FAULTS[f.__name__] = (rule, f); return f
    return add


def pick(S, name): return next(s for s in S if s.get("name") == name or s["owner"] == name)


@fault("F2")
def wrong_units(p):
    """Everything in centimetres."""
    y, S = sound(); k = 100; pt = lambda P: [[k * a for a in q] for q in P]
    for s in S:
        s["pos"] = [k * v for v in s["pos"]]
        for f in ("half_size", "radius", "half_height"):
            if f in s: s[f] = [k * v for v in s[f]] if f == "half_size" else k * s[f]
    for K in ("storeys", "rooms", "level_changes", "stairs"):
        for e in y[K]: e["outline"] = pt(e["outline"]); e.update({f: k * e[f] for f in ("floor_z", "height_m", "rise_m", "going_m", "width_m") if f in e})
    y["storeys"][0]["holes"] = [pt(HOLE)]
    for d in y["drops"]: d["line"] = pt(d["line"])
    y["drops"][1]["depth_m"] *= k; y["start"]["pos"] = [k * v for v in y["start"]["pos"]]
    for q in y["parts"]: q["pivot"] = [k * v for v in q["pivot"]]; q["size_wh_m"] = [k * v for v in q["size_wh_m"]]; q["thickness_m"] *= k; q["handle_site"] = [k * v for v in q["handle_site"]]
    save(p, y, S)


@fault("F2")
def wrong_units_in_scale_check(p): y, S = sound(); y["frame"]["scale_check"][0]["measured_m"] = 203.8; save(p, y, S)


@fault("F2")
def picture_in_centimetres(p): save(p, *sound(), visual=lambda V: 100 * V)


@fault("F3")
def picture_mirrored(p): save(p, *sound(), visual=lambda V: V * [1, -1, 1])


@fault("D3")
def door_without_hinge_line(p): y, S = sound(); del y["parts"][0]["pivot"], y["parts"][0]["axis"]; save(p, y, S)


@fault("D4")
def part_stuck_in_wall(p): y, S = sound(); s = pick(S, "hall_door"); s["pos"][1] += .015; s["half_size"][1] += .015; y["parts"][0]["size_wh_m"][0] += .03; save(p, y, S)


@fault("D4")
def door_turns_into_wall(p): y, S = sound(); y["parts"][0]["range"] = [0, 180]; save(p, y, S)


@fault("S3")
def unmarked_stair_hole(p): y, S = sound(); y["drops"] = y["drops"][1:]; save(p, y, S)


@fault("S3")
def unmarked_edge_behind_railing(p): y, S = sound(); y["drops"] = y["drops"][:1]; save(p, y, S)


@fault("S3")
def unmarked_lower_floor(p):
    """The west end of the hall lies 10 cm lower and nothing says so."""
    y, S = sound(); S = [s for s in S if not (s.get("role") == "floor" and s["mat"] == "floor" and s["pos"][2] < 0)] + floor([[1.0, 0], [8, 0], [8, 5], [1.0, 5]], [HOLE], 0) + floor([[0, 0], [1.0, 0], [1.0, 5], [0, 5]], [], -.1); save(p, y, S)


@fault("A1")
def unmarked_glass(p): y, S = sound(); y["surfaces"]["glass"] = []; save(p, y, S)


@fault("A1")
def glass_that_is_opaque(p): save(p, *sound(), mats={**MAT, "window_pane": (.7, .85, .9, 1)})


@fault("S2")
def hole_in_the_floor(p):
    y, S = sound(); gap = [[1.8, 2.8], [2.3, 2.8], [2.3, 3.3], [1.8, 3.3]]; S = [s for s in S if not (s.get("role") == "floor" and s["mat"] == "floor" and s["pos"][2] < 0)] + floor(GROUND, [HOLE, gap], 0); save(p, y, S)


@fault("S2")
def floor_height_wrong(p): y, S = sound(); y["level_changes"][0]["height_m"] = .03; save(p, y, S)


@fault("C4")
def glass_without_collision(p):
    """A glass panel in the hall that one sees but walks through."""
    y, S = sound(); save(p, y, S, seen=S + [box(.6, 1.6, 3.0, 3.008, 0, 2.0, "window_pane")])


@fault("C4")
def invisible_wall(p): y, S = sound(); save(p, y, S + [box(.6, 1.6, 3.0, 3.1, 0, 2.0, "wall", "wall")], seen=S)


@fault("C2")
def collision_too_fat(p): y, S = sound(); T = copy.deepcopy(S); s = next(s for s in S if s["pos"][1] == 5.05); s["pos"][1] -= .0425; s["half_size"][1] += .0425; s = next(s for s in S if s["pos"][0] == -.05); s["pos"][0] += .0425; s["half_size"][0] += .0425; save(p, y, S, seen=T)


@fault("T2")
def stairs_that_do_not_add_up(p): y, S = sound(); y["stairs"][0]["steps"] = 14; save(p, y, [s for s in S if s.get("name") != "loft_stairs_step_14"])


@fault("T4")
def stairs_as_a_ramp(p):
    y, S = sound(); S = [s for s in S if "_step_" not in s.get("name", "")]; S.append(dict(owner="static", type="convex", pos=[0, 0, 0], points=[[x, yy, z] for yy in (4.1, 5) for x, z in ((.3, 0), (3.94, 0), (3.94, 2.6), (.3, .01))], role="step", name="ramp", mat="wood")); save(p, y, S)


@fault("F4")
def start_inside_furniture(p): y, S = sound(); y["start"]["pos"] = [1.4, .3]; save(p, y, S)


@fault("P4")
def door_under_another_name(p): y, S = sound(); pick(S, "hall_door")["owner"] = "door1"; save(p, y, S)


@fault("P3")
def name_used_twice(p): y, S = sound(); y["rooms"][1]["name"] = "hall"; save(p, y, S)


@fault("R3")
def nobody_asked_the_owner(p): y, S = sound(); del y["visibility"]; save(p, y, S)


@fault("S5")
def railing_that_is_not_there(p): y, S = sound(); save(p, y, [s for s in S if s.get("name") != "railing"])


@fault("D7")
def door_with_a_short_leaf(p): y, S = sound(); T = copy.deepcopy(S); s = pick(S, "hall_door"); s["half_size"][1] -= .05; s["pos"][1] -= .05; save(p, y, S, seen=T)


@fault("P2")
def no_picture(p): save(p, *sound()); (Path(p) / "visual.glb").unlink()


# ---- sound houses with a place the robot cannot reach: they pass, and the access report says why --------------------------------------------------
REASONS: dict = {}         # name: (a piece of the expected reason, the room, function)


def reason(text, room="study"):
    def add(f): REASONS[f.__name__] = (text, room, f); return f
    return add


@reason("door swings towards the robot: hall_door")
def door_swings_into_the_hall(p): y, S = sound(); y["parts"][0].update(open_sign=1, pivot=[3.98, 1.005, 0]); save(p, y, S)


@reason("door does not open: hall_door")
def door_that_never_opens(p):
    y, S = sound(); q = y["parts"][0]
    for k in ("pivot", "axis", "open_sign", "range"): q[k] = None
    q.update(kind="fixed"); [q.pop(k) for k in ("mass", "damping", "frictionloss", "defaults", "initial_value")]; save(p, y, S)


@reason("step too high: 40 mm, crosses 26 mm")
def sill_of_40_mm(p):
    y, S = sound(); y["level_changes"][0]["height_m"] = .04; s = pick(S, "sill_top"); s["pos"][2] = s["half_size"][2] = .02; d = pick(S, "hall_door"); d["pos"][2] += .014; d["half_size"][2] -= .014; y["parts"][0]["size_wh_m"][1] -= .028; save(p, y, S)


@reason("drop")
def trench_across_the_study(p):
    y, S = sound(); T = [[5.2, 0], [6.2, 0], [6.2, 5], [5.2, 5]]; S = [s for s in S if not (s.get("role") == "floor" and s["mat"] == "floor" and s["pos"][2] < 0)] + floor(GROUND, [T], 0); y["storeys"][0]["holes"] = [T]
    y["drops"][0] = dict(name="trench", storey="ground", line=T + T[:1], depth_m=None, guard="none"); y["rooms"][1]["outline"] = [[6.2, 0], [8, 0], [8, 5], [6.2, 5]]; y["rooms"].append(dict(name="anteroom", storey="ground", outline=[[4, 0], [5.2, 0], [5.2, 5], [4, 5]])); save(p, y, S)


@reason("too narrow: 35 cm free, needs 48 cm")
def gap_of_35_cm(p):
    y, S = sound(); S += [box(5.2, 5.3, 0, 2.5, 0, 2.6, "wall", "wall"), box(5.2, 5.3, 2.85, 5, 0, 2.6, "wall", "wall")]; y["rooms"][1]["outline"] = [[5.3, 0], [8, 0], [8, 5], [5.3, 5]]; save(p, y, S)


@reason("step too high: 120 mm, crosses 26 mm")
def gap_of_42_cm_beside_a_raised_floor(p):
    """The robot's feet would fit, its width does not: to its map the raised floor is an obstacle (decision 242a)."""
    y, S = sound(); S.append(box(5.0, 6.0, 0.42, 5, 0, .12, "wood", "floor", name="podium")); O = [[5.0, .42], [6.0, .42], [6.0, 5], [5.0, 5]]; y["level_changes"].append(dict(name="podium", storey="ground", kind="raised", outline=O, height_m=.12))
    y["rooms"][1]["outline"] = [[6.0, 0], [8, 0], [8, 5], [6.0, 5]]; y["rooms"].append(dict(name="anteroom", storey="ground", outline=[[4, 0], [6.0, 0], [6.0, 5], [4, 5]])); save(p, y, S)


@reason("ramp, which the robot's map cannot use yet")
def hump_across_the_study(p):
    """Two ramps back to back, 7 cm high, from wall to wall."""
    y, S = sound(); y["rooms"][1]["outline"] = [[6.2, 0], [8, 0], [8, 5], [6.2, 5]]; y["rooms"].append(dict(name="anteroom", storey="ground", outline=[[4, 0], [5.2, 0], [5.2, 5], [4, 5]]))
    for n, a, b in (("hump_west", 5.2, 5.7), ("hump_east", 6.2, 5.7)):
        S.append(dict(owner="static", type="convex", pos=[0, 0, 0], points=[[x, yy, z] for yy in (0, 5) for x, z in ((a, -.01), (b, -.01), (a, .001), (b, .07))], role="floor", name=n, mat="wood"))
        y["level_changes"].append(dict(name=n + "_ramp", storey="ground", kind="ramp", outline=[[min(a, b), 0], [max(a, b), 0], [max(a, b), 5], [min(a, b), 5]], height_m=.07, ramp=dict(from_m=0, to_m=.07, up_dir=[1 if b > a else -1, 0])))
    save(p, y, S)


@reason("stairs", "attic")
def loft_only_by_stairs(p): save(p, *sound())


def main():
    out = Path(sys.argv[1]); save(out / "sound", *sound())
    for n, (rule, f) in FAULTS.items(): f(out / n)
    for n, (_, _, f) in REASONS.items(): f(out / n)
    print(f"{out}: sound, {len(REASONS)} with an unreachable place, and {len(FAULTS)} with one fault each")


if __name__ == "__main__":
    main()
