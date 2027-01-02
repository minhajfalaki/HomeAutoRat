"""The owner's flat as a house package, houses/flat/ (SPEC_HOUSE_STANDARD 6d), from the files its own conversion makes (tools/build_all.sh). Reads those as they are and changes none.

    .venv/Scripts/python.exe tools/house/flat_package.py [--out houses/flat] [--force]
    .venv/Scripts/python.exe tools/house/build.py flat

Private: the folder is in .gitignore and is never committed. --force overwrites a package that is already there, with any change made in it by hand.
Nothing is made to look better than it is: the licence of the original model is `unknown`, and the checker's errors stay. Outlines of the rooms and the storey are rough, from the boundary of the crop and the room windows
of the detection.
Beside the three files of the standard: tight_passages.yaml (about the robot in this house, decisions 61 and 184) and visual_web.glb (the compressed picture for the web page)."""
from __future__ import annotations

import argparse, json, shutil, sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]; from build import inertial, vecg  # noqa: E402
OUT = ROOT / "houses/flat"
rect = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
ROOMS = dict(balcony=(3.2, 0.1, 6.6, 2.0), living=(3.2, 2.2, 6.4, 5.8), guest_bedroom=(0.15, 2.2, 3.1, 5.8), master_bedroom=(6.55, 2.2, 9.6, 5.75), hall=(3.2, 5.9, 6.4, 10.8), open_bathroom=(0.3, 6.0, 1.75, 7.4),
             kids_room=(0.3, 7.6, 3.1, 10.7), attached_toilet=(7.6, 5.95, 9.5, 7.4), kitchen=(7.55, 7.75, 9.6, 10.8))
LEVELS = [("open_bathroom_floor", "raised", (0.28, 5.97, 1.86, 7.41), 0.016), ("attached_toilet_floor", "raised", (7.55, 5.81, 9.55, 7.41), 0.016), ("balcony_sill", "sill", (3.43, 2.04, 4.78, 2.17), 0.026),
          ("balcony_rail", "sill", (4.79, 2.04, 6.3, 2.17), 0.047)]      # docs/floor_report.md; the rail: the half where the open slider stands

# invisible-begin
# The shells behind living_door_01 and _02: those doors are recorded as opening into the sideboard, so tools/06_build_mjcf.py puts the shells into the room, where nothing is to be seen (decision 246)
IN_THE_ROOM = ((5.52, 3.96, 0.08), (5.95, 4.67, 0.55))
def in_the_room(s) -> bool: return s["owner"] == "static" and s["type"] == "box" and abs(min(s["half_size"]) - 0.006) < 1e-4 and all(a <= p - h and p + h <= b for a, b, p, h in zip(*IN_THE_ROOM, s["pos"], s["half_size"]))
# invisible-end


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--force", action="store_true"); a = ap.parse_args(); out = Path(a.out)
    if (out / "house.yaml").exists() and not a.force: sys.exit(f"{out} holds a package already. --force overwrites it")
    man = yaml.safe_load(open(ROOT / "model/articulations.yaml", encoding="utf-8")); m = mujoco.MjModel.from_xml_path(str(ROOT / "model/apartment.xml")); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    name = lambda k, i: mujoco.mj_id2name(m, k, i); O = mujoco.mjtObj; names = {p["name"] for p in man["parts"]}; r4 = lambda v: [round(float(x), 5) for x in v]; shapes = []
    for g in range(m.ngeom):
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX; own = name(O.mjOBJ_BODY, int(m.geom_bodyid[g])); s = dict(owner=own if own in names else "static", type="box", pos=r4(d.geom_xpos[g]), half_size=r4(m.geom_size[g])); q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        if abs(q[0]) < 1 - 1e-9: s["quat"] = r4(q)
        n = name(O.mjOBJ_GEOM, g)
        if n: s["name"] = n
        if n and n.startswith("floor"): s["role"] = "floor" if s["pos"][2] + s["half_size"][2] <= 0.05 else "other"      # the higher ones are the feet of door frames
        shapes.append(s)
    shapes = [s for s in shapes if not in_the_room(s)]
    parts = []
    for p in man["parts"]:
        p = dict(p); j = mujoco.mj_name2id(m, O.mjOBJ_JOINT, p["name"])
        if p["kind"] != "fixed" and j < 0: p.update(kind="fixed", notes=f"{p.get('notes', '')}; was a {p['kind']} without a hinge line".strip("; "))
        elif j >= 0:
            hi = float(m.jnt_range[j][1]); hi = np.degrees(hi) if p["kind"] == "hinge" else hi; p.update(range=[0, round(hi, 4)], initial_value=round(min(float(p["initial_value"]), hi), 4))
        b = mujoco.mj_name2id(m, O.mjOBJ_BODY, p["name"])
        if b >= 0:                                                    # what the model has today and the rounded shapes do not give back exactly
            p.setdefault("mass", round(float(m.body_mass[b]), 3)); leaf = next(s for s in shapes if s["owner"] == p["name"]); I = [float(x) for x in vecg(m.body_inertia[b]).split()]
            if inertial(leaf, float(p["mass"]), np.zeros(3))[0].split("diaginertia")[1] != f'="{vecg(I)}"/>': p["inertia"] = I
        parts.append(p)
    have = {s["owner"] for s in shapes}; walls = [p["name"] for p in parts if p["name"] not in have]; parts = [p for p in parts if p["name"] in have]        # no hinge known: they are part of the walls today, in shapes and picture
    x0, y0 = man["frame"]["origin_gltf_xz"]; B = json.load(open(ROOT / "tools/boundary.json"))["polygon_xz"]; leaf = next(p for p in parts if p.get("passage") and p["kind"] == "hinge")
    sp = d.site_xpos[mujoco.mj_name2id(m, O.mjOBJ_SITE, "robot_spawn")]; sys.path.insert(0, str(ROOT / "tools")); from glb_read import GLB
    src = ROOT / "work/cam/visual_plain.glb"; glass = [t["name"] for t in GLB(src).materials if t.get("alphaMode") == "BLEND" and t.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1] * 4)[3] < 0.5]
    y = dict(schema=2, name="flat", title="The owner's flat", visibility="private", sources=[{"what": "model", "from": "raw/apartment_walkthrough.glb", "licence": "unknown"}, {"what": "textures", "from": "Poly Haven, ambientCG", "licence": "CC0-1.0"}],
             units="metres / degrees", frame=dict(origin_gltf_xz=[x0, y0], scale_check=[dict(what="height of the leaf of a room door", expected_m=2.05, measured_m=leaf["size_wh_m"][1])]), start=dict(storey="ground", pos=r4(sp[:2]), yaw=0),
             storeys=[dict(name="ground", floor_z=0, outline=[[round(a - x0, 3), round(y0 - b, 3)] for a, b in B])], rooms=[dict(name=n, storey="ground", outline=rect(*b)) for n, b in ROOMS.items()],
             level_changes=[dict(name=n, storey="ground", kind=k, outline=rect(*b), height_m=h) for n, k, b, h in LEVELS], drops=[], stairs=[], parts=parts, surfaces=dict(glass=glass, floor_friction=0.8), notes="Fronts whose hinge is not known, part of the walls: " + ", ".join(walls))
    y = json.loads(json.dumps(y, default=float))                      # plain numbers only, no numpy
    out.mkdir(parents=True, exist_ok=True); yaml.safe_dump(y, open(out / "house.yaml", "w", encoding="utf-8"), sort_keys=False, allow_unicode=True, width=200)
    (out / "collision.json").write_text('{"schema": 2, "shapes": [\n' + ",\n".join(json.dumps(s) for s in shapes) + "\n]}\n"); shutil.copyfile(src, out / "visual.glb"); shutil.copyfile(ROOT / "assets/apartment_visual.glb", out / "visual_web.glb")
    yaml.safe_dump(dict(note=man["nav_tight_passages"]["note"], regions=man["nav_tight_passages"]["regions"]), open(out / "tight_passages.yaml", "w", encoding="utf-8"), sort_keys=False, allow_unicode=True, width=200); print(f"{out}: {len(shapes)} shapes, {len(parts)} parts, glass {glass}")


if __name__ == "__main__":
    main()
