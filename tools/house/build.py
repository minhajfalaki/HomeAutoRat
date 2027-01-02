"""Makes everything the programs need from a house package (docs/house/STANDARD.md, SPEC_HOUSE_STANDARD 6d).

    .venv/Scripts/python.exe tools/house/build.py <name or path> [--only collision scenes picture map web]

  collision   build/house.xml                    solid shapes, moving parts, loose things; build/test_actuators.xml and build/scene_test.xml for the door test page
  scenes      build/scene_robot.xml              the house with the robot
              build/scene_sensors.xml            the same with the robot's sensors and the picture the camera sees; scene_sensors_nav.xml without the picture
  picture     build/house_cam.xml, mjvis/, scene_cam.xml      what the camera sees, from visual.glb
  map         build/map.ply, map.json            surfaces for finding the position (4e)
  web         build/web/                         files for the web page; `npm run sync` in web/ puts them there
Reads house.yaml, collision.json, visual.glb and, if there is one, visual_web.glb (a smaller copy for the web page). Writes only to build/. Does not judge the house: that is check.py. The robot itself (model/bhl/, model/bhl_sensors.xml) comes from
tools/bhl/setup_upstream.py and tools/11_sensor_scene.py."""
from __future__ import annotations

import argparse, itertools, json, math, os, shutil, sys, time
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
from package import CORNERS, rot  # noqa: E402
from schema import errors  # noqa: E402
from sim.house import House  # noqa: E402

STEPS = ("collision", "picture", "scenes", "map", "web")          # in this order: the scenes include the picture
POLICY = ROOT / "third_party/Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml"; ROBOT, SENSORS = ROOT / "model/bhl/berkeley_humanoid_lite.xml", ROOT / "model/bhl_sensors.xml"
FRICTION = 0.8; NEAR = 0.03                # m: fronts closer than this to each other do not collide, their knobs and edges would catch
ACT_WN = 25.0                              # test actuators, rad/s; force cap = effective inertia x ACT_AMAX (rad/s2, m/s2)
ACT_AMAX = {"hinge": 40.0, "slide": 15.0}
COLOUR = dict(floor=".6 .6 .6 1", step=".55 .62 .5 1", wood=".7 .5 .3 1", glass=".6 .8 .9 .5", steel=".75 .75 .78 1")
f = lambda v: ("%.4f" % v).rstrip("0").rstrip(".") if v != 0 else "0"
vec = lambda v: " ".join(f(float(x)) for x in v)
vecg = lambda v: " ".join("%.6g" % x for x in v)


def load(h: House) -> tuple[dict, list]:
    """house.yaml and the shapes; stops if they do not fit their schemas."""
    y = yaml.safe_load(open(h.need(h.yaml), encoding="utf-8")); c = json.load(open(h.need(h.dir / "collision.json"), encoding="utf-8"))
    for what, x, s in (("house.yaml", y, "house"), ("collision.json", c, "collision")):
        e = errors(x, json.load(open(ROOT / f"docs/house/{s}.schema.json", encoding="utf-8")))
        if e: sys.exit(f"{what} does not fit its schema, {len(e)} places. See: tools/house/check.py {h.dir}")
    return y, c["shapes"]


def corners(s: dict) -> np.ndarray:
    """The corners of a shape, of its bounding box for a cylinder, in the house frame."""
    P = np.array(s["points"], float) if s["type"] == "convex" else CORNERS * (s["half_size"] if s["type"] == "box" else [s["radius"], s["radius"], s["half_height"]])
    return P @ rot(s.get("quat", [1, 0, 0, 0])).T + s["pos"]


def inertial(s: dict, mass: float, off, I=None) -> tuple[str, np.ndarray, np.ndarray]:
    """A uniform box as large as shape s, or the moments I where the house gives them: (element, its middle from `off`, inertia matrix in the house frame)."""
    slant = s["type"] == "box" and "quat" in s; R = rot(s["quat"]) if slant else np.eye(3); turn = ' quat="' + vecg(s["quat"]) + '"' if slant else ""          # the moments are about the leaf's own axes
    P = corners(s); c = np.asarray(s["pos"], float) if s["type"] == "box" else (P.max(0) + P.min(0)) / 2
    h = np.asarray(s["half_size"], float) if s["type"] == "box" else np.ptp(P, axis=0) / 2; rel = c - off; I = np.array(I if I else [mass / 12 * ((2 * h[1]) ** 2 + (2 * h[2]) ** 2), mass / 12 * ((2 * h[0]) ** 2 + (2 * h[2]) ** 2), mass / 12 * ((2 * h[0]) ** 2 + (2 * h[1]) ** 2)])
    return f'<inertial pos="{vec(rel)}" mass="{mass:.6g}" diaginertia="{vecg(I)}"{turn}/>', rel, R @ np.diag(I) @ R.T


def collision(h: House, y: dict, shapes: list) -> str:
    # The first shape of a part is its leaf or front; what follows is handles, bins and the like (STANDARD.md, D7).
    own: dict = {}; asset = []; [own.setdefault(s["owner"], []).append((i, s)) for i, s in enumerate(shapes)]; mu_floor = y["surfaces"].get("floor_friction", FRICTION); parts = [p for p in y["parts"] if p["name"] in own]
    def geom(i, s, off, rgba, mu=FRICTION):
        a = {"box": lambda: f'type="box" size="{vec(s["half_size"])}"', "cylinder": lambda: f'type="cylinder" size="{f(s["radius"])} {f(s["half_height"])}"', "convex": lambda: f'type="mesh" mesh="solid_{i}"'}[s["type"]]()
        pos = np.asarray(s["pos"], float)
        if s["type"] == "convex":                                 # MuJoCo puts a mesh with its own middle at pos, and mesh and pos agree if the vertices are given from the same place
            asset.append(f'<mesh name="solid_{i}" inertia="shell" vertex="{vecg(np.ravel(s["points"]))}"/>')
        name = "name=" + quoteattr(s["name"]) + " " if "name" in s else ""; quat = ' quat="' + vecg(s["quat"]) + '"' if "quat" in s else ""; fric = "" if mu == FRICTION else f' friction="{mu:g} 0.01 0.001"'
        return f'<geom {name}{a} pos="{vec(pos - off)}"{quat} rgba="{rgba}" group="3"{fric}/>'
    sp = y["start"]["pos"]; L = [f'<mujoco model={quoteattr(y["name"])}>', "  <!-- GENERATED by tools/house/build.py from house.yaml and collision.json. Do not edit by hand. Solid shapes only (group 3). -->", '  <compiler angle="radian" autolimits="false" inertiafromgeom="auto"/>',
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>', f'  <default><geom contype="1" conaffinity="1" condim="3" friction="{FRICTION:g} 0.01 0.001"/></default>', "@asset", "  <worldbody>",
        f'    <site name="robot_spawn" pos="{vec([*sp, next(s["floor_z"] for s in y["storeys"] if s["name"] == y["start"]["storey"])])}" size="0.05" rgba="0 1 0 0.5"/>']
    L += ["    " + geom(i, s, np.zeros(3), COLOUR.get(s.get("role"), ".5 .5 .55 1"), mu_floor if s.get("role") in ("floor", "step") else FRICTION) for i, s in own.get("static", [])]; act, first = [], []
    for p in parts:
        n = p["name"]; S = [s for _, s in own[n]]; off = np.round(np.asarray(p["pivot"] if p.get("pivot") else S[0]["pos"], float), 4); mass = float(p.get("mass") or 1.0); el, rel, I = inertial(S[0], mass, off, p.get("inertia")); L.append(f'    <body name={quoteattr(n)} pos="{vec(off)}">')
        if p["kind"] != "fixed":
            ax = np.asarray(p["axis"], float) * p["open_sign"]; turn = np.radians if p["kind"] == "hinge" else float; lo, hi = (float(turn(v)) for v in p["range"]); hi = max(hi, 0.001) if lo == 0 else hi; d = lambda k: f(p.get(k) or 0.0)
            L.append(f'      <joint name={quoteattr(n)} type="{p["kind"]}" axis="{vec(ax)}" limited="true" range="{f(lo)} {f(hi)}" damping="{d("damping")}" frictionloss="{d("frictionloss")}" armature="{f(p.get("armature", 0.01))}" stiffness="{d("stiffness")}" springref="{d("springref")}"/>')
            u = ax / np.linalg.norm(ax); J = (u @ I @ u + mass * (rel @ rel - (rel @ u) ** 2) if p["kind"] == "hinge" else mass) + p.get("armature", 0.01)
            act.append(f'    <position name="{n}_act" joint="{n}" kp="{J * ACT_WN ** 2:.4g}" kv="{2 * J * ACT_WN:.4g}" ctrllimited="true" ctrlrange="{f(lo)} {f(hi)}" forcelimited="true" forcerange="-{max(J * ACT_AMAX[p["kind"]], 10.0):.4g} {max(J * ACT_AMAX[p["kind"]], 10.0):.4g}"/>')
            first.append(f'    <numeric name="initial:{n}" data="{f(min(max(float(turn(p["initial_value"])), lo), hi))}"/>')
        L += ["      " + el] + ["      " + geom(i, s, off, COLOUR.get(p.get("material"), COLOUR["wood"])) for i, s in own[n]]
        if p.get("handle_site"): L.append(f'      <site name="{n}_handle" pos="{vec(np.asarray(p["handle_site"], float) - off)}" size="0.012" rgba="1 0.9 0 1"/>')
        L.append("    </body>")
    for q in [*y.get("furniture", []), *y.get("objects", [])]:                    # loose: they stand where the house says and move when something pushes them
        n = q["name"]; S = [s for _, s in own.get(n, [])]
        if not S: continue
        P = np.vstack([corners(s) for s in S]); off = np.round([*(P.min(0) + P.max(0))[:2] / 2, P[:, 2].min()], 4)
        L += [f'    <body name={quoteattr(n)} pos="{vec(off)}">', f'      <freejoint name={quoteattr(n)}/>', "      " + inertial(max(S, key=lambda s: np.prod(np.ptp(corners(s), axis=0))), float(q["mass"]), off)[0], *("      " + geom(i, s, off, ".6 .5 .4 1", q.get("friction", FRICTION)) for i, s in own[n]), "    </body>"]
    L += ["  </worldbody>", "  <contact>"]
    box = {p["name"]: (lambda P: (P.min(0), P.max(0)))(corners(own[p["name"]][0][1])) for p in parts}; ways = {p["name"] for p in parts if p.get("passage")}; slides = {p["name"] for p in parts if p["kind"] == "slide" and p.get("passage")}
    for a, b in itertools.combinations(box, 2):                                    # neighbouring fronts; and the panels of a sliding door, which pass each other. No other door one walks through
        gap = np.maximum(np.maximum(box[a][0] - box[b][1], box[b][0] - box[a][1]), 0).max()
        if gap < NEAR and (not {a, b} & ways or a in slides and b not in ways - slides or b in slides and a not in ways - slides): L.append(f'    <exclude body1="{a}" body2="{b}"/>')
    for p in parts: L += [f'    <exclude body1="{p["name"]}" body2="{o}"/>' for o in p.get("ignore_contact_with", [])]
    L += ["  </contact>", "  <custom>", *first, "  </custom>", "</mujoco>"]; L[L.index("@asset")] = f'  <asset>{"".join(asset)}</asset>' if asset else "  <asset/>"; (h.build / "house.xml").write_text("\n".join(L) + "\n", encoding="utf-8")
    (h.build / "test_actuators.xml").write_text("\n".join(["<mujoco>", "  <!-- GENERATED by tools/house/build.py. Only for the door test page: in a scene with the robot the parts are passive. -->", "  <actuator>", *act, "  </actuator>", "</mujoco>"]) + "\n", encoding="utf-8")
    h.test.write_text('<mujoco model="house_test">\n  <include file="house.xml"/>\n  <include file="test_actuators.xml"/>\n</mujoco>\n', encoding="utf-8"); return f"{len(shapes)} shapes, {len(parts)} parts, {len(act)} of them moving"


def scenes(h: House, y: dict) -> str:
    """The robot at the start, turned as the house says. Contacts between moving parts and the walls are off: the ranges are free of them (check.py, D4), and they were 85% of the time of a step."""
    dt = float(yaml.safe_load(open(POLICY))["physics_dt"]); near = lambda p: Path(os.path.relpath(p, h.build)).as_posix() if p.drive == h.build.drive else p.as_posix(); a = math.radians(float(y["start"].get("yaw", 0))); m = mujoco.MjModel.from_xml_path(str(h.collision))
    turn = f' quat="{math.cos(a / 2):.9g} 0 0 {math.sin(a / 2):.9g}"' if a else ""; spot = vec(m.site_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot_spawn")]); parts = [p["name"] for p in y["parts"] if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"]) >= 0]
    for out, house, robot, more in ((h.robot, "house.xml", ROBOT, ""), (h.sensors, "house_cam.xml", SENSORS, '  <visual><global offwidth="1280" offheight="800"/></visual>\n'), (h.sensors_nav, "house.xml", SENSORS, "")):
        if not robot.exists(): sys.exit(f"{robot} is missing: tools/bhl/setup_upstream.py --mirror-only, then tools/11_sensor_scene.py")
        out.write_text(f'''<mujoco model="{out.stem}">
  <!-- GENERATED by tools/house/build.py. Do not edit by hand. Robot: Berkeley Humanoid Lite, CC BY-SA 4.0, see model/bhl/ATTRIBUTION.md; its sensors: config/sensors.yaml -->
  <include file="{house}"/>
  <option timestep="{dt:g}" integrator="Euler"/>
{more}  <asset><model name="bhl" file="{near(robot)}"/></asset>
  <worldbody>
    <frame name="robot_root" pos="{spot}"{turn}><attach model="bhl" body="base" prefix=""/></frame>
  </worldbody>
  <contact>
''' + "".join(f'    <exclude body1="world" body2="{n}"/>\n' for n in parts) + "  </contact>\n</mujoco>\n", encoding="utf-8")
    return f"start at {spot}, heading {math.degrees(a):g} deg"


def web(h: House, y: dict) -> str:
    """The files of the web page, under the names it knows (web/scripts/sync-assets.mjs copies them)."""
    w = h.web; (w / "model").mkdir(parents=True, exist_ok=True); x0, y0 = y["frame"]["origin_gltf_xz"]; cls = lambda p: "door" if p.get("passage") else "drawer" if p["kind"] == "slide" else "flap" if abs(p["axis"][2]) < 0.5 else "door"
    parts = {p["name"]: dict(cls=cls(p), kind=p["kind"], room=p.get("room"), status=p.get("status"), confidence=p.get("confidence")) for p in y["parts"] if p["kind"] in ("hinge", "slide")}
    json.dump(dict(frame=dict(x0=x0, y0=y0), parts=parts), open(w / "parts.json", "w"), indent=1); small = h.dir / "visual_web.glb"; shutil.copyfile(small if small.exists() else h.dir / "visual.glb", w / "apartment_visual.glb")
    names = {"house.xml": "apartment.xml", "test_actuators.xml": "apartment_test_actuators.xml", "scene_test.xml": "scene_test.xml", "scene_robot.xml": "scene_bhl_apartment.xml"}
    for a, b in names.items():
        t = (h.build / a).read_text(encoding="utf-8")
        for k, v in names.items(): t = t.replace(f'<include file="{k}"', f'<include file="{v}"')
        i = t.find('<model name="bhl" file="')
        if i >= 0: j = t.index('"', i + 24); t = t[:i + 24] + "bhl/berkeley_humanoid_lite.xml" + t[j:]
        (w / "model" / b).write_text(t, encoding="utf-8")
    return f"{len(parts)} parts, {sum(q.stat().st_size for q in w.rglob('*') if q.is_file()) / 1e6:.0f} MB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("house"); ap.add_argument("--only", nargs="+", choices=STEPS, default=STEPS); a = ap.parse_args()
    h = House(a.house); y, shapes = load(h); h.build.mkdir(exist_ok=True); print(f"{h.name}: {h.dir}")
    def picture():
        import visual; return visual.write(h.dir / "visual.glb", h.build, y["frame"]["origin_gltf_xz"])
    def cloud():
        import build_reference_map as B; r = B.write(h.build / "house_cam.xml", h.yaml, h.map); return f"{r['points']} points"
    todo = dict(collision=lambda: collision(h, y, shapes), picture=picture, scenes=lambda: scenes(h, y), map=cloud, web=lambda: web(h, y))
    for k in STEPS:
        if k in a.only: t = time.time(); r = todo[k](); print(f"  {k:10}{r}  ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
