"""tools/house/build.py and sim/house.py on a sample house that is not the flat (SPEC_HOUSE_STANDARD 6d).

    .venv/Scripts/python.exe tests/test_house_build.py       (or pytest)
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import build as B  # noqa: E402
from package import House as Package  # noqa: E402
from sample_houses import box, save, sound  # noqa: E402
from sim.house import House  # noqa: E402

PY = sys.executable; TMP = Path(tempfile.mkdtemp(prefix="house_")); O = mujoco.mjtObj; _H: list = []


def sample() -> House:
    """The sample house with what the flat does not have: turned start, a door that swings both ways, a slanting solid, loose furniture. Built once."""
    if not _H:
        y, S = sound(); y["start"]["yaw"] = 90; y["parts"][0]["range"] = [-60, 90]; y["parts"][0]["initial_value"] = 45
        S.append(dict(owner="static", type="convex", points=[[-.3, 0, -.5], [.3, 0, -.5], [0, .4, -.5], [-.3, 0, .5], [.3, 0, .5], [0, .4, .5]], pos=[5, 4, .5], mat="wall", role="wall", name="wedge"))
        p = save(TMP / "sample", y, S); r = subprocess.run([PY, str(ROOT / "tools/house/build.py"), str(p)], capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr
        _H.append(House(p))
    return _H[0]


def model(f) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(f))


def test_all_files_are_there_and_all_scenes_compile():
    h = sample()
    for f in (h.collision, h.robot, h.sensors, h.sensors_nav, h.cam, h.test): assert model(f).nbody > 1, f
    assert h.map.exists() and {q.name for q in h.web.iterdir()} == {"apartment_visual.glb", "parts.json", "model"}


def test_every_solid_shape_is_where_the_package_says():
    h = sample(); p = Package(h.dir); p.load_geometry(); m = model(h.collision); d = mujoco.MjData(m); mujoco.mj_forward(m, d); own = lambda g: mujoco.mj_id2name(m, O.mjOBJ_BODY, int(m.geom_bodyid[g])).replace("world", "static"); left = list(range(m.ngeom)); assert m.ngeom == len(p.shapes)
    for s in p.shapes:
        lo, hi = s.V.min(0), s.V.max(0)
        def off(g):
            a = m.geom_aabb[g]; R = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g] + R @ a[:3]; e = np.abs(R) @ a[3:]; return max(np.abs(c - e - lo).max(), np.abs(c + e - hi).max())
        g = min((g for g in left if own(g) == s.owner), key=off); left.remove(g); assert off(g) < 0.003, (s.name, s.owner, off(g))
    # the wedge is a wedge: its corner of the bounding box is free, its middle is not
    ray = lambda x, y: mujoco.mj_ray(m, d, np.array([x, y, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, np.zeros(1, np.int32)); assert abs(ray(5, 4.1) - 1.0) < 0.002 and abs(ray(5.25, 4.35) - 2.0) < 0.002


def test_doors_open_the_right_way_and_both_ways():
    m = model(sample().collision); d = mujoco.MjData(m); j = m.joint("hall_door"); assert np.allclose(np.degrees(m.jnt_range[j.id]), [-60, 90], atol=0.01); from sim.scene import initial_state
    assert abs(np.degrees(initial_state(m)[int(m.jnt_qposadr[j.id])]) - 45) < 0.01
    for q in (-1.0, 1.0): d.qpos[m.jnt_qposadr[j.id]] = q; mujoco.mj_forward(m, d); assert (d.site("hall_door_handle").xpos[0] - 4.02) * q > 0.5          # sample: open_sign -1 about +z, the leaf along +y
    assert abs(m.body("hall_door").mass[0] - 21.8) < 1e-6


def test_the_robot_faces_the_way_the_house_says():
    h = sample()
    for f in (h.robot, h.sensors, h.sensors_nav):
        m = model(f); q = m.qpos0[m.jnt_qposadr[next(j for j in range(m.njnt) if m.jnt_type[j] == 0 and mujoco.mj_id2name(m, O.mjOBJ_BODY, int(m.jnt_bodyid[j])) == "base")]:][:7]; assert np.allclose(q[:2], [2, 1.6], atol=0.05) and np.allclose(q[3:], [2 ** -.5, 0, 0, 2 ** -.5], atol=1e-6), q


def test_furniture_is_loose_in_the_simulation_and_stands_on_the_map():
    code = """if 1:
        import sys, numpy as np, mujoco
        from sim.house import HOUSE; from sim.scene import load_scene; from sim.nav_bridge import SceneNav; from robot.walker import Walker; from sim.estimated import reference_map, nav_config
        m, d = load_scene(HOUSE.sensors); w = Walker(m, d); sn = SceneNav(m, d, w); sp = sn.map.spec; at = lambda x, y: bool(sn.map.static_occ[sp.cell_of(x, y)])
        assert at(2.6, 2.9) and not at(3.2, 2.0), "the stool"; assert [p.name for p in sn.doors] == ["hall_door"], sn.doors; assert not sn.passages
        assert sn.map.current()[1].blocked[sp.cell_of(7.1, .9)], "the hole"; assert len(reference_map(nav_config()).P if hasattr(reference_map(nav_config()), "P") else [1])
        j = int(m.body("stool").jntadr[0]); assert m.jnt_type[j] == 0; a = int(m.jnt_qposadr[j]); z = d.qpos[a + 2]; [mujoco.mj_step(m, d) for _ in range(400)]; assert abs(d.qpos[a + 2] - z) < .003, (z, d.qpos[a + 2])
        print("GOOD", sys.argv)"""
    r = subprocess.run([PY, "-c", code, "--house", str(sample().dir), "--other"], capture_output=True, text=True, cwd=ROOT); assert r.returncode == 0 and "GOOD ['-c', '--other']" in r.stdout, r.stdout + r.stderr


def test_choosing_a_house():
    show = [PY, "-c", "from sim.house import HOUSE; print(HOUSE.dir)"]; run = lambda *a, **e: subprocess.run([*show, *a], capture_output=True, text=True, cwd=ROOT, env={**{k: v for k, v in os.environ.items() if k != "ROBORAT_HOUSE"}, **e})
    p = str(sample().dir); assert run().stdout.strip().endswith("flat") and run("--house", p).stdout.strip() == p == run(f"--house={p}").stdout.strip() == run(ROBORAT_HOUSE=p).stdout.strip()
    r = run("--house", "nowhere"); assert r.returncode == 1 and "There is no house 'nowhere'" in r.stderr
    r = subprocess.run([PY, str(ROOT / "tools/lost_test.py"), "--house", p], capture_output=True, text=True, cwd=ROOT); assert r.returncode == 1 and "written for the house 'flat'" in r.stderr, r.stderr


def test_a_wrong_house_is_not_built():
    y, S = sound(); del y["start"]; p = save(TMP / "wrong", y, S); r = subprocess.run([PY, str(ROOT / "tools/house/build.py"), str(p)], capture_output=True, text=True); assert r.returncode == 1 and "check.py" in r.stderr and not (p / "build").exists(), r.stderr


def test_no_house_in_the_robot_code():
    """No room, door or file of a house in what runs on any house. The builder is meant for any house too."""
    words = r"\b(living|balcony|hall|guest|bathroom|master|toilet|kitchen|kids|apartment|flat/|door_0\d|articulations|scene_bhl)"; bad = []
    for f in [f for k in ("sim", "nav", "perception", "sensors", "robot") for f in (ROOT / k).rglob("*.py")] + [ROOT / "tools/house/build.py", ROOT / "tools/house/visual.py", ROOT / "tools/build_reference_map.py"]:
        code = re.sub(r'(""".*?"""|#.*)', "", f.read_text(encoding="utf-8"), flags=re.S)
        if f.name == "build.py": code = "\n".join(l for l in code.split("\n") if "apartment" not in l)              # the names the web page knows
        bad += [f"{f.relative_to(ROOT)}: {w}" for w in re.findall(words, code)]
    assert not bad, "\n".join(bad)


def test_a_private_house_is_never_committed():
    import yaml
    for p in ROOT.glob("houses/*/house.yaml"):
        if yaml.safe_load(open(p, encoding="utf-8")).get("visibility") != "public": assert subprocess.run(["git", "check-ignore", "-q", str(p)], cwd=ROOT).returncode == 0, p
    for x in ("houses/x/build/house.xml", "houses/x/report/a.md"): assert subprocess.run(["git", "check-ignore", "-q", x], cwd=ROOT).returncode == 0, x


if __name__ == "__main__":
    import shutil, traceback
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            try: f(); print("ok  ", n, flush=True)
            except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True); sys.exit(bool(bad))
