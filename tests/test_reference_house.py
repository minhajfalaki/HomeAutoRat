"""What the reference house showed in 6e: things the flat does not have (SPEC_HOUSE_STANDARD 6e). Builds the house first if it is not built.

    .venv/Scripts/python.exe tests/test_reference_house.py       (or pytest)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from sim.house import House  # noqa: E402
from sim.nav_bridge import geom_boxes, house_data, model_pose, passage_doors, _face  # noqa: E402

H = House("reference"); _M: list = []


def model():
    if not _M:
        if not H.sensors.exists():
            subprocess.run([sys.executable, str(ROOT / "tools/house/build.py"), str(H.dir)], check=True)
        _M.append(mujoco.MjModel.from_xml_path(str(H.sensors)))
    return _M[0]


def test_a_door_of_another_storey_is_no_doorway_here():
    m = model(); man = house_data(H); here = {p.name for p in passage_doors(m, man, (0.05, 0.85))}
    hinged = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)}
    assert {"kitchen_door", "terrace_slider"} <= here and "attic_door" in hinged and "attic_door" not in here, here


def test_a_framed_glass_door_is_not_taken_for_a_solid_one():
    """The frame is a ring: its bounding box is the whole leaf, what can be seen of it is a small part."""
    m = model(); b = m.body("terrace_slider").id; f = []
    for g in range(m.ngeom):
        if m.body_weldid[m.geom_bodyid[g]] == m.body_weldid[b] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and not m.geom_contype[g]:
            box = float(np.prod(np.sort(m.geom_aabb[g][3:])[1:])); f.append(_face(m, g) / box)
    assert f and min(f) < 0.5, f


def test_a_round_thing_is_round_on_the_map():
    m = model(); d = model_pose(m); g = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and m.geom_contype[g] and m.geom_size[g][0] > 0.2)
    P = geom_boxes(m, d, [g]).footprints()[0]; r = np.hypot(*(P - d.geom_xpos[g][:2]).T); assert len(P) > 8 and r.max() < 1.02 * m.geom_size[g][0], (len(P), r.max())


def test_loose_furniture_is_in_the_map_the_robot_finds_its_place_with():
    import yaml
    from perception.mapmatch import ReferenceMap
    P = np.asarray(ReferenceMap.load(H.map).P); m = model(); d = model_pose(m); y = yaml.safe_load(open(H.dir / "house.yaml", encoding="utf-8")); n = 0
    for f in y["furniture"]:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f["name"])
        if b < 0: continue
        B = geom_boxes(m, d, [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]])
        if not len(B): continue
        q = np.einsum("nji,nkj->nki", B.rot, P[None] - B.centre[:, None]); assert (np.abs(q) <= B.half[:, None] + 0.03).all(-1).any(0).sum() > 100, f["name"]; n += 1
    assert n >= 3, n


def test_the_access_report_is_the_robots_own_map():
    """The same free places from the start, in the report made from the house files and on the map the robot walks by (decision 242a: a raised floor the robot keeps away from)."""
    from access import Access, limits
    from ground import Ground
    from package import House as Package
    from robot.walker import Walker
    from sim.nav_bridge import SceneNav
    h = Package(H.dir); h.load_geometry(); a = Access(h, Ground(h, next(s for s in h.y["storeys"] if s["name"] == h.y["start"]["storey"])), limits()); x, y = h.y["start"]["pos"][:2]; m = model(); d = mujoco.MjData(m)
    cm = SceneNav(m, d, Walker(m, d, spawn_pos=[x, y, 0.0], spawn_yaw=0), manifest=house_data(H)).map.current(contact=True)[1]; R = a.reach(a.free()); iy, ix = cm.spec.cell_of(x, y); W = cm.comp == cm.comp[iy, ix]
    assert cm.spec == a.nm.spec and not cm.blocked[iy, ix]; off = (R ^ W).sum() * cm.spec.res ** 2; assert W.sum() * cm.spec.res ** 2 > 30 and off < 0.1, off


def test_the_house_passes_its_own_check():
    r = subprocess.run([sys.executable, str(ROOT / "tools/house/check.py"), str(H.dir)], capture_output=True, text=True); assert r.returncode == 0 and "PASSED" in r.stdout, r.stdout[-1500:] + r.stderr[-500:]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok  ", k)
