"""sim/flight.py and sim/contacts.py (SPEC_CHANGING_HOME 5a.2, 5a.6) on a tiny scene: a ball for the robot, a hinged door, a wall and a
box that is not part of the house.

    .venv/Scripts/python.exe tests/test_flight_contacts.py       (or pytest)
"""
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sensors.base import Sample
from sensors.replay import metadata, replay
from sim.contacts import ContactLog
from sim.flight import FlightRecorder

XML = """<mujoco><option gravity="0 0 0"/><worldbody>
  <geom name="floor" type="plane" size="5 5 .1" pos="0 0 -1"/>
  <body name="robot"><freejoint/><geom name="ball" type="sphere" size=".1" mass="5"/></body>
  <body name="leaf" pos="1 -.4 0"><joint name="leaf" type="hinge" axis="0 0 1"/><geom name="leaf" type="box" size=".02 .4 .4" pos="0 .4 0" mass="2"/></body>
  <geom name="wall" type="box" size=".1 .5 .5" pos="-1 0 0"/>
  <body name="crate" pos="0 1 0"><geom name="crate" type="box" size=".2 .1 .2"/></body>
</worldbody></mujoco>"""


def world(v):
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    g = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(m.ngeom)}
    sn = SimpleNamespace(m=m, d=d, robot=SimpleNamespace(geoms={g["ball"]}), new_geoms={g["crate"]}, movable_geoms=[g["leaf"]],
                         floor_geoms={g["floor"]})
    d.qvel[:3] = v
    log = ContactLog(sn)
    for k in range(1500):
        mujoco.mj_step(m, d); log.step()
        if k % 20 == 19:
            log.tick()
    return log.summary(), d


def test_classes():
    for v, cls, pair in (((1, 0, 0), "movable_part", "robot->leaf"), ((-1, 0, 0), "static_house", "robot->world"),
                         ((0, 1, 0), "new_obstacle", "robot->crate")):
        s, _ = world(v)
        assert s["ticks"][cls] >= 1 and list(s["pairs"][cls]) == [pair], s
        assert all(n == 0 for c, n in s["ticks"].items() if c != cls), s
        assert (list(s["moved"]) == ["leaf"]) == (cls == "movable_part"), s
    s, d = world((1, 0, 0))
    e = s["moved"]["leaf"]
    assert e["unit"] == "deg" and e["max"] > 5 and abs(e["end"] - math.degrees(d.qpos[7])) < 0.1, e
    s, _ = world((0, 0, -1))                                          # the floor is not a contact
    assert not any(s["ticks"].values()), s


def test_recorder_keeps_the_last_30_s():
    with tempfile.TemporaryDirectory() as tmp:
        fr = FlightRecorder(tmp, "case__r0", meta=dict(case=dict(name="case")), enc_names=["a"])
        d = SimpleNamespace(time=0.0, qpos=np.arange(7.0), qvel=np.zeros(6)); w = SimpleNamespace(bq=0, cmd=np.array([0.4, 0, 0]))
        def run(t0, t1):
            for t in np.arange(t0, t1, 0.02):
                d.time = float(t)
                fr.samples([Sample("torso_imu/gyro", d.time, d.time, d.time + 0.001, np.array([t, 0.0, 0.0]))])
                fr.truth(d, w)
                fr.tick(d.time, est=dict(x=1.0, y=2.0, yaw=0.0, cov=[0.0] * 9, sigma=0.01, status="ok", vision_age=0.0), nav=dict(tof_range=math.inf))
        run(0.0, 50.0)
        assert len(fr.seg) <= 9, "old segments are deleted"
        fr.trigger("fell", 50.0, "it\nfell"); fr.trigger("fell", 50.1, "again")
        run(50.0, 52.0)
        assert len(fr.saved) == 1, "one file per kind, written 1 s after the trigger"
        fr.close()
        f = Path(fr.saved[0]["file"])
        assert sorted(p.name for p in Path(tmp).iterdir()) == ["case__r0__fell.mcap", "case__r0__fell.txt"], "temporary files are gone"
        assert f.with_suffix(".txt").read_text() == "it fell\n"
        t = [s.t_sample for s in replay(f)]
        assert abs(t[0] - 20.0) < 0.03 and abs(t[-1] - 51.0) < 0.05, (t[0], t[-1])
        assert np.allclose(np.diff(t), 0.02), "no gap or repeat at the segment borders"
        n = fr.saved[0]["topics"]
        assert {"/estimate", "/truth/pose", "/truth/command", "/truth/state", "/nav/state", "/event"} <= set(n), n
        assert metadata(f)["flight"]["kind"] == "fell"


def test_no_failure_leaves_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        fr = FlightRecorder(tmp, "ok"); fr.event(0.1, "planned"); fr.close()
        assert not fr.saved and not list(Path(tmp).iterdir())


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print(f"{name}: OK")
