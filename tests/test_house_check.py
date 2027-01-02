"""tools/house/check.py (SPEC_HOUSE_STANDARD 6b): a sound house passes, every house with one fault is refused for that fault and no other, and the access report names the right reason.

    .venv/Scripts/python.exe tests/test_house_check.py       (or pytest); about 40 s, four processes
"""
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/house")]

from access import limits, said
from check import check
from sample_houses import FAULTS, REASONS, save, sound
from schema import errors

_done = {}


def _run(job):
    n, d = job; p = Path(d) / n
    save(p, *sound()) if n == "sound" else (FAULTS[n][1] if n in FAULTS else REASONS[n][2])(p)
    return n, check(p, draw=n == "sound"), sorted(q.name for q in (p / "report").iterdir())


def results():
    """Every sample house, checked once."""
    if not _done:
        with tempfile.TemporaryDirectory() as d, ProcessPoolExecutor(4) as ex:
            _done.update({n: (r, files) for n, r, files in ex.map(_run, [(n, d) for n in ["sound", *FAULTS, *REASONS]])})
    return _done


def broken(r): return sorted({f["rule"] for f in r["findings"] if f["level"] == "error"})


def test_the_sound_house_passes():
    r, files = results()["sound"]
    assert r["result"] == "passed" and r["level"] == 2, r["findings"]
    assert {f["rule"] for f in r["findings"]} == {"A3"}, r["findings"]                    # its surfaces are plain colours
    assert files == ["check.json", "floor_ground.png"]
    assert {e["room"]: e["status"] for e in r["access"]["rooms"]} == {"hall": "reachable", "study": "reachable by pushing a door", "attic": "not reachable"}


def test_each_fault_is_refused_for_its_own_rule():
    bad = {n: (rule, broken(results()[n][0])) for n, (rule, _) in FAULTS.items() if results()[n][0]["result"] != "refused" or broken(results()[n][0]) != [rule]}
    assert not bad, bad


def test_every_finding_says_what_and_how_to_fix_it():
    for n, (r, _) in results().items():
        assert all(f["what"] and f["message"] and f["fix"] for f in r["findings"]), n


def test_unreachable_places_pass_and_have_the_right_reason():
    for n, (text, room, _) in REASONS.items():
        r = results()[n][0]; e = next(e for e in r["access"]["rooms"] if e["room"] == room)
        assert r["result"] == "passed", (n, r["findings"])
        assert e["status"] == "not reachable" and [said(w) for w in e["why"]] == [text], (n, e)


def test_robot_limits_are_those_of_the_robot():
    if not (ROOT / "model/bhl/berkeley_humanoid_lite.xml").exists(): return print("skipped: no robot model here")
    import mujoco
    from step_bench import XML, box
    from robot.walker import Walker
    from sim.nav_bridge import robot_geometry
    m = mujoco.MjModel.from_xml_string(XML.format(robot=(ROOT / "model/bhl/berkeley_humanoid_lite.xml").as_posix(), floor=box(-3, 3, -3, 3, 0))); w = Walker(m, mujoco.MjData(m), spawn_pos=[0, 0, 0.0], spawn_yaw=0)
    f = robot_geometry(m, w).footprint; lim = limits()
    assert w.robot == lim["robot"] and all(abs(getattr(f, k) - v) < 0.002 for k, v in lim["footprint"].items()), (w.robot, f)


def test_a_house_file_has_no_place_for_robot_limits():
    S = json.load(open(ROOT / "docs/house/house.schema.json", encoding="utf-8")); y = json.loads(json.dumps(sound()[0])); assert not errors(y, S)
    for k in ("nav_tight_passages", "robot", "footprint", "step_m"): assert errors({**y, k: 1}, S), k


def test_the_small_schema_reader_agrees_with_jsonschema():
    try: import jsonschema
    except ImportError: return print("skipped: jsonschema is not installed")
    import random
    S = json.load(open(ROOT / "docs/house/house.schema.json", encoding="utf-8")); V = jsonschema.Draft202012Validator(S); rnd = random.Random(0); y0 = json.loads(json.dumps(sound()[0])); n = [0, 0]
    for _ in range(1500):
        y = json.loads(json.dumps(y0)); at = y
        while True:                                                       # change one thing somewhere
            k = rnd.choice(list(at) if isinstance(at, dict) else range(len(at)))
            if isinstance(at[k], (dict, list)) and at[k] and rnd.random() < 0.8: at = at[k]; continue
            c = rnd.randrange(3)
            if c == 0: del at[k]
            elif c == 1: at[k] = rnd.choice([None, -1, 0, 1, 2.5, "", "x y", "wall", True, [], {}])
            elif isinstance(at, dict): at["extra"] = 1
            break
        ok = V.is_valid(y); n[ok] += 1; assert ok == (not errors(y, S)), (k, errors(y, S), [e.message for e in V.iter_errors(y)])
    assert min(n) > 50, n


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f(); print("ok", name)
