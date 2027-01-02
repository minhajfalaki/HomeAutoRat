"""SPEC_PERCEPTION working rules 3 and 6, checked on the source of perception/:
  - no estimator reads the true pose: no import of the simulator side (sim, robot.walker, tools, nav_eval, the nav bridge),
    of mujoco's live data outside perception/robot.py's private model, or of replay with truth=True; no '/truth' topic and no
    'truth/' sample name anywhere in the package;
  - house-agnostic: no room names of this flat.

    .venv/Scripts/python.exe tests/test_perception_no_truth.py       (or pytest)
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "perception"
NAV = ("recovery.py", "navigator.py", "planner.py", "costmap.py", "navmap.py", "follower.py", "steps.py", "ground.py")      # 5e, 5f, 6c: what decides where to walk
FORBIDDEN_IMPORTS = ("sim", "robot", "tools", "nav_eval", "nav_bridge", "sensor_record")
ROOM_WORDS = ("living", "balcony", "hall", "guest", "bathroom", "master", "toilet", "kitchen", "kids")


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module, node.lineno


def problems() -> list[str]:
    out = []
    for f in sorted(PKG.rglob("*.py")):
        src = f.read_text(encoding="utf-8"); tree = ast.parse(src)
        for mod, ln in _imports(tree):
            if mod.split(".")[0] in FORBIDDEN_IMPORTS:
                out.append(f"{f.name}:{ln} imports {mod}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "replay":
                for kw in node.keywords:
                    if kw.arg == "truth" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        out.append(f"{f.name}:{node.lineno} calls replay(truth=...)")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith(("/truth", "truth/")):
                    out.append(f"{f.name}:{node.lineno} names a truth topic: {node.value!r}")
        code = re.sub(r'(""".*?"""|#.*)', "", src, flags=re.S).lower()       # identifiers and strings, not prose
        for w in ROOM_WORDS:
            if re.search(rf"\b{w}", code):
                out.append(f"{f.name}: mentions the room word {w!r}")
    return out


def test_no_truth_and_house_agnostic():
    p = problems()
    assert not p, "\n".join(p)


def test_door_layer_and_map_have_no_simulator():
    """5c: the door layer may not import mujoco at all, and nav/ and perception/ never name a joint position outside the two known places
    (nav/pose.py: the true-pose source of the scoring runs; perception/robot.py: its private model of the robot)."""
    tree = ast.parse((PKG / "doors.py").read_text(encoding="utf-8"))
    assert {m.split(".")[0] for m, _ in _imports(tree)} <= {"__future__", "dataclasses", "math", "numpy"}
    for f in [*PKG.rglob("*.py"), *(ROOT / "nav").rglob("*.py")]:
        code = re.sub(r'(""".*?"""|#.*)', "", f.read_text(encoding="utf-8"), flags=re.S)
        assert "qpos" not in code or f.name in ("pose.py", "robot.py"), f"{f.name} reads qpos"
    # the bridge's map callback and its door models draw from the private copy, not from the running simulation
    src = (ROOT / "sim" / "nav_bridge.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name in ("_movable", "passage_doors", "door_models", "fixed_part_points", "fixed_glass", "house_marks"):
            text = ast.get_source_segment(src, node)
            assert "self.d." not in text and "self.d," not in text and "d.qpos" not in text.replace("_belief.qpos", ""), node.name


def test_what_decides_where_to_walk_has_no_simulator():
    """5e: nav/ reaches the world only through what it is handed: no import of the simulator side, no truth topic, no room of this flat. The callables it is handed
    (sim/nav_bridge.py: recovery) come from the layers, not from the running simulation."""
    for n in NAV:
        src = (ROOT / "nav" / n).read_text(encoding="utf-8"); code = re.sub(r'(""".*?"""|#.*)', "", src, flags=re.S)
        assert not [m for m, _ in _imports(ast.parse(src)) if m.split(".")[0] in (*FORBIDDEN_IMPORTS, "mujoco")], n
        assert "truth" not in code and "new_bodies" not in code, n
        assert not [w for w in ROOM_WORDS if re.search(rf"\b{w}", code.lower())], n
    src = (ROOT / "sim" / "nav_bridge.py").read_text(encoding="utf-8"); f = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "recovery")
    text = re.sub(r'(""".*?"""|#.*)', "", ast.get_source_segment(src, f), flags=re.S)
    assert "self.d" not in re.sub(r"self\.door", "", text) and "qpos" not in text and "mocap" not in text and "true_q" not in text, text


def test_checker_catches_a_truth_import(tmp_path=None):
    """The check itself works: a planted file that imports the simulator is caught."""
    bad = PKG / "_planted_check.py"
    bad.write_text("from sim.nav_bridge import SceneNav\nx = '/truth/pose'\n", encoding="utf-8")
    try:
        p = problems()
    finally:
        bad.unlink()
    assert any("imports sim.nav_bridge" in s for s in p) and any("/truth/pose" in s for s in p)


if __name__ == "__main__":
    test_checker_catches_a_truth_import(); test_door_layer_and_map_have_no_simulator(); test_what_decides_where_to_walk_has_no_simulator()
    p = problems()
    print("\n".join(p) if p else "perception/: no truth access, no room names (OK)")
    sys.exit(1 if p else 0)
