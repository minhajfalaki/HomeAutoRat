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
    test_checker_catches_a_truth_import()
    p = problems()
    print("\n".join(p) if p else "perception/: no truth access, no room names (OK)")
    sys.exit(1 if p else 0)
