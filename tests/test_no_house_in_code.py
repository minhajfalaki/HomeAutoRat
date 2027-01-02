"""No house names and no places of a house in the robot's code: sensors/, perception/, nav/ and sim/ (SPEC_HOUSE_STANDARD, acceptance). The names are read from the house files
themselves, so a new house is covered without a change here.

    .venv/Scripts/python.exe tests/test_no_house_in_code.py       (or pytest)

Names: every `name` in house.yaml and its siblings (rooms, doors, drawers, furniture, stairs ...), the owners in collision.json, and the names of the houses. Looked for in code, strings
and the names of variables; in comments and docstrings only the names nobody uses as a plain word (with _ or a digit in them).
Places: two or three numbers in brackets that look like a position in metres. Numbers written in another way are not found."""
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("sensors", "perception", "nav", "sim")
WORDS = ("living", "balcony", "hallway", "guest", "bathroom", "bedroom", "toilet", "kitchen", "kids", "terrace", "attic", "apartment")     # also without any house file (the flat is private)

PLAIN = {"flat", "upper", "ground", "reference", "utility"}              # names of a house, a storey and a room that are also words of programming: only refused where they are a whole string
NO_PLACE = {"(0.3, 3.0)", "(0.6, 0.35, 0.20)", "(0.25, 4.0)"}            # looked at: ranges of distances and the steps of a search


def house_names() -> set[str]:
    out = set()
    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("name"), str): out.add(v["name"])
            for w in v.values(): walk(w)
        elif isinstance(v, list):
            for w in v: walk(w)
    for f in sorted((ROOT / "houses").glob("*/house.yaml")):
        walk(yaml.safe_load(open(f, encoding="utf-8"))); c = f.parent / "collision.json"
        if c.exists(): out |= {s["owner"] for s in json.load(open(c, encoding="utf-8"))["shapes"] if s.get("owner")} - {"static"}
    return out


def problems(src: str, name: str, names: set[str]) -> list[str]:
    out = []; special = {n for n in names if re.search(r"[_\d]", n)}; rx = lambda N: re.compile(r"(?<![A-Za-z0-9])(" + "|".join(sorted(map(re.escape, N), key=len, reverse=True)) + r")(?![A-Za-z0-9])", re.I) if N else re.compile(r"(?!)")
    every, odd, words = rx(names - PLAIN), rx(special), re.compile("|".join(WORDS), re.I); tree = ast.parse(src)
    docs = {(n.body[0].value.lineno, n.body[0].value.col_offset) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)}
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type not in (tokenize.NAME, tokenize.STRING, tokenize.COMMENT, getattr(tokenize, "FSTRING_MIDDLE", -1)): continue
        prose = t.type == tokenize.COMMENT or t.start in docs
        for hit in {m.group(0) for r in ((odd, words) if prose else (every, words)) for m in r.finditer(t.string)}: out.append(f"{name}:{t.start[0]} names {hit!r}{' (comment)' if prose else ''}")
        if t.type == tokenize.STRING and not prose and t.string.strip("'\"") in PLAIN & names: out.append(f"{name}:{t.start[0]} names {t.string}")
    num = lambda e: isinstance(e, ast.Constant) and type(e.value) in (int, float) or isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and num(e.operand)
    val = lambda e: -val(e.operand) if isinstance(e, ast.UnaryOp) else e.value
    for n in ast.walk(tree):
        if isinstance(n, (ast.Tuple, ast.List)) and len(n.elts) in (2, 3) and all(map(num, n.elts)):
            v = [val(e) for e in n.elts]
            if any(abs(x) > 0.5 for x in v[:2]) and any(float(x) != round(x) for x in v[:2]) and ast.get_source_segment(src, n) not in NO_PLACE: out.append(f"{name}:{n.lineno} could be a place: {ast.get_source_segment(src, n)}")
    return out


def test_no_house_in_the_robots_code():
    N = house_names(); assert len(N) > 20 and "sun_corner" in N, "the reference house was not read"
    files = [f for d in FOLDERS for f in sorted((ROOT / d).rglob("*.py"))]; assert len(files) > 35
    bad = [p for f in files for p in problems(f.read_text(encoding="utf-8"), f.relative_to(ROOT).as_posix(), N)]; assert not bad, "\n".join(bad)


def test_the_test_finds_what_is_planted():
    N = house_names(); hits = lambda s: problems(s, "x.py", N)
    for s in ("go = 'sun_corner'", "x = d['terrace_slider']", "study_stool = 1", "# beside the sun_corner", '"""Made for the kitchen."""', "H = House('reference')", "GOAL = (3.25, -1.5)", "P = [[-4.2, 1.82, 0.0]]", "if room == 'hall': pass"): assert hits(s), s
    for s in ("x = a.flat", "ground = 1", "# a hall of mirrors", "size = (640, 480)", "k = (0, 1)", "gain = (0.1, 0.2)"): assert not hits(s), (s, hits(s))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok  ", k)
