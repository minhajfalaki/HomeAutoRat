"""Checks a house package against docs/house/STANDARD.md and says where the robot can get to in it.

    .venv/Scripts/python.exe tools/house/check.py houses/<name>            # findings and access report; exit 0: passed, 1: refused
    .venv/Scripts/python.exe tools/house/check.py houses/<name> --json     # the same as JSON on stdout, for agents
    ... --all: every finding, not only the first five of a rule            ... --out DIR: instead of <house>/report

Writes check.json and floor_<storey>.png to <house>/report. An error breaks a Must rule and refuses the house; a warning breaks a Should rule, or asks for a look; the access report never refuses.
It works in four stages, because later ones mean nothing after a fault in an earlier one: the text files; names and references; units and frame; geometry. `stopped_after` says if it did not get to the end."""
from __future__ import annotations

import argparse, collections, dataclasses, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package import ROOT, House  # noqa: E402  (first: it sets the import path)
import rules as R  # noqa: E402
from access import Access, limits, said  # noqa: E402
from ground import Ground  # noqa: E402


def check(path, out=None, draw=True) -> dict:
    F: list = []; stats: dict = {}; acc = None; h = None; path = Path(path); out = Path(out) if out else path / "report"; stop = lambda: any(f.level == R.ERROR for f in F)

    def end(stage=None):
        F.sort(key=lambda f: (R.ERROR, R.WARNING, R.NOTE).index(f.level)); n = collections.Counter(f.level for f in F); lv, lack = R.level(h, F) if stage is None else (0, ["the errors above"])
        r = dict(house=str(path.name), result="refused" if n[R.ERROR] else "passed", level=lv, next_level_lacks=lack, errors=n[R.ERROR], warnings=n[R.WARNING], stopped_after=stage, findings=[dataclasses.asdict(f) for f in F], stats=stats, access=acc, not_checked=R.BY_EYE)
        out.mkdir(parents=True, exist_ok=True); (out / "check.json").write_text(json.dumps(r, indent=1, ensure_ascii=False, default=float), encoding="utf-8"); return json.loads(json.dumps(r, default=float))
    for f in ("house.yaml", "collision.json"):
        if not (path / f).exists(): F.append(R.Finding("P1", R.ERROR, f, "is missing", "See section 1 of docs/house/STANDARD.md for the files of a house."))
    if F: return end("files")
    try: h = House(path)
    except Exception as e: F.append(R.Finding("P1", R.ERROR, "house.yaml or collision.json", f"cannot be read: {e}", "Correct the file.")); return end("files")
    F += R.text(h)
    # what a missing answer of the owner breaks (visibility, licence) does not stop the geometry from being checked
    if any(f.level == R.ERROR and f.rule not in ("R2", "R3") for f in F): return end("text files")
    F += R.names(h) + R.visual_file(h)
    if any(f.level == R.ERROR and f.rule in ("P2", "P3", "P4", "S1", "F2", "F1", "D3", "D1") for f in F): return end("names and references")
    try: h.load_geometry()
    except Exception as e: F.append(R.Finding("C1", R.ERROR, "collision.json or visual.glb", f"the shapes cannot be built: {e}", "Look for shapes without volume or damaged meshes.")); return end("names and references")
    q = R.nodes(h) + (R.scale(h) or R.frames(h)); F += q
    if q: return end("units and frame")
    vis, S = R.visible(h); G = [Ground(h, s) for s in h.y["storeys"]]; first = next(g for g in G if g.st["name"] == h.y["start"]["storey"]) if any(g.st["name"] == h.y["start"]["storey"] for g in G) else G[0]; lim = limits()
    for g in G: F += R.ground(h, g, vis)
    F += R.stairs(h) + R.start(h, first, lim["footprint"]["half_full"]) + R.materials(h) + R.surfaces(h, G, vis, S, stats) + R.parts(h, G) + R.amounts(h)
    stats.update(shapes=len(h.shapes), parts=len(h.parts), storeys=len(G)); a = Access(h, first, lim); acc = a.run()
    if draw: out.mkdir(parents=True, exist_ok=True); a.plan(acc, out / f"floor_{first.st['name']}.png")
    return end()


def show(r: dict, every=False) -> str:
    L = [f"{r['house']}: {r['result'].upper()}, {r['errors']} errors, {r['warnings']} warnings" + (f"; level {r['level']}" if r["result"] == "passed" else "") + (f". Stopped after: {r['stopped_after']}; correct these first, the rest was not checked" if r["stopped_after"] else "")]; by = collections.OrderedDict()
    for f in r["findings"]: by.setdefault((f["level"], f["rule"]), []).append(f)
    for (lv, rule), fs in by.items():
        for f in fs if every else fs[:5]: L.append(f"\n{lv.upper():7s} {rule}  {f['what']}{' at ' + str(f['at']) if f['at'] else ''}{' and ' + str(len(f['more_at'])) + ' more places' if f['more_at'] else ''}\n        {f['message']}\n        Fix: {f['fix']}")
        if len(fs) > 5 and not every: L.append(f"        ... and {len(fs) - 5} more of {rule} (--all)")
    if a := r["access"]:
        L.append(f"\nWhere {a['robot']} can get to from the start (this does not decide about passing):")
        for e in a["rooms"]: L.append(f"  {e['room']:24s} {e['status']}" + (f" ({', '.join(e['doors'])})" if e.get("doors") else "") + (": " + "; ".join(said(w) for w in e["why"]) if "why" in e else "") + (" (its arms may touch a door frame)" if e.get("arms_may_touch") else ""))
        for c in a["cut_off"]: L.append(f"  cut off at {c['at']} ({c['room'] or 'no room'}, {c['robot_centre_m2']} m2): " + "; ".join(said(w) for w in c["why"]))
    if r["next_level_lacks"] and r["result"] == "passed": L.append(f"\nFor level {r['level'] + 1}: " + "; ".join(r["next_level_lacks"]))
    if not r["stopped_after"]: L.append("\nNot checked by the program, look yourself:\n  " + "\n  ".join(r["not_checked"]))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("house"); ap.add_argument("--json", action="store_true"); ap.add_argument("--all", action="store_true"); ap.add_argument("--out"); a = ap.parse_args(); t = time.time(); sys.stdout.reconfigure(encoding="utf-8")
    r = check(a.house, a.out)
    print(json.dumps(r, indent=1, ensure_ascii=False) if a.json else show(r, a.all) + f"\n\n{time.time() - t:.0f} s. Report: {a.out or Path(a.house) / 'report'}"); return int(r["result"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
