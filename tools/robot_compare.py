"""Side-by-side table of tools/nav_eval.py runs (SPEC_CHANGING_HOME 5b).

    .venv/Scripts/python.exe tools/robot_compare.py NAME=FOLDER [NAME=FOLDER ...] [--out FILE.md]

Only cases reachable for every run listed count (the narrower robot can reach more). Door contacts are the classes of sim/contacts.py:
"house doors" are the manifest's `passage: true` parts, "other parts" the cupboard doors and drawers.
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out"); a = ap.parse_args()
R = {n: json.load(open(Path(f) / "results.json")) for n, f in (x.split("=", 1) for x in a.runs)}
sys.path.insert(0, str(ROOT))
from sim.house import HOUSE as THIS  # noqa: E402
HOUSE = {p["name"] for p in yaml.safe_load(open(THIS.yaml, encoding="utf-8"))["parts"] if p.get("passage")}
reach = set.intersection(*[{r["name"] for r in rs if r["expected"] == "reachable"} for rs in R.values()])


def stats(rs):
    ran = [r for r in rs if r["expected"] in ("reachable", "unreachable")]; re_ = [r for r in ran if r["name"] in reach]
    n = len(re_); S = collections.OrderedDict(); by = collections.defaultdict(list)
    pct = lambda k, m=n: f"{k}/{m} ({100 * k / m:.1f}%)"
    for r in re_:
        by[r["name"]].append(r["pass"])
    reps = max(map(len, by.values())); c = collections.Counter(sum(v) for v in by.values())
    pr = [r for r in re_ if r["kind"] == "pair"]
    S["runs that pass"] = pct(sum(r["pass"] for r in re_)); S["random pairs only"] = pct(sum(r["pass"] for r in pr), len(pr))
    S[f"cases by passes"] = ", ".join(f"{k}/{reps}: {c[k]}" for k in range(reps, -1, -1))
    un = [r for r in ran if r["expected"] == "unreachable"]; S["unreachable goals reported"] = f"{sum(r['pass'] for r in un)}/{len(un)}"
    S["falls"] = sum(r["fell"] for r in ran)
    S["how runs ended"] = ", ".join(f"{k} {v}" for k, v in collections.Counter(r["status"] for r in re_).most_common())
    cc = [r.get("contact_classes") or dict(ticks={}, moved={}) for r in re_]
    S["runs touching the static house"] = pct(sum(x["ticks"].get("static_house", 0) > 0 for x in cc))
    S["runs touching a movable part"] = pct(sum(x["ticks"].get("movable_part", 0) > 0 for x in cc))
    touch = lambda x, house: {p.split("->")[1] for p in (x.get("pairs") or {}).get("movable_part", {}) if (p.split("->")[1] in HOUSE) == house}
    S["runs touching a house door"] = pct(sum(bool(touch(x, True)) for x in cc))
    S["runs touching another part"] = pct(sum(bool(touch(x, False)) for x in cc))
    S["contact time with movable parts, s"] = round(sum(x["ticks"].get("movable_part", 0) for x in cc) * 0.04, 1)
    M = [(k, v, r) for x, r in zip(cc, re_) for k, v in x["moved"].items()]; deg = [(v["max"], k, r["name"], r.get("rep")) for k, v, r in M if v["unit"] == "deg"]
    S["times a hinged part moved > 5 deg"] = sum(d[0] > 5 for d in deg)
    S["... of these, house doors"] = sum(d[0] > 5 and d[1] in HOUSE for d in deg)
    S["furthest push"] = "{:.0f} deg ({}, {} r{})".format(*max(deg)) if deg else "-"
    per = collections.defaultdict(list)
    for v, k, *_ in deg:
        per[k].append(v)
    S["per part: runs, median / max deg"] = "; ".join(f"{k} {len(v)}, {np.median(v):.1f} / {max(v):.0f}" for k, v in sorted(per.items(), key=lambda t: -max(t[1]))[:8]) or "-"
    S["runs failed for a counted contact"] = sum(bool(r["contacts_counted"]) for r in re_)
    ok = [r for r in re_ if r["status"] == "arrived" and r["walked_m"] > .3]
    S["seconds per metre, median"] = round(float(np.median([r["sim_s"] / r["walked_m"] for r in ok])), 2)
    S["seconds per metre, total time / total distance"] = round(sum(r["sim_s"] for r in ok) / sum(r["walked_m"] for r in ok), 2)
    S["stall restarts per 100 m"] = round(100 * sum(r["restarts"] for r in re_) / sum(r["walked_m"] for r in re_), 1)
    return S


T = {n: stats(rs) for n, rs in R.items()}
common = set.intersection(*[{(r["name"], r.get("rep")) for r in rs if r["status"] == "arrived"} for rs in R.values()]) & {(n, k) for n in reach for k in range(9)}
for n, rs in R.items():
    x = [r for r in rs if (r["name"], r.get("rep")) in common]
    T[n][f"trips all robots finished ({len(common)}): mean time, s"] = round(float(np.mean([r["sim_s"] for r in x])), 1)
    T[n]["reachable cases, own map"] = len({r["name"] for r in rs if r["expected"] == "reachable"})
rows = list(next(iter(T.values())))
L = [f"{len(reach)} cases reachable for every robot listed.", "", "| |" + " | ".join(T) + " |", "|---|" + "---|" * len(T)] + [f"| {k} | " + " | ".join(str(t.get(k, "-")) for t in T.values()) + " |" for k in rows]
L += ["", "Cases that failed a run (passes, reasons):", ""]
for n, rs in R.items():
    by = collections.defaultdict(list)
    for r in rs:
        if r["name"] in reach:
            by[r["name"]].append(r)
    L += [f"**{n}**", ""] + [f"- {k} {sum(r['pass'] for r in v)}/{len(v)}: " + "; ".join(f"{r['why']} at {r['end_xy'] if 'end_xy' in r else '?'}" for r in v if not r["pass"]) for k, v in by.items() if not all(r["pass"] for r in v)] + [""]
txt = "\n".join(L); print(txt)
if a.out:
    Path(a.out).write_text(txt + "\n", encoding="utf-8")
