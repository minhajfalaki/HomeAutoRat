"""Robustness sweep for tools/floor_walk.py bench cases: shift the step 0..0.4 m further away (changes which phase of the gait
meets the edge) and repeat each crossing. No recordings.  .venv/Scripts/python.exe tools/floor_walk_sweep.py
Writes work/floor_walk/sweep.json and prints one line per case."""
import copy, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import floor_walk as FW

SHIFTS = [0.0, 0.07, 0.14, 0.21, 0.28, 0.35]
out = {}
for name in ("bench_sill_true", "bench_sill_collision", "bench_raised16_turn", "bench_raised16_reverse"):
    base = next(c for c in FW.BENCH if c["name"] == name); res = []
    for s in SHIFTS:
        c = copy.deepcopy(base); c["name"] = f"{name}_shift{s:.2f}"
        c["steps"] = [(a + s, b + s, h) for a, b, h in c["steps"]]; c["route"] = [c["route"][0], (c["route"][1][0] + s, 0)]
        r = FW.run_case(c, "bench", record=False); res.append(r)
    ok = sum(r["result"] == "PASS" for r in res)
    out[name] = dict(passed=ok, runs=len(res), shifts=SHIFTS, results=[(r["result"], r["why"], r["legs"]) for r in res])
    print(f"{name:24s} {ok}/{len(res)} round trips pass   " + " ".join(f"{s:.2f}:{r['result']}{'(' + r['why'] + ')' if r['why'] else ''}" for s, r in zip(SHIFTS, res)), flush=True)
json.dump(out, open(FW.OUT / "sweep.json", "w"), indent=1)
