"""The door layer on the door walks (logs/walks_doors): its error at every stop facing a door, and how soon it notices the door that was moved unseen.

    .venv/Scripts/python.exe tools/door_stops.py work/changing_5c/cache/walk_dr_*.pkl

Uses the frame caches of tools/door_eval.py (made with --logs logs/walks_doors) and the recorder's list of stops. True angles: scoring only.
"""
import math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def main():
    from door_eval import TARGET, VIEW_PX, fit, join_parts
    from sensors.replay import metadata
    paths = join_parts(sys.argv[1:])
    with ProcessPoolExecutor(min(3, len(paths))) as ex:
        got = list(ex.map(fit, [[p] for p in paths], [{}] * len(paths)))
    print("| walk | stop at | door | true | error arriving | error after the stop |\n|---|---|---|---|---|---|")
    tail = []; good = {"hinge": [], "slide": []}
    for _, kinds, det in got:
        name, rows, _ = det[0]; run = metadata(ROOT / "logs/walks_doors" / f"{name}.mcap")["run"]; ds = run.get("door_script") or run; mv = ds.get("moved")
        f = lambda n, v: f"{math.degrees(v):.1f} deg" if kinds[n] == "hinge" else f"{100 * v:.1f} cm"
        at = lambda t, n: next((r[n] for s, r in reversed(rows) if s <= t and n in r), None)
        for s in ds["faced"]:
            n = s["door"]; a, b = at(s["t"] - 2.0, n), at(s["t"] + 1.5, n)
            if b is None:
                continue
            e = abs(b[0] - b[1]); good[kinds[n]].append((e <= TARGET[kinds[n]], s["px"] >= VIEW_PX[kinds[n]]))
            print(f"| {name} | {s['t']:.0f} s | {n}{' (moved)' if mv and mv['door'] == n and s['t'] > mv['t'] else ''} | {f(n, b[0])} | {'-' if a is None else f(n, abs(a[0] - a[1]))} | {f(n, e)} |")
        if mv:
            n = mv["door"]; after = [(t, r[n]) for t, r in rows if t > mv["t"] + 1.6 and n in r]; seen = next((t for t, r in after if r[4] >= VIEW_PX[kinds[n]]), None)
            ok = next((t for i, (t, r) in enumerate(after) if t >= (seen or 1e9) and all(abs(q[0] - q[1]) <= TARGET[kinds[n]] for u, q in after[i:] if u <= t + 1)), None)
            tail.append(f"{name}: {n} moved at {mv['t']:.0f} s from {f(n, mv['before'])} to {f(n, mv['after'])}; next in view at {seen and round(seen, 1)} s; within target {'never' if ok is None else f'{ok - seen:.1f} s later'}; "
                        f"error at the end {f(n, abs(after[-1][1][0] - after[-1][1][1]))}")
        else:
            tail.append(f"{name}: no door was moved")
    print(); print("\n".join(tail))
    for k, v in good.items():
        print(f"{k}: within target after the stop {sum(a for a, _ in v)} of {len(v)}; of those where the door was really in view {sum(a for a, w in v if w)} of {sum(w for _, w in v)}")


if __name__ == "__main__":
    main()
