"""Replay a tools/nav_eval.py case live in the viewer, to watch what the robot does.

    .venv/Scripts/python.exe -m sim.server [--speed 0.5]           # terminal 1 (--speed 0.5 = half real time)
    cd web && npm run dev                                           # terminal 2, then open the page with ?physics=remote
    .venv/Scripts/python.exe tools/nav_replay.py --list             # the cases of the last nav_eval run, failures first
    .venv/Scripts/python.exe tools/nav_replay.py pair_003           # replay one case
    .venv/Scripts/python.exe tools/nav_replay.py --results work/nav_eval_4a/after2 --list   # cases of another run (nav_eval --out)
    .venv/Scripts/python.exe tools/nav_replay.py --start 4.2 2.6 0 --goal 5.0 6.5 90   # any start and goal (degrees)

A case comes from work/nav_eval/results.json: the scene is reset, its doors are set, the robot is stood at the case's start
(the navigation centre, as nav_eval does), it stands for 0.5 s, then gets the goal; a doorway case's return leg is given on the
tick after the first leg arrives. The server schedules the goals on the same policy ticks as nav_eval (`place` message,
sim/server.py), so the live run is step-for-step the recorded one: same contacts, same fall. A goal set by hand (--start/--goal)
runs the same way. The recording of the evaluation run is docs/renders/nav_eval/<case>.gif and .png.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "work/nav_eval/results.json"
DOC = ROOT / "docs/renders/nav_eval"


def load() -> list[dict]:
    if not RESULTS.exists():
        sys.exit(f"{RESULTS} missing: run tools/nav_eval.py first")
    return json.load(open(RESULTS, encoding="utf-8"))


def describe(r: dict) -> str:
    s = f"{r['name']:24s} {'pass' if r.get('pass') else 'FAIL'}  {r['status']:11s} {r.get('why', '')}"
    if r.get("counted_by"):
        s += f"  counted: {r['counted_by']}"
    return s


def legs_of(r: dict) -> list[tuple]:
    """Goals in order: the legs nav_eval logged (a doorway case goes there and back), else the case goal."""
    legs = [tuple(l["goal"][:2]) for l in r.get("legs") or []]
    if not legs:
        legs = [tuple(r["goal"][:2])]
    yaw_last = r["goal"][2] if len(r["goal"]) > 2 else None
    return [(x, y, yaw_last if i == len(legs) - 1 else None) for i, (x, y) in enumerate(legs)]


async def replay(url: str, start, goals, parts: dict, settle_ticks: int):
    """One `place` message carries the start, doors and goals; the server gives each goal on the same policy tick as nav_eval."""
    import struct
    import websockets
    async with websockets.connect(url, max_size=None) as ws:
        await ws.recv()                                             # hello
        await ws.send(json.dumps({"type": "place", "x": start[0], "y": start[1], "yaw": start[2], "parts": parts,
                                  "goals": [list(g) for g in goals], "settle_ticks": settle_ticks}))
        print(f"placed at ({start[0]:.2f}, {start[1]:.2f}) facing {math.degrees(start[2]):.0f} deg; doors {parts or 'as at start'}")
        for k, g in enumerate(goals):
            print(f"goal {k + 1}/{len(goals)}: ({g[0]:.2f}, {g[1]:.2f})" + ("" if g[2] is None else f" facing {math.degrees(g[2]):.0f} deg"))
        last = None; i = 0; t_goal = None; sim_t = 0.0; seen_reset = False; last_contact = None
        async for raw in ws:
            if isinstance(raw, bytes):
                t = struct.unpack_from("<f", raw, 0)[0]
                seen_reset |= t < sim_t - 0.2 or t < 0.3            # the place reset rewinds the clock
                sim_t = t
                continue
            if not seen_reset:
                continue
            m = json.loads(raw)
            t_rel = sim_t - (t_goal if t_goal is not None else sim_t)
            if m.get("type") == "state":
                for c in m.get("contacts") or []:
                    tag = f"allowed (arm in {c['zone']})" if c["allowed"] else "COUNTED"
                    line = f"contact {c['robot']} - {c['other']}: {tag}"
                    if line != last_contact:
                        print(f"  t {t_rel:6.2f} s  {line}")
                    last_contact = line
                if not m.get("contacts"):
                    last_contact = None
                if m.get("fallen"):
                    print(f"  t {t_rel:6.2f} s  FELL"); return
                continue
            if m.get("type") != "nav":
                continue
            g = goals[i]
            if not m.get("goal") or math.hypot(m["goal"][0] - g[0], m["goal"][1] - g[1]) > 0.02:
                continue                                            # not this goal yet
            if t_goal is None:
                t_goal = sim_t; t_rel = 0.0
            key = (m["status"], m.get("phase"), m.get("reason"))
            if key != last:
                last = key
                extra = f" ({m['reason']})" if m.get("reason") else ""
                print(f"  t {t_rel:6.2f} s  goal {i + 1}: {m['status']}{extra}" + (f" / {m['phase']}" if m["status"] == "walking" else ""))
            if m["status"] == "arrived" and i + 1 < len(goals):
                i += 1; last = None
            elif m["status"] in ("arrived", "unreachable", "stuck", "fell"):
                return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--goal", nargs="+", type=float, metavar="X Y [YAW_DEG]")
    ap.add_argument("--url", default="ws://localhost:8765")
    ap.add_argument("--results", help="a nav_eval results.json or --out folder (default work/nav_eval/results.json)")
    a = ap.parse_args()
    global RESULTS
    if a.results:
        RESULTS = Path(a.results).resolve()
        if RESULTS.is_dir():
            RESULTS = RESULTS / "results.json"
    if a.list or (not a.case and not a.start):
        rs = sorted(load(), key=lambda r: (bool(r.get("pass")), r["name"]))
        for r in rs:
            print(describe(r))
        return
    if a.start:
        if not a.goal or len(a.goal) not in (2, 3):
            sys.exit("--goal X Y [YAW_DEG]")
        start = (a.start[0], a.start[1], math.radians(a.start[2]))
        goals = [(a.goal[0], a.goal[1], math.radians(a.goal[2]) if len(a.goal) == 3 else None)]
        parts = {}
    else:
        r = next((r for r in load() if r["name"] == a.case), None)
        if r is None:
            sys.exit(f"no case {a.case!r}; see --list")
        print(describe(r))
        for ext in ("png", "gif"):
            if (DOC / f"{r['name']}.{ext}").exists():
                print(f"recorded run: {DOC / (r['name'] + '.' + ext)}")
        start, goals, parts = tuple(r["start"]), legs_of(r), r.get("doors") or {}
    sys.path.insert(0, str(ROOT / "tools"))
    from nav_eval import SETTLE_S                                   # the stand before the first goal, as recorded
    asyncio.run(replay(a.url, start, goals, parts, int(round(SETTLE_S / 0.04))))


if __name__ == "__main__":
    main()
