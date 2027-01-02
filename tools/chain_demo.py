"""The recording of the 5f gate (SPEC_CHANGING_HOME): one chain of tasks with a moved chair, a box and a half-open door, live on the estimate, as a video for people to watch.

    .venv/Scripts/python.exe tools/chain_demo.py check              # is there a way for every task? (true state)
    .venv/Scripts/python.exe tools/chain_demo.py run [--seed 30]    # one process, about 3 GB
    .venv/Scripts/python.exe tools/chain_demo.py redraw [--seed 30] # the video again from the saved run

The robot starts its next task by itself; between two tasks a script moves things, and the robot is not told. The run and its scoring are those of tools/scenario_eval.py, the picture that
of tools/recovery_demo.py. House-specific, like the rest of tools/. Output: work/changing_5f/demo/chain__s<seed>.mp4, .json, .shots
"""
from __future__ import annotations

import argparse, json, math, os, pickle, sys, zlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from sim.house import HOUSE  # noqa: E402
import numpy as np

import nav_eval as NE
import scenario_eval as SE
import scenarios as SC
from recovery_demo import Film

OUT = ROOT / "work/changing_5f/demo"
R = NE.ROOMS; DOOR, HALF = "door_03", 0.6                                     # rad: about 34 deg open
STOPS = [(*R["living"], math.pi / 2), (*R["kitchen"], None), (*R["hall"], None), (*R["guest_bedroom"], None), (*R["living"], None)]
CHAIR, BOX, BOX2 = "piece_6", "box_30a", "box_25a"
STEPS = [
    {CHAIR: (4.55, 5.75, 0.5), BOX: (5.75, 6.55, 0.3)},
    {CHAIR: (4.55, 5.75, 0.5), BOX: (5.15, 6.75, 0.8)},
    {CHAIR: (4.55, 5.75, 0.5)},
    {CHAIR: (4.55, 5.75, 0.5), BOX2: (3.5, 6.4, 0.4)},
]
TEXT = ["Task 1: living room to kitchen. A dining chair has been moved, and a box stands on the way",
        "Task 2: kitchen to hall. The box has been moved",
        "Task 3: hall to guest bedroom. The box is gone; the door is only half open",
        "Task 4: guest bedroom to living room. A new box stands on the way"]


def case(seed: int) -> dict:
    return dict(name="chain_demo", kind="chain", scenario="chain", start=list(STOPS[0]), goal=list(STOPS[1]), then=[list(s) for s in STOPS[2:]], doors={DOOR: HALF}, place=STEPS[0],
                event=dict(type="chain", steps=STEPS), expected="reachable", needs_push=[DOOR], est=dict(seed=seed * 100003 + zlib.crc32(b"chain_demo")), flight=str(OUT / "flights"), limit=260.0)


def check(T) -> bool:
    ok = True; q = {DOOR: HALF}
    for i, (a, b) in enumerate(zip(STOPS[:-1], STOPS[1:])):
        v = T.verdict(a if a[2] is not None else (*a[:2], 0.0), b, q, STEPS[i]); q.update({n: max(T.doors[n].q_range, key=abs) for n in v["needs_push"]}); r = T.route(a, b, q, STEPS[i], SC.GROW); r0 = T.route(a, b, q)
        ok &= v["expected"] == "reachable" and r is not None
        print(f"task {i + 1}: {v}, way {None if r is None else round(r.length, 1)} m, unchanged house {round(r0.length, 1)} m", [] if r is None else r.path[::6].round(1).tolist())
    return ok


def run(seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True); SE._init(); NE.SCENE = SE.SCENE; W = NE._W; c = case(seed); s = SE.Script(W, c); film = Film(OUT / f"chain__s{seed}.mp4", W, STOPS[0][2], TEXT[0])

    def hook(d, stack, nav, sup, walker, sn):
        s.tick(d, stack, nav, sup, walker, sn); film.title = TEXT[s.leg]; film.frame(nav, sup.recovery, walker.cmd)
    r = NE._run(dict(c, setup=s.setup, hook=hook)); r = s.result(r) if r["status"] != "error" else r
    pickle.dump(dict(shots=film.shots), open(OUT / f"chain__s{seed}.shots", "wb"))
    if r["status"] != "error":
        r["pass"], r["why"] = SE.judge(r)
    json.dump(r, open(OUT / f"chain__s{seed}.json", "w"), default=str)
    print({k: r.get(k) for k in ("pass", "why", "status", "reason", "sim_s", "wall_s", "fell", "contacts_counted", "allowed_by", "pushes", "pushes_ok", "phantom_stops", "house_stops")}); print("legs", r.get("legs")); print("contacts", (r.get("contact_classes") or {}))
    for t, e in sorted([*s.log, *(tuple(e) for e in r.get("ladder") or [])]):
        print(f"   {t:6.1f}  {e}")
    for t in r.get("memory") or []:
        print("   memory", t)
    film.draw()


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd", choices=("check", "run", "redraw")); ap.add_argument("--seed", type=int, default=30); a = ap.parse_args()
    if a.seed in SC.RESERVED:
        ap.error("reserved for a final test (docs/decisions.md 158)")
    if a.cmd == "check":
        W = SC.load_world(); sys.exit(0 if check(SC.Truth(W)) else 1)
    elif a.cmd == "run":
        run(a.seed)
    else:
        W = SC.load_world(); film = Film(OUT / f"chain__s{a.seed}.mp4", W, STOPS[0][2], ""); film.shots = pickle.load(open(OUT / f"chain__s{a.seed}.shots", "rb"))["shots"]; film.draw()


if __name__ == "__main__":
    main()
