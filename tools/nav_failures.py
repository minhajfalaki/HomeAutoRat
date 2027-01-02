"""Failures of a nav_eval run grouped by place and cause, and the failure map (SPEC_PERCEPTION 4a step 1).

    .venv/Scripts/python.exe tools/nav_failures.py RUN_DIR [--label before] [--places work/nav_eval_4a/narrow_places.json]
    .venv/Scripts/python.exe tools/nav_failures.py --combine before after after_noise failure_map_compare.png

RUN_DIR is a tools/nav_eval.py --out folder (results.json). Each failed reachable run gets one cause, in this order:
  fell        the robot fell;
  no path     the planner found no path (status unreachable on a reachable case);
  watchdog    the watchdog stopped it (stuck), or it ran out of time;
  edge        a counted contact while the robot was on its path (|cross-track| < 5 cm) and that stretch of path itself ran
              within 3 cm of the full inflation edge: the path was too close to an edge;
  corner      a counted contact with the robot off its path (|cross-track| >= 5 cm) towards the obstacle: the follower cut a
              corner;
  turn        a counted contact during an in-place turn (follower phase turn or align): the arms swept something while the
              robot turned on the spot, from a stand at a cell the plan allowed;
  other       a counted contact that fits none of these (on the path, path clear of the edge; reported with its numbers).
Edge/corner/turn come from the first counted contact tick; the path is the first plan, re-made on the case's starting map
(nav_eval's plans are deterministic, and these runs do not replan).
Place: the doorway zone or tight passage the robot was in, else the nearest narrow place (tools/narrow_places.py) within 0.4 m,
else "open floor near <room>". Location: first counted contact, else where it ended, else its start.
Outputs: RUN_DIR/failures.json, RUN_DIR/failures.md, docs/renders/nav_4a/failure_map_<label>.png.
"""
from __future__ import annotations

import argparse, json, math, sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402
PIC = ROOT / "docs/renders/nav_4a"

COLOURS = {"fell": (0, 0, 0), "no path": (120, 0, 160), "watchdog": (0, 90, 220), "edge": (220, 0, 0), "corner": (240, 130, 0),
           "turn": (200, 0, 160), "other": (110, 110, 110)}


def classify(r, cm, sn):
    from nav.planner import plan
    if r["fell"]:
        return "fell", r.get("end_xy") or r["start"][:2], {}
    if r["status"] == "unreachable":
        return "no path", r["start"][:2], {}
    if r["status"] in ("stuck", "timeout", "error"):
        return "watchdog", r.get("end_xy") or r["start"][:2], {"status": r["status"], "end_phase": r.get("end_phase")}
    ev = (r.get("counted_ev") or [None])[0]
    if ev is None:
        return "other", r.get("end_xy") or r["start"][:2], {"why": r["why"]}
    xy = np.array([ev["x"], ev["y"]])
    p = plan(cm, r["start"][:2], r["goal"][:2])
    path_clear = None
    if p.ok:
        k = int(np.argmin(np.hypot(*(p.path - xy).T)))
        lo, hi = max(k - 3, 0), min(k + 4, len(p.path))              # +-0.3 m of path around the nearest point
        iy, ix = cm.spec.cell_of(p.path[lo:hi, 0], p.path[lo:hi, 1])
        path_clear = float(cm.dist[iy, ix].min())
    iy, ix = cm.spec.cell_of(*xy); robot_clear = float(cm.dist[iy, ix])
    zone = sn.map.zone_at(*xy)
    need = cm.params.r_zone if zone > 0 else cm.params.r_full
    info = dict(phase=ev["phase"], e_lat=ev["e_lat"], path_clear=None if path_clear is None else round(path_clear, 3),
                robot_clear=round(robot_clear, 3), need=round(need, 3), pairs=ev["pairs"], t=ev["t"])
    if ev["phase"] in ("turn", "align"):
        return "turn", xy.tolist(), info
    if ev["e_lat"] is not None and abs(ev["e_lat"]) >= 0.05 and (path_clear is None or robot_clear < path_clear):
        return "corner", xy.tolist(), info
    if path_clear is not None and path_clear < need + 0.03:
        return "edge", xy.tolist(), info
    return "other", xy.tolist(), info


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--label", default=None)
    ap.add_argument("--places", default=str(ROOT / "work/nav_eval_4a/narrow_places.json"))
    a = ap.parse_args()
    run = Path(a.run); label = a.label or run.name
    import nav_eval as NE
    from sim.scene import reset_scene
    W = NE._world(); m, d, sn = W["m"], W["d"], W["sn"]
    res = json.load(open(run / "results.json"))
    summ = json.load(open(run / "summary.json"))
    places = json.load(open(a.places))["places"] if Path(a.places).exists() else []
    fails = [r for r in res if r["expected"] == "reachable" and not r["pass"]]
    out = []
    for r in fails:
        reset_scene(m, d); NE.set_doors(m, d, r.get("doors")); mujoco.mj_forward(m, d); sn.new_start(r.get("doors"))
        _, cm = sn.map.current()
        cause, xy, info = classify(r, cm, sn)
        z = sn.map.zone_at(*xy)
        if z > 0:
            place = sn.map.zone_info(z).name
        else:
            near = [q for q in places if math.hypot(q["x"] - xy[0], q["y"] - xy[1]) < 0.4]
            if near:
                q = min(near, key=lambda q: math.hypot(q["x"] - xy[0], q["y"] - xy[1]))
                place = f"narrow #{q['id']} ({q['width_m']:.2f} m, {q['near']})"
            else:
                room = min(NE.ROOMS, key=lambda k: math.hypot(NE.ROOMS[k][0] - xy[0], NE.ROOMS[k][1] - xy[1]))
                place = f"open floor near {room}"
        out.append(dict(name=r["name"], kind=r["kind"], cause=cause, place=place, xy=[round(float(v), 2) for v in xy], why=r["why"], **info))
    reset_scene(m, d); sn.new_start()
    json.dump(out, open(run / "failures.json", "w"), indent=1)
    reach = [r for r in res if r["expected"] == "reachable"]
    pairs = [r for r in reach if r["kind"] == "pair"]
    L = [f"# nav_eval failures: {label}", "",
         f"Run: `{run.relative_to(ROOT) if run.is_absolute() else run}`; pose noise {summ.get('pose_noise')}; reachable pairs "
         f"{summ['success_pairs_reachable']}, all reachable cases {summ['success_all_reachable']}; falls {summ['falls']}; "
         f"runs with counted contact {summ['runs_with_counted_contact']}.", "",
         "By cause: " + ", ".join(f"{k} {v}" for k, v in Counter(f["cause"] for f in out).most_common()), "",
         "| place | failures | causes |", "|---|---|---|"]
    byp: dict = {}
    for f in out:
        byp.setdefault(f["place"], []).append(f)
    for pl, fs in sorted(byp.items(), key=lambda kv: -len(kv[1])):
        L.append(f"| {pl} | {len(fs)} | " + ", ".join(f"{k} {v}" for k, v in Counter(f["cause"] for f in fs).most_common()) + " |")
    L += ["", "| run | cause | place | at (m) | phase | cross-track m | path clearance m | robot clearance m | needed m | why |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(out, key=lambda f: (f["cause"], f["place"])):
        L.append(f"| {f['name']} | {f['cause']} | {f['place']} | ({f['xy'][0]}, {f['xy'][1]}) | {f.get('phase') or f.get('end_phase') or ''} | "
                 f"{f.get('e_lat', '')} | {f.get('path_clear', '')} | {f.get('robot_clear', '')} | {f.get('need', '')} | {f['why']} |")
    (run / "failures.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:14 + len(byp)]))
    # the map: every failure as a dot coloured by cause, every reachable run's start-goal as a faint line
    from nav_plot import MapPicture
    _, cm = sn.map.current()
    pic = MapPicture(cm, 3)
    for r in pairs:
        pic.polyline([r["start"][:2], r["goal"][:2]], (225, 225, 240), 1)
    for q in places:
        if q["too_tight"]:
            continue
        pic.dot((q["x"], q["y"]), (0, 160, 0), 2)
    for f in out:
        pic.dot(f["xy"], COLOURS[f["cause"]], 6, outline=(255, 255, 255))
    n = Counter(f["cause"] for f in out)
    pic.title(f"{label}: {summ['success_pairs_reachable']} pairs, {len(out)} failures  " +
              "  ".join(f"{k}={v}" for k, v in n.most_common()) + "   (green: narrow places in use)")
    y = 22
    for k, c in COLOURS.items():                                     # legend
        pic.dr.ellipse([6, y, 16, y + 10], fill=c); pic.dr.text((22, y - 1), k, fill=(0, 0, 0), font=pic.font); y += 15
    PIC.mkdir(parents=True, exist_ok=True)
    pic.save(PIC / f"failure_map_{label}.png")
    print(f"map: {PIC / f'failure_map_{label}.png'}")


def combine(labels: list[str], out: str) -> None:
    """Failure maps side by side (same map, same scale), left to right in the order given."""
    from PIL import Image
    ims = [Image.open(PIC / f"failure_map_{k}.png") for k in labels]
    W = sum(i.width for i in ims) + 10 * (len(ims) - 1); H = max(i.height for i in ims)
    canvas = Image.new("RGB", (W, H), (255, 255, 255)); x = 0
    for i in ims:
        canvas.paste(i, (x, 0)); x += i.width + 10
    canvas.save(PIC / out)
    print(f"combined: {PIC / out}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--combine":          # --combine LABEL ... OUT.png
        combine(sys.argv[2:-1], sys.argv[-1])
    else:
        main()
