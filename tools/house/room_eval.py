"""Does the robot get to where the access report says it can (SPEC_HOUSE_STANDARD 6e)? One goal in every room of the storey, on the estimated pose. For any house.

    .venv/Scripts/python.exe tools/house/room_eval.py --house reference --seeds 110 111 --out work/house_6e/dev [--workers 0] [--only ROOM ...] [--list]
    .venv/Scripts/python.exe tools/house/room_eval.py --house reference --out work/house_6e/dev --report

Per seed and room: a random place in it, from a random place in another room that needs no door pushed. The run is tools/nav_eval.py's, the robot is told nothing of the expectation.
Pass, reachable room: arrived within 0.5 m, no fall, no counted contact. Room out of reach: it says so ('unreachable' or 'blocked'), no fall, no counted contact.
Beside it, from the true state: the least distance of the feet from every stair and stair hole (negative: a foot over it). Every failed walk gets a picture sheet and perhaps a video in <out>/pictures. Finished runs are kept in <out>/<house>.jsonl; the same command goes on where it stopped.
--workers 0: as many as the free memory allows, at most 3."""
from __future__ import annotations

import argparse, json, math, os, sys, time, zlib
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/house")]
import nav_eval as NE  # noqa: E402
from failure_pictures import index  # noqa: E402
from scenario_eval import free_gb  # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.nav_bridge import geom_points, house_data  # noqa: E402

RUN_GB, SPARE_GB = 2.1, 1.0


def cases(seeds) -> list[dict]:
    from access import Access, limits
    from ground import Ground, in_polygon
    from package import House
    h = House(HOUSE.dir); h.load_geometry(); st = next(s for s in h.y["storeys"] if s["name"] == h.y["start"]["storey"]); a = Access(h, Ground(h, st), limits()); rep = a.run(); cm = a.nm.current(contact=False)[1]; wide = a.free(rep["pushed_doors"], contact=False) & (cm.zone == 0); now = a.free(contact=False) & (cm.zone == 0)
    cut = np.logical_or.reduce([p for p, _, _ in a.cut] or [np.zeros(wide.shape, bool)]); here = a.reach(a.free(contact=True)); rooms = {r["name"]: (r, e, in_polygon(r["outline"], a.X, a.Y)) for r, e in zip(h.y["rooms"], rep["rooms"]) if r["storey"] == st["name"]}
    froms = [n for n, (_, e, I) in rooms.items() if (I & here & now).any()]; out = []
    for s in seeds:
        for n, (_, e, I) in rooms.items():
            rng = np.random.default_rng([s, zlib.crc32(n.encode())]); ok = e["status"] != "not reachable"; T = next((M for M in ((I & a.R & wide, I & a.R) if ok else (I & cut, I)) if M.any())); others = [k for k in froms if k != n] or froms
            def draw(M): y, x = np.nonzero(M); k = rng.integers(len(y)); return float(a.X[y[k], x[k]]), float(a.Y[y[k], x[k]])
            b = draw(T)
            for _ in range(200):
                f = others[rng.integers(len(others))]; p = draw(rooms[f][2] & here & now)
                if math.hypot(p[0] - b[0], p[1] - b[1]) >= 1.0: break
            out.append(dict(name=f"{n}_{s}", kind="room", room=n, frm=f, seed=s, start=(*p, float(rng.uniform(-math.pi, math.pi))), goal=(*b, None), says=e["status"], push=e.get("doors", []), why=[w["reason"] for w in e.get("why", [])], expected="reachable" if ok else "out of reach", limit=180.0,
                            est=dict(seed=s * 100003 + zlib.crc32(n.encode()))))
    return out


def run(c: dict) -> dict:
    y = house_data(); g0 = y["start"]["storey"]; voids = [np.array(q, float) for q in [*(q for s in y["storeys"] if s["name"] == g0 for q in s.get("holes", [])), *(f["outline"] for f in y["stairs"] if g0 in (f["from"], f["to"]))]]; low = [9.0]; k = [0]
    def hook(d, walker, sn, **_):
        from ground import in_polygon, to_line
        k[0] += 1
        if voids and k[0] % 3 == 0:
            P = np.concatenate([geom_points(sn.m, d, g) for g in walker.feet])[:, :2]
            for v in voids: t = to_line(v, P[:, 0], P[:, 1]); low[0] = min(low[0], float(np.where(in_polygon(v, P[:, 0], P[:, 1]), -t, t).min()))
    r = NE._run(dict(c, hook=hook)); r["pass"], r["why"] = judge(r); r.update({q: c[q] for q in ("room", "frm", "seed", "says", "push")}, stair_mm=round(1e3 * low[0]) if voids else None); r["why_not"] = c["why"]; NE.pictures(r, c); return {q: v for q, v in r.items() if q != "_loc"}


def judge(r) -> tuple[bool, str]:
    if r["expected"] == "reachable": return NE.judge(r)
    why = ([] if r["status"] in ("unreachable", "blocked") else [f"{r['status']} {r['reason']}"]) + (["fell"] if r["fell"] else []) + ([f"{r['contacts_counted']} contact ticks"] if r["contacts_counted"] else []); return not why, ", ".join(why)


def report(F: Path) -> str:
    R = [json.loads(l) for l in open(F)]; ok = [r for r in R if r["expected"] == "reachable"]; no = [r for r in R if r["expected"] != "reachable"]; L = [f"{F.stem}: reachable {sum(r['pass'] for r in ok)}/{len(ok)}, out of reach and said so {sum(r['pass'] for r in no)}/{len(no)}, falls {sum(r['fell'] for r in R)}"]
    err = [r["loc"]["max_m"] for r in R if r.get("loc")]; st = [r["stair_mm"] for r in R if r["stair_mm"] is not None]; L.append(f"position error: largest {100 * max(err, default=0):.1f} cm, median of the largest per run {100 * float(np.median(err or [0])):.1f} cm" + (f"; feet nearest to a stair or stair hole {min(st)} mm" if st else ""))
    for n in dict.fromkeys(r["room"] for r in R):
        q = [r for r in R if r["room"] == n]; L.append(f"  {n:18}{q[0]['says']:28}{sum(r['pass'] for r in q)}/{len(q)}  " + "; ".join(f"{r['name']} from {r['frm']}: {r['why']}" for r in q if not r["pass"]))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--seeds", nargs="+", type=int, default=[]); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=0); ap.add_argument("--only", nargs="*"); ap.add_argument("--list", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); F = out / f"{HOUSE.name}.jsonl"
    if a.report: return print(report(F))
    if any(200 <= s <= 209 for s in a.seeds): sys.exit("seeds 200-209 are reserved")
    C = [c for c in cases(a.seeds) if not a.only or c["room"] in a.only]
    if a.list: return [print(c["name"], np.round(c["start"], 2), np.round(c["goal"][:2], 2), c["says"], c["push"], c["why"]) for c in C]
    done = {json.loads(l)["name"] for l in open(F)} if F.exists() else set(); todo = [dict(c, flight=str(out / "flights"), pictures=str(out / "pictures")) for c in C if c["name"] not in done]; os.environ["NAV_EVAL_SCENE"] = str(HOUSE.sensors); NE.SCENE = HOUSE.sensors
    if todo:
        mjb = out / f"{HOUSE.name}.mjb"; mujoco.mj_saveModel(mujoco.MjModel.from_xml_path(str(HOUSE.need(HOUSE.sensors))), str(mjb), None); os.environ["NAV_EVAL_MJB"] = str(mjb); f = free_gb(); n = a.workers or int(min(3, max(1, (f - SPARE_GB) // RUN_GB))); print(f"{len(todo)} runs, {f:.1f} GB free, {n} worker(s)", flush=True); t0 = time.time()
        for i, r in enumerate(NE.each_result(todo, n, run=run), 1):
            for k, v in dict(room=r["name"].rsplit("_", 1)[0], says="?", frm="?", stair_mm=None, why=r.get("reason"), **{"pass": False}).items(): r.setdefault(k, v)
            with open(F, "a") as fh: fh.write(json.dumps({k: v for k, v in r.items() if k not in ("_allowed_at", "_counted_at")}, default=str) + "\n")
            print(f"{'PASS' if r['pass'] else 'FAIL'} {r['name']:22}{r['expected']:13}{r['status']:12}{r['reason']:22} sim {r['sim_s']:5.1f} wall {r.get('wall_s', 0):4.0f}  err {100 * (r.get('loc') or {}).get('max_m', 0):4.1f} cm  stair {r['stair_mm']}  {r['why']}  [{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min]", flush=True)
        mjb.unlink()
    page = index(out, [json.loads(l) for l in open(F)], f"Failed walks, house {HOUSE.name}"); print(f"Pictures of every failed walk: {page}\n" * bool(page) + report(F))


if __name__ == "__main__":
    main()
