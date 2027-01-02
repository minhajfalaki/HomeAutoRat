"""Room tour (SPEC_NAV Phase 2 'done' check, Python mode): from robot_spawn into every room and the balcony and back, using only
Walker.walk(), at the keyboard's full commands. Stands in for a person driving by keyboard; routes are hand-picked waypoints
(this apartment's; tools/ is house-specific), checked against the clearance map of tools/floor_scan.py.

    .venv/Scripts/python.exe tools/tour_walk.py [--only NAME ...] [--no-record]

Each tour starts at robot_spawn facing +x (as teleop does), drives the waypoints, turns round (or backs out) and drives them
back in reverse to the start. Segments are walked:
  fwd   facing along the segment (vx 0.4, turn in place first if the heading error is over 0.5 rad)
  side  (side:<deg> = facing that world yaw) facing across it, stepping sideways (vy +-0.3): the robot is 0.33-0.39 m deep but 0.63 m wide with its arms, so this
        is how it fits through doorways narrower than that (docs/floor_report.md, doorways)
  rev   facing away from it, walking backwards (vx -0.4)
Steering is pure pursuit along the segment line (look-ahead 0.4 m), so the robot crosses doorways where the waypoints put it.
Result per tour: PASS = no fall and every waypoint reached; contacts with anything but the floor are listed (teleop's 'done' rule
is no falls; Phase 3 adds zero contacts). Writes work/tour/results.json, GIFs in work/tour/ (failures also in docs/renders/tour/).
"""
from __future__ import annotations

import argparse, json, math, shutil, sys, time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from robot.walker import Walker, CMD_LIMIT          # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.scene import load_scene                    # noqa: E402
from floor_walk import Recorder, wrap               # noqa: E402

OUT = ROOT / "work/tour"; DOC = ROOT / "docs/renders/tour"
VX, VY = float(CMD_LIMIT[0]), float(CMD_LIMIT[1])
LOOK = 0.4

S = (4.37, 3.067)                                   # robot_spawn
HALL = [(3.75, 3.6), (3.75, 6.5)]                   # west of the dining table, north into the hall
# waypoint = (x, y) or (x, y, mode of the segment that ENDS here); default mode fwd
TOURS = [
    dict(name="balcony", room="balcony", route=[S, (4.2, 2.6), (4.2, 1.3)]),
    dict(name="guest_bedroom", room="guest_bedroom (door_03)", route=[S, *HALL, (2.72, 6.5), (2.72, 4.4)]),
    dict(name="open_bathroom", room="open_bathroom (door_01, +16 mm)", route=[S, *HALL, (2.5, 6.37), (1.1, 6.37)],
         side_alt={4: "side:90"}),
    dict(name="kids_room", room="kids_room (door_02)", route=[S, (3.75, 3.6), (3.75, 6.9), (2.66, 6.9), (2.62, 7.35), (2.27, 8.45), (2.05, 9.3)],
         side_alt={5: "side:0"}),
    dict(name="master_bedroom", room="master_bedroom (door_04)", route=[S, *HALL, (5.6, 6.4), (5.95, 5.3), (6.8, 5.2), (7.0, 4.9), (7.0, 4.0)]),
    dict(name="attached_toilet", room="attached_toilet (door_04, door_06, +16 mm)",
         # door_04's open leaf (tip at 7.2, 5.45) and the bed corner (7.5, 4.89) leave a 0.64 m diagonal gap, less than the 0.644 m the
         # walking robot needs. Cross it 3 cm off its middle, towards the static bed corner: brushing the leaf while walking west (on the
         # way back) drags its tip shut, brushing it while walking east only presses it against its open stop
         route=[S, *HALL, (5.6, 6.4), (5.95, 5.3), (6.75, 5.22), (6.961, 4.992), (7.861, 5.332), (8.22, 5.36), (8.22, 6.35, "rev_back")]),
    dict(name="kitchen", room="kitchen (door_05)", route=[S, *HALL, (4.4, 7.05), (6.9, 7.1), (6.92, 8.27), (7.75, 8.32), (8.6, 8.4)],
         side_alt={6: "side:90"}),
]


def parse(route):
    pts = [np.array(p[:2], float) for p in route]
    modes = ["fwd"] + [p[2] if len(p) > 2 else "fwd" for p in route[1:]]
    return pts, modes


def run_tour(tour, record=True, side=False):
    m, d = load_scene(HOUSE.robot)
    w = Walker(m, d)                                 # spawn = robot_spawn site, yaw 0 (as in teleop)
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    robot_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root}
    floorish = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("floor", "step"))}
    rec = Recorder(m, d, w.torso, 0.0) if record else None
    if rec: rec.cam.distance, rec.cam.elevation = 3.2, -70.0
    st = dict(max_tilt=0.0, min_h=9.0, contacts={}, n_contact=0)
    doors = [(n, m.jnt_qposadr[j]) for n in ("door_01", "door_02", "door_03", "door_04", "door_05", "door_06")
             if (j := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)) >= 0]
    trace = []

    def tick():
        w.run(w.policy_dt)
        s = w.state(); st["max_tilt"] = max(st["max_tilt"], s.tilt_deg); st["min_h"] = min(st["min_h"], s.torso_height)
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            if (g1 in robot_geoms) == (g2 in robot_geoms): continue
            rg, og = (g1, g2) if g1 in robot_geoms else (g2, g1)
            if og in floorish: continue                                    # floor and floor_exact_* boxes
            key = f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[rg])}->{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[og]) or 'world'}"
            st["n_contact"] += 1
            if key not in st["contacts"]: st["contacts"][key] = dict(first_t=round(d.time, 2), at=[round(float(v), 2) for v in c.pos], n=0)
            st["contacts"][key]["n"] += 1
        if rec: rec.maybe()
        trace.append((round(d.time, 2), *np.round(s.pos[:2], 3), round(s.yaw, 3), *np.round(s.command, 2),
                      *[round(math.degrees(d.qpos[a]), 1) for _, a in doors]))
        return s

    def heading_to(yaw_want, tol=0.15, limit=6.0):
        t_end = d.time + limit
        while d.time < t_end:
            s = tick()
            if s.fallen: return "fell"
            err = wrap(yaw_want - s.yaw)
            if abs(err) < tol: return "ok"
            w.walk(0.0, 0.0, float(np.clip(2.0 * err, -CMD_LIMIT[2], CMD_LIMIT[2])))
        return "timeout"

    def segment(a, b, mode, limit=30.0):
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9); seg_yaw = math.atan2(u[1], u[0]); L = float(np.linalg.norm(b - a))
        if mode.startswith("side"):
            cands = [wrap(seg_yaw - math.pi / 2), wrap(seg_yaw + math.pi / 2)]      # face across: target on the left (vy>0) or right
            if ":" in mode: yaw_fix = math.radians(float(mode.split(":")[1]))     # side:<deg> faces this way (both directions)
            else: yaw_fix = min(cands, key=lambda y: abs(wrap(y - w.state().yaw)))
            r = heading_to(yaw_fix)
            if r != "ok": return r
        t_end = d.time + limit
        while d.time < t_end:
            s = tick()
            if s.fallen: return "fell"
            p = s.pos[:2]; along = float((p - a) @ u)
            if L - along < (0.12 if mode.startswith("side") else 0.15): return "ok"
            look = a + u * min(L, max(along, 0.0) + LOOK)
            if mode.startswith("side"):
                err = wrap(yaw_fix - s.yaw); fwd = np.array([math.cos(s.yaw), math.sin(s.yaw)])
                left = np.array([-fwd[1], fwd[0]])
                vy = VY * (1 if left @ u > 0 else -1)
                e_fwd = float((look - p) @ fwd)                                  # cross-track error seen along the robot's forward axis
                w.walk(float(np.clip(1.5 * e_fwd, -0.2, 0.2)), vy, float(np.clip(2.0 * err, -CMD_LIMIT[2], CMD_LIMIT[2])))
            else:
                rev = mode == "rev"
                dv = look - p; want = math.atan2(dv[1], dv[0]) + (math.pi if rev else 0.0)
                err = wrap(want - s.yaw); wz = float(np.clip(2.0 * err, -CMD_LIMIT[2], CMD_LIMIT[2]))
                if abs(err) > 0.5: w.walk(0.0, 0.0, wz)
                else: w.walk(-VX if rev else VX, 0.0, wz)
        return "timeout"

    def settle(sec):
        w.stop(); t_end = d.time + sec
        while d.time < t_end:
            if tick().fallen: return "fell"
        return "ok"

    pts, modes = parse(tour["route"])
    if side:
        for i, md in tour.get("side_alt", {}).items(): modes[i] = md
    t0 = time.perf_counter(); log = []; res = settle(0.5)
    for i in range(1, len(pts)):                     # there
        if res != "ok": break
        mode = "fwd" if modes[i] == "rev_back" else modes[i]
        res = segment(pts[i - 1], pts[i], mode); log.append((f"->{i}", mode, res))
    if res == "ok": res = settle(1.0)
    for i in range(len(pts) - 1, 0, -1):            # back, same segments in reverse
        if res != "ok": break
        mode = "rev" if modes[i] == "rev_back" else modes[i]
        res = segment(pts[i], pts[i - 1], mode); log.append((f"<-{i - 1}", mode, res))
    if res == "ok": res = settle(1.0)
    s = w.state()
    tag = tour["name"] + ("_side" if side else "")
    with open(OUT / f"{tag}_trace.csv", "w") as fh:
        fh.write("t,x,y,yaw,cmd_vx,cmd_vy,cmd_wz," + ",".join(f"{n}_deg" for n, _ in doors) + "\n")
        fh.writelines(",".join(map(str, r)) + "\n" for r in trace)
    door_moved = {n: round(max(abs(r[7 + i] - trace[0][7 + i]) for r in trace), 1) for i, (n, _) in enumerate(doors)}
    out = dict(name=tour["name"], room=tour["room"], result="PASS" if res == "ok" else "FAIL", why="" if res == "ok" else res,
               legs=log, modes=modes[1:], sim_s=round(d.time, 1), wall_s=round(time.perf_counter() - t0, 1),
               max_tilt_deg=round(st["max_tilt"], 1), min_torso_height_m=round(st["min_h"], 3), contact_ticks=st["n_contact"],
               contacts=st["contacts"], end_pos=[round(float(v), 3) for v in s.pos[:2]],
               end_error_m=round(float(np.linalg.norm(s.pos[:2] - pts[0])), 3),
               doors_pushed_deg={k: v for k, v in door_moved.items() if v >= 1.0})
    if rec:
        gif = OUT / f"{tag}.gif"; rec.save(gif); out["recording"] = str(gif.relative_to(ROOT)).replace("\\", "/")
        if res != "ok":
            DOC.mkdir(parents=True, exist_ok=True); shutil.copy2(gif, DOC / gif.name); out["recording"] = str((DOC / gif.name).relative_to(ROOT)).replace("\\", "/")
    return out


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--side", action="store_true", help="walk the tours' side_alt segments (narrow doorways) sideways")
    ap.add_argument("--export-routes", action="store_true", help="write work/tour/routes.json (for web/tests/tour_headless.mjs) and exit")
    a = ap.parse_args()
    if a.export_routes:
        OUT.mkdir(parents=True, exist_ok=True)
        rts = [dict(name=t["name"], room=t["room"], points=[[float(v) for v in q] for q in parse(t["route"])[0]], modes=parse(t["route"])[1]) for t in TOURS]
        json.dump(dict(look_ahead=LOOK, vx=VX, tours=rts), open(OUT / "routes.json", "w"), indent=1); print("wrote", OUT / "routes.json"); return
    OUT.mkdir(parents=True, exist_ok=True)
    prev = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else {}
    for t in TOURS:
        if a.only and t["name"] not in a.only: continue
        if a.side and not t.get("side_alt"): continue
        r = run_tour(t, record=not a.no_record, side=a.side)
        key = t["name"] + ("_side" if a.side else ""); prev[key] = r
        print(f"{r['result']}  {key:24s} {r['why']:8s} tilt<={r['max_tilt_deg']} h>={r['min_torso_height_m']} contacts={r['contact_ticks']} "
              f"{ {k: v['n'] for k, v in r['contacts'].items()} }  doors pushed {r['doors_pushed_deg']}  legs={[l[2] for l in r['legs']]}  ({r['sim_s']} s sim, {r['wall_s']} s wall)", flush=True)
    json.dump(prev, open(OUT / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
