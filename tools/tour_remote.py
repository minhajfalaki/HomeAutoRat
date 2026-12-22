"""Room tour through the Python server (Python teleop mode, end to end): connects to sim/server.py like the viewer does, sends only
walk/stop/reset messages, reads the robot's pose from the streamed body frames and fallen from the state messages, and drives the
waypoints of tools/tour_walk.py (work/tour/routes.json, --export-routes) with the same driver (pure pursuit, look-ahead 0.4 m, vx 0.4,
turn in place over 0.5 rad). PASS = no fall and every waypoint reached. Contacts are not visible over the socket (tools/tour_walk.py
counts them in process); door angles are (part qpos in each frame).

    .venv/Scripts/python.exe -m sim.server --speed 2      (in another terminal)
    .venv/Scripts/python.exe tools/tour_remote.py [--url ws://localhost:8765] [--only NAME ...]
Writes work/tour/results_remote.json.
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import numpy as np
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/tour"
WZ_MAX = 1.2


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Remote:
    def __init__(self, url):
        self.ws = connect(url, max_size=2 ** 22)
        h = json.loads(self.ws.recv())
        assert h["type"] == "hello" and h.get("robot"), "server has no robot"
        self.nb = len(h["bodies"]); self.root = h["bodies"].index(h["robot"]["root"])
        self.parts = [p["name"] for p in h["parts"]]; self.spawn = h["spawn"]
        self.t = 0.0; self.pos = None; self.yaw = 0.0; self.fallen = False; self.q = None

    def pump(self):
        """Block until the next binary frame; returns sim time."""
        while True:
            m = self.ws.recv()
            if isinstance(m, str):
                s = json.loads(m)
                if s.get("type") == "state": self.fallen = bool(s["fallen"])
                continue
            f = np.frombuffer(m, dtype="<f4"); o = 1 + 7 * self.root
            self.t = float(f[0]); self.pos = f[o:o + 2].astype(float)
            w, x, y, z = f[o + 3:o + 7].astype(float); self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.q = f[1 + 7 * self.nb:].astype(float)
            return self.t

    def send(self, **m):
        self.ws.send(json.dumps(m))


def run(r: Remote, tour, look, vx):
    r.send(type="reset")
    t_reset = time.perf_counter()
    while True:                                                    # wait for the reset to show up in the stream
        r.pump()
        if r.t < 0.5 and np.hypot(*(r.pos - r.spawn[:2])) < 0.05: break
        if time.perf_counter() - t_reset > 10: raise RuntimeError("reset not seen")
    doors = [i for i, n in enumerate(r.parts) if n.startswith("door_")]
    q0 = r.q[doors].copy(); qmax = np.zeros(len(doors))
    P = [np.array(p) for p in tour["points"]]; M = tour["modes"]

    def tick():
        r.pump(); qmax[:] = np.maximum(qmax, np.abs(r.q[doors] - q0)); return r

    def settle(sec):
        r.send(type="stop"); t_end = r.t + sec
        while r.t < t_end:
            if tick().fallen: return "fell"
        return "ok"

    def segment(a, b, mode, limit=30.0):
        L = float(np.linalg.norm(b - a)); u = (b - a) / L; t_end = r.t + limit
        while r.t < t_end:
            tick()
            if r.fallen: return "fell"
            along = float((r.pos - a) @ u)
            if L - along < 0.15: return "ok"
            lk = a + u * min(L, max(along, 0.0) + look); rev = mode == "rev"
            want = math.atan2(lk[1] - r.pos[1], lk[0] - r.pos[0]) + (math.pi if rev else 0.0)
            err = wrap(want - r.yaw); wz = float(np.clip(2.0 * err, -WZ_MAX, WZ_MAX))
            if abs(err) > 0.5: r.send(type="walk", vx=0.0, vy=0.0, wz=wz)
            else: r.send(type="walk", vx=-vx if rev else vx, vy=0.0, wz=wz)
        return "timeout"

    t0 = time.perf_counter(); legs = []; res = settle(0.5); t_start = r.t
    for i in range(1, len(P)):
        if res != "ok": break
        res = segment(P[i - 1], P[i], "fwd" if M[i] == "rev_back" else M[i]); legs.append(res)
    if res == "ok": res = settle(1.0)
    for i in range(len(P) - 1, 0, -1):
        if res != "ok": break
        res = segment(P[i], P[i - 1], "rev" if M[i] == "rev_back" else M[i]); legs.append(res)
    if res == "ok": res = settle(1.0)
    return dict(name=tour["name"], room=tour["room"], result="PASS" if res == "ok" else "FAIL", why="" if res == "ok" else res, legs=legs,
                sim_s=round(r.t - t_start, 1), wall_s=round(time.perf_counter() - t0, 1), end_error_m=round(float(np.hypot(*(r.pos - P[0]))), 3),
                doors_pushed_deg={r.parts[d]: round(math.degrees(v), 1) for d, v in zip(doors, qmax) if math.degrees(v) >= 1.0})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="ws://localhost:8765"); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    R = json.load(open(OUT / "routes.json")); r = Remote(a.url); out = {}; ok = True
    for t in R["tours"]:
        if a.only and t["name"] not in a.only: continue
        res = run(r, t, R["look_ahead"], R["vx"]); out[t["name"]] = res; ok &= res["result"] == "PASS"
        print(f"{res['result']}  {res['name']:18s} {res['why']:8s} doors pushed {res['doors_pushed_deg']} legs={res['legs']} "
              f"({res['sim_s']} s sim, {res['wall_s']} s wall)", flush=True)
    r.send(type="reset")
    json.dump(out, open(OUT / "results_remote.json", "w"), indent=1)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
