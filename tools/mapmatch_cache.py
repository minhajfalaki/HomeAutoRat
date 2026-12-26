"""Replay each recorded walk once and keep the live clouds for map matching (SPEC_PERCEPTION 4e; tune on logs).

    .venv/Scripts/python.exe tools/mapmatch_cache.py                  # every walk in logs/walks/, one process per walk
    .venv/Scripts/python.exe tools/mapmatch_cache.py spin --jobs 1 [--limit 30]

The live cloud (perception.mapmatch.MapMatcher.live_cloud: stereo depth 0.3-3 m, 2.5 cm voxels, outliers removed) is in the
camera frame and does not depend on the filter, so it is built once here, from the projector-on frames (full depth fill;
the projector-off frames go to VO, decision 83), at most every `--every` s (4 Hz: the eval matches at 1-2 Hz, spec). Kept per
frame: its stamp, t_ready (stamp + camera latency) and the time the cloud took to build (it adds to the delay into the
filter, with the ICP time measured in tools/mapmatch_eval.py). Points as int16 mm (1 mm steps; the voxels are 25 mm).
Truth is not read here.

Output: work/map_4e/cache/<walk>.pkl
"""
import argparse, pickle, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "work/map_4e/cache"
PY = str(ROOT / ".venv/Scripts/python.exe")


def build(path: Path, every: float, limit: float | None) -> dict:
    from perception.mapmatch import MapMatcher, MatchParams
    from perception.robot import RobotModel
    from sensors.replay import calibration, replay
    robot = RobotModel(); K = calibration(path)
    mm = MapMatcher(None, robot.cam, MatchParams())
    frames = []; t_last = -1e9; t0 = None; w0 = time.perf_counter(); n_seen = {"active": 0, "passive": 0, "": 0}
    for s in replay(path, images=False, topics=["/cam/depth"]):
        fr = s.data
        n_seen[fr.mode] = n_seen.get(fr.mode, 0) + 1
        t0 = s.stamp if t0 is None else t0
        if limit and s.stamp - t0 > limit:
            break
        if fr.mode not in ("active", "") or s.stamp - t_last < every - 1e-6:
            continue
        c0 = time.perf_counter(); q = mm.live_cloud(fr.depth, K); dt = time.perf_counter() - c0
        frames.append(dict(t=s.stamp, t_ready=s.t_ready, build_s=dt, q_mm=np.round(q * 1000).astype(np.int16)))
        t_last = s.stamp
    return dict(name=path.stem, K=K, every=every, frames=frames, modes=n_seen, wall_s=time.perf_counter() - w0)


def load(name: str) -> dict:
    W = pickle.load(open(CACHE / f"{name}.pkl", "rb"))
    for f in W["frames"]:
        f["q"] = f["q_mm"].astype(np.float64) / 1000.0
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--logs", default=str(ROOT / "logs/walks"))
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--every", type=float, default=0.25)
    ap.add_argument("--limit", type=float, default=0.0, help="first N s only (a quick look)")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    names = a.names or sorted(p.stem for p in Path(a.logs).glob("*.mcap"))
    if a.one:
        for nm in names:
            W = build(Path(a.logs) / f"{nm}.mcap", a.every, a.limit or None)
            pickle.dump(W, open(CACHE / f"{nm}.pkl", "wb"))
            n = [len(f["q_mm"]) for f in W["frames"]]
            print(f"{nm}: {len(W['frames'])} clouds, points median {int(np.median(n))} (min {min(n)}), build median "
                  f"{1000 * np.median([f['build_s'] for f in W['frames']]):.0f} ms, modes {W['modes']}, {W['wall_s']:.0f} s", flush=True)
        return
    todo, running = list(names), []
    extra = ["--every", str(a.every), "--limit", str(a.limit), "--logs", a.logs]
    while todo or running:
        while todo and len(running) < a.jobs:
            running.append(subprocess.Popen([PY, __file__, todo.pop(0), "--one", *extra]))
        time.sleep(2)
        running = [p for p in running if p.poll() is None]


if __name__ == "__main__":
    main()
