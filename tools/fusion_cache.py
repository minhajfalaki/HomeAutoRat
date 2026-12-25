"""Replay each recorded walk once and keep what the fusion filter needs, without images (SPEC_PERCEPTION 4d step 6: tune on logs).

    .venv/Scripts/python.exe tools/fusion_cache.py                   # every walk in logs/walks/, one process per walk
    .venv/Scripts/python.exe tools/fusion_cache.py spin --jobs 1

Visual odometry is the slow part of a replay (3-4 min per walk). It does not depend on the filter, so it runs once here, on the
same samples the robot would get (sensors.replay, emitter-off frames, perception.vo with its 4c parameters), and its results are
kept with the time each was ready: the frame's t_ready (stamp + camera latency) plus VO's own measured compute time for that
frame. Everything else is kept raw (torso IMU, foot contacts, encoders), so the leg odometry's thresholds can still be tuned.
The true pose is kept for scoring only; tools/fusion_eval.py never passes it to the filter.

Output: work/fusion_4d/cache/<walk>.pkl
"""
import argparse, pickle, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "work/fusion_4d/cache"
PY = str(ROOT / ".venv/Scripts/python.exe")


def build(path: Path) -> dict:
    import cv2
    cv2.setNumThreads(2)
    from perception.robot import RobotModel
    from perception.vo import VisualOdometry
    from sensors.replay import calibration, metadata, replay
    robot = RobotModel(); K = calibration(path)
    vo = VisualOdometry(robot, K)
    imu = {"gyro": [], "accel": []}; contacts = []; enc = []; vo_out = []; truth = []
    w0 = time.perf_counter()
    for s in replay(path, truth=True):
        nm = s.sensor
        if nm == "truth/pose":
            truth.append((s.t_ready, s.data[0], s.data[1]))
        elif nm.startswith("truth/"):
            continue
        elif nm.startswith("torso_imu/"):
            imu[nm.split("/")[1]].append((s.stamp, s.t_ready, s.data))
        elif nm.startswith("contact/"):
            contacts.append((s.stamp, s.t_ready, nm, bool(s.data[0])))
        elif nm == "encoders":
            enc.append((s.stamp, s.t_ready, s.data[0], s.data[1]))
        elif nm == "camera_imu/gyro":
            vo.gyro(s)
        elif nm == "d435i":
            c0 = time.perf_counter(); r = vo.frame(s); dt = time.perf_counter() - c0
            if r is not None:
                vo_out.append(dict(t=r.t, t_prev=r.t_prev, R=r.R, p=r.p, cov=r.cov, ok=r.ok, reason=r.reason, tracks=r.tracks,
                                   with_depth=r.with_depth, inliers=r.inliers, rmse_px=r.rmse_px, t_ready=s.t_ready, compute_s=dt))
    arr = lambda L: (np.array([x[0] for x in L]), np.array([x[1] for x in L]), np.array([x[2] for x in L]))
    md = metadata(path)
    return dict(name=path.stem, K=K, imu={k: arr(v) for k, v in imu.items()}, contacts=contacts,
                enc=(np.array([x[0] for x in enc]), np.array([x[1] for x in enc]), np.array([x[2] for x in enc]),
                     np.array([x[3] for x in enc])),
                vo=vo_out, truth=arr(truth), run=md.get("run", {}), truth_biases=md.get("truth_biases", {}),
                wall_s=time.perf_counter() - w0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--logs", default=str(ROOT / "logs/walks"))
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    names = a.names or sorted(p.stem for p in Path(a.logs).glob("*.mcap"))
    if a.one:
        for nm in names:
            W = build(Path(a.logs) / f"{nm}.mcap")
            pickle.dump(W, open(CACHE / f"{nm}.pkl", "wb"))
            print(f"{nm}: {len(W['vo'])} VO frames, {len(W['imu']['gyro'][0])} gyro samples, {W['wall_s']:.0f} s", flush=True)
        return
    todo, running = list(names), []
    while todo or running:
        while todo and len(running) < a.jobs:
            nm = todo.pop(0)
            running.append(subprocess.Popen([PY, __file__, nm, "--one", "--logs", a.logs]))
        time.sleep(2)
        running = [p for p in running if p.poll() is None]


if __name__ == "__main__":
    main()
