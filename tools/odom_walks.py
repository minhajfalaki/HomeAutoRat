"""The 5 standard test walks of SPEC_PERCEPTION 4c step 1, and a launcher that records them to logs/walks/<name>.mcap.

    .venv/Scripts/python.exe tools/odom_walks.py                 # record all 5 (2 at a time), in the background of each other
    .venv/Scripts/python.exe tools/odom_walks.py spin doorways   # only these
    .venv/Scripts/python.exe tools/odom_walks.py --list
    .venv/Scripts/python.exe tools/odom_walks.py --doors         # the same routes with random doors, to logs/walks_doors

House-specific (room names, points in this flat), like the rest of tools/. Each walk is a tools/sensor_record.py command line:
lockstep (every camera frame), projector `alternate` (on for even frames, off for odd: depth for map matching from the lit
frames, images for visual odometry from the dark ones, decision 83), no right IR image and no true depth in the log (size;
stereo depth is logged). Each walk has its own seed, so the IMU biases differ between walks.

Plain-wall stops come from the camera evaluation's 200 views (work/cam/after/views.csv): the views with the fewest ORB
keypoints, all facing painted walls (chalk paint in the hall, master bedroom and kitchen; the balcony's plain end).
"""
import argparse, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/Scripts/python.exe") if (ROOT / ".venv/Scripts/python.exe").exists() else sys.executable

LOOP = "living,balcony,living,hall,guest_bedroom,open_bathroom,kids_room,hall,master_bedroom,attached_toilet,master_bedroom,kitchen"
WALKS = {
    # every room, slowly (follower top speed 0.25 m/s); ~41 m of path
    "slow_loop": dict(args=["--route", LOOP, "--vmax", "0.25"], seed=10, limit=330),
    # the same loop at 0.6 m/s, lateral acceleration 0.12 m/s^2 (the policy holds 0.75 m/s straight: docs/envelope_sweep.csv)
    "fast_loop": dict(args=["--route", LOOP, "--vmax", "0.6", "--a-lat", "0.12"], seed=11, limit=240),
    # on the spot in the living room: 0.8 rad/s (the policy's top in-place turn rate, decision 51) each way, with pauses
    "spin": dict(args=["--route", "living", "--spin", "0.8:45,0:4,-0.8:45,0:4,0.8:20,-0.8:20,0:4"], seed=12, limit=200),
    # in and out through every house doorway and the balcony slider
    # (the master bedroom and its toilet come last: on the first recording, master bedroom -> hall found no path, most
    # likely a passive door leaf pushed shut, the known 4a door issue; the recorder now logs every door's angle per leg)
    "doorways": dict(args=["--route", "living,balcony,living,hall,guest_bedroom,hall,open_bathroom,hall,kids_room,hall,"
                           "master_bedroom,attached_toilet,master_bedroom"], seed=13, limit=300),
    # to the plainest walls, arriving facing them (x:y:yaw_deg)
    "plain_walls": dict(args=["--route", "living,4.27:1.12:-82,living,hall,6.65:6.95:3,4.75:9.04:47,7.73:8.32:17,7.03:2.93:-87"],
                        seed=14, limit=300),
}
# The same routes with random doors (tools/door_script.py), for the default robot (legs_tucked), to logs/walks_doors. It cannot walk below 0.3 m/s or
# turn reliably below 1.0 rad/s (config/robot.yaml), so the slow loop and the spin are as slow as it goes.
DOOR_WALKS = {
    "dr_slow_loop": dict(args=["--route", LOOP, "--vmax", "0.3", "--door-seed", "20"], seed=20, limit=420),
    "dr_fast_loop": dict(args=["--route", LOOP, "--vmax", "0.6", "--a-lat", "0.12", "--door-seed", "21"], seed=21, limit=360),
    "dr_spin": dict(args=["--route", "living", "--spin", "0:1,1.0:30,0:14,-1.0:30,0:14,1.0:20,-1.0:20,0:10", "--door-seed", "22"], seed=22, limit=200),
    "dr_doorways": dict(args=[*WALKS["doorways"]["args"], "--door-seed", "23"], seed=23, limit=420),
    "dr_plain_walls": dict(args=[*WALKS["plain_walls"]["args"], "--door-seed", "24"], seed=24, limit=360),
}


def command(name: str, out_dir: Path) -> list[str]:
    w = {**WALKS, **DOOR_WALKS}[name]
    return [PY, str(ROOT / "tools/sensor_record.py"), *w["args"], "--seed", str(w["seed"]), "--limit", str(w["limit"]),
            "--mode", "alternate", "--no-right", "--no-truth-depth", "--out", str(out_dir / f"{name}.mcap")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out-dir", help="default logs/walks, or logs/walks_doors with --doors")
    ap.add_argument("--doors", action="store_true", help="the walks with random doors (DOOR_WALKS)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = a.names or list(DOOR_WALKS if a.doors else WALKS)
    a.out_dir = a.out_dir or str(ROOT / ("logs/walks_doors" if a.doors else "logs/walks"))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.list:
        for n in names:
            print(n, " ".join(command(n, out)[2:]))
        return
    todo, running = list(names), {}
    while todo or running:
        while todo and len(running) < a.jobs:
            n = todo.pop(0)
            f = open(out / f"{n}.txt", "w")
            running[n] = (subprocess.Popen(command(n, out), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT), f, time.time())
            print(f"started {n}", flush=True)
        for n, (p, f, t0) in list(running.items()):
            if p.poll() is None and time.time() - t0 > 3600:
                p.kill(); p.wait(); print(f"{n}: KILLED after an hour", flush=True)
            if p.poll() is not None:
                f.close(); del running[n]
                print(f"{n}: exit {p.returncode} after {time.time() - t0:.0f} s (output: {out / (n + '.txt')})", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
