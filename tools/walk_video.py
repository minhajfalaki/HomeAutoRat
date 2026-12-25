"""MP4 videos of the recorded walks: what the robot's camera saw (for people to watch; nothing reads them).

    .venv/Scripts/python.exe tools/walk_video.py                      # every walk in logs/walks/, plus all_walks.mp4
    .venv/Scripts/python.exe tools/walk_video.py spin --logs logs/walks_v1

Each frame: the left IR image (left half) beside the stereo depth (right half: near = warm, far = cool, black = no depth),
with the walk's name and time. Only the emitter-off frames are used (15 fps, real time): with the projector alternating,
every frame would flicker. Output: work/videos/<walk>.mp4 and work/videos/all_walks.mp4 (the walks one after another).
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sensors.replay import replay

OUT = ROOT / "work/videos"
ORDER = ("slow_loop", "fast_loop", "spin", "doorways", "plain_walls")
W_OUT = 1280                                         # output width (two 640-wide panels)


def frames(path: Path):
    t0 = None
    for s in replay(path, topics=["/cam/ir_left", "/cam/depth"]):
        fr = s.data
        if s.sensor != "d435i" or (fr.mode and fr.mode != "passive") or fr.left is None:
            continue
        t0 = s.stamp if t0 is None else t0
        yield s.stamp - t0, fr.left, fr.depth


def compose(name: str, t: float, left, depth) -> np.ndarray:
    h, w = left.shape[:2]; pw = W_OUT // 2; ph = int(round(h * pw / w))
    a = cv2.cvtColor(cv2.resize(left, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    if depth is not None:
        d = np.clip((depth - 0.3) / (4.0 - 0.3), 0, 1)
        b = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)
        b[~(depth > 0)] = 0
        b = cv2.resize(b, (pw, ph), interpolation=cv2.INTER_NEAREST)
    else:
        b = np.zeros_like(a)
    img = np.vstack([np.full((36, W_OUT, 3), 25, np.uint8), np.hstack([a, b])])
    txt = f"{name}   {int(t // 60)}:{t % 60:04.1f}"
    cv2.putText(img, txt, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(img, "camera (IR, projector off)", (pw - 300, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(img, "stereo depth 0.3-4 m (black: none)", (W_OUT - 360, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1,
                cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--logs", default=str(ROOT / "logs/walks"))
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-s", type=float, default=None, help="stop each walk after this many seconds (a quick test)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(a.logs).glob("*.mcap")}
    names = a.names or [n for n in ORDER if n in have] + sorted(have - set(ORDER))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    joined = None
    for nm in names:
        out = None; n = 0
        for t, left, depth in frames(Path(a.logs) / f"{nm}.mcap"):
            if a.max_s is not None and t > a.max_s:
                break
            img = compose(nm, t, left, depth)
            if out is None:
                size = (img.shape[1], img.shape[0])
                out = cv2.VideoWriter(str(OUT / f"{nm}.mp4"), fourcc, a.fps, size)
                if not a.names and joined is None:
                    joined = cv2.VideoWriter(str(OUT / "all_walks.mp4"), fourcc, a.fps, size)
            out.write(img); n += 1
            if joined is not None:
                joined.write(img)
        if out is not None:
            out.release()
        print(f"{nm}: {n} frames, {n / a.fps:.0f} s -> {OUT / (nm + '.mp4')}", flush=True)
    if joined is not None:
        joined.release(); print(f"all: {OUT / 'all_walks.mp4'}")


if __name__ == "__main__":
    main()
