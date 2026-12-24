"""Before/after render sheets of chosen views (MuJoCo renderer, the camera scene's lighting).

    py -3.12 tools/cam_renders.py --views 59,194,15,17,49,183 --before work/cam/before_scene/scene_cam.xml --after model/scene_cam.xml
        -> docs/renders/textures/view_<i>_<room>.png and all_views.png (the gate copies were converted to JPEG)

Per view, two rows (before, after) and two columns:
  robot camera  0.80 m, 20 deg down, left imager in grey (what the depth camera sees), ORB keypoints marked in green
  human eye     1.60 m, 8 deg down, same position and heading, colour, same vertical FOV
Poses from work/cam/poses.json; the robot camera's numbers for that view (ORB count, 4x4 grid, SGBM ok) are written on it.
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam_eval as CE

ROOT = Path(__file__).resolve().parents[1]


def label(img, text, y=28):
    cv2.rectangle(img, (0, y - 24), (img.shape[1], y + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2, cv2.LINE_AA)
    return img


def views(scene, idx, poses, tag):
    C = CE.Cam(scene); out = {}
    for i in idx:
        p = poses[i]
        C.place(p["x"], p["y"], CE.CAM_H, p["yaw"], CE.PITCH)
        L = C.rgb("cam_left"); R = C.rgb("cam_right")
        gl = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY); gr = cv2.cvtColor(R, cv2.COLOR_RGB2GRAY)
        met, pts, _, _ = CE.measure(gl, gr, C.depth("cam_left"), C.f, C.B)
        rob = cv2.cvtColor(gl, cv2.COLOR_GRAY2BGR)
        for x, y in pts.astype(int): cv2.circle(rob, (x, y), 3, (0, 220, 0), 1, cv2.LINE_AA)
        label(rob, f"{tag}  robot cam 0.8 m  ORB {met['orb']}  grid {met['grid']:.2f}  SGBM ok {met['sgbm_ok']:.0%}")
        C.place(p["x"], p["y"], CE.HUMAN_H, p["yaw"], CE.HUMAN_PITCH)
        hum = label(cv2.cvtColor(C.rgb("cam_left"), cv2.COLOR_RGB2BGR), f"{tag}  eye height 1.6 m")
        out[i] = (rob, hum)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--views", required=True)
    ap.add_argument("--before", required=True); ap.add_argument("--after", required=True)
    a = ap.parse_args()
    idx = [int(v) for v in a.views.split(",")]
    poses = json.load(open(ROOT / "work/cam/poses.json"))["poses"]
    B = views(a.before, idx, poses, "BEFORE"); A = views(a.after, idx, poses, "AFTER")
    dst = ROOT / "docs/renders/textures"; dst.mkdir(parents=True, exist_ok=True)
    small = []
    for i in idx:
        p = poses[i]
        sheet = np.vstack([np.hstack(B[i]), np.hstack(A[i])])
        cv2.imwrite(str(dst / f"view_{i:03d}_{p['room']}.png"), cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA))
        small.append(cv2.resize(sheet, (sheet.shape[1] // 4, sheet.shape[0] // 4), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(dst / "all_views.png"), np.vstack(small))
    print("wrote", dst)


if __name__ == "__main__":
    main()
