"""Camera evaluation of the visual model: what a head-mounted RealSense D435i would get from its two depth imagers.

    py -3.12 tools/cam_eval.py --tag before|after [--scene model/scene_cam.xml] [--views 0,17,...]

Poses: work/cam/poses.json (tools/cam_paths.py: 200 poses along the nav_eval paths). Camera: model/scene_cam.xml's mocap rig
(1280 x 720, vertical FOV 58 deg, baseline 50 mm), at 0.80 m (the top of Berkeley Humanoid Lite, docs/robot_notes.md), pitched
20 deg down, facing along the path. Lights: the 8 lamp fittings nearest the camera (fixed-function limit), plus the headlight's
ambient. The robot itself is not in the scene. The imagers are monochrome: left/right images are rendered in colour and
converted to grey (OpenCV BGR2GRAY). No IR projector pattern: this measures passive stereo, the worst case.

Per view:
  orb        ORB keypoints (OpenCV ORB, nfeatures 20000, FAST threshold 20, 8 levels) in the left image
  grid       share of the 4 x 4 grid cells of the left image holding at least one keypoint
  sgbm_valid share of left-image pixels with a valid SGBM disparity (StereoSGBM 3-way, 128 disparities, block 5,
             uniqueness 10, speckle window 100 / range 2, LR check 1 px); the 128 px band at the left edge counts as invalid,
             as it does on the real camera
  sgbm_ok    share with a valid disparity within 1 px of the true disparity (from the rendered depth): valid and right
Per material (segmentation render): pixel share, keypoints per 100k px, SGBM valid and ok shares over that material's pixels.
Outputs: work/cam/<tag>/views.csv, materials.csv, summary.json; left/right PNGs of --save views in work/cam/<tag>/img/.
"""
import os, sys
if sys.platform == "win32":
    os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")   # NVIDIA GPU for offscreen OpenGL (see sensors/__init__.py)
import argparse, csv, json, math, sys, time
from pathlib import Path
import cv2
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.house import HOUSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAM_H, PITCH = 0.80, 20.0
HUMAN_H, HUMAN_PITCH = 1.60, 8.0
NDISP = 128


def quat_yaw_pitch(yaw, pitch_down_deg):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2); p = math.radians(pitch_down_deg)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    qz = np.array([cy, 0, 0, sy]); qy = np.array([cp, 0, sp, 0])        # +rotation about y tips the x axis down
    out = np.zeros(4); mujoco.mju_mulQuat(out, qz, qy); return out


class Cam:
    def __init__(self, scene):
        self.m = mujoco.MjModel.from_xml_path(str(scene)); self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, 720, 1280)
        self.lamps = np.array([self.m.light_pos[i] for i in range(self.m.nlight)])
        self.cl = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_left")
        self.cr = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_right")
        self.f = 360 / math.tan(math.radians(self.m.cam_fovy[self.cl]) / 2)
        self.B = float(np.linalg.norm(self.m.cam_pos[self.cl] - self.m.cam_pos[self.cr]))
        init = {self.m.numeric(i).name[8:]: float(self.m.numeric_data[self.m.numeric_adr[i]]) for i in range(self.m.nnumeric) if self.m.numeric(i).name.startswith("initial:")}
        for n, v in init.items():                                        # starting state, as the robot scene starts
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0: self.d.qpos[self.m.jnt_qposadr[j]] = v

    def place(self, x, y, z, yaw, pitch):
        self.d.mocap_pos[0] = (x, y, z); self.d.mocap_quat[0] = quat_yaw_pitch(yaw, pitch)
        dist = np.linalg.norm(self.lamps - np.array([x, y, z]), axis=1)
        self.m.light_active[:] = 0; self.m.light_active[np.argsort(dist)[:8]] = 1
        mujoco.mj_forward(self.m, self.d)

    def rgb(self, cam):
        self.r.update_scene(self.d, camera=cam); return self.r.render().copy()

    def depth(self, cam):
        self.r.enable_depth_rendering(); self.r.update_scene(self.d, camera=cam); z = self.r.render().copy(); self.r.disable_depth_rendering(); return z

    def seg(self, cam):
        self.r.enable_segmentation_rendering(); self.r.update_scene(self.d, camera=cam); s = self.r.render().copy(); self.r.disable_segmentation_rendering()
        gid = s[..., 0]; mat = np.where(gid >= 0, self.m.geom_matid[np.clip(gid, 0, None)], -1)
        return np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), mat, -1)


ORB = cv2.ORB_create(nfeatures=20000, fastThreshold=20, nlevels=8)
SGBM = cv2.StereoSGBM_create(minDisparity=0, numDisparities=NDISP, blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1,
                             uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def measure(gl, gr, z, f, B):
    kp = ORB.detect(gl, None)
    pts = np.array([k.pt for k in kp]) if kp else np.zeros((0, 2))
    H, W = gl.shape
    cells = set(zip((pts[:, 0] * 4 // W).astype(int), (pts[:, 1] * 4 // H).astype(int))) if len(pts) else set()
    disp = SGBM.compute(gl, gr).astype(np.float32) / 16.0
    valid = disp >= 0
    with np.errstate(divide="ignore"):
        gt = np.where(z > 0, f * B / np.maximum(z, 1e-6), 0)
    ok = valid & (np.abs(disp - gt) <= 1.0)
    return dict(orb=len(kp), grid=len(cells) / 16, sgbm_valid=float(valid.mean()), sgbm_ok=float(ok.mean())), pts, valid, ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--scene", default=str(HOUSE.cam))
    ap.add_argument("--save", default="", help="comma-separated view indices to save images for"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "work/cam" / a.tag; (out / "img").mkdir(parents=True, exist_ok=True)
    poses = json.load(open(ROOT / "work/cam/poses.json"))["poses"]
    if a.limit: poses = poses[:a.limit]
    save = {int(s) for s in a.save.split(",") if s}
    C = Cam(a.scene); m = C.m
    names = [m.material(i).name for i in range(m.nmat)]
    agg = {}; rows = []; t0 = time.time()
    for p in poses:
        C.place(p["x"], p["y"], CAM_H, p["yaw"], PITCH)
        L = C.rgb("cam_left"); R = C.rgb("cam_right")
        gl = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY); gr = cv2.cvtColor(R, cv2.COLOR_RGB2GRAY)
        z = C.depth("cam_left"); s = C.seg("cam_left")
        met, pts, valid, ok = measure(gl, gr, z, C.f, C.B)
        # per material
        kpm = np.full(len(pts), -1)
        if len(pts):
            kpm = s[np.clip(pts[:, 1].astype(int), 0, 719), np.clip(pts[:, 0].astype(int), 0, 1279)]
        ids, cnt = np.unique(s, return_counts=True)
        dom = []
        for i, c in zip(ids, cnt):
            if i < 0: continue
            mk = s == i
            A = agg.setdefault(int(i), dict(px=0, kp=0, valid=0, ok=0, views=0))
            A["px"] += int(c); A["kp"] += int((kpm == i).sum()); A["valid"] += int(valid[mk].sum()); A["ok"] += int(ok[mk].sum()); A["views"] += 1
            dom.append((int(c), names[i]))
        dom.sort(reverse=True)
        row = dict(i=p["i"], room=p["room"], x=p["x"], y=p["y"], yaw=p["yaw"], **{k: round(v, 4) for k, v in met.items()},
                   top_materials="; ".join(f"{n} {c / s.size:.0%}" for c, n in dom[:3]))
        rows.append(row)
        if p["i"] in save:
            cv2.imwrite(str(out / "img" / f"v{p['i']:03d}_left.png"), gl); cv2.imwrite(str(out / "img" / f"v{p['i']:03d}_right.png"), gr)
    with open(out / "views.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mrows = []
    for i, A in sorted(agg.items(), key=lambda kv: -kv[1]["px"]):
        mrows.append(dict(material=names[i], px_share=round(A["px"] / (len(rows) * 1280 * 720), 4), views=A["views"],
                          kp_per_100k=round(A["kp"] / A["px"] * 1e5, 1), sgbm_valid=round(A["valid"] / A["px"], 4), sgbm_ok=round(A["ok"] / A["px"], 4)))
    with open(out / "materials.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(mrows[0])); w.writeheader(); w.writerows(mrows)
    def summ(rs):
        return dict(n=len(rs), orb_median=float(np.median([r["orb"] for r in rs])), orb_p10=float(np.percentile([r["orb"] for r in rs], 10)),
                    grid_mean=round(float(np.mean([r["grid"] for r in rs])), 3), grid_full_share=round(float(np.mean([r["grid"] == 1 for r in rs])), 3),
                    sgbm_valid_mean=round(float(np.mean([r["sgbm_valid"] for r in rs])), 3), sgbm_ok_mean=round(float(np.mean([r["sgbm_ok"] for r in rs])), 3))
    S = dict(tag=a.tag, scene=a.scene, all=summ(rows), rooms={r: summ([x for x in rows if x["room"] == r]) for r in sorted({x["room"] for x in rows})},
             camera=dict(height_m=CAM_H, pitch_down_deg=PITCH, f_px=round(C.f, 1), baseline_m=round(C.B, 4)), seconds=round(time.time() - t0))
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(S["all"]), f"{S['seconds']} s")


if __name__ == "__main__":
    main()
