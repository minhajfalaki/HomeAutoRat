"""4b gate evidence (SPEC_PERCEPTION 4b): stereo depth per room, error vs distance, passive vs active fill, IMU Allan deviation.

    .venv/Scripts/python.exe tools/sensor_eval.py [--per-room 8] [--allan-s 3600] [--skip-allan] [--skip-depth]

Depth: the robot stands (policy on, 0.6 s settle) at camera poses along the nav_eval paths (work/cam/poses.json from
tools/cam_paths.py, room-labelled), up to --per-room poses per room spread along the list. At each pose one frame in each
projector mode; stereo depth (StereoSGBM) scored against MuJoCo's exact depth pass (exact_truth).
  fill rate = valid stereo pixels / pixels with something between 0.3 and 3 m (the camera's ideal range) in the true depth;
  error bins of 0.25 m on true depth: RMS and median |error|, all poses pooled.
Allan: each IMU channel's noise model run alone for --allan-s seconds at its own rate on a constant true signal (no physics:
the robot's sway is not noise), against the datasheet white-noise density N (sigma = N / sqrt(tau)) and the bias-walk
density K (sigma = K sqrt(tau / 3)).
Outputs: docs/renders/sensors_4b/{rooms.png, depth_error.png, fill_by_room.png, allan_torso.png, allan_cam.png},
work/sensors_4b/eval.json. House-specific (pose file, room names), like the rest of tools/.
"""
import argparse, json, math, sys, time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402
OUT = ROOT / "docs/renders/sensors_4b"; WORK = ROOT / "work/sensors_4b"
SAMPLE_ROOMS = ["living", "hall", "kitchen", "master_bedroom", "guest_bedroom", "kids_room"]
C1, C2, C3, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"   # dataviz default slots 1-3, text inks


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2); ax.grid(True, color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)


def colour_depth(z, zmax=4.0):
    v = np.clip(z / zmax, 0, 1)
    img = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[z <= 0] = 0
    return img


def depth_eval(a):
    import nav_eval as NE
    from robot.walker import Walker
    from sensors.config import SensorConfig
    from sensors.camera import StereoCamera
    from sensors.depth import StereoDepth, error_by_distance, fill_rate
    from sim.nav_bridge import SceneNav
    from sim.scene import load_scene, reset_scene

    poses = json.load(open(ROOT / "work/cam/poses.json")); poses = poses["poses"] if isinstance(poses, dict) else poses
    rooms = sorted({p["room"] for p in poses})
    pick = []
    for r in rooms:
        ps = [p for p in poses if p["room"] == r]
        idx = np.unique(np.linspace(0, len(ps) - 1, min(a.per_room, len(ps))).round().astype(int))
        pick += [ps[i] for i in idx]
    m, d = load_scene(HOUSE.sensors)
    w = Walker(m, d); sn = SceneNav(m, d, w)
    cfg = SensorConfig()
    cam = StereoCamera(m, cfg, np.random.default_rng(0), exact_truth=True)
    st = StereoDepth(cfg, cam.K, cam.baseline)
    lo, hi = cfg.get("d435i.ideal_range_m")
    rows, err = [], {"active": [], "passive": []}
    samples = {}
    for p in pick:
        reset_scene(m, d); mujoco.mj_forward(m, d)
        bx, by = sn.base_pose_for(p["x"], p["y"], p["yaw"])
        w.spawn_pos = np.array([bx, by, NE.floor_z(m, d, p["x"], p["y"], sn.robot.root)]); w.spawn_yaw = p["yaw"]
        w.reset(); w.run(0.6)
        row = dict(i=p["i"], room=p["room"], x=p["x"], y=p["y"], yaw=p["yaw"], fell=bool(w.fallen))
        frames = {}
        for mode in ("active", "passive"):
            cam.mode = mode
            fr = cam.measure(m, d, d.time)
            t0 = time.perf_counter(); z = st.compute(fr.left, fr.right); row[f"match_ms_{mode}"] = round(1e3 * (time.perf_counter() - t0), 1)
            row[f"fill_{mode}"] = round(fill_rate(z, fr.depth_true, lo, hi), 4)
            row[f"render_ms_{mode}"] = round(1e3 * fr.render_s, 1)
            if mode == "active":
                row["dots"] = fr.dots
            err[mode].append(error_by_distance(z, fr.depth_true))
            frames[mode] = (fr, z)
        row["true_in_range"] = round(float(((frames["active"][0].depth_true >= lo) & (frames["active"][0].depth_true <= hi)).mean()), 4)
        rows.append(row)
        print(f"{p['room']:16s} pose {p['i']:3d}  fill active {row['fill_active']:.3f} passive {row['fill_passive']:.3f}  dots {row['dots']}", flush=True)
        # sample image per room: the pose with the most of the view in range (an informative view, not a wall)
        if p["room"] in SAMPLE_ROOMS and row["true_in_range"] > samples.get(p["room"], (-1,))[0]:
            fa, za = frames["active"]; _, zp = frames["passive"]
            samples[p["room"]] = (row["true_in_range"], fa.left.copy(), za.copy(), zp.copy(), fa.depth_true.copy(), p["i"])

    # per room
    by_room = {}
    for r in rooms:
        rs = [x for x in rows if x["room"] == r]
        by_room[r] = dict(poses=len(rs), fill_active=round(float(np.mean([x["fill_active"] for x in rs])), 3),
                          fill_passive=round(float(np.mean([x["fill_passive"] for x in rs])), 3))
    # pooled error by distance: per bin, pixel-weighted (RMS from mean square, median approximated by the weighted median of
    # per-frame medians)
    pooled = {}
    for mode, E in err.items():
        E = np.array(E)                                    # (frames, bins, 5): centre, rms, med, fill, n
        cen = E[0, :, 0]; out = []
        for b in range(E.shape[1]):
            n = E[:, b, 4]; f = E[:, b, 3]; nv = np.nan_to_num(n * f)
            ok = nv > 0
            if nv.sum() < 200:
                out.append([cen[b], np.nan, np.nan, np.nan, int(n.sum())]); continue
            rms = math.sqrt(float(np.sum(nv[ok] * E[ok, b, 1] ** 2) / nv[ok].sum()))
            o = np.argsort(E[ok, b, 2]); cw = np.cumsum(nv[ok][o]); med = float(E[ok, b, 2][o][np.searchsorted(cw, cw[-1] / 2)])
            out.append([cen[b], rms, med, float(nv.sum() / n.sum()), int(n.sum())])
        pooled[mode] = np.array(out)
    return dict(rows=rows, by_room=by_room, pooled={k: v.tolist() for k, v in pooled.items()}, K=cam.K, B=cam.baseline,
                samples=samples, sgbm_z_min=st.z_min)


def plot_depth(R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. sample images
    tiles = []
    for r in SAMPLE_ROOMS:
        if r not in R["samples"]:
            continue
        _, ir, za, zp, zt, i = R["samples"][r]
        row = [cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR), colour_depth(za), colour_depth(zp), colour_depth(zt)]
        row = [cv2.resize(t, (424, 240), interpolation=cv2.INTER_AREA) for t in row]
        lab = np.full((244, 150, 3), 255, np.uint8)
        cv2.putText(lab, r.replace("_", " "), (6, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(lab, f"pose {i}", (6, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (102, 102, 102), 1, cv2.LINE_AA)
        tiles.append(np.hstack([lab] + [np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255) for t in row]))
    head = np.full((30, tiles[0].shape[1], 3), 255, np.uint8)
    for k, txt in enumerate(["IR left (active)", "stereo depth, active", "stereo depth, passive", "true depth (MuJoCo)"]):
        cv2.putText(head, txt, (150 + 6 + k * 428, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    bar = np.full((40, tiles[0].shape[1], 3), 255, np.uint8)
    ramp = colour_depth(np.tile(np.linspace(0.001, 4.0, 400), (12, 1)))
    bar[6:18, 156:556] = ramp
    for zz in range(5):
        cv2.putText(bar, f"{zz} m", (150 + 6 + zz * 100 - (10 if zz else 0), 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (102, 102, 102), 1, cv2.LINE_AA)
    cv2.putText(bar, "black = no depth", (580, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (102, 102, 102), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "rooms.png"), np.vstack([head] + tiles + [bar]))

    # 2. error vs distance
    K, B = R["K"], R["B"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    for mode, col in (("active", C1), ("passive", C2)):
        P = np.array(R["pooled"][mode]); ok = np.isfinite(P[:, 1])
        ax.plot(P[ok, 0], P[ok, 1], "-o", color=col, lw=2, ms=4, label=f"RMS error, {mode}")
        ax.plot(P[ok, 0], P[ok, 2], "--", color=col, lw=1.5, label=f"median |error|, {mode}")
    P = np.array(R["pooled"]["active"]); ok = np.isfinite(P[:, 2]) & (P[:, 0] <= 3.0)
    c = float(np.sum(P[ok, 2] * P[ok, 0] ** 2) / np.sum(P[ok, 0] ** 4))        # least-squares fit med = c z^2
    zz = np.linspace(0.25, 4, 100)
    ax.plot(zz, c * zz ** 2, color=INK2, lw=1, label=f"fit  {c:.4f} z\u00b2  (active median)")
    sig_d = c * K.fx * B
    ax.plot(zz[zz <= 2], 0.02 * zz[zz <= 2], ":", color=C3, lw=2, label="datasheet RMS \u2264 2 % (\u2264 2 m)")
    ax.set_xlabel("true distance (m)"); ax.set_ylabel("depth error (m)"); ax.set_xlim(0, 4.1); ax.set_ylim(0, None)
    ax.set_title(f"Stereo depth error vs distance (SGBM, {K.w}\u00d7{K.h}, B = {1000*B:.0f} mm, f = {K.fx:.0f} px)",
                 color=INK, fontsize=10, loc="left")
    _style(ax); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(); fig.savefig(OUT / "depth_error.png"); plt.close(fig)
    R["fit_c"] = c; R["subpixel_sigma_px"] = sig_d

    # 3. fill per room
    rooms = sorted(R["by_room"], key=lambda r: -R["by_room"][r]["poses"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=130)
    x = np.arange(len(rooms)); wd = 0.38
    va = [R["by_room"][r]["fill_active"] for r in rooms]; vp = [R["by_room"][r]["fill_passive"] for r in rooms]
    ax.bar(x - wd / 2 - 0.01, va, wd, color=C1, label="active (projector on)")
    ax.bar(x + wd / 2 + 0.01, vp, wd, color=C2, label="passive")
    for xi, v in zip(x, va):
        ax.text(xi - wd / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
    for xi, v in zip(x, vp):
        ax.text(xi + wd / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"{r.replace('_', chr(10))}\n({R['by_room'][r]['poses']})" for r in rooms], fontsize=7, color=INK)
    ax.set_ylim(0, 1.05); ax.set_ylabel("depth fill rate, 0.3-3 m")
    ax.set_title("Stereo depth fill rate per room (poses per room in brackets)", color=INK, fontsize=10, loc="left")
    _style(ax); ax.grid(False, axis="x"); ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fill_by_room.png"); plt.close(fig)


def allan_eval(a):
    from sensors.config import SensorConfig
    from sensors.imu import imu_pair, allan_deviation, DEG, G
    from sim.scene import load_scene
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    m, _ = load_scene(ROOT / "model/scene_bhl_sensors_flat.xml")
    cfg = SensorConfig()

    class Still:                      # constant true signal: sensordata all zero, only the noise model speaks
        def __init__(self, n): self.sensordata = np.zeros(n); self.time = 0.0
    res = {}
    for sec, gs, acs, fn in (("torso_imu", "imu_gyro", "imu_acc", "allan_torso.png"), ("camera_imu", "cam_gyro", "cam_acc", "allan_cam.png")):
        gyro, acc = imu_pair(m, cfg, sec, gs, acs, np.random.default_rng(1))
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130)
        res[sec] = {}
        for ch, ax, unit, scale, Nk, Kk in ((gyro, axs[0], "deg/s", 1 / DEG, "gyro_noise_density_dps_rthz", "gyro_bias_walk_dps_rthz"),
                                            (acc, axs[1], "mg", 1e3 / G, "accel_noise_density_ug_rthz", "accel_bias_walk_ug_rthz")):
            n = int(a.allan_s / ch.period); st = Still(m.nsensordata)
            t0 = time.perf_counter()
            x = np.empty((n, 3))
            for i in range(n):
                x[i] = ch.measure(m, st, i * ch.period)
            x = (x - ch.bias0) * scale           # the constant bias does not change the Allan deviation; removed for clarity
            tau, ad = allan_deviation(x, 1 / ch.period, n_tau=50)
            N = cfg.get(f"{sec}.{Nk}") * (1.0 if unit == "deg/s" else 1e-3)        # in deg/s/rtHz or mg/rtHz
            Kw = cfg.get(f"{sec}.{Kk}") * (1.0 if unit == "deg/s" else 1e-3)
            for j, (col, axn) in enumerate(zip((C1, C2, C3), "xyz")):
                ax.loglog(tau, ad[:, j], color=col, lw=2, label=f"simulated {axn}")
            ax.loglog(tau, N / np.sqrt(tau), "--", color=INK, lw=1, label=f"datasheet white noise N = {N:g} {unit}/\u221aHz")
            ax.loglog(tau, Kw * np.sqrt(tau / 3), ":", color=INK2, lw=1.5, label=f"bias walk K = {Kw:g} {unit}/\u221aHz (tuning)")
            i1 = int(np.argmin(abs(tau - 1.0)))
            res[sec][ch.name] = dict(rate_hz=round(1 / ch.period, 1), seconds=a.allan_s, adev_at_1s=[round(float(v), 6) for v in ad[i1]],
                                     tau_1s=round(float(tau[i1]), 3), datasheet_N=N, unit=unit, walk_K=Kw,
                                     ratio_at_1s=[round(float(v / (N / math.sqrt(tau[i1]))), 3) for v in ad[i1]],
                                     min_adev=[round(float(v), 6) for v in ad.min(0)], wall_s=round(time.perf_counter() - t0, 1))
            ax.set_xlabel("averaging time \u03c4 (s)"); ax.set_ylabel(f"Allan deviation ({unit})")
            ax.set_title(f"{sec.replace('_', ' ')} {ch.name.split('/')[1]} ({1 / ch.period:g} Hz, {a.allan_s/3600:g} h)",
                         color=INK, fontsize=10, loc="left")
            _style(ax); ax.grid(True, which="both", color="#eeeeee", lw=0.6); ax.legend(frameon=False, fontsize=7, labelcolor=INK)
            print(sec, ch.name, res[sec][ch.name], flush=True)
        fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / fn); plt.close(fig)
    return res


def depth_summary(R) -> dict:
    return dict(rows=R["rows"], by_room=R["by_room"], pooled=R["pooled"], fit_c_med=R["fit_c"],
                subpixel_sigma_px=R["subpixel_sigma_px"], fx=R["K"].fx, baseline=R["B"], sgbm_z_min=R["sgbm_z_min"],
                fill_active_mean=round(float(np.mean([r["fill_active"] for r in R["rows"]])), 3),
                fill_passive_mean=round(float(np.mean([r["fill_passive"] for r in R["rows"]])), 3),
                render_ms_median=round(float(np.median([r["render_ms_active"] for r in R["rows"]])), 1),
                match_ms_median=round(float(np.median([r["match_ms_active"] for r in R["rows"]])), 1),
                fell=[r["i"] for r in R["rows"] if r["fell"]])


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-room", type=int, default=8); ap.add_argument("--allan-s", type=float, default=3600.0)
    ap.add_argument("--skip-allan", action="store_true"); ap.add_argument("--skip-depth", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redo the depth plots from work/sensors_4b/depth_eval.pkl")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "eval.json"
    out = json.load(open(path)) if path.exists() else {}
    if a.replot:
        import pickle
        from sensors.camera import Intrinsics
        R = pickle.load(open(WORK / "depth_eval.pkl", "rb")); R["K"] = Intrinsics(**R["K"]); plot_depth(R)
        out["depth"] = depth_summary(R)
        a.skip_depth = True
    if not a.skip_depth:
        import pickle
        R = depth_eval(a)
        Rs = {k: v for k, v in R.items()}; Rs["K"] = vars(R["K"])
        pickle.dump(Rs, open(WORK / "depth_eval.pkl", "wb"))          # raw results, so the plots can be redone (--replot)
        plot_depth(R)
        out["depth"] = depth_summary(R)
        print(json.dumps(out["depth"]["by_room"], indent=1), "\nfit", R["fit_c"], "sigma_d px", R["subpixel_sigma_px"])
    if not a.skip_allan:
        out["allan"] = allan_eval(a)
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
