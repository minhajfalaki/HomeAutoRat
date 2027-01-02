"""Each odometry source alone against the true pose, on the 5 recorded walks (SPEC_PERCEPTION 4c step 5 and gate).

    .venv/Scripts/python.exe tools/odom_eval.py                         # all walks in logs/walks/ (tools/odom_walks.py)
    .venv/Scripts/python.exe tools/odom_eval.py spin --vo-all           # also VO on every frame (emitter on and off)
    .venv/Scripts/python.exe tools/odom_eval.py --replot                # plots and table again from work/odom_4c/tracks.pkl

Sources, each run alone on the log (sensors.replay, truth kept out of the estimators):
  vo     perception.vo on the emitter-off frames; heading and position from VO alone
  legs   perception.legs base velocity, rotated to the world with the IMU strapdown's attitude (legs give no heading of
         their own) and integrated
  legs_true_att  the same velocity rotated with the TRUE attitude: a diagnostic of this tool (not an estimator), which
         separates the legs' own error from the IMU heading they borrow; in the table, not the plots
  imu    perception.imu strapdown of the torso IMU, no corrections
This tool, not the estimators, reads the truth: each source starts from the true pose at the start of the log (the 4e
startup is also "begin from the known spawn pose"), and is scored against /truth/pose.

Metrics (per source and walk):
  path_m          length of the true path (xy, the truth smoothed over 1 s so the gait's sway doesn't count)
  end_err_m       xy distance between estimate and truth at the end; max_err_m the largest along the walk
  drift_pct       end_err / path (only when the path is >= 2 m)
  rpe1m_pct       relative error over 1 m of true path: median, in each segment's own start frame (estimate's heading
                  for the estimate, the true one for the truth), as % of 1 m
  heading_dpm     |heading error| at the end / minutes; max_heading_deg the largest |heading error|
  legs only: vel_rms_mps   RMS of the xy velocity error in the base frame against the true base velocity, 10 Hz
  vo only: bad_pct, the share of VO frames flagged bad, and by reason
Outputs: docs/renders/odom_4c/eval.json, docs/renders/odom_4c/drift_table.md, docs/renders/odom_4c/<walk>.png (true path against each source,
and errors against time), work/odom_4c/tracks.pkl.
"""
import argparse, json, math, pickle, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

from perception.geometry import quat_to_mat, rot_z, wrap, yaw_of
from perception.imu import Strapdown
from perception.legs import LegOdometry
from perception.robot import RobotModel
from perception.vo import VisualOdometry, VOParams
from sensors.replay import calibration, metadata, replay

OUT = ROOT / "work/odom_4c"
REN = ROOT / "docs/renders/odom_4c"
COL = dict(truth="#222222", vo="#257de0", legs="#f47230", imu="#00b894", vo_all="#8e44ad")
LABEL = dict(vo="visual odometry", legs="leg odometry (+ IMU attitude)", legs_true_att="leg odometry, true attitude (diagnostic)",
             imu="IMU strapdown", vo_all="VO, every frame")


def run_walk(path: Path, vo_all: bool = False) -> dict:
    robot = RobotModel()
    K = calibration(path)
    vo = VisualOdometry(robot, K)
    vo2 = VisualOdometry(robot, K, VOParams(frames="all")) if vo_all else None
    lo = LegOdometry(robot)
    sd = None
    truth, tr_vo, tr_vo2, tr_legs, tr_legs_t, tr_imu, legv = [], [], [], [], [], [], []
    R_true = None; p_leg_t = None
    vo_res = []
    p_leg = None; t_leg = None; v_last = np.zeros(3); t_vlast = -1e9
    n = 0; w0 = time.perf_counter()
    for s in replay(path, truth=True):
        n += 1; nm = s.sensor
        if nm == "truth/pose":
            p, q = s.data; truth.append((s.t_ready, p, q)); R_true = quat_to_mat(q)
            if sd is None:                                   # start every source from the first true pose
                R0 = quat_to_mat(q); y0 = yaw_of(R0)
                sd = Strapdown(robot.imu, p, y0)
                vo.set_start(R0, p)
                if vo2: vo2.set_start(R0, p)
                p_leg = np.array(p, float); p_leg_t = np.array(p, float)
            continue
        if sd is None or nm.startswith("truth/"):
            continue
        if nm == "torso_imu/gyro":
            sd.gyro(s); lo.gyro(s)
            if sd.aligned and (not tr_imu or s.stamp - tr_imu[-1][0] >= 0.01):
                tr_imu.append((s.stamp, sd.p.copy(), sd.R.copy()))
        elif nm == "torso_imu/accel":
            sd.accel(s)
        elif nm.startswith("contact/"):
            lo.contact(s)
        elif nm == "encoders":
            lv = lo.encoders(s)
            if lv is not None:
                v_last, t_vlast = lv.v, s.stamp
                legv.append((s.stamp, lv.v.copy(), float(np.sqrt(lv.cov[0, 0])), lv.switching, lv.slip, len(lv.feet)))
            v = v_last if s.stamp - t_vlast < 0.1 else np.zeros(3)
            if t_leg is not None and sd.aligned:
                p_leg = p_leg + sd.R @ v * (s.stamp - t_leg)
                p_leg_t = p_leg_t + R_true @ v * (s.stamp - t_leg)      # scoring only: the legs' own error, true attitude
            t_leg = s.stamp
            if not tr_legs or s.stamp - tr_legs[-1][0] >= 0.02:
                tr_legs.append((s.stamp, p_leg.copy(), sd.R.copy())); tr_legs_t.append((s.stamp, p_leg_t.copy(), R_true.copy()))
        elif nm == "camera_imu/gyro":
            vo.gyro(s)
            if vo2: vo2.gyro(s)
        elif nm == "d435i":
            r = vo.frame(s)
            if r is not None:
                R, p = vo.base_pose(); tr_vo.append((s.stamp, p.copy(), R.copy()))
                vo_res.append((r.t, r.ok, r.reason, r.tracks, r.with_depth, r.inliers, r.rmse_px))
            if vo2 and vo2.frame(s) is not None:
                R, p = vo2.base_pose(); tr_vo2.append((s.stamp, p.copy(), R.copy()))
    out = dict(name=path.stem, truth=truth, vo=tr_vo, legs=tr_legs, legs_true_att=tr_legs_t, imu=tr_imu, legv=legv, vo_res=vo_res,
               samples=n, wall_s=time.perf_counter() - w0, run=metadata(path).get("run", {}))
    if vo2:
        out["vo_all"] = tr_vo2
    return out


# ---- scoring ------------------------------------------------------------------------------------------------
def _truth_arrays(W):
    t = np.array([x[0] for x in W["truth"]]); p = np.array([x[1] for x in W["truth"]])
    yaw = np.array([yaw_of(quat_to_mat(x[2])) for x in W["truth"]])
    R = np.array([quat_to_mat(x[2]) for x in W["truth"]])
    return t, p, yaw, R


def _interp(t, tq, a):
    return np.stack([np.interp(tq, t, a[:, k]) for k in range(a.shape[1])], 1)


def _interp_yaw(t, tq, yaw):
    return wrap(np.interp(tq, t, np.unwrap(yaw)))


def score(W, sources=("vo", "legs", "legs_true_att", "imu", "vo_all")) -> dict:
    tt, pt, yt, Rt = _truth_arrays(W)
    t10 = np.arange(tt[0], tt[-1], 0.1); p10 = _interp(tt, t10, pt)
    # path length on the truth smoothed over 1 s (10 samples): the gait sways the base by a few cm each step, which
    # would otherwise count as distance (a spin on the spot came out at 12 m)
    k = np.ones(10) / 10
    ps = np.stack([np.convolve(p10[:, i], k, mode="valid") for i in (0, 1)], 1)
    steps = np.linalg.norm(np.diff(ps, axis=0), axis=1)
    path = float(np.sum(steps))
    dur = float(tt[-1] - tt[0])
    cum = np.concatenate([np.zeros(5), np.cumsum(np.concatenate([[0], steps]))])
    cum = np.concatenate([cum, np.full(len(p10) - len(cum), cum[-1])])[:len(p10)]
    sp = steps / 0.1                                         # speed of the smoothed truth, m/s
    turn = np.degrees(np.abs(np.diff(np.unwrap(_interp_yaw(tt, t10, yt))))) / 0.1
    res = dict(path_m=round(path, 2), duration_s=round(dur, 1), speed_mean=round(path / dur, 3),
               speed_p95=round(float(np.percentile(sp, 95)), 3), turn_p95_dps=round(float(np.percentile(turn, 95)), 1), sources={})
    for src in sources:
        tr = W.get(src)
        if not tr:
            continue
        te = np.array([x[0] for x in tr]); pe = np.array([x[1] for x in tr]); ye = np.array([yaw_of(x[2]) for x in tr])
        m = (te >= tt[0]) & (te <= tt[-1]); te, pe, ye = te[m], pe[m], ye[m]
        ptq = _interp(tt, te, pt); ytq = _interp_yaw(tt, te, yt)
        err = np.linalg.norm(pe[:, :2] - ptq[:, :2], axis=1); herr = np.degrees(np.abs(wrap(ye - ytq)))
        # relative error over 1 m of true path, at 10 Hz starts
        pe10 = _interp(te, t10, pe); ye10 = _interp_yaw(te, t10, ye); yt10 = _interp_yaw(tt, t10, yt)
        rpe = []
        j = 0
        for i in range(len(t10)):
            while j < len(t10) and cum[j] - cum[i] < 1.0:
                j += 1
            if j >= len(t10):
                break
            de = rot_z(-ye10[i])[:2, :2] @ (pe10[j, :2] - pe10[i, :2]); dt_ = rot_z(-yt10[i])[:2, :2] @ (p10[j, :2] - p10[i, :2])
            rpe.append(float(np.linalg.norm(de - dt_)))
        r = dict(end_err_m=round(float(err[-1]), 3), max_err_m=round(float(err.max()), 3),
                 drift_pct=round(100 * float(err[-1]) / path, 1) if path >= 2 else None,
                 rpe1m_pct=round(100 * float(np.median(rpe)), 1) if rpe else None,
                 rpe1m_p95_pct=round(100 * float(np.percentile(rpe, 95)), 1) if rpe else None,
                 err_per_min_m=round(float(err[-1]) / (dur / 60), 3),
                 heading_end_deg=round(float(herr[-1]), 2), heading_dpm=round(float(herr[-1]) / (dur / 60), 2),
                 max_heading_deg=round(float(herr.max()), 2))
        res["sources"][src] = r
    # legs: velocity error in the base frame, 10 Hz averages
    if W.get("legv"):
        tl = np.array([x[0] for x in W["legv"]]); vl = np.array([x[1] for x in W["legv"]])
        edges = np.arange(tl[0], tl[-1], 0.1); errs = []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (tl >= a) & (tl < b)
            if k.sum() < 5:
                continue
            ia, ib = np.searchsorted(tt, [a, b])
            ib = min(ib, len(tt) - 1)
            if ib <= ia:
                continue
            vw = (pt[ib] - pt[ia]) / (tt[ib] - tt[ia]); vb = Rt[(ia + ib) // 2].T @ vw
            errs.append(np.linalg.norm(vl[k].mean(0)[:2] - vb[:2]))
        sw = np.array([x[3] for x in W["legv"]]); sl = np.array([x[4] for x in W["legv"]])
        res["sources"]["legs"].update(vel_rms_mps=round(float(np.sqrt(np.mean(np.square(errs)))), 3),
                                      switching_pct=round(100 * float(sw.mean()), 1), slip_pct=round(100 * float(sl.mean()), 1))
    if W.get("vo_res"):
        ok = np.array([x[1] for x in W["vo_res"]])
        res["sources"]["vo"].update(frames=len(ok), bad_pct=round(100 * float(1 - ok.mean()), 1),
                                    bad_reasons=dict(Counter(x[2] for x in W["vo_res"] if not x[1])),
                                    inliers_median=int(np.median([x[5] for x in W["vo_res"]])))
    return res


# ---- plots --------------------------------------------------------------------------------------------------
def floor_plan():
    """Occupied cells of the nav map (for the plots' background), or None."""
    try:
        from robot.walker import Walker
        from sim.nav_bridge import SceneNav
        from sim.scene import load_scene, reset_scene
        m, d = load_scene(HOUSE.sensors_nav); w = Walker(m, d); sn = SceneNav(m, d, w); reset_scene(m, d)
        _, cm = sn.map.current(); g = cm.spec
        return cm.occ, (g.x0, g.x0 + g.nx * g.res, g.y0, g.y0 + g.ny * g.res)
    except Exception as e:                                   # the plots work without it
        print("no floor plan:", e)
        return None


def plot_walk(W, S, plan, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt, pt, yt, _ = _truth_arrays(W)
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.47, 0.84]); a1 = fig.add_axes([0.58, 0.55, 0.40, 0.37]); a2 = fig.add_axes([0.58, 0.08, 0.40, 0.37])
    if plan is not None:
        occ, ext = plan
        ax.imshow(np.where(occ, 0.82, 1.0), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    lo, hi = pt[:, :2].min(0) - 1.5, pt[:, :2].max(0) + 1.5
    span = max(hi - lo); c = (lo + hi) / 2; lo, hi = c - span / 2, c + span / 2
    ax.plot(pt[:, 0], pt[:, 1], color=COL["truth"], lw=2.0, label="true path", zorder=5)
    ax.plot(*pt[0, :2], "o", color=COL["truth"], ms=8, zorder=6)
    srcs = [s for s in ("vo", "legs", "imu", "vo_all") if W.get(s)]
    for s in srcs:
        tr = W[s]; te = np.array([x[0] for x in tr]); pe = np.array([x[1] for x in tr])
        inside = np.all((pe[:, :2] >= lo) & (pe[:, :2] <= hi), axis=1)
        cut = np.argmin(inside) if not inside.all() else len(pe)
        ax.plot(pe[:cut, 0], pe[:cut, 1], color=COL[s], lw=1.6, label=LABEL[s], zorder=4)
        if cut < len(pe):
            ax.plot(*pe[cut - 1, :2], "x", color=COL[s], ms=10, mew=2.5, zorder=6)
            right = pe[cut - 1, 0] > (lo[0] + hi[0]) / 2
            ax.annotate(f"{LABEL[s]} leaves the plot at {te[cut] - tt[0]:.0f} s", pe[cut - 1, :2], xytext=(-8 if right else 8, -12),
                        textcoords="offset points", fontsize=8, color="#444", ha="right" if right else "left",
                        annotation_clip=False)
        ptq = _interp(tt, te, pt); ytq = _interp_yaw(tt, te, yt)
        err = np.linalg.norm(pe[:, :2] - ptq[:, :2], axis=1)
        herr = np.degrees(wrap(np.array([yaw_of(x[2]) for x in tr]) - ytq))
        a1.plot(te - tt[0], np.maximum(err, 1e-3), color=COL[s], lw=1.4, label=LABEL[s])
        a2.plot(te - tt[0], herr, color=COL[s], lw=1.4)
    if W["vo_res"]:
        bad = np.array([x[0] for x in W["vo_res"] if not x[1]])
        if len(bad):
            pb = _interp(tt, bad, pt)
            ax.scatter(pb[:, 0], pb[:, 1], s=14, facecolor="white", edgecolor=COL["vo"], lw=1.2, zorder=7,
                       label="VO flagged bad here")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    r = S
    ax.set_title(f"{W['name']}: {r['path_m']:.0f} m in {r['duration_s']:.0f} s", fontsize=11, loc="left")
    a1.set_yscale("log"); a1.set_ylabel("position error, xy (m)"); a1.grid(True, which="major", color="#ddd", lw=0.6)
    a1.set_ylim(1e-2, None)
    a2.set_ylabel("heading error (deg)"); a2.set_xlabel("time (s)"); a2.grid(True, color="#ddd", lw=0.6)
    a2.axhline(0, color="#999", lw=0.8)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    a1.legend(fontsize=8, loc="lower right", framealpha=0.9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)


def table(scores: dict) -> str:
    def f(v, unit=""):
        return "-" if v is None else f"{v}{unit}"
    rows = ["| walk | source | path | end error | drift /m | RPE over 1 m (median / p95) | heading drift | max heading err | notes |",
            "|---|---|---|---|---|---|---|---|---|"]
    for w, S in scores.items():
        for s, r in S["sources"].items():
            note = ""
            if s == "legs":
                note = f"velocity RMS {r['vel_rms_mps']} m/s; foot switch {r['switching_pct']}%, slip {r['slip_pct']}% of samples"
            if s == "vo":
                note = f"{r['bad_pct']}% of {r['frames']} frames bad" + (f" ({', '.join(f'{k} {v}' for k, v in r['bad_reasons'].items())})"
                                                                        if r["bad_reasons"] else "") + f"; {r['inliers_median']} inliers median"
            rows.append(f"| {w} | {LABEL[s]} | {S['path_m']} m, {S['duration_s']} s, {S['speed_mean']} m/s mean, {S['speed_p95']} p95 | {r['end_err_m']} m | {f(r['drift_pct'], '%')} | "
                        f"{f(r['rpe1m_pct'], '%')} / {f(r['rpe1m_p95_pct'], '%')} | {r['heading_dpm']} deg/min | {r['max_heading_deg']} deg | {note} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--logs", default=str(ROOT / "logs/walks"))
    ap.add_argument("--vo-all", action="store_true", help="also run VO on every frame (emitter on and off)")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pk = OUT / "tracks.pkl"
    walks = pickle.load(open(pk, "rb")) if pk.exists() else {}
    if not a.replot:
        names = a.names or sorted(p.stem for p in Path(a.logs).glob("*.mcap"))
        for nm in names:
            print(f"{nm} ...", flush=True)
            walks[nm] = run_walk(Path(a.logs) / f"{nm}.mcap", vo_all=a.vo_all)
            print(f"  {walks[nm]['samples']} samples in {walks[nm]['wall_s']:.0f} s", flush=True)
            pickle.dump(walks, open(pk, "wb"))
    scores = {nm: score(W) for nm, W in walks.items()}
    plan = floor_plan()
    for nm, W in walks.items():
        plot_walk(W, scores[nm], plan, REN / f"{nm}.png")
    json.dump(scores, open(REN / "eval.json", "w"), indent=1)
    (REN / "drift_table.md").write_text(table(scores) + "\n", encoding="utf-8")
    print(table(scores))


if __name__ == "__main__":
    main()
