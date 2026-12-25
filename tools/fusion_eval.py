"""The fusion filter (perception/ekf.py through perception/estimate.py) on the 5 recorded walks, scored against the true pose
(SPEC_PERCEPTION 4d gate).

    .venv/Scripts/python.exe tools/fusion_cache.py                  # once: VO and the raw streams of each walk
    .venv/Scripts/python.exe tools/fusion_eval.py                   # both configurations on every cached walk, table, plots
    .venv/Scripts/python.exe tools/fusion_eval.py spin --config vo  # one walk, one configuration
    .venv/Scripts/python.exe tools/fusion_eval.py --diag            # each source's own consistency (NEES of VO, legs)
    .venv/Scripts/python.exe tools/fusion_eval.py --replot          # table and plots from work/fusion_4d/runs/
    .venv/Scripts/python.exe tools/fusion_eval.py --ekf '{"vo_cov_scale": 3}' --tag _t1   # a tuning trial

Configurations (the gate's two):
  legs   IMU + leg odometry + zero-velocity updates
  vo     IMU + leg odometry + zero-velocity updates + visual odometry
The events are fed in the order the robot would get them (t_ready). VO results come from the cache, each ready at its frame's
t_ready (stamp + camera latency) plus VO's measured compute time for that frame, so they reach the filter late, as they would
live, and go through its 1 s history. The filter never sees the truth: this tool gives it the true start pose (base position
and attitude: the known spawn pose, as 4c gave VO), and scores it. The walks begin with the robot dropping onto its feet,
so the accelerometer cannot give the start tilt there.

Scores: tools/odom_eval.score (end error, drift per metre, RPE over 1 m, heading drift), plus
  NEES      e^T P^-1 e of the pose error e = (p_true - p, log(R^T R_true)) against the filter's own 6x6 pose covariance, at 1 Hz;
            also its position (3) and attitude (3) parts. 95% bounds of one sample: chi2(d) 2.5% and 97.5%. The 5-walk mean at
            the same time has bounds chi2(5 d) / 5 (the walks are independent runs: own seeds, own IMU biases).
  updates   accepted and rejected per source, by reason.
Outputs: docs/renders/fusion_4d/{eval.json, drift_table.md, nees.png, <walk>.png}, work/fusion_4d/runs/<walk>.pkl
"""
import argparse, dataclasses, json, math, pickle, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))

from perception.ekf import EKFParams, chi2_ppf
from perception.estimate import LEGS_4D, EstimatedPose, EstParams
from perception.geometry import log_so3, quat_to_mat, wrap, yaw_of
from perception.legs import LegParams
from perception.robot import RobotModel
from sensors.base import Sample
from sensors.config import SensorConfig

CACHE = ROOT / "work/fusion_4d/cache"
OUT = ROOT / "work/fusion_4d"
RUNS = OUT / "runs"
REN = ROOT / "docs/renders/fusion_4d"
CONFIGS = {"legs": dict(use_vo=False), "vo": dict(use_vo=True)}
LABEL = {"legs": "IMU + legs (fused)", "vo": "IMU + legs + VO (fused)"}

# overrides for tuning trials only; the tuned values are the defaults of perception.ekf.EKFParams, perception.estimate.EstParams
# and perception.estimate.LEGS_4D (decisions 88-92)
TUNED = dict(ekf={}, est={}, legs={})


def load(name: str) -> dict:
    return pickle.load(open(CACHE / f"{name}.pkl", "rb"))


def events(W: dict) -> list:
    """(t_ready, tie, Sample-or-VO) in arrival order."""
    ev = []
    for kind, (st, tr, data) in W["imu"].items():
        nm = f"torso_imu/{kind}"
        ev += [(tr[i], 0, Sample(nm, math.nan, st[i], tr[i], data[i])) for i in range(len(st))]
    ev += [(tr, 1, Sample(nm, math.nan, st, tr, (pl, 0.0))) for st, tr, nm, pl in W["contacts"]]
    st, tr, pos, vel = W["enc"]
    ev += [(tr[i], 2, Sample("encoders", math.nan, st[i], tr[i], (pos[i], vel[i]))) for i in range(len(st))]
    ev += [(r["t_ready"] + r["compute_s"], 3, SimpleNamespace(**r)) for r in W["vo"]]
    ev.sort(key=lambda e: (e[0], e[1]))
    return ev


def start_pose(W):
    t, p, q = W["truth"]
    R0 = quat_to_mat(q[0])
    return p[0], yaw_of(R0), R0


def run(W: dict, config: str, ekf_over=None, est_over=None, leg_over=None, ev=None, robot=None, cfg=None) -> dict:
    robot = robot or RobotModel(); cfg = cfg or SensorConfig()
    ekf = EKFParams.from_config(cfg, **{**TUNED["ekf"], **(ekf_over or {})})
    est_kw = {**TUNED["est"], **CONFIGS[config], **(est_over or {})}
    legs = dataclasses.replace(LEGS_4D, **{**TUNED["legs"], **(leg_over or {})})
    p0, y0, R0 = start_pose(W)
    est = EstimatedPose(robot, p0, y0, R0=R0, ekf=ekf, legs=legs, params=EstParams(**est_kw))
    ev = ev if ev is not None else events(W)
    rec = []; t_rec = -1e9; w0 = time.perf_counter()
    for _, _, s in ev:
        if isinstance(s, SimpleNamespace):
            est.vo_result(s); continue
        est.feed(s)
        if s.sensor == "torso_imu/accel" and est.f.started and est.f.t - t_rec >= 0.02:
            f = est.f; t_rec = f.t
            P = f.P; idx = [0, 1, 2, 6, 7, 8]
            rec.append((f.t, f.p.copy(), f.R.copy(), f.v.copy(), f.bg.copy(), f.ba.copy(), P[np.ix_(idx, idx)].copy(), f.bl, f.cx))
    log = [(u.t, u.source, u.accepted, u.reason, u.nis, u.dof) for u in est.f.log.values()]
    return dict(config=config, track=rec, counts=est.f.counts(), log=log, n_zupt=est.n_zupt, rewinds=est.f.n_rewinds,
                rerun=est.f.n_rerun, wall_s=time.perf_counter() - w0)


# ---- scoring ------------------------------------------------------------------------------------------------------
def truth_at(W, tq):
    t, p, q = W["truth"]
    pt = np.stack([np.interp(tq, t, p[:, k]) for k in range(3)], 1)
    i = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
    a = (tq - t[i - 1]) / np.maximum(t[i] - t[i - 1], 1e-9)
    q0, q1 = q[i - 1], q[i]
    q1 = np.where((np.sum(q0 * q1, 1) < 0)[:, None], -q1, q1)
    qq = q0 * (1 - a)[:, None] + q1 * a[:, None]
    return pt, [quat_to_mat(x) for x in qq]


def nees(W, R_):
    tr = R_["track"]
    te = np.array([x[0] for x in tr])
    keep = np.flatnonzero(np.diff(np.floor(te - te[0]), prepend=-1) > 0)          # 1 Hz
    pt, Rt = truth_at(W, te[keep])
    out = []
    for n, k in enumerate(keep):
        t, p, R, _, _, _, P6 = tr[k][:7]
        e = np.concatenate([pt[n] - p, log_so3(R.T @ Rt[n])])
        # navigation pose (x, y, yaw): yaw error ~ world-z part of R dth
        J = np.zeros((3, 6)); J[0, 0] = J[1, 1] = 1.0; J[2, 3:] = R[2]
        eh = np.array([e[0], e[1], float(wrap(yaw_of(Rt[n]) - yaw_of(R)))])
        try:
            full = float(e @ np.linalg.solve(P6, e))
            pos = float(e[:3] @ np.linalg.solve(P6[:3, :3], e[:3])); att = float(e[3:] @ np.linalg.solve(P6[3:, 3:], e[3:]))
            hor = float(eh @ np.linalg.solve(J @ P6 @ J.T, eh))
        except np.linalg.LinAlgError:
            full = pos = att = hor = float("nan")
        out.append((t, full, pos, att, np.sqrt(np.diag(P6)), e, hor))
    return out


def score_run(W, R_) -> dict:
    from odom_eval import score
    t, p, q = W["truth"]
    Wd = dict(truth=list(zip(t, p, q)), fused=[(x[0], x[1], x[2]) for x in R_["track"]])
    S = score(Wd, sources=("fused",))
    r = S["sources"]["fused"]
    N = nees(W, R_)
    arr = np.array([[x[1], x[2], x[3], x[6]] for x in N])
    lo6, hi6, lo3, hi3 = chi2_ppf(0.025, 6), chi2_ppf(0.975, 6), chi2_ppf(0.025, 3), chi2_ppf(0.975, 3)
    inside = lambda a, lo, hi: round(100 * float(np.mean((a >= lo) & (a <= hi))), 1)
    r.update(nees_mean=round(float(np.nanmean(arr[:, 0])), 2), nees_median=round(float(np.nanmedian(arr[:, 0])), 2),
             nees_in95_pct=inside(arr[:, 0], lo6, hi6), nees_above_pct=round(100 * float(np.mean(arr[:, 0] > hi6)), 1),
             nees_pos_mean=round(float(np.nanmean(arr[:, 1])), 2), nees_att_mean=round(float(np.nanmean(arr[:, 2])), 2),
             nees_pos_in95_pct=inside(arr[:, 1], lo3, hi3), nees_att_in95_pct=inside(arr[:, 2], lo3, hi3),
             nees_nav_mean=round(float(np.nanmean(arr[:, 3])), 2), nees_nav_in95_pct=inside(arr[:, 3], lo3, hi3),
             nees_nav_above_pct=round(100 * float(np.mean(arr[:, 3] > hi3)), 1),
             sigma_xy_end_m=round(float(np.hypot(*N[-1][4][:2])), 3), sigma_yaw_end_deg=round(math.degrees(N[-1][4][5]), 2),
             counts=R_["counts"], n_zupt=R_["n_zupt"], rewinds=R_["rewinds"])
    S["sources"] = {R_["config"]: r}
    return S


# ---- each source's own consistency (diagnostic) -----------------------------------------------------------------------
def diag(W, robot, leg_over=None):
    """NEES of VO's relative motion and of leg odometry's velocity, each against its own covariance (before any fusion)."""
    from perception.legs import LegOdometry
    R_bc, p_bc = robot.cam.R, robot.cam.p
    out = {}
    vo = [r for r in W["vo"] if r["ok"]]
    if not vo:
        return out
    t1 = np.array([r["t"] for r in vo]); t0 = np.array([r["t_prev"] for r in vo])
    p1, R1 = truth_at(W, t1); p0, R0 = truth_at(W, t0)
    nv, er, ep = [], [], []
    for k, r in enumerate(vo):
        Rwc0 = R0[k] @ R_bc; Rwc1 = R1[k] @ R_bc
        Rrel = Rwc0.T @ Rwc1; prel = Rwc0.T @ (p1[k] + R1[k] @ p_bc - p0[k] - R0[k] @ p_bc)
        e = np.concatenate([log_so3(r["R"].T @ Rrel), prel - r["p"]])
        nv.append(float(e @ np.linalg.solve(r["cov"], e))); er.append(e[:3]); ep.append(e[3:])
    er, ep = np.array(er), np.array(ep)
    cov = np.array([r["cov"] for r in vo])
    out["vo"] = dict(frames=len(vo), nees_mean=float(np.mean(nv)), nees_median=float(np.median(nv)),
                     nees_rot_mean=float(np.mean([er[k] @ np.linalg.solve(cov[k][:3, :3], er[k]) for k in range(len(vo))])),
                     nees_pos_mean=float(np.mean([ep[k] @ np.linalg.solve(cov[k][3:, 3:], ep[k]) for k in range(len(vo))])),
                     rot_err_rms_deg=np.degrees(np.sqrt(np.mean(er ** 2, 0))).round(4).tolist(),
                     rot_sig_rms_deg=np.degrees(np.sqrt(np.mean(cov[:, [0, 1, 2], [0, 1, 2]], 0))).round(4).tolist(),
                     pos_err_rms_mm=(1000 * np.sqrt(np.mean(ep ** 2, 0))).round(2).tolist(),
                     pos_sig_rms_mm=(1000 * np.sqrt(np.mean(cov[:, [3, 4, 5], [3, 4, 5]], 0))).round(2).tolist())
    # legs: velocity against the truth's base velocity, in base axes. The legs get the TRUE attitude here (diagnostic of
    # the legs alone; in the filter they get its estimate)
    out["legs"] = diag_legs(W, robot, leg_over)
    return out


def diag_legs(W, robot, leg_over=None) -> dict:
    from perception.legs import LegOdometry
    lo = LegOdometry(robot, dataclasses.replace(LEGS_4D, **{**TUNED["legs"], **(leg_over or {})}))
    tt, pt, qt = W["truth"]
    vt = np.gradient(pt, tt, axis=0)
    Rt = np.array([quat_to_mat(x) for x in qt])
    rows = []
    for _, _, s in events(W):
        if isinstance(s, SimpleNamespace):
            continue
        if s.sensor == "torso_imu/gyro":
            lo.gyro(s)
        elif s.sensor.startswith("contact/"):
            lo.contact(s)
        elif s.sensor == "encoders":
            lo.set_attitude(Rt[min(np.searchsorted(tt, s.stamp), len(tt) - 1)])
            for lv in lo.update(s):
                i = min(np.searchsorted(tt, lv.t), len(tt) - 1)
                e = lv.v - Rt[i].T @ vt[i]
                rows.append((lv.t, e, float(e @ np.linalg.solve(lv.cov, e)), lv.switching, lv.slip, lv.v, np.diag(lv.cov)))
    T = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows]); n = np.array([r[2] for r in rows])
    sw = np.array([r[3] for r in rows]); V = np.array([r[5] for r in rows]); C = np.array([r[6] for r in rows])
    ac = [float(np.mean([np.corrcoef(e[:-lag, k], e[lag:, k])[0, 1] for k in range(3)])) for lag in (1, 2, 5, 10, 20)]
    # 0.1 s windows, world axes: what the filter integrates
    edges = np.arange(T[0], T[-1], 0.1); E = []; S = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (T >= a) & (T < b)
        if k.sum() < 10:
            continue
        ia, ib = np.searchsorted(tt, [a, b]); ib = min(ib, len(tt) - 1)
        E.append(Rt[(ia + ib) // 2] @ V[k].mean(0) - (pt[ib] - pt[ia]) / (tt[ib] - tt[ia]))
    E = np.array(E)
    return dict(samples=len(rows), dropped=lo.n_dropped, nees_mean_xyz=np.mean(e ** 2 / C, 0).round(2).tolist(),
                nees_mean=round(float(n.mean()), 2), nees_mean_switching=round(float(n[sw].mean()), 2),
                nees_mean_steady=round(float(n[~sw].mean()), 2),
                err_rms_mps=np.sqrt(np.mean(e ** 2, 0)).round(4).tolist(), err_mean_mps=e.mean(0).round(4).tolist(),
                world10hz_err_mean=E.mean(0).round(4).tolist(), world10hz_err_rms=np.sqrt(np.mean(E ** 2, 0)).round(4).tolist(),
                autocorr_lag_1_2_5_10_20=[round(x, 2) for x in ac])


# ---- gate evidence: table, NEES plot, per-walk plots ------------------------------------------------------------------
WALKS = ("slow_loop", "fast_loop", "spin", "doorways", "plain_walls")
# fixed categorical order (dataviz default slots 1-4); 4c sources dashed, fused solid (identity not by colour alone)
STYLE = {"vo4c": ("#257de0", "--", "VO alone (4c)"), "legs4c": ("#f47230", "--", "legs + IMU heading (4c)"),
         "legs": ("#00b894", "-", "IMU + legs (fused, 4d)"), "vo": ("#f2a600", "-", "IMU + legs + VO (fused, 4d)")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _rows(names, tag=""):
    runs = {nm: pickle.load(open(RUNS / f"{nm}{tag}.pkl", "rb")) for nm in names if (RUNS / f"{nm}{tag}.pkl").exists()}
    e4c = json.load(open(ROOT / "docs/renders/odom_4c/eval.json")) if (ROOT / "docs/renders/odom_4c/eval.json").exists() else {}
    return runs, e4c


def drift_table(runs, e4c) -> str:
    L = ["| walk | source | end error | drift | RPE 1 m (median) | heading drift | max heading error | NEES pose (6) mean, in 95% | NEES x, y, yaw (3) mean, in 95% |",
         "|---|---|---|---|---|---|---|---|---|"]
    names4c = {"vo": "VO alone (4c)", "legs": "legs + IMU heading (4c)", "imu": "IMU alone (4c)"}
    for nm in WALKS:
        if nm not in runs:
            continue
        for k, lab in names4c.items():
            r = e4c.get(nm, {}).get("sources", {}).get(k)
            if r:
                L.append(f"| {nm} | {lab} | {r['end_err_m']} m | {r['drift_pct']}% | {r['rpe1m_pct']}% | {r['heading_dpm']} deg/min | "
                         f"{r['max_heading_deg']} deg | - | - |")
        for c in ("legs", "vo"):
            r = runs[nm][c]["score"]["sources"][c]
            L.append(f"| {nm} | **{LABEL[c]}** | **{r['end_err_m']} m** | **{r['drift_pct']}%** | {r['rpe1m_pct']}% | **{r['heading_dpm']} deg/min** | "
                     f"{r['max_heading_deg']} deg | {r['nees_mean']}, {r['nees_in95_pct']}% | {r['nees_nav_mean']}, {r['nees_nav_in95_pct']}% |")
    return "\n".join(L)


def rejection_table(runs) -> str:
    cols = [("legs", "accepted"), ("legs", "chi2"), ("legs", "late"), ("zupt", "accepted"), ("zupt", "chi2"),
            ("vo", "accepted"), ("vo", "accepted_inflated"), ("vo", "chi2"), ("vo", "flag"), ("vo", "no_clone"), ("vo", "late"),
            ("height", "accepted"), ("height", "chi2")]
    L = ["| walk | config | " + " | ".join(f"{a} {b.replace('accepted_', '')}" for a, b in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for nm in WALKS:
        for c in ("legs", "vo"):
            if nm not in runs:
                continue
            cn = runs[nm][c]["counts"]
            def g(src, key):
                d = cn.get(src, {})
                if src == "vo" and c == "legs":
                    return "-"
                if key == "flag":
                    return str(sum(v for k, v in d.items() if k.startswith("flag:")))
                return str(d.get(key, 0))
            L.append(f"| {nm} | {c} | " + " | ".join(g(a, b) for a, b in cols) + " |")
    return "\n".join(L)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def plot_nees(runs, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in WALKS if n in runs]
    fig, axes = plt.subplots(len(names) + 1, 2, figsize=(13, 2.1 * (len(names) + 1) + 0.6), sharex="col")
    cache = {}
    for j, (key, d, title) in enumerate(((1, 6, "full pose: position + attitude (6 dof)"), (6, 3, "navigation pose: x, y, heading (3 dof)"))):
        lo, hi = chi2_ppf(0.025, d), chi2_ppf(0.975, d)
        for i, nm in enumerate(names):
            ax = axes[i, j]; _style(ax)
            ax.axhspan(lo, hi, color="#efefef", zorder=0)
            ax.axhline(d, color=INK2, lw=0.8, ls=":")
            for c in ("legs", "vo"):
                if (nm, c) not in cache:
                    cache[(nm, c)] = nees(load(nm), runs[nm][c])
                N = cache[(nm, c)]; t = np.array([x[0] for x in N]); v = np.array([x[key] for x in N])
                col, _, lab = STYLE[c]
                ax.semilogy(t - t[0], np.maximum(v, 1e-3), color=col, lw=1.2, label=lab)
            ax.set_ylim(1e-2, 1e4)
            ax.text(0.01, 0.92, nm, transform=ax.transAxes, fontsize=9, color=INK, va="top", weight="bold")
            if i == 0:
                ax.set_title(f"{title}\nshaded: 95% bounds of one sample, chi2({d}) [{lo:.2f}, {hi:.2f}]; dotted: expected {d}",
                             fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("NEES", fontsize=8, color=INK2)
        # 5-walk mean over the common time span: bounds chi2(5d)/5
        ax = axes[-1, j]; _style(ax)
        n = len(names); lo5, hi5 = chi2_ppf(0.025, n * d) / n, chi2_ppf(0.975, n * d) / n
        ax.axhspan(lo5, hi5, color="#efefef", zorder=0); ax.axhline(d, color=INK2, lw=0.8, ls=":")
        for c in ("legs", "vo"):
            series = [np.array([x[key] for x in cache[(nm, c)]]) for nm in names]
            m = min(len(x) for x in series); avg = np.mean([x[:m] for x in series], 0)
            col, _, lab = STYLE[c]
            ax.semilogy(np.arange(m), avg, color=col, lw=1.4, label=lab)
        ax.set_ylim(1e-1, 1e4)
        ax.text(0.01, 0.92, f"mean of the {n} walks; shaded: chi2({n * d})/{n} [{lo5:.2f}, {hi5:.2f}]", transform=ax.transAxes,
                fontsize=9, color=INK, va="top", weight="bold")
        ax.set_xlabel("time since start (s)", fontsize=8, color=INK2)
    axes[0, 1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)


def plot_walk_4d(nm, runs, tracks4c, plan, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = load(nm); tt, pt, qt = W["truth"]; yt = np.array([yaw_of(quat_to_mat(q)) for q in qt])
    srcs = {}
    T4 = tracks4c.get(nm, {})
    for k4, key in (("vo", "vo4c"), ("legs", "legs4c")):
        if T4.get(k4):
            srcs[key] = (np.array([x[0] for x in T4[k4]]), np.array([x[1] for x in T4[k4]]), np.array([yaw_of(x[2]) for x in T4[k4]]))
    for c in ("legs", "vo"):
        tr = runs[nm][c]["track"]
        srcs[c] = (np.array([x[0] for x in tr]), np.array([x[1] for x in tr]), np.array([yaw_of(x[2]) for x in tr]))
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.47, 0.84]); a1 = fig.add_axes([0.58, 0.55, 0.40, 0.37]); a2 = fig.add_axes([0.58, 0.08, 0.40, 0.37])
    if plan is not None:
        occ, ext = plan
        ax.imshow(np.where(occ, 0.85, 1.0), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    lo, hi = pt[:, :2].min(0) - 1.5, pt[:, :2].max(0) + 1.5
    span = max(hi - lo); cc = (lo + hi) / 2; lo, hi = cc - span / 2, cc + span / 2
    ax.plot(pt[:, 0], pt[:, 1], color=INK, lw=2.2, label="true path", zorder=5); ax.plot(*pt[0, :2], "o", color=INK, ms=7, zorder=6)
    for key, (te, pe, ye) in srcs.items():
        col, ls, lab = STYLE[key]
        ax.plot(pe[:, 0], pe[:, 1], color=col, lw=1.6, ls=ls, label=lab, zorder=4 if ls == "-" else 3)
        ptq = np.stack([np.interp(te, tt, pt[:, k]) for k in range(2)], 1)
        err = np.linalg.norm(pe[:, :2] - ptq, axis=1)
        herr = np.degrees(wrap(ye - wrap(np.interp(te, tt, np.unwrap(yt)))))
        a1.semilogy(te - tt[0], np.maximum(err, 1e-3), color=col, lw=1.3, ls=ls, label=lab)
        a2.plot(te - tt[0], herr, color=col, lw=1.3, ls=ls)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=8, color=INK2); ax.set_ylabel("y (m)", fontsize=8, color=INK2)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    ax.set_title(f"{nm}: true path against each estimate", fontsize=11, loc="left", color=INK)
    a1.set_ylabel("position error, xy (m)", fontsize=8, color=INK2); a1.set_ylim(1e-3, None)
    a2.set_ylabel("heading error (deg)", fontsize=8, color=INK2); a2.set_xlabel("time (s)", fontsize=8, color=INK2)
    a2.axhline(0, color=INK2, lw=0.8)
    for a in (a1, a2):
        _style(a)
    a1.legend(fontsize=8, loc="lower right", framealpha=0.92)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)


def latency_stats(names) -> dict:
    out = {}
    for nm in names:
        W = load(nm)
        d = np.array([r["t_ready"] + r["compute_s"] - r["t"] for r in W["vo"]])
        out[nm] = dict(vo_delay_median_ms=round(1000 * float(np.median(d)), 1), vo_delay_p95_ms=round(1000 * float(np.percentile(d, 95)), 1),
                       vo_compute_median_ms=round(1000 * float(np.median([r["compute_s"] for r in W["vo"]])), 1))
    return out


def report(names, tag=""):
    from odom_eval import floor_plan
    runs, e4c = _rows(names, tag)
    REN.mkdir(parents=True, exist_ok=True)
    t4 = ROOT / "work/odom_4c/tracks.pkl"
    tracks4c = pickle.load(open(t4, "rb")) if t4.exists() else {}
    plan = floor_plan()
    for nm in runs:
        plot_walk_4d(nm, runs, tracks4c, plan, REN / f"{nm}.png")
    plot_nees(runs, REN / "nees.png")
    lat = latency_stats(list(runs))
    md = ("## Drift\n\n" + drift_table(runs, e4c) + "\n\n## Updates per source (accepted / rejected by reason)\n\n" + rejection_table(runs)
          + "\n\n## VO delay into the filter (frame stamp to available: camera latency + VO compute)\n\n"
          + "\n".join(f"- {k}: median {v['vo_delay_median_ms']} ms, p95 {v['vo_delay_p95_ms']} ms (VO compute median {v['vo_compute_median_ms']} ms)" for k, v in lat.items())
          + "\n\n## Late-measurement re-runs\n\n"
          + "\n".join(f"- {nm} {c}: {runs[nm][c]['rewinds']} rewinds, {runs[nm][c]['rerun']} events re-run" for nm in runs for c in ("legs", "vo")) + "\n")
    (REN / "drift_table.md").write_text(md, encoding="utf-8")
    json.dump({nm: {c: runs[nm][c]["score"] for c in runs[nm]} for nm in runs} | {"latency": lat}, open(REN / "eval.json", "w"), indent=1)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--config", choices=list(CONFIGS), action="append")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--legs", default="{}", help="LegParams overrides, JSON")
    ap.add_argument("--ekf", default="{}", help="EKFParams overrides, JSON")
    ap.add_argument("--est", default="{}", help="EstParams overrides, JSON")
    ap.add_argument("--tag", default="", help="suffix of the result files (tuning trials)")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    names = a.names or sorted(p.stem for p in CACHE.glob("*.pkl"))
    robot = RobotModel(); cfg = SensorConfig()
    if a.diag:
        for nm in names:
            print(nm, json.dumps(diag(load(nm), robot, json.loads(a.legs))), flush=True)
        return
    over = {k: json.loads(v) for k, v in (("ekf", a.ekf), ("est", a.est), ("legs", a.legs))}
    tag = a.tag
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.replot:
        report(names, tag); return
    if not a.replot:
        if a.jobs > 1 and len(names) > 1:
            import subprocess
            todo, running = list(names), []
            argv = [x for x in sys.argv[1:] if x not in names]
            if "--jobs" in argv:
                i = argv.index("--jobs"); del argv[i:i + 2]
            while todo or running:
                while todo and len(running) < a.jobs:
                    running.append(subprocess.Popen([sys.executable, __file__, todo.pop(0), *argv]))
                time.sleep(1)
                running = [p for p in running if p.poll() is None]
            if not tag:
                report(names)
        else:
            for nm in names:
                W = load(nm); ev = events(W); runs = {}
                for c in a.config or list(CONFIGS):
                    R_ = run(W, c, over["ekf"], over["est"], over["legs"], ev=ev, robot=robot, cfg=cfg)
                    R_["score"] = score_run(W, R_)
                    runs[c] = R_
                    r = R_["score"]["sources"][c]
                    print(f"{nm:12s} {c:5s} end {r['end_err_m']:.3f} m  drift {r['drift_pct']}%  heading {r['heading_dpm']} deg/min "
                          f"(max {r['max_heading_deg']})  NEES {r['nees_mean']} (in95 {r['nees_in95_pct']}%, above "
                          f"{r['nees_above_pct']}%) pos {r['nees_pos_mean']} att {r['nees_att_mean']}  {r['counts']}  "
                          f"{R_['wall_s']:.0f} s", flush=True)
                pickle.dump(runs, open(RUNS / f"{nm}{tag}.pkl", "wb"))
            return


if __name__ == "__main__":
    main()
