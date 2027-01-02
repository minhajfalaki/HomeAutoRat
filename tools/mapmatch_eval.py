"""Map correction (SPEC_PERCEPTION 4e) on the 5 recorded walks, scored against the true pose: the gate evidence.

    .venv/Scripts/python.exe tools/fusion_cache.py                   # once (4d): VO and the raw streams of each walk
    .venv/Scripts/python.exe tools/mapmatch_cache.py                 # once: the live clouds (projector-on frames, 4 Hz)
    .venv/Scripts/python.exe tools/mapmatch_eval.py                  # map correction on every walk (both configs), table, plots
    .venv/Scripts/python.exe tools/mapmatch_eval.py spin --config map --tag _t1 --match '{"cov_scale": 4}'   # a tuning trial
    .venv/Scripts/python.exe tools/mapmatch_eval.py --startup        # start-up test: start perturbed by up to 0.3 m and 15 deg
    .venv/Scripts/python.exe tools/mapmatch_eval.py --replot

Configurations:
  map        IMU + legs + zero-velocity + VO + map matching (the 4e filter)
  legs_map   IMU + legs + zero-velocity + map matching (no VO: what the map alone holds)
Events reach the filter in the order the robot would get them (t_ready, as tools/fusion_eval.py). A map frame is matched when its
cloud is ready (frame t_ready + the cloud's measured build time), seeded with the filter's pose at the frame's stamp; the result
reaches the filter after ICP's measured compute time, at the frame's stamp (a late measurement). One match is in flight at a time
(a frame that arrives while ICP is busy is skipped), as on the robot. The filter gets the true start pose (the known spawn pose; or, in the start-up test, a perturbed one) and nothing else from the truth.

Outputs: docs/renders/map_4e/{eval.json, drift_table.md, nees.png, <walk>.png, startup.png, startup.md, weak.png, weak_cases.png},
work/map_4e/runs/<walk><tag>.pkl
"""
import argparse, dataclasses, heapq, json, math, pickle, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

import fusion_eval as FE  # noqa: E402
import mapmatch_cache as MC  # noqa: E402
from perception.ekf import EKFParams, chi2_ppf  # noqa: E402
from perception.estimate import LEGS_4D, EstimatedPose, EstParams  # noqa: E402
from perception.geometry import log_so3, quat_to_mat, rot_z, wrap, yaw_of  # noqa: E402
from perception.mapmatch import MapMatcher, MatchParams, ReferenceMap  # noqa: E402
from perception.robot import RobotModel  # noqa: E402
from sensors.config import SensorConfig  # noqa: E402

MAP = HOUSE.map
OUT = ROOT / "work/map_4e"
RUNS = OUT / "runs"
REN = ROOT / "docs/renders/map_4e"
CONFIGS = {"map": dict(use_vo=True, use_map=True), "legs_map": dict(use_vo=False, use_map=True)}
LABEL = {"map": "IMU + legs + VO + map (4e)", "legs_map": "IMU + legs + map (4e)"}
WALKS = FE.WALKS
DEG = math.pi / 180
# the map's height cut: the camera (0.80 m, pitched 20 deg down, 58 deg vertical FOV) sees nothing above 0.80 + 3 m x
# sin(29 - 20 deg) = 1.27 m within its 3 m; 2.2 m leaves room for the robot's sway and floor steps
MAP_Z_MAX = 2.2
# How long a match takes, in replay time. The measured wall time made results depend on the PC's load (the same start-up
# settled to 1 cm in one run and stopped 13 cm off in another), so the eval uses fixed, pessimistic times instead (the
# robot will have its own). Seeded: the 95th percentile of 112 matches measured with 2 runs in parallel, 0.77 s (median
# 0.41 s). Wide (start-up) search: 3.7-9.9 s measured, so 10 s. LATENCY = None uses the measured wall time.
LATENCY = dict(seeded=0.8, wide=10.0)
# overrides for tuning trials only; the tuned values are the defaults of MatchParams / EstParams / EKFParams
TUNED = dict(ekf={}, est={}, legs={}, match={})

_REF = None


def ref_map():
    global _REF
    if _REF is None:
        _REF = ReferenceMap.load(MAP, z_max=MAP_Z_MAX)
    return _REF


def map_events(C: dict) -> list:
    return [(f["t_ready"] + f["build_s"], 4, ("map", f)) for f in C["frames"]]


def run(W, C, config, robot=None, cfg=None, over=None, start=None, t_end=None, ev=None) -> dict:
    """start: dict(dx, dy, dyaw, sigma_xy, sigma_yaw) for the start-up test."""
    robot = robot or RobotModel(); cfg = cfg or SensorConfig(); over = over or {}
    ekf_kw = {**TUNED["ekf"], **over.get("ekf", {})}
    if start:
        ekf_kw.update(pos0=start["sigma_xy"], yaw0=start["sigma_yaw"])
    ekf = EKFParams.from_config(cfg, **ekf_kw)
    est_p = EstParams(**{**TUNED["est"], **CONFIGS[config], **over.get("est", {})})
    legs = dataclasses.replace(LEGS_4D, **{**TUNED["legs"], **over.get("legs", {})})
    mm = MapMatcher(ref_map(), robot.cam, MatchParams(**{**TUNED["match"], **over.get("match", {})}))
    p0, y0, R0 = FE.start_pose(W)
    if start:
        p0 = p0 + np.array([start["dx"], start["dy"], 0.0]); R0 = rot_z(start["dyaw"]) @ R0; y0 = yaw_of(R0)
    est = EstimatedPose(robot, p0, y0, R0=R0, ekf=ekf, legs=legs, params=est_p, matcher=mm)
    ev = sorted((ev if ev is not None else FE.events(W)) + map_events(C), key=lambda e: (e[0], e[1]))
    pend = []; seq = 0; rec = []; t_rec = -1e9; t_map = -1e9; mrec = []; w0 = time.perf_counter(); icp_s = 0.0
    for t_ev, _, s in ev:
        if t_end is not None and t_ev > t_end:
            break
        while pend and pend[0][0] <= t_ev:
            _, _, r, seed = heapq.heappop(pend)
            est.map_apply(r)
            mrec.append(_mrec(r, seed))
        if isinstance(s, tuple):
            f = s[1]
            # one match at a time, as on the robot (ICP runs in one thread): a frame that arrives while a match is still being
            # computed is skipped (a wide start-up match takes 2-3 s)
            if est.f.started and f["t"] - t_map >= est.k.map_every_s - 1e-6 and not pend:
                t_map = f["t"]
                seed = est.pose_at(f["t"]); sig = est.sigmas()
                r = est.map_cloud(f["t"], f["q"])
                if r is not None:
                    icp_s += r.compute_s
                    lat = r.compute_s if LATENCY is None else LATENCY["wide" if r.wide else "seeded"]
                    heapq.heappush(pend, (t_ev + lat, seq, r, (seed[0], seed[1], sig))); seq += 1
            continue
        if isinstance(s, SimpleNamespace):
            est.vo_result(s); continue
        est.feed(s)
        if s.sensor == "torso_imu/accel" and est.f.started and est.f.t - t_rec >= 0.02:
            f_ = est.f; t_rec = f_.t
            P = f_.P; idx = [0, 1, 2, 6, 7, 8]
            rec.append((f_.t, f_.p.copy(), f_.R.copy(), f_.v.copy(), f_.bg.copy(), f_.ba.copy(), P[np.ix_(idx, idx)].copy(), f_.bl, f_.cx,
                        est.status()))
    log = [(u.t, u.source, u.accepted, u.reason, u.nis, u.dof) for u in est.f.log.values()]
    return dict(config=config, track=rec, matches=mrec, counts=est.f.counts(), log=log, n_zupt=est.n_zupt,
                rewinds=est.f.n_rewinds, rerun=est.f.n_rerun, wall_s=time.perf_counter() - w0, icp_s=icp_s,
                status=est.status(), lost_t=est.lost_t, start=start)


def _mrec(r, seed):
    return dict(t=r.t, ok=r.ok, reason=r.reason, applied=r.applied, filter_reason=r.filter_reason, nis=r.nis, nis_single=r.nis_single,
                fitness_struct=r.fitness_struct, carried_s=getattr(r, "carried_s", 0.0), inflate=getattr(r, "inflate", None),
                fitness=r.fitness, rmse=r.rmse, n_points=r.n_points, n_map=r.n_map, dp=r.dp, dth=r.dth, dp_raw=r.dp_raw,
                dth_raw=r.dth_raw, eig=None if r.eig is None else r.eig.copy(), weak=[w.copy() for w in r.weak], wide=r.wide,
                compute_s=r.compute_s, corr_raw=None if r.corr_raw is None else r.corr_raw.copy(), p=None if r.p is None else r.p.copy(), R=None if r.R is None else r.R.copy(),
                cov=None if r.cov is None else r.cov.copy(), cov_single=None if r.cov_single is None else r.cov_single.copy(), seed_p=seed[0], seed_R=seed[1], seed_sig=seed[2])


# ---- scoring ------------------------------------------------------------------------------------------------------------
def score(W, R_) -> dict:
    S = FE.score_run(W, R_)
    r = S["sources"][R_["config"]]
    M = R_["matches"]
    n = len(M)
    reasons = {}
    for m in M:
        k = "applied" if m["applied"] else (f"filter_{m['filter_reason']}" if m["ok"] else m["reason"])
        reasons[k] = reasons.get(k, 0) + 1
    # each fix's own error against the truth, and its NEES against its own covariance (accepted matches)
    acc = [m for m in M if m["ok"]]
    if acc:
        pt, Rt = FE.truth_at(W, np.array([m["t"] for m in acc]))
        e6 = [np.concatenate([pt[i] - m["p"], log_so3(m["R"].T @ Rt[i])]) for i, m in enumerate(acc)]
        exy = [float(np.hypot(*e[:2])) for e in e6]
        eyaw = [abs(math.degrees(float(wrap(yaw_of(Rt[i]) - yaw_of(m["R"]))))) for i, m in enumerate(acc)]
        nees6 = [float(e @ np.linalg.solve(m["cov"], e)) for e, m in zip(e6, acc)]
        weak = [m for m in acc if m["weak"]]
        r.update(fix_err_xy_median_m=round(float(np.median(exy)), 4), fix_err_xy_p95_m=round(float(np.percentile(exy, 95)), 4),
                 fix_err_yaw_median_deg=round(float(np.median(eyaw)), 3), fix_nees_mean=round(float(np.mean(nees6)), 2),
                 fix_nees_median=round(float(np.median(nees6)), 2), fix_weak_pct=round(100 * len(weak) / len(acc), 1))
    comp = [m["compute_s"] for m in M]
    r.update(matches=n, match_outcomes=reasons, icp_ms_median=round(1000 * float(np.median(comp)), 1) if comp else None,
             icp_ms_p95=round(1000 * float(np.percentile(comp, 95)), 1) if comp else None, status=R_["status"], lost_t=R_["lost_t"])
    return S


def errors(W, R_):
    """(t, xy error, heading error deg, sigma_xy) along the run."""
    tr = R_["track"]; te = np.array([x[0] for x in tr])
    pt, Rt = FE.truth_at(W, te)
    exy = np.array([np.hypot(*(pt[i][:2] - x[1][:2])) for i, x in enumerate(tr)])
    eh = np.array([abs(math.degrees(float(wrap(yaw_of(Rt[i]) - yaw_of(x[2]))))) for i, x in enumerate(tr)])
    sxy = np.array([math.sqrt(max(np.linalg.eigvalsh(x[6][:2, :2]).max(), 0)) for x in tr])
    return te, exy, eh, sxy


# ---- start-up test ------------------------------------------------------------------------------------------------------
# the corners of the spec's +-0.3 m, +-15 deg box, and its axes (8 starts per walk)
STARTS = [(0.3, 0.0, 15), (-0.3, 0.0, -15), (0.0, 0.3, -15), (0.0, -0.3, 15), (0.212, 0.212, 15), (-0.212, 0.212, -15),
          (0.212, -0.212, -15), (-0.212, -0.212, 15)]
START_SIGMA = (0.15, 7.5 * DEG)       # the start's uncertainty given to the filter: the 0.3 m, 15 deg bound is 2 sigma
STARTUP_S = 30.0


def startup_one(nm, i, over=None) -> dict:
    W = FE.load(nm); C = MC.load(nm)
    dx, dy, dyaw = STARTS[i]
    st = dict(dx=dx, dy=dy, dyaw=dyaw * DEG, sigma_xy=START_SIGMA[0], sigma_yaw=START_SIGMA[1])
    t0 = W["truth"][0][0]
    R_ = run(W, C, "map", over=over, start=st, t_end=t0 + STARTUP_S)
    te, exy, eh, sxy = errors(W, R_)
    bad = (exy > 0.05) | (eh > 2.0)
    i_last = int(np.flatnonzero(bad)[-1]) if bad.any() else -1
    t_conv = float(te[i_last + 1] - te[0]) if i_last + 1 < len(te) else float("nan")
    after = slice(i_last + 1, None)
    far = exy > 0.30                                   # the owner's looser bar for this stage: within 0.3 m (position only)
    j = int(np.flatnonzero(far)[-1]) if far.any() else -1
    t_conv30 = float(te[j + 1] - te[0]) if j + 1 < len(te) else float("nan")
    return dict(walk=nm, start=[dx, dy, dyaw], t_conv_s=round(t_conv, 2), t_conv30_s=round(t_conv30, 2),
                max_xy_after_m=round(float(exy[after].max()), 4) if i_last + 1 < len(te) else None,
                max_yaw_after_deg=round(float(eh[after].max()), 3) if i_last + 1 < len(te) else None,
                err_xy_end_m=round(float(exy[-1]), 4), err_yaw_end_deg=round(float(eh[-1]), 3), status=R_["status"],
                first_fix_t=next((round(m["t"] - te[0], 2) for m in R_["matches"] if m["applied"]), None),
                wide_matches=sum(m["wide"] for m in R_["matches"]),
                series=(te - te[0], exy, eh), mlog=_mlog(W, R_, te[0]))


def _mlog(W, R_, t0):
    """Each match, compact: (t, wide, outcome, nis_single, inflate, fix xy error m, seed xy error m, fix heading error deg,
    the fix's single-fix sigmas: largest xy m, heading deg)."""
    M = R_["matches"]
    if not M:
        return []
    pt, Rt = FE.truth_at(W, np.array([m["t"] for m in M]))
    out = []
    for i, m in enumerate(M):
        o = "applied" if m["applied"] else (f"filter_{m['filter_reason']}" if m["ok"] else m["reason"])
        ef = float(np.hypot(*(pt[i][:2] - m["p"][:2]))) if m["p"] is not None else float("nan")
        es = float(np.hypot(*(pt[i][:2] - m["seed_p"][:2])))
        eh = sxy = sh = float("nan")
        if m["p"] is not None:
            eh = math.degrees(float(wrap(yaw_of(Rt[i]) - yaw_of(m["R"]))))
            C = m["cov_single"]; z = m["R"][2]
            sxy = math.sqrt(max(np.linalg.eigvalsh(C[:2, :2]).max(), 0)); sh = math.degrees(math.sqrt(max(float(z @ C[3:, 3:] @ z), 0)))
        out.append((round(m["t"] - t0, 2), bool(m["wide"]), o, m["nis_single"], m.get("inflate"), round(ef, 4), round(es, 4),
                    round(eh, 2), round(sxy, 4), round(sh, 2)))
    return out


# ---- main -----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--config", choices=list(CONFIGS), action="append")
    ap.add_argument("--match", default="{}"); ap.add_argument("--ekf", default="{}"); ap.add_argument("--est", default="{}")
    ap.add_argument("--legs", default="{}")
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--measured-latency", action="store_true", help="time matches by measured wall time, not LATENCY")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--startup", action="store_true")
    ap.add_argument("--startup-one", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    global LATENCY
    if a.measured_latency:
        LATENCY = None
    over = dict(match=json.loads(a.match), ekf=json.loads(a.ekf), est=json.loads(a.est), legs=json.loads(a.legs))
    RUNS.mkdir(parents=True, exist_ok=True)
    names = a.names or [n for n in WALKS if (MC.CACHE / f"{n}.pkl").exists()]
    if a.startup_one:
        nm, i = a.startup_one[0], int(a.startup_one[1])
        r = startup_one(nm, i, over)
        pickle.dump(r, open(RUNS / f"startup_{nm}_{i}{a.tag}.pkl", "wb"))
        print(nm, i, {k: v for k, v in r.items() if k not in ("series", "mlog")}, flush=True)
        return
    if a.startup:
        argv = [x for x in sys.argv[1:] if x not in names and x != "--startup"]
        if "--jobs" in argv:
            j = argv.index("--jobs"); del argv[j:j + 2]
        _parallel([[sys.executable, __file__, "--startup-one", nm, str(i), *argv] for nm in names for i in range(len(STARTS))], a.jobs)
        import mapmatch_report as MR
        MR.startup_report(names, a.tag)
        return
    if a.replot:
        import mapmatch_report as MR
        MR.report(names, a.tag); return
    if a.jobs > 1 and len(names) > 1:
        argv = [x for x in sys.argv[1:] if x not in names]
        if "--jobs" in argv:
            j = argv.index("--jobs"); del argv[j:j + 2]
        _parallel([[sys.executable, __file__, nm, *argv] for nm in names], a.jobs)
        if not a.tag:
            import mapmatch_report as MR
            MR.report(names)
        return
    robot = RobotModel(); cfg = SensorConfig()
    for nm in names:
        W = FE.load(nm); C = MC.load(nm); ev = FE.events(W); runs = {}
        for c in a.config or list(CONFIGS):
            R_ = run(W, C, c, robot, cfg, over, ev=ev)
            R_["score"] = score(W, R_)
            runs[c] = R_
            r = R_["score"]["sources"][c]
            print(f"{nm:12s} {c:8s} end {r['end_err_m']:.3f} max {r['max_err_m']:.3f} m  heading max {r['max_heading_deg']} deg  "
                  f"NEES {r['nees_mean']} nav {r['nees_nav_mean']} ({r['nees_nav_in95_pct']}%)  fixes {r['match_outcomes']}  "
                  f"fix err {r.get('fix_err_xy_median_m')} m / {r.get('fix_err_yaw_median_deg')} deg, fix NEES {r.get('fix_nees_mean')}, "
                  f"weak {r.get('fix_weak_pct')}%  icp {r['icp_ms_median']} ms  {R_['status']}  {R_['wall_s']:.0f} s", flush=True)
        pickle.dump(runs, open(RUNS / f"{nm}{a.tag}.pkl", "wb"))


def _parallel(cmds, jobs):
    todo, running = list(cmds), []
    while todo or running:
        while todo and len(running) < jobs:
            running.append(subprocess.Popen(todo.pop(0)))
        time.sleep(1)
        running = [p for p in running if p.poll() is None]


if __name__ == "__main__":
    main()
