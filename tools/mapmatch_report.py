"""Tables and plots for the 4e gate, from the runs of tools/mapmatch_eval.py (see there). House-specific labels (doorways from
the manifest) are used here only to pick and name the corridor and doorway cases, never in the estimator.

    .venv/Scripts/python.exe tools/mapmatch_eval.py --replot
"""
import json, math, pickle, sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

import fusion_eval as FE  # noqa: E402
import mapmatch_cache as MC  # noqa: E402
import mapmatch_eval as ME  # noqa: E402
from perception.ekf import chi2_ppf  # noqa: E402
from perception.geometry import quat_to_mat, wrap, yaw_of  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"vo4d": ("#257de0", "--", "IMU + legs + VO (4d)"), "map": ("#f2a600", "-", "IMU + legs + VO + map (4e)"),
       "legs_map": ("#00b894", "-", "IMU + legs + map (4e)")}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def load_runs(names, tag=""):
    return {nm: pickle.load(open(ME.RUNS / f"{nm}{tag}.pkl", "rb")) for nm in names if (ME.RUNS / f"{nm}{tag}.pkl").exists()}


def runs4d():
    out = {}
    for nm in ME.WALKS:
        f = ROOT / f"work/fusion_4d/runs/{nm}.pkl"
        if f.exists():
            out[nm] = pickle.load(open(f, "rb"))
    return out


# ---- drift table ------------------------------------------------------------------------------------------------------------
def drift_table(runs) -> str:
    e4d = json.load(open(ROOT / "docs/renders/fusion_4d/eval.json"))
    L = ["| walk | IMU + legs + VO (4d): max error, max heading error | **IMU + legs + VO + map (4e)**: max error, RMSE, max heading error | within 5 cm and 2 deg all walk | IMU + legs + map (4e, no VO): max error, max heading error |",
         "|---|---|---|---|---|"]
    for nm in ME.WALKS:
        if nm not in runs:
            continue
        r4 = e4d.get(nm, {}).get("vo", {}).get("sources", {}).get("vo")
        c4 = f"{r4['max_err_m']} m, {r4['max_heading_deg']} deg" if r4 else "-"
        cells = {}
        for c in ("map", "legs_map"):
            if c in runs[nm]:
                r = runs[nm][c]["score"]["sources"][c]
                W = FE.load(nm); _, exy, eh, _ = ME.errors(W, runs[nm][c])
                cells[c] = (r, float(np.sqrt(np.mean(exy ** 2))), float(exy.max()), float(eh.max()))
        m = cells.get("map")
        cm = f"**{m[2]:.3f} m, {m[1]:.3f} m, {m[3]:.2f} deg**" if m else "-"
        ok = ("yes" if (m[2] <= 0.05 and m[3] <= 2.0) else "**no**") if m else "-"
        lm = cells.get("legs_map")
        cl = f"{lm[2]:.3f} m, {lm[3]:.2f} deg" if lm else "-"
        L.append(f"| {nm} | {c4} | {cm} | {ok} | {cl} |")
    return "\n".join(L)


def match_table(runs) -> str:
    L = ["| walk | config | matches | applied | rejected: fitness / rmse / implausible / few points / no map | not applied: innovation test / filter chi2 / late | fix error xy median (p95) | fix heading error median | fix NEES mean (6) | with a weak direction | ICP ms median (p95) | status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm in ME.WALKS:
        for c in ("map", "legs_map"):
            if nm not in runs or c not in runs[nm]:
                continue
            r = runs[nm][c]["score"]["sources"][c]; o = r["match_outcomes"]
            g = lambda k: o.get(k, 0)
            L.append(f"| {nm} | {c} | {r['matches']} | {g('applied')} | {g('fitness')} / {g('rmse')} / {g('implausible')} / {g('few_points')} / {g('no_map')} | "
                     f"{g('filter_innovation')} / {g('filter_chi2')} / {g('filter_late')} | {1000 * r.get('fix_err_xy_median_m', float('nan')):.1f} mm ({1000 * r.get('fix_err_xy_p95_m', float('nan')):.1f}) | "
                     f"{r.get('fix_err_yaw_median_deg')} deg | {r.get('fix_nees_mean')} | {r.get('fix_weak_pct')}% | {r['icp_ms_median']} ({r['icp_ms_p95']}) | {r['status']} |")
    return "\n".join(L)


def nees_table(runs) -> str:
    L = ["| walk | config | NEES full pose (6) mean, in 95% | position (3) mean | attitude (3) mean | x, y, heading (3) mean, in 95% |", "|---|---|---|---|---|---|"]
    for nm in ME.WALKS:
        for c in ("map", "legs_map"):
            if nm in runs and c in runs[nm]:
                r = runs[nm][c]["score"]["sources"][c]
                L.append(f"| {nm} | {c} | {r['nees_mean']}, {r['nees_in95_pct']}% | {r['nees_pos_mean']} | {r['nees_att_mean']} | {r['nees_nav_mean']}, {r['nees_nav_in95_pct']}% |")
    return "\n".join(L)


# ---- per-walk plot ----------------------------------------------------------------------------------------------------------
def plot_walk(nm, runs, r4d, plan, out: Path):
    plt = _plt()
    W = FE.load(nm); tt, pt, qt = W["truth"]; yt = np.array([yaw_of(quat_to_mat(q)) for q in qt])
    srcs = {}
    if nm in r4d and "vo" in r4d[nm]:
        tr = r4d[nm]["vo"]["track"]; srcs["vo4d"] = tr
    for c in ("map", "legs_map"):
        if c in runs[nm]:
            srcs[c] = runs[nm][c]["track"]
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.47, 0.84]); a1 = fig.add_axes([0.58, 0.55, 0.40, 0.37]); a2 = fig.add_axes([0.58, 0.08, 0.40, 0.37])
    if plan is not None:
        occ, ext = plan
        ax.imshow(np.where(occ, 0.85, 1.0), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    lo, hi = pt[:, :2].min(0) - 1.5, pt[:, :2].max(0) + 1.5
    span = max(hi - lo); cc = (lo + hi) / 2; lo, hi = cc - span / 2, cc + span / 2
    ax.plot(pt[:, 0], pt[:, 1], color=INK, lw=2.2, label="true path", zorder=5); ax.plot(*pt[0, :2], "o", color=INK, ms=7, zorder=6)
    for key, tr in srcs.items():
        te = np.array([x[0] for x in tr]); pe = np.array([x[1] for x in tr]); ye = np.array([yaw_of(x[2]) for x in tr])
        col, ls, lab = COL[key]
        ax.plot(pe[:, 0], pe[:, 1], color=col, lw=1.4, ls=ls, label=lab, zorder=4)
        ptq = np.stack([np.interp(te, tt, pt[:, k]) for k in range(2)], 1)
        err = np.linalg.norm(pe[:, :2] - ptq, axis=1)
        herr = np.abs(np.degrees(wrap(ye - wrap(np.interp(te, tt, np.unwrap(yt))))))
        a1.semilogy(te - tt[0], np.maximum(err, 1e-3), color=col, lw=1.2, ls=ls, label=lab)
        a2.semilogy(te - tt[0], np.maximum(herr, 1e-3), color=col, lw=1.2, ls=ls)
    a1.axhline(0.05, color="#d03b3b", lw=1, ls=":"); a2.axhline(2.0, color="#d03b3b", lw=1, ls=":")
    a1.text(0.0, 0.052, " 5 cm target", color="#d03b3b", fontsize=8, va="bottom", transform=a1.get_yaxis_transform())
    a2.text(0.0, 2.1, " 2 deg target", color="#d03b3b", fontsize=8, va="bottom", transform=a2.get_yaxis_transform())
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=8, color=INK2); ax.set_ylabel("y (m)", fontsize=8, color=INK2)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    ax.set_title(f"{nm}: true path against the 4d and 4e estimates", fontsize=11, loc="left", color=INK)
    a1.set_ylabel("position error, xy (m)", fontsize=8, color=INK2); a1.set_ylim(1e-3, 1.0)
    a2.set_ylabel("|heading error| (deg)", fontsize=8, color=INK2); a2.set_xlabel("time (s)", fontsize=8, color=INK2); a2.set_ylim(1e-3, 10)
    for a in (a1, a2):
        _style(a)
    a1.legend(fontsize=8, loc="lower right", framealpha=0.92)
    out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); plt.close(fig)


def plot_nees(runs, out: Path):
    plt = _plt()
    names = [n for n in ME.WALKS if n in runs]
    fig, axes = plt.subplots(len(names), 2, figsize=(13, 2.1 * len(names) + 0.6), sharex="col", squeeze=False)
    for j, (key, d, title) in enumerate(((1, 6, "full pose: position + attitude (6 dof)"), (6, 3, "navigation pose: x, y, heading (3 dof)"))):
        lo, hi = chi2_ppf(0.025, d), chi2_ppf(0.975, d)
        for i, nm in enumerate(names):
            ax = axes[i, j]; _style(ax)
            ax.axhspan(lo, hi, color="#efefef", zorder=0); ax.axhline(d, color=INK2, lw=0.8, ls=":")
            for c in ("map", "legs_map"):
                if c not in runs[nm]:
                    continue
                N = FE.nees(FE.load(nm), runs[nm][c]); t = np.array([x[0] for x in N]); v = np.array([x[key] for x in N])
                col, _, lab = COL[c]
                ax.semilogy(t - t[0], np.maximum(v, 1e-3), color=col, lw=1.2, label=lab)
            ax.set_ylim(1e-2, 1e4)
            ax.text(0.01, 0.92, nm, transform=ax.transAxes, fontsize=9, color=INK, va="top", weight="bold")
            if i == 0:
                ax.set_title(f"{title}\nshaded: 95% bounds of one sample, chi2({d}) [{lo:.2f}, {hi:.2f}]; dotted: expected {d}", fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("NEES", fontsize=8, color=INK2)
        axes[-1, j].set_xlabel("time since start (s)", fontsize=8, color=INK2)
    axes[0, 1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); plt.close(fig)


# ---- weak directions: corridors and doorways ------------------------------------------------------------------------------------
def doorways():
    """(name, centre xy, width) of each passage door's opening, from the manifest (labels for the evidence only)."""
    man = yaml.safe_load(open(HOUSE.yaml, encoding="utf-8"))
    out = []
    for p in man["parts"]:
        if p.get("passage") and p.get("pivot") and p.get("closed_dir") and p.get("size_wh_m"):
            w = p["size_wh_m"][0]; c = np.array(p["pivot"][:2]) + np.array(p["closed_dir"]) * w / 2
            out.append((p["name"], c, w))
    return out


def weak_rows(names, runs, config="map"):
    """Every applied or rejected-for-weakness match with its truth error, along and across its weak direction."""
    rows = []
    D = doorways()
    for nm in names:
        if nm not in runs or config not in runs[nm]:
            continue
        W = FE.load(nm)
        M = [m for m in runs[nm][config]["matches"] if m["ok"]]
        if not M:
            continue
        pt, Rt = FE.truth_at(W, np.array([m["t"] for m in M]))
        for i, m in enumerate(M):
            dd = [(np.linalg.norm(pt[i][:2] - c), n) for n, c, _ in D]
            dmin, dn = min(dd)
            row = dict(walk=nm, t=m["t"], m=m, pt=pt[i], Rt=Rt[i], door=dn if dmin < 0.6 else None, door_d=dmin)
            row["sig_xy_max"] = math.sqrt(np.linalg.eigvalsh(m["cov"][:2, :2]).max())
            row["sig_xy_min"] = math.sqrt(np.linalg.eigvalsh(m["cov"][:2, :2]).min())
            # translation-dominant weak directions, in xy
            wd = [w[:3] / np.linalg.norm(w[:3]) for w in m["weak"] if np.linalg.norm(w[:3]) > 0.7]
            row["weak_xy"] = [v for v in wd if abs(v[2]) < 0.7]
            if row["weak_xy"]:
                a = row["weak_xy"][0]
                p_raw = m["seed_p"] + m["corr_raw"][:3]
                row["along_raw"] = float((p_raw - pt[i]) @ a); row["along_sent"] = float((m["p"] - pt[i]) @ a)
                row["along_seed"] = float((m["seed_p"] - pt[i]) @ a)
                row["sig_along"] = math.sqrt(float(a @ m["cov"][:3, :3] @ a))
            rows.append(row)
    return rows


def weak_table(rows) -> str:
    wk = [r for r in rows if r["weak_xy"]]
    door = [r for r in rows if r["door"]]
    L = ["| matches (accepted by ICP's checks) | n | with a weak horizontal direction | sigma along it (median) | sigma across, the other matches (median) | ICP's own error along it: median abs, max | sent to the filter (its own estimate kept): median abs, max |",
         "|---|---|---|---|---|---|---|"]

    def line(lab, R):
        w = [r for r in R if r["weak_xy"]]
        if not R:
            return
        sa = np.median([r["sig_along"] for r in w]) if w else float("nan")
        so = np.median([r["sig_xy_max"] for r in R if not r["weak_xy"]]) if any(not r["weak_xy"] for r in R) else float("nan")
        ra = np.abs([r["along_raw"] for r in w]); se = np.abs([r["along_sent"] for r in w])
        L.append(f"| {lab} | {len(R)} | {len(w)} ({100 * len(w) / len(R):.0f}%) | {sa:.2f} m | {1000 * so:.1f} mm | "
                 + (f"{1000 * np.median(ra):.0f} mm, {1000 * ra.max():.0f} mm | {1000 * np.median(se):.0f} mm, {1000 * se.max():.0f} mm |" if w else "- | - |"))
    line("all walks", rows)
    line("within 0.6 m of a doorway", door)
    line("elsewhere", [r for r in rows if not r["door"]])
    return "\n".join(L)


def _ellipse(ax, c, C2, col, k=2.0, lw=1.0, ls="-"):
    lam, V = np.linalg.eigh(C2)
    a = np.linspace(0, 2 * np.pi, 60)
    E = (V @ (np.sqrt(np.maximum(lam, 0))[:, None] * np.stack([np.cos(a), np.sin(a)]))) * k
    ax.plot(c[0] + E[0], c[1] + E[1], color=col, lw=lw, ls=ls)


def plot_weak(rows, plan, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 9.5))
    if plan is not None:
        occ, ext = plan
        ax.imshow(np.where(occ, 0.85, 1.0), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    strong = np.array([r["m"]["p"][:2] for r in rows if not r["weak_xy"]])
    if len(strong):
        ax.scatter(strong[:, 0], strong[:, 1], s=3, color="#9aa3ad", label="match, no weak direction", zorder=2)
    wk = [r for r in rows if r["weak_xy"]]
    for i, r in enumerate(wk):
        c = r["m"]["p"][:2]; a = r["weak_xy"][0]
        ax.plot([c[0] - 0.25 * a[0], c[0] + 0.25 * a[0]], [c[1] - 0.25 * a[1], c[1] + 0.25 * a[1]], color="#d03b3b", lw=1.2, alpha=0.8,
                label="weak direction (inflated to 1 m sigma)" if i == 0 else None, zorder=3)
    for n, c, w in doorways():
        ax.plot(*c, marker="s", ms=5, mfc="none", mec="#257de0", zorder=4)
    ax.plot([], [], marker="s", ls="", ms=5, mfc="none", mec="#257de0", label="doorway (manifest)")
    ax.set_aspect("equal"); ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    ax.set_title("map matches on all 5 walks: where the alignment has a weak horizontal direction", fontsize=11, loc="left")
    out.parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_cases(cases, out: Path):
    """Each case: the live cloud at the corrected pose over a slice of the map, the 2-sigma position ellipse of the fix (inflated
    along the weak direction), and the truth, the seed and ICP's own answer."""
    plt = _plt()
    ref = ME.ref_map()
    from perception.robot import RobotModel
    robot = RobotModel()
    fig, axes = plt.subplots(1, len(cases), figsize=(6.5 * len(cases), 6.6), squeeze=False)
    for ax, (title, r) in zip(axes[0], cases):
        m = r["m"]; C = MC.load(r["walk"])
        f = min(C["frames"], key=lambda f: abs(f["t"] - m["t"]))
        R_b, p_b = m["R"], m["p"]
        qw = (f["q"] @ robot.cam.R.T + robot.cam.p) @ R_b.T + p_b
        c = p_b[:2]
        lo = np.array([c[0] - 2.6, c[1] - 2.6, 0.08]); hi = np.array([c[0] + 2.6, c[1] + 2.6, 1.5])
        M, _ = ref.crop(lo, hi)
        ax.scatter(M[::3, 0], M[::3, 1], s=0.2, color="#b9c0c8", rasterized=True)
        k = qw[:, 2] > 0.08
        ax.scatter(qw[k, 0], qw[k, 1], s=0.6, color="#f2a600", rasterized=True)
        C2 = m["cov"][:2, :2]
        _ellipse(ax, p_b[:2], C2, "#d03b3b", lw=1.4)
        ax.plot(*r["pt"][:2], "o", color=INK, ms=6, label="true base")
        ax.plot(*m["seed_p"][:2], "x", color="#257de0", ms=8, mew=2, label="seed (filter)")
        praw = m["seed_p"] + m["corr_raw"][:3]
        ax.plot(*praw[:2], "+", color="#7d3cbf", ms=10, mew=2, label="ICP's own answer")
        ax.plot(*p_b[:2], "s", mfc="none", mec="#d03b3b", ms=7, label="sent to the filter (weak part dropped)")
        a = r["weak_xy"][0]
        lam = m["eig"]
        ax.set_xlim(c[0] - 2.6, c[0] + 2.6); ax.set_ylim(c[1] - 2.6, c[1] + 2.6); ax.set_aspect("equal")
        ax.set_title(f"{title}\n{r['walk']} t = {m['t'] - FE.load(r['walk'])['truth'][0][0]:.1f} s; weak direction ({a[0]:+.2f}, {a[1]:+.2f}); "
                     f"eigenvalues {lam[0]:.4f}, {lam[1]:.3f}, ...\nsigma along {r['sig_along']:.2f} m (2-sigma ellipse clipped), across "
                     f"{1000 * r['sig_xy_min']:.1f} mm; ICP alone: {1000 * r['along_raw']:+.0f} mm along, sent: {1000 * r['along_sent']:+.0f} mm",
                     fontsize=8.5, loc="left")
        ax.legend(fontsize=7.5, loc="lower left", framealpha=0.92)
        _style(ax)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); plt.close(fig)


def pick_cases(rows):
    wk = [r for r in rows if r["weak_xy"]]
    door = sorted([r for r in wk if r["door"]], key=lambda r: -abs(r["along_raw"]))
    corr = sorted([r for r in wk if not r["door"]], key=lambda r: -abs(r["along_raw"]))
    cases = []
    if corr:
        cases.append(("corridor (no doorway within 0.6 m)", corr[0]))
    if door:
        cases.append((f"doorway ({door[0]['door']})", door[0]))
    return cases


# ---- the start-up test ------------------------------------------------------------------------------------------------------
def startup_report(names, tag=""):
    plt = _plt()
    rows = []
    for nm in names:
        for i in range(len(ME.STARTS)):
            f = ME.RUNS / f"startup_{nm}_{i}{tag}.pkl"
            if f.exists():
                rows.append(pickle.load(open(f, "rb")))
    if not rows:
        return
    L = ["| walk | start offset (dx, dy, dyaw) | first fix accepted | converged (error < 5 cm and 2 deg from then on) | max error after that: xy, heading | status |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        dx, dy, dyaw = r["start"]
        L.append(f"| {r['walk']} | {dx:+.2f} m, {dy:+.2f} m, {dyaw:+.0f} deg | {r['first_fix_t']} s | {r['t_conv_s']} s | "
                 f"{1000 * r['max_xy_after_m']:.1f} mm, {r['max_yaw_after_deg']:.2f} deg | {r['status']} |" if r["max_xy_after_m"] is not None else
                 f"| {r['walk']} | {dx:+.2f} m, {dy:+.2f} m, {dyaw:+.0f} deg | {r['first_fix_t']} s | **not converged** | - | {r['status']} |")
    tc = [r["t_conv_s"] for r in rows if r["max_xy_after_m"] is not None]
    summ = (f"{len(tc)} of {len(rows)} starts converged; time to converge median {np.median(tc):.1f} s, max {max(tc):.1f} s; "
            f"max error after convergence {1000 * max(r['max_xy_after_m'] for r in rows if r['max_xy_after_m'] is not None):.1f} mm, "
            f"{max(r['max_yaw_after_deg'] for r in rows if r['max_xy_after_m'] is not None):.2f} deg") if tc else "none converged"
    (ME.REN / "startup.md").write_text("## Start-up test\n\n" + summ + "\n\n" + "\n".join(L) + "\n", encoding="utf-8")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for r in rows:
        t, exy, eh = r["series"]
        a1.semilogy(t, np.maximum(exy, 1e-3), lw=0.9, alpha=0.75); a2.semilogy(t, np.maximum(eh, 1e-3), lw=0.9, alpha=0.75)
    a1.axhline(0.05, color="#d03b3b", lw=1, ls=":"); a2.axhline(2.0, color="#d03b3b", lw=1, ls=":")
    a1.set_ylabel("position error, xy (m)", fontsize=8); a2.set_ylabel("|heading error| (deg)", fontsize=8); a2.set_xlabel("time since start (s)", fontsize=8)
    a1.set_title(f"start-up test: {len(rows)} starts ({len(ME.STARTS)} per walk) offset by 0.3 m and 15 deg; dotted: 5 cm, 2 deg", fontsize=10, loc="left")
    for a in (a1, a2):
        _style(a)
    fig.tight_layout(); fig.savefig(ME.REN / "startup.png", dpi=110); plt.close(fig)
    print(summ)


def report(names, tag=""):
    from odom_eval import floor_plan
    runs = load_runs(names, tag); r4 = runs4d(); plan = floor_plan()
    ME.REN.mkdir(parents=True, exist_ok=True)
    for nm in runs:
        plot_walk(nm, runs, r4, plan, ME.REN / f"{nm}.png")
    plot_nees(runs, ME.REN / "nees.png")
    rows = weak_rows(list(runs), runs)
    plot_weak(rows, plan, ME.REN / "weak.png")
    cases = pick_cases(rows)
    if cases:
        plot_cases(cases, ME.REN / "weak_cases.png")
    md = ("## Error over each walk, beside 4d\n\n" + drift_table(runs) + "\n\n## Map matches\n\n" + match_table(runs)
          + "\n\n## Consistency (NEES)\n\n" + nees_table(runs) + "\n\n## Weak directions (corridors, doorways)\n\n" + weak_table(rows)
          + "\n\nCases drawn in weak_cases.png: " + "; ".join(f"{t}: {r['walk']} at {r['t'] - FE.load(r['walk'])['truth'][0][0]:.1f} s" for t, r in cases) + "\n")
    (ME.REN / "drift_table.md").write_text(md, encoding="utf-8")
    json.dump({nm: {c: runs[nm][c]["score"] for c in runs[nm]} for nm in runs}, open(ME.REN / "eval.json", "w"), indent=1, default=float)
    print(md)
