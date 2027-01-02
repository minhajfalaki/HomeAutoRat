"""Narrow places on paper (SPEC_PERCEPTION 4a step 2): every narrow place in the free space, its clear width, and the width the
robot needs there (its width plus 2 x the inflation margin).

    .venv/Scripts/python.exe tools/narrow_places.py [--max-width 1.0]

Method, on the starting-state occupancy grid (sim.nav_bridge.SceneNav: the same obstacles navigation sees):
  - Medial-axis cells: free cells whose distance to the nearest occupied cell is a local maximum along at least one of the four
    grid directions.
  - Clear width at such a cell: the shortest chord through it, i.e. the minimum over 36 directions (5 deg apart) of the free run
    one way plus the free run the other way (rays on the grid, 1/2 cell steps). A room corner's medial axis has one wall on each
    side but nothing opposite, so its chords are long: only real gaps between two obstacles come out narrow.
  - Kept: cells with clear width below --max-width that the robot's body could use at all (distance >= r_zone - 2 cells) and that
    lie within r_full of the main free component. Cells closer than 3 cells are clustered into places; a place is reported at its
    narrowest cell.
  - Needed width: inside a doorway zone or tight passage (decisions 45, 61) the arms may touch, so 2 x half-width without arms +
    2 x margin_zone; elsewhere 2 x half-width with arms + 2 x margin, at the current margin (0.02 m, decision 56) and at 0.05 m
    (the spec's floor in 4a step 3). Too tight on paper = clear width below the needed width.
Widths are measured to the occupied cells' edges on the 2.5 cm grid, so they can be up to one cell (2.5 cm) under the true width.
Outputs: work/nav_eval_4a/narrow_places.json, a table on stdout (markdown), docs/renders/nav_4a/narrow_places.png.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from sim.house import HOUSE  # noqa: E402

OUT = ROOT / "work/nav_eval_4a"; PIC = ROOT / "docs/renders/nav_4a"


def chord_widths(occ: np.ndarray, spec, iy: np.ndarray, ix: np.ndarray, max_len: float, n_dir: int = 36):
    """Per cell: (shortest chord length, its direction in rad). Runs stop at an occupied cell or the grid edge."""
    cx, cy = spec.centre_of(iy, ix)
    step = spec.res / 2; ns = int(math.ceil(max_len / step))
    best = np.full(len(iy), np.inf); best_a = np.zeros(len(iy))
    for a in np.arange(n_dir) * (math.pi / n_dir):
        runs = []
        for sg in (1.0, -1.0):
            u = sg * np.array([math.cos(a), math.sin(a)])
            run = np.full(len(iy), max_len); alive = np.ones(len(iy), bool)
            for k in range(1, ns + 1):
                px, py = cx + u[0] * k * step, cy + u[1] * k * step
                jy, jx = spec.cell_of(px, py)
                ins = spec.inside(jy, jx)
                hit = ~ins
                hit[ins] |= occ[jy[ins], jx[ins]]
                new = alive & hit
                run[new] = (k - 0.5) * step                 # the edge lies within the half step before the occupied sample
                alive &= ~hit
                if not alive.any():
                    break
            runs.append(run)
        w = runs[0] + runs[1]
        sel = w < best
        best[sel] = w[sel]; best_a[sel] = a
    return best, best_a


def clusters(pts: np.ndarray, link: float):
    """Single-linkage clusters of points closer than `link` (union-find on a grid hash)."""
    n = len(pts); parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    key = np.floor(pts / link).astype(int); buckets: dict = {}
    for i, k in enumerate(map(tuple, key)):
        buckets.setdefault(k, []).append(i)
    for (kx, ky), idx in buckets.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((kx + dx, ky + dy), []):
                    for i in idx:
                        if i < j and np.hypot(*(pts[i] - pts[j])) < link:
                            a, b = find(i), find(j)
                            if a != b:
                                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def main():
    HOUSE.only("flat")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-width", type=float, default=1.0)
    a = ap.parse_args()
    import nav_eval as NE
    from nav.costmap import distance_field
    W = NE._world(); sn = W["sn"]
    _, cm = sn.map.current()
    sp = cm.spec; fp = sn.robot.footprint
    D = distance_field(cm.occ, sp.res, a.max_width)               # finite up to max_width
    free = ~cm.occ & np.isfinite(D)
    ridge = np.zeros_like(free)
    Dp = np.pad(np.where(np.isfinite(D), D, 9.0), 1, constant_values=0.0)
    c = Dp[1:-1, 1:-1]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        f = Dp[1 + dy:Dp.shape[0] - 1 + dy, 1 + dx:Dp.shape[1] - 1 + dx]
        b = Dp[1 - dy:Dp.shape[0] - 1 - dy, 1 - dx:Dp.shape[1] - 1 - dx]
        ridge |= (c >= f) & (c >= b) & ((c > f) | (c > b))
    # plateaus two cells wide (even widths): both cells are kept by >=, and the strict test needs one strictly lower side
    ridge &= free & (D >= fp.r_zone - 2 * sp.res) & (D < a.max_width / 2)
    main_comp = np.bincount(cm.comp[cm.comp >= 0]).argmax()
    near_main = distance_field(~(cm.comp == main_comp), sp.res, fp.r_full + sp.res) <= fp.r_full
    ridge &= near_main
    iy, ix = np.nonzero(ridge)
    w, ang = chord_widths(cm.occ, sp, iy, ix, a.max_width)
    keep = w < a.max_width
    iy, ix, w, ang = iy[keep], ix[keep], w[keep], ang[keep]
    cx, cy = sp.centre_of(iy, ix); P = np.stack([cx, cy], 1)
    lab = clusters(P, 3 * sp.res)
    need_zone = 2 * fp.half_noarm + 2 * fp.margin_zone
    need_now = 2 * fp.half_full + 2 * fp.margin
    need_05 = 2 * fp.half_full + 2 * 0.05
    rooms = NE.ROOMS
    places = []
    for L in np.unique(lab):
        sel = np.nonzero(lab == L)[0]
        if len(sel) < 3:                                           # a lone ridge cell: grid noise, not a passage
            continue
        free_sel = sel[~cm.blocked[iy[sel], ix[sel]]]
        if len(free_sel):                     # report where the robot can be: the narrowest walkable cell
            k = free_sel[np.argmin(w[free_sel])]
        else:
            k = sel[np.argmin(w[sel])]
        k_min = sel[np.argmin(w[sel])]
        p = P[k]; z = cm.zone[iy[k], ix[k]]
        zname = sn.map.zone_info(int(z)).name if z > 0 else None
        near = min(rooms, key=lambda r: math.hypot(rooms[r][0] - p[0], rooms[r][1] - p[1]))
        need = need_zone if z > 0 else need_now
        places.append(dict(id=len(places), x=round(float(p[0]), 3), y=round(float(p[1]), 3), width_m=round(float(w[k]), 3),
                           narrowest_m=round(float(w[k_min]), 3), narrowest_xy=[round(float(P[k_min][0]), 3), round(float(P[k_min][1]), 3)],
                           chord_deg=round(math.degrees(ang[k]), 0), length_m=round(len(sel) * sp.res, 2), zone=zname, near=near,
                           blocked_now=bool(cm.blocked[iy[k], ix[k]]), in_use=bool((~cm.blocked[iy[sel], ix[sel]]).any()),
                           need_m=round(need, 3), spare_m=round(float(w[k] - need), 3), too_tight=bool(w[k] < need),
                           need_at_005_m=None if z > 0 else round(need_05, 3), too_tight_at_005=None if z > 0 else bool(w[k] < need_05),
                           cells=[[round(float(P[i][0]), 3), round(float(P[i][1]), 3), round(float(w[i]), 3)] for i in sel]))
    places.sort(key=lambda q: (not q["in_use"], q["spare_m"]))
    for i, q in enumerate(places):
        q["id"] = i
    OUT.mkdir(parents=True, exist_ok=True); PIC.mkdir(parents=True, exist_ok=True)
    meta = dict(half_full=fp.half_full, half_noarm=fp.half_noarm, margin=fp.margin, margin_zone=fp.margin_zone,
                need_zone_m=round(need_zone, 3), need_full_m=round(need_now, 3), need_full_at_005_m=round(need_05, 3), max_width=a.max_width)
    json.dump(dict(meta=meta, places=places), open(OUT / "narrow_places.json", "w"), indent=1)
    print(f"robot width with arms {2 * fp.half_full:.3f} m, without {2 * fp.half_noarm:.3f} m; needed: outside zones {need_now:.3f} m "
          f"(margin {fp.margin}), {need_05:.3f} m at 0.05; in zones {need_zone:.3f} m (margin {fp.margin_zone})\n")
    print("Places the planner can use (some cell along them is free under the inflation):\n")
    print("| # | where (m) | near | zone | walkable width m | needed m | spare m | too tight | at 0.05 margin | narrowest point m (blocked) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    unused = [q for q in places if not q["in_use"]]
    for q in [q for q in places if q["in_use"]]:
        print(f"| {q['id']} | ({q['x']:.2f}, {q['y']:.2f}) | {q['near']} | {q['zone'] or '-'} | {q['width_m']:.3f} | {q['need_m']:.3f} | "
              f"{q['spare_m']:+.3f} | {'**yes**' if q['too_tight'] else 'no'} | "
              f"{'-' if q['zone'] else ('**too tight**' if q['too_tight_at_005'] else 'ok')} | "
              f"{q['narrowest_m']:.3f} at ({q['narrowest_xy'][0]:.2f}, {q['narrowest_xy'][1]:.2f}) |")
    print(f"\nNot in use (blocked along their whole length: gaps behind furniture, wall recesses, the narrowest stretch of an "
          f"opening the planner goes round): {len(unused)}; too tight on paper: {sum(q['too_tight'] for q in unused)}; "
          f"widths {min((q['width_m'] for q in unused), default=0):.2f}-{max((q['width_m'] for q in unused), default=0):.2f} m")
    from nav_plot import MapPicture
    pic = MapPicture(cm, 3)
    for q in [q for q in places if q["in_use"]]:
        col = (220, 0, 0) if q["too_tight"] else ((240, 140, 0) if q["too_tight_at_005"] else (0, 140, 0))
        for x, y, _ in q["cells"]:
            pic.dot((x, y), col, 1)
        pic.text((q["x"], q["y"]), f"{q['id']}:{q['width_m']:.2f}", col)
    pic.title("narrow places: red too tight now, orange too tight at margin 0.05 m, green ok; label id:clear width m")
    pic.save(PIC / "narrow_places.png")


if __name__ == "__main__":
    main()
