"""A picture of SPEC_HOUSE_STANDARD 6c: the scenes of edge_bench.py from above, with the route as planned before 6c, the route now, and where the robot walked (position error up to 10 cm, development seed 70).

    .venv/Scripts/python.exe tools/house/edge_picture.py          # -> work/house_6c/edges.png"""
import math, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from edge_bench import D, OUT, W, NoisyPose, Navigator, Walker, clear, feet, plan, world

CASES = dict(hole=("Hole in the floor", (0.6, 2.0), (4.4, 2.0)), down=("Stairs going down", (0.7, 0.45), (4.4, 0.45)), up=("Stairs going up, with a landing", (0.5, 0.45), (4.4, 0.45)),
             edge=("Floor ends, 1 m lower behind", (0.6, 1.4), (4.4, 3.4)), corner=("Slanted edge, nothing behind it", (0.6, 3.4), (4.5, 0.5)))


def walk(name):
    _, a, b = CASES[name]; m, d, w, sn, void = world(name, 0.10); nm = sn.map; old = plan(nm.current(no_go=())[1], a, b); new = plan(nm.current()[1], a, b); T = []; low = math.nan; status = "no route: refused"
    if new.ok:
        bx, by = sn.base_pose_for(*a, 0.0); w = Walker(m, d, spawn_pos=[bx, by, 0.0], spawn_yaw=0.0); sn.walker = w; w.run(0.5); low = 9.0
        nav = Navigator(nm, NoisyPose(sn.pose, lambda: d.time, sigma_xy=.1, sigma_yaw=math.radians(2), tau=5.0, max_xy=.1, seed=70), sn.walk, sn.fallen, sn.nav_params()); nav.set_goal(*b, t=d.time); end = d.time + 90
        while nav.status == "walking" and d.time < end: w.run(w.policy_dt); nav.update(d.time, w.policy_dt); T.append(sn.pose.pose()[:2]); low = min(low, clear(feet(m, d, w), void))
        status = nav.status
    G = nm.current()[1].blocked & ~nm.current(no_go=())[1].blocked; sp = nm.spec
    return name, void, old.path if old.ok else None, new.path if new.ok else None, np.array(T), low, status, G, (sp.x0, sp.x0 + sp.nx * sp.res, sp.y0, sp.y0 + sp.ny * sp.res)


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D; from matplotlib.patches import Patch, Polygon, Rectangle
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(walk, CASES))
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.2)); axs = axs.ravel()
    for ax, (name, void, old, new, T, low, status, G, ext) in zip(axs, R):
        title, a, b = CASES[name]; ax.imshow(np.where(G[..., None], [.97, .87, .70, 1.0], [1, 1, 1, 0.0]), origin="lower", extent=ext, interpolation="nearest"); ax.add_patch(Polygon(void, fc="#4a4a48", ec="none")); ax.add_patch(Rectangle((0, 0), W, D, fill=False, ec="#0b0b0b", lw=3))
        if old is not None: ax.plot(*old.T, color="#e34948", lw=2, ls=(0, (4, 2)))
        if new is not None: ax.plot(*new.T, color="#2a78d6", lw=2)
        if len(T): ax.plot(*T.T, color="#0b0b0b", lw=1.2, ls=":")
        ax.plot(*a, "o", ms=9, mfc="white", mec="#0b0b0b", mew=2); ax.plot(*b, "*", ms=14, mfc="white", mec="#0b0b0b", mew=1.5)
        ax.set(xlim=(-.1, W + .1), ylim=(-.1, D + .1), aspect="equal", xticks=[], yticks=[]); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(f"{title}\n" + (f"{status}; nearest foot {100 * low:.0f} cm from it" if new is not None else status), loc="left", fontsize=11); print(name, status, "old route:", old is not None, "nearest foot m:", round(low, 3))
    axs[5].axis("off"); axs[5].legend(handles=[Line2D([], [], color="#e34948", lw=2, ls=(0, (4, 2)), label="route planned before step 6c"), Line2D([], [], color="#2a78d6", lw=2, label="route planned now"), Line2D([], [], color="#0b0b0b", lw=1.2, ls=":", label="where the robot's centre walked"),
        Patch(fc="#4a4a48", label="hole, edge or stairs"), Patch(fc=(.97, .87, .70), label="newly closed to the robot's centre"), Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec="#0b0b0b", mew=2, label="start"), Line2D([], [], marker="*", ls="", ms=14, mfc="white", mec="#0b0b0b", label="goal")], loc="center left", fontsize=11, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "edges.png", dpi=110)


if __name__ == "__main__":
    main()
