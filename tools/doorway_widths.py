"""Doorway clear width vs robot width, arms included (SPEC_NAV Phase 2, step 5).

    .venv/Scripts/python.exe tools/doorway_widths.py
Writes work/s/doorways.json and prints the tables used in docs/floor_report.md.

Robot: the collision geoms of model/bhl (11: 8 cylinders, 3 boxes; contacts use these, not the visual meshes), sampled as
surface points. Width is measured across the heading, split into two height bands: LOW 0.03-0.15 m (feet, and the 110 mm
door-frame bases) and BODY 0.15-0.95 m (legs, torso, arms). Standing: after 1.5 s idle on a flat bench. Walking: 8 s at the full
keyboard command (vx 0.4) along a straight line, so the swept band includes sway, arm swing and heading wander.
Doorways: every hinged house door that starts open, and the balcony slider opening, from the manifest (pivot, closed_dir, leaf
width) and the collision model in its starting state (model/apartment.xml + initial:* numerics). From points across the
doorway (the door line +-0.25 m, 2.5 cm apart) at heights 3 cm apart, horizontal rays go both ways along the door line;
the narrowest free span and the smallest distance from the doorway centre line to an obstacle are reported per band.
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from robot.walker import Walker, CMD_LIMIT          # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.scene import load_scene                    # noqa: E402
import floor_walk as FW                             # noqa: E402

BANDS = {"low": (0.03, 0.15), "body": (0.15, 0.95)}


def geom_points(m, d, g, n=16):
    """Surface sample of a box or cylinder geom (world frame)."""
    R = d.geom_xmat[g].reshape(3, 3); s = m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        loc = np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T * s
    else:                                            # cylinder: radius s[0], half-length s[1]
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a)], 1)
        loc = np.concatenate([np.c_[ring, np.full(n, z)] for z in (-s[1], 0.0, s[1])])
    return d.geom_xpos[g] + loc @ R.T


def robot_widths():
    m, d = FW.bench_model(dict(steps=[]), 0.0005)
    w = Walker(m, d, spawn_pos=[0, 0, 0], spawn_yaw=0.0); w.reset()
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g])]

    def lateral(ref_y=None):
        """{band: (min y, max y)} of the robot's collision surface; y relative to ref_y (default: the torso)."""
        P = np.concatenate([geom_points(m, d, g) for g in geoms]); y0 = d.xpos[w.torso][1] if ref_y is None else ref_y
        out = {}
        for b, (lo, hi) in BANDS.items():
            sel = (P[:, 2] >= lo) & (P[:, 2] < hi)
            out[b] = (float(P[sel, 1].min() - y0), float(P[sel, 1].max() - y0)) if sel.any() else (0.0, 0.0)
        return out
    w.stop(); w.run(1.5)
    stand = lateral()
    hands = [b for b in range(m.nbody) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "") or
             "wrist" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
    hand_y = sorted(float(d.xpos[b][1] - d.xpos[w.torso][1]) for b in hands)
    sw_line = {b: [9.0, -9.0] for b in BANDS}; sw_body = {b: [9.0, -9.0] for b in BANDS}; drift = [9.0, -9.0]; ty_s = []
    w.walk(float(CMD_LIMIT[0]), 0.0, 0.0); t_end = d.time + 8.0
    while d.time < t_end:
        w.run(w.policy_dt)
        if d.time < 1.5: continue                         # skip the start-up transient
        for acc, ref in ((sw_line, 0.0), (sw_body, None)):
            for b, (lo, hi) in lateral(ref).items(): acc[b][0] = min(acc[b][0], lo); acc[b][1] = max(acc[b][1], hi)
        ty = float(d.xpos[w.torso][1]); drift[0] = min(drift[0], ty); drift[1] = max(drift[1], ty); ty_s.append(ty)
    fell = w.state().fallen
    k = int(round(1.0 / w.policy_dt)); ty_a = np.array(ty_s); sm = np.convolve(ty_a, np.ones(k) / k, mode="valid")   # 1 s moving average = the path
    sway = float(np.abs(ty_a[k // 2:k // 2 + len(sm)] - sm).max())
    r = lambda v: round(v, 3)
    return dict(
        standing={b: dict(min=r(a), max=r(c), width=r(c - a), half=r(max(-a, c))) for b, (a, c) in stand.items()},
        walking_about_torso={b: dict(min=r(a), max=r(c), width=r(c - a), half=r(max(-a, c))) for b, (a, c) in sw_body.items()},
        walking_about_line={b: dict(min=r(a), max=r(c), width=r(c - a), half=r(max(-a, c))) for b, (a, c) in sw_line.items()},
        torso_drift_y_m=[r(drift[0]), r(drift[1])], torso_sway_about_path_m=r(sway), hand_bodies_y_standing=[r(v) for v in hand_y], fell=fell)


def doorways():
    man = yaml.safe_load(open(HOUSE.yaml, encoding="utf-8"))
    m, d = load_scene(HOUSE.collision)           # no robot; parts at their starting state
    out = []
    for p in man["parts"]:
        n = p["name"]
        if p.get("kind") == "hinge" and p.get("closed_dir") and n.startswith(("door_", "main_door")) and (p.get("initial") == "open"):
            u = np.array(p["closed_dir"][:2], float); u /= np.linalg.norm(u); L = float(p["size_wh_m"][0])
            c = np.array(p["pivot"][:2]) + u * L / 2
        elif p.get("kind") == "slide" and p.get("initial") == "open":
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n); g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b)
            ax = np.array(p["axis"][:2], float) * (p.get("open_sign") or 1); u = ax / np.linalg.norm(ax)
            qadr = m.jnt_qposadr[m.body_jntadr[b]]
            c = d.geom_xpos[g][:2] - u * d.qpos[qadr]               # slab centre in the CLOSED pose = middle of the opening
            L = 2 * float(m.geom_size[g][int(np.argmax(np.abs(p["axis"])))])
        else:
            continue
        nrm = np.array([-u[1], u[0]])
        res = {}
        for band, (lo, hi) in BANDS.items():
            best = dict(span=9.0, near=9.0, dplus=9.0, dminus=9.0)
            for s in np.arange(-0.25, 0.2501, 0.025):
                for z in np.arange(lo, hi, 0.03):
                    o = np.array([*(c + nrm * s), z]); dd = []
                    for sg in (1, -1):
                        gid = np.zeros(1, np.int32)
                        dist = mujoco.mj_ray(m, d, o, np.array([*(u * sg), 0.0]), None, 1, -1, gid)
                        dd.append((dist if dist >= 0 else 9.0, int(gid[0])))
                    best["dplus"] = min(best["dplus"], dd[0][0]); best["dminus"] = min(best["dminus"], dd[1][0])
                    span = dd[0][0] + dd[1][0]
                    if span < best["span"]: best.update(span=span, at=[round(float(s), 3), round(float(z), 2)])
                    k = 0 if dd[0][0] < dd[1][0] else 1
                    if dd[k][0] < best["near"]:
                        bid = m.geom_bodyid[dd[k][1]] if dd[k][1] >= 0 else 0
                        best.update(near=dd[k][0], near_at=[round(float(s), 3), round(float(z), 2)],
                                    near_body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or "world",
                                    near_geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, dd[k][1]) or "",
                                    near_point=[round(float(v), 3) for v in (o[:2] + u * (1 if k == 0 else -1) * dd[k][0])])
            # straight corridor along the door normal: a path at lateral offset e clears every cross-section iff -dminus + h <= e <= dplus - h
            best["corridor"] = round(best["dplus"] + best["dminus"], 3); best["best_offset"] = round((best["dplus"] - best["dminus"]) / 2, 3)
            best["span"] = round(best["span"], 3); best["near"] = round(best["near"], 3); best["dplus"] = round(best["dplus"], 3); best["dminus"] = round(best["dminus"], 3)
            res[band] = best
        jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); q = float(d.qpos[m.jnt_qposadr[jnt]])
        out.append(dict(name=n, kind=p["kind"], leaf_m=round(L, 3), centre=[round(float(v), 3) for v in c], line_dir=[round(float(v), 3) for v in u],
                        open_value=round(math.degrees(q), 1) if p["kind"] == "hinge" else round(q, 3), **res))
    return out


def main():
    R = robot_widths(); D = doorways()
    json.dump(dict(robot=R, doorways=D), open(ROOT / "work/s/doorways.json", "w"), indent=1)
    print("robot (m):", json.dumps(R, indent=1))
    hb = R["walking_about_torso"]["body"]["half"]; sway = R["torso_sway_about_path_m"]; need = hb + sway
    print(f"\nwalking half-width (body band) {hb} + torso sway {sway} = {need:.3f} m each side of the path, {2 * need:.3f} m in all")
    print("| doorway | open | leaf | narrowest span low / body | straight corridor low / body | margin each side (body) | nearest obstacle (body band) |")
    for x in D:
        mb = x["body"]["corridor"] / 2 - need
        print(f"| {x['name']} | {x['open_value']} | {x['leaf_m']} | {x['low']['span']} / {x['body']['span']} | {x['low']['corridor']} / {x['body']['corridor']} "
              f"(offset {x['body']['best_offset']:+.3f}) | {mb:+.3f} | {x['body'].get('near_body')} {x['body'].get('near_geom')} at {x['body'].get('near_point')} |")

if __name__ == "__main__":
    main()
