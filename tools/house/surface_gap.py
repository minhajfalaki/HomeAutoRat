"""How far apart are what the robot sees and what it touches (SPEC_HOUSE_STANDARD 6a). Geometry only, no simulation run.

    .venv/Scripts/python.exe tools/house/surface_gap.py [--scene model/scene_bhl_sensors.xml]      # -> work/house_6a/surface_gap.json

Level rays go out from every place the robot's centre can reach (doors in their starting state), at heights up to 1.2 m, once against the visible surfaces and once against the
collision shapes. For the points they hit:
  bare       a visible point: how far to the nearest collision shape (0 inside one). An arm goes this deep into what is seen.
  unseen     a point on a collision shape: how far to the nearest visible surface. The robot is stopped this far before what is seen.
Nearest distance, not distance along the ray: a ray that just misses an edge is no error."""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from nav.costmap import components, distance_field  # noqa: E402
from nav.grid import GridSpec, rasterise_boxes  # noqa: E402
from sim.house import HOUSE  # noqa: E402
from sim.nav_bridge import geom_boxes  # noqa: E402
from sim.scene import load_scene, site_pos  # noqa: E402

HEIGHTS = (0.10, 0.25, 0.40, 0.60, 0.80, 1.00, 1.20); RAYS = 120; STEP = 0.20; ROOM = 0.15


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", default=str(HOUSE.sensors)); a = ap.parse_args(); t0 = time.time()
    m, d = load_scene(ROOT / a.scene); robot = {int(m.body_rootid[m.jnt_bodyid[j]]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    house = [g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) not in robot]
    solid = [g for g in house if m.geom_contype[g] or m.geom_conaffinity[g]]; seen = [g for g in house if m.geom_group[g] == 1 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    B = geom_boxes(m, d, solid); fp = np.vstack(B.footprints(B.in_band(0.05, 1.2))); sp = GridSpec.covering(*fp.min(0), *fp.max(0), 0.025, 0.5)
    free = distance_field(rasterise_boxes(sp, B, 0.05, 0.9), sp.res, ROOM + sp.res) > ROOM; comp = components(~free); s = site_pos(m, d, "robot_spawn"); c = comp[sp.cell_of(*s[:2])]
    iy, ix = np.nonzero(comp == c); k = int(round(STEP / sp.res)); pick = (iy % k == 0) & (ix % k == 0); X, Y = sp.centre_of(iy[pick], ix[pick])
    rs = o3d.t.geometry.RaycastingScene()
    for g in seen:
        q = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[q]:m.mesh_vertadr[q] + m.mesh_vertnum[q]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        rs.add_triangles(V.astype(np.float32), m.mesh_face[m.mesh_faceadr[q]:m.mesh_faceadr[q] + m.mesh_facenum[q]].astype(np.uint32))
    bs = o3d.t.geometry.RaycastingScene(); cor = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")).reshape(3, -1).T
    tri = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    V = (B.centre[:, None] + np.einsum("nij,knj->nki", B.rot, cor[:, None] * B.half)).reshape(-1, 3)
    bs.add_triangles(V.astype(np.float32), (tri[None] + 8 * np.arange(len(B))[:, None, None]).reshape(-1, 3).astype(np.uint32))
    an = np.linspace(0, 2 * np.pi, RAYS, endpoint=False); D = np.stack([np.cos(an), np.sin(an), 0 * an], 1); out = {}

    def inside(P):                                                     # in any collision box
        r = np.zeros(len(P), bool)
        for i in range(0, len(P), 4000):
            p = P[i:i + 4000]; near = np.flatnonzero(B.in_band(p[:, 2].min() - .01, p[:, 2].max() + .01)); L = np.einsum("bij,pbi->pbj", B.rot[near], p[:, None] - B.centre[near])
            r[i:i + 4000] = (np.abs(L) <= B.half[near] + 1e-6).all(2).any(1)
        return r
    T = {"bare": [], "unseen": []}
    for z in HEIGHTS:
        O = np.stack([X, Y, np.full(len(X), z)], 1); R = np.concatenate([np.repeat(O, RAYS, 0), np.tile(D, (len(O), 1))], 1).astype(np.float32)
        for name, cast, other in (("bare", rs, bs), ("unseen", bs, rs)):
            t = cast.cast_rays(R)["t_hit"].numpy(); ok = t < 8; P = R[ok, :3] + R[ok, 3:] * t[ok, None]
            _, u = np.unique(np.floor(P / 0.02).astype(int), axis=0, return_index=True); P = P[u]                         # one per 2 cm: equal weight per area
            e = other.compute_distance(P.astype(np.float32)).numpy()
            if name == "bare": e[inside(P)] = 0
            T[name].append(np.c_[P, e])
    pct = lambda e: dict(points=len(e), median_mm=round(1e3 * float(np.median(e)), 1), p90_mm=round(1e3 * float(np.percentile(e, 90)), 1), p95_mm=round(1e3 * float(np.percentile(e, 95)), 1),
                         p99_mm=round(1e3 * float(np.percentile(e, 99)), 1), **{f"within_{k}cm": round(100 * float((e <= k / 100 + 1e-4).mean()), 1) for k in (1, 2, 3, 4, 5, 10)})
    for n, L in T.items():
        A = np.concatenate(L); out[n] = pct(A[:, 3]); far = A[A[:, 3] > 0.05]
        out[n]["worst_places"] = [dict(at=[float(round(v, 2)) for v in (np.array(q) + .5) * .5], points=int(c), median_cm=round(100 * float(np.median(far[(np.floor(far[:, :2] / .5) == q).all(1), 3])), 1))
                                  for q, c in sorted(zip(*(lambda u: (u[0].tolist(), u[1]))(np.unique(np.floor(far[:, :2] / .5), axis=0, return_counts=True))), key=lambda x: -x[1])[:8]]
        np.save(ROOT / f"work/house_6a/gap_{n}.npy", A)
    out["origins"] = len(X); (ROOT / "work/house_6a/surface_gap.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
