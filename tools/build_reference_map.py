"""Reference map for 4e's map matching (SPEC_PERCEPTION 4e step 1): points with normals on the house's static surfaces.

    .venv/Scripts/python.exe tools/build_reference_map.py                 # -> map/reference_cloud.ply (+ map/reference_cloud.json)
    .venv/Scripts/python.exe tools/build_reference_map.py --spacing 0.02 --plot docs/renders/map_4e/reference_map.png

Built from the scene file and the manifest only:
  - scene: model/apartment_cam.xml, the scene the camera renders (its visual meshes, group 1). The collision boxes (group 3)
    are a 4 cm voxel approximation that the camera never sees, so they are not used.
  - kept: every visual mesh on the world body: walls, floor, ceiling, fixed furniture.
  - left out: every body built from a manifest part (doors, cupboard doors, drawers, the balcony slider and the main door): their
    state in the real home is unknown (spec). Five manifest parts have no position in the manifest (pivot null: three flaps, two
    small cupboard doors), so the MJCF builder never cut them out of the static mesh; they stay in the map, closed, as in the
    scene (decision 96).
  - left out: transparent materials (alpha < 0.5, the glass panes): stereo depth sees through glass, as the real camera does.
Sampling: area-weighted random points on every triangle (`oversample` points per spacing^2, fixed seed), then thinned to one
point per `spacing` voxel, each keeping its triangle's normal. The spacing is the spec's 1-2 cm (2 cm: tuning within it).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.mapmatch import write_ply  # noqa: E402


def static_surfaces(scene: Path, manifest: Path, alpha_min=0.5):
    """(V (n,3) world, F (m,3), list of kept mesh names, report) of the static, opaque visual meshes."""
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    parts = {p["name"] for p in yaml.safe_load(open(manifest, encoding="utf-8"))["parts"]}
    body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "world"
    Vs, Fs, kept, skipped = [], [], [], {"part_body": 0, "transparent": [], "not_mesh": 0, "other_body": []}
    n0 = 0
    for g in range(m.ngeom):
        if m.geom_group[g] != 1:
            continue
        b = body(g)
        if m.geom_bodyid[g] != 0:
            if b in parts:
                skipped["part_body"] += 1
            else:
                skipped["other_body"].append(b)
            continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            skipped["not_mesh"] += 1; continue
        mid = int(m.geom_dataid[g]); mat = int(m.geom_matid[g])
        alpha = float(m.mat_rgba[mat][3]) if mat >= 0 else float(m.geom_rgba[g][3])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        if alpha < alpha_min:
            skipped["transparent"].append(name); continue
        va, nv = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, nf = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        V = m.mesh_vert[va:va + nv].astype(float) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        Vs.append(V); Fs.append(m.mesh_face[fa:fa + nf].astype(np.int64) + n0); n0 += nv; kept.append(name)
    present = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)}
    skipped["parts_without_body"] = sorted(parts - present)
    return np.vstack(Vs), np.vstack(Fs), kept, skipped


def sample(V, F, spacing, oversample=4.0, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    ok = area > 1e-12
    a, b, c, cr, area = a[ok], b[ok], c[ok], cr[ok], area[ok]
    nrm = cr / (2 * area[:, None])
    lam = area * oversample / spacing ** 2
    n = rng.poisson(lam)                                     # points per triangle (small triangles still get their share)
    idx = np.repeat(np.arange(len(area)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1; u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    N = nrm[idx]
    key = np.floor(P / spacing).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)    # one point per voxel
    first.sort()
    return P[first], N[first], float(area.sum())


def plot(P, out: Path, z_max=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    sel = P[:, 2] < (z_max if z_max else 1e9)
    for ax, (k, title) in zip(axes, ((P[:, 2] < 0.03, "floor points (z < 3 cm)"), (sel & (P[:, 2] > 0.05), f"everything above the floor, below {z_max} m"))):
        Q = P[k][::4]
        ax.scatter(Q[:, 0], Q[:, 1], s=0.05, c=Q[:, 2], cmap="viridis", rasterized=True)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.suptitle(f"reference map: {len(P):,} points (every 4th drawn), coloured by height", fontsize=11)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(ROOT / "model/apartment_cam.xml"))
    ap.add_argument("--manifest", default=str(ROOT / "model/articulations.yaml"))
    ap.add_argument("--spacing", type=float, default=0.02)
    ap.add_argument("--out", default=str(ROOT / "map/reference_cloud.ply"))
    ap.add_argument("--plot", default=str(ROOT / "docs/renders/map_4e/reference_map.png"))
    a = ap.parse_args()
    t0 = time.time()
    V, F, kept, skipped = static_surfaces(Path(a.scene), Path(a.manifest))
    P, N, area = sample(V, F, a.spacing)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
    meta = dict(scene=Path(a.scene).resolve().relative_to(ROOT).as_posix(), scene_sha256_16=sha(a.scene),
                manifest=Path(a.manifest).resolve().relative_to(ROOT).as_posix(), manifest_sha256_16=sha(a.manifest),
                spacing_m=a.spacing, points=int(len(P)), surface_area_m2=round(area, 1), meshes_kept=len(kept),
                left_out=dict(part_body_geoms=skipped["part_body"], transparent=skipped["transparent"],
                              parts_without_body_kept_closed=skipped["parts_without_body"]),
                other_body_geoms=sorted(set(skipped["other_body"])),
                bounds=[P.min(0).round(3).tolist(), P.max(0).round(3).tolist()])
    write_ply(out, P, N, comments=[f"{k}: {json.dumps(v)}" for k, v in meta.items()])
    json.dump(meta, open(out.with_suffix(".json"), "w"), indent=1)
    if a.plot:
        plot(P, Path(a.plot), z_max=2.0)
    print(json.dumps(meta, indent=1), f"\n{time.time() - t0:.0f} s, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
