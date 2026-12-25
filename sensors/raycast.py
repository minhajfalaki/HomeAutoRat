"""Rays against what a sensor would see: the visible surfaces. Visual geoms only (groups 1 and 2 in the sensor scene: house meshes,
robot meshes); collision boxes (group 3) are left out, they are approximations. The sensor's own body is excluded.
Large fans are split over a few threads (mj_multiRay releases the GIL; same result, 108 -> 17 ms for 5000 rays on 8 threads)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

VISIBLE = np.array([0, 1, 1, 0, 0, 0], np.uint8)
THREADS = max(1, min(8, (os.cpu_count() or 2) - 2))
CHUNK = 128                                   # below this many rays per thread, threads cost more than they save
_pool: ThreadPoolExecutor | None = None


def cast(m, d, origin: np.ndarray, dirs: np.ndarray, exclude_body: int = -1, cutoff: float = 10.0,
         normals: bool = False):
    """dirs (n, 3) unit vectors, world frame. Returns (dist (n,) with -1 for no hit, geom ids (n,), normals (n, 3) or None)."""
    dirs = np.ascontiguousarray(dirs, np.float64).reshape(-1, 3); n = len(dirs)
    dist = np.full(n, -1.0); gid = np.full(n, -1, np.int32)
    nrm = np.zeros((n, 3)) if normals else None
    org = np.asarray(origin, np.float64); flat = dirs.reshape(-1)
    k = min(THREADS, n // CHUNK)
    if k <= 1:
        _cast(m, d, org, flat, 0, n, exclude_body, cutoff, dist, gid, nrm)
    else:
        global _pool
        if _pool is None:
            _pool = ThreadPoolExecutor(THREADS)
        edges = np.linspace(0, n, k + 1).astype(int)
        list(_pool.map(lambda ab: _cast(m, d, org, flat, ab[0], ab[1], exclude_body, cutoff, dist, gid, nrm), zip(edges[:-1], edges[1:])))
    return dist, gid, nrm


def _cast(m, d, org, flat, a, b, exclude_body, cutoff, dist, gid, nrm):
    """Rays a..b-1 into slices of the output arrays."""
    n = b - a
    dd = np.full(n, -1.0); gg = np.full(n, -1, np.int32); nn = None if nrm is None else np.zeros(3 * n)
    mujoco.mj_multiRay(m, d, org, np.ascontiguousarray(flat[3 * a:3 * b]), VISIBLE, 1, int(exclude_body), gg, dd, nn, n, float(cutoff))
    dist[a:b] = dd; gid[a:b] = gg
    if nrm is not None:
        nrm[a:b] = nn.reshape(n, 3)
