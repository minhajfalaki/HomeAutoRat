"""perception/mapmatch.py on synthetic scenes (no simulator, no house):

  - a corridor (floor and two walls, 20 m long): the alignment is weak along the corridor; the covariance there is inflated
    (sigma >= 0.9 m), the correction along it is dropped (the seed's value is kept), and the offset across it is recovered;
  - a closed room: nothing weak, the 10 cm / 3 deg offset is recovered to within 1 cm and 0.2 deg;
  - a seed 0.5 m off in the room: refused (fitness, or an implausible correction), never accepted;
  - the PLY round trip.

    .venv/Scripts/python.exe tests/test_mapmatch.py       (or pytest)
"""
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.geometry import rot_z, log_so3  # noqa: E402
from perception.mapmatch import MapMatcher, MatchParams, ReferenceMap, read_ply, write_ply  # noqa: E402

# camera: optical axes (x right, y down, z forward) -> base (x forward, y left, z up), 0.8 m up, pitched 20 deg down
_p = math.radians(20)
R_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
R_PITCH = np.array([[math.cos(_p), 0, math.sin(_p)], [0, 1, 0], [-math.sin(_p), 0, math.cos(_p)]])
CAM = SimpleNamespace(R=R_PITCH @ R_CV, p=np.array([0.085, 0.0, 0.8]))
STEP = 0.02


def plane(origin, u, v, nu, nv, normal):
    a, b = np.meshgrid(np.arange(nu) * STEP, np.arange(nv) * STEP)
    P = origin + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    return P, np.tile(normal, (len(P), 1))


def corridor():
    ex, ey, ez = np.eye(3)
    parts = [plane(np.array([-10, -0.6, 0.0]), ex, ey, 1000, 60, ez),             # floor
             plane(np.array([-10, -0.6, 0.0]), ex, ez, 1000, 100, ey),            # right wall
             plane(np.array([-10, 0.6, 0.0]), ex, ez, 1000, 100, -ey)]            # left wall
    return np.vstack([p for p, _ in parts]), np.vstack([n for _, n in parts])


def room():
    ex, ey, ez = np.eye(3)
    L = 4.0; n = int(L / STEP)
    parts = [plane(np.array([-2, -2, 0.0]), ex, ey, n, n, ez),
             plane(np.array([-2, -2, 0.0]), ex, ez, n, 100, ey), plane(np.array([-2, 2, 0.0]), ex, ez, n, 100, -ey),
             plane(np.array([-2, -2, 0.0]), ey, ez, n, 100, ex), plane(np.array([2, -2, 0.0]), ey, ez, n, 100, -ex),
             plane(np.array([0.5, 0.8, 0.0]), ex, ez, 30, 40, ey)]                # a cupboard face (breaks the symmetry)
    return np.vstack([p for p, _ in parts]), np.vstack([n for _, n in parts])


def view(P, p_b, R_b, rng, noise=0.003):
    """The map points the camera sees from the base pose (0.3-3 m, inside the 87 x 58 deg FOV), in camera axes, with noise."""
    R_wc = R_b @ CAM.R; p_wc = R_b @ CAM.p + p_b
    q = (P - p_wc) @ R_wc
    z = q[:, 2]
    k = (z > 0.3) & (z < 3.0) & (np.abs(q[:, 0] / z) < math.tan(math.radians(43.5))) & (np.abs(q[:, 1] / z) < math.tan(math.radians(29)))
    q = q[k]
    return q + rng.normal(0, noise, q.shape)


def test_corridor_is_weak_along_and_inflated():
    rng = np.random.default_rng(0)
    P, N = corridor(); ref = ReferenceMap(P, N)
    mm = MapMatcher(ref, CAM, MatchParams())
    p_true = np.array([0.0, 0.1, 0.0]); R_true = rot_z(0.0)
    q = view(P, p_true, R_true, rng)
    q = mm_voxel(mm, q)
    seed_p = p_true + np.array([0.12, 0.04, 0.0]); seed_R = rot_z(math.radians(2.0)) @ R_true
    r = mm.match(0.0, q, seed_p, seed_R)
    assert r.ok, r.reason
    assert r.weak, "no weak direction found in a corridor"
    a = r.weak[0][:3] / np.linalg.norm(r.weak[0][:3])
    assert abs(a[0]) > 0.95, a                                        # weak along the corridor (x)
    assert math.sqrt(r.cov[0, 0]) >= 0.9                              # inflated along it
    assert math.sqrt(r.cov[1, 1]) < 0.05 and math.sqrt(r.cov[0, 0]) > 20 * math.sqrt(r.cov[1, 1])   # tight across it
    assert abs(r.p[0] - seed_p[0]) < 0.01                             # along: the seed kept, ICP's own value dropped
    assert abs(r.p[1] - p_true[1]) < 0.01                             # across: recovered
    assert abs(math.degrees(log_so3(R_true.T @ r.R)[2])) < 0.3        # heading: recovered from the walls


def test_room_recovers_offset():
    rng = np.random.default_rng(1)
    P, N = room(); ref = ReferenceMap(P, N)
    mm = MapMatcher(ref, CAM, MatchParams())
    p_true = np.array([-0.8, -0.3, 0.0]); R_true = rot_z(math.radians(30))
    q = mm_voxel(mm, view(P, p_true, R_true, rng))
    seed_p = p_true + np.array([0.10, -0.05, 0.0]); seed_R = rot_z(math.radians(3.0)) @ R_true
    r = mm.match(0.0, q, seed_p, seed_R)
    assert r.ok and not r.weak, (r.reason, r.eig)
    assert np.linalg.norm(r.p[:2] - p_true[:2]) < 0.01, r.p - p_true
    assert abs(math.degrees(log_so3(R_true.T @ r.R)[2])) < 0.2


def test_far_seed_is_refused():
    rng = np.random.default_rng(2)
    P, N = room(); ref = ReferenceMap(P, N)
    mm = MapMatcher(ref, CAM, MatchParams())
    p_true = np.array([-0.8, -0.3, 0.0]); R_true = rot_z(math.radians(30))
    q = mm_voxel(mm, view(P, p_true, R_true, rng))
    r = mm.match(0.0, q, p_true + np.array([0.5, 0.0, 0.0]), rot_z(math.radians(20)) @ R_true)
    assert not r.ok and r.reason in ("fitness", "implausible", "rmse"), r.reason


def test_made_up_points_behind_glass_do_not_fail_the_match():
    """5f, the balcony: one side of the room is glass, stereo puts made-up points in the open air behind it. Known glass: matched as before. Too little left in front: no evidence."""
    rng = np.random.default_rng(4); P, N = room(); far = P[:, 0] > 1.99; ref = ReferenceMap(P[~far], N[~far]); p_true = np.array([0.3, -0.3, 0.0]); R_true = rot_z(math.radians(20))
    glass = np.array([[[2, -9, -1], [2, 9, -1], [2, 9, 4]], [[2, -9, -1], [2, 9, 4], [2, -9, 4]]], float)
    air = np.stack([rng.uniform(2.15, 2.9, 60000), rng.uniform(-2, 3, 60000), rng.uniform(0, 1.5, 60000)], 1)
    q = np.vstack([mm_voxel(MapMatcher(ref, CAM, MatchParams()), view(P[~far], p_true, R_true, rng)), view(air, p_true, R_true, rng)[:9000]])
    out = []
    for g, k in ((None, {}), (glass, dict(glass_min_points=300)), (glass, dict(glass_min_points=10 ** 6))):
        mm = MapMatcher(ref, CAM, MatchParams(**k)); g is not None and mm.set_glass(g); out.append(mm.match(0.0, q, p_true + np.array([0.0, 0.05, 0.0]), R_true))
    assert not out[0].ok and out[0].reason != "few_points", out[0].reason
    assert out[1].ok and abs(out[1].p[1] - p_true[1]) < 0.01, (out[1].reason, out[1].p - p_true)
    assert out[2].reason == "few_points"


def test_a_door_leaf_that_fills_the_view_is_no_miss():
    """6e: the map has no doors. Beside a half-open one its leaf was half the picture and every match failed; known as a door it is left out of the count, and a wrong pose still fails."""
    rng = np.random.default_rng(6); P, N = room(); ref = ReferenceMap(P, N); p_true = np.array([0.3, -0.3, 0.0]); R_true = rot_z(math.radians(20)); q0 = mm_voxel(MapMatcher(ref, CAM, MatchParams()), view(P, p_true, R_true, rng)); n = len(q0)
    eye = R_true @ CAM.p + p_true; fw = R_true @ CAM.R @ np.array([0, 0, 1.0]); c = eye + 0.8 * fw; side = np.cross(fw, [0, 0, 1.0]); side /= np.linalg.norm(side); up = np.cross(side, fw)
    leaf = c + rng.uniform(-.4, .4, (n, 1)) * side + rng.uniform(-.4, .4, (n, 1)) * up; q = np.vstack([q0, ((leaf - p_true) @ R_true - CAM.p) @ CAM.R]); on = lambda X: np.abs((X - c) @ fw) < 0.05
    k = dict(glass_min_points=300); mm = MapMatcher(ref, CAM, MatchParams(**k)); r0 = mm.match(0.0, q, p_true, R_true); mm.set_moving(on); r1 = mm.match(0.0, q, p_true, R_true)
    assert not r0.ok and r0.reason == "fitness", (r0.reason, r0.fitness); assert r1.ok and r1.fitness > 0.85 and np.linalg.norm(r1.p - p_true) < 0.01 and np.allclose(r0.dp_raw, r1.dp_raw), (r1.reason, r1.fitness)
    far = mm.match(0.0, q, p_true + np.array([0.5, 0, 0]), rot_z(math.radians(20)) @ R_true); assert not far.ok, far.reason
    mm.set_moving(lambda X: np.ones(len(X), bool)); mm.k.glass_min_points = 10 ** 6; assert mm.match(0.0, q, p_true, R_true).reason == "few_points"


def test_ply_round_trip():
    P = np.random.default_rng(3).random((100, 3)).astype(np.float32); N = np.tile([0, 0, 1.0], (100, 1)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.ply"
        write_ply(f, P, N, comments=["test: 1"])
        P2, N2, c = read_ply(f)
    assert np.array_equal(P, P2) and np.array_equal(N, N2) and c == ["test: 1"]


def mm_voxel(mm, q):
    """The live cloud's voxel and outlier steps, on a cloud given directly (no depth image)."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).voxel_down_sample(mm.k.voxel)
    pc, _ = pc.remove_statistical_outlier(mm.k.outlier_nb, mm.k.outlier_std)
    return np.asarray(pc.points)


def test_fix_cov_inflation_follows_the_filters_certainty():
    """EstimatedPose.fix_cov: seq_inflate in full once the filter is as sure as one fix, near 1 while it is far less sure."""
    from types import SimpleNamespace
    from perception.estimate import EstimatedPose
    k = 10.0
    Cs = np.diag([0.02 ** 2] * 3 + [np.radians(0.3) ** 2] * 3)
    r = SimpleNamespace(cov_single=Cs, cov=k * Cs)
    def run(sig_p, sig_a):
        P = np.zeros((23, 23)); idx = [0, 1, 2, 6, 7, 8]
        P[np.ix_(idx, idx)] = np.diag([sig_p ** 2] * 3 + [np.radians(sig_a) ** 2] * 3)
        me = SimpleNamespace(f=SimpleNamespace(P=P), mm=SimpleNamespace(k=SimpleNamespace(seq_inflate=k)))
        return EstimatedPose.fix_cov(me, r), r.inflate
    c, inf = run(0.02, 0.3)                    # as sure as one fix: full inflation
    assert abs(inf - k) < 1e-9 and np.allclose(c, k * Cs)
    c, inf = run(0.15, 7.5)                    # after a start: near the single-fix covariance
    assert inf < 1.2 and np.allclose(c, Cs + (inf - 1) / (k - 1) * (k - 1) * Cs)
    c, inf = run(0.15, 0.3)                    # unsure in position only: still near 1 (the smallest ratio decides)
    assert inf < 1.2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"{name}: ok")
