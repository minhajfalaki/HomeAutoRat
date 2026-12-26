"""perception/ekf.py's absolute-pose input, pose_fix (SPEC_PERCEPTION 4d step 2, used by 4e's map matching), on a synthetic
robot standing still (identity IMU mount, exact gravity reading):

  - an on-time fix moves the state by the Kalman gain: position in world axes, orientation as R = R_hat exp(dth), dth in
    base axes (the same convention as the filter's error state), with a tilted and turned start attitude;
  - a late fix (0.5 s old) goes in at its own stamp and gives the same state as the same fix fed in stamp order;
  - a fix older than the 1 s history is rejected as 'late'; one before start as 'not_started';
  - the chi-square gate rejects a fix 2 m off;
  - a covariance inflated along one axis (a corridor's weak direction) leaves that axis alone.

    .venv/Scripts/python.exe tests/test_ekf_pose_fix.py       (or pytest)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.ekf import ErrorStateEKF, EKFParams, IP, ITH  # noqa: E402
from perception.geometry import GRAVITY, exp_so3, log_so3, rot_z  # noqa: E402

MOUNT = SimpleNamespace(R=np.eye(3), p=np.zeros(3))
R0 = rot_z(0.7) @ exp_so3([0.05, -0.03, 0.0])
P0 = np.array([1.0, 2.0, 0.6])
DT = 0.001


def make(**over):
    f = ErrorStateEKF(MOUNT, EKFParams(**over))
    f.start(0.0, P0, 0.0, R0=R0)
    return f


def stand(f, t0, t1):
    """IMU samples of a robot standing still at R0 (no noise), stamps t0 + DT ... t1."""
    fm = R0.T @ (-GRAVITY)
    for k in range(1, int(round((t1 - t0) / DT)) + 1):
        f.imu(t0 + k * DT, np.zeros(3), fm)


def fix_meas(dp=(0.03, -0.02, 0.01), dth=(0.0, 0.0, 0.02)):
    return P0 + np.array(dp), R0 @ exp_so3(dth)


def test_on_time_fix_moves_by_the_gain():
    f = make(); stand(f, 0.0, 0.2)
    P = f.P.copy(); p_hat, R_hat = f.p.copy(), f.R.copy()
    p, R = fix_meas()
    cov = np.diag([0.02 ** 2] * 3 + [math.radians(1) ** 2] * 3)
    f.pose_fix(0.2, p, R, cov)
    u = list(f.log.values())[-1]
    assert u.source == "pose" and u.accepted and u.dof == 6, u
    # expected: the standard Kalman step on the error state with H = [I 0 0 ..; 0 0 I ..]
    H = np.zeros((6, P.shape[0])); H[:3, IP] = np.eye(3); H[3:, ITH] = np.eye(3)
    y = np.concatenate([p - p_hat, log_so3(R_hat.T @ R)])
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + cov)
    dx = K @ y
    assert np.allclose(f.p, p_hat + dx[IP], atol=1e-9)
    assert np.allclose(f.R, R_hat @ exp_so3(dx[ITH]), atol=1e-9)
    # and it moved towards the fix on every axis that had a residual (in base axes for the rotation; roll and pitch, with
    # none, still move a little through their correlation with position)
    e_after = np.concatenate([p - f.p, log_so3(f.R.T @ R)])
    k = np.abs(y) > 1e-6
    assert np.all(np.abs(e_after[k]) < np.abs(y[k])) and np.linalg.norm(e_after) < 0.8 * np.linalg.norm(y)
    # the covariance shrank on position and attitude
    assert np.all(np.diag(f.P)[:3] < np.diag(P)[:3]) and np.all(np.diag(f.P)[6:9] < np.diag(P)[6:9])


def test_late_fix_equals_in_order():
    cov = np.diag([0.02 ** 2] * 3 + [math.radians(1) ** 2] * 3)
    p, R = fix_meas()
    a = make(); stand(a, 0.0, 0.5); a.pose_fix(0.5, p, R, cov); stand(a, 0.5, 1.0)
    b = make(); stand(b, 0.0, 1.0); b.pose_fix(0.5, p, R, cov)          # arrives 0.5 s late
    assert b.n_rewinds == 1 and b.n_rerun > 400
    ub = [u for u in b.log.values() if u.source == "pose"][0]
    assert ub.accepted and abs(ub.t - 0.5) < 1e-12
    assert np.allclose(a.p, b.p, atol=1e-9) and np.allclose(a.R, b.R, atol=1e-9) and np.allclose(a.P, b.P, atol=1e-12)


def test_too_late_and_not_started():
    cov = np.diag([0.02 ** 2] * 3 + [math.radians(1) ** 2] * 3)
    p, R = fix_meas()
    f = make(); stand(f, 0.0, 2.0)
    p_before = f.p.copy()
    f.pose_fix(0.8, p, R, cov)                                             # 1.2 s old: outside the 1 s history
    u = list(f.log.values())[-1]
    assert u.source == "pose" and not u.accepted and u.reason == "late"
    assert np.allclose(f.p, p_before)
    g = ErrorStateEKF(MOUNT, EKFParams()); g.pose_fix(0.0, p, R, cov)
    assert list(g.log.values())[-1].reason == "not_started"


def test_gate_rejects_far_fix():
    f = make(); stand(f, 0.0, 0.2)
    p_before = f.p.copy()
    p, R = fix_meas(dp=(2.0, 0.0, 0.0))
    f.pose_fix(0.2, p, R, np.diag([0.02 ** 2] * 3 + [math.radians(1) ** 2] * 3))
    u = list(f.log.values())[-1]
    assert not u.accepted and u.reason == "chi2"
    assert np.allclose(f.p, p_before)


def test_inflated_axis_is_left_alone():
    """A fix whose covariance is inflated along one world direction (as 4e does along a corridor) corrects across it
    and leaves the position along it almost unchanged."""
    f = make(pos0=0.1); stand(f, 0.0, 0.2)
    p_hat = f.p.copy()
    a = np.array([math.cos(0.4), math.sin(0.4), 0.0])                     # the weak direction (along the corridor)
    b = np.array([-a[1], a[0], 0.0])
    Cp = 0.01 ** 2 * np.eye(3) + (10.0 ** 2 - 0.01 ** 2) * np.outer(a, a)
    cov = np.zeros((6, 6)); cov[:3, :3] = Cp; cov[3:, 3:] = np.eye(3) * math.radians(1) ** 2
    p = p_hat + 0.08 * a + 0.05 * b
    f.pose_fix(0.2, p, f.R.copy(), cov)
    d = f.p - p_hat
    assert abs(d @ a) < 0.001, d @ a                                       # along: < 1 mm of the 80 mm
    assert abs(d @ b - 0.05) < 0.002, d @ b                                # across: nearly all of the 50 mm


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"{name}: ok")
