"""The robot's own geometry, from its MJCF (as a real robot reads its URDF): sensor mounts relative to the base, and forward
kinematics of the feet from joint angles. A private MjData with the base fixed at the origin; nothing here sees the simulated
robot's state.

Frames:
  base     the robot's floating base (x forward, y left, z up), the frame the true pose in the logs is given in;
  imu      the torso IMU site (`imu`, on imu_2);
  cam      the left IR imager in OpenCV convention (x right, y down, z forward), from MuJoCo's camera `ir_left`
           (MuJoCo cameras look along -z with y up);
  cam_imu  the camera IMU site (`cam_imu`).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MJCF = ROOT / "model/bhl_sensors.xml"
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])            # MuJoCo camera axes -> OpenCV camera axes
FEET = {"left": ("foot_l_heel", "foot_l_toe"), "right": ("foot_r_heel", "foot_r_toe")}


@dataclasses.dataclass
class Mount:
    R: np.ndarray        # rotation: vectors in this frame -> base frame
    p: np.ndarray        # origin in the base frame


class RobotModel:
    def __init__(self, mjcf: str | Path = DEFAULT_MJCF):
        self.m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.imu = self._site_mount("imu")
        self.cam_imu = self._site_mount("cam_imu")
        c = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "ir_left")
        Rb, pb = self._base()
        self.cam = Mount(Rb.T @ self.d.cam_xmat[c].reshape(3, 3) @ MJ_TO_CV, Rb.T @ (self.d.cam_xpos[c] - pb))
        # camera IMU axes -> camera (OpenCV) axes
        self.R_cam_camimu = self.cam.R.T @ self.cam_imu.R
        self.joint_qadr: dict[str, int] = {}
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                self.joint_qadr[mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)] = int(self.m.jnt_qposadr[j])
        # the encoders' order: the model's jointpos sensors, in sensor order (as sensors/encoders.py reads them)
        self.encoder_names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, int(self.m.sensor_objid[i]))
                              for i in range(self.m.nsensor) if self.m.sensor_type[i] == mujoco.mjtSensor.mjSENS_JOINTPOS]
        self.foot_sites = {f: [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ss] for f, ss in FEET.items()}
        # each foot's sole: the box collision geom(s) of the body that carries its contact sites
        self.sole_geoms = {}
        for f, ids in self.foot_sites.items():
            b = int(self.m.site_bodyid[ids[0]])
            self.sole_geoms[f] = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b
                                  and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                                  and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]

    def site(self, name: str) -> Mount:
        """A sensor site's mount on the base (sites on the base body: their pose does not depend on the joints)."""
        self.d.qpos[:] = self.m.qpos0; mujoco.mj_kinematics(self.m, self.d)
        return self._site_mount(name)

    def _base(self):
        return self.d.xmat[self.base].reshape(3, 3).copy(), self.d.xpos[self.base].copy()

    def _site_mount(self, name: str) -> Mount:
        s = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)
        if s < 0:
            raise KeyError(f"robot has no site {name}")
        Rb, pb = self._base()
        return Mount(Rb.T @ self.d.site_xmat[s].reshape(3, 3), Rb.T @ (self.d.site_xpos[s] - pb))

    def feet(self, names: list[str], pos: np.ndarray) -> dict[str, np.ndarray]:
        """Forward kinematics: {foot: (2, 3) heel and toe positions in the base frame} for joint angles `pos` (named by
        `names`, the encoder order)."""
        q = self.d.qpos
        q[:] = self.m.qpos0
        for n, v in zip(names, pos):
            a = self.joint_qadr.get(n)
            if a is not None:
                q[a] = v
        mujoco.mj_kinematics(self.m, self.d)
        Rb, pb = self._base()
        return {f: (self.d.site_xpos[ids] - pb) @ Rb for f, ids in self.foot_sites.items()}

    def own_points(self, names: list[str], pos: np.ndarray, P_cam: np.ndarray, margin: float = 0.04) -> np.ndarray:
        """Which points (n, 3; camera frame) lie on the robot itself: within `margin` of a collision geom's bounding box, at joint
        angles `pos` (as `feet`). For masking the robot out of its own depth images."""
        self.feet(names, pos)
        Rb, pb = self._base()
        P = (P_cam @ self.cam.R.T + self.cam.p) @ Rb.T + pb
        out = np.zeros(len(P), bool)
        for g in range(self.m.ngeom):
            if (self.m.geom_contype[g] or self.m.geom_conaffinity[g]) and self.m.geom_bodyid[g] != 0:
                a = self.m.geom_aabb[g]
                q = (P - self.d.geom_xpos[g]) @ self.d.geom_xmat[g].reshape(3, 3) - a[:3]
                out |= np.all(np.abs(q) <= a[3:] + margin, 1)
        return out

    def soles(self, names: list[str], pos: np.ndarray) -> dict[str, np.ndarray]:
        """Forward kinematics of the soles: {foot: (4k, 3) bottom-face corners of its sole box(es), base frame}."""
        self.feet(names, pos)
        Rb, pb = self._base()
        out = {}
        for f, gs in self.sole_geoms.items():
            pts = []
            for g in gs:
                sx, sy, sz = self.m.geom_size[g]; R = self.d.geom_xmat[g].reshape(3, 3)
                loc = np.array([[a * sx, b * sy, -sz] for a in (-1, 1) for b in (-1, 1)])
                pts.append(self.d.geom_xpos[g] + loc @ R.T)
            out[f] = (np.vstack(pts) - pb) @ Rb
        return out
