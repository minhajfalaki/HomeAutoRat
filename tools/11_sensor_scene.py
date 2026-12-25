"""Step 11: the robot with its Phase 4 sensors, and the sensor scene (SPEC_PERCEPTION 4b).

    .venv/Scripts/python.exe tools/11_sensor_scene.py

Writes
  model/bhl_sensors.xml          the upstream robot (model/bhl/berkeley_humanoid_lite.xml, CC BY-SA 4.0, itself unmodified),
                                 edited with MjSpec: sensor bodies, cameras, sites, MuJoCo sensors and the parts' masses;
  model/scene_bhl_sensors.xml    the visual + collision apartment (apartment_cam.xml, decision 67) with that robot, the
                                 policy's timestep and the movable-part contact excludes of tools/09_robot_scene.py;
  model/scene_bhl_sensors_nav.xml  the same with the collision-only apartment.xml, for physics tests with the sensor masses;
  model/scene_bhl_sensors_flat.xml the upstream flat floor with that robot, for the Phase 1 walk test.
Every mount, size and mass comes from config/sensors.yaml. A mass marked `pending` is left at zero and listed on stdout.

Added to the robot (names are what sensors/ looks for):
  body d435i (on base): a visual box, the camera's mass; cameras ir_left / ir_right (the IR pair, baseline apart, looking along
    the body's +x) and colour; site cam_imu with gyro cam_gyro and accelerometer cam_acc (the BMI055).
  bodies tof_front / tof_left / tof_right (on base): site <name> looking along its +x.
  sites foot_<l|r>_<heel|toe> (on the ankle_roll bodies): the two halves of each sole box, a little deeper than the box;
    touch sensors of the same names.
The torso IMU is the upstream site imu with imu_gyro / imu_acc (ICM-42688-P); encoders read the upstream jointpos sensors.
GENERATED: do not edit the two XML files by hand.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "model"
CFG = yaml.safe_load(open(ROOT / "config/sensors.yaml", encoding="utf-8"))
UP = M / "bhl/berkeley_humanoid_lite.xml"
POLICY = ROOT / "third_party/Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml"


def quat_ypr(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Yaw about z, then pitch about the new y (positive pitch = nose down)."""
    qy = np.zeros(4); mujoco.mju_axisAngle2Quat(qy, np.array([0.0, 0.0, 1.0]), math.radians(yaw_deg))
    qp = np.zeros(4); mujoco.mju_axisAngle2Quat(qp, np.array([0.0, 1.0, 0.0]), math.radians(pitch_deg))
    q = np.zeros(4); mujoco.mju_mulQuat(q, qy, qp)
    return q


# camera frame in the sensor body: MuJoCo cameras look along their -z with +y up; the body looks along +x with +z up
_R = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # columns: camera x, y, z in body coordinates
CAM_QUAT = np.zeros(4); mujoco.mju_mat2Quat(CAM_QUAT, _R.flatten())


def val(entry, pending: list, what: str):
    if isinstance(entry, dict):
        if entry.get("pending"):
            pending.append(what)
        return entry.get("value")
    return entry


def main():
    pend: list[str] = []
    s = mujoco.MjSpec.from_file(str(UP))
    base = s.body("base")

    # --- D435i ---------------------------------------------------------------------------------------------------
    c = CFG["d435i"]; mnt = c["mount"]
    cam = base.add_body(name="d435i", pos=mnt["pos"], quat=quat_ypr(0, mnt["pitch_deg"]))
    mass = val(c["mass_kg"], pend, "d435i.mass_kg") or 0.0
    size = np.array(val(c["size_m"], pend, "d435i.size_m"))
    half = np.array([size[1], size[0], size[2]]) / 2               # 90 mm across (body y), 25 mm deep (x), 25 mm high
    # the mass sits on the part's box geom (a uniform box of the real size): MjSpec.to_xml drops a body's explicit inertial
    cam.add_geom(name="d435i_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, contype=0, conaffinity=0, group=2,
                 mass=mass, rgba=[0.15, 0.15, 0.17, 1.0])
    W, H = val(c["resolution"], pend, "d435i.resolution")
    vfov = val(c["depth_fov_deg"], pend, "d435i.depth_fov_deg")[1]
    b = val(c["baseline_m"], pend, "d435i.baseline_m")
    for name, y in (("ir_left", b / 2), ("ir_right", -b / 2)):
        cam.add_camera(name=name, pos=[half[0], y, 0.0], quat=CAM_QUAT, fovy=vfov, resolution=[W, H])
    col = c["colour"]
    cam.add_camera(name="colour", pos=[half[0], -b / 2 - 0.015, 0.0], quat=CAM_QUAT, fovy=vfov, resolution=col["resolution"])
    ci = CFG["camera_imu"]
    cam.add_site(name="cam_imu", pos=ci["mount"]["pos"], size=[0.004, 0, 0], group=3)
    s.add_sensor(name="cam_gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="cam_imu")
    s.add_sensor(name="cam_acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="cam_imu")

    # --- ToF -------------------------------------------------------------------------------------------------------
    t = CFG["tof"]
    tof_mass = val(t["mass_kg"], pend, "tof.mass_kg") or 0.0
    tsize = np.array(val(t["size_m"], pend, "tof.size_m")) / 2
    for mt in t["mounts"]:
        tb = base.add_body(name=mt["name"], pos=mt["pos"], quat=quat_ypr(mt["yaw_deg"], mt["pitch_deg"]))
        tb.add_geom(name=mt["name"] + "_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[tsize[2], tsize[0], tsize[1]], contype=0,
                    conaffinity=0, group=2, mass=tof_mass, rgba=[0.1, 0.1, 0.1, 1.0])
        tb.add_site(name=mt["name"], size=[0.003, 0, 0], group=3)

    # --- foot contact ----------------------------------------------------------------------------------------------
    m0 = mujoco.MjModel.from_xml_path(str(UP))
    d0 = mujoco.MjData(m0); mujoco.mj_kinematics(m0, d0)            # rest pose: the robot faces world +x, feet flat
    for side, body in (("l", "leg_left_ankle_roll"), ("r", "leg_right_ankle_roll")):
        bid = m0.body(body).id
        g = next(g for g in range(m0.ngeom) if m0.geom_bodyid[g] == bid and m0.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                 and (m0.geom_contype[g] or m0.geom_conaffinity[g]))
        gp, gq, gs = m0.geom_pos[g], m0.geom_quat[g], m0.geom_size[g]
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, gq); Rg = Rg.reshape(3, 3)
        # the sole box axis that points along the foot: compared with the robot's forward direction in the WORLD (rest
        # pose). In the ankle body's own frame, which is rotated 90 deg, this picked the sole's width (decision 94).
        Rw = d0.geom_xmat[g].reshape(3, 3)
        fwd = int(np.argmax(np.abs(Rw.T @ np.array([1.0, 0.0, 0.0]))))
        up = int(np.argmax(np.abs(Rw.T @ np.array([0.0, 0.0, 1.0]))))
        for part, sg in (("heel", -1.0), ("toe", 1.0)):
            off = np.zeros(3); off[fwd] = sg * np.sign(Rw[0, fwd]) * gs[fwd] / 2          # heel behind, toe ahead
            sz = gs + 0.004; sz[fwd] = gs[fwd] / 2; sz[up] = gs[up] + 0.008   # 4 mm wider, 8 mm deeper than the sole box
            sname = f"foot_{side}_{part}"
            s.body(body).add_site(name=sname, type=mujoco.mjtGeom.mjGEOM_BOX, pos=gp + Rg @ off, quat=gq, size=sz, group=3,
                                  rgba=[1, 0.5, 0, 0.3])
            s.add_sensor(name=sname, type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=sname)

    s.compile()                                                  # resolves meshes relative to the upstream file
    xml = s.to_xml()
    assert xml.count('meshdir="assets"') == 1, "upstream compiler meshdir changed"
    xml = xml.replace('meshdir="assets"', 'meshdir="bhl/assets"')    # the written file sits in model/, the meshes in model/bhl/assets
    (M / "bhl_sensors.xml").write_text(xml, encoding="utf-8")

    # --- scene -----------------------------------------------------------------------------------------------------
    apt = mujoco.MjModel.from_xml_path(str(M / "apartment.xml"))
    d = mujoco.MjData(apt); mujoco.mj_forward(apt, d)
    spawn = d.site_xpos[mujoco.mj_name2id(apt, mujoco.mjtObj.mjOBJ_SITE, "robot_spawn")]
    parts = [mujoco.mj_id2name(apt, mujoco.mjtObj.mjOBJ_BODY, k) for k in range(1, apt.nbody)]
    dt = float(yaml.safe_load(open(POLICY))["physics_dt"])
    f = lambda v: ("%.4f" % v).rstrip("0").rstrip(".") if v != 0 else "0"
    L = ['<mujoco model="bhl_apartment_sensors">',
         '  <!-- GENERATED by tools/11_sensor_scene.py. Do not edit by hand. Robot: Berkeley Humanoid Lite, CC BY-SA 4.0, see model/bhl/ATTRIBUTION.md;',
         '       sensors: config/sensors.yaml -->',
         '  <include file="apartment_cam.xml"/>',
         f'  <option timestep="{dt:g}" integrator="Euler"/>',
         '  <visual><global offwidth="1280" offheight="800"/></visual>',
         '  <asset><model name="bhl" file="bhl_sensors.xml"/></asset>',
         '  <worldbody>',
         f'    <frame name="robot_root" pos="{f(spawn[0])} {f(spawn[1])} {f(spawn[2])}"><attach model="bhl" body="base" prefix=""/></frame>',
         '  </worldbody>', '  <contact>']
    L += [f'    <exclude body1="world" body2="{n}"/>' for n in parts]
    L += ['  </contact>', '</mujoco>']
    (M / "scene_bhl_sensors.xml").write_text("\n".join(L) + "\n", encoding="utf-8")
    # the same robot in the collision-only apartment: physics tests with the sensor masses (walk test, nav_eval), no textures
    Ln = [x.replace("apartment_cam.xml", "apartment.xml").replace("bhl_apartment_sensors", "bhl_apartment_sensors_nav")
          for x in L if "offwidth" not in x]
    (M / "scene_bhl_sensors_nav.xml").write_text("\n".join(Ln) + "\n", encoding="utf-8")
    # and on the upstream flat floor (bhl_scene.xml: plane + one light), for the Phase 1 60 s walk test with the sensor masses
    Lf = ['<mujoco model="bhl_sensors_flat">',
          '  <!-- GENERATED by tools/11_sensor_scene.py. The upstream bhl_scene.xml floor and light with model/bhl_sensors.xml. -->',
          f'  <option timestep="{dt:g}" integrator="Euler"/>',
          '  <asset><model name="bhl" file="bhl_sensors.xml"/></asset>',
          '  <worldbody>', '    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>',
          '    <geom name="floor" size="0 0 0.05" type="plane"/>',
          '    <frame name="robot_root"><attach model="bhl" body="base" prefix=""/></frame>', '  </worldbody>', '</mujoco>']
    (M / "scene_bhl_sensors_flat.xml").write_text("\n".join(Lf) + "\n", encoding="utf-8")
    mm = mujoco.MjModel.from_xml_path(str(M / "scene_bhl_sensors.xml"))
    root = [b for b in range(mm.nbody) if mm.body_parentid[b] == 0 and mm.body_jntnum[b] and mm.jnt_type[mm.body_jntadr[b]] == 0][0]
    print(f"wrote model/bhl_sensors.xml and model/scene_bhl_sensors.xml: robot mass {mm.body_subtreemass[root]:.3f} kg "
          f"(upstream {m0.body_subtreemass[0]:.3f}), {mm.ncam} cameras, {mm.nsensor} sensors")
    if pend:
        print("pending (datasheet; mass left at 0 where it is a mass):", ", ".join(pend))


if __name__ == "__main__":
    main()
