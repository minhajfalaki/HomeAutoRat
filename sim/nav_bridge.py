"""MuJoCo scene + manifest -> the plain arrays nav/ works on. The only place navigation meets mujoco and yaml.

House-agnostic: everything comes from the compiled scene and from model/articulations.yaml.
  - Obstacles: every collision geom that is not part of the robot and not a plane (the floor), as an oriented box (its own
    box for boxes, its local bounding box otherwise). Static = welded to the world; movable = on a house joint.
  - Passage doors (decision 46): manifest parts with `passage: true` whose joint is in the scene.
  - Tight passages (decision 61): the manifest's `nav_tight_passages` boxes, zones like the doorways'.
  - Robot: found as the free-joint body tree. Arm geoms are the robot's collision geoms on branches of that tree that do not
    lead to a foot (the walker's foot geoms). Its footprint is measured standing in the default joint pose.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import numpy as np
import yaml

from nav.follower import FollowerParams
from nav.grid import Boxes
from nav.navigator import NavParams
from nav.navmap import MapConfig, NavMap, RobotFootprint
from nav.pose import GroundTruthPose
from nav.zones import PassageDoor, TightPassage

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "model" / "articulations.yaml"
STAND_S = 1.5                    # idle time before the standing footprint is measured


def geom_boxes(m: mujoco.MjModel, d: mujoco.MjData, geoms) -> Boxes:
    g = np.asarray(list(geoms), int)
    if len(g) == 0:
        return Boxes.empty()
    R = d.geom_xmat[g].reshape(-1, 3, 3)
    aabb = m.geom_aabb[g]                        # local frame: centre (3), half sizes (3)
    is_box = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    half = np.where(is_box[:, None], m.geom_size[g], aabb[:, 3:])
    c_loc = np.where(is_box[:, None], 0.0, aabb[:, :3])
    centre = d.geom_xpos[g] + np.einsum("nij,nj->ni", R, c_loc)
    return Boxes(centre.copy(), R.copy(), half.copy())


def geom_points(m: mujoco.MjModel, d: mujoco.MjData, g: int, n: int = 24) -> np.ndarray:
    """Surface sample of a collision geom, world frame (boxes: corners, edge and face centres; round geoms: rings)."""
    R = d.geom_xmat[g].reshape(3, 3); s = m.geom_size[g]; t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        loc = np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T * s
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a)], 1)
        zs = (-s[1], 0.0, s[1]) if t == mujoco.mjtGeom.mjGEOM_CYLINDER else (-s[1] - s[0], -s[1], 0.0, s[1], s[1] + s[0])
        loc = np.concatenate([np.c_[ring, np.full(n, z)] for z in zs])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        loc = np.concatenate([np.c_[s[0] * np.cos(a), s[0] * np.sin(a), np.zeros(n)], [[0, 0, s[0]], [0, 0, -s[0]]]])
    else:
        a = m.geom_aabb[g]; loc = a[:3] + np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * a[3:]
    return d.geom_xpos[g] + loc @ R.T


@dataclasses.dataclass
class RobotGeometry:
    root: int
    geoms: set
    arm_geoms: set
    centre_offset: np.ndarray        # navigation centre in the base (free-joint) frame, xy
    footprint: RobotFootprint
    detail: dict


def robot_geometry(m: mujoco.MjModel, walker) -> RobotGeometry:
    root = int(m.body_rootid[walker.torso])
    geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g])}
    foot_bodies = {int(m.geom_bodyid[g]) for g in walker.feet}
    leg_bodies = set()
    for f in foot_bodies:                                    # the chains from the root to each foot
        b = f
        while b != root and b != 0:
            leg_bodies.add(b); b = int(m.body_parentid[b])
    arm = {g for g in geoms if m.geom_bodyid[g] != root and int(m.geom_bodyid[g]) not in leg_bodies}
    # standing as the policy stands: a scratch copy of the scene, the robot reset at its spawn and left STAND_S idle
    # (as tools/doorway_widths.py measures), then the collision surface expressed in the base frame
    d = mujoco.MjData(m)
    w2 = type(walker)(m, d, spawn_pos=walker.spawn_pos, spawn_yaw=walker.spawn_yaw, robot=walker.robot)
    w2.stop(); w2.run(STAND_S)
    Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, d.qpos[w2.bq + 3:w2.bq + 7]); Rb = Rb.reshape(3, 3)
    pb = d.qpos[w2.bq:w2.bq + 3].copy()
    pts = {g: (geom_points(m, d, g) - pb) @ Rb for g in geoms}             # base frame
    sole = min(float(pts[g][:, 2].min()) for g in geoms)
    P = np.concatenate(list(pts.values())); Pn = np.concatenate([pts[g] for g in geoms - arm])
    lo, hi = P[:, :2].min(0), P[:, :2].max(0); c = (lo + hi) / 2
    def halves(Q):
        q = Q[:, :2] - c
        return float(np.abs(q[:, 0]).max()), float(np.abs(q[:, 1]).max()), float(np.hypot(q[:, 0], q[:, 1]).max())
    fx, fy, fr = halves(P); nx, ny, nr = halves(Pn)
    height = float(P[:, 2].max() - sole)
    fp = RobotFootprint(half_full=max(fx, fy), half_noarm=max(nx, ny), height=height)
    detail = dict(centre_offset=c.round(4).tolist(), full=dict(half_long=round(fx, 4), half_lat=round(fy, 4), radius=round(fr, 4)),
                  noarm=dict(half_long=round(nx, 4), half_lat=round(ny, 4), radius=round(nr, 4)), height=round(height, 4),
                  arm_bodies=sorted({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in arm}))
    return RobotGeometry(root, geoms, arm, c, fp, detail)


def passage_doors(m: mujoco.MjModel, d: mujoco.MjData, manifest: dict, band) -> list[PassageDoor]:
    out = []
    for p in manifest.get("parts", []):
        if not p.get("passage") or p.get("kind") not in ("hinge", "slide"):
            continue
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p["name"])
        if j < 0:
            continue
        b = int(m.jnt_bodyid[j]); adr = int(m.jnt_qposadr[j])
        q = float(d.qpos[adr] - m.qpos0[adr])
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        bx = geom_boxes(m, d, gs)
        polys = bx.footprints(bx.in_band(*band))
        anchor = d.xanchor[j][:2].copy(); ax = d.xaxis[j].copy()
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            sign = float(np.sign(ax[2])) or 1.0
            door = PassageDoor(p["name"], "hinge", anchor, np.array([sign]), tuple(m.jnt_range[j]), [], q)
            a = -sign * q; cs, sn = np.cos(a), np.sin(a); R = np.array([[cs, -sn], [sn, cs]])
            door.leaf_closed = [(P - anchor) @ R.T + anchor for P in polys]
        else:
            u = ax[:2] / max(np.linalg.norm(ax[:2]), 1e-12)
            door = PassageDoor(p["name"], "slide", anchor, u, tuple(m.jnt_range[j]), [P - u * q for P in polys], q)
        out.append(door)
    return out


class SceneNav:
    """Everything the navigator needs from one MuJoCo scene with a walker in it."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, walker, manifest: str | Path | dict = DEFAULT_MANIFEST,
                 cfg: MapConfig = MapConfig(), new_bodies=()):
        """new_bodies: names of bodies that are not part of the house (test obstacles). They are left out of the navigation map
        and never count as floor; contacts with them are never allowed. For scoring: navigation is not told about them."""
        self.m, self.d, self.walker = m, d, walker
        man = manifest if isinstance(manifest, dict) else yaml.safe_load(open(manifest, encoding="utf-8"))
        self.robot = robot_geometry(m, walker)
        mujoco.mj_forward(m, d)
        # house joints (not the robot's) and the geoms that move with them
        self.house_joints = [j for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                             and m.body_rootid[m.jnt_bodyid[j]] != self.robot.root]
        self.q_adr = np.array([m.jnt_qposadr[j] for j in self.house_joints], int)
        self.q_hinge = np.array([m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self.house_joints], bool)
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                and m.body_rootid[m.geom_bodyid[g]] != self.robot.root]
        new = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in new_bodies}
        if -1 in new:
            raise ValueError(f"new_bodies not in the scene: {new_bodies}")
        self.new_geoms = {g for g in coll if int(m.geom_bodyid[g]) in new}
        coll = [g for g in coll if g not in self.new_geoms]
        self.static_geoms = [g for g in coll if m.body_weldid[m.geom_bodyid[g]] == 0]
        self.movable_geoms = [g for g in coll if m.body_weldid[m.geom_bodyid[g]] != 0]
        band = (cfg.band_lo, self.robot.footprint.height + cfg.band_above_robot)
        self.doors = passage_doors(m, d, man, band)
        static = geom_boxes(m, d, self.static_geoms)
        self.passages = [TightPassage(t["name"], tuple(t["bbox"])) for t in (man.get("nav_tight_passages") or {}).get("regions", [])]
        self.map = NavMap(static, self._movable, self.doors, self.robot.footprint, cfg, passages=self.passages)
        self.pose = GroundTruthPose(d.qpos, walker.bq, self.robot.centre_offset)
        # walkable floor = what the grid leaves out: planes, and static boxes whose top is below the band (raised wet-room floors, sills)
        top = static.z_range()[1]
        self.floor_geoms = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE} | \
                           {g for g, t in zip(self.static_geoms, top) if t <= cfg.band_lo}

    def nav_params(self) -> NavParams:
        """Navigator settings for this scene's robot: the defaults, with the speeds config/robot.yaml gives it."""
        return NavParams(follower=FollowerParams(**getattr(self.walker, "follower", {})))

    def contacts(self) -> list[tuple[str, str, bool, str | None, np.ndarray]]:
        """Robot contacts with anything that is not walkable floor, classified by decision 45: (robot body, other body,
        allowed, zone name or None, contact point). Allowed = an arm geom while the robot's centre is in a doorway zone or a tight
        passage (decision 61)."""
        m, d = self.m, self.d
        rob, arm, floor = self.robot.geoms, self.robot.arm_geoms, self.floor_geoms
        x, y, _ = self.pose.pose()
        zone = self.map.zone_at(x, y)
        zname = self.map.zone_info(zone).name if zone > 0 else None
        out = []
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in rob) == (g2 in rob):
                continue
            rg, og = (g1, g2) if g1 in rob else (g2, g1)
            if og in floor:
                continue
            ob = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_weldid[m.geom_bodyid[og]])) or "static"
            rb = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[rg]))
            allowed = rg in arm and zone > 0 and og not in self.new_geoms
            out.append((rb, ob, allowed, zname if allowed else None, np.array(c.pos[:2])))
        return out

    def _movable(self):
        q = self.d.qpos[self.q_adr] - self.m.qpos0[self.q_adr]
        return q.copy(), self.q_hinge, geom_boxes(self.m, self.d, self.movable_geoms)

    def walk(self, vx: float, vy: float, wz: float) -> None:
        self.walker.walk(vx, vy, wz)

    def fallen(self) -> bool:
        return bool(self.walker.fallen)

    def base_pose_for(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """Base (free-joint) xy that puts the navigation centre at (x, y) with heading yaw."""
        c, s = np.cos(yaw), np.sin(yaw); o = self.robot.centre_offset
        return x - (c * o[0] - s * o[1]), y - (s * o[0] + c * o[1])
