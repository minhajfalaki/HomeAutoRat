"""MuJoCo scene + manifest -> the plain arrays nav/ works on. The only place navigation meets mujoco and yaml.

House-agnostic: everything comes from the compiled scene and from the house file (houses/<name>/house.yaml, sim/house.py).
  - Obstacles: every collision geom that is not part of the robot and not a plane (the floor), as an oriented box (its own
    box for boxes, its local bounding box otherwise). Static = welded to the world; movable = on a house joint.
  - Passage doors (decision 46): manifest parts with `passage: true` whose joint is in the scene.
  - Movable parts are drawn where the door layer (perception/doors.py) believes they are, never where the simulator has them. Their shapes
    and hinges come from the compiled model (the house model); d's joint values are read only for contacts, i.e. scoring (SPEC 5c).
  - Tight passages (decision 61): the boxes of the house package's tight_passages.yaml, zones like the doorways'.
  - Floor: planes, and static shapes whose top is below the obstacle band. Where there is neither there is a drop; stairs and unguarded edges come from
    the house data besides (nav/ground.py, SPEC_HOUSE_STANDARD 6c).
  - Robot: found as the free-joint body tree. Arm geoms are the robot's collision geoms on branches of that tree that do not
    lead to a foot (the walker's foot geoms). Its footprint is measured standing in the default joint pose.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from nav.follower import FollowerParams
from nav.costmap import distance_field
from nav.grid import Boxes, convex_hull, rasterise_boxes
from nav.ground import Marks
from nav.navigator import NavParams
from nav.navmap import MapConfig, NavMap, RobotFootprint
from nav.pose import GroundTruthPose
from nav.recovery import Recovery, RecoveryParams, Sight
from nav.zones import PassageDoor, TightPassage
from perception.doors import DoorLayer, DoorModel
from perception.obstacles import ObstacleLayer
from sim.house import HOUSE, House
from sim.scene import initial_state

ROOT = Path(__file__).resolve().parent.parent
LIMITS = ROOT / "config" / "robot_limits.yaml"
STAND_S = 1.5                    # idle time before the standing footprint is measured


def house_data(h: House = HOUSE) -> dict:
    """house.yaml, with where this robot's arms may touch (tight_passages.yaml, about the robot and so not in the house file) as `nav_tight_passages`."""
    y = yaml.safe_load(open(h.need(h.yaml), encoding="utf-8"))
    if h.tight.exists():
        y["nav_tight_passages"] = yaml.safe_load(open(h.tight, encoding="utf-8"))
    return y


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
    return Boxes(centre.copy(), R.copy(), half.copy(), {i: outline(m, d, int(k)) for i, k in enumerate(g) if m.geom_type[k] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH) and (m.geom_contype[k] or m.geom_conaffinity[k])})


def outline(m: mujoco.MjModel, d: mujoco.MjData, g: int, n: int = 24) -> np.ndarray:
    """A round or convex collision geom seen from above. Round ones as a polygon that has the circle inside it."""
    R = d.geom_xmat[g].reshape(3, 3)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]; loc = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    else:
        r, h = m.geom_size[g][:2]; a = 2 * np.pi * np.arange(n) / n; r = r / np.cos(np.pi / n); loc = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] for z in (-h, h)])
    return convex_hull((d.geom_xpos[g] + loc @ R.T)[:, :2])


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


def floor_pieces(m: mujoco.MjModel, d: mujoco.MjData, geoms, z_max: float) -> list[tuple[np.ndarray, float]]:
    """[(convex outline, height of its top)] of the geoms one can walk on: not above z_max. Convex pieces have their own outline here, not that of their bounding box:
    a box would hide the slanting edge of a hole."""
    out = []
    for g in geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            b = geom_boxes(m, d, [g]); top = float(b.z_range()[1][0]); P = lambda: b.footprints()[0]
        else:
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else geom_points(m, d, g)
            top = float(V[:, 2].max()); P = lambda: convex_hull(V[:, :2])
        if top <= z_max:
            out.append((P(), top))
    return out


def house_marks(house: dict, step: float) -> Marks:
    """Stairs and unguarded edges on the storey the robot starts on, from a house file (docs/house/STANDARD.md, sections 3 and 4). A landing level with that storey is floor."""
    st = {s["name"]: s for s in house.get("storeys") or []}.get((house.get("start") or {}).get("storey"))
    if st is None:                                          # a manifest from before the standard: it lists none
        return Marks()
    z, n = st["floor_z"], st["name"]
    return Marks([f["outline"] for f in house.get("stairs") or [] if n in (f["from"], f["to"])] + [q["outline"] for q in house.get("landings") or [] if step < abs(q["z"] - z) < 2.0],
                 [e["line"] for e in house.get("drops") or [] if e["storey"] == n and e["guard"] == "none"])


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


def model_pose(m: mujoco.MjModel) -> mujoco.MjData:
    """The house as the model describes it, every movable part closed (qpos0): a private copy, nothing from the running simulation."""
    d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    return d


def passage_doors(m: mujoco.MjModel, manifest: dict, band) -> list[PassageDoor]:
    d = model_pose(m); out = []
    for p in manifest.get("parts", []):
        if not p.get("passage") or p.get("kind") not in ("hinge", "slide"):
            continue
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p["name"])
        if j < 0:
            continue
        b = int(m.jnt_bodyid[j])
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        bx = geom_boxes(m, d, gs)
        polys = bx.footprints(bx.in_band(*band))
        if not polys:                                           # a door of another storey: nothing of it at the robot's height
            continue
        anchor = d.xanchor[j][:2].copy(); ax = d.xaxis[j].copy()
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            sign = float(np.sign(ax[2])) or 1.0
            door = PassageDoor(p["name"], "hinge", anchor, np.array([sign]), tuple(m.jnt_range[j]), polys)
        else:
            u = ax[:2] / max(np.linalg.norm(ax[:2]), 1e-12)
            door = PassageDoor(p["name"], "slide", anchor, u, tuple(m.jnt_range[j]), polys)
        out.append(door)
    return out


def _opaque(m: mujoco.MjModel, g: int) -> bool:
    return (m.mat_rgba[m.geom_matid[g]][3] if m.geom_matid[g] >= 0 else m.geom_rgba[g][3]) >= 0.5


def _face(m: mujoco.MjModel, g: int) -> float:
    """m2 of the widest side of a geom. A frame or grating fills only part of its bounding box: then what it really covers."""
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]; box = float(np.prod(np.sort(h)[1:]))
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or box <= 0:
        return box
    k = m.geom_dataid[g]; ax = np.sort(np.argsort(h)[1:]); n = 200; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    uv = np.round(((V[:, ax] - c[ax]) / h[ax] + 1) / 2 * (n - 1)).astype(np.int32); img = np.zeros((n, n), np.uint8)
    for f in m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]:
        cv2.fillConvexPoly(img, uv[f], 1)
    full = float(img.mean()); return box * full if full < 0.5 else box


def door_models(m: mujoco.MjModel, joints, passages: set[str], reach: np.ndarray, spec, band) -> list[DoorModel]:
    """The door layer's models, one per house joint. Fitted: the visible, opaque geoms with at least half the face area of the largest one
    (the leaf without its handle; on a glass slider the handle, all the camera sees of it). Tracked: the passage doors, and any other hinged
    door whose swing, inside the robot's height band, covers floor its centre can reach (`reach`, a mask on `spec`)."""
    d = model_pose(m); init = initial_state(m); out = []
    for j in joints:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j); b = int(m.jnt_bodyid[j]); adr = int(m.jnt_qposadr[j])
        hinge = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        mine = [g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == b]
        solid = [g for g in mine if m.geom_contype[g] or m.geom_conaffinity[g]]
        see = [g for g in mine if g not in solid and _opaque(m, g)] or solid
        face = {g: _face(m, g) if name in passages else float(np.prod(np.sort(m.geom_aabb[g][3:])[1:])) for g in see}      # glass cupboard fronts stay as they were tested in Phase 5
        see = [g for g in see if face[g] >= 0.5 * max(face.values())]
        bx = geom_boxes(m, d, see); wb = geom_boxes(m, d, mine); pane = None
        glass = [g for g in mine if g not in solid and not _opaque(m, g)]          # a see-through leaf: larger than what is opaque of the door
        if glass and max(np.prod(np.sort(m.geom_aabb[g][3:])[1:]) for g in glass) > 4 * max(face.values()):
            gb = geom_boxes(m, d, glass); pane = (gb.centre, gb.rot, np.maximum(gb.half, 0.002))
        mdl = DoorModel(name, "hinge" if hinge else "slide", d.xanchor[j].copy(), d.xaxis[j].copy(), tuple(m.jnt_range[j]), bx.centre, bx.rot,
                        bx.half, pane=pane, whole=(wb.centre, wb.rot, wb.half), q_init=init.get(adr, 0.0), tracked=name in passages)
        if hinge and not mdl.tracked:
            occ = np.zeros(spec.shape, bool); sb = geom_boxes(m, d, solid)
            for q in np.linspace(*mdl.q_range, 13):
                R, t = mdl.pose(q)
                rasterise_boxes(spec, Boxes(sb.centre @ R.T + t, R @ sb.rot, sb.half), *band, out=occ)
            mdl.tracked = bool((occ & reach).any())
        out.append(mdl)
    return out


def fixed_part_points(m: mujoco.MjModel, step: float = 0.02) -> np.ndarray:
    """Points on the visible surfaces that never move but that the reference map leaves out (tools/build_reference_map.py): glass, and parts with a
    body of their own but no joint. The door layer gets them here: what they explain is not a door."""
    d = model_pose(m); out = [np.zeros((0, 3))]; rng = np.random.default_rng(0)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if m.body_weldid[b] != 0 or m.geom_contype[g] or m.geom_conaffinity[g] or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or (b == 0 and _opaque(m, g)):
            continue
        k = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        T = V[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]].astype(float)                # (F, 3, 3)
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
        if not area.sum() > 0:
            continue
        n = int(4 * area.sum() / step ** 2) + 1; f = rng.choice(len(T), n, p=area / area.sum()); u = np.sqrt(rng.random((n, 1))); v = rng.random((n, 1))
        P = (1 - u) * T[f, 0] + u * (1 - v) * T[f, 1] + u * v * T[f, 2]
        out.append(d.geom_xpos[g] + P @ d.geom_xmat[g].reshape(3, 3).T)
    P = np.concatenate(out)
    return P[np.unique(np.floor(P / step).astype(int), axis=0, return_index=True)[1]]


def fixed_glass(m: mujoco.MjModel) -> np.ndarray:
    """(n, 3, 3): world triangles of the see-through surfaces of the house model that never move (panes, railings), for the map matcher."""
    d = model_pose(m); out = [np.zeros((0, 3, 3))]
    for g in range(m.ngeom):
        if m.geom_group[g] != 1 or m.body_weldid[m.geom_bodyid[g]] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or _opaque(m, g):
            continue
        k = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        out.append(V[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]])
    return np.concatenate(out)


def largest_region(free: np.ndarray) -> np.ndarray:
    """The largest 4-connected region of a mask that does not touch the grid's border (indoors)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    inner = [i for i in range(1, n) if i not in edge]
    return lab == max(inner, key=lambda i: stats[i, cv2.CC_STAT_AREA]) if inner else free


class SceneNav:
    """Everything the navigator needs from one MuJoCo scene with a walker in it."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, walker, manifest: str | Path | dict | None = None,
                 cfg: MapConfig = MapConfig(), new_bodies=(), loose_bodies=()):
        """manifest: the house data, or a file with it; None: the house of sim/house.py. new_bodies: names of bodies that are not part of the house (test obstacles). They are left out of the navigation map
        and never count as floor; contacts with them are never allowed. For scoring: navigation is not told about them."""
        # loose_bodies: names of bodies that are furniture of the house, cut free so that a test can move them (tools/scenario_world.py); what the house file lists as furniture or objects counts too. The house model has them where they
        # stand in the scene file: they are static on the map, wherever the simulation puts them.
        self.m, self.d, self.walker = m, d, walker
        man = house_data() if manifest is None else manifest if isinstance(manifest, dict) else yaml.safe_load(open(manifest, encoding="utf-8"))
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
        loose = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in (*loose_bodies, *(q["name"] for k in ("furniture", "objects") for q in man.get(k) or []))} - {-1}; fixed = lambda g: m.body_weldid[m.geom_bodyid[g]] == 0 or int(m.geom_bodyid[g]) in loose
        self.static_geoms = [g for g in coll if fixed(g)]
        self.movable_geoms = [g for g in coll if not fixed(g)]
        band = (cfg.band_lo, self.robot.footprint.height + cfg.band_above_robot)
        self.doors = passage_doors(m, man, band)
        self._belief = model_pose(m)          # the house drawn at the door layer's values, for the map; never the simulation's data
        static = geom_boxes(m, self._belief, self.static_geoms); planes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and (m.geom_contype[g] or m.geom_conaffinity[g])]
        fp = self.robot.footprint; fp.step = float(yaml.safe_load(open(LIMITS, encoding="utf-8"))["step_m"])
        self.passages = [TightPassage(t["name"], tuple(t["bbox"])) for t in (man.get("nav_tight_passages") or {}).get("regions", [])]
        self.map = NavMap(static, self._movable, self.doors, fp, cfg, passages=self.passages, plane=max((float(self._belief.geom_xpos[g][2]) for g in planes), default=None),
                          floor=floor_pieces(m, self._belief, self.static_geoms, cfg.band_lo), marks=house_marks(man, fp.step))
        far = distance_field(self.map.static_occ, cfg.res, self.map.robot.r_zone + cfg.res) >= self.map.robot.r_zone
        self.door_layer = DoorLayer(door_models(m, self.house_joints, {p.name for p in self.doors}, largest_region(far), self.map.spec, band))
        self.door_layer.extra_static = fixed_part_points(m)
        # what stands in the house that its model does not have; fed by sim/estimated.py, planned around since SPEC_CHANGING_HOME 5e
        self.obstacles = ObstacleLayer(self.map.spec, self.map.floor_h, self.map.band[1], self.door_layer)
        self.map.set_obstacles(self.obstacles.solid)
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.house_joints]
        self.pose = GroundTruthPose(d.qpos, walker.bq, self.robot.centre_offset)
        # walkable floor = what the grid leaves out: planes, and static boxes whose top is below the band (raised wet-room floors, sills)
        top = static.z_range()[1]
        self.floor_geoms = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE} | \
                           {g for g, t in zip(self.static_geoms, top) if t <= cfg.band_lo}

    def recovery(self, nav, stack) -> Recovery:
        """The recovery for a navigator on the estimate (stack: sim.estimated.EstimateStack), with this robot's footprint."""
        o, dl = self.obstacles, self.door_layer; f = self.robot.detail["full"]
        see = Sight(marks=o.occupied, changes=lambda: o.changes, change_cells=lambda: o.cid, part_cells=self.part_cells, door_q=lambda k: dl.q_map()[k] if k not in dl.watch else dl.state(k).q,
                    watch=lambda s: setattr(dl, "watch", set(s)), forget=o.forget, front=stack.tof_range, tilt=stack.tilt)
        return Recovery(nav, see, RecoveryParams(half_long=f["half_long"] + 0.01, half_lat=f["half_lat"] + 0.01, radius=f["radius"] + 0.012))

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

    def _movable(self, suppose: dict | None = None):
        """Movable parts at the door layer's values (not the simulator's), or at those of `suppose` where it names them."""
        now = {**self.door_layer.q_map(), **(suppose or {})}; q = np.array([now[n] for n in self.joint_names])
        self._belief.qpos[self.q_adr] = self.m.qpos0[self.q_adr] + q
        mujoco.mj_kinematics(self.m, self._belief)
        return q, self.q_hinge, geom_boxes(self.m, self._belief, self.movable_geoms)

    def part_cells(self) -> dict[str, np.ndarray]:
        """{part: cells its collision shape covers in the robot's height band, where the door layer believes it is}."""
        self._movable(); out = {}
        for j, n in zip(self.house_joints, self.joint_names):
            b = int(self.m.jnt_bodyid[j]); g = [k for k in self.movable_geoms if self.m.body_weldid[self.m.geom_bodyid[k]] == b]
            out[n] = rasterise_boxes(self.map.spec, geom_boxes(self.m, self._belief, g), *self.map.band)
        return out

    def new_start(self, doors: dict | None = None) -> None:
        """The scene was reset: the door layer starts again from the house model's states, or from `doors` where a test states them. Seen changes are
        forgotten."""
        self.door_layer.reset(); self.obstacles.reset()
        for n, v in (doors or {}).items():
            self.door_layer.tell(n, v)

    def walk(self, vx: float, vy: float, wz: float) -> None:
        self.walker.walk(vx, vy, wz)

    def fallen(self) -> bool:
        return bool(self.walker.fallen)

    def base_pose_for(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """Base (free-joint) xy that puts the navigation centre at (x, y) with heading yaw."""
        c, s = np.cos(yaw), np.sin(yaw); o = self.robot.centre_offset
        return x - (c * o[0] - s * o[1]), y - (s * o[0] + c * o[1])
