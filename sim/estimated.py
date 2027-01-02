"""Navigation on the estimated pose, live in the simulator (SPEC_PERCEPTION 4f step 1): the sensor rig, the estimator and the
map matcher on one scene with a walker. House-agnostic.

    stack = EstimateStack(m, d, walker, offset, seed=0)     # after walker.reset(): the robot stands at its known start pose
    for each physics step:  walker.step(); stack.step()
    stack.pose(), stack.sigma(), stack.lost(), stack.tof_range()

The estimator is given the start pose once (the known spawn pose) and after that only sensor samples, in the order and as late
as their latencies deliver them. A map match is computed when its frame arrives (the simulation waits) and reaches the filter
`map_latency_s` of sim time later, one match at a time, as on the robot and as in tools/mapmatch_eval.py (decision 104).
Camera frames nothing reads (projector-on frames between two matches) are not rendered, to save time.

The truth is read here only to set the start pose; scoring is the caller's job.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import yaml

from perception.estimate import EstimatedPose, EstParams
from perception.geometry import quat_to_mat, yaw_of
from perception.mapmatch import MapMatcher, MatchParams, ReferenceMap
from perception.robot import RobotModel
from sensors.config import SensorConfig
from sensors.rig import SensorRig
from sensors.tof import zone_dirs
from sim.house import HOUSE
from sim.nav_bridge import fixed_glass

ROOT = Path(__file__).resolve().parent.parent
SCENE = HOUSE.sensors
_CACHE: dict = {}


def nav_config(path: str | Path = ROOT / "config" / "nav.yaml") -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def robot_model() -> RobotModel:
    """The estimator's robot model, loaded once per process. Windows: several processes opening the same mesh files at once
    sometimes get "error opening file"; the files are fine, so try again."""
    if "robot" not in _CACHE:
        for k in range(6):
            try:
                _CACHE["robot"] = RobotModel(); break
            except (ValueError, OSError):
                if k == 5:
                    raise
                time.sleep(0.5 + 0.5 * k)
    return _CACHE["robot"]


def reference_map(cfg: dict) -> ReferenceMap:
    e = cfg["estimator"]
    f = HOUSE.need(HOUSE.map); k = ("map", f, e["map_z_max_m"])         # by file: a process may work in more than one house
    if k not in _CACHE:
        _CACHE[k] = ReferenceMap.load(f, z_max=e["map_z_max_m"])
    return _CACHE[k]


def _nearest(tof) -> float:
    if tof is None:
        return math.inf
    r = tof.data[np.isfinite(tof.data)]
    return float(r.min()) if len(r) else math.inf


class TofOnly:
    """The forward ToF alone, for testing the safety stop on the true pose without the slow estimator (nav_eval --tof-stop)."""

    def __init__(self, m, d, seed: int = 0, nav_cfg: dict | None = None):
        self.m, self.d = m, d
        self.cfg = nav_cfg or nav_config(); self.sensor_cfg = SensorConfig()
        self.rig = SensorRig(m, self.sensor_cfg, seed=seed, camera=False, queue=True)
        self._name = "tof/" + self.cfg["tof_stop"]["mount"]
        self.rig.sensors = [s for s in self.rig.sensors if s.name == self._name]
        self._tof = None

    def step(self) -> list:
        taken = self.rig.step(self.m, self.d)
        for s in self.rig.queue.ready(float(self.d.time)):
            self._tof = s
        return taken

    def tof_range(self) -> float:
        return _nearest(self._tof)


class EstimateStack:
    def __init__(self, m, d, walker, offset, seed: int = 0, nav_cfg: dict | None = None, overrides: dict | None = None,
                 emitter: str | None = None, doors=None, obstacles=None):
        """doors, obstacles: the map's DoorLayer and ObstacleLayer (SceneNav.door_layer, .obstacles), kept up to date from the depth and ToF frames at the
        estimated pose. offset: the navigation centre in the base frame (sim.nav_bridge). overrides: config/sensors.yaml values for a robustness run, e.g. {"camera_imu.clock_offset_s": 0.005}. emitter: alternate | active | passive."""
        self.m, self.d, self.walker = m, d, walker
        self.cfg = nav_cfg or nav_config()
        e = self.cfg["estimator"]
        self.sensor_cfg = SensorConfig(overrides=overrides)
        emitter = emitter or e["emitter"]
        self.latency = e["map_latency_s"]
        ref = reference_map(self.cfg)
        robot = robot_model()
        self.rig = SensorRig(m, self.sensor_cfg, seed=seed, camera=True, mode=emitter, lockstep=True, queue=True,
                             frame_filter=self._wants_frame)
        self.matcher = MapMatcher(ref, robot.cam, MatchParams()); self.matcher.set_glass(fixed_glass(m))
        # matching is driven here (map_modes empty), so that its result can arrive late; VO stays inside the estimator
        self.map_modes = ("passive",) if emitter == "passive" else ("active",)
        p0 = d.qpos[walker.bq:walker.bq + 3].copy(); R0 = quat_to_mat(d.qpos[walker.bq + 3:walker.bq + 7].copy())
        self.est = EstimatedPose(robot, p0, yaw_of(R0), K=self.rig.cam.K.K(), offset=offset, R0=R0, cfg=self.sensor_cfg,
                                 matcher=self.matcher, params=EstParams(map_modes=()))
        self.doors, self.obstacles, self.robot = doors, obstacles, robot
        if doors is not None:
            doors.set_static(ref.P); self.matcher.set_moving(lambda P: doors.explains(P, 0.05))      # the map has no doors: what lies on one is no miss
        if obstacles is not None and not obstacles.ready:
            obstacles.set_static(ref.P if doors is None else np.concatenate([ref.P, doors.extra_static]))
        if doors is not None or obstacles is not None:
            self._tof_mount = {"tof/" + mt["name"]: robot.site(mt["name"]) for mt in self.sensor_cfg.section("tof")["mounts"]}
            self._tof_dirs = zone_dirs(self.sensor_cfg)
        self._t_door = -1e9           # stamp of the last frame given to the door and obstacle layers
        self._enc = None              # latest delivered encoder sample, to mask the robot out of its depth images
        self._pending = None          # (sim time due, MatchResult)
        self._t_map = -1e9            # stamp of the last frame matched
        self._asked = False           # a lit frame has been rendered and not yet delivered
        self._tof = None              # latest delivered forward ToF sample
        self._tof_name = "tof/" + self.cfg["tof_stop"]["mount"]
        self.wall = dict(match_s=0.0, feed_s=0.0, doors_s=0.0, obstacles_s=0.0)
        self.dead: tuple = ()         # sensor name prefixes the estimator no longer gets (fault tests: a dead camera)

    # ---- per physics step ------------------------------------------------------------------------------------------
    def step(self) -> list:
        """Call after every physics step. Returns the samples the sensors took at this step (for the viewer)."""
        d = self.d
        taken = self.rig.step(self.m, d)
        for s in self.rig.queue.ready(float(d.time)):
            if s.sensor == self._tof_name:
                self._tof = s
            if self.dead and s.sensor.startswith(self.dead):
                continue
            w0 = time.perf_counter()
            self.est.feed(s)
            self.wall["feed_s"] += time.perf_counter() - w0
            if s.sensor == "encoders":
                self._enc = s
            if s.sensor == "d435i":
                self._match(s); self._see_doors(s)
            elif (self.doors is not None or self.obstacles is not None) and self.est.f.started and s.sensor in self._tof_mount:
                self._see_tof(s)
        if self._pending is not None and d.time >= self._pending[0]:
            r = self._pending[1]; self._pending = None
            self.est.map_apply(r)
        return taken

    def _match_due(self, stamp: float) -> bool:
        return self._pending is None and stamp - self._t_map >= self.est.k.map_every_s - 1e-6

    def _wants_frame(self, t: float, lit: bool) -> bool:
        if not lit or self.map_modes == ("passive",):
            return True                                             # visual odometry uses every projector-off frame
        if not self._asked and self._match_due(t + self.rig.clock_offset):
            self._asked = True
            return True
        return self._door_due(t + self.rig.clock_offset) and (self.obstacles is not None or bool(self.doors.in_view(self.rig.cam.K.K(), (self.rig.cam.K.h, self.rig.cam.K.w),
                                                                                     *self._cam_pose(self.est.f.t))))

    # ---- doors (SPEC_CHANGING_HOME 5c) -----------------------------------------------------------------------------
    def _door_due(self, stamp: float) -> bool:
        layer = self.doors or self.obstacles
        return layer is not None and self.est.f.started and stamp - self._t_door >= layer.k.every_s - 1e-6

    def _cam_pose(self, stamp: float):
        """Estimated camera pose (camera -> world) at a frame's stamp."""
        p, R = self.est.pose_at(stamp); c = self.robot.cam
        return R @ c.R, p + R @ c.p

    def _see_doors(self, s) -> None:
        fr = s.data
        if fr.depth is None or fr.mode not in self.map_modes or not self._door_due(s.stamp):
            return
        self._t_door = s.stamp; w0 = time.perf_counter()
        own = None if self._enc is None else lambda P: self.robot.own_points(self.robot.encoder_names, self._enc.data[0], P)
        R, p = self._cam_pose(s.stamp); K = self.rig.cam.K.K()
        if self.doors is not None:
            self.doors.update(s.stamp, fr.depth, K, R, p, own=own)
        w1 = time.perf_counter(); self.wall["doors_s"] += w1 - w0
        if self.obstacles is not None:                            # after the doors: what they explain is no obstacle
            self.obstacles.update(s.stamp, fr.depth, K, R, p, own=None if own is None else lambda P: own((P - p) @ R))
            self.wall["obstacles_s"] += time.perf_counter() - w1

    def _see_tof(self, s) -> None:
        p, R = self.est.pose_at(s.stamp); mt = self._tof_mount[s.sensor]; o = p + R @ mt.p; D = self._tof_dirs @ (R @ mt.R).T; r = np.array(s.data.ravel(), float)
        if self.doors is not None:
            self.doors.update_tof(s.stamp, s.sensor, o, D, r)
        if self.obstacles is None or not self.obstacles.tof_due(s.stamp, s.sensor):
            return
        near = np.flatnonzero(np.isfinite(r) & (r < self.obstacles.k.tof_max))
        if len(near) and self._enc is not None:                   # zones that see the robot's own arms or legs say nothing
            Rc, pc = self._cam_pose(s.stamp)
            r[near[self.robot.own_points(self.robot.encoder_names, self._enc.data[0], (o + D[near] * r[near, None] - pc) @ Rc)]] = np.nan
        self.obstacles.update_tof(s.stamp, s.sensor, o, D, r)

    def _match(self, s) -> None:
        fr = s.data
        if fr.mode not in self.map_modes:
            return
        self._asked = False
        if not (self.est.f.started and fr.depth is not None and self._match_due(s.stamp)):
            return
        self._t_map = s.stamp
        w0 = time.perf_counter()
        r = self.est.map_cloud(s.stamp, self.matcher.live_cloud(fr.depth, self.rig.cam.K))
        self.wall["match_s"] += time.perf_counter() - w0
        if r is not None:
            self._pending = (float(self.d.time) + self.latency["wide" if r.wide else "seeded"], r)

    # ---- what navigation and its rules read ------------------------------------------------------------------------
    def pose(self) -> tuple[float, float, float]:
        return self.est.pose()

    def cov(self) -> np.ndarray:
        return self.est.cov()

    def sigma(self) -> float:
        """Position 1 sigma of the navigation centre: the larger axis of its x, y covariance, m."""
        return math.sqrt(max(float(np.linalg.eigvalsh(self.est.cov()[:2, :2]).max()), 0.0))

    def tilt(self) -> float:
        """Estimated tilt of the base from upright, deg."""
        return math.degrees(math.acos(min(1.0, max(-1.0, float(self.est.f.R[2, 2]))))) if self.est.f.started else 0.0

    def lost(self) -> bool:
        return self.est.status() == "lost"

    def vision_age(self) -> float:
        return self.est.vision_age()

    def tof_range(self) -> float:
        """Nearest valid zone of the latest forward ToF frame, m (inf: nothing, or no frame yet)."""
        return _nearest(self._tof)

    def close(self) -> None:
        if self.rig.cam is not None:
            self.rig.cam.renderer.close()
