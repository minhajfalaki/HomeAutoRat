"""The navigation map: static occupancy rasterised once, movable parts re-rasterised from their current joint values, then
zone-aware inflation. Cost maps are cached by a hash of the quantised joint state (SPEC_NAV Phase 3 step 1), so a door
jittering by a fraction of a degree, or swinging back to a pose seen before, costs nothing.
"""
from __future__ import annotations

import dataclasses
import hashlib
from collections import OrderedDict
from typing import Callable

import numpy as np

from nav.costmap import CostMap, InflationParams, build_costmap
from nav.costmap import distance_field
from nav.grid import Boxes, GridSpec, floor_heights, rasterise_boxes
from nav.zones import PassageDoor, TightPassage, ZoneInfo, build_zones


@dataclasses.dataclass
class RobotFootprint:
    """Measured from the robot model, standing, about the navigation centre (sim/nav_bridge.py)."""
    half_full: float         # half the widest horizontal extent, arms included (spec "radius")
    half_noarm: float        # the same without the arm geoms (decision 45)
    height: float            # top of the collision geoms above the soles
    margin: float = 0.02       # outside doorway zones; the spec's 0.05 split the apartment at 0.72 m passages (decision 56)
    margin_zone: float = 0.05  # inside doorway zones (decision 45; not shrunk for the narrowest doorway)

    @property
    def r_full(self) -> float:
        return self.half_full + self.margin

    @property
    def r_zone(self) -> float:
        return self.half_noarm + self.margin_zone


@dataclasses.dataclass
class MapConfig:
    res: float = 0.025                     # 2.5 cm cells (decision 56; was 5 cm)
    band_lo: float = 0.05
    band_above_robot: float = 0.1
    gradient: float = 0.3
    cost_weight: float = 8.0               # extra cost per metre at the inner edge of the gradient (quadratic fall-off)
    arm_weight: float = 30.0               # extra cost per metre in a zone's arms-may-touch band (decision 48)
    centre_weight: float = 20.0            # narrow-passage centring cost at the inflation edge (SPEC_PERCEPTION 4a; 0 = off)
    q_quant_rad: float = np.radians(1.0)    # joint-state hash quantum, hinges
    q_quant_m: float = 0.01                 # slides
    step_min: float = 0.005                 # a walkable floor height change at least this big is a step (sill, raised floor)
    step_reach: float = 0.3                 # m around a step edge where the follower crosses at full speed (decision 58)
    cache: int = 16


class NavMap:
    def __init__(self, static: Boxes, movable: Callable[[], tuple[np.ndarray, np.ndarray, Boxes]], doors: list[PassageDoor],
                 robot: RobotFootprint, cfg: MapConfig = MapConfig(), passages: list[TightPassage] = ()):
        """movable() -> (joint values, joint is-hinge flags, boxes of every movable part at those values).
        passages: tight passages from the house data, zones like the doorways' (decision 61)."""
        self.cfg, self.robot, self.doors, self._movable = cfg, robot, doors, movable
        self.band = (cfg.band_lo, robot.height + cfg.band_above_robot)
        sel = static.in_band(*self.band)
        fp = static.footprints(sel)
        allp = np.vstack(fp) if fp else np.zeros((1, 2))
        self.spec = GridSpec.covering(*allp.min(0), *allp.max(0), cfg.res, pad=1.0)
        self.static_occ = rasterise_boxes(self.spec, static, *self.band)
        self.params = InflationParams(r_full=robot.r_full, r_zone=robot.r_zone, gradient=cfg.gradient,
                                      weight=cfg.cost_weight, arm_weight=cfg.arm_weight,
                                      centre_weight=cfg.centre_weight)
        self.zone, self.zones = build_zones(self.spec, self.static_occ, doors, dilate=robot.r_full, passages=passages)
        # floor steps: walkable tops below the band, edges where the height changes by >= step_min (static boxes only)
        self.floor_h = floor_heights(self.spec, static, cfg.band_lo)
        # Only edges the robot's centre can reach count (both sides at least r_zone from a static obstacle): low tops along wall
        # footings and furniture plinths are height changes too, but nobody walks over them.
        reach = distance_field(self.static_occ, cfg.res, robot.r_zone + cfg.res) >= robot.r_zone
        e = np.zeros(self.spec.shape, bool)
        dy = (np.abs(np.diff(self.floor_h, axis=0)) >= cfg.step_min) & reach[1:] & reach[:-1]
        dx = (np.abs(np.diff(self.floor_h, axis=1)) >= cfg.step_min) & reach[:, 1:] & reach[:, :-1]
        e[1:] |= dy; e[:-1] |= dy; e[:, 1:] |= dx; e[:, :-1] |= dx
        self.step_edges = e
        h = self.floor_h
        for ax in (0, 1):                                       # slope of the floor, smoothed over 5 cells: across an edge, whatever part of it is within reach
            h = sum(np.roll(h, k, ax) for k in (-2, -1, 0, 1, 2)) / 5
        self.step_slope = np.stack(np.gradient(h)[::-1], -1)     # (ny, nx, 2): x, y
        self.step_zone = distance_field(e, cfg.res, cfg.step_reach + cfg.res) <= cfg.step_reach if e.any() else e
        self._cache: OrderedDict[str, CostMap] = OrderedDict()
        self._house: OrderedDict[str, tuple] = OrderedDict()       # joint-state hash -> (movable cells, distance to the house, to movable parts)
        self._new: Callable[[], np.ndarray | None] = lambda: None  # cells of things that are not in the house model (5e: the obstacle layers)
        self.builds = 0

    def set_obstacles(self, cells: Callable[[], np.ndarray | None]) -> None:
        self._new = cells

    def state_hash(self, q: np.ndarray, hinge: np.ndarray) -> str:
        quant = np.where(hinge, self.cfg.q_quant_rad, self.cfg.q_quant_m)
        return hashlib.sha1(np.round(np.asarray(q) / quant).astype(np.int64).tobytes()).hexdigest()

    def current(self, contact: bool = False, doors: dict | None = None, new: bool = True) -> tuple[str, CostMap]:
        """The map as the robot believes it, and a hash of what it shows. contact: doorway zones may be crossed with the arms touching (5e.2: only
        when no other route exists). doors: {part: joint value} to suppose instead of the believed ones. new: with the obstacle layers."""
        q, hinge, boxes = self._movable(doors) if doors else self._movable()
        hq = self.state_hash(q, hinge); cells = self._new() if new else None
        if cells is not None and not cells.any():
            cells = None
        h = hq + ("" if cells is None else hashlib.sha1(np.packbits(cells).tobytes()).hexdigest()) + ("c" if contact else "")
        cm = self._cache.get(h)
        if cm is None:
            if hq not in self._house:
                mov = rasterise_boxes(self.spec, boxes, *self.band); r = self.params.r_full + self.params.gradient + self.cfg.res
                self._house[hq] = (mov, distance_field(self.static_occ | mov, self.cfg.res, r),
                                   distance_field(mov, self.cfg.res, self.params.r_full + self.params.movable_soft + self.cfg.res))
                while len(self._house) > 8:
                    self._house.popitem(last=False)
            self._house.move_to_end(hq); mov, dist, dm = self._house[hq]
            cm = build_costmap(self.spec, self.static_occ | mov, self.zone, self.params, occ_movable=mov, new=cells, contact=contact, dist=dist,
                               dist_movable=dm)
            self.builds += 1
            self._cache[h] = cm
            while len(self._cache) > self.cfg.cache:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(h)
        return h, cm

    def near_step(self, pts: np.ndarray) -> np.ndarray:
        """Per point: within step_reach of a floor step."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        iy, ix = self.spec.cell_of(pts[:, 0], pts[:, 1])
        ok = (iy >= 0) & (iy < self.spec.ny) & (ix >= 0) & (ix < self.spec.nx)
        out = np.zeros(len(pts), bool)
        out[ok] = self.step_zone[iy[ok], ix[ok]]
        return out

    def zone_at(self, x: float, y: float) -> int:
        iy, ix = self.spec.cell_of(x, y)
        return int(self.zone[iy, ix]) if self.spec.inside(iy, ix) else 0

    def zone_info(self, k: int) -> ZoneInfo | None:
        return self.zones[k - 1] if 0 < k <= len(self.zones) else None
