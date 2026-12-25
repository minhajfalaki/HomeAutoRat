"""Navigator: goal -> plan -> follow -> arrive, with replanning and the watchdog. Reaches the robot only through walk().

Status: idle, planning, walking, arrived, unreachable (reason: start_blocked, goal_blocked, no_path), stuck, fell.

Doors move (a brushed passive door swings), so the map is checked for a new joint-state hash every `map_check_s`. A new map
triggers a replan only if the rest of the current path now crosses a blocked cell, and replans are at least `replan_min_s`
apart (decision 49): a door swinging back and forth cannot make the planner thrash. Leaving the path by more than
`max_off_path` also replans, under the same rate limit.
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Callable

import numpy as np

from nav.follower import FollowerParams, PurePursuit
from nav.navmap import NavMap
from nav.planner import PlanResult, plan
from nav.pose import PoseSource
from nav.watchdog import Watchdog

TERMINAL = ("idle", "arrived", "unreachable", "stuck", "fell")


@dataclasses.dataclass
class NavParams:
    snap: float = 0.3
    step: float = 0.1
    map_check_s: float = 0.5
    replan_min_s: float = 1.0
    max_off_path: float = 0.35
    follower: FollowerParams = dataclasses.field(default_factory=FollowerParams)
    tight_follow: bool = True        # give the follower the map's clearance (slow down, shorter look-ahead where tight)


class Navigator:
    def __init__(self, navmap: NavMap, pose: PoseSource, walk: Callable[[float, float, float], None],
                 fallen: Callable[[], bool] = lambda: False, params: NavParams | None = None):
        self.map, self.pose_src, self._walk, self._fallen = navmap, pose, walk, fallen
        self.p = params or NavParams()
        self.status, self.reason = "idle", ""
        self.goal: tuple[float, float, float | None] | None = None
        self.result: PlanResult | None = None
        self.follower: PurePursuit | None = None
        self.watchdog = Watchdog()
        self.map_hash, self.cm = None, None
        self.t_last_check = -1e9; self.t_last_replan = -1e9
        self.replans = 0; self.plan_wall_s = 0.0; self.path_version = 0
        self.events: list[tuple[float, str]] = []

    # ---- commands -----------------------------------------------------------------------------------------
    def set_goal(self, x: float, y: float, yaw: float | None = None, t: float = 0.0) -> str:
        """Plan at once; returns the new status (walking or unreachable). The map is refreshed first."""
        self.goal = (float(x), float(y), None if yaw is None else float(yaw))
        self.status, self.reason = "planning", ""
        self.replans = 0; self.watchdog.reset(); self.follower = None
        w0 = time.perf_counter()
        self.map_hash, self.cm = self.map.current()
        self._plan(t, first=True)
        self.plan_wall_s = time.perf_counter() - w0
        return self.status

    def cancel(self) -> None:
        self.status, self.reason = "idle", ""
        self.goal = None; self.follower = None
        self._walk(0.0, 0.0, 0.0)

    # ---- loop ---------------------------------------------------------------------------------------------
    def update(self, t: float, dt: float) -> None:
        """Call at the control rate (the walker's policy rate)."""
        if self.status != "walking":
            return
        if self._fallen():
            return self._end("fell", "", t)
        x, y, yaw = self.pose_src.pose()
        if t - self.t_last_check >= self.p.map_check_s:
            self.t_last_check = t
            h, cm = self.map.current()
            if h != self.map_hash:
                self.map_hash, self.cm = h, cm
                self.events.append((t, "map changed"))
                if self._path_blocked() and not self._replan(t, "path blocked"):
                    return
        f = self.follower
        if f.phase in ("track", "turn") and abs(f.e_lat) > self.p.max_off_path and t - self.t_last_replan >= self.p.replan_min_s:
            if not self._replan(t, "off path"):
                return
            f = self.follower
        if self.watchdog.update(t, x, y, yaw):
            return self._end("stuck", "", t)
        cmd = f.update(x, y, yaw, dt)
        self._walk(float(cmd[0]), float(cmd[1]), float(cmd[2]))
        if f.phase == "done":
            self._end("arrived", "", t, stop=True)

    # ---- internals ----------------------------------------------------------------------------------------
    def _plan(self, t: float, first: bool = False) -> bool:
        x, y, yaw = self.pose_src.pose()
        r = plan(self.cm, (x, y), self.goal[:2], self.p.snap, self.p.step)
        self.result = r; self.t_last_replan = t
        if not r.ok:
            self._end("unreachable", r.reason, t)
            return False
        if self.follower is None:
            self.follower = PurePursuit(r.path, self.goal[2], self.p.follower, fast=self.map.near_step(r.path),
                                        clearance=self._clearance if self.p.tight_follow else None)
        else:
            self.follower.set_path(r.path, self.goal[2], fast=self.map.near_step(r.path))
        self.path_version += 1
        self.status = "walking"
        self.events.append((t, "planned" if first else "replanned"))
        return True

    def _replan(self, t: float, why: str) -> bool:
        if t - self.t_last_replan < self.p.replan_min_s:
            return True                                  # rate limit: keep following, check again later
        self.replans += 1
        self.events.append((t, f"replan: {why}"))
        return self._plan(t)

    def _clearance(self, pts: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest occupied cell on the current map (inf beyond the field's range)."""
        sp = self.cm.spec
        pts = np.asarray(pts, float).reshape(-1, 2)
        iy, ix = sp.cell_of(pts[:, 0], pts[:, 1]); ok = sp.inside(iy, ix)
        out = np.zeros(len(pts)); out[ok] = self.cm.dist[iy[ok], ix[ok]]
        return out

    def _path_blocked(self) -> bool:
        f = self.follower
        if f is None:
            return False
        rest = f.path[np.searchsorted(f.s, f.progress + 0.2):]          # the first 0.2 m is under the robot already
        if len(rest) == 0:
            return False
        sp = self.cm.spec
        iy, ix = sp.cell_of(rest[:, 0], rest[:, 1])
        ok = sp.inside(iy, ix)
        return bool(np.any(~ok) or np.any(self.cm.blocked[iy[ok], ix[ok]]))

    def _end(self, status: str, reason: str, t: float, stop: bool = True) -> None:
        self.status, self.reason = status, reason
        self.events.append((t, status + (f" ({reason})" if reason else "")))
        if stop:
            self._walk(0.0, 0.0, 0.0)

    # ---- for the viewer -----------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        f = self.follower
        return dict(status=self.status, reason=self.reason, goal=None if self.goal is None else list(self.goal),
                    look=None if f is None or self.status != "walking" else [round(float(v), 3) for v in f.look],
                    phase=None if f is None else f.phase, replans=self.replans, path_version=self.path_version)
