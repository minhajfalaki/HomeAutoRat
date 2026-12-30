"""Navigator: goal -> plan -> follow -> arrive, with replanning and the watchdog. Reaches the robot only through walk().

Status: idle, planning, walking, arrived, unreachable (reason: start_blocked, goal_blocked, no_path), stuck, fell.

Doors move (a brushed passive door swings), so the map is checked for a new joint-state hash every `map_check_s`. A new map
triggers a replan only if the rest of the current path now crosses a blocked cell, and replans are at least `replan_min_s`
apart (decision 49): a door swinging back and forth cannot make the planner thrash. Leaving the path by more than
`max_off_path` also replans, under the same rate limit.

Since SPEC_CHANGING_HOME 5e the map also shows things that are not in the house model. A change of the map within `touch_m` of the rest of the path
makes a new plan as well; it is taken only if it is `switch_gain` cheaper than what is left of the old path, so marks that come and go do not send
the robot back and forth. Without a route on the strict map the plan is made on the contact map (arms may touch in doorways), at the slowest speed.
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Callable

import numpy as np

from nav.follower import FollowerParams, PurePursuit
from nav.costmap import CostMap
from nav.navmap import NavMap
from nav.planner import PlanResult, plan, segment_cost, without
from nav.pose import PoseSource
from nav.steps import square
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
    touch_m: float = 0.5
    switch_gain: float = 0.15        # tuning
    square_steps: bool = True        # cross floor steps squarely (nav/steps.py)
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
        self.stale = self.touched = False                  # the map changed since the path was last checked; ... near the path
        self.t_last_check = -1e9; self.t_last_replan = -1e9
        self.replans = 0; self.plan_wall_s = 0.0; self.path_version = 0
        self.events: list[tuple[float, str]] = []
        self.contact = False                               # the path in use needs the contact map
        self.cm_path = None                                # the map the path was planned on
        self.avoid: list[tuple[float, float, float]] = []  # x, y, radius: places a route should not use (nav/recovery.py)
        self.sub = None                                    # a place to go to first, instead of the goal (nav/recovery.py)
        self.mode, self.blocker = "", None                 # what the recovery is doing and what is in the way, for the viewer

    # ---- commands -----------------------------------------------------------------------------------------
    def set_goal(self, x: float, y: float, yaw: float | None = None, t: float = 0.0) -> str:
        """Plan at once; returns the new status (walking or unreachable). The map is refreshed first."""
        self.goal = (float(x), float(y), None if yaw is None else float(yaw))
        self.status, self.reason = "planning", ""
        self.replans = 0; self.watchdog.reset(); self.follower = None; self.avoid = []; self.sub = None; self.mode, self.blocker = "", None
        w0 = time.perf_counter()
        self.refresh()
        self._plan(t, first=True)
        self.plan_wall_s = time.perf_counter() - w0
        return self.status

    def cancel(self) -> None:
        self.status, self.reason = "idle", ""
        self.goal = None; self.follower = None; self.sub = None; self.avoid = []; self.mode, self.blocker = "", None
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
                old = self.cm; self.map_hash, self.cm = h, cm; self.stale = True
                self.events.append((t, "map changed"))
                self.touched |= self._touches(old.occ ^ cm.occ)
            if self.stale:
                self.cm_path = self.map.current(contact=True)[1] if self.contact else self.cm
                if self._path_blocked():
                    if not self._replan(t, "path blocked"):
                        return
                elif self.touched and t - self.t_last_replan >= self.p.replan_min_s:
                    self._reconsider(t)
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
        r, contact, cm = self.route()
        self.t_last_replan = t
        if not r.ok:
            self.result = r
            self._end("unreachable", r.reason, t)
            return False
        self._take(r, contact, cm, t, "planned" if first else "replanned")
        return True

    def refresh(self) -> None:
        """Read the map now."""
        self.map_hash, self.cm = self.map.current(); self.stale = True

    def route(self, goal=None, avoid=(), strict: bool = False) -> tuple[PlanResult, bool, CostMap]:
        """(plan from where the robot stands, needs the contact map, the map it is made on). Changes nothing. avoid: discs (x, y, r) no route may use."""
        x, y, _ = self.pose_src.pose(); first = None
        goal = goal if goal is not None else (self.sub or self.goal)
        for contact in ((False,) if strict else (False, True)):
            cm = self.map.current(contact=True)[1] if contact else self.cm
            free = without(cm, [*self.avoid, *avoid], (x, y)); r = plan(free, (x, y), goal[:2], self.p.snap, self.p.step)
            if r.ok:
                return square(self.map, free, r, self.p.step, on=self.follower.walking_line() if self.follower is not None else None) if self.p.square_steps else r, contact, cm
            first = first or (r, contact, cm)
        return first

    def follow(self, r: PlanResult, contact: bool, cm: CostMap, t: float, what: str) -> None:
        """Take a route from route() and walk it, from a stand."""
        self.follower = None; self.t_last_replan = t; self._take(r, contact, cm, t, what); self.watchdog.reset()

    def _take(self, r, contact, cm, t, what) -> None:
        self.result, self.contact, self.cm_path = r, contact, cm; self.stale = self.touched = False
        if self.follower is None:
            self.follower = PurePursuit(r.path, (self.sub or self.goal)[2], self.p.follower, fast=self.map.near_step(r.path),
                                        clearance=self._clearance if self.p.tight_follow else None, lines=r.lines)
        else:
            self.follower.set_path(r.path, (self.sub or self.goal)[2], fast=self.map.near_step(r.path), lines=r.lines)
        self.path_version += 1
        self.status, self.reason = "walking", ""
        self.events.append((t, what + (" (contact route)" if contact else "")))

    def _rest(self) -> np.ndarray:
        f = self.follower
        return f.path[np.searchsorted(f.s, f.progress + 0.2):]          # the first 0.2 m is under the robot already

    def _touches(self, changed: np.ndarray) -> bool:
        """Any changed cell within touch_m of the rest of the path."""
        rest = self._rest() if self.follower is not None else []
        if not len(rest) or not changed.any():
            return False
        x, y = self.cm.spec.centre_of(*np.nonzero(changed)); p = self.p.touch_m
        near = (x > rest[:, 0].min() - p) & (x < rest[:, 0].max() + p) & (y > rest[:, 1].min() - p) & (y < rest[:, 1].max() + p); x, y = x[near], y[near]
        return bool(len(x)) and bool((np.hypot(x[:, None] - rest[None, :, 0], y[:, None] - rest[None, :, 1]) < p).any())

    def _reconsider(self, t: float) -> None:
        """The map changed beside the path, which is still free: change over only for a clearly better one."""
        self.stale = self.touched = False; self.t_last_replan = t
        r, contact, cm = self.route(); rest = self._rest()
        if not r.ok or len(rest) < 2 or contact and not self.contact:
            return
        cost = lambda p: sum(segment_cost(cm, a, b) for a, b in zip(p[:-1], p[1:]))
        if (self.contact and not contact) or cost(r.path[2:]) < (1 - self.p.switch_gain) * cost(rest):
            self.replans += 1; self.events.append((t, "replan: better route")); self._take(r, contact, cm, t, "replanned")

    def _replan(self, t: float, why: str) -> bool:
        if t - self.t_last_replan < self.p.replan_min_s:
            return True                                  # rate limit: keep following, check again later
        self.replans += 1
        self.events.append((t, f"replan: {why}"))
        return self._plan(t)

    def _clearance(self, pts: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest occupied cell on the current map (inf beyond the field's range)."""
        sp = self.cm.spec; dist = self.cm_path.dist
        pts = np.asarray(pts, float).reshape(-1, 2)
        iy, ix = sp.cell_of(pts[:, 0], pts[:, 1]); ok = sp.inside(iy, ix)
        out = np.zeros(len(pts)); out[ok] = dist[iy[ok], ix[ok]]
        return out

    def _path_blocked(self) -> bool:
        f = self.follower
        if f is None:
            return False
        rest = self._rest()
        if len(rest) == 0:
            return False
        sp = self.cm.spec
        iy, ix = sp.cell_of(rest[:, 0], rest[:, 1])
        ok = sp.inside(iy, ix)
        return bool(np.any(~ok) or np.any(self.cm_path.blocked[iy[ok], ix[ok]]))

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
                    phase=None if f is None else f.phase, replans=self.replans, path_version=self.path_version, mode=self.mode,
                    blocker=self.blocker, contact=self.contact)
