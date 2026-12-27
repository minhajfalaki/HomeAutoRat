"""The rules around navigation on an estimated pose (SPEC_PERCEPTION 4f steps 2-3, 4e step 6). nav/ is not changed: the
supervisor sits between the caller and nav.navigator.Navigator.

    sup = Supervisor(nav, rules, sigma=..., lost=..., tof=...)
    sup.set_goal(x, y, yaw, t)          # instead of nav.set_goal
    sup.update(t, dt, cmd)              # instead of nav.update; cmd: the command the walker is following now (vx, vy, wz)

Stops (the goal is cancelled, the robot told to stand, and the reason reported in nav.status):
  'lost'        the estimator reports lost (map matching has failed for too long). No goal is accepted while it stays lost.
  'uncertain'   position sigma above `stop_m`.
  'blocked'     the forward ToF sees something closer than `range_m` and the robot is walking that way (safety stop only).
Slow: position sigma above `half_speed_m` halves the follower's top speed, never below its slowest command (below that the
walking policy stands still, decision 51). Within reach of a floor step the speed is left alone: a slower walk stalls on the
edge (decisions 43, 57). Turns in place keep their rate: the policy does not turn below about 0.6 rad/s (decision 51).

No house and no simulator here: the three inputs are callables.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable

STOPS = ("lost", "uncertain", "blocked")


@dataclasses.dataclass
class Rules:
    half_speed_m: float = 0.10
    stop_m: float = 0.20
    tof_range_m: float = 0.15
    tof_half_fov: float = math.radians(22.5)
    tof_min_speed: float = 0.05

    @classmethod
    def from_config(cls, nav_cfg: dict, sensor_cfg) -> "Rules":
        u, s = nav_cfg["uncertainty"], nav_cfg["tof_stop"]
        return cls(half_speed_m=u["half_speed_m"], stop_m=u["stop_m"], tof_range_m=s["range_m"], tof_min_speed=s["min_speed"],
                   tof_half_fov=math.radians(sensor_cfg.get("tof.fov_deg")[0]) / 2)


class Supervisor:
    def __init__(self, nav, rules: Rules, sigma: Callable[[], float], lost: Callable[[], bool] = lambda: False,
                 tof: Callable[[], float] = lambda: math.inf):
        """sigma: position 1 sigma, m. lost: the estimator's verdict. tof: the nearest valid forward range, m (inf: none)."""
        self.nav, self.rules = nav, rules
        self.sigma, self.lost, self.tof = sigma, lost, tof
        self.slow = False
        self.max_sigma = 0.0
        self.slow_s = 0.0

    def set_goal(self, x: float, y: float, yaw: float | None = None, t: float = 0.0) -> str:
        if self.lost():
            self._halt("lost", t)
            return self.nav.status
        return self.nav.set_goal(x, y, yaw, t=t)

    def obstructed(self, cmd) -> bool:
        """Something closer than the stop range, and the command walks towards it."""
        vx, vy = float(cmd[0]), float(cmd[1])
        r = self.rules
        if math.hypot(vx, vy) < r.tof_min_speed or abs(math.atan2(vy, vx)) > r.tof_half_fov:
            return False
        return self.tof() < r.tof_range_m

    def update(self, t: float, dt: float, cmd=(0.0, 0.0, 0.0)) -> None:
        nav = self.nav
        if nav.status != "walking":
            return
        if self.lost():
            return self._halt("lost", t)
        s = self.sigma()
        self.max_sigma = max(self.max_sigma, s)
        if s > self.rules.stop_m:
            return self._halt("uncertain", t)
        if self.obstructed(cmd):
            return self._halt("blocked", t)
        self._speed(s > self.rules.half_speed_m, dt)
        nav.update(t, dt)

    # ---- internals --------------------------------------------------------------------------------------------------
    def _speed(self, slow: bool, dt: float) -> None:
        nav = self.nav; f = nav.follower
        if slow != self.slow:
            self.slow = slow
            nav.events.append((nav.t_last_check, "half speed" if slow else "full speed"))
        if f is None:
            return
        base = nav.p.follower
        if slow and not f.near_step():
            f.p = dataclasses.replace(base, v_max=max(base.v_max / 2, base.v_min))
            self.slow_s += dt
        else:
            f.p = base

    def _halt(self, why: str, t: float) -> None:
        nav = self.nav
        nav.cancel()                              # zero command, goal and path dropped
        nav.status, nav.reason = why, ""
        nav.events.append((t, why))
