"""The rules around navigation on an estimated pose (SPEC_PERCEPTION 4f steps 2-3, 4e step 6; SPEC_CHANGING_HOME 5a.4-5). nav/ is not changed: the
supervisor sits between the caller and nav.navigator.Navigator.

    sup = Supervisor(nav, rules, sigma=..., lost=..., tof=...)
    sup.set_goal(x, y, yaw, t)          # instead of nav.set_goal
    sup.update(t, dt, cmd)              # instead of nav.update; cmd: the command the walker is following now (vx, vy, wz)

Stops (the goal is cancelled, the robot told to stand, and the reason reported in nav.status):
  'lost'        the estimator reports lost (map matching has failed for too long). No goal is accepted while it stays lost.
  'uncertain'   position sigma above `stop_m`.
  'degraded'    the camera has given nothing for `vision_stop_s` (neither visual odometry nor map matching), whatever sigma says:
                without it the filter is overconfident (4f). No goal is accepted until it gives something again.
  'blocked'     the forward ToF sees something closer than the robot needs to stop (`Rules.stop_range`: braking distance at the
                commanded speed, reaction time, margin, and how far the feet reach ahead of the ToF) and it is walking that way
                (safety stop only).
Slow: position sigma above `half_speed_m`, or no camera result for `vision_slow_s`, halves the follower's top speed, never below its slowest command (below that the
walking policy stands still, decision 51). Within reach of a floor step the speed is left alone: a slower walk stalls on the
edge (decisions 43, 57). Turns in place keep their rate: the policy does not turn below about 0.6 rad/s (decision 51).

With a `recovery` (nav/recovery.py, SPEC_CHANGING_HOME 5e) the safety stop is not the end: the recovery backs up, looks, goes another way or pushes a door,
and 'blocked' then means that nothing helped; it waits and goes on by itself when the way is free. It also asks for the slow speed near new things
(`FollowerParams.v_near`). While a door is pushed the safety stop is off: the door is meant to be touched, and the recovery watches it.
The robot also slows down where the slowest walk could still pass the ToF rule and the present speed soon could not.

No house and no simulator here: the inputs are callables.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable

STOPS = ("lost", "degraded", "uncertain", "blocked")


@dataclasses.dataclass
class Rules:
    half_speed_m: float = 0.10
    stop_m: float = 0.20
    vision_slow_s: float = 2.0
    vision_stop_s: float = 10.0
    tof_braking: float = 0.40        # m/s^2
    tof_latency_s: float = 0.27
    tof_margin_m: float = 0.05
    tof_front_m: float = 0.083
    tof_half_fov: float = math.radians(22.5)
    tof_min_speed: float = 0.05

    @classmethod
    def from_config(cls, nav_cfg: dict, sensor_cfg) -> "Rules":
        u, s, c = nav_cfg["uncertainty"], nav_cfg["tof_stop"], nav_cfg["camera_loss"]
        return cls(half_speed_m=u["half_speed_m"], stop_m=u["stop_m"], vision_slow_s=c["half_speed_after_s"], vision_stop_s=c["stop_after_s"],
                   tof_braking=s["braking_mps2"], tof_latency_s=s["latency_s"], tof_margin_m=s["margin_m"], tof_front_m=s["front_m"],
                   tof_min_speed=s["min_speed"],
                   tof_half_fov=math.radians(sensor_cfg.get("tof.fov_deg")[0]) / 2)

    def stop_range(self, v: float) -> float:
        """Forward ToF range (m) under which a robot commanded to walk at v (m/s) must be told to stop."""
        return v * v / (2 * self.tof_braking) + v * self.tof_latency_s + self.tof_margin_m + self.tof_front_m


class Supervisor:
    def __init__(self, nav, rules: Rules, sigma: Callable[[], float], lost: Callable[[], bool] = lambda: False,
                 tof: Callable[[], float] = lambda: math.inf, vision_age: Callable[[], float] = lambda: 0.0, recovery=None):
        """vision_age: seconds since the camera (visual odometry or map matching) last gave the estimator anything. sigma: position 1 sigma, m. lost: the estimator's verdict. tof: the nearest valid forward range, m (inf: none)."""
        self.nav, self.rules = nav, rules
        self.sigma, self.lost, self.tof, self.vision_age = sigma, lost, tof, vision_age
        self.recovery = recovery
        self.slow = False
        self.max_sigma = 0.0
        self.slow_s = 0.0

    def set_goal(self, x: float, y: float, yaw: float | None = None, t: float = 0.0) -> str:
        if self.lost():
            self._halt("lost", t)
            return self.nav.status
        if self.vision_age() > self.rules.vision_stop_s:
            self._halt("degraded", t)
            return self.nav.status
        self.nav.set_goal(x, y, yaw, t=t)
        if self.recovery is not None:
            self.recovery.goal_set(t)
        return self.nav.status

    def obstructed(self, cmd) -> bool:
        """Something closer than the stop range at the commanded speed, and the command walks towards it."""
        vx, vy = float(cmd[0]), float(cmd[1])
        r = self.rules
        v = math.hypot(vx, vy)
        if v < r.tof_min_speed or abs(math.atan2(vy, vx)) > r.tof_half_fov:
            return False
        return self.tof() < r.stop_range(v)

    def update(self, t: float, dt: float, cmd=(0.0, 0.0, 0.0)) -> None:
        nav = self.nav; rec = self.recovery
        if nav.status != "walking" and not (rec is not None and nav.status == "blocked" and rec.state != "follow"):
            return
        if self.lost():
            return self._halt("lost", t)
        age = self.vision_age()
        if age > self.rules.vision_stop_s:
            return self._halt("degraded", t)
        s = self.sigma()
        self.max_sigma = max(self.max_sigma, s)
        if s > self.rules.stop_m:
            return self._halt("uncertain", t)
        front = self.obstructed(cmd)
        if front and rec is None:
            return self._halt("blocked", t)
        self._speed(s > self.rules.half_speed_m or age > self.rules.vision_slow_s, dt)
        if rec is None:
            nav.update(t, dt)
        else:
            rec.update(t, dt, cmd, front and not rec.pushing)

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
        elif self.recovery is not None and not f.near_step() and (self.recovery.near or self.tof() < self.rules.stop_range(base.v_max) + 0.10):
            f.p = dataclasses.replace(base, v_max=max(base.v_near, base.v_min))
        else:
            f.p = base

    def _halt(self, why: str, t: float) -> None:
        nav = self.nav
        if self.recovery is not None:
            self.recovery.reset()
        nav.cancel()                              # zero command, goal and path dropped
        nav.status, nav.reason = why, ""
        nav.events.append((t, why))
