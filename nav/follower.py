"""Path follower (SPEC_NAV Phase 3 steps 5-6): pure pursuit with arrival.

- Look-ahead 0.3-0.5 m, growing with speed.
- Top speed 0.4 m/s (decision 57), lower on curves (lateral-acceleration limit on the larger of the pursuit curvature and the path's own
  curvature just ahead) and when closing on the goal.
- Turn in place while the look-ahead point is more than 60 deg off the heading (back to tracking below 30 deg).
- vy only for small cross-track corrections (|vy| <= 0.1 m/s).
- Floor steps (sills, raised floors; flagged per path point by the map): within reach of one, cross at top speed with no vy.
  Below ~0.35-0.4 m/s the policy stalls against a 16-40 mm edge, and sideways steps stall on it (decisions 43, 55, 58).
- The lateral-acceleration speed limit uses the path's own curvature ahead; the pursuit curvature (heading error) only counts
  beyond `alpha_slow`, because the gait sways the heading by +-10-15 deg and that alone would hold the speed down.
- Every command is ramped with acceleration limits, except that a command starting from rest steps straight up to the
  smallest one the policy follows (v_min forward, turn_wz_min turning): ramping up slowly through small values lets the
  policy settle into a stand (robot/walker.py, the same rule for the walker's own launch).
- Stall recovery: if the robot has neither moved nor turned for `stall_s` while a motion command is held, the policy has
  settled into a stand; command zero for `rest_s` so the walker's idle-start kick restarts the gait, then go on (decision 52).
- Tight places (SPEC_PERCEPTION 4a), when the follower is given a clearance lookup (distance from a point to the nearest
  obstacle): the top speed falls linearly from v_max at `tight_hi` to v_min at `tight_lo`, taking the smallest clearance at the
  robot and along the next `tight_ahead` m of path (slower where it is tight: the gait sways less and corrections land sooner);
  and the look-ahead shrinks to `look_tight` where it is tight or the path ahead turns sharply (`curv_tight`), so pure pursuit
  cuts the inside of a corner by less. Floor steps still win: within reach of one the speed is v_max.
- Position hold while turning on the spot (SPEC_PERCEPTION 4a): in the turn and align phases the follower steers back to where
  the turn began with a small body-frame vx, vy (gain `hold_gain`, at most `hold_max`). The walker's idle-start kick and the
  turning gait otherwise carry the robot 0.17-0.24 m during a half turn, into the wall when it stands near one (bench, open
  floor: 0.08-0.14 m at most and ~0.05 m at the end with the hold; higher gains sometimes stall the turn). Drift under
  `hold_deadband` is left alone, so a noisy pose estimate does not drive the hold.
- Rolling start (`launch_v`, 0 = off): from a stand, walk at least this fast for `launch_s` before slowing down. A policy may keep up a slow walk
  that it cannot start (SPEC_CHANGING_HOME 5e: legs_tucked and 0.3 m/s).
- Straight pieces over floor steps (`lines`, from nav/steps.py): the way to one is not cut short, at its start the robot turns on the spot until it looks along it (within `line_go`), and
  on it the follower holds the line at top speed and never turns on the spot. If it has to turn where the piece ends, it first slows down straight ahead (`line_settle`). Turning or curving while the feet meet the edge is what made the robot fall (SPEC_CHANGING_HOME 5f).
- Arrival: within 0.10 m of the goal, stop moving forward, turn to the goal heading to within 5 deg, then stop.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclasses.dataclass
class FollowerParams:
    v_max: float = 0.4             # owner 2026-12-23 (decision 57): the sill and steps stall at <= 0.3-0.35 m/s
    v_min: float = 0.2             # slowest forward command while tracking: below ~0.18 the policy may settle into a stand (decision 51)
    look_min: float = 0.3
    look_max: float = 0.5
    a_lat: float = 0.06            # m/s^2: v <= sqrt(a_lat / curvature)
    curv_ahead: float = 0.6        # m of path checked for curvature
    alpha_slow: float = math.radians(25)   # heading error below this does not lower the speed
    fast_back: float = 0.15        # m behind and
    fast_ahead: float = 0.5        # m ahead of the robot's progress checked for step points
    approach_gain: float = 0.8     # v <= gain * distance to goal
    turn_enter: float = math.radians(60)
    turn_exit: float = math.radians(30)
    wz_max: float = 1.0            # while walking
    turn_gain: float = 1.5
    turn_wz_min: float = 0.7       # in-place turns: no turn at |wz| <= 0.5 (docs/envelope_sweep.csv), ~0.2 rad/s and stalls at 0.6
    turn_wz_max: float = 0.8       # ...and above ~0.9 it jumps to ~1 rad/s and wanders 0.3 m (decision 51)
    vy_gain: float = 1.0
    vy_max: float = 0.1
    accel: tuple = (0.5, 0.5, 2.0) # max change per second of vx, vy, wz
    arrive_dist: float = 0.10
    heading_tol: float = math.radians(5)
    stall_s: float = 1.0           # no motion for this long under a motion command = the policy settled into a stand
    stall_move: float = 0.03       # m
    stall_turn: float = math.radians(6)
    tight_lo: float = 0.34         # m clearance (r_full 0.3205 + 2 cm): v_min here and below
    tight_hi: float = 0.50         # m clearance: v_max from here up
    tight_ahead: float = 0.5       # m of path ahead checked for clearance
    look_tight: float = 0.2        # m look-ahead in tight places and sharp turns
    curv_tight: float = 1.5        # rad/m of path turn ahead that counts as a sharp turn
    hold_gain: float = 1.0         # 1/s: position hold during in-place turns (0 = off)
    hold_max: float = 0.15         # m/s
    hold_deadband: float = 0.05    # m: drift below this is left alone (a pose estimate's own error must not drive the hold;
                                   # small vx/vy commands during a turn can stall it)
    launch_v: float = 0.0          # m/s, rolling start
    launch_s: float = 0.8
    look_launch: float = 0.0       # m, least look-ahead during the rolling start (0 = as otherwise)
    line_turn: float = math.radians(15)    # heading error at the start of a straight piece over a floor step that is turned away on the spot ...
    line_go: float = math.radians(7)       # ... to within this
    line_reach: float = 0.12               # m before that start where the piece begins to count
    line_late: float = 0.20                # m into it: too late to stop and turn, the feet may be on the edge
    line_wz: float = 0.6                   # rad/s, corrections on it
    line_settle: float = 0.6               # s: slow down straight ahead after it before turning on the spot, or the robot swings sideways while it still rolls
    v_near: float = 0.25           # m/s, top speed within 1 m of things that are not in the house model (5e.4); never below v_min
    v_push: float = 0.15           # m/s, pushing a door (5e.6) ...
    v_back: float = 0.2            # ... and backing up (5e.7); config/robot.yaml has what the robot can do
    rest_s: float = 0.6            # zero command long enough for the walker to count as idle (rate limit ~0.25 s + 0.2 s)


class PurePursuit:
    def __init__(self, path: np.ndarray, goal_yaw: float | None, p: FollowerParams = FollowerParams(), cmd0=(0.0, 0.0, 0.0),
                 fast: np.ndarray | None = None, clearance=None, lines=()):
        self.p = p
        self.clearance = clearance     # callable: (n, 2) world points -> (n,) distance to the nearest obstacle, m (or None)
        self.tight = 1.0               # 0 = as tight as tight_lo, 1 = clearance tight_hi or more
        self.set_path(path, goal_yaw, fast, lines)
        self.cmd = np.array(cmd0, float)
        self.phase = "track"
        self.look = path[-1].copy()
        self.e_lat = 0.0
        self.t = 0.0
        self.hist: list = []           # (t, x, y, yaw) while a motion command is held
        self.rest_until = -1.0
        self.restarts = 0
        self.idle = 1.0                # s at zero command (a new follower starts from a stand, unless the caller knows better)
        self.launch_until = -1.0
        self.settle_until = -1.0
        self.anchor = None             # where the current in-place turn began

    def set_path(self, path: np.ndarray, goal_yaw: float | None, fast: np.ndarray | None = None, lines=()) -> None:
        self.path = np.asarray(path, float)
        self.fast = np.zeros(len(self.path), bool) if fast is None else np.asarray(fast, bool)
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.hypot(*seg.T) if len(seg) else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.heading = np.arctan2(seg[:, 1], seg[:, 0]) if len(seg) else np.zeros(0)
        end_yaw = float(self.heading[-1]) if len(self.heading) else 0.0
        self.goal_yaw = end_yaw if goal_yaw is None else float(goal_yaw)
        self.progress = 0.0
        self.lines = []; k = 0                                          # [from, to (m along the path), heading, lined up]
        for a, b in lines:
            i = k + int(np.argmin(np.hypot(*(self.path[k:] - a).T))); k = i + int(np.argmin(np.hypot(*(self.path[i:] - b).T)))
            self.lines.append([float(self.s[i]), float(self.s[k]), math.atan2(b[1] - a[1], b[0] - a[0]), False])
        if getattr(self, "phase", "track") != "align":
            self.phase = "track"

    # -- geometry -------------------------------------------------------------------------------------------
    def _point_at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.s[-1])
        return np.array([np.interp(s, self.s, self.path[:, 0]), np.interp(s, self.s, self.path[:, 1])])

    def _project(self, xy: np.ndarray, window: float = 1.0) -> tuple[float, float]:
        """Closest point on the path at or after the current progress (within `window` m): (arc length, signed lateral offset)."""
        if len(self.seg_len) == 0:
            return 0.0, 0.0
        i0 = int(np.searchsorted(self.s, self.progress, side="right") - 1); i0 = min(max(i0, 0), len(self.seg_len) - 1)
        i1 = int(np.searchsorted(self.s, self.progress + window, side="right")); i1 = min(max(i1, i0 + 1), len(self.seg_len))
        a = self.path[i0:i1]; d = np.diff(self.path[i0:i1 + 1], axis=0); L2 = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy - a) * d).sum(1) / L2, 0.0, 1.0)
        q = a + d * t[:, None]; dist = np.hypot(*(xy - q).T)
        k = int(np.argmin(dist))
        s = self.s[i0 + k] + t[k] * self.seg_len[i0 + k]
        cross = d[k, 0] * (xy[1] - q[k, 1]) - d[k, 1] * (xy[0] - q[k, 0])
        return float(max(s, self.progress)), float(math.copysign(dist[k], cross) if dist[k] > 1e-9 else 0.0)

    def _curvature_ahead(self) -> float:
        if len(self.heading) < 2:
            return 0.0
        i0 = int(np.searchsorted(self.s, self.progress, side="right") - 1); i1 = int(np.searchsorted(self.s, self.progress + self.p.curv_ahead))
        h = self.heading[max(i0, 0):max(i1, i0 + 1)]
        if len(h) < 2:
            return 0.0
        turn = np.abs([wrap(b - a) for a, b in zip(h[:-1], h[1:])]).sum()
        return float(turn / self.p.curv_ahead)

    # -- control --------------------------------------------------------------------------------------------
    def near_step(self) -> bool:
        lo, hi = self.progress - self.p.fast_back, self.progress + self.p.fast_ahead
        return bool(self.fast[(self.s >= lo) & (self.s <= hi)].any())

    def _line(self, yaw: float):
        """The straight piece the robot is at the start of, or on; None = none."""
        for l in self.lines:
            if l[0] - self.p.line_reach <= self.progress < l[1] - 0.05:
                err = abs(wrap(l[2] - yaw)); l[3] = l[3] or err < (self.p.line_go if self.phase == "turn" else self.p.line_turn) or self.progress > l[0] + self.p.line_late and err < self.p.turn_enter
                return l
        return None

    def walking_line(self):
        """End of the straight piece the robot is walking on or lining up with now, or None."""
        return next((self._point_at(s1) for s0, s1, _, _ in self.lines if s0 - self.p.line_reach <= self.progress < s1 - 0.05), None)

    def remaining(self) -> float:
        return float(self.s[-1] - self.progress)

    def update(self, x: float, y: float, yaw: float, dt: float) -> np.ndarray:
        p = self.p; xy = np.array([x, y]); self.t += dt
        if self.t < self.rest_until:                      # stall recovery: hold zero
            self.cmd[:] = 0.0; self.hist.clear(); self.idle += dt
            return self.cmd.copy()
        self.progress, self.e_lat = self._project(xy)
        goal = self.path[-1]; d_goal = float(np.hypot(*(goal - xy)))
        if self.phase == "track" or self.phase == "turn":
            if d_goal < p.arrive_dist and self.remaining() < 0.3:
                self.phase = "align"
        want = np.zeros(3)
        phase_in = self.phase; landed = phase_in == "track" and any(l[1] - 0.1 <= self.progress < l[1] + 0.25 for l in self.lines)
        if self.phase == "align":
            err = wrap(self.goal_yaw - yaw)
            if abs(err) < p.heading_tol:
                self.phase = "done"
            else:
                want[2] = math.copysign(min(max(p.turn_gain * abs(err), p.turn_wz_min), p.turn_wz_max), err)
        elif (line := self._line(yaw)) is not None:
            self.look = self._point_at(line[1]); err = wrap(line[2] - yaw)
            if not line[3]:                                                      # line up first
                self.phase = "turn"; want[2] = math.copysign(min(max(p.turn_gain * abs(err), p.turn_wz_min), p.turn_wz_max), err)
            else:
                if self.phase == "turn":
                    self.launch_until = self.t + p.launch_s
                self.phase = "track"; want[0] = p.v_max; want[2] = float(np.clip(p.turn_gain * wrap(err - np.clip(self.e_lat, -0.2, 0.2)), -p.line_wz, p.line_wz))
        elif self.phase in ("track", "turn"):
            v_now = abs(self.cmd[0])
            L = p.look_min + (p.look_max - p.look_min) * min(v_now / p.v_max, 1.0)
            self.tight = self._tightness(xy)
            if self._curvature_ahead() > p.curv_tight:          # a sharp turn ahead
                L = p.look_tight
            else:                                               # tight: between look_tight and the speed-based value
                L = p.look_tight + (L - p.look_tight) * self.tight
            if self.phase == "track" and (self.idle >= 0.2 or self.t < self.launch_until):       # fast, whatever the place: steer as for that speed
                L = max(L, p.look_launch)
            ahead = next((s0 for s0, _, _, _ in self.lines if s0 > self.progress), math.inf)
            self.look = self._point_at(min(self.progress + L, max(ahead, self.progress + 0.05)))      # do not cut the corner into a straight piece
            dv = self.look - xy; Ld = float(np.hypot(*dv))
            if Ld < 1e-6:
                alpha = 0.0
            else:
                alpha = wrap(math.atan2(dv[1], dv[0]) - yaw)
            if self.phase == "track" and abs(alpha) > p.turn_enter:
                self.phase = "turn"
            elif self.phase == "turn" and abs(alpha) < p.turn_exit:
                self.phase = "track"
            if self.phase == "turn":
                want[2] = math.copysign(min(max(p.turn_gain * abs(alpha), p.turn_wz_min), p.turn_wz_max), alpha)
            else:
                kappa = 2.0 * math.sin(alpha) / max(Ld, 1e-3)
                k = max(abs(kappa) if abs(alpha) > p.alpha_slow else 0.0, self._curvature_ahead(), 1e-6)
                v = min(p.v_max, math.sqrt(p.a_lat / k), max(p.v_min, p.approach_gain * d_goal))
                v = min(v, p.v_min + (p.v_max - p.v_min) * self.tight)
                v = max(v, p.v_min)
                if self.idle >= 0.2:
                    self.launch_until = self.t + p.launch_s
                if self.t < self.launch_until:
                    v = max(v, p.launch_v)
                step = self.near_step() and not ahead < self.progress + p.fast_ahead + 0.2       # the run-up to a straight piece is ordinary floor
                if step:
                    v = p.v_max
                want[0] = v
                want[2] = float(np.clip(v * kappa, -p.wz_max, p.wz_max))
                want[1] = 0.0 if step else float(np.clip(-p.vy_gain * self.e_lat, -p.vy_max, p.vy_max))
        if self.phase in ("turn", "align") and p.hold_gain > 0:
            if self.anchor is None or phase_in not in ("turn", "align"):      # a new in-place turn: hold this point
                self.anchor = xy.copy()
            if self.phase == "turn" and (l := self._line(yaw)) is not None and not l[3]:      # lining up for a floor step: hold the start of the straight piece
                self.anchor = self._point_at(l[0])
            ex, ey = self.anchor - xy; c, s = math.cos(yaw), math.sin(yaw)
            n = math.hypot(ex, ey)
            k = max(n - p.hold_deadband, 0.0) / n if n > 1e-9 else 0.0
            ex, ey = ex * k, ey * k
            want[0] = float(np.clip(p.hold_gain * (c * ex + s * ey), -p.hold_max, p.hold_max))
            want[1] = float(np.clip(p.hold_gain * (-s * ex + c * ey), -p.hold_max, p.hold_max))
        else:
            self.anchor = None
        if landed and self.phase in ("turn", "align"):
            self.settle_until = self.t + p.line_settle
        if self.t < self.settle_until and self.phase != "done":
            want[:] = 0.0
        step = np.array(p.accel) * dt
        cmd = self.cmd.copy()
        if want[0] >= p.v_min and cmd[0] < p.v_min:       # from rest: step up past the dead zone, do not creep through it
            cmd[0] = max(cmd[0], (want[0] if self.t < self.launch_until and p.launch_v > 0 else p.v_min) - step[0])
        if self.phase in ("turn", "align") and abs(want[2]) >= p.turn_wz_min and want[2] * cmd[2] >= 0 and abs(cmd[2]) < p.turn_wz_min:
            cmd[2] = math.copysign(p.turn_wz_min - step[2], want[2])
        self.cmd = cmd + np.clip(want - cmd, -step, step)
        self.idle = 0.0 if np.abs(self.cmd).max() > 0.05 else self.idle + dt
        if self.phase == "done":
            self.cmd[:] = 0.0
        elif self._stalled(x, y, yaw):
            self.restarts += 1; self.rest_until = self.t + p.rest_s; self.cmd[:] = 0.0
        return self.cmd.copy()

    def _tightness(self, xy: np.ndarray) -> float:
        """0..1 from the smallest clearance at the robot and on the path ahead (1 without a clearance lookup)."""
        if self.clearance is None:
            return 1.0
        p = self.p
        ahead = self.path[(self.s >= self.progress) & (self.s <= self.progress + p.tight_ahead)]
        c = float(np.min(self.clearance(np.vstack([xy[None], ahead]))))
        return float(np.clip((c - p.tight_lo) / (p.tight_hi - p.tight_lo), 0.0, 1.0))

    def _stalled(self, x: float, y: float, yaw: float) -> bool:
        p = self.p
        moving = self.cmd[0] >= 0.9 * p.v_min or abs(self.cmd[2]) >= 0.9 * p.turn_wz_min
        if not moving:
            self.hist.clear(); return False
        self.hist.append((self.t, x, y, yaw))
        while len(self.hist) > 2 and self.hist[1][0] <= self.t - p.stall_s:
            self.hist.pop(0)
        t0, x0, y0, yaw0 = self.hist[0]
        if self.t - t0 < p.stall_s - 1e-9:
            return False
        if math.hypot(x - x0, y - y0) < p.stall_move and abs(wrap(yaw - yaw0)) < p.stall_turn:
            self.hist.clear(); return True
        return False
