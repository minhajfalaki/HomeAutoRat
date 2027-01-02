"""Crossing floor steps (sills, raised floors) squarely. House-agnostic: it knows only the map's step edges.

On a bench with a 26 mm sill the walking policy never fell within 20 deg of square (0 of 300), and fell more and more beyond: 6% at 45 deg, 13% at 60 deg. All falls of the real planner
and follower came out of a tight bend that ended on the sill. Just after a step the robot also lurches forward, whatever it is told.

So a route gets, at every step it crosses, one straight piece square to the edge: a run-in, the step, and a landing, all on free floor (`square`). The follower lines up with the piece
before it walks it and does not turn on the spot while on it (nav/follower.py). Where no such piece fits, the route stays as it was planned.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from nav.planner import PlanResult, path_length, plan, resample, segment_cost

LENGTHS = ((0.45, 0.50), (0.35, 0.40), (0.30, 0.30))     # m before and after the middle of the step: the longest that fits (tuning: bench seed 38)
LEAN = (0, 8, -8, 15, -15)       # deg off square, tried in this order: narrow, staggered openings have no square way through
SIDE = 0.6                       # m: how far along the edge a better place is looked for
ROOM = ((0.45, 0.35), (0.45, 0.25))     # m: the robot rolls on up to 0.45 past a landing it has to turn or stop at; a disc of the second number must miss everything there. If no place has that, the
                                 # route stays as planned: it then curves away from what is there, a square one runs into it (tuning: box bench seeds 41, 44)
AROUND = 0.3                     # m of edge that gives its direction
NARROW = 0.075                   # m: half the width of a sill up to which LENGTHS hold as they are; a wider one gets a longer piece, by what it is wider
MAX_EXTRA = 2.0                  # m: a square crossing that makes the way longer than this is not taken


def _first(nm, path: np.ndarray):
    """(middle, unit normal in walking direction, unit tangent, how much wider than a narrow sill it is to each side) of the first step a path crosses, or None."""
    q = resample(path, nm.spec.res / 2) if len(path) > 1 else path
    iy, ix = nm.spec.cell_of(q[:, 0], q[:, 1]); hit = np.flatnonzero(nm.step_edges[iy, ix])
    if not len(hit):
        return None
    ds = nm.spec.res / 2; end = hit[0]
    for i in hit[1:]:
        if (i - end) * ds > AROUND:
            break
        end = i
    c = q[hit[0]:end + 1].mean(0); ey, ex = np.nonzero(nm.step_edges); near = np.hypot(*(np.stack(nm.spec.centre_of(ey, ex), 1) - c).T) < AROUND
    G = nm.step_slope[ey[near], ex[near]]; val, vec = np.linalg.eigh(G.T @ G)
    if len(G) < 4 or val[0] > 0.2 * val[1]:                                     # a corner, no clear direction
        return None
    n = vec[:, 1]; t = np.array([-n[1], n[0]]); k = int(AROUND / ds); go = q[min(end + k, len(q) - 1)] - q[max(hit[0] - k, 0)]
    return c, n if n @ go >= 0 else -n, t, max(0.0, float(np.abs((q[hit[0]:end + 1] - c) @ n).max()) - NARROW)


def _clear(nm, cm, a, b, body) -> bool:
    p = a + (b - a) * np.linspace(0, 1, 12)[:, None]; iy, ix = nm.spec.cell_of(p[:, 0], p[:, 1]); ok = nm.spec.inside(iy, ix); return bool(np.all(ok)) and bool((cm.dist[iy, ix] > body).all())


def _piece(nm, cm, c, n, t, wide, goal):
    """The straight piece (from, to) across this step, or None."""
    there = float((goal - c) @ n); w = 3 + math.ceil(wide / nm.spec.res)
    for (roll, body), lean, (before, after) in ((o, g, l) for o in ROOM for g in LEAN for l in LENGTHS):
        before += wide; after += wide
        u = math.cos(math.radians(lean)) * n + math.sin(math.radians(lean)) * t
        for off in sorted(np.arange(-SIDE, SIDE + 0.01, 0.025), key=abs):
            m = c + off * t; a, b = m - before * u, m + after * u
            if there < after:                                                   # the goal is in the landing: square to it
                if there < 0.1 + wide:
                    return None
                m = c + ((goal - c) @ t) * t; a, b = m - before * n, goal
            iy, ix = nm.spec.cell_of(*m); ay, ax = nm.spec.cell_of(*a)
            if nm.spec.inside(ay, ax) and not cm.blocked[ay, ax] and math.isfinite(segment_cost(cm, a + (b - a) * 0.02, b)) and nm.step_edges[max(iy - w, 0):iy + w + 1, max(ix - w, 0):ix + w + 1].any() and _clear(nm, cm, b, b + roll * (b - a) / np.hypot(*(b - a)), body):
                return a, b
            if there < after:                                                   # its place is given: nothing to look for along the edge
                break
    return None


def square(nm, cm, r: PlanResult, step: float = 0.1, on=None) -> PlanResult:
    """The same route with every step crossed squarely where that is possible. `lines` of the result: the straight pieces. on: the end of the straight piece the robot is walking now; it
    is kept if it is still free. From a stand right at a step the route stays as it is: there is no room to line up, no such start fell on the bench, and in a narrow doorway a forced straight
    line put the arms on the frame more often."""
    if not r.ok or len(r.path) < 2 or not nm.step_edges.any():
        return r
    goal = r.path[-1]; done = []; lines = []; rest = r.path
    for _ in range(4):
        f = _first(nm, rest)
        if f is None:
            break
        near = rest is r.path and float((rest[0] - f[0]) @ f[1]) > -LENGTHS[0][0] - f[3]
        if near and on is not None and (np.asarray(on) - f[0]) @ f[1] > 0 and math.isfinite(segment_cost(cm, rest[0] + (on - rest[0]) * 0.02, on)):
            p = rest[0], np.asarray(on, float)
        elif near and np.hypot(*(rest[0] - f[0])) < 1.5 * LENGTHS[0][0] + f[3]:      # close to the edge but further along it there is room
            break
        else:
            p = _piece(nm, cm, *f, goal)
        if p is None:
            break
        a, b = p; lead = rest[:1]
        if np.hypot(*(a - rest[0])) > 1e-6:
            q = plan(cm, rest[0], a, 0.3, step)
            if not q.ok or q.goal_snapped > 0 or _first(nm, q.path) is not None:   # the way to the run-in must not cross a step itself
                break
            lead = q.path
        tail = np.array([b])
        if np.hypot(*(goal - b)) > 1e-6:
            q = plan(cm, b, goal, 0.3, step)
            if not q.ok:
                break
            tail = q.path
        done += [lead, resample(np.array([lead[-1], b]), step)[1:-1]]; lines.append((lead[-1].copy(), b.copy())); rest = tail
        if len(rest) < 2:
            break
    if not lines:
        return r
    path = np.vstack([*done, rest]); L = path_length(path)
    return r if L > r.length + MAX_EXTRA else dataclasses.replace(r, path=path, length=L, lines=lines)
