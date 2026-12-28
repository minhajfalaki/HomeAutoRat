"""Contact accounting in three classes (SPEC_CHANGING_HOME 5a.6), looked at after every physics step. Scoring only: it reads the
simulator's truth and nothing on the robot may use it.

    log = ContactLog(scene_nav)          # sim.nav_bridge.SceneNav
    each physics step:  log.step()       # after mj_step
    each policy tick:   log.tick()       # -> classes touched during this tick
    log.summary()

Classes, by what the robot touched (walkable floor never counts):
  new_obstacle   a body the caller declared as not part of the house (SceneNav(new_bodies=...))
  static_house   anything else fixed to the world
  movable_part   a part on a house joint (doors, drawers). For each one also how far it went from where it stood just before the
                 robot first touched it, at the furthest and at the end: degrees for a hinge, metres for a slide.
Counts are policy ticks in which the class was touched at any physics step.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

CLASSES = ("new_obstacle", "static_house", "movable_part")


class ContactLog:
    def __init__(self, sn):
        m = sn.m
        self.m, self.d = m, sn.d
        self.robot = np.zeros(m.ngeom, bool); self.robot[list(sn.robot.geoms)] = True
        self.cls = np.full(m.ngeom, 1)                                    # static_house
        self.cls[list(sn.new_geoms)] = 0
        self.cls[list(sn.movable_geoms)] = 2
        self.cls[list(sn.floor_geoms)] = -1
        self.ticks = dict.fromkeys(CLASSES, 0); self.pairs: dict = {c: {} for c in CLASSES}
        self.first_t: dict = {}
        self.moved: dict = {}                                             # joint -> [q before the first touch, max |q - q0|]
        self._q_prev = self.d.qpos.copy()
        self._now: set = set()

    def _name(self, b: int) -> str:
        return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "static"

    def step(self) -> None:
        m, d = self.m, self.d
        if d.ncon:
            g = d.contact.geom
            r = self.robot[g]
            other = np.where(r[:, 0], g[:, 1], g[:, 0]); rob = np.where(r[:, 0], g[:, 0], g[:, 1])
            for i in np.nonzero((r[:, 0] != r[:, 1]) & (self.cls[other] >= 0))[0]:
                og = int(other[i]); c = CLASSES[self.cls[og]]
                wb = int(m.body_weldid[m.geom_bodyid[og]]) if c == "movable_part" else int(m.geom_bodyid[og])
                self._now.add((c, f"{self._name(m.geom_bodyid[rob[i]])}->{self._name(wb)}"))
                self.first_t.setdefault(c, float(d.time))
                if c == "movable_part" and m.body_jntnum[wb]:
                    j = int(m.body_jntadr[wb])
                    if j not in self.moved:
                        self.moved[j] = [float(self._q_prev[m.jnt_qposadr[j]]), 0.0]
        for j, e in self.moved.items():
            e[1] = max(e[1], abs(float(d.qpos[m.jnt_qposadr[j]]) - e[0]))
        self._q_prev[:] = d.qpos

    def tick(self) -> set:
        """Close the tick: the (class, pair) set touched since the last call."""
        now, self._now = self._now, set()
        for c in {c for c, _ in now}:
            self.ticks[c] += 1
        for c, p in now:
            self.pairs[c][p] = self.pairs[c].get(p, 0) + 1
        return now

    def summary(self) -> dict:
        m = self.m; moved = {}
        for j, (q0, far) in self.moved.items():
            hinge = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            k = math.degrees(1.0) if hinge else 1.0
            moved[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = dict(
                unit="deg" if hinge else "m", max=round(k * far, 1 if hinge else 3),
                end=round(k * (float(self.d.qpos[m.jnt_qposadr[j]]) - q0), 1 if hinge else 3))
        return dict(ticks=dict(self.ticks), pairs=self.pairs, moved=moved, first_t={k: round(v, 3) for k, v in self.first_t.items()})
