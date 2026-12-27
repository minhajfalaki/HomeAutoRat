"""sim/supervisor.py (SPEC_PERCEPTION 4f steps 2-3): the uncertainty rules, the safety stop and 'lost', around a real Navigator
with a stub map and follower.

    .venv/Scripts/python.exe tests/test_supervisor.py       (or pytest)
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.follower import FollowerParams
from nav.navigator import NavParams
from sim.supervisor import Rules, Supervisor


class Follower:
    def __init__(self, p, step=False):
        self.p, self.step = p, step

    def near_step(self):
        return self.step


class Nav:
    """The parts of nav.navigator.Navigator the supervisor touches."""

    def __init__(self, step=False):
        self.p = NavParams(); self.status, self.reason = "walking", ""
        self.follower = Follower(self.p.follower, step); self.events = []; self.t_last_check = 0.0
        self.updates = 0; self.cancelled = 0; self.goals = 0

    def set_goal(self, x, y, yaw, t=0.0):
        self.status = "walking"; self.goals += 1
        return self.status

    def cancel(self):
        self.status = "idle"; self.follower = None; self.cancelled += 1

    def update(self, t, dt):
        self.updates += 1


def make(step=False, **state):
    s = dict(sigma=0.02, lost=False, tof=math.inf)
    s.update(state)
    nav = Nav(step)
    return nav, Supervisor(nav, Rules(), sigma=lambda: s["sigma"], lost=lambda: s["lost"], tof=lambda: s["tof"]), s


def test_sigma_rules():
    nav, sup, s = make()
    base = FollowerParams()
    sup.update(0.0, 0.04)
    assert nav.follower.p.v_max == base.v_max and nav.updates == 1
    s["sigma"] = 0.12
    sup.update(0.1, 0.04)
    assert nav.follower.p.v_max == max(base.v_max / 2, base.v_min) and nav.status == "walking"
    s["sigma"] = 0.05
    sup.update(0.2, 0.04)
    assert nav.follower.p.v_max == base.v_max                     # back to full speed
    s["sigma"] = 0.21
    sup.update(0.3, 0.04)
    assert nav.status == "uncertain" and nav.cancelled == 1 and nav.updates == 3


def test_no_slowing_at_a_floor_step():
    nav, sup, _ = make(step=True, sigma=0.15)
    sup.update(0.0, 0.04)
    assert nav.follower.p.v_max == FollowerParams().v_max


def test_tof_stops_only_in_the_walking_direction():
    for cmd, stops in (((0.3, 0.0, 0.0), True), ((0.3, 0.05, 0.0), True), ((-0.3, 0.0, 0.0), False), ((0.0, 0.3, 0.0), False),
                       ((0.0, 0.0, 0.8), False), ((0.02, 0.0, 0.8), False)):
        nav, sup, _ = make(tof=0.12)
        sup.update(0.0, 0.04, cmd)
        assert (nav.status == "blocked") == stops, (cmd, nav.status)
    nav, sup, _ = make(tof=0.16)
    sup.update(0.0, 0.04, (0.3, 0.0, 0.0))
    assert nav.status == "walking"


def test_lost_stops_and_refuses_goals():
    nav, sup, s = make(lost=True)
    sup.update(0.0, 0.04)
    assert nav.status == "lost" and nav.cancelled == 1
    assert sup.set_goal(1.0, 1.0) == "lost" and nav.goals == 0
    s["lost"] = False
    assert sup.set_goal(1.0, 1.0) == "walking" and nav.goals == 1


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print(f"{name}: OK")
