"""config/robot.yaml: every robot's speeds reach navigation and stay inside what the walker accepts.

    .venv/Scripts/python.exe tests/test_robot_config.py       (or pytest)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nav.follower import FollowerParams
from robot.walker import CMD_LIMIT, ROBOTS, PolicyRunner, robot_entry
from sim.nav_bridge import SceneNav


def test_every_robot():
    cfg = yaml.safe_load(open(ROBOTS, encoding="utf-8"))
    assert cfg["robot"] in cfg["robots"]
    for name in cfg["robots"]:
        e = robot_entry(name)
        PolicyRunner(e["policy_config"], None, e["hold"])                 # raises if the entry does not fit the policy
        p = SceneNav.nav_params(SimpleNamespace(walker=SimpleNamespace(follower=e["follower"]))).follower
        assert all(getattr(p, k) == v for k, v in e["follower"].items()), name
        assert 0 < p.v_min <= p.v_max <= CMD_LIMIT[0] and 0 < p.turn_wz_min <= p.turn_wz_max <= CMD_LIMIT[2], name


def test_the_old_robot_is_unchanged():
    assert robot_entry("humanoid")["follower"] == {} and FollowerParams().v_min == 0.2


if __name__ == "__main__":
    test_every_robot(); test_the_old_robot_is_unchanged(); print("robot config: ok")
