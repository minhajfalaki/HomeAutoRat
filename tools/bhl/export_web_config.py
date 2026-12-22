"""Write web/src/walk/policy_humanoid.json from upstream's configs/policy_humanoid.yaml (the browser walker reads this, not YAML).

    uv run python tools/bhl/export_web_config.py

Generated file: do not edit by hand. Values are copied verbatim from the config, as for robot/walker.py.
"""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "third_party/Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml"
DST = ROOT / "web/src/walk/policy_humanoid.json"
KEYS = ["num_joints", "num_observations", "num_actions", "action_indices", "joints", "joint_kp", "joint_kd", "effort_limits",
        "default_joint_positions", "action_scale", "action_limit_lower", "action_limit_upper", "policy_dt", "physics_dt"]

cfg = yaml.safe_load(open(SRC))
out = {"_generated_by": "tools/bhl/export_web_config.py from third_party/Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml"}
out.update({k: cfg[k] for k in KEYS})
DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", DST)
