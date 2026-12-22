"""Load a scene MJCF and put it in its starting state. House-agnostic: everything comes from the model.

A scene may carry custom numerics named `initial:<joint>` (written by tools/06_build_mjcf.py from the manifest's
`initial_value`). reset_scene() sets those joints' qpos after mj_resetData. qpos0 is NOT changed: MuJoCo measures
hinge/slide displacement as qpos - qpos0, so moving qpos0 would only relabel the closed pose.
"""
from __future__ import annotations

from pathlib import Path

import mujoco

INITIAL_PREFIX = "initial:"


def initial_state(model: mujoco.MjModel) -> dict[int, float]:
    """{qpos address: value} from every `initial:<joint>` numeric (hinge/slide joints only, clamped to the joint range)."""
    out = {}
    for i in range(model.nnumeric):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_NUMERIC, i) or ""
        if not name.startswith(INITIAL_PREFIX):
            continue
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name[len(INITIAL_PREFIX):])
        if j < 0 or model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        v = float(model.numeric_data[model.numeric_adr[i]])
        if model.jnt_limited[j]:
            v = min(max(v, model.jnt_range[j, 0]), model.jnt_range[j, 1])
        out[int(model.jnt_qposadr[j])] = v
    return out


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """mj_resetData, then the starting state of every movable part, then mj_forward."""
    mujoco.mj_resetData(model, data)
    for adr, v in initial_state(model).items():
        data.qpos[adr] = v
    mujoco.mj_forward(model, data)


def load_scene(path: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the scene and return (model, data) in its starting state."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    reset_scene(model, data)
    return model, data


def site_pos(model: mujoco.MjModel, data: mujoco.MjData, name: str):
    """World position of a named site, or None."""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    return None if i < 0 else data.site_xpos[i].copy()
