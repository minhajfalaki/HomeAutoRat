# sim/ — Python MuJoCo backend (Phase 0)

Steps a scene MJCF in real time and streams body poses to the web viewer. Knows nothing about a particular house.

```
uv sync                                  # Python 3.11 venv from pyproject.toml
uv run python -m sim.server              # ws://localhost:8765, robot in the house of config/house.yaml
uv run python -m sim.server --house NAME # another house: a folder in houses/, or a path (docs/house/STANDARD.md)
cd web && npm run dev                    # then open  http://localhost:5173/?physics=remote
                                         # (or use the "Physics source" switch in the top-right panel)
```

Options: `--scene PATH`, `--port N`, `--speed X` (real-time multiple), `--headless --speed max --seconds N` (no socket; prints the real-time factor).

Protocol: see the header of `server.py`. Commands (JSON): `walk`, `goal`, `stop`, `reset`, `set_part`; unknown types are ignored. If the scene has a free-joint root (a robot), the server steps it with `robot.walker.Walker` (`walk` {vx, vy, wz} / `stop`), resets with `sim.scene.reset_scene` (applies the scene's `initial:<joint>` numerics) and sends a 5 Hz `state` message (fallen, cmd, pos, yaw, tilt, torso height). The door test scene: `--scene houses/NAME/build/scene_test.xml`.

Navigation (SPEC_NAV Phase 3): `goal` {x, y, yaw|null} hands the robot to `nav.navigator.Navigator`, built from the scene and the house package (passage doors in `house.yaml`, and the boxes of `tight_passages.yaml` where the arms may brush, decision 61) by `sim/nav_bridge.py` (about 3 s at start-up; `--no-nav` skips it). Teleop `walk`, `stop` and `reset` cancel it. The server sends `nav` with every `state`, and `nav_path` and `nav_grid` when they change (`nav_grid` on request too). Browser: Remote mode, G key or the Goal button, tap the floor (drag for a heading). Test: `web/tests/nav_remote.mjs`. Evaluation: `tools/nav_eval.py`. Replay an evaluation case live: `place` {x, y, yaw, parts, goals, settle_ticks} resets the scene, sets doors and stands the robot at a point; the goals are given on the same policy ticks as `tools/nav_eval.py`, so the run is step-for-step the recorded one (`tools/nav_replay.py <case>`). Each `state` message lists the robot's contacts since the last one, marked allowed (arm in a doorway zone) or counted; the viewer's nav line shows them.

**Pose source (4f):** with the default scene and navigation on, the server navigates on the estimate (`config/nav.yaml`, `pose_source`; sensor scene; about 0.3x real time here). `--pose truth` navigates on the true pose; use it for `tools/nav_replay.py` and `tools/tour_remote.py`.

Room tour through the server (teleop check): `uv run python tools/tour_remote.py [--url ws://localhost:8765] [--only NAME]`.

Debugging contacts and joints in MuJoCo's own viewer, same scene:
```
uv run python -m mujoco.viewer --mjcf=houses/NAME/build/scene_robot.xml
```
