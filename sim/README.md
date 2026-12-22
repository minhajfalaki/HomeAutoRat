# sim/ — Python MuJoCo backend (Phase 0)

Steps a scene MJCF in real time and streams body poses to the web viewer. Knows nothing about a particular house.

```
uv sync                                  # Python 3.11 venv from pyproject.toml
uv run python -m sim.server              # ws://localhost:8765, scene = model/scene_bhl_apartment.xml (robot + apartment)
cd web && npm run dev                    # then open  http://localhost:5173/?physics=remote
                                         # (or use the "Physics source" switch in the top-right panel)
```

Options: `--scene PATH`, `--port N`, `--speed X` (real-time multiple), `--headless --speed max --seconds N` (no socket; prints the real-time factor).

Protocol: see the header of `server.py`. Commands (JSON): `walk`, `goal`, `stop`, `reset`, `set_part`; unknown types are ignored. If the scene has a free-joint root (a robot), the server steps it with `robot.walker.Walker` (`walk` {vx, vy, wz} / `stop`), resets with `sim.scene.reset_scene` (applies the scene's `initial:<joint>` numerics) and sends a 5 Hz `state` message (fallen, cmd, pos, yaw, tilt, torso height). The door test scene: `--scene model/scene_test.xml`.

Room tour through the server (teleop check): `uv run python tools/tour_remote.py [--url ws://localhost:8765] [--only NAME]`.

Debugging contacts and joints in MuJoCo's own viewer, same scene:
```
uv run python -m mujoco.viewer --mjcf=model/scene_bhl_apartment.xml
```
