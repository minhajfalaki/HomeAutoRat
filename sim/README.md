# sim/ — Python MuJoCo backend (Phase 0)

Steps a scene MJCF in real time and streams body poses to the web viewer. Knows nothing about a particular house.

```
uv sync                                  # Python 3.10 venv from pyproject.toml
uv run python -m sim.server              # ws://localhost:8765, scene = model/scene_test.xml
cd web && npm run dev                    # then open  http://localhost:5173/?physics=remote
                                         # (or use the "Physics source" switch in the top-right panel)
```

Options: `--scene PATH`, `--port N`, `--speed X` (real-time multiple), `--headless --speed max --seconds N` (no socket; prints the real-time factor).

Protocol: see the header of `server.py`. Commands (JSON): `walk`, `goal`, `stop`, `reset`, `set_part`; unknown types are ignored. Only `set_part` and `reset` act until the walker exists (Phase 1).

Debugging contacts and joints in MuJoCo's own viewer, same scene:
```
uv run python -m mujoco.viewer --mjcf=model/scene_test.xml
```
