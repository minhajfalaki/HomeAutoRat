# Upstream sim2sim helpers (Phase 1)

Upstream (`third_party/Berkeley-Humanoid-Lite`, a git submodule; MIT code, CC BY-SA 4.0 assets) is never edited.

One environment for the whole project (Python 3.11): `py -3.12 -m uv sync` (or `uv sync`), then `uv run ...`.

    uv run python tools/bhl/setup_upstream.py        # fetch submodules over HTTPS, rebuild work/bhl_run
    cd work/bhl_run
    set BHL_REPO=E:\Roborat\third_party\Berkeley-Humanoid-Lite
    ..\..\.venv\Scripts\python.exe ..\..\tools\bhl\play_keyboard.py --config ./configs/policy_humanoid.yaml
    ..\..\.venv\Scripts\python.exe ..\..\tools\bhl\headless_check.py configs/policy_humanoid.yaml 0.5 0 0 10   # cfg vx vy wz seconds
    ..\..\.venv\Scripts\python.exe ..\..\tools\bhl\robot_sweep.py                                               # writes docs/robot_notes.md

- `setup_upstream.py`: submodule fetch (HTTPS) and the mirror. The upstream MJCF paths do not resolve as shipped, so the
  scripts run from `work/bhl_run` (gitignored, generated, safe to delete): MJCF xml files, STLs under `assets/merged/`,
  `configs/`, `checkpoints/`.
- `keyboard_se2.py`, `play_keyboard.py`: keyboard stand-in for `Se2Gamepad`; W/S forward/back, A/D sideways, Q/E turn,
  SPACE stop. A key sets that axis to full and it stays until released by tapping it again or SPACE (a console reports
  presses, not releases). Windows console only. Click the terminal, not the MuJoCo window, so keys reach it.
- `headless_check.py`: upstream `MujocoSimulator` + `RlController`, no viewer, constant command.
- `robot_sweep.py`: step 2 inspection; regenerates `docs/robot_notes.md`.
