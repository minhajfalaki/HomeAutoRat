# Walking and navigation spec: Berkeley Humanoid Lite

Dec 18, 2026 · @minhaj

## Goal and decisions

The goal is for Berkeley Humanoid Lite to walk from any point to any other point inside the apartment built in Step 1, avoiding walls and furniture, while you watch it live in the web viewer.

- **Robot:** Berkeley Humanoid Lite. It is 0.8 m tall, weighs 16 kg, and has two 5-DOF arms with grippers. It was chosen because it is open hardware that could be built for real later.
- **Physics:** Python MuJoCo is the main path for development, planning and tests. The browser mode (MuJoCo WASM + ONNX) stays, for sharing. Both use the same MJCF.
- **One interface:** `walk(vx, vy, wz)` is the only way navigation reaches the robot. Navigation never touches joints, so the robot can be swapped later.
- **No house-specific code:** everything about the house comes from `model/apartment.xml` and `model/articulations.yaml`. This keeps a future “bring your own house” option open.
- **Order:** Phase 0 plumbing, then Phase 1 walking on a flat floor, then Phase 2 walking in the apartment, then Phase 3 point-to-point navigation using the simulator’s true pose.
- **Out of scope here:** camera perception and localisation, moving obstacles, manipulation and opening doors, and retraining the walking policy.

## Architecture

*Diagram: Navigation reaches the robot only through walk() (system layers · viewer, navigation, walk(), walker, two physics modes)*

Each layer talks only to the one next to it. Both physics modes load the same scene files, so a failure points at one layer and the robot can be swapped without touching navigation.

## Phase 0: Python backend streaming to the viewer

Done when the apartment scene, stepped in Python, shows up live in the existing viewer, and the browser-only mode from Step 1 still works.

1. **Environment:** use Python 3.10 (to match the Berkeley Humanoid Lite repo), managed with `uv`. Install `mujoco`, `numpy`, `onnxruntime` and `websockets` (or FastAPI). Add `torch` only if the walking policy turns out not to be ONNX.
2. **`sim/server.py`:**
   - Load a scene MJCF and step it in real time at the model timestep.
   - The first message after connecting lists the body names in order.
   - Every 1/30 s, send one binary Float32 frame holding position xyz and quaternion wxyz for each body, plus sim time.
   - A `--headless --speed max` flag runs faster than real time, for tests.
3. **Viewer:** add a “Physics source” switch, set to Local (the existing WASM mode) or Remote (`ws://localhost:8765`). In Remote mode the page stops stepping and only applies the received poses, using the same body-name to mesh map and the same axis helper as Step 1.
4. **Commands back on the same socket, as JSON:** `walk {vx, vy, wz}`, `goal {x, y, yaw}`, `stop`, `reset`, and `set_part {name, value}`. The server ignores unknown message types.
5. **HUD:** show the sim time, the real-time factor, and the connection status.
6. **Debugging:** keep `python -m mujoco.viewer` for looking at contacts and joints. Note in the README how to open the same scene in it.

## Phase 1: Berkeley Humanoid Lite walking on command

Done when `walk(vx, vy, wz)` keeps the robot walking on a flat floor for 60 s without falling, with a random command every 3 s. This must work in Python, and the same policy must walk in the browser.

1. **Clone the repo with submodules** (`git clone --recursive`). The code is MIT-licensed and the robot assets are CC BY-SA 4.0. Keep the assets in their own folder with that licence file and attribution, and never relicense them.
2. **Inspect the body.** Find the MJCF in `source/berkeley_humanoid_lite_assets/`. Load it on a flat floor and watch it fall. Then pin the base and sweep every joint. Record joint and actuator names, joint order, limits and timestep in `docs/robot_notes.md`.
3. **Run their sim2sim with keyboard input:** `uv run ./scripts/sim2sim/play_mujoco.py --config ./configs/policy_latest.yaml`. It normally reads a USB gamepad, but this project uses the keyboard. Inside, joystick and policy threads talk to the MuJoCo physics thread over UDP. Swap only the gamepad reader for a keyboard reader (W/S forward and back, A/D sideways, Q/E turn, space to stop) and leave the rest of the script unchanged. Confirm it walks before going further.
4. **Write the policy contract.** Read the config and code, and record all of the following in `docs/policy_contract.md`. Take every value from the config, never from memory. The paper reports 25 Hz on the real robot, but use what the config says.
   - policy file format
   - policy rate
   - physics timestep
   - PD gains
   - default joint positions
   - observation order and scaling (base angular velocity, projected gravity, joint positions and velocities, velocity command, previous action)
   - action scaling
   - joint order

   Stop here for owner review.
5. **`robot/walker.py`:** one loop, with no UDP and no gamepad.
   - At each policy tick: build the observation, run the policy, set joint targets. PD runs at the physics rate.
   - Expose `walk(vx, vy, wz)`, `stop()` and `state()`, where state gives base pose, velocity and a `fallen` flag.
   - Clamp commands to the policy’s trained range and rate-limit how fast they change.
6. **Parity test:** feed recorded observations to both their pipeline and `walker.py`. The actions must match to within 1e-5.
7. **Falls:** the robot counts as fallen if base height drops below 60% of standing height or tilt goes over 45°. When fallen, stop and report. `reset()` puts it back standing at the spawn point.
8. **ONNX:** export to ONNX (unless it already is), with fixed input and output names. Check that `onnxruntime` gives the same output as the original.
9. **Browser:** run the same ONNX file with `onnxruntime-web` and port the observation builder to TypeScript. Look at how mjswan does this before writing your own. Control with WASD to move, Q and E to turn, and an on-screen joystick on phones.

## Phase 2: Walking inside the apartment

Done when you can drive the robot by keyboard or joystick from the spawn point into every room and the balcony and back, with no falls, in both Python and browser modes.

1. **Scene file:** create `model/scene_bhl_apartment.xml`. It includes `apartment.xml` and the robot MJCF, and places the robot’s root at the `robot_spawn` site. It leaves out the test actuators file.
2. **Masses:** fill in the estimated masses in the manifest. Doors are 15–25 kg, cupboard doors 2–5 kg. Keep the default damping.
3. **Starting state:** add `initial` (`open` or `closed`) and `initial_value` to each manifest part. In this spec, every interior door and the balcony slider start fully open, and cupboards and drawers start closed.
4. **Floor check:** list every height change over 5 mm (bathroom step, balcony sill, rugs) with its height in `docs/floor_report.md`. Walk the robot over each one and record pass or fail. Stop here for owner review.
5. **Doorways:** compare the robot’s width, arms included, with each doorway’s clear width when open. Add the result to the floor report.
6. **Feet:** match foot–floor friction to the value the policy was trained with, and check that feet don’t sink or slide.
7. **Viewer:** add a follow-camera mode that tracks the robot.

## Phase 3: Any point to any point

Done when you click a spot on the floor and the robot walks there without touching anything, using the simulator’s true pose, and the automated test suite passes. All code lives in a house-agnostic `nav/` package that uses only numpy.

1. **Occupancy grid:**
   - Build it from collision geoms only, leaving out the robot and the floor.
   - Take the height band from 0.05 m to robot height + 0.1 m and rasterise it at 0.05 m per cell.
   - Movable parts use their current joint values. When a part moves, rebuild the grid, cached by a hash of the joint state.
2. **Inflation:** inflate obstacles by the robot’s radius (half its widest horizontal extent when standing, arms included) plus 0.05 m. Add a cost gradient out to 0.3 m beyond that, so paths keep to the middle.
3. **Global planner:**
   - Use 8-connected A\* on the cost grid.
   - Shortcut the path by line of sight, then resample it every 0.1 m.
   - A failure returns a reason: `start_blocked`, `goal_blocked` or `no_path`.
4. **Goal snapping:** if a click lands inside an inflated obstacle, move the goal to the nearest free cell within 0.3 m. Otherwise reject the goal.
5. **Follower (pure pursuit):**
   - Look 0.3–0.5 m ahead, scaling with speed.
   - Start with a top speed of 0.3 m/s and slow down on curves.
   - Turn in place when the heading error is over 60°.
   - Use `vy` only for small corrections.
   - Ramp every command with acceleration limits.
6. **Arrival:** once within 0.10 m of the goal, stop moving forward, turn to the goal heading to within 5°, then stop.
7. **Pose source:** use a `PoseSource` interface. For now `GroundTruthPose` reads `qpos`; Phase 4 later swaps in an estimator without changing anything else.
8. **Watchdog:** if the robot moves less than 0.1 m in 5 s, stop and report `stuck`. A fall reports `fell`.
9. **Web UI:**
   - Tap to set a goal, or drag to set it with a heading.
   - Toggles for the grid, inflation and path overlays, plus the look-ahead point.
   - A status line: planning, walking, arrived, unreachable, stuck or fell.
10. **Test suite (`tools/nav_eval.py`):** runs headless and faster than real time.
    - 100 random start and goal pairs in free space, with a fixed seed.
    - Named cases: room to room, through every doorway, around the largest furniture, the narrowest corridor, a goal behind a closed door (must report unreachable within 2 s) and a goal inside furniture.
    - Measure success rate, contacts with walls or furniture, falls, path length versus A\* length, and time.
    - Output a CSV, a summary, and a top-down plot of every failure.

The browser-only share mode doesn’t need navigation in this spec. Keep the algorithms small and pure so they can later be ported to TypeScript or run with Pyodide.

## Acceptance checklist

The agent ticks each item with evidence (a log, plot or short screen recording) in `docs/report.md`.

- [ ] Python scene streams live to the viewer, and the Local/Remote switch works
- [ ] Their sim2sim walks with keyboard input, with only the input reader changed
- [ ] `docs/policy_contract.md` is complete and reviewed by the owner
- [ ] Parity test: our walker’s actions match theirs to within 1e-5
- [ ] 60 s of random walk commands on a flat floor with no fall, in Python
- [ ] The same ONNX policy walks in the browser with keyboard and phone joystick
- [ ] Robot reaches every room and the balcony by teleop, with no falls
- [ ] `docs/floor_report.md` lists every step and doorway with pass or fail
- [ ] Clicking a goal makes the robot walk there and turn to the goal heading
- [ ] Unreachable goals are reported within 2 s, not wandered toward
- [ ] `nav_eval.py`: at least 95% success on reachable pairs, zero contacts with walls or furniture, zero falls
- [ ] No room names or coordinates from this apartment appear in `nav/`, `robot/` or `sim/`

## Agent working rules

1. Stop for owner review at three gates: the policy contract (Phase 1, step 4), the floor report (Phase 2, step 4), and the first `nav_eval.py` results.
2. Use one branch and one pull request per phase. Put recordings or plots in the PR description.
3. Don’t change the robot model or retrain the policy. If walking fails, report it with a recording instead of tuning around it.
4. Don’t edit Step 1 outputs by hand. A change to the house goes through `articulations.yaml` and the Step 1 scripts.
5. Keep code house-agnostic. `nav/`, `robot/` and `sim/` read only the scene file and the manifest, so the same code can later run in someone else’s house.
6. Keep the Berkeley Humanoid Lite assets under their CC BY-SA 4.0 licence, with attribution, in a separate folder.
7. Never commit `raw/` or any geometry from neighbouring units.

## Sources

- [Berkeley Humanoid Lite repository](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite) (structure and licences read from its [README mirror](https://gitee.com/zhang_xiaomou/berkeley-humanoid-lite))
- [Berkeley Humanoid Lite docs: Sim2sim validation](https://berkeley-humanoid-lite.gitbook.io/docs/getting-started-with-software/sim2sim-validation)
- [Demonstrating Berkeley Humanoid Lite (paper)](https://arxiv.org/html/2504.17249v1): size, mass, arms, policy observations, 25 Hz policy rate
- [MuJoCo JavaScript bindings](https://raw.githubusercontent.com/google-deepmind/mujoco/main/wasm/README.md)
- [mjswan](https://pypi.org/project/mjswan/0.5.1/): MuJoCo WASM + ONNX Runtime + three.js in the browser
