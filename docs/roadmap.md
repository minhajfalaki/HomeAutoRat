# Home humanoid robot roadmap

Dec 24, 2026 · @minhaj

## Vision

The goal is for anyone to bring in a 3D model of their home and their objects, train an open-source humanoid to do useful household tasks there, and then build that robot for real: 3D-printed parts, bought motors, and the trained “brain” running on board or in the cloud.

The work gets there in small phases. Each one proves one risky assumption before the next builds on it. Today the robot lives in one simulated apartment (the owner’s). The project is shared through a GitHub repo that people clone and run locally. A live hosted page comes later, once there is demand for one.

## Where things stand

The simulated apartment, walking, navigation and camera-based localisation are done. Phase 5 is next.

| Stage | What it delivered | Spec |
| --- | --- | --- |
| Step 1a–1d | Apartment cut from the floor GLB; doors, cupboards and drawers articulated; press-and-hold test page | `SPEC.md` |
| Phase 0 | Python MuJoCo backend streaming live to the three.js viewer | `SPEC_NAV.md` |
| Phase 1 | Berkeley Humanoid Lite walking on `walk(vx, vy, wz)`, keyboard-driven | `SPEC_NAV.md` |
| Phase 2 | Robot walking inside the apartment; floor and doorway report | `SPEC_NAV.md` |
| Phase 3 | Tap a goal and the robot walks there: occupancy grid, A\*, pure pursuit, test suite. 91% at its gate; 97–98% after the Phase 4a fixes | `SPEC_NAV.md` |
| Phase 4 | Simulated D435i, IMUs, ToF and foot sensors; fusion filter with map matching; navigation on the estimate at 96–98% success, within 5 cm and 2° on every recorded walk | SPEC\_PERCEPTION.md |

The public GitHub Pages site shows Step 1 and walking only. Navigation runs from a clone of the repo.

## Roadmap

Phases 4 to 10 take the robot from navigating one simulated flat to a kit anyone can build for their own home. Building the real robot runs alongside, as a parallel track.

| Phase | What gets built | What it proves | Status |
| --- | --- | --- | --- |
| 4 | Simulated stereo camera and IMU (matching real parts), localisation in the known flat | The robot works without the simulator telling it where it is | Done |
| 5 | Local costmap from depth, replanning, recovery from moved chairs and dropped boxes | It copes with a home that changes | Designing |
| 6 | A second house run through the whole pipeline | Nothing is secretly tied to the owner’s flat | Not started |
| 7 | Door opening by the handle (latch, break force), picking objects, bring-your-own object with mass and friction presets | It can do useful work, not just walk | Not started |
| 8 | Skills with one standard shape (preconditions, inputs, success check, timeout), trained on a rented GPU for a given house | Skills can be trained for any house | Not started |
| 9 | Real robot walking and navigating in the real flat; sim-versus-real log | The simulation matches reality closely enough | Not started |
| 10 | Downloadable robot kit (print files, parts list, policies, house data), skill library, live hosted page | Other people can do what the owner did | Not started |
| Parallel | Build the physical Berkeley Humanoid Lite, starting once Phase 5 works | Hardware is ready when Phase 9 starts | Not started |

## Why this order

- **Perception comes before anything fancier.** A real robot has no simulator telling it where it is, so every later phase depends on Phase 4.
- **The second house comes early (Phase 6).** Supporting any home is the platform’s central claim. Testing it while the robot only walks and navigates is cheap; after manipulation is built on top, it is expensive.
- **The hardware build overlaps Phases 6–8.** Printing parts and assembling actuators takes weeks, so starting after Phase 5 means hardware is ready for Phase 9.
- **Where the brain runs is decided in Phase 9, with measurements.** Balance must run on the robot. Perception and planning could run on a home PC or in the cloud, and real latency and cost decide which.
- **The live page comes last.** By then it is clear what people want from it, and the Python websocket design means hosting is a deployment job, not a rewrite.

## Standing rules for every phase

1. **One spec per phase,** handed to the coding agent, with review gates where the agent stops and waits for approval.
2. **One branch per phase,** merged into `main` only after the owner approves its last gate.
3. **Python is the lab, the web page is the showroom.** Develop and test in Python. The browser gets only small runtime pieces, or recorded replays of the heavy ones.
4. **Everything about a house is data, never code:** the scene file, the manifest, the map, object presets and trained skills. Code must never name a room or a coordinate.
5. **The robot is reached only through its interfaces** (`walk()` today, skills later), so the robot can change without rewriting the layers above it.
6. **From Phase 6 on, every phase ends with a “works in house #2?” check.**
7. **From Phase 9 on, log every mismatch** between the simulation and the real flat.
8. **Safety before the real robot moves at home:** an emergency stop, torque limits, and a speed cap near people.
9. **Privacy:** the raw floor file and neighbouring units never enter the repo. Decide whether the real flat layout is published before others clone.

## Decisions made so far

Newest first. Add a row whenever a decision changes the plan.

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-27 | Phase 4 accepted: within 5 cm and 2° on every recorded walk; navigation on the estimate 96–98% over 3 seeds, with one fall and one 2-tick contact. Open: arms pushing passive doors, ToF stop too short at 0.4 m/s, filter overconfident without the camera, height overconfidence. | The main goal is met; the remaining failures feed Phase 5 |
| 2026-12-24 | Phase 3 gate accepted at 91% (target 95%); Phase 4a accepted at 97% true pose and 94% with 5 cm, 2° noise | Remaining failures are mostly arms on door leaves; better handled with live sensing than more tuning |
| 2026-12-24 | Phase 4 design: simulate a RealSense D435i with real stereo matching (left and right images in, depth out), plus foot contact sensors, short-range ToF sensors and a separate torso IMU. No 3D lidar. Localise against the known house map first, with SLAM later. Target: 5 cm and 2° over a full walk. | Affordable real parts; sim errors that match the real camera; the house model is already known. NVIDIA GPU available for rendering. |
| 2026-12-24 | No live hosted page for now. People clone the repo; the GitHub page stays a Step 1 + walking snapshot. | Most of the work is in Python; a live page can come once there is demand |
| 2026-12-18 | One `main` trunk; one branch per phase, merged after the last gate | A single approved copy of the project, and what GitHub publishes |
| 2026-12-18 | Walking policy `policy_humanoid` (22 joints, with arms) at 25 Hz; Python 3.11; fall = torso less than 0.376 m above the lowest foot, or tilt over 45°; upstream observation order | Matches the full robot and the upstream config |
| 2026-12-18 | Keyboard control instead of a gamepad | No gamepad needed; the same keys work in Python and the browser |
| 2026-12-18 | Python MuJoCo backend as the main path; browser MuJoCo WASM kept for sharing | Planning, perception and learning tools live in Python |
| 2026-12-18 | Walking and navigation before manipulation | Matches the goal of practising autonomous-systems skills |
| 2026-12-18 | Robot: Berkeley Humanoid Lite (0.8 m, 16 kg, open hardware) | It can be built for real. Trade-off: most counters and wall cupboards are out of reach |
| 2026-12-14 | Step 1 manifest (`articulations.yaml`) is the single source of truth for movable parts; joint limits hold however long a part is pressed; `break_force` field reserved | Reproducible house pipeline, ready for physics later |
| 2026-12-14 | MuJoCo as the physics engine | Accurate contact physics, works in Python and the browser |

## Decisions still open

| Decision | When | Depends on |
| --- | --- | --- |
| Exact torso IMU, ToF sensor and foot sensor parts to model | Phase 4 spec | Budget, compute, local availability |
| Whether to publish the real flat layout or an altered one | Before others clone the repo | Owner’s privacy preference |
| Where the robot’s brain runs: on board, home PC, or cloud | Phase 9 | Measured latency and cost on real hardware |
| Berkeley Humanoid Lite V1 or V2 for the physical build | Before buying parts, after Phase 5 | V2 release status |
| Hand upgrade: three-finger hand and extra wrist joint | Phase 7 | Which tasks need it; walking policy may need retraining |
| Live hosted page (e.g. Hugging Face Spaces) | Phase 10 | Interest from other people; hosting cost |

## Specs and related docs

- [Apartment sim spec: isolation and articulation](https://claude.ai/artifact/CXZBbEaSQqraKCU5k7zYAK), saved in the repo as `SPEC.md` (Step 1)
- [Walking and navigation spec: Berkeley Humanoid Lite](https://claude.ai/artifact/69F7n1MHxzvEzhtQUjtdMQ), saved in the repo as `SPEC_NAV.md` (Phases 0–3)
- [Perception and localisation spec: Phase 4](https://claude.ai/artifact/Kw8soHENTvQmEC8bHaM45g), saved in the repo as `SPEC_PERCEPTION.md`
- [Changing home spec: Phase 5](https://claude.ai/artifact/GRefpFHaNUeuVoTrkeys58), saved in the repo as `SPEC_CHANGING_HOME.md`
- In the repo: `docs/decisions.md`, `docs/policy_contract.md`, `docs/robot_notes.md`, `docs/floor_report.md`
