# Decisions log

## 2026-12-18: Phase 1 start (owner)

1. **Policy.** `policy_humanoid` (22 joints, with arms). `policy_humanoid_legs` stays as a documented fallback only.
2. **Policy rate.** 25 Hz is confirmed; the config (`policy_dt: 0.04`) wins over the spec.
3. **Python.** The whole project moves to Python 3.11, one environment for everything. `work/bhl311` removed.
   (Upstream needs 3.11; the walker needs only numpy and onnxruntime.) `torch`, `omegaconf`, `pyyaml`, `inputs` sit in the
   default `upstream` dependency group, used only by upstream's reference sim2sim.
4. **Fall rule.** Fallen if base height above the lowest foot is below 60% of its standing value, or tilt exceeds 45 deg.
   Implemented with the torso point `imu_2` because the free-joint frame sits at floor level (see `docs/robot_notes.md`).
5. **Observation order.** Upstream's order wins; SPEC_NAV listed contents, not order. Noted in `docs/policy_contract.md`.
6. **Git.** One branch per phase, merged into `main` when the owner approves that phase's gate; Phase 0 and Phase 1
   never share a commit. `main` did not exist: all Step 1 branches (1a, 1b+1c, 1c2, 1d) were already ancestors of
   `1d4c81f`, so `main` was created there with nothing to merge. Phase 0 was committed on `phase-0-python-backend`
   (spec files and code as separate commits) and fast-forwarded into `main`; `phase-1-bhl-walking` was created from `main`.
7. **Upstream vendoring.** `third_party/Berkeley-Humanoid-Lite` is a real git submodule (HTTPS), pinned to a commit
   (hash in `docs/policy_contract.md`). Its nested submodules use SSH in upstream's own `.gitmodules`; we do not edit
   upstream, so `tools/bhl/setup_upstream.py` fetches them over HTTPS.
8. **Reproducible mirror.** `work/bhl_run` is rebuilt by `tools/bhl/setup_upstream.py`; `work/` is gitignored.
9. **Step 2.** Base pinned and every joint swept; results in `docs/robot_notes.md`.
10. **Keyboard walk.** The owner runs it in the viewer and reports back. `robot/walker.py` is not started until the owner
    approves `docs/policy_contract.md`.

## 2026-12-20: contract approved, safe-envelope sweep (owner)

11. **`docs/policy_contract.md` approved**, including the finding that full-scale commands fall. `robot/walker.py` may start.
12. **Safe command envelope.** Walker clamp limits come from a measured grid sweep (`tools/bhl/envelope_sweep.py`), not from the
    trained range. Owner keyboard test: S+Q (vx -1, wz +1) fell; headless repro confirmed.
13. **Clamp from the sweep.** Fully safe box |vx| 0.5, |vy| 0.25, |wz| 1.5 (constant commands). Walker clamps to 80% of it:
    vx +-0.4, vy +-0.2, wz +-1.2. Phase 3's 0.3 m/s top speed fits inside. Revisit if the 60 s random test falls.
14. **Walker (step 5) written.** `robot/walker.py`: numpy + onnxruntime + pyyaml, one loop. `walk/stop/state/reset`, clamp
    vx 0.4 / vy 0.2 / wz 1.2, rate limit 0.8 / 0.8 / 2.5 per second. 60 s random-command test (command every 3 s) passes on
    10/10 seeds (`tools/bhl/walk_test.py`), max tilt 14.5 deg, min torso height 0.617 m. Parity test (step 6) is next.
15. **Parity test (step 6) passes.** `tools/bhl/parity_test.py`, 1000 recorded upstream ticks, max difference 0. The pipeline lives in
    `robot.walker.PolicyRunner` (no MuJoCo), which `Walker` uses, so the tested code is the shipped code.
16. **Spawn height and viewer.** `Walker.reset()` places the robot with feet 1 mm above the spawn floor height instead of upstream's base z = 0 (a
    4 cm drop). Re-tested: 10/10 seeds pass, parity unchanged. `tools/bhl/walk_viewer.py` lets the owner watch the walker (keyboard in the terminal).
    Known, not explained: one parallel launch of 5 test processes failed once opening a mesh file (`imu_2_visual.stl`); not reproducible in 9 further loads.
    Known: `state().vel_*` is the base frame origin, which is rigid with the torso at floor level, so it carries a lever-arm term when the torso
    pitches (up to about 1 m/s for 0.2 s after reset). Phase 3 should use a torso/centre-of-mass point for speed if it matters.

17. (2026-12-21) Viewer feedback: A/D leaned without stepping. Two causes. (a) Policy dead zone: constant vy 0.1-0.2 gives zero displacement; vy 0.3 walks (0.22-0.24 m/s). Walker vy clamp raised 0.2 -> 0.3 (vy 0.35 survived 17/18, 0.4 15/18, so 0.3 is the largest fully clean value tested). (b) Holding a key auto-repeats the character and the tap-toggle keyboard switched the axis off/on; repeats within 0.6 s are now ignored. walk_test seeds 0-4 still pass.

18. (2026-12-21) Viewer feedback: W 'jerks, sometimes walks'. Found two policy quirks, measured headless: (a) after standing >= ~1 s, a command that RAMPS up (rate limit 0.8/s) never starts walking (vx 0.4 -> 0.0 m/s); a step from zero does. Walker now lets an axis leaving zero jump to its target. (b) After ~1 s standing, pure vy 0.3 and wz +-1.2 also stay at 0.0 even with a step. A 0.3 s forward kick (vx 0.4) when leaving idle breaks it out (costs ~0.1 m forward). Both are command-layer workarounds in robot/walker.py (KICK_*), no policy or model change. walk_test seeds 0-5 pass, parity still PASS 0.0.

19. (2026-12-21) Phase 1 step 9, browser. Looked at mjswan first: its README says only 'mujoco wasm + onnxruntime + three.js, client-only' and gives no runtime details (its docs page rate-limited the fetch), so the design follows the same stack and the notes from projects built on it: onnxruntime-web runs on the main thread (we keep inference async and cheap: 3.6 ms per tick in Node), and the single-thread wasm build needs no COOP/COEP headers. New: web/walk.html + web/src/walk/{walker,robot_view,controls,main}.js, web/scripts/sync-bhl.mjs, tools/bhl/export_web_config.py. Robot assets stay CC BY-SA in web/public/bhl/ (gitignored copy) with LICENCE + ATTRIBUTION.md.
20. (2026-12-21) Parity finding: onnxruntime-web (wasm) and native onnxruntime give different float results for the SAME observation, max 3e-5 on actions (8e-6 to 3e-5 on targets), so the spec's 1e-5 cannot hold across the two runtimes. Observation builder parity is exact (max 1.2e-7, limit 1e-6); targets with upstream's own previous action differ by at most 3.05e-5 (limit set to 5e-5); free-running chain drifts to 3e-3 because the previous action feeds back. Python vs upstream is still 0.0. The behavioural test is the 60 s walk: JS walker, 6 seeds, no fall.

## 2026-12-22: Phase 2 start (walking inside the apartment)

21. **Branch.** `phase-2-apartment-walking` from `main` (499fbf9). Merged only when the owner approves the floor-report gate.
22. **Robot in the scene by `<attach>`, not `<include>`.** With `<include>` the apartment's top-level `<default>` (geom friction
    0.8 0.01 0.001) leaks into every robot geom (measured: foot friction 0.8 instead of upstream's 1.0), which silently changes the
    robot model. `<attach model="bhl" prefix="">` keeps the robot's own defaults: checked against upstream `bhl_scene.xml`, 0
    differences in geom/joint/dof parameters, mass 16.33 kg. Foot-floor contact friction is then max(1.0, 0.8) = 1.0, upstream's
    sim2sim value. Cost: MuJoCo warns about the empty prefix (needed so joint names match the policy config) and writes
    `MUJOCO_LOG.TXT` (gitignored).
23. **Robot assets.** `model/bhl/` is a gitignored, unmodified copy of the upstream MJCF + meshes with `LICENCE` (CC BY-SA 4.0) and
    `ATTRIBUTION.md`, built by `tools/bhl/setup_upstream.py` (same pattern as `web/public/bhl/`).
24. **Scene file is generated** by `tools/09_robot_scene.py` (added to `tools/build_all.sh`), because it carries house data (spawn
    position, part names). It: includes `apartment.xml` and leaves out the test actuators; attaches the robot in a frame at the
    `robot_spawn` site (spawn yaw 0, +x: the site has no orientation); sets timestep 0.0005 (config `physics_dt`) and the Euler
    integrator (upstream `bhl_scene`, where Phase 1 was validated) over the apartment's implicitfast; and excludes contacts between
    the 80 part bodies and the static world body. Their ranges are already clamped collision-free by `tools/validate.py`, and those
    contacts were 85% of the step at 0.5 ms (1.08 -> 0.16 ms per step). Parts still collide with the robot and with each other.
    Scene + policy now runs at about 2.2x real time in Python (0.5x before the exclusions).
25. **Masses (manifest `mass`, kg).** Rule: house doors and the balcony slider 12 kg/m2 x leaf area, clipped to 15-25 kg (door_01
    15.6, 0.8 m doors 20.0, 0.7 m doors 17.5, main_door 23.7, balcony_slider_a 25.0: the solid-glass placeholder was 315 kg);
    cupboard doors, drawers and flaps 10 kg/m2 x front area, clipped to 2-5 kg (the spec gives no drawer range; the cupboard one is
    used). Damping and the other joint defaults unchanged. `tools/06_build_mjcf.py` uses a numeric `mass` and keeps volume x density
    only as a fallback. Test-actuator gains follow from the new inertias; `tools/validate.py` still 0 penetrations, 0 joints hitting.
26. **Starting state.** Every part has `initial` (open/closed) and `initial_value` (manifest units). Doors `door_01..06` and
    `balcony_slider_a` start fully open, i.e. at the top of their collision-clamped model range (door_02 47.5 deg, door_04 69.8
    deg, door_03 85 deg, door_05 73.8 deg, door_06 88 deg, door_01 90 deg, slider 1.309 m); everything else closed, including the
    fixed `main_door`. The generator writes custom numerics `initial:<joint>`; `sim/scene.py` sets qpos from them at reset.
    qpos0 is not used for this: MuJoCo measures joint displacement from qpos0, so changing it relabels the closed pose (found and
    fixed during this step). The door test page (`scene_test.xml`) still starts all closed, as approved in Step 1d.
27. **Walker start-up kick widened (command layer only; Python and JS in step).** The floor walk test exposed gaps in decision 18's
    workaround: the idle clock only starts once the rate-limited command reaches zero (~0.5 s after `stop()`), so pauses of ~1.2-1.5 s
    fell between "still moving" and "idle >= 1 s"; and slow forward starts (vx 0.2-0.3) from a settled stand never started
    (kick only for |vx| < 0.2). Measured with `tools/bhl/startup_grid.py` (10 commands x 11 pauses x 2 start states): 22 of 220
    did not start before, 220/220 after. Change: kick after >= 0.2 s idle (was 1.0 s) when -0.35 < vx < 0.35 (was |vx| < 0.2).
    A variant without the kick for backward commands left slow backward starts (vx -0.2) stuck, so the kick also applies to them.
    Regression: Python 60 s random walk 10/10 seeds, parity 0.0; JS parity unchanged (3.05e-5), JS 60 s headless 6/6 seeds.
28. **Floor heights come from the visual mesh.** `tools/floor_scan.py` rasterises the cropped Step 1 GLB (`work/apartment_articulated.glb`;
    the committed GLB is meshopt-compressed) at 1 cm and compares with the collision model; `tools/floor_walk.py` drives the robot
    over each change, in the apartment and on a bench with the true height; `tools/floor_walk_sweep.py` repeats the bench cases at
    6 approach distances. Results: `docs/floor_report.md`.
29. **`pillow`** added in a `tools` dependency group (default group) for the GIF recordings.

## 2026-12-22: floor report gate (owner)

30. **Floor report approved.** Steps 5-7 may start.
31. **Exact floor collision: yes.** Change the Step 1 collision scripts (`tools/05b_boxes.py` / `tools/06_build_mjcf.py`) to emit exact
    boxes for floor-level surfaces under 15 cm (wet-room floors, balcony sill, platform) from the visual mesh instead of 4 cm voxels;
    then re-run `tools/validate.py`, `tools/09_robot_scene.py`, `tools/floor_scan.py`, `tools/floor_walk.py` and update the floor report.
32. **kids_room platform is a gym bed**, not solid: not walkable for now (an obstacle in Phase 3, left out of the "every room" drive).
    Walking on soft surfaces is a possible later challenge.
33. **Window glass added** (owner): manifest `extra_collision` entry `master_bedroom_window_glass` (2 cm static box, x 9.645-9.665,
    y 2.25-6.41, z 0.11-2.83), emitted by `tools/06_build_mjcf.py`; collision only (not openable, no visual change). validate: 0 penetrations.
34. **Walker kick change (27) kept for now.** If the owner's manual test shows a problem with it, revert to the Phase 1 values
    (idle 1.0 s, |vx| < 0.2) in both `robot/walker.py` and `web/src/walk/walker.js`.

## 2026-12-22: exact floor, doorways, feet, teleop (after the floor report gate)

35. **Exact floor is manifest-driven.** `model/articulations.yaml` `floor_exact` lists the regions (bath and toilet floors,
    balcony sill, 7 door-frame bases; not the gym bed). `tools/05b_boxes.py` clears the floor-level voxels there and emits boxes
    from the static visual mesh at 1 cm (`tools/floor_raster.py`, shared with `tools/floor_scan.py`), heights 5-150 mm, merged into
    rectangles. Listing regions rather than replacing all floor-level voxels keeps walls and furniture bases exactly as validated
    in Step 1c-2. 49 boxes, 405 voxels removed, 0 added.
36. **Door slabs clear the raised floors.** `tools/06_build_mjcf.py` lifts a part's collision slab to 3 mm above any exact floor
    box its sweep crosses (full manifest range): door_01 and door_06 17 mm, `balcony_slider_a` 9.5 mm. A real door has an undercut;
    without it, the leaves would hit the new 16 mm floors.
37. **door_06 opens to 83.9 deg** (was 88): the automatic range clamp now meets the real 110 mm frame base. Starting state follows
    (`initial:door_06`). No other clamp changed.
38. **Doorways (step 5): measured, not changed.** The walking robot needs 0.644 m (0.322 m each side of its path, arms included).
    door_01 gives 0.622 m, door_02 0.49 m (opens only 47.5 deg), door_05 0.595 m. The arms brush and slide; no tour fell.
    The house is left as it is. Phase 3 has to expect contact in these doorways (or tuck the arms, which would be a policy
    change and is out of scope).
39. **Feet (step 6): no change.** Friction stays 1.0. Sinking (mean 1.4 mm, max 9 mm) and slip per stance (median 2.5-5.5 mm) on the
    apartment floor and on an exact floor box match the upstream flat plane (`tools/foot_check.py`).
40. **Python teleop mode.** `sim/server.py` defaults to `model/scene_bhl_apartment.xml`.
    - It resets with `sim.scene.reset_scene` and steps through `robot.walker.Walker` when the scene has a free-joint root (the
      robot). It stays house- and robot-agnostic: the root is found by structure, not by name.
    - Joints in the robot's tree are not parts.
    - New messages: `walk` / `stop` go to the Walker, and a 5 Hz `state` text message carries fallen, cmd, pos, yaw, tilt and
      torso height. `hello` carries the robot's root and torso names.
    - `--scene model/scene_test.xml` still serves the door test scene.
41. **Browser teleop mode.** `web/src/sim.js` takes a scene key (`?scene=robot`, the default, or `?scene=test`).
    - `web/scripts/sync-assets.mjs` copies `scene_bhl_apartment.xml` and `model/bhl` (with its LICENCE and ATTRIBUTION) to
      `public/model/` (gitignored).
    - `web/src/scene_files.js` applies the `initial:*` numerics at reset, as `sim/scene.py` does.
    - Robot meshes are drawn from MuJoCo body poses (`web/src/robot_mesh.js`). Parts can't be clicked in the robot scene.
    - The door tests now open `?scene=test`.
42. **Follow camera (step 7).** F key or the Follow button. On, the camera moves behind the robot's heading (60 deg elevation,
    3 m) and then follows by translation only, so the user can still orbit. The dollhouse cut drops to 1.3 m
    (`web/config.json` `dollhouse.followClipY`) so walls don't hide the robot.
43. **Teleop acceptance by scripted tours.** Pure pursuit at the keyboard command over fixed waypoints, spawn -> room -> spawn, in
    all three back-ends: Python, through the server, and JS/WASM. Pass = no fall and every waypoint reached. Forward walking only:
    sideways mode stalls on the 16 mm step edge and in the kids_room passage, and fell once (floor report section 7). The
    attached_toilet route crosses the 0.64 m gap between the door_04 leaf and the bed 3 cm toward the bed: brushing the
    passive leaf while walking west shuts the door.

## 2026-12-22: owner manual teleop test

44. **Teleop accepted by the owner's manual test:** all rooms (gym bed excluded) in both modes, browser (local WASM) and Python
    (`?physics=remote`), no falls. No problem reported with the widened start-up kick, so decision 34 stands (no revert).

## 2026-12-23: Phase 3 doorway rule (owner, before Phase 3 starts)

45. **Doorways get a smaller inflation, and arm contact is allowed there.** Decided by the owner on 2026-12-23.
    - **Why:** the spec's inflation (robot radius 0.308 m with arms + 0.05 m) needs about 0.72 m of clear width. door_01 (0.622 m),
      door_05 (0.595 m) and door_02 (0.49 m) would make the open bathroom, kitchen and kids room unreachable (decision 38).
    - **Doorway zones:** found from the manifest and scene, never from names or coordinates written into `nav/`. Each door joint
      (hinge or slide, excluding cupboards and drawers) gets a zone covering its opening plus, for a hinge, its leaf's sweep around
      the pivot. The sweep covers the 0.64 m gap between the open door_04 leaf and the bed.
    - **Inflation inside a zone:** the robot's half-width without its arms, plus a small margin, instead of the full radius. The
      exact value is measured from the robot model, not tuned per house. Outside the zones the spec's inflation is unchanged.
    - **Contacts:** inside a zone, contact between an arm geom and a door leaf, jamb or wall is allowed and reported separately.
      Every other contact still counts against the zero-contact rule: legs, feet or torso anywhere, and arms outside the zones.
    - **Unchanged:** the robot, the policy and the house geometry.

## 2026-12-23: Phase 3 navigation (nav/, sim/nav_bridge.py, tools/nav_eval.py)

46. **Which doors get a doorway zone: an explicit manifest field, `passage: true`.** No existing field told room doors apart from
    cupboard doors. Tried and rejected:
    - kind;
    - leaf width: door_01 0.624 m, but the fridge is 0.766 m and kids_room_door_09 0.745 m;
    - leaf height: wardrobes are 2.02-2.34 m;
    - pivot height plus leaf height: the slider has no height, and one wardrobe's pivot is only 3 cm above the threshold;
    - presence of `front`: that comes from the detector, not from meaning.

    So `model/articulations.yaml` gets `passage: true` on door_01..06, main_door and balcony_slider_a, documented under
    `conventions`. `tools/06_build_mjcf.py` ignores it, and the rebuilt `model/apartment.xml` is byte-identical.
    - **Rule** (`sim/nav_bridge.py` picks the doors, `nav/zones.py` builds the zones): a part with `passage: true`, kind hinge or
      slide, whose joint is in the scene.
    - **Opening:** the closed leaf's long axis (PCA of its footprint).
    - **Wall depth:** each end of the opening probes into the jamb. The jamb is searched within 0.2 m outward, with 7 probes; take
      the smallest depth found, capped at 0.3 m.
    - **Zone:** the opening rectangle (half-depth = the larger of the wall depth and the leaf's half-thickness) plus, for a hinge,
      the leaf's swept area over its full range in 3 deg steps. That is dilated by the full inflation radius so the robot's centre
      can enter it.
    - The main door is closed in the scene and leads outside, so it has no reachable zone.
    - **Measured zones** (opening / wall half-depth, m): door_01 0.618 / 0.175, door_02 0.794 / 0.15, door_03 0.794 / 0.2,
      door_04 0.794 / 0.125, door_05 0.694 / 0.175, door_06 0.694 / 0.15, balcony_slider_a 1.448 / 0.325. The opening is the
      leaf's length; the clear width past an open leaf is smaller (decision 38).
47. **Robot footprint, measured from the model** (`sim/nav_bridge.robot_geometry`; the same geoms as `tools/doorway_widths.py`).
    - **Method:** the policy stands the robot for 1.5 s in a scratch MjData. Robot collision geoms are taken at that pose in the
      base frame.
    - **Arms:** found by structure, as the robot-tree branches that do not lead to a foot (shoulder_yaw and elbow_roll bodies).
    - **Navigation centre:** the footprint's bounding-box centre, at (0.0679, -0.0006) m in the base frame. This is the point
      planned for and reported, not the free-joint origin.
    - **Half-widths:** with arms 0.3005 m, without arms 0.1391 m. Height 0.7876 m, so the grid's height band is 0.05-0.8876 m.
    - **Inflation:** with a 0.05 m margin, r_full = 0.351 m outside zones and r_zone = 0.189 m inside them. Not tuned per house.
    - **door_02 check:** in its 0.49 m clear opening the best cell is 0.247 m from the nearest obstacle (> 0.189 m), so free cells
      exist and the margin stays.
48. **Costs.**
    - Outside zones: the spec's gradient, cost 1 + 8 t^2 over 0.3 m beyond r_full.
    - Inside a zone, the band where the arms may touch (r_zone <= distance < r_full) costs up to 30 more per cell, ramping toward
      the obstacle. This keeps paths in the middle of an opening.
    - The same extra ramp, measured to movable parts only, applies everywhere. An arm hooking a passive leaf (door_04) drags it,
      so paths keep clear of leaves when there is room.
49. **Replanning.** The map is checked every 0.5 s. Its hash is built from the moving joints' positions, quantised to 1 deg or
    1 cm. The robot replans only when the rest of its path (beyond 0.2 m) is now blocked, or when it is more than 0.35 m off the
    path, and never sooner than 1 s after the last plan.
50. **Watchdog.** "Stuck" means it moved less than 0.1 m in 5 s and turned less than 0.5 rad. An in-place turn counts as
    progress.
51. **Follower limits, from the policy's measured behaviour** (`docs/envelope_sweep.csv`, bench runs 2026-12-23).
    - **Turning in place:** |wz| 0.7-0.8.
      - At 0.5 or less there is no turn; at 0.6 it turns about 0.2 rad/s and then stops.
      - 0.7 gives 0.76 rad/s and 0.8 gives 0.87 rad/s.
      - Above about 0.9 it jumps to about 1.1 rad/s and drifts 0.2-0.4 m.
    - **Slowest forward command:** v_min 0.2 m/s. At 0.12 the policy settled into a stand in the apartment.
    - **Other limits:**
      - lateral acceleration 0.06 m/s^2;
      - cross-track vy with gain 1.0, at most 0.1 m/s;
      - look-ahead 0.3-0.5 m;
      - turn in place above 60 deg off the look-ahead point, back to tracking below 30 deg;
      - arrive within 0.10 m, then turn to within 5 deg of the goal heading.
52. **Stall recovery and step-up starts** (`nav/follower.py`). The policy can drop into a stable stand while the command shrinks.
    In the first run this happened on the switch from an in-place turn to walking, and in the final turn at the goal. The robot
    then stood with a valid command until the watchdog fired. That was most of the 41 reachable runs that did not arrive in the
    first full run.
    - **Step-up starts:** a command starting from rest jumps straight to v_min, or to the minimum turn rate, instead of ramping
      through the dead zone. This is the walker's own launch rule.
    - **Stall recovery:** if the robot neither moves 3 cm nor turns 6 deg for 1 s under a motion command, the follower sends zero
      for 0.6 s. The walker then counts as idle and its start-up kick restarts the gait.
    - **Cost:** the kick moves the robot about 0.1 m forward, so a robot restarted at the goal can end up to about 0.2 m away.
    - **Result:** reachable random pairs went from 37/69 to 65/69. No change to the robot, the policy or `robot/walker.py`.
53. **Planner details.**
    - 8-connected A*, no corner cutting, octile heuristic.
    - Shortcutting is greedy line of sight and never raises the path cost; the path is resampled every 0.1 m.
    - Goal snapping: a blocked goal moves to the nearest free cell within 0.3 m in the robot's component. Otherwise it is
      `goal_blocked`; a goal in another component is `no_path`. Connected components are kept with each map, so both answers come
      back in about 1 ms.
    - Start snapping: a robot standing in an inflated cell starts from the nearest free cell within 0.3 m.
54. **Finding, for the owner: the spec's inflation splits the apartment.** The passage west of the dining table is 0.72 m wide. Its
    best clearance on the 5 cm grid is 0.335 m, short of r_full 0.351 m, so living room and balcony are not connected to the hall
    and the rooms beyond. The kids_room interior beyond the door_02 zone is also cut off. nav_eval reports these as unreachable,
    and 31 of 100 random pairs fall across the split. Not tuned. Options for the owner:
    - a smaller margin (checked: 0.02 m connects living room and hall, 0.03 m does not);
    - a finer grid;
    - corridor zones on the doorway pattern (arms allowed to brush);
    - accept it.

    **Owner, 2026-12-23: 0.02 m margin and a finer grid (decision 56).**
55. **Finding, for the owner: low-step and sill crossings at spec speed.** The spec's top speed is 0.3 m/s. Straight crossings
    at 0.25 m/s stall on the bath and toilet steps going in. The southbound balcony sill stalls at every speed up to 0.35 m/s
    and crosses at 0.4 m/s. The follower slows on curves and near doors, so some crossings happen at 0.2-0.3 m/s and stall.
    This is a walking limit: no change to the model or the policy. Options for the owner:
    - top speed 0.4 m/s, the keyboard speed that passed every teleop tour;
    - keep 0.3 and accept these failures.

    **Owner, 2026-12-23: 0.4 m/s (decision 57).**

## 2026-12-23: owner decisions at the Phase 3 gate, and what followed

56. **Margin 0.02 m outside doorway zones, 2.5 cm cells** (owner, answering decision 54).
    - **Radii:** r_full = 0.3005 + 0.02 = 0.3205 m. Inside zones the margin stays 0.05 m (decision 45), so r_zone is still 0.189 m.
      The door_02 opening's best cell is now 0.283 m from the nearest obstacle.
    - **Map:** 473 x 524 cells. Living room, balcony and hall are one component, and 98 of the 100 random pairs are reachable
      (was 69).
    - **Cost, for the owner:** standing, the robot's farthest point from its centre is 0.310 m (an elbow corner), so a turn on the
      spot has 1 cm to spare. Turning on the spot also drifts the centre about 0.19 m forward from a stand (the walker's start-up
      kick) and up to 0.1 m sideways. Elbow brushes outside the zones (walls, cupboard doors) went from 2 runs to 8-9.
    - **Components** are now labelled by row runs: the same partition (checked against the old BFS), 0.51 s -> 0.006 s at
      2.5 cm. The whole cost map builds in about 0.7 s.
57. **Top speed 0.4 m/s** (owner, answering decision 55). The keyboard speed; the walker clamps vx at 0.4.
58. **Floor steps are crossed at top speed** (`nav/navmap.py`, `nav/follower.py`).
    - **Why:** with 0.4 allowed, the sill still stalled, because the follower slowed to 0.23 m/s just before it. Its
      lateral-acceleration limit used the pursuit curvature, which mostly reflects the gait's +-10-15 deg heading sway.
    - **Step detection:** the map rasterises walkable tops (static boxes below the 0.05 m band) and marks edges where the floor
      height changes by at least 5 mm. Only edges whose both sides are at least r_zone from a static obstacle count, so wall
      footings and furniture plinths are left out. In this apartment that finds exactly the balcony sill (both edges) and the
      bathroom and toilet raised floors, with nothing written about them in `nav/`.
    - **Follower:** within 0.3 m of a step edge along the path it commands top speed with no vy. The speed limit uses the path's
      own curvature ahead; the pursuit curvature counts only beyond 25 deg of heading error.
    - **Result:** every sill and raised-floor case passes.
    - **One fall:** pair_003, crossing the sill northbound about 30 deg off square at 0.4 m/s. On a bench with the sill's true
      profile, square-on and 30 deg both cross. The outcome depends on gait phase, so this is reported, not tuned.
59. **Watching a failure: exact live replay** (owner asked how to test the failure cases, 2026-12-23).
    - `sim/server.py` takes a `place` message: reset, set any part's joint value directly, and stand the robot with its
      navigation centre at a point and heading. Optional goals are given on the policy tick nav_eval uses: the first after
      the 0.5 s stand, each next one on the tick after the previous arrives. The live run is then step-for-step the recorded
      one.
    - **Checked:** door_02's counted ankle contact and pair_015's two elbow contacts recur at the recorded times, and pair_003
      falls 6.6 s in, as recorded.
    - Before this the goal came on a wall-clock tick. Those replays came out differently: pair_015 had no contact and pair_003
      did not fall. These failures are sensitive to a few milliseconds of timing.
    - The contact rule of decision 45 moved into `sim/nav_bridge.SceneNav.contacts()`, shared by `tools/nav_eval.py` and the
      server. Same counts on the cases rerun.
    - The server sends contacts with each `state` message, and the viewer's nav line shows the latest one and a count of counted
      ones per goal.
    - `tools/nav_replay.py` lists the last run's cases and replays any of them, or any start and goal.
    - `tools/nav_eval.py --only` now writes to `work/nav_eval/only/`, so the full run's results and pictures stay.
    - Worker start-up retries the scene load: a dozen processes opening the same mesh files at once on Windows sometimes fail
      to open one.

60. **kids_room_door_07 removed; door_02 opens to 83.9 deg** (owner, 2026-12-24: "open the kids room door completely. There is
    enough place to open"; the owner confirmed that the tall panel next to door_02 is a fixed end panel).
    - **Cause:** door_02 stopped at 47.5 deg against a wall of kids_room_door_07's cupboard cell (static, y 8.08, x 2.62-3.15).
      That "door" is the inner face of the built-in cabinet's south end panel (y 8.447-8.50). The detector took it for a
      cupboard front, so the cell was carved into door_02's swing. A slice of the source mesh shows that swing space is empty.
    - **Change:** the part was removed from `model/articulations.yaml` (with a comment saying why), and Step 1 was rebuilt from
      the manifest up: 04, 03c, 05, 05b, 06, validate --write-clamps, 06, validate, 09, 08. No hand edits.
    - **Rebuild result:** 77 joints (was 78). Closed-pose penetrations 0; 0 of 77 joints hit after clamps. The only clamp
      changes: door_02 0.8295 -> 1.4649 rad (83.9 deg), and kids_room_door_07 gone.
    - **Why not 90 deg:** at 85-86 deg the leaf meets the door frame's own boxes on the hinge side (x >= 3.11, y 7.61-7.65). That
      is the same kind of limit as door_06 (83.9 deg).
    - **Doorway:** the straight corridor is 0.490 -> 0.701 m, with 2.8 cm to spare each side for the 0.644 m walking width
      (`tools/doorway_widths.py`, docs/floor_report.md section 5).
    - **Phase 2 tour:** `tools/tour_walk.py --only kids_room` still passes, with no falls.
    - **nav_eval after the change** (seed 0): 83/97 reachable pairs (86%), 98/113 of all reachable cases, 1 fall (the sill),
      and 13 runs with counted contacts (elbow brushes). None is at door_02, and the door_02 doorway case now passes with no
      contact. The free space changed, so the random pairs differ from the last run.
    - **Still open:** the kids room interior stays unreachable for the planner. Past the door, the gap between the bed's foot
      corner (about (2.04, 8.16)) and the cabinet's west face (x about 2.59) is about 0.58-0.62 m. It connects only with an
      inflation radius of 0.288 m or less, under the arms' 0.3005 m half-width. Resolved by decision 61.
61. **Tight passages: the kids room entry** (owner, 2026-12-24, choosing "mark it as a tight spot" over a general rule or
    leaving the room unreachable).
    - **Cause:** with door_02 open (decision 60), the kids room was still cut off. Just inside the door, the neck between the
      wall corner at about (2.0, 8.1) and the bed and cabinet gives the robot's centre at most 0.286 m clearance. The planner
      needs 0.3205 m with arms out (half-width 0.3005 + 0.02 margin).
    - **Rule:** the house data can list boxes (`nav_tight_passages` in `model/articulations.yaml`, x0 y0 x1 y1) where the
      robot's centre uses the doorway-zone rules of decision 45: inflation without the arms plus 0.05 m, the arm-band cost,
      and arm contact allowed. Unlike a doorway zone the box is not dilated: it is the set of centre positions.
    - **The box:** `kids_room_entry`, x 1.9-2.5, y 8.1-8.5. It is the smallest tried that connects the doorway area to the
      room; the bed-cabinet corridor beyond already passes under the normal rule.
    - **Code:** `nav/` stays house-agnostic (`nav.zones.TightPassage`, `build_zones(..., passages)`), and `sim/nav_bridge.py`
      reads the boxes from the manifest. Step 1 ignores the new section, so nothing was rebuilt. `tools/nav_eval.py` makes a
      doorway-style case for each one automatically, like it does for doors.
    - **Checked:**
      - `room_hall_to_kids` (hall to (2.05, 9.3)) was unreachable and is now reachable: 3.88 m walked against 3.62 m of A*,
        arriving 5 cm from the goal, with 6 allowed arm-contact ticks and no counted ones.
      - `door_kids_room_entry_tight` passes, with 6 allowed ticks.
      - `door_door_02` passes with no contact.
      - Full nav_eval (seed 0): all 100 random pairs reachable; 91/100 succeed, 108/118 of all reachable cases, 0 falls,
        8 runs with counted elbow contact, none in the kids room.
      - `web/tests/nav_remote.mjs` passes (run against a server started before this change, so it checks the viewer only).
    - **Room size:** past the neck the robot's centre has only about 0.2-0.4 m² to stand in. The kids room is reachable but
      cramped.
62. **Phase 3 review gate approved** (owner, 2026-12-24: "it works now, the robot walked into the kids room, I approve").
    - The owner checked it live after decision 61, sending the robot into the kids room from the viewer.
    - Approved with the SPEC_NAV nav_eval target still not met: 91% of reachable random pairs against the spec's 95%, counted
      elbow contact in 8 runs against 0, and 0 falls. That gap is recorded as open, not closed.
    - Still open for later phases: elbow brushes on walls and cupboard doors outside the zones, door_05 and pair_004 getting
      stuck, and the balcony sill crossing that fell once at about 30 deg off square.
63. **The nav_eval 95% target is not pursued for now** (owner, 2026-12-24: "We dont need to meet the 95% target now"). The
    SPEC_NAV checklist item stays recorded as not met (91%, 8 runs with counted elbow contact, 0 falls; decision 62).
64. **Gate 3 (SPEC.md, before deploying) answered** (owner, 2026-12-24):
    - **Publishing:** the web viewer goes on GitHub Pages through a GitHub Actions workflow that rebuilds the site on every
      push to main. The owner sets Settings > Pages > Source to "GitHub Actions" once. The repository was already public.
    - **Browsers:** Chrome only. Firefox, Safari, Android Chrome and iOS Safari stay recorded as not tested; no Playwright
      Firefox or WebKit download.
    - **Parts:** all 84 manifest parts, and the 7 house doors' swing directions, are approved as they are, after the owner used the house through SPEC_NAV Phases 2
      and 3.
65. **build_all.sh runs end to end; the removed panel is kept as data** (2026-12-24).
    - `tools/build_all.sh` takes two interpreters: `PY` for the MuJoCo steps (default `python`) and `PY_GEOM` for 05b_boxes,
      which needs scipy (default `PY`). On this machine `tools/env.sh` sets `PY_GEOM="py -3.12"`, because the project venv
      has no scipy. It also prints a timestamp at each stage.
    - `REBUILD_BASE=1 bash tools/build_all.sh` ran from the raw GLB: 6.5 min, exit 0, and every collision and MJCF output
      byte-identical to the committed ones. The visual GLB had identical content in another node order (Blender does not
      keep object order between runs), so the committed GLB was kept instead of adding 13 MB to the history for no change.
    - `tools/04_rename.py` rewrites `model/articulations.yaml` and keeps only its first comment line, so the comment that
      decision 60 put in the file had already been lost. The note is now data, in a `removed_parts` section, which Step 1
      ignores.

66. **Camera textures: realism over feature count** (phase-4 prep, 2026-12-24; review gate pending). Surfaces get only the detail
    the real flat has, at its real strength, so the camera sim is not easier than reality:
    - Wall, ceiling, trim and matte-finish paint: the fine texture of a photographed painted wall (Poly Haven beige_wall_001,
      CC0), detail below 4 cm only, at the photo's own amplitude (2% RMS luminance), 1024 px per metre. No stains or patches.
    - Replaced textures keep the old texture's strength: luminance contrast (std / mean) matched to the old floor (0.046) and door
      (0.088) textures. The first try used the sources' own contrast; the floor then read 3x more veined to a human.
    - Average colour kept by construction: baseColorFactor = old mean / texture mean (linear light), or the gain baked into a
      per-material copy where glTF's factor limit of 1 would clip. Largest CIEDE2000 0.90 (limit 3).
    - Floor tile: 3 x 3 different tiles from ambientCG Marble014 (CC0), 2 mm grout, 1138 px/m. The old UVs x 2/3 keep every
      grout line where it was (old texture = 2 x 2 tiles per UV unit).
    - Hard surfaces are left as they are: glass (BLEND), metal (metallic >= 0.5), glossy plain surfaces (roughness <= 0.25, no
      texture). Listed in docs/textures.md.
67. **Camera scene = generated visual MJCF** (2026-12-24). `apartment.xml` was collision only, so the MuJoCo renderer saw grey
    boxes. `tools/06c_visual_mjcf.py` writes `model/apartment_cam.xml`: a copy of apartment.xml plus one mesh geom per GLB node and
    material (group 1, no contact, no mass; movable parts' meshes inside their bodies) with UVs and materials, from the committed
    visual GLB. `apartment.xml`, the collision data and the manifest are untouched. Meshes and texture PNGs go to `assets/mjvis/`
    (about 150 MB, gitignored, rebuilt by build_all). `model/scene_cam.xml` adds a mocap stereo rig: RealSense D435i depth
    imagers, 1280 x 720, vertical FOV 58 deg, baseline 50 mm (Intel RealSense D400 Series datasheet 337029-017, p.39; the implied
    horizontal FOV is 89 deg against the datasheet's 87 +- 3). Lights: one per lamp fitting in the GLB (58); the renderer switches
    on the 8 nearest to the camera (fixed-function limit) plus 0.5 ambient. The baked lightmap (UV1) is not used, so lighting is
    the same before and after. Robot camera at 0.80 m (the top of Berkeley Humanoid Lite), 20 deg down.
68. **GLB budget kept: 14.43 MB** (limit 15). Textures get their own WebP quality from materials.yaml (`webp_quality`; read by
    tools/03c_compress.sh): q72 kept only half of the paint detail, so paint is q92 (56 KB); floor q65, oak q60, plank q65. The plank
    texture is a 4-plank band (2048 x 1050, cut on plank joints so it still tiles) instead of a square: same px/m, half the bytes.
69. **Left for the owner** (2026-12-24): the mattress and the black sofa (Material_29 / 30) carry baked-shading UV atlases at
    275-282 px/m, not tiling textures; a weave would need a re-bake of the atlas, which changes their look. The balcony brick
    (970 px/m) and Pine (874 px/m, low horizontal furniture surfaces) keep their own textures, a little under the 1000 px/m
    target. The balcony looks out at nothing (black): no scenery outside the apartment, so outward balcony views stay weak.
70. **No photos used** (2026-12-24): raw/photos/ does not exist, so step (a) of the texture order was skipped; every texture is
    CC0 (Poly Haven, ambientCG) and none is procedural.

## 2026-12-24: Phase 4a and 4b (SPEC_PERCEPTION.md; branch phase-4-perception; gates approved, decisions 77 and 82)

71. **How 4a failures are grouped** (`tools/nav_failures.py`, `tools/narrow_places.py`). nav_eval now records, for each tick with
    a counted contact, the true pose, follower phase, cross-track error and command, plus each run's clearance along its first
    plan and its walk (`--out` keeps runs apart). Each failed reachable run gets one cause: fell; no path; watchdog (stuck or
    timeout); turn (contact during an in-place turn); corner (contact >= 5 cm off the path); edge (contact on the path where the
    path ran within 3 cm of the inflation edge). Place: the doorway zone or tight passage, else the nearest narrow place, else
    "open floor near <room>". Narrow places: medial-axis cells whose shortest chord through the free space is under 1 m,
    clustered; reported at their narrowest walkable cell against robot width + 2 x margin.
72. **Fixes, in the spec's order, plus one** (all in `nav/`, house-agnostic; none shrinks a margin):
    - Centring cost (`nav/costmap.py`, `centre_weight` 20): outside zones, where the passage is under ~1.24 m wide, extra cost
      growing with distance from its centre line (zero on it, 20 per metre at the inflation edge).
    - Speed by clearance (`nav/follower.py`): top speed falls linearly from 0.4 m/s at 0.50 m clearance to v_min 0.2 at 0.34 m,
      taking the smallest clearance at the robot and over the next 0.5 m of path. Floor steps keep 0.4 (decision 58).
    - Shorter look-ahead: 0.2 m on sharp turns (> 1.5 rad/m ahead), and scaled the same way by clearance.
    - Not in the spec's list: position hold during in-place turns. Contacts while turning on the spot were the second cause (7 of 28).
      The walker's idle-start kick (robot/walker.py, unchanged) carries the robot 0.17-0.24 m during a half turn; the follower now
      steers back to where the turn began (gain 1/s, at most 0.15 m/s, drift under 5 cm ignored so a noisy pose does not drive it:
      without the deadband the noise run had 3 robots frozen in their final turn).
    - Cost: walking is slower (median 3.51 -> 4.09 s per metre) and stall restarts rose from 78 to 101 per 321 runs.
73. **Localisation-error mode** (`nav/pose.NoisyPose`, `nav_eval --pose-noise 0.05 2`): navigation sees the true pose plus an
    Ornstein-Uhlenbeck error per axis (correlation time 1 s), clipped to 5 cm and 2 deg. The std equals the bound, so the error sits
    at or near 5 cm most of the time (median 5 cm): a worst case for the Phase 4 target, not an average. Contacts, falls and
    scoring use the true pose. Noise is seeded by case name.
74. **4a results** (300 pairs, seed 0, + 21 named and doorway cases):

    | run | reachable pairs | all reachable | falls | runs with counted contact |
    |---|---|---|---|---|
    | before, true pose | 273/300 (91%) | 290/318 | 1 | 23 |
    | after, true pose | **295/300 (98%)** | 312/318 (98%) | 0 | 4 |
    | after, 5 cm / 2 deg noise | **248/300 (83%)** | 263/318 (83%) | 2 | 38 |

    - The true-pose target (>= 98%) is met; the noise target (>= 95%) is not.
    - With noise, 30 of 55 failures are in one place: the passage west of the dining table (x 3.8, y 3.8-4.9), 0.688 m clear
      against the robot's 0.601 m with arms, 4.3 cm a side. tools/narrow_places.py marks it too tight at a 0.05 m margin. A 5 cm
      error puts an elbow on the wall there whatever the follower does. For the owner (gate).
    - Other noise failures: 11 watchdog stops (doorway arm jams, final turns), 7 no-path (an arm swings a passive door leaf into
      the path, then the replan finds no way), 2 falls on the balcony sill (crossing off square).
    - The 3 unreachable cases reported in 2.2-2.6 s wall during the 16-worker runs, against the 2 s limit (0.5 s in the baseline
      run). Run alone they pass. The cost-map build is unchanged (0.56 -> 0.58 s); the machine was slower during those runs (the
      same suite took 1158 s against 362 s).
    - Spec conflict, for the owner: 4a step 3 says not to shrink the safety margin below 0.05 m, but the margin outside doorway
      zones has been 0.02 m since decision 56 (owner). Nothing was shrunk; raising it to 0.05 would cut the living room and balcony
      off at the dining-table passage (decision 54).
75. **Tight passage: dining_table_west** (owner, 2026-12-24, at the 4a gate: "mark the dining table passage as a tight passage").
    `model/articulations.yaml` `nav_tight_passages` gets the box x 3.6-3.95, y 3.65-5.15: centre positions along the passage
    (centre line x ~3.76, clearance 0.338 m from y 3.7 to 5.1, opening past 0.4 m at both ends). The doorway rules apply there
    (decision 61): arms may brush the wall. Results (300 pairs, seed 0; pairs are never drawn inside zones, so this draw differs
    from decision 74's):

    | run | reachable pairs | all reachable | falls | runs with counted contact | unreachable in 2 s |
    |---|---|---|---|---|---|
    | true pose | 291/300 (97%) | 309/319 | 2 | 4 | 3/3 (0.50 s) |
    | 5 cm / 2 deg noise | 281/300 (94%) | 298/319 | 1 | 7 | 3/3 (0.71 s) |

    Both are one point short (98% needs 294, 95% needs 285); on 300 pairs one point is about one standard error. What is left
    is mostly doors: watchdog stops with an arm caught on a passive leaf or jamb (door_04, door_05, door_06; and in the new
    passage with noise), and no-path ends after an arm swings the door_04 or door_06 leaf across the path. Falls: the balcony sill
    and one after 32 contact ticks in the living room.
76. **Tried and reverted** (2026-12-24): stepping towards more clearance after a stall in a tight place, and keeping the old path
    for up to 5 s when a mid-trip replan finds no path. Of the 23 stuck and no-path cases (both modes), 1 passed: the arm is
    caught on a passive door leaf, and every move pushes the leaf back (the map changed every 0.5 s throughout). Code returned to
    the state measured above (one case rerun tick for tick).
77. **4a gate approved** (owner, 2026-12-24: "Accept 4a at 97% / 94% and move on to 4b (sensors), with the door problem logged as
    a known issue"). Accepted at 291/300 (97%) with the true pose and 281/300 (94%) with 5 cm / 2 deg noise (decision 75).
    **Known issue, open:** the arms catch on passive door leaves (door_04, door_05, door_06): the robot pushes a leaf into its own
    way and the watchdog stops it, or a swung leaf blocks the path and the replan finds none. Untried options: more planner cost
    near movable parts, door hinge friction or damping in the scene (owner's call), a larger evaluation.
78. **4b sensor values and model changes** (2026-12-24). Every value in `config/sensors.yaml` cites a document, page and
    table, or is marked `tuning: true`. Read from the datasheets the owner put in `raw/datasheets/` (not committed): Intel D400
    series 337029-017, Bosch BMI055 BST-BMI055-DS000-08, TDK ICM-42688-P DS-000347 v1.6, ST VL53L5CX DS13754 Rev 2. Choices:
    - **Camera IMU:** the spec names the BMI055. The D400 datasheet says only the older D435i (K38179-100) has it; the current
      K38179-110 has a BMI085 (p.71, PCN 118035). BMI055 figures used, as the spec says.
    - **IMU offsets:** both datasheets give a +- tolerance, not a standard deviation. Each run draws its constant bias uniformly
      inside it. Neither datasheet gives bias instability, so the bias random walks are tuning values. They are chosen so the
      Allan curve turns up after about 10-100 s.
    - **Resolution 848 x 480:** the spec default. It is a D435i depth mode, but the datasheet calls no resolution
      "recommended"; that claim comes from a RealSense tuning paper that was not read. Minimum depth 0.195 m at this resolution
      (p.85).
    - **Masses:** the D435i adds 75 g (p.69). The ToF board mass was pending here: the module datasheet has no mass and the
      board was not yet chosen. It is now 5 g per board (decision 81; robot 16.421 kg); the figures below are from before:
      robot 16.406 kg (upstream 16.331). Phase 1 walk test, 60 s on the flat floor, seeds 0/1/2: no fall, max tilt 13.8 / 14.2 / 13.0 deg (upstream
      13.8 / 13.3 / 12.8), min torso height 0.615-0.618 m. nav_eval with the sensor robot (300 pairs, seed 0, true pose,
      `--scene model/scene_bhl_sensors_nav.xml`): 294/300 (98%), all reachable 312/319, 1 fall, 2 runs with a counted contact,
      unreachable 3/3 reported in 0.57 s. The robot without sensors scored 291/300 (decision 75).
    - **ToF side mounts** moved out to 0.105 m along their 45 deg axes, to (0.0742, +-0.0742, 0.62). The torso shell is at
      0.099 m there; at the first position (0.0885 m) every ray hit the robot's own shell 1 mm away. Over a 4 s walk, no ray
      now hits the robot, and the zones are valid 100% / 96% / 100% of the time (front / left / right).
    - **Lights:** the sensor scene marks its 58 lamps inactive. Each frame, the camera switches on the 8 nearest to itself (the
      fixed-function limit), the rule of the camera evaluation (decision 67).
    - **One render pass per imager:** colour and depth are read from the same pass. MuJoCo's Renderer makes a second, segmented
      pass for depth. The two depths differ by more than 1 cm on 0.29% of pixels, all at or next to object edges (antialiasing);
      the 99th percentile elsewhere is 0.2%. Live runs use the shared pass. Scoring (`tools/sensor_eval.py`) uses the exact pass
      (`exact_truth`). The projector's ray cast runs on a second thread while the GPU renders.
79. **4b rig, logs, replay, viewer** (2026-12-24).
    - `sensors/rig.py` polls every sensor after each physics step, on its own grid of the sim clock. Each sample carries
      t_sample (true), stamp (the sensor's clock: the camera and camera IMU run `camera_imu.clock_offset_s` ahead) and t_ready
      (t_sample + latency). A queue hands samples out in t_ready order.
    - **Lockstep** (default for tests): every frame is rendered and matched, and the sim waits for it. With lockstep off, a
      frame is skipped while the previous frame's render + match time has not yet passed on the sim clock. The count of skipped
      frames is kept.
    - **MCAP** (`sensors/mcaplog.py`, files in `logs/`, gitignored): JSON messages with JSON schemas, Foxglove schemas for the
      images, calibration, pose and transforms. log_time = t_ready and publish_time = stamp. Truth goes on /truth/... topics and
      the drawn IMU biases in the metadata. `sensors/replay.py` yields samples in log-time order at any speed. It leaves truth
      out unless asked, so no estimator reads it by accident.
    - **Log size** is about 25 MB per sim second, mostly the two noisy IR images as PNG (a 60 s walk is about 1.5 GB). Logging
      the images is switchable (`--no-images`).
    - **Viewer:** `python -m sim.server --sensors` runs the rig and streams contacts and ToF at 10 Hz and the newest camera
      frame at up to 4 Hz. The web page (`web/src/sensors.js`) has four toggles: camera image, depth overlay, ToF zones and
      foot contacts. The server's rig runs with lockstep off.
    - nav_eval gets `--scene`.
80. **4b results** (2026-12-24; `tools/sensor_eval.py`, renders in `docs/renders/sensors_4b/`).
    - **Depth fill rate** (0.3-3 m; 54 standing poses along the nav_eval paths, all 8 labelled rooms): 0.833 active, 0.664
      passive. Active is 0.81-0.84 in every room. Passive ranges from 0.56 (kitchen) to 0.78 (balcony). SGBM cannot match the left
      128 columns (its disparity range), so about 15% of the image never fills and 0.85 is the ceiling. The real D435i has the
      same left band.
    - **Depth error:** the median |error| follows z^2. The least-squares fit 0.0122 z^2 (active) means a disparity error of
      0.26 px (f 433 px, B 50 mm). The active median stays under 2% of distance up to 2 m, the datasheet's range (0.8% at
      0.6 m, 1.85% at 1.9 m, 2.3% at 2.1 m). Passive is 2.1-4.5% between 0.9 and 2 m. The RMS is larger (outliers from
      mismatched pixels at edges and on bare walls). The datasheet's figure is plane-fit spatial noise on a flat target, which
      leaves those out.
    - **Allan deviation** (each channel's noise model alone, 1 h at its own rate): at tau = 1 s every axis is within 0.3-2% of the
      datasheet density (torso gyro 0.0029 deg/s against 0.0028, accel 0.073 mg against 0.070; camera gyro 0.0141 against
      0.014, accel 0.160 against 0.150 mg). The curves turn up after 10-30 s, from the bias walk (tuning).
    - **GPU** (owner, 2026-12-24): rebuilt `.venv` on uv's own Python 3.11.18 (it had been on the Microsoft Store Python). The
      Windows per-app GPU setting has no effect on MuJoCo's offscreen OpenGL. Setting `SHIM_MCCOMPAT=0x800000001` does work (the
      owner found it), but only if it is set before onnxruntime is imported: once onnxruntime is imported, the process stays on
      the Intel GPU (tested). The switch is set (Windows only, `setdefault`) in `robot/walker.py` before its onnxruntime import,
      and in `sim/__init__.py`, `sensors/__init__.py`, `tools/cam_eval.py` and `tools/floor_walk.py`. Each recording stores the
      GPU name in its metadata (`run.gl_renderer`).
    - **Ray casts on threads:** `sensors/raycast.cast` splits fans of 256 rays or more over up to 8 threads (mj_multiRay
      releases the GIL). The result is identical, ray for ray, and 5000 rays drop from 108 to 17 ms. The MCAP logger encodes a
      frame's 4 PNGs in parallel.
    - **Speed** (`tools/sensor_record.py`, living room to hall, 24 s sim, arrived, no fall, RTX 4060 laptop GPU):

      | mode | wall | real-time factor | camera frames | notes |
      |---|---|---|---|---|
      | lockstep, active, all streams logged | 95.6 s | 0.25 | 720 of 720 | per frame: render 52 ms, match 27 ms (median); PNG logging 21 s |
      | camera off | 19.1 s | 1.25 | 0 | physics 11.0 s, ToF and the other sensors 5.5 s |
      | lockstep off (frames dropped while busy) | 42.8 s | 0.56 | 242 of 720 | 10 frames per sim second |

      Before (Intel iGPU, single-threaded rays and logging): 0.087 / 1.01 / 0.46. The depth evaluation, re-run on the NVIDIA
      GPU, gives the same results within 0.003 (fill 0.833 active, 0.664 passive; fit 0.0122 z^2).
    - **Timing check:** with a 5 ms camera clock offset, the camera IMU stamps run 5.000 ms ahead and the other sensors 0. The
      latencies come out as configured, and the queue delivers samples in t_ready order.
81. **ToF board: SparkFun Qwiic ToF Imager - VL53L5CX (SEN-18642)** (Claude, 2026-12-25; the owner had no preference and asked
    Claude to choose and record why). The sensor stays the ST VL53L5CX (spec); this picks the board that carries it.
    - **Why this board:**
      - Fully documented: the schematic (rev v10) and a dimensioned outline are published (open hardware, CC BY-SA 4.0). The
        mount, wiring and address plan below can be checked against them. Pimoroni's VL53L5CX breakout was the alternative,
        but its page could not be read (rate-limited), so nothing about it could be verified.
      - Three boards on one bus: every VL53L5CX boots at I2C address 0x29 (schematic). LPn is broken out (pad J1), so the
        host can hold two in reset, readdress the third, and so on. INT (J5) and I2C_RST (J6) are broken out too. INT gives a
        data-ready signal at 15 Hz instead of polling.
      - Two Qwiic (JST-SH, locking) connectors per board: the three can be daisy-chained with locking plugs. On a walking
        robot that is safer than jumper wires on 0.1 in pins (also broken out, for soldering).
      - Pull-ups are cuttable (2.2 k on SDA/SCL, jumper "I2C"). Three boards in parallel make about 730 ohm, so cut the
        jumper on two of them. The power LED can be cut too (JP7).
      - Four mounting holes on a 0.80 x 0.90 in pattern on a 1.00 x 1.00 in board, for a rigid bracket. The ToF zones are
        only as good as the mount's angle.
      - Price US$32.50 each (US$97.50 for three); SparkFun's Arduino library supports it.
    - **Limits:**
      - 3.3 V only (no regulator; module VCC 2.5-3.6 V), so the bus and supply must be 3.3 V.
      - The board is 25.4 mm square, against the 6.4 x 3.0 mm module. It fits inside the torso-shell clearance at the
        decision-78 mounts, which were set for the module. Check the fit when the bracket is drawn.
      - No mass is published (SparkFun page, schematic, module datasheet DS13754).
    - **Mass 5 g per board, tuning** (`config/sensors.yaml` `tof.mass_kg`): 1.6 mm FR4 at 25.4 x 25.4 mm is about 1.9 g; module,
      two JST-SH connectors and passives about 0.6 g; a short Qwiic cable and a share of the bracket about 2.5 g. Weigh one
      board and replace the figure. The scene's mass sits on the module-sized box at the mount (its inertia is negligible).
      Robot 16.421 kg (upstream 16.331; 16.406 before).
    - **Checks with the board mass:**
      - Phase 1 walk test, 60 s on the flat floor, seeds 0/1/2: no fall; max tilt 13.7 / 15.0 / 12.9 deg (14.2 before on
        seed 1, 13.3 upstream); min torso height 0.615 / 0.616 / 0.619 m.
      - A strict-config recording (no pending values allowed) runs.
      - nav_eval was not re-run for 15 g.
82. **4b gate approved** (owner, 2026-12-25: "Approve 4b, commit and open a PR"). The owner accepted the real-time factor
    with the camera on as it is (decision 80: 0.25 lockstep, 0.56 with frames dropped).

## 2026-12-25: Phase 4c, three odometry sources (SPEC_PERCEPTION.md; branch phase-4-perception)

83. **Projector `alternate`: emitter on for even frames, off for odd** (2026-12-25). With the emitter on, VO locks onto the
    projector's dots. They move with the camera, not with the scene. On the 4b recording (24 s, emitter always on), VO's
    frame-to-frame motion came out near zero: 0.5 mm per frame median against about 7 mm of real motion, with a residual of
    only 0.16 px. On a 13 s test walk, VO on every frame drifted 8.9% of the path with 20 deg of heading error; on the
    emitter-off frames only, 0.7% and 0.07 deg.
    - So the walks are recorded with the emitter alternating, and VO uses the emitter-off frames (15 Hz). The emitter-on
      frames give the full-fill depth that 4e's map matching needs.
    - The D400 datasheet lists only a Laser Power On/Off control (p.94). Switching it per frame is a RealSense SDK option
      that was not read, so the alternation is a design choice (`d435i.projector.mode: alternate`), not a cited value.
    - Each logged image and depth frame now carries its emitter state (`emitter`: active / passive), and replay puts it
      in `StereoFrame.mode`.
84. **4c recordings** (2026-12-25; `tools/odom_walks.py`):
    - **Walks:** five, each a `tools/sensor_record.py` run in lockstep, with its own seed (so the IMU biases differ).
      - The logs leave out the right IR image and MuJoCo's true depth (size: about 19 MB per sim second instead of 25).
        Stereo depth is logged.
      - The plain-wall stops are the camera evaluation's views with the fewest ORB keypoints (painted walls).
    - **Slow walks and floor steps:** the follower crosses floor steps at its top speed, and below about 0.35-0.4 m/s
      the policy stalls on the edge (decisions 43, 57). The first slow loop (0.25 m/s) got stuck at the balcony sill. The
      recorder now walks any leg whose planned path crosses a floor step at 0.4 m/s, and logs each leg's top speed.
    - **Memory leak, fixed:** the rig pushed every sample into its ready-queue, and nothing emptied it. Every camera frame
      stayed in memory, and the first three recordings ran out of memory together after about 8 minutes. The queue is
      now opt-in (`SensorRig(queue=True)`, and the caller must drain it). The viewer server had the same leak over long
      sessions.
    - **Replay bug, fixed:** with a topic filter, the frame join waited for topics that had been filtered out.
    - **Doorways walk, recorded twice:** on the first recording, the leg master bedroom -> hall found no path, and the
      walk ended there. The most likely cause is a passive door leaf pushed shut, the known 4a door problem. The recorder
      now logs every door's angle at the end of each leg. The route was reordered so the master bedroom and its toilet
      come last, and the second recording completed. Its door log shows the robot pushing door_04 from 70 to 45 deg on
      the last leg (toilet -> master bedroom).
    - **Slow loop and fast loop came out close:** the slow loop took 212 s and the fast loop 203 s over the same 44 m.
      Below 0.2 m/s the policy settles into a stand (follower `v_min`), and legs that cross a floor step run at 0.4 m/s
      anyway. The fast loop only reaches 0.6 m/s on straight stretches: turns and tight places cap both walks. The
      table gives each walk's measured speeds.
85. **4c estimators** (2026-12-25; `perception/`). Every parameter is in a params dataclass and is a tuning value.
    - **Visual odometry** (`perception/vo.py`):
      - Shi-Tomasi corners, tracked with pyramidal Lucas-Kanade. The tracker starts from the camera gyro's rotation-only
        prediction, and a forward-backward check drops bad tracks.
      - Depth for each point is the median of its 3x3 stereo-depth neighbourhood, dropped on depth edges.
      - Motion from PnP + RANSAC seeded with the gyro rotation, then Levenberg-Marquardt on the inliers.
      - Covariance sigma^2 (J^T J)^-1 from the reprojection Jacobian, carried to the camera's motion. Depth noise is not
        in it yet (the NEES check in 4d will show whether it needs scaling).
      - Quality flag with a reason: few_tracks, few_depth, pnp_failed, few_inliers or gap.
      - A bad frame is bridged with the gyro's rotation over it (no translation). Without that, on the fast loop two
        frames flagged few_depth at 74 s lost a 10 deg turn, and VO's heading error jumped to 14 deg and stayed there.
        With it, the fast loop's VO ends 0.29 m off instead of 1.87 m. So "VO" below uses the camera gyro twice: to
        predict feature motion (spec) and across bad frames.
    - **Leg odometry** (`perception/legs.py`):
      - A foot is planted when its heel or toe switch is on.
      - Base velocity v = -(w x c + dc/dt) from the forward kinematics of the encoders (the robot's own MJCF, base fixed)
        and the torso gyro. With both feet planted, the two estimates are averaged and their difference is the slip
        signal.
      - The covariance grows during foot switches and with that disagreement.
      - Legs give no heading of their own, so the leg track is rotated with the IMU strapdown's attitude.
    - **IMU strapdown** (`perception/imu.py`):
      - Roll and pitch from the first 100 accelerometer samples; heading and position from the caller.
      - Gyro integrated on SO(3); specific force rotated to the world with gravity added back, including the IMU's
        lever arm.
      - No bias removed.
    - **True pose kept out:** `perception/` imports nothing from the simulator side and names no truth topic or room,
      and `tests/test_perception_no_truth.py` checks this. The scoring tool `tools/odom_eval.py` reads the truth; it
      gives each source the true pose at the start of the log and scores it.
86. **4c results** (2026-12-25; `tools/odom_eval.py`; table and plots in `docs/renders/odom_4c/`, summary in docs/report.md):
    - **VO (dark frames, gyro-bridged):** end error 0.04-0.29 m over 29-45 m (0.1-0.8%), RPE over 1 m 0.7-1.1%, heading
      0.4-1.4 deg/min (max 4.6 deg). The best source by far, and optimistic: the sim has no motion blur, exposure changes,
      rolling shutter or calibration error.
    - **Leg odometry:** 5.2-8.6% with the IMU heading; 0.6-1.3% with the true attitude (diagnostic). Its velocity error is
      0.024-0.043 m/s RMS at 10 Hz. Its error is the gyro's heading drift plus per-step noise that averages out.
    - **IMU strapdown:** heading 6.6-18 deg/min; position off by 7-47 km at the end of each walk.
    - **For 4d:** the filter needs the gyro bias in its state (as the spec has it) and VO's relative rotation to hold the
      heading; legs and zero-velocity updates bound the velocity.
    - **Not changed:** the leg covariance thresholds (foot switches 49-72% of the time, slip flags 21-26%) and VO's
      covariance (no depth noise) are left for the 4d NEES check to tune.
87. **4c gate approved** (owner, 2026-12-25: "Approve 4c, commit and open a PR"). Accepted as recorded: the slow and fast loops
    are close in speed (decision 84), and no separate fast-straights walk was recorded.

## 2026-12-25: Phase 4d, the fusion filter (SPEC_PERCEPTION.md; branch phase-4-perception)

88. **Leg odometry, what the filter found and what changed** (2026-12-25; `perception/legs.py`, `perception/estimate.py`):
    - **The 'heel' and 'toe' switches split the sole across its width, not along it.** The two touch zones sit 3.6 cm
      apart sideways (inner and outer half of the sole); the sole is 22 cm long. So "planted" always puts the fixed point
      mid-foot, and the foot rocks about its heel edge at touch-down and its toe edge at toe-off. This is a 4b sensor-layout
      bug (`foot_contact.sites.heel_toe_split` splits the wrong axis). Fixed after the first 4d gate, at the owner's
      request, and the 5 walks re-recorded (decision 94).
    - **Contact point, new option `contact_point="sole"`:** the lowest corners of the sole box (from the MJCF, as a real
      robot has its URDF), using the filter's attitude. Velocity error per sample 0.038/0.044/0.057 m/s (x/y/z) instead of
      0.044/0.055/0.074 (doorways walk).
    - **Lift-off, new option `hold_s=0.04`:** in the last 40 ms before a foot lifts, its "planted" velocity is wrong by
      -0.07 to -0.13 m/s vertically and up to 0.15 m/s horizontally (the switch's debounce and hysteresis keep it on while
      the foot rises). Each velocity is held 40 ms and dropped if that foot lifts off within it; the rest reach the filter
      40 ms late, at their own stamps (spec step 3). About 9,400 samples dropped on the doorways walk.
    - **Vertical bias:** even so, the legs read the base as sinking by 0.01-0.03 m/s on every walk, and see only 35-50% of
      the base's real vertical bobbing (cause not pinned down; contact compliance is the suspect). The filter carries it as
      a state (`bl`, world vertical, random walk 0.01 m/s/sqrt(s), tuning). Without it the height drifted 1-3 m with a
      sigma of 3-15 cm.
    - **Covariance:** vertical sigma 0.1 m/s (`sigma_vz`), foot-switch gain 2 instead of 4 (NEES during switches was 0.4
      against 3), at most 100 Hz into the filter (errors stay correlated for about 10 ms: lag-1 autocorrelation 0.71).
      All tuning values. `perception.legs`' own defaults are unchanged, so `tools/odom_eval.py` still reproduces 4c; the
      filter's settings are `perception.estimate.LEGS_4D`.
    - **Velocity in the base frame, not the world:** with a world velocity, IMU + legs "observed" heading that it cannot
      observe (EKF linearisation): on the fast loop the gyro z bias walked to -0.6 deg/s (true +0.17) and the heading error
      to 140 deg. With base-frame velocity, gravity enters only through roll and pitch and the legs' update leaves heading
      alone.
89. **VO covariance** (2026-12-25; `EKFParams.vo_cov_scale`, `vo_rot_floor`, `vo_pos_floor`, tuning):
    - Checked against the truth frame by frame (`tools/fusion_eval.py --diag`): VO's own NEES was 34 against 6
      (rotation 8.7 and translation 7.6 against 3). Its errors are nearly uncorrelated frame to frame (lag-1 below 0.2).
    - Times 2, plus floors of 0.02 deg and 0.5 mm per axis: NEES 1.5-3.7 against 6 on the walks, a little cautious.
    - **VO biases, found, not fixed:** VO under-reads the camera's vertical motion by 6-11% and reads 0.8% of forward motion
      as vertical (about 0.35 m of false height over a 44 m walk), with a matching pitch bias of about 0.007 deg per frame.
      Heading is unaffected. A camera-pitch misalignment state (`cx`, sigma 1 deg) was added for it, as a real mount has a
      tolerance; it settles at about -0.1 deg and changes the results very little.
90. **Filter structure and startup** (2026-12-25; `perception/ekf.py`):
    - **Start attitude from the caller:** the walk logs begin with the robot dropping onto its feet (0.09 m of motion and
      5.8-15 m/s^2 in the first 0.1 s). The accelerometer alignment there gave a garbage tilt and the filter left at
      0.5 m/s. The filter now takes the known spawn attitude (as 4c gave VO); accelerometer alignment remains for a robot
      that starts standing still. This drop is probably also part of 4c's kilometre-scale strapdown error.
    - **IMU model noise `accel_model` 0.02 m/s^2/sqrt(Hz) (tuning):** with the datasheet white noise alone the filter
      trusted its prediction too much. On a U-turn in the slow loop its vertical velocity error grew by about 0.03 m/s^2,
      VO's innovations grew until the gate rejected every frame, and the height ran away by 9 m (518 VO frames rejected).
      With it: 28 rejected.
    - **Lock-out guard:** after 5 VO (or 20 leg) rejections in a row, the next one is applied with its covariance inflated
      just enough to pass the gate, logged as "inflated". It never fires with the final tuning.
    - **Height prior (assumption, tuning):** both vertical channels are biased (decisions 88, 89), and nothing else gives
      height until 4e. A weak update at 1 Hz holds the base near its start height (sigma 5 cm): true in a single-level home
      with floor steps of a few cm. `EstParams.height_sigma = 0` turns it off; 4e's floor match replaces it. It does not
      touch x, y or heading.
    - **Gate:** chi-square at 99.9% on every update's normalised innovation (tuning). Chi-square quantiles are computed in
      the module (no scipy), checked against the tables.
91. **Zero-velocity updates** (2026-12-25): both feet planted and every joint's encoder speed under 0.05 rad/s for 0.1 s,
    at most every 50 ms; zero velocity (sigma 0.01 m/s) plus zero turn rate from the mean gyro (all tuning). The turn-rate
    sigma is 1 deg/s: in the stand windows of the walks the robot still turns 0.5-0.6 deg/s RMS in yaw (up to 0.9). With
    0.5 deg/s, one burst of updates on the fast loop pulled the gyro z bias the wrong way and the heading jumped 11 deg.
92. **Late measurements** (2026-12-25): VO results reach the filter 42-49 ms after their frame (median; p95 53-56 ms): the
    camera's 33 ms latency (tuning) plus VO's own compute time, measured per frame on this machine (median 9-16 ms) and
    replayed. Held leg velocities arrive 40 ms late. The filter keeps 1 s of events with a checkpoint before each, goes back
    to the stamp, applies the measurement and re-runs everything after it: 10,000-20,000 rewinds per walk, none older than
    the history. A measurement is applied at the last IMU sample at or before its stamp (within 1 ms).
93. **4d results** (2026-12-25; first run, on the walks recorded before the foot-switch fix; replaced by decision 94's
    numbers, kept here for the record; those logs are in `logs/walks_v1/`):
    - **IMU + legs:** end error 0.005-0.74 m (0.1-1.7%), heading 1.0-3.3 deg/min. 4c's legs with the IMU heading: 0.08-3.5 m
      (0.9-8.6%), 6.6-18 deg/min. NEES within its bounds on every walk (full pose 0.9-6.2 mean, against 6).
    - **IMU + legs + VO:** end error 0.02-0.21 m (0.1-0.5%), heading 0.04-1.0 deg/min, max error 0.04-0.21 m. Against VO
      alone: better on the fast loop (max error 0.17 vs 0.29 m) and the plain walls (0.06 vs 0.23 m), the same on the spin
      and doorways, worse on the slow loop (0.21 vs 0.07 m). RPE over 1 m 0.5-0.8% (VO alone 0.7-1.1%).
    - **Consistency:** the navigation pose (x, y, heading) is consistent: NEES mean 2.2-4.7 against 3, 97-98% of samples in
      the 95% bounds. The full 6-dof pose with VO is overconfident (mean NEES 8-18 against 6) because of height: VO's
      vertical bias (decision 89) and the height prior leave about 5 cm of height error with a 1 cm sigma.
    - **Rejections:** legs 2-67 per walk (of 9,500-17,000), VO 1-29 (of 1,800-3,200) plus 0-9 skipped for VO's quality
      flag, no zero-velocity or height rejections, no late measurements dropped.
94. **Foot switches fixed, walks re-recorded, 4d re-run** (2026-12-25; owner's call at the first 4d gate):
    - **Fix** (`tools/11_sensor_scene.py`, `model/bhl_sensors.xml` regenerated): the heel/toe split now picks the sole's
      forward axis from the foot geom's world orientation at the rest pose, not from its own frame (the ankle body is
      rotated 90 deg, so its own x was the sole's width). Each zone is half the sole's length (0.11 m apart along x on
      both feet, checked by forward kinematics). Only the 4 sites changed; mass 16.421 kg and the physics are unchanged.
    - **Re-recorded** the 5 walks with the same seeds and commands (`tools/odom_walks.py`): no falls, every leg reached
      its goal. The old logs moved to `logs/walks_v1/`. MP4s of the camera (IR left beside depth, the projector-off frames,
      15 fps) per walk and all together: `tools/walk_video.py`, in `work/videos/` (not committed).
    - **4c re-run** on the new logs (`tools/odom_eval.py`): VO and IMU strapdown don't use the switches and are within a
      few cm of the first run; legs with the IMU heading end 0.10-3.5 m off (first run 0.08-3.5 m).
    - **Contact point, checked again:** with heel and toe now correct, the 4c contact point ("sites") could have worked.
      Doorways walk, velocity error per sample (x/y/z): `LEGS_4D` (sole corners, 40 ms hold) 0.037/0.041/0.050 m/s; sites
      with the same hold 0.049/0.041/0.047; sites as in 4c 0.050/0.043/0.060. `LEGS_4D` kept.
    - **Leg covariance times 2** (`EKFParams.leg_cov_scale`, tuning): on the new logs IMU + legs was overconfident in
      x and y on two walks (navigation NEES mean 8.2 on the plain walls with 56% of samples in the 95% bounds, 5.9 on the
      doorways with 75%). Leg errors stay correlated: averaged to 10 Hz the error is still 0.028 m/s, where independent
      samples at 0.038 would give 0.012. With 2: 1.7-4.5 and 95-99% in bounds on the four walking walks (the spin is
      cautious, 0.44). With 3 it is only more cautious. Cost: IMU + legs ends further off on the two loops (slow 0.66 to
      1.08 m, fast 0.81 to 0.98 m), closer on the doorways and plain walls. With VO the end errors are level or better.
    - **Results** (`docs/renders/fusion_4d/`, summary in docs/report.md):
      - IMU + legs: end error 0.015-1.08 m (0.2-2.4%), heading 0.5-4.2 deg/min; 2.5-17 times closer than 4c's legs.
        NEES: navigation pose 0.44-4.5 mean (78-99% in bounds), full pose 0.8-5.0.
      - IMU + legs + VO: end error 0.02-0.17 m (0.1-0.4%), heading 0.16-0.88 deg/min, max error 0.05-0.18 m. Against VO
        alone (max error): better on the fast loop (0.15 vs 0.29 m) and the plain walls (0.06 vs 0.23 m), level on the
        spin (0.05 vs 0.05) and doorways (0.13 vs 0.14), worse on the slow loop (0.18 vs 0.07). RPE over 1 m 0.5-0.8%
        (VO alone 0.7-1.1%). NEES: navigation pose 1.7-3.8 mean (96-99% in bounds); full pose 7.8-16.9, still
        overconfident in height (decision 93).
      - Rejections (with VO): legs 0-18 per walk, VO 1-29 plus 0-9 skipped for VO's flag, no zero-velocity or height
        rejections, no late measurement dropped. VO delay into the filter 42-49 ms median.
95. **4d gate approved** (2026-12-25, owner): the fusion filter as in decisions 88-94, including the doubled leg
    covariance.

## 2026-12-25: Phase 4e, map correction (SPEC_PERCEPTION.md; branch phase-4-perception)

96. **Reference map** (2026-12-25; `tools/build_reference_map.py`, output `map/reference_cloud.ply` + `.json`):
    - **From the camera's scene, not the collision boxes:** points are sampled on the visual meshes of `model/apartment_cam.xml`
      (group 1), the surfaces the camera renders. The collision geometry (group 3) is a 4 cm voxel approximation that the
      camera never sees.
    - **Kept:** every visual mesh on the world body (walls, floor, ceiling, fixed furniture): 120 meshes, 1,675 m^2.
    - **Left out:** every body built from a manifest part (172 geoms: house doors, cupboard doors, drawers, the balcony
      slider, and the two `kind: fixed` parts, main_door and balcony_slider_b, which are doors whose real state is
      unknown as well); the 3 transparent materials (alpha 0.15-0.23, glass panes): stereo sees through glass, as the
      real camera does.
    - **Kept although in the manifest:** five parts have no pivot (hall_door_01, living_flap_01-03,
      master_bedroom_door_01: three flaps and two small cupboard doors). The MJCF builder never cut them out, so they are
      in the static mesh, closed, and the manifest gives no position to remove them by. The robust kernel handles them if
      they are open.
    - **Sampling:** area-weighted random points (4 per spacing^2, seed 0), thinned to one per 2 cm voxel, each with its
      triangle's normal. 2 cm is within the spec's 1-2 cm (tuning). 3,147,390 points, 76 MB.
    - **Not committed:** the PLY is generated, deterministic, and 76 MB, so it is gitignored (`map/*.ply`) like
      `assets/mjvis/`; its summary `map/reference_cloud.json` (scene and manifest hashes, counts, what was left out) is
      tracked. Rebuild: `tools/build_reference_map.py` (about 1 min).
    - **Height cut when matching:** the matcher loads the map up to 2.2 m (`tools/mapmatch_eval.MAP_Z_MAX`). Within its
      3 m the camera (0.80 m, pitched 20 deg down, 58 deg vertical FOV) sees nothing above 0.80 + 3 sin 9 deg = 1.27 m; the
      rest is margin for the robot's sway and floor steps.
97. **Open3D installs on Python 3.11 here** (2026-12-25, spec 4e step 3): open3d 0.20.0 from PyPI via uv (`uv add open3d`;
    pyproject.toml and uv.lock updated; only additions in the lock, no existing package changed). Point-to-plane ICP with a
    Tukey kernel runs natively on Windows, so WSL2 is not needed.
98. **Map matching** (2026-12-25; `perception/mapmatch.py`, house-agnostic; every value in `MatchParams`, tuning unless the
    spec gives it):
    - **Live cloud:** stereo depth of the projector-on frames (full fill; the projector-off frames stay with VO, decision
      83), 0.3-3 m (spec), every 2nd pixel, 2.5 cm voxels (spec 2-3 cm), statistical outlier removal (16 neighbours, 2 sigma):
      13,000-16,000 points, 30 ms.
    - **ICP:** Open3D point-to-plane, seeded with the filter's pose at the frame's stamp (a 5 s pose history in
      `EstimatedPose`), correspondence distance 20 -> 10 -> 5 cm (spec), Tukey biweight at half the stage's distance, at 2 Hz
      (spec 1-2 Hz), one match at a time. 230-400 ms per match on this machine (median); the result reaches the filter at the
      frame's stamp, a late measurement inside the 1 s history.
    - **How good one match is** (seeded with the true pose, the spin walk): xy error 19 mm median, heading 0.2 deg, with a
      forward bias of about 1 cm. The stereo depth itself is unbiased to a few mm (median along-ray residual at the true
      pose -7 to +1 mm in every 25 cm band from 0.25 to 3 m), so the bias comes from the 1.25-2 m band, where most points
      are and depth reads 2-7 mm short. Neither the distance schedule, more iterations nor the kernel scale moved it.
    - **Accept** (tuning): fitness >= 0.6 and inlier RMSE <= 3 cm (good matches: 18-23 mm, the depth noise; the first 2 cm
      limit refused most of them), a plausible correction under 0.3 m and 10 deg (spec), and the structure fitness below.
    - **Covariance:** Gauss-Newton information of the final alignment, normalised by the total weight, times the residual
      variance. `n_eff` = 1: a match's error is one bias shared by its thousands of points, so it does not shrink with the
      point count (fix NEES 1.7-2.6 against 6: a little cautious). `seq_inflate` = 10: consecutive fixes share that bias
      while the view stays similar. With n_eff 4 the filter's navigation NEES was 16.9-24.6 against 3, and with n_eff 1
      and no inflation 8.3-8.6. With the factor 10 it is 1.0-3.4, and the max error also fell (doorways 4.6 -> 1.9 cm). 1 Hz
      instead of 2 Hz was no better (2.3-4.5). Since decision 102 the factor is scaled by how sure the filter already is.
    - **Weak directions** (spec step 4): eigen-decomposition of the normalised information, rotation scaled by 1 m. An
      eigenvalue below 0.01 is weak (tuning: at 0.03 the open living room was flagged). Corrected 2026-12-26 from the 5
      walks (the 0.002-0.007 first written here was not measured): the 26 matches flagged weak have a smallest eigenvalue
      of 0.0036-0.0100 (median 0.0078); among the other accepted matches the smallest eigenvalue has a 1st percentile of
      0.011 and a median of 0.028, so the line sits at the edge of the weak ones, not in a gap. Along a weak direction the correction is dropped and the covariance set to 1 m sigma, so the filter
      keeps its own estimate there ("solution remapping", Zhang, Kaess & Singh, ICRA 2016). `tests/test_mapmatch.py`:
      synthetic corridor (weak along it, sigma >= 0.9 m, the seed's value kept, the offset across it recovered) and room
      (nothing weak, recovered to < 1 cm).
    - **Height prior off with a matcher:** the floor in each match gives height, roll and pitch, so `EstimatedPose` drops
      decision 90's height prior when it has a matcher (it stays for runs without one).
99. **Structure fitness** (2026-12-25; `MatchParams.struct_min` 0.35, tuning): the camera looks 20 deg down, so the floor is
    a large share of every cloud and matches at any x, y. In the synthetic room a seed 0.5 m off stopped 0.45 m off at
    fitness 0.61 and was accepted. So the fitness is also measured on the points not matched to a horizontal surface: 0.21
    in that case, 1.0 when right. On the walks, matches seeded from the true pose have a median of 0.69 and a 1st percentile
    of 0.28-0.46 (far points with depth noise beyond 5 cm), so the limit is 0.35.
100. **Innovation test and lost detection** (2026-12-25; `EstimatedPose.map_apply`, spec step 6):
     - **Found by the first teleport test:** after the robot was moved 5.3 m, ICP still found locally good alignments
       near the old estimate (fitness 0.6-0.87, corrections 0.1-0.2 m) for 10 s, and the filter took them. The cause is
       `seq_inflate`: it makes each fix's covariance about 14 cm, so the filter's chi-square gate could not see a 20 cm
       jump. Detection took 9.9 s.
     - **Fix:** each fix is first tested against the filter's pose at its stamp with the filter's covariance plus the fix's
       own single-fix covariance (`cov_single`, without `seq_inflate`, which exists for fusing correlated fixes, not for
       judging one), chi-square 6 dof at 99.9% (as the filter's gate). Failing it counts as a large innovation. On the 5
       walks it refuses 0-2 fixes per walk.
     - **Lost:** 5 failed matches in a row (low fitness or structure fitness, high RMSE, implausible correction, or the
       innovation test), with no fix applied for 3 s (both tuning) -> `status()` = 'lost', kept until `reset_status()`.
       A view with too few points or no map near it counts neither way.
101. **Start-up** (2026-12-25; spec step 5): the filter starts from the given pose with the uncertainty given to it (the test:
     0.15 m, 7.5 deg: the 0.3 m, 15 deg bound is 2 sigma). While its sigma is above 0.10 m or 3 deg, a match runs a wide
     search, and the plausibility limit becomes 3 sigma when that is larger than 0.3 m / 10 deg.
     - **Wide search:** heading seeds every 5 deg across +-3 sigma (at most +-30), then position offsets of 0.25 m in x and y
       around the best two, each refined down to 5 cm on clouds thinned 4 times. The best two by structure fitness are
       refined at full resolution, and the better one wins. Choosing by fitness at 20 cm picked a heading 8-10 deg off (the
       floor dominates). Heading seeds alone left one view of the balcony 0.26 m and 3 deg off, a minimum that later
       matches kept confirming. 4-5 s per wide match.
     - **Applied with its single-fix covariance:** with the inflated covariance, the first 15 deg correction landed only
       partly, and the next seeded matches stalled 0.3 m off. (Replaced on 2026-12-26 by decision 102's general rule.)
     - **Late fixes carried forward:** a fix older than the filter's 1 s history (a wide match) is applied as the rigid
       world correction it is, T' = (T_meas T_seed^-1) T_now, stamped now, its covariance grown by odometry drift over the
       gap. (The first drift model, 0.02 m/s and 0.1 deg/s, tuning, was replaced on 2026-12-26: decision 103.)
     - **One match at a time** in the eval, as on the robot: before this, several wide searches were in flight with stale
       seeds.

## 2026-12-26: Phase 4e, start-up made reliable (after the owner's review of the start-up failures)

The start-up test (8 starts per walk, offset by 0.3 m and 15 deg) converged in 27 of 40 starts. The owner asked for a fix
in general terms rather than special cases ("when a new situation arises we have to create another if else loop"), and said
that for this stage they would accept being within +-0.3 m (2026-12-26). The report gives both bars.

102. **A fix's weight follows how sure the filter already is** (2026-12-26; `EstimatedPose.fix_cov`; replaces decision 101's
     rule that only wide matches go in with their single-fix covariance):
     - **Found:** 9 of the 13 failed starts were at the right place but closed the last 0.2 m slowly (20 s or more): every
       fix after the wide one went in with `seq_inflate` 10, so each moved the filter only part of the way.
     - **The rule:** `seq_inflate` (k) is there because consecutive fixes share one bias, so k of them know about as much as
       one. That only matters once the filter's estimate comes from such fixes, i.e. once it is about as sure as one fix.
       lam = the smallest ratio of single-fix variance to filter variance over the 6 pose directions (generalised
       eigenvalue); the inflation is 1 + (k - 1) min(1, lam). Full once the filter is as sure as a fix in every direction,
       near 1 while it is much less sure in some direction. One rule for every fix, wide or seeded, with no new parameter.
     - **Normal walking unchanged:** on plain_walls the inflation was below 10 for 42 of 212 fixes, never below 2.95; max
       error 0.023 m before and after, x/y/heading NEES 1.42 -> 1.41. `tests/test_mapmatch.py` tests the rule.
103. **Carry-forward covariance from the measured drift and the fix's own heading error** (2026-12-26; `EstimatedPose._carry`):
     - **Found:** a wide match takes 4-10 s, and its fix is carried forward over that gap. The first drift model (0.02 m/s,
       tuning) made a 6 s carry add 0.12 m, so a fix good to 2 cm was taken as +-0.16-0.22 m and averaged with the old
       guess. After decision 102 alone the start-up test gave 31 of 40, but 6 starts reported a false 'lost'.
     - **Drift from 4d's measurements, not a guess:** position 1% of the distance walked during the carry
       (`carry_drift_frac`; 4d's fused RPE over 1 m is 0.5-0.8%, rounded up), heading 1 deg/min (`carry_drift_dpm`; 4d's
       fused heading drift is 0.16-0.88 deg/min, rounded up). The distance is the filter's path length, kept in the pose
       history, which now spans 15 s (a wide match takes up to about 10 s).
     - **The lever term:** carrying the correction turns the walked displacement d with the fix's rotation error, so the
       fix's covariance is propagated through dp' = dp - [d]x R_m dth (and the attitude through R'^T R_m). Without it, a
       1-2 deg heading error carried over about 3 m (5-10 cm) was left out: the filter took wide fixes 4-15 cm off as good
       to 2-3 cm, then refused correct fixes (0.1-1 cm off) in the innovation test, and in one start that led to 'lost'.
     - **Result:** 40 of 40 starts converge to 5 cm and 2 deg (median 11.3 s, max 20.5 s), none lost; all 40 are within
       0.3 m by 18.4 s. Open: the wide fix is still overconfident (heading errors 0.5-5.4 deg against a claimed 0.9-1.4 deg,
       NIS 12-14 against 6), but it no longer causes failures; not tuned further, to avoid fitting these 5 walks.
104. **The eval uses fixed match times, not measured wall time** (2026-12-26; `tools/mapmatch_eval.LATENCY`):
     - **Found:** with the measured ICP time, results depended on the PC's load: the same start settled to 1 cm in one run
       and stopped 13 cm off in another, and the start-up count moved between 27 and 32 of 40 from run to run.
     - **Now:** a seeded match takes 0.8 s of replay time (the 95th percentile of 112 measured, median 0.41 s) and a wide
       match 10 s (3.7-9.9 s measured), both pessimistic. Two identical runs give identical results, so the evals run 5 in
       parallel. `--measured-latency` restores the old timing. The robot will have its own latencies; the measured ICP times
       are still reported. The live lost test needs no change: the simulation waits for each match.
105. **4e results and what is left open** (2026-12-26; evidence in docs/report.md, 4e):
     - With VO and the map, all 5 walks stay within 5 cm and 2 deg for the whole walk: max error 0.019-0.036 m, max heading
       error 0.42-0.75 deg (4d: 0.045-0.176 m, 1.1-2.4 deg). x/y/heading NEES 0.8-3.1 (expected 3).
     - **Height overconfident:** the base reads 1-2 cm low on average (worst 6.5 cm) against a claimed 9 mm, so the full-
       pose NEES is 6.9-11.4 (expected 6) and the position NEES 3.6-9.4 (expected 3), from height alone (attitude 1.0-3.2).
       Better than 4d's height (about 5 cm off), and outside the 5 cm / 2 deg target, which is horizontal. Left open.
     - **Without VO** (legs + IMU + map), the max error is 0.022-0.098 m: over 5 cm on 3 walks. VO stays needed.
     - **Lost test:** teleported 5.3 m or 0.6 m / 30 deg, 'lost' after 2.96 s, and the robot stops (0.29 -> 0.008 m/s);
       without a teleport it stays 'ok'. The 3 s is mostly the `lost_after_s` minimum.
     - **Stretch goal (global relocalisation) not done.**
106. **4e gate approved by the owner** (2026-12-26). The map PLY stays gitignored (`map/*.ply`, rebuilt by
     `tools/build_reference_map.py`); `map/reference_cloud.json` is tracked.

## 4f: navigate on the estimate (2026-12-26)

107. **One config line selects the pose source** (`config/nav.yaml`, `pose_source`). `sim.server` and `tools/nav_eval.py`
     default to the estimate; `--pose truth` gives the old behaviour (needed by `tools/nav_replay.py` and `tour_remote.py`).
108. **The stop and slow rules live outside `nav/`** (`sim/supervisor.py`). Half speed applies to forward walking, not to
     turns in place or floor steps (the policy stalls when slowed there; tuning choice). Thresholds 10 cm, 20 cm and ToF
     0.15 m are the spec's (4f steps 2 and 3); the ToF rule acts above 0.05 m/s (tuning).
109. **Live runs model latency in sim time:** a match reaches the filter 0.8 s (seeded) or 10 s (wide) after its frame, as
     decision 104. One match at a time. Camera frames nobody uses are not rendered, to save time.
110. **ToF stop range stays at 0.15 m** (owner, 2026-12-26), although the robot still touches a surprise box at that range
     (about 9 cm stopping distance). 0.30 m avoided it in one trial but was not tested near walls and doorways.
111. **The 4e 'lost' rule gave false alarms on the way into the balcony** (11 of 12 'lost' stops in the first evaluation).
     Superseded by 114.
112. **The uncertainty demo cuts the camera and then the leg sensors**, because a camera cut alone did not reach 20 cm.
113. **Recording:** simulation speed (25 fps, one frame per policy tick); rendered from a copy of the model with the near
     plane at 1.8 m to cut the ceiling.
114. **'lost' rule revised** (owner asked, 2026-12-26). A low-fitness or high-RMSE match counts towards 'lost' only if its
     live cloud has at least `lost_min_points` = 10,000 points (tuning; good views give 14,000-17,000, the balcony approach
     2,000-9,000). A rejected fix or implausible correction always counts. Gating on the filter's sigma was proposed first and
     dropped: sigma is 1.2 cm after a teleport against 1.4-1.8 cm at the balcony. Checked with the teleport test on 3 seeds
     (all detected; far case 3.5-10.4 s, was 3.0 s) and `nav_eval` on new seeds 3-5.
115. **4f gate (Phase 4's final gate) approved by the owner** (2026-12-27), after trying it in the viewer. Recorded as known
     issues: one fall in seed 5 (cause unknown) and one 2-tick counted contact in seed 3.

## Phase 5a: close-out and safety fixes (2026-12-27, SPEC_CHANGING_HOME.md)

116. **`main` brought up to date by a local fast-forward** (`b1b832a` -> `cb478b5`). PRs 6-10 had been merged into
     `step-1a-isolate-and-close`, which is GitHub's default branch, so `origin/main` stopped at Phase 4c. Not pushed: a push
     to `main` publishes the Pages site, so that is the owner's step.
117. **The ToF stop range has a fourth term, `front_m` = 0.083 m** (`config/nav.yaml`, `sim/supervisor.py`). The spec's formula
     is v^2 / (2 braking) + v latency + margin. The foot swings up to 8 cm ahead of the sensor, more than the 5 cm margin, so
     without this term the formula describes where the sensor stops, not the robot. v is the commanded speed (the estimate's
     own speed carries the gait's sway).
     - **Measured** (`tools/stop_bench.py`, flat floor, 0.2-0.4 m/s, 12 gait phases each): braking 0.40 m/s^2, reaction 0.095 s,
       fitted to the largest travel per speed (largest residual 0.9 cm). From 0.4 m/s the sensor travels 21.5 cm on average and
       24.2 cm at most, not the 9 cm of 4f's single trial.
     - **Latency** 0.27 s = reaction 0.095 + ToF frame period 0.067 + ToF latency 0.067 + policy tick 0.04, all worst case.
     - Stop range: 0.28 m at 0.25 m/s, 0.44 m at 0.4 m/s (was 0.15 m at any speed; replaces decision 110).
118. **Camera loss is judged by what the filter accepted**, not by whether frames arrive: `EstimatedPose.vision_age()` is the
     time since a visual-odometry result or map fix last passed the filter's gates. While 'degraded', new goals are refused
     until the camera gives something again. Half speed follows the existing slow rule, so floor steps are still crossed at
     full speed (decision 108).
119. **Repeats:** each case runs 3 times (`--repeats`), each with its own sensor-noise seed; repeat 0 keeps the seed used
     before 5a. Results, plots and recordings are named `<case>__r<k>`.
120. **Contact classes are looked at after every physics step** (`sim/contacts.py`); the older counted / allowed rule (decision
     45) still decides pass or fail and still looks once per policy tick (40 ms), so results stay comparable with 4f. New:
     touching a new obstacle always fails a run. A moved part does not fail a run yet; the 5 deg limit is a 5f target.
121. **Flight recorder** (`sim/flight.py`): the 30 s buffer is on disk in 5 s segments, because 30 s of camera frames would take
     several hundred MB of memory per process. One file per kind of failure and run, written 1 s after the failure. It also
     keeps the whole scene's joint state at 50 Hz, so a fall can be posed again. Used by `nav_eval` and `loc_eval`;
     `lost_test`, `sensor_record` and the Phase 2 `floor_walk` tools have their own loops and do not have it.
122. **Curve-based ToF check dropped; the straight-ahead rule stays** (2026-12-27). The owner approved trying it with checks, the first
     being a replay on the saved stops at the attached toilet's step. It failed that one on 3 of 3 (docs/report.md, 5a), so it was
     not built. The obstacle there is the open leaf of door_06, not a wall. That doorway stays blocked until the approach to it
     changes (5e, or earlier if the owner says so).
123. **5a gate approved by the owner** (2026-12-27), with the attached toilet's doorway left for 5e: the robot overshoots the corner
     in its path there, steers back towards the open door_06 at step speed, and the stop rule halts it (decision 122).

## Phase 5b: narrower robot trial (2026-12-27, SPEC_CHANGING_HOME.md)

124. **The robot is chosen in `config/robot.yaml`** (`robot`, or the `ROBOT` environment variable for one run). `Walker` runs either policy; joints the
     policy does not drive are held by their own PD at the pose given there. Each entry can also carry the follower speeds that robot
     needs (`follower`), so choosing the robot chooses its speeds.
125. **Tuck pose of `legs_tucked`** (left; right mirrored): shoulder pitch -0.2, roll -0.25, yaw 0.75, elbow pitch 0.9, elbow roll 0. The spec's
     "within the hips' width" is impossible (shoulders reach +-0.211 m against +-0.147 m). Chosen for width, 4 cm from the torso, and nothing in the
     view of the ToF sensors or the camera.
126. **Follower settings for the legs policy: slowest walk 0.3 m/s, turns on the spot 1.0-1.1 rad/s** (tuning, on 25 pairs of seed 77). It stands still at
     0.25 m/s and turns unreliably below 1.0 rad/s. Stored with the robot in `config/robot.yaml` since 129; `humanoid` keeps the old speeds.
127. **Both robots were evaluated with both settings**, because the new settings alone make the current robot faster and touch doors more.
128. **Repeats on the true pose start with a small offset** (`nav_eval --start-jitter`, up to 1 cm and 2 deg, same for both robots). Without it, three
     runs of a case are identical.
129. **5b gate approved by the owner; the default robot is now `legs_tucked`** (2026-12-27), with the settings of 126. The spec's three conditions were met.
     `ROBOT=humanoid` runs the old one. Still to settle: 5e's planned 0.25 and 0.15 m/s are below what this robot walks.
130. **The ToF stop's values from 5a are kept for `legs_tucked`** (2026-12-27): measured again, its stopping distance and reach ahead are within them
     (docs/report.md, 5b). The own fit of the new data gives a negative reaction time, so it is not used.
131. **Two doorways with false 'blocked' stops are left for 5e** (owner, 2026-12-28): the attached toilet (known from 5a) and, new, the way out of the
     bathroom (1 of 3 live walks). With the ToF stop on, the walk through every room does not finish yet (docs/report.md, 5b).

## Phase 5c: door state tracking (2026-12-28, SPEC_CHANGING_HOME.md)

132. **The map draws doors from the door layer, never from the simulator** (`perception/doors.py`, `sim/nav_bridge.py`). The map read the true angles in
     two places, `SceneNav._movable` and `passage_doors`; both now use a private copy of the house model posed at the layer's values. Proved by
     `tests/test_doors.py` (moving every true joint changes neither map nor layer) and `tests/test_perception_no_truth.py`.
133. **Each door is a histogram over its range** (1.5 deg or 1 cm steps), updated by what each depth ray says: it ends on the leaf, passes through where the
     leaf would be, or is stopped earlier. The value reported changes only when a frame shows enough of the leaf from near enough.
134. **The balcony slider is fitted to the ToF sensors, not to the camera.** Stereo sees through its glass and gets only the handle. The simulated ToF sees the
     pane; **that a real VL53L5CX does so is unproven** and has to be measured on the real glass before relying on it.
135. **Tracked: 28 of the house's moving parts**: the 6 doors, the slider and 21 cupboard doors whose swing reaches floor the robot can stand on. Drawers and the
     other cupboard doors keep their last known state.
136. **Beliefs persist across goals; a simulator reset starts them again from the house model.** In `nav_eval`, true-pose runs are told their door states (nothing
     can see them there); runs on the estimate are not. So with the estimate, a goal behind a closed door is reported unreachable only after the robot has seen it.
137. **A point counts as house if the house has a surface within 2 sigma of the stereo noise along its ray** (camera only). Before, wall points at 3 m were taken for
     a leaf, and three recordings lost a door they had right. Found while the first final live run was under way; that run was stopped, its door
     results not looked at, and restarted from the beginning on the same seeds with the fixed code.
138. **5c gate approved by the owner** (2026-12-28), with the limits listed in docs/report.md, 5c.
139. **Obstacle and changes layers share one grid** (2026-12-28). A change is a live cell that is not forgotten when the robot leaves. It goes only when frames look through it at the
     height it was seen at: looking over a 10 cm box must not clear it.
140. **The floor is left out of the 5 cm "explained by the house" rule**, which would hide half of a 10 cm object. The floor has its own limit, 5 cm above it.
141. **Stereo points count only where the depth picture is dense and smooth.** Dark glass gives loose streaks, which put up to several hundred false cells at the windows. The price: thin or
     ragged things may be missed; not tested.
142. **ToF places obstacles only up to 1 m**; beyond that a zone is wider than 10 cm.
143. **Door walks recorded** (`logs/walks_doors`, seeds 20-24): random angles, stops facing doors, one door moved out of sight, true angles logged 10 times a second for scoring only. Kept
     free of tuning in 5c and 5d; `dr_spin` has no moved door.
144. **Phantoms are also counted if they were gone up to 5 s before the robot came**: 5e's planner could still go round them.
145. **The layers are only shown in 5d.** Neither the planner nor the safety stop reads them until 5e.
146. **5d gate approved by the owner** (2026-12-28), with the limits listed in docs/report.md, 5d.

## Phase 5e: planning with changes, door rules, recovery (2026-12-28, SPEC_CHANGING_HOME.md)

147. **Slowest steady walk instead of the spec's 0.25 and 0.15 m/s** (owner, 2026-12-28). `legs_tucked` is commanded 0.3 m/s near new things and in tight doorways
     (about 0.25 real), 0.35 when pushing or backing up, and starts with 0.4 m/s for 0.8 s, only when the way ahead is clear. No retraining. Settings in `config/robot.yaml`.
148. **Forearms and feet may touch a house door during a deliberate push** (owner, 2026-12-28). In the benches the torso never reached the door. Such contacts count as allowed; any
     other contact with a movable part or a new obstacle does not.
149. **Two maps for planning.** The strict one keeps full clearance from everything and allows no contact in doorways. The one with contact is used only if the strict one has no route.
150. **Closed-door cases in `nav_eval` on the estimate** pass if the robot sees the door and names it within 30 s; the old rule wanted a refusal within 2 s without moving. A closed door that can be
     pushed must be got through (proposed to the owner before the build, no objection).
151. **A mark is planned around only after 1 s and with 4 marked cells together.** Before that it slows or stops the robot, which gives the sensors time to look again.
152. **An object that is more than half seen to be gone is gone.** The rest, not hit for 2 s, is the part a corner hides.
153. **The robot turns to its way before setting off** if it cannot walk straight ahead. This replaces the false "blocked" stops at the toilet and bathroom doorways (decisions 122, 131); the
     safety stop itself is unchanged.
154. **What only the forward range sensor saw closes 0.6 m around it for this goal**, until the robot is blocked and looks again. Its width is not known.
155. **Stopped within 15 cm of a goal without a heading counts as arrived.** The follower's own limit stays 10 cm.
156. **`nav_eval` measures the final error to the goal itself** and fails an arrival more than 0.5 m away. Before, a pushed door's stand could be taken for the goal.
157. **5e gate approved by the owner** (2026-12-29), with the limits listed in docs/report.md, 5e. Open for 5f: the foot contact when turning in the toilet doorway, and the false "lost" stops on the balcony.

## Phase 5f: scenario tests and evaluation (2026-12-29, SPEC_CHANGING_HOME.md)

158. **Seeds of 5f** (written before any 5f run). Development, free to look at and tune on: noise seeds 30-49, scenario and pair seeds 30-49; also everything already used (0-5, 10-15, 20-24, 77,
     101, 102, 900, pair seed 0). **Reserved for the final test, not to be run, listed or looked at before it: noise seeds 200-209, scenario and pair seeds 200-209.** The generator refuses the
     reserved seeds unless it is called with `--final`.
159. **The toilet-doorway contact: a route taken from a stand starts with one straight line of 0.35 m, and the push-off steers by a point at least 0.35 m ahead** (`join_m` in `nav/recovery.py`,
     `look_launch` in `config/robot.yaml`). Cause: the new route began with a 9 cm step to the side, and the quick push-off steered by a point only 0.2 m ahead, so the robot swung round into the frame.
     Tuned on start-bench seed 31, checked on seeds 34-36.
160. **The false "lost" on the balcony: points at or behind the house's fixed glass are left out of the map match** (`perception/mapmatch.py`). The "lost" rule of decision 114 is unchanged. Glass comes
     from the house model. If fewer than 1500 points are left after that, the match says nothing (tuned on the recordings of pair_013 and pair_081, noise seed 20).
161. **Furniture is moved in a test copy of the scene**, not in the model files (`tools/scenario_world.py`). In the scene all furniture is one piece with the house. The copy frees 7 pieces by shape.
     The robot's house model keeps them at home, so the place a chair has left stays closed on its map.
162. **"Reachable" means a route is left even with every changed thing 2.5 cm bigger all round.** Without that margin the generator made gaps that exist only for a robot that knows every place exactly.
     Things beside the route must be in sight of it.
163. **A phantom stop is a stop without a true cause.** Stops in front of a real wall or real furniture (within 0.6 m ahead) are counted apart, as stops at the house.
164. **A case fails if a door moves more than 5 deg (slider 3 cm) other than by a deliberate push or by the script.** Which doors the robot should be able to push is worked out with the rules of
     `nav/recovery.py` on the true state, so an error in those rules themselves would not show in the expected result.
165. **5f part 1 approved by the owner** (2026-12-29). Next, before the final test: the falls at the balcony sill. Development on bench seeds 37-41, checks on seeds 42-46 and live noise seeds 37-39.
     The reserved seeds of decision 158 stay untouched.
166. **Floor steps are crossed squarely** (`nav/steps.py`, followed by `nav/follower.py`; `square_steps` in `nav/navigator.py` switches it off). Every step on a route gets one straight piece across it:
     line up on the spot first, walk it at full speed, no turning on it. Reason: all falls of the real planner came out of a tight bend that ended on the sill. Square crossings almost never fell. It costs 1 to 2 s per crossing.
167. **Exceptions where the route stays as planned:** no free straight piece; no free 45 cm behind it, which is how far the robot rolls on; or a start right at the step. In the last case a forced straight line
     put the arms on the frame of narrow doorways.
168. **Things standing close behind a sill remain a known risk.** The margin behind the crossing and the 0.6 s pause before turning are kept because the rule does worse without them, not because they solve it.
     On unseen seeds, falls with a box there are as frequent as without the rule.
169. **The sill fix is approved, and the long final test is not run** (owner, 2026-12-30). Neither the 2,100 runs of the spec nor the proposed 700 or 350: the owner's PC cannot be kept busy for more than about 3 hours.
     The owner will test by hand at the end and have the issues found there fixed. So the success rate per scenario (at least 95%) and "zero falls" of the acceptance list stay **unproven**: the evidence is the pilot
     (34 of 35), the benches and the live repeats. The reserved seeds 200-209 are still unused.
170. **Seeds of the toilet-door fix** (written before its first run, 2026-12-30). Development: the pilot recording of mid_door_s30_002 (noise seed 30) and live noise seeds 30-36 (start and door angle varied a little with the same seed). Check, after the last
     change: live noise seeds 45-47. The reserved seeds 200-209 stay unused.
171. **A pushed door is followed at arm's length until the robot has left it** (`watch_m` in `nav/recovery.py`: 0.6 m beyond the leaf's reach), also when the push is cut short by a new goal. Before, it was
     no longer followed from the moment the push ended, while the leaf swung on by up to 19 deg.
172. **A door more than 75% hidden by something in front gives no new angle** (`min_shown` 0.25 in `perception/doors.py`). Tuned on the recording of mid_door_s30_002 (noise 30): 0.20 still takes the false angle, 0.25 does not.
     0.30 and 0.40 read fewer visible doors correctly on the recorded frames.
173. **Stepping straight back beside a wall or an open leaf is allowed** where the robot already stands closer to it than the footprint allows, if nothing on that side comes nearer than it is now
     (`_behind_free` in `nav/recovery.py`).

## Phase 6: the house standard (2026-12-31, SPEC_HOUSE_STANDARD.md)

174. **SPEC_HOUSE_STANDARD.md approved by the owner** (2026-12-31). Phase 6 makes a house standard, a checker, a reference house built by our own script, and a guide with which any agent can turn a 3D model into
     a compatible house.
175. **The standard describes a house and does not demand a layout** (owner). Narrow or unreachable places are allowed and reported. The robot's limits are measured from the robot and never written into a house file.
176. **The reference house has two storeys; the robot uses only the ground floor for now** (owner). Climbing stairs up and down can be added later, so the stair data must be complete enough for it.
177. **The conversion guide may be tested on one free house model from the internet**, with a suitable licence (owner).
178. **Random variants of the house for training: kept possible, built in Phase 8** (owner).
179. **Three known faults of Phase 5 stay as they are for now** (owner): foot contact when turning in the toilet doorway, occasional falls with a box close behind the balcony sill, success rate over many runs not measured.
180. **Seeds of 6a** (written before its first run). Development: bench seeds 50-53. Check, run once after the proposed values are written down: bench seeds 60-63. They only vary where, how fast and at what angle the robot
     meets a step. Nothing is tuned on them: they measure the robot as it is. Seeds 200-209 stay reserved and unused.
181. **Values proposed after the development seeds of 6a, before the check** (2026-12-31). Drops are marked from **3 cm**, not 5: the robot stepped down 35 mm without a fall (24 of 24) and fell from 45 mm on. Floor height true to **5 mm** is
     kept: tiles that differ by up to 15 mm did no harm, but an unknown step up already stops the robot at times from 20 mm on, so an error of 5 mm must not be added twice. Collision against what one sees: **must 5 cm, should 2 cm**.
     The flat itself has 57% of its collision surface within 2 cm and 99.4% within 5 cm. Shapes: **should be at most 5000**. The check seeds only decide about the first two.
182. **The check of 6a confirms 3 cm for drops and 5 mm for the floor** (2026-12-31, seeds 60-63): stepping down 35 mm 24 of 24 again, falls from 50 mm on (4 of 24); tiles up to 20 mm no fall. Tables in docs/house/STANDARD.md, section 12.
183. **Proposed at gate 6a, different from the spec** (waiting for the owner): drops from 3 cm instead of 5; collision within 5 cm as a must and 2 cm as a should, instead of 2 cm as a must, because the flat's own 4 cm voxels would fail almost
     everywhere; at most 5000 shapes as a should.
184. **`nav_tight_passages` does not become part of the standard** (proposed, waiting for the owner): it says where this robot's arms may touch, and a house file holds nothing about a robot. 6d moves it to a file of its own.
185. **A house's collision file is `collision.json`** (boxes, cylinders, convex pieces), with a schema of its own beside the one for `house.yaml` (proposed). The part fields of `model/articulations.yaml` keep their names: 79 of its 84 parts fit the
     new schema as they are, the other 5 have no hinge line and become `fixed`.
186. **More hidden assumptions found in 6a** (docs/house/INVENTORY.md): the planner also crosses stairs going down and an edge 10 cm lower, not only a hole; one localisation map per process, whichever house is asked for; the camera's nearest distance grows with
     the size of the scene; the robot always starts facing +x. Nothing of it is changed in 6a.
187. **Gate 6a approved by the owner** (2026-12-31), with the changed limits (183), `nav_tight_passages` outside the house file (184) and the collision file (185).
188. **Seeds of 6b** (written before its first run): only for how high a known step the robot crosses when it meets it nearly square, which the access report needs. Development 54-57, check 64-67, on the bench of 6a. 200-209 stay reserved.
189. **Step limit for the access report, written down after the development seeds and before the check** (2026-12-31): the robot crosses a known step of up to **26 mm** met nearly square (24 of 24); at 30 mm 18 of 24, with 2 falls. The checker
     calls every step above 26 mm "too high". The limit belongs to the robot, in `config/robot_limits.yaml`, never to a house file. The check seeds 64-67 may only lower it.
190. **The check of 6b confirms 26 mm** (seeds 64-67): 24 of 24 at 26 mm, 14 of 24 at 30 mm with 6 falls. The limit stands in `config/robot_limits.yaml` with the robot's footprint; a test measures the footprint again.
191. **How the checker works** (`tools/house/check.py`): four stages (text files, names, units and frame, geometry), and it stops after a stage with errors, because a house in centimetres would otherwise give hundreds of false findings. Errors about the
     owner's answers (R2, R3) do not stop it. No new package is needed: `tools/house/schema.py` reads the schemas, and agrees with the jsonschema package on 1500 random changes.
192. **Clarified in the standard, waiting for the owner:** the `height_m` of a sill or threshold is that of its highest point (rule S4). The flat's balcony sill has 19, 26 and 19 mm.
193. **The access report uses the navigation's own map and inflation**, and already treats drops and stairs as no-go areas, which the robot's map does only from 6c on. It says where there is room to get to, not how often the robot succeeds.
194. **The flat, put into the new form as a draft, is refused** with 51 errors (docs/house/CHECK_FLAT.md). None is a false alarm as far as looked at. Whether they are repaired or accepted is decided in 6d, where the flat's results must stay the same.
195. **The checker found a fault in the example house of 6a**: its loft had no outer walls. Corrected in `docs/house/example/collision.json`.
196. **Gate 6b approved by the owner** (2026-12-31), with the rule that a sill's height is that of its highest point (192).
197. **Seeds of 6c** (written before its first run). Edge bench (`tools/house/edge_bench.py`, small scenes with a hole, stairs down, stairs up, a landing and an open edge; true pose plus a slowly varying error): development 70-73, check 78-81, run once
     after the margin is written down. The flat's regression uses seeds that are used already (0). 200-209 stay reserved.
198. **Pass of the edge bench, set before its first run:** no fall off an edge and no foot over one, with a position error of up to 10 cm (above that the robot walks at half speed, config/nav.yaml). Arriving is counted too, but is not the criterion.
199. **Margin at edges: 10 cm on top of the full width, written down after the development seeds and before the check** (2026-12-31, seeds 70-73, 80 runs per setting). With it no foot came over an edge at 0, 10 or 20 cm position error (nearest 145, 147 and 94 mm);
     without it 14 mm at 10 cm error, and 4 of 80 runs with a foot over the edge at 20 cm. No run fell. The check seeds 78-81 only decide whether it holds.
200. **The check of 6c confirms the margin** (seeds 78-81, run once): 160 runs at 10 and 20 cm position error, all arrived, no fall, no foot over an edge. Nearest 41 mm at 10 cm error and 5 mm at 20 cm, where the robot would already have stopped as "uncertain" (config/nav.yaml stop_m).
201. **How drops work** (`nav/ground.py`): floor is only where a shape says so; before, a missing floor counted as height 0. Closed are missing floor and floor more than 30 cm lower, ledges above the robot's step limit of 26 mm, and the outline of every marked flight on the start storey. The
     margin applies only where no wall or railing (at least 30 cm high) stands in between, and no doorway narrows it. Gaps up to 5 cm wide are no drop. Backing off and pushing a door, which no route plans, keep 10 cm from an edge. The checker's access report uses the same areas.
202. **The flat stays the same** (2026-12-31): indoors its map, 300 requested routes in 5 door states are the same bit for bit; 369 walks of the navigation regression with old and new code gave the same result, contact by contact (348 of 351 reachable goals as before, no fall). Only the strip outside its outer walls,
     where the robot never is, is closed now.
203. **Gate 6c approved by the owner** (2026-12-31). With it: the flat is marked `visibility: private`, and its 51 checker errors are accepted for now, so 6d repairs nothing.
204. **Seeds of 6d** (written before its first run): none are new. The flat's regression repeats the 369 walks of 6c (seed 0) and one walk on the estimated pose with seed 0, which are used already. Nothing is tuned in 6d. 200-209 stay reserved.
205. **What "the same" means in 6d, set before the runs:** every array of the compiled models that physics, map or camera reads is equal to that of the models from before, bit for bit; the localisation map has the same points and normals; pictures from 60 places are equal to the pixel; the 369 walks give the same
     result, contact by contact. Only names of models, file paths and the colours of the hidden collision shapes may differ.
206. **One place says which house is used** (`sim/house.py`): `--house <name or path>` on any program that works in a house, else the environment variable ROBORAT_HOUSE, else `config/house.yaml` (the flat). Programs with routes written for the flat stop in any other house.
207. **The first shape of a part in `collision.json` is its leaf or front.** Its size gives the inertia, and neighbouring fronts are recognised by it. A part may state its `inertia`; without it, it is that of a uniform box. Both are additions to the approved standard, waiting for the owner; the flat needs the second for 9
     parts whose rounded sizes do not give back today's value exactly.
208. **The order of the lamps shows in the picture:** the same 58 lamps in another order changed a third of all pixels, by up to 116 of 255. Not looked into further, as the results must stay the same; the builder keeps the order of before. To be looked at before a house with other lamps is judged by its camera (6e).
209. **The flat runs from its package with the same results** (2026-12-31), by the measure of 205: seven compiled models, the localisation map (3,147,390 points), 60 pictures, the map and 300 routes of 6c, and all 370 entries of the walking regression are the same (348 of 351 reachable goals, no fall). Walks on the estimated
     pose are not repeatable even with the same files, so they can only be compared roughly: 3 with the old scene file 17.1-18.2 s, 2 with the package 17.5 and 18.8 s, all arrived, position error at most 17 mm.
210. **Another house works too:** the sample house is built with a turned start, a door that swings both ways, a slanting solid and loose furniture (tests/test_house_build.py); in the plain sample house the robot reached 6 of 6 random goals on the true pose. A first sign only; 6e tests real layouts.
211. **The web page on GitHub is built from the files committed before**, because the private package is not in the repository (`web/scripts/sync-assets.mjs`). So the flat's model stays public there until the owner decides about the committed files. Nothing committed was deleted in 6d.
212. **Found on the way, not new:** the automatic web tour of the kids' room ends in a fall. It does so with the files from before 6d as well, step for step. Not looked into.
213. **Gate 6d approved by the owner** (2026-12-31), with the additions to the standard: the first shape of a part is its leaf (207), optional `inertia`, and the optional files `visual_web.glb` and `tight_passages.yaml`.
214. **Seeds of 6e** (written before its first run). Development: 110-114. Check: 120-124, run once, after every correction made in 6e is finished and the flat's regression has passed again. They choose goals, start headings, changes in the house and sensor noise, in both houses. The reference house itself has
     no seed. The flat's regression repeats seed 0. 200-209 stay reserved and unused.
215. **Pass of 6e, set before its first run:** in the reference house at least 90% of the reachable goals arrived on the estimated pose, no fall, no foot over a drop or on a stair; every place the access report calls reachable is reached, and none that it calls not reachable. Runs with changes in the house are counted apart, and
     beside the flat's own.
216. **Failures in the reference house that were assumptions in the code, each corrected for any house** (2027-01-01, development seeds 110-112): doors of another storey stopped the map; round and convex solids counted as their bounding box; a slanted door was measured along the house's axes by the checker;
     loose furniture was missing in the localisation map; a metal frame around glass was taken for a solid leaf, so the open terrace door was believed closed; a sill wider than 15 cm got no square crossing (217); depth was made up where the picture is empty (218). The flat has none of these, so none showed there.
217. **Square crossing of wide sills** (`nav/steps.py`): the step was looked for within 7.5 cm of its middle. The sill of the reference house is 24 cm wide, its edges were 12 cm away, no straight piece was ever accepted, and the robot crossed in a bend (1 fall in the development runs, and again in 1 of 2 replays). Now the
     search and the run-in grow by what the sill is wider than 15 cm. The flat's own sills are just at that limit: in its regression (seed 0) 22 of the routes became 0 to 3 cm longer, with the same result: 348 of 351 reachable goals, the same walks passed, no fall.
218. **No stereo depth where the left picture is empty** (`sensors/depth.py`, `contrast_window` 9 px, `contrast_min` 1.25 grey levels): the matcher carries a wall's depth across a black sky, and the robot saw things hanging in the open terrace door. Measured on 72 views in both houses before it was put in: it takes 94% of the
     depth on empty background and at most 0.002% of the right depth. It works only on black: a plain grey wall has more noise than that. This changes the simulated sensor for the flat as well, so the flat's walks on the estimated pose are repeated.
219. **Order of the lamps** (208): the robot's camera already takes the 8 lamps nearest to the robot, in any house. MuJoCo draws 8 in all and its own headlight is one, so one of the 8 is missing, and which one depends on the order. Left as it is: a change would alter all pictures of the flat.
220. **Before the check runs of 6e** (2027-01-01): all corrections are finished; the 14 test files of before pass, the flat's regression is as in 217, development seed 113 (not used for any correction) gives 11 of 11 rooms in the reference house and 9 of 9 in the flat, no fall. From here no code changes until the check is done. Check, once:
     rooms with seeds 120-124 in both houses; changes in the house with seed 120, 2 cases of each of 7 kinds, in both houses; straight walks at the places out of reach with seeds 120-124.
221. **Result of 6e** (check seeds 120-124, run once, 2027-01-01): reference house 34 of 35 reachable goals (35 arrived, one touched a step at its start), 20 of 20 out-of-reach rooms, no fall; flat 45 of 45, no fall. The pass of 215 is met. With changes: 10 of 14 and 13 of 14. Details and the kind of each failure: `docs/house/REFERENCE.md`.
222. **Found by the check, not corrected** (the check seeds are used up, a correction needs new ones): the leaf of a half-open door counts against the position match, and the robot can call itself lost beside it while it is 2 cm off; at a half-open door the robot can blame the door for a box behind it and not notice that the box is gone;
     the access tool keeps no margin beside steps higher than the limit.
223. **Gate 6e approved by the owner** (2027-01-01), with the order to correct the two code faults of 222 before 6f. Seeds, written before the first run: development 110-114 and 120-124 (the latter are used up as check seeds); check 130-132, run once, when both corrections are finished and the flat's tests have passed.
224. **Beside a half-open door the robot no longer calls itself lost** (`perception/mapmatch.py: set_moving`): points on a door, where it is believed to be, that find nothing in the map are left out of the count of misses. The alignment is unchanged, and the rule is off while the pose is unsure. Measured on 96 views in both houses with random door angles: right position
     beside a door accepted 40 of 48 (31 before), counted towards "lost" 2 (7 before). The price: wrong positions accepted 56 of 480 (50 before), counted towards "lost" 247 (251 before). The live test that moves the robot while it walks: far and balcony cases are still noticed; the near case of `tools/lost_test.py` is not, with and without this rule: its route has changed since Phase 5 and the robot is
     now dropped into furniture, where it sees next to nothing. That test needs a better place.
225. **The robot blames what really keeps the way shut** (`nav/recovery.py: _blocker`): first it is asked whether a way opens if only the new things were gone, then if only one door were open. Before, a route through fully open doors was drawn and the first thing on it was named, so a half-open door was blamed for the box behind it.
226. **Marks at the edge of a removed thing go with it** (`perception/obstacles.py`): marks from the first look that never became part of the object could stay behind a door's edge for ever and keep the way shut. They go when the object goes, if they lie within its outline and no frame has hit them for 2 s.
227. **Check of 224 to 226, set before it is run:** changes in the house with seeds 130 and 131, 2 cases of each of 7 kinds, and every room with seed 132, in both houses. This replaces the seeds of 223: fewer runs, to stay well below 3 hours.
228. **The corrections of 224 to 226 hold on the new seeds** (check of 227, run once, 2027-01-01). Flat's regression as before: 348 of 351, no fall. Every room with seed 132: reference house 11 of 11 (7 reached, 4 rightly out of reach), flat 9 of 9. Changes: reference house 24 of 28, flat 27 of 28, no fall. In all 76 walks the robot never
     called itself lost, named the right thing in 14 of 14 walks that were really blocked, and went on in 8 of 8 after the box was gone. Limit of this check: no case had a box behind a half-open door, or was picked for a door leaf filling the view; those two are covered by replays of the old failures and by tests only.
229. **New open point from that check:** in 3 of the 5 failures (all in the reference house) the robot stopped in a tight spot and said "blocked" although a way was still free from where it stood (checked with the true positions). Once it was 6 cm from its goal and only the last turn was missing. Which rule refused to set off is not traced;
     not corrected, seeds 130-132 are used up. The other 2 failures arrived, but an arm moved a door (study door by 54 degrees, balcony door by 21 cm).
230. **Step 6f, set before its first run** (2027-01-01). No seeds are needed: the gate is the checker. If the robot is sent through a converted house, development seed 113 is used. Each conversion is done by a fresh agent that gets the guide, the standard and the raw file, and is told not to open `houses/reference`, `tools/house/reference_house.py` or the sample houses.
     Pass: `check.py` refuses nothing (level 1 or more). Test 1 is also compared with the original: doors found, hinge side and way of opening, steps, stairs, glass, rooms, sizes. Its raw file is one mesh without names, in centimetres and moved, so that scale and place have to be found. Where an agent gets stuck, the guide is corrected, and that is written down.
231. **Model of test 2:** the empty apartment `frl_apartment_stage.glb` of ReplicaCAD (Szot et al. 2021), CC BY 4.0, https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset. Made by artists for another simulator; 7 x 13 m, four door leaves, a stair. Its names (`..._door_01`) are left in, as somebody's own model has names too. It stays in `work/`, outside git.
232. **Result of step 6f:** both test conversions pass the checker, 0 errors, level 2. Each was made by an agent with only the guide, the standard and the raw file.
     Test 1 (our reference house as one nameless mesh in cm, moved), compared with the original: 17 of 17 moving parts with the right hinge side and way of opening, 6 of 6 pieces of furniture, 6 of 6 objects, both stairs, 3 level changes, glass. Rooms: 12 instead of 13 (the sun corner went into the living room). Not recoverable from a closed mesh: start angles, door ranges (90 by default), weights. Caveat: our own script had put every leaf flush with the side it opens to, which makes the swing easier to read than in a stranger's house.
     Test 2 (the ReplicaCAD apartment): 10 warnings left, 3 of 4 door swings need review. After the guide was corrected a third agent converted the same apartment again: passed, 15 warnings, 5 runs of the checker. That is a repeat on a known house, not a new one. The last corrections after it have not been tried by an agent.
     Rules corrected on the way: D4 at double doors, S5 at landings. Reference still 0/0 at level 3, flat still 49 errors and 52 warnings. All 17 test files pass. Not tried: IFC, scans, a furnished model of somebody else, an upper storey.
233. **Walks through the converted houses** (not part of the gate, development seed 113, one walk per room). Reference converted back: 6 of 6 rooms, 4 of 4 rightly out of reach, no fall, at most 3.2 cm off. Apartment: **2 of 4**; to `living` and `understairs` the robot called itself lost though it was 3.1 and 0.6 cm off. No fall.
234. **Cause of the two false "lost", found, not corrected.** First guess: the walls are too plain (A3). Tested with a fine grain on every surface: `understairs` was then reached, `living` was still lost. So that is only a part. Two faults of the map matching, in any house:
     (a) a view of nearly only floor: the few hundred points that are left are noise below the floor, the structure test gets 0.0 and the view counts towards "lost", though such a view proves nothing;
     (b) floor and wall in one direction only: nothing holds the position along that direction, the solver jumps by 170 to 625 km, no point matches, fitness 0.0, and it counts as well.
     Proposal: neither may count towards "lost", and the solver must not move along a direction that nothing holds. That changes the localisation of every house, so it needs new check seeds and the owner's word. Open.
235. **Gate 6f approved by the owner** (2027-01-01), with the order to correct the two faults of 234 before the acceptance list. Seeds, written before the first run: development 110-113, 120-124 and 130-132 (all used already). Check 140-147, new, run once when the correction is finished and all test files pass. 200-209 stay reserved.
     Three houses: the reference house, the flat, and the apartment of test 2 (where the fault was seen). The flat's regression on the true pose is not repeated: it does not use the position finding.
     Pass, set before the first run: (1) at the right position, no more views count towards "lost" than before, and fewer where it went wrong; (2) the other side of it: a robot put somewhere else while it walks still notices, as often as with the old rule, at most one case fewer; (3) wrong positions accepted from single views: not more than 2 in 100 above the old rule; (4) in the check walks no false "lost", no fall, and no more failures of other kinds than the last check had in the same kind of walk. If one of them fails, the correction stays out and that is said.
236. **The correction of 234** (2027-01-01), for any house. (a) `perception/estimate.py: lost_evidence`: a poor fit counts towards "lost" only if at least 300 points of the view stand more than 10 cm above the floor; a view of floor alone proves nothing. (b) `perception/mapmatch.py: _held`: where the solver ran away, the view is solved again, and no step moves along a direction the view does not fix. All other matches are untouched.
     Development (seed 113, three houses): at the right place 221 of 240 views accepted (211 before), 11 counted towards "lost" (17); at wrong places 34 of 600 accepted (31), 395 counted (401). Robot moved elsewhere while walking: noticed 8 of 11 (7 before). The two walks of 233 that ended "lost" now arrive. All test files pass.
     Check, run once, no code change until it is done: 180 places with seed 140; robots moved while walking, seed 141, and 142 in the apartment, old and new rule; every room, seeds 143-145 in the apartment, 146 in the other two; changes in the house, seed 147, 2 cases of each of 7 kinds in the reference house and the flat. "No more failures of other kinds" means: at most 1 of the rooms per house, at most 3 of the 28 with changes (last check: 5 of 56).
237. **The correction of 236 is not in the code** (check run once, 2027-01-01). Three of the four conditions of 235 held, the fourth did not: no false "lost" was allowed, and there were two.
     (1) Right place, 360 views: accepted 330 (310 with the old rule), counted towards "lost" 9 (15). (2) Robot moved elsewhere while walking: noticed 14 of 24 with both rules. (3) Wrong place, 900 views: accepted 52 (50). (4) Rooms: apartment 11 of 12, reference house 10 of 11, flat 9 of 9; with changes: reference house 12 of 14, flat 13 of 14; no fall.
     Without the correction the same 12 walks in the apartment: 9 of 12, 3 falsely "lost". So it helps, but does not do what was asked. It is kept as `work/house_6f/lost_fix.patch`, with its tests.
     The two false "lost": apartment, living 143, 3.1 cm off: some 2,500 points BELOW the floor, made up by the stereo camera on a plain floor, outweigh the few hundred to few thousand that stand; the share of structure is mostly a share of noise. Reference house, furniture 147/1, 2.4 cm off: three chairs moved, 7,000 to 15,000 points that the map does not know; neither part of the correction was involved, and the old code ends the same way.
     Proposal, not tried: points clearly below the lowest floor cannot be real and are left out of the count; and furniture the robot has already marked as new is left out like doors are (224). Needs new check seeds (148 on) and the owner's word. Seeds 140-147 are used up.
238. **Other failures of that check, not related:** reference house, terrace 146: "unreachable" at once, no route at the start, though the access report says reachable (not traced); reference house, doors 147/1: arrived, an arm moved the terrace door by 11 cm; flat, mid_box 147/1: "blocked".
     Robots moved elsewhere that did not say "lost" (10 of 24, both rules alike): 4 fell, 5 said "blocked", 1 "arrived". They were set down at a random heading in mid-step, which no real robot meets, but a robot that is picked up and carried may not notice it in every case. Open.
239. **Correction to 237, seen only when the failure was drawn** (2027-01-01): in the walk with moved chairs, of the 7,275 standing points that do not fit the map at the moment it says "lost", 1,861 lie within 35 cm of a moved chair and 5,414 elsewhere, mostly on the back wall and the dark window, at a wrong distance. So leaving out new furniture alone may not be enough. In the apartment the nearest wall ahead is 5.5 m away and the camera is used up to 3 m: only floor can be measured there.
     The owner asked to be shown failures, not told. Sheets: `work/pictures/lost_floor.png`, `work/pictures/lost_chairs.png`.
240. **Order decided by the owner** (2027-01-01): first a tool that draws a picture sheet, and where it is a movement a video, of every failed walk; then the acceptance list. The false "lost" comes later as a step of its own. Handed over in `docs/handoff_6.md`.
241. **The picture tool** (2027-01-01, order of 240): `tools/failure_pictures.py`. `tools/nav_eval.py`, `tools/house/room_eval.py` and `tools/scenario_eval.py` draw a sheet of every failed walk by themselves, and a video where the failure is a movement (fall, touch, a part moved by an arm, blocked, stuck, out of time): `<out>/pictures/`, all on `pictures/index.html`, and at the top of `summary.md` and `report.md`.
     The picture is made of the walk that failed, not of a repeat, because a walk does not repeat exactly: of the walks of 238, `mid_box 147/1` arrived when it was walked again, and the terrace door moved by 22, 12 and 44 cm instead of 11. During a walk the joint positions are kept 100 times a second and the last ten camera views; the scene is rebuilt afterwards. Earlier failures are drawn from their flight recordings (same file, as a program); there, what the robot had noticed is missing and the sheet says so.
     It reads the true state and only reports. `tests/test_failure_pictures.py` checks that nothing in `perception/`, `nav/`, `sensors/`, `robot/` and `sim/` uses it. No robot code was changed. Runs made for it: single walks of used seeds (141, 146, 147), to draw them, nothing was tuned.
242. **Found by looking at the pictures, not corrected yet:**
     (a) Terrace 146 (open in 238): the robot starts in a pocket between a chair, the wall and the raised floor of the sun corner. The way out is 43 cm wide, it wants 48, so "no way" is right. The access report is what is wrong: it keeps no distance from a raised floor (`tools/house/access.py: free` leaves the kind `step` out). With that distance in, its map has no way there either. This belongs to the acceptance list ("the access report agrees with where the robot really gets to").
     (b) Terrace door 147/1: the arm touches it for 0.04 to 0.16 s, and then the door glides on by itself, for 13 to 30 s, until the walk ends or the door meets its stop. Every moving part of the reference house has `frictionloss: 0`, which is the default of STANDARD.md section 6, and the door weighs 58 kg. A real sliding door would stop. So the distance a door moved says more about the default than about the robot; the touch itself is real.
     (c) `mid_box 147/1`: the robot had passed the box, walked up to the frame of the balcony door and stood with its middle 16 cm from it (it wants 24), facing it. It had no room to back up and gave up, while the way to the goal beside it was free. This is the case of 229. Why it left the middle of the way is not traced.
     (d) **Correction to 238:** the three falls in the flat (guest_bedroom, open_bathroom, kitchen, seed 141) were not falls of a robot in the flat. `work/house_6f/tele.py` had put it down outside the house, on free cells of the map that belong to no room, and it walked off the edge of the floor plate. They are faults of the test. Only the fall in the reference house (bath 141) was indoors. So "noticed 14 of 24" in 237 is counted over a test that is partly wrong; both rules had the same cases, so the comparison stands, the share does not. A later test of this kind must put the robot down inside the rooms.
243. **The picture tool approved by the owner** (2027-01-01), with the order to start the acceptance list. Done for it before any walk, and no walk was used to tune it:
     (a) **The access report keeps the robot's distance from raised floors, ledges and ramps** (`tools/house/access.py`), as the map the robot walks by does; the fault of 242a. Compared with that map from the same start: reference house 33.10 and 33.09 m2, they differ in 0.02 m2; flat 25.42 and 25.64 m2, where the robot has 0.22 m2 more through its tight passages (`tight_passages.yaml`), which the report does not count. No room changed its status in either house. New tests: the comparison in `tests/test_reference_house.py`, and a sample house with a narrow way beside a raised floor. A door the robot can push, but that leads nowhere because of something behind it, is no longer given as a reason.
     (b) **No house names in the robot's code** (`tests/test_no_house_in_code.py`): all of `sensors/`, `perception/`, `nav/`, `sim/`, with the names read from the house files themselves, and numbers in brackets that look like a position. It found one word in a comment of `nav/navmap.py`, now gone. Numbers written in another way are not found.
244. **Walks of the acceptance list, set before they are run** (seeds new, run once, no code change in between):
     (a) Reference house, one goal per room, seeds 148-151, estimated pose (28 goals to reach, 16 out of reach). Pass: at least 26 of 28 (90%), no fall, no foot over a stair or stair hole, every room the report calls reachable reached at least once, and every goal out of reach refused.
     (b) Flat, the same with seeds 148 and 149 (18 goals). Pass: at least 17 of 18, no fall.
     (c) Flat, the navigation regression of 369 walks on the true pose (seed 0, as always). Pass: 348 of 351 reachable goals as before, no fall.
     A failed walk is shown with its picture and stays failed; it is not repeated to get a better number.
245. **Result of 244** (run once, 2027-01-02, no code changed in between): (a) reference house 28 of 28 reached, 16 of 16 out of reach and said so, no fall, feet never nearer than 11 cm to a stair or stair hole, position at most 4.1 cm off; (b) flat 17 of 18, no fall, one "blocked" (`attached_toilet_149`, not traced); (c) **not answered by that run:** it was started without the saved case list (`work/house_6c/cases.json`), so it drew other goals (180 of 183 reachable ones, no fall). Since 6c the edge of the floor is a drop, and random goals outside the walls count as out of reach; that is why the list was saved. (a) and (b) are met. (c) is run again with the saved list, twice and with the same code: on the flat as it was, with the boxes of 246, and without them.
246. **Two invisible solid boxes in the flat, removed by order of the owner** (2027-01-02). Shapes 4815-4819 and 4825-4829 of its `collision.json`, 42 x 69 cm together and 9 to 54 cm high, filled the gap between the dining bench and the sideboard. Nothing is to be seen there. Cause: `living_door_01` and `living_door_02` are recorded as opening into the sideboard, so `tools/06_build_mjcf.py` put the shell behind them on the room's side. `tools/house/flat_package.py` now leaves these shapes out, so that a new build does not bring them back. The two doors themselves are not changed.
     Set before the change: pass is that exactly these ten shapes go and no other changes, the checker has no new error, all test files pass, and the flat's regression (seed 0) reaches every goal it reached before, without a fall. Routes near the table may change. The walks of 244 were made with the boxes still there.
247. **The regression of 244 (c) and 246, with the saved case list** (2027-01-02, same code): with the boxes 348 of 351, without them 348 of 351, no fall; the same walks passed as in 6c, and with and without the boxes no walk differs in result, time or length. The only failures are the three of `door_dining_table_west`, as before. So all limits of 244 and 246 are met. The flat's checker errors went from 49 to 47, none of a new kind: one that had two places is now named at its other place.
     Acceptance list: every point is met but one, "the flat passes the checker" (47 errors, accepted "for now" in 203). Waiting for the owner: those errors, and the friction of doors (242b).
248. **The flat's 47 checker errors accepted for now by the owner** (2027-01-02): 21 drawers solid behind their front, 24 places where solid shape and picture do not match, the floor outside the walls, one cupboard door. The checker still says "refused"; nothing was repaired. With this the acceptance list of SPEC_HOUSE_STANDARD.md is complete. Still open, not decided: the friction of doors (242b), "blocked" although a way is free (229, and `attached_toilet_149`), the false "lost" (237).
249. **Phase 6 merged into main by the owner** (2027-01-02, PR 16), with the order to do the friction of doors next (242b). Branch `door-friction`.
250. **Friction of moving parts, chosen before any walk.** Until now it was 0 everywhere: after a touch at 5 cm/s the 58 kg terrace door glided on by 70 cm. New defaults of STANDARD.md section 6: inner door of wood 0.5 N·m, glass or metal door on hinges 1 N·m, cupboard door 0.2 N·m, drawer 1.5 N, sliding door 0.02 of its weight (0.2 N per kg; the terrace door: 11.7 N). **They are estimates, not measurements:** from the weight, steel hinge pins of 6 mm radius with a friction coefficient of 0.2 (0.3 to 0.4 N·m for a 20 kg door, rounded up), and rollers at 0.02. The survey that measured real doors (Jain et al. 2010) could not be read. The exact value matters little: between 5 and 15 N the same touch moves the terrace door by 0.5 to 1.4 cm.
     The flat is not changed: its values stand in the approved list `model/articulations.yaml`, and its regression depends on them.
     Development: the case `doors_s147_001` of 242b (used), four repeats; before, they moved the door 22, 12, 44 and 11 cm. Wanted: below 3 cm, the limit of 164, in all four.
     Check on new seeds, run once, in the reference house: every room with seeds 152 and 153 (14 goals to reach, 8 out of reach) and 4 cases `doors` with seed 152. Pass: at least 13 of 14, all 8 refused, both walks to the kitchen succeed (the robot has to push that door, now against friction), at least 3 of 4 `doors`, no fall.
251. **The first four development walks of 250 say nothing about friction.** They moved the terrace door 11, 44, 44 and 0 cm, because `tools/scenario_eval.py` used a stored copy of the house from 2026-12-31 (`work/worlds/reference/world.mjb`), still without friction. It was only made when there was none. Now it is made again whenever the house or the program changes (`tools/scenario_world.py: ensure`). Earlier results are not touched: neither house had changed since its copy was made. The four walks are repeated; the check of 250 had not started.
252. **The same friction in the flat, by order of the owner** (2027-01-02): the table of 250 for all its moving parts, doors, cupboards and drawers, in the approved list `model/articulations.yaml`; the steel door in the kitchen counts as a metal door, the balcony slider (25 kg) gets 5 N. Nothing else changes.
     Check, set before it is run: only the friction differs in the models; all test files pass; the regression with the saved case list (`work/house_6c/cases.json`) reaches at least 348 of 351; 4 cases `doors` with seed 154, at least 3 pass; every room with seed 154, at least 8 of 9; no fall.
253. **Every limit of 250 and 252 is met** (2027-01-02, `work/friction/`, 2 h 8 min, new seeds run once). Terrace door, four repeats: touched in three, moved 2, 3 and 1 mm (11 to 44 cm without friction; limit 3 cm). `doors`: reference seed 152 3 of 4, flat seed 154 4 of 4. Rooms: reference seeds 152 and 153 13 of 14 reached, 8 of 8 refused, both kitchen walks push their door open; flat seed 154 9 of 9. Regression in the flat 348 of 351, every verdict as before, one pair walks differently (0.04 s and 3 cm). No fall.
     Failed, and allowed by the limits: `living_room_153` arrives, but its right arm touches the bath cupboard for 0.6 s while it turns on the spot next to it (the cupboard door moves 0.1 degrees). `doors_s152_003` says "blocked: utility_door closed": it starts to push the half-open door, stops for "something close ahead" 1 m before it, touches nothing and gives up. So friction plays no part in the second; whether a push may be given up before the door is reached belongs to the next step, "blocked".
