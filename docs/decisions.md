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
