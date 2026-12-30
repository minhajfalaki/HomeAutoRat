# Apartment sim report (work in progress, Step 1a)

## Step 1a so far

Inputs and tools: `raw/apartment_walkthrough.glb` (named in the spec as `floor.glb`), Blender 5.1.0 portable (`tools/env.sh`), Python 3.12 + trimesh. Units metres; glTF Y-up (Blender converts to Z-up on import, back on export).

| step | status | evidence |
|---|---|---|
| 1 inspect | done | `docs/inventory_raw.md`, `docs/loose_parts.md`, `docs/renders/plan_raw*.png` |
| 3 crop | **approved by owner** | `docs/crop_log.md`, `docs/renders/crop_before_after.png`, `plan_cropped.png` |
| 4 separate doors | done (loose parts) | `docs/doors_log.md` |
| 5 close doors + balcony slider | done, one assumption | `docs/renders/doors_closed.png`, `docs/doors_log.md` |
| 4/5 cupboards, drawers | not started; all looked closed in room views | `work/views/` (not committed) |
| 6 clean + compress | done | `docs/clean_log.md`, `assets/apartment_visual.glb` (13.05 MB), `docs/renders/final_check.png` |

### Assumptions and defaults
- Boundary polygon (`tools/boundary.json`) = everything in `plan_raw_zoom.png`, 2 cm outside the outer wall faces.
- The source groups geometry by material, so the "bbox centre inside polygon" rule is applied per loose part. Crossing parts: bisected if centre inside or longer than 3 m; slivers under 5 cm dropped.
- Blender's importer discards zero-area triangles (about 46.7k); surface area is preserved to 0.02%.
- Door leaf = one 4.5 cm slab + its detached bottom plate; handles = small loose parts of `Apartment_34` within 12 cm of the leaf faces.
- All 7 hinged leaves were found open at 90 degrees. Hinge pivot = leaf end on the wall centre line, at the leaf's thickness centre. Closing = pure rotation about that vertical line; leaves end up about 2.5 cm from each jamb.
- Door names are provisional (`main_door`, `door_01..06`, sorted west to east); the owner supplies room names later.
- **Resolved by owner (Dec 14):** the room-side balcony panel (`balcony_slider_a`) is the moving one. Two 1.454 m glass panels were stacked in the east half of a 2.943 m opening. I assumed the room-side panel (`balcony_slider_a`) is the moving one and slid it 1.417 m west to close. Closed geometry is the same either way; only which panel gets the joint changes.

### Step 1a.6: clean and compress
- Pipeline: `tools/03b_clean.py` (Blender) -> `tools/03c_compress.sh` (gltf-transform + `tools/strip_attrs.cjs` + `tools/meshopt_keep_origins.cjs`). Verify with `tools/decode_glb.cjs`.
- Clean: 60,279 zero-area and 106 duplicate faces removed; vertices merged at 1 micron; 2 closed solids re-oriented outward; 21 tiny closed boxes with mixed winding left untouched (flagged, not guessed); open wall quads deliberately not re-oriented. Hidden-face removal is limited to exact duplicates (no occlusion test).
- Decimated (visual only): `Apartment_106` (carved dining chairs) 165,900 -> 58,065 faces. Nothing movable or structural was decimated. Before/after in `docs/renders/final_check.png` (left = before, middle = after).
- Size: raw 72 MB -> `assets/apartment_visual.glb` **13.05 MB** (target < 15 MB). Textures: 48 images, WebP q72, capped at 2048 px (the source files were already below that; resize is a no-op safeguard). Geometry: meshopt + KHR_mesh_quantization for static parts.
- The baked lightmap (emissive texture on UV set 1) is preserved; vertex colours kept only on the 25 primitives that have no lightmap (baked vertex lighting), as in the source. Colour and UV sets Blender added were removed.
- Movable parts (`*_leaf`, `balcony_slider_*`) keep float positions and their node origin exactly at the joint (e.g. `door_01_leaf` at (-53.565, 2.341)); static parts have the quantization transform in their node. `MOVABLE_RE` in the compress script must be extended when cupboards and drawers are added.
- Round-trip check: decoded final vs pre-compression clean file, 143 parts compared, worst bounding-box error 0.35 mm, scene bounds identical.
- The file needs `MeshoptDecoder` and WebP support in the loader (three.js `GLTFLoader.setMeshoptDecoder`).

## Steps 1b + 1c: draft manifest and review sheet (review gate 2)

Status: **draft, waiting for the owner**. No MJCF, no GLB changes. Evidence: `docs/renders/articulation_review.png`, `model/articulations.yaml`, `docs/articulation_log.md`.

### Assumptions and defaults added here
- **Manifest frame:** MuJoCo Z-up with the origin at the apartment's west face / south end: `X = x_gltf + 55.35`, `Y = 8.387 - z_gltf`, `Z = y_gltf`. The offsets are stored in the manifest under `frame`. This is the one place the glTF Y-up -> MuJoCo Z-up conversion is defined.
- **Door pivot** is at floor level (z = 0) on the vertical hinge line, so the node origin in the GLB (already at the hinge) maps straight onto it. Cabinet hinge pivots are at the bottom edge of each front.
- **Hinge side of the 7 house doors is proven:** the handle sits on the opposite edge (handle parts 0.55-0.80 m from the pivot, hinge hardware at the pivot). **Swing direction is not provable**; the manifest proposes the side the leaf was found open on and marks `swing: needs_review` for every door (needs the owner's floor-plan photo).
- `main_door` is `kind: fixed` with its would-be hinge stored under `hinge_if_enabled`.
- `balcony_slider_a` slides toward +x (east), range 0 to 0.9 x 1.454 = 1.309 m, no contact with `balcony_slider_b`; `b` is `fixed`. Owner confirmed `a` moves.
- `open_sign` is chosen so a positive joint value moves the free edge toward the open side for every hinge; for cabinet fronts "open" is toward the room (outward normal).
- Part names are provisional: house doors `door_01..06` (west to east), cabinet parts `<room tag>_<door|drawer|flap>_NN`. The room tags are positional guesses (e.g. the room with a toilet and vanity is tagged `mid_east`); the owner supplies real names.
- Placeholder joint parameters per spec: damping 0.5, frictionloss 0, armature 0.01, stiffness 0, springref 0; `latch`, `closer`, `break_force` present and empty. Mass is marked `estimate` (computed at the MJCF step).
- Drawer slide range assumes a 0.45 m deep drawer (0.36 m); measured later.
- Detection thresholds, the confidence formula and the 0.40 floor are in `docs/articulation_log.md`.

### Not done / open
- Hollowing of solid cabinet bodies, cut planes for fused fronts, `robot_spawn` site: after approval.
- Fronts that are flush with no handle and no separate mesh cannot be seen by the detector; the owner should point out any missing ones on the sheet.

## Renaming and articulated GLB (after gate 2 approval)

Branch `step-1bc-articulated-glb`. Evidence: `docs/renders/articulated_before_after.png`, `assets/apartment_visual.glb` (13.69 MB, limit 15), `work/s/artic_log.txt` (not committed).

- **Room names (owner, Dec 14):** kids_room, open_bathroom, guest_bedroom, hall, living, kitchen, attached_toilet, master_bedroom, utility_area (between kitchen and toilet; no cabinet fronts found there), balcony. Applied through `model/rooms.yaml` + `tools/04_rename.py`; GLB rebuilt, 81 movable nodes, all origins within 2 mm of the manifest pivots. House doors keep `door_NN` names (they sit between rooms).
- **Pipeline:** `tools/manifest_json.py` (YAML -> JSON for Blender) -> `tools/04_articulate.py` (`work/apartment_clean.glb` -> `work/apartment_articulated.glb`) -> `tools/03c_compress.sh` with `MOVABLE_RE` = the manifest's movable names (`work/s/movable_re.txt`).
- **Result:** 73 cabinet parts + 6 house doors + `main_door` + `balcony_slider_a` are their own nodes; node names equal manifest names; every origin equals its manifest pivot within 2 mm (checked on the decoded GLB: 80 nodes, 0 off). `door_NN_leaf` was renamed `door_NN`.
- **Left static (5):** `east_bedroom_door_01`, `hall_door_01` (hinge side unknown) and `living_flap_01..03` (flap axis unknown). They stay in the manifest as `needs_review` with no pivot, and the generator will skip them.
- **How fronts were cut out:** separate panel meshes move as they are. A front fused into a bigger mesh is cut on its outline with bisect planes, the cut sheet is extruded back 2 cm into a closed slab (assumed door thickness), and the carcass keeps a recessed pocket, so a closed door looks as before and an open one shows a box front. Handles inside the front box go with the part.
- **Closed-state check:** silhouettes are identical in 9 elevation views (flat-shaded diff: 0 differing pixels in 4 views, under 5 % in the others, all of it shading from re-interpolated vertex normals on large flat fronts). The wardrobe fronts in the west bedroom show visibly different shading gradients.
- **Compression fixes:** `dedup` no longer merges accessors/meshes (identical door slabs shared one mesh, which the origin-restoring step would have rewritten twice); the "no rotation" check allows 1e-6.
- **Known weak spots:** the three `nw_room_drawer_*` parts are whole desk pedestal blocks (1422 faces each), not single drawers; a few kitchen drawer/door parts overlap their neighbours' fronts by a few cm (visible as overlapping colours in the after render). Both come from front boxes that are approximate; they need the owner's eye on the review sheet and a manifest edit.

## Step 1c-2: collision, MJCF, validation

- **Files:** `tools/05_collision.py` (Blender: per-part slab/handle boxes, measured cabinet depth, voxel samples) -> `tools/05b_boxes.py` (fills, carves, merges into boxes) -> `tools/06_build_mjcf.py` -> `model/apartment.xml`, `model/apartment_test_actuators.xml`, `model/scene_test.xml` -> `tools/validate.py`. `tools/build_all.sh` chains everything downstream of the approved manifest (detection is a one-off reviewed step; the script has not been run end to end in one go, only stage by stage).
- **Install:** `pip install mujoco` (4.1.0, user level). CoACD was not installed or used.
- **Static collision:** 4 cm voxel boxes (4,608 boxes, `assets/collision/static_boxes.obj`), not convex decomposition. Small closed objects are filled solid; walls and large shells are surface-only. Everything is in collision group 3.
- **Moving parts:** each front is a 2 cm slab (outline shrunk 3 mm) plus a handle box. Static boxes are carved where a front sits (+10 cm in front), where a house door leaf sweeps (margin 6 cm), and along the whole travel of `balcony_slider_a` (3 rail boxes removed).
- **Cells:** cupboards are hollow open boxes (5 thin walls, 1.2 cm). Depth comes from a ray cast (median of 5, 12-65 cm). There are no shelves (no data). Drawers get a bin (bottom, 2 sides, back); range = 0.8 x (depth - slab - 4 mm).
- **Overlap handling:** 7 overlapping slabs were cut at mid-overlap; 5 cell walls dropped because they hit another front; 3 handle boxes dropped. 84 contact `<exclude>` pairs between adjacent cabinet fronts (gap < 3 cm).
- **Ranges are clamped to what is collision-free** (`model/range_clamps.json`, found by sweeping each joint in 90 steps): 34 of 80 joints are below their manifest range. Final state: 0 closed-pose penetrations, 0 of 80 joints hit anything inside their range (`docs/validation.md`).
- **Effectively blocked (range < 0.06 deg or < 6 mm):** `living_door_02`, `kids_room_door_07`, `kids_room_door_10`, `kids_room_drawer_01`. Probably neighbouring geometry or wrongly detected parts; need owner/visual review. `door_02` is limited to 47.5 deg and `door_04` to 69.8 deg by furniture/walls.
- **Left static (no pivot/axis in the manifest, so not in the MJCF):** `master_bedroom_door_01`, `hall_door_01`, `living_flap_01..03`.
- **Placeholder dynamics:** masses = volume x density (wood 600, glass 2500, steel 7850 kg/m3); damping/friction are defaults. Test actuators (hinge kp 150 kv 25 +-60; slide kp 1500 kv 150 +-120) live only in `apartment_test_actuators.xml`.
- **Robot spawn:** `robot_spawn` site at MJ (4.37, 3.067, 0) in the living area: 1.0 m from walls, only 0.49 m from furniture (tight).
- **Weak spots:** `nw_room`/`kids_room_drawer_01..03` are desk pedestal blocks; static collision is coarse (4 cm), so small gaps and thin edges are approximate.

### Owner review changes after the first viewer test
- `hall_drawer_01` removed (not a drawer; it sat at z 2.34 m). `kids_room_drawer_04` removed (its front was the cupboard's own side panel; the real door is `kids_room_door_05`).
- Opening direction flipped to -x for `living_drawer_01/02` and `kids_room_drawer_01` (their carcass is on the +x side); the earlier +x default was wrong.
- The floor collision box is sized from the geometry footprint; static cupboard cell walls are drawn translucent blue in the viewer.
- Manifest field `depth_m` (optional) overrides the ray-cast cabinet depth. Model now has 78 joints; 0 closed-pose penetrations; 30 joints are range-clamped.

## Open issues (to resolve with the owner)
- **Blocked joints:** `living_door_02`, `kids_room_door_07` and `kids_room_door_10` can barely move (range under 0.06 deg: something static or a neighbouring front is in the way, or the part is mis-detected). Needs a visual check, then fix, retype or remove. *2026-12-24: `kids_room_door_07` was the cabinet's fixed end panel and is removed (decision 60).*
- **Static parts with no pivots:** `master_bedroom_door_01`, `hall_door_01` and `living_flap_01..03` are left fixed (no hinge/axis in the manifest) and are not in the MJCF. Pivots need to be decided before they can be articulated.
- Door swing directions and `door_04` (69.8 deg) are still `needs_review`. `door_02` was limited to 47.5 deg by the mis-detected `kids_room_door_07` cell; it now opens 83.9 deg, held by its own frame (decision 60, 2026-12-24).

## Step 1d: press-and-hold test page (review gate 3, before deploying)

Branch `step-1d-web-test-page`. Code in `web/` (see `web/README.md`), evidence in `docs/renders/web_*.png` and `docs/web_tests.md`. **Not deployed.**

![before / after](renders/web_before_after.png)
Left: all closed (page start). Right: many parts opened through the actuators.

### What was built
- Vite + three.js (`GLTFLoader` + `MeshoptDecoder`, WebP decoded by the browser) + `@mujoco/mujoco` WASM running `model/scene_test.xml` (apartment + test actuators). Relative base path, no server code; `npm run build` gives a static `dist/`.
- Press-and-hold per SPEC: constant speed `range / T_full` (door 1.5 s, drawer/flap 0.8 s, `web/config.json`), direction closed->open, open->close, part-way->opposite of last movement; ctrl clamped to the actuator range every frame; left button / single touch only; one part at a time; optional `tapCompletes` (default false, 200 ms). Only `ctrl` is written, never `qpos`.
- Release sets ctrl to the current joint value (part stops where it is); if ctrl already sits on a limit it stays there so the part finishes arriving.
- Pointer handling: window-level capture listener disables OrbitControls before it sees the press; `setPointerCapture`; `pointerup`/`pointercancel`/`lostpointercapture`/blur/hidden all release; `touch-action:none`, no context menu / selection / iOS callout, `gesturestart` blocked.
- Picking: three-mesh-bvh (indirect BVH). One HUD (name, joint value, range, % open, "holding"), hover + pressed highlight (translucent overlay, shared geometry), Close all, FPS, green `robot_spawn` marker. Camera starts aspect-fitted.
- Frame conversion is done once, `frameMatrix()` in `web/src/scene.js`, from the manifest `frame` (via `web/public/parts.json`, generated by `tools/08_web_meta.py`). Each GLB node follows `F * T_body(t) * O`, with `O` the fixed node-vs-body offset measured at rest.

### Assumptions and decisions (new)
- **Test actuators regenerated** (`tools/06_build_mjcf.py`, `model/apartment_test_actuators.xml`; `apartment.xml` is byte-identical). The old fixed gains were underdamped: a door overshot 6 deg and rang for 1 s after release, and the 315 kg glass slider (mass is an estimate: solid glass 2500 kg/m3) oscillated +-0.2 m. Now kp = I_eff * 25^2, kv = 2 * I_eff * 25 (critically damped), force cap = I_eff * 40 rad/s^2 (hinge) or mass * 15 m/s^2 (slide), min 10; still `forcelimited`. `validate.py` still 0 penetrations.
- **Dollhouse cut:** the GLB has a ceiling slab and false ceiling, so everything above y = 2.5 m is clipped while the camera is above 2.8 m (`config.dollhouse`); picking ignores hits above the cut. Closed doors sit under their lintel and are not clickable from straight above (correct occlusion): orbit to an angle.
- Page-side physics: timestep 0.004 s (MJCF has 0.002; `config.physicsTimestep`), at most 8 substeps/frame (slow motion instead of an fps spiral), stepping skipped when everything is at rest. Reason: collision broadphase over the 5,161 static boxes costs ~0.2 ms/step even with 0 contacts.
- Lighting (revised after owner feedback that everything looked cream): every material in the GLB has a full-strength emissive texture (baked light), which three.js added on top of the lit base colour and washed all colours out. The page now sets `config.emissiveIntensity` = 0 (true texture colours: green kitchen units, black sofa, dark wood) and uses brighter ambient 1.6 / sun 1.2 instead. Checked on one kitchen/living view only. Raise `emissiveIntensity` to ~0.1-0.2 to bring back a little baked shading.
- Flaps: all `living_flap_*` are static (no pivots), so no flap is movable yet; the 0.8 s flap speed is wired but untested. Horizontal-axis parts would sag under gravity against a position servo; not observed because none exist.
- Parts with tiny ranges (`living_door_02`, `kids_room_door_07`, `kids_room_door_10`, `kids_room_drawer_01`) are pickable; HUD shows the real tiny range. Left alone as instructed.

### Acceptance-checklist evidence (this step)
| item | result | evidence |
|---|---|---|
| Holding moves a part, releasing stops it, direction rules | **pass** (Chrome, mouse): half-stroke at T/2, stays put on release, part-way press reverses, long hold clamps at open and closed (min/max frac within +-0.02), right/middle ignored, tap mode works; 6 parts (hinge door, cabinet door, drawer, slider) | `docs/web_tests.md`, `web/tests/interaction.mjs` |
| Pressing a part never also rotates the camera | **pass** (mouse and emulated touch; camera position identical before/after each press; drag on empty space still orbits, 2-finger pinch zooms) | `docs/web_tests.md`, `web/tests/touch.mjs` |
| Balcony door slides and stops at both limits | **pass** (`balcony_slider_a`, 0 to 1.309 m) | `docs/web_tests.md` |
| Visual follows physics (frames) | **pass**: collision slab vs visual centre median 6 mm over 78 parts at q=0 and half-open; worst 8 cm (`kids_room_door_07`, handle/bbox difference, same when closed) | `web/tests/frames.mjs` |
| Tested in Chrome, Firefox, Safari, Android Chrome, iOS Safari | **partly**: Chromium on Windows (mouse, emulated touch) only. Firefox, Safari, real Android and iOS **not tested**: owner chose Chrome only at gate 3 (decision 64, 2026-12-24) | - |
| >= 55 fps laptop | **pass** on this laptop's GPU: 138-144 fps idle and while holding | `docs/web_tests.md` |
| >= 30 fps mid-range phone | **not verified**. Emulated only: 4x CPU slowdown gave 35 fps min while a door moved (68 idle); a 6x run was noisy (12-14 fps). A real phone's GPU against 634k triangles is the open question | `docs/web_tests.md` |
| First load < 10 s on a typical mobile connection | **fails at 10 Mbps, passes at 20 Mbps** (throttled, gzip as on Pages): 7.5 s at 20 Mbps, 13.7 s at 10 Mbps (15.7 s with 4x CPU), 1.2 s unthrottled. 15.6 MB transferred, 13.7 MB of it the GLB | `docs/web_tests.md` |
| `build_all.sh` rebuilds everything | **pass** (2026-12-24): `REBUILD_BASE=1 bash tools/build_all.sh` ran from `raw/apartment_walkthrough.glb` to the end in 6.5 min, exit 0: 77 joints, 0 closed-pose penetrations, 0/77 joints hitting after clamps. Collision data, MJCF, clamps and validation came out byte-identical to the committed ones. The GLB had the same 210 nodes, transforms, materials and 633,687 triangles in a different order (Blender's object order), so the committed GLB was kept | `tools/build_all.sh` (now takes `PY` and `PY_GEOM`: 05b needs scipy) |
| Deployed to GitHub Pages | **workflow ready, live after merge**: `.github/workflows/pages.yml` builds `web/` on every push to main (decision 64). Checked locally from a fresh clone: the robot assets come from the submodule, the build is 115 MB, and served under `/HomeAutoRat/` the robot page, the door page (`tests/interaction.mjs` ALL PASSED) and `walk.html` all work in Chrome. No `raw/` data in the repository or its history (`git rev-list --all --objects`) | `web/README.md` |
| Manifest lists every movable part, owner set each to `approved` | **done**: all 84 parts and the 7 door swings approved by the owner as they are, 2026-12-24 (decision 64). The 5 parts with no pivot stay fixed | `model/articulations.yaml` |

### Owner manual test (desktop browser)
The owner opened the page in a desktop web browser (browser name and version not given) and confirmed that open and close work. The only issue reported was the washed-out cream colours, fixed above by turning the baked emissive texture off. This is the owner's check; it does not cover Firefox, Safari, Android Chrome or iOS Safari, and phone fps is still unmeasured.

### Open for the owner at gate 3
- Load size: **owner decision: the 10 s load target is dropped for now; the GLB is not shrunk.** The check above stays recorded as failing at 10 Mbps. To get under 10 s at 10 Mbps the GLB would need to shrink to roughly 8 MB (smaller textures/lightmap, or a lighter mobile variant). Revisit later if wanted.
- Which browsers/devices will you test on, or may I install Playwright Firefox/WebKit (large downloads) for desktop coverage? **Answered 2026-12-24: Chrome only.**
- Deployment details when approved: repo/branch name for Pages and whether `.github/workflows` may be added. **Answered 2026-12-24: GitHub Actions on main** (decision 64).


---

# SPEC_NAV: walking and navigation

Acceptance checklist, updated as evidence appears. Commands run from the repo root unless noted. Last updated 2026-12-23.

| item | status | evidence |
|---|---|---|
| Python scene streams live to the viewer, Local/Remote switch works | Phase 0, approved by owner | `sim/README.md`, `web/tests/remote.mjs` |
| Their sim2sim walks with keyboard input, only the input reader changed | **done, owner-tested 2026-12-20** | `tools/bhl/play_keyboard.py` swaps `Se2Gamepad`; no upstream file edited. Owner: "keyboard walk OK"; fell on full-scale S+Q, reproduced headlessly (see envelope) |
| `docs/policy_contract.md` complete and reviewed by owner | **done, approved 2026-12-20** | `docs/policy_contract.md`, `docs/decisions.md` items 11-13 |
| Parity test: our actions match theirs within 1e-5 | **pass** | `uv run python tools/bhl/parity_test.py`: 1000 recorded ticks, max difference 0.000e+00. Negative controls fail as they should (command order swapped: 57; gyro sign: 12.8; joint velocity +1e-3: 3.2e-3; quaternion +1e-4: 3.2e-2). Fixture: `tests/data/parity_policy_humanoid.npz`, recorded from upstream's `RlController` |
| 60 s random walk commands on a flat floor, no fall, Python | **pass, 10/10 seeds** | `uv run python tools/bhl/walk_test.py --seed N` (N = 0..9): max tilt 12.2-14.5 deg, min torso height 0.617-0.620 m (fall limit 0.376 m) |
| Same ONNX policy walks in the browser with keyboard and phone joystick | **pass in automated tests; owner to try it** | `web/walk.html`. Node: `web/tests/walk_parity.mjs` (observation builder vs Python 1.2e-7; targets vs upstream 3e-5 with upstream's own previous action: onnxruntime-web and native ORT differ by that much on identical input, decisions item 20) and `web/tests/walk_headless.mjs` (60 s random commands, seeds 0-5, no fall, 11x real time). Chrome (software GL): `web/tests/walk_browser.mjs` holds W, S, A, D, Q after 1.5 s standing: all move, no fall. Phone sticks are built but untested on a real phone |
| Robot reaches every room and the balcony by teleop | **done: owner-tested 2026-12-22, all rooms in both modes, no falls**; automated tours pass (gym bed excluded, decision 32) | 7 tours (balcony, guest_bedroom, open_bathroom, kids_room, master_bedroom, attached_toilet, kitchen), spawn -> room -> spawn, no falls in each: Python `tools/tour_walk.py`; Python mode through `sim/server.py` `tools/tour_remote.py`; browser mode's JS Walker + WASM `web/tests/tour_headless.mjs`. Viewer: `web/tests/apartment_robot.mjs local` / `remote` (W 2.5 s >= 1 m, Q 2 s >= 2.1 rad, follow camera on the robot). Arm contact in narrow doorways; `docs/floor_report.md` sections 5, 7 |
| `docs/floor_report.md` lists every step and doorway | **done** (steps approved 2026-12-22; doorways added after) | `docs/floor_report.md`: 6 height changes, exact collision floor (section 4), 7 doorways vs robot width (section 5), foot sink/slip (section 6) |
| Clicking a goal makes the robot walk there and turn | **pass in automated test (Remote mode); owner to try it** | `web/tests/nav_remote.mjs`: G, press and drag on the floor to (4.2, 2.6) heading 90 deg; arrived 0.06-0.19 m from the goal, heading within 4 deg, no fall; overlays toggle; no page errors. Remote (Python) mode only; the browser's local mode has no navigation |
| Unreachable goals reported within 2 s | **pass** | `tools/nav_eval.py`: 6/6 unreachable cases (closed doors, goal inside the bed, the kids room, 2 random pairs) reported in at most 1.2 s wall (map rebuild for a changed door state included; under 12-worker load), robot not moved; browser 0.22-0.32 s |
| `nav_eval.py` >= 95% success, 0 contacts, 0 falls | **not met: 91% (91/100) on reachable random pairs, 108/118 on all reachable cases; counted contacts in 8 runs; 0 falls** (2026-12-24 run, after decisions 60-61). Owner approved the gate with these results on 2026-12-24 (decision 62) | `work/nav_eval/summary.md`; failure plots and GIFs in `docs/renders/nav_eval/`. After the owner's margin 0.02 m, 2.5 cm cells and 0.4 m/s (decisions 56-58). Failures: elbow brushes outside doorway zones x8 (1 cm spare when turning on the spot), ankle on the door_02 leaf in the tight opening, arm jammed in door_05 and on the way to the toilet x2, one fall on the balcony sill |
| No room names or coordinates from this apartment in `nav/`, `robot/`, `sim/` | holds | `nav/` is numpy-only and takes boxes, doors and a robot footprint; `sim/nav_bridge.py` reads the scene and the manifest's `passage: true` parts (decision 46). Apartment cases live in `tools/nav_eval.py`, routes in `tools/floor_walk.py` and `tools/tour_walk.py`; `sim/server.py` finds the robot as the scene's free-joint root |

## Phase 1 notes

- Policy: `policy_humanoid` (22 joints, 25 Hz); `policy_humanoid_legs` is a documented fallback only, not supported by `Walker`.
- Safe command envelope measured by grid sweep (`tools/bhl/envelope_sweep.py`, `docs/envelope_sweep.csv`): walker clamps to vx 0.4, vy 0.3, wz 1.2 (vy raised from 0.2: below ~0.3 the policy leans without stepping, decisions item 17). Two policy start-up quirks are worked around in the command layer (decisions item 18).
- Upstream does not run as shipped (paths, meshdir); no upstream file is edited; `tools/bhl/setup_upstream.py` rebuilds a gitignored mirror.
- Upstream quirk: its first observation is read before the first physics step (zero quaternion). `Walker.reset()` calls `mj_forward`, so the walker's first tick is sane.
- Robot facts and the step-2 sweep: `docs/robot_notes.md`. Four hip joints (yaw and roll, both legs) are blocked by self-contact before their limits.

## Phase 2 notes (teleop done; gate: owner review of the PR)

- Scene: `model/scene_bhl_apartment.xml`, generated by `tools/09_robot_scene.py`. Robot attached (not included) so it keeps its own
  defaults; Euler at 0.5 ms; part-vs-world contacts off (ranges are clamped collision-free). Python: ~2.2x real time with the policy.
  Robot assets: `model/bhl/` (gitignored copy, CC BY-SA 4.0, `tools/bhl/setup_upstream.py`). Decisions 21-29.
- Masses and starting state in the manifest (decisions 25, 26); `tools/validate.py` still 0 penetrations, 0 joints hitting.
- Walker start-up kick widened (decision 27): `tools/bhl/startup_grid.py`, `docs/startup_grid.csv` 220/220 start. Phase 1 regression:
  `tools/bhl/walk_test.py` seeds 0-9 no fall; `tools/bhl/parity_test.py` max diff 0.0; `web/tests/walk_parity.mjs` pass (3.05e-5);
  `web/tests/walk_headless.mjs` seeds 0-5 no fall.
- Floor: `tools/floor_scan.py` -> `docs/renders/floor_heights.png`; `tools/floor_walk.py` + `tools/floor_walk_sweep.py` -> `docs/floor_report.md`.
- Exact collision floor (decisions 35-37): manifest `floor_exact`, `tools/05b_boxes.py` + `tools/floor_raster.py`, 49 boxes; door
  slabs lifted over raised floors; door_06 clamp 88 -> 83.9 deg. validate 0 penetrations, 0/78 joints hitting.
- Doorways (decision 38): `tools/doorway_widths.py`; walking robot needs 0.644 m; door_01, door_02 and door_05 are narrower, so the
  arms brush (no falls). Feet (decision 39): `tools/foot_check.py`, sinking and slip match the upstream plane.
- Teleop (decisions 40-43): `sim/server.py` runs the Walker on `scene_bhl_apartment.xml` with `sim.scene.reset_scene` and streams a
  `state` message; the browser (`web/index.html`, default `?scene=robot`) loads the same scene + `model/bhl` in WASM and applies
  `initial:*`; follow camera (F key / Follow button). The door test page is `?scene=test` (door tests updated).
- Not checked: real-GPU frame rate in the apartment viewer (headless Chrome renders in software, ~2 fps); phone sticks on a phone.

## Phase 3 notes (navigation; gate: owner review of the first nav_eval results; approved 2026-12-24)

- `nav/` (numpy only, house-agnostic):
  - `grid.py`: oriented-box rasterising, conservative.
  - `costmap.py`: distance field, zone-aware inflation, costs, components.
  - `zones.py`: doorway zones.
  - `navmap.py`: static raster once, movable parts per state, LRU cache by quantised joint state.
  - `planner.py`: A*, shortcut, resample, snapping.
  - `follower.py`: pure pursuit, arrival, step-up starts, stall recovery.
  - `watchdog.py`, `pose.py` (`GroundTruthPose`), `navigator.py`.
  The robot is reached only through `walk(vx, vy, wz)`.
- `sim/nav_bridge.py` builds the map from the MuJoCo scene and `model/articulations.yaml`, and measures the robot footprint from
  the model (decision 47). Map: 237 x 262 cells of 5 cm, 7 doorway zones, r_full 0.351 m, r_zone 0.189 m, built in about 3 s.
- `sim/server.py`: the `goal` message drives the Navigator; it sends `nav`, `nav_path` and `nav_grid`. `web/src/nav.js` adds goal
  mode (G), the grid, inflation and zone overlays, path, look-ahead and the status line.
- First `tools/nav_eval.py` results (2026-12-23; 5 cm cells, margin 0.05 m, 0.3 m/s): 65/69 reachable pairs, 2 runs with counted
  contacts, 0 falls; 31 of 100 pairs unreachable across the dining-table split (decision 54).
- After the owner's answers (decisions 56-58: margin 0.02 m outside zones, 2.5 cm cells, 0.4 m/s, steps crossed at top speed),
  seed 0, 100 pairs + 20 named and doorway cases, 12 workers, 148 s:
  - Unreachable: 6/6 reported in at most 1.2 s. 98 of 100 pairs are now reachable.
  - Reachable pairs: 88/98 (90%). All reachable cases: 102/114.
  - Falls 1 (balcony sill, about 30 deg off square at 0.4 m/s). Counted contacts in 9 runs (68 ticks), almost all elbow brushes
    on walls and cupboard doors. Allowed arm contacts in doorway zones: 24 runs, 841 ticks.
  - Walked / A* length: median 1.01, p90 1.22. About 3.6 sim s per metre.
  - Final position error at most 0.23 m, heading at most 10.3 deg. 34 stall restarts (decision 52).
  - Every sill and raised-floor case passes. The kids room stays cut off: it connects only at r_full 0.30 m, below the robot's
    0.3005 m arm span.
- After decision 60 (kids_room_door_07 removed, door_02 opens 83.9 deg; 2026-12-24), same seed and settings, 156 s:
  - The free space changed, so the random pairs were drawn again: 97 reachable, 3 unreachable, which can't be compared one to one
    with the run above.
  - Reachable pairs: 83/97 (86%). All reachable cases: 98/113. Unreachable 7/7, reported in at most 0.70 s.
  - Falls 1 (pair_003, the same sill crossing). Stuck 2 (door_door_05, pair_004). Counted contacts in 13 runs (77 ticks): 12
    are elbow brushes on walls or cupboard doors of 1-13 ticks, and pair_004 is a 37-tick ankle contact while stuck.
  - None is at door_02. The door_02 doorway case now passes with no contact (before: a counted ankle contact on the leaf).
  - Walked / A* median 1.016, p90 1.206; 3.59 s/m; final error at most 0.27 m, heading at most 11.8 deg; 31 restarts.
  - The kids room interior is still cut off, now by a 0.58-0.62 m gap between the bed's foot corner and the cabinet.
- Decision 61 (2026-12-24): a tight passage just inside door_02 (house data, `nav_tight_passages`) uses the doorway rules, so
  the kids room is reachable. `room_hall_to_kids` arrives (6 allowed arm-contact ticks, none counted), and
  `door_kids_room_entry_tight` passes. Full run, same seed:
  - All 100 random pairs reachable (the kids room joined the rest). Reachable pairs 91/100 (91%); all reachable cases
    108/118 (92%). Unreachable 3/3, reported in at most 0.43 s.
  - Falls 0 (the sill crossing fell in the last draw; this draw's pairs differ). Stuck 2 (door_door_05, pair_004).
  - Counted contacts in 8 runs (28 ticks), all elbow brushes on walls of 1-8 ticks, none in the kids room. 5 runs go into
    or out of the kids room; 4 pass, and pair_025's one counted tick is on a hall wall.
  - Walked / A* median 1.019, p90 1.194; 3.55 s/m; final error at most 0.30 m, heading at most 10.6 deg.
- Not checked: real-GPU frame rate; a human clicking goals in the viewer.

# Phase 4 prep: realistic textures for the camera (gate: owner review)

Goal: surfaces look to a camera like the real flat and to a human like the model as it was. Decisions 66-70.

- Hand-edited: `model/materials.yaml` (sources with licence, tileable textures in metres, per-material treatment, rules for the
  rest). Generated: `docs/textures.md` (every material: texture, ΔE2000, px/m, or why it was left; hard surfaces).
- Build (in `tools/build_all.sh`): `10_textures.py` (fetch CC0 sources, build textures, colour plan) -> `10b_apply_textures.cjs`
  (UVs + materials on the articulated GLB) -> `03c_compress.sh` -> `assets/apartment_visual.glb`; then `06c_visual_mjcf.py` ->
  `model/apartment_cam.xml`, `model/scene_cam.xml`. Collision is still built from the untextured articulated GLB; geometry of the
  visual GLB checked identical (same vertex positions and triangle area on every primitive).
- Camera evaluation: `tools/cam_paths.py` (200 poses along the re-planned nav_eval paths), `tools/cam_eval.py` (ORB, 4x4 grid,
  OpenCV SGBM valid and correct share, per room and per material), `tools/cam_compare.py` -> `docs/camera_eval.md`.

| all 200 views | before | after |
|---|---|---|
| ORB keypoints, median (p10) | 964 (279) | 963 (278) |
| 4x4 grid coverage, mean | 0.615 | 0.621 |
| SGBM valid | 82% | 87% |
| SGBM correct (within 1 px) | 68% | 81% |
| weak views (grid < 0.5 or SGBM correct < 60%) | 69 | 34 |

The gain is in stereo: painted walls went from 37% to 87% correct disparities. ORB counts do not change, because real paint
and low-contrast porcelain give block matching something to work with but give FAST no corners; the camera sim stays as hard as
the real flat for feature tracking.

Renders (`docs/renders/textures/`): `view_*.jpg` / `all_views.jpg` (MuJoCo, robot camera in grey with ORB keypoints, and eye
height in colour, before over after) and `viewer_*.jpg` / `viewer_all.jpg` (the web viewer, three.js, at eye height, before | after).

# Phase 4: perception and localisation (SPEC_PERCEPTION.md)

## 4a: narrow-spot failures (gate approved by the owner 2026-12-24 at 97% / 94%; decisions 71-77)

- Tools: `tools/nav_eval.py` (`--out`, `--pose-noise`, per-contact detail), `tools/narrow_places.py`, `tools/nav_failures.py`.
  Runs in `work/nav_eval_4a/` (baseline, after2, after2_noise: results, summary, failures.md).
- Fixes in `nav/costmap.py` (centring cost), `nav/follower.py` (speed and look-ahead by clearance, position hold in turns),
  `nav/navigator.py` (gives the follower the map's clearance), `nav/pose.py` (`NoisyPose`).

| 300 pairs, seed 0 | reachable pairs | all reachable cases | falls | runs with counted contact | s per m |
|---|---|---|---|---|---|
| before, true pose | 273/300 (91%) | 290/318 | 1 | 23 | 3.51 |
| after, true pose | 295/300 (98%) | 312/318 | 0 | 4 | 4.09 |
| after, 5 cm / 2 deg noise | 248/300 (83%) | 263/318 | 2 | 38 | 4.02 |
| + dining_table_west tight passage, true pose (new draw) | 291/300 (97%) | 309/319 | 2 | 4 | |
| + dining_table_west tight passage, noise (new draw) | 281/300 (94%) | 298/319 | 1 | 7 | |

Failures by cause: before: corner 14, turn 7, watchdog 4, edge 1, no path 1, fell 1. After: turn 3, watchdog 1, corner 1, no path
1. With noise: edge 26, watchdog 11, no path 7, corner 5, turn 4, fell 2; 30 of them in the passage west of the dining table.

Failure maps: `docs/renders/nav_4a/failure_map_compare.png` (before | after | after with noise; one dot per failure, coloured by
cause), and each on its own; narrow places: `docs/renders/nav_4a/narrow_places.png`, table in `work/nav_eval_4a/narrow_places.md`.

Failure map (`failure_map_compare.png`): before | after with the tight passage, true pose | the same with noise.

Checklist: 4a, >= 98% with the true pose: **not met** (97%, one point short; it was 98% before the tight passage, on another
draw). >= 95% with 5 cm, 2 deg noise: **not met** (94%; decisions 74-76). The rest is mostly arms caught on passive door leaves.
The owner accepted both (decision 77); the door problem is logged as a known issue.

## 4b: simulated sensors and logging (gate approved; decisions 78-82)

- Package `sensors/`:
  - `config.py`: values from `config/sensors.yaml`, each cited or marked tuning; a pending value refuses to run.
  - Sensors: `camera.py` (stereo IR + projector), `depth.py` (SGBM), `imu.py`, `tof.py`, `contact.py`, `encoders.py`.
  - `base.py`: timing. `rig.py`: all sensors together, lockstep or not.
  - `mcaplog.py` and `replay.py`: MCAP logs and replay.
- Model: `tools/11_sensor_scene.py` writes `model/bhl_sensors.xml` and its scenes from the unchanged upstream robot. The sensor
  bodies add 90 g: camera 75 g, ToF boards 3 x 5 g (16.421 kg).
- Tools:
  - `tools/sensor_record.py`: recorded walk to `logs/*.mcap`, which open in Foxglove.
  - `tools/sensor_eval.py`: the evidence below.
  - `python -m sim.server --sensors`: viewer toggles for the camera image, depth overlay, ToF zones and foot contacts.

| check | result |
|---|---|
| walk test with sensor masses (60 s, seeds 0-2) | no fall; max tilt 13.8 / 14.2 / 13.0 deg (upstream 13.8 / 13.3 / 12.8) |
| nav_eval with sensor masses (300 pairs, true pose) | 294/300 (98%), 1 fall (before: 291/300) |
| depth fill 0.3-3 m, 54 poses in 8 rooms | active 0.833, passive 0.664 (ceiling about 0.85: SGBM's 128 px left band) |
| depth error | median follows 0.0122 z^2 (0.26 px disparity); under 2% of distance up to 2 m, active |
| Allan deviation at tau = 1 s | within 0.3-2% of the datasheet density, both IMUs, all axes |
| real-time factor (RTX 4060) | 0.25 lockstep with camera (render 52 ms + match 27 ms per frame); 1.25 camera off; 0.56 with frames dropped (10 frames per sim second) |

Renders in `docs/renders/sensors_4b/`:
- `rooms.png`: 6 rooms; IR image, active and passive stereo depth, true depth.
- `depth_error.png`: depth error against distance.
- `fill_by_room.png`: passive and active fill rate per room.
- `allan_torso.png`, `allan_cam.png`: Allan deviation of both IMUs.

ToF board: SparkFun Qwiic ToF Imager - VL53L5CX, 5 g each (an estimate: no mass is published; decision 81). With it the robot
weighs 16.421 kg. 60 s walk test, seeds 0-2: no fall, max tilt 13.7 / 15.0 / 12.9 deg.

Gate: approved by the owner on 2026-12-25 (decision 82).

## 4c: three odometry sources (gate approved; decisions 83-87)

- **Note (4d, decision 94):** the numbers in this section are from the first recording, now in `logs/walks_v1/`. The walks
  were re-recorded after the foot-switch fix and 4c re-run on them (`docs/renders/odom_4c/`): VO and IMU are within a
  few cm, legs with the IMU heading end 0.10-3.5 m off (was 0.08-3.5 m).
- **Walks:** five recorded walks (`tools/odom_walks.py`, logs in `logs/walks/`, about 0.6-1.0 GB each).
  - Each is a lockstep recording with every sensor.
  - The projector alternates on/off per frame: VO uses the dark frames, and the lit frames give full depth for 4e.
  - None fell; every leg arrived.

  | walk | true path | time | mean speed (p95) | what it tests |
  |---|---|---|---|---|
  | slow_loop | 44.3 m | 212 s | 0.21 m/s (0.38) | every room, top speed 0.25 m/s (0.4 on legs with a floor step) |
  | fast_loop | 44.9 m | 203 s | 0.22 m/s (0.43) | the same loop, top speed 0.6 m/s |
  | spin | 9.5 m | 144 s | 0.07 m/s | on the spot, 0.8 rad/s each way (the base circles about 0.1 m) |
  | doorways | 40.4 m | 185 s | 0.22 m/s (0.42) | in and out through every doorway and the balcony slider |
  | plain_walls | 28.7 m | 120 s | 0.24 m/s (0.44) | to the 5 plainest walls, arriving facing each |

- **Sources** (`perception/`, house-agnostic):
  - `vo.py`: KLT corners, the gyro's prediction, stereo depth, PnP + RANSAC, covariance and a quality flag.
  - `legs.py`: planted-foot kinematics, with covariance raised during foot switches and slips.
  - `imu.py`: strapdown with no corrections.
  - `tests/test_perception_no_truth.py` fails if anything in `perception/` imports the simulator, reads a truth topic, or
    names a room.
- **Evaluation:** `tools/odom_eval.py`. Each source starts from the true pose at the start of the log and is scored against
  `/truth/pose`.

Drift per source per walk (full table with every column: `docs/renders/odom_4c/drift_table.md`):

| walk | VO end error, drift | VO RPE 1 m | VO heading | legs end error, drift | legs RPE 1 m | legs + IMU heading | IMU alone, end error |
|---|---|---|---|---|---|---|---|
| slow_loop | 0.04 m, 0.1% | 1.0% | 0.6 deg/min (max 2.2) | 3.4 m, 7.7% | 8.3% | 9.6 deg/min (max 38) | 47 km |
| fast_loop | 0.29 m, 0.7% | 1.1% | 1.3 deg/min (max 4.6) | 2.3 m, 5.2% | 8.4% | 6.6 deg/min (max 31) | 39 km |
| spin | 0.04 m (0.02 m/min) | 0.7% | 1.4 deg/min (max 4.1) | 0.08 m | 3.3% | 7.5 deg/min (max 18) | 7.5 km |
| doorways | 0.06 m, 0.1% | 0.9% | 0.4 deg/min (max 1.6) | 3.5 m, 8.6% | 7.9% | 18.1 deg/min (max 56) | 17 km |
| plain_walls | 0.23 m, 0.8% | 1.0% | 1.2 deg/min (max 2.9) | 2.0 m, 6.9% | 7.9% | 13.1 deg/min (max 26) | 11 km |

Definitions:
- **drift:** end error / true path length.
- **RPE 1 m:** median error over 1 m of true path, in that segment's own start frame.
- **heading:** end heading error per minute.
- **true path:** measured on the truth smoothed over 1 s, so the gait's sway doesn't count as distance.

Top-down plots, one per walk (true path against each source; position and heading error against time):
`docs/renders/odom_4c/{slow_loop,fast_loop,spin,doorways,plain_walls}.png`. In the heading panel, leg odometry's line lies
under the IMU's: the legs use the IMU's heading.

Where each source fails:
- **VO:**
  - Projector dots: with the emitter on, corners lock onto dots that move with the camera. VO on every frame drifts 2.8%
    (spin) and 6.5% (plain walls) with 15-16 deg of heading error, against 0.4% and 0.8% on the dark frames.
  - Close walls and blank views: 0.1-0.5% of frames are flagged bad, mostly too few points with depth (few_depth) or too few
    inliers, when the view is close to a wall or turning fast. Plain walls has the most (0.5%). Without bridging a bad
    frame with the gyro, one such moment on the fast loop cost 14 deg of heading for the rest of the walk (decision 85).
  - Sim VO is optimistic: no motion blur, no exposure changes or rolling shutter, a perfect calibration, and painted walls
    that still show skirting and floor at the stop distance. Expect it to be worse on the real camera.
- **Leg odometry:**
  - With its own velocity and the true attitude (diagnostic), it ends within 0.18-0.59 m (0.6-1.3%) on the four walking
    walks. The error over each
    1 m segment is larger (7-8%) and averages out over longer stretches: it is noise from foot switches, not a bias.
  - Through the IMU heading it drifts 5-9%: the leg track's error is mostly the gyro's heading drift.
  - Foot-switch chatter: within 50 ms of a switch change 49-72% of the time, and both feet disagreeing by more than
    0.1 m/s (flagged as slip) 21-26% of the time. Both raise the covariance; the thresholds are tuning values for 4d.
- **IMU strapdown:** heading drifts 6.6-18 deg/min. Each walk draws its own gyro bias within the datasheet's +-0.5 deg/s
  (up to 30 deg/min). Position is gone within seconds: the +-20 mg accelerometer bias and a few degrees of tilt error at
  startup integrate twice, to kilometres in a few minutes. It is useful only as the filter's prediction step, with the
  biases estimated (4d).

Checklist: drift reported for VO, leg odometry and IMU alone on the 5 recorded walks: **done** (table above, plots).

## 4d: fusion filter (gate approved; decisions 88-95)

- **What was built** (`perception/`, house-agnostic, no truth: `tests/test_perception_no_truth.py` passes):
  - `ekf.py`: error-state EKF. State: position, velocity (in the robot's own axes), orientation, gyro bias, accelerometer
    bias, plus the legs' vertical bias and the camera's pitch misalignment. A clone of the previous VO frame's pose turns
    VO's relative motion into an update.
  - Predict with the torso IMU at 1 kHz. Updates: leg velocity, zero velocity and zero turn rate when standing, VO's
    relative motion (skipped when VO flags the frame bad), a weak height prior, and an absolute-pose input left ready
    for 4e.
  - Late measurements: 1 s of history; a late one is applied at its own stamp and everything after it is re-run.
  - A chi-square gate on every update, and every rejection logged with source and reason.
  - `estimate.py`: `EstimatedPose`, the Phase 3 `PoseSource`. `feed(sample)` takes every sensor sample; `pose()` gives
    (x, y, heading) of the navigation centre and `cov()` its 3x3 covariance.
- **How it was tuned:** on the 5 recorded walks only. `tools/fusion_cache.py` replays each log once (VO is the slow part)
  and `tools/fusion_eval.py` runs the filter on it in 1.5-3 min per walk. The filter gets the true start pose and nothing
  else from the truth.
- **Re-recorded after the first gate:** the foot switches are fixed (heel and toe now split the sole along its length) and
  the 5 walks were recorded again with the same seeds (decision 94). Everything below is on the new logs; 4c was re-run on
  them too (`docs/renders/odom_4c/`). Videos of each walk's camera (IR beside depth): `work/videos/*.mp4`, not committed.

Drift beside the 4c single sources (full table with RPE and NEES: `docs/renders/fusion_4d/drift_table.md`):

| walk | VO alone (4c) | legs + IMU heading (4c) | **IMU + legs (fused)** | **IMU + legs + VO (fused)** |
|---|---|---|---|---|
| slow_loop, 44 m | 0.04 m (max 0.07), 0.6 deg/min | 3.5 m, 9.6 deg/min | **1.08 m (2.4%), 4.2 deg/min** | **0.17 m (max 0.18), 0.4 deg/min** |
| fast_loop, 45 m | 0.29 m (max 0.29), 1.3 deg/min | 2.4 m, 6.6 deg/min | **0.98 m (2.2%), 4.1 deg/min** | **0.06 m (max 0.15), 0.17 deg/min** |
| spin, 9.5 m | 0.04 m (max 0.05), 1.4 deg/min | 0.10 m, 7.5 deg/min | **0.015 m, 1.1 deg/min** | **0.03 m (max 0.05), 0.9 deg/min** |
| doorways, 40 m | 0.06 m (max 0.14), 0.4 deg/min | 3.4 m, 18.1 deg/min | **0.20 m (0.5%), 0.6 deg/min** | **0.13 m (max 0.13), 0.5 deg/min** |
| plain_walls, 29 m | 0.23 m (max 0.23), 1.2 deg/min | 2.1 m, 13.1 deg/min | **0.14 m (0.5%), 0.5 deg/min** | **0.02 m (max 0.06), 0.16 deg/min** |

Each cell: end error (max error along the walk), heading drift. IMU alone (4c) ends 7-47 km off and isn't shown.

- **IMU + legs** ends 2.5-17 times closer than 4c's legs on every walk. Heading still drifts 0.5-4 deg/min: without a
  camera, the gyro's heading bias can only be partly learned (while standing, and through the robot's sway).
- **IMU + legs + VO** beats VO alone on the fast loop and the plain walls, is level with it on the spin and the doorways,
  and on the **slow loop is worse than VO alone** (0.18 m against 0.07 m max error). VO alone ends that walk unusually
  close. RPE over 1 m is better on every walk: 0.5-0.8% against VO's 0.7-1.1%.
- As expected, nothing reaches 5 cm for a whole walk; that is 4e's map correction.

NEES with 95% bounds: `docs/renders/fusion_4d/nees.png`. Left: full pose (position and attitude, 6 dof). Right: the
navigation pose (x, y, heading, 3 dof). Grey band: 95% bounds of one sample. Bottom row: the 5-walk mean with its tighter
bounds.

| | NEES mean (expected 6 / 3) | share of samples inside the 95% bounds |
|---|---|---|
| IMU + legs, full pose | 0.8-5.0 | 10-98% (below the band on the spin walk: cautious) |
| IMU + legs, x / y / heading | 0.4-4.5 | 78-99% (the spin walk is the 78%, cautious) |
| IMU + legs + VO, full pose | 7.8-16.9 | 39-80% (above: overconfident in height) |
| IMU + legs + VO, x / y / heading | 1.7-3.8 | 96-99% |

- What navigation uses, (x, y, heading), is consistent in both configurations. On the new logs that needed the leg
  covariance doubled (decision 94): leg errors stay correlated over about 0.1 s, and with it as recorded IMU + legs was
  overconfident on the plain walls (mean 8.2, 56% in bounds) and the doorways.
- With VO, the full pose is overconfident in **height only**. Both vertical sources are biased (legs read the base as
  sinking; VO turns 0.8% of forward motion into height), so height ends about 5 cm off while the filter claims 1 cm.
  4e's floor match gives height a real reference. Until then a weak height prior (base near its start height, sigma 5 cm)
  holds it.

Rejections per source (chi-square gate at 99.9%; full table in `drift_table.md`):

| walk | legs: used / rejected | VO: used / rejected / skipped (bad flag) | zero-velocity used | height used |
|---|---|---|---|---|
| slow_loop | 17,078 / 15 | 3,150 / 28 / 4 | 9 | 213 |
| fast_loop | 16,554 / 9 | 3,016 / 29 / 4 | 11 | 204 |
| spin | 9,534 / 0 | 2,151 / 1 / 0 | 766 | 144 |
| doorways | 15,327 / 18 | 2,756 / 10 / 3 | 10 | 185 |
| plain_walls | 10,929 / 5 | 1,764 / 20 / 9 | 7 | 120 |

(IMU + legs + VO; the IMU + legs runs are within a few of these. No late measurement fell outside the 1 s history.
VO results reach the filter 42-49 ms after their frame.)

Found on the way (decisions 88-91, 94):
- **Foot switches split the sole the wrong way (a 4b bug), now fixed.** The "heel" and "toe" zones were the inner and
  outer halves of the sole. Fixed and the walks re-recorded (decision 94). The filter's leg settings (lowest sole corners
  as the contact point, a 40 ms hold that drops velocities from just before a lift-off, a vertical-bias state) still beat
  the 4c contact point with the fixed switches (velocity error 0.037/0.041/0.050 m/s against 0.050/0.043/0.060, x/y/z).
- VO's covariance was about 3 times too small (scaled), and VO has a small vertical/pitch bias (heading is unaffected).
- The logs start with the robot dropping onto its feet, so the start tilt comes from the known spawn pose, not the
  accelerometer.
- Velocity is kept in the robot's own axes. With world-frame velocity, IMU + legs drifted to 140 deg of heading error.

Per-walk plots (true path against VO alone and legs from 4c, dashed, and both fused estimates, solid; errors against
time): `docs/renders/fusion_4d/{slow_loop,fast_loop,spin,doorways,plain_walls}.png`.

Checklist: the filter's NEES within its 95% bounds on the recorded walks: **met for the navigation pose (x, y, heading)
in both configurations and for the full pose with IMU + legs; not met for the full pose with VO (height overconfident,
until 4e).**

## 4e: map correction (gate approved by the owner 2026-12-26; decisions 96-106)

- **What was built** (`perception/mapmatch.py` and `perception/estimate.py`, house-agnostic, no truth:
  `tests/test_perception_no_truth.py` passes):
  - **Reference map** (`tools/build_reference_map.py`): 3.15 M points with normals, one per 2 cm, sampled on the static
    visual meshes of the camera's scene (walls, floor, ceiling, fixed furniture). Every manifest part (doors, cupboard
    doors, drawers, sliders) and the 3 glass materials are left out. Plot: `docs/renders/map_4e/reference_map.png`.
  - **Live cloud:** stereo depth of the projector-on frames, 0.3-3 m, 2.5 cm voxels, outlier removal: about 14,000 points,
    30 ms.
  - **Align:** Open3D point-to-plane ICP, seeded by the filter's pose at the frame's stamp, 20 -> 10 -> 5 cm, Tukey kernel,
    2 Hz, one match at a time.
  - **Accept:** fitness, RMSE, a plausible correction (under 0.3 m and 10 deg), and a "structure fitness" on the points not
    on the floor (the floor matches anywhere; decision 99).
  - **Weak directions:** from the alignment's information matrix. Along a weak direction the correction is dropped and the
    sigma set to 1 m, so the filter keeps its own estimate there.
  - **Lost:** 5 failed matches in a row and no fix for 3 s -> `status()` = 'lost'. A fix far outside what the filter
    expects counts as a failure.
  - **Height prior off with a matcher:** the floor in each match gives height.
- **Open3D** 0.20.0 installs from PyPI on Python 3.11 here (added with uv, lock only gained packages); no WSL2 needed.
- **4d's untested `pose_fix` input** is now tested (`tests/test_ekf_pose_fix.py`: gain, late fix, too late, gate, inflated
  axis); it needed no change.
- **How it was tuned:** on the 5 recorded walks only. `tools/mapmatch_cache.py` stores the live clouds once and
  `tools/mapmatch_eval.py` replays the filter with the matcher. Match times are fixed at 0.8 s (seeded) and 10 s (start-up
  search), pessimistic, so results do not depend on the PC's load (decision 104).

### Error over each walk, beside 4d

Full tables (match outcomes, NEES, weak directions): `docs/renders/map_4e/drift_table.md`.

| walk | IMU + legs + VO (4d): max error, max heading error | **IMU + legs + VO + map (4e)**: max error, RMSE, max heading error | within 5 cm and 2 deg all walk |
|---|---|---|---|
| slow_loop, 44 m | 0.176 m, 1.74 deg | **0.026 m, 0.012 m, 0.52 deg** | yes |
| fast_loop, 45 m | 0.154 m, 1.27 deg | **0.036 m, 0.015 m, 0.42 deg** | yes |
| spin, 9.5 m | 0.045 m, 2.38 deg | **0.023 m, 0.012 m, 0.75 deg** | yes |
| doorways, 40 m | 0.129 m, 1.44 deg | **0.019 m, 0.009 m, 0.46 deg** | yes |
| plain_walls, 29 m | 0.059 m, 1.10 deg | **0.027 m, 0.010 m, 0.51 deg** | yes |

- Matches applied: 118-216 per walk, 96-99% of those run. Rejected: 2-5 per walk for low fitness, 0-2 by the innovation
  test. A single fix is 15-20 mm off (median; 95th percentile 30-71 mm) and 0.17-0.26 deg.
- ICP takes 570-860 ms per match on this PC (median, with 5 evals in parallel; 230-400 ms alone).
- **Without VO** (IMU + legs + map) the max error is 0.022-0.098 m: over 5 cm on slow_loop, fast_loop and doorways. VO is
  still needed.

NEES (`docs/renders/map_4e/nees.png`):

| | expected | IMU + legs + VO + map |
|---|---|---|
| x, y, heading (what navigation uses) | 3 | **0.8-3.1**, 83-99% of samples inside the 95% bounds |
| attitude | 3 | 1.0-3.2 |
| position (x, y, height) | 3 | 3.6-9.4 |
| full pose | 6 | 6.9-11.4 |

- **Height is overconfident:** the base reads 1-2 cm low on average (worst 6.5 cm) against a claimed 9 mm. That alone
  lifts the position and full-pose NEES. It is better than 4d's height (about 5 cm off), and outside the 5 cm / 2 deg
  target, which is horizontal. Left open.

Per-walk plots (true path against 4d and both 4e estimates; errors against time):
`docs/renders/map_4e/{slow_loop,fast_loop,spin,doorways,plain_walls}.png`.

### Corridors and doorways

| matches accepted by ICP's checks | n | with a weak horizontal direction | sigma along it (median) | ICP's own error along it: median, max | sent to the filter along it: median, max |
|---|---|---|---|---|---|
| all walks | 888 | 26 (3%) | 0.94 m | 22 mm, 315 mm | 8 mm, 26 mm |
| within 0.6 m of a doorway | 208 | 16 (8%) | 0.93 m | 20 mm, 315 mm | 6 mm, 18 mm |
| elsewhere | 680 | 10 (1%) | 0.94 m | 23 mm, 69 mm | 13 mm, 26 mm |

- Weak directions are about 5 times more common near doorways than elsewhere (8% against 1.5%). Where ICP alone would have moved the estimate up
  to 315 mm along the weak direction, the filter got at most 26 mm: it keeps its own estimate there.
- Two cases drawn with their covariance ellipses (`docs/renders/map_4e/weak_cases.png`): a corridor (slow_loop at 112.8 s,
  sigma 0.94 m along, 92 mm across; ICP alone 69 mm off along it, 4 mm sent) and the doorway at door_04 (fast_loop at
  182.1 s, sigma 0.95 m along, 94 mm across; ICP alone 315 mm off, 1 mm sent). Also `weak.png`.
- `tests/test_mapmatch.py`: a synthetic corridor is weak along its length (sigma >= 0.9 m, the seed kept there, the offset
  across recovered); a synthetic room is not weak and is recovered to under 1 cm.

### Start-up

8 starts per walk, offset by 0.3 m and 15 deg (the corners and axes of that box), given to the filter as 0.15 m and
7.5 deg sigma; 30 s each. While the filter's sigma is above 0.10 m or 3 deg, a match searches wide (headings every 5 deg,
then 0.25 m offsets). Table: `docs/renders/map_4e/startup.md`; plot: `startup.png`.

| | result |
|---|---|
| converged (within 5 cm and 2 deg from then on) | **40 of 40**, median 11.3 s, max 20.5 s |
| within 0.3 m (the owner's bar for this stage) | 40 of 40, all by 18.4 s |
| reported 'lost' | 0 |

- The first attempt converged in 27 of 40. The failures were at the right place but closing the last 0.2 m slowly, or
  stuck 9-13 cm off. Two general changes fixed them, with no per-room or per-view rule (decisions 102, 103):
  - a fix's weight now follows how sure the filter already is (the extra caution for correlated fixes applies once the
    filter is as sure as one fix);
  - a start-up fix carried forward over its 4-10 s search now gets the odometry drift 4d measured, plus the position
    error its own heading error causes over the distance walked.
- **Open:** the start-up search is still somewhat overconfident (heading errors 0.5-5.4 deg against a claimed 0.9-1.4 deg).
  It no longer causes failures, and I have not tuned it further, to avoid fitting these 5 walks.

### Lost detection (live, `tools/lost_test.py`)

A live walk living -> hall -> kids_room on the estimate (VO + map), teleported at 20 s. On 'lost' the walk is cancelled
and the robot told to stand.

| case | teleport | reported | delay | speed at 'lost' -> 2 s later | fell |
|---|---|---|---|---|---|
| far | 5.33 m, +90 deg | 'lost' | 2.96 s | 0.288 -> 0.008 m/s | no |
| near | 0.6 m sideways, +30 deg | 'lost' | 2.96 s | 0.078 -> 0.005 m/s | no |
| none (control) | - | stays 'ok', max error 0.022 m, 0.43 deg | - | - | no |

Plots: `docs/renders/map_4e/lost_{far,near,none}.png`; all three in `lost_test.json`. The 2.96 s is mostly the 3 s
minimum with no fix (`lost_after_s`, tuning).

### Not done, and for the owner

- **Stretch goal (global relocalisation from an unknown start, FPFH + RANSAC) not done.**
- **The map PLY is not committed** (76 MB, generated and deterministic, gitignored as `map/*.ply` like `assets/mjvis/`);
  its summary `map/reference_cloud.json` with the scene and manifest hashes is. Rebuild with
  `tools/build_reference_map.py` (about 1 min). The owner chose to keep it gitignored (decision 106).
- Height overconfidence and the start-up search's overconfidence, above.

Checklist:
- [x] With map correction, the error stays within 5 cm and 2 deg for the whole of every recorded walk (table above).
- [x] Corridors and doorways inflate the covariance instead of giving bad corrections (weak-direction table, `weak_cases.png`).
- [x] A teleported robot is detected as `lost` and stops (lost test).
- [x] No room names or coordinates from this flat in `sensors/`, `perception/` or `nav/` (`tests/test_perception_no_truth.py`).
- The filter's NEES within its 95% bounds: met for x, y, heading; not met for height (open, above).

## 4f: navigation on the estimate, evaluation (final gate approved by the owner 2026-12-27; decisions 107-115)

**Result: the final gate's target is not fully met.** With the revised 'lost' rule (decision 114), `nav_eval` on the
estimate reaches **98%, 98% and 96%** of the 100 pairs on three new noise seeds (target at least 95%), against 99% on the
true pose. But "zero contacts and zero falls" holds on only one of the three: seed 3 has one run with a 2-tick counted
contact, and seed 5 has one fall.

### What was built

- `config/nav.yaml`: one line, `pose_source: estimate` (or `truth`), plus the uncertainty and ToF thresholds. Nothing in
  `nav/` changed.
- `sim/estimated.py`: sensors, estimator and map matcher as one `PoseSource`, starting from the known spawn pose.
- `sim/supervisor.py`: the rules outside `nav/`. 'lost' stops. Above 10 cm (1 sigma) the forward speed is halved (not on
  floor steps; turns in place keep their rate). Above 20 cm it stops with 'uncertain'. Forward ToF under 0.15 m in the
  walking direction stops with 'blocked'.
- `tools/nav_eval.py --pose truth|estimate`, `sim.server --pose`, the viewer's ghost robot, covariance ellipse (3 sigma) and
  toggle (`docs/renders/loc_4f/viewer.png`), and `tools/loc_eval.py`.

Every run below is live and closed-loop: the estimator reads only the simulated sensors, navigation reads only the
estimate, and the true pose is used for scoring. A map match reaches the filter 0.8 s of simulated time after its camera
frame (10 s for a start-up search), as in 4e. Sensor samples arrive with their configured latency. The simulation waits for
the computation, so these numbers do not show what happens on a PC too slow to keep up: here one process runs at about 0.2
to 0.3 times real time.

### nav_eval: 100 pairs plus the named and doorway cases (122 runs)

| pose | pairs | all reachable | unreachable reported | falls | runs with counted contact | 'lost' stops | max error | RMSE | max heading error |
|---|---|---|---|---|---|---|---|---|---|
| true | 99/100 | 117/119 | 3/3 | 0 | 0 | - | - | - | - |
| estimate, seed 3 | **98/100** | 116/119 | 3/3 | 0 | 1 (2 ticks) | 0 | 3.7 cm | 1.2 cm | 1.45 deg |
| estimate, seed 4 | **98/100** | 116/119 | 3/3 | 0 | 0 | 0 | 4.0 cm | 1.2 cm | 0.94 deg |
| estimate, seed 5 | **96/100** | 114/119 | 3/3 | **1** | 0 | 1 | 10.2 cm (the fall) | 1.2 cm | 40 deg (the fall) |

Outside the fallen run, the estimate stayed within 4.2 cm and 1.5 deg. The true-pose run uses the same sensor scene.

Failures:

- **The fall** (`pair_015`, seed 5, on the way to the balcony, at 23.7 s). No contacts were recorded. It is before the point
  where the old 'lost' rule stopped that trip (25.5-27 s), so the old rule would not have prevented it. Six repeats of the
  same case all arrive. The run's timeline was not kept, so the cause is unknown, including whether the estimate's error
  came before the fall or from it.
- **The counted contact** (`pair_003`, seed 3): a foot touched the world for 2 ticks near (8.40, 5.74), about 20 cm off the
  planned path, and the run ended 'stuck'. It passes on the true pose.
- **'stuck' near (7.70, 8.33)** (`door_door_05`, `pair_083`, `pair_075`): the first two get stuck there on the true pose too.
- **Other:** `pair_027` 'stuck' (seed 4); `pair_084` 'lost' (seed 5, and seed 2 before).

**Live runs do not repeat exactly**, even with the same sensor seed (seen in repeats of single cases and of the walks), so
one run of one case is weak evidence, and seed-to-seed differences include this variation. The 4e replay evaluations do
repeat (decision 104).

#### The 'lost' rule change (decision 114)

The first evaluation (seeds 0-2, rule from 4e) reached **95%, 94% and 92%**, with no falls and no counted contacts. 11 of
its 12 'lost' stops were false alarms on the way into the balcony: matches were rejected for low fitness while the estimate
was at most 3.6 cm off, because the live cloud shrinks from about 16,000 points to 2,000-9,000 there.

A rule based on the filter's uncertainty (the first idea) cannot work: after a teleport the sigma is 1.2 cm, **lower** than
the 1.4-1.8 cm at the balcony. Instead, a low-fitness or high-RMSE match now counts towards 'lost' only if its live cloud
has at least 10,000 points. A fix the filter rejects, or an implausible correction, always counts. The threshold was chosen
looking at the failing runs above, so seeds 0-2 are not used to claim success; seeds 3-5 are new noise on the same 122
cases, not new cases.

Teleport test rerun with the new rule, 3 seeds (`docs/renders/loc_4f/teleport.json`; 4e: 2.96 s):

| case | detected | delay, seeds 21 / 22 / 23 | fell |
|---|---|---|---|
| far (5.3 m, 90 deg) | 3/3 | **10.4** / 3.5 / **10.4** s | no |
| near (0.6 m, 30 deg) | 3/3 | 3.0 / 3.0 / 3.0 s | no |
| no teleport | stays 'ok' 3/3 | - | no |

The price of the change: a far teleport can now take longer to detect (in the two 10.4 s cases the robot was already
standing still by then).

### The walk through every room, 3 noise seeds

| run | end | legs | max error | RMSE | max heading error |
|---|---|---|---|---|---|
| seed 0 | arrived | 11/11 | 2.4 cm | 1.1 cm | 0.50 deg |
| seed 1 | 'stuck' against door_03 | 4/11 | 2.1 cm | 1.1 cm | 0.47 deg |
| seed 2 | 'unreachable' on the last leg | 10/11 | 3.4 cm | 1.4 cm | 0.34 deg |

The Phase 4 target (within 5 cm and 2 deg at every moment) held on all three, but **only one completed the walk**. Both
failures are at door leaves: on seed 2 the robot's arm pushed door_04 partly closed (to 0.71 rad), leaving no path. The
same walk on the true pose arrives (one run). The first evaluation had the same pattern (one of three complete). No counted
contacts, no falls. Plots: `docs/renders/loc_4f/every_room__seed{0,1,2}.png`.

### Robustness runs (may miss the target; must not crash or fall)

| run | end | max error | max heading error | against the target |
|---|---|---|---|---|
| projector off (passive), every room | 'lost' after 27 s, 2 of 11 legs | 2.7 cm | 0.37 deg | error within it; walk not completed |
| 5 ms camera-IMU clock offset, every room | arrived, 11/11 | 4.2 cm | 2.12 deg | heading over by 0.12 deg |
| plainest walls, projector alternating | arrived, 7/7 | 3.3 cm | 0.56 deg | within it |

No crash and no fall in any of them.

### The rules, shown working

- **Uncertainty** (`rule_uncertain.png`): the camera is cut at 8 s and the leg sensors at 20 s. Half speed from 22.9 s
  (sigma 10.3 cm; commanded vx 0.35 -> 0.20 m/s), 'uncertain' stop at 24.5 s (sigma 20.4 cm, true error 6.4 cm), speed
  after the stop 0.007 m/s.
- **Camera cut alone** (`rule_uncertain_camera_only.png`): sigma reached 10 cm only 35 s later and never 20 cm; the robot
  ended 'stuck' against door_03. **The true error reached 20 cm while sigma was about 10 cm**, so without the camera the
  filter is overconfident and the 20 cm rule does not protect it. Left open.
- **ToF stop** (`rule_tof.png`): a box in no map is placed 0.8 m ahead. The robot stops 'blocked' but **still touches the
  box** (6 ticks; no fall). The ToF read 0.122 m at the stop with a true gap of 0.10 m, and the robot needs about 9 cm to
  stop from 0.4 m/s. One trial each at 0.25 m (touched) and 0.30 m (did not). The owner kept the spec's 0.15 m.

### Recording

`docs/renders/loc_4f/tap_to_go.mp4`: 79 s, two taps (kitchen, then the kids' room) on the estimate only, at simulation
speed (computing it took about 6 minutes). Follow view with the ghost and ellipse, beside a top-down map with both trails.
Both legs arrived, max error 1.8 cm, no counted contact. The robot is briefly hidden behind doors.

### Phase 4 acceptance checklist

- [ ] 4a: >= 98% with the true pose and >= 95% with 5 cm / 2 deg noise: **not met** (97% and 94%; accepted, decision 77).
- [x] Sensor masses added; 60 s walk test and `nav_eval` still pass (4b: no fall; 98% with 1 fall in 300 pairs).
- [x] Every sensor value in `config/sensors.yaml` cites its datasheet page or is marked tuning (4b; a pending value refuses
  to run).
- [x] Depth error grows with distance; fill rate reported passive and active (4b: `docs/renders/sensors_4b/`, fill table).
- [x] Allan deviation of both IMUs matches the datasheets (4b: within 0.3-2% at tau = 1 s).
- [x] All streams and the true pose logged to MCAP, replayable and openable in Foxglove (4b, `tools/sensor_record.py`).
- [x] Drift reported for VO, leg odometry and IMU alone on the 5 walks (4c).
- [ ] Filter NEES within its 95% bounds: **met for x, y, heading; not met for height** (4e).
- [x] With map correction, within 5 cm and 2 deg for every recorded walk (4e: max 0.036 m, 0.75 deg).
- [x] Corridors and doorways inflate the covariance (4e weak-direction table).
- [x] A teleported robot is detected as 'lost' and stops (4e lost test; rerun in 4f with the new rule).
- [ ] `nav_eval` on the estimate >= 95% success, zero wall or furniture contacts, zero falls: **success met** (98, 98,
  96%); **contacts and falls not met** on all seeds (one 2-tick counted contact on seed 3, one fall on seed 5). The contact
  rule allows arm touches inside doorway zones and the dining-table passage (decisions 45, 61): 18-22 runs had them.
- [x] Robustness runs reported, no crash or fall (above).
- [x] No room names or coordinates from this flat in `sensors/`, `perception/` or `nav/` code. Two older comments in `nav/`
  name door_02 and door_04.

Data: `work/loc_4f/` (not committed; the first evaluation's walks in `old_rule/`). Tables: `docs/renders/loc_4f/loc_eval.md`.

# Phase 5: changing home (SPEC_CHANGING_HOME.md)

## 5a: Phase 4 close-out and safety fixes (gate approved by the owner 2026-12-27; decisions 116-123)

| Gate item | Result |
|---|---|
| Box stop test, 0.25 and 0.4 m/s | **No touch in 6 of 6 live runs** (3 per speed), nor in 24 faster runs without the estimator |
| Camera-cut test | **6 of 6 stop with 'degraded'**, 10.1-10.9 s after the cut; half speed after 2.1-2.9 s, except on floor steps |
| Flight-recorder file from a deliberate failure | `work/changing_5a/flights/deliberate_fall__fell.mcap` (371 MB, not committed) |

### Box stop test

`tools/loc_eval.py rules --only tof`: a box in no map appears 0.8 m ahead of the walking robot. Touches are checked at every
physics step; the gap is from the robot's foremost point (usually a foot) to the box.

| top speed | runs | touched | ToF range at the stop | smallest gap | fell |
|---|---|---|---|---|---|
| 0.25 m/s, live estimate | 3 | 0 | 0.25-0.28 m | 12.9 cm | 0 |
| 0.4 m/s, live estimate | 3 | 0 | 0.42-0.44 m | 13.3 cm | 0 |
| 0.25 m/s, true pose + ToF | 12 | 0 | 0.24-0.28 m | 7.9 cm | 0 |
| 0.4 m/s, true pose + ToF | 12 | 0 | 0.38-0.44 m | 7.2 cm | 0 |

The 24 runs without the estimator are not all independent: several share the same gait phase (10 and 7 distinct outcomes).

Stopping measured on flat floor (`tools/stop_bench.py`, 12 gait phases per speed, no falls):

| command m/s | sensor travels, mean / max | foot ahead of the sensor, max | range needed, max |
|---|---|---|---|
| 0.2 | 6.7 / 7.4 cm | 7.2 cm | 12.6 cm |
| 0.25 | 9.4 / 10.1 cm | 6.8 cm | 16.4 cm |
| 0.3 | 13.2 / 13.7 cm | 6.6 cm | 19.4 cm |
| 0.35 | 16.6 / 17.5 cm | 7.4 cm | 22.9 cm |
| 0.4 | 21.5 / 24.2 cm | 8.3 cm | 30.5 cm |

This is more than the 9 cm 4f reported from one trial. The range needed excludes sensor delay (up to 0.17 s, 7 cm at 0.4 m/s)
and the 5 cm margin. The rule adds the foot's reach to the spec's formula (decision 117).

**Cost: two new false stops.** All 122 `nav_eval` cases, once each, true pose with the ToF rule on (`--pose truth --tof-stop`):
115/119 reachable cases pass, against 117/119 without the rule in 4f. `room_bath_to_toilet` and `pair_003` now end 'blocked' at the
same place: the step into the attached toilet, which must be crossed at 0.4 m/s, with the room's own open door leaf (door_06) 0.42 m from the sensor. The other
two failures (`door_door_05`, `pair_083`, 'stuck') are 4f's. Left as it is; see the next paragraph.

**A fix was tried on the recordings and dropped** (2026-12-27, decision 122): counting only ToF readings on the curve the robot is walking
(speed and turn rate, robot half width). Replayed on the three saved stops, it would still have stopped the robot every time: the leaf is
12-23 cm off the curve and the robot is 32 cm wide to each side. Nothing was built, so the box test and `nav_eval` were not rerun.
What the recordings show instead: the robot passes the corner in its path by about 15-20 cm before turning into the room, then steers
back left to the path at step speed, which points it at the open door leaf.

**The same stop happens on the live estimate.** One walk through every room (`every_room`, seed 0, one run, 153 s): 8 legs arrive, then
'blocked' on the way into the attached toilet at (8.25, 5.63), the same place. Seed 0 completed all 11 legs in 4f. So this is a repeatable
regression for that doorway, not noise. Otherwise the walk was normal: max error 2.5 cm and 0.58 deg, no counted contact, no fall, longest
camera gap 0.19 s, never slowed.

### Camera-cut test

`tools/loc_eval.py rules --only camera`: the camera and its IMU die mid-walk, nothing else.

| where | runs | half speed after | commanded speed | stop after | sigma / true error at the stop |
|---|---|---|---|---|---|
| open floor (hall to kitchen) | 3 | 2.1-2.7 s | 0.4 -> 0.2 m/s | 10.1-10.7 s | 3.5-3.7 / 6.9-7.3 cm |
| just before the balcony sill | 3 | 2.2-2.9 s | stays 0.4 m/s near the sill, then 0.2 | 10.2-10.9 s | 2.9-3.1 / 2.9-5.8 cm |

- Up to 0.9 s of the delay is a map match of the last good frame still arriving (matches take 0.8 s).
- The true error is up to twice sigma at the stop, so the sigma rule alone would not have acted.
- **On floor steps the robot does not slow down** (up to about 3.4 s at 0.4 m/s while blind): below about 0.35 m/s the
  walking policy stalls on the edge (decisions 57, 108).
- The longest normal gap between camera results in these runs was 0.16 s, far from the 2 s limit.
- The 'uncertain' rule still works: with the leg sensors cut 1 s after the camera it stops at sigma 20.8 cm (`rule_uncertain.png`).

Plots: `docs/renders/changing_5a/rule_camera.png` (open floor) and `rule_camera_sill__r{0,1,2}.png`.

### Flight recorder

The robot was shoved sideways at 36 s of a live walk and fell. The file holds 30 s before the fall and 1 s after: both IMUs, the
encoders, 4 foot switches, 3 ToF sensors, 502 camera frames (left, right, depth), the estimate, the true pose, the commands,
the navigation state and the scene's joint state. It was read back with `sensors.replay`: every stream spans the window. Its one-line
summary (`.txt` beside it, and in the metadata):

> deliberate_fall: fell at 36.44 s, at (3.39, 6.30) heading 175 deg, nav walking/turn, cmd (0.00, 0.00, 0.00), tilt 49 deg;
> estimate off 97.9 cm, sigma 1.5 cm, camera age 0.0 s; last contact 36.28 s: base->world

A live recording is 200-400 MB, so many failures fill the disk quickly (`work/` is not committed). True-pose runs have no
sensors to record; theirs are under 2 MB. The recorder was also useful at once: it explained the two false stops above.

### Repeats and contact classes

- `nav_eval` and `loc_eval` run every case 3 times by default and report passes out of 3 per case (`cases_by_passes`, and a table
  of every case that failed a run).
- Contacts in the 122 true-pose runs: new obstacles 0, static house 16 runs, movable parts 6 runs. **door_04 was pushed 44 deg by
  an arm in a run that passes the old rule**, which allows arm contact in doorways. 5e and 5f address this.

### Not done here

- **The full `nav_eval` on the live estimate, 3 runs per case**, was not run: from 4f's timings it takes about 1 h 45 min or more. The
  figures above come from the true pose, one run per case.
- `main` was fast-forwarded locally to Phase 4's end but not pushed (decision 116).

## 5b: Narrower robot trial (gate approved by the owner 2026-12-27; decisions 124-131)

Two robots with the same body, sensors, code, scene, cases and seeds. **Current:** `policy_humanoid`, which swings its arms.
**Legs:** `policy_humanoid_legs`, unchanged, with the arms held tucked (`config/robot.yaml`, `legs_tucked`). The current robot was run again; no
old numbers are reused. "Current" is the robot that was the default until this gate; the owner then chose the legs robot. Picture: `docs/renders/changing_5b/robots.png`.

The legs policy will not walk or turn at the slowest commands the follower uses today, so it needs faster ones ("new settings", below).
Both robots were run with both settings, so that the effect of the settings is not credited to the robot.

| | current robot, today's settings | **legs robot, new settings** | current robot, new settings | legs robot, today's settings |
|---|---|---|---|---|
| width needed when walking, with sway | 0.649 m | **0.470 m** | as left | as left |
| width turning on the spot | 0.61 m | **0.45 m** | | |
| constant commands survived, of 315 | 190 | **288** | | |
| largest safe command box (vx, vy, wz) | 0.5, 0.25, 1.5 | **0.75, 0.25, 1.5** | | |
| slowest walk / reliable turn on the spot | 0.2 m/s / 0.8 rad/s | **0.3 m/s / 1.0 rad/s** | | |
| falls, 60 s random walk (10 seeds, 2 bodies) | 0 of 20 | **0 of 20** | | |
| largest tilt in those walks | 15.0 deg | **8.4 deg** | | |
| `nav_eval` runs that pass | 936/957 (97.8%) | **957/957 (100%)** | 913/957 (95.4%) | 151/319 (47.3%) |
| ... random pairs only | 885/900 | **900/900** | 862/900 | 139/300 |
| cases passing 3/3, 2/3, 1/3, 0/3 | 304, 11, 2, 2 | **319, 0, 0, 0** | 292, 16, 5, 6 | one run each |
| falls in `nav_eval` | 5 | **0** | 3 | 0 |
| runs touching a house door | 48 (5.0%) | **3 (0.3%)** | 108 (11.3%) | 0 |
| times a door moved more than 5 deg | 30 | **1** | 38 | 0 |
| furthest a door was pushed | 53 deg | **13 deg** | 70 deg | - |
| runs touching the fixed house | 116 (12.1%) | **10 (1.0%)** | 143 (14.9%) | 1 (0.3%) |
| seconds per metre, median | 4.11 | **3.84** | 3.10 | 7.53 |
| stall restarts per 100 m | 7.4 | **0.0** | 0.2 | 194.5 |

`nav_eval`: 300 random pairs plus 19 reachable named and doorway cases, 3 runs each (1 for the last column), and 3 unreachable goals, all
reported correctly by every robot. True pose, ToF stop off. The cases were drawn on the current robot's map, so both can reach all of them.

- **Case by case**, no case went worse for the legs robot than for the current one: 15 cases passed fewer runs with the current robot at today's settings
  and 0 with the legs robot (sign test p = 0.0001); for door contacts it is 19 against 0.
- **Falls of the current robot** are at three places only: `pair_114` (all 3 runs, turning at (4.13, 2.87)), `pair_096` and `pair_289`.
- **The legs robot is not faster in itself.** With equal settings the current robot is quicker (3.10 s/m against 3.84), but touches more.
- The contacts left for the legs robot are its upper arms and elbows, mostly on the fixed house.

### Against the spec's rule

| rule | met? |
|---|---|
| no more falls | yes: 0 against 5 in `nav_eval`, 0 against 0 in the random walks |
| at least the same `nav_eval` success | yes, **with the new settings only** |
| clearly fewer door contacts | yes: 3 runs against 48 |

### Doorways

Free space on each side when walking through the middle, sway included:

| | door_01 | door_02 | door_03 | door_04 | door_05 | door_06 | balcony |
|---|---|---|---|---|---|---|---|
| current robot | **-1.4 cm** | 2.6 | 4.8 | 2.5 | **-2.7 cm** | 0.4 | 31.8 |
| legs robot | 7.6 cm | 11.5 | 13.8 | 11.4 | 6.2 cm | 9.3 | 40.7 |

The floor area its centre can reach grows from 21.2 to 25.6 m². Goals only the legs robot can reach were not tested.

### Sill crossings

Both robots cross the real sills without falling. Straight crossings with an arm contact: current robot at the bath step and one of the balcony
crossings; legs robot at the bath step only (upper arm on door_01). Repeated crossings of the true sill: 6 of 6 for both. The old 40 mm
test box, higher than any sill here: 1 of 6 against 0 of 6. Both fall on the 54 and 80 mm platforms, which stay out of bounds.

### New settings

Slowest walk 0.3 m/s (was 0.2), turns on the spot 1.0-1.1 rad/s (was 0.7-0.8). **Tuning values**, chosen on a pilot of 25 other pairs (seed 77),
not on the cases above. At today's settings the legs robot simply stands still in many places: 168 of 319 runs end stuck or out of time.

### What the legs robot costs

- **It cannot walk slowly.** Phase 5 plans 0.25 m/s near new things (5e) and 0.15 m/s for tight doorways and for pushing a door. The legs robot stands still
  below 0.3 m/s. Those speeds would have to become about 0.3 m/s, with stopping distances to match, or be done another way.
- **The camera-loss and uncertainty rules' "half speed"** would be 0.3 instead of 0.2 m/s, because the rule never goes below the slowest walk.
- **The arms do nothing.** Opening doors by the handle (Phase 7) needs the arms while walking or standing; how this policy copes with that is unknown.
- **The tuck is wider than the spec asked.** Within the hips' width (±0.147 m) is impossible: the shoulders alone reach ±0.211 m. The arms add under 1 cm to that.

### Not tested here

- The full `nav_eval` on the live estimate; everything above uses the true pose. A first live check follows.

### After the switch: checks with the legs robot as the default

| check | result |
|---|---|
| 8 gate cases x 3 rerun with no options | 24 of 24 identical to the table's runs |
| the same with `ROBOT=humanoid` | 24 of 24 identical to the old robot's runs |
| box stop, true pose, 0.3 and 0.4 m/s | no touch in 24 of 24, closest gap 10 cm |
| box stop, live estimate, 0.3 and 0.4 m/s | no touch in 6 of 6, closest gap 7.7 cm |
| camera cut, live, 6 runs | 6 of 6 stop with 'degraded' after 10.1-10.9 s |
| walk through every room, live | **does not finish in 3 of 3 runs**: 'blocked' after 8, 8 and 5 of 11 legs |

- **Two room walks stop at the attached toilet**, at (8.33, 5.57) and (8.31, 5.54), as the old robot did in 5a (8.21, 5.75). It is the known false stop, left
  for 5e. Up to there: largest error 2.9 cm and 0.62 deg, no counted contact, no fall. The last 3 legs are untested live with this robot.
- **The third stops at another doorway: leaving the bathroom** (door_01), at (1.29, 6.41), heading 26 deg, still turning towards the door at 0.37 m/s. The door frame is
  ahead on that heading; nothing was touched and the estimate was 1.3 cm off. It looks like the same kind of false stop. The old robot passed here in its one run in 5a,
  so whether the new robot or its faster settings make this more likely is not known.
- The third walk is a rerun: its first attempt was lost when a worker process died (cause not found).
- **Stopping distance** (`tools/stop_bench.py`, 12 gait phases per speed): the sensor travels at most 11.2, 16.5 and 22.9 cm from 0.3, 0.35 and
  0.4 m/s, and the forearms reach 8.2 cm ahead of it. 5a's stop rule allows 14.1, 18.6 and 23.8 cm plus 8.3 cm, so its values were kept.
- After the camera is lost the robot slows from 0.4 to 0.3 m/s, not to half.

### How it was run

`tools/robot_trial.py` (width, envelope, random walk, sills), `tools/nav_eval.py --robot --cases --follower --start-jitter`, `tools/robot_compare.py`.
True-pose runs repeat exactly, so the second and third runs start up to 1 cm and 2 deg off, by the same amount for both robots. The 6 unit test files and the parity check (1000 ticks,
difference 0, both policies) pass.

## 5c: Door state tracking (gate approved by the owner 2026-12-28; decisions 132-138)

The robot now estimates every door's angle from its own sensors, and the navigation map draws the doors from that estimate. The simulator's angles are used for
scoring only. Code: `perception/doors.py`; evaluation: `tools/door_eval.py`; tests: `tests/test_doors.py`, `tests/test_perception_no_truth.py`.

### Final live test

15 walks (5 routes, seeds 0-2, not used for tuning), `legs_tucked`, estimated pose, ToF stop on. Every house door at a random angle, about 30% of the tracked
cupboard doors too; the robot starts out believing the house model's angles. Target: 5 deg, slider 3 cm. "In view" = at least 1500 pixels of the
leaf truly visible outside the left strip where stereo has no depth; for the slider, at least 3 of 10 points on its free edge visible to a ToF sensor.

| door | in-view frames | median error | 95% | max | frames within target | views ending within target |
|---|---|---|---|---|---|---|
| door_01 | 379 | 0.8 deg | 6.7 deg | 43.5 deg | 93% | 33 of 33 |
| door_02 | 283 | 0.3 deg | 29.2 deg | 50.2 deg | 93% | 23 of 25 |
| door_03 | 345 | 1.4 deg | 34.2 deg | 67.5 deg | 86% | 24 of 28 |
| door_04 | 573 | 0.7 deg | 38.6 deg | 59.7 deg | 86% | 52 of 63 |
| door_05 | 86 | 0.2 deg | 0.9 deg | 29.5 deg | 97% | 9 of 9 |
| door_06 | 122 | 0.4 deg | 1.7 deg | 65.5 deg | 99% | 13 of 13 |
| balcony slider | 133 | 0.8 cm | 1.5 cm | 7.9 cm | 98% | 13 of 13 |
| **all hinged house doors** | 1788 | 0.7 deg | 29.2 deg | 67.5 deg | **90%** | 154 of 171 |
| cupboard doors | 1436 | 0.0 deg | 22.8 deg | 94.3 deg | 88% | 164 of 194 |

The large values are mostly doors still at their old value, not yet measured. Of the values the layer did publish for house doors, 94% were within target;
94% of the errors were within 2 of the stated sigma (cupboards: 88% and 88%).

**How soon.** Only views that began with a wrong value count here (the others were good from the start):

| | such views | became good | time, median / 90% / longest | of the views lasting 1 s or more |
|---|---|---|---|---|
| hinged house doors | 46 | 29 | 0.4 / 1.0 / 2.0 s | 24 of 29 |
| balcony slider | 2 | 2 | 0.2 s | 2 of 2 |
| cupboard doors | 41 | 11 | 0.2 / 0.8 / 1.6 s | 7 of 17 |

The times are of the views that became good. The slider's start-up figure rests on two views.

**By distance** (robot to hinge): within 5 deg in 94% of frames below 1.5 m, 95% at 1.5-2.5 m, 77% at 2.5-3.5 m, 44% beyond (25 frames).

**What it did for navigation.** 13 goals were reported unreachable, and all 13 were: with the true angles there is no path either. 5 legs ended in a false 'blocked'
(below) and 24 arrived. No falls. The estimated pose was at most 2.5 cm off.

### Where it fails

- **Glimpses.** 17 of the 46 views never became good, 12 of them shorter than 1 s. The camera has to rest on a door for about half a second.
- **door_04 from the living room**, 2.5-4 m away, often a sliver: 11 of its 16 wrong starts were not corrected in that view.
- **Doors nearly closed** (8-14 deg) seen from 2.5 m or more can be 6-9 deg off: stereo reads up to 4 cm short there, not equally on every door.
- **Cupboard doors**, narrow and among neighbours, stay wrong for longer: 30 of 194 views never good. A closed one wrongly believed open is the slowest to be corrected.
- **The left 128 columns of the image have no stereo depth.** A door seen only there is not seen.
- **Glass is a simulator assumption.** The slider's result needs the ToF sensors to see its glass. The simulated ones do; the real sensor was not tested.

### False stops and contacts in the live walks

- 'blocked' 5 times with a path open under the true angles: attached toilet twice (8.24, 5.71) and (8.24, 5.47), and bathroom doorway twice in one walk
  (1.31, 6.42) and (1.52, 6.44), all known and left for 5e; and **once at a new place, on the way to the balcony** (3.82, 2.37), slider half
  open, ToF reading 0.42 m. That one's cause was not looked into.
- Contacts in 3 walks: door_01 brushed by an upper arm in two (moved 10 and 9.5 deg), and the fixed house touched in two (upper arm, ankle, hip, base).

### The recordings hold almost no door movement

In the five walks of `logs/walks` the doors hardly vary: door_01 88-90 deg, door_02 84, door_03 84-85, door_04 70 (knocked to 45-67 late in three of them), door_05
74, door_06 84, slider fully open throughout; the spin recording has no door angles. Those are also the values the robot starts with, so a good score there proves
little. They were used in two ways: with the normal start (does it leave right values alone?) and with every belief started at the wrong end.

| recordings, final settings | hinged frames within 5 deg | views ending within | slider | cupboards |
|---|---|---|---|---|
| normal start | 99% | 94 of 94 | 100% | 100% |
| started wrong | 91% | see note | 99% | 63% |

Note: 35 of the 94 views started wrong were never good, most of them glimpses of door_04. **Proposed new recordings:** the same routes with `legs_tucked`, doors
at random angles, a pause of 1-2 s facing each door, and one door moved while out of view. Until then, live development walks (seeds 100-102) stood in for them.

### Tuned values, and what they were tuned on

Never on seeds 0-2. "Dev" = live walks with seeds 100-102, "synth" = posed views with seeds 900-902, "rec" = the recordings.

| value | setting | tuned on |
|---|---|---|
| stereo noise and shared error (`sigma_z2` 0.010, `bias0` 0.015, `bias_z2` 0.008) | m at 1 m | synth 900, 901, rec |
| stereo reads short, `z_short` | 0.003 x distance^2 | dev, rec, synth 902 |
| largest angle error allowed for a frame to publish, `max_bias_rad` | 0.16 rad | dev, rec, synth 902 |
| weight of a frame from an unmoved camera, `stale_weight` / `fresh_m` | 0.3 / 0.5 m | dev, rec, synth 902 (`fresh_m` not varied) |
| confidence to publish, `conf_min` / once the old value is ruled out, `conf_left` | 0.8 / 0.6 | dev, rec, synth 902 (`conf_min` not varied there) |
| leaf pixels needed, `min_support` | 300 | rec; 1000 tried on dev, no better |
| house within this many sigma explains a point, `explain_sig` | 2 | rec, dev, synth 902 |
| ToF noise and weight | `DoorParams` | synth 900-902 |

The final live run was started twice. The first was stopped part-way because the recordings showed a bug (decision 137); its door results were not looked at.

### Regression

- 22 named and doorway cases on the true pose: identical, case by case, to the committed code before 5c, all pass. With a case list drawn for the new robot, `door_dining_table_west`
  fails with a 3-tick contact, and does so without 5c too.
- These 22 runs pass like 5b's table but do not repeat its numbers to the digit; the committed code differs from that table in the same way. Cause not looked into.
- All 8 test files pass. The viewer's server runs 6 s headless on the estimate; the viewer itself was not opened in a browser.
- Cost: 0.12 s of computing per simulated second.
- The full `nav_eval` on the estimate was not run. Its `closed_door_*` cases expect a refusal within 2 s without moving, which no longer fits: the robot must first see the door.

## 5d: Live obstacle map and changes layer (gate approved by the owner 2026-12-28; decisions 139-146)

The robot now marks what stands in the flat but is not in the house model, from its own sensors at its own estimated position. **Nothing plans around these marks
yet: that is 5e.** Code: `perception/obstacles.py`; evaluation: `tools/obstacle_eval.py`; tests: `tests/test_obstacles.py`, `web/tests/obstacles.mjs`.

### Detection rate by size and room

Cubes at random free places (seed 0, not used for tuning), 5 per size and room, real stereo rendering, position error 1 cm and 0.3 deg (1 sigma). The robot is moved
towards the cube without physics, from up to 2.6 m to about 0.9 m, stands, then the cube is taken away. Detected = a cell on the live map within 10 cm of the cube.

| room | 10 cm | 15 cm | 20 cm | 40 cm |
|---|---|---|---|---|
| attached_toilet | 3/3 | 5/5 | 4/4 | 5/5 |
| balcony | 5/5 | 4/4 | 5/5 | 3/3 |
| guest_bedroom | 4/4 | 4/4 | 5/5 | 5/5 |
| hall | 5/5 | 5/5 | 5/5 | 5/5 |
| kids_room | 5/5 | 5/5 | 5/5 | 1/1 |
| kitchen | 2/2 | 3/3 | 4/4 | 3/3 |
| living | 5/5 | 4/4 | 5/5 | 5/5 |
| master_bedroom | 5/5 | 5/5 | 5/5 | 5/5 |
| open_bathroom | 4/4 | 4/4 | 2/2 | 3/3 |
| **detected** | 38/38 | 39/39 | 40/40 | 35/35 |
| **became a change** | 37/38 | 39/39 | 40/40 | 35/35 |
| **gone after removal** | 37/38 | 38/39 | 38/40 | 31/35 |
| **first on the map at, median m** | 1.46 | 1.39 | 1.61 | 2.08 |
| **s after coming into view, median / 90%** | 0.2 / 1.0 | 0.2 / 0.8 | 0.2 / 1.0 | 0.2 / 0.8 |
| **false cells elsewhere, mean of the worst frame** | 1.4 | 2.4 | 2.0 | 6.1 |

- 174 cubes were placed (two rooms had too little room for all five 40 cm cubes); the 22 never showing 150 pixels in the usable part of the picture (within 3 m, right of the strip without stereo) are not
  in the table. The robot does not see those.
- The one 10 cm cube without a remembered change was on the live map, but did not become a change before it was taken away.
- After removal, 8 of 152 left cells behind. On the development boxes the leftovers were nearly all hidden behind something or without depth, and a change may
  only go when it is looked at again. Not checked one by one for these 8.
- Limits of the test: all cubes have the same plain brown surface, and there is no walking sway. Thin, shiny, glass or black things were not tested.

### Phantoms in the unchanged house

Ten recorded walks replayed with the estimator's own pose; nothing had been added. The first five are the walks the spec names. **They were also used for tuning; the five new
door walks (`dr_`) were not.** Blocking = the robot walked over the cell while it stood on the map. The stricter column also counts cells that were gone up to 5 s before the
robot got there: they stop nothing, but in 5e they could cause a detour.

| walk | frames | false cells, mean per frame | worst frame | **blocking cells** | on the way up to 5 s before | false changes at the end |
|---|---|---|---|---|---|---|
| doorways | 924 | 4.3 | 65 | 0 | 0 | 1 |
| dr_doorways | 1058 | 1.5 | 26 | 0 | 0 | 0 |
| dr_fast_loop | 1037 | 1.3 | 18 | 0 | 3 | 0 |
| dr_plain_walls | 719 | 3.3 | 38 | 0 | 0 | 0 |
| dr_slow_loop | 1149 | 2.0 | 26 | 0 | 0 | 0 |
| dr_spin | 704 | 8.8 | 96 | 0 | 0 | 0 |
| fast_loop | 1018 | 2.0 | 31 | 0 | 2 | 0 |
| plain_walls | 598 | 0.6 | 13 | 0 | 0 | 0 |
| slow_loop | 1062 | 2.9 | 69 | 0 | 2 | 1 |
| spin | 718 | 0.6 | 7 | 0 | 0 | 0 |

- **No false cell blocked a path on any walk.** One cell is 2.5 x 2.5 cm.
- Two of the ten walks ended with one false change: `doorways` at the master bedroom window (8.86, 2.29), 10 cells; `slow_loop` in the attached toilet (9.32, 6.68), 2 cells.
- Most false cells sit at the bedroom window: stereo gives loose streaks on dark glass. `dr_spin` has its worst frame (96 cells) while turning at 1 rad/s in the living room; cause not looked into.
- True leaves of doors the door layer had not caught up with are left out of these counts (at most 1.2 cells per frame).

### Live check in the viewer

One walk on the estimated pose with three added cubes (10, 20, 40 cm) in the hall, there and back: all three became changes, none elsewhere, and they stayed on the map from the living
room. Heights read 13, 23 and 43 cm, 3 cm too high. Pictures in `docs/renders/changing_5d/`: `live.png` (orange: live cells), `changes_1..3.png` (magenta: changes, with number, height and
time first seen), `end.png` (remembered from the living room).

### The new recordings, and the 5c door layer on them

`logs/walks_doors` (not committed): the five routes with `legs_tucked`, random door angles, a 1.5 s stop facing doors, one door moved out of sight. All legs arrived, no falls; the replayed
position was at most 3.2 cm and 0.35 deg off. `dr_spin` has **no moved door**: from the living room the robot faces only the slider. The first version of the two loops was recorded again,
because the door that moved was never passed a second time. Nothing in 5c was changed or tuned on these walks. Scored by `tools/door_stops.py`:

| | result |
|---|---|
| hinged doors, angle within 5 deg after a stop with the door really in view | 37 of 38 |
| slider, within 3 cm after a stop with its edge in view | 8 of 8 |
| door moved out of sight | noticed in 4 of 4 walks, right 0.0, 0.2, 0.4 and 3.2 s after it came into view |

The miss is door_03 in `dr_slow_loop`, 7.1 deg off. Over every frame in view, stops or not, hinged house doors were within 5 deg in 87% (5c live test: 90%); door_04 is the weak one with 74%, mostly glimpses
from the living room, as in 5c.

### Tuned values, and what they were tuned on

"Dev walks" = recordings slow_loop, fast_loop, spin, doorways and the 5c live walks with seeds 101-102; "dev boxes" = seed 900.

| value | setting | tuned on |
|---|---|---|
| depth must fill the neighbourhood (`fill_min`), and agree with its median (`rough_sig`) | 95%, 1 sigma | dev walks |
| the house explains a point within (`explain_sig`), floor (`floor_sig`) | 2 sigma, 1 sigma | dev walks, dev boxes |
| looked through: farther by `free_m` + `free_sig` | 2 cm + 1.5 sigma | dev boxes |
| hit / miss / occupied log-odds, `min_points`, `change_frames`, `change_cells`, `tof_max` | `ObstacleParams` | set by hand, not varied systematically |
| range noise and short reading | taken from 5c | - |

### Regression and cost

- All 9 test files pass. The 22 named and doorway cases on the true pose are identical, case by case, to 5c, all pass. The server runs headless on the estimate, and the viewer check above passes in a real browser.
- 10-20 ms of computing per depth frame, 5 frames a second. The camera now takes projector-on frames 5 times a second all the time, before only when a door was in view.

## 5e: Planning with changes, door rules and recovery (gate approved by the owner 2026-12-29; decisions 147-157)

The robot now plans around new things, slows down near them, and works through a recovery ladder when its way is not free. Code: `nav/recovery.py` (new), `nav/navigator.py`,
`nav/navmap.py`, `nav/costmap.py`, `perception/obstacles.py`, `sim/supervisor.py`. Videos: `tools/recovery_demo.py`. Tests: `tests/test_recovery.py`, `web/tests/blocked.mjs`.

All live runs below use the estimated position. True positions are used for scoring only.

### Recordings (`docs/renders/changing_5e/`)

Left: the robot. Right: its own map (orange: new marks, magenta: remembered changes, blue: route, red ring: what blocks it).

| video | what happens | result |
|---|---|---|
| `step1_replan.mp4` | a 30 cm box appears 1.5 m ahead | goes round it without stopping, no contact |
| `step2_back_up_look_around.mp4` | the same box, 0.75 m ahead | stops, backs up, looks around, goes round it, no contact |
| `step3_other_route.mp4` | a post that the camera map does not get (map switched off for this run) | the safety stop halts it twice, then it takes another route, no contact |
| `step4_push_closed_door.mp4` | closed door_03, swinging away | pushed from 1 to 82 deg, walks through; no house contact, no fall |
| `step4_push_half_open_door.mp4` | door_03 at 34 deg | pushed to 71 deg, walks through |
| `blocked_door_swings_toward.mp4` | closed door_03 from the other side | "blocked: door_03 closed" after 8.8 s, no contact |
| `blocked_box_in_doorway.mp4` | a 40 cm box fills the only doorway | "blocked: object #1" after 9.6 s; box taken away by script; goes on 10.4 s later |
| `blocked_box_beside_table.mp4` | a box in the gap beside the dining table | blocked after 9.5 s; goes on 1.9 s after the box is gone |
| **`viewer_blocked_box.mp4`** | the same doorway, filmed in the viewer; the box is taken away with the viewer's own **Remove box** button | goes on 5.8 s later and arrives; about 2.5 times the robot's speed |
| `toilet_doorway.mp4` | the attached toilet's doorway | see below |

The button in the viewer film was pressed by a test script in a real browser, not by a person.

### The doorways with false "blocked" stops

| doorway | arrived | notes |
|---|---|---|
| balcony, slider half open, and back | 4 of 4 (3 seeds) | no stop |
| bathroom and back | 4 of 4 (3 seeds), one more with an earlier version | in the runs that stopped, it recovered by itself |
| attached toilet and back, new seeds 13-15 | 3 of 3 | each stops once or twice, then goes on. Seeds 10-12 were used to fix it |

In seed 13 the arm touched the toilet's door frame for 10 ticks (0.4 s); inside a doorway the scoring allows that. In the toilet the robot counts as arrived when it is stopped within 15 cm of the goal,
because the toilet bowl and the open door stand just behind it.

### Closed doors (`nav_eval`, on the estimate)

| case | result |
|---|---|
| closed door_03, robot must push it | 4 of 4 arrived, 2-6 cm from the goal, no house contact |
| closed door_06 (toilet), robot must push it | 4 of 4 arrived, 5-8 cm from the goal, no house contact |
| closed door_03 swinging toward the robot | 2 of 2 "blocked: door_03 closed", after 8.8 and 9.0 s |
| closed door_06 swinging toward the robot | 2 of 2 "blocked: door_06 closed"; the second 10.3 s after setting off |

The toilet door needed work first: of the six runs before the final code, three failed (pushed past the goal; brushed the wall with an arm for one tick; gave up without pushing).
The eight pushes above use the final code and new sensor noise. Of the two "toward the robot" runs per door, the second is on the final code.

### Full `nav_eval` on the estimate (final code, one run per case, sensor noise seed 20)

Seed 20 was not used for tuning. The house is unchanged in these runs, apart from the four closed-door cases: they check that 5e did not spoil ordinary walking, not how it copes with new things.

| part | passed |
|---|---|
| doorways, both ways | 8 of 8 |
| closed doors (2 pushed, 2 reported as blocked) | 4 of 4 |
| room to room, and other named cases | 10 of 11 |
| random pairs (one has no route, and was reported so) | 98 of 100 |
| **all** | **120 of 123 (97.6%)** |

676 m walked, no fall, no "stuck", no time-out. Phase 4, with another robot and before the closed-door cases counted as reachable: 96-98 of 100 random pairs per seed.
The estimate's error is 1.1 cm RMSE and at most 5.6 cm (`pair_094`, the only run above 5 cm), heading at most 0.95 deg. The `kids_room_entry` doorway has no usable point on both sides and is skipped, as before.

The three failures:

- **`room_bath_to_toilet`: the right foot touched the wall for 3 ticks (0.12 s) in the toilet doorway, and the forearm brushed the frame.** The safety stop had halted the robot, it turned to its way and
  replanned (5e's recovery), and touched while setting off with a turn, near (8.39, 5.94). The estimate was within 2 cm. It then arrived, 14 cm from the goal. **This is a fault of 5e**: the room asked for to turn (0.23 m) is tight there.
- **`pair_013` and `pair_081`: false "lost" stops on the balcony**, 46 and 27 cm from the goal, at (4.76, 0.93) and (4.86, 0.89), 10 cm apart. The estimate was 1.3 and 1.1 cm off and there was no contact.
  The same alarm is known from Phase 4 (decision 114), and 5e does not change the rule. Two stops at one spot point to a weakness there, not chance. 12 of the 14 walks with a goal on the balcony arrived. Cause not examined further.

Neither fault was fixed: that would have meant tuning on a test seed.

The recovery ladder also ran in 7 walks with nothing new in the way (5 random pairs, the dining table, the toilet). All 7 arrived, one with the contact above, but it costs time, up to about 17 s in the worst case (`pair_074`).

One worker process died during the test (cause not found; memory was short). Its run was repeated and passed.

### False marks

A mark must stand for 1 s, with 4 marked cells together, before a route is planned round it. Until then it only slows or stops the robot. Cells the planner would have gone round, on the five door walks
(never used for tuning), and how many of those were on the robot's way within 5 s:

| walk | without the rule | with it |
|---|---|---|
| dr_slow_loop | 126, 0 on the way | 35, 0 |
| dr_fast_loop | 76, 3 on the way | 13, 0 |
| dr_doorways | 90, 0 | 31, 0 |
| dr_plain_walls | 90, 0 | 48, 0 |
| dr_spin | 281, 0 | 47, 0 |

### Faults found by the live runs, and fixed

- A removed box stayed on the map: a wall corner hid part of where it had stood. Now the hidden rest goes once more than half has been seen to be gone.
- A half-open door was first marked as a new thing, and stayed marked after the door layer had recognised it, so the robot said "blocked" instead of pushing.
- After a turn that went too far the robot faced a door frame and would not set off. It now turns to its way first.
- It forgot what only the forward range sensor had seen and walked at it again.
- It pushed past a goal just behind the door.
- `nav_eval` measured the final error to the stand in front of a pushed door instead of the goal. It now also fails a run that says "arrived" more than 0.5 m from the goal.

### Limits

- **The forward safety stop does not protect against low things.** The sensor sits at 0.62 m and looks at most 37 deg down, so close up it looks over anything lower than about 35 cm. With the camera map switched off, the robot
  walked into a 30 cm box. Low things depend on the camera map alone (5d: every visible cube from 10 cm was detected; glass, black and thin things are untested).
- Walking speed near new things and in tight doorways is about 0.25 m/s real (command 0.3), and pushing is 0.35 m/s, not the spec's 0.15: this policy cannot walk slower (decision 147).
- The forearms and feet push the door, not the torso. The doors in the simulation are light and have no latch. **A real latched door will not open this way.**
- When blocked, the robot needs 2 to 10 s to notice that the way is free, because it may have to look again.
- Turning after a stop in the toilet doorway can touch the wall (1 run of the full test, above).
- False "lost" stops on the balcony (2 of 14 walks there).
- One robot, one house. Few repeats per case; the full test ran each case once, and live runs do not repeat exactly. The large scenario test is 5f.
- `door_dining_table_west` still fails on the true pose with a 1-tick contact, as it did before 5e. It passed on the estimate in the full test.

### Tuned values, and what they were tuned on

| value | setting | tuned on |
|---|---|---|
| speeds: near 0.3, push 0.35, back 0.35, rolling start 0.4 m/s for 0.8 s | `config/robot.yaml` | own benches on the true pose: open floor, 6 doors |
| mark counts for planning (`solid_s`, `solid_cells`) | 1 s, 4 cells | walks slow_loop, fast_loop, doorways, spin; checked on dev boxes seed 900 |
| object is gone (`gone_share`, `rest_s`) | half, 2 s | live run blocked_box, seed 0 |
| room to turn on the spot (`turn_front_m`) | 0.23 m | measured turning circle and creep; live toilet seed 10 |
| turn to the way first (`face_tol`), arrived when stopped (`near_goal`) | 20 deg, 15 cm | live toilet, seeds 10 and 12 |
| room round something only felt (`felt_r`) | 0.60 m | live run other_route, seed 0; checked on the same run only |
| the other numbers in `RecoveryParams` | - | the spec, or set by hand and not varied |

### Regression and cost

- All 10 test files pass. `tests/test_perception_no_truth.py` now also checks that `nav/` has no simulator access and no room names.
- 23 runs of the named and doorway cases on the true pose: 22 pass, `door_dining_table_west` fails as before. They were run before the last changes to the recovery and the obstacle layer, which true-pose runs do not use.
- The recordings were made during the last fixes. The later changes concern the end of a push, turning before it, and the wording for a door; the closed-door runs above have them.
- The full `nav_eval` on the estimate was run once per case, not three times: three would take about 12 hours on this PC. Output: `work/changing_5e/full/` (not in git).

## 5f part 1: two faults, the scenario generator and a pilot (2026-12-29; decisions 158-164; approved)

Code: `tools/scenario_world.py` (test world), `tools/scenarios.py` (generator), `tools/scenario_eval.py` (runs, scoring, tables). All runs below are on development seeds; no final seed was used.
All live runs use the estimated position; true states only make and score the cases. Output: `work/changing_5f/` (not in git).

### The two faults from 5e

| fault | cause | fix | check on new seeds |
|---|---|---|---|
| foot on the wall when setting off in the toilet doorway | the new route began with a 9 cm sidestep; the push-off steered by a point 0.2 m ahead and swung the robot round | straight first 0.35 m, and at least 0.35 m look-ahead during the push-off | bench on the true pose: 0 of 89 starts touch (seeds 34, 35; old code 9 of 45 on seed 34); all doorways 0 of 43 (seed 36). Live: no wall contact in 10 runs (noise 32, 33) |
| false "lost" near (4.8, 0.9) | the camera looks out through the glass railing; stereo makes up depths for the open air, the match fails and counts as evidence | points at or behind the house's fixed glass are left out | live: 8 of 8 walks to the balcony arrive, none lost (noise 32). Teleport test: 12 of 12 lost robots found, 6 of 6 controls fine (seeds 30-32) |

- 3 of the first 4 live toilet runs ended "blocked", 4, 15 and 23 cm from the goal. The test case had been given a goal heading that the original does not have, and there is no room to turn there. With the original goal: 6 of 6.
- A lost robot was noticed after 3 to 13 s. The slowest case takes 13 s without the fix too.
- Not repeated: the recorded-walk match test (it builds its own matcher, without glass) and the named and doorway cases on the true pose.

### Moving furniture

In the scene no chair, stool or table can be moved: they are part of one house mesh. The test copy frees 7 pieces: an office chair, 4 dining chairs, a small table and a bench. With all at home it is the same
house: 0 of 70,666 map cells and 0 step-zone cells differ, and 2 depth pixels in 6 views.

### Pilot (scenario seed 30, noise seed 30, one run per case)

| scenario | passed | falls | touched new things | replans | pushes ok / tried | s to "blocked", median (max) | s per metre (x unchanged) | min per run, one of two workers |
|---|---|---|---|---|---|---|---|---|
| moved furniture | 5/5 | 0 | 0 | 5 | - | - | 4.20 (1.05) | 4.5 |
| floor objects | 5/5 | 0 | 0 | 15 | - | - | 4.80 (1.20) | 4.6 |
| doors at any angle | **4/5** | **1** | 0 | 6 | 1/1 | 8.4 (9.3) | 5.45 (1.36) | 3.0 |
| mid-walk box | 5/5 | 0 | 0 | 13 | - | - | 4.77 (1.19) | 4.0 |
| mid-walk door | 5/5 | 0 | 0 | 13 | 3/3 | 7.2 (7.2) | 5.46 (1.37) | 6.7 |
| fully blocked | 5/5 | 0 | 0 | 11 | - | 9.0 (9.6) | - | 6.8 |
| unchanged house | 5/5 | 0 | 0 | 0 | - | - | 3.99 (1.00) | 2.6 |
| **all seven** | **34/35** | **1** | **0** | | | | | **4.6** |

No house contact, and no door moved more than 5 deg without a push. No phantom stops; two runs stopped once at a real wall. One mid-walk box case was too tight under decision 162 (it passed); its replacement passed too (noise 35).

**Extra set, low, dark and thin things (not in the spec): 10 of 10**, none touched (seed 30 noise 30, seed 31 noise 36). They are 3 to 60 cm wide and 10 to 34 cm tall. Only one low dark box was among them.

**Chains of 5 tasks** (final generator, noise seed 35): 2 of 2 arrived at all 5 goals, no contact, no fall. The changes layer kept 24 of 25 things it should have, cleared 14 of 14 that were gone, no false cells. One chain fails for the one lost thing.

### Every failure

| run | what happened | kind | done |
|---|---|---|---|
| doors_s30_000 (pilot) | fell on the balcony sill (26 mm): came round a tight corner 19 cm off its path, crossed at about 45 deg and slowed to turn with its feet on the sill. 4 of 4 passed when repeated (noise 34) | robot | listed |
| chain seed 30 (pilot) | crossed the sill straight, came off it at about 0.7 m/s instead of 0.4, could not stop before a 15 cm box behind it, fell over it | robot | listed |
| mid_door_s30_002 (repeat, noise 34; passed in the pilot) | took the open toilet door (84 deg) for one at 45 deg, "pushed" it, ended 15 cm from a wall with no room to turn or back up: "blocked" | robot | listed |
| chain seed 30 (final generator) | forgot a 20 cm box that was still there. It stood 15 cm from a chair that was taken away; probably both had been remembered as one object. Not proven: the run arrived, so there is no recording | robot, probably | listed |
| chain seed 30 (second generator version, noise 34) | "blocked" at a gap that was only free with every place known exactly | generator | fixed (162) |
| chain, first version | a moved chair stood behind a wall, where the robot could never see it | generator | fixed (162) |
| three stops at real walls | counted as phantom | scoring | fixed (163) |
| one "blocked" stop with the box 1.2 m away | counted as phantom, although the way was truly closed | scoring | fixed (163) |

**The sill is the main risk.** 2 falls in 39 crossings in all 5f runs so far. In 5e there were none in 19 walks to or from the balcony. Falls there were known before (decision 55).

### Limits

- Few cases: 5 per scenario. 34 of 35 is still consistent with a true rate anywhere between 85 and 99.9%.
- The place a moved chair has left stays closed for the robot, because its house model still has the chair there.
- A flight recording is kept only for a run that did not arrive, fell or touched something.

### Tuned values

| value | setting | tuned on | checked on |
|---|---|---|---|
| `join_m` | 0.35 m | start bench seeds 31, 32 | seeds 34, 35, 36 |
| `look_launch` | 0.35 m | start bench seed 31 | seeds 34, 35, 36 |
| `glass_min_points` | 1500 | recordings of pair_013, pair_081, noise 20 | teleport test seeds 30-32, live noise 32 |
| `glass_m` | 0.10 m | set by hand | - |

### Cost

With two workers one run takes 2.3 min of clock time, averaged over the seven scenarios (4.6 min per worker). Two workers need about 5.2 GB of free memory; with one it is about 4 min per run.
A chain takes about 23 min on one worker. All 10 test files pass, with new tests for both fixes.

## 5f: the falls at the balcony sill (2026-12-29; decisions 165-169; approved)

**Cause.** The sill is 26 mm high. A tight bend led straight onto it, so the robot crossed it 35 to 50 deg off square, often still turning. On an open floor with the same sill it fell in 0 of 300
crossings within 20 deg of square, but in 7 of 120 at 45 deg and 16 of 120 at 60 deg. Just after any step it also rolls on for 35 to 45 cm, whatever it is told.

**Fix.** The route crosses each floor step on one straight, square piece. The robot turns on the spot at its start, walks it without turning, and slows down straight ahead before it turns again.
It works from the map's step edges only: no room names, no coordinates.

### Bench: real planner and follower, true position, no sensors

"Unseen" = the seed was not looked at before that version ran. Rule off = the code of part 1.

| situation | rule off: falls | rule on: falls | seeds |
|---|---|---|---|
| ordinary routes over the sill, seeds used for tuning | 6 of 180 | 0 of 180 | 38 |
| ordinary routes, unseen, earlier versions of the rule | 4 of 300 (seed 42 only) | 1 of 777 | 42, 43, 44 |
| ordinary routes, unseen, last versions | not run | **0 of 360** | 45 (final code), 46 (before the last fix) |
| start beside the sill, unseen, final code | 1 of 100 | 0 of 100 | 44 |
| into and out of bathroom and toilet (raised floors), unseen | 1 of 240 | 0 of 240 | 44, 45 |
| **a 20 cm box 0.55 to 1.05 m from the sill, unseen** | **2 of 180** | **2 of 180** | 45, 46 |

- With the box, the robot touched it in 8 of 180 runs with the rule and 11 of 180 without. That difference may be chance. On the seed used for tuning (44) it looked much better: 0 falls and 1 touch against 3 and 6. **That gain did not hold up on new seeds.**
- Without the margin and the pause the rule did worse there: 3 falls and 12 touches in 180.
- House contacts in bathroom and toilet: 1 run of 240 with the rule, 3 of 240 without. So the rule does not explain the elbow that brushed the bathroom wall in one earlier live run; its cause is not known.
- The benches have no safety stop and no recovery.

### Live, estimated position

12 of 12 runs passed, no falls (final code, noise seed 39, 3 runs per case).

| case | before (earlier version of the rule, noise 37, 38) | final code |
|---|---|---|
| the pilot case that fell | 4 of 4 | 3 of 3 |
| 15 cm box behind the sill, going out | 0 of 4 | 3 of 3 |
| the same box, coming back in | 1 of 2 | 3 of 3 |
| door moved in mid-walk, goal in the bathroom | 1 of 2 | 3 of 3 |

- Coming back in, the shoulder brushed the slider frame in all 3 runs (6 to 7 physics steps, allowed in doorways). In one of them the hip touched it for a single physics step, which the scoring does not count.
- One of these runs (door moved in mid-walk) made one phantom stop near the bathroom door, 0.87 m from what was ahead; it went on by itself.
- These cases were known while the rule was made, so they show that it works live, not how often.
- Ordinary routes to the balcony (`pair_013`, `pair_081`, moved furniture) passed 6 of 6 with the earlier version. They were not repeated.
- The PC went to sleep for 38 minutes during these runs. The run went on by itself afterwards. For long runs, sleep must be switched off.

### Tuned values

| value | setting | tuned on | checked on |
|---|---|---|---|
| run-in and landing | 45 and 50 cm, shorter where it is tight (down to 30 and 30) | bench seed 38 | 42-46 |
| lean allowed in tight openings | up to 15 deg | bench seed 38 | 42-46 |
| free room behind the landing | 45 cm long, 35 cm to each side, else 25 | box bench seeds 41, 44 | 45, 46 |
| pause before turning (`line_settle`) | 0.6 s | box bench seed 44 | 45, 46 |
| start counts as "at the step" | within 45 cm of the edge and 68 cm of the crossing | start bench seeds 40, 46 | 44 |
| other `line_*` values | see `FollowerParams` | set by hand | - |

### Limits

- A thing close behind the sill can still be touched, or make the robot fall.
- A few bench runs got stuck against a door post after starting very close to the sill. Live, the recovery is there to back out; that was not tested for this case.
- The rule costs 1 to 2 s per crossing.
- All 11 test files pass, with a new one for this rule (`tests/test_steps.py`). The named and doorway cases on the true position were run with an earlier version of the rule only: 131 of 136 finished runs passed, no falls.

### Final test: not run (decision 169)

The owner decided against the long final test and will test by hand instead. The success rates per scenario and "zero falls" are therefore not proven; the pilot had only 5 cases per scenario.

### Recording of a task chain (`docs/renders/changing_5f/task_chain.mp4`, `tools/chain_demo.py`)

Four tasks in one run, 2 min 22 s, at the robot's own speed, on the estimated position (noise seed 30). Left: the robot. Right: its own map (magenta: remembered changes, orange: new marks, blue: route).
The robot starts each task by itself. Between tasks a script moves things, and the robot is not told.

| task | what has changed | result |
|---|---|---|
| living room to kitchen | a dining chair moved, a 30 cm box on the way | goes round both, 42 s |
| kitchen to hall | the box moved | goes round it, 29 s |
| hall to guest bedroom | the box gone, the door half open (34 deg) | backs up, looks around, pushes the door open and goes through, 24 s |
| guest bedroom to living room | a new 25 cm box behind the door | stops once at the door, replans, goes round the box, 45 s |

First attempt, one run; the places were chosen by hand so that a way exists. No fall and no box or chair touched. The changes layer had every change right at the end of each task.
In the bedroom doorway its shoulders brushed the frame and the door, which the scoring allows there. On the way out it was held up by that once ("no progress") and freed itself.

## The half-open toilet door (2026-12-30; decisions 170-173)

The robot pushed the half-open toilet door open, went in, and then said "blocked" on the way out although the door stood at 84 deg. Three causes:

| cause | fix |
|---|---|
| The door was no longer followed once the push ended. The leaf swung on (believed 65 deg, true 84), so the robot kept clear of a leaf that was not there and took the real one for a new object | followed until the robot has left the door |
| With the right angle: 0.18 m to the wall ahead, too little to turn, and stepping back was refused because the open leaf beside the robot grazed its safety outline by 1-2 cm | stepping back along something it already stands beside is allowed |
| Pilot case mid_door_s30_002: another door hid about 80% of the toilet door, and stray pixels at its edge turned the wide open door from 84 to 49 deg. The robot then "pushed" an open door and ended in a corner | no new angle from a view that is more than 75% hidden |

Live, in and out of the toilet from in front of the door, door at 36-51 deg, one run per seed:

| code | noise seeds | got out | runs with a counted contact |
|---|---|---|---|
| old | 30-35 | 5 of 6 (35 blocked) | 1 (30, foot on the door) |
| first and third fix only | 30, 31, 33, 35 | 3 of 4 (30 blocked: the second cause) | 0 |
| final | 30, 32, 35, 36 (development) | 4 of 4 | 0 |
| final | 45, 46, 47 (check) | 3 of 3 | 1 (45, feet on the house) |

Also with the final code: the whole test case `toilet_half_open` from the bedroom (noise 45) and mid_door_s30_002 (noise 30) passed without a counted contact; the latter no longer pushes the open door. All 11 test files pass.

Limits:
- **The contact on seed 45 is not new and not fixed.** The robot stopped in the doorway in front of the half-open door and turned round there to line up for the push; its feet touched the house at 6.0-7.2 s. The old code touches at the same
  times and places. By the pass rule that run is a fail.
- The failure does not come up every time (1 of 6 with the old code), so 7 good runs are a small sample. The cause was seen in the logs and is gone there.
- The 75% rule on recorded frames with known angles (10 files at 0.25 or stricter): nearly unchanged. On `walk_dr_slow_loop_1` the share of frames more than 10 deg wrong fell from 11.3% to 7.9%. On `live_hall_bath_kids_102` the
  95% error in view rose from 16.8 to 40.5 deg, with the same share of frames within target (85.1%).

## Phase 5 acceptance checklist (2026-12-30)

[x] met, [~] partly met, [ ] not met or not proven. Evidence is in the section named.

**8 met, 5 partly met, 2 not met or not proven.** The long final test was not run (decision 169), so nothing here rests on fresh, reserved cases.

- [x] **Phase 4 merged into `main`; door names removed from `nav/` comments.** Checked again: Phase 4's branch is contained in `main`, and no `door_0x` is left in `nav/`.
- [~] **Flight recorder saves the last 30 s of every failed run.** Every live 5f run that fell, stopped for good or touched something has its file. One failed run has none: a chain that arrived everywhere and failed
  only because the robot had forgotten a box (5f part 1). Example of a full file: 5a, deliberate fall.
- [~] **Every evaluation case runs 3 times, reported per case.** The tools do it (5a), and it was done for the robot trial (5b, 957 runs per robot and setting) and the last live sill check (5f, 4 cases x 3). The full test
  on the estimate (5e) and the pilot (5f) ran each case once.
- [x] **Box stop test at 0.25 and 0.4 m/s without contact.** 6 of 6 live runs (5a). Done with the earlier robot; for the present one the stopping distance was measured again and is within the same values (decision 130).
  This sensor looks over things lower than about 35 cm close up (5e, limits).
- [x] **Camera-loss mode.** 6 of 6 stop with `degraded` 10.1 to 10.9 s after the cut, half speed after 2.1 to 2.9 s (5a). Exception: on floor steps it keeps its speed, or it would stall there.
- [x] **Narrow-robot trial, owner decision recorded.** `legs_tucked` is the default (5b, decision 129).
- [~] **Doors within 5 deg in view, slider within 3 cm.** Typical error 0.7 deg and 0.8 cm. Within the target in 90% of the frames for house doors, 98% for the slider (5c). Short glimpses and far doors can stay wrong.
- [x] **Boxes from 10 cm detected; phantoms reported.** 152 of 152 visible test boxes. In 10 walks through the unchanged house no false mark blocked the way (5d).
- [~] **The changes layer keeps and clears, across a 5-task chain.** It cleared 14 of 14 but kept 24 of 25: one box was forgotten (5f part 1). All right in the recorded 4-task chain.
- [x] **Push-through works, and only on house doors.** Closed doors pushed open in 8 of 8 runs (5e), in 4 of 4 pilot runs that needed it, and in the recording. Only house doors that swing away are considered
  (`nav/recovery.py`); `tests/test_recovery.py` checks that a door swinging toward the robot is not pushed. Once the robot misjudged the angle of an open door and tried to push it (5f part 1). Real doors with a latch will not open this way.
- [x] **Blocked within 30 s, naming the blocker, and going on once it is cleared.** Pilot: 5 of 5 fully blocked cases, at most 9.6 s (5f part 1).
- [ ] **At least 95% success in every scenario: not proven.** Pilot 34 of 35, with only 5 cases per scenario; doors at any angle 4 of 5 (5f part 1).
- [ ] **Zero contacts with new things, zero falls, no door moved without a push: not met.** Two falls in the live pilot runs, both at the balcony sill, one of them over a box; the same box was touched in 3 of 4 runs with
  an earlier version of the sill fix. With the final code: none in 12 live sill runs and the recording. But on the bench it still fell in 2 of 180 runs with a box close to the sill. No live run of 5f moved a door more than 5 deg without a push.
- [~] **Unchanged house at least 96%, no phantom stops.** 120 of 123 (97.6%) before the 5f changes (5e), but with two false "lost" stops, since fixed. With the 5f changes only the pilot's 5 cases, 5 of 5 without a phantom
  stop, and a few repeats. Not run again in full with the final code.
- [x] **No room names or coordinates of this flat in `sensors/`, `perception/`, `nav/`.** `tests/test_perception_no_truth.py` checks the names in the code of `perception/` and the walking part of `nav/`. Two gaps were closed for this
  list: `nav/steps.py` was not covered by that test, and a comment in `perception/mapmatch.py` named the balcony. There was no room name in `nav/steps.py`.

**Final gate:** the recording is done. The scenario table exists for the pilot only.
