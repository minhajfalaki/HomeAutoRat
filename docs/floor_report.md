# Floor report (SPEC_NAV Phase 2, step 4)

Dec 22, 2026 · branch `phase-2-apartment-walking` · **status: approved by owner 2026-12-22 (decisions 30-34).** Updated the same day
after the exact collision floor (decision 31, section 4), with step 5 (doorway widths, section 5), step 6 (feet, section 6) and the
room tours used for teleop (section 7). Sections 1-3 are the report as approved; where a result changed, the summary says so.

Coordinates are the MuJoCo frame of `model/articulations.yaml` (metres, Z up). Heights are above the main floor (z = 0).

## Summary

| # | height change | real height (visual mesh) | collision at the gate | collision now (section 4) | result now |
|---|---|---|---|---|---|
| 1 | open_bathroom raised floor | **+16 mm** | nothing: flat | exact 16 mm boxes | **no fall**, steps up and down; arms brush door_01 (a doorway-width matter, section 5). Bench +16 mm: 12/12 |
| 2 | attached_toilet raised floor | **+16 mm** | nothing: flat | exact 16-18 mm boxes | **pass** |
| 3 | balcony sill (slider opening) | **19 / 26 / 19 mm**, 13 cm deep | one **40 mm** box, 8 cm deep | exact 19 / 20 / 26 mm boxes | **pass** at x 4.15 and 4.30 (both fell at the gate); x 4.07 no fall, its elbow touches balcony furniture while turning on the balcony. Bench true profile 6/6 |
| 4 | kids_room storage platform | **+54 mm** (front edge 26-47 mm) | 80 mm | unchanged: a soft gym bed, out of scope (decision 32) | not walkable: an obstacle, left out of the tours |
| 5 | master_bedroom east window sill | 110 mm | boxes up to 120 mm | exact 110 mm boxes; glass pane (decision 33) | n/a: not reachable |
| 6 | door-frame bases (door_04, door_05, door_06, main_door) | 110 mm, 6-10 cm wide blocks at the jamb sides | nothing | exact 110 mm boxes | n/a: beside the doorway. Clamps door_06 to 83.9 deg (was 88) |

- **Rugs: none.** No walkable surface in the model is 5-15 mm thick other than the two wet-room floors.
- **Below the floor: none.**
- **Doorway thresholds: none.** Every doorway floor is at 0 (the wet-room steps sit at the doorway line, see #1 and #2).
- The bath walk did not fall but **failed on contact**: both forearms brush the open door_01 leaf and the jamb. door_01 is the
  narrowest door (0.62 m leaf). That is a doorway-width problem for step 5, not a floor problem.

**Main finding at the gate:** the collision model does not carry the floor. It is built from 4 cm voxels (Step 1c-2), so a 16 mm step
vanishes, a 19-26 mm sill becomes a 40 mm box, and a 54 mm platform becomes 80 mm. With the true heights, everything except the
kids_room platform is walkable; with the voxel heights, the balcony sill is not. **Fixed since** by the exact floor (section 4):
every room and the balcony are now reached and left with no fall, in both teleop modes (section 7).

## Questions for the owner (answered at the gate, decisions 31-34)

1. **Make the collision floor match the real floor?** Proposal: a Step 1 script change (`tools/05b_boxes.py` / `tools/06_build_mjcf.py`)
   that emits exact boxes for up-facing surfaces under 15 cm (wet-room floors, balcony sill, platform), taken from the same
   rasterised visual mesh as `tools/floor_scan.py`, instead of 4 cm voxels at floor level. Then re-run `tools/validate.py` and this
   report. Bench results above say the bath, toilet and sill would then pass. Alternative: leave the collision as it is and accept
   the balcony as unreliable.
2. **kids_room platform (+54 mm):** the robot cannot step up 54 mm (the policy was trained on flat ground; no tuning, per the rules).
   Proposal: treat it as not walkable (an obstacle for Phase 3), and leave it out of the "every room" drive. OK?
3. **East window without glass:** only the curtain collision closes it. Should Step 1 add a glass pane there, so the house is
   closed even if curtains are later removed or made soft?
4. **Walker change (decision 27):** the floor test found gaps in the Phase 1 start-up workaround (pauses of ~1.2-1.5 s, slow
   vx 0.2-0.3 starts). The kick now fires after 0.2 s of idle (was 1.0 s) for |vx| < 0.35 (was 0.2): 220/220 start-up cases start,
   Phase 1 regression tests unchanged. Command layer only; Python and JS in step. OK to keep?

## 1. How heights were measured (`tools/floor_scan.py`)

- Source: the cropped, articulated Step 1 GLB (`work/apartment_articulated.glb`, all parts closed in the mesh). Every upward-facing
  (normal z > 0.95), flat (< 3 mm spread) triangle within 0.25 m of z = 0 is rasterised onto a 1 cm grid, keeping the highest
  surface per cell (a rug or tile layer would win over the slab under it).
- A cell counts as walkable unless a geom of `model/scene_bhl_apartment.xml`, with doors and slider in their starting state (open),
  rises above 0.15 m over it (true footprint, not bounding box). Only cells connected to `robot_spawn` count.
- Walkable cells more than 5 mm off z = 0 are grouped into regions (8-connected): 16 surfaces, 5 edge strips (< 6 cm wide: skirting
  tops between a wall's voxel collision and its visual face), 43 enclosed regions (inside walls or furniture: wall bases at
  110 mm, cupboard bottoms), and 10 slivers under 25 cm2. Full list: `work/s/floor_scan.json`.

![floor heights](renders/floor_heights.png)

Grey: main floor. Blue: +5 to 30 mm. Green: +30 to 70 mm. Orange: over 70 mm. Dark: covered by collision above 0.15 m. Mid-grey:
not connected to the spawn. Red boxes: the surfaces listed below. Magenta ring: `robot_spawn`.

## 2. Each height change

### 1. open_bathroom raised floor: +16 mm
- Where: x 0.28-1.86, y 5.97-7.41 (1.69 m2). The edge is at the door_01 doorway (door line x = 1.79, step edge x = 1.86).
- Collision: nothing above 0 mm (the voxels have no floor layer).
- Apartment walk `bath_step`: (2.6, 6.36) west through door_01 to (1.1, 6.36), turn round, back. No fall, tilt <= 9.0 deg,
  torso >= 0.623 m (limit 0.376). **55 contact steps**: `arm_left_elbow_roll` and `arm_right_elbow_roll` against the door_01 leaf
  and the jamb. Recording: `renders/floor_walk/bath_step.gif`.
- Bench at the true height: see #2.

### 2. attached_toilet raised floor: +16 mm
- Where: x 7.55-9.55, y 5.81-7.41 (2.23 m2). The edge is at the door_06 doorway (y = 5.81 to 5.88).
- Collision: nothing.
- Apartment walk `toilet_step`: (8.2, 5.28) north through door_06 to (8.2, 6.25), back out backwards (too tight to turn: 0.32 m
  clearance). **Pass**, tilt <= 13.2 deg, torso >= 0.618 m, no contact.
- Bench, true +16 mm, 2.4 m deep: `bench_raised16_turn` (onto it, turn round on top, off) **pass**; `bench_raised16_reverse`
  (onto it, off backwards) **pass**. Sweep over 6 approach distances: 6/6 and 6/6 round trips pass.

### 3. balcony sill: 19 / 26 / 19 mm
- Where: the slider opening x 3.43-4.71 (balcony_slider_a open), y 2.04-2.17. Profile across it (1 cm cells, same at x 3.5, 3.9,
  4.3, 4.7): 19-20 mm for y 2.04-2.09, 26 mm for 2.10-2.12 (the track), 19 mm for 2.13-2.17. Main floor on both sides.
- Collision: one box 0-40 mm high over y 2.007-2.087 (8 cm deep, 3.3 cm toward the balcony), across the whole opening. The rest of
  the real sill (y 2.09-2.17) is at 0 in the model.
- Apartment walks (from the living room (x, 2.9) south to (x, 1.3), turn round on the balcony, back):

  | x | out | back | notes |
  |---|---|---|---|
  | 4.07 | ok | ok | pass |
  | 4.15 | ok | **fell** | right forearm touched the jamb while recovering |
  | 4.30 | ok | **fell** | |

  An earlier run with a tighter arrival tolerance (same robot, same sill) had x 4.07 fall on the way back and x 4.30 pass: whether
  it falls depends on where the feet land on the 40 mm box (in the falls both feet end up on top of it, then the torso sinks
  0.63 -> 0.37 m within 0.6 s of stepping off). Recordings: `renders/floor_walk/balcony_sill_x415.gif`, `balcony_sill_x430.gif`.
- Bench: true profile `bench_sill_true` **pass**, 6/6 round trips in the sweep; collision profile `bench_sill_collision` (40 mm x 8 cm)
  **fell** on the first crossing; 1/6 round trips in the sweep (5 falls), recording `renders/floor_walk/bench_sill_collision.gif`.

### 4. kids_room storage platform: +54 mm
- Where: x 0.27-2.07, y 9.58-10.70, in the corner of kids_room; four lidded sections at 54 mm with a 26-47 mm front edge; wall
  cabinets above at 1.55-2.39 m. Not on the way into or through the room.
- Collision: 0-40 mm boxes along the front edge and a 40-80 mm box over the top: an 80 mm step.
- Apartment walk `kids_platform` (1.6, 9.2) north onto it: **fell** on the way up (2.4 s; legs hit the edge). Recording:
  `renders/floor_walk/kids_platform.gif`.
- Bench at the true 54 mm and at 80 mm: both **fell** on the way up (toe catches the edge). Recordings:
  `renders/floor_walk/bench_platform54.gif`, `bench_platform80.gif`. The robot cannot climb this; no tuning per the rules.

### 5. master_bedroom east window sill: 110 mm
- Where: x 9.56-9.75, y 2.25-6.41 (the whole east wall of master_bedroom). The visual mesh has the 110 mm sill and a lintel from
  2.83 m, and **nothing in between: no glass**.
- Collision: sill boxes up to 120 mm, and a full-height curtain (0.08-2.04 m) at x = 8.95-9.03 in front of it. The free space
  between curtain and sill is under 0.26 m wide, so the robot cannot reach the sill. Not walked.

### 6. door-frame bases: 110 mm
- Blocks 6-10 cm wide beside the doorways: door_04 (x 6.38-6.53 at y 4.85-4.92 and 5.77-5.85), door_05 (x 7.37-7.52 at y 7.73-7.81
  and 8.57-8.65), door_06 (x 7.75-7.83, y 5.81-5.97), main_door (x 3.35-3.42 and 4.42-4.51 at y 10.81-11.01; the main door is
  closed and fixed).
- Collision: nothing (the visual frame bases are not in the voxels). They sit at the sides of the doorway, not across it, so
  they are not walked over. They matter for the doorway widths (step 5).

## 3. How the walks were run (`tools/floor_walk.py`)

- Only `Walker.walk()` is used, at the keyboard's full command (vx 0.4 m/s, turns up to 1.2 rad/s): a small waypoint driver turns
  in place when the heading error is over 0.5 rad, otherwise walks at 0.4 with a heading correction, and stops within 0.2 m of a
  waypoint. Out to the far point, 1 s stop, then back (turning round or backing out).
- **Pass** = no fall (the Phase 1 rule), every waypoint reached within 20 s, and no robot geom other than a foot touching anything
  except the floor or the step.
- **Apartment** cases use `model/scene_bhl_apartment.xml` with all parts in their starting state. **Bench** cases use a flat floor
  with boxes of the given height, the same timestep (0.5 ms), integrator (Euler) and floor friction (0.8, so foot-floor contact
  is 1.0 as in the scene).
- Recordings of failures are in `docs/renders/floor_walk/`; all recordings, per-tick traces (position, heading, torso height,
  tilt, lowest foot, command) and `results.json` are in `work/floor_walk/` (not committed).
- Sweep (`tools/floor_walk_sweep.py`): each bench case repeated with the step shifted 0 to 0.35 m further away, which changes the
  gait phase at the edge. True sill 6/6, collision sill 1/6, +16 mm turn-on-top 6/6, +16 mm back-off 6/6 round trips
  (`work/floor_walk/sweep.json`).

Reproduce: `py -3.12 tools/floor_scan.py` (needs the Step 1 Python with trimesh), then
`.venv/Scripts/python.exe tools/floor_walk.py` and `.venv/Scripts/python.exe tools/floor_walk_sweep.py`.

## 4. Exact collision floor (decision 31)

- **Manifest:** `model/articulations.yaml` has a new `floor_exact` section (1 cm raster, max height 0.15 m) with 10 regions: the
  open_bathroom and attached_toilet floors, the balcony sill, and the 7 door-frame bases. The kids_room gym bed is not listed
  (decision 32).
- **`tools/05b_boxes.py`:** in each region it removes the floor-level voxels (below 0.16 m, in columns with nothing at 0.16-0.52 m, so
  walls and furniture keep theirs). It then rasterises the static visual mesh (`work/apartment_articulated.glb`, movable parts
  left out) with `tools/floor_raster.py`, the same code as `tools/floor_scan.py`, and emits boxes from 0 to the surface height for
  cells between 5 and 150 mm. Equal-height cells are merged into rectangles.
- **Result:** 49 exact boxes (bath 4 boxes at 16 / 90 / 110 mm, toilet 10 at 16 / 18 / 110 mm, sill 24 at 19 / 20 / 26 mm plus jamb
  bases, frame bases 1-3 each at 110 mm). 405 voxels removed, none added: all were wall bases, the 40 mm voxel sill and the edge of
  the fixed balcony panel. Static boxes: 4580. `robot_spawn` is unchanged.
- **`tools/06_build_mjcf.py`:** emits them as `floor_exact_<k>` (group 3). A door whose leaf sweeps over a raised floor gets its
  collision slab lifted to 3 mm above that floor (checked against the full manifest range). door_01 and door_06 are lifted 17 mm, and
  `balcony_slider_a` 9.5 mm. Visual meshes are unchanged.
- **validate:** 0 closed-pose penetrations, 0/78 joints hitting. The range clamps are the same 30 joints. One value changed:
  **door_06 88.0 -> 83.9 deg**, because its leaf now meets the real 110 mm frame base. Its `initial:door_06` follows.
- **floor_scan, collision vs visual:** bath and toilet match within 0.2 mm. On the sill, 127 cells differ by up to 6.8 mm, on the
  edge row y 2.087-2.097: the 1 cm grids are offset by 3 mm, which is within the resolution. Picture:
  `renders/floor_heights.png`.

### Walks after the change (`tools/floor_walk.py`, `tools/floor_walk_sweep.py`)

| case | at the gate | now | why |
|---|---|---|---|
| bath_step | contact (no fall) | **contact (no fall)**, 52 steps: both elbows against door_01's leaf and jamb | not a floor problem: the door_01 doorway is narrower than the walking robot (section 5). The step itself is crossed both ways |
| toilet_step | pass | **pass** | |
| balcony_sill (x 4.07) | pass | **contact (no fall)**, 7 steps | the left elbow touches balcony furniture at (3.67, 1.24-1.35, z 0.41) while turning round at the far point, on the balcony, away from the sill |
| balcony_sill_x415 | fell on the way back | **pass** | the fall came from the 40 mm voxel box (both feet on top of it, then stepping off); the true 19-26 mm sill is crossed both ways |
| balcony_sill_x430 | fell on the way back | **pass** | same |
| kids_platform | fell | fell | gym bed, out of scope (decision 32) |
| bench_raised16_turn / _reverse | pass | **pass**, sweep 6/6 and 6/6 | |
| bench_sill_true | pass | **pass**, sweep 6/6 | |
| bench_sill_collision | fell | fell, sweep 1/6 | expected. It is a bench copy of the old 40 mm x 8 cm voxel box, which the model no longer has. It is kept as the record of why the old model failed |
| bench_platform54 / 80 | fell | fell | the robot cannot climb 54 mm (no tuning, per the rules) |

Recordings (failures only) in `renders/floor_walk/`: `bath_step.gif`, `balcony_sill.gif` (x 4.07, the furniture touch),
`bench_sill_collision.gif`, `kids_platform.gif`, `bench_platform54.gif`, `bench_platform80.gif`. `balcony_sill_x415.gif` and
`balcony_sill_x430.gif` are the falls at the gate, on the old 40 mm box; those walks pass now.

## 5. Doorway clear width vs the robot (step 5, `tools/doorway_widths.py`)

**Robot width.** Taken from the 11 robot collision geoms in two height bands: feet and shins at 0.03-0.15 m, body and arms at
0.15-0.95 m.

- Standing: body and arms 0.600 m wide (half-width 0.308 m); the low band is 0.224 m wide. The hands are at -0.264 and +0.25 m
  from the centreline, matching the 0.25 m the owner quoted.
- Walking straight at 0.4 m/s: 0.626 m about the torso (half 0.315), and the torso sways 0.007 m about its path. Walking
  therefore needs **0.322 m on each side of the path, 0.644 m in all**.

**Doorways.** Rays cast across each door line at both bands, with doors in their starting state (open), and the path offset
that gives the most room:

| doorway | open at | leaf | nearest obstacle (- / + side of the centre) | straight corridor | margin each side for 0.322 m |
|---|---|---|---|---|---|
| door_01 (open_bathroom) | 90 deg | 0.62 m | 0.293 m (its own leaf) / 0.330 m | **0.622 m** | **-0.011 m** |
| door_02 (kids_room) | 83.9 deg (was 47.5, decision 60) | 0.80 m | limited by the hinge-side frame | **0.701 m** (path 0.003 m off centre; was 0.490 m) | +0.028 m (was -0.077 m) |
| door_03 (guest_bedroom) | 84.9 deg | 0.80 m | 0.357 / 0.388 m | 0.746 m | +0.051 m |
| door_04 (master_bedroom) | 69.8 deg | 0.80 m | 0.287 / 0.412 m | 0.699 m | +0.027 m |
| door_05 (kitchen) | 73.8 deg | 0.70 m | 0.257 / 0.337 m | **0.595 m** | **-0.025 m** |
| door_06 (attached_toilet) | 83.9 deg | 0.70 m | 0.305 / 0.351 m | 0.656 m | +0.006 m |
| balcony_slider_a | 1.309 m | - | 0.70 / 0.585 m | 1.285 m | +0.32 m |

- **door_01:** the owner's figure checks out. It is 0.293 m from the door centre to the open leaf and 0.330 m to the other jamb,
  against 0.322 m needed, so it is 1 cm short on the leaf side even on a perfect line. Either forearm brushes the leaf or the
  jamb on every pass: this is the bath_step contact.
- **door_05** is tighter still: its corridor is 0.595 m. (door_02 was too, at 47.5 deg, until 2026-12-24: the "furniture" behind it was a
  mis-detected cupboard cell, removed in decision 60. It now opens 83.9 deg and has 2.8 cm to spare each side.)
  The robot gets through all three because the arms are compliant: they brush and slide, and no tour fell. Phase 3 rule:
  contact is expected in these three doorways unless the arms are tucked.
- **Below 0.15 m** only the feet and shins count (0.254 m walking), so the floor-level frame bases never block the feet.
- **Side-stepping does not help.** Walking sideways (vy +/-0.3) the robot is 0.33-0.39 m deep front to back, which beats the
  0.644 m width. But without a heading hold it yaws 0.5-0.65 rad in 8 s, and in the tours sideways mode stalled at the bath step
  edge and in the kids_room doorway and fell once in the kitchen (section 7). Forward walking is the tested way through.

## 6. Feet: sinking and sliding (step 6, `tools/foot_check.py`)

Friction is 1.0 foot-floor, as upstream. Each case runs the same program: forward 6 s, turn in place 3 s, side-step 3 s. Contact
depth is MuJoCo's penetration. Slip is how far a foot's contact point moves while that foot is in stance.

| case | floor | sink mean / p99 / max (mm) | slip per stance median / p95 / max (mm) | stances |
|---|---|---|---|---|
| apartment floor (3.75, 3.4) | `floor` plane | 1.37 / 6.85 / 9.04 | 2.5 / 17.1 / 19.2 | 198 |
| apartment exact floor, bath (1.65, 6.36) | `floor_exact_0` (16 mm box) | 1.16 / 5.55 / 8.11 | 5.5 / 14.8 / 20.8 | 81 |
| bench plane (the training set-up) | plane | 1.48 / 6.84 / 8.69 | 3.25 / 17.8 / 21.1 | 200 |

**No sinking or sliding beyond upstream.** Sinking is MuJoCo's soft contact: about 1.4 mm on average, peaking at 9 mm at heel
strike. The exact-floor box behaves like the plane. The larger slips come from turning in place, where the stance foot pivots.
No fall. Nothing to change. Results: `work/s/foot_check.json`.

## 7. Room tours (teleop acceptance)

Driven by `tools/tour_walk.py` (Python Walker), `tools/tour_remote.py` (through `sim/server.py`, as the viewer's Python mode does)
and `web/tests/tour_headless.mjs` (the browser's JS Walker and MuJoCo WASM, in Node), all over the same waypoints
(`work/tour/routes.json`).

- Each tour starts at `robot_spawn`, walks to a point inside the room, stops, then walks back to spawn the same way.
- The driver is pure pursuit (look-ahead 0.4 m) at the keyboard command: vx 0.4, turns up to 1.2 rad/s.
- **Pass** = no fall and every waypoint reached within 30 s.

| tour | Python | through the server | JS | arm contact (Python) | passive doors pushed by the robot |
|---|---|---|---|---|---|
| balcony | pass | pass | pass | none | none |
| guest_bedroom (door_03) | pass | pass | pass | 38 steps | door_03 under 2 deg |
| open_bathroom (door_01, +16 mm) | pass | pass | pass | 55 | none |
| kids_room (door_02) | pass | pass | pass | 946 | door_02 2-3 deg |
| master_bedroom (door_04) | pass | pass | pass | 67 | none |
| attached_toilet (door_04, door_06, +16 mm) | pass | pass (3/3 on the toilet route) | pass | 517, bed corner only | door_04 0-42 deg, then walked past |
| kitchen (door_05) | pass | pass | pass | 295 | none |

- **No falls in any mode.** Arm contact is the doorway widths of section 5. kids_room has the most: the arms brush door_02 and the
  wall along the narrow passage.
- **attached_toilet route.** The open door_04 leaf (tip at 7.2, 5.45) and the master bed corner (7.5, 4.89) leave a 0.64 m diagonal
  gap. That is below the 0.644 m the walking robot needs.
  - Walking east, an arm brushing the leaf only presses it against its open stop.
  - Walking west on the way back, the same brush drags the tip shut. On the first route the robot shut door_04 behind it and was
    stuck: no fall, timeout. Recording: `renders/tour/attached_toilet_old_route_door_shut.gif`.
  - The route now crosses the gap 3 cm toward the static bed corner. Python passes with no door contact. Through the server it
    passed 3 runs out of 3, with door_04 pushed 42, 19 and 0 deg (the leaf can still be grazed). JS passes with door_04 pushed 26 deg.
  - Phase 3 note: passive doors have no hold (damping 0.5, no friction), so a brushed door can move into the path.
- **Sideways variant** (`--side`, for comparison; not used for acceptance). Recordings: `renders/tour/open_bathroom_side.gif`,
  `kids_room_side.gif`, `kitchen_side.gif`.
  - open_bathroom: stalls at the 16 mm step edge.
  - kids_room: stalls in the door_02 passage.
  - kitchen: falls.
- **Recordings:** all pass recordings are in `work/tour/` (not committed). Failure recordings are in `docs/renders/tour/`.

Reproduce:
- `.venv/Scripts/python.exe tools/tour_walk.py [--only NAME] [--side] [--no-record]`
- `.venv/Scripts/python.exe -m sim.server` then `.venv/Scripts/python.exe tools/tour_remote.py`
- `node web/tests/tour_headless.mjs` (after `npm run sync` in `web/`; run `tools/tour_walk.py --export-routes` first if the routes
  changed).
