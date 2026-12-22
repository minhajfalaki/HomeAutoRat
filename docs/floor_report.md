# Floor report (SPEC_NAV Phase 2, step 4)

Dec 22, 2026 · branch `phase-2-apartment-walking` · **status: approved by owner 2026-12-22 (decisions 30-34).** Steps 5 (doorway widths), 6 (foot
friction) and 7 (follow camera) have not started.

Coordinates are the MuJoCo frame of `model/articulations.yaml` (metres, Z up). Heights are above the main floor (z = 0).

## Summary

| # | height change | real height (visual mesh) | what the collision model has | walked | result |
|---|---|---|---|---|---|
| 1 | open_bathroom raised floor | **+16 mm** | nothing: the physics floor is flat there | yes | **pass** as modelled; bench at the true +16 mm: **pass**, 12/12 round trips |
| 2 | attached_toilet raised floor | **+16 mm** | nothing: flat | yes | **pass** as modelled; same bench as #1 |
| 3 | balcony sill (slider opening) | **19 / 26 / 19 mm**, 13 cm deep | one **40 mm** box, 8 cm deep | yes, 3 crossings | **fail** as modelled: out 3/3, back 1/3 (2 falls); bench at the true profile: **pass**, 6/6 round trips; bench at the 40 mm box: **fail**, 1/6 (5 falls) |
| 4 | kids_room storage platform | **+54 mm** (front edge 26-47 mm) | 80 mm (boxes 0-40 mm at the edge, 40-80 mm on top) | yes | **fail**: falls on the way up, also on the bench at the true 54 mm |
| 5 | master_bedroom east window sill | 110 mm | boxes up to 120 mm | no: not reachable | n/a: behind full-height curtains (collision 0.08-2.04 m). The window had **no glass** in the model; a collision pane was added after the gate (decision 33) |
| 6 | door-frame bases (door_04, door_05, door_06, main_door) | 110 mm, 6-10 cm wide blocks at the jamb sides | nothing | no: beside the doorway, not across it | n/a here; they narrow the doorways (step 5) |

- **Rugs: none.** No walkable surface in the model is 5-15 mm thick other than the two wet-room floors.
- **Below the floor: none.**
- **Doorway thresholds: none.** Every doorway floor is at 0 (the wet-room steps sit at the doorway line, see #1 and #2).
- The bath walk did not fall but **failed on contact**: both forearms brush the open door_01 leaf and the jamb. door_01 is the
  narrowest door (0.62 m leaf). That is a doorway-width problem for step 5, not a floor problem.

**Main finding:** the collision model does not carry the floor. It is built from 4 cm voxels (Step 1c-2), so a 16 mm step
vanishes, a 19-26 mm sill becomes a 40 mm box, and a 54 mm platform becomes 80 mm. With the true heights, everything except the
kids_room platform is walkable; with the voxel heights, the balcony sill is not.

## Questions for the owner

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
