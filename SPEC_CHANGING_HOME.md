# Changing home spec: Phase 5

Dec 27, 2026 · @minhaj

## Goal, decisions and scope

The robot keeps reaching its goals when the home differs from the house model: furniture moved, objects left on the floor, doors at any angle. It stops pushing doors into its own way. When something truly blocks every route, it says what is blocking and waits.

Phase 5 is done when, across scenario tests run on the estimated pose:

- at least 95% of reachable cases succeed
- zero contacts with new obstacles, zero falls
- no door moves more than 5° from contact, except a deliberate push
- every blocked case is reported within 30 s, naming the blocker

**Owner decisions (2026-12-27):**

| Topic | Decision |
| --- | --- |
| Doors | Avoid contact. A house door that swings away from the robot may be pushed open with the body if it blocks the only route. A door swinging toward it is reported. |
| Robot width | Trial the legs-only policy with the arms held tucked in |
| Changes handled | Furniture moved, objects on the floor, doors at any angle. Moving people and pets come later. |
| Smallest object | 10 cm tall |
| Memory of changes | A separate “changes” layer, kept across tasks, cleared when the robot looks at the spot and finds it empty |
| Speed | 0.4 m/s in clear space; about 0.25 m/s within 1 m of anything not in the house model |
| Pushing objects | Never. Every object is an obstacle. |
| Fully blocked | Try other routes and recovery moves, then stop, show the blocker on the map, and wait for the owner to clear it or cancel |

**Out of scope:** opening doors by the handle, moving people or pets, objects under 10 cm, and full SLAM without the house model.

## Architecture

*Diagram: What the robot sees becomes map layers; one merged costmap drives planning (Phase 5 map layers · static, doors, live, changes, into one costmap)*

+ House model · scene + manifest
+ Depth + ToF · placed by estimate
+ Static map · house model, Phase 3
+ Door layer · angles fitted from depth
+ Live layer · 4 m rolling log-odds grid
+ Changes layer · kept across tasks
+ Combined costmap (highlighted) · merged, then inflated as in Phase 3
+ Planner + follower · A\* and pure pursuit; 0.25 m/s near new things
+ Local check · 1.5 s look-ahead against the live layer
+ Supervisor · replan, back up, re-route, push then stop as blocked and wait
+ walk(vx, vy, wz)
+ Live layer → Changes layer
+ Combined costmap → Planner + follower
+ Planner + follower → Local check
+ Local check → Supervisor
+ Supervisor → walk(vx, vy, wz)
+ Combined costmap ← Static map; Door layer; Live layer; Changes layer
+ Depth + ToF → Door layer; Live layer
+ House model → Static map; Door layer

The planner never reads the simulator’s door angles or object positions. It sees only the merged costmap built from the house model and what the robot’s own sensors report.

## 5a: Phase 4 close-out and safety fixes

These are small fixes Phase 4 left open. They come first because every later test depends on them.

1. **Housekeeping:** merge `phase-4-perception` into `main`. Remove the two door names from comments in `nav/`. Start branch `phase-5-changing-home`.
2. **Flight recorder:** every evaluation run keeps a rolling buffer of the last 30 s of every sensor stream, the estimate, the true pose and the commands. On any failure (fall, contact, stuck, lost, uncertain, blocked) it is saved to MCAP automatically, with a one-line summary. The unexplained fall in 4f must never happen again without evidence.
3. **Repeat runs:** live runs don’t repeat exactly, so every evaluation case runs 3 times. Report each case’s pass count out of 3, never a single run.
4. **Speed-dependent ToF stop:** stop when the forward range is under v² / (2 × braking) + v × latency + margin. Measure braking and latency from the robot (it needed about 9 cm from 0.4 m/s in 4f). Start with a 5 cm margin. Repeat the 4f box test at 0.25 and 0.4 m/s: the robot must stop without touching.
5. **Camera-loss degraded mode:** if visual odometry and map matching both deliver nothing for 2 s, halve the speed. After 10 s, stop with `degraded`, whatever the filter’s sigma says. 4f showed the filter believes 10 cm when the truth is 20 cm without the camera.
6. **Contact accounting:** report contacts in three classes: new obstacles, static house geometry, and movable parts (doors, drawers). For movable parts, also log how far each was moved.

**Gate:** the box stop test, the camera-cut test, and one saved flight-recorder file from a deliberate failure.

## 5b: Narrower robot trial

The walking robot needs 0.644 m with arms, and three doorways are narrower than that. Test whether the legs-only policy with the arms tucked in walks as well, and how much narrower it gets.

1. **Set up:** run `policy_humanoid_legs` (12 leg joints). Hold the 10 arm joints with their own PD at a tucked pose: upper arms against the torso, elbows bent forward. The pose is chosen so no arm part reaches beyond the hips’ width, without touching the torso.
2. **Policy contract:** extend `docs/policy_contract.md` for the legs policy, the same way as for Phase 1: observation order, joint order, gains and default pose, each from its source file.
3. **Width:** measure the new widest extent while walking and turning on the spot, the same way 4a measured the current robot.
4. **Stability, same tests as before:**
   - the envelope sweep (315 commands)
   - the 60 s random-command walk, seeds 0–9
   - the sill crossings from the floor report
   - `nav_eval` on the true pose, 300 pairs
5. **Compare side by side** with `policy_humanoid`: width, safe command envelope, falls, success, door contacts, and seconds per metre.
6. **Decide:** adopt the legs policy only if it has no more falls, at least the same `nav_eval` success, and clearly fewer door contacts. Either way, `Walker` must support both policies through config, and the other one stays documented.

**Gate:** the comparison table and a recommendation. The owner decides.

## 5c: Door state tracking

Until now the map read door angles from the simulator. From here, the robot works them out from its own depth images. Each door’s hinge, size and range are already in the manifest, so tracking a door means estimating one number: its angle, or its slide distance for the balcony.

1. **Which doors:** house doors (`passage: true`) and the balcony slider, plus any cupboard door whose swing area reaches the walkable floor. Other cupboard doors stay at their last known state.
2. **Fit:**
   - Take the depth points inside each door’s swept volume (from the manifest pivot, width, height and range), in the estimated world frame.
   - Search the joint value that best explains them, as a leaf plane of known size turning about its hinge.
   - Keep the best value, its uncertainty, and how many points supported it.
3. **Occlusion:** a door partly hidden, or out of view, keeps its last value with uncertainty that grows with time. Points belonging to the robot itself (its arms) are masked out before fitting.
4. **Door layer:** `perception/doors.py` keeps the state of every tracked door. It persists across tasks: the last value seen is the starting belief, and it is refreshed whenever the door comes into view.
5. **Into the map:** the navigation map draws movable parts from the door layer instead of the simulator. The true joint values are used only for scoring.
6. **Accuracy check:** replay the 5 recorded walks and live walks with doors set to random angles. Report the error per door against the true angle, and how long after a door comes into view its estimate is good.

**Gate:** the door error table (target: within 5° for doors in view, within 3 cm for the slider), plus the cases where it fails.

## 5d: Live obstacle map and changes layer

The robot builds what it sees into two layers. A **live layer** around it covers the next few seconds. A **changes layer** remembers differences from the house model across tasks.

1. **What counts as an obstacle:**
   - Take stereo depth points (projector-on frames) and ToF zones, in the estimated world frame.
   - Remove the floor using the house model’s floor height under each point, not a fixed plane, because raised floors and sills exist.
   - Keep points from 0.05 m up to robot height + 0.1 m.
   - Remove points explained by the house model (within 5 cm of its static surfaces), by tracked doors, or by the robot itself.
   - What’s left is a candidate obstacle.
2. **Live layer:**
   - Use a rolling 4 m × 4 m log-odds grid at 2.5 cm cells, centred on the robot.
   - Cells hit by candidate points gain occupancy. Cells that rays pass through lose it, so things that are gone fade out.
   - Occupied means the log-odds is above a threshold for at least 2 frames, which filters out single-frame noise.
3. **Smallest object:** the target is any object 10 cm or taller, at 0.3–3 m in camera view, plus whatever the ToF sensors see close in front. Measure the detection rate for boxes of 10, 15, 20 and 40 cm in each room.
4. **Changes layer:**
   - Live cells that stay occupied for 3 s and aren’t in the house model become a “change” with an outline.
   - Changes persist across tasks.
   - A change is cleared only when the robot looks at that spot again and the rays pass through it.
   - The viewer shows changes in their own colour, with the time they were first seen.
5. **False obstacles:** count phantom cells in the unchanged house (no objects added) during the 5 recorded walks. Phantoms that would block a path count as failures.

**Gate:** the detection-rate table by size and room, the phantom count, and viewer screenshots of the live and changes layers.

## 5e: Planning with changes, door rules and recovery

The planner plans on a combination of the layers. The follower slows down near anything new. A supervisor decides what to do when the plan stops working.

1. **Combined costmap:** the static house map, the door layer, the changes layer and the live layer, merged, then inflated as in Phase 3. New obstacles get the full inflation, never the relaxed doorway rules.
2. **Door contact rules:**
   - Movable parts get full inflation plus a high contact cost. Doorway zones no longer allow arm contact by default.
   - A doorway that is only passable with contact is used only when no other route exists, at 0.15 m/s.
3. **Replanning:** replan when any layer change touches the current path or the area within 0.5 m of it. Replans stay at least 1 s apart, as in Phase 3.
4. **Speed near new things:** within 1 m of any changes-layer or live-layer obstacle, cap speed at 0.25 m/s. Use 0.4 m/s in clear space.
5. **Local check:** every tick, simulate the next 1.5 s of the follower’s commands against the live layer. If the robot’s footprint would hit something, slow down or stop and replan. This is a short safety look-ahead, not a second planner.
6. **Push-through (house doors only):** when a closed or half-closed house door is the only route and it swings away from the robot:
   - Approach square to the door at 0.15 m/s and push with the torso.
   - Watch the door layer: the angle must keep increasing.
   - Abort if the door doesn’t move within 3 s, or if the robot tilts more than 20°.
   - Never push cupboard doors, the balcony slider, or a door that swings toward the robot.
7. **Recovery ladder,** when progress stops:
   1. Replan.
   2. Back up 0.3 m and look around (turn on the spot) to refresh the layers.
   3. Try the next-best route.
   4. Push-through, if the rules above allow it.
8. **Blocked:**
   - When the ladder is used up, stop and report `blocked`, naming the blocker (a change id or a door name) and showing it on the map.
   - Wait until the owner clears it, then retry automatically when the layers show it gone, or cancel. While waiting, re-look every 10 s.
   - A door that swings toward the robot is reported as `blocked: door <name> closed`.

**Gate:** a recording of each recovery step and one push-through, plus a blocked case with the owner clearing the box in the viewer.

## 5f: Scenario tests and evaluation

A scenario generator changes the house before or during each run. Everything is house-agnostic: it reads the scene and manifest, and places things only on free floor.

| Scenario | What changes | Expected result |
| --- | --- | --- |
| Moved furniture | 1–3 chairs, stools or small tables shifted 0.3–1.5 m or rotated | Replans around them and arrives |
| Floor objects | 1–5 boxes from 10 to 40 cm tall on the path or near it | Avoids every box, no contact |
| Doors at any angle | Every house door and the balcony slider at a random value within its range | Uses open doors, avoids half-open leaves, reports doors closed toward it |
| Mid-walk box | A box appears 1.5–2.5 m ahead during a walk | Stops or swerves without contact, then continues |
| Mid-walk door | A door swings partly shut during a walk (a scripted push) | Sees it, replans or pushes through if allowed, otherwise reports |
| Fully blocked | A box closes the only route to the goal | Ladder, then `blocked` within 30 s, naming the box; continues once it is removed |
| Unchanged house | Nothing added | No regression against 4f (at least 96%) and no phantom stops |

1. **Runs:** 100 random start and goal pairs per scenario, each run 3 times, all on the estimated pose, with the true pose for scoring only.
2. **Measures:**
   - success rate per scenario
   - contacts by class (new obstacle, house, movable part, plus how far the part moved)
   - falls
   - time to report `blocked`
   - number of replans, ladder steps used, pushes tried and pushes that worked
   - seconds per metre against the unchanged house
3. **Changes layer across tasks:** chain 5 tasks in one run with objects moved between them. The layer must keep what is still there and clear what was removed.
4. **Report:** a table per scenario, failure maps, and a flight-recorder file for every failure.

**Final gate:** the scenario table, plus a 2-minute recording of one task chain with moved furniture, a box and a half-open door.

## Acceptance checklist

The agent ticks each item with evidence (a table, plot, recording or flight-recorder file) in `docs/report.md`.

- [ ] Phase 4 merged into `main`; door names removed from `nav/` comments
- [ ] Flight recorder saves the last 30 s of every failed run
- [ ] Every evaluation case runs 3 times, and results are reported per case
- [ ] Speed-dependent ToF stop: the box test at 0.25 and 0.4 m/s stops without contact
- [ ] Camera-loss degraded mode: half speed after 2 s, stop with `degraded` after 10 s
- [ ] Narrow-robot trial compared with the current robot; owner decision recorded
- [ ] Doors tracked from depth: within 5° in view, slider within 3 cm
- [ ] Boxes 10 cm and taller detected; phantom count reported for the unchanged house
- [ ] The changes layer keeps what remains and clears what was removed, across a 5-task chain
- [ ] Push-through works on a house door swinging away, and is never tried on other parts
- [ ] Blocked cases are reported within 30 s, naming the blocker, and resume once it is cleared
- [ ] At least 95% success on reachable cases in every scenario, on the estimated pose
- [ ] Zero contacts with new obstacles, zero falls, no door moved more than 5° except by a deliberate push
- [ ] The unchanged house is at least 96% with no phantom stops
- [ ] No room names or coordinates from this flat in `sensors/`, `perception/` or `nav/`

## Agent working rules

1. Work on branch `phase-5-changing-home`. Stop at the gate at the end of each sub-step (5a to 5f) and wait for approval.
2. Nothing in `perception/` or `nav/` reads the true pose, true door angles or true object positions. Extend `tests/test_perception_no_truth.py` to cover doors and the obstacle layers.
3. Don’t retrain the walking policy. The 5b trial uses the existing legs policy unchanged.
4. Develop the obstacle and door layers on recorded logs first, then run them live.
5. Report each threshold as a tuning value with the run it was tuned on. Never tune on the final scenario seeds.
6. Keep code house-agnostic. The scenario generator reads the scene and manifest only.
7. Record decisions and their dates in `docs/decisions.md`.

**Out of scope:** opening doors by the handle (Phase 7), moving people or pets, pushing objects, objects under 10 cm, retraining walking, and real hardware.
