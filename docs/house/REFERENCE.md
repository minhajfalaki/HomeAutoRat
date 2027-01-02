# The reference house and your flat, side by side (step 6e)

Runs of 2027-01-01, seeds 120-124, each run once, with no code changes during the check. The robot navigates on its simulated sensors. Decisions 214 to 222.

## Results

| | Reference house | Flat |
|---|---|---|
| Checker | 0 errors, 0 warnings, level 3 | 49 errors, 52 warnings (as in 6d, accepted there) |
| Reachable rooms reached | 34 of 35 passed, 35 of 35 arrived | 45 of 45 |
| Out-of-reach rooms: robot stayed out and said so | 20 of 20 | none in this house |
| Falls | 0 | 0 |
| Largest position error | 3.7 cm | 4.9 cm |
| Foot nearest to a stair or stair hole | 22 cm | no stairs |
| House changed during or before the walk | 10 of 14, no fall | 13 of 14, no fall |

The changes are one seed with two cases of each of seven kinds: too few for a percentage.

## Access report against the robot

| Place | Report | Robot |
|---|---|---|
| kitchen | reachable by pushing a door | 5 of 5 |
| bath, study, hall, living room, terrace, bedroom | reachable | 30 of 30 arrived; one bath walk touched a step at its start |
| utility room | door swings towards the robot | 0 of 5; straight walk 0 of 30 |
| sun corner | 12 cm step | 0 of 5; straight walk 0 of 30 |
| dressing room | 38 cm corridor | 0 of 5; straight walk 0 of 30 |
| walled-up closet | no opening | 0 of 5 |
| stairs | not for this robot | straight walk 0 of 30 |

In the straight walks the robot is sent at the place without map or planner. It fell in 58 of these 120 tries, which is why the planner must keep it away. Cross-check at two passable places, also without planner: sill 14 of 30, study step 12 of 30 got across, 3 falls. With the planner the robot crosses both.

## Every failure of the check

| Run | What happened | Kind |
|---|---|---|
| bath, seed 122 | Started 11 cm beside the 12 cm step and touched it while turning, then arrived | Fault of the test. The access tool keeps no margin beside high steps, so the start was allowed. No room's answer was wrong because of it |
| objects 0 | Arrived, but an arm moved the study door by 10 degrees | Limit of the robot: narrow doorway |
| doors 1 | Said "terrace door closed", expected "living room door" | Fault of the test: the robot had walked through the living room door, and the terrace door was open 6 cm |
| blocked 1 | Lost in the doorway while only 1.6 cm off | Assumption in the code. The leaf of the half-open door filled 36 to 81% of what the camera saw from there. Doors are not in the localisation map, so each of these points counted as a bad match |
| blocked 0 | A box stood behind the half-open living room door. The robot blamed the door and did not go on when the box was gone | Assumption in the code. It knew the door's angle correctly (45 degrees). Why it blamed the door is not traced |
| flat, mid_door 1 | Stopped at a door it could have pushed | Not looked into |

## Corrected before the check, for any house

Faults of the house: a cupboard door hit the wall, steel and ceramic had no texture.
Assumptions in the code: decisions 216 to 218.

## Corrected after the check

Both faults called "assumption in the code" in the table above (blocked 0 and blocked 1), for any house: decisions 224 to 226. Checked once on new seeds (130 to 132):

| | Reference house | Flat |
|---|---|---|
| Rooms | 11 of 11 | 9 of 9 |
| House changed during or before the walk | 24 of 28 | 27 of 28 |
| Falls | 0 | 0 |

In none of these 76 walks did the robot call itself lost. It named the right thing in 14 of 14 blocked walks and went on in 8 of 8 when the box was gone. No walk repeated the exact old situations (a box behind a half-open door, a door leaf filling the view); for those there are replays of the old failures and tests.

| Run | What happened | Kind |
|---|---|---|
| reference, furniture 130/1 | Stopped between a moved chair and the terrace door, said "blocked" | Gave up in a tight spot, though a way was free |
| reference, mid_box 130/1 | A 40 cm box appeared; the robot came to stand close beside it, said "blocked" | the same |
| reference, objects 130/0 | Said "blocked" 6 cm from the goal, with only the last turn missing | the same |
| reference, doors 131/0 | Arrived, but an arm moved the study door by 54 degrees | Limit of the robot: narrow doorway |
| flat, mid_box 130/1 | Arrived, but an arm moved the balcony door by 21 cm | Limit of the robot: narrow way |

## Open

- The robot gives up in a tight spot although a way is free (3 of 56 walks with changes). Not traced to one rule.
- After walking through the living room door, the robot believed a wrong door angle (5 to 12 degrees instead of 45).
- The "near" case of `tools/lost_test.py` needs a better place.
- The access tool's missing margin beside high steps.
- Ramps, upper storeys and the other limits in section 13 of `STANDARD.md`.
