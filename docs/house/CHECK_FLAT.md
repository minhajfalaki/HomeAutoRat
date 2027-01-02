# The flat against the house standard

Step 6b, 2026-12-31. The flat was put into the new form as a draft (`tools/house/flat_package.py`) and checked. **Result: refused, 51 errors, 52 warnings.** Nothing in the flat was changed. The robot works in it as before: the standard asks for more than today's programs need.

    .venv/Scripts/python.exe tools/house/flat_package.py
    .venv/Scripts/python.exe tools/house/check.py work/house_6b/flat --all

**Since 6d** the package is `houses/flat/`, marked `private` by the owner, and never committed. That settles the first two lines below: **49 errors**, 52 warnings, accepted by the owner for now. Check it with `.venv/Scripts/python.exe tools/house/check.py houses/flat --all`.

## Errors

| Count | Rule | What | True? | What it means | Way out |
| --- | --- | --- | --- | --- | --- |
| 1 | R3 | `visibility` is missing | yes | Nobody has said whether the flat is public or private | The owner decides, by 6d |
| 1 | R2 | Licence of the original model is `unknown` | yes | Allowed only in a private house | Goes away if the flat is private; otherwise the owner names the licence |
| 1 | S2 | 12.7 m² of floor outside the outline | yes | One floor slab lies under the whole model, also beyond the balcony railing. The balcony edge therefore does not show as a drop | Cut the slab at the outline, then mark the balcony edge in `drops` |
| 21 | C4 | Every drawer has a solid box behind its front that one cannot see, 31 to 49 cm deep | yes | Matters only when a drawer is pulled out: the camera sees a front, the robot bumps into a box | Add visible drawer boxes, or take the box away |
| 12 | C4 (8), C2 (4) | Inner sides of hollow cupboards are solid but not visible | yes | Matters only with the cupboard open | Add visible sides |
| 9 | C2 | Single pieces of the 4 cm collision boxes stand 51 to 61 mm off the surface | yes, just over the limit of 50 mm | Up to 1 cm too much, for example at walls, door frames and a mattress | Finer boxes there |
| 3 | C2 | Visible but solid only 59 to 76 mm further in: a door frame in the open bathroom, the frame of the balcony slider, a kitchen wall | yes | An arm could reach into the frame before anything stops it | Give the frames their own boxes |
| 2 | C2 | `balcony_slider_b` (53 mm) and `kids_room_drawer_02` (64 mm): solid beside what one sees | yes | Small | Correct the shapes |
| 1 | D7 | `living_door_02`: solid and visible leaf differ by 10 cm | yes | The cupboard door is the wrong size in the physics | Correct the shape |

## Warnings

| Count | Rule | What |
| --- | --- | --- |
| 16 | D9 | Parts without a `handle_site` |
| 8 | D7 | Solid and visible leaf differ by 2 to 4 cm, among them `door_01` and `door_06` |
| 7 | A1 | Could be glass by name or blending: five lamp globes, `Glass_Fluted`, and the light in the false ceiling. To be looked at |
| 7 | A3 | Large surfaces with no texture or a coarse one |
| 6 | D4 | All six room doors: between the closed leaf and the nearest solid wall are 10 to 12 cm, because the visible frame has no collision of its own |
| 5 | C7 | Four flat low things (8 to 28 cm high) that could be furniture or raised floor, and 4928 shapes without a `role` |
| 2 | C3 | 2.6% of what one sees and 42.6% of what is solid are more than 2 cm from the other: the 4 cm boxes |
| 1 | C6 | 5192 shapes, 5000 is the recommended limit |

## Where the robot can get to

All nine rooms are reachable from the start with the doors as they stand, which agrees with the tours it has walked. The picture is `work/house_6b/flat/report/floor_ground.png`.

## What is a draft

The outlines of the rooms are rough boxes. Five cupboard fronts without a known hinge are treated as part of the walls. The real package comes in 6d.
