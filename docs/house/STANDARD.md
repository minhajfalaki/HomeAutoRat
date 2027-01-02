# The house standard

Version 2 (`schema: 2`) · 2026-12-31 · **approved by the owner at gate 6a**

This says what a 3D model of a home must contain so that Roborat can walk, find its way and later train in it. It is written for people and for coding agents.

**It describes a house; it does not judge it.** Any layout is fine. A place the robot cannot reach is reported, not refused.

| Class | Meaning | Checker |
| --- | --- | --- |
| **Must** | Without it the files are wrong or the simulation cannot run | error |
| **Should** | Works without it, but less well | warning |
| **Described** | Any value is fine, but it has to be written down | goes into the access report |

Never write what a robot can or cannot do into a house. The checker works that out from the robot.

Check a house with `.venv/Scripts/python.exe tools/house/check.py houses/<name>` (`--json` for agents). It ends with a list of what no program can check. To make a house out of a 3D model: `docs/house/CONVERT.md`. `tools/house/sample_houses.py` writes a sound sample house and 26 with one fault each.

## 1. The package

```
houses/<name>/
  house.yaml        the description             docs/house/house.schema.json
  collision.json    solid shapes for physics   docs/house/collision.schema.json
  visual.glb        what people and the camera see
  build/  report/   generated, never edited

  visual_web.glb        optional: a smaller copy of the picture for the web page
  tight_passages.yaml   optional: where this robot's arms may touch. About the robot, so not in house.yaml
```

`tools/house/build.py <name>` makes `build/`: the scenes, the map for finding the position, and the web page's files. Then any program works in the house with `--house <name>`; without it, in the one named in `config/house.yaml`. `build/`, `report/` and private houses are kept out of git by `.gitignore`: **add a line for every private house.**

A complete small example is in `docs/house/example/` (without a `visual.glb`).

| Rule | Class | Requirement |
| --- | --- | --- |
| P1 | Must | `house.yaml` and `collision.json` fit their schemas. Unknown fields are errors; your own fields start with `x_` |
| P2 | Must | `visual.glb` is one glTF binary file with its textures inside |
| P3 | Must | Names are unique in the whole house: letters, digits, `_`, starting with a letter |
| P4 | Must | A part, a piece of furniture or an object has the **same name** in `house.yaml`, as `owner` in `collision.json`, and as node in `visual.glb`. All that moves with it is below that node |

## 2. Frame and start

| Rule | Class | Requirement |
| --- | --- | --- |
| F1 | Must | Metres and degrees. X and Y level, **Z up**, right-handed. The floor of the start storey is z = 0 |
| F2 | Must | `frame.scale_check`: at least one thing of known size with its measured size, within 5%. A door leaf is about 2.0 to 2.1 m high |
| F3 | Must | glTF has Y up. `visual.glb` is turned like this: X = x − X0, Y = Y0 − z, Z = y, with `frame.origin_gltf_xz: [X0, Y0]` |
| F4 | Must | `start`: storey, place and heading (degrees from +X towards +Y), on free, level floor |

All positions are in this frame, with every moving part **closed**.

## 3. Storeys, floor and drops

| Rule | Class | Requirement |
| --- | --- | --- |
| S1 | Must | `storeys`: name, `floor_z`, `outline`, and `holes` where the floor is open. A flat is one storey. Balconies belong to it |
| S2 | Must | Floor collision wherever one can stand, and none where there is no floor. Its height is true to **5 mm** |
| S3 | Must | Every height change of more than **3 cm** that one could step or fall down is marked: as a flight (section 4), a `level_change`, or a `drop`. Measured in the model, whatever stands beside it |
| S4 | Described | `level_changes`: every sill, threshold, raised or sunken floor and ramp from 5 mm on, with outline and height. For a sill or threshold the height is that of its highest point |
| S5 | Must | `drops`: the edge as a line, its depth, and what guards it (`none`, `railing`, `wall`) |

An outline is a list of corner points `[x, y]`, in order; the last joins the first. Outlines are true to 5 cm; heights and collision carry the exact values.

## 4. Stairs

| Rule | Class | Requirement |
| --- | --- | --- |
| T1 | Must | Each straight run is one entry in `stairs`. `from` is its **lower** end, `to` its upper end: a storey, a landing, or `outside` if it leaves the model |
| T2 | Must | `steps` counts the **rises**. The last rise ends on the floor above, so there are `steps` − 1 treads. `steps` × `rise_m` is the height between the two ends, true to 1 cm |
| T3 | Must | `going_m` (depth of one tread), `width_m`, `outline`, `up_dir` (direction of climbing) |
| T4 | Must | Each tread has its own collision shape with its true height, named `<flight>_step_<k>`, k = 1 from below. No ramp instead |
| T5 | Must | `landings`: name, z, outline. They have floor collision |
| T6 | Must | Curved or winding flights: `kind` says so, and `treads` lists each tread's outline and height, because going and direction change |
| T7 | Described | Railings, open risers, how far a tread sticks out over the one below (`nosing_m`) |

For the robot of today every flight is a no-go area. With T1 to T7 a later phase can add climbing without converting the house again.

## 5. Collision shapes

| Rule | Class | Requirement |
| --- | --- | --- |
| C1 | Must | Only `box`, `cylinder` and `convex` (4 to 64 points; their hull is the shape). Never the visual mesh |
| C2 | Must | Up to 1.2 m above each floor, collision and visible surface are nowhere more than **5 cm** apart, in either direction |
| C3 | Should | The same within **2 cm** |
| C4 | Must | Every shape shows: no collision without something visible, glass included, and nothing solid without collision |
| C5 | Must | No gaps in walls and furniture that are not in the real house |
| C6 | Should | At most **5000 shapes** in all |
| C7 | Should | `role` on static shapes: `floor`, `wall`, `ceiling`, `step`, `furniture`, `other` |

C2 leaves out things thinner than 1 cm (cloth, cables, leaves of plants). List those that hang in the way in `notes`.

## 6. Moving parts: doors, cupboards, drawers

| Rule | Class | Requirement |
| --- | --- | --- |
| D1 | Must | Each has its own entry in `parts`, its own shapes and its own node |
| D2 | Must | `kind`: `hinge`, `slide`, or `fixed` for one that does not move or whose hinge is unknown |
| D3 | Must | `pivot` (a point on the hinge line, or the middle of a sliding part), `axis`, `open_sign`, `range`, `initial_value`. The value 0 is **closed**; turning about `axis` × `open_sign` by a positive value opens it. A door that swings both ways has a range such as `[-90, 90]` |
| D4 | Must | Closed, it fills its opening and touches nothing. Over its whole `range` it passes through nothing fixed. If something is in its way, shorten the range |
| D5 | Must | `passage: true` on every door one can walk through, also when it is `fixed`. Left out means no |
| D6 | Must | `mass` (kg), `damping`, `frictionloss`. Values from the table below are listed by name in `defaults`. Optional: `inertia` (kg·m², about the middle of the leaf, along x, y, z); without it, that of a uniform leaf |
| D7 | Must | Collision has the leaf's true size and thickness, glass too. **The leaf is the first shape of the part in `collision.json`**; handles and drawer boxes follow |
| D8 | Must | `swing.status: needs_review` where the swing could not be seen. **Ask the owner; never guess**. `proven`: the model itself shows it; `approved`: the owner said so |
| D9 | Should | `handle_site`, the middle of the handle, and `material` |
| D10 | Described | `latch`, `closer`, `lock`, `break_force`. `null` means not known. Reserved for Phase 7 |

A folding door is two parts; the second names the first as its `parent`. The code cannot use that yet.

| Default | Mass | Damping | Friction loss |
| --- | --- | --- | --- |
| Inner door, wood | 12 kg per m² of leaf | 0.5 N·m·s/rad | 0.5 N·m |
| Door or panel, glass | 25 kg per m² | 0.5 | 1 N·m |
| Sliding door, any material | as above | 0.5 N·s/m | 0.02 of its weight: 0.2 N per kg |
| Cupboard door | 10 kg per m² | 0.5 | 0.2 N·m |
| Drawer | 2 kg, empty | 0.5 N·s/m | 1.5 N |

The values for wood and drawers are those of the flat (cupboard doors: its median). Glass is 10 mm thick at 2500 kg/m³. None has been measured on a real door. The friction losses are estimates (docs/decisions.md 250); without any, a door glides on for metres after a light touch.

## 7. Appearance

| Rule | Class | Requirement |
| --- | --- | --- |
| A1 | Must | Every see-through material is listed in `surfaces.glass` and has `alphaMode: BLEND` with an alpha below 0.5 in `visual.glb`. No other visible material does |
| A2 | Should | Mirrors are listed in `surfaces.mirror` |
| A3 | Should | Large plain walls and floors have a natural fine texture, about 1000 pixels per metre. The camera measures depth from it, and the robot finds its place by it: a house that passes with this warning may still be hard to walk through |

## 8. Furniture and loose objects

| Rule | Class | Requirement |
| --- | --- | --- |
| O1 | Should | `furniture`: chairs, stools and small tables that a person moves are entries of their own, not part of the walls |
| O2 | Should | `objects`: `size_m`, `mass`, `friction`, and a resting place `pos` that is not inside something else |

## 9. Rooms, source and privacy

| Rule | Class | Requirement |
| --- | --- | --- |
| R1 | Must | `rooms`: name, storey, outline. Names are data; no code may depend on them |
| R2 | Must | `sources`: where the model and the textures come from, and their licence. `unknown` is allowed only in a private house |
| R3 | Must | `visibility`: `public` or `private`. A private house is never committed or published |

## 10. Levels

The checker gives the highest level whose needs are met. A house need not be complete to be useful.

| Level | Enough for | Needs |
| --- | --- | --- |
| 1 | Walking and finding the way | Every Must rule. Cupboards may still be part of the walls |
| 2 | A home that changes | Level 1, and O1 |
| 3 | Training household skills | Level 2, cupboards and drawers as parts, O2, D9, `latch` known, and masses that are not defaults |

## 11. The access report

The checker lists every room, and every area cut off from the start, as **reachable**, **reachable by pushing a door** (which one), or **not reachable** with the reason: too narrow, step too high, stairs, drop, door swings towards the robot, no way there. A house with unreachable rooms passes.

## 12. Where the numbers come from

Measured in step 6a with the robot used today (`legs_tucked`) and the owner's flat. 24 runs per height on development seeds 50-53, then 24 on check seeds 60-63. The values were written down before the check.

**Drops, 3 cm** (the spec proposed 5 cm). Runs without a fall, stepping down an edge it does not know of, up to 30° off square:

| Height | 26 mm | 35 mm | 45 mm | 50 mm | 55 mm | 65 mm | 80 mm | 100 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Development | 24 of 24 | 24 | 22 | 15 | 21 | 7 | 6 | 1 |
| Check | 24 of 24 | 24 | 24 | 20 | 18 | 11 | 4 | 1 |

At 5 cm it falls in 13 of 48 runs. With a limit of 5 cm such edges could stay unmarked.

**Floor height, 5 mm** (confirmed). Tiles that differ by up to 20 mm caused no fall in 48 runs; at 30 mm, 4 falls. Steps **up** are more delicate. Runs that got over an edge the robot does not know of:

| Height | 10 mm | 16 mm | 20 mm | 26 mm | 30 mm | 35 mm | 40 mm | 45 mm | 50 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Development | 24 of 24 | 24 | 20 | 19 | 16 | 11 | 8 | 4 | 0 |
| Check | 24 of 24 | 23 | 20 | 16 | 17 | 14 | 8 | 2 | 0 |

Up to 20 mm it stops at the edge instead of falling. So an error of 5 mm at a 16 mm step already changes the result. The planner also treats 5 mm and more as a step. In use, the robot crosses known steps squarely, which works much better: 0 falls in 300 at 26 mm (Phase 5f).

**Collision against what one sees, must 5 cm, should 2 cm** (the spec proposed 2 cm as a must). In the flat, seen from all places the robot can reach:

| | within 1 cm | 2 cm | 3 cm | 4 cm | 5 cm |
| --- | --- | --- | --- | --- | --- |
| Visible surface to nearest collision shape | 96.2% | 97.3% | 98.7% | 99.1% | 99.6% |
| Collision shape to nearest visible surface | 38.8% | 56.8% | 75.4% | 97.0% | 99.4% |

With 2 cm as a must, the flat would fail almost everywhere, although the robot navigates it. The cause is its 4 cm voxels. It costs room: up to 4 cm on each side of a passage. A house made of plain boxes reaches 2 cm easily. The remaining 0.4% and 0.6% are single places; the checker will name them.

**Shapes, 5000.** The physics alone, with the robot walking:

| Shapes | 0 | 1000 | 2000 | 5000 | 10000 | 20000 | 40000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Times real time | 11.9 | 7.7 | 6.5 | 4.2 | 2.7 | 1.6 | 0.9 |

The flat, with 5192 shapes and 77 moving parts, runs at 2.6; without its static shapes at 5.7; with its parts fixed at 3.4. It is slightly above the limit and would get a warning. This is one computer and one robot, without cameras; it is not a measurement for training on a GPU.

**Set by judgement, not measured:** F2 (5%), T2 (1 cm), outlines (5 cm), A3 and the defaults of section 6. The goal of 90% successful navigation in the spec is a goal, not a measurement.

Repeat: `tools/house/step_bench.py`, `surface_gap.py`, `shape_speed.py`, `map_probe.py`.

## 13. What the code cannot do yet

The standard allows these, the code does not handle them. `docs/house/INVENTORY.md` has the places.

- **Holes, edges and stairs are no-go areas since step 6c.** The planner keeps the robot's full width and 10 cm from every edge that no wall or railing guards. The robot knows them only from the house model: no sensor looks for a hole that is missing there.
- Upper storeys, folding doors, doors that swing both ways.
- Ramps that rise more than a step the robot can take: the map knows one height per shape, so the place behind counts as not reachable. The access report says "ramp".
- Tight passages (`tight_passages.yaml`) are boxes along the axes. Doors and walls at an angle work.
- Round and convex shapes have their true outline on the map since step 6e. A slanted box that is not upright still counts as its bounding box.
- `furniture` and `objects` in `house.yaml` are in the map the robot finds its position with, where the package puts them. A chair that was moved is handled as a change.
- A glass sliding door: what the camera sees through its moving pane is not left out when the robot finds its position, as it is for fixed glass. Right before such a door it can get fewer position fixes.
