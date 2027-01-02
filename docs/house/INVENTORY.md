# What the code needs from a house

Step 6a.1 of `SPEC_HOUSE_STANDARD.md` · 2026-12-31 · commit 2fd260e (file and line numbers are of that commit; what has been dealt with since is marked)

"Fixed" means tied to the owner's flat. "Step" is where Phase 6 deals with it.

## 1. What is read from a house at run time

| Needed | Read at | Standard |
| --- | --- | --- |
| Scene file | `sim/server.py:65`, `:548`, `sim/estimated.py:34` (**fixed paths**) | **done in 6d**: `sim/house.py` |
| Manifest | `sim/nav_bridge.py:36`, `sim/server.py:212-218` (**fixed path**) | **done in 6d**: `house.yaml` |
| Map for localisation | `config/nav.yaml:26`, `sim/estimated.py:58` (**fixed path**) | **done in 6d**: `build/map.ply` |
| Start place: site `robot_spawn` | `sim/server.py:106`, `web/src/sim.js:51`, `tools/09_robot_scene.py:29`, `tools/11_sensor_scene.py:127` | `start` |
| Moving parts: joint name = body name = part name | `sim/server.py:91`, `sim/nav_bridge.py:124`, `:152`, `web/src/scene.js:47` (node of the same name in the GLB) | `parts` |
| Doors one can walk through: `passage: true` | `sim/nav_bridge.py:122` | `parts[].passage` |
| Hinge line, range, start state | from the scene: `sim/nav_bridge.py:131`, `sim/scene.py:16-30` | `parts[]` |
| Collision shapes, group 3, off the robot | `sim/nav_bridge.py:232`; as boxes `:40` | `collision.json` |
| Visible surfaces, group 1, as meshes | `sensors/raycast.py:12`, `sim/nav_bridge.py:181`, `:199` | `visual.glb` |
| Glass: material alpha below 0.5 | `sim/nav_bridge.py:142`, `tools/build_reference_map.py:63` | `surfaces.glass` |
| Floor heights: tops of static boxes up to 5 cm | `nav/grid.py:136`, `sim/nav_bridge.py:259` | `level_changes`, collision |
| Narrow places where arms may touch: `nav_tight_passages` | `sim/nav_bridge.py:246` | **done in 6d**: `tight_passages.yaml` beside the house file |
| Furniture that can move | found by shape, not read: `tools/scenario_world.py` | `furniture` |
| Lamps | GLB material named `lamp_proxy`: `tools/06c_visual_mjcf.py:85` | optional |

`nav/`, `perception/`, `sensors/` and `robot/` name no room, door or file of the flat in their code. Confirmed.

## 2. Hidden assumptions in the running code

Checked with `tools/house/map_probe.py` where a result is given.

| # | Assumption | Where | What happens in another house | Step |
| --- | --- | --- | --- | --- |
| 1 | **There is floor everywhere.** Missing or lower floor counts as height 0 | `nav/grid.py:136-144` | **A route is planned straight across a 1 m hole, across stairs going down, and over an edge 10 cm lower.** Stairs going up do block | **done in 6c** (`nav/ground.py`) |
| 2 | One storey, floor at z = 0 | `nav/navmap.py:60`, `sim/server.py:375` (looks for floor from 0.5 m down), `config/nav.yaml:27` | Upper storeys are ignored; a robot cannot be placed there | later phase; ground floor only for now |
| 3 | No ramps: each shape has one height | `nav/grid.py:30-36` | A ramp 1 m long that rises 7 cm blocks the way | Done in 6e: reported as "ramp, which the robot's map cannot use yet". Not usable |
| 4 | Only boxes. Other shapes count as their bounding box | `sim/nav_bridge.py:46-48` | A triangular piece of 0.50 m² takes 1.04 m² on the map, a round table 0.64 instead of 0.50 | Done in 6e: round and convex shapes have their true outline (`sim/nav_bridge.py: outline`) |
| 5 | Narrow places are boxes along the axes | `nav/zones.py:58` | Cannot follow a wall at an angle. Doors and walls at an angle are handled in the code; not tested with the robot | 6e: a door and a wall at an angle tested with the robot, works. Tight passages stay along the axes |
| 6 | The robot starts facing +x | `tools/09_robot_scene.py:43`, `tools/11_sensor_scene.py:139` | `start.yaw` would be ignored | **done in 6d** |
| 7 | One map per process, whichever file is asked for | `sim/estimated.py:59` | **A second house in the same process silently gets the first one's map** | **done in 6d** |
| 8 | The camera's nearest distance is 1% of the size of the scene | `sensors/camera.py:87` | 23 cm in the flat. From a scene extent of 30 m on it passes the 30 cm where depth is used | **done in 6d**: always 23 cm, as in the flat |
| 9 | Moving parts never collide with the static house | `tools/09_robot_scene.py:46`, `tools/11_sensor_scene.py:141` | A wrong range goes unnoticed in the simulation, so the checker must find it | 6b |
| 10 | A joint starts at 0 = closed and opens one way only | `tools/06_build_mjcf.py:172` | A door that swings both ways is cut to one side | **done in 6d** |

## 3. The build: from the GLB to the scenes

`tools/build_all.sh` runs it and needs Blender. Fixed to the flat:

| Script | What is fixed |
| --- | --- |
| `02_crop.py`, `boundary.json` | outline of the flat within the floor of the building |
| `03_close.py`, `04_rename.py` | its doors and slider; its room names |
| `05_collision.py:18`, `:50`, `:93` | main door and balcony slider by name; everything above 2.4 m left out |
| `05b_boxes.py:102` | the start place is looked for at coordinates of its living room |
| `06_build_mjcf.py:58`, `:146`, `:220-223` | main door and slider by name; `door_` in a name means a house door |
| `08_web_meta.py:12` | drawer and flap recognised by name |
| `07_*.py`, `07_regions.json` | detection, run once and checked by the owner |
| `09`, `11`, `build_reference_map.py` | paths only |

Of these, 6d keeps what comes after the package (06, 06c, 08, 09, 11, the map) and makes it general. What comes before stays as the history of this one conversion.

## 4. Tests, tools and the web page

- **26 tracked files in `tools/`** name rooms or doors in their code: 22 Python scripts and `07_regions.json`, `boundary.json`, `meshopt_keep_origins.cjs`, `build_all.sh`. (The spec's first count was 29.)
- Test routes and goals with fixed places: `nav_eval.py:65-85`, `floor_walk.py:37-42`, `tour_walk.py:39-51`, `odom_walks.py`, `recovery_demo.py`, `lost_test.py`, `chain_demo.py`, `door_eval.py`, `sensor_record.py`. 6e needs a form of `nav_eval` that takes its goals from the rooms in `house.yaml`.
- `tools/scenarios.py` and `scenario_world.py` name nothing, but take the flat's scene path.
- Web page: file names in `web/scripts/sync-assets.mjs:13-17`, `web/src/scene_files.js:9-10`, `web/src/main.js:49`; the height at which the roof is cut away in `web/config.json` (`dollhouse`, 2.5 m), wrong for two storeys.

## 5. What the flat lacks for the standard

For gate 6b, where its result is explained line by line, and for 6d.

1. **It is already public.** The rule says a private house is never committed. The flat's model (`assets/apartment_visual.glb`, `model/*.xml`, the manifest) is in the public repository and on the web page. The owner has to mark it public or have it taken out.
2. No outlines of rooms and storey, no list of drops, no `sources`, no licence of the original model.
3. Five cupboard parts have no hinge line (`master_bedroom_door_01`, `hall_door_01`, `living_flap_01` to `03`). They do not move in the scene and have to be listed as `fixed`.
4. At least 29 parts have a shorter range in the scene than in the manifest (`model/range_clamps.json`). The package must hold the true range.
5. `master_bedroom_window_glass` is a collision shape that nothing shows: camera and range sensors cannot see it. The robot cannot get there.
6. `nav_tight_passages` says where **this robot's** arms may touch. That is about a robot, not about the house. It moves to a file of its own, for this robot in this house.
7. Collision sticks out up to 4 cm beyond what one sees, because of the 4 cm voxels. See STANDARD.md, section 12.
