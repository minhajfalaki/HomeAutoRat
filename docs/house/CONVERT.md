# Converting a 3D model into a house

For a coding agent that is given a 3D model of a home and knows nothing about this project. The result is a folder `houses/<name>/` that `tools/house/check.py` passes.

Read `docs/house/STANDARD.md` first: it says what the result must contain. This guide says how to get there. The form of the files is in `docs/house/house.schema.json`, `collision.schema.json` and the small `docs/house/example/`.

Run everything from the root of the repository, with `P=.venv/Scripts/python.exe`.

## The three rules

1. **Measure, do not guess.** Every number comes from the mesh. Every door, hinge, pane and stair you name has a picture that shows it.
2. **What the model does not show, ask the owner.** See "What to ask". If nobody can answer now, write the question down, take the safe value given there, and go on.
3. **Never touch the raw file, and never edit the three result files by hand.** Write one script, `houses/<name>/convert.py`, that makes them from the raw file. You will run it twenty times.

## 1. What you can start from

| Input | What to do |
| --- | --- |
| GLB, not compressed | Use it as it is |
| OBJ, FBX, .blend, glTF, compressed GLB, PLY, STL, USD | `source tools/env.sh` (or set `BLENDER`), then `"$BLENDER" -b --factory-startup -P tools/house/to_glb.py -- in.fbx out.glb`. Read its last line: unit, and what was hidden |
| IFC | Turn it into GLB with IfcConvert (IfcOpenShell) or Blender with Bonsai. Neither is part of this project, and this way has not been tried. Keep the names: IfcDoor, IfcStair, IfcSlab and IfcSpace say what things are, and IfcDoor's `OperationType` says how a door swings |
| A scan (photogrammetry, lidar) | One skin with holes, no separate parts, doors frozen as they stood. Do not use its mesh for collision. Use `look.py plan` at several heights as a drawing, and build walls, floor and furniture by hand from it (`box`, `slab`, `prism`). Doors: one leaf by hand per doorway, also visible (`show`). Not tried yet; expect level 1 |

Put the raw file where git does not see it (`work/`). Ask first whether the house is private: then add `houses/<name>/` to `.gitignore` **before** anything else.

## 2. The tools

`tools/house/look.py` looks, `tools/house/convert.py` builds. Both know the raw mesh as numbered **pieces**: loose parts, joined by shared edges. Numbers stay the same as long as the raw file does.

```
$P tools/house/look.py list raw.glb                                     # size, materials, pieces and what they could be
$P tools/house/look.py list raw.glb --near 2.1 0.5 1.0                  # all pieces within 1 m of a place
$P tools/house/look.py plan raw.glb --z 1.0 --out work/plan.png         # cut at 1 m, with piece numbers; --window X0 X1 Y0 Y1 zooms in, --px sets pixels per metre
$P tools/house/look.py view raw.glb --eye 1 1 1.6 --at 3 2 1 --out a.png --ids 12        # a picture, piece 12 in red, glass light blue
$P tools/house/look.py part houses/x hall_door --out door.png           # a finished part: closed, half, open
```

Once you know the frame (step 3), add it to every call on the raw file: `--scale .01 --origin 3.2 -1.0 --z0 .4` (`--turn`, `--lying`). **Look at the pictures you make**; the list alone misleads: "could be" goes by size only, and `not a box` means the corners matter (`src.pieces[i].V`).

The script:

```python
import sys; sys.path.insert(0, "tools/house")
from convert import Package, Source

src = Source("work/raw.glb", scale=.01, origin=(3.2, -1.0), z0=.4)     # metres, Z up, floor at 0
h = Package(src, "houses/x")
find = lambda *b, **k: src.find(b[:3], b[3:], **k)                     # pieces within x0 y0 z0 x1 y1 z1

h.part("hall_door", leaf=[12], more=[13, 14], room="hall", pivot=[1.20, 3.05, 0], open_sign=1, range=(0, 88), handle=[2.0, 3.1, 1.03], passage=True, swing="proven", evidence="hinges at the left edge, picture door.png")
h.slab([[0, 0], [5, 0], [5, 4], [0, 4]], z=0, holes=[])                # floor: always by hand
h.solid([3, 4, 5], role="wall")                                        # shapes that follow these pieces
h.thing("chair_1", [40, 41], mass=4.5)
h.write(dict(                                                          # all of house.yaml except parts, furniture, objects
    schema=2, name="x", title="...", visibility="private", units="metres / degrees",
    sources=[{"what": "model", "from": "...", "licence": "..."}],
    frame=dict(origin_gltf_xz=[0, 0], scale_check=[dict(what="height of the leaf of hall_door", expected_m=2.04, measured_m=2.038)]),      # always [0, 0]: write() puts visual.glb into the house frame
    start=dict(storey="ground", pos=[2, 1.5], yaw=0),
    storeys=[dict(name="ground", floor_z=0, ceiling_z=2.6, outline=[[0, 0], [5, 0], [5, 4], [0, 4]], holes=[])],
    rooms=[dict(name="hall", storey="ground", outline=[[0, 0], [5, 0], [5, 4], [0, 4]])],
    level_changes=[dict(name="balcony_sill", storey="ground", kind="sill", outline=[[1, 0], [2, 0], [2, .1], [1, .1]], height_m=.02)],     # kind: sill | threshold | raised | sunken | ramp
    drops=[dict(name="balcony_edge", storey="ground", line=[[0, 0], [5, 0]], depth_m=None, guard="railing")],                             # guard: none | railing | wall
    stairs=[], landings=[], surfaces=dict(glass=["pane"], mirror=[], floor_friction=.8)))
```

`docs/house/example/house.yaml` has a flight of stairs as well. `what` in `sources` is one of `model`, `textures`, `objects`, `measurements`.

Names must be unique. `name="x"` becomes `x_1`, `x_2`, ... when a call makes several shapes, so do not use `x_1` yourself.

| Call | For |
| --- | --- |
| `solid(ids, role, name=)` | Collision of what stands still. Picks by itself: a box, a convex solid, exact upright solids for walls at any angle, else small boxes (`cells`), up to 2 cm off, which it says. **Any `cells` beside a door or drawer will touch it:** use `frame`, `block` or `box` there |
| `block(ids, role)` | One box round all of them: an oven, a closed cupboard at level 1 |
| `frame(ids, leaf)` | A door frame as two posts and a lintel, 3 mm off the closed leaf |
| `slab(outline, z, holes)` | Floor, landing, ceiling. Any outline |
| `box(x0, x1, y0, y1, z0, z1, role, show=)` | By hand. `show="name of a material"` makes it visible too, for what is missing in the model |
| `stairs(name, start, up_dir, steps, rise, going, width, z0)` | A regular straight flight as solid blocks; gives back its outline. `start`: middle of the front edge of the first tread |
| `add(shape, owner, role, name)` | Any shape of `collision.json`, such as `prism(...)` or `dict(type="convex", pos=[x, y, z], points=[...])` for a sloping rail |
| `part(name, leaf, kind, more, room, storey, pivot, axis, open_sign, range, start, material, weight, handle, passage, mass, swing, evidence)` | What moves. Without a handle: `handle_count=0` |
| `thing(name, ids, kind="furniture" or "objects", mass=, friction=)` | What is loose |
| `src.bodies(ids)` | Joins scraps whose corners agree to 1 mm: for a node that `list` calls "in scraps" |
| `src.trim(ids, z0, z1)` | Ends pieces at a height: a leaf that the model sinks into the floor or the lintel. Leave 3 to 5 mm of air |
| `src.cut(ids, lo, hi)` | Takes the triangles in a box out as a new piece: a leaf joined to its frame |
| `src.turn(ids, pivot, degrees)`, `src.move(ids, by)` | Closes what the model shows open |
| `h.drop(ids, why)`, `h.no_solid(ids, why)` | Not in the picture at all; visible but not solid |
| `h.colour(name, rgba)` | A new plain material |

`write` ends with the pieces that are visible but have no collision and no reason. Bring that list to zero; scraps of no use to anybody (screws, folds, hidden faces) go to `no_solid` with that reason.

## 3. The order of work

Go in this order. Each step has a check; do not go on before it holds.

**1. Frame.** `list`, then `plan` at 1.0 m. Which way is up? What is the unit (a 205 long door is in centimetres)? Where is the floor one stands on: not the lowest point, which is often the underside of the slab.
*Check:* in the house frame a door leaf or its opening is 2.0 to 2.1 m high, a kitchen top 0.85 to 0.95 m, a stair rises 0.15 to 0.20 m per step. Two of them agree. The floor is at z = 0.000. If nothing of known size is there, ask.

**2. Inventory.** Views from eye height (1.6 m) in the middle of every room, in four directions, and plans at 0.1, 1.0 and 1.9 m. Write a list: rooms, doorways, doors, panes, steps, stairs, edges one could fall from, furniture, lamps.
*Check:* every opening in the plan at 1.0 m is on the list as a door, an open doorway or a window. The plan at 0.1 m shows sills and low steps the other one hides.

**3. Moving parts.** One after the other, section 4. Doors one walks through first.
*Check:* `look.py part` for each: closed it fills its opening, open it stands where a real one would.

**4. Floor, steps, edges, stairs.** Section 5.
*Check:* measure the height of each floor in the mesh, to 1 mm, and compare it with your slab.

**5. Everything that stands still.** Walls, windows with their glass, frames, ceiling, then built-in furniture.
*Check:* `write` names no forgotten piece.

**6. house.yaml.** Rooms, storeys, glass, sources, start place on free level floor.

**7. The checker.** `$P tools/house/check.py houses/<name>`. It works in stages and stops at the first that fails. Correct the cause in your script, never the symptom in the files. Repeat until it says PASSED, then read the warnings and the list "Not checked by the program", and look at `report/floor_<storey>.png`: does the plan look like the house? Does the access report name rooms as unreachable that a person would simply walk into? Then an opening is closed or a door has the wrong width.

**Warnings that may stay:** S5 "no edge was found" for a strip only a few centimetres deep behind a closed door or a floor-length window; D8 for a swing nobody has confirmed; A3 for plain walls. Say so in the hand-over.

**Passing is not walking.** The checker tests the house, not the robot's eyes. The robot finds its place with a camera that needs texture: in large plain rooms, and where it sees only floor or only one wall, it can call itself lost although the house is right. Do not invent a texture to hide A3; ask for better pictures or a surface from a free library, and list it under `sources`.

**What level to expect.** A bare model ends at level 2: level 3 needs latches and real weights, which no mesh shows. Level 2 is given by the program as soon as there is a `furniture` list, and `write` always makes one. Whether every chair is really on it, only you can see: if chairs or small tables are still in the walls, call the house level 1.

The report draws only the storey of the start. For the others use `look.py plan houses/<name>/visual.glb --z <floor + 1>`.

**8. Hand over.** What the house contains, each open question, each default used, the pictures of all doors.

## 4. Recognising and proving

**A door leaf** is a flat upright piece, 0.55 to 1.1 m wide, 1.9 to 2.3 m high, 1 to 7 cm thick, in or beside an opening. Frames and wall ends have the same size in a list: a frame is hollow in a view, a leaf is not. Double doors are two parts: each has its hinge at its outer edge; leave 3 mm between them. Two leaves side by side with the handle of only one, or hinges where they meet, may be a folding door: ask, and see `parent` in the standard.

**Open or closed in the model?** In the plan at 1 m a closed leaf lies in the wall, an open one sticks out from one end of the opening. Turn an open one closed with `src.turn` about its hinge, and give the angle it had as `start`. All positions in the package are those of the closed house.

**The hinge side**, in the order of how much each proves:
1. The model shows the leaf open: the hinge is at the end that touches the frame. This also proves the way it swings.
2. Hinges are modelled: small cylinders or plates at one edge, usually two or three above each other. The side they stick out on is the side the door opens to.
3. The handle: the hinge is at the opposite edge.
4. Weakest of all: the leaf lies flush with one side of the wall and not the other: it opens to the side it is flush with. A stop (a thin strip of the frame behind the leaf) is on the side it does **not** open to.

If 4 and "into the room it belongs to" (section 6) disagree, follow 4 and say so in `evidence`. It stays `needs_review`.

Hinge side and swing side are two questions, and both need an answer:

| `swing` | When |
| --- | --- |
| `proven` | Proof 1 or 2: the model itself shows both |
| `approved` | The owner said so |
| `needs_review` | Everything else, also when 3 and 4 agree: very likely right, still to be asked. It is a warning, not an error |

`evidence` says what you saw.

**Walled-in space, blank panel.** A space without a door is a room like any other: the report will call it unreachable. A framed panel without handle or hinge is a door only if there is a frame: `fixed`, `passage=True`, and ask.

**`pivot` and `open_sign`.** The pivot lies on the leaf's edge, on the face it opens towards (not in the middle of its thickness: the corner would cut into the frame). Seen from above, `open_sign=1` opens against the clock. Look at the picture from `look.py part`; a wrong sign shows at once.

**`range`.** Try 0 to 90. The checker says at which angle the part hits something fixed: end just below it. A leaf may reach up into the visible lintel by a few millimetres in the model: `src.trim` it, do not cut the wall.

**A sliding door**: two parallel leaves on rails, or one in front of a wall. The pane that stays is static, not a part. `kind="slide"`, `axis` along the rail, range in metres. Which of two panels moves, and whether both do: look for the handle; else ask.

**Drawers and cupboard doors**: fronts 1.5 to 2.5 cm thick with a gap of 2 to 5 mm around them. The handle near the top middle and a wide, low front: drawer. A handle at a side: door, hinge opposite. If the model has no drawer box, leave its collision out as well. `range` of a drawer: three quarters of its depth, unless the model shows more. For level 1 they may stay part of the furniture.

**Glass.** Materials with alpha below 1, or with transmission, or with a name like glass, and panes in window openings that are painted grey, blue or white. Look through them in a view: see-through is drawn light blue. A pane in an opaque material is a question for the owner. In the result every glass material is listed in `surfaces.glass` and has `alphaMode: BLEND` with alpha below 0.5; change it in the script: `src.materials[i]`. It needs collision like a wall. Mirrors look like a second room or a plain grey sheet on a wall.

**Stairs.** In a cut from the side or in the list: level pieces 0.2 to 0.35 m deep, each 0.15 to 0.20 m above the last. Count the **rises**: the last one ends on the upper floor, so there is one tread fewer.

## 5. Floors, drops and stairs by hand

Never take floors from `solid`: 5 mm matter there. Measure and use `slab`.

- An outline comes from the corner points of the mesh, not from its size in the list: rooms are not always rectangles.
- Storey floor: one slab with its top at 0, holes where stairs go down, cut off at the outside of the walls. Under a balcony it ends at the edge, not beyond the railing.
- Each floor height that differs by 5 mm or more, each sill and threshold: its own slab, and an entry in `level_changes`.
- An edge of more than 3 cm that one could fall down: `drops`, also behind a railing. Stairs going down need a hole in the storey and the flight; the flight marks its own edges.
- **Where the model simply ends** (behind the front door, at a cut balcony): that edge is a drop as well, `depth_m: null`. Floor and outline end at the outer face of the wall.
- Straight and regular flight: `stairs()`. If the treads are clean pieces of their own, better `h.solid([piece], "step", name="<flight>_step_3")`: exact, and open below if the model is.
- Measure every rise. If they differ by more than 5 mm, list the real heights in `treads` (outline and z of each), which a `straight` flight may have too; `rise_m` is then the mean. `width_m` is the full width of the outline, also if the flight narrows. The outline goes from the first rise to the last tread; how far a tread sticks out goes into `nosing_m`, not into the outline.
- Treads that stick out over the one below: two prisms per tread. `<flight>_step_<k>` is the tread itself, thin, with its nosing; `<flight>_step_<k>_body` the block under it, without. The outline follows the bodies.
- Where a flight meets a landing, cut the last tread at the landing's edge: two shapes at nearly the same height in one place make an edge that is not there.
- Floor-length windows and doors that stay shut: a drop behind them is `guard: wall`, if the pane or leaf has collision.
- Steps with closed fronts that one can see from below need the fronts as thin upright boxes.
- Is the top one a tread or already the floor above? If floor goes on behind it, it is the floor and counts as the last rise only. If the model ends there, count it as a tread, add one rise, `to: outside`, and ask. Anything that turns: one `prism` per tread, named `<flight>_step_<k>`, kind `winding`, with `treads`; landings as `slab`. `kind` may also be `curved`.
- Below a flight is furniture space or a cupboard, and the robot can get in there. Make the treads thin (`prism(P, z - thickness, z)`) if one can see under them, blocks if not.
- An end that the model does not show is `outside`: `to` for the upper, `from` for the lower one. Then the lower end is one rise below the lowest tread.
- The edge of a landing needs no drop if a railing or the flight is there; `drops` name a storey.
- No ceiling in the model: leave it out, say so. The robot does not need it.

`from convert import prism` gives `h.add(prism(P, z0, z1), "static", "step", name)`, P a convex outline.

## 6. What to ask the owner, and the safe value until then

| Question | Ask when | Until answered |
| --- | --- | --- |
| Public or private? | always | `private`, and in `.gitignore` |
| Where is the model from, which licence? | always, unless the file says so | `unknown`, possible only for a private house |
| How large is it really? | nothing of known size is there, or two known sizes disagree | stop: everything else depends on it |
| Which way does this door open? | you see the leaf but not the swing | `needs_review`, opening into the room it belongs to |
| Where is the hinge? | neither hinge, handle nor open leaf | `kind="fixed"`, with `passage=True` for a door |
| Is there a door in this opening? | a frame without a leaf | no leaf; mention it |
| Which panel slides? | two panels, no handle | the one on the room side, `needs_review` |
| Is this pane glass, is this a mirror? | opaque material in a window, or a blank sheet on a wall | as it looks in the model |
| What is beyond this door? | the model ends there | nothing: outside the storey outline |
| How deep is this drop? | the model shows nothing below | `depth_m: null` |
| Latches and real weights? | only for level 3 | `latch: null`, default weights |

## 7. Default weights and friction

For parts see STANDARD.md, section 6; `part(..., weight="wood" | "glass" | "cupboard" | "metal" | "drawer")` fills them in and lists them in `defaults`. Metal doors: 20 kg per m², friction loss as for glass.

For loose things: volume of the solid material times its density, or the weight of a usual one. None of these values was measured here.

| Material | kg per m³ | Friction against a floor |
| --- | --- | --- |
| Wood, board | 650 | 0.5 |
| Steel | 7800 | 0.4 |
| Glass | 2500 | 0.4 |
| Ceramic, stone | 2400 | 0.5 |
| Plastic | 1000 | 0.4 |
| Upholstery, cushions | 50 | 0.6 |
| Rubber feet | | 0.8 |

Usual ones: dining chair 4 to 6 kg, office chair 12, stool 3, small table 8 to 12, floor lamp 4, armchair 25, mug 0.3, full bottle 0.8.

## 8. Known mistakes

From the first house that was converted for this project, and from the trials of this guide.

| Mistake | What came of it | Instead |
| --- | --- | --- |
| Floors from a voxel grid | A 16 mm step vanished, a 26 mm sill became 40 mm; the robot stumbled | Slabs by hand, heights measured |
| One slab under everything | The edge of the balcony did not show as a drop | Cut it off at the outline |
| Glass not marked | The robot took what its camera saw behind a pane for free space | List every pane |
| Shapes nobody can see | The robot stopped at nothing | Every shape shows, every pane too |
| Door frames without collision | 10 cm gaps beside closed doors, arms reached in | `solid` the frames as well |
| Leaf size guessed from the opening | The solid leaf was 10 cm off the visible one | Take the leaf's own piece |
| Hinge guessed from the handle alone | The swing side stayed unknown, doors opened into walls | Two questions, two answers |
| Solid boxes behind drawer fronts | The robot ran into something invisible | Box only if it is visible |
| The same triangles several times in the file | Nothing holds together, thousands of pieces | `Source` leaves exact copies out; `src.bodies` joins near ones |
| Leaf sunk into the floor | The closed door "sticks 20 mm into the floor" | `src.trim` before `part` |
| Floor outline taken from the size of a piece | 0.7 m² of floor in the wrong place | Corner points |
| Neighbouring flat or corridor still in the model | Rooms that are not part of the home | `drop` them, and say so |
