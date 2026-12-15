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
- **Blocked joints:** `living_door_02`, `kids_room_door_07` and `kids_room_door_10` can barely move (range under 0.06 deg: something static or a neighbouring front is in the way, or the part is mis-detected). Needs a visual check, then fix, retype or remove.
- **Static parts with no pivots:** `master_bedroom_door_01`, `hall_door_01` and `living_flap_01..03` are left fixed (no hinge/axis in the manifest) and are not in the MJCF. Pivots need to be decided before they can be articulated.
- Door swing directions and `door_02` (limited to 47.5 deg) / `door_04` (69.8 deg) are still `needs_review`.
