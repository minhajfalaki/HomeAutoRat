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
