#!/usr/bin/env bash
# Rebuild everything downstream of the APPROVED manifest (model/articulations.yaml):
#   raw GLB -> crop -> close doors -> clean -> articulate -> compress  => assets/apartment_visual.glb
#   articulated GLB -> collision data -> MJCF -> validate              => model/apartment*.xml
# Detection (tools/07_*.py) is a one-off, human-reviewed step (gate 2) and is NOT re-run here.
# Needs tools/env.sh (BLENDER=...), python with pyyaml/numpy/scipy/trimesh/mujoco, node 22.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/env.sh
W="$PWD"; mkdir -p work/s
run() { "$BLENDER" -b -P "$@"; }
RAW="${1:-raw/apartment_walkthrough.glb}"
if [ ! -f work/apartment_clean.glb ] || [ "${REBUILD_BASE:-0}" = 1 ]; then
  run tools/02_crop.py  -- "$RAW" work/apartment_cropped.glb
  run tools/03_close.py -- work/apartment_cropped.glb work/apartment_closed.glb
  run tools/03b_clean.py -- work/apartment_closed.glb work/apartment_clean.glb
fi
python tools/04_rename.py
python tools/manifest_json.py
run tools/04_articulate.py -- "$W/work/apartment_clean.glb" "$W/work/s/manifest.json" "$W/work/apartment_articulated.glb" "$W/docs/articulation_log.md"
python - <<'P'
import json,re
m=json.load(open("work/s/manifest.json")); names=[p["name"] for p in m["parts"] if p.get("kind") in ("hinge","slide")]
open("work/s/movable_re.txt","w").write("^("+"|".join(map(re.escape,names))+")$|_leaf$|^balcony_slider_")
P
MOVABLE_RE="$(cat work/s/movable_re.txt)" bash tools/03c_compress.sh work/apartment_articulated.glb assets/apartment_visual.glb
run tools/05_collision.py -- "$W/work/apartment_articulated.glb" "$W/work/s/manifest.json" "$W/work/s/parts.json" "$W/work/s/vox.npz"
python tools/05b_boxes.py work/s/parts.json work/s/vox.npz model/collision_derived.json assets/collision/static_boxes.obj
rm -f model/range_clamps.json
python tools/06_build_mjcf.py            # pass 1: full ranges
python tools/validate.py --write-clamps  # finds first contact per joint, writes model/range_clamps.json + docs/validation.md
python tools/06_build_mjcf.py            # pass 2: clamped ranges
python tools/validate.py                 # must exit 0
python tools/09_robot_scene.py           # model/scene_bhl_apartment.xml (needs model/bhl/: tools/bhl/setup_upstream.py)

python tools/08_web_meta.py             # web/public/parts.json (frame offsets + part classes for the test page)
