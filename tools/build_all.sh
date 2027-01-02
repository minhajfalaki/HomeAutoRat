#!/usr/bin/env bash
# Rebuild everything downstream of the APPROVED manifest (model/articulations.yaml):
#   raw GLB -> crop -> close doors -> clean -> articulate -> textures (model/materials.yaml) -> compress  => assets/apartment_visual.glb
#   articulated GLB -> collision data -> MJCF -> validate              => model/apartment*.xml (collision: from the untextured GLB)
#   all of it -> the flat as a house package -> what the programs use  => houses/flat/, houses/flat/build/ (tools/house/build.py, for any house)
# Not run any more, build.py does their work: 06c_visual_mjcf.py, 08_web_meta.py, 09_robot_scene.py.
# Detection (tools/07_*.py) is a one-off, human-reviewed step (gate 2) and is NOT re-run here.
# Needs tools/env.sh (BLENDER=..., optionally PY / PY_GEOM), node 22, and python with pyyaml/numpy/mujoco (PY, default `python`).
# 05b_boxes, 10_textures and 06c also need scipy / opencv / scikit-image / pillow / trimesh: PY_GEOM, default PY; set it in tools/env.sh if the MuJoCo python lacks scipy (e.g. PY_GEOM="py -3.12").
# REBUILD_BASE=1 also redoes crop -> close -> clean from the raw GLB (otherwise the existing work/apartment_clean.glb is reused).
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/env.sh
W="$PWD"; mkdir -p work/s
PY="${PY:-python}"; PY_GEOM="${PY_GEOM:-$PY}"
step() { echo "== $(date +%H:%M:%S) $*"; }
run() { "$BLENDER" -b -P "$@"; }
RAW="${1:-raw/apartment_walkthrough.glb}"
if [ ! -f work/apartment_clean.glb ] || [ "${REBUILD_BASE:-0}" = 1 ]; then
  step "crop, close, clean from $RAW"
  run tools/02_crop.py  -- "$RAW" work/apartment_cropped.glb
  run tools/03_close.py -- work/apartment_cropped.glb work/apartment_closed.glb
  run tools/03b_clean.py -- work/apartment_closed.glb work/apartment_clean.glb
fi
step "rename, manifest, articulate, compress"
$PY tools/04_rename.py
$PY tools/manifest_json.py
run tools/04_articulate.py -- "$W/work/apartment_clean.glb" "$W/work/s/manifest.json" "$W/work/apartment_articulated.glb" "$W/docs/articulation_log.md"
$PY - <<'P'
import json,re
m=json.load(open("work/s/manifest.json")); names=[p["name"] for p in m["parts"] if p.get("kind") in ("hinge","slide")]
open("work/s/movable_re.txt","w").write("^("+"|".join(map(re.escape,names))+")$|_leaf$|^balcony_slider_")
P
step "textures (model/materials.yaml -> work/tex/plan.json -> textured GLB)"
[ -d work/gt_node/node_modules ] || (mkdir -p work/gt_node && cd work/gt_node && npm init -y >/dev/null && npm i --silent @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 @gltf-transform/functions@4.5.1 meshoptimizer)
$PY_GEOM tools/10_textures.py work/apartment_articulated.glb      # fetches missing CC0 sources into raw/textures_src/
NODE_PATH=work/gt_node/node_modules node tools/10b_apply_textures.cjs work/apartment_articulated.glb work/tex/plan.json work/apartment_textured.glb
MOVABLE_RE="$(cat work/s/movable_re.txt)" bash tools/03c_compress.sh work/apartment_textured.glb assets/apartment_visual.glb
step "collision, boxes, MJCF, validate"
run tools/05_collision.py -- "$W/work/apartment_articulated.glb" "$W/work/s/manifest.json" "$W/work/s/parts.json" "$W/work/s/vox.npz"
$PY_GEOM tools/05b_boxes.py work/s/parts.json work/s/vox.npz model/collision_derived.json assets/collision/static_boxes.obj
rm -f model/range_clamps.json
$PY tools/06_build_mjcf.py            # pass 1: full ranges
$PY tools/validate.py --write-clamps  # finds first contact per joint, writes model/range_clamps.json + docs/validation.md
$PY tools/06_build_mjcf.py            # pass 2: clamped ranges
$PY tools/validate.py                 # must exit 0
step "house package (houses/flat, private: never committed) and its build (scenes, camera picture, map, web files)"
mkdir -p work/cam
NODE_PATH=work/gt_node/node_modules node tools/decode_glb.cjs assets/apartment_visual.glb work/cam/visual_plain.glb
VPY="${VPY:-.venv/Scripts/python.exe}"
$VPY tools/house/flat_package.py --force      # from the files above; changes made in houses/flat by hand are lost
$VPY tools/11_sensor_scene.py                 # the robot with its sensors (needs model/bhl/: tools/bhl/setup_upstream.py)
$VPY tools/house/build.py flat
step "build_all done"
