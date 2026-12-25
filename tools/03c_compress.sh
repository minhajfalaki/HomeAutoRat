#!/usr/bin/env bash
# Step 1a.6 compress. usage: tools/03c_compress.sh work/apartment_clean.glb assets/apartment_visual.glb
# strip unused vertex colours -> dedup textures/materials -> prune -> cap textures at 2048 px -> WebP -> meshopt (positions left unquantized so node origins stay at the joints).
# No flatten/join/simplify, so every node name survives. (weld is skipped: the Blender exporter already emits unique vertices.)
# WebP: textures named in work/tex/webp_quality.txt ("<name glob> <quality>", from tools/10_textures.py / model/materials.yaml) are
# encoded first at their own quality; every remaining JPEG and PNG then at q72. (A texture already in WebP is not re-encoded.)
set -euo pipefail
cd "$(dirname "$0")/.."
IN="$1"; OUT="$2"; T="work/gt"; mkdir -p "$T" "$(dirname "$OUT")"
GT="npx -y @gltf-transform/cli@4.5.1"
[ -d work/gt_node/node_modules ] || (mkdir -p work/gt_node && cd work/gt_node && npm init -y >/dev/null && npm i --silent @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 @gltf-transform/functions@4.5.1 meshoptimizer)
NODE_PATH=work/gt_node/node_modules node tools/strip_attrs.cjs "$IN" "$T/s.glb"
$GT dedup "$T/s.glb" "$T/a.glb" --accessors false --meshes false   # shared accessors/meshes would be rewritten twice for movable nodes
$GT prune "$T/a.glb" "$T/p.glb" --keep-leaves
$GT resize "$T/p.glb" "$T/b.glb" --width 2048 --height 2048
if [ -f work/tex/webp_quality.txt ]; then
  while read -r pat q; do
    [ -n "$pat" ] || continue
    $GT webp "$T/b.glb" "$T/bq.glb" --pattern "$pat" --quality "$q" && mv "$T/bq.glb" "$T/b.glb"
  done < work/tex/webp_quality.txt
fi
$GT webp "$T/b.glb" "$T/c1.glb" --quality 72 --formats jpeg
$GT webp "$T/c1.glb" "$T/c.glb" --quality 72 --formats png
NODE_PATH=work/gt_node/node_modules node tools/meshopt_keep_origins.cjs "$T/c.glb" "$OUT"
ls -la "$OUT"
