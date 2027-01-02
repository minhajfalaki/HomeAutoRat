"""Turns a 3D file into a plain GLB that tools/house/look.py and convert.py can read. Runs inside Blender:

    "$BLENDER" -b --factory-startup -P tools/house/to_glb.py -- in.fbx out.glb

Reads .blend .obj .fbx .gltf .glb (also compressed ones) .ply .stl .usd .usdc .usdz. Names, materials, UVs and textures are kept; animation, cameras and lamps are not. Hidden objects are left out and named."""
import sys
from pathlib import Path

import bpy

src, out = sys.argv[sys.argv.index("--") + 1:][:2]; ext = Path(src).suffix.lower()
if ext == ".blend": bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    {".obj": lambda: bpy.ops.wm.obj_import(filepath=src), ".ply": lambda: bpy.ops.wm.ply_import(filepath=src), ".stl": lambda: bpy.ops.wm.stl_import(filepath=src), ".fbx": lambda: bpy.ops.import_scene.fbx(filepath=src), ".glb": lambda: bpy.ops.import_scene.gltf(filepath=src),
     ".gltf": lambda: bpy.ops.import_scene.gltf(filepath=src), ".usd": lambda: bpy.ops.wm.usd_import(filepath=src), ".usdc": lambda: bpy.ops.wm.usd_import(filepath=src), ".usdz": lambda: bpy.ops.wm.usd_import(filepath=src)}[ext]()
hidden = [o.name for o in bpy.data.objects if o.type in ("MESH", "CURVE", "SURFACE", "FONT") and not o.visible_get()]
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_apply=True, use_visible=True, export_animations=False, export_cameras=False, export_lights=False, export_yup=True)
print(f"wrote {out}. Scene unit: {bpy.context.scene.unit_settings.system} x {bpy.context.scene.unit_settings.scale_length:g}. Left out because hidden: {hidden or 'nothing'}")
