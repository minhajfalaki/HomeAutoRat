"""Diagnostic: workbench renders from inside each room. blender -b -P tools/views.py -- in.glb outdir"""
import bpy, sys, math, os
from mathutils import Vector
src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x, sc.render.resolution_y = 900, 620
sh = sc.display.shading; sh.light = "STUDIO"; sh.color_type = "RANDOM"; sh.single_color = (0.8,0.8,0.8); sh.show_cavity = True; sh.show_object_outline = True
sc.view_settings.view_transform = "Standard"
for o in bpy.data.objects:
    if o.type == "MESH" and o.dimensions.z < 0.2 and o.location.z > 2.5: pass
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 18; cam.data.clip_start = 0.05
# views: name, camera (x,z), look-at (x,z)   [glTF coords]; eye height 1.3 m
V = [("nw_west", -53.6, 0.3, -55.1, -0.9), ("nw_north", -53.6, 0.3, -53.6, -2.4), ("nw_south_east", -53.0, -1.8, -52.2, 0.6),
     ("hall_north", -50.5, 1.5, -50.5, -2.4), ("hall_west", -49.3, 2.0, -52.1, 1.0), ("hall_east", -51.6, 3.0, -48.9, 4.0), ("hall_south", -50.5, 0.8, -50.5, 6.2),
     ("wbed_west", -53.2, 3.3, -55.1, 4.0), ("wbed_south", -53.6, 3.0, -53.6, 6.2), ("wbed_north", -53.6, 5.6, -53.6, 2.6),
     ("ebed_east", -47.3, 3.2, -45.7, 4.5), ("ebed_south", -47.3, 3.0, -47.3, 6.3), ("ebed_west", -46.2, 5.5, -48.8, 4.0),
     ("kitchen_north", -47.2, -0.5, -47.2, -2.4), ("kitchen_east", -48.5, -0.8, -45.6, -1.0), ("mid_east_room", -48.4, 1.6, -45.7, 1.6),
     ("bath_west_room", -54.5, 1.5, -53.0, 1.5), ("balcony", -50.5, 6.5, -50.5, 8.4)]
for name, cx, cz, tx, tz in V:
    cam.location = Vector((cx, -cz, 1.3)); d = Vector((tx, -tz, 1.2)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out, name + ".png"); bpy.ops.render.render(write_still=True)
print("VIEWS DONE")
