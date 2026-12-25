"""Orthographic elevation renders (Blender, flat colours) for the review sheet.
blender -b -P tools/07_render_elev.py -- <abs in.glb> <abs views.json> <abs outdir> [<abs hilite.json>]
views.json: [{name, look:"-z"|"+z"|"-x"|"+x", cam:<coord on look axis>, u:[min,max], y:[min,max], depth:<clip length>, px:<pixels per metre>}]
Coordinates are glTF Y-up world metres. u runs left->right as seen by the camera. Writes <name>.png (+ nothing else; mapping is affine)."""
import bpy, sys, json, os, math
from mathutils import Vector
src, vj, out = sys.argv[sys.argv.index("--") + 1:][:3]
views = json.load(open(vj))
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading; sh.light = "STUDIO"; sh.color_type = __import__("os").environ.get("ELEV_COLOR", "RANDOM"); sh.show_cavity = True; sh.show_object_outline = False
sc.view_settings.view_transform = "Standard"
sc.render.film_transparent = False
w = bpy.data.worlds.new("w"); w.color = (1, 1, 1); sc.world = w
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = "ORTHO"
# glTF (x,y,z) -> Blender (x,-z,y)
G = lambda x, y, z: Vector((x, -z, y))
for v in views:
    u0, u1 = v["u"]; y0, y1 = v["y"]; px = v.get("px", 400); c = v["cam"]; L = v["look"]
    cx, cy = (u0 + u1) / 2, (y0 + y1) / 2
    # camera placed on look axis at coordinate c, looking along L; "u" is the screen-right axis
    if L == "down":      # plan view: u = x range, y = z range (north up); camera at height cam looking down
        sc.render.resolution_x = int((u1 - u0) * px); sc.render.resolution_y = int((y1 - y0) * px)
        cam.location = G((u0 + u1) / 2, c, (y0 + y1) / 2); cam.rotation_euler = (0, 0, 0)
        cam.data.ortho_scale = u1 - u0; cam.data.clip_start = v.get("near", 0.1); cam.data.clip_end = v.get("depth", 4)
        sc.render.filepath = os.path.join(out, v["name"] + ".png"); bpy.ops.render.render(write_still=True); continue
    # screen-right coordinate s:  look -z: s=x | look +z: s=-x | look +x: s=z | look -x: s=-z
    if L == "-z": pos = G(cx, cy, c); look = G(0, 0, -1)
    elif L == "+z": pos = G(-cx, cy, c); look = G(0, 0, 1)
    elif L == "+x": pos = G(c, cy, cx); look = G(1, 0, 0)
    else: pos = G(c, cy, -cx); look = G(-1, 0, 0)
    cam.location = pos
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x = int((u1 - u0) * px); sc.render.resolution_y = int((y1 - y0) * px)
    cam.data.ortho_scale = u1 - u0
    cam.data.clip_start = 0.001; cam.data.clip_end = v.get("depth", 1.5)
    sc.render.filepath = os.path.join(out, v["name"] + ".png"); bpy.ops.render.render(write_still=True)
print("ELEV DONE")
