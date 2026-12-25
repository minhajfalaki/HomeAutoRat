"""Step 06c: camera-visual MJCF. assets/apartment_visual.glb + model/apartment.xml -> model/apartment_cam.xml (+ assets/mjvis/).

    node tools/decode_glb.cjs assets/apartment_visual.glb work/cam/visual_plain.glb     (build_all does this)
    python tools/06c_visual_mjcf.py [work/cam/visual_plain.glb [xml_dir [assets_dir]]]   (defaults: model/, assets/mjvis/)

apartment.xml is collision only (group 3) and stays exactly as 06_build_mjcf.py wrote it. The camera simulation (MuJoCo's
renderer) needs the visual surfaces, so this step copies apartment.xml and adds, per GLB node and material, one mesh geom
with texture coordinates and a material:
  - geoms: class `vis` = group 1, contype 0, conaffinity 0, density 0 (no contact, no mass; the bodies keep their <inertial>).
  - a node whose name is a body in apartment.xml (a movable part) goes into that body, in its frame, so it moves with the
    joint; every other node goes into the world body.
  - meshes: assets/mjvis/<node>__<k>.obj (positions in the geom's frame, metres, manifest frame; normals; UV0 with v
    flipped to OBJ's bottom-left origin). Generated and gitignored: rebuild with this script.
  - materials: rgba = glTF baseColorFactor converted to sRGB (MuJoCo does no colour management; textures are sRGB images
    already); baseColorTexture -> assets/mjvis/tex/<image>.png, modulated by rgba, as in glTF. Roughness/metalness ->
    specular and shininess. BLEND materials keep the factor's alpha (glass). The baked-light emissive map (UV1) is not used:
    the camera scene is lit by its own lights, the same way before and after any texture change.
  - lights: one point light per lamp fitting in the GLB (loose parts of the `bakev2_lamp_proxy` meshes), all inactive in
    the file; the renderer (tools/cam_eval.py) switches on the 8 nearest to the camera, the fixed-function limit.
model/scene_cam.xml = apartment_cam.xml + a mocap stereo rig `cam_rig` with cameras cam_left / cam_right, RealSense D435i
depth imagers: 1280 x 720, vertical FOV 58 deg, baseline 50 mm (Intel RealSense D400 Series datasheet 337029-017, p.39).
"""
import json, sys, shutil, io, re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_read import GLB, to_mj, to_mj_dir, lin2srgb

ROOT = Path(__file__).resolve().parent.parent; M = ROOT / "model"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "work/cam/visual_plain.glb"
XML_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else M                  # optional: elsewhere (e.g. a "before" scene under work/)
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "assets/mjvis"; TEX = OUT / "tex"
REL = __import__("os").path.relpath(OUT, XML_DIR).replace("\\", "/")
CAM = dict(w=1280, h=720, fovy=58.0, baseline=0.050)


def safe(s):
    return re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_")


def main():
    man = yaml.safe_load(open(M / "articulations.yaml", encoding="utf-8")); x0, y0 = man["frame"]["origin_gltf_xz"]
    g = GLB(SRC)
    tree = ET.parse(M / "apartment.xml"); root = tree.getroot()
    wb = root.find("worldbody")
    bodies = {b.get("name"): b for b in wb.iter("body")}
    bpos = {n: np.array([float(v) for v in b.get("pos", "0 0 0").split()]) for n, b in bodies.items()}
    if OUT.exists(): shutil.rmtree(OUT)
    TEX.mkdir(parents=True)

    # ---- materials and textures
    from PIL import Image
    tex_done = {}; mat_xml = []; mat_name = {}
    for mi, mt in enumerate(g.materials):
        pb = mt.get("pbrMetallicRoughness", {}); fac = pb.get("baseColorFactor", [1, 1, 1, 1])
        rgb = lin2srgb(fac[:3]); a = fac[3] if mt.get("alphaMode") == "BLEND" else 1.0
        r = float(pb.get("roughnessFactor", 1.0)); mtl = float(pb.get("metallicFactor", 1.0))
        spec = round(0.5 * (1 - r) * (0.6 + 0.4 * mtl), 3); shin = round(max(0.05, 1 - r), 3)
        nm = f"m{mi}_{safe(mt.get('name', ''))[:40]}"; mat_name[mi] = nm
        attrs = dict(name=nm, rgba=" ".join("%.4f" % v for v in [*rgb, a]), specular=str(spec), shininess=str(shin))
        bt = pb.get("baseColorTexture")
        if bt is not None:
            src = g.texture_image(bt["index"])
            if src not in tex_done:
                b, _ = g.image_bytes(src); im = Image.open(io.BytesIO(bytes(b)))
                im = im.convert("RGBA" if mt.get("alphaMode") in ("BLEND", "MASK") else "RGB")
                fn = TEX / f"img{src}.png"; im.save(fn)
                tex_done[src] = f"t{src}"
                mat_xml.append(f'<texture name="t{src}" type="2d" file="{REL}/tex/img{src}.png"/>')
            attrs["texture"] = tex_done[src]
        mat_xml.append("<material " + " ".join(f'{k}="{v}"' for k, v in attrs.items()) + "/>")

    # ---- meshes and geoms
    mesh_xml = []; nmesh = 0; nv = 0; placed = {"world": 0, "parts": 0}
    lamp_pts = []
    for ni, name, W in g.mesh_nodes():
        body = bodies.get(name)
        off = bpos[name] if body is not None else np.zeros(3)
        N3 = np.linalg.inv(W[:3, :3]).T
        for k, p in enumerate(g.primitives(ni)):
            mi = p["material"]; mname = g.materials[mi].get("name", "")
            P = to_mj((W @ np.c_[p["pos"], np.ones(len(p["pos"]))].T).T[:, :3], x0, y0)
            if "lamp_proxy" in mname:              # light positions, one per loose part (fixtures are drawn by their own meshes)
                import trimesh
                for q in trimesh.Trimesh(P, p["idx"], process=True).split(only_watertight=False):
                    lamp_pts.append(q.centroid)
                continue
            if len(p["idx"]) == 0: continue
            P = P - off
            Nn = None
            if p["nrm"] is not None:
                Nn = to_mj_dir(p["nrm"] @ N3.T); Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
            uv = p["uv0"]
            used = np.unique(p["idx"]); remap = -np.ones(len(P), np.int64); remap[used] = np.arange(len(used))
            F = remap[p["idx"]] + 1
            fn = f"{safe(name)}__{k}.obj"
            with open(OUT / fn, "w") as fo:
                fo.write("".join("v %.5f %.5f %.5f\n" % tuple(v) for v in P[used]))
                if Nn is not None: fo.write("".join("vn %.4f %.4f %.4f\n" % tuple(v) for v in Nn[used]))
                if uv is not None: fo.write("".join("vt %.5f %.5f\n" % (u, 1 - v) for u, v in uv[used]))
                tag = (lambda i: f"{i}/{i}/{i}") if (uv is not None and Nn is not None) else (lambda i: f"{i}//{i}") if Nn is not None else (lambda i: f"{i}/{i}") if uv is not None else (lambda i: f"{i}")
                fo.write("".join("f %s %s %s\n" % (tag(a), tag(b), tag(c)) for a, b, c in F))
            mesh_xml.append(f'<mesh name="v_{safe(name)}__{k}" file="{REL}/{fn}" inertia="shell"/>')
            parent = body if body is not None else wb
            ET.SubElement(parent, "geom", {"class": "vis", "type": "mesh", "mesh": f"v_{safe(name)}__{k}", "material": mat_name[mi]})
            nmesh += 1; nv += len(used); placed["parts" if body is not None else "world"] += 1

    # ---- assemble: defaults, assets, lights
    dflt = root.find("default")
    ET.SubElement(dflt, "default", {"class": "vis"}).append(ET.Element("geom", {"contype": "0", "conaffinity": "0", "group": "1", "density": "0"}))
    asset = ET.Element("asset")
    for s in mat_xml + mesh_xml: asset.append(ET.fromstring(s))
    root.insert(list(root).index(wb), asset)
    vis = ET.Element("visual")
    ET.SubElement(vis, "global", {"offwidth": str(CAM["w"]), "offheight": str(CAM["h"])})
    ET.SubElement(vis, "headlight", {"ambient": "0.5 0.5 0.5", "diffuse": "0.08 0.08 0.08", "specular": "0 0 0"})
    ET.SubElement(vis, "quality", {"shadowsize": "0"})
    root.insert(list(root).index(asset), vis)
    for i, c in enumerate(lamp_pts):
        wb.append(ET.Element("light", {"name": f"lamp_{i:02d}", "pos": " ".join("%.3f" % v for v in (c[0], c[1], c[2] - 0.05)), "dir": "0 0 -1",
                                       "directional": "false", "castshadow": "false", "active": "false",
                                       "diffuse": "0.85 0.82 0.77", "specular": "0.15 0.15 0.15", "attenuation": "0.6 0 0.12"}))
    comment = ET.Comment(" GENERATED by tools/06c_visual_mjcf.py from model/apartment.xml + assets/apartment_visual.glb. Do not edit by hand. "
                         "Collision as apartment.xml (group 3); visual meshes group 1 (no contact, no mass); lamp lights inactive, chosen per view. ")
    root.insert(0, comment)                                          # (ElementTree drops apartment.xml's own comments on parse)
    root.set("model", "apartment_cam")
    ET.indent(tree, "  ")
    XML_DIR.mkdir(parents=True, exist_ok=True); tree.write(XML_DIR / "apartment_cam.xml", encoding="unicode")
    b = CAM["baseline"] / 2
    (XML_DIR / "scene_cam.xml").write_text(f"""<mujoco model="apartment_cam_scene">
  <!-- GENERATED by tools/06c_visual_mjcf.py. Camera scene: the visual apartment + a mocap stereo rig (RealSense D435i depth imagers:
       {CAM['w']} x {CAM['h']}, vertical FOV {CAM['fovy']:.0f} deg, baseline {CAM['baseline'] * 1000:.0f} mm; Intel D400 Series datasheet 337029-017 p.39).
       Rig frame: x forward, y left, z up; cameras look along +x. Set the mocap pose to place it. -->
  <include file="apartment_cam.xml"/>
  <worldbody>
    <body name="cam_rig" mocap="true" pos="0 0 1">
      <camera name="cam_left" pos="0 {b:.4f} 0" xyaxes="0 -1 0 0 0 1" fovy="{CAM['fovy']}"/>
      <camera name="cam_right" pos="0 {-b:.4f} 0" xyaxes="0 -1 0 0 0 1" fovy="{CAM['fovy']}"/>
    </body>
  </worldbody>
</mujoco>
""", encoding="utf-8")
    json.dump(dict(lamps=[list(map(float, c)) for c in lamp_pts], camera=CAM), open(OUT / "cam_meta.json", "w"), indent=1)
    print(f"apartment_cam.xml: {nmesh} visual meshes ({nv} vertices; {placed['parts']} in part bodies, {placed['world']} static), "
          f"{len(g.materials)} materials, {len(tex_done)} textures, {len(lamp_pts)} lamp lights")


if __name__ == "__main__":
    main()
