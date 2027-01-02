"""The picture of a house in MuJoCo, for the camera simulation: build/house.xml + visual.glb -> build/house_cam.xml, build/scene_cam.xml, build/mjvis/ (called by tools/house/build.py; was tools/06c_visual_mjcf.py).

house.xml is collision only (group 3) and stays as it is. This copies it and adds, per GLB node and material, one mesh geom with texture coordinates and a material:
  - geoms: class `vis` = group 1, contype 0, conaffinity 0, density 0 (no contact, no mass; the bodies keep their <inertial>).
  - a node whose name is a body in house.xml (a moving part, furniture, an object) goes into that body, in its frame, and so does all that hangs below it; every other node goes into the world body.
  - meshes: mjvis/<node>__<k>.obj (positions in the geom's frame, metres, house frame; normals; UV0 with v flipped to OBJ's bottom-left origin).
  - materials: rgba = glTF baseColorFactor converted to sRGB (MuJoCo does no colour management; textures are sRGB images already); baseColorTexture -> mjvis/tex/<image>.png, modulated by rgba, as in glTF.
    Roughness/metalness -> specular and shininess. BLEND materials keep the factor's alpha (glass). Baked light (UV1) is not used.
  - lights: one point light per loose piece of a material whose name holds `lamp_proxy`, all inactive in the file; the renderer switches on the 8 nearest to the camera.
scene_cam.xml = house_cam.xml + a mocap stereo rig `cam_rig` with cameras cam_left / cam_right, RealSense D435i depth imagers: 1280 x 720, vertical FOV 58 deg, baseline 50 mm (Intel D400 Series datasheet
337029-017, p.39)."""
import io, json, re, shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from glb_read import GLB, lin2srgb, to_mj, to_mj_dir

CAM = dict(w=1280, h=720, fovy=58.0, baseline=0.050); REL = "mjvis"


def pieces(P, F):
    """Middle of every loose piece of a mesh (area-weighted), corners at the same place joined. In the order of their first triangle: the order of the lamps shows in the picture (sensors/camera.py)."""
    k = np.unique(np.round(P, 6), axis=0, return_inverse=True)[1].ravel(); f = k[F]; p = np.arange(k.max() + 1)
    while True:
        q = p.copy(); np.minimum.at(q, f.ravel(), np.repeat(p[f].min(1), 3)); q = q[q]
        if (q == p).all(): break
        p = q
    T = P[F]; a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1); c = p[f[:, 0]]
    i, first = np.unique(c, return_index=True)
    return [(T[c == i].mean(1) * a[c == i, None]).sum(0) / a[c == i].sum() for i in i[np.argsort(first)] if a[c == i].sum() > 0]


def safe(s):
    return re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_")


def owned(g: GLB, names):
    """(node index, a name no other node has, world matrix, the body it moves with or None) of every node with a mesh."""
    out, seen = [], set()
    def walk(i, P, own):
        n = g.j["nodes"][i]; W = P @ g.local(n); name = n.get("name", f"node{i}"); own = name if name in names else own
        if "mesh" in n:
            k = safe(name) if safe(name) not in seen else f"{safe(name)}_n{i}"; seen.add(k); out.append((i, k, W, own))
        for c in n.get("children", []): walk(c, W, own)
    for r in g.j["scenes"][g.j.get("scene", 0)]["nodes"]: walk(r, np.eye(4), None)
    return out


def write(glb: Path, build: Path, origin) -> str:
    """glb: visual.glb. build: the folder with house.xml. origin: frame.origin_gltf_xz."""
    x0, y0 = origin; OUT = build / REL; TEX = OUT / "tex"; g = GLB(glb); tree = ET.parse(build / "house.xml"); root = tree.getroot()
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
    for ni, name, W, own in owned(g, bodies):
        body = bodies.get(own)
        off = bpos[own] if body is not None else np.zeros(3)
        N3 = np.linalg.inv(W[:3, :3]).T
        for k, p in enumerate(g.primitives(ni)):
            mi = p["material"]; mname = g.materials[mi].get("name", "") if mi is not None else ""
            P = to_mj((W @ np.c_[p["pos"], np.ones(len(p["pos"]))].T).T[:, :3], x0, y0)
            if "lamp_proxy" in mname:              # light positions, one per loose part (fixtures are drawn by their own meshes)
                lamp_pts += pieces(P, p["idx"])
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
            ET.SubElement(parent, "geom", {"class": "vis", "type": "mesh", "mesh": f"v_{safe(name)}__{k}", **({"material": mat_name[mi]} if mi is not None else {"rgba": "0.8 0.8 0.8 1"})})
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
    root.insert(0, ET.Comment(" GENERATED by tools/house/build.py from house.xml and visual.glb. Do not edit by hand. "))
    root.set("model", "house_cam")
    ET.indent(tree, "  ")
    tree.write(build / "house_cam.xml", encoding="utf-8")
    b = CAM["baseline"] / 2
    (build / "scene_cam.xml").write_text(f"""<mujoco model="house_cam_scene">
  <!-- GENERATED by tools/house/build.py. Camera scene: the visible house + a mocap stereo rig (RealSense D435i depth imagers:
       {CAM['w']} x {CAM['h']}, vertical FOV {CAM['fovy']:.0f} deg, baseline {CAM['baseline'] * 1000:.0f} mm; Intel D400 Series datasheet 337029-017 p.39).
       Rig frame: x forward, y left, z up; cameras look along +x. Set the mocap pose to place it. -->
  <include file="house_cam.xml"/>
  <worldbody>
    <body name="cam_rig" mocap="true" pos="0 0 1">
      <camera name="cam_left" pos="0 {b:.4f} 0" xyaxes="0 -1 0 0 0 1" fovy="{CAM['fovy']}"/>
      <camera name="cam_right" pos="0 {-b:.4f} 0" xyaxes="0 -1 0 0 0 1" fovy="{CAM['fovy']}"/>
    </body>
  </worldbody>
</mujoco>
""", encoding="utf-8")
    json.dump(dict(lamps=[list(map(float, c)) for c in lamp_pts], camera=CAM), open(OUT / "cam_meta.json", "w"), indent=1)
    return (f"{nmesh} visual meshes ({nv} vertices; {placed['parts']} in part bodies, {placed['world']} static), "
          f"{len(g.materials)} materials, {len(tex_done)} textures, {len(lamp_pts)} lamp lights")

