"""Generate web/public/parts.json (web metadata) from model/articulations.yaml.  python tools/08_web_meta.py
The page maps GLB node -> MuJoCo body -> joint by name, so this only adds what the model does not carry:
the glTF<->MuJoCo frame offsets and a class per part (door / drawer / flap) used to pick T_full."""
import yaml, json, re
from pathlib import Path
R = Path(__file__).resolve().parent.parent
m = yaml.safe_load(open(R / "model/articulations.yaml", encoding="utf-8"))
x0, y0 = m["frame"]["origin_gltf_xz"]          # X = x_gltf - x0 ; Y = y0 - z_gltf ; Z = y_gltf


def cls(name):
    if re.search(r"_drawer_", name): return "drawer"
    if re.search(r"_flap_", name): return "flap"
    return "door"                               # house doors, cupboard doors, balcony slider


parts = {p["name"]: {"cls": cls(p["name"]), "kind": p["kind"], "room": p.get("room"),
                     "status": p.get("status"), "confidence": p.get("confidence")}
         for p in m["parts"] if p["kind"] in ("hinge", "slide")}
out = {"frame": {"x0": x0, "y0": y0}, "parts": parts}
dst = R / "web/public/parts.json"
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst, len(parts), "parts")
