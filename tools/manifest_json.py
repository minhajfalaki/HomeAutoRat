"""Blender's Python has no yaml: dump the manifest to JSON for it.  python tools/manifest_json.py [out.json]"""
import yaml, json, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "work/s/manifest.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(yaml.safe_load(open(R / "model/articulations.yaml", encoding="utf-8")), open(out, "w"), indent=1)
print("wrote", out)
