"""Apply model/rooms.yaml to model/articulations.yaml: part names become <room>_<part>, `room` is updated. Idempotent.
python tools/04_rename.py"""
import yaml, re
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "model"
rooms = yaml.safe_load(open(R / "rooms.yaml")); txt = (R / "articulations.yaml").read_text(encoding="utf-8")
man = yaml.safe_load(txt)
cur = {v: k for k, v in rooms.items()}     # real name -> tag, to allow re-running with a changed map
changed = 0
for p in man["parts"]:
    tag = p["room"]; tag = tag if tag in rooms else cur.get(tag, tag)
    new = rooms.get(tag, tag)
    if new != p["room"]:
        old = p["room"]
        if p["name"].startswith(old + "_"): p["name"] = new + p["name"][len(old):]
        p["room"] = new; changed += 1
head = txt.split("\n", 1)[0]
class D(yaml.SafeDumper): pass
D.add_representer(type(None), lambda d, v: d.represent_scalar("tag:yaml.org,2002:null", "null"))
(R / "articulations.yaml").write_text(head + "\n" + yaml.dump(man, Dumper=D, sort_keys=False, default_flow_style=None, width=140), encoding="utf-8")
print("renamed", changed, "parts")
