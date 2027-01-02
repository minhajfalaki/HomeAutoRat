"""Makes a raw model out of a house package, to test the conversion: one mesh, no names, in centimetres and away from the origin.

    .venv/Scripts/python.exe tools/house/mash.py houses/reference work/raw.glb"""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import Package, Source  # noqa: E402


def mash(house, out, scale=100.0, origin=(-350.0, 210.0), z0=-37.0) -> Path:
    src = Source(Path(house) / "visual.glb", scale, origin, z0); order = sorted(src.pieces, key=lambda i: tuple(src.pieces[i].lo.round(1))); src.pieces = {k: src.pieces[i] for k, i in enumerate(order)}
    for k, m in enumerate(src.materials): m["name"] = f"mat_{k:02d}"
    with tempfile.TemporaryDirectory() as t: Package(src, t)._glb(); Path(out).parent.mkdir(parents=True, exist_ok=True); b = (Path(t) / "visual.glb").read_bytes().replace(b'"name": "house"', b'"name": "model"'); Path(out).write_bytes(b)
    return Path(out)


if __name__ == "__main__": print(mash(sys.argv[1], sys.argv[2]))
