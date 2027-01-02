"""Which house a program works in, and where its files are (docs/house/STANDARD.md, SPEC_HOUSE_STANDARD 6d). House-agnostic: the default is named in config/house.yaml.

    from sim.house import HOUSE            # HOUSE.robot, .sensors, .map, ...: files made by tools/house/build.py

Every program that imports this takes  --house <name or path>  (or the environment variable ROBORAT_HOUSE). The option is taken out of sys.argv here, before the program reads its own, and handed to the
processes it starts through the environment. No mujoco here: programs import it before they set up their own."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ENV = "ROBORAT_HOUSE"


class House:
    def __init__(self, name: str | Path):
        """name: a folder in houses/, or a path to a house package anywhere."""
        p = Path(name); self.dir = (ROOT / "houses" / name if len(p.parts) == 1 and not (p / "house.yaml").exists() else p).resolve(); self.name = self.dir.name; b = self.build = self.dir / "build"
        self.yaml = self.dir / "house.yaml"
        self.tight = self.dir / "tight_passages.yaml"      # optional, about the robot and not about the house: where its arms may touch (decisions 61 and 184)
        self.collision, self.robot, self.sensors, self.sensors_nav = b / "house.xml", b / "scene_robot.xml", b / "scene_sensors.xml", b / "scene_sensors_nav.xml"
        self.cam, self.test, self.map, self.web = b / "scene_cam.xml", b / "scene_test.xml", b / "map.ply", b / "web"

    def need(self, path: Path) -> Path:
        """The path, or an error that says what to do."""
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. " + (f"Build the house first: .venv/Scripts/python.exe tools/house/build.py {self.name}" if self.yaml.exists() else f"There is no house {self.name!r} (no {self.yaml})"))
        return path

    def only(self, name: str) -> None:
        """For programs with routes or places written for one house: stop in any other."""
        if self.name != name:
            sys.exit(f"{Path(sys.argv[0]).name}: its places are written for the house {name!r}, not for {self.name!r}")


def _choose() -> House:
    a = sys.argv; name = None
    for i, x in enumerate(a):
        if x == "--house" or x.startswith("--house="):
            if "=" not in x and i + 1 >= len(a):
                sys.exit("--house needs a name")
            name = x.split("=", 1)[1] if "=" in x else a[i + 1]; del a[i:i + (1 if "=" in x else 2)]; break
    if name and len(Path(name).parts) > 1:
        name = str(Path(name).resolve())                # processes it starts may have another working folder
    if name:
        os.environ[ENV] = name
        if not House(name).yaml.exists():
            sys.exit(f"There is no house {name!r}: {House(name).yaml} is missing. There are: {', '.join(sorted(p.parent.name for p in ROOT.glob('houses/*/house.yaml'))) or 'none'}")
    return House(os.environ.get(ENV) or yaml.safe_load(open(ROOT / "config" / "house.yaml", encoding="utf-8"))["house"])


HOUSE = _choose()
