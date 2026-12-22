"""Fetch the upstream Berkeley Humanoid Lite submodules over HTTPS and rebuild the work/bhl_run mirror.

    uv run python tools/bhl/setup_upstream.py

Why: upstream's own .gitmodules point its nested submodules (assets, lowlevel) at git@github.com (SSH), and we
do not edit upstream. A command-level URL rewrite fetches them over HTTPS instead; nothing is written to your
git config. Why the mirror: upstream's scripts/MJCF do not resolve as shipped (see docs/policy_contract.md,
section 0). The mirror is generated, gitignored, and safe to delete: it holds copies, never edits to upstream.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "third_party" / "Berkeley-Humanoid-Lite"
ASSETS = UP / "source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite"
MIRROR = ROOT / "work" / "bhl_run"


def git(*args, cwd=ROOT):
    subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=cwd, check=True)


def fetch():
    git("submodule", "update", "--init", "third_party/Berkeley-Humanoid-Lite")
    git("-c", "url.https://github.com/.insteadOf=git@github.com:", "submodule", "update", "--init", "--recursive", cwd=UP)


def build_mirror():
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    mj = MIRROR / "source/berkeley_humanoid_lite_assets/data/mjcf"
    (mj / "assets/merged").mkdir(parents=True)
    for f in (ASSETS / "mjcf").glob("*.xml"):
        shutil.copy2(f, mj)
    for f in (ASSETS / "meshes").glob("*.stl"):   # MJCF says meshdir="assets", files "merged/*.stl"
        shutil.copy2(f, mj / "assets/merged")
    shutil.copytree(UP / "configs", MIRROR / "configs")
    shutil.copytree(UP / "checkpoints", MIRROR / "checkpoints")
    print("mirror ready:", MIRROR)


if __name__ == "__main__":
    if "--mirror-only" not in sys.argv:
        fetch()
    build_mirror()
