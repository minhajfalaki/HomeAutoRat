"""tools/failure_pictures.py: the right kind of failure is picked, a failed walk leaves a sheet and a video, a passed one nothing, and nothing on the robot uses it.

    .venv/Scripts/python.exe tests/test_failure_pictures.py       (or pytest; under a minute)"""
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

os.environ["ROBORAT_HOUSE"] = "reference"
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import cv2  # noqa: E402

import failure_pictures as FP  # noqa: E402


def film(**at):
    """Ten control steps of a robot that does nothing, changed at some of them."""
    K = [dict(t=0.04 * i, xy=(0.0, 0.0, 0.0), est=None, touched=set(), counted=set(), fallen=False, tilt=1.0, status="walking") for i in range(10)]
    for k, v in at.items():
        [q.update(v) for q in K[int(k[1:]):]]
    return NS(ticks=K, t0=0.0, jumps=lambda: [])


def test_kinds():
    w = FP.what_happened
    e = w(film(a4=dict(fallen=True, status="fell")), dict(status="fell", fell=True)); assert e.kind == "fell" and abs(e.t - 0.16) < 1e-9
    e = w(film(a6=dict(status="lost")), dict(status="lost")); assert e.kind == "lost" and abs(e.t - 0.24) < 1e-9
    e = w(film(a7=dict(status="blocked")), dict(status="blocked", ladder=[(0.1, "stopped: no way")])); assert e.kind == "blocked" and abs(e.first - 0.1) < 1e-9
    assert w(film(a8=dict(status="arrived")), dict(status="arrived")).kind == "other"
    assert w(film(), dict(status="timeout")).kind == "timeout"


def test_nothing_on_the_robot_uses_it():
    for p in ("perception", "nav", "sensors", "robot", "sim"):
        for f in (ROOT / p).rglob("*.py"):
            assert not re.search(r"failure_pictures", f.read_text(encoding="utf-8")), f


def test_walks():
    """Two short walks on the true pose: one is cut off while it walks, one arrives."""
    import nav_eval as NE
    out = Path(tempfile.mkdtemp()) / "pictures"; start = (0.1, -1.6, 0.0)
    c = dict(name="cut_off", start=start, goal=(1.6, -1.6, None), expected="reachable", flight=None, pictures=str(out), limit=1.5)
    sn = NE._world()["sn"]; from nav.planner import nearest_free
    cm = sn.map.current()[1]; y, x, _ = nearest_free(cm, (1.1, -1.6), 1.0, cm.comp[cm.spec.cell_of(*start[:2])]); c["goal"] = (*map(float, cm.spec.centre_of(y, x)), None)
    light = NE._world()["m"].vis.headlight.ambient.copy(); r = NE._run_judged(c)
    assert not r["pass"] and not r.get("picture_error"), r.get("picture_error"); assert [Path(f).name for f in r["pictures"]] == ["cut_off.png", "cut_off.mp4"]
    assert cv2.imread(r["pictures"][0]).shape == (FP.H, FP.W, 3); v = cv2.VideoCapture(r["pictures"][1]); assert v.get(cv2.CAP_PROP_FRAME_COUNT) > 25; v.release()
    assert (NE._world()["m"].vis.headlight.ambient == light).all()                # the scene is left as it was
    page = FP.index(out.parent, [r], "x"); assert "cut_off.mp4" in page.read_text(encoding="utf-8")
    r = NE._run_judged(dict(c, name="whole", limit=None)); assert r["pass"], r["why"]; assert "pictures" not in r and not (out / "whole.png").exists()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k, flush=True)
