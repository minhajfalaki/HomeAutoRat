"""Replay a sensor log (sensors/mcaplog.py) into estimators at any speed (SPEC_PERCEPTION 4b step 9).

    for s in replay("logs/walk.mcap", speed=None):        # None = as fast as possible; 1.0 = real time; 0.25 = quarter speed
        est.feed(s)                                       # s: sensors.base.Sample, in t_ready order, as the robot would get them

Sensor samples come back as the Sample objects the rig made (same `sensor` names, `data` decoded: IMU 3-vector, ToF (8, 8) with
NaN, contact (planted, force), encoders (pos, vel), camera a StereoFrame with left / right / depth, `mode` the emitter state of that frame: active or passive, '' in old logs). Truth is not mixed in:
pass truth=True to also get the /truth topics, as Sample objects whose sensor name starts with 'truth/'; keep them out of
estimators (spec working rule: an estimator never reads the true pose).
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader

from sensors.base import Sample
from sensors.camera import StereoFrame

NS = 1e9


def _img(msg: dict, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(msg["data"]), np.uint8), flags)


def metadata(path: str | Path) -> dict:
    with open(path, "rb") as f:
        r = make_reader(f)
        return {m.name: {k: _maybe_json(v) for k, v in m.metadata.items()} for m in r.iter_metadata()}


def _maybe_json(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def replay(path: str | Path, speed: float | None = None, truth: bool = False, images: bool = True, topics=None):
    """Yield Samples in log-time (t_ready) order. Camera frames: /cam/ir_left, /cam/ir_right and /cam/depth of one stamp are
    joined into one StereoFrame (yielded when the last of them arrives)."""
    pending: dict[float, dict] = {}
    wall0 = sim0 = None
    with open(path, "rb") as f:
        r = make_reader(f)
        for schema, ch, msg in r.iter_messages(topics=topics, log_time_order=True):
            tp = ch.topic
            if tp.startswith("/truth") or tp == "/tf":
                if not truth or tp == "/tf":
                    continue
            if not images and tp.startswith("/cam/ir_"):
                continue
            t_ready = msg.log_time / NS
            if speed:
                if wall0 is None:
                    wall0, sim0 = time.perf_counter(), t_ready
                lag = (t_ready - sim0) / speed - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
            m = json.loads(msg.data)
            if tp.startswith("/imu/"):
                _, _, part, kind = tp.split("/")
                name = ("torso_imu/" if part == "torso" else "camera_imu/") + kind
                yield Sample(name, m["t_sample"], m["stamp"], t_ready, np.array([m["x"], m["y"], m["z"]]))
            elif tp.startswith("/tof/"):
                a = np.array([np.nan if v is None else v for v in m["range_m"]], float).reshape(m["rows"], m["cols"])
                yield Sample(tp[1:], m["t_sample"], m["stamp"], t_ready, a)
            elif tp.startswith("/contact/"):
                yield Sample(tp[1:], m["t_sample"], m["stamp"], t_ready, (m["planted"], m["force_n"]))
            elif tp == "/encoders":
                yield Sample("encoders", m["t_sample"], m["stamp"], t_ready, (np.array(m["pos"]), np.array(m["vel"])))
            elif tp in ("/cam/ir_left", "/cam/ir_right", "/cam/depth"):
                stamp = round(msg.publish_time / NS, 9)
                p = pending.setdefault(stamp, {})
                img = _img(m)
                p[tp.split("/")[2]] = img if tp != "/cam/depth" else img.astype(np.float32) / 1000.0
                p["emitter"] = m.get("emitter", "")
                have = _topics(r)                              # join the image topics this log has (ir_right is optional)
                need = {t.split("/")[2] for t in ("/cam/ir_left", "/cam/ir_right", "/cam/depth")
                        if t in have and (images or t == "/cam/depth") and (topics is None or t in topics)}
                if need <= p.keys():
                    del pending[stamp]
                    fr = StereoFrame(p.get("ir_left"), p.get("ir_right"), None, p["emitter"], 0, 0.0, p.get("depth"), 0.0)
                    yield Sample("d435i", float("nan"), stamp, t_ready, fr)
            elif tp == "/truth/pose":
                po = m["pose"]; pp, q = po["position"], po["orientation"]
                yield Sample("truth/pose", t_ready, t_ready, t_ready,
                             (np.array([pp["x"], pp["y"], pp["z"]]), np.array([q["w"], q["x"], q["y"], q["z"]])))
            elif tp == "/truth/cam_depth":
                yield Sample("truth/cam_depth", t_ready, t_ready, t_ready, _img(m).astype(np.float32) / 1000.0)
            elif tp == "/truth/command":
                yield Sample("truth/command", t_ready, t_ready, t_ready, np.array([m["vx"], m["vy"], m["wz"]]))


_TOPIC_CACHE: dict[int, set] = {}


def _topics(r) -> set:
    k = id(r)
    if k not in _TOPIC_CACHE:
        s = r.get_summary()
        _TOPIC_CACHE[k] = {c.topic for c in s.channels.values()} if s else set()
    return _TOPIC_CACHE[k]


def calibration(path: str | Path) -> np.ndarray | None:
    """The left imager's 3x3 intrinsics from the log's /cam/calibration (first message), or None."""
    with open(path, "rb") as f:
        for _, _, msg in make_reader(f).iter_messages(topics=["/cam/calibration"]):
            return np.array(json.loads(msg.data)["K"], float).reshape(3, 3)
    return None
