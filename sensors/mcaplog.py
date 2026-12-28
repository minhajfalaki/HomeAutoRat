"""MCAP logs of every sensor stream plus the true pose (SPEC_PERCEPTION 4b step 9); viewable in Foxglove.

JSON message encoding with JSON schemas: Foxglove's own schemas (foxglove.CompressedImage, CameraCalibration, PoseInFrame,
FrameTransform) for what it can draw, small plain schemas for the rest. Bytes fields are base64, as Foxglove reads them.

Times (all on the sim clock, in ns):
  log_time      = t_ready      when a consumer on the robot would get the sample (sample time + latency);
  publish_time  = stamp        the sensor's own timestamp (sample time + its clock offset);
  message field `t_sample`     the true sample time, for scoring only (an estimator must use `stamp`).
Truth topics (/truth/...) are for scoring and must never feed an estimator (spec working rule); the replay reader keeps them
apart.

Topics
  /imu/torso/gyro, /imu/torso/accel, /imu/cam/gyro, /imu/cam/accel   {stamp, t_sample, x, y, z}  rad/s, m/s^2, sensor frame
  /tof/<mount>                     {stamp, t_sample, rows, cols, range_m[] (row-major, null = invalid)}
  /contact/<site>                  {stamp, t_sample, planted, force_n}
  /encoders                        {stamp, t_sample, names[], pos[], vel[]}
  /cam/ir_left, /cam/ir_right      foxglove.CompressedImage, png, 8-bit grey (ir_right optional: McapLog(right=False))
  /cam/depth                       foxglove.CompressedImage, png, 16-bit, millimetres (stereo depth; 0 = none)
                                   each image and depth message also carries `emitter`: active | passive (that frame's projector)
  /cam/calibration                 foxglove.CameraCalibration of the left imager (once, and per frame for Foxglove)
  /truth/pose                      foxglove.PoseInFrame of the base in 'world' at 200 Hz
  /truth/cam_depth                 foxglove.CompressedImage, png 16-bit mm: MuJoCo's depth of the left imager (scoring only;
                                   optional: McapLog(truth_depth=False))
  /truth/command                   {stamp, vx, vy, wz} the walker's command
  /truth/doors                     {stamp, q: {joint: rad or m}} the tracked doors' true positions, 10 Hz (door walks)
  /tf                              foxglove.FrameTransform world->base (for the 3D panel)
Metadata records: 'run' (scene, seed, mode, lockstep, git rev...), 'config' (config/sensors.yaml as loaded, pending values
used), 'truth_biases' (IMU biases drawn for the run).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from mcap.writer import CompressionType, Writer

from sensors.base import Sample

NS = 1_000_000_000

_TIME = {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}}
_VEC3 = {"type": "object", "properties": {k: {"type": "number"} for k in "xyz"}}
_QUAT = {"type": "object", "properties": {k: {"type": "number"} for k in "xyzw"}}
SCHEMAS = {
    "foxglove.CompressedImage": {"type": "object", "properties": {
        "timestamp": _TIME, "frame_id": {"type": "string"}, "data": {"type": "string", "contentEncoding": "base64"},
        "format": {"type": "string"}, "emitter": {"type": "string"}}},
    "foxglove.CameraCalibration": {"type": "object", "properties": {
        "timestamp": _TIME, "frame_id": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"},
        "distortion_model": {"type": "string"}, "D": {"type": "array", "items": {"type": "number"}},
        "K": {"type": "array", "items": {"type": "number"}}, "R": {"type": "array", "items": {"type": "number"}},
        "P": {"type": "array", "items": {"type": "number"}}}},
    "foxglove.PoseInFrame": {"type": "object", "properties": {
        "timestamp": _TIME, "frame_id": {"type": "string"},
        "pose": {"type": "object", "properties": {"position": _VEC3, "orientation": _QUAT}}}},
    "foxglove.FrameTransform": {"type": "object", "properties": {
        "timestamp": _TIME, "parent_frame_id": {"type": "string"}, "child_frame_id": {"type": "string"},
        "translation": _VEC3, "rotation": _QUAT}},
    "roborat.Imu": {"type": "object", "properties": {"stamp": {"type": "number"}, "t_sample": {"type": "number"},
                                                      **{k: {"type": "number"} for k in "xyz"}}},
    "roborat.ToF": {"type": "object", "properties": {"stamp": {"type": "number"}, "t_sample": {"type": "number"},
                                                      "rows": {"type": "integer"}, "cols": {"type": "integer"},
                                                      "range_m": {"type": "array", "items": {"type": ["number", "null"]}}}},
    "roborat.Contact": {"type": "object", "properties": {"stamp": {"type": "number"}, "t_sample": {"type": "number"},
                                                          "planted": {"type": "boolean"}, "force_n": {"type": "number"}}},
    "roborat.Encoders": {"type": "object", "properties": {"stamp": {"type": "number"}, "t_sample": {"type": "number"},
                                                           "names": {"type": "array", "items": {"type": "string"}},
                                                           "pos": {"type": "array", "items": {"type": "number"}},
                                                           "vel": {"type": "array", "items": {"type": "number"}}}},
    "roborat.Command": {"type": "object", "properties": {"stamp": {"type": "number"}, **{k: {"type": "number"} for k in ("vx", "vy", "wz")}}},
    "roborat.Doors": {"type": "object", "properties": {"stamp": {"type": "number"}, "q": {"type": "object"}}},
    # sim/flight.py (flight recorder)
    "roborat.Estimate": {"type": "object", "properties": {
        **{k: {"type": "number"} for k in ("stamp", "x", "y", "yaw", "sigma")}, "cov": {"type": "array", "items": {"type": "number"}},
        "status": {"type": "string"}, "vision_age": {"type": "number"}}},
    "roborat.Nav": {"type": "object", "properties": {
        "stamp": {"type": "number"}, **{k: {"type": "string"} for k in ("status", "reason")}, "phase": {"type": ["string", "null"]},
        "slow": {"type": "boolean"}, **{k: {"type": ["number", "null"]} for k in ("tof_range", "stop_range", "e_lat", "progress", "vx", "vy", "wz")},
        **{k: {"type": "integer"} for k in ("replans", "path_version")}}},
    "roborat.Event": {"type": "object", "properties": {"stamp": {"type": "number"}, "text": {"type": "string"}}},
    "roborat.State": {"type": "object", "properties": {"stamp": {"type": "number"}, **{k: {"type": "array", "items": {"type": "number"}}
                                                                                        for k in ("qpos", "qvel")}}},
    "roborat.Contacts": {"type": "object", "properties": {"stamp": {"type": "number"}, "pairs": {"type": "array", "items": {"type": "string"}}}},
}


def _ts(t: float) -> dict:
    ns = int(round(t * NS)); return {"sec": ns // NS, "nsec": ns % NS}


def png(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def depth_mm(z: np.ndarray) -> np.ndarray:
    return np.clip(np.round(z * 1000.0), 0, 65535).astype(np.uint16)


def _topic(s: Sample) -> str:
    n = s.sensor
    if n.startswith("torso_imu/"):
        return "/imu/torso/" + n.split("/")[1]
    if n.startswith("camera_imu/"):
        return "/imu/cam/" + n.split("/")[1]
    return "/" + n


class McapLog:
    def __init__(self, path: str | Path, images: bool = True, truth_depth: bool = True, right: bool = True):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.w = Writer(self.f, compression=CompressionType.ZSTD)
        self.w.start(profile="", library="roborat sensors.mcaplog")
        self._schema = {k: self.w.register_schema(k, "jsonschema", json.dumps(v).encode()) for k, v in SCHEMAS.items()}
        self._chan: dict[str, int] = {}
        self._seq: dict[str, int] = {}
        self.images, self.truth_depth, self.right = images, truth_depth, right
        self.counts: dict[str, int] = {}
        self.calib = None
        self._pool = None

    def _ch(self, topic: str, schema: str) -> int:
        if topic not in self._chan:
            self._chan[topic] = self.w.register_channel(topic, "json", self._schema[schema]); self._seq[topic] = 0
        return self._chan[topic]

    def put(self, topic: str, schema: str, msg: dict, log_t: float, pub_t: float | None = None) -> None:
        c = self._ch(topic, schema); self._seq[topic] += 1
        self.w.add_message(c, int(round(log_t * NS)), json.dumps(msg, separators=(",", ":")).encode(),
                           int(round((log_t if pub_t is None else pub_t) * NS)), self._seq[topic])
        self.counts[topic] = self.counts.get(topic, 0) + 1

    def metadata(self, name: str, data: dict) -> None:
        self.w.add_metadata(name, {k: v if isinstance(v, str) else json.dumps(v) for k, v in data.items()})

    def camera_info(self, K, frame: str = "ir_left") -> None:
        self.calib = dict(frame_id=frame, width=K.w, height=K.h, distortion_model="plumb_bob", D=[0.0] * 5,
                          K=[K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1], R=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                          P=[K.fx, 0, K.cx, 0, 0, K.fy, K.cy, 0, 0, 0, 1, 0])

    # -- sensor samples -----------------------------------------------------------------------------------------
    def sample(self, s: Sample, enc_names=None) -> None:
        base = {"stamp": s.stamp, "t_sample": s.t_sample}
        n = s.sensor
        if "imu/" in n:
            x, y, z = (float(v) for v in s.data)
            self.put(_topic(s), "roborat.Imu", {**base, "x": x, "y": y, "z": z}, s.t_ready, s.stamp)
        elif n.startswith("tof/"):
            r = s.data
            self.put(_topic(s), "roborat.ToF", {**base, "rows": r.shape[0], "cols": r.shape[1],
                                               "range_m": [None if not np.isfinite(v) else round(float(v), 4) for v in r.ravel()]},
                     s.t_ready, s.stamp)
        elif n.startswith("contact/"):
            st, f = s.data
            self.put(_topic(s), "roborat.Contact", {**base, "planted": bool(st), "force_n": round(float(f), 3)}, s.t_ready, s.stamp)
        elif n == "encoders":
            pos, vel = s.data
            self.put("/encoders", "roborat.Encoders", {**base, "names": enc_names or [], "pos": [float(v) for v in pos],
                                                       "vel": [float(v) for v in vel]}, s.t_ready, s.stamp)
        elif n == "d435i":
            fr = s.data; ts = _ts(s.stamp)
            jobs = {}                                          # the PNGs are encoded in parallel (cv2 releases the GIL)
            if self.images:
                jobs["ir_left"] = fr.left
                if self.right:
                    jobs["ir_right"] = fr.right
            if fr.depth is not None:
                jobs["depth"] = depth_mm(fr.depth)
            if self.truth_depth:
                jobs["truth"] = depth_mm(fr.depth_true)
            if self._pool is None:
                self._pool = ThreadPoolExecutor(4)
            enc = dict(zip(jobs, self._pool.map(png, jobs.values())))
            for side in ("ir_left", "ir_right"):
                if side in enc:
                    self.put(f"/cam/{side}", "foxglove.CompressedImage", dict(timestamp=ts, frame_id=side, data=enc[side], format="png",
                                                                                emitter=fr.mode),
                             s.t_ready, s.stamp)
            if "depth" in enc:
                self.put("/cam/depth", "foxglove.CompressedImage", dict(timestamp=ts, frame_id="ir_left", data=enc["depth"],
                                                                        format="png", emitter=fr.mode), s.t_ready, s.stamp)
            if self.calib:
                self.put("/cam/calibration", "foxglove.CameraCalibration", dict(timestamp=ts, **self.calib), s.t_ready, s.stamp)
            if "truth" in enc:
                self.put("/truth/cam_depth", "foxglove.CompressedImage",
                         dict(timestamp=_ts(s.t_sample), frame_id="ir_left", data=enc["truth"], format="png"), s.t_sample)
        else:
            raise KeyError(f"no topic for sensor {n}")

    # -- truth --------------------------------------------------------------------------------------------------
    def truth_pose(self, t: float, pos, quat_wxyz) -> None:
        p = {k: float(v) for k, v in zip("xyz", pos)}
        q = dict(w=float(quat_wxyz[0]), x=float(quat_wxyz[1]), y=float(quat_wxyz[2]), z=float(quat_wxyz[3]))
        self.put("/truth/pose", "foxglove.PoseInFrame", dict(timestamp=_ts(t), frame_id="world", pose=dict(position=p, orientation=q)), t)
        self.put("/tf", "foxglove.FrameTransform", dict(timestamp=_ts(t), parent_frame_id="world", child_frame_id="base",
                                                        translation=p, rotation=q), t)

    def truth_doors(self, t: float, q: dict) -> None:
        self.put("/truth/doors", "roborat.Doors", dict(stamp=t, q={n: round(v, 4) for n, v in q.items()}), t)

    def truth_command(self, t: float, cmd) -> None:
        self.put("/truth/command", "roborat.Command", dict(stamp=t, vx=float(cmd[0]), vy=float(cmd[1]), wz=float(cmd[2])), t)

    def close(self) -> None:
        self.w.finish(); self.f.close()
