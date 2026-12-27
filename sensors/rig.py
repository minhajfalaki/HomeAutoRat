"""All sensors of the robot on one model (SPEC_PERCEPTION 4b steps 1-8, 11).

    rig = SensorRig(m, cfg, seed=0)            # cfg: SensorConfig; the model must be one of model/scene_bhl_sensors*.xml
    ...
    w.step(); out = rig.step(m, d)             # after every physics step: the samples taken at this step

Every sensor samples on its own grid of the sim clock (Sensor.poll), so call step() after every physics step. Samples are
also pushed to `rig.queue` when the rig is made with queue=True; it hands them out in t_ready order (latency applied) for
consumers that want time-correct delivery, and such a consumer must drain it (`rig.queue.ready(t)`): it keeps every sample,
camera frames included, until then. Off by default (the recorder and the viewer use step()'s return value). The camera's clock runs `camera_imu.clock_offset_s` ahead of the IMU's: every d435i sample and the camera IMU's
samples carry `stamp = t_sample + offset`, the torso IMU, ToF, contact and encoder samples don't.

Stereo matching (StereoSGBM) runs on each frame when `match=True` and its result is attached to the frame (frame.depth), with
its wall time (frame.match_s). Timing per frame is kept in `rig.timing`.

Lockstep vs real time. In lockstep (default) the simulation waits for perception: every camera frame is rendered and matched,
whatever it costs. With lockstep=False the rig behaves like a robot whose perception can't keep up: a camera frame is taken
only once the previous one's render + match time has passed on the sim clock, and the frames skipped are counted. It does not
slow the sim to wall time; callers that pace to wall time do that themselves.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from sensors.base import ReadyQueue, Sample
from sensors.camera import StereoCamera
from sensors.config import SensorConfig
from sensors.contact import FootSwitch
from sensors.depth import StereoDepth
from sensors.encoders import Encoders
from sensors.imu import imu_pair
from sensors.tof import ToF

FOOT_SITES = ("foot_l_heel", "foot_l_toe", "foot_r_heel", "foot_r_toe")


@dataclasses.dataclass
class Timing:
    frames: int = 0
    skipped: int = 0
    render_s: list = dataclasses.field(default_factory=list)
    match_s: list = dataclasses.field(default_factory=list)
    other_s: float = 0.0           # wall time of every non-camera sensor, total
    sim_s: float = 0.0             # wall time the caller spent in physics, if it reports it (add_physics)

    def summary(self) -> dict:
        r, mt = np.array(self.render_s or [np.nan]), np.array(self.match_s or [np.nan])
        return dict(frames=self.frames, skipped=self.skipped, render_ms_median=round(1e3 * float(np.nanmedian(r)), 1),
                    render_ms_p95=round(1e3 * float(np.nanpercentile(r, 95)), 1), match_ms_median=round(1e3 * float(np.nanmedian(mt)), 1),
                    match_ms_p95=round(1e3 * float(np.nanpercentile(mt, 95)), 1), other_sensors_s=round(self.other_s, 2),
                    physics_s=round(self.sim_s, 2))


class SensorRig:
    def __init__(self, m, cfg: SensorConfig | None = None, seed: int = 0, camera: bool = True, match: bool = True,
                 mode: str | None = None, lockstep: bool = True, tof: bool = True,
                 queue: bool = False, frame_filter=None):
        self.frame_filter = frame_filter     # (t, lit) -> bool: False skips rendering a frame nothing will read
        self.cfg = cfg or SensorConfig()
        ss = np.random.SeedSequence(seed)
        rngs = [np.random.default_rng(s) for s in ss.spawn(8)]   # one stream per sensor group: adding one doesn't shift the rest
        off = float(self.cfg.get("camera_imu.clock_offset_s"))
        self.clock_offset = off
        self.imus = [*imu_pair(m, self.cfg, "torso_imu", "imu_gyro", "imu_acc", rngs[0]),
                     *imu_pair(m, self.cfg, "camera_imu", "cam_gyro", "cam_acc", rngs[1], clock_offset_s=off)]
        self.tofs = [ToF(m, self.cfg, mt["name"], rngs[2]) for mt in self.cfg.section("tof")["mounts"]] if tof else []
        self.feet = [FootSwitch(m, self.cfg, s) for s in FOOT_SITES]
        self.enc = Encoders(m, self.cfg, rngs[3])
        self.cam = StereoCamera(m, self.cfg, rngs[4], mode=mode, clock_offset_s=off) if camera else None
        self.stereo = StereoDepth(self.cfg, self.cam.K, self.cam.baseline) if camera and match else None
        self.lockstep = lockstep
        self._busy_until = 0.0
        self.queue = ReadyQueue() if queue else None
        self.timing = Timing()
        self.sensors = [*self.imus, *self.tofs, *self.feet, self.enc]

    def biases(self) -> dict:
        """The constant biases drawn for this run (truth, for evaluating estimators; never for the estimators themselves)."""
        return {s.name: [float(v) for v in s.bias0] for s in self.imus}

    def step(self, m, d) -> list[Sample]:
        out = []
        w0 = time.perf_counter()
        for s in self.sensors:
            smp = s.poll(m, d)
            if smp is not None:
                out.append(smp)
        self.timing.other_s += time.perf_counter() - w0
        if self.cam is not None and self.cam.due(float(d.time)):
            t = float(d.time)
            if not self.lockstep and t + 1e-9 < self._busy_until:
                while self.cam.t_next <= t + 1e-9:                      # perception still busy: this frame is lost
                    self.cam.t_next += self.cam.period
                self.timing.skipped += 1
            elif self.frame_filter is not None and not self.frame_filter(t, self.cam.next_lit()):
                self.cam.skip(t)
                self.timing.skipped += 1
            else:
                smp = self.cam.poll(m, d)
                fr = smp.data
                if self.stereo is not None:
                    w1 = time.perf_counter(); fr.depth = self.stereo.compute(fr.left, fr.right); fr.match_s = time.perf_counter() - w1
                self.timing.frames += 1; self.timing.render_s.append(fr.render_s); self.timing.match_s.append(fr.match_s)
                self._busy_until = t + fr.render_s + fr.match_s
                out.append(smp)
        if self.queue is not None:
            for smp in out:
                self.queue.push(smp)
        return out
