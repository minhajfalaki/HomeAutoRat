"""Flight recorder (SPEC_CHANGING_HOME 5a.2): every evaluation run keeps the last 30 s of every sensor stream, the estimate, the
true pose and the commands; on a failure they are saved to one MCAP file with a one-line summary.

    fr = FlightRecorder(out_dir, "pair_015__r0", meta={...}, enc_names=..., K=..., config=..., biases=...)
    fr.samples(rig samples)                    # every physics step
    fr.truth(d, walker)                        # every physics step (thinned inside)
    fr.tick(t, est=..., nav=..., cmd=...)      # every policy tick
    fr.trigger("fell", t, "one-line summary")  # the file is written 1 s later, so it also shows what came next
    fr.close()                                 # writes what is pending, drops the rest;  fr.saved: [{file, kind, t, summary}]

The rolling buffer is on disk (camera frames of 30 s are several hundred MB): MCAP segments of 5 s in a temporary folder next to
the output, the old ones deleted as the run goes on. If the process dies, its last segments are still there.
The file is a sensors/mcaplog.py log, so sensors.replay and Foxglove read it, with these topics more:
  /estimate         {stamp, x, y, yaw, cov[9], sigma, status, vision_age} of the navigation centre, per policy tick
  /nav/state        {stamp, status, reason, phase, slow, tof_range, stop_range, e_lat, progress, replans, path_version, vx, vy, wz}
  /event            {stamp, text}: navigation events, faults, triggers
  /truth/state      {stamp, qpos[], qvel[]} at 50 Hz: the whole scene, so the failure can be posed again
  /truth/contacts   {stamp, pairs[]} for each tick with a contact other than the floor
Metadata 'flight': kind, t, summary, the case, the planned path. A run on the true pose has no sensors: only the rest is there.
"""
from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

from mcap.reader import make_reader
from mcap.writer import CompressionType, Writer

from sensors.mcaplog import NS, McapLog

KEEP_S, AFTER_S, SEGMENT_S = 30.0, 1.0, 5.0     # KEEP_S: spec 5a.2; the others tuning
TRUTH_HZ, STATE_HZ = 200.0, 50.0


def _num(v):
    v = float(v)
    return v if math.isfinite(v) else None


class FlightRecorder:
    def __init__(self, out_dir, name: str, meta: dict | None = None, enc_names=None, K=None, config: dict | None = None,
                 biases: dict | None = None):
        self.out = Path(out_dir); self.name = name; self.meta = dict(meta or {})
        self.enc_names, self.K = enc_names, K
        self.extra = {k: v for k, v in (("config", config), ("truth_biases", biases)) if v is not None}
        self.out.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=self.out))
        self.seg: list = []                    # (start time, path), oldest first; the last one is open
        self.log: McapLog | None = None
        self.t = 0.0
        self._t_truth = self._t_state = -1e9
        self.pending: list = []                # (due, kind, t, summary)
        self.kinds: set = set()
        self.saved: list = []
        self.path = None                       # the planned path, for the metadata

    # ---- inputs -----------------------------------------------------------------------------------------------------
    def _open(self, t: float) -> McapLog:
        """The segment for time t."""
        self.t = max(self.t, t)
        if self.log is None or self.t - self.seg[-1][0] >= SEGMENT_S:
            self._close_segment()
            p = self.tmp / f"{len(self.seg) and int(self.seg[-1][1].stem) + 1 or 0:06d}.mcap"
            self.log = McapLog(p, truth_depth=False)
            if self.K is not None:
                self.log.camera_info(self.K)
            self.seg.append((self.t, p))
            while len(self.seg) > 1 and self.seg[1][0] < self.t - KEEP_S - AFTER_S - SEGMENT_S:      # its successor starts before the window
                self.seg.pop(0)[1].unlink()
        return self.log

    def _close_segment(self) -> None:
        if self.log is not None:
            self.log.close()
            if self.log._pool is not None:
                self.log._pool.shutdown()
            self.log = None

    def samples(self, samples) -> None:
        for s in samples:
            self._open(s.t_sample).sample(s, self.enc_names)

    def truth(self, d, walker) -> None:
        t = float(d.time)
        if t - self._t_truth >= 1 / TRUTH_HZ - 1e-9:
            self._t_truth = t
            b = walker.bq; L = self._open(t)
            L.truth_pose(t, d.qpos[b:b + 3], d.qpos[b + 3:b + 7]); L.truth_command(t, walker.cmd)
        if t - self._t_state >= 1 / STATE_HZ - 1e-9:
            self._t_state = t
            self._open(t).put("/truth/state", "roborat.State", dict(stamp=t, qpos=[round(float(v), 6) for v in d.qpos],
                                                                    qvel=[round(float(v), 5) for v in d.qvel]), t)

    def tick(self, t: float, est: dict | None = None, nav: dict | None = None, contacts=(), events=()) -> None:
        L = self._open(t)
        if est is not None:
            L.put("/estimate", "roborat.Estimate", dict(stamp=t, **est), t)
        if nav is not None:
            L.put("/nav/state", "roborat.Nav", dict(stamp=t, **{k: _num(v) if isinstance(v, float) else v for k, v in nav.items()}), t)
        if contacts:
            L.put("/truth/contacts", "roborat.Contacts", dict(stamp=t, pairs=sorted(contacts)), t)
        for e in events:
            self.event(t, e)
        for p in [p for p in self.pending if t >= p[0]]:
            self.pending.remove(p); self._save(*p[1:])

    def event(self, t: float, text: str) -> None:
        self._open(t).put("/event", "roborat.Event", dict(stamp=t, text=str(text)), t)

    def trigger(self, kind: str, t: float, summary: str) -> None:
        """One file per kind of failure and run (the first time it happens)."""
        if kind in self.kinds:
            return
        self.kinds.add(kind); self.event(t, f"FAILURE {kind}: {summary}")
        self.pending.append((t + AFTER_S, kind, t, " ".join(str(summary).split())))

    # ---- output -----------------------------------------------------------------------------------------------------
    def _save(self, kind: str, t: float, summary: str) -> None:
        self._close_segment()                                    # the next message opens a new one
        f = self.out / f"{self.name}__{kind}.mcap"
        part = f.with_suffix(".part")
        with open(part, "wb") as fh:
            w = Writer(fh, compression=CompressionType.ZSTD); w.start(profile="", library="roborat sim.flight")
            schemas, chans, seq = {}, {}, {}
            t0 = int((t - KEEP_S) * NS)
            for _, p in self.seg:
                with open(p, "rb") as sf:
                    for sc, ch, msg in make_reader(sf).iter_messages(log_time_order=True):
                        if msg.log_time < t0:
                            continue
                        if sc.name not in schemas:
                            schemas[sc.name] = w.register_schema(sc.name, sc.encoding, sc.data)
                        if ch.topic not in chans:
                            chans[ch.topic] = w.register_channel(ch.topic, ch.message_encoding, schemas[sc.name]); seq[ch.topic] = 0
                        seq[ch.topic] += 1
                        w.add_message(chans[ch.topic], msg.log_time, msg.data, msg.publish_time, seq[ch.topic])
            import json
            flight = dict(kind=kind, t=round(t, 3), summary=summary, path=self.path, **self.meta)
            for k, v in dict(self.extra, flight=flight).items():
                w.add_metadata(k, {a: b if isinstance(b, str) else json.dumps(b, default=str) for a, b in v.items()})
            w.finish()
        part.replace(f)
        f.with_suffix(".txt").write_text(summary + "\n", encoding="utf-8")
        self.saved.append(dict(file=str(f), kind=kind, t=round(t, 3), summary=summary, mb=round(f.stat().st_size / 1e6, 1), topics=seq))

    def close(self) -> None:
        for p in self.pending:
            self._save(*p[1:])
        self.pending = []
        self._close_segment()
        shutil.rmtree(self.tmp, ignore_errors=True)
