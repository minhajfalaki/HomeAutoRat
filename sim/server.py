"""Python MuJoCo backend: steps a scene and streams body poses to the web viewer over a WebSocket.

    uv run python -m sim.server                       # real time, ws://localhost:8765, the house of config/house.yaml
    uv run python -m sim.server --house <name>        # another house: a folder in houses/ (docs/house/STANDARD.md)
    uv run python -m sim.server --scene houses/<name>/build/scene_test.xml          # the door test scene (no robot, test actuators)
    uv run python -m sim.server --headless --speed max --seconds 20   # test run, no socket

Protocol (see SPEC_NAV.md, Phase 0)
  server -> client, first message (text JSON):
      {"type":"hello", "bodies":[names in order, world excluded], "timestep", "fps",
       "parts":[{"name","type","lo","hi","cLo","cHi"}], "spawn":[x,y,z]|null, "pose0":[7 floats per body, rest pose],
       "robot": {"root": body name, "torso": body name} | null}
      pose0 is the model's closed pose (qpos0): the viewer measures its GLB node offsets against it. The simulation itself then
      starts from the scene's starting state (custom numerics initial:<joint>, sim/scene.reset_scene).
  server -> client, every 1/30 s (binary, little-endian Float32):
      [ sim_time, then 7 floats per body: x y z qw qx qy qz, then one qpos per part ]
  server -> client, about 5 times a second when there is a robot (text JSON):
      {"type":"state", "fallen", "cmd":[vx,vy,wz], "pos":[x,y,z], "yaw", "tilt", "torso_height",
       "contacts":[{"robot","other","allowed","zone"}] (robot contacts with anything but floor since the last state message)}
      {"type":"nav", "status", "reason", "goal":[x,y,yaw|null]|null, "look":[x,y]|null, "phase", "replans", "path_version"}
  with --pose estimate (SPEC_PERCEPTION 4f) the state message also carries
      "est":{"pose":[x,y,yaw], "true":[x,y,yaw] (navigation centre, same instant), "cov":[xx,xy,yy] m^2, "sigma" m, "status"}
  and nav status may be 'lost', 'degraded', 'uncertain' or 'blocked' (sim/supervisor.py).
  server -> client when they change (text JSON; navigation, SPEC_NAV Phase 3):
      {"type":"nav_path", "version", "pts":[[x,y],...]}                 the planned path (robot -> goal)
      {"type":"nav_grid", "x0","y0","res","nx","ny", "data": base64 uint8 per cell, row-major from (x0,y0)}
          0 free, 1 occupied, 2 inflated, 3 free in a doorway zone, 4 inflated in a zone (between the arms-excluded and full radius)
  server -> client with --sensors (SPEC_PERCEPTION 4b step 10; text JSON):
      {"type":"sensors", "t", "contacts":[{"site","planted","force","pos":[x,y,z]}],
       "tof":[{"name","origin":[x,y,z],"pts":[[x,y,z]|null x 64]}]}     latest ToF frames as world points (zone centre rays), 10 Hz
      {"type":"cam", "t", "w", "h", "ir": base64 JPEG (left IR), "depth": base64 PNG (stereo depth, colour, black = none),
       "render_ms", "match_ms", "skipped"}                                each new camera frame, at most 4 Hz
      The rig runs with lockstep off (sensors.rig): a frame is dropped while the previous one is still being processed.
      {"type":"boxes", "boxes":[{"name","pos","half","there"}]}   the boxes of --box and whether each stands in the scene (also in hello)
  nav also carries "mode" (what the recovery is doing, nav/recovery.py), "blocker" {"type","name","id","at","centre"} | null and "contact"
  client -> server (text JSON; unknown types are ignored):
      box {name, there}   take one of the --box boxes away, or put it back where it stood (not while the robot is there). The robot is not told
      walk {vx,vy,wz}   goal {x,y,yaw}   stop   reset   set_part {name,value}   nav_grid (ask for the grid again)
      place {x,y,yaw, parts:{name:value}, goals:[[x,y,yaw|null],...], settle_ticks}   reset, put the named parts at those joint
          values, and stand the robot with its navigation centre (or its base, without navigation) at x,y facing yaw. With goals:
          the first is given after settle_ticks policy ticks, each next one on the tick after the previous arrives, exactly as
          tools/nav_eval.py does, so a replay of an evaluation case is step-for-step the recorded run (tools/nav_replay.py)
If the scene holds a robot the walking policy fits (robot.walker.Walker finds its joints, free joint and sensors), walk/stop go
to Walker.walk()/stop() and every physics step goes through the walker; reset puts the parts back to their starting state
and the robot back at its spawn. set_part needs a test actuator (<part>_act), which only the door test scene has.
goal {x, y, yaw} (yaw may be null: arrive facing along the path) hands the robot to nav.navigator.Navigator, which plans at once
and then drives the walker through walk() only; walk (teleop), stop and reset cancel it. The nav map comes from the scene and
the house file (sim/nav_bridge.py). Nothing here knows about a particular house: bodies, parts, spawn and robot come
from the MJCF, doorways from the manifest.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from sim.house import HOUSE
from sim.scene import reset_scene

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = HOUSE.robot
STREAM_HZ = 30
STATE_HZ = 5


class SimWorld:
    """The MuJoCo model + data, and the little the protocol needs from them."""

    def __init__(self, scene: Path, no_nav: bool = False, sensors: bool = False, estimate: bool = False, seed: int = 0, boxes=()):
        """boxes: (x, y, size) cubes put on the floor that are not in the house model; navigation is not told (tests of the obstacle layers)."""
        self.boxes = []
        if boxes:
            spec = mujoco.MjSpec.from_file(str(scene))
            for i, (x, y, s) in enumerate(boxes):
                b = spec.worldbody.add_body(name=f"added_box_{i + 1}", mocap=True, pos=[x, y, s / 2])
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2] * 3, rgba=[0.55, 0.45, 0.35, 1.0], group=1)
                self.boxes.append(dict(name=f"added_box_{i + 1}", pos=[x, y, s / 2], half=[s / 2] * 3, there=True))
            self.model = spec.compile()
        else:
            self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.body_ids = list(range(1, m.nbody))  # skip world
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in self.body_ids]
        self.parts = []  # 1-dof hinge/slide joints of the house, found by name (a free-floating body's tree, i.e. a robot, is not a part)
        free_roots = {int(m.body_rootid[m.jnt_bodyid[j]]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        for j in range(m.njnt):
            if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                continue
            if int(m.body_rootid[m.jnt_bodyid[j]]) in free_roots:
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_act")
            p = dict(name=name, type="hinge" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else "slide",
                     lo=float(m.jnt_range[j, 0]), hi=float(m.jnt_range[j, 1]), qadr=int(m.jnt_qposadr[j]), act=act)
            if act >= 0:
                p["cLo"], p["cHi"] = (float(x) for x in m.actuator_ctrlrange[act])
            else:
                p["cLo"], p["cHi"] = p["lo"], p["hi"]
            self.parts.append(p)
        self.part_by_name = {p["name"]: p for p in self.parts}
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot_spawn")
        mujoco.mj_forward(m, self.data)
        self.spawn = [float(x) for x in self.data.site_xpos[sid]] if sid >= 0 else None
        self.pose0 = np.concatenate([self.data.xpos[1:], self.data.xquat[1:]], axis=1).ravel().tolist()  # closed pose, x y z w x y z
        reset_scene(m, self.data)                     # starting state of the parts (initial:<joint> numerics)
        self.walker = self._make_walker()
        self._spawn0 = None if not self.walker else (np.array(self.walker.spawn_pos, float).copy(), self.walker.spawn_yaw)
        self.last_walk = (0.0, 0.0, 0.0)
        self.goal = None
        self.nav = self.scene_nav = None
        self._n = 0                                   # physics steps since start (the walker's policy runs every `substeps`)
        self._grid_hash = None
        self._contacts: set = set()
        self._script: list = []                       # scheduled goals from `place`
        self._script_at = -1                          # policy tick for the first one
        if self.walker and not no_nav:
            self._make_nav()
        self.rig = None
        self.sensors, self.seed = sensors, seed
        self.estimate = bool(estimate and self.nav)
        self.stack = self.sup = None
        if self.estimate:
            self._make_estimate()
        elif sensors and self.walker:
            self._make_rig()

    def _make_estimate(self):
        """A new estimator, started from the pose the robot stands at now (its known start pose): at start-up and after every
        reset or place. Navigation reads it instead of the true pose, under sim/supervisor.py's rules."""
        from nav.navigator import Navigator
        from sim.estimated import EstimateStack
        from sim.supervisor import Rules, Supervisor
        if self.stack is not None:
            self.stack.close()
        sn = self.scene_nav
        self.stack = EstimateStack(self.model, self.data, self.walker, sn.robot.centre_offset, seed=self.seed, doors=sn.door_layer,
                                   obstacles=sn.obstacles)
        self.nav = Navigator(sn.map, self.stack, sn.walk, sn.fallen, sn.nav_params())
        self.sup = Supervisor(self.nav, Rules.from_config(self.stack.cfg, self.stack.sensor_cfg), sigma=self.stack.sigma,
                              lost=self.stack.lost, tof=self.stack.tof_range, vision_age=self.stack.vision_age, recovery=sn.recovery(self.nav, self.stack))
        self._path_sent = -1
        if self.sensors:
            self._view_rig(self.stack.rig)

    def _make_rig(self):
        """All simulated sensors (needs a model with them: scene_sensors*.xml)."""
        from sensors.rig import SensorRig
        self._view_rig(SensorRig(self.model, lockstep=False))

    def _view_rig(self, rig):
        m = self.model
        self.rig = rig
        self._tof_latest: dict = {}; self._cam_latest = None; self._cam_sent_t = -1.0
        self._tof_dirs = {}
        for t in self.rig.tofs:
            zr, zc = t.zones
            self._tof_dirs[t.name] = t.dirs_site.reshape(zr * zc, t.k, 3).mean(1)       # zone centre directions, site frame
        self._foot_site = {f.name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f.name.split("/")[1]) for f in self.rig.feet}
        print(f"sensors: {len(self.rig.sensors) + (1 if self.rig.cam else 0)} streams, camera {self.rig.cam.K.w}x{self.rig.cam.K.h}"
              f" {self.rig.cam.mode}", flush=True)

    def _rig_step(self):
        samples = self.stack.step() if self.stack else self.rig.step(self.model, self.data)
        if not self.rig:                              # estimate without --sensors: nothing to show
            return
        for smp in samples:
            if smp.sensor.startswith("tof/"):
                self._tof_latest[smp.sensor] = smp
            elif smp.sensor == "d435i":
                self._cam_latest = smp

    def sensor_msgs(self) -> list[str]:
        """Latest contact / ToF state, and the newest camera frame if it is new and 0.25 s have passed since the last one sent."""
        if not self.rig:
            return []
        d = self.data
        out = [{"type": "sensors", "t": round(float(d.time), 3),
                "contacts": [{"site": f.name.split("/")[1], "planted": bool(f.state), "force": round(float(d.sensordata[f.adr]), 1),
                              "pos": [round(float(v), 3) for v in d.site_xpos[self._foot_site[f.name]]]} for f in self.rig.feet],
                "tof": []}]
        for t in self.rig.tofs:
            smp = self._tof_latest.get(t.name)
            if smp is None:
                continue
            R = d.site_xmat[t.sid].reshape(3, 3); o = d.site_xpos[t.sid]
            r = smp.data.ravel(); P = o + (self._tof_dirs[t.name] @ R.T) * np.nan_to_num(r)[:, None]
            out[0]["tof"].append({"name": t.name.split("/")[1], "origin": [round(float(v), 3) for v in o],
                                  "pts": [None if not np.isfinite(rv) else [round(float(v), 3) for v in p] for rv, p in zip(r, P)]})
        c = self._cam_latest
        if c is not None and c.t_sample > self._cam_sent_t and (d.time - self._cam_sent_t >= 0.25 or d.time < self._cam_sent_t):
            import cv2
            self._cam_sent_t = c.t_sample
            fr = c.data
            ok, jp = cv2.imencode(".jpg", fr.left, [cv2.IMWRITE_JPEG_QUALITY, 75])
            z = fr.depth if fr.depth is not None else np.zeros_like(fr.depth_true)
            col = cv2.applyColorMap((255 * (1 - np.clip(z / 4.0, 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO); col[z <= 0] = 0
            ok2, pn = cv2.imencode(".png", cv2.resize(col, (fr.left.shape[1] // 2, fr.left.shape[0] // 2), interpolation=cv2.INTER_NEAREST))
            out.append({"type": "cam", "t": round(float(c.t_sample), 3), "w": int(fr.left.shape[1]), "h": int(fr.left.shape[0]),
                        "ir": base64.b64encode(jp.tobytes()).decode(), "depth": base64.b64encode(pn.tobytes()).decode(),
                        "render_ms": round(1e3 * fr.render_s, 1), "match_ms": round(1e3 * fr.match_s, 1), "skipped": self.rig.timing.skipped})
        return [json.dumps(o) for o in out]

    def _make_nav(self):
        """Navigation map + navigator (needs the house file; skipped with a message if missing)."""
        try:
            from nav.navigator import Navigator
            from sim.nav_bridge import SceneNav
        except ImportError as e:
            print(f"no navigation: {e}", flush=True); return
        if not HOUSE.yaml.exists():
            print(f"no navigation: {HOUSE.yaml} missing", flush=True); return
        t0 = time.perf_counter()
        self.scene_nav = SceneNav(self.model, self.data, self.walker, new_bodies=[b["name"] for b in self.boxes])
        sn = self.scene_nav
        self.nav = Navigator(sn.map, sn.pose, sn.walk, sn.fallen, sn.nav_params())
        print(f"navigation map {sn.map.spec.nx}x{sn.map.spec.ny} cells of {sn.map.spec.res} m, {len(sn.doors)} doorway zones, "
              f"r_full {sn.robot.footprint.r_full:.3f} m, r_zone {sn.robot.footprint.r_zone:.3f} m ({time.perf_counter() - t0:.1f} s)", flush=True)

    def _make_walker(self):
        """A Walker if the scene holds a robot the policy fits, else None (e.g. the door test scene)."""
        if not any(self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(self.model.njnt)):   # no free body: no robot
            return None
        try:
            from robot.walker import Walker
        except ImportError:                           # onnxruntime/pyyaml missing: stream the passive scene
            return None
        try:
            return Walker(self.model, self.data)
        except ValueError as e:
            print(f"no walker: {e}", flush=True)
            return None

    def robot_info(self):
        if not self.walker:
            return None
        m = self.model
        root = int(m.body_rootid[self.walker.torso])
        return {"root": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root), "torso": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, self.walker.torso)}

    def state_msg(self) -> str | None:
        if not self.walker:
            return None
        s = self.walker.state()
        msg = {"type": "state", "fallen": bool(s.fallen), "cmd": [round(float(v), 3) for v in s.command],
               "pos": [round(float(v), 3) for v in s.pos], "yaw": round(float(s.yaw), 3), "tilt": round(float(s.tilt_deg), 1),
               "torso_height": round(float(s.torso_height), 3), "contacts": self._take_contacts()}
        if self.stack:
            C = self.stack.cov()
            msg["est"] = {"pose": [round(float(v), 4) for v in self.stack.pose()],
                          "true": [round(float(v), 4) for v in self.scene_nav.pose.pose()],
                          "cov": [float(C[0, 0]), float(C[0, 1]), float(C[1, 1])], "sigma": round(self.stack.sigma(), 4),
                          "status": "lost" if self.stack.lost() else "ok"}
        return json.dumps(msg)

    def _take_contacts(self) -> list[dict]:
        """Robot contacts (not with floor) since the last state message; allowed = arm in a doorway zone (decision 45)."""
        out = [{"robot": rb, "other": ob, "allowed": al, "zone": zn} for rb, ob, al, zn in sorted(self._contacts, key=str)]
        self._contacts.clear()
        return out

    def nav_msgs(self) -> list[str]:
        """nav status (every call), plus the path and grid when they changed."""
        if not self.nav:
            return []
        out = []
        snap = self.nav.snapshot()
        if self.boxes and getattr(self, "_boxes_new", False):
            self._boxes_new = False; out.append(json.dumps({"type": "boxes", "boxes": self.boxes}))
        if snap["path_version"] != getattr(self, "_path_sent", -1) and self.nav.result is not None and self.nav.result.ok:
            self._path_sent = snap["path_version"]
            out.append(json.dumps({"type": "nav_path", "version": snap["path_version"],
                                   "pts": [[round(float(a), 3), round(float(b), 3)] for a, b in self.nav.result.path]}))
        h, cm = self.nav.map_hash, self.nav.cm
        if cm is None:
            h, cm = self.scene_nav.map.current()
        if h != self._grid_hash:
            self._grid_hash = h
            sp = cm.spec
            out.append(json.dumps({"type": "nav_grid", "x0": sp.x0, "y0": sp.y0, "res": sp.res, "nx": sp.nx, "ny": sp.ny,
                                   "data": base64.b64encode(np.ascontiguousarray(cm.classes()).tobytes()).decode()}))
        out.append(json.dumps({"type": "nav", **snap}))
        if self.stack:
            out.append(json.dumps(self.obstacles_msg()))
        return out

    def obstacles_msg(self) -> dict:
        """The live obstacle cells near the robot and the remembered changes (perception/obstacles.py), as the robot believes them."""
        ob = self.scene_nav.obstacles; sp = ob.spec; iy, ix = np.nonzero(ob.occupied() & (ob.cid == 0)); cy, cx = np.nonzero(ob.cid)
        xy = lambda a, b: [[round(float(v), 3) for v in p] for p in zip(*sp.centre_of(a, b))]
        return {"type": "nav_obstacles", "t": round(float(self.data.time), 2), "res": sp.res, "live": xy(iy, ix), "cells": xy(cy, cx),
                "changes": [{"id": c.id, "t_first": round(c.t_first, 1), "centre": [round(v, 3) for v in c.centre], "top": round(c.top, 2),
                             "outline": [[round(float(v), 3) for v in p] for p in c.outline]} for c in ob.changes.values() if c.outline is not None]}

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def hello(self) -> str:
        return json.dumps({
            "type": "hello", "bodies": self.body_names, "timestep": self.timestep, "fps": STREAM_HZ,
            "parts": [{k: p[k] for k in ("name", "type", "lo", "hi", "cLo", "cHi")} for p in self.parts],
            "spawn": self.spawn, "pose0": self.pose0, "robot": self.robot_info(), "boxes": self.boxes,
        })

    def frame(self) -> bytes:
        d = self.data
        n = len(self.body_ids)
        out = np.empty(1 + 7 * n + len(self.parts), dtype="<f4")
        out[0] = d.time
        q = out[1:1 + 7 * n].reshape(n, 7)
        q[:, 0:3] = d.xpos[1:]
        q[:, 3:7] = d.xquat[1:]  # w x y z
        out[1 + 7 * n:] = [d.qpos[p["qadr"]] for p in self.parts]
        return out.tobytes()

    def step(self):
        if self.walker:
            if self.nav and self._n % self.walker.substeps == 0:
                if self._script and (self._n // self.walker.substeps == self._script_at
                                     or (self._script_at < 0 and self.nav.status == "arrived")):
                    g = self._script.pop(0); self._script_at = -1    # scheduled goal (place): same tick as nav_eval
                    self.goal = tuple(g); self._set_goal(g)
                elif self._script and self._script_at < 0 and self.nav.status in ("unreachable", "stuck", "fell", "idle"):
                    self._script = []
                if self.sup:                                                # before the policy tick that will use its command
                    self.sup.update(self.data.time, self.walker.policy_dt, self.walker.cmd)
                    if self.nav.status not in ("walking", "blocked") and any(self.last_walk) and self.sup.obstructed(self.last_walk):
                        self.last_walk = (0.0, 0.0, 0.0); self.walker.walk(0.0, 0.0, 0.0)     # the safety stop, on teleop
                else:
                    self.nav.update(self.data.time, self.walker.policy_dt)
                for rb, ob, allowed, zname, _ in self.scene_nav.contacts():   # robot contacts since the last state message
                    self._contacts.add((rb, ob, allowed, zname))
            self._n += 1
            self.walker.step()                        # policy every `substeps` steps, PD torques, mj_step
            if self.rig or self.stack:
                self._rig_step()
        else:
            mujoco.mj_step(self.model, self.data)

    def reset(self):
        self._script = []
        if self.nav:
            self.nav.cancel()
        for b in self.boxes:                          # reset_scene puts them back
            b["there"] = True
        self._boxes_new = True
        reset_scene(self.model, self.data)            # mj_resetData (ctrl = 0) + parts at their starting state
        self._contacts.clear()
        if self.scene_nav:
            self.scene_nav.new_start()                # door beliefs persist across goals, not across a reset
        if self.walker:
            self.walker.reset()
        if self.estimate:
            self._make_estimate()
        self._n = 0

    def place(self, x: float, y: float, yaw: float, parts: dict) -> None:
        """Reset, set parts directly (no actuator needed), and stand the robot at (x, y, yaw) on the floor there."""
        self.reset()
        m, d = self.model, self.data
        for name, v in (parts or {}).items():
            p = self.part_by_name.get(name)
            if p and isinstance(v, (int, float)) and np.isfinite(v):
                d.qpos[p["qadr"]] = min(p["hi"], max(p["lo"], float(v)))
        mujoco.mj_forward(m, d)
        if not self.walker:
            return
        bx, by = self.scene_nav.base_pose_for(x, y, yaw) if self.scene_nav else (x, y)
        root = int(m.body_rootid[self.walker.torso]); g = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 0.5]), np.array([0.0, 0.0, -1.0]), None, 1, root, g)
        self.walker.spawn_pos = np.array([bx, by, 0.0 if dist < 0 else 0.5 - dist]); self.walker.spawn_yaw = yaw
        self.walker.reset()
        self.walker.spawn_pos, self.walker.spawn_yaw = self._spawn0[0].copy(), self._spawn0[1]   # R still goes to the real spawn
        if self.estimate:
            self._make_estimate()                     # the placed pose is the new known start pose
        self._n = 0

    def set_box(self, name: str, there: bool) -> bool:
        """Take a box out of the scene (it is parked under the floor) or put it back. Refused where the robot stands."""
        b = next((b for b in self.boxes if b["name"] == name), None)
        if b is None:
            return False
        if there and self.walker and np.hypot(*(np.array(b["pos"][:2]) - self.data.qpos[self.walker.bq:self.walker.bq + 2])) < 0.35 + 1.5 * b["half"][0]:
            return False
        i = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)])
        self.data.mocap_pos[i] = [b["pos"][0], b["pos"][1], b["pos"][2] if there else -5.0]; b["there"] = bool(there); self._boxes_new = True
        return True

    def _set_goal(self, g):
        (self.sup or self.nav).set_goal(*g, t=self.data.time)

    def handle(self, msg: dict):
        t = msg.get("type")
        if t == "set_part":
            p = self.part_by_name.get(msg.get("name"))
            v = msg.get("value")
            if p and p["act"] >= 0 and isinstance(v, (int, float)) and np.isfinite(v):
                self.data.ctrl[p["act"]] = min(p["cHi"], max(p["cLo"], float(v)))
        elif t == "reset":
            self.reset()
        elif t == "walk":
            v = [msg.get(k, 0.0) for k in ("vx", "vy", "wz")]
            if all(isinstance(x, (int, float)) and np.isfinite(x) for x in v):
                self.last_walk = tuple(float(x) for x in v)
                if self.nav and self.nav.status not in ("idle",) and any(self.last_walk):
                    self.nav.cancel()                 # teleop takes over
                if self.walker:
                    self.walker.walk(*self.last_walk)
        elif t == "stop":
            self._script = []
            self.last_walk = (0.0, 0.0, 0.0)
            self.goal = None
            if self.nav:
                self.nav.cancel()
            if self.walker:
                self.walker.stop()
        elif t == "goal":
            x, y, yaw = msg.get("x"), msg.get("y"), msg.get("yaw")
            fin = lambda v: isinstance(v, (int, float)) and np.isfinite(v)
            if fin(x) and fin(y) and (yaw is None or fin(yaw)):
                self.goal = (float(x), float(y), None if yaw is None else float(yaw))
                if self.nav and not self.walker.fallen:
                    self._set_goal(self.goal)
        elif t == "place":
            x, y, yaw = msg.get("x"), msg.get("y"), msg.get("yaw", 0.0)
            fin = lambda v: isinstance(v, (int, float)) and np.isfinite(v)
            if fin(x) and fin(y) and fin(yaw):
                self.place(float(x), float(y), float(yaw), msg.get("parts") or {})
                self._grid_hash = None                # doors may have moved: resend the grid
                goals = [g for g in msg.get("goals") or [] if isinstance(g, list) and len(g) >= 2 and fin(g[0]) and fin(g[1])]
                st = msg.get("settle_ticks", 0)
                if goals and self.nav and isinstance(st, int) and st >= 0:
                    self._script = [(float(g[0]), float(g[1]), float(g[2]) if len(g) > 2 and fin(g[2]) else None) for g in goals]
                    self._script_at = st
        elif t == "box":
            self.set_box(msg.get("name"), bool(msg.get("there")))
        elif t == "nav_grid":
            self._grid_hash = None                    # resend on the next state tick
        # unknown types: ignored


def run_headless(world: SimWorld, seconds: float, speed: str):
    t0 = time.perf_counter()
    n = int(seconds / world.timestep)
    for i in range(n):
        world.step()
        if speed != "max":
            target = (i + 1) * world.timestep * (1.0 / float(speed))
            dt = target - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)
    wall = time.perf_counter() - t0
    print(f"headless: {world.data.time:.2f} s sim in {wall:.2f} s wall, real-time factor {world.data.time / wall:.1f}x, "
          f"{len(world.body_names)} bodies, {len(world.parts)} parts, frame {len(world.frame())} bytes, robot {world.robot_info()}"
          + (f", fallen {world.walker.fallen}" if world.walker else ""))


async def serve(world: SimWorld, host: str, port: int, speed: float):
    import websockets

    clients: set = set()
    lock_msgs: list[dict] = []

    async def handler(ws):
        await ws.send(world.hello())
        world._grid_hash = None                       # a new viewer needs the grid
        clients.add(ws)
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if isinstance(msg, dict):
                    lock_msgs.append(msg)
        finally:
            clients.discard(ws)

    async def physics_loop():
        ts = world.timestep
        t0 = time.perf_counter()
        sim0 = world.data.time
        next_send = last_t = next_state = next_sens = 0.0
        while True:
            while lock_msgs:
                world.handle(lock_msgs.pop(0))
            if world.data.time < last_t:
                t0, sim0 = time.perf_counter(), 0.0   # a reset rewound the clock: re-anchor
            last_t = world.data.time
            target = (time.perf_counter() - t0) * speed + sim0
            n = 0; w0 = time.perf_counter()
            # cap the catch-up, in steps and in wall time (the estimator runs well under real time), so a slow machine runs in
            # slow motion and frames and commands keep flowing
            while world.data.time < target and n < 500 and time.perf_counter() - w0 < 0.05:
                world.step(); n += 1
            if world.data.time < target:
                t0 = time.perf_counter() - (world.data.time - sim0) / speed
            now = world.data.time
            if now >= next_send or now < next_send - 1.0:
                next_send = now + 1.0 / STREAM_HZ
                if clients:
                    websockets.broadcast(clients, world.frame())
            if world.walker and (now >= next_state or now < next_state - 1.0):
                next_state = now + 1.0 / STATE_HZ
                if clients:
                    websockets.broadcast(clients, world.state_msg())
                    for m_ in world.nav_msgs():
                        websockets.broadcast(clients, m_)
            if world.rig and (now >= next_sens or now < next_sens - 1.0):
                next_sens = now + 0.1
                if clients:
                    for m_ in world.sensor_msgs():
                        websockets.broadcast(clients, m_)
            await asyncio.sleep(ts)

    async with websockets.serve(handler, host, port, max_size=2**16):
        print(f"streaming {len(world.body_names)} bodies ({len(world.parts)} parts) at ws://{host}:{port}  dt={ts_str(world)}", flush=True)
        await physics_loop()


def ts_str(w: SimWorld) -> str:
    return f"{w.timestep * 1000:g} ms"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--headless", action="store_true", help="no socket; step and exit (for tests)")
    ap.add_argument("--speed", default="1", help="real-time multiple, or 'max' (headless only)")
    ap.add_argument("--seconds", type=float, default=10.0, help="sim seconds to run when --headless")
    ap.add_argument("--box", action="append", default=[], metavar="X:Y:SIZE", help="put a cube that is not in the house model on the floor (repeat for more)")
    ap.add_argument("--no-nav", action="store_true", help="do not build the navigation map (faster start, teleop only)")
    ap.add_argument("--pose", choices=("truth", "estimate"), help="what navigation reads (default: config/nav.yaml pose_source)."
                    " 'estimate' runs the sensors and the estimator (scene_sensors.xml), well under real time")
    ap.add_argument("--sensors", action="store_true", help="run the simulated sensors (scene_sensors.xml) and "
                    "stream camera, depth, ToF and foot contacts to the viewer")
    a = ap.parse_args()
    from sim.estimated import nav_config
    pose = a.pose or (nav_config()["pose_source"] if a.scene == DEFAULT_SCENE and not a.no_nav else "truth")
    if (a.sensors or pose == "estimate") and a.scene == DEFAULT_SCENE:
        a.scene = HOUSE.sensors
    if a.scene in (HOUSE.robot, HOUSE.sensors):
        HOUSE.need(a.scene)
    world = SimWorld(a.scene, no_nav=a.no_nav, sensors=a.sensors, estimate=pose == "estimate",
                     boxes=[tuple(float(v) for v in b.split(":")) for b in a.box])
    if a.headless:
        run_headless(world, a.seconds, a.speed)
    else:
        if a.speed == "max":
            ap.error("--speed max is only for --headless")
        try:
            asyncio.run(serve(world, a.host, a.port, float(a.speed)))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
