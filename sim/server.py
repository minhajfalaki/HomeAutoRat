"""Python MuJoCo backend: steps a scene and streams body poses to the web viewer over a WebSocket.

    uv run python -m sim.server                       # real time, ws://localhost:8765, model/scene_bhl_apartment.xml
    uv run python -m sim.server --scene model/scene_test.xml          # the door test scene (no robot, test actuators)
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
      {"type":"state", "fallen", "cmd":[vx,vy,wz], "pos":[x,y,z], "yaw", "tilt", "torso_height"}
  client -> server (text JSON; unknown types are ignored):
      walk {vx,vy,wz}   goal {x,y,yaw}   stop   reset   set_part {name,value}
If the scene holds a robot the walking policy fits (robot.walker.Walker finds its joints, free joint and sensors), walk/stop go
to Walker.walk()/stop() and every physics step goes through the walker; reset puts the parts back to their starting state
and the robot back at its spawn. set_part needs a test actuator (<part>_act), which only the door test scene has.
goal is stored for Phase 3. Nothing here knows about a particular house: bodies, parts, spawn and robot come from the MJCF.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from sim.scene import reset_scene

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT / "model" / "scene_bhl_apartment.xml"
STREAM_HZ = 30
STATE_HZ = 5


class SimWorld:
    """The MuJoCo model + data, and the little the protocol needs from them."""

    def __init__(self, scene: Path):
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
        self.last_walk = (0.0, 0.0, 0.0)
        self.goal = None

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
        return json.dumps({"type": "state", "fallen": bool(s.fallen), "cmd": [round(float(v), 3) for v in s.command],
                           "pos": [round(float(v), 3) for v in s.pos], "yaw": round(float(s.yaw), 3), "tilt": round(float(s.tilt_deg), 1),
                           "torso_height": round(float(s.torso_height), 3)})

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def hello(self) -> str:
        return json.dumps({
            "type": "hello", "bodies": self.body_names, "timestep": self.timestep, "fps": STREAM_HZ,
            "parts": [{k: p[k] for k in ("name", "type", "lo", "hi", "cLo", "cHi")} for p in self.parts],
            "spawn": self.spawn, "pose0": self.pose0, "robot": self.robot_info(),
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
            self.walker.step()                        # policy every `substeps` steps, PD torques, mj_step
        else:
            mujoco.mj_step(self.model, self.data)

    def reset(self):
        reset_scene(self.model, self.data)            # mj_resetData (ctrl = 0) + parts at their starting state
        if self.walker:
            self.walker.reset()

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
                if self.walker:
                    self.walker.walk(*self.last_walk)
        elif t == "stop":
            self.last_walk = (0.0, 0.0, 0.0)
            self.goal = None
            if self.walker:
                self.walker.stop()
        elif t == "goal":
            self.goal = tuple(float(msg.get(k, 0.0)) for k in ("x", "y", "yaw"))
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
        next_send = last_t = next_state = 0.0
        while True:
            while lock_msgs:
                world.handle(lock_msgs.pop(0))
            if world.data.time < last_t:
                t0, sim0 = time.perf_counter(), 0.0   # a reset rewound the clock: re-anchor
            last_t = world.data.time
            target = (time.perf_counter() - t0) * speed + sim0
            n = 0
            while world.data.time < target and n < 500:  # cap catch-up so a slow machine runs in slow motion
                world.step(); n += 1
            if n == 500:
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
    a = ap.parse_args()
    world = SimWorld(a.scene)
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
