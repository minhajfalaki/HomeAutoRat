"""Python MuJoCo backend: steps a scene and streams body poses to the web viewer over a WebSocket.

    uv run python -m sim.server                       # real time, ws://localhost:8765
    uv run python -m sim.server --headless --speed max --seconds 20   # test run, no socket

Protocol (see SPEC_NAV.md, Phase 0)
  server -> client, first message (text JSON):
      {"type":"hello", "bodies":[names in order, world excluded], "timestep", "fps",
       "parts":[{"name","type","lo","hi","cLo","cHi"}], "spawn":[x,y,z]|null, "pose0":[7 floats per body, rest pose]}
  server -> client, every 1/30 s (binary, little-endian Float32):
      [ sim_time, then 7 floats per body: x y z qw qx qy qz, then one qpos per part ]
  client -> server (text JSON; unknown types are ignored):
      walk {vx,vy,wz}   goal {x,y,yaw}   stop   reset   set_part {name,value}
walk/goal/stop are accepted and stored but do nothing until the walker exists (Phase 1/3).
Nothing here knows about a particular house: bodies, parts and spawn come from the MJCF.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT / "model" / "scene_test.xml"
STREAM_HZ = 30


class SimWorld:
    """The MuJoCo model + data, and the little the protocol needs from them."""

    def __init__(self, scene: Path):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.body_ids = list(range(1, m.nbody))  # skip world
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in self.body_ids]
        self.parts = []  # 1-dof hinge/slide joints, found by name
        for j in range(m.njnt):
            if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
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
        self.pose0 = np.concatenate([self.data.xpos[1:], self.data.xquat[1:]], axis=1).ravel().tolist()  # rest pose, x y z w x y z
        self.last_walk = (0.0, 0.0, 0.0)
        self.goal = None

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def hello(self) -> str:
        return json.dumps({
            "type": "hello", "bodies": self.body_names, "timestep": self.timestep, "fps": STREAM_HZ,
            "parts": [{k: p[k] for k in ("name", "type", "lo", "hi", "cLo", "cHi")} for p in self.parts],
            "spawn": self.spawn, "pose0": self.pose0,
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
        mujoco.mj_step(self.model, self.data)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)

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
            self.last_walk = tuple(float(msg.get(k, 0.0)) for k in ("vx", "vy", "wz"))
        elif t == "stop":
            self.last_walk = (0.0, 0.0, 0.0)
            self.goal = None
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
          f"{len(world.body_names)} bodies, {len(world.parts)} parts, frame {len(world.frame())} bytes")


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
        next_send = last_t = 0.0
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
