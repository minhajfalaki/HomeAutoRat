"""A house package (docs/house/STANDARD.md) read into plain arrays, and its collision shapes as a MuJoCo model. House frame, metres, Z up, every moving part closed.

    h = House("houses/x")       h.y: house.yaml; h.shapes: [Shape]; h.nodes: {node: [Surface]}; h.model: MjModel with one body per part, furniture or object
"""
from __future__ import annotations

import dataclasses, json, sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]
from glb_read import GLB, to_mj  # noqa: E402

BOX_TRI = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CORNERS = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")).reshape(3, -1).T


@dataclasses.dataclass
class Surface:
    material: str
    V: np.ndarray            # (n, 3) house frame
    F: np.ndarray            # (m, 3)


@dataclasses.dataclass
class Shape:
    i: int
    name: str
    owner: str
    role: str
    V: np.ndarray            # corners, house frame
    F: np.ndarray


def rot(q) -> np.ndarray:
    R = np.zeros(9); q = np.asarray(q, float); mujoco.mju_quat2Mat(R, q / np.linalg.norm(q)); return R.reshape(3, 3)


def hull(P: np.ndarray) -> np.ndarray:
    import open3d as o3d
    m, idx = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).compute_convex_hull(); return np.asarray(idx)[np.asarray(m.triangles)]


def solid(s: dict) -> tuple[np.ndarray, np.ndarray]:
    if s["type"] == "box": V, F = CORNERS * s["half_size"], BOX_TRI
    elif s["type"] == "cylinder":
        n = 24; a = np.arange(n) * 2 * np.pi / n; r, h = s["radius"], s["half_height"]; c = np.stack([r * np.cos(a), r * np.sin(a)], 1); k = np.arange(n); q = (k + 1) % n
        V = np.vstack([np.c_[c, np.full(n, -h)], np.c_[c, np.full(n, h)], [[0, 0, -h], [0, 0, h]]])
        F = np.vstack([np.c_[k, q, k + n], np.c_[q, q + n, k + n], np.c_[q, k, np.full(n, 2 * n)], np.c_[k + n, q + n, np.full(n, 2 * n + 1)]])
    else: V = np.array(s["points"], float); F = hull(V)
    return V @ rot(s.get("quat", [1, 0, 0, 0])).T + s["pos"], F


class House:
    def __init__(self, path):
        """Raises OSError or ValueError if a file is missing or cannot be read at all; what is in them is not judged here."""
        self.path = Path(path); self.y = yaml.safe_load(open(self.path / "house.yaml", encoding="utf-8")); self.c = json.load(open(self.path / "collision.json", encoding="utf-8"))
        if not isinstance(self.y, dict) or not isinstance(self.c, dict): raise ValueError("house.yaml and collision.json have to hold fields, not a list or a text")

    def load_geometry(self) -> None:
        """Needs files that fit their schemas."""
        self.shapes = [Shape(i, s.get("name", f"shape {i}"), s["owner"], s.get("role", ""), *solid(s)) for i, s in enumerate(self.c["shapes"])]
        self.glb = g = GLB(self.path / "visual.glb"); x0, y0 = self.y["frame"]["origin_gltf_xz"]; self.nodes = {}; self.materials = g.materials; self.under = {}
        nodes = g.j["nodes"]; mine = {n: k for k in ("parts", "furniture", "objects") for n in (p["name"] for p in self.y.get(k, []))}
        def walk(i, P, own):                                          # what hangs below a part's node belongs to the part
            n = nodes[i]; W = P @ g.local(n); name = n.get("name", f"node{i}"); own = name if name in mine else own; self.under.setdefault(own or "static", []).append(name)
            if "mesh" in n:
                for p in g.primitives(i):
                    mat = g.materials[p["material"]].get("name", f"material {p['material']}") if p["material"] is not None else ""
                    V = to_mj((np.c_[p["pos"], np.ones(len(p["pos"]))] @ W.T)[:, :3], x0, y0); self.nodes.setdefault(own or "static", []).append(Surface(mat, V, p["idx"]))
            for c in n.get("children", []): walk(c, W, own)
        for r in g.j["scenes"][g.j.get("scene", 0)]["nodes"]: walk(r, np.eye(4), None)
        self.model = mujoco.MjModel.from_xml_string(self.mjcf())
        self.geom_shape = [int(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, k)[1:]) for k in range(self.model.ngeom)]

    @property
    def parts(self) -> dict: return {p["name"]: p for p in self.y["parts"]}

    @property
    def moving(self) -> dict: return {n: p for n, p in self.parts.items() if p["kind"] != "fixed"}

    def mjcf(self) -> str:
        f = lambda v: " ".join(f"{float(x):.6g}" for x in np.ravel(v)); own: dict = {}; asset = []
        for i, s in enumerate(self.c["shapes"]):
            q = f'quat="{f(s.get("quat", [1, 0, 0, 0]))}"'
            if s["type"] == "convex": asset.append(f'<mesh name="m{i}" vertex="{f(s["points"])}"/>')
            size = {"box": lambda: f'type="box" size="{f(s["half_size"])}"', "cylinder": lambda: f'type="cylinder" size="{f([s["radius"], s["half_height"]])}"', "convex": lambda: f'type="mesh" mesh="m{i}"'}[s["type"]]()
            own.setdefault(s["owner"], []).append((i, s, q, size))
        geom = lambda i, s, q, size, off, more="": f'<geom name="s{i}" {size} pos="{f(np.subtract(s["pos"], off))}" {q} {more}/>'
        L = [geom(*g, (0, 0, 0)) for g in own.get("static", [])]
        for n, G in own.items():
            if n == "static": continue
            p = self.moving.get(n); off = p["pivot"] if p else (0, 0, 0); L.append(f'<body name={quoteattr(n)} pos="{f(off)}">')
            if p:
                a = np.array(p["axis"], float) * p["open_sign"]; r = np.radians(p["range"]) if p["kind"] == "hinge" else np.array(p["range"], float)
                L.append(f'<joint name={quoteattr(n)} type="{p["kind"]}" axis="{f(a)}" limited="true" range="{f([min(r[0], r[1] - 1e-4), max(r[1], 1e-4)])}"/>')
            L += [geom(*g, off, 'density="100"') for g in G] + ["</body>"]
        # inertia="shell": also thin pieces compile; the masses are not used
        return f'<mujoco><compiler angle="radian" autolimits="false" balanceinertia="true"/><option gravity="0 0 0"/><size memory="256M"/><asset>{"".join(asset).replace("<mesh ", "<mesh inertia=" + chr(34) + "shell" + chr(34) + " ")}</asset><worldbody>{"".join(L)}</worldbody></mujoco>'

    def pose(self, values: dict | None = None) -> mujoco.MjData:
        """The house with the named parts at these values (degrees or metres), the others closed."""
        m = self.model; d = mujoco.MjData(m)
        for n, v in (values or {}).items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0: d.qpos[m.jnt_qposadr[j]] = np.radians(v) if self.moving[n]["kind"] == "hinge" else v
        mujoco.mj_kinematics(m, d); return d
