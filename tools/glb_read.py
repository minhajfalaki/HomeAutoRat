"""Minimal numpy reader for a plain (non-meshopt) GLB: node world matrices, triangle primitives, materials, images.
Decode a compressed GLB first with tools/decode_glb.cjs. Used by the camera-visual export (tools/06c_visual_mjcf.py)
and the texture tools (tools/10_*.py). glTF frame (Y-up); convert with to_mj() for the manifest frame (Z-up)."""
import json, struct
import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class GLB:
    def __init__(self, path):
        f = open(path, "rb").read()
        assert f[:4] == b"glTF", path
        jl = struct.unpack("<I", f[12:16])[0]
        self.j = json.loads(f[20:20 + jl])
        o = 20 + jl
        bl = struct.unpack("<I", f[o:o + 4])[0]
        self.bin = f[o + 8:o + 8 + bl]
        self.materials = self.j.get("materials", [])

    def view(self, i):
        bv = self.j["bufferViews"][i]; s = bv.get("byteOffset", 0)
        return self.bin[s:s + bv["byteLength"]]

    def acc(self, i):
        a = self.j["accessors"][i]; bv = self.j["bufferViews"][a["bufferView"]]
        dt = np.dtype(CT[a["componentType"]]); nc = NC[a["type"]]
        stride = bv.get("byteStride", 0) or dt.itemsize * nc
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(self.bin, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * nc, offset=off)
        if stride == dt.itemsize * nc:
            out = raw.view(dt).reshape(a["count"], nc)
        else:
            out = np.lib.stride_tricks.as_strided(raw.view(dt), shape=(a["count"], nc), strides=(stride, dt.itemsize))
        out = out.astype(np.float64)
        if a.get("normalized"):
            out /= float(np.iinfo(dt).max)
        return out if nc > 1 else out[:, 0]

    def image_bytes(self, img_index):
        im = self.j["images"][img_index]
        return self.view(im["bufferView"]), im.get("mimeType")

    def texture_image(self, tex_index):
        t = self.j["textures"][tex_index]
        src = t.get("source")
        if src is None:
            src = t.get("extensions", {}).get("EXT_texture_webp", {}).get("source")
        return src

    @staticmethod
    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        T = np.eye(4); T[:3, 3] = n.get("translation", [0, 0, 0])
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        S = np.diag(list(n.get("scale", [1, 1, 1])) + [1])
        M = np.eye(4); M[:3, :3] = R
        return T @ M @ S

    def mesh_nodes(self):
        """Yield (node_index, node_name, world_matrix) for every node with a mesh."""
        out = []
        def walk(i, P):
            n = self.j["nodes"][i]; W = P @ self.local(n)
            if "mesh" in n: out.append((i, n.get("name", f"node{i}"), W))
            for c in n.get("children", []): walk(c, W)
        for r in self.j["scenes"][self.j.get("scene", 0)]["nodes"]: walk(r, np.eye(4))
        return out

    def primitives(self, node_index):
        """Triangle primitives of a node, in the node's local frame: dicts pos, nrm, uv0, uv1, idx (T,3), material."""
        n = self.j["nodes"][node_index]; res = []
        for p in self.j["meshes"][n["mesh"]]["primitives"]:
            if p.get("mode", 4) != 4: continue
            A = p["attributes"]; pos = self.acc(A["POSITION"])
            d = dict(pos=pos, material=p.get("material"))
            d["nrm"] = self.acc(A["NORMAL"]) if "NORMAL" in A else None
            d["uv0"] = self.acc(A["TEXCOORD_0"]) if "TEXCOORD_0" in A else None
            d["uv1"] = self.acc(A["TEXCOORD_1"]) if "TEXCOORD_1" in A else None
            idx = self.acc(p["indices"]).astype(np.int64) if "indices" in p else np.arange(len(pos))
            d["idx"] = idx.reshape(-1, 3)
            res.append(d)
        return res


def to_mj(P, x0, y0):
    """glTF points (N,3) -> manifest frame: X = x - x0, Y = y0 - z, Z = y."""
    return np.stack([P[:, 0] - x0, y0 - P[:, 2], P[:, 1]], axis=1)


def to_mj_dir(D):
    return np.stack([D[:, 0], -D[:, 2], D[:, 1]], axis=1)


def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def srgb2lin(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
