"""Writes boxes and other plain meshes as a GLB (glTF 2.0), in the house frame of docs/house/STANDARD.md with origin_gltf_xz [0, 0]."""
from __future__ import annotations

import json, struct
from pathlib import Path

import numpy as np


def flat_uv(T: np.ndarray, n: np.ndarray, size: float) -> np.ndarray:
    """Texture coordinates for loose triangles T (m, 3, 3) with normals n: the picture lies flat on every face, `size` metres wide, and runs on from one face to the next in the same plane."""
    up = np.abs(n[:, 2]) > 0.7; a = np.stack([-n[:, 1], n[:, 0]], 1); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    level = np.einsum("kij,kj->ki", T[:, :, :2], a); u = np.where(up[:, None], T[:, :, 0], level); v = np.where(up[:, None], T[:, :, 1], T[:, :, 2]); return np.stack([u, -v], 2).reshape(-1, 2) / size


def write(path, nodes: dict, materials: dict, textures: dict | None = None) -> None:
    """nodes: {name: [(material, V (n, 3) house frame, F (m, 3))]}; materials: {name: (r, g, b, a)}, a < 1: glass; textures: {material: (JPEG or PNG bytes, its width in metres)}. Faces are flat shaded."""
    blob = bytearray(); views, accs, meshes, N = [], [], [], []; mi = {n: i for i, n in enumerate(materials)}; textures = textures or {}
    def view(b, **more):
        while len(blob) % 4: blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(b), **more)); blob.extend(b); return len(views) - 1
    def add(a, target, kind):
        q = dict(bufferView=view(a.tobytes(), target=target), componentType=5126 if a.dtype == np.float32 else 5125, count=len(a), type=kind)
        if kind == "VEC3": q.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accs.append(q); return len(accs) - 1
    for name, prims in nodes.items():
        P = []
        for mat, V, F in prims:
            H = np.asarray(V, float)[np.asarray(F)]; T = H.reshape(-1, 3); T = np.stack([T[:, 0], T[:, 2], -T[:, 1]], 1); q = T.reshape(-1, 3, 3); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            at = dict(POSITION=add(T.astype(np.float32), 34962, "VEC3"), NORMAL=add(np.repeat(n, 3, 0).astype(np.float32), 34962, "VEC3"))
            if mat in textures: at["TEXCOORD_0"] = add(flat_uv(H, np.stack([n[:, 0], -n[:, 2], n[:, 1]], 1), textures[mat][1]).astype(np.float32), 34962, "VEC2")
            P.append(dict(attributes=at, indices=add(np.arange(len(T), dtype=np.uint32), 34963, "SCALAR"), material=mi[mat]))
        meshes.append(dict(name=name, primitives=P)); N.append(dict(name=name, mesh=len(meshes) - 1))
    pics = list({id(b): b for b, _ in textures.values()}.values()); at = {id(b): i for i, b in enumerate(pics)}
    images = [dict(bufferView=view(b), mimeType="image/png" if b[:4] == b"\x89PNG" else "image/jpeg") for b in pics]
    tex = lambda n: dict(baseColorTexture=dict(index=at[id(textures[n][0])])) if n in textures else {}
    M = [dict(name=n, pbrMetallicRoughness=dict(baseColorFactor=list(c), metallicFactor=0.0, roughnessFactor=0.8, **tex(n)), doubleSided=True, **(dict(alphaMode="BLEND") if c[3] < 1 else {})) for n, c in materials.items()]
    while len(blob) % 4: blob.append(0)
    more = dict(images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], textures=[dict(source=i, sampler=0) for i in range(len(pics))]) if pics else {}
    j = json.dumps(dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(N))))], nodes=N, meshes=meshes, materials=M, accessors=accs, bufferViews=views, **more, buffers=[dict(byteLength=len(blob))])).encode()
    j += b" " * (-len(j) % 4); Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
