"""Stereo IR camera, D435i style (SPEC_PERCEPTION 4b steps 1 and 3).

Two MuJoCo cameras `ir_left` / `ir_right` (baseline apart, rectified by construction: same orientation and intrinsics, offset
along the camera x axis), rendered offscreen at the configured resolution and turned to grayscale. MuJoCo renders visible light;
the real imagers see near-IR. The grey levels of the visible-light rendering stand in for it (the texture work matched surface
contrast to the real flat, decision 66).

IR projector, `passive` or `active`: a fixed fan of rays from the projector (between the imagers) is cast with mj_multiRay; each
hit point is projected into both cameras and drawn as a small dot whose brightness falls with 1/d^2, where the camera can see
the point (its own true depth there agrees). Both images then carry the same dots, as with the real projector.
Then Gaussian read noise and a slight blur. The true depth image of the left camera (MuJoCo's depth buffer, metres along the
optical axis) is returned alongside, for scoring only.

Intrinsics: pinhole, square pixels, principal point at the image centre, fy = (H / 2) / tan(vfov / 2), the vertical FOV from
the datasheet (horizontal FOV follows from the aspect ratio).
"""
from __future__ import annotations

import dataclasses
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import mujoco
import numpy as np

from sensors.base import Sensor
from sensors.config import SensorConfig
from sensors.raycast import cast


@dataclasses.dataclass
class Intrinsics:
    w: int
    h: int
    fx: float
    fy: float
    cx: float
    cy: float

    @staticmethod
    def from_fovy(w: int, h: int, fovy_deg: float) -> "Intrinsics":
        f = (h / 2) / math.tan(math.radians(fovy_deg) / 2)
        return Intrinsics(w, h, f, f, (w - 1) / 2, (h - 1) / 2)

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


@dataclasses.dataclass
class StereoFrame:
    left: np.ndarray            # uint8 (h, w)
    right: np.ndarray
    depth_true: np.ndarray      # float32 (h, w), metres along the left camera's optical axis (0 = nothing)
    mode: str
    dots: int                   # projector dots drawn in the left image
    render_s: float             # wall time of rendering + dots
    depth: np.ndarray | None = None   # stereo depth (StereoDepth), filled by SensorRig when matching is on
    match_s: float = 0.0              # wall time of the matching


def _gl_name(r) -> str:
    try:
        from OpenGL.GL import GL_RENDERER, glGetString
        if r._gl_context:
            r._gl_context.make_current()
        return glGetString(GL_RENDERER).decode()
    except Exception as e:                                        # PyOpenGL missing or no context: not fatal
        return f"unknown ({type(e).__name__})"


NEAR = 0.22743600                 # m: nothing nearer than this to the camera is drawn (depth is used from 0.3 m on)


class StereoCamera(Sensor):
    name = "d435i"

    def __init__(self, m, cfg: SensorConfig, rng: np.random.Generator, mode: str | None = None, clock_offset_s: float = 0.0,
                 exact_truth: bool = False):
        super().__init__(cfg.get("d435i.fps"), cfg.get("d435i.latency_s"), clock_offset_s)
        w, h = cfg.get("d435i.resolution")
        self.K = Intrinsics.from_fovy(w, h, cfg.get("d435i.depth_fov_deg")[1])
        self.baseline = cfg.get("d435i.baseline_m")
        self.cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("ir_left", "ir_right")]
        if min(self.cams) < 0:
            raise KeyError("model has no ir_left / ir_right cameras (scene_sensors.xml of a house)")
        self.body = int(m.cam_bodyid[self.cams[0]])
        m.vis.map.znear = NEAR / m.stat.extent                     # MuJoCo counts it in sizes of the scene; the camera is the same in every house
        self.renderer = mujoco.Renderer(m, h, w)
        self.gl_renderer = _gl_name(self.renderer)                # which GPU renders (logged with each run)
        self._near, self._far = m.vis.map.znear * m.stat.extent, m.vis.map.zfar * m.stat.extent
        self.noise = cfg.get("d435i.ir_noise_std"); self.blur = cfg.get("d435i.ir_blur_sigma_px")
        self.mode = mode or cfg.get("d435i.projector.mode")       # active | passive | alternate (on, off, on, ... per frame)
        if self.mode not in ("active", "passive", "alternate"):
            raise ValueError(f"projector mode {self.mode!r}")
        self._frame_i = 0
        self.rng = rng
        # projector: fixed pseudo-random dot fan in the camera body frame (x forward), seeded so every run has the same pattern
        n = int(cfg.get("d435i.projector.dots")); fh, fv = (math.radians(a) for a in cfg.get("d435i.projector.fov_deg"))
        pr = np.random.default_rng(12345)
        u = np.tan(pr.uniform(-fh / 2, fh / 2, n)); v = np.tan(pr.uniform(-fv / 2, fv / 2, n))
        D = np.stack([np.ones(n), u, v], 1)
        self.dots_body = D / np.linalg.norm(D, axis=1, keepdims=True)
        self.bright = cfg.get("d435i.projector.brightness"); self.dot_r = cfg.get("d435i.projector.dot_radius_px")
        self._kernel = None
        self._pool = ThreadPoolExecutor(1)
        # depth_true from the colour pass's depth buffer differs from MuJoCo's own (segmented, not antialiased) depth pass on
        # ~0.3 % of pixels, all at or next to object edges (decision 78); exact_truth adds that pass for scoring
        self.exact_truth = exact_truth
        # lights: the fixed-function renderer draws at most 8; a scene with more marks them inactive and the camera switches on
        # the 8 nearest to itself before each frame (the rule of the camera evaluation, decision 67). Scenes with <= 8 untouched.
        self._lights = m.light_pos.copy() if m.nlight > 8 else None
        self._m = m

    # -- rendering ----------------------------------------------------------------------------------------------
    def _render(self, d, cam: int) -> tuple[np.ndarray, np.ndarray]:
        """One render pass, both buffers: RGB (h, w, 3) uint8 and metric depth along the optical axis (h, w) float32.
        Same depth conversion as mujoco.Renderer (reversed Z), without its second pass."""
        r = self.renderer
        r.update_scene(d, camera=cam)
        if r._gl_context:
            r._gl_context.make_current()
        rgb = np.empty((self.K.h, self.K.w, 3), np.uint8); z = np.empty((self.K.h, self.K.w), np.float32)
        mujoco.mjr_render(r._rect, r._scene, r._mjr_context)
        mujoco.mjr_readPixels(rgb, z, r._rect, r._mjr_context)
        far, near = np.float32(self._far), np.float32(self._near)
        c = -(far + near) / (far - near); dd = -(np.float32(2) * far * near) / (far - near)
        c = np.float32(-0.5) * c - np.float32(0.5); dd = np.float32(-0.5) * dd
        z = (dd / (z.astype(np.float64) + c)).astype(np.float32)
        return np.flipud(rgb), np.flipud(z)

    def project(self, d, cam: int, P: np.ndarray):
        """World points (n, 3) -> pixel (u, v) and depth along the optical axis z (n,), for camera index cam (0 left, 1 right)."""
        c = self.cams[cam]
        R = d.cam_xmat[c].reshape(3, 3); p = d.cam_xpos[c]
        q = (P - p) @ R                                   # camera frame: x right, y up, looking along -z
        z = -q[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K.cx + self.K.fx * q[:, 0] / z
            v = self.K.cy - self.K.fy * q[:, 1] / z
        return u, v, z

    def _cast_dots(self, m, d):
        """The projector's rays (mj_multiRay): hit points (n, 3) and brightness (n,)."""
        R = d.xmat[self.body].reshape(3, 3)
        origin = d.xpos[self.body] + R @ np.array([0.0125, 0.0, 0.0])
        dirs = self.dots_body @ R.T
        dist, _, _ = cast(m, d, origin, dirs, self.body, cutoff=8.0)
        ok = dist > 0
        return origin + dirs[ok] * dist[ok, None], np.clip(self.bright / np.maximum(dist[ok], 0.1) ** 2, 0, 255)

    def _dots(self, d, P: np.ndarray, amp: np.ndarray, depths: list[np.ndarray]) -> list[np.ndarray]:
        """Dot images (float32) for both cameras; sets how many dots landed in the left image."""
        out = []; self._n_left = 0
        for k in (0, 1):
            img = np.zeros((self.K.h, self.K.w), np.float32)
            u, v, z = self.project(d, k, P)
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            inside = (z > 0.05) & (ui >= 0) & (ui < self.K.w) & (vi >= 0) & (vi < self.K.h)
            vis = inside.copy()
            Dz = depths[k][vi[inside], ui[inside]]
            vis[inside] = np.abs(Dz - z[inside]) <= 0.02 + 0.02 * z[inside]          # not hidden from this camera
            np.add.at(img, (vi[vis], ui[vis]), amp[vis])
            out.append(img)
            if k == 0:
                self._n_left = int(vis.sum())
        if self.dot_r > 0:                                                  # spread each dot over a small disc
            ks = int(2 * math.ceil(2 * self.dot_r) + 1)
            out = [cv2.GaussianBlur(o, (ks, ks), self.dot_r) * (2 * math.pi * self.dot_r ** 2) for o in out]
        return out

    def next_lit(self) -> bool:
        """Whether the projector is on for the next frame."""
        return self.mode == "active" or (self.mode == "alternate" and self._frame_i % 2 == 0)

    def skip(self, t: float) -> None:
        """Let the frame due at time t pass without rendering it; the grid and the projector's alternation stay."""
        while self.t_next <= t + 1e-9:
            self.t_next += self.period
        self._frame_i += 1

    def measure(self, m, d, t):
        import time
        w0 = time.perf_counter()
        grey = []; depths = []
        if self._lights is not None:
            dist = np.linalg.norm(self._lights - d.xpos[self.body], axis=1)
            self._m.light_active[:] = 0; self._m.light_active[np.argsort(dist)[:8]] = 1
        # the ray cast runs on the CPU while the GPU renders (mj_multiRay and the render calls release the GIL)
        on = self.next_lit()
        self._frame_i += 1
        fut = self._pool.submit(self._cast_dots, m, d) if on else None
        for c in self.cams:
            rgb, z = self._render(d, c)
            grey.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32))
            depths.append(z)
        n_dots = 0
        if on:
            for g, dots in zip(grey, self._dots(d, *fut.result(), depths)):
                g += dots
            n_dots = self._n_left
        imgs = []
        for g in grey:
            if self.blur > 0:
                g = cv2.GaussianBlur(g, (0, 0), self.blur)
            if self.noise > 0:
                g = g + self.rng.normal(0.0, self.noise, g.shape).astype(np.float32)
            imgs.append(np.clip(g, 0, 255).astype(np.uint8))
        if self.exact_truth:
            r = self.renderer; r.enable_depth_rendering(); r.update_scene(d, camera=self.cams[0]); dl = r.render(); r.disable_depth_rendering()
        else:
            dl = depths[0].copy()
        dl[dl >= 0.999 * self._far] = 0.0      # far plane = nothing
        return StereoFrame(imgs[0], imgs[1], dl, "active" if on else "passive", n_dots, time.perf_counter() - w0)
