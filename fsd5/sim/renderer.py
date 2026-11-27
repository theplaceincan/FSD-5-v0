"""
fsd5/sim/renderer.py — Turn "where the car is" into "what the camera sees".

Full derivation: docs/05_camera_and_rendering.md (ground) and docs/11_maps.md
(3D objects).

Method: RAY CASTING.
  For every pixel:
    1. Build the 3D direction the pixel looks along (pinhole camera model).
    2. Rotate that direction from camera axes -> car axes -> world axes.
    3. Follow the ray from the lens until it hits the ground (z = 0).
    4. Look up what material is painted there (RoadTexture) and colour it.
    5. Rays that point upward never hit the ground: they see the sky.
    6. Test the ray against 3D objects (buildings, trees, cars). If an object
       is hit NEARER than the ground, the object's colour wins (depth buffer).

This is not how GPUs normally draw (they project triangles onto pixels),
but for a flat world with boxes and balls it is the simplest correct method,
and it is vectorized: whole groups of pixels are computed at once with NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fsd5.core.geometry import rot_z
from fsd5.core.projection import cam_to_vehicle_rotation, mount_position, pixel_rays_vehicle
from fsd5.core.types import CameraSpec

from .objects import Scene, ray_box, ray_sphere
from .road_texture import RoadTexture


@dataclass
class RenderStyle:
    """
    Every visual "knob". Domain randomization = picking new values each
    episode so the neural network learns the ROAD, not one specific colour.
    Colours are RGB floats 0..255.
    """
    palette: np.ndarray            # (N_MATERIALS, 3) base colour per material (order: road_texture.py)
    grain: np.ndarray              # (N_MATERIALS,)  how much per-texel noise each material shows
    sky_horizon: np.ndarray        # (3,) colour of the sky at the horizon
    sky_zenith: np.ndarray         # (3,) colour of the sky straight up
    brightness: float = 1.0        # global light level (0.6 = dusk, 1.3 = harsh sun)
    fog_distance: float = 150.0    # metres at which ~63% of a colour is replaced by haze
    pixel_noise: float = 3.0       # std-dev of per-frame sensor noise (camera grain)
    sun_azimuth: float = 0.8       # radians, compass direction the sunlight comes FROM
    sun_elevation: float = 0.8     # radians above the horizon

    @property
    def sun(self) -> np.ndarray:
        """Unit vector pointing TOWARDS the sun (used for shading 3D objects)."""
        ce = math.cos(self.sun_elevation)
        return np.array([ce * math.cos(self.sun_azimuth), ce * math.sin(self.sun_azimuth),
                         math.sin(self.sun_elevation)])

    @staticmethod
    def default() -> "RenderStyle":
        return RenderStyle(
            palette=np.array([[70, 120, 50],     # GRASS
                              [140, 125, 105],   # GRAVEL
                              [85, 85, 90],      # ASPHALT
                              [235, 235, 235],   # WHITE paint
                              [230, 190, 40],    # YELLOW paint
                              [170, 170, 165],   # CURB
                              [185, 180, 170],   # SIDEWALK
                              [120, 90, 60],     # DIRT (fields)
                              [125, 125, 120]],  # PAVEMENT (city lots and plazas)
                             dtype=float),
            grain=np.array([25.0, 30.0, 10.0, 8.0, 8.0, 10.0, 12.0, 30.0, 14.0]),
            sky_horizon=np.array([200.0, 215.0, 230.0]),
            sky_zenith=np.array([90.0, 140.0, 210.0]),
        )

    @staticmethod
    def random(rng: np.random.Generator, scale: float = 1.0) -> "RenderStyle":
        """A randomized style. Each knob gets a plausible random value."""
        s = RenderStyle.default()
        # Shift every material colour by its own random amount (+/- 25 per channel).
        s.palette = np.clip(s.palette + rng.uniform(-25, 25, s.palette.shape), 0, 255)
        # Asphalt specifically varies a lot in real life: fresh (dark) to old (light grey).
        s.palette[2] = np.clip(rng.uniform(50, 130) + rng.uniform(-8, 8, 3), 0, 255)
        s.grain = s.grain * rng.uniform(0.5, 1.8)
        s.sky_horizon = np.clip(s.sky_horizon + rng.uniform(-40, 25, 3), 0, 255)
        s.sky_zenith = np.clip(s.sky_zenith + rng.uniform(-40, 30, 3), 0, 255)
        s.brightness = rng.uniform(0.6, 1.3)
        s.fog_distance = rng.uniform(60.0, 300.0) * scale
        s.pixel_noise = rng.uniform(0.0, 8.0)
        s.sun_azimuth = rng.uniform(0.0, 2 * math.pi)
        s.sun_elevation = rng.uniform(0.25, 1.2)            # ~15 to ~70 degrees
        return s


class CameraRenderer:
    """Renders RGB images from a CameraSpec mounted on the car."""

    def __init__(self, cam: CameraSpec, supersample: int = 2):
        """
        supersample: cast ss x ss rays per pixel and average them. Distant
        road is smaller than a pixel; one ray per pixel would "pick" a random
        texel and cause flicker (aliasing). Averaging 4 rays smooths it out.
        """
        self.cam = cam
        self.ss = ss = supersample
        self.Hs, self.Ws = cam.height * ss, cam.width * ss      # size of the sub-pixel grid

        # --- Steps 1 + 2a: a direction for every sub-pixel, already rotated from
        # camera axes into VEHICLE axes. This never changes, so do it once.
        # (The math is in fsd5/core/projection.py; a real camera shares it.)
        self.d_veh = pixel_rays_vehicle(cam, ss)            # (P, 3)
        self.mount = mount_position(cam)
        self.R_cv = cam_to_vehicle_rotation(cam)            # camera axes -> vehicle axes
        self._ray_len = np.linalg.norm(self.d_veh, axis=1)
        # Elevation of each ray (for sky shading): positive = above horizon.
        # Computed once here: yaw spins rays around the vertical axis, which never
        # changes their elevation (the car body has no roll/pitch in this model).
        self._ray_up = self.d_veh[:, 2] / self._ray_len

    def render(self, tex: RoadTexture, style: RenderStyle, x: float, y: float, yaw: float,
               rng: np.random.Generator | None = None, scene: Scene | None = None) -> np.ndarray:
        """
        Image seen from a car whose rear axle is at world (x, y) facing `yaw`.
        scene: optional 3D objects (buildings, trees, cars).
        Returns uint8 array (height, width, 3).
        """
        cam = self.cam

        # --- Step 2b: vehicle axes -> world axes (depends on the car's yaw). ---
        Rz = rot_z(yaw)
        d = self.d_veh @ Rz.T                                # ray directions in world axes
        o = np.array([x, y, 0.0]) + Rz @ self.mount          # lens position in world

        # --- Step 3: intersect each ray with the ground plane z = 0. --------
        # Point on ray: o + t*d. Its height is o_z + t*d_z = 0  =>  t = -o_z / d_z.
        # Only valid when d_z < 0 (ray points downward) => t > 0 (in front of the lens).
        hits = d[:, 2] < -1e-9
        t = np.where(hits, -o[2] / np.where(hits, d[:, 2], -1.0), 0.0)
        X = o[0] + t * d[:, 0]
        Y = o[1] + t * d[:, 1]
        dist = t * self._ray_len                             # metres from lens to ground point

        # --- Step 4: material -> colour. ------------------------------------
        mat, grn = tex.lookup(X, Y)
        col = style.palette[mat] + (grn / 127.0)[:, None] * style.grain[mat][:, None]
        col *= style.brightness
        col = self._fog(col, dist, style)

        # --- Step 5: sky for rays that never hit the ground. ----------------
        up = np.clip(self._ray_up, 0.0, 1.0)[:, None] ** 0.6  # 0 at horizon -> 1 straight up
        sky = ((1 - up) * style.sky_horizon + up * style.sky_zenith) * style.brightness
        col = np.where(hits[:, None], col, sky)

        # --- Step 6: 3D objects, nearest hit wins. ---------------------------
        if scene is not None and (len(scene.boxes) or len(scene.spheres)):
            depth = np.where(hits, t, np.inf)                # the "depth buffer": nearest t so far
            self._draw_objects(scene, style, o, d, Rz @ self.R_cv, depth, col)

        # --- Average sub-pixels down to real pixels, add sensor noise. -------
        H, W, ss = cam.height, cam.width, self.ss
        img = col.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))
        if rng is not None and style.pixel_noise > 0:
            img = img + rng.normal(0.0, style.pixel_noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _fog(col: np.ndarray, dist: np.ndarray, style: RenderStyle) -> np.ndarray:
        """
        Atmospheric haze: blend towards the horizon colour with distance.
        Fraction of the true colour kept = exp(-distance / fog_distance) (Beer-Lambert law).
        """
        keep = np.exp(-dist / style.fog_distance)[:, None]
        return keep * col + (1.0 - keep) * style.sky_horizon * style.brightness

    def _screen_rect(self, p_cam: np.ndarray, r: float):
        """
        Sub-pixel rows and columns that could possibly show a sphere of radius r
        centred at camera-frame point p_cam = (X, Y, Z). Returns None if it is
        entirely behind the camera.

        Why: testing every object against all ~77,000 rays would be slow. An
        object only covers a small part of the screen, so we find a rectangle
        that surely contains it and test only those rays.

        Bound: any point of the sphere has x in [X-r, X+r] and depth z >= Z-r,
        so its pixel u = fx*x/z + cx differs from the centre's by at most
            fx * r * (Z + |X|) / (Z * (Z - r))
        (and the same for v with fy, Y). If the sphere reaches behind the lens
        (Z - r <= 0) we simply use the whole screen.
        """
        X, Y, Z = p_cam
        if Z + r <= 0:
            return None
        cam, ss = self.cam, self.ss
        if Z - r <= 1e-3:
            return np.arange(self.Hs), np.arange(self.Ws)
        eu = cam.fx * r * (Z + abs(X)) / (Z * (Z - r))
        ev = cam.fy * r * (Z + abs(Y)) / (Z * (Z - r))
        uc, vc = cam.fx * X / Z + cam.cx, cam.fy * Y / Z + cam.cy
        c0, c1 = int(max(0, (uc - eu) * ss)), int(min(self.Ws, math.ceil((uc + eu) * ss)))
        r0, r1 = int(max(0, (vc - ev) * ss)), int(min(self.Hs, math.ceil((vc + ev) * ss)))
        if c0 >= c1 or r0 >= r1:
            return None
        return np.arange(r0, r1), np.arange(c0, c1)

    # The 12 edges of a box, as pairs of corner numbers. Corner k has bits (i, j, l):
    # i picks -x/+x, j picks -y/+y, l picks bottom/top. An edge joins two corners
    # that differ in exactly one bit.
    _EDGES = np.array([(a, b) for a in range(8) for b in range(a + 1, 8)
                       if bin(a ^ b).count("1") == 1])
    _NEAR = 0.05                                                 # near plane: 5 cm in front of the lens

    def _box_rects(self, boxes, idx: np.ndarray, o: np.ndarray, R_wc: np.ndarray):
        """
        Tight screen rectangles (r0, r1, c0, c1 in sub-pixels) for the boxes `idx`.

        1. The 8 corners of each box, in camera coordinates.
        2. CLIP each of the 12 edges against the near plane Z = NEAR: keep endpoints in
           front of it, and where an edge crosses it, keep the crossing point
           A + f (B - A) with f = (NEAR - A_z) / (B_z - A_z). Points behind the lens
           can't be projected (dividing by a negative Z flips them), so they must go.
        3. Project the kept points (u = fx X/Z + cx, ...) and take min / max.
        The projection of a box is the convex hull of its projected (clipped)
        corners, so this rectangle contains every pixel the box can cover.
        Returns a list of (box index, rect or None).
        """
        cam = self.cam
        bits = np.array([[(k >> 0) & 1, (k >> 1) & 1, (k >> 2) & 1] for k in range(8)]) * 2 - 1  # (8, 3) of +-1
        out = []
        for i in idx:
            c, s = np.cos(boxes.yaw[i]), np.sin(boxes.yaw[i])
            hx, hy = boxes.half[i]
            lx, ly = bits[:, 0] * hx, bits[:, 1] * hy
            z = boxes.z0[i] + (bits[:, 2] + 1) / 2 * boxes.height[i]
            P = np.column_stack([boxes.center[i][0] + c * lx - s * ly,
                                 boxes.center[i][1] + s * lx + c * ly, z])
            Pc = (P - o) @ R_wc                                   # (8, 3) camera frame
            A, B = Pc[self._EDGES[:, 0]], Pc[self._EDGES[:, 1]]
            keep = [A[A[:, 2] >= self._NEAR], B[B[:, 2] >= self._NEAR]]
            cross = (A[:, 2] - self._NEAR) * (B[:, 2] - self._NEAR) < 0
            if cross.any():
                a, b = A[cross], B[cross]
                f = (self._NEAR - a[:, 2]) / (b[:, 2] - a[:, 2])
                keep.append(a + f[:, None] * (b - a))
            pts = np.vstack(keep)
            if len(pts) == 0:
                out.append((i, None))                             # entirely behind the camera
                continue
            u = (cam.fx * pts[:, 0] / pts[:, 2] + cam.cx) * self.ss
            v = (cam.fy * pts[:, 1] / pts[:, 2] + cam.cy) * self.ss
            c0, c1 = max(0, int(np.floor(u.min()))), min(self.Ws, int(np.ceil(u.max())) + 1)
            r0, r1 = max(0, int(np.floor(v.min()))), min(self.Hs, int(np.ceil(v.max())) + 1)
            out.append((i, (r0, r1, c0, c1) if (c0 < c1 and r0 < r1) else None))
        return out

    def _draw_objects(self, scene: Scene, style: RenderStyle, o: np.ndarray, d: np.ndarray,
                      R_wc: np.ndarray, depth: np.ndarray, col: np.ndarray) -> None:
        """
        Ray-test every visible object and overwrite `col` where an object is the
        nearest thing (depth test). Modifies depth and col in place.
        R_wc: camera axes -> world axes, so world -> camera is (p - o) @ R_wc.
        """
        sun = style.sun
        max_dist = 5.0 * style.fog_distance                 # beyond this, haze hides everything (e^-5 < 1%)
        obj_col = np.zeros_like(col)
        obj_hit = np.zeros(len(col), dtype=bool)

        def candidates(centres: np.ndarray, radii: np.ndarray):
            """Indices of objects near enough and not entirely behind the camera, plus rects."""
            rel = centres - o
            far = np.linalg.norm(rel, axis=1) - radii > max_dist
            p_cam = rel @ R_wc
            for i in np.flatnonzero(~far):
                rect = self._screen_rect(p_cam[i], radii[i])
                if rect is not None:
                    yield i, (rect[0][:, None] * self.Ws + rect[1][None, :]).ravel()

        def shade(base: np.ndarray, normal: np.ndarray) -> np.ndarray:
            """Lambert shading: brightness = ambient + direct * max(0, normal . sun)."""
            lam = 0.45 + 0.55 * np.clip(normal @ sun, 0.0, 1.0)
            return base * lam[:, None] * style.brightness

        def commit(idx: np.ndarray, t: np.ndarray, colour: np.ndarray) -> None:
            near = t < depth[idx]
            if near.any():
                sel = idx[near]
                depth[sel] = t[near]
                obj_col[sel] = colour[near]
                obj_hit[sel] = True

        b = scene.boxes
        if len(b):
            centres, radii = b.bounding_spheres()
            near_enough = np.flatnonzero(np.linalg.norm(centres - o, axis=1) - radii <= max_dist)
            for i, rect in self._box_rects(b, near_enough, o, R_wc):
                if rect is None:
                    continue
                r0, r1, c0, c1 = rect
                idx = (np.arange(r0, r1)[:, None] * self.Ws + np.arange(c0, c1)[None, :]).ravel()
                t, nrm, local, axis = ray_box(o, d[idx], b.center[i], b.yaw[i], b.half[i],
                                              b.z0[i], b.height[i])
                hit = np.isfinite(t)
                if not hit.any():
                    continue
                idx, t, nrm, local, axis = idx[hit], t[hit], nrm[hit], local[hit], axis[hit]
                base = np.where((axis == 2)[:, None], b.roof[i], b.colour[i]).astype(float)
                if b.windows[i]:
                    # A grid of windows on the walls: every 3.0 m across, every 3.5 m up,
                    # starting above the ground floor. `along` is the horizontal coordinate
                    # on whichever wall was hit (y for x-facing walls, x for y-facing walls).
                    along = np.where(axis == 0, local[:, 1], local[:, 0])
                    fu = np.mod(along / 3.0, 1.0)
                    fv = np.mod(local[:, 2] / 3.5, 1.0)
                    win = ((axis < 2) & (fu > 0.2) & (fu < 0.8) & (fv > 0.3) & (fv < 0.85)
                           & (local[:, 2] > 3.0) & (local[:, 2] < b.z0[i] + b.height[i] - 1.0))
                    base[win] = 0.45 * style.sky_horizon       # glass reflects the sky, darkly
                commit(idx, t, shade(base, nrm))

        s = scene.spheres
        if len(s):
            for i, idx in candidates(s.center, s.radius):
                t, nrm = ray_sphere(o, d[idx], s.center[i], s.radius[i])
                hit = np.isfinite(t)
                if hit.any():
                    commit(idx[hit], t[hit], shade(np.broadcast_to(s.colour[i], (hit.sum(), 3)), nrm[hit]))

        if obj_hit.any():
            dist = depth[obj_hit] * self._ray_len[obj_hit]
            col[obj_hit] = self._fog(obj_col[obj_hit], dist, style)
