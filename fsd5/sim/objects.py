"""
fsd5/sim/objects.py — 3D things standing on the ground, and how rays hit them.

Explanation: docs/11_maps.md, sections "Roadside objects" and "Rendering objects".

Two shapes are enough to build a convincing world:
  BOX     an upright box, rotated about the vertical axis (buildings, houses,
          barns, tree trunks, and in Phase 4: cars)
  SPHERE  a ball (tree crowns)

Everything here is plain geometry: no pixels, no colours chosen per frame.
The renderer (renderer.py) calls ray_box / ray_sphere for the rays that
could see each object, and keeps whichever hit is nearest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Boxes:
    """
    N upright boxes. A box's footprint is a rectangle centred at `center`,
    rotated by `yaw`; it spans heights z0 .. z0 + height.

    center (N, 2)  world x, y of the footprint centre
    yaw    (N,)    rotation about vertical (radians)
    half   (N, 2)  half-length along the box's own x, half-width along its own y
    z0     (N,)    bottom height (0 = on the ground)
    height (N,)
    colour (N, 3)  wall colour, RGB 0..255
    roof   (N, 3)  colour of the top face
    windows(N,)    True: draw a grid of windows on the walls (city buildings)
    """
    center: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    z0: np.ndarray = field(default_factory=lambda: np.zeros(0))
    height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    colour: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    roof: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    windows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def __len__(self) -> int:
        return len(self.yaw)

    def bounding_spheres(self):
        """Centre (N, 3) and radius (N,) of a sphere that surely contains each box."""
        c = np.column_stack([self.center, self.z0 + self.height / 2])
        r = np.sqrt(np.sum(self.half ** 2, axis=1) + (self.height / 2) ** 2)
        return c, r


@dataclass
class Spheres:
    """N balls: center (N, 3) in world metres, radius (N,), colour (N, 3)."""
    center: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    radius: np.ndarray = field(default_factory=lambda: np.zeros(0))
    colour: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def __len__(self) -> int:
        return len(self.radius)


@dataclass
class Scene:
    boxes: Boxes = field(default_factory=Boxes)
    spheres: Spheres = field(default_factory=Spheres)

    def with_boxes(self, extra: Boxes) -> "Scene":
        """A new Scene with more boxes added (used to drop cars into the world)."""
        if len(extra) == 0:
            return self
        b = self.boxes
        cat = lambda a, e: np.concatenate([a, e]) if len(a) else e
        return Scene(Boxes(*(cat(getattr(b, f), getattr(extra, f)) for f in Boxes.__dataclass_fields__)),
                     self.spheres)


def make_boxes(rows: list) -> Boxes:
    """Build Boxes from a list of dicts with keys center, yaw, half, z0, height, colour, roof, windows."""
    if not rows:
        return Boxes()
    get = lambda k: np.array([r[k] for r in rows], dtype=float)
    return Boxes(center=get("center"), yaw=get("yaw"), half=get("half"), z0=get("z0"),
                 height=get("height"), colour=get("colour"), roof=get("roof"),
                 windows=np.array([r["windows"] for r in rows], dtype=bool))


def car_boxes(length: float, width: float, rear_overhang: float, x: float, y: float, yaw: float,
              colour=(200, 30, 30)) -> Boxes:
    """
    A car as two boxes: a body (lower ~55% of its height) and a narrower cabin on top.
    (x, y, yaw) is the REAR-AXLE pose, as everywhere in FSD-5. Heights scale with width.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    fwd = np.array([c, s])
    body_mid = (length / 2 - rear_overhang)                  # metres ahead of the rear axle
    h = 0.78 * width                                         # ~1.45 m for a 1.85 m wide car
    rows = [
        dict(center=np.array([x, y]) + body_mid * fwd, yaw=yaw, half=[length / 2, width / 2],
             z0=0.12 * h, height=0.5 * h, colour=colour, roof=colour, windows=False),
        dict(center=np.array([x, y]) + (body_mid - 0.08 * length) * fwd, yaw=yaw,
             half=[0.27 * length, 0.44 * width], z0=0.62 * h, height=0.38 * h,
             colour=(40, 45, 55), roof=colour, windows=False),           # dark = glass
    ]
    return make_boxes(rows)


# ------------------------------------------------------------ intersections
def ray_box(o: np.ndarray, d: np.ndarray, center, yaw, half, z0, height):
    """
    Where do rays o + t*d first hit ONE box? ("slab method", Kay & Kajiya 1986)

    o: (3,) ray origin (all rays share it: the lens).  d: (M, 3) ray directions.
    Returns t (M,) with np.inf for misses, normal (M, 3) world-space outward
    normal at the hit, and local (M, 3) hit point in the box's own frame
    (used to place windows).

    How: rotate the rays into the box's own frame, where the box is the simple
    region |x| <= hx, |y| <= hy, z0 <= z <= z0 + height. Each pair of parallel
    faces is a "slab". A ray is inside slab k for t between
        t1 = (lo_k - o_k) / d_k   and   t2 = (hi_k - o_k) / d_k.
    It is inside the BOX when it is inside all three slabs at once:
        t_near = max over k of min(t1, t2),   t_far = min over k of max(t1, t2)
    and it hits if t_near <= t_far and t_near > 0 (in front of the lens).
    The face it enters through is the slab that set t_near.
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    R = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])      # world -> box frame (rotate by -yaw)
    ol = R @ (o - np.array([center[0], center[1], 0.0]))
    dl = d @ R.T
    lo = np.array([-half[0], -half[1], z0])
    hi = np.array([half[0], half[1], z0 + height])
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dl                                   # +-inf where a direction component is 0: still correct
        t1 = (lo - ol) * inv
        t2 = (hi - ol) * inv
    tmin = np.fmin(t1, t2)                               # fmin/fmax ignore NaN (0 * inf cases)
    tmax = np.fmax(t1, t2)
    t_near = tmin.max(axis=1)
    t_far = tmax.min(axis=1)
    hit = (t_near <= t_far) & (t_near > 1e-6)
    t = np.where(hit, t_near, np.inf)

    axis = np.argmax(tmin, axis=1)                       # which slab we entered through
    sign = -np.sign(dl[np.arange(len(dl)), axis])        # the face looks back towards the ray
    n_local = np.zeros_like(dl)
    n_local[np.arange(len(dl)), axis] = sign
    normal = n_local @ R                                 # box frame -> world (R is orthogonal: R^-1 = R^T)
    local = ol + np.where(hit, t, 0.0)[:, None] * dl
    return t, normal, local, axis


def ray_sphere(o: np.ndarray, d: np.ndarray, center, radius):
    """
    Where do rays o + t*d first hit a sphere |p - c| = r?

    Substitute p = o + t*d:  |oc + t*d|^2 = r^2  with oc = o - c
      (d.d) t^2 + 2 (d.oc) t + (oc.oc - r^2) = 0
    Quadratic formula with b' = d.oc (the "half b" form):
      t = (-b' - sqrt(b'^2 - a*c)) / a     (the minus root is the NEAR side)
    No real root (negative discriminant) = the ray misses.
    Returns t (M,) with np.inf for misses, and the outward normal (M, 3).
    """
    oc = o - center
    a = np.einsum("ij,ij->i", d, d)
    b = d @ oc
    c = oc @ oc - radius ** 2
    disc = b * b - a * c
    hit = disc >= 0
    t = (-b - np.sqrt(np.where(hit, disc, 0.0))) / a
    hit &= t > 1e-6
    t = np.where(hit, t, np.inf)
    p = o + np.where(hit, t, 0.0)[:, None] * d
    normal = (p - center) / radius
    return t, normal
