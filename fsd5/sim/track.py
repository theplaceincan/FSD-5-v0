"""
fsd5/sim/track.py — Procedurally generated closed-loop roads.

Full explanation: docs/04_track_generation.md.

Two layouts (docs/04_track_generation.md, docs/11_maps.md):
  generate_track       smooth winding loop (suburban, rural)
  generate_grid_track  city-block loop: straight streets, rounded 90-degree corners

Smooth-loop pipeline:
  1. Scatter a ring of random "control points" around the origin
     (random radius at each angle -> a wobbly circle).
  2. Draw a smooth curve through them with a Catmull-Rom spline.
  3. Re-sample that curve so points are exactly `ds` metres apart
     (makes arc length = index * ds, which simplifies everything later).
  4. Compute heading, left-normal and curvature at every point.
  5. Reject the track if any bend is too tight to drive or to paint.

The road has two lanes. The centre line of the ROAD is `centerline`.
We drive on the RIGHT (like the US), travelling in the direction the points
are ordered. Half the loops run counter-clockwise, half clockwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoadGeometry:
    """Physical sizes of the road (metres) at scale 1.0 (a real road)."""
    lane_width: float = 3.6
    line_width: float = 0.15
    shoulder_width: float = 1.5       # strip just outside the travel lanes (gravel, or a curb)
    dash_on: float = 3.0              # centre-line dash length
    dash_off: float = 6.0             # gap between dashes
    verge_width: float = 0.0          # grass strip between the shoulder and the sidewalk
    sidewalk_width: float = 0.0       # 0 = no sidewalk

    def scaled(self, k: float) -> "RoadGeometry":
        """Return the same road shrunk/grown by factor k (k=0.1 for 1/10 RC scale)."""
        return RoadGeometry(*(getattr(self, f) * k for f in self.__dataclass_fields__))

    @property
    def half_width(self) -> float:
        """Distance from road centre to the outer edge of the white edge line."""
        return self.lane_width  # two lanes => each side is exactly one lane wide

    @property
    def outer_width(self) -> float:
        """Distance from road centre to the far edge of everything painted (sidewalk included)."""
        return self.half_width + self.shoulder_width + self.verge_width + self.sidewalk_width


class Track:
    """
    A closed loop road, stored as N points spaced `ds` metres apart.

    Arrays (all length N, index i is the point at arc length s = i*ds):
      centerline[i]  (x, y)   centre of the road (on the dashed yellow line)
      tangent[i]     unit vector pointing along the direction of travel
      normal[i]      unit vector pointing LEFT of travel (tangent rotated +90 deg)
      heading[i]     angle of tangent, radians
      curvature[i]   1/radius, signed (+ = bending left), 1/metres
    """

    def __init__(self, centerline: np.ndarray, ds: float, road: RoadGeometry):
        self.centerline = centerline
        self.ds = ds
        self.road = road
        self.n = len(centerline)
        self.length = self.n * ds

        # Tangent by CENTRAL difference: (p[i+1] - p[i-1]) / 2ds.
        # np.roll shifts the array circularly, which handles the loop closure for free.
        d = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
        self.tangent = d / np.linalg.norm(d, axis=1, keepdims=True)
        # Rotating (tx, ty) by +90 degrees gives (-ty, tx): the LEFT normal.
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])

        # Curvature = rate of change of heading per metre: d(heading)/ds.
        dh = np.roll(self.heading, -1) - np.roll(self.heading, 1)
        dh = np.arctan2(np.sin(dh), np.cos(dh))          # wrap each difference into (-pi, pi]
        self.curvature = dh / (2.0 * ds)

    # ------------------------------------------------------------------ paths
    def lane_center(self, lane: str = "right") -> np.ndarray:
        """Points down the middle of one lane: shift the centreline sideways by half a lane."""
        offset = -0.5 * self.road.lane_width if lane == "right" else 0.5 * self.road.lane_width
        return self.centerline + offset * self.normal

    def sample(self, s: np.ndarray):
        """
        Interpolate position and left-normal at arbitrary arc lengths `s`
        (any real numbers; they wrap around the loop). Linear interpolation
        between neighbouring stored points.
        """
        s = np.mod(np.asarray(s, dtype=float), self.length)
        f = s / self.ds                    # fractional index
        i0 = np.floor(f).astype(int) % self.n
        i1 = (i0 + 1) % self.n
        w = (f - np.floor(f))[..., None]   # weight of the next point, shape (..., 1)
        pos = (1 - w) * self.centerline[i0] + w * self.centerline[i1]
        nrm = (1 - w) * self.normal[i0] + w * self.normal[i1]
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        return pos, nrm

    # --------------------------------------------------------- localisation
    def nearest_index(self, p, hint: int | None = None, window: int = 60) -> int:
        """
        Index of the centreline point closest to world point p.

        Without a hint: check every point (O(N), fine for a few thousand).
        With a hint (the answer from last frame): only check +/- window
        points around it, which is faster and avoids jumping to a different
        part of the track that happens to pass nearby.
        """
        p = np.asarray(p, dtype=float)
        if hint is None:
            idx = np.arange(self.n)
        else:
            idx = np.arange(hint - window, hint + window + 1) % self.n
        d2 = np.sum((self.centerline[idx] - p) ** 2, axis=1)
        return int(idx[np.argmin(d2)])

    def frenet(self, p, hint: int | None = None):
        """
        Convert world point p to Frenet coordinates (s, d):
          s = arc length along the road (how far around the loop),
          d = signed sideways offset from the road centre (+ = left).
        Returns (s, d, index).
        """
        i = self.nearest_index(p, hint)
        r = np.asarray(p, dtype=float) - self.centerline[i]
        s = (i * self.ds + float(r @ self.tangent[i])) % self.length
        d = float(r @ self.normal[i])
        return s, d, i


# ---------------------------------------------------------------- generation
def _catmull_rom_closed(ctrl: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    """
    A smooth closed curve that passes through every control point.

    For the segment between P1 and P2 (with neighbours P0 and P3), uniform
    Catmull-Rom is the cubic:
      C(t) = 0.5 * [ 2*P1
                   + (-P0 + P2) * t
                   + (2*P0 - 5*P1 + 4*P2 - P3) * t^2
                   + (-P0 + 3*P1 - 3*P2 + P3) * t^3 ],   t in [0, 1)
    It hits P1 at t=0, P2 at t=1, and its slope at each control point is
    (next - previous)/2, so neighbouring segments join smoothly.
    """
    P0 = np.roll(ctrl, 1, axis=0)
    P1 = ctrl
    P2 = np.roll(ctrl, -1, axis=0)
    P3 = np.roll(ctrl, -2, axis=0)
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None, None]  # (T,1,1)
    C = 0.5 * (2 * P1
               + (-P0 + P2) * t
               + (2 * P0 - 5 * P1 + 4 * P2 - P3) * t ** 2
               + (-P0 + 3 * P1 - 3 * P2 + P3) * t ** 3)          # (T, M, 2)
    return C.transpose(1, 0, 2).reshape(-1, 2)                   # segment-major order


def _resample_uniform(poly: np.ndarray, ds: float) -> np.ndarray:
    """Re-space a closed polyline so consecutive points are (almost exactly) ds apart."""
    closed = np.vstack([poly, poly[:1]])                         # repeat first point to close the loop
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])                  # cumulative arc length at each vertex
    total = s[-1]
    n = int(round(total / ds))
    s_new = np.arange(n) * (total / n)                           # tweak ds slightly so n*ds == total exactly
    x = np.interp(s_new, s, closed[:, 0])
    y = np.interp(s_new, s, closed[:, 1])
    return np.stack([x, y], axis=1)


def generate_track(rng: np.random.Generator, scale: float = 1.0,
                   road: RoadGeometry = RoadGeometry(),
                   radius_range=(45.0, 95.0), min_turn_radius: float = 18.0,
                   ds: float = 0.5, max_tries: int = 200,
                   clockwise: bool | None = None, n_ctrl=(8, 15)) -> Track:
    """
    Make a random drivable closed road.

    clockwise: direction of travel around the loop. None = random (50/50).
    n_ctrl:    (min, max+1) number of control points. Few = long sweeping bends,
               many = a twistier road.

    scale: 1.0 for full-size cars, ~0.1 for 1/10 RC cars. Every length
           (road size, loop size, ds, minimum bend radius) is multiplied by it.
    """
    road = road.scaled(scale)
    r_lo, r_hi = radius_range[0] * scale, radius_range[1] * scale
    min_r = max(min_turn_radius * scale, road.outer_width + 0.5 * scale)

    for _ in range(max_tries):
        m = int(rng.integers(*n_ctrl))                            # number of control points
        ang = 2 * math.pi * (np.arange(m) + rng.uniform(-0.3, 0.3, m)) / m
        rad = rng.uniform(r_lo, r_hi, m)
        rad = 0.5 * rad + 0.25 * (np.roll(rad, 1) + np.roll(rad, -1))   # soften neighbour jumps
        ctrl = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)

        pts = _resample_uniform(_catmull_rom_closed(ctrl), ds * scale)
        track = _finish(pts, road, rng, clockwise)
        if np.max(np.abs(track.curvature)) < 1.0 / min_r:
            return track
    raise RuntimeError("Could not generate a valid track; loosen the constraints.")



def _finish(pts: np.ndarray, road: RoadGeometry, rng: np.random.Generator,
            clockwise: bool | None) -> Track:
    """
    Pick the driving direction and build the Track.

    Both generators produce counter-clockwise loops, which turn LEFT on
    average. Reverse half of them so left and right bends are equally common;
    otherwise a network learns "roads curve left" (doc 07).
    """
    go_clockwise = (rng.random() < 0.5) if clockwise is None else clockwise
    if go_clockwise:
        pts = pts[::-1].copy()              # same road, driven the other way round
    # Use the measured spacing: resampling makes it differ from ds by a hair.
    return Track(pts, ds=_mean_spacing(pts), road=road)


# ------------------------------------------------------------ city blocks
def _grow_blocks(rng: np.random.Generator, n_cells: int) -> set:
    """
    A random connected cluster of grid cells ("city blocks"), grown one cell at
    a time from (0, 0): pick a random cell already in the cluster and add one of
    its 4 neighbours. Cells are (column, row) integer pairs.
    """
    cells = {(0, 0)}
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    while len(cells) < n_cells:
        cx, cy = sorted(cells)[rng.integers(len(cells))]     # sorted: same order every run
        dx, dy = steps[rng.integers(4)]
        cells.add((cx + dx, cy + dy))
    return cells


def _fill_holes(cells: set) -> set:
    """
    Fill enclosed holes so the cluster has ONE outline. Flood-fill the empty
    space from outside the bounding box; any empty cell the flood can't reach
    is enclosed, so it becomes part of the cluster.
    """
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
    outside, stack = set(), [(x0, y0)]
    while stack:
        c = stack.pop()
        if c in outside or c in cells or not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1):
            continue
        outside.add(c)
        stack += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
    return {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) if (x, y) not in outside}


def _touches_diagonally(cells: set) -> bool:
    """
    True if two cells meet only at a corner, like a chessboard:
        . X        X .
        X .   or   . X
    The outline would then pass through that corner point twice (a figure-8),
    which is not a valid road loop.
    """
    for (x, y) in cells:
        up = (x, y + 1) in cells
        if (x + 1, y + 1) in cells and (x + 1, y) not in cells and not up:
            return True
        if (x - 1, y + 1) in cells and (x - 1, y) not in cells and not up:
            return True
    return False


def _outline(cells: set) -> list:
    """
    The cluster's outline as a list of grid corners, counter-clockwise.

    Every cell side that faces an EMPTY neighbour is part of the outline. Each
    side is written as a directed edge that keeps the cluster on its LEFT
    (bottom sides point +x, right sides +y, top sides -x, left sides -y).
    With no diagonal touches, every corner has exactly one outgoing edge, so
    following edges from any start walks once around the outline.
    Then points where the direction doesn't change are dropped, so only the
    real 90-degree turns remain.
    """
    nxt = {}
    for (x, y) in cells:
        if (x, y - 1) not in cells:
            nxt[(x, y)] = (x + 1, y)                  # bottom side, heading +x
        if (x + 1, y) not in cells:
            nxt[(x + 1, y)] = (x + 1, y + 1)          # right side, heading +y
        if (x, y + 1) not in cells:
            nxt[(x + 1, y + 1)] = (x, y + 1)          # top side, heading -x
        if (x - 1, y) not in cells:
            nxt[(x, y + 1)] = (x, y)                  # left side, heading -y
    start = min(nxt)
    loop, p = [start], nxt[start]
    while p != start:
        loop.append(p)
        p = nxt[p]
    corners = []
    n = len(loop)
    for i in range(n):
        a, b, c = loop[i - 1], loop[i], loop[(i + 1) % n]
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
            corners.append(b)
    return corners


def _rounded_polygon(corners: np.ndarray, radius: float, step: float) -> np.ndarray:
    """
    Dense points along a closed polygon whose corners are replaced by circular
    arcs of the given radius ("fillets").

    For a 90-degree corner V with incoming direction a and outgoing direction b,
    the arc starts R before V (V - R*a), ends R after V (V + R*b), and its centre
    is V - R*a + R*b (on the inside of the turn). Every corner here is exactly
    90 degrees, which is what makes these formulas so simple.
    """
    n = len(corners)
    out = []
    for i in range(n):
        P, V, Q = corners[i - 1], corners[i], corners[(i + 1) % n]
        a = (V - P) / np.linalg.norm(V - P)             # incoming direction
        b = (Q - V) / np.linalg.norm(Q - V)             # outgoing direction
        # Straight part of the incoming edge: from the previous arc's end to this arc's start.
        s0, s1 = P + radius * a, V - radius * a
        k = max(2, int(np.linalg.norm(s1 - s0) / step))
        out.append(s0 + np.linspace(0.0, 1.0, k, endpoint=False)[:, None] * (s1 - s0))
        # The arc: a quarter turn around the centre, left (+) or right (-).
        centre = V - radius * a + radius * b
        th0 = math.atan2(s1[1] - centre[1], s1[0] - centre[0])
        turn = math.copysign(math.pi / 2, a[0] * b[1] - a[1] * b[0])   # sign of the 2D cross product
        m = max(4, int(radius * abs(turn) / step))
        th = th0 + turn * np.linspace(0.0, 1.0, m, endpoint=False)
        out.append(centre + radius * np.stack([np.cos(th), np.sin(th)], axis=1))
    return np.vstack(out)


def generate_grid_track(rng: np.random.Generator, scale: float = 1.0,
                        road: RoadGeometry = RoadGeometry(),
                        block_range=(55.0, 90.0), cells_range=(3, 8),
                        corner_radius: float = 12.0, ds: float = 0.5,
                        clockwise: bool | None = None, max_tries: int = 200) -> Track:
    """
    A loop around a random cluster of city blocks: straight streets that meet
    at right angles, with each corner rounded to `corner_radius` metres.

      1. grow a random cluster of cells; fill holes; reject chessboard touches
      2. trace its outline -> list of 90-degree corners (grid units)
      3. give every grid column and row a random width in metres (blocks differ in size)
      4. round every corner with a circular arc, then resample evenly every ds
    """
    road = road.scaled(scale)
    R = corner_radius * scale
    if R <= road.outer_width:
        raise ValueError("corner radius must exceed the road's painted half-width")
    for _ in range(max_tries):
        cells = _fill_holes(_grow_blocks(rng, int(rng.integers(*cells_range))))
        if _touches_diagonally(cells):
            continue
        corners = _outline(cells)
        # EVERY grid line between the extremes gets a position (not just lines with
        # corners), so a straight street past 3 blocks is 3 block-lengths long.
        xs = list(range(min(c[0] for c in corners), max(c[0] for c in corners) + 1))
        ys = list(range(min(c[1] for c in corners), max(c[1] for c in corners) + 1))
        # Grid-line positions in metres: running sums of random block sizes.
        gx = np.concatenate([[0.0], np.cumsum(rng.uniform(*block_range, len(xs) - 1))]) * scale
        gy = np.concatenate([[0.0], np.cumsum(rng.uniform(*block_range, len(ys) - 1))]) * scale
        X, Y = dict(zip(xs, gx)), dict(zip(ys, gy))
        P = np.array([[X[c[0]], Y[c[1]]] for c in corners])
        P -= P.mean(axis=0)                                   # centre the map on the origin
        pts = _resample_uniform(_rounded_polygon(P, R, ds * scale * 0.25), ds * scale)
        track = _finish(pts, road, rng, clockwise)
        # Arcs have curvature exactly 1/R; allow 5% for the discrete estimate.
        if np.max(np.abs(track.curvature)) < 1.05 / R:
            return track
    raise RuntimeError("Could not generate a valid grid track.")


def _mean_spacing(pts: np.ndarray) -> float:
    closed = np.vstack([pts, pts[:1]])
    return float(np.mean(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
