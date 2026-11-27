"""
fsd5/sim/maps.py — City, suburban and rural worlds.

Explanation: docs/11_maps.md.

A MapTheme is a recipe. build_world(theme, ...) follows it to produce a
World: a road (Track), its painted ground (RoadTexture), the 3D objects
beside it (Scene), and the posted speed limit.

            layout          lanes / edges                       speed limit     roadside
  city      city blocks     3.3 m, curbs, sidewalks, double     25-35 mph       continuous buildings
                            yellow centre, no white edge lines                  with windows
  suburban  winding loop    3.2 m, curbs, grass verge,          25-40 mph       houses set back on
                            sidewalks, dashed centre                            lawns, street trees
  rural     long sweeping   3.6 m, gravel shoulders, white      45-55 mph       scattered trees,
            loop            edges, dashed centre, fields                        the odd barn
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .objects import Scene, Spheres, make_boxes
from .road_texture import CURB, GRASS, GRAVEL, PAVEMENT, PaintSpec, RoadTexture
from .track import RoadGeometry, Track, generate_grid_track, generate_track

MPH = 0.44704                      # metres per second in one mile per hour


@dataclass(frozen=True)
class MapTheme:
    name: str
    layout: str                                    # "grid" or "loop"
    road: RoadGeometry
    paint: PaintSpec
    speed_limits_mph: tuple
    layout_args: dict = field(default_factory=dict)  # passed to the track generator
    objects: str = "none"                          # which placement recipe to use (below)


THEMES = {
    "city": MapTheme(
        name="city", layout="grid",
        road=RoadGeometry(lane_width=3.3, line_width=0.12, shoulder_width=0.3, verge_width=0.0,
                          sidewalk_width=3.0),
        paint=PaintSpec(ground=PAVEMENT, shoulder=CURB, edge_lines=False, centre="double"),
        speed_limits_mph=(25, 30, 35),
        layout_args=dict(block_range=(55.0, 90.0), cells_range=(3, 8), corner_radius=12.0),
        objects="city"),
    "suburban": MapTheme(
        name="suburban", layout="loop",
        road=RoadGeometry(lane_width=3.2, line_width=0.12, shoulder_width=0.25, verge_width=2.0,
                          sidewalk_width=1.5, dash_on=3.0, dash_off=9.0),
        paint=PaintSpec(ground=GRASS, shoulder=CURB, edge_lines=False, centre="dashed"),
        speed_limits_mph=(25, 30, 35, 40),
        layout_args=dict(radius_range=(50.0, 110.0), n_ctrl=(10, 17), min_turn_radius=15.0),
        objects="suburban"),
    "rural": MapTheme(
        name="rural", layout="loop",
        road=RoadGeometry(lane_width=3.6, line_width=0.15, shoulder_width=1.5),
        paint=PaintSpec(ground=GRASS, shoulder=GRAVEL, edge_lines=True, centre="dashed",
                        field_patches=40),
        speed_limits_mph=(45, 50, 55),
        layout_args=dict(radius_range=(130.0, 200.0), n_ctrl=(7, 12), min_turn_radius=30.0),
        objects="rural"),
}
MAP_NAMES = tuple(THEMES)


@dataclass
class World:
    theme: MapTheme
    track: Track
    texture: RoadTexture
    scene: Scene
    speed_limit: float             # m/s, already scaled for the vehicle


def build_world(theme: MapTheme, rng: np.random.Generator, scale: float,
                speed_scale: float, max_speed: float) -> World:
    """
    scale:       size of everything relative to a full-size world (0.1 for 1/10 RC).
    speed_scale: speeds relative to a full-size car (RC top speed / sedan top speed).
    """
    if theme.layout == "grid":
        track = generate_grid_track(rng, scale=scale, road=theme.road, **theme.layout_args)
    else:
        track = generate_track(rng, scale=scale, road=theme.road, **theme.layout_args)
    rd = track.road
    texture = RoadTexture(track, res=0.08 * scale, rng=rng,
                          margin=rd.outer_width + 40.0 * scale, paint=theme.paint)
    scene = PLACERS[theme.objects](track, rng, scale)
    limit = float(rng.choice(theme.speed_limits_mph)) * MPH * speed_scale
    return World(theme=theme, track=track, texture=texture, scene=scene,
                 speed_limit=min(limit, max_speed))


# ------------------------------------------------------------- placement
def _clear_of_road(track: Track, pts: np.ndarray, clearance: float) -> bool:
    """
    True if every point in pts (K, 2) is at least `clearance` metres from the road
    centre line, ANYWHERE on the loop. Checking the whole loop matters: a building
    placed beside one street must not stick into another street that passes nearby.
    """
    d2 = np.sum((pts[:, None, :] - track.centerline[None, :, :]) ** 2, axis=2)
    return bool(np.sqrt(d2.min()) >= clearance)


def _footprint(center, yaw, hx, hy) -> np.ndarray:
    """9 test points of a rotated rectangle: 4 corners, 4 edge midpoints, centre."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(i * hx, j * hy) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return np.array([[center[0] + c * x - s * y, center[1] + s * x + c * y] for x, y in pts])


def _along_road(track: Track, rng: np.random.Generator, gap_range, side: int):
    """Yield (s, position, left-normal, heading) stepping along the road by random gaps."""
    s = rng.uniform(0, gap_range[1])
    while s < track.length:
        pos, nrm = track.sample(np.array([s]))
        i = int(round(s / track.ds)) % track.n
        yield s, pos[0], side * nrm[0], track.heading[i]
        s += rng.uniform(*gap_range)


def _jitter(rng, base, amount=25.0):
    return np.clip(np.asarray(base, float) + rng.uniform(-amount, amount, 3), 0, 255)


def place_city(track: Track, rng: np.random.Generator, scale: float) -> Scene:
    """Street walls: buildings shoulder to shoulder, fronts at the back of the sidewalk."""
    rd = track.road
    front = rd.outer_width + 0.3 * scale                     # building face: just behind the sidewalk
    facades = [(150, 75, 60), (190, 170, 140), (120, 120, 125), (90, 110, 140), (200, 195, 185)]
    rows = []
    for side in (+1, -1):
        s = 0.0
        while s < track.length:
            w = rng.uniform(12, 30) * scale                  # width along the street
            depth = rng.uniform(12, 25) * scale
            h = rng.uniform(9, 45) * scale
            pos, nrm = track.sample(np.array([s + w / 2]))
            i = int(round((s + w / 2) / track.ds)) % track.n
            c = pos[0] + side * nrm[0] * (front + depth / 2)
            yaw = track.heading[i]
            if _clear_of_road(track, _footprint(c, yaw, w / 2, depth / 2), front):
                rows.append(dict(center=c, yaw=yaw, half=[w / 2, depth / 2], z0=0.0, height=h,
                                 colour=_jitter(rng, facades[rng.integers(len(facades))]),
                                 roof=(90, 90, 95), windows=True))
            s += w + rng.uniform(0, 3) * scale
    return Scene(boxes=make_boxes(rows))


def _tree(rng, xy, scale, trunk_rows, crowns):
    """A tree: a thin box trunk and a sphere crown on top."""
    r = rng.uniform(1.8, 3.5) * scale
    trunk_h = rng.uniform(1.8, 3.0) * scale
    trunk_rows.append(dict(center=xy, yaw=0.0, half=[0.2 * scale, 0.2 * scale], z0=0.0,
                           height=trunk_h + 0.5 * r, colour=(90, 65, 45), roof=(90, 65, 45),
                           windows=False))
    crowns.append((xy[0], xy[1], trunk_h + r, r, _jitter(rng, (55, 105, 45), 20)))


def _spheres(crowns) -> Spheres:
    if not crowns:
        return Spheres()
    a = np.array([c[:4] for c in crowns], float)
    return Spheres(center=a[:, :3], radius=a[:, 3], colour=np.array([c[4] for c in crowns]))


def place_suburban(track: Track, rng: np.random.Generator, scale: float) -> Scene:
    """Houses on lawns, set back from the sidewalk, with street trees in the verge."""
    rd = track.road
    walk = rd.outer_width
    pastel = [(225, 215, 190), (200, 215, 225), (230, 225, 225), (215, 200, 170), (190, 205, 180)]
    rows, crowns = [], []
    for side in (+1, -1):
        for s, pos, out, yaw in _along_road(track, rng, (18 * scale, 32 * scale), side):
            w, depth = rng.uniform(9, 15) * scale, rng.uniform(8, 12) * scale
            setback = rng.uniform(6, 11) * scale
            c = pos + out * (walk + setback + depth / 2)
            if _clear_of_road(track, _footprint(c, yaw, w / 2, depth / 2), walk + 2 * scale):
                rows.append(dict(center=c, yaw=yaw, half=[w / 2, depth / 2], z0=0.0,
                                 height=rng.uniform(3.5, 6.5) * scale,
                                 colour=_jitter(rng, pastel[rng.integers(len(pastel))], 15),
                                 roof=_jitter(rng, (95, 75, 65), 20), windows=False))
            if rng.random() < 0.6:                          # a street tree in the grass verge
                t = pos + out * (rd.half_width + rd.shoulder_width + rd.verge_width / 2)
                if _clear_of_road(track, t[None, :], rd.half_width + rd.shoulder_width + 0.5 * scale):
                    _tree(rng, t, scale * 0.8, rows, crowns)
    return Scene(boxes=make_boxes(rows), spheres=_spheres(crowns))


def place_rural(track: Track, rng: np.random.Generator, scale: float) -> Scene:
    """Trees scattered beyond the shoulders (sometimes in small clumps) and the odd barn."""
    rd = track.road
    edge = rd.half_width + rd.shoulder_width
    rows, crowns = [], []
    for side in (+1, -1):
        for s, pos, out, yaw in _along_road(track, rng, (12 * scale, 60 * scale), side):
            for _ in range(int(rng.integers(1, 4))):        # a clump of 1-3 trees
                fwd = np.array([math.cos(yaw), math.sin(yaw)])
                p = pos + out * (edge + rng.uniform(3, 30) * scale) + fwd * rng.uniform(-6, 6) * scale
                if _clear_of_road(track, p[None, :], edge + 3 * scale):
                    _tree(rng, p, scale * rng.uniform(1.0, 1.5), rows, crowns)
            if rng.random() < 0.04:                          # a barn, well back from the road
                w, depth = rng.uniform(15, 25) * scale, rng.uniform(10, 15) * scale
                c = pos + out * (edge + rng.uniform(20, 40) * scale + depth / 2)
                if _clear_of_road(track, _footprint(c, yaw, w / 2, depth / 2), edge + 10 * scale):
                    rows.append(dict(center=c, yaw=yaw, half=[w / 2, depth / 2], z0=0.0,
                                     height=rng.uniform(6, 9) * scale,
                                     colour=_jitter(rng, (150, 40, 35), 15),
                                     roof=(70, 70, 75), windows=False))
    return Scene(boxes=make_boxes(rows), spheres=_spheres(crowns))


PLACERS = {"city": place_city, "suburban": place_suburban, "rural": place_rural,
           "none": lambda track, rng, scale: Scene()}
