"""
fsd5/sim/road_texture.py — Paint the road onto a top-down map of the ground.

Explanation: docs/05_camera_and_rendering.md ("The ground texture") and
docs/11_maps.md (what each map paints).

Think of this as a giant sheet of graph paper lying on the ground. Every cell
(a "texel" = texture pixel) is `res` metres wide and stores a MATERIAL ID:
grass, gravel, asphalt, paint, sidewalk, ... The camera renderer asks "which
material is at world point (X, Y)?" and looks it up here.

We store material IDs instead of colours so that domain randomization
(changing colours, brightness, etc. every episode) does not need a repaint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .track import Track

# Material IDs. RenderStyle.palette has one colour row per ID, in this order.
GRASS, GRAVEL, ASPHALT, WHITE, YELLOW, CURB, SIDEWALK, DIRT, PAVEMENT = range(9)
N_MATERIALS = 9

GRAIN_TILE = 512     # the grain (noise) pattern is a 512x512 tile repeated over the ground


@dataclass(frozen=True)
class PaintSpec:
    """
    What to paint, besides the asphalt itself (set per map in fsd5/sim/maps.py).

    ground:          material everywhere nothing else is painted
    shoulder:        material of the strip right next to the travel lanes (gravel or curb)
    edge_lines:      paint solid white lines at the outer edges of the lanes?
    centre:          "dashed" (single yellow dashes) or "double" (two solid yellow lines)
    field_patches:   number of large DIRT rectangles scattered on the ground (farm fields)
    """
    ground: int = GRASS
    shoulder: int = GRAVEL
    edge_lines: bool = True
    centre: str = "dashed"
    field_patches: int = 0


class RoadTexture:
    """
    material[row, col]: uint8 material id. row follows world +y, col follows world +x.
    grain:              int8 (GRAIN_TILE, GRAIN_TILE) random noise, tiled over the ground
                        so surfaces aren't perfectly flat-coloured. Tiling (instead of one
                        noise value per texel) keeps memory small on big maps.
    origin:             world (x, y) of the corner of texel [0, 0].
    res:                metres per texel.
    """

    def __init__(self, track: Track, res: float, rng: np.random.Generator, margin: float,
                 paint: PaintSpec = PaintSpec()):
        self.res = res
        lo = track.centerline.min(axis=0) - margin
        hi = track.centerline.max(axis=0) + margin
        self.origin = lo
        cols, rows = np.ceil((hi - lo) / res).astype(int)
        self.ground = paint.ground
        self.material = np.full((rows, cols), paint.ground, dtype=np.uint8)
        self.grain = rng.integers(-127, 128, size=(GRAIN_TILE, GRAIN_TILE), dtype=np.int16).astype(np.int8)
        self._fields(rng, paint.field_patches, track.road.lane_width)
        self._paint(track, paint)

    # ---------------------------------------------------------------- lookup
    def lookup(self, X: np.ndarray, Y: np.ndarray):
        """
        Material and grain at world points (X, Y). Nearest-texel sampling.
        Points off the edge of the map get the ground material.
        """
        c = np.floor((X - self.origin[0]) / self.res).astype(np.int64)
        r = np.floor((Y - self.origin[1]) / self.res).astype(np.int64)
        rows, cols = self.material.shape
        inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        rc, cc = np.where(inside, r, 0), np.where(inside, c, 0)   # safe indices for outside points
        mat = np.where(inside, self.material[rc, cc], self.ground)
        grn = self.grain[r % GRAIN_TILE, c % GRAIN_TILE]          # % wraps the tile (works for negatives too)
        return mat, grn

    # --------------------------------------------------------------- painting
    def _stamp(self, pts: np.ndarray, material: int) -> None:
        """Set every texel that contains one of the world points `pts` to `material`."""
        c = np.floor((pts[..., 0] - self.origin[0]) / self.res).astype(np.int64).ravel()
        r = np.floor((pts[..., 1] - self.origin[1]) / self.res).astype(np.int64).ravel()
        rows, cols = self.material.shape
        ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        self.material[r[ok], c[ok]] = material

    def _fields(self, rng: np.random.Generator, n: int, size_unit: float) -> None:
        """Scatter n large rectangles of DIRT (ploughed fields). The road is painted over them later."""
        rows, cols = self.material.shape
        for _ in range(n):
            h = int(rng.uniform(8, 25) * size_unit / self.res)       # 8-25 lane widths across
            w = int(rng.uniform(8, 25) * size_unit / self.res)
            r0 = int(rng.integers(0, max(1, rows - h)))
            c0 = int(rng.integers(0, max(1, cols - w)))
            self.material[r0:r0 + h, c0:c0 + w] = DIRT

    def _paint(self, track: Track, paint: PaintSpec) -> None:
        """
        "Spray paint" the road. We walk along the road in tiny steps (half a
        texel) and, at each step, across the road in tiny steps, stamping a
        material into each texel we land on. Half-texel steps guarantee we
        never skip a texel (sample at >= 2x the grid spacing).

        Painting order = priority: later layers overwrite earlier ones.
          sidewalk -> grass verge -> shoulder/curb -> asphalt -> edge lines -> centre line

        The road is painted in chunks of ~2000 steps along it, so memory stays
        small even for a 1.5 km rural loop.
        """
        rd = track.road
        step = self.res * 0.5
        hw = rd.half_width
        s_all = np.arange(0.0, track.length, step)
        for k in range(0, len(s_all), 2000):
            s = s_all[k:k + 2000]
            pos, nrm = track.sample(s)

            def band(d_from: float, d_to: float, mask=None) -> np.ndarray:
                """World points covering sideways offsets [d_from, d_to] (+ = left) along this chunk."""
                p, n = (pos, nrm) if mask is None else (pos[mask], nrm[mask])
                d = np.arange(d_from, d_to + 1e-9, step)
                return p[:, None, :] + d[None, :, None] * n[:, None, :]

            def both_sides(d_in: float, d_out: float, material: int) -> None:
                if d_out > d_in:
                    self._stamp(band(d_in, d_out), material)
                    self._stamp(band(-d_out, -d_in), material)

            o_sh = hw + rd.shoulder_width
            o_vg = o_sh + rd.verge_width
            o_sw = o_vg + rd.sidewalk_width
            both_sides(o_vg, o_sw, SIDEWALK)
            both_sides(o_sh, o_vg, GRASS)
            both_sides(hw, o_sh, paint.shoulder)
            self._stamp(band(-hw, hw), ASPHALT)
            if paint.edge_lines:
                both_sides(hw - rd.line_width, hw, WHITE)

            lw = rd.line_width
            if paint.centre == "double":
                # Two solid yellow lines with a line-width gap between them.
                self._stamp(band(0.5 * lw, 1.5 * lw), YELLOW)
                self._stamp(band(-1.5 * lw, -0.5 * lw), YELLOW)
            else:
                on = np.mod(s, rd.dash_on + rd.dash_off) < rd.dash_on
                if on.any():
                    self._stamp(band(-0.5 * lw, 0.5 * lw, mask=on), YELLOW)
