# 11 — Maps: city, suburban and rural worlds

Code: `fsd5/sim/maps.py` (themes, object placement), `fsd5/sim/track.py` (city-block
layout), `fsd5/sim/road_texture.py` (what gets painted), `fsd5/sim/objects.py` (3D
shapes and ray tests), `fsd5/sim/renderer.py` (drawing them). Tests: `tests/test_maps.py`.

![the three maps through FSD-5's camera](img/maps_fsd_camera.png)

*The same 160×120 camera FSD-5 drives with, on each map type. From left: city, suburban, rural.*

## 1. Why different maps

A network trained on one kind of road learns *that* road: its colours, its widths, its
roadside. Real roads differ a lot. City streets have curbs, sidewalks and walls of
buildings. Suburban streets have lawns and trees. Rural roads have gravel shoulders and
open fields. Training on all three teaches FSD-5 what they have in common: a lane is a
strip of asphalt bounded by lines or curbs, and you stay on the right side of the centre line.

## 2. A map is a recipe: `MapTheme`

| | city | suburban | rural |
|---|---|---|---|
| layout | city blocks (`generate_grid_track`) | winding loop | long sweeping loop |
| loop size | 3–7 blocks of 55–90 m | radius 50–110 m, 10–16 control points | radius 130–200 m, 7–11 control points |
| tightest bend | 12 m (street corners) | 15 m | 30 m |
| lane width | 3.3 m | 3.2 m | 3.6 m |
| beside the lanes | 0.3 m curb → 3 m sidewalk | 0.25 m curb → 2 m grass verge → 1.5 m sidewalk | 1.5 m gravel shoulder |
| white edge lines | no (the curb marks the edge) | no | yes |
| centre line | double solid yellow | dashed yellow | dashed yellow |
| ground | pavement | grass | grass with ploughed fields |
| speed limits | 25, 30, 35 mph | 25–40 mph | 45, 50, 55 mph |
| objects | buildings with windows, shoulder to shoulder | houses on lawns, street trees | scattered tree clumps, the odd barn |

`build_world(theme, rng, scale, speed_scale, max_speed)` follows the recipe:
track → painted texture → objects → speed limit, and returns a `World`.
`SimVehicle(..., map_name="city")` builds that map every episode. `map_name=None` picks one
at random.

## 3. City blocks: a loop with real corners (`generate_grid_track`)

Smooth splines can't make city streets, which are straight and meet at right angles. So the
city layout is built differently:

1. **Grow a cluster of blocks** (`_grow_blocks`). Start with grid cell (0, 0). Repeatedly pick
   a random cell already in the cluster and add a random neighbour, until there are 3–7 cells.
2. **Fill holes** (`_fill_holes`). If the cluster encloses an empty cell (a ring), its outline
   would be two loops. A flood fill from outside the bounding box marks every reachable empty
   cell; any empty cell *not* reached is enclosed, so it becomes part of the cluster.
3. **Reject chessboard touches** (`_touches_diagonally`). Two cells meeting only at a corner
   would make the outline pass through that point twice, like a figure 8.
4. **Trace the outline** (`_outline`). Every cell side that faces an empty cell is part of the
   outline. Write it as an arrow that keeps the cluster on its *left*: bottom sides point +x,
   right sides +y, top sides −x, left sides −y. Then every outline corner has exactly one arrow
   leaving it, so following arrows walks once around the cluster, counter-clockwise. Finally,
   drop points where the direction doesn't change, which leaves only the real 90° corners.
5. **Give blocks sizes.** Each grid column and row gets its own random width (55–90 m), so
   blocks aren't all identical. A grid coordinate becomes metres by adding up the widths before it.
6. **Round every corner** (`_rounded_polygon`). Replace each 90° corner `V` with a quarter
   circle of radius R = 12 m. With incoming direction `a` and outgoing direction `b`:
   ```
   arc start  = V − R·a          arc end = V + R·b          centre = V − R·a + R·b
   ```
   The centre is R back along the incoming street and R along the outgoing one, which is the
   inside of the turn. Whether the turn goes left or right is the sign of the 2D cross product
   `a_x b_y − a_y b_x`.
7. **Resample** every `ds` and build the `Track` as usual (doc 04), including the 50/50
   direction flip.

Check (`test_grid_track_corners_have_the_requested_radius`): the measured curvature at the
corners is exactly 1/12 per metre, and most of the loop has zero curvature (straight streets).

**A bug worth knowing about.** The first version gave widths only to grid lines that had
corners on them. A straight street past three blocks was squashed into the length of one,
and loops came out as short as 254 m. Every grid line between the extremes now gets a
width. The symptom (loops shorter than three blocks could possibly make) is the kind of
thing you only catch by checking numbers against what is physically possible.

## 4. Painting (`PaintSpec`, `RoadTexture._paint`)

New materials: `CURB`, `SIDEWALK`, `DIRT` (fields) and `PAVEMENT` (city ground). Painting
works the same way as in doc 05, with more bands, painted outermost first:

```
sidewalk → grass verge → curb/gravel shoulder → asphalt → white edge lines → centre line
```

- **Double yellow** = two solid lines centred ±1 line-width from the road centre.
- **Fields** = big DIRT rectangles stamped on the ground *before* the road, so the road paints over them.
- **Chunking:** a 1 km rural loop at 4 cm steps across a 10 m-wide band is millions of
  points. Painting 2,000 steps along the road at a time keeps memory to a few MB.
- **Tiled grain:** the per-texel noise used to be a full-size array, the same size as the
  map (36 MB on a rural map). It is now a 512 × 512 tile repeated across the ground
  (`grain[r % 512, c % 512]`). Nobody can see the repeat, and it saves memory in every
  data-generation worker.

## 5. Roadside objects (`objects.py`, `maps.py`)

Two shapes build everything:

- **Box**: an upright box rotated about the vertical axis (`center`, `yaw`, `half` sizes,
  bottom `z0`, `height`, wall and roof colours, and a `windows` flag). Used for buildings,
  houses, barns and tree trunks, and in Phase 4 for cars (`car_boxes`: a body plus a narrower,
  dark "glass" cabin).
- **Sphere**: used for tree crowns.

**Placement** (`place_city`, `place_suburban`, `place_rural`): walk along the road on each
side, and every so often propose an object at some distance out along the road's normal,
turned to face the street. Then the key check, `_clear_of_road`: test 9 points of the
object's footprint (corners, edge midpoints, centre) against **every** centreline point of
the whole loop, and reject the object if any is too close. Checking the whole loop matters,
because on a city-block loop a building placed beside one street could stick into a
different street that passes behind it. `test_objects_never_stand_on_the_road` checks all three maps.

## 6. Rendering objects: ray tests and a depth buffer

After the ground is coloured (doc 05), every ray also gets tested against the objects. The
nearest hit wins.

### Ray vs box: the slab method (`ray_box`)
1. Rotate the ray into the box's own frame (undo its `yaw`). There the box is just
   `|x| ≤ hx, |y| ≤ hy, z0 ≤ z ≤ z0 + height`.
2. Each pair of opposite faces is a **slab**. Along the ray `o + t·d`, it is inside slab k for
   `t` between `(lo_k − o_k)/d_k` and `(hi_k − o_k)/d_k`. Call the smaller one `t_min,k`.
3. The ray is inside the box when it is inside all three slabs at once:
   `t_near = max_k t_min,k` and `t_far = min_k t_max,k`. It **hits** if `t_near ≤ t_far` and
   `t_near > 0`.
4. The face it entered through is the slab that produced `t_near`. That gives the face's
   normal, which is used for shading.

Rays parallel to a face (`d_k = 0`) give ±∞ in step 2, which is exactly the right answer.
NumPy's `fmin`/`fmax` handle the `0 · ∞ = NaN` corner cases.

### Ray vs sphere (`ray_sphere`)
Points on the sphere satisfy `|p − c| = r`. Put `p = o + t·d`:

```
(d·d) t² + 2 (d·oc) t + (oc·oc − r²) = 0        with oc = o − c
t = (−(d·oc) − √((d·oc)² − (d·d)(oc·oc − r²))) / (d·d)
```

The minus sign picks the near side. A negative number under the square root means a miss.

### Depth buffer
`depth[pixel]` starts as the ground's `t` (∞ for sky). An object hit only replaces a pixel's
colour if its `t` is smaller. That way objects hide each other and the ground correctly,
whatever order they are drawn in. This is the same idea as a GPU's z-buffer.

### Shading
```
brightness = 0.45 + 0.55 · max(0, normal · sun)
```
This is **Lambert's cosine law**: a surface facing the sun gets the most light, one facing
away gets only the ambient 45%. The sun's direction is randomized per episode
(`RenderStyle.sun_azimuth`, `sun_elevation`), so the network sees buildings lit from every
side. Windows are a pattern in the wall's own coordinates: a window wherever the
horizontal position mod 3 m and the height mod 3.5 m both fall in the middle of their
range, above the ground floor. Glass is drawn as a darkened sky colour. Haze (fog) is applied
to objects with the same formula as the ground.

### Making it fast: only test rays that can hit (`_box_rects`)
A first version tested each object's bounding sphere and fell back to *every pixel* when
the camera was inside that sphere. Tall buildings beside the road often contain the camera
in their bounding sphere, so city frames took **770 ms**. The fix computes a tight
rectangle on screen for each box:

1. Find the box's 8 corners in camera coordinates.
2. **Clip** each of its 12 edges against a near plane 5 cm in front of the lens. Keep
   endpoints in front of it; where an edge crosses it, keep the crossing point
   `A + f(B − A)`, with `f = (near − A_z)/(B_z − A_z)`. Points behind the lens can't be projected:
   dividing by a negative depth flips them to the wrong side of the screen.
3. Project the kept points and take the min/max of u and v.

A box's image is the convex hull of its projected (clipped) corners, so the rectangle
contains every pixel the box can cover. City frames dropped to **34 ms**, 23× faster.
`test_fast_object_rendering_matches_brute_force` renders a city view both ways (rectangles,
and every ray against every box) and checks the two images are **identical**, pixel for pixel.

## 7. Speed limits

Each world posts one limit, picked from the theme's list. It reaches FSD-5 through the
`Observation` (`speed_limit`, doc 03), just as a real car would get it from map data or a
sign. The expert drives at
`min(speed limit, bend speed)` (doc 06). FSD-5 *chooses its own target speed* (doc 08), and
the driver only enforces the rule that it can never exceed the limit (doc 10).

For an RC car, limits are scaled by its top speed relative to the sedan's (3 / 30 = 0.1) and
capped at the car's own top speed.

## 8. Limitations

- One loop per world. There are no intersections or turning choices yet; those need a road
  network and route planning (later, with traffic).
- The ground is flat. There are no shadows, and roads have no slopes.
- Objects are boxes and balls. That's enough for the network to learn what roadside clutter
  looks like, but it isn't photorealistic.
