# 04 — Procedural track generation

Code: `fsd5/sim/track.py`. Tests: `test_track_is_uniform_closed_and_drivable`,
`test_frenet_of_lane_point`.

This doc covers the smooth winding loops used by the suburban and rural maps. City maps
use straight streets with rounded 90° corners instead; that generator is in doc 11, section 3.

Goal: an endless supply of **different** roads, so the network learns "how to follow a
road" and not "the turns of one track". Every road must be closed (a loop), smooth, and
drivable (no bend tighter than the car can take).

## Step 1: random control points on a wobbly circle

```python
m   = random integer in [8, 14]                            # how many points
ang = 2π (i + jitter_i) / m,   jitter_i ∈ [-0.3, 0.3]      # roughly evenly spaced angles
rad = uniform(45, 95) metres                               # random distance from the centre
rad = 0.5·rad + 0.25·(left neighbour + right neighbour)    # soften big jumps between neighbours
point_i = (rad_i cos ang_i, rad_i sin ang_i)
```

Because the angles always increase, the points go around the centre once,
counter-clockwise, so the loop can't cross itself.

**Direction.** A counter-clockwise loop turns left more than it turns right (in total it
turns +360°). If every track went that way, the training data would be full of left turns
and the network would learn "roads curve left". So after building the curve, half of the
tracks are **reversed** (`pts[::-1]`): same road, driven clockwise. Reversal flips the sign
of the tangent and therefore of the normal and the curvature, so everything downstream
(right lane, Frenet d) stays correct automatically. `generate_track(clockwise=...)` forces a
direction; `test_both_directions_occur` checks that both happen.

## Step 2: a smooth curve through the points (Catmull-Rom spline)

Joining the points with straight lines would give sharp corners. We want a curve that
(a) passes *through* every point and (b) has no kinks.

A cubic **Hermite** segment from P1 to P2 is fully determined by its two endpoints and
the slope (tangent) at each end. **Catmull-Rom** chooses each tangent automatically as
"half the vector from the previous point to the next":

```
tangent at P1 = (P2 - P0) / 2
tangent at P2 = (P3 - P1) / 2
```

Both segments that meet at a point use the *same* tangent there, so the curve joins
smoothly. Substituting those tangents into the Hermite cubic and collecting powers of t:

```
C(t) = ½ [ 2P1
         + (-P0 + P2) t
         + (2P0 - 5P1 + 4P2 - P3) t²
         + (-P0 + 3P1 - 3P2 + P3) t³ ]        t ∈ [0, 1)
```

You can verify by hand that `C(0) = P1` and `C(1) = P2`.

**Implementation:** `np.roll` gives every point's previous and next neighbours at once,
with wrap-around for the loop. So all segments are computed in one vectorized
expression with shape `(T samples, M segments, 2)`.

## Step 3: re-sample at equal spacing

The spline's points are bunched where segments are short and spread out where they are
long. We want points exactly `ds` apart (0.5 m at full scale) so that

> **arc length = index × ds**

That makes "walk 10 m forward" just "add 20 to the index".

How it works (`_resample_uniform`):
1. Add up the segment lengths: `s[k]` = distance along the curve to vertex k.
2. Choose `n = round(total / ds)` and the new positions `s_new = k · total / n`.
   This nudges `ds` slightly so the loop closes exactly.
3. `np.interp` finds x and y at each `s_new` by linear interpolation.

## Step 4: tangent, normal, heading, curvature

For each point i (with wrap-around via `np.roll`):

```
tangent_i   = normalize(p[i+1] - p[i-1])     # central difference: more accurate than p[i+1]-p[i]
normal_i    = (-t_y, t_x)                    # tangent rotated +90° → points LEFT
heading_i   = atan2(t_y, t_x)
curvature_i = wrap(heading[i+1] - heading[i-1]) / (2 ds)
```

**Curvature** κ is "how many radians the heading turns per metre", and `1/κ` is the radius
of the bend. Positive means bending left. The `wrap` matters: going from heading +179° to
-179° is a 2° turn, not -358°.

## Step 5: reject undrivable tracks

If any `|κ| > 1 / min_turn_radius` (18 m at full scale), the track is rejected and a new
one is generated. There are two reasons:
- **Drivability:** the expert keeps sideways acceleration `v²κ` under 3 m/s², so tight
  bends force very low speeds. Also, the car physically can't turn tighter than `L / tan δ_max`.
- **Paintability:** if the bend radius were smaller than half the road's width, the inner
  edge of the road would fold over itself (doc 05).

## Scaling for RC cars

Every length (radii, `ds`, lane width, minimum radius, line widths) is multiplied by
`scale = vehicle_width / 1.85`. For the RC profile that's about 0.1, giving a road with
0.37 m lanes on a loop roughly 45 m long. That fits in a gym or a car park, so the same
layout could later be marked out with tape for the real RC car.

## Frenet coordinates (`nearest_index`, `frenet`)

- `nearest_index(p, hint)`: brute-force nearest point. With a hint (last frame's index), it
  only searches ±60 points around it.
- `frenet(p)`: let `r = p - centerline[i]`. Then `s = i·ds + r·tangent_i` (progress along the
  road) and `d = r·normal_i` (sideways offset, + = left). Those are dot products, i.e.
  projections onto the local road axes.

## The lanes

The road has two lanes, each `lane_width` wide. The yellow dashed line is the road centre
(`d = 0`), the white edge lines are at `d = ±lane_width`, and our lane centre is at
`d = -lane_width / 2` (`Track.lane_center("right")`). In Phase 4, oncoming traffic uses
the left lane.
