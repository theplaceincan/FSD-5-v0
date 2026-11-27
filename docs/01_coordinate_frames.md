# 01 — Coordinate frames (read this before any math)

Most bugs in robotics are sign errors between coordinate frames. FSD-5 uses
exactly **three** frames, and every function says which one it expects.

## 1. World frame

- Origin: centre of the generated track.
- **x** = east, **y** = north, **z** = up. Units: metres.
- **Angles are counter-clockwise from +x**, in radians. `yaw = 0` faces east,
  `yaw = π/2` faces north.

This is the "right-hand rule": point your right thumb along +z (up), and your fingers
curl in the positive-angle direction (counter-clockwise when seen from above).

## 2. Vehicle frame

- Origin: **centre of the rear axle**, on the ground.
- **x** = forward, **y** = left, **z** = up.
- Positive steering (`steer > 0`, `delta > 0`) turns **left**, which is a positive
  (counter-clockwise) yaw rate. Everything agrees, so there are no sign flips.

**Why the rear axle?** In the bicycle model the rear wheel never slides sideways, so
the rear axle moves exactly along the direction the car points. That makes the motion
equations and pure pursuit as simple as they can be (see 02 and 06). On a real RC car
it is also easy to measure from: put a ruler on the rear axle.

Converting between world and vehicle frame (`fsd5/core/geometry.py`):

```
p_vehicle = R(-yaw) · (p_world - car_xy)
p_world   = R(yaw)  · p_vehicle + car_xy

R(θ) = [ cos θ  -sin θ ]
       [ sin θ   cos θ ]
```

Where `R(θ)` comes from: rotating the x-axis `(1,0)` by θ gives `(cos θ, sin θ)`, and
rotating the y-axis `(0,1)` gives `(-sin θ, cos θ)`. A matrix's columns are where it
sends the axes, so those two vectors are the columns. `R(-θ)` undoes `R(θ)`, and for
rotation matrices `R(-θ) = R(θ)ᵀ`.

**Numpy detail:** we store N points as an `(N, 2)` array (one point per *row*). To apply
`R` to every row at once we write `points @ R.T`, because `(R pᵀ)ᵀ = p Rᵀ`. So
`world_to_vehicle` is `(p - t) @ R(yaw)`, since `R(-yaw)ᵀ = R(yaw)`.

Sanity check (also in `tests/test_phase1.py`): car at origin facing north (yaw = 90°),
point 5 m north → vehicle frame `(5, 0)`, i.e. 5 m straight ahead.

## 3. Camera frame (OpenCV convention)

- Origin: the lens.
- **x** = right in the image, **y** = *down* in the image, **z** = out of the lens (forward).

That looks odd, but it matches how images are stored: pixel column `u` grows to the right
and row `v` grows downward. Every computer-vision library (OpenCV, calibration tools)
uses it, and we will need those tools for the real camera in Phase 5.

Camera axes written in vehicle axes (before the camera is tilted):

| camera axis | points | in vehicle coordinates |
|---|---|---|
| x (right) | right | (0, -1, 0) |
| y (down) | down | (0, 0, -1) |
| z (forward) | forward | (1, 0, 0) |

Put those three as columns and you get `CAM_TO_VEHICLE_AXES` in `fsd5/sim/renderer.py`.
Then the camera is pitched down by `pitch_deg`, which is a rotation about the vehicle's
y-axis (`rot_y`, positive = nose down). Doc 05 covers this.

## 4. Frenet frame (a road-relative helper, not a physical frame)

For "where am I on the road?" we use **(s, d)**:
- **s**: arc length (metres travelled along the road centre since the start point).
- **d**: sideways distance from the road centre, **+ = left**.

We drive in the right lane, so the right lane's centre is at `d = -lane_width/2`.
The lane error is `d + lane_width/2`. `Track.frenet()` computes (s, d).
