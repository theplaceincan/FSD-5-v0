# 05 — The camera and the renderer

Code: `fsd5/core/types.py` (`CameraSpec`), `fsd5/core/projection.py` (pinhole math,
shared with the real camera later), `fsd5/sim/road_texture.py`, `fsd5/sim/renderer.py`.
Tests: `test_centre_pixel_ray_matches_pitch`, `test_left_of_image_looks_left`,
`test_projection_inverts_pixel_rays`.

This is the part of the simulator that produces what FSD-5 actually *sees*, so it is
worth understanding completely.

## 1. The pinhole camera model

Picture a dark box with a tiny hole. A point in front of the camera at camera-frame
coordinates `(X, Y, Z)` (doc 01: x right, y down, z forward) projects through the hole
onto the image plane by similar triangles:

```
u = fx · X/Z + cx
v = fy · Y/Z + cy
```

- `(u, v)`: pixel column and row.
- `fx, fy`: **focal length in pixels**. Bigger means more zoomed in.
- `(cx, cy)`: the **principal point**, i.e. the pixel straight down the optical axis (≈ image centre).

Written as a matrix, this is the **intrinsic matrix K** (`CameraSpec.K()`):

```
    [fx  0 cx]
K = [ 0 fy cy]      [u v 1]ᵀ ∝ K · [X Y Z]ᵀ
    [ 0  0  1]
```

**Where fx comes from:** the right edge of the image (`u = width`) is `width/2` pixels from
the centre and sits at angle `hfov/2` from the axis. So `tan(hfov/2) = (width/2)/fx`, which gives
`fx = (width/2) / tan(hfov/2)`. With the defaults (160 px, 90°), `fx = 80`.

### Running it backwards: pixel → ray

Rendering needs the opposite question: *which direction does pixel (u, v) look along?*
Rearranging the projection (with any Z, so pick Z = 1):

```
d_cam = ( (u - cx)/fx,  (v - cy)/fy,  1 )
```

Every point along that ray lands on the same pixel. We use **pixel centres**
(`u + 0.5`), because pixel 0 covers the interval [0, 1).

## 2. From camera axes to the world

Each ray must be expressed in world coordinates. That takes two rotations:

1. **Camera → vehicle** (fixed, so it's computed once in `__init__`):
   - Swap the axes with `CAM_TO_VEHICLE_AXES` (doc 01, table).
   - Tilt down by the pitch: `rot_y(pitch)`. A positive angle about the vehicle's y (left)
     axis tips the forward axis `(1,0,0)` to `(cos p, 0, -sin p)`, which is downward.
   - Combined: `R_cam→veh = rot_y(pitch) · CAM_TO_VEHICLE_AXES`.
2. **Vehicle → world** (changes every frame): `rot_z(yaw)`.

The lens's world position is `car_xy + rot_z(yaw) · mount`.

`test_centre_pixel_ray_matches_pitch` checks that the centre pixel looks forward and
exactly `pitch` degrees down.

In code: `cam_to_vehicle_rotation(cam)` builds `R_cam→veh`, and `pixel_rays_vehicle(cam, ss)`
returns every (sub-)pixel's ray already in vehicle axes.

### The forward direction: vehicle point → pixel (`project_vehicle_points`)

The dataset inspector (doc 07) needs the opposite trip, drawing label waypoints onto the
image. For a point `p` in the vehicle frame:

```
p_cam = R_cam→vehᵀ · (p - mount)        # move the lens to the origin, then undo the rotation
u = fx · X/Z + cx,   v = fy · Y/Z + cy   # pinhole (section 1)
visible  ⇔  Z > 0  and  0 ≤ u < width  and  0 ≤ v < height
```

`Rᵀ` undoes `R` because rotation matrices are orthogonal. `test_projection_inverts_pixel_rays`
casts a pixel's ray to the ground, projects the hit point back, and checks that it lands
exactly on that pixel's centre. This round trip proves the two directions agree.

## 3. Ray casting onto the ground

Points along the ray are `o + t·d` for `t ≥ 0`. The ground is the plane `z = 0`:

```
o_z + t · d_z = 0      ⇒      t = -o_z / d_z
```

- If `d_z < 0` (the ray points down), it hits the ground at `(o_x + t d_x, o_y + t d_y)`.
- If `d_z ≥ 0`, it never hits the ground, so that pixel shows **sky**.

The **horizon** is where `d_z = 0`. For the default camera that's row
`cy - fy·tan(8°) ≈ 60 - 11.2 = 48.8`, so the top ~40% of the image is sky. The bottom row looks
`atan(60/80) + 8° ≈ 44.9°` below horizontal, so it sees the ground
`1.3 / tan(44.9°) ≈ 1.3 m` in front of the lens. Anything closer is a blind spot.

Everything is vectorized: all 160×120×4 rays are processed in a single set of NumPy
operations, with no Python loop over pixels.

## 4. The ground texture: what is painted where

`RoadTexture` is a top-down grid over the whole track. Each cell (texel) is `0.08 m`
(× scale) square and stores a **material ID**: 0 grass, 1 gravel, 2 asphalt, 3 white
paint, 4 yellow paint. A second grid holds random per-texel **grain** in -127..127, so
surfaces look textured rather than flat.

**Painting** (`_paint`) is done once per track:
- Walk along the road in steps of half a texel, and at each step walk across the road
  in half-texel steps, setting the texel under each point. Steps of half a texel
  guarantee no texel is skipped, even on the outside of bends where the points spread apart.
- Layers are painted in priority order, each overwriting the last:
  gravel shoulder → asphalt → white edge lines → yellow centre dashes.
- Dashes: keep only the positions where `s mod (dash_on + dash_off) < dash_on`.

**Lookup** (`lookup`): `col = floor((X - origin_x)/res)`, `row = floor((Y - origin_y)/res)`.
Anything off the map is grass. Material IDs, not colours, are stored so that each episode
can recolour the world without repainting it.

## 5. Colouring a pixel

For each ground hit:

```
colour = palette[material] + (grain/127) · grain_strength[material]
colour *= brightness
keep    = exp(-distance / fog_distance)            # Beer–Lambert law: light fades exponentially in haze
colour  = keep · colour + (1 - keep) · horizon_colour
```

Sky pixels blend from `sky_horizon` to `sky_zenith` based on how steeply the ray points up.

**Supersampling (anti-aliasing).** Far away, one pixel covers many texels. A single ray
would pick one of them more or less at random, and as the car moves the choice changes,
so distant dashes would flicker. Instead we cast `2×2` rays per pixel and average them
(`col.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))`).

**Sensor noise.** Gaussian noise with standard deviation `pixel_noise` is added to each frame,
like a real camera's grain.

## 6. Domain randomization (`RenderStyle.random`)

Each episode picks new values for:

| knob | range | why |
|---|---|---|
| material colours | ±25 per channel | roads, grass and paint look different everywhere |
| asphalt grey | 50–130 | fresh asphalt is dark, old asphalt is pale |
| grain strength | ×0.5–1.8 | smooth vs. rough surfaces |
| sky colours | shifted | weather |
| brightness | 0.6–1.3 | dusk to midday |
| haze distance | 60–300 m | clear vs. hazy |
| sensor noise | 0–8 | cheap vs. good cameras |

The network can't rely on any one colour, so it has to learn the **shape** of the
lanes. That is what lets it transfer to a real camera it has never seen
(Tobin et al., 2017, "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World").

## 7. Limitations (to be fixed in later phases)

- The world is flat, with no hills. (3D objects such as buildings, trees and cars were added
  later: doc 11, section 6, explains ray-box and ray-sphere tests and the depth buffer.)
- There are no shadows or lens distortion yet. Real wide-angle RC cameras have strong barrel
  distortion. Phase 5 will either model it here or undistort the real images.
- Rendering runs at ~30 frames/s on the CPU. That's fine for collecting data (about 30 minutes
  for 50,000 frames), and it can be parallelized across processes if needed.
