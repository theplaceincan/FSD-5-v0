# 03 — The vehicle contract and the simulation loop

Code: `fsd5/core/types.py`, `fsd5/core/vehicle.py`, `fsd5/sim/sim_vehicle.py`.

## 1. Why a contract at all

If the driving code ever calls `sim.track` or `sim.state.x`, it will never run on a
real car, because a real car doesn't have a `.track`. Python won't stop you from doing
this. The structure of the code is what stops you:

- `fsd5/core/` (the contract) imports **nothing** from `fsd5/sim/`.
- The FSD-5 brain (Phase 3) will import only from `fsd5/core/`.
- The only object passed to the brain is an `Observation`.

## 2. The types, field by field

### `Controls(steer, throttle)`
- Both are floats in **[-1, +1]**. `.clipped()` enforces this.
- `+steer` = left (counter-clockwise, matching doc 01).
- Why normalized: an RC servo takes a PWM pulse (typically 1000–2000 µs, 1500 = centre).
  Mapping -1..+1 onto that range is a one-liner in the hardware driver. The *meaning* in
  physical units comes from the `VehicleProfile`: `wheel angle = steer · max_steer`.

### `Observation(image, speed, timestamp, steer_actual)`
- `image`: `uint8`, shape `(H, W, 3)`, RGB. Row 0 is the top of the image.
- `speed`: m/s. On an RC car this comes from a wheel encoder or motor RPM sensor.
- `timestamp`: seconds since `reset()`.
- `steer_actual`: where the wheels really are (the servo lags behind the command).
- `speed_limit`: m/s, the legal limit for the road. FSD-5 chooses its own speed but never above
  this. In the simulator each map posts one (doc 11). On a real car it would come from map data
  or from you ("this RC track is 2 m/s"). `None` means "no limit given", and the driver then uses
  the car's top speed.

### `CameraSpec`
Resolution, horizontal field of view, mounting position `(mount_x, mount_y, mount_z)`
in the vehicle frame (doc 01), and downward `pitch_deg`. It derives the intrinsics
`fx, fy, cx, cy` (doc 05). For the RC car, these numbers are measured on the real
hardware and then copied into the profile, so the simulated camera matches the real one.

### `VehicleProfile`
Every physical number that differs between cars. There are two ready-made profiles:

| | `full_size_sedan` | `rc_1_10` |
|---|---|---|
| wheelbase | 2.8 m | 0.26 m |
| width | 1.85 m | 0.19 m |
| max wheel angle | 35° | 25° |
| steering rate | 180°/s | 400°/s |
| top speed | 30 m/s (67 mph) | 3 m/s |
| camera height / pitch | 1.3 m / 8° | 0.15 m / 15° |

The RC numbers are typical for a 1/10-scale car. Replace them with measurements from yours.

### `PlanSpec` and `Plan`
The brain's *decision*, one step before `Controls`:
- `PlanSpec(n_waypoints, spacing)`: how many waypoints and how far apart along the road.
  `PlanSpec.for_profile(profile)` gives 8 points spaced `0.75 × wheelbase` apart.
- `Plan(waypoints, target_speed)`: `waypoints` is an `(n, 2)` array in the vehicle frame
  (metres, x forward, y left); `target_speed` is in m/s.

A `PathFollower` (doc 06) turns a Plan into Controls for a given profile. The expert and the
network both output Plans, so the Plan is the network's training label (doc 07).

## 3. `Vehicle`: two methods

```python
obs = vehicle.reset()
while driving:
    controls = driver(obs)
    obs = vehicle.act(controls)
```

`act` means "apply these controls, let one control period pass, and return the new
frame". This single call hides the biggest difference between sim and reality, which is
**time**: in the sim, "let time pass" means running physics steps; on the RC car it
means waiting for the camera's next frame.

## 4. Inside `SimVehicle`

### Two clocks
- **Physics: 100 Hz** (`physics_dt = 0.01 s`). Small steps keep the integration accurate.
- **Control/camera: 20 Hz** (`control_dt = 0.05 s`). This matches a realistic camera and
  neural-network rate on a small computer like a Raspberry Pi or Jetson.
- So each `act()` runs `100 / 20 = 5` physics steps holding the same `Controls`, which is
  exactly what a real car does between commands (zero-order hold).

### `reset(new_track=True, start_index=0, lateral_offset=0, yaw_offset=0, speed=0)`
1. If `new_track`: generate a random track (doc 04), scaled by `profile.width / 1.85` so an
   RC car gets an RC-sized road and a sedan gets a real-sized road. Then paint the road texture
   at `0.08 m × scale` per texel (doc 05) and pick a random `RenderStyle` (domain randomization).
2. Place the car at centreline point `start_index`, on the right-lane centre, shifted
   `lateral_offset` metres to the left (negative = right), rotated `yaw_offset` radians from the
   road direction, moving at `speed`. The defaults give the start of the lane, aligned and
   stopped. The dataset generator randomizes all four (doc 07).

### `sensor_noise`
`SimVehicle(..., sensor_noise=False)` renders images without per-frame camera grain. The
dataset generator uses this and adds the grain at training time instead (doc 07, section 3).

### `ground_truth()` (simulator-only)
Returns the true `VehicleState`, the `Track`, and the Frenet position `(s, d)`. It uses
the previous frame's track index as a **search hint**, so it only checks nearby points.
That is faster, and it never "teleports" to a different stretch of road that passes close by.

## 5. Adding a new vehicle (preview of Phase 5)

```python
class RCVehicle(Vehicle):
    def __init__(self, profile): ...   # open the camera, open the PWM driver
    def reset(self): ...               # centre the steering, zero the throttle, grab a frame
    def act(self, c):                  # write PWM for c.steer / c.throttle,
        ...                            # wait for the next camera frame, read speed, return Observation
```

Nothing else in FSD-5 changes.
