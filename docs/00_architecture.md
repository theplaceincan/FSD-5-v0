# 00 — Architecture: how FSD-5 fits together

## The one-sentence version

FSD-5 is a neural network that looks at camera images and predicts **where the
car should drive next** (a short path in metres). A small classical controller
turns that path into **steer** and **throttle** for whatever car it is plugged into.

## The two goals and what they force on the design

| Goal | What it forces |
|---|---|
| **1. The same brain drives a real RC car *and* a simulated car.** | The brain may only use information a real car can provide: camera pixels, its own speed, a clock. Anything else (the "true" road position) is off limits. Vehicle-specific details (wheelbase, steering limits, camera mounting) must live in a separate, swappable **VehicleProfile**. |
| **2. A simulator to practise in, with other cars and real environments.** | The simulator must render camera images the way the real camera would, with the same mounting geometry, and must be able to place other cars and real road layouts in the world. |

## The layers

```
                ┌───────────────────────────────────────────────────────────┐
                │                       FSD-5 "brain"                        │
                │                                                           │
 Observation ──▶│  Perception + planning network ──▶ path (x,y) in metres ──┼──▶ Controls
 (image, speed) │        (brain/model.py)                │                  │   (steer, throttle
                │                                        ▼                  │    each in -1..+1)
                │                         Path-following controller         │
                │                   (pure pursuit + speed control, uses     │
                │                         the VehicleProfile)                │
                └───────────────────────────────────────────────────────────┘
                         ▲                                     │
                         │  Observation                        │  Controls
                         │                                     ▼
                ┌───────────────────────────────────────────────────────────┐
                │                   Vehicle  (the contract)                  │
                │            reset() -> Observation                          │
                │            act(Controls) -> Observation                    │
                ├──────────────────────────────┬────────────────────────────┤
                │  SimVehicle  (Phase 1, now)  │  RCVehicle (Phase 5)        │
                │  physics + track + renderer  │  camera + servo/ESC PWM     │
                └──────────────────────────────┴────────────────────────────┘
```

**Why does the network predict a *path* rather than steer/throttle directly?**
The network's output is a `Plan` (`fsd5/core/types.py`): 8 waypoints plus a target speed.
Steering angle depends on the car: an RC car with a 0.26 m wheelbase needs a much
bigger wheel angle than a sedan with a 2.8 m wheelbase to follow the *same* curve.
A path in metres is the same for both. So the network learns *where to go* (which
transfers between vehicles), and the controller, which knows the wheelbase, works out
*how to steer* to get there. Tesla's and Waymo's planners are built on the same split.

## The contract (`fsd5/core/types.py`, `fsd5/core/vehicle.py`)

- `Controls(steer, throttle)`: both normalized to -1..+1. +steer = left.
- `Observation(image, speed, timestamp, steer_actual)`: what the car reports back.
- `VehicleProfile`: wheelbase, size, steering and acceleration limits, top speed, and
  the `CameraSpec` (resolution, field of view, mounting position and tilt).
- `Plan(waypoints, target_speed)` and `PlanSpec(n_waypoints, spacing)`: the brain's
  decision, before it becomes Controls.
- `Vehicle`: an abstract class with `reset()` and `act(controls)`.

See [03_the_vehicle_contract.md](03_the_vehicle_contract.md) for the details.

## Privileged information: the expert vs. the student

The simulator knows the exact road geometry and exact car position (`SimVehicle.ground_truth()`).
We use that in two places only:

1. **The expert** (`fsd5/expert/expert.py`): a classical driver that reads the
   true lane position and drives perfectly. It is the *teacher*.
2. **Labelling**: while the expert drives, we record `(camera image, true future path)`
   pairs. Those become the training data for the network, the *student*.

The student never sees ground truth. At test time it has only the camera, just
like the real RC car. This approach is called **imitation learning** (or "behaviour
cloning"), and the expert-with-privileges trick is often called
**"learning by cheating"** (that's the name of a 2019 paper by Chen et al.).

## Repository map

```
fsd5/
  core/        the contract + math helpers (no simulator code here!)
    types.py       Controls, Observation, CameraSpec, VehicleProfile, ready-made profiles
    vehicle.py     the Vehicle abstract class
    geometry.py    angle wrapping, rotation matrices, world<->vehicle transforms
    projection.py  pinhole camera math: pixel <-> ray <-> vehicle-frame point
  sim/         the simulator (one implementation of Vehicle)
    dynamics.py    kinematic bicycle model + actuator limits
    track.py       random closed-loop road generator, Frenet coordinates
    road_texture.py  paints lanes/lines onto a top-down material map
    renderer.py    ray-casting camera: pixels -> ground -> colours; domain randomization
    objects.py     3D boxes and spheres, ray-box / ray-sphere intersection, car shapes
    maps.py        city / suburban / rural recipes; builds a World (track, texture, objects, limit)
    sim_vehicle.py glues it together behind reset()/act(); exposes ground_truth()
  control/     the bottom half of the brain (shared by the expert and the network)
    path_follower.py  Plan -> Controls: pure pursuit + speed controller
  expert/      the teacher
    expert.py      GroundTruthExpert: true lane -> Plan (the training labels)
  brain/       FSD-5 itself (Phase 3): sees only Observations
    preprocess.py  crop + frame stacking, shared by training and driving
    model.py       FSD5Net (CNN + head), checkpoints
    driver.py      FSD5Driver: Observation -> Plan -> Controls
  learn/       training (Phase 3)
    cache.py       one-time disk cache of cropped frames (np.memmap)
    train.py       training loop, validation, checkpoints
  data/        dataset generation (Phase 2)
    noise.py       smooth random steering swerves
    recorder.py    drive one episode, record (image, Plan) pairs, save .npz
    dataset_io.py  read a dataset folder
  viz/         human-only visualisation (pygame)
    viewer.py      camera + bird's-eye map
    passenger.py   passenger mode: seat / chase / drone views, dashboard
scripts/       runnable entry points
tests/         numerical checks of every claim in these docs
docs/          you are here
```

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Contract, bicycle physics, track generator, camera renderer, expert driver, viewer | **done** |
| 2 | Dataset generator: expert drives with injected noise; log `(image, Plan)` at 20 Hz; domain randomization per episode; inspector | **done** |
| 3 | FSD-5 network (PyTorch): CNN backbone + temporal fusion over 3 frames → 8 future waypoints + target speed; training loop; closed-loop evaluation | **done** |
| 3b | Speed limits as an input (FSD-5 chooses its own speed under the limit); city / suburban / rural maps with buildings, houses and trees (doc 11); overfitting fixes (smaller head, more and shorter episodes, early stopping); passenger mode (doc 12) | **done** |
| 4 | Traffic (next): other cars (on the road and oncoming), rendered as 3D boxes via ray-box intersection; car-following model (IDM) for their behaviour; collision checks; the network learns to slow down/stop | |
| 5 | Real hardware: `RCVehicle` (camera + PWM to servo/ESC), camera calibration, sim-to-real checks | |
| 6 | Real environments: import real road layouts from OpenStreetMap, lane counts/widths, intersections; optional photo textures | |

The order matters: each phase is testable on its own before the next one builds on it.
