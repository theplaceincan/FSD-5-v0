# FSD-5

A camera-based self-driving system, built from scratch along with the simulator it
learns in. The same "brain" is meant to drive both a simulated car and a real RC car.

- **No game engine, no driving simulator, no self-driving framework.** The physics,
  the 3D camera renderer, the road generator and the controllers are all plain Python + NumPy.
  The neural network (Phase 3) uses PyTorch only for tensors and gradients; its architecture
  and training loop are written here.
- **Every file is commented for someone rebuilding it from scratch**, and every piece of math
  is derived in `docs/`, with a test in `tests/` that checks the derivation numerically.

![what you see when you run it](docs/img/viewer.png)

## Quick start

```bash
pip install -e ".[dev]"                          # numpy, pygame-ce, pytest
python scripts/drive_expert.py                   # watch the expert drive a random road
python scripts/drive_expert.py --map city        # ... on a city / suburban / rural map
python scripts/drive_expert.py --profile rc_1_10 # same thing, as a 1/10 RC car on an RC-sized road
python -m pytest -q                              # check the math

python scripts/generate_dataset.py               # expert drives 60k frames on all 3 maps -> data/full_size_sedan_v2 (~20 min)
python scripts/inspect_dataset.py data/full_size_sedan_v2   # stats + frame viewer with labels drawn on

python scripts/train.py                          # train FSD-5 on that data -> runs/sedan_v2/best.pt (stops itself)
python scripts/drive_fsd5.py                     # watch FSD-5 drive on roads it has never seen
python scripts/drive_fsd5.py --headless --episodes 21       # the driving exam: scores per map

python scripts/ride.py                           # passenger mode: ride along while FSD-5 drives
```

`pip install torch` is needed for Phase 3 (`pip install -e ".[learn,dev]"` installs everything).

In `drive_expert.py` and `drive_fsd5.py`, the left panel is the car's 160×120 camera image,
which is *all FSD-5 sees*. The right panel is a bird's-eye map. Each episode is a new random
road with new random colours and lighting.

![passenger mode](docs/img/ride_city.png)

*Passenger mode in the city: what you see from the passenger seat, with FSD-5's own
camera and plan in the corner.*

## How to read this project

Read the docs in order. Each one names the code file it explains.

| # | Doc | What you learn |
|---|---|---|
| 00 | [Architecture](docs/00_architecture.md) | How the pieces fit together and why; the roadmap |
| 01 | [Coordinate frames](docs/01_coordinate_frames.md) | World / vehicle / camera / Frenet axes. Read this before any math. |
| 02 | [Vehicle dynamics](docs/02_vehicle_dynamics.md) | Kinematic bicycle model, derivation, actuator limits, integration |
| 03 | [The vehicle contract](docs/03_the_vehicle_contract.md) | `Controls` / `Observation` / `VehicleProfile`; how sim and real car stay interchangeable |
| 04 | [Track generation](docs/04_track_generation.md) | Random loops, Catmull-Rom splines, arc-length resampling, curvature |
| 05 | [Camera & rendering](docs/05_camera_and_rendering.md) | Pinhole model, ray casting, texture painting, anti-aliasing, domain randomization |
| 06 | [Pure pursuit & path following](docs/06_pure_pursuit.md) | Plan → Controls: the steering law, lookahead, speed planning, throttle control; how the expert plans |
| 07 | [Dataset generation](docs/07_dataset_generation.md) | Imitation learning, distribution shift, noise injection, labels, storage format, checking data |
| 08 | [The network](docs/08_the_network.md) | Input prep, frame stacking, convolutions, BatchNorm, ReLU, dropout, the head, normalization |
| 09 | [Training](docs/09_training.md) | Loss, backpropagation, mini-batches, AdamW, LR schedule, validation, augmentation, the cache |
| 10 | [Closed loop](docs/10_closed_loop.md) | The driver, open vs closed loop, the driving exam, results, overfitting and the fix |
| 11 | [Maps](docs/11_maps.md) | City/suburban/rural themes, city-block layouts, 3D objects, ray-box/sphere tests, depth buffer, speed limits |
| 12 | [Passenger mode](docs/12_passenger_mode.md) | Riding along: other camera positions, the dashboard, real-time pacing |

**To rebuild it yourself**, write the files in this order. Each one only depends on files
before it:
`core/geometry.py` → `core/types.py` → `core/vehicle.py` → `core/projection.py` → `sim/dynamics.py`
→ `sim/track.py` → `sim/road_texture.py` → `sim/objects.py` → `sim/renderer.py` → `sim/maps.py`
→ `sim/sim_vehicle.py`
→ `control/path_follower.py` → `expert/expert.py` → `viz/viewer.py` → `scripts/drive_expert.py`
→ `data/noise.py` → `data/recorder.py` → `data/dataset_io.py` → `scripts/generate_dataset.py`
→ `scripts/inspect_dataset.py` → `brain/preprocess.py` → `brain/model.py` → `learn/cache.py`
→ `learn/train.py` → `scripts/train.py` → `brain/driver.py` → `scripts/drive_fsd5.py`
→ `viz/passenger.py` → `scripts/ride.py`.

## Status

| Phase | | |
|---|---|---|
| 1 | Simulator core + expert driver | ✅ done |
| 2 | Dataset generation (noise injection, recovery data, waypoint labels) | ✅ done |
| 3 | FSD-5 network: CNN + temporal fusion → future waypoints; training; closed-loop driving | ✅ done |
| 3b | Speed limits (FSD-5 chooses its speed), city/suburban/rural maps with 3D objects, overfitting fixes, passenger mode | ✅ done |
| 4 | Other cars: car-following behaviour, oncoming traffic, collisions | next |
| 5 | Real RC car: hardware driver, camera calibration, sim-to-real | |
| 6 | Real road layouts from OpenStreetMap | |

Details are in [docs/00_architecture.md](docs/00_architecture.md#roadmap).
