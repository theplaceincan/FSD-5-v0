# 07 — Dataset generation: making the lessons

Code: `fsd5/data/noise.py`, `fsd5/data/recorder.py`, `fsd5/data/dataset_io.py`,
`scripts/generate_dataset.py`, `scripts/inspect_dataset.py`.
Tests: `tests/test_phase2.py`.

## 1. What we are making

A **supervised learning** dataset: a large set of `(input, correct answer)` pairs.

- **Input:** the camera image (plus the car's speed).
- **Correct answer (the "label"):** the expert's `Plan`, which has two parts:
  - `waypoints`: 8 points along the centre of our lane, in the vehicle frame, in metres.
    Point k is `k × spacing` metres further down the road than the car.
    `spacing = 0.75 × wheelbase`, which is 2.1 m for the sedan (so it covers 2.1–16.8 m ahead)
    and 0.195 m for the RC car.
  - `target_speed`: how fast the expert wants to be going.

In Phase 3, the network learns `image → Plan`. Then the same `PathFollower` that the
expert uses (doc 06) turns the network's Plan into steering and throttle.

This is **imitation learning**: the network learns by copying a teacher. It's also
called **behaviour cloning**.

## 2. The distribution-shift problem (why we add noise)

If you only record the expert driving perfectly, every image shows a car sitting in the
middle of its lane, pointing straight down it. Now train a network on that and let it drive:

1. The network is never perfect. On frame 1 it is off by 2 cm.
2. On frame 2 the camera sees a car that is 2 cm off-centre. The network has **never seen
   that**, because the expert never left the centre. Its prediction is a guess, so the error grows.
3. Errors compound until the car leaves the road.

The formal name for this is **covariate shift** or **distribution shift**: the images the
network sees at test time come from a different distribution than the training images,
because *its own mistakes* change what it sees. Ross & Bagnell (2010, 2011; the DAgger
paper) showed that with plain behaviour cloning, the total error can grow with the
**square** of the episode length.

**The fix: show the network mistakes and how to recover from them.**

### Noise injection (`fsd5/data/noise.py`)

While the expert drives, we sometimes push its steering off course on purpose:

```
executed_steer = expert_steer + noise
```

- The car **actually drives with the noise**, so it drifts off-centre or ends up crooked.
- But the **label is still the expert's clean plan**: the true lane centre ahead.
  That plan points back to the centre.

So the dataset now contains images of a car that is off-centre, paired with labels that
say "the lane is over there". That is the recovery lesson. This approach is a simplified
version of **DART** (Laskey et al., 2017). It is also why Tesla, Waymo and comma.ai all
collect or synthesize recovery data.

**Shape of the noise.** Each swerve is a triangle: the push ramps up to a random peak, then
back down to zero, over 0.4–1.2 s.
- Swerves start at random, on average 0.4 per second. Each control step has a
  `rate × dt = 0.02` chance of starting one, which is a Poisson process.
- Peaks are uniform in ±0.4 (normalized steer).
- Smooth rather than sudden, because real drivers and real servos don't jump.

`test_noise_is_smooth_bounded_and_returns_to_zero` checks all three properties.

**Why labels don't depend on noise.** `GroundTruthExpert.waypoints()` uses only *where
the car is* along the road (its Frenet `s`). It does not look at where the car is pointing
or how far it has drifted. `test_drifted_car_gets_labels_pointing_back` places the car
1 m left of the lane centre and checks that the first waypoint is about 1 m to its right.

### Other kinds of variety in each episode

| What | How | Why |
|---|---|---|
| Road shape | new random track every episode | learn roads, not one road |
| Road direction | 50% clockwise, 50% counter-clockwise | otherwise roads mostly curve left (we saw this bias in the first test set: almost every steering command was positive) |
| Visual look | `RenderStyle.random` (doc 05) | learn lane shape, not colours |
| Start pose | anywhere on the loop, ±30% lane width sideways, ±10° crooked, random speed | starts already off-centre |
| Map | city → suburban → rural, taking turns (episode `e` uses `maps[e % 3]`) | learn all kinds of road (doc 11) |
| Speed limit | one of the map's posted limits | learn to pick a speed for the limit and the road |
| Noise | 80% of episodes noisy, 20% clean | also learn calm, normal driving |

Episodes are **100 frames (5 s)**. The first dataset used 400-frame episodes, and the network
overfit to its 112 training roads (doc 10). With the same number of frames, 100-frame
episodes give **four times as many different roads and looks**. Each episode starts at a
random point of its loop, so it doesn't matter that 5 s covers only part of it. If a swerve
takes the car more than 60% of a lane width from its lane centre, the episode stops early
so we don't record nonsense far off the road.

## 3. Sensor noise is added at training time, not saved

Camera grain is random every frame. If we baked it into the saved images:
- the network would see the *same* grain on an image every epoch and could memorize it;
- random noise barely compresses, so files would be several times larger.

So the generator renders **clean** images (`SimVehicle(sensor_noise=False)`) and saves
the episode's noise level (`pixel_noise`). In Phase 3 the trainer adds fresh
`N(0, pixel_noise)` noise each time it loads an image. This is called **data augmentation**.

## 4. What one frame records

| field | shape | meaning |
|---|---|---|
| `images` | (T, 120, 160, 3) uint8 | camera image, RGB |
| `speed` | (T,) | m/s |
| `steer_actual` | (T,) | where the wheels really are, normalized |
| `waypoints` | (T, 8, 2) | **label**: lane centre ahead, vehicle frame, metres |
| `target_speed` | (T,) | **label**: m/s |
| `expert_steer`, `expert_throttle` | (T,) | what the expert wanted |
| `exec_steer`, `exec_throttle` | (T,) | what was applied (expert + noise) |
| `noise_steer` | (T,) | the injected offset |
| `lane_error` | (T,) | metres from lane centre (+ = left) |
| `heading_error` | (T,) | radians from road direction (+ = pointing left) |

Per episode it also saves the scalars `pixel_noise`, `sim_seed`, `drive_seed`, `noisy`, `map`,
and `lane_width` (lanes differ between maps). Every frame also records `speed_limit`, which is
an *input* to the network, like `speed`.

**Format versions.** `meta.json` has `format_version`. Version 1 (the first 50,000-frame
dataset) had no maps or speed limits. Version 2 adds them, and the trainer refuses version 1
with a clear message instead of silently training on missing data. The current default is
`data/full_size_sedan_v2`: 600 episodes × 100 frames, 200 per map.

**Timing detail.** Within a frame, the image and the label describe the *same instant*. The
loop is: read ground truth → plan → record the image you already have and the plan → `act()`
→ the new image belongs to the next frame. If the image and label were one frame apart, the
network would learn to predict the future without enough information.

## 5. Storage format

```
data/full_size_sedan_v2/
    meta.json        config, vehicle profile, camera, lane width, meaning of each field
    ep_00000.npz     one episode
    ep_00001.npz
    ...
```

- `.npz` is NumPy's zip of arrays. `np.savez_compressed` uses zlib. Clean images compress
  to about **20 KB per frame**, so 50,000 frames take about 1 GB.
- **Atomic write:** each file is written as `*.tmp.npz` and then renamed. A rename is all-or-nothing,
  so an interrupted run never leaves a broken episode behind, and `--resume` can safely skip
  the files that exist.
- One file per episode keeps the frames of an episode together. Phase 3 needs this to stack
  consecutive frames (temporal fusion).

## 6. Reproducibility and parallelism

`episode_seeds(base_seed, episode)` uses NumPy's `SeedSequence` to turn the pair into
**two independent** seeds: one for the simulator (track, colours) and one for the driver
(start pose, noise on/off, swerves). Every random choice in the episode comes
from those two seeds.

**Why two (a bug we actually hit).** The first version used one seed for both generators.
Two generators with the same seed produce the *same* sequence of numbers, so the driver's
"random" choices were secretly copies of the simulator's track-building draws. The visible
symptom: 114 of 125 episodes were noisy when the setting was 80% (about 100 expected).
`SeedSequence.spawn(2)` produces child seeds that are statistically independent.
`test_noisy_fraction_matches_config` now checks the 80% rate over 2,000 episodes.
The lesson: **never seed two random generators with the same number** if their outputs
are supposed to be unrelated. And check your dataset statistics, because that is how this
bug was caught.

Consequences of seeding per episode:
- episode 37 is the same bit-for-bit no matter which worker makes it or in what order
  (`test_episodes_are_reproducible`);
- episodes run fully in parallel (`ProcessPoolExecutor`, one per core minus two) without
  sharing any state.

Processes, not threads: Python's GIL lets only one thread run Python code at a time, so
CPU-heavy work needs separate processes. On Windows, each worker re-imports the script,
which is why `main()` must sit under `if __name__ == "__main__":`.

## 7. Checking the data (always do this before training)

```
python scripts/inspect_dataset.py data/full_size_sedan_v2 --stats
python scripts/inspect_dataset.py data/full_size_sedan_v2
```

1. **Statistics:** number of episodes and frames, how many were cut short, the share of frames
   under noise, and text histograms of lane error and steering. A healthy dataset has steering
   roughly **symmetric** around 0 and a lane-error histogram with a tall centre and real "tails"
   (the recovery examples).
2. **Viewer:** the 8 label waypoints are **projected onto the image** with the pinhole model
   (`project_vehicle_points`, doc 05). They should sit along the middle of the right lane, and
   during a swerve they should curve back toward it. If they don't, something is wrong with the
   labels, the frames, or the camera math, and training would silently learn garbage.

![a recovery example](img/dataset_recovery.png)

*A recovery frame from the real dataset: a swerve has pushed the car 2 m right of its lane
centre, almost onto the white edge line. The label (cyan) curves back left toward the lane
centre. Thousands of frames like this teach the network to correct its own drift.*

## Rebuild-from-scratch checklist

1. `SteeringNoise.step()`: maybe start a triangle, then return its current height.
2. `record_episode`: make the sim and expert from the two episode seeds → random start → loop
   {ground truth → plan → clean controls → add noise → record → act} → arrays.
3. `save_episode`: `savez_compressed` to a temporary file, then `os.replace`.
4. Generator script: process pool over episode numbers; `meta.json`.
5. Inspector: statistics plus waypoints projected onto images.
