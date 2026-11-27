# 10 — Closed loop: letting FSD-5 drive

Code: `fsd5/brain/driver.py`, `scripts/drive_fsd5.py`.
Tests: `test_training_runs_end_to_end`, `test_driver_refuses_wrong_camera`.

```
python scripts/drive_fsd5.py                                   # watch it (green = FSD-5, blue = expert)
python scripts/drive_fsd5.py --headless --episodes 12          # the exam: 4 drives per map, scores only
python scripts/drive_fsd5.py --map city                        # one map type only
```

## 1. The driver (`FSD5Driver`)

```
Observation ─► prepare_frame (crop, CHW) ─► history of last 5 frames ─► stack frames -4, -2, 0
           ─► FSD5Net ─► decode ─► Plan ─► PathFollower ─► Controls
```

- It imports only `fsd5/core`, `fsd5/brain` and `fsd5/control`, never `fsd5/sim`. It
  *cannot* cheat, and it is the same code that will run on a real car.
- `history` is a `deque(maxlen=5)`, so the oldest frame falls off automatically. Frame stacking
  uses the same rule as training: if the history is too short, reuse the oldest frame.
- `reset()` clears the history at the start of each drive, so frames from the previous road
  are never mixed in.
- `@torch.no_grad()`: driving doesn't need gradients, so PyTorch skips recording operations.
  That's faster and uses less memory.
- **FSD-5 chooses its own speed.** The network outputs a target speed, and the driver applies
  only two hard rules around it: never below 0 (the network could output a small negative
  number), and **never above the posted speed limit**. The network has learned to stay under
  the limit, but a safety rule shouldn't depend on a network having learned something
  perfectly. Real self-driving stacks have the same split: a learned planner inside a set of
  hand-written constraints it can't break. `test_training_runs_end_to_end` checks the limit clamp.

## 2. Open loop vs closed loop

**Open loop** (doc 09's validation ADE) asks: *given the expert's images, how close are the
predicted waypoints?* Every image comes from the expert's driving.

**Closed loop** (this exam) asks: *can it actually drive?* Now the network's own steering
decides what the next image shows. A small error moves the car, which changes the next
image, which changes the next prediction. This is the distribution shift from doc 07.

A low ADE is necessary but **not sufficient**. A network with a 0.1 m average error can
still fail if its errors all lean the same way, or if it has never seen the situation its
own mistakes create. Only the closed-loop exam tells you whether it drives.

## 3. The exam (`run_episode`)

- **New roads, new looks:** simulator seeds start at 1,000,000. Nothing in the exam was in
  the training data.
- **Camera noise on** (training only ever saw it added as augmentation).
- **Maps take turns:** city, suburban, rural, city, ... (or one map with `--map`).
- **Start:** stopped, on the lane centre, at the start of the road.
- **Pass:** drive for 60 simulated seconds (`--seconds`) without leaving the lane, or finish a
  full lap first. (The first version required a full lap, but city and rural loops are now up
  to 1 km, which made an exam take an hour.)
- **Fail:** the rear axle leaves the lane (`|lane error| > lane_width / 2`), i.e.
  half the car is over a line.

The exam uses ground truth for two things only: **scoring** (lane error, lap progress) and
**drawing** the expert's path in blue for comparison. The driver never receives it.

Per episode it reports the result, the distance driven, the mean and max lane error, and the
average speed as a percentage of the limit. Per map and overall, it reports the pass rate,
the mean and worst lane error, the speed as a share of the limit, and the worst amount by
which the car ever exceeded the limit (this should be 0).

## 4. Reading the viewer

- **Green** = FSD-5's predicted path. **Blue** = what the expert would plan right now.
  Both are drawn on the camera image (projected, doc 05) and on the map.
- When green and blue overlap, the network sees the road the way the expert does.
- Watch for green "wobbling" between frames (noisy predictions), green shortening or bending
  wrongly at the far end (the far road is only a few pixels), and the car drifting to one side.

## 5. Results (first run, `runs/sedan_v1`)

### Training curve (`runs/sedan_v1/log.csv`)

| epoch | train loss | val loss | val ADE | val FDE | speed err |
|---|---|---|---|---|---|
| 1 | 0.0865 | 0.0184 | 0.123 m | 0.232 m | 1.49 m/s |
| **2** | 0.0145 | 0.0114 | **0.071 m** | **0.127 m** | 1.22 m/s |
| 3 | 0.0116 | 0.0102 | 0.073 m | 0.138 m | 1.58 m/s |
| 4 | 0.0099 | 0.0093 | 0.084 m | 0.162 m | 1.19 m/s |
| 5 | 0.0081 | 0.0120 | 0.105 m | 0.246 m | 1.39 m/s |
| 6 | 0.0070 | 0.0106 | 0.107 m | 0.245 m | 1.28 m/s |
| 7 | 0.0061 | 0.0144 | 0.149 m | 0.314 m | 1.22 m/s |

(About 3 minutes per epoch on a 16-core CPU. Training was stopped by hand after epoch 7.)

**This is overfitting, and it's a lesson in itself.** Training loss keeps falling, so the
network fits its training frames better and better. But the error on the 12 held-out roads
is lowest at epoch 2 and then *doubles*. The network is learning details of its 112 training
roads (their exact colours and bend sequences) instead of what roads look like in general.

Why it happens so early: 50,000 frames sounds like a lot, but they come from only **112
different roads and looks**, and consecutive frames are nearly identical. The real number of
*different* things to learn from is small, and the network has a million weights to memorize
them with (most of them in the first fully-connected layer, doc 08).

What we did: kept the epoch-2 weights (that's what "save the best validation checkpoint"
is for; it's called **early stopping**) and stopped training.

How to do better next time (Phase 3b):
- **More different episodes, not more frames.** For example, 500 episodes of 100 frames
  instead of 125 of 400. Same disk space, four times the variety.
- **A smaller head.** Shrink 3,201 → 256 by pooling the feature maps first, which removes
  most of the memorizing capacity.
- **Stronger augmentation** (small random shifts and rotations of the image, colour jitter
  per channel).
- **A bigger validation set** (12 episodes gives noisy numbers; see how ADE jumps around).

### The driving exam

```
python scripts/drive_fsd5.py --headless --episodes 20      (epoch-2 weights, runs/sedan_v1/best.pt)

EXAM: 20/20 laps completed, average 100.1% of a lap, mean |lane err| 0.11 m
```

- **20 of 20 laps** on roads and visual styles never seen in training, with camera noise on,
  starting from a stop, using only the camera and speed.
- Mean distance from the lane centre: **0.11 m** (episodes ranged from 0.07 to 0.16 m).
  The worst moment in any episode was **0.60 m**. Failing requires 1.8 m.
- For comparison, the ground-truth expert's worst moment on a clean lap is about 0.3 m
  (doc 06). FSD-5 is a bit sloppier than its teacher, as expected, but nowhere near failing.

![FSD-5 driving](img/fsd5_driving.png)

*FSD-5 driving on an unseen road. Green = the path FSD-5 predicted from the camera.
Blue = the expert's path, drawn only for comparison. They nearly coincide.*

**What this does and doesn't show.** The task is still easy: one empty road, no other cars,
no intersections, flat ground, good weather. Passing it shows the whole pipeline (data →
network → Plan → follower → car) works end to end and generalizes to new roads. It
doesn't show FSD-5 can handle traffic. That's Phase 4.

## 5b. Results, second run (`runs/sedan_v2`): three maps, speed limits, overfitting fixed

What changed (docs 07–09, 11):
- **Data:** 600 episodes × 100 frames on city, suburban and rural maps (v1 had 125 × 400 on one
  kind of road). Same disk space, about 5× more different roads.
- **Network:** 1×1 squeeze before the head, smaller head, dropout 0.3: 552,033 weights (v1: 989,985).
  The speed limit is a new input.
- **Training:** 15% validation, colour-cast augmentation, early stopping (patience 4).

### Training curve

| epoch | 1 | 2 | 5 | 8 | 11 | 13 | 16 | 17 | 18 | **19** | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val ADE (m) | 0.131 | 0.086 | 0.066 | 0.065 | 0.058 | 0.056 | 0.050 | 0.049 | 0.048 | **0.047** | 0.047 |
| val FDE (m) | 0.289 | 0.186 | 0.143 | 0.133 | 0.125 | 0.115 | 0.102 | 0.101 | 0.100 | **0.097** | 0.098 |

(Epochs 3, 4, 6, 7, 9, 10, 12, 14, 15 are left out; they fit the same downward trend with
small bumps. The full log is `runs/sedan_v2/log.csv`. About 3.7 min per epoch, 75 min total.)

**The overfitting is gone.** v1's validation error was best at epoch 2 and then doubled.
v2's kept improving for all 20 epochs, ending **33% lower than v1's best** (0.047 vs 0.071 m)
on a harder task with three kinds of road. The best weights came from epoch 19, so early
stopping never needed to trigger. More different examples and less capacity to memorize
were exactly the right medicine.

### Per map (validation set, epoch 19)

| map | ADE | speed error | speed bias | expert's mean target / mean limit |
|---|---|---|---|---|
| city | 0.057 m | 1.68 m/s | +0.59 m/s (a bit too fast) | 9.1 / 13.6 m/s |
| suburban | 0.049 m | 1.06 m/s | −0.19 m/s | 11.2 / 13.5 m/s |
| rural | 0.034 m | 1.17 m/s | +0.10 m/s | 12.6 / 21.7 m/s |

The **speed** is the hardest part to predict, and the city is the hardest map for it. The
expert starts slowing for a corner up to ~50 m ahead (its braking distance plus lookahead).
From a low camera between tall buildings, a corner that far away is only a few pixels where
the street meets a wall. FSD-5 tends to notice a little later, so it averages 0.6 m/s too
fast in the city. On rural roads the expert is rarely at the limit at all: the generated
loops are curvier than real highways, and it keeps sideways acceleration under 0.3 g.

### The driving exam

```
python scripts/drive_fsd5.py --headless --episodes 12

EXAM city    : 4/4 passed   mean |lane err| 0.09 m   worst 0.49 m   speed 68% of limit   worst over limit 0.00 m/s
EXAM suburban: 4/4 passed   mean |lane err| 0.04 m   worst 0.25 m   speed 70% of limit   worst over limit 0.00 m/s
EXAM rural   : 4/4 passed   mean |lane err| 0.02 m   worst 0.12 m   speed 52% of limit   worst over limit 0.00 m/s
EXAM ALL     : 12/12 passed   mean |lane err| 0.05 m   worst 0.49 m   speed 63% of limit   worst over limit 0.00 m/s
```

- **12/12** drives passed on unseen roads (every suburban drive finished a full lap within the
  60 seconds).
- **Never over the speed limit.**
- Mean lane error **0.05 m**, less than half of v1's 0.11 m, even with city corners in the mix.
  The worst moment (0.49 m) came on a city corner, close to the expert's own worst there (0.42 m,
  doc 06).

### What's still weak
- **Speed anticipation in the city** (above). Possible fixes: a longer view of the road (less
  cropping, higher resolution), or make the expert's speed rule depend only on what is visible.
- **Rural speeds are low** because the expert is cautious on curvy generated roads. That's
  realistic for these roads, but it means FSD-5 has seen little driving at 55 mph.
- The exam is still traffic-free. That's the next phase.

## 6. If it fails: what to do next

| Symptom | Likely cause | Fix |
|---|---|---|
| Drifts slowly to one side, then leaves the lane | Not enough recovery examples, or the errors share a bias | More noise injection; **DAgger** (below) |
| Fails on sharp bends only | Few sharp bends in the data; far waypoints inaccurate | More data; weight the loss towards bends |
| Fails on some looks (dark asphalt, dusk) | Not enough visual variety | Wider domain randomization ranges |
| Weaves left-right | Predictions jitter from frame to frame | Smooth the plan over time; larger lookahead |

**DAgger** (Dataset Aggregation; Ross, Gordon & Bagnell, 2011) is the principled fix for
distribution shift. Let the *network* drive, record the images *it* creates, ask the expert
what it would have done in each of those states (we can, because the simulator has ground
truth), add those frames to the dataset, retrain, and repeat. After a few rounds the network
has been trained on exactly the mistakes it tends to make.
