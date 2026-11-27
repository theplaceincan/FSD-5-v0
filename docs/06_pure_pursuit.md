# 06 — Pure pursuit, the path follower, and the expert

Code: `fsd5/control/path_follower.py` (the follower), `fsd5/expert/expert.py` (the expert).
Tests: `test_pure_pursuit_*`, `test_point_along_path_interpolates`,
`test_expert_completes_lap_in_lane`.

## 0. Two halves: planning and following

```
   GroundTruthExpert.plan(gt)  ─┐                  (Phases 1–2: cheats, reads the true lane)
                                ├─► Plan ─► PathFollower.follow(plan, speed) ─► Controls
   FSD-5 network(images)       ─┘                  (Phase 3+: sees only the camera)
```

- A **`Plan`** (`fsd5/core/types.py`) is 8 waypoints in the vehicle frame (metres) plus a
  target speed. It says *where* and *how fast*, and contains nothing specific to the car.
- The **`PathFollower`** turns any Plan into normalized `Controls` using the `VehicleProfile`.
  It contains pure pursuit (steering) and the speed controller (throttle), described below.
- The **`GroundTruthExpert`** makes Plans from the simulator's true lane geometry and hands
  them to a `PathFollower`.

Because the expert and the network share the follower, the expert's Plans *are* the
training labels (doc 07). If the network learns to produce the same Plans, it drives the
same way.

## 1. The pure pursuit law

**Idea:** pick a goal point on the path a distance `Ld` ahead (the *lookahead*), then steer
along the circular arc that starts at the rear axle, points the way the car is facing, and
passes through the goal.

**Derivation.** Work in the vehicle frame: the rear axle is at (0, 0) and the car points
along +x. An arc that starts at the origin *heading along x* must be part of a circle
whose centre is straight to the side, at (0, R). Its equation is:

```
x² + (y - R)² = R²
x² + y² - 2yR = 0
R = (x² + y²) / (2y) = Ld² / (2y)
```

where `(x, y)` is the goal point and `Ld² = x² + y²`. The curvature is

```
κ = 1/R = 2y / Ld²
```

The bicycle model (doc 02) says a wheel angle δ produces curvature `tan δ / L`, so:

```
δ = atan(L · κ) = atan(2 L y / Ld²)
steer = δ / δ_max     (clipped to [-1, 1])
```

That is `pure_pursuit_steer()`, in four lines of code. You'll often see it written as
`δ = atan(2 L sin α / Ld)` with `α` = the angle to the goal. It is the same thing, because
`y = Ld sin α`.

Sanity checks (tests): a goal straight ahead (`y = 0`) gives zero steering, and a goal on
the left (`y > 0`) gives positive (left) steering.

## 2. Choosing the lookahead distance

```
Ld = Ld_min + k · v       Ld_min = 1.75 wheelbases,  k = 0.25 s
```

**These numbers were tuned with a measurement, not guessed.** The first version used 2.5
wheelbases and 0.35 s. That was fine on smooth loops, but on city street corners (12 m radius)
the expert cut the corner by up to 0.82 m, which put the car over the centre line on left
turns. Driving 700 frames on each map with four settings:

| Ld_min, k | city worst / mean | suburban worst | rural worst | steering jitter (city) |
|---|---|---|---|---|
| 2.5 wb, 0.35 s | 0.82 / 0.20 m | 0.50 m | 0.09 m | 0.0028 |
| 2.0 wb, 0.30 s | 0.55 / 0.12 m | 0.32 m | 0.05 m | 0.0029 |
| **1.75 wb, 0.25 s** | **0.42 / 0.08 m** | **0.23 m** | **0.03 m** | **0.0030** |
| 1.5 wb, 0.25 s | 0.33 / 0.06 m | 0.17 m | 0.03 m | 0.0030 |

(Jitter is the mean change in the steering command per frame.) Shorter lookaheads hug the
lane more tightly and barely add jitter. 1.75 was chosen rather than 1.5 to keep a little
margin against noise in the network's predicted waypoints, which the follower also has to
handle.

- **Ld too small:** the car aims at a point just in front of its nose, overreacts, and
  weaves from side to side (oscillates).
- **Ld too large:** the car aims far ahead and cuts the inside of every bend. The arc to a
  distant goal is straighter than the road.
- **Growing with speed:** at higher speed the same steering error builds up faster, so
  aiming further ahead keeps the car stable.
- **In wheelbases:** this keeps the behaviour the same for the RC car and the sedan.

**Finding the goal on the Plan** (`point_along_path`): treat the plan as a polyline that
starts at the rear axle, `(0,0) → wp₁ → wp₂ → … → wp₈`, and walk `Ld` metres along it:

1. Segment lengths: `seg_k = |p_{k+1} - p_k|`. Cumulative distances: `cum = [0, seg₀, seg₀+seg₁, …]`.
2. `np.searchsorted(cum, Ld)` finds the segment `k` that contains distance `Ld`.
3. Interpolate inside it: `p_k + f·(p_{k+1} - p_k)` with `f = (Ld - cum_k) / seg_k`.
4. If the plan is shorter than `Ld`, use its last point.

The plan's horizon (8 × 0.75 = 6 wheelbases) is longer than the largest lookahead the
follower uses at the expert's speeds, so step 4 rarely happens.

## 3. Speed: slow down before bends (expert only: `GroundTruthExpert.target_speed`)

This part is *planning*, so it lives in the expert, not the follower. It uses the
true road curvature to choose the Plan's `target_speed`. The network will have to learn
to predict this number from the image (a sharp bend ahead means slow down).

When a car follows a curve of curvature κ at speed v, it feels sideways (lateral)
acceleration `a_lat = v² κ`. Capping it at `a_lat_max = 3 m/s²` (≈ 0.3 g, comfortable)
gives a speed limit for the bend:

```
v_bend = sqrt(a_lat_max / |κ|)
```

We need to start braking *before* the bend, so we look ahead over a **preview distance**
of `v²/(2·2 m/s²) + Ld` (the braking distance at a gentle 2 m/s², plus the lookahead).
We take the sharpest curvature in that window, and then

```
v_target = min(speed_limit, v_bend)
```

So the expert drives **at the posted limit** wherever the road allows, and slower only for
bends. (An earlier version used a random "cruise speed" per episode instead of a limit. The
camera can't see a number like that, so the network could only guess it. Its speed error
was about 1.2–1.5 m/s for exactly that reason. A posted limit is an *input*, so the right
speed is now learnable.)

## 4. Speed to throttle (follower: `speed_to_throttle`)

```
a_desired = 2.0 · (v_target - v)  +  drag · v
throttle  = a_desired / max_accel     if a_desired ≥ 0
          = a_desired / max_brake     otherwise
```

- The first term is a **proportional (P) controller**. A gain of 2/s means a 1 m/s error asks
  for 2 m/s² of acceleration.
- The second term is **feed-forward**. We know drag slows the car by `drag · v`, so we
  cancel it directly instead of waiting for an error to build up. Without it, a P controller
  settles slightly below the target speed (steady-state error).
- Dividing by `max_accel` or `max_brake` from the profile turns physical acceleration into a
  normalized command. This is the same pattern as steering: physics in, profile-normalized
  command out.

## 5. How well does it drive?

With the tuned lookahead (section 2), the sedan's worst distance from its lane centre over
700 frames is **0.42 m** in the city (12 m street corners), **0.23 m** on suburban roads and
**0.03 m** on rural roads. The averages are 0.08 m or less. The RC car, on its scaled-down
roads, behaves the same relative to its lane width. The tests require: a full lap within 25%
of a lane width (`test_expert_completes_lap_in_lane`), and 300 frames within 20% on every map
type while never exceeding the speed limit (`test_expert_obeys_limit_and_lane_on_every_map`).

## 6. How the expert makes its waypoints (`GroundTruthExpert.waypoints`)

1. `gt.s` is how far along the road the rear axle is (Frenet s, doc 04).
2. For k = 1..8, `Track.sample(s + k·spacing)` gives the road centre and its left-normal there.
3. Shift right by half a lane: `lane = centre - (lane_width/2)·normal`.
4. Convert to the vehicle frame with `world_to_vehicle` (doc 01).

The spacing is measured along the *road centre*, not the lane centre. On a bend the two
differ by a factor `1 ± (lane_width/2)·κ`, which is under 10% even on the tightest allowed
bend. It's consistent everywhere, so the network learns it just fine.

## 7. What the network will learn from this

Phase 2 (doc 07) records the camera image and the expert's Plan at every frame. In Phase 3
the network learns `image → Plan`. At drive time the `PathFollower` is fed the network's
Plan instead of the expert's. If the network's Plans are good, the car drives like the expert.
