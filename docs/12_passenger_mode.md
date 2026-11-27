# 12 — Passenger mode: riding along

Code: `fsd5/viz/passenger.py`, `scripts/ride.py`.

```
python scripts/ride.py                     # FSD-5 drives (runs/sedan_v2/best.pt), you ride
python scripts/ride.py --map city
python scripts/ride.py --expert            # ride with the cheating expert instead
```

| key | does |
|---|---|
| `1` `2` `3` `4` / `Tab` | passenger seat / chase cam / drone / FSD-5's eyes |
| `M` | next map type (city → suburban → rural) |
| `N` | new road, same map type |
| `Space` | pause |
| `Esc` | quit |

![passenger seat, rural](img/ride_passenger.png)

## 1. The idea: same world, different eyes

FSD-5 sees the world through a 160×120 camera on the hood. That's all it needs, but it's
not what a person would see. Passenger mode renders the **same world** again with the same
renderer, just from other places and at a higher resolution (480×270, shown at 960×540).
The only thing that changes is the `CameraSpec`:

| view | where the eye is (vehicle frame, sedan) | field of view | pitch |
|---|---|---|---|
| passenger seat | 1.1 m ahead of the rear axle, 0.38 m right, 1.15 m up | 80° | 4° down |
| chase cam | 7.5 m behind, 3.3 m up | 70° | 13° down |
| drone | 30 m behind, 70 m up (above the 45 m buildings) | 60° | 62° down |
| FSD-5's eyes | the AI camera itself | 90° | 8° down |

A negative `mount_x` puts the eye behind the car. Nothing in the camera math cares,
because it's just a point and a direction (doc 05). For an RC car, every position is
multiplied by the world scale, so the eyes shrink with the car.

**Our own car in the picture.** The AI camera doesn't see its own car (it's mounted on the
hood, looking forward). The chase and drone views add the car to the scene for that one
render: `scene.with_boxes(car_boxes(...))` at the car's current pose. These are the same
`car_boxes` that Phase 4 will use for traffic.

## 2. The dashboard (passenger view only)

Drawn with pygame on top of the rendered image:
- **Speedometer** in mph. For an RC car it shows the full-size-equivalent speed
  (speed ÷ speed scale), so "30" means "like 30 mph in a real car".
- **Speed-limit sign** with the posted limit, which is the same number FSD-5 receives.
- **Steering wheel**, turned by the *actual* wheel angle (`steer_actual`), × 270°. Because the
  servo is rate-limited, you can see the wheel lag slightly behind FSD-5's commands.
- **"FSD-5 ENGAGED"** badge (or "EXPERT (cheating)").
- **Inset:** FSD-5's own camera image with its predicted path in green, so you can see
  what it sees and what it plans while you watch the road.
- **Mini-map** (every view): heading-up. Road points are converted into the vehicle frame
  (doc 01) and drawn with forward = up, so the map turns with the car the way a car's
  navigation display does.

## 3. Timing

The car's control loop is 20 Hz (doc 03). Each frame, passenger mode:
1. lets the driver choose controls (FSD-5 runs its network on the 160×120 image);
2. renders the chosen human view (about 130,000 rays, plus objects);
3. advances the simulation by one control step (`sim.act`).

If all that takes under 50 ms, the loop waits the remainder, so the world moves in **real
time**. If it takes longer (big city views can), the world simply moves slower, like slow
motion. Driving is never affected, because simulated time only advances in `sim.act`. The
info line shows the measured real-time factor.

## 4. Passenger mode never affects driving

The views only *read* the simulator's state. FSD-5's input is the same `Observation` as in
the exam (doc 10), and its controls go through the same `sim.act`. Riding along is
watching, not helping.

![chase cam, suburban](img/ride_chase.png)

![drone, city](img/ride_drone.png)
