# 02 — Vehicle dynamics: the kinematic bicycle model

Code: `fsd5/sim/dynamics.py`. Tests: `test_straight_line_no_steer`,
`test_turning_circle_radius`, `test_steering_is_rate_limited`.

## 1. The idea

A car has four wheels, but at normal speeds the left and right wheels on each axle do
roughly the same thing. So we merge each pair into one wheel in the middle and get a
**bicycle**: one steerable front wheel and one fixed rear wheel, a distance **L** apart
(the *wheelbase*).

The key assumption (it is what makes this "kinematic"): **tyres roll but never slide
sideways.** Each wheel can only move in the direction it points.

## 2. Deriving the equations (rear-axle reference)

Put the reference point at the centre of the rear axle `(x, y)`, with heading `ψ`
("yaw") and speed `v`.

**Position.** The rear wheel points along the car and cannot slide sideways, so the rear
axle moves straight along the heading:

```
ẋ = v cos ψ
ẏ = v sin ψ
```

(The dot means "rate of change per second".)

**Rotation.** If neither wheel slides, each wheel moves at right angles to the line from
the turning centre to that wheel. So the turning centre lies on the line through the rear
axle (perpendicular to the car) *and* on the line through the front axle (perpendicular to
the front wheel). Where those lines cross is the **instantaneous centre of rotation**.

```
        C  ← turning centre
        ●
        │ ╲
      R │δ  ╲          C is straight out to the side of the rear axle (distance R),
        │     ╲        and on the line perpendicular to the front wheel.
        ●───────●
      rear  L   front  (front wheel turned by δ)
```

Put the rear axle at (0, 0), the front axle at (L, 0) and C at (0, R). The line from C
to the front axle is perpendicular to the front wheel, so the angle it makes at C with
the line from C to the rear axle equals the steering angle δ. In that right triangle:

```
tan δ = L / R      ⇒      R = L / tan δ
```

Moving at speed `v` on a circle of radius `R` means turning at `v / R` radians per second:

```
ψ̇ = v / R = v · tan δ / L
```

That is the whole model:

```
ẋ = v cos ψ      ẏ = v sin ψ      ψ̇ = v tan δ / L      v̇ = a
```

**Check:** the sedan has L = 2.8 m and max δ = 35°, so its tightest circle is
2.8 / tan 35° = 4.0 m (rear-axle radius). Real sedans are about 5 m at the outer
front wheel, so that's in the right range. `test_turning_circle_radius` drives in a circle
and checks that the measured radius matches `L / tan δ` to within 1%.

## 3. The centre-of-gravity version (and a typo in the brainstorm)

The brainstorm text used a reference point at the **centre of gravity** (CG), a
distance `l_r` in front of the rear axle. The CG *does* slide slightly sideways
relative to the heading, by the **slip angle**

```
β = atan( (l_r / L) · tan δ )
```

and the equations become

```
ẋ = v cos(ψ + β)      ẏ = v sin(ψ + β)      ψ̇ = (v / l_r) · sin β
```

⚠️ The brainstorm wrote `ψ̇ = (v / L) sin β`. That is a typo: the denominator must be
`l_r`, not `L`. You can check it: from the definition of β, `tan β = (l_r/L) tan δ`, so
`sin β / l_r = cos β · tan δ / L`, and the yaw rate is `v cos β · tan δ / L`. As the
reference point moves back to the rear axle (`l_r → 0`, `β → 0`) that becomes exactly our
`v tan δ / L`. With `L` in the denominator the car would turn about `L / l_r` times too slowly.

Both versions describe the same motion; they just track a different point on the car.
FSD-5 uses the rear axle because pure pursuit and the camera mounting are simplest there.

## 4. Actuators: making it behave like real hardware

Real cars do not do exactly what you command, and a controller trained on a perfect
car will fail on a real one. Phase 1 models three effects (`BicycleModel._steer_target`,
`_acceleration`, `step`):

1. **Steering servo rate limit.** The wheel angle moves toward the commanded angle at
   no more than `max_steer_rate` (rad/s). Each physics step:
   `δ_new = δ + clip(δ_target - δ, -rate·dt, +rate·dt)`.
2. **Motor and brakes.** `throttle ≥ 0` → `a = throttle · max_accel`. `throttle < 0` →
   `a = throttle · max_brake`, but only while moving (brakes can't push you backward).
3. **Drag.** `a -= drag · v`. This creates a natural top speed and means you need some
   throttle just to hold your speed.

Speed is clipped to `[0, max_speed]`. Reversing is left out of Phase 1.

## 5. Integration: turning rates into motion

A computer can't do continuous time, so we take small steps of `dt = 0.01 s` (100 Hz):

```
δ ← rate-limited move toward target
v ← clip(v + a·dt, 0, v_max)
ψ_new = ψ + v · tan δ / L · dt
ψ_mid = (ψ + ψ_new) / 2
x ← x + v cos(ψ_mid) dt
y ← y + v sin(ψ_mid) dt
```

- Updating `v` and `δ` first and then using the *new* values to move is
  **semi-implicit Euler**. It is more stable than plain Euler at the same cost.
- Using the **midpoint heading** for the position update follows the arc instead of
  cutting the corner straight, which reduces the turning error from first order to second order.

At 100 Hz and car speeds this error is tiny (the turning-circle test passes to 1%), so
RK4 would add complexity for no visible benefit.

## 6. What this model ignores (and when that matters)

- **Tyre slip** at high lateral acceleration (above about 0.5 g the car understeers or drifts). The
  expert keeps lateral acceleration under 3 m/s² ≈ 0.3 g, where the kinematic model holds up well.
  A *dynamic* bicycle model with a tyre model can be added later if we want to train
  emergency manoeuvres.
- **Weight transfer, suspension, motor and battery curves.** For an RC car, motor response and
  battery sag are the biggest sim-to-real gaps. We'll measure them in Phase 5.

## Rebuild-from-scratch checklist

1. `VehicleState(x, y, yaw, v, delta)`.
2. `step(state, controls, dt)`: steering rate limit → acceleration with drag → clip speed →
   yaw update → midpoint position update.
3. Test: no steering moves you in a straight line; constant steering gives radius `L/tan δ`.
