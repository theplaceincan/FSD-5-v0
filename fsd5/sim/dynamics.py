"""
fsd5/sim/dynamics.py — How the simulated car moves (kinematic bicycle model).

Full derivation, with pictures-in-words: docs/02_vehicle_dynamics.md.

Summary:
  A car with 4 wheels is approximated by a "bicycle": one front wheel (which
  steers) and one rear wheel (which does not), separated by the wheelbase L.
  If the tyres do not slide sideways, the car must rotate around a point
  where the lines through both axles meet. That gives, for the REAR AXLE:

      dx/dt   = v * cos(yaw)
      dy/dt   = v * sin(yaw)
      dyaw/dt = v * tan(delta) / L
      dv/dt   = a

  where delta is the front-wheel steering angle and a is the acceleration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fsd5.core.types import Controls, VehicleProfile


@dataclass
class VehicleState:
    """
    The complete physical state of the simulated car.

    x, y:   world position of the CENTRE OF THE REAR AXLE, metres.
    yaw:    heading, radians, counter-clockwise from the world +x axis.
    v:      forward speed, m/s (we do not simulate reversing in Phase 1).
    delta:  current front-wheel angle, radians (+ = turned left).
    """
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    delta: float = 0.0

    def copy(self) -> "VehicleState":
        return VehicleState(self.x, self.y, self.yaw, self.v, self.delta)


class BicycleModel:
    """
    Advances a VehicleState forward in time given Controls.

    Two parts:
      1. ACTUATORS: turn the normalized Controls into a physical wheel angle
         and acceleration, respecting the limits in VehicleProfile.
      2. KINEMATICS: integrate the bicycle equations by one small time step.
    """

    def __init__(self, profile: VehicleProfile):
        self.p = profile

    # -- Part 1: actuators ---------------------------------------------------
    def _steer_target(self, c: Controls) -> float:
        """Commanded wheel angle in radians: steer (-1..1) * max wheel angle."""
        return c.steer * self.p.max_steer

    def _acceleration(self, c: Controls, v: float) -> float:
        """
        Longitudinal acceleration (m/s^2).

        throttle >= 0: motor pushes with throttle * max_accel.
        throttle <  0: brakes pull with |throttle| * max_brake, but only if
                       we are moving (brakes cannot push you backwards).
        Always:        drag slows you down proportionally to speed.
        """
        if c.throttle >= 0.0:
            a = c.throttle * self.p.max_accel
        else:
            a = c.throttle * self.p.max_brake if v > 0.0 else 0.0
        a -= self.p.drag * v
        return a

    # -- Part 2: kinematics --------------------------------------------------
    def step(self, s: VehicleState, c: Controls, dt: float) -> VehicleState:
        """
        Return the state dt seconds later.

        Integration method: semi-implicit (symplectic) Euler.
          - first update speed and steering,
          - then use the NEW speed/steering to move the car.
        With dt = 0.01 s (100 Hz) the error is tiny for a car; see the docs
        for why we do not need anything fancier (like RK4) yet.
        """
        c = c.clipped()
        n = s.copy()

        # Steering servo: move towards the target at most max_steer_rate*dt per step.
        target = self._steer_target(c)
        max_change = self.p.max_steer_rate * dt
        n.delta = s.delta + float(np.clip(target - s.delta, -max_change, max_change))

        # Speed: integrate acceleration, then clamp to [0, max_speed].
        n.v = s.v + self._acceleration(c, s.v) * dt
        n.v = float(np.clip(n.v, 0.0, self.p.max_speed))

        # Bicycle kinematics (rear-axle reference point).
        n.yaw = s.yaw + n.v * math.tan(n.delta) / self.p.wheelbase * dt
        # Use the average of old and new yaw for position: a cheap accuracy
        # boost on curves (midpoint rule) at zero extra cost.
        yaw_mid = 0.5 * (s.yaw + n.yaw)
        n.x = s.x + n.v * math.cos(yaw_mid) * dt
        n.y = s.y + n.v * math.sin(yaw_mid) * dt
        return n
