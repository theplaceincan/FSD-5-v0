"""
fsd5/core/types.py — The data that flows between FSD-5 and *any* vehicle.

This file is the "contract" of the whole project. Everything that the FSD-5
brain is allowed to know about a vehicle, and everything it is allowed to say
to a vehicle, is defined here. If a field is not in these classes, the brain
cannot use it. That restriction is what makes FSD-5 interchangeable between the
simulator and a real RC car: both just have to produce `Observation`s and
accept `Controls`.

Read docs/00_architecture.md for the full explanation of *why* it is built this
way. Read docs/01_coordinate_frames.md for the axis conventions used below.
"""

from __future__ import annotations   # lets us write type hints like `-> Controls` before Controls exists

import math
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Controls: what the brain SENDS to a vehicle.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)          # frozen=True: once made, it cannot be modified (prevents accidental edits)
class Controls:
    """
    Normalized actuator commands. Every vehicle, real or simulated, receives
    exactly these two numbers.

    steer:    -1.0 .. +1.0   (+1 = full LEFT, -1 = full RIGHT, 0 = straight)
              "Left is positive" matches the math convention that angles grow
              counter-clockwise (see docs/01_coordinate_frames.md).
    throttle: -1.0 .. +1.0   (+1 = full power, 0 = coast, negative = brake)

    Why normalized and not "degrees" and "m/s^2"? Because a real RC car's
    servo does not know degrees. It only knows "PWM pulse width", which we
    map from -1..+1. The VehicleProfile tells us what -1..+1 *means* in
    physical units for a particular car.
    """
    steer: float = 0.0
    throttle: float = 0.0

    def clipped(self) -> "Controls":
        """Return a copy with both values forced into [-1, 1]."""
        return Controls(
            steer=float(np.clip(self.steer, -1.0, 1.0)),
            throttle=float(np.clip(self.throttle, -1.0, 1.0)),
        )


# ---------------------------------------------------------------------------
# CameraSpec: how a camera is built and where it is bolted onto the car.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraSpec:
    """
    A pinhole camera model (docs/05_camera_and_rendering.md derives it).

    width, height:   image size in pixels.
    hfov_deg:        horizontal field of view in degrees (how wide it sees).
    mount_x:         metres FORWARD of the rear axle where the lens sits.
    mount_y:         metres LEFT of the car's centre line (0 = centred).
    mount_z:         metres ABOVE the ground.
    pitch_deg:       how far the camera is tilted DOWN (positive = looking down).

    For a real RC car you measure these with a ruler and a protractor, and
    you get the exact fx/fy/cx/cy by camera calibration (a later phase). The
    simulator uses the same numbers so the brain sees the same geometry.
    """
    width: int = 160
    height: int = 120
    hfov_deg: float = 90.0
    mount_x: float = 1.6
    mount_y: float = 0.0
    mount_z: float = 1.3
    pitch_deg: float = 8.0

    # --- Intrinsics: derived values, computed from the fields above. ---
    @property
    def fx(self) -> float:
        """
        Focal length in PIXELS along x.
        A pixel at the right edge (u = width) is width/2 pixels from centre
        and sits at angle hfov/2. tan(hfov/2) = (width/2) / fx  =>  fx = (width/2) / tan(hfov/2).
        """
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def fy(self) -> float:
        """Square pixels: same focal length vertically."""
        return self.fx

    @property
    def cx(self) -> float:
        """Principal point (where the optical axis hits the image), x in pixels."""
        return self.width / 2.0

    @property
    def cy(self) -> float:
        """Principal point, y in pixels."""
        return self.height / 2.0

    def K(self) -> np.ndarray:
        """The 3x3 intrinsic matrix. Maps a camera-frame direction to a pixel."""
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# VehicleProfile: the physical description of one particular car.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VehicleProfile:
    """
    Everything that is DIFFERENT between an RC car and a real car lives here.
    The brain's neural network predicts a path in METRES; the controller uses
    this profile to convert that path into normalized Controls for this car.

    name:            human-readable label.
    wheelbase:       L, metres between front and rear axle (bicycle model).
    width, length:   body size in metres (used for drawing and collisions).
    rear_overhang:   metres the body extends BEHIND the rear axle.
    max_steer_deg:   wheel angle when steer = +/-1.
    max_steer_rate_deg: how fast the steering servo can turn (deg/s). Real
                     servos are not instant; ignoring this is a classic way
                     to get a controller that works in sim and fails IRL.
    max_accel:       m/s^2 at throttle = +1.
    max_brake:       m/s^2 of deceleration at throttle = -1.
    max_speed:       m/s, top speed (the motor cannot go faster).
    drag:            1/s, linear drag coefficient: decel = drag * v.
    camera:          the CameraSpec for the main forward camera.
    """
    name: str
    wheelbase: float
    width: float
    length: float
    rear_overhang: float
    max_steer_deg: float
    max_steer_rate_deg: float
    max_accel: float
    max_brake: float
    max_speed: float
    drag: float
    camera: CameraSpec = field(default_factory=CameraSpec)

    @property
    def max_steer(self) -> float:
        """Max wheel angle in radians (all math uses radians)."""
        return math.radians(self.max_steer_deg)

    @property
    def max_steer_rate(self) -> float:
        return math.radians(self.max_steer_rate_deg)


# Two ready-made profiles. Same brain, two very different bodies.
FULL_SIZE_SEDAN = VehicleProfile(
    name="full_size_sedan",
    wheelbase=2.8, width=1.85, length=4.7, rear_overhang=1.0,
    max_steer_deg=35.0, max_steer_rate_deg=180.0,
    max_accel=3.0, max_brake=7.0, max_speed=30.0, drag=0.05,   # 30 m/s = 67 mph
    camera=CameraSpec(mount_x=1.6, mount_y=0.0, mount_z=1.3, pitch_deg=8.0),
)

RC_1_10 = VehicleProfile(          # a typical 1/10-scale RC car
    name="rc_1_10",
    wheelbase=0.26, width=0.19, length=0.40, rear_overhang=0.07,
    max_steer_deg=25.0, max_steer_rate_deg=400.0,
    max_accel=3.0, max_brake=5.0, max_speed=3.0, drag=0.3,
    camera=CameraSpec(mount_x=0.20, mount_y=0.0, mount_z=0.15, pitch_deg=15.0),
)

PROFILES = {p.name: p for p in (FULL_SIZE_SEDAN, RC_1_10)}


# ---------------------------------------------------------------------------
# Observation: what a vehicle SENDS BACK to the brain.
# ---------------------------------------------------------------------------
@dataclass
class Observation:
    """
    The ONLY things FSD-5 gets to see. A real RC car can produce every field
    here: a camera image, a speed (from a wheel encoder or motor RPM), and a
    clock. Nothing simulator-only (like "where the road is") is allowed.

    image:     uint8 array of shape (H, W, 3), RGB, values 0..255.
    speed:     m/s, forward speed of the car.
    timestamp: seconds since reset.
    steer_actual: the wheel angle the car is ACTUALLY at, normalized -1..1.
               (Differs from the command because the servo is rate-limited.)
               Real cars can report this from a steering-angle sensor or by
               modelling the servo; if unknown, use the last command.
    speed_limit: m/s, the legal limit for the road the car is on. FSD-5 decides
               its own speed but never above this. In the simulator each map posts
               a limit; on a real car it would come from map data or from you
               (e.g. "this RC track is 2 m/s"). None = no limit given, in which case
               the driver treats the car's top speed as the limit.
    """
    image: np.ndarray
    speed: float
    timestamp: float
    steer_actual: float = 0.0
    speed_limit: float | None = None


# ---------------------------------------------------------------------------
# Plan: what the brain DECIDES (before it becomes Controls).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlanSpec:
    """
    The SHAPE of a plan: how many waypoints, and how far apart along the road.

    n_waypoints:  number of future (x, y) points.
    spacing:      metres between consecutive waypoints, measured along the road.

    Waypoint k (k = 1..n) is the lane centre k*spacing metres further down the
    road than the car. Spacing is tied to the wheelbase so that an RC car and
    a sedan get "the same shape" of plan relative to their size.
    """
    n_waypoints: int
    spacing: float

    @staticmethod
    def for_profile(profile: VehicleProfile, n_waypoints: int = 8,
                    spacing_in_wheelbases: float = 0.75) -> "PlanSpec":
        return PlanSpec(n_waypoints, spacing_in_wheelbases * profile.wheelbase)

    @property
    def horizon(self) -> float:
        """How far ahead (metres along the road) the last waypoint is."""
        return self.n_waypoints * self.spacing


@dataclass
class Plan:
    """
    Where to drive next, and how fast. This is what the FSD-5 network will
    output (Phase 3) and what the ground-truth expert outputs (Phase 1-2).

    waypoints:    float array (n, 2): future lane-centre points in the VEHICLE
                  frame (x forward, y left, metres, origin at the rear axle).
    target_speed: m/s the car should be going right now.

    A PathFollower (fsd5/control/path_follower.py) turns a Plan into Controls
    using the VehicleProfile, so the Plan itself is vehicle-independent.
    """
    waypoints: np.ndarray
    target_speed: float
