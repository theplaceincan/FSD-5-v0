"""
fsd5/sim/sim_vehicle.py — The simulator, wrapped up as a `Vehicle`.

This glues together: a World (road, painted ground, 3D objects, speed limit;
see fsd5/sim/maps.py), the BicycleModel physics and the CameraRenderer, and
exposes them through the same `reset()` / `act()` interface a real RC car
will have (fsd5/core/vehicle.py).

TIMING. Two clocks run at different speeds, just like a real car:
  physics_hz (100 Hz): how often we integrate the equations of motion.
  control_hz (20 Hz):  how often the camera takes a picture and the driver
                       gets to choose new controls.
  So one call to act() = physics_hz / control_hz = 5 physics steps.

PRIVILEGED INFORMATION. The simulator knows things no real car knows: the
exact track geometry and the car's exact position. `ground_truth()` exposes
them for the *expert* driver and for labelling training data. The FSD-5
network must NEVER read it; it only gets the Observation from act().
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fsd5.core.types import Controls, Observation, VehicleProfile
from fsd5.core.vehicle import Vehicle

from .dynamics import BicycleModel, VehicleState
from .maps import MAP_NAMES, THEMES, World, build_world
from .renderer import CameraRenderer, RenderStyle
from .road_texture import RoadTexture
from .track import Track

FULL_SIZE_WIDTH = 1.85   # metres; the road is designed for cars this wide
FULL_SIZE_TOP_SPEED = 30.0   # m/s; speed limits are written for cars this fast


@dataclass
class GroundTruth:
    """Simulator-only facts. Used by the expert and the data logger, never by FSD-5."""
    state: VehicleState
    track: Track
    track_index: int      # index of nearest centreline point
    s: float              # Frenet arc length along the road (metres)
    d: float              # Frenet sideways offset from road centre (+ = left)
    off_road: bool        # True if the car's centre left the asphalt
    speed_limit: float    # m/s, posted limit (also given to FSD-5 in the Observation)


class SimVehicle(Vehicle):
    def __init__(self, profile: VehicleProfile, seed: int = 0,
                 physics_hz: int = 100, control_hz: int = 20,
                 randomize_style: bool = True, supersample: int = 2, sensor_noise: bool = True,
                 map_name: str | None = None):
        """
        map_name: "city", "suburban" or "rural" for every episode, or None to pick
        one at random each time a new world is built.
        sensor_noise: add per-frame camera grain to images. The dataset generator
        turns this OFF and stores the episode's noise level instead, so the
        trainer can add fresh noise every time it sees an image (doc 07).
        """
        self.profile = profile
        self.rng = np.random.default_rng(seed)
        self.physics_dt = 1.0 / physics_hz
        self.substeps = physics_hz // control_hz
        self.control_dt = self.substeps * self.physics_dt
        self.randomize_style = randomize_style
        self.sensor_noise = sensor_noise

        # The world is built for full-size cars; shrink it to match this vehicle.
        self.scale = profile.width / FULL_SIZE_WIDTH
        # Speed limits are written for full-size cars; scale them by relative top speed.
        self.speed_scale = profile.max_speed / FULL_SIZE_TOP_SPEED
        self.map_name = map_name
        self.model = BicycleModel(profile)
        self.renderer = CameraRenderer(profile.camera, supersample=supersample)

        self.world: World | None = None
        self.track: Track | None = None          # shortcuts to world.track / world.texture
        self.texture: RoadTexture | None = None
        self.style = RenderStyle.default()
        self.state = VehicleState()
        self.time = 0.0
        self._idx = 0

    # ----------------------------------------------------------- Vehicle API
    def reset(self, new_track: bool = True, start_index: int = 0, lateral_offset: float = 0.0,
              yaw_offset: float = 0.0, speed: float = 0.0, map_name: str | None = None) -> Observation:
        """
        new_track=True: build a fresh random world and visual style (new "episode").
        map_name: overrides the constructor's choice for this world.

        Starting pose (defaults = start of the right lane, aligned, stopped):
          start_index:    which centreline point to start at (any int; wraps around).
          lateral_offset: metres LEFT of the right-lane centre (negative = right).
          yaw_offset:     radians relative to the road direction (+ = pointing left).
          speed:          initial speed, m/s.
        Random starts let the dataset include cars that begin off-centre or crooked.
        """
        if new_track or self.world is None:
            name = map_name or self.map_name or MAP_NAMES[int(self.rng.integers(len(MAP_NAMES)))]
            self.world = build_world(THEMES[name], self.rng, self.scale, self.speed_scale,
                                     self.profile.max_speed)
            self.track, self.texture = self.world.track, self.world.texture
            self.style = (RenderStyle.random(self.rng, self.scale) if self.randomize_style
                          else RenderStyle.default())
        i = start_index % self.track.n
        p = self.track.lane_center("right")[i] + lateral_offset * self.track.normal[i]
        self.state = VehicleState(x=p[0], y=p[1], yaw=self.track.heading[i] + yaw_offset,
                                  v=min(speed, self.profile.max_speed))
        self.time = 0.0
        self._idx = i
        return self._observe()

    def act(self, controls: Controls) -> Observation:
        for _ in range(self.substeps):
            self.state = self.model.step(self.state, controls, self.physics_dt)
        self.time += self.control_dt
        return self._observe()

    # ------------------------------------------------------------- helpers
    def _observe(self) -> Observation:
        s = self.state
        img = self.renderer.render(self.texture, self.style, s.x, s.y, s.yaw,
                                   rng=self.rng if self.sensor_noise else None,
                                   scene=self.world.scene)
        return Observation(image=img, speed=s.v, timestamp=self.time,
                           steer_actual=s.delta / self.profile.max_steer,
                           speed_limit=self.world.speed_limit)

    def ground_truth(self) -> GroundTruth:
        s = self.state
        sx, d, i = self.track.frenet((s.x, s.y), hint=self._idx)
        self._idx = i
        return GroundTruth(state=s.copy(), track=self.track, track_index=i, s=sx, d=d,
                           off_road=abs(d) > self.track.road.half_width,
                           speed_limit=self.world.speed_limit)
