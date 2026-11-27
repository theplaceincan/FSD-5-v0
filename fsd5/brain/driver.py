"""
fsd5/brain/driver.py — FSD-5 itself: camera frames in, Controls out.

Explanation: docs/10_closed_loop.md.

    Observation ─► preprocess (crop, stack last 3 frames) ─► FSD5Net ─► Plan ─► PathFollower ─► Controls

This class imports only from fsd5/core, fsd5/brain and fsd5/control: never
from fsd5/sim. It cannot cheat, and it would run unchanged on a real car.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from fsd5.control.path_follower import PathFollower
from fsd5.core.types import CameraSpec, Controls, Observation, Plan, VehicleProfile

from .model import load_checkpoint
from .preprocess import FRAME_OFFSETS, prepare_frame


class FSD5Driver:
    def __init__(self, checkpoint: str, profile: VehicleProfile):
        self.model, ck = load_checkpoint(checkpoint)
        self.profile = profile
        self.cam = profile.camera
        if CameraSpec(**ck["camera"]) != self.cam:
            # The network learned what the road looks like through ONE camera
            # placement. A different camera means different images.
            raise ValueError(f"checkpoint was trained for camera {ck['camera']}, "
                             f"but this vehicle has {self.cam}")
        self.follower = PathFollower(profile)
        self.history: deque = deque(maxlen=-min(FRAME_OFFSETS) + 1)   # last 5 frames
        self.last_plan: Plan | None = None

    def reset(self) -> None:
        """Forget past frames (call at the start of every drive)."""
        self.history.clear()

    @torch.no_grad()                      # driving never needs gradients: faster, less memory
    def plan(self, obs: Observation) -> Plan:
        self.history.append(prepare_frame(obs.image, self.cam))
        # history[-1] is "now"; offset -k is k frames back. Before enough frames
        # exist, use the oldest one we have (same rule as stack_indices in training).
        frames = [self.history[max(len(self.history) - 1 + off, 0)] for off in FRAME_OFFSETS]
        x = torch.from_numpy(np.concatenate(frames, axis=0)).unsqueeze(0)    # (1, 9, H, W)
        s = torch.tensor([obs.speed], dtype=torch.float32)
        limit = obs.speed_limit if obs.speed_limit is not None else self.profile.max_speed
        lim = torch.tensor([limit], dtype=torch.float32)
        wp, v = self.model.decode(self.model(x, s, lim))
        # The network CHOOSES its speed; this line only enforces the rules around it:
        # never negative, never above the posted limit (a hard safety rule that does
        # not depend on the network having learned it perfectly).
        target = float(np.clip(v[0].item(), 0.0, limit))
        self.last_plan = Plan(waypoints=wp[0].numpy(), target_speed=target)
        return self.last_plan

    def drive(self, obs: Observation) -> Controls:
        return self.follower.follow(self.plan(obs), obs.speed)
