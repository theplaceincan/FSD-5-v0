"""
fsd5/brain/preprocess.py — Turn camera images into network input. Used by BOTH
training (fsd5/learn/) and driving (fsd5/brain/driver.py).

Explanation: docs/08_the_network.md, section "Input".

Why one shared file: the most common silent bug in deployed ML is
"training/serving skew": the model was trained on images prepared one way
and is then fed images prepared slightly differently (other crop, other
frame order). It still outputs numbers, just bad ones. Keeping the
preparation in one place makes that impossible.
"""

from __future__ import annotations

import math

import numpy as np

from fsd5.core.types import CameraSpec

# Which past frames the network sees, relative to "now" (0), in control steps.
# At 20 Hz: 0.2 s ago, 0.1 s ago, now. Two differences between them let the
# network sense motion (how the road is sliding past = speed and turning).
FRAME_OFFSETS = (-4, -2, 0)

# Rows kept above the horizon. The flat sky carries no information, but a few
# rows above the horizon still show distant road (and, in Phase 4, other cars).
ROWS_ABOVE_HORIZON = 8


def crop_top(cam: CameraSpec) -> int:
    """
    First image row to keep. The horizon is where rays are level (doc 05):
        v_horizon = cy - fy * tan(pitch)
    Everything above it (smaller v) is sky in a flat world.
    """
    v_horizon = cam.cy - cam.fy * math.tan(math.radians(cam.pitch_deg))
    return max(0, int(math.floor(v_horizon)) - ROWS_ABOVE_HORIZON)


def input_shape(cam: CameraSpec) -> tuple[int, int, int]:
    """(channels, height, width) of the network input for this camera."""
    return 3 * len(FRAME_OFFSETS), cam.height - crop_top(cam), cam.width


def prepare_frame(image: np.ndarray, cam: CameraSpec) -> np.ndarray:
    """
    One RGB image (H, W, 3) uint8  ->  cropped, channels-first (3, H', W') uint8.

    Channels-first ("CHW") is the layout PyTorch convolutions expect: all the red
    values, then all the green, then all the blue.
    """
    return np.ascontiguousarray(image[crop_top(cam):].transpose(2, 0, 1))


def stack_indices(t: int, first: int) -> list[int]:
    """
    Frame indices to stack for time t, inside an episode that starts at index `first`.
    Before enough history exists (the first 4 frames), reuse the oldest available
    frame: the network then sees "no motion yet", which is what a just-started car sees.
    """
    return [max(t + off, first) for off in FRAME_OFFSETS]
