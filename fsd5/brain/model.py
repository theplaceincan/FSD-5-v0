"""
fsd5/brain/model.py — The FSD-5 neural network.

Explanation, layer by layer: docs/08_the_network.md.

    3 stacked frames (9 channels, ~80x160)          speed, speed limit
              │                                       │
       5 convolution blocks                           │
     (see edges -> lane lines -> road shape)          │
              │                                       │
     1x1 conv: 64 -> 32 channels                      │
              │                                       │
          flatten  ──────────────► concat ◄───────────┘
                                     │
                            2 fully-connected layers
                                     │
               8 waypoints (x, y)  +  target speed   (17 numbers)

The network works in NORMALIZED units internally (numbers near 0, spread ~1),
because that is what makes gradient descent behave. The normalization
constants are stored inside the model as "buffers", so they are saved with
the weights and nobody can forget to apply them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int          # 3 frames x RGB = 9
    in_height: int
    in_width: int
    n_waypoints: int = 8
    max_speed: float = 30.0   # m/s, used to scale speeds to ~0..1
    conv_channels: tuple = (24, 36, 48, 64, 64)
    head_channels: int = 32   # 1x1 conv squeezes the features to this many channels before flattening
    hidden: int = 256
    dropout: float = 0.3

    def to_dict(self) -> dict:
        return asdict(self)


def conv_block(c_in: int, c_out: int, kernel: int, stride: int) -> nn.Sequential:
    """
    Convolution -> Batch normalization -> ReLU.
      Conv2d:      slides c_out learnable kernel x kernel filters over the image.
                   padding = kernel // 2 keeps the size the same before striding.
      BatchNorm2d: rescales each channel to mean 0 / std 1 over the batch, then
                   applies a learned scale and shift. Makes training faster and steadier.
      ReLU:        max(0, x). The non-linearity; without it, stacked layers would
                   collapse into one big linear function.
    bias=False because BatchNorm's learned shift does the same job.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class FSD5Net(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.conv_channels
        self.backbone = nn.Sequential(
            conv_block(cfg.in_channels, c[0], 5, 2),   # 1/2 resolution: edges, colour blobs
            conv_block(c[0], c[1], 5, 2),              # 1/4: line segments
            conv_block(c[1], c[2], 5, 2),              # 1/8: lane lines, road edges
            conv_block(c[2], c[3], 3, 1),              # 1/8: combinations of lines
            conv_block(c[3], c[4], 3, 2),              # 1/16: road layout
            # 1x1 convolution: at every location, mix the 64 channels down to 32.
            # Keeps WHERE things are, halves how much is passed on, so the first
            # fully-connected layer (where most weights live) is half the size.
            # Fewer weights = less capacity to memorize training roads (doc 09).
            conv_block(c[4], cfg.head_channels, 1, 1),
        )
        # Work out the flattened size by pushing a dummy image through once.
        with torch.no_grad():
            n_feat = self.backbone(torch.zeros(1, cfg.in_channels, cfg.in_height, cfg.in_width)).numel()
        n_out = cfg.n_waypoints * 2 + 1
        self.head = nn.Sequential(
            nn.Linear(n_feat + 2, cfg.hidden),     # +2 for the speed and speed-limit inputs
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),               # randomly zero some values while training: fights overfitting
            nn.Linear(cfg.hidden, n_out),
        )
        # Normalization constants for the waypoint outputs (set from the training data).
        self.register_buffer("wp_mean", torch.zeros(cfg.n_waypoints, 2))
        self.register_buffer("wp_std", torch.ones(cfg.n_waypoints, 2))

    # ----------------------------------------------------------- forward pass
    def forward(self, frames: torch.Tensor, speed: torch.Tensor,
                speed_limit: torch.Tensor) -> torch.Tensor:
        """
        frames:      (B, 9, H, W), pixel values 0..255 (uint8 or float).
        speed:       (B,) m/s, how fast the car is going.
        speed_limit: (B,) m/s, the posted limit.
        Returns (B, 17) in NORMALIZED units: 16 waypoint numbers, then 1 speed number.
        """
        x = frames.float() / 255.0
        x = (x - 0.5) / 0.25                       # pixels -> roughly -2..+2, centred on 0
        f = self.backbone(x).flatten(1)            # (B, n_feat)
        scalars = torch.stack([speed.float(), speed_limit.float()], dim=1) / self.cfg.max_speed
        return self.head(torch.cat([f, scalars], dim=1))

    # ----------------------------------------------- normalized <-> metres
    def encode_targets(self, waypoints: torch.Tensor, target_speed: torch.Tensor) -> torch.Tensor:
        """Real labels (metres, m/s) -> the normalized 17 numbers the network should output."""
        wp = (waypoints - self.wp_mean) / self.wp_std
        return torch.cat([wp.flatten(1), (target_speed / self.cfg.max_speed).unsqueeze(1)], dim=1)

    def decode(self, out: torch.Tensor):
        """Network output -> (waypoints (B, n, 2) metres, target_speed (B,) m/s)."""
        n = self.cfg.n_waypoints
        wp = out[:, : 2 * n].reshape(-1, n, 2) * self.wp_std + self.wp_mean
        v = out[:, 2 * n] * self.cfg.max_speed
        return wp, v


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: str, model: FSD5Net, extra: dict) -> None:
    """Weights + config + anything else (profile, training info) in one file."""
    torch.save({"model_config": model.cfg.to_dict(), "state_dict": model.state_dict(),
                **extra}, path)


def load_checkpoint(path: str) -> tuple[FSD5Net, dict]:
    """
    weights_only=True: only load tensors and plain Python data, never run code
    stored in the file (a .pt file can otherwise contain arbitrary code).
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ck["model_config"])
    cfg["conv_channels"] = tuple(cfg["conv_channels"])
    model = FSD5Net(ModelConfig(**cfg))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
