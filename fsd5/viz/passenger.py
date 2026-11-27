"""
fsd5/viz/passenger.py — Ride along in an FSD-5 car: the "outsider's world".

Explanation: docs/12_passenger_mode.md.

FSD-5 drives from its own low-resolution camera. This module renders the SAME
world again, at higher resolution, from places a human would look from:

    1  passenger seat   right front seat, eye height, with a dashboard overlay
    2  chase cam        behind and above the car (the car itself is drawn)
    3  drone            high overhead, following the car
    4  FSD-5's eyes     exactly what the network sees, enlarged, with its plan

All views use the same from-scratch ray-casting renderer as the AI camera
(fsd5/sim/renderer.py). Only the CameraSpec (where the "eye" is and how wide
it sees) differs. Nothing here can influence the driving: it only draws.
"""

from __future__ import annotations

import math

import numpy as np
import pygame

from fsd5.core.geometry import world_to_vehicle
from fsd5.core.projection import project_vehicle_points
from fsd5.core.types import CameraSpec, Controls, Observation, Plan, VehicleProfile
from fsd5.sim.objects import Scene, car_boxes
from fsd5.sim.renderer import CameraRenderer
from fsd5.sim.sim_vehicle import SimVehicle

MPH = 0.44704
VIEW_W, VIEW_H = 480, 270          # rendered resolution of the human views (16:9)
WINDOW_SCALE = 2                   # shown at 960 x 540

# Where each human "eye" sits, in the vehicle frame (x forward from the rear axle,
# y left, z up), for a full-size sedan. Scaled by vehicle size for other cars.
VIEW_SPECS = {
    "passenger": dict(hfov_deg=80.0, mount_x=1.1, mount_y=-0.38, mount_z=1.15, pitch_deg=4.0),
    "chase":     dict(hfov_deg=70.0, mount_x=-7.5, mount_y=0.0, mount_z=3.3, pitch_deg=13.0),
    "drone":     dict(hfov_deg=60.0, mount_x=-30.0, mount_y=0.0, mount_z=70.0, pitch_deg=62.0),  # above the tallest buildings (45 m)
}
VIEW_NAMES = ["passenger", "chase", "drone", "fsd"]


class PassengerView:
    def __init__(self, sim: SimVehicle):
        pygame.init()
        self.sim = sim
        self.screen = pygame.display.set_mode((VIEW_W * WINDOW_SCALE, VIEW_H * WINDOW_SCALE))
        pygame.display.set_caption("FSD-5  ·  passenger mode")
        self.font = pygame.font.SysFont("consolas", 18)
        self.big = pygame.font.SysFont("consolas", 46, bold=True)
        self.small = pygame.font.SysFont("arial", 13, bold=True)
        k = sim.scale                                   # 1.0 sedan, ~0.1 RC
        self.renderers = {
            name: CameraRenderer(CameraSpec(width=VIEW_W, height=VIEW_H, hfov_deg=v["hfov_deg"],
                                            mount_x=v["mount_x"] * k, mount_y=v["mount_y"] * k,
                                            mount_z=v["mount_z"] * k, pitch_deg=v["pitch_deg"]),
                                 supersample=1)
            for name, v in VIEW_SPECS.items()
        }
        self.view = "passenger"

    # ----------------------------------------------------------------- frame
    def draw(self, obs: Observation, plan: Plan | None, controls: Controls,
             driver_name: str, info: list[str]) -> None:
        sim, s = self.sim, self.sim.state
        W, H = self.screen.get_size()
        if self.view == "fsd":
            img = obs.image                              # what the network sees (160 x 120)
            self._blit(img, (W, H))
            if plan is not None:
                self._draw_plan(plan, sim.profile.camera, W / img.shape[1], H / img.shape[0])
        else:
            scene = sim.world.scene
            if self.view != "passenger":                  # outside views: draw our own car too
                p = sim.profile
                scene = scene.with_boxes(car_boxes(p.length, p.width, p.rear_overhang,
                                                   s.x, s.y, s.yaw, colour=(220, 225, 230)))
            img = self.renderers[self.view].render(sim.texture, sim.style, s.x, s.y, s.yaw,
                                                   scene=scene)
            self._blit(img, (W, H))
            if self.view == "passenger":
                self._dashboard(obs, plan, controls, driver_name)
        self._minimap(W - 190, 10, 180)
        self._text(info + [f"view: {self.view}   [1-4 / Tab] views  [M] map  [N] new road  "
                           f"[Space] pause  [Esc] quit"], 10, 10)
        pygame.display.flip()

    # ---------------------------------------------------------------- pieces
    def _blit(self, img: np.ndarray, size) -> None:
        surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        self.screen.blit(pygame.transform.smoothscale(surf, size), (0, 0))

    def _text(self, lines, x, y) -> None:
        for k, line in enumerate(lines):
            self.screen.blit(self.font.render(line, True, (255, 255, 255), (0, 0, 0)), (x, y + 22 * k))

    def _draw_plan(self, plan: Plan, cam: CameraSpec, sx: float, sy: float, off=(0, 0)) -> None:
        """Project FSD-5's waypoints onto its own camera image (doc 05) and draw them."""
        uv, vis = project_vehicle_points(cam, plan.waypoints)
        pts = [(off[0] + u * sx, off[1] + v * sy) for (u, v), ok in zip(uv, vis) if ok]
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, (40, 230, 90), False, pts, 3)
        for p in pts:
            pygame.draw.circle(self.screen, (40, 230, 90), p, 4)

    def _dashboard(self, obs: Observation, plan: Plan | None, controls: Controls,
                   driver_name: str) -> None:
        """A simple dashboard: speed, limit sign, steering wheel, FSD status, and what FSD-5 sees."""
        W, H = self.screen.get_size()
        top = int(H * 0.74)
        # Dashboard body and the right-hand windscreen pillar (we sit on the right).
        pygame.draw.polygon(self.screen, (28, 30, 34), [(0, top + 25), (W * 0.35, top), (W, top - 10),
                                                        (W, H), (0, H)])
        pygame.draw.polygon(self.screen, (22, 23, 26), [(W - 40, 0), (W, 0), (W, top - 10), (W - 95, top)])

        # Steering wheel (the DRIVER's side is on the left, as in a US car), turned by the actual wheel angle.
        cx, cy, r = int(W * 0.17), int(H * 0.98), int(H * 0.2)
        pygame.draw.circle(self.screen, (15, 15, 17), (cx, cy), r, 14)
        ang = -obs.steer_actual * math.radians(270)      # +steer = left = wheel turns anticlockwise on screen
        for a in (ang, ang + 2 * math.pi / 3, ang + 4 * math.pi / 3):
            pygame.draw.line(self.screen, (15, 15, 17), (cx, cy),
                             (cx + r * math.sin(a), cy - r * math.cos(a)), 10)

        # Speed (mph) and the posted limit sign.
        mph = obs.speed / MPH / max(self.sim.speed_scale, 1e-6)     # show full-size-equivalent mph
        sx = int(W * 0.47)
        self.screen.blit(self.big.render(f"{mph:3.0f}", True, (235, 240, 255)), (sx, top + 22))
        self.screen.blit(self.font.render("mph", True, (160, 170, 190)), (sx + 85, top + 44))
        if obs.speed_limit is not None:
            lim = obs.speed_limit / MPH / max(self.sim.speed_scale, 1e-6)
            sign = pygame.Rect(sx + 140, top + 14, 54, 66)
            pygame.draw.rect(self.screen, (245, 245, 245), sign, border_radius=6)
            pygame.draw.rect(self.screen, (10, 10, 10), sign, 2, border_radius=6)
            for k, t in enumerate(("SPEED", "LIMIT")):
                lbl = self.small.render(t, True, (10, 10, 10))
                self.screen.blit(lbl, (sign.centerx - lbl.get_width() // 2, sign.y + 4 + 13 * k))
            num = self.font.render(f"{lim:.0f}", True, (10, 10, 10))
            self.screen.blit(num, (sign.centerx - num.get_width() // 2, sign.y + 34))

        # Who is driving.
        colour = (40, 220, 90) if driver_name.startswith("FSD") else (240, 180, 40)
        badge = self.font.render(f"● {driver_name} ENGAGED", True, colour)
        self.screen.blit(badge, (int(W * 0.33), H - 30))

        # Inset: what FSD-5's camera sees right now, with its planned path.
        img = obs.image
        k = 1.2
        iw, ih = img.shape[1] * k, img.shape[0] * k
        ix, iy = W - iw - 12, H - ih - 8
        surf = pygame.transform.scale(pygame.surfarray.make_surface(img.swapaxes(0, 1)), (int(iw), int(ih)))
        self.screen.blit(surf, (ix, iy))
        pygame.draw.rect(self.screen, (90, 95, 105), (ix - 2, iy - 2, iw + 4, ih + 4), 2)
        if plan is not None:
            self._draw_plan(plan, self.sim.profile.camera, k, k, off=(ix, iy))

    def _minimap(self, x0: int, y0: int, size: int) -> None:
        """
        Heading-up map: the car is in the middle pointing up. Each road point is
        converted to the vehicle frame (doc 01), then drawn with forward = up and
        left = left on screen.
        """
        sim, s = self.sim, self.sim.state
        pygame.draw.rect(self.screen, (20, 35, 22), (x0, y0, size, size))
        metres = 160.0 * sim.scale
        k = size / metres
        pv = world_to_vehicle(sim.track.centerline, s.x, s.y, s.yaw)
        sx = x0 + size / 2 - pv[:, 1] * k
        sy = y0 + size * 0.65 - pv[:, 0] * k
        inside = (sx > x0) & (sx < x0 + size) & (sy > y0) & (sy < y0 + size)
        width = max(2, int(2 * sim.track.road.half_width * k))
        # Draw each run of consecutive visible points as one thick line.
        idx = np.flatnonzero(inside)
        if len(idx):
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            for run in runs:
                if len(run) >= 2:
                    pygame.draw.lines(self.screen, (95, 95, 100), False,
                                      list(zip(sx[run].tolist(), sy[run].tolist())), width)
        cx, cy = x0 + size / 2, y0 + size * 0.65
        pygame.draw.polygon(self.screen, (230, 60, 60), [(cx, cy - 7), (cx - 5, cy + 5), (cx + 5, cy + 5)])
        pygame.draw.rect(self.screen, (90, 95, 105), (x0, y0, size, size), 2)

    def close(self) -> None:
        pygame.quit()
