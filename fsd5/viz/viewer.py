"""
fsd5/viz/viewer.py — A window to WATCH the simulation (pygame).

Left panel:  the car's camera image, scaled up so you can see it
             (this is exactly what the neural network will see).
Right panel: a bird's-eye map that follows the car: road edges, lane
             lines, the car's body, and the expert's lookahead target.

The viewer is only for humans. Nothing in the driving stack depends on it.
"""

from __future__ import annotations

import numpy as np
import pygame

from fsd5.core.geometry import vehicle_to_world
from fsd5.core.projection import project_vehicle_points
from fsd5.core.types import Observation
from fsd5.sim.sim_vehicle import SimVehicle

CAM_SCALE = 4          # camera image is drawn 4x bigger
MAP_SIZE = 480         # bird's-eye panel is 480 x 480 pixels
MAP_METRES = 60.0      # ... and shows 60 x 60 metres (scaled for small cars)


class Viewer:
    def __init__(self, sim: SimVehicle):
        pygame.init()
        cam = sim.profile.camera
        self.cam_w, self.cam_h = cam.width * CAM_SCALE, cam.height * CAM_SCALE
        self.screen = pygame.display.set_mode((self.cam_w + MAP_SIZE, max(self.cam_h, MAP_SIZE)))
        pygame.display.set_caption("FSD-5 simulator")
        self.font = pygame.font.SysFont("consolas", 16)
        self.sim = sim
        self.px_per_m = MAP_SIZE / (MAP_METRES * sim.scale)
        # The map is drawn on its own surface so shapes can't spill onto the camera panel.
        self.map = pygame.Surface((MAP_SIZE, MAP_SIZE))

    def _to_screen(self, pts_world: np.ndarray, cx: float, cy: float) -> list:
        """World metres -> map-panel pixels, centred on (cx, cy). Screen y points DOWN, so flip y."""
        sx = MAP_SIZE / 2 + (pts_world[:, 0] - cx) * self.px_per_m
        sy = MAP_SIZE / 2 - (pts_world[:, 1] - cy) * self.px_per_m
        return list(zip(sx.tolist(), sy.tolist()))

    def draw(self, obs: Observation, target_world: np.ndarray | None = None,
             text_lines: list[str] = (), paths: list = ()) -> bool:
        """
        Draw one frame. Returns False if the user closed the window (or pressed Esc).

        paths: optional list of (waypoints_vehicle (n, 2), (r, g, b)) to draw both ON the
               camera image (projected with the pinhole model) and on the map. Must be
               called while sim.state is still the pose the waypoints were made from.
        """
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return False

        # --- camera panel. pygame wants (width, height, 3), numpy images are (height, width, 3).
        surf = pygame.surfarray.make_surface(obs.image.swapaxes(0, 1))
        self.screen.blit(pygame.transform.scale(surf, (self.cam_w, self.cam_h)), (0, 0))
        cam = self.sim.profile.camera
        for wps, colour in paths:
            uv, vis = project_vehicle_points(cam, wps)
            pts = [(float(u * CAM_SCALE), float(v * CAM_SCALE)) for (u, v), ok in zip(uv, vis) if ok]
            if len(pts) >= 2:
                pygame.draw.lines(self.screen, colour, False, pts, 2)
            for q in pts:
                pygame.draw.circle(self.screen, colour, q, 4)

        # --- map panel
        m = self.map
        m.fill((40, 70, 35))
        s, tr = self.sim.state, self.sim.track
        hw = tr.road.half_width
        left = tr.centerline + hw * tr.normal
        right = tr.centerline - hw * tr.normal
        # Fill the road as quads between consecutive edge points.
        L, R = self._to_screen(left, s.x, s.y), self._to_screen(right, s.x, s.y)
        for i in range(tr.n):
            j = (i + 1) % tr.n
            pygame.draw.polygon(m, (80, 80, 85), [L[i], L[j], R[j], R[i]])
        pygame.draw.lines(m, (235, 235, 235), True, L, 2)
        pygame.draw.lines(m, (235, 235, 235), True, R, 2)
        pygame.draw.lines(m, (230, 190, 40), True,
                          self._to_screen(tr.centerline, s.x, s.y), 1)

        # Car body: a rectangle in vehicle coordinates, rotated into the world.
        p = self.sim.profile
        x0, x1 = -p.rear_overhang, p.length - p.rear_overhang
        body = np.array([[x0, -p.width / 2], [x1, -p.width / 2], [x1, p.width / 2], [x0, p.width / 2]])
        pygame.draw.polygon(m, (220, 40, 40),
                            self._to_screen(vehicle_to_world(body, s.x, s.y, s.yaw), s.x, s.y))
        if target_world is not None:
            pt = self._to_screen(np.asarray(target_world)[None, :], s.x, s.y)[0]
            pygame.draw.circle(m, (0, 220, 255), pt, 5)
        for wps, colour in paths:
            w = vehicle_to_world(np.asarray(wps), s.x, s.y, s.yaw)
            pygame.draw.lines(m, colour, False, self._to_screen(w, s.x, s.y), 2)

        self.screen.blit(m, (self.cam_w, 0))

        # --- text overlay
        for k, line in enumerate(text_lines):
            self.screen.blit(self.font.render(line, True, (255, 255, 255), (0, 0, 0)),
                             (6, 6 + 18 * k))
        pygame.display.flip()
        return True

    def save(self, path: str) -> None:
        pygame.image.save(self.screen, path)

    def close(self) -> None:
        pygame.quit()
