"""
fsd5/core/vehicle.py — The one interface every vehicle must implement.

FSD-5 never talks to "the simulator" or "the RC car" directly. It talks to a
`Vehicle`. The simulator is one Vehicle (fsd5/sim/sim_vehicle.py). A real RC
car will be another (fsd5/hardware/, a later phase). Because both obey the
same three methods, the brain code does not change when you swap them.

This is the classic "Hardware Abstraction Layer" (HAL) idea used in robotics
and operating systems.
"""

from __future__ import annotations

from abc import ABC, abstractmethod   # ABC = Abstract Base Class: a class that only defines a shape

from .types import Controls, Observation, VehicleProfile


class Vehicle(ABC):
    """
    The loop that every driver (human, expert, or neural network) runs is:

        obs = vehicle.reset()
        while driving:
            controls = driver(obs)
            obs = vehicle.act(controls)
        vehicle.close()

    `act` means: "apply these controls, let time pass until the next camera
    frame is ready, and give me that frame". In the simulator, "let time
    pass" means running physics steps. On a real car it means waiting for the
    camera. Either way the caller sees the same thing.
    """

    #: The physical description of this vehicle. Subclasses must set it.
    profile: VehicleProfile

    @abstractmethod                    # @abstractmethod: subclasses MUST write this method or Python refuses to create them
    def reset(self) -> Observation:
        """Put the vehicle in a starting state and return the first observation."""

    @abstractmethod
    def act(self, controls: Controls) -> Observation:
        """Apply `controls`, advance one control period, return the new observation."""

    def close(self) -> None:
        """Release resources (windows, serial ports, motors). Default: nothing."""
