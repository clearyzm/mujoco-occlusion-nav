"""The complete immutable policy input. No World/Scenario/ground truth reference."""
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True,slots=True)
class PolicyObservation:
    time: float
    robot_xy: tuple
    robot_speed: float
    goal_xy: tuple
    obstacles: tuple  # Explicit known static map assumption.
    detection: Optional[tuple]  # One anonymous detection; single-person association assumed.
