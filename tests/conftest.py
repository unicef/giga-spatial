from dataclasses import dataclass

import numpy as np
import pytest


@dataclass(frozen=True)
class GreatCircleCase:
    """Targets and queries where a KD-tree on degrees picks the wrong nearest target.

    At 70 degrees north, ``east`` is nearer than ``north`` but twice as far in
    degrees. Near Fiji, ``across`` sits on the other side of the antimeridian
    and is nearer than ``same_side``.
    """

    target_ids: tuple
    target_lat: np.ndarray
    target_lon: np.ndarray
    query_lat: np.ndarray
    query_lon: np.ndarray
    nearest_first: tuple

    @property
    def nearest(self) -> list:
        return [order[0] for order in self.nearest_first]


@pytest.fixture
def great_circle_case() -> GreatCircleCase:
    return GreatCircleCase(
        target_ids=("north", "east", "same_side", "across"),
        target_lat=np.array([70.5, 70.0, -17.3, -17.0]),
        target_lon=np.array([0.0, 1.2, 179.9, -179.9]),
        query_lat=np.array([70.0, -17.0]),
        query_lon=np.array([0.0, 179.9]),
        nearest_first=(
            ("east", "north", "across", "same_side"),
            ("across", "same_side", "north", "east"),
        ),
    )
