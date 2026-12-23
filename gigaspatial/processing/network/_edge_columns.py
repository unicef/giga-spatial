"""Edge columns with rules of their own in edits (ADR 0019), and the conversion between them."""

from typing import Any, Dict, Set

TRAVEL_TIME = "travel_time"  # seconds
SPEED = "speed_kph"  # km/h


def additive_columns(weight: str) -> Set[str]:
    """The columns to add up when edges are joined and share out when one is split.

    A weight is additive unless it is a speed.
    """
    return {"length", TRAVEL_TIME, weight} - {SPEED}


def weight_of_new_edges(weight: str, length: Any) -> Dict[str, Any]:
    """The weight column of edges an edit adds: their length, unless the weight is a speed or a time.

    A length in meters is not a time in seconds, so those stay missing.
    """
    return {} if weight in ("length", TRAVEL_TIME, SPEED) else {weight: length}


def travel_seconds(length: Any, speed: Any) -> Any:
    """The seconds to cover a length in meters at a speed in km/h."""
    return length / 1000 / speed * 3600


def average_speed(length: Any, seconds: Any) -> Any:
    """The speed in km/h that covers a length in meters in this many seconds."""
    return length / 1000 / seconds * 3600
