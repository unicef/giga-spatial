"""Shared internal input validators for pure-NumPy RF propagation modules."""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

Polarization = Literal["H", "V", "C"]

MAX_ITU_FREQUENCY_MHZ: float = 1_000_000.0  # 1000 GHz upper bound of ITU-R P.838 / P.676

POLARIZATION_COS_2TAU: dict[str, float] = {
    "H": 1.0,   # tau = 0 deg
    "V": -1.0,  # tau = 90 deg
    "C": 0.0,   # tau = 45 deg
}


def validate_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not bool.")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite.")
    return val


def validate_positive_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive number, not bool.")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def validate_non_negative_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite non-negative number, not bool.")
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return val


def validate_int_min(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    int_val = int(value)
    if int_val < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {int_val}.")
    return int_val


def validate_itu_frequency_mhz(frequency_mhz: float) -> float:
    freq = validate_positive_scalar(frequency_mhz, "frequency_mhz")
    if freq > MAX_ITU_FREQUENCY_MHZ:
        raise ValueError(
            f"frequency_mhz must be <= {int(MAX_ITU_FREQUENCY_MHZ):,} MHz."
        )
    return freq


def validate_polarization(polarization: str) -> float:
    """Validate polarization in {'H', 'V', 'C'} and return cos(2 * tau)."""
    if polarization not in POLARIZATION_COS_2TAU:
        valid = tuple(POLARIZATION_COS_2TAU.keys())
        raise ValueError(f"polarization must be one of {valid}, got {polarization!r}.")
    return POLARIZATION_COS_2TAU[polarization]


def validate_elevation_angle(elevation_angle_deg: float) -> float:
    el = float(elevation_angle_deg)
    if not np.isfinite(el) or el < -90.0 or el > 90.0:
        raise ValueError("elevation_angle_deg must be finite and within [-90, 90].")
    return el


def validate_lat_lon(lat: float, lon: float) -> Tuple[float, float]:
    lat_val = float(lat)
    lon_val = float(lon)
    if not np.isfinite(lat_val) or lat_val < -90.0 or lat_val > 90.0:
        raise ValueError("lat must be finite and within [-90, 90].")
    if not np.isfinite(lon_val) or lon_val < -180.0 or lon_val > 180.0:
        raise ValueError("lon must be finite and within [-180, 180].")
    return lat_val, lon_val
