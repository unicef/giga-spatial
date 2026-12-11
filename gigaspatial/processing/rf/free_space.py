"""ITU-R P.525 free-space basic transmission loss in pure NumPy.

References
----------
ITU-R P.525-4 (08/2019), "Calculation of free-space attenuation",
Equations (2) and (4).
"""

from __future__ import annotations

from typing import Union, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

SPEED_OF_LIGHT_M_S: float = 299_792_458.0
_FSPL_CONSTANT_DB: float = float(
    20.0 * np.log10(4.0 * np.pi * 1.0e9 / SPEED_OF_LIGHT_M_S)
)


@overload
def free_space_path_loss(distance_km: float, frequency_mhz: float) -> float: ...


@overload
def free_space_path_loss(
    distance_km: ArrayLike, frequency_mhz: ArrayLike
) -> Union[float, NDArray[np.float64]]: ...


def free_space_path_loss(
    distance_km: ArrayLike,
    frequency_mhz: ArrayLike,
) -> Union[float, NDArray[np.float64]]:
    """Compute ITU-R P.525 free-space basic transmission loss in dB.

    Evaluates:

        L_bf = 20 * log10(4 * pi * d / lambda)
             = 32.4478 + 20 * log10(frequency_mhz) + 20 * log10(distance_km)

    using the exact SI speed of light (c = 299,792,458 m/s). Positive values
    represent attenuation.

    Parameters
    ----------
    distance_km : float or array-like
        Path length in kilometers. Must be finite and strictly positive.
    frequency_mhz : float or array-like
        Carrier frequency in MHz. Must be finite and strictly positive.

    Returns
    -------
    float or np.ndarray
        Free-space path loss in dB (positive attenuation). Returns a Python
        ``float`` when both inputs are scalars and a ``np.ndarray`` otherwise.

    Raises
    ------
    ValueError
        If ``distance_km`` or ``frequency_mhz`` contains non-finite or
        non-positive values.
    """
    is_scalar = np.ndim(distance_km) == 0 and np.ndim(frequency_mhz) == 0
    d = np.asarray(distance_km, dtype=np.float64)
    f = np.asarray(frequency_mhz, dtype=np.float64)

    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("distance_km must be finite and strictly positive.")
    if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("frequency_mhz must be finite and strictly positive.")

    loss_db = _FSPL_CONSTANT_DB + 20.0 * np.log10(f) + 20.0 * np.log10(d)
    if is_scalar:
        return float(loss_db)
    return np.asarray(loss_db, dtype=np.float64)
