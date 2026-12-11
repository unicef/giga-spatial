"""ITU-R P.838-3 specific rain attenuation and ITU-R P.530 rain outage in pure NumPy.

References
----------
ITU-R P.838-3 (03/2005), "Specific attenuation model for rain for use in
prediction methods", Equations (1)-(5) and Tables 1-4.
ITU-R P.530-17 (12/2017) / P.530-18 (09/2021), "Propagation data and
prediction methods required for the design of terrestrial line-of-sight
systems", Section 2.4.1.
"""

from __future__ import annotations

from typing import Tuple, Union, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gigaspatial.processing.rf._validation import (
    MAX_ITU_FREQUENCY_MHZ,
    Polarization,
    validate_elevation_angle,
    validate_finite_scalar,
    validate_itu_frequency_mhz,
    validate_non_negative_scalar,
    validate_polarization,
    validate_positive_scalar,
)

# ITU-R P.838-3 Tables 1-4 frequency regression coefficients (1 GHz to 1000 GHz).
_KH_A = np.array([-5.33980, -0.35351, -0.23789, -0.94158], dtype=np.float64)
_KH_B = np.array([-0.10008, 1.26970, 0.86036, 0.64552], dtype=np.float64)
_KH_C = np.array([1.13098, 0.45400, 0.15354, 0.16817], dtype=np.float64)
_KH_MK: float = -0.18961
_KH_CK: float = 0.71147

_KV_A = np.array([-3.80595, -3.44965, -0.39902, 0.50167], dtype=np.float64)
_KV_B = np.array([0.56934, -0.22911, 0.73042, 1.07319], dtype=np.float64)
_KV_C = np.array([0.81061, 0.51059, 0.11899, 0.27195], dtype=np.float64)
_KV_MK: float = -0.16398
_KV_CK: float = 0.63297

_AH_A = np.array([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721], dtype=np.float64)
_AH_B = np.array([1.82442, 0.77564, 0.63773, -0.96230, -3.29980], dtype=np.float64)
_AH_C = np.array([-0.55187, 0.19822, 0.13164, 1.47828, 3.43990], dtype=np.float64)
_AH_MA: float = 0.67849
_AH_CA: float = -1.95537

_AV_A = np.array([-0.07771, 0.56727, -0.20238, -48.2991, 48.5833], dtype=np.float64)
_AV_B = np.array([2.33840, 0.95545, 1.14520, 0.791669, 0.791459], dtype=np.float64)
_AV_C = np.array([-0.76284, 0.54039, 0.26809, 0.116226, 0.116479], dtype=np.float64)
_AV_MA: float = -0.053739
_AV_CA: float = 0.83433


def _eval_p838_series(
    log10_f: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    slope: float,
    intercept: float,
) -> NDArray[np.float64]:
    """Evaluate ITU-R P.838-3 Gaussian sum + linear log10(f) regression."""
    diff = (log10_f[..., np.newaxis] - b) / c
    gauss_sum = np.sum(a * np.exp(-(diff * diff)), axis=-1)
    return gauss_sum + slope * log10_f + intercept


@overload
def rain_specific_attenuation_coefficients(
    frequency_mhz: float,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Tuple[float, float]: ...


@overload
def rain_specific_attenuation_coefficients(
    frequency_mhz: ArrayLike,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Union[Tuple[float, float], Tuple[NDArray[np.float64], NDArray[np.float64]]]: ...


def rain_specific_attenuation_coefficients(
    frequency_mhz: ArrayLike,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Union[Tuple[float, float], Tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Compute ITU-R P.838-3 rain specific attenuation coefficients ``(k, alpha)``.

    Evaluates the published ITU-R P.838-3 Tables 1-4 frequency regression
    coefficients for horizontal and vertical polarizations across 1 GHz to
    1000 GHz and combines them for the requested polarization and path
    elevation angle via Equations (4)-(5). Below the 1 GHz lower bound of the
    P.838-3 tables, ``k`` is scaled continuously from 1 GHz by ``f_ghz**2``
    so sub-GHz links remain physically negligible rather than diverging.

    Parameters
    ----------
    frequency_mhz : float or array-like
        Carrier frequency in MHz (finite, strictly positive, <= 1,000,000 MHz).
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization: horizontal (``"H"``), vertical (``"V"``), or
        circular (``"C"``).
    elevation_angle_deg : float, default=0.0
        Path elevation angle in degrees within ``[-90, 90]``.

    Returns
    -------
    tuple of (float, float) or tuple of (np.ndarray, np.ndarray)
        Power-law coefficients ``(k, alpha)`` for ``gamma_R = k * R**alpha``.
    """
    cos_2tau = validate_polarization(polarization)
    el_deg = validate_elevation_angle(elevation_angle_deg)

    is_scalar = np.ndim(frequency_mhz) == 0
    f_mhz = np.asarray(frequency_mhz, dtype=np.float64)
    if (
        not np.all(np.isfinite(f_mhz))
        or np.any(f_mhz <= 0.0)
        or np.any(f_mhz > MAX_ITU_FREQUENCY_MHZ)
    ):
        raise ValueError(
            "frequency_mhz must be finite, strictly positive, and <= 1,000,000 MHz."
        )

    f_ghz = f_mhz / 1000.0
    f_eval_ghz = np.maximum(f_ghz, 1.0)
    log10_f = np.log10(f_eval_ghz)

    k_h = np.power(10.0, _eval_p838_series(log10_f, _KH_A, _KH_B, _KH_C, _KH_MK, _KH_CK))
    k_v = np.power(10.0, _eval_p838_series(log10_f, _KV_A, _KV_B, _KV_C, _KV_MK, _KV_CK))
    alpha_h = _eval_p838_series(log10_f, _AH_A, _AH_B, _AH_C, _AH_MA, _AH_CA)
    alpha_v = _eval_p838_series(log10_f, _AV_A, _AV_B, _AV_C, _AV_MA, _AV_CA)

    below_1ghz = f_ghz < 1.0
    if np.any(below_1ghz):
        rayleigh_scale = np.where(below_1ghz, f_ghz * f_ghz, 1.0)
        k_h = k_h * rayleigh_scale
        k_v = k_v * rayleigh_scale

    cos_el_sq = float(np.cos(np.deg2rad(el_deg)) ** 2)
    pol_factor = cos_el_sq * cos_2tau

    k = 0.5 * (k_h + k_v + (k_h - k_v) * pol_factor)
    alpha = (
        k_h * alpha_h + k_v * alpha_v + (k_h * alpha_h - k_v * alpha_v) * pol_factor
    ) / (2.0 * k)

    if is_scalar:
        return float(k), float(alpha)
    return np.asarray(k, dtype=np.float64), np.asarray(alpha, dtype=np.float64)


@overload
def rain_specific_attenuation(
    frequency_mhz: float,
    rain_rate_mm_hr: float,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> float: ...


@overload
def rain_specific_attenuation(
    frequency_mhz: ArrayLike,
    rain_rate_mm_hr: ArrayLike,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Union[float, NDArray[np.float64]]: ...


def rain_specific_attenuation(
    frequency_mhz: ArrayLike,
    rain_rate_mm_hr: ArrayLike,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Union[float, NDArray[np.float64]]:
    """Compute ITU-R P.838-3 specific rain attenuation ``gamma_R = k * R^alpha`` (dB/km).

    Parameters
    ----------
    frequency_mhz : float or array-like
        Carrier frequency in MHz (finite, strictly positive, <= 1,000,000 MHz).
    rain_rate_mm_hr : float or array-like
        Rainfall rate ``R`` in mm/h (finite and >= 0).
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization: horizontal (``"H"``), vertical (``"V"``), or
        circular (``"C"``).
    elevation_angle_deg : float, default=0.0
        Path elevation angle in degrees within ``[-90, 90]``.

    Returns
    -------
    float or np.ndarray
        Specific rain attenuation ``gamma_R`` in dB/km (>= 0.0).
    """
    is_scalar = np.ndim(frequency_mhz) == 0 and np.ndim(rain_rate_mm_hr) == 0
    rain = np.asarray(rain_rate_mm_hr, dtype=np.float64)
    if not np.all(np.isfinite(rain)) or np.any(rain < 0.0):
        raise ValueError("rain_rate_mm_hr must be finite and non-negative.")

    k, alpha = rain_specific_attenuation_coefficients(
        frequency_mhz=frequency_mhz,
        polarization=polarization,
        elevation_angle_deg=elevation_angle_deg,
    )
    k_arr = np.asarray(k, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    gamma_r = np.where(rain > 0.0, k_arr * np.power(np.maximum(rain, 0.0), alpha_arr), 0.0)

    if is_scalar:
        return float(gamma_r)
    return np.asarray(gamma_r, dtype=np.float64)


# ---------------------------------------------------------------------------
# ITU-R P.530-17 / P.530-18 Rain Attenuation (0.01%) and Rain Outage
# ---------------------------------------------------------------------------


def rain_attenuation_001(
    distance_km: float,
    frequency_mhz: float,
    rain_rate_mm_hr: float,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> float:
    """Compute ITU-R P.530 rain attenuation exceeded 0.01% of the time (``A_0.01``) in dB.

    Evaluates ITU-R P.530-17 / P.530-18 Section 2.4.1 Equations (32)-(33):

        d_eff = r * d
        r = 1 / (0.477 * d^0.633 * R_0.01^(0.073 * alpha) * f_GHz^0.123
                 - 10.579 * (1 - exp(-0.024 * d)))
        A_0.01 = gamma_R * d_eff

    with ``r`` clamped to a maximum of ``2.5`` whenever the denominator is
    non-positive or ``r > 2.5`` per ITU-R P.530 Step 3.

    Parameters
    ----------
    distance_km : float
        Path length ``d`` in kilometers (finite, > 0).
    frequency_mhz : float
        Carrier frequency in MHz (finite, > 0, <= 1,000,000 MHz).
    rain_rate_mm_hr : float
        Point rainfall rate ``R_0.01`` exceeded 0.01% of an average year
        in mm/h (finite, >= 0).
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization.
    elevation_angle_deg : float, default=0.0
        Path elevation angle in degrees within ``[-90, 90]``.

    Returns
    -------
    float
        Rain attenuation exceeded 0.01% of the time (``rain_loss_001_db``)
        in non-negative dB.
    """
    d_km = validate_positive_scalar(distance_km, "distance_km")
    freq_mhz = validate_itu_frequency_mhz(frequency_mhz)
    rain = validate_non_negative_scalar(rain_rate_mm_hr, "rain_rate_mm_hr")

    k, alpha = rain_specific_attenuation_coefficients(
        frequency_mhz=freq_mhz,
        polarization=polarization,
        elevation_angle_deg=elevation_angle_deg,
    )
    if rain == 0.0:
        return 0.0

    f_ghz = freq_mhz / 1000.0
    gamma_r = k * (rain ** alpha)
    denom = (
        0.477 * (d_km ** 0.633) * (rain ** (0.073 * alpha)) * (f_ghz ** 0.123)
        - 10.579 * (1.0 - float(np.exp(-0.024 * d_km)))
    )
    # ITU-R P.530 Step 3: if denominator <= 0 or r > 2.5 (i.e. denom <= 0.4), use r = 2.5.
    r_factor = 2.5 if denom <= 0.4 else 1.0 / denom
    return float(gamma_r * r_factor * d_km)


def _rain_outage_from_attenuation_001(
    fade_margin_db: float,
    rain_loss_001_db: float,
    frequency_mhz: float,
) -> float:
    """Invert ITU-R P.530 Section 2.4.1 Eq. (34)-(35) for annual rain outage probability."""
    if rain_loss_001_db <= 0.0:
        return 0.0
    if fade_margin_db <= 0.0:
        return 1.0

    f_ghz = frequency_mhz / 1000.0
    if f_ghz >= 10.0:
        c0 = 0.12 + 0.4 * (float(np.log10(f_ghz / 10.0)) ** 0.8)
    else:
        c0 = 0.12

    c1 = (0.07 ** c0) * (0.12 ** (1.0 - c0))
    c2 = 0.855 * c0 + 0.546 * (1.0 - c0)
    c3 = 0.139 * c0 + 0.043 * (1.0 - c0)

    # Solve A_0.01 * C1 * 10^(-(C2 * x + C3 * x^2)) = M for x = log10(p_pct).
    c_term = float(np.log10(fade_margin_db / (rain_loss_001_db * c1)))
    disc = c2 * c2 - 4.0 * c3 * c_term
    if disc < 0.0:
        return 0.0

    x = (-c2 + float(np.sqrt(disc))) / (2.0 * c3)
    # Convert exceedance percentage (10^x %) to dimensionless probability in [0, 1].
    return float(np.clip(10.0 ** (x - 2.0), 0.0, 1.0))


def compute_rain_loss_and_outage(
    fade_margin_db: float,
    distance_km: float,
    frequency_mhz: float,
    rain_rate_mm_hr: float,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> Tuple[float, float]:
    """Compute ``(rain_loss_001_db, p_rain)`` in a single pass."""
    margin = validate_finite_scalar(fade_margin_db, "fade_margin_db")
    freq_mhz = validate_itu_frequency_mhz(frequency_mhz)
    rain_loss_001_db = rain_attenuation_001(
        distance_km=distance_km,
        frequency_mhz=freq_mhz,
        rain_rate_mm_hr=rain_rate_mm_hr,
        polarization=polarization,
        elevation_angle_deg=elevation_angle_deg,
    )
    p_rain = _rain_outage_from_attenuation_001(
        fade_margin_db=margin,
        rain_loss_001_db=rain_loss_001_db,
        frequency_mhz=freq_mhz,
    )
    return rain_loss_001_db, p_rain


def rain_outage_probability(
    fade_margin_db: float,
    distance_km: float,
    frequency_mhz: float,
    rain_rate_mm_hr: float,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> float:
    """Compute ITU-R P.530 average-year rain outage probability ``p_rain`` in ``[0, 1]``.

    Inverts ITU-R P.530-17 / P.530-18 Section 2.4.1 Equations (34)-(35)
    analytically via the quadratic formula in ``log10(p)`` to determine the
    fraction of time in an average year that rain attenuation exceeds
    ``fade_margin_db``.

    Parameters
    ----------
    fade_margin_db : float
        Clear-air fade margin in dB (finite). Non-positive fade margins yield
        ``1.0`` when ``rain_rate_mm_hr > 0`` and ``0.0`` when ``rain_rate_mm_hr == 0``.
    distance_km : float
        Path length in kilometers (finite, > 0).
    frequency_mhz : float
        Carrier frequency in MHz (finite, > 0, <= 1,000,000 MHz).
    rain_rate_mm_hr : float
        Point rainfall rate ``R_0.01`` exceeded 0.01% of an average year
        in mm/h (finite, >= 0).
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization.
    elevation_angle_deg : float, default=0.0
        Path elevation angle in degrees within ``[-90, 90]``.

    Returns
    -------
    float
        Annual rain outage probability ``p_rain`` in ``[0.0, 1.0]``.
    """
    _, p_rain = compute_rain_loss_and_outage(
        fade_margin_db=fade_margin_db,
        distance_km=distance_km,
        frequency_mhz=frequency_mhz,
        rain_rate_mm_hr=rain_rate_mm_hr,
        polarization=polarization,
        elevation_angle_deg=elevation_angle_deg,
    )
    return p_rain
