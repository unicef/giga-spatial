"""ITU-R P.526-15 diffraction loss models in pure NumPy.

Implements single knife-edge diffraction (Section 2) and full delta-Bullington
multi-obstacle diffraction with spherical-Earth diffraction (Sections 3.1 and
4.5.2), standardized on ``frequency_mhz``.

References
----------
ITU-R P.526-15 (10/2019), "Propagation by diffraction".
"""

from __future__ import annotations

from typing import Literal, Tuple, Union, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gigaspatial.processing.rf.free_space import SPEED_OF_LIGHT_M_S

EARTH_RADIUS_KM: float = 6371.0
_NU_THRESHOLD: float = -0.78
_LAND_PERMITTIVITY: float = 22.0
_LAND_CONDUCTIVITY_S_M: float = 0.003
_VALID_POLARIZATIONS = ("H", "V", "C")


def _validate_profile_inputs(
    distances_km: ArrayLike,
    elevations_m: ArrayLike,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    k: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], float, float, float, float]:
    """Validate and coerce common elevation-profile diffraction inputs."""
    d = np.asarray(distances_km, dtype=np.float64)
    h = np.asarray(elevations_m, dtype=np.float64)

    if d.ndim != 1 or h.ndim != 1:
        raise ValueError("distances_km and elevations_m must be 1D arrays.")
    if d.shape[0] != h.shape[0]:
        raise ValueError("distances_km and elevations_m must have the same length.")
    if d.shape[0] < 2:
        raise ValueError("Elevation profile must contain at least 2 sample points.")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(h)):
        raise ValueError("distances_km and elevations_m must contain only finite values.")
    if d[0] < 0.0 or not np.isclose(d[0], 0.0, atol=1e-12):
        raise ValueError("distances_km must start at 0.0.")
    if np.any(np.diff(d) <= 0.0):
        raise ValueError("distances_km must be strictly increasing.")

    tx_h = float(tx_height_m)
    rx_h = float(rx_height_m)
    freq = float(frequency_mhz)
    k_val = float(k)

    if not np.isfinite(tx_h) or tx_h < 0.0:
        raise ValueError("tx_height_m must be finite and non-negative.")
    if not np.isfinite(rx_h) or rx_h < 0.0:
        raise ValueError("rx_height_m must be finite and non-negative.")
    if not np.isfinite(freq) or freq <= 0.0:
        raise ValueError("frequency_mhz must be finite and strictly positive.")
    if not np.isfinite(k_val) or k_val <= 0.0:
        raise ValueError("k must be finite and strictly positive.")

    return d, h, tx_h, rx_h, freq, k_val


def _los_height(
    d_from_tx: Union[float, NDArray[np.float64]],
    total_d: float,
    h_ts: float,
    h_rs: float,
) -> Union[float, NDArray[np.float64]]:
    """Interpolate straight-line antenna height (m AMSL) at ``d_from_tx``."""
    return (h_ts * (total_d - d_from_tx) + h_rs * d_from_tx) / total_d


def _fresnel_kirchhoff_nu(
    h_obs_m: Union[float, NDArray[np.float64]],
    d1_km: Union[float, NDArray[np.float64]],
    total_d_km: float,
    wavelength_m: float,
) -> Union[float, NDArray[np.float64]]:
    """Compute dimensionless Fresnel-Kirchhoff diffraction parameter nu."""
    d2_km = total_d_km - d1_km
    return h_obs_m * np.sqrt(0.002 * total_d_km / (wavelength_m * d1_km * d2_km))


def _max_knife_edge_nu(
    d_mid: NDArray[np.float64],
    h_curved_mid: NDArray[np.float64],
    total_d: float,
    h_ts: float,
    h_rs: float,
    wavelength_m: float,
) -> float:
    """Compute the maximum Fresnel-Kirchhoff parameter nu over intermediate samples."""
    h_obs = h_curved_mid - _los_height(d_mid, total_d, h_ts, h_rs)
    nu = _fresnel_kirchhoff_nu(h_obs, d_mid, total_d, wavelength_m)
    return float(np.max(nu))


@overload
def knife_edge_loss(nu: float) -> float: ...


@overload
def knife_edge_loss(nu: ArrayLike) -> Union[float, NDArray[np.float64]]: ...


def knife_edge_loss(nu: ArrayLike) -> Union[float, NDArray[np.float64]]:
    """Compute ITU-R P.526-15 single knife-edge diffraction loss ``J(nu)`` in dB.

    Evaluates Equation (31) of ITU-R P.526-15:

        J(nu) = 6.9 + 20 * log10(sqrt((nu - 0.1)^2 + 1) + nu - 0.1)   for nu > -0.78
        J(nu) = 0.0                                                   for nu <= -0.78

    Parameters
    ----------
    nu : float or array-like
        Dimensionless Fresnel-Kirchhoff diffraction parameter(s). Must be finite.

    Returns
    -------
    float or np.ndarray
        Non-negative diffraction attenuation in dB. Returns a Python ``float``
        for scalar input and a ``np.ndarray`` otherwise.

    Raises
    ------
    ValueError
        If ``nu`` contains non-finite values.
    """
    is_scalar = np.ndim(nu) == 0
    nu_arr = np.asarray(nu, dtype=np.float64)

    if not np.all(np.isfinite(nu_arr)):
        raise ValueError("nu must contain only finite values.")

    shifted = nu_arr - 0.1
    # Evaluate safely everywhere by masking nu > -0.78 before taking log10.
    active = nu_arr > _NU_THRESHOLD
    safe_shifted = np.where(active, shifted, 0.0)
    raw_loss = 6.9 + 20.0 * np.log10(
        np.sqrt(safe_shifted * safe_shifted + 1.0) + safe_shifted
    )
    loss = np.where(active, np.maximum(raw_loss, 0.0), 0.0)

    if is_scalar:
        return float(loss)
    return np.asarray(loss, dtype=np.float64)


def single_knife_edge_diffraction(
    distances_km: ArrayLike,
    elevations_m: ArrayLike,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    k: float = 4.0 / 3.0,
) -> float:
    """Compute ITU-R P.526-15 single knife-edge diffraction loss over an elevation profile.

    Finds the intermediate profile sample with the largest Fresnel-Kirchhoff
    diffraction parameter ``nu`` accounting for Earth curvature with effective
    Earth radius factor ``k``, and returns ``J(nu_max)`` in non-negative dB.

    Parameters
    ----------
    distances_km : array-like
        1D strictly increasing cumulative distances from TX in km, starting at 0.
    elevations_m : array-like
        1D terrain elevations AMSL in meters matching ``distances_km``.
    tx_height_m : float
        Transmitter antenna height above ground level (AGL) in meters (>= 0).
    rx_height_m : float
        Receiver antenna height above ground level (AGL) in meters (>= 0).
    frequency_mhz : float
        Carrier frequency in MHz (> 0).
    k : float, default=4/3
        Effective Earth radius factor (dimensionless, > 0).

    Returns
    -------
    float
        Single knife-edge diffraction loss in dB (>= 0.0).
    """
    d, h, tx_h, rx_h, freq, k_val = _validate_profile_inputs(
        distances_km=distances_km,
        elevations_m=elevations_m,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        frequency_mhz=frequency_mhz,
        k=k,
    )

    if d.shape[0] < 3:
        return 0.0

    total_d = float(d[-1])
    d_mid = d[1:-1]
    h_mid = h[1:-1]
    d2_mid = total_d - d_mid

    h_ts = float(h[0]) + tx_h
    h_rs = float(h[-1]) + rx_h
    c_e = 1.0 / (k_val * EARTH_RADIUS_KM)
    wavelength_m = SPEED_OF_LIGHT_M_S / (freq * 1.0e6)

    h_curved_mid = h_mid + 500.0 * c_e * d_mid * d2_mid
    nu_max = _max_knife_edge_nu(d_mid, h_curved_mid, total_d, h_ts, h_rs, wavelength_m)
    return float(knife_edge_loss(nu_max))


# ---------------------------------------------------------------------------
# ITU-R P.526-15 Delta-Bullington internal components
# ---------------------------------------------------------------------------


def _bullington_diffraction(
    d: NDArray[np.float64],
    h: NDArray[np.float64],
    h_ts: float,
    h_rs: float,
    wavelength_m: float,
    c_e: float,
) -> float:
    """Compute Bullington diffraction loss L_b (ITU-R P.526-15 Section 4.5.2.1)."""
    if d.shape[0] < 3:
        return 0.0

    total_d = float(d[-1])
    d_mid = d[1:-1]
    d2_mid = total_d - d_mid
    h_curved_mid = h[1:-1] + 500.0 * c_e * d_mid * d2_mid

    s_tim = float(np.max((h_curved_mid - h_ts) / d_mid))
    s_tr = (h_rs - h_ts) / total_d

    if s_tim <= s_tr:
        # Line-of-sight or exact grazing path: use dominant intermediate nu.
        nu_b = _max_knife_edge_nu(d_mid, h_curved_mid, total_d, h_ts, h_rs, wavelength_m)
    else:
        # Trans-horizon path: intersect TX and RX horizon rays at Bullington point.
        s_rim = float(np.max((h_curved_mid - h_rs) / d2_mid))
        d_b = (h_rs - h_ts + s_rim * total_d) / (s_tim + s_rim)
        h_b = h_ts + s_tim * d_b - float(_los_height(d_b, total_d, h_ts, h_rs))
        nu_b = float(_fresnel_kirchhoff_nu(h_b, d_b, total_d, wavelength_m))

    l_uc = float(knife_edge_loss(nu_b))
    # Empirical transition correction from ITU-R P.526-15 Section 4.5.2.1.
    return float(l_uc + (1.0 - np.exp(-l_uc / 6.0)) * (10.0 + 0.02 * total_d))


def _smooth_earth_effective_heights(
    d: NDArray[np.float64],
    h: NDArray[np.float64],
    h_ts: float,
    h_rs: float,
) -> Tuple[float, float]:
    """Derive effective antenna heights above the smooth-Earth surface (P.526-15 Section 4.5.2.2)."""
    total_d = float(d[-1])
    if d.shape[0] < 3:
        return h_ts - float(h[0]), h_rs - float(h[-1])

    dd = np.diff(d)
    h_prev = h[:-1]
    h_curr = h[1:]
    d_prev = d[:-1]
    d_curr = d[1:]

    # Piecewise-linear continuous least-squares fit of terrain profile.
    v1 = float(np.sum(dd * (h_curr + h_prev)))
    v2 = float(
        np.sum(dd * (h_curr * (2.0 * d_curr + d_prev) + h_prev * (d_curr + 2.0 * d_prev)))
    )
    h_st = (2.0 * v1 * total_d - v2) / (total_d * total_d)
    h_sr = (v2 - v1 * total_d) / (total_d * total_d)

    # Adjust smooth-Earth endpoints downward for terrain obstructing the flat antenna line.
    d_mid = d[1:-1]
    d2_mid = total_d - d_mid
    h_above_line = h[1:-1] - _los_height(d_mid, total_d, h_ts, h_rs)
    h_obs = float(np.max(h_above_line))

    if h_obs > 0.0:
        alpha_obt = float(np.max(h_above_line / d_mid))
        alpha_obr = float(np.max(h_above_line / d2_mid))
        denom = alpha_obt + alpha_obr
        g_t = alpha_obt / denom
        g_r = alpha_obr / denom
        h_stp = h_st - h_obs * g_t
        h_srp = h_sr - h_obs * g_r
    else:
        h_stp = h_st
        h_srp = h_sr

    h_std = min(h_stp, float(h[0]))
    h_srd = min(h_srp, float(h[-1]))
    return h_ts - h_std, h_rs - h_srd


def _height_gain(normalized_height_b: float, k_admittance: float) -> float:
    """Evaluate spherical-Earth height-gain G(Y) from B = beta * Y (P.526-15 Section 3.1.1)."""
    floor = float(2.0 + 20.0 * np.log10(k_admittance))
    if normalized_height_b <= 0.0:
        return floor
    if normalized_height_b > 2.0:
        g_val = float(
            17.6 * np.sqrt(normalized_height_b - 1.1)
            - 5.0 * np.log10(normalized_height_b - 1.1)
            - 8.0
        )
    else:
        g_val = float(
            20.0 * np.log10(normalized_height_b + 0.1 * (normalized_height_b ** 3))
        )
    return max(g_val, floor)


def _first_term_spherical_diffraction(
    total_d_km: float,
    h_te_m: float,
    h_re_m: float,
    frequency_mhz: float,
    a_dft_km: float,
    polarization: Literal["H", "V"],
) -> float:
    """Compute first-term spherical-Earth diffraction loss L_dft (ITU-R P.526-15 Section 3.1.1)."""
    sigma_term = 18_000.0 * _LAND_CONDUCTIVITY_S_M / frequency_mhz
    k_h = float(
        0.36
        * ((a_dft_km * frequency_mhz) ** (-1.0 / 3.0))
        * (((_LAND_PERMITTIVITY - 1.0) ** 2 + sigma_term ** 2) ** (-0.25))
    )
    if polarization == "H":
        k_adm = k_h
    else:
        k_adm = float(k_h * np.sqrt(_LAND_PERMITTIVITY ** 2 + sigma_term ** 2))

    k2 = k_adm * k_adm
    k4 = k2 * k2
    beta = (1.0 + 1.6 * k2 + 0.67 * k4) / (1.0 + 4.5 * k2 + 1.53 * k4)

    x = 2.188 * beta * (frequency_mhz ** (1.0 / 3.0)) * (a_dft_km ** (-2.0 / 3.0)) * total_d_km
    if x >= 1.6:
        f_x = float(11.0 + 10.0 * np.log10(x) - 17.6 * x)
    else:
        f_x = float(-20.0 * np.log10(x) - 5.6488 * (x ** 1.425))

    y_scale = 9.575e-3 * beta * (frequency_mhz ** (2.0 / 3.0)) * (a_dft_km ** (-1.0 / 3.0))
    b_t = beta * y_scale * h_te_m
    b_r = beta * y_scale * h_re_m

    g_t = _height_gain(b_t, k_adm)
    g_r = _height_gain(b_r, k_adm)
    return -(f_x + g_t + g_r)


def _spherical_earth_diffraction_pol(
    total_d_km: float,
    h_te_m: float,
    h_re_m: float,
    frequency_mhz: float,
    wavelength_m: float,
    a_e_km: float,
    polarization: Literal["H", "V"],
) -> float:
    """Compute spherical-Earth diffraction loss L_dsph for H or V polarization (P.526-15 Section 3.1.2)."""
    d_los = float(
        np.sqrt(2.0 * a_e_km) * (np.sqrt(0.001 * h_te_m) + np.sqrt(0.001 * h_re_m))
    )

    if total_d_km >= d_los:
        l_dft = _first_term_spherical_diffraction(
            total_d_km=total_d_km,
            h_te_m=h_te_m,
            h_re_m=h_re_m,
            frequency_mhz=frequency_mhz,
            a_dft_km=a_e_km,
            polarization=polarization,
        )
        return max(l_dft, 0.0)

    # Line-of-sight over smooth spherical Earth: sub-path diffraction check.
    h_sum = h_te_m + h_re_m
    c_ratio = (h_te_m - h_re_m) / h_sum
    m_param = 250.0 * (total_d_km ** 2) / (a_e_km * h_sum)
    acos_arg = float(
        np.clip(
            1.5 * c_ratio * np.sqrt(3.0 * m_param / ((m_param + 1.0) ** 3)),
            -1.0,
            1.0,
        )
    )
    b = float(
        2.0
        * np.sqrt((m_param + 1.0) / (3.0 * m_param))
        * np.cos(np.pi / 3.0 + np.arccos(acos_arg) / 3.0)
    )
    d_se1 = 0.5 * total_d_km * (1.0 + b)
    d_se2 = total_d_km - d_se1

    h_se = (
        (h_te_m - 500.0 * (d_se1 ** 2) / a_e_km) * d_se2
        + (h_re_m - 500.0 * (d_se2 ** 2) / a_e_km) * d_se1
    ) / total_d_km
    h_req = float(17.456 * np.sqrt(max(d_se1 * d_se2, 0.0) * wavelength_m / total_d_km))

    if h_se > h_req:
        return 0.0

    a_em = 500.0 * ((total_d_km / (np.sqrt(h_te_m) + np.sqrt(h_re_m))) ** 2)
    l_dft = _first_term_spherical_diffraction(
        total_d_km=total_d_km,
        h_te_m=h_te_m,
        h_re_m=h_re_m,
        frequency_mhz=frequency_mhz,
        a_dft_km=a_em,
        polarization=polarization,
    )
    if l_dft <= 0.0:
        return 0.0
    if h_req <= 0.0:
        return l_dft
    return float((1.0 - h_se / h_req) * l_dft)


def _spherical_earth_diffraction(
    total_d_km: float,
    h_te_m: float,
    h_re_m: float,
    frequency_mhz: float,
    wavelength_m: float,
    a_e_km: float,
    polarization: Literal["H", "V", "C"],
) -> float:
    """Compute smooth-Earth spherical diffraction loss L_dsph for H, V, or C polarization."""
    if polarization == "C":
        l_h = _spherical_earth_diffraction_pol(
            total_d_km, h_te_m, h_re_m, frequency_mhz, wavelength_m, a_e_km, "H"
        )
        l_v = _spherical_earth_diffraction_pol(
            total_d_km, h_te_m, h_re_m, frequency_mhz, wavelength_m, a_e_km, "V"
        )
        return 0.5 * (l_h + l_v)
    return _spherical_earth_diffraction_pol(
        total_d_km, h_te_m, h_re_m, frequency_mhz, wavelength_m, a_e_km, polarization
    )


def delta_bullington_diffraction(
    distances_km: ArrayLike,
    elevations_m: ArrayLike,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    k: float = 4.0 / 3.0,
    polarization: Literal["H", "V", "C"] = "V",
) -> float:
    """Compute ITU-R P.526-15 full delta-Bullington diffraction loss over an elevation profile.

    Combines the Bullington diffraction loss for the actual terrain profile
    (``L_ba``), the Bullington diffraction loss for the equivalent smooth-Earth
    profile (``L_bs``), and the spherical-Earth diffraction loss (``L_dsph``):

        L_d = L_ba + max(L_dsph - L_bs, 0.0)

    Parameters
    ----------
    distances_km : array-like
        1D strictly increasing cumulative distances from TX in km, starting at 0.
    elevations_m : array-like
        1D terrain elevations AMSL in meters matching ``distances_km``.
    tx_height_m : float
        Transmitter antenna height above ground level (AGL) in meters (>= 0).
    rx_height_m : float
        Receiver antenna height above ground level (AGL) in meters (>= 0).
    frequency_mhz : float
        Carrier frequency in MHz (> 0).
    k : float, default=4/3
        Effective Earth radius factor (dimensionless, > 0).
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization used for the spherical-Earth surface admittance
        term: horizontal (``"H"``), vertical (``"V"``), or circular (``"C"``).

    Returns
    -------
    float
        Total delta-Bullington diffraction attenuation in dB (>= 0.0).

    Raises
    ------
    ValueError
        If the elevation profile, antenna heights, frequency, ``k``, or
        ``polarization`` are invalid.
    """
    if polarization not in _VALID_POLARIZATIONS:
        raise ValueError(
            f"polarization must be one of {_VALID_POLARIZATIONS}, got {polarization!r}."
        )

    d, h, tx_h, rx_h, freq, k_val = _validate_profile_inputs(
        distances_km=distances_km,
        elevations_m=elevations_m,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        frequency_mhz=frequency_mhz,
        k=k,
    )

    total_d = float(d[-1])
    a_e = k_val * EARTH_RADIUS_KM
    c_e = 1.0 / a_e
    wavelength_m = SPEED_OF_LIGHT_M_S / (freq * 1.0e6)

    h_ts = float(h[0]) + tx_h
    h_rs = float(h[-1]) + rx_h

    l_ba = _bullington_diffraction(d, h, h_ts, h_rs, wavelength_m, c_e)
    h_te, h_re = _smooth_earth_effective_heights(d, h, h_ts, h_rs)
    l_bs = _bullington_diffraction(d, np.zeros_like(h), h_te, h_re, wavelength_m, c_e)
    l_dsph = _spherical_earth_diffraction(
        total_d_km=total_d,
        h_te_m=h_te,
        h_re_m=h_re,
        frequency_mhz=freq,
        wavelength_m=wavelength_m,
        a_e_km=a_e,
        polarization=polarization,
    )

    return float(l_ba + max(l_dsph - l_bs, 0.0))
