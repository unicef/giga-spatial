"""ITU-R P.530 multipath fade outage probability in pure NumPy.

References
----------
ITU-R P.530-17 (12/2017) / P.530-18 (09/2021), "Propagation data and
prediction methods required for the design of terrestrial line-of-sight
systems", Sections 2.3.1 (quick planning method for all fade depths) and
2.3.3 (conversion from average worst month to average annual outage).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from gigaspatial.processing.rf._validation import (
    validate_finite_scalar,
    validate_lat_lon,
    validate_positive_scalar,
)
from gigaspatial.processing.rf.atmosphere import (
    GeoclimaticSource,
    resolve_refractivity_gradient_1pct,
)


def _geoclimatic_factor_from_gradient(dn1_gradient: float) -> float:
    """Compute ITU-R P.530 quick-planning geoclimatic factor K = 10^(-4.6 - 0.0027 * dN1)."""
    return float(10.0 ** (-4.6 - 0.0027 * dn1_gradient))


def _resolve_geoclimatic_factor(
    *,
    lat: Optional[float],
    lon: Optional[float],
    geoclimatic_factor: Optional[float],
) -> Tuple[float, GeoclimaticSource]:
    """Resolve geoclimatic factor K and its source from override or location lookup."""
    if geoclimatic_factor is not None:
        return (
            validate_positive_scalar(geoclimatic_factor, "geoclimatic_factor"),
            "explicit",
        )

    if lat is None or lon is None:
        raise ValueError(
            "Provide geoclimatic_factor or both lat and lon to compute "
            "multipath outage probability."
        )

    dn1, source = resolve_refractivity_gradient_1pct(lat, lon, allow_fallback=True)
    return _geoclimatic_factor_from_gradient(dn1), source


def _worst_month_to_annual_factor(
    distance_km: float,
    path_inclination_mrad: float,
    lat: Optional[float],
) -> float:
    """Compute ITU-R P.530 Section 2.3.3 worst-month-to-annual divisor 10^(Delta_G / 10).

    When ``lat`` is omitted (explicit ``geoclimatic_factor`` without
    coordinates), uses the conservative equatorial bound ``|cos(2 * lat)| = 1``.
    """
    abs_cos_2lat = (
        abs(float(np.cos(np.deg2rad(2.0 * lat)))) if lat is not None else 1.0
    )
    delta_g_db = (
        10.5
        - 5.6 * float(np.log10(1.1 + (abs_cos_2lat ** 0.7)))
        - 2.7 * float(np.log10(distance_km))
        + 1.7 * float(np.log10(1.0 + path_inclination_mrad))
    )
    clamped_delta_g = float(np.clip(delta_g_db, 0.0, 10.8))
    return float(10.0 ** (clamped_delta_g / 10.0))


def compute_multipath_outage_and_source(
    fade_margin_db: float,
    distance_km: float,
    frequency_mhz: float,
    tx_elevation_m: float,
    rx_elevation_m: float,
    *,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    geoclimatic_factor: Optional[float] = None,
) -> Tuple[float, GeoclimaticSource]:
    """Compute ``(p_multipath, geoclimatic_source)`` in a single pass."""
    margin = validate_finite_scalar(fade_margin_db, "fade_margin_db")
    d_km = validate_positive_scalar(distance_km, "distance_km")
    freq_mhz = validate_positive_scalar(frequency_mhz, "frequency_mhz")
    h_e = validate_finite_scalar(tx_elevation_m, "tx_elevation_m")
    h_r = validate_finite_scalar(rx_elevation_m, "rx_elevation_m")

    if lat is not None and lon is not None:
        lat_val, lon_val = validate_lat_lon(lat, lon)
    elif lat is not None:
        lat_val, _ = validate_lat_lon(lat, 0.0)
        lon_val = None
    else:
        lat_val = None
        lon_val = lon

    k_geo, source = _resolve_geoclimatic_factor(
        lat=lat_val,
        lon=lon_val,
        geoclimatic_factor=geoclimatic_factor,
    )

    if margin <= 0.0:
        return 1.0, source

    f_ghz = freq_mhz / 1000.0
    path_inclination_mrad = abs(h_r - h_e) / d_km
    h_lower_m = min(h_e, h_r)

    p0_pct = (
        k_geo
        * (d_km ** 3.1)
        * ((1.0 + path_inclination_mrad) ** -1.29)
        * (f_ghz ** 0.8)
        * (10.0 ** (-0.00089 * h_lower_m))
    )
    if p0_pct <= 0.0:
        return 0.0, source

    a_t = 25.0 + 1.2 * float(np.log10(p0_pct))
    if margin >= a_t or a_t <= 0.0:
        p_w_pct = p0_pct * (10.0 ** (-margin / 10.0))
    else:
        p_t_pct = p0_pct * (10.0 ** (-a_t / 10.0))
        if p_t_pct >= 100.0:
            p_w_pct = 100.0
        else:
            # Use log1p / expm1 to preserve precision for very small p_t_pct.
            qa_prime = -20.0 * float(np.log10(-np.log1p(-p_t_pct / 100.0))) / a_t
            q_t = (qa_prime - 2.0) / (
                (1.0 + 0.3 * (10.0 ** (-a_t / 20.0))) * (10.0 ** (-0.016 * a_t))
            ) - 4.3 * (10.0 ** (-a_t / 20.0) + a_t / 800.0)
            q_a = 2.0 + (1.0 + 0.3 * (10.0 ** (-margin / 20.0))) * (
                10.0 ** (-0.016 * margin)
            ) * (q_t + 4.3 * (10.0 ** (-margin / 20.0) + margin / 800.0))
            p_w_pct = -100.0 * float(np.expm1(-(10.0 ** (-q_a * margin / 20.0))))

    annual_divisor = _worst_month_to_annual_factor(d_km, path_inclination_mrad, lat_val)
    p_annual_pct = p_w_pct / annual_divisor
    return float(np.clip(p_annual_pct / 100.0, 0.0, 1.0)), source


def multipath_outage_probability(
    fade_margin_db: float,
    distance_km: float,
    frequency_mhz: float,
    tx_elevation_m: float,
    rx_elevation_m: float,
    *,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    geoclimatic_factor: Optional[float] = None,
) -> float:
    """Compute ITU-R P.530 average-year multipath fade outage probability ``p_multipath`` in ``[0, 1]``.

    Evaluates the ITU-R P.530-17 / P.530-18 Section 2.3.1 quick planning
    worst-month fade distribution across both deep-fading (``A >= A_t``) and
    shallow-fading (``0 < A < A_t``) regimes:

        p_0 = K * d^3.1 * (1 + |epsilon_p|)^(-1.29) * f_GHz^0.8 * 10^(-0.00089 * h_L)
        A_t = 25 + 1.2 * log10(p_0)

    and converts average worst-month exceedance ``p_W`` to average-year
    outage probability via ITU-R P.530 Section 2.3.3 Equations (20)-(21) so
    that ``p_multipath`` shares the same annual time base as ``p_rain``.

    Geoclimatic factor ``K`` resolution priority:
    1. Explicit ``geoclimatic_factor`` override (bypasses ``itur``).
    2. ``lat`` and ``lon`` lookup via ``itur.models.itu453.DN65(lat, lon, 1)``
       when ``itur`` is installed, or conservative climate-zone fallback otherwise.

    Parameters
    ----------
    fade_margin_db : float
        Clear-air fade margin ``A`` in dB (finite). Non-positive values yield ``1.0``.
    distance_km : float
        Path length ``d`` in kilometers (finite, > 0).
    frequency_mhz : float
        Carrier frequency in MHz (finite, > 0).
    tx_elevation_m : float
        Transmitter antenna height above mean sea level ``h_e`` in meters (finite).
    rx_elevation_m : float
        Receiver antenna height above mean sea level ``h_r`` in meters (finite).
    lat : float, optional
        Path midpoint latitude in decimal degrees. Used for ``itur`` P.453 /
        climate-zone geoclimatic estimation and the Section 2.3.3 annual
        conversion factor.
    lon : float, optional
        Path midpoint longitude in decimal degrees (required alongside ``lat``
        when ``geoclimatic_factor`` is omitted).
    geoclimatic_factor : float, optional
        Explicit geoclimatic factor ``K`` override (> 0).

    Returns
    -------
    float
        Average-year multipath fade outage probability ``p_multipath`` in ``[0.0, 1.0]``.
    """
    p_multipath, _ = compute_multipath_outage_and_source(
        fade_margin_db=fade_margin_db,
        distance_km=distance_km,
        frequency_mhz=frequency_mhz,
        tx_elevation_m=tx_elevation_m,
        rx_elevation_m=rx_elevation_m,
        lat=lat,
        lon=lon,
        geoclimatic_factor=geoclimatic_factor,
    )
    return p_multipath
