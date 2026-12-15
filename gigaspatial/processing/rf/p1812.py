"""Single-profile ITU-R P.1812-8 propagation model in pure NumPy.

Implements point-to-area path-specific basic transmission loss and field
strength over 30 MHz to 6000 MHz (Recommendation ITU-R P.1812-8), including
free-space loss, delta-Bullington and spherical-Earth diffraction,
ducting/layer-reflection anomalous propagation, tropospheric scatter, and
optional clutter heights and location variability.

Attribution and Modification Notice
-----------------------------------
Ported from ``eeveetza/Py1812`` (``src/Py1812/P1812.py``), authored by
Ivica Stevanovic, Federal Office of Communications (OFCOM), Switzerland.
Modified on 2026-12-13 for GigaSpatial:
- Removed all ITU digital map products (``P1812.npz``, ``DN50``, ``N050``) and
  bilinear map interpolation; replaced map lookups with explicit inputs,
  optional ``itur`` ITU-R P.453 ``DN1(lat, lon, 50)`` lookup, climate-zone
  ``DN`` fallback, and temperate sea-level default ``N0 = 325.0``.
- Removed file-logging I/O, SG3 CSV parsers, and clutter-code tables.
- Adapted API and units to GigaSpatial conventions (``frequency_mhz``,
  ``polarization`` in ``{"H", "V"}``, inland zone defaults, frozen
  ``P1812Result``).
- Enforced strict ``ValueError`` domain validation without printing warnings.
- Applied single-profile NumPy cleanups (``np.max``/``np.min``,
  single-polarization spherical-Earth diffraction, vectorized zone-interval
  helpers, and overflow-safe log-sum-exp loss combination).

See the repository root ``NOTICE`` file for the full upstream notice.
Importing this module never imports ``itur`` eagerly and never imports
``gigaspatial.processing.elevation``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Optional, Tuple
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gigaspatial.processing.rf.atmosphere import (
    _classify_climate_zone,
    _get_itur_model,
    _to_float,
)

P1812Polarization = Literal["H", "V"]
P1812PathType = Literal["los", "transhorizon"]
DNSource = Literal["explicit", "itu-r-p453", "climate_zone_fallback"]
N0Source = Literal["explicit", "default"]

_ZONE_SEA: int = 1
_ZONE_COASTAL: int = 3
_ZONE_INLAND: int = 4

_EARTH_RADIUS_KM: float = 6371.0
_P2001_LIGHT_FACTOR: float = 0.2998  # Wavelength lam = 0.2998 / f_ghz (ITU-R P.2001)
_DEFAULT_N0: float = 325.0
_MIN_FREQUENCY_MHZ: float = 30.0
_MAX_FREQUENCY_MHZ: float = 6000.0
_CLUTTER_WARNING_FREQUENCY_MHZ: float = 3000.0
_MIN_RECOMMENDED_DISTANCE_KM: float = 0.25
_MIN_HEIGHT_M: float = 1.0
_MAX_HEIGHT_M: float = 3000.0
_MIN_TIME_PCT: float = 1.0
_MAX_TIME_PCT: float = 50.0
_MAX_LAT_DEG: float = 80.0
_MAX_LON_DEG: float = 180.0
_MAX_DN_N_PER_KM: float = 157.0
_NU_THRESHOLD: float = -0.78
_LAND_PERMITTIVITY: float = 22.0
_LAND_CONDUCTIVITY_S_M: float = 0.003
_SEA_PERMITTIVITY: float = 80.0
_SEA_CONDUCTIVITY_S_M: float = 5.0
# Safe lower floor for anomalous beta = b0 * mu2 * mu3 so time_pct / beta never
# overflows float64 on extreme synthetic roughness while leaving physical paths exact.
_MIN_BETA: float = 1e-100

# Median 1 km vertical refractivity lapse-rate fallback (positive N-units/km)
# used when explicit dn is omitted and optional itur is unavailable.
_ZONE_DN1_MEDIAN: dict[str, float] = {
    "tropical": 55.0,
    "subtropical_dry": 32.0,
    "temperate": 40.0,
    "polar": 27.0,
}


@dataclass(frozen=True)
class P1812Result:
    """Frozen ITU-R P.1812-8 propagation prediction and resolved parameters.

    Attributes
    ----------
    basic_transmission_loss_db : float
        Basic transmission loss ``Lb`` not exceeded for ``time_pct``% of time
        and ``location_pct``% of locations (dB).
    field_strength_dbuv_m : float
        Electric field strength ``Ep`` exceeded for ``time_pct``% of time and
        ``location_pct``% of locations, scaled by ``tx_power_kw``,
        ``tx_gain_dbi``, and ``rx_gain_dbi`` (dBuV/m).
    free_space_loss_db : float
        Free-space basic transmission loss ``Lbfs`` (dB).
    diffraction_loss_db : float
        Diffraction loss ``Ldp`` not exceeded for ``time_pct``% of time for
        the selected polarization (dB).
    ld50_db : float
        Median (50% time) diffraction loss ``Ld50`` for the selected
        polarization (dB). Equals ``diffraction_loss_db`` when
        ``time_pct == 50.0``.
    ducting_loss_db : float
        Anomalous propagation (ducting / layer reflection) basic transmission
        loss ``Lba`` (dB).
    troposcatter_loss_db : float
        Tropospheric scatter basic transmission loss ``Lbs`` (dB).
    path_type : {"los", "transhorizon"}
        Path classification from the smooth-Earth horizon elevation test.
    dn : float
        Resolved positive 1 km vertical refractivity lapse rate ``DN``
        (N-units/km).
    n0 : float
        Resolved sea-level surface refractivity ``N0`` (N-units).
    dn_source : {"explicit", "itu-r-p453", "climate_zone_fallback"}
        Origin of ``dn``.
    n0_source : {"explicit", "default"}
        Origin of ``n0``.
    """

    basic_transmission_loss_db: float
    field_strength_dbuv_m: float
    free_space_loss_db: float
    diffraction_loss_db: float
    ld50_db: float
    ducting_loss_db: float
    troposcatter_loss_db: float
    path_type: P1812PathType
    dn: float
    n0: float
    dn_source: DNSource
    n0_source: N0Source


@dataclass(frozen=True, slots=True)
class _SmoothEarthGeometry:
    """Intermediate smooth-Earth and horizon geometry parameters (Att. 1 Sec. 5)."""

    hts: float
    hrs: float
    hstd: float
    hsrd: float
    hte: float
    hre: float
    hm: float
    dlt: float
    dlr: float
    theta_t: float
    theta_r: float
    theta_tot: float
    path_type: P1812PathType


@dataclass(frozen=True, slots=True)
class _ProfileInterior:
    """Pre-sliced interior profile vectors shared across diffraction helpers."""

    d_mid: NDArray[np.float64]
    d_rem: NDArray[np.float64]
    d_prod: NDArray[np.float64]
    g_mid: NDArray[np.float64]
    dtot: float


@dataclass(frozen=True, slots=True)
class _ValidatedInputs:
    """Validated and coerced inputs for ``p1812_path_loss``."""

    d: NDArray[np.float64]
    h: NDArray[np.float64]
    g: NDArray[np.float64]
    zone: Optional[NDArray[np.int8]]
    tx_height_m: float
    rx_height_m: float
    frequency_mhz: float
    f_ghz: float
    clutter_provided: bool
    tx_lat: float
    tx_lon: float
    rx_lat: float
    rx_lon: float
    time_pct: float
    location_pct: float
    sigma_location_db: float
    polarization: P1812Polarization
    dct_km: float
    dcr_km: float
    dn: Optional[float]
    n0: Optional[float]
    tx_power_kw: float
    tx_gain_dbi: float
    rx_gain_dbi: float
    flag4: bool


def _coerce_finite_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite non-boolean real scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric scalar, not bool.")
    if np.ndim(value) != 0:
        raise ValueError(f"{name} must be a scalar value.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite.")
    return val


def _validate_range(
    value: float,
    name: str,
    low: float,
    high: float,
    *,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    val = _coerce_finite_float(value, name)
    below = val < low if low_inclusive else val <= low
    above = val > high if high_inclusive else val >= high
    if below or above:
        left = "[" if low_inclusive else "("
        right = "]" if high_inclusive else ")"
        raise ValueError(f"{name} must be within {left}{low}, {high}{right}.")
    return val


def _validate_inputs(
    distances_km: ArrayLike,
    elevations_m: ArrayLike,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    *,
    time_pct: float = 50.0,
    location_pct: float = 50.0,
    sigma_location_db: float = 0.0,
    polarization: P1812Polarization = "V",
    clutter_heights_m: Optional[ArrayLike] = None,
    zone: Optional[ArrayLike] = None,
    dct_km: float = 500.0,
    dcr_km: float = 500.0,
    dn: Optional[float] = None,
    n0: Optional[float] = None,
    tx_power_kw: float = 1.0,
    tx_gain_dbi: float = 0.0,
    rx_gain_dbi: float = 0.0,
    flag4: bool = False,
) -> _ValidatedInputs:
    """Strictly validate all ITU-R P.1812-8 inputs and apply inland zone and zero-clutter defaults."""
    try:
        d = np.asarray(distances_km, dtype=np.float64)
        h = np.asarray(elevations_m, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "distances_km and elevations_m must be numeric 1D arrays."
        ) from exc

    if d.ndim != 1 or h.ndim != 1:
        raise ValueError("distances_km and elevations_m must be 1D arrays.")
    n = d.shape[0]
    if n < 5:
        raise ValueError("Elevation profile must contain at least 5 sample points.")
    if h.shape[0] != n:
        raise ValueError("distances_km and elevations_m must have the same length.")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(h)):
        raise ValueError("distances_km and elevations_m must contain only finite values.")
    if d[0] != 0.0:
        raise ValueError("distances_km must start at 0.0.")
    if np.any(np.diff(d) <= 0.0):
        raise ValueError("distances_km must be strictly increasing.")

    tx_h = _validate_range(tx_height_m, "tx_height_m", _MIN_HEIGHT_M, _MAX_HEIGHT_M)
    rx_h = _validate_range(rx_height_m, "rx_height_m", _MIN_HEIGHT_M, _MAX_HEIGHT_M)
    freq_mhz = _validate_range(
        frequency_mhz, "frequency_mhz", _MIN_FREQUENCY_MHZ, _MAX_FREQUENCY_MHZ
    )
    tx_lat_val = _validate_range(tx_lat, "tx_lat", -_MAX_LAT_DEG, _MAX_LAT_DEG)
    tx_lon_val = _validate_range(tx_lon, "tx_lon", -_MAX_LON_DEG, _MAX_LON_DEG)
    rx_lat_val = _validate_range(rx_lat, "rx_lat", -_MAX_LAT_DEG, _MAX_LAT_DEG)
    rx_lon_val = _validate_range(rx_lon, "rx_lon", -_MAX_LON_DEG, _MAX_LON_DEG)

    p_val = _validate_range(time_pct, "time_pct", _MIN_TIME_PCT, _MAX_TIME_PCT)
    p_loc = _validate_range(
        location_pct,
        "location_pct",
        0.0,
        100.0,
        low_inclusive=False,
        high_inclusive=False,
    )

    sigma_loc = _coerce_finite_float(sigma_location_db, "sigma_location_db")
    if sigma_loc < 0.0:
        raise ValueError("sigma_location_db must be non-negative.")

    if polarization not in ("H", "V"):
        raise ValueError(
            f"polarization must be 'H' or 'V', got {polarization!r}."
        )

    dct_val = _coerce_finite_float(dct_km, "dct_km")
    if dct_val < 0.0:
        raise ValueError("dct_km must be non-negative.")
    dcr_val = _coerce_finite_float(dcr_km, "dcr_km")
    if dcr_val < 0.0:
        raise ValueError("dcr_km must be non-negative.")

    p_tx = _coerce_finite_float(tx_power_kw, "tx_power_kw")
    if p_tx <= 0.0:
        raise ValueError("tx_power_kw must be strictly positive.")
    g_tx = _coerce_finite_float(tx_gain_dbi, "tx_gain_dbi")
    g_rx = _coerce_finite_float(rx_gain_dbi, "rx_gain_dbi")

    if not isinstance(flag4, bool):
        raise ValueError(f"flag4 must be a bool, got {flag4!r}.")

    dn_val: Optional[float] = None
    if dn is not None:
        dn_val = _validate_range(
            dn,
            "dn",
            0.0,
            _MAX_DN_N_PER_KM,
            low_inclusive=False,
            high_inclusive=False,
        )

    n0_val: Optional[float] = None
    if n0 is not None:
        n0_val = _coerce_finite_float(n0, "n0")

    if clutter_heights_m is None:
        g = h
    else:
        try:
            r_arr = np.asarray(clutter_heights_m, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("clutter_heights_m must be a numeric 1D array.") from exc
        if r_arr.ndim != 1 or r_arr.shape[0] != n:
            raise ValueError(
                "clutter_heights_m must be a 1D array matching distances_km."
            )
        if not np.all(np.isfinite(r_arr)) or np.any(r_arr < 0.0):
            raise ValueError(
                "clutter_heights_m must contain only finite non-negative values."
            )
        # Section 3.2: representative clutter added except at Tx and Rx endpoints.
        g = h + r_arr
        g[0] = h[0]
        g[-1] = h[-1]

    zone_arr: Optional[NDArray[np.int8]] = None
    if zone is not None:
        raw_zone = np.asarray(zone)
        if raw_zone.dtype == np.bool_:
            raise ValueError("zone may only contain integers 1, 3, or 4, not booleans.")
        try:
            zone_float = raw_zone.astype(np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("zone must be a numeric 1D array of 1, 3, or 4.") from exc
        if zone_float.ndim != 1 or zone_float.shape[0] != n:
            raise ValueError("zone must be a 1D array matching distances_km.")
        valid_mask = (
            (zone_float == _ZONE_SEA)
            | (zone_float == _ZONE_COASTAL)
            | (zone_float == _ZONE_INLAND)
        )
        if not np.all(valid_mask):
            raise ValueError(
                "zone may only contain radio-climatic codes 1 (sea), 3 (coastal), or 4 (inland)."
            )
        zone_arr = zone_float.astype(np.int8)
        if zone_arr[0] == _ZONE_SEA:
            dct_val = 0.0
        if zone_arr[-1] == _ZONE_SEA:
            dcr_val = 0.0

    return _ValidatedInputs(
        d=d,
        h=h,
        g=g,
        zone=zone_arr,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        frequency_mhz=freq_mhz,
        f_ghz=freq_mhz / 1000.0,
        clutter_provided=clutter_heights_m is not None,
        tx_lat=tx_lat_val,
        tx_lon=tx_lon_val,
        rx_lat=rx_lat_val,
        rx_lon=rx_lon_val,
        time_pct=p_val,
        location_pct=p_loc,
        sigma_location_db=sigma_loc,
        polarization=polarization,
        dct_km=dct_val,
        dcr_km=dcr_val,
        dn=dn_val,
        n0=n0_val,
        tx_power_kw=p_tx,
        tx_gain_dbi=g_tx,
        rx_gain_dbi=g_rx,
        flag4=flag4,
    )


def _great_circle_midpoint(
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    dpnt_km: float,
) -> Tuple[float, float]:
    """Compute great-circle intermediate point ``(mid_lat, mid_lon)`` (ITU-R P.2001-4 Att. H)."""
    sin_t = math.sin(math.radians(tx_lat))
    cos_t = math.cos(math.radians(tx_lat))
    sin_r = math.sin(math.radians(rx_lat))
    cos_r = math.cos(math.radians(rx_lat))
    dlon_rad = math.radians(rx_lon - tx_lon)

    r = max(-1.0, min(1.0, sin_t * sin_r + cos_t * cos_r * math.cos(dlon_rad)))
    x1 = sin_r - r * sin_t
    y1 = cos_t * cos_r * math.sin(dlon_rad)

    if abs(x1) < 1e-9 and abs(y1) < 1e-9:
        bt2r_deg = rx_lon
    else:
        bt2r_deg = math.degrees(math.atan2(y1, x1))

    bt2r_rad = math.radians(bt2r_deg)
    phi_pnt = dpnt_km / _EARTH_RADIUS_KM
    cos_p = math.cos(phi_pnt)
    sin_p = math.sin(phi_pnt)

    s = max(-1.0, min(1.0, sin_t * cos_p + cos_t * sin_p * math.cos(bt2r_rad)))
    mid_lat = math.degrees(math.asin(s))

    x2 = cos_p - s * sin_t
    y2 = cos_t * sin_p * math.sin(bt2r_rad)
    if abs(x2) < 1e-9 and abs(y2) < 1e-9:
        mid_lon = bt2r_deg
    else:
        mid_lon = tx_lon + math.degrees(math.atan2(y2, x2))

    if mid_lon > 180.0 or mid_lon < -180.0:
        mid_lon = ((mid_lon + 180.0) % 360.0) - 180.0

    return mid_lat, mid_lon


def _resolve_dn_n0(
    mid_lat: float,
    mid_lon: float,
    dn: Optional[float],
    n0: Optional[float],
) -> Tuple[float, float, DNSource, N0Source]:
    """Resolve midpoint ``DN`` and ``N0`` without bundled ITU digital maps."""
    if dn is not None:
        dn_val = dn
        dn_source: DNSource = "explicit"
    else:
        itu453 = _get_itur_model("itu453")
        if itu453 is not None:
            dn1_gradient = _to_float(
                itu453.DN1(mid_lat, mid_lon, 50), "ITU-R P.453 DN1(50%)"
            )
            dn_val = -dn1_gradient
            if not (0.0 < dn_val < _MAX_DN_N_PER_KM):
                raise ValueError(
                    "Resolved ITU-R P.453 1 km lapse rate DN must be within "
                    f"(0, {int(_MAX_DN_N_PER_KM)}), got {dn_val!r}."
                )
            dn_source = "itu-r-p453"
        else:
            dn_val = _ZONE_DN1_MEDIAN[_classify_climate_zone(mid_lat, mid_lon)]
            dn_source = "climate_zone_fallback"

    if n0 is not None:
        n0_val = n0
        n0_source: N0Source = "explicit"
    else:
        n0_val = _DEFAULT_N0
        n0_source = "default"

    return dn_val, n0_val, dn_source, n0_source


def _zone_interval_lengths(
    d: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Compute lengths (km) of all contiguous True intervals in ``mask``."""
    n = d.shape[0]
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = mask
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1

    lengths = d[stops] - d[starts]
    has_left = starts > 0
    if np.any(has_left):
        left_idx = starts[has_left]
        lengths[has_left] += 0.5 * (d[left_idx] - d[left_idx - 1])
    has_right = stops < (n - 1)
    if np.any(has_right):
        right_idx = stops[has_right]
        lengths[has_right] += 0.5 * (d[right_idx + 1] - d[right_idx])
    return lengths


def _compute_zone_metrics(
    d: NDArray[np.float64],
    zone: Optional[NDArray[np.int8]],
    dtot: float,
) -> Tuple[float, float, float]:
    """Return ``(dtm_km, dlm_km, omega)`` for the profile radio-climatic zones."""
    if zone is None:
        return dtot, dtot, 0.0

    land_mask = (zone == _ZONE_COASTAL) | (zone == _ZONE_INLAND)
    if np.all(land_mask):
        dtm = dtot
        omega = 0.0
    elif not np.any(land_mask):
        dtm = 0.0
        omega = 1.0
    else:
        dtm = float(np.max(_zone_interval_lengths(d, land_mask)))
        sea_lengths = _zone_interval_lengths(d, zone == _ZONE_SEA)
        omega = float(np.sum(sea_lengths)) / dtot if sea_lengths.size else 0.0

    inland_mask = zone == _ZONE_INLAND
    if np.all(inland_mask):
        dlm = dtot
    elif not np.any(inland_mask):
        dlm = 0.0
    else:
        dlm = float(np.max(_zone_interval_lengths(d, inland_mask)))

    return dtm, dlm, omega


def _land_ducting_tau(dlm_km: float) -> float:
    """Compute inland path-length factor ``tau`` (Eq. 3)."""
    return 1.0 - math.exp(-(4.12e-4 * (dlm_km**2.41)))


def _beta0(phi_deg: float, dtm_km: float, dlm_km: float) -> float:
    """Compute time percentage ``beta0`` for anomalous propagation (Eqs. 2-5)."""
    tau = _land_ducting_tau(dlm_km)
    mu1 = (
        10.0 ** (-dtm_km / (16.0 - 6.6 * tau))
        + 10.0 ** (-5.0 * (0.496 + 0.354 * tau))
    ) ** 0.2
    if mu1 > 1.0:
        mu1 = 1.0

    abs_phi = abs(phi_deg)
    if abs_phi <= 70.0:
        mu4 = mu1 ** (-0.935 + 0.0176 * abs_phi)
        return (10.0 ** (-0.015 * abs_phi + 1.67)) * mu1 * mu4

    mu4 = mu1**0.3
    return 4.17 * mu1 * mu4


def _earth_effective_radii(dn: float) -> Tuple[float, float]:
    """Return median ``ae`` and anomalous ``ab`` effective Earth radii in km (Eqs. 6-7)."""
    k50 = 157.0 / (157.0 - dn)
    ae = _EARTH_RADIUS_KM * k50
    ab = _EARTH_RADIUS_KM * 3.0
    return ae, ab


def _inv_cum_norm(x: float) -> float:
    """Approximation to inverse complementary normal CDF (Attachment 2, Eqs. 96-97)."""
    x_clamped = min(max(x, 1e-6), 0.999999)
    y = x_clamped if x_clamped <= 0.5 else (1.0 - x_clamped)
    t = math.sqrt(-2.0 * math.log(y))
    c = (((0.010328 * t + 0.802853) * t) + 2.515516698) / (
        (((0.001308 * t + 0.189269) * t) + 1.432788) * t + 1.0
    )
    val = t - c
    return val if x_clamped <= 0.5 else -val


def _knife_edge_loss(nu: float) -> float:
    """Single knife-edge diffraction loss ``J(nu)`` in dB (Eq. 12)."""
    if nu > _NU_THRESHOLD:
        shifted = nu - 0.1
        return 6.9 + 20.0 * math.log10(math.sqrt(shifted * shifted + 1.0) + shifted)
    return 0.0


def _last_argmax(arr: NDArray[np.float64]) -> int:
    """Return the last index achieving ``np.max(arr)`` (matches upstream tie-breaking)."""
    return int(arr.shape[0] - 1 - int(np.argmax(arr[::-1])))


def _smooth_earth_heights(
    inp: _ValidatedInputs,
    ae: float,
) -> _SmoothEarthGeometry:
    """Derive smooth-Earth effective heights and horizon angles (Att. 1 Sec. 5)."""
    d = inp.d
    h = inp.h
    dtot = float(d[-1])
    h0 = float(h[0])
    hn = float(h[-1])
    hts = h0 + inp.tx_height_m
    hrs = hn + inp.rx_height_m

    # Section 5.6.1: Least-squares smooth-Earth surface (Eqs. 85-88)
    dd = np.diff(d)
    d_lo = d[:-1]
    d_hi = d[1:]
    h_lo = h[:-1]
    h_hi = h[1:]
    v1 = float(np.sum(dd * (h_hi + h_lo)))
    v2 = float(
        np.sum(dd * (h_hi * (2.0 * d_hi + d_lo) + h_lo * (d_hi + 2.0 * d_lo)))
    )
    inv_dtot2 = 1.0 / (dtot * dtot)
    hst = (2.0 * v1 * dtot - v2) * inv_dtot2
    hsr = (v2 - v1 * dtot) * inv_dtot2

    # Section 5.6.2: Smooth-surface heights for diffraction (Eqs. 89-91)
    d_mid = d[1:-1]
    d_rem = dtot - d_mid
    h_mid = h[1:-1]
    hh_mid = h_mid - (hts * d_rem + hrs * d_mid) / dtot
    hobs = float(np.max(hh_mid))

    if hobs <= 0.0:
        hstp = hst
        hsrp = hsr
    else:
        alpha_obt = float(np.max(hh_mid / d_mid))
        alpha_obr = float(np.max(hh_mid / d_rem))
        denom = alpha_obt + alpha_obr
        hstp = hst - hobs * (alpha_obt / denom)
        hsrp = hsr - hobs * (alpha_obr / denom)

    hstd = min(hstp, h0)
    hsrd = min(hsrp, hn)

    # Horizon elevation angles and distances (Eqs. 76-84)
    theta_tx_arr = 1000.0 * np.arctan(
        (h_mid - hts) / (1000.0 * d_mid) - d_mid / (2.0 * ae)
    )
    theta_td = 1000.0 * math.atan((hrs - hts) / (1000.0 * dtot) - dtot / (2.0 * ae))
    theta_rd = 1000.0 * math.atan((hts - hrs) / (1000.0 * dtot) - dtot / (2.0 * ae))

    theta_max = float(np.max(theta_tx_arr))
    if theta_max > theta_td:
        path_type: P1812PathType = "transhorizon"
        theta_t = theta_max
        lt = int(np.argmax(theta_tx_arr)) + 1
        dlt = float(d[lt])

        theta_rx_arr = 1000.0 * np.arctan(
            (h_mid - hrs) / (1000.0 * d_rem) - d_rem / (2.0 * ae)
        )
        theta_r = float(np.max(theta_rx_arr))
        lr = _last_argmax(theta_rx_arr) + 1
        dlr = dtot - float(d[lr])
    else:
        path_type = "los"
        theta_t = theta_td
        theta_r = theta_rd
        lam = _P2001_LIGHT_FACTOR / inp.f_ghz
        ce = 1.0 / ae
        nu = (
            h_mid
            + 500.0 * ce * d_mid * d_rem
            - (hts * d_rem + hrs * d_mid) / dtot
        ) * np.sqrt(0.002 * dtot / (lam * d_mid * d_rem))
        lt = _last_argmax(nu) + 1
        lr = lt
        dlt = float(d[lt])
        dlr = dtot - dlt

    theta_tot = 1e3 * dtot / ae + theta_t + theta_r

    # Section 5.6.3: Ducting/layer-reflection effective heights and roughness (Eqs. 92-95)
    hst_duct = min(hst, h0)
    hsr_duct = min(hsr, hn)
    slope = (hsr_duct - hst_duct) / dtot
    hte = inp.tx_height_m + h0 - hst_duct
    hre = inp.rx_height_m + hn - hsr_duct
    hm = float(np.max(h[lt : lr + 1] - (hst_duct + slope * d[lt : lr + 1])))

    return _SmoothEarthGeometry(
        hts=hts,
        hrs=hrs,
        hstd=hstd,
        hsrd=hsrd,
        hte=hte,
        hre=hre,
        hm=hm,
        dlt=dlt,
        dlr=dlr,
        theta_t=theta_t,
        theta_r=theta_r,
        theta_tot=theta_tot,
        path_type=path_type,
    )


def _pl_los(
    dtot: float,
    geom: _SmoothEarthGeometry,
    f_ghz: float,
    time_pct: float,
    b0: float,
) -> Tuple[float, float, float]:
    """Compute LoS basic transmission losses ``(Lbfs, Lb0p, Lb0b)`` (Eqs. 8-11)."""
    dh_km = (geom.hts - geom.hrs) / 1000.0
    dfs2 = dtot * dtot + dh_km * dh_km
    l_bfs = 92.4 + 20.0 * math.log10(f_ghz) + 10.0 * math.log10(dfs2)

    focusing_scale = 2.6 * (1.0 - math.exp(-0.1 * (geom.dlt + geom.dlr)))
    esp = focusing_scale * math.log10(time_pct / 50.0)
    esb = focusing_scale * math.log10(b0 / 50.0)
    return l_bfs, l_bfs + esp, l_bfs + esb


def _dl_bull(
    prof: _ProfileInterior,
    use_terrain: bool,
    hts: float,
    hrs: float,
    ap: float,
    f_ghz: float,
) -> float:
    """Bullington diffraction loss for an actual or zero-height profile (Sec. 4.3.1)."""
    ce = 1.0 / ap
    lam = _P2001_LIGHT_FACTOR / f_ghz
    bulge = 500.0 * ce * prof.d_prod
    curved = (prof.g_mid + bulge) if use_terrain else bulge

    s_tim = float(np.max((curved - hts) / prof.d_mid))
    s_tr = (hrs - hts) / prof.dtot

    if s_tim < s_tr:
        nu_max = float(
            np.max(
                (curved - (hts * prof.d_rem + hrs * prof.d_mid) / prof.dtot)
                * np.sqrt(0.002 * prof.dtot / (lam * prof.d_prod))
            )
        )
        luc = _knife_edge_loss(nu_max)
    else:
        s_rim = float(np.max((curved - hrs) / prof.d_rem))
        d_bp = (hrs - hts + s_rim * prof.dtot) / (s_tim + s_rim)
        nu_b = (
            hts + s_tim * d_bp - (hts * (prof.dtot - d_bp) + hrs * d_bp) / prof.dtot
        ) * math.sqrt(0.002 * prof.dtot / (lam * d_bp * (prof.dtot - d_bp)))
        luc = _knife_edge_loss(nu_b)

    return luc + (1.0 - math.exp(-luc / 6.0)) * (10.0 + 0.02 * prof.dtot)


def _smooth_earth_clearance(
    dtot: float,
    hte: float,
    hre: float,
    ap: float,
) -> Tuple[float, float, float]:
    """Compute curved-Earth ray clearance ``(hse, dse1, dse2)`` (Eqs. 23-24)."""
    c = (hte - hre) / (hte + hre)
    m = 250.0 * dtot * dtot / (ap * (hte + hre))
    acos_arg = max(-1.0, min(1.0, 1.5 * c * math.sqrt(3.0 * m / ((m + 1.0) ** 3))))
    b = (
        2.0
        * math.sqrt((m + 1.0) / (3.0 * m))
        * math.cos(math.pi / 3.0 + math.acos(acos_arg) / 3.0)
    )
    dse1 = 0.5 * dtot * (1.0 + b)
    dse2 = dtot - dse1
    hse = (
        (hte - 500.0 * dse1 * dse1 / ap) * dse2
        + (hre - 500.0 * dse2 * dse2 / ap) * dse1
    ) / dtot
    return hse, dse1, dse2


def _dl_bull_att4(
    dtot: float,
    hte: float,
    hre: float,
    ap: float,
    f_ghz: float,
) -> float:
    """Alternative smooth-Earth Bullington loss without profile analysis (Att. 4)."""
    ce = 1.0 / ap
    lam = _P2001_LIGHT_FACTOR / f_ghz
    dlos = math.sqrt(2.0 * ap) * (math.sqrt(0.001 * hte) + math.sqrt(0.001 * hre))

    # Use <= at dtot == dlos: the grazing LoS clearance limit (hse -> 0) stays
    # continuous and avoids the 0/0 singularity in (hre - hte + srm * dtot) / (stm + srm).
    if dtot <= dlos:
        hse, dse1, dse2 = _smooth_earth_clearance(dtot, hte, hre, ap)
        nu_max = -hse * math.sqrt(0.002 * dtot / (lam * dse1 * dse2))
        lus = _knife_edge_loss(nu_max)
    else:
        stm = 500.0 * ce * dtot - 2.0 * math.sqrt(500.0 * ce * hte)
        srm = 500.0 * ce * dtot - 2.0 * math.sqrt(500.0 * ce * hre)
        ds = (hre - hte + srm * dtot) / (stm + srm)
        nu_s = (
            hte + stm * ds - (hte * (dtot - ds) + hre * ds) / dtot
        ) * math.sqrt(0.002 * dtot / (lam * ds * (dtot - ds)))
        lus = _knife_edge_loss(nu_s)

    return lus + (1.0 - math.exp(-lus / 6.0)) * (10.0 + 0.02 * dtot)


def _height_gain_term(b_val: float, g_floor: float) -> float:
    """Evaluate spherical-Earth height-gain function ``G(Y)`` (Eq. 34)."""
    if b_val > 2.0:
        bm = b_val - 1.1
        gy = 17.6 * math.sqrt(bm) - 5.0 * math.log10(bm) - 8.0
    else:
        gy = 20.0 * math.log10(b_val + 0.1 * (b_val**3))
    return max(gy, g_floor)


def _dl_se_ft_inner(
    epsr: float,
    sigma: float,
    dtot: float,
    hte: float,
    hre: float,
    adft: float,
    f_ghz: float,
    polarization: P1812Polarization,
) -> float:
    """First-term spherical-Earth diffraction loss for one polarization (Eqs. 29-36)."""
    term = 18.0 * sigma / f_ghz
    term2 = term * term
    k_val = (
        0.036
        * ((adft * f_ghz) ** (-1.0 / 3.0))
        * (((epsr - 1.0) ** 2 + term2) ** (-0.25))
    )
    if polarization == "V":
        k_val *= math.sqrt(epsr * epsr + term2)

    k2 = k_val * k_val
    k4 = k2 * k2
    beta_dft = (1.0 + 1.6 * k2 + 0.67 * k4) / (1.0 + 4.5 * k2 + 1.53 * k4)

    x_val = 21.88 * beta_dft * ((f_ghz / (adft * adft)) ** (1.0 / 3.0)) * dtot
    y_scale = 0.9575 * beta_dft * ((f_ghz * f_ghz / adft) ** (1.0 / 3.0))
    yt = y_scale * hte
    yr = y_scale * hre

    if x_val >= 1.6:
        fx = 11.0 + 10.0 * math.log10(x_val) - 17.6 * x_val
    else:
        fx = -20.0 * math.log10(x_val) - 5.6488 * (x_val**1.425)

    g_floor = 2.0 + 20.0 * math.log10(k_val)
    gyt = _height_gain_term(beta_dft * yt, g_floor)
    gyr = _height_gain_term(beta_dft * yr, g_floor)
    return -fx - gyt - gyr


def _dl_se_ft(
    dtot: float,
    hte: float,
    hre: float,
    adft: float,
    f_ghz: float,
    omega: float,
    polarization: P1812Polarization,
) -> float:
    """Weighted land/sea first-term spherical-Earth diffraction loss (Eq. 28)."""
    ldft = 0.0
    if omega < 1.0:
        ldft += (1.0 - omega) * _dl_se_ft_inner(
            _LAND_PERMITTIVITY,
            _LAND_CONDUCTIVITY_S_M,
            dtot,
            hte,
            hre,
            adft,
            f_ghz,
            polarization,
        )
    if omega > 0.0:
        ldft += omega * _dl_se_ft_inner(
            _SEA_PERMITTIVITY,
            _SEA_CONDUCTIVITY_S_M,
            dtot,
            hte,
            hre,
            adft,
            f_ghz,
            polarization,
        )
    return ldft


def _dl_se(
    dtot: float,
    hte: float,
    hre: float,
    ap: float,
    f_ghz: float,
    omega: float,
    polarization: P1812Polarization,
) -> float:
    """Spherical-Earth diffraction loss ``Ldsph`` (Sec. 4.3.2, Eqs. 22-27)."""
    lam = _P2001_LIGHT_FACTOR / f_ghz
    dlos = math.sqrt(2.0 * ap) * (math.sqrt(0.001 * hte) + math.sqrt(0.001 * hre))

    if dtot >= dlos:
        return _dl_se_ft(dtot, hte, hre, ap, f_ghz, omega, polarization)

    hse, dse1, dse2 = _smooth_earth_clearance(dtot, hte, hre, ap)
    hreq = 17.456 * math.sqrt(dse1 * dse2 * lam / dtot)
    if hse > hreq:
        return 0.0

    aem = 500.0 * ((dtot / (math.sqrt(hte) + math.sqrt(hre))) ** 2)
    ldft = max(_dl_se_ft(dtot, hte, hre, aem, f_ghz, omega, polarization), 0.0)
    return (1.0 - hse / hreq) * ldft


def _dl_delta_bull(
    prof: _ProfileInterior,
    geom: _SmoothEarthGeometry,
    inp: _ValidatedInputs,
    ap: float,
    omega: float,
) -> float:
    """Complete delta-Bullington diffraction loss ``Ld`` (Sec. 4.3.4, Eqs. 37-39)."""
    lbulla = _dl_bull(prof, True, geom.hts, geom.hrs, ap, inp.f_ghz)
    hts1 = geom.hts - geom.hstd
    hrs1 = geom.hrs - geom.hsrd

    if inp.flag4:
        lbulls = _dl_bull_att4(prof.dtot, hts1, hrs1, ap, inp.f_ghz)
    else:
        lbulls = _dl_bull(prof, False, hts1, hrs1, ap, inp.f_ghz)

    ldsph = _dl_se(prof.dtot, hts1, hrs1, ap, inp.f_ghz, omega, inp.polarization)
    return lbulla + max(ldsph - lbulls, 0.0)


def _dl_p(
    inp: _ValidatedInputs,
    geom: _SmoothEarthGeometry,
    omega: float,
    b0: float,
    ae: float,
    ab: float,
) -> Tuple[float, float]:
    """Return ``(Ldp, Ld50)`` diffraction losses for the selected polarization (Sec. 4.3.5)."""
    dtot = float(inp.d[-1])
    d_mid = inp.d[1:-1]
    d_rem = dtot - d_mid
    prof = _ProfileInterior(
        d_mid=d_mid,
        d_rem=d_rem,
        d_prod=d_mid * d_rem,
        g_mid=inp.g[1:-1],
        dtot=dtot,
    )

    ld50 = _dl_delta_bull(prof, geom, inp, ae, omega)
    if inp.time_pct == 50.0:
        return ld50, ld50

    ldb = _dl_delta_bull(prof, geom, inp, ab, omega)
    if inp.time_pct > b0:
        fi = _inv_cum_norm(inp.time_pct / 100.0) / _inv_cum_norm(b0 / 100.0)
    else:
        fi = 1.0
    return ld50 + fi * (ldb - ld50), ld50


def _tl_tropo(
    dtot: float,
    theta_tot: float,
    f_ghz: float,
    time_pct: float,
    n0: float,
) -> float:
    """Tropospheric scatter basic transmission loss ``Lbs`` (Sec. 4.4, Eqs. 44-45)."""
    lf = 25.0 * math.log10(f_ghz) - 2.5 * (math.log10(f_ghz / 2.0) ** 2)
    return (
        190.1
        + lf
        + 20.0 * math.log10(dtot)
        + 0.573 * theta_tot
        - 0.15 * n0
        - 10.125 * (math.log10(50.0 / time_pct) ** 0.7)
    )


def _site_shielding_loss(
    theta_end: float,
    d_hor: float,
    f_ghz: float,
    f_cbrt: float,
) -> float:
    """Terminal site-shielding diffraction loss ``Ast`` or ``Asr`` (Eq. 48)."""
    theta_adj = theta_end - 0.1 * d_hor
    if theta_adj <= 0.0:
        return 0.0
    return (
        20.0 * math.log10(1.0 + 0.361 * theta_adj * math.sqrt(f_ghz * d_hor))
        + 0.264 * theta_adj * f_cbrt
    )


def _duct_coupling_loss(
    d_coast: float,
    d_hor: float,
    h_amsl: float,
    omega: float,
) -> float:
    """Over-sea surface duct coupling correction ``Act`` or ``Acr`` (Eq. 49)."""
    if d_coast <= 5.0 and d_coast <= d_hor and omega >= 0.75:
        return -3.0 * math.exp(-0.25 * d_coast * d_coast) * (
            1.0 + math.tanh(0.07 * (50.0 - h_amsl))
        )
    return 0.0


def _tl_anomalous(
    dtot: float,
    inp: _ValidatedInputs,
    geom: _SmoothEarthGeometry,
    dlm_km: float,
    omega: float,
    ae: float,
    b0: float,
) -> float:
    """Ducting and layer-reflection basic transmission loss ``Lba`` (Sec. 4.5, Eqs. 46-56)."""
    f_ghz = inp.f_ghz
    alf = (45.375 - 137.0 * f_ghz + 92.5 * f_ghz * f_ghz) if f_ghz < 0.5 else 0.0
    f_cbrt = f_ghz ** (1.0 / 3.0)

    ast = _site_shielding_loss(geom.theta_t, geom.dlt, f_ghz, f_cbrt)
    asr = _site_shielding_loss(geom.theta_r, geom.dlr, f_ghz, f_cbrt)
    act = _duct_coupling_loss(inp.dct_km, geom.dlt, geom.hts, omega)
    acr = _duct_coupling_loss(inp.dcr_km, geom.dlr, geom.hrs, omega)

    gamma_d = 5e-5 * ae * f_cbrt
    theta_t1 = min(geom.theta_t, 0.1 * geom.dlt)
    theta_r1 = min(geom.theta_r, 0.1 * geom.dlr)
    theta1 = 1e3 * dtot / ae + theta_t1 + theta_r1

    di = min(dtot - geom.dlt - geom.dlr, 40.0)
    mu3 = (
        math.exp(-4.6e-5 * (geom.hm - 10.0) * (43.0 + 6.0 * di))
        if geom.hm > 10.0
        else 1.0
    )
    tau = _land_ducting_tau(dlm_km)
    alpha = max(-0.6 - 3.5e-9 * (dtot**3.1) * tau, -3.4)

    mu2 = min(
        (
            500.0
            / ae
            * dtot
            * dtot
            / ((math.sqrt(geom.hte) + math.sqrt(geom.hre)) ** 2)
        )
        ** alpha,
        1.0,
    )
    beta = max(b0 * mu2 * mu3, _MIN_BETA)
    log10_beta = math.log10(beta)

    gamma_exp = (
        1.076
        / ((2.0058 - log10_beta) ** 1.012)
        * math.exp(
            -(9.51 - 4.8 * log10_beta + 0.198 * log10_beta * log10_beta)
            * 1e-6
            * (dtot**1.13)
        )
    )
    p_ratio = inp.time_pct / beta
    ap_loss = (
        -12.0
        + (1.2 + 3.7e-3 * dtot) * math.log10(p_ratio)
        + 12.0 * (p_ratio**gamma_exp)
    )
    adp = gamma_d * theta1 + ap_loss
    af = (
        102.45
        + 20.0 * math.log10(f_ghz)
        + 20.0 * math.log10(geom.dlt + geom.dlr)
        + alf
        + ast
        + asr
        + act
        + acr
    )
    return af + adp


def _log_sum_exp_scaled(a: float, b: float, eta: float) -> float:
    """Overflow-safe evaluation of ``eta * ln(exp(a / eta) + exp(b / eta))``."""
    a_scaled = a / eta
    b_scaled = b / eta
    m = max(a_scaled, b_scaled)
    return eta * (m + math.log1p(math.exp(-abs(a_scaled - b_scaled))))


def _combine_power_losses(loss_a: float, loss_b: float) -> float:
    """Underflow-safe evaluation of ``-5 * log10(10^(-0.2*loss_a) + 10^(-0.2*loss_b))``."""
    m = min(loss_a, loss_b)
    return m - 5.0 * math.log10(1.0 + 10.0 ** (-0.2 * abs(loss_a - loss_b)))


def _evaluate_p1812(
    inp: _ValidatedInputs,
    *,
    collect_intermediates: bool = False,
) -> Tuple[P1812Result, Optional[dict[str, float]]]:
    """Run ITU-R P.1812-8 propagation equations on validated inputs."""
    dtot = float(inp.d[-1])
    mid_lat, mid_lon = _great_circle_midpoint(
        inp.tx_lat, inp.tx_lon, inp.rx_lat, inp.rx_lon, 0.5 * dtot
    )
    dn_val, n0_val, dn_source, n0_source = _resolve_dn_n0(
        mid_lat, mid_lon, inp.dn, inp.n0
    )

    dtm, dlm, omega = _compute_zone_metrics(inp.d, inp.zone, dtot)
    b0 = _beta0(mid_lat, dtm, dlm)
    ae, ab = _earth_effective_radii(dn_val)

    geom = _smooth_earth_heights(inp, ae)

    # Interpolation factors Fj (Eq. 57) and Fk (Eq. 58)
    fj = 1.0 - 0.5 * (1.0 + math.tanh(3.0 * 0.8 * (geom.theta_tot - 0.3) / 0.3))
    fk = 1.0 - 0.5 * (1.0 + math.tanh(3.0 * 0.5 * (dtot - 20.0) / 20.0))

    l_bfs, l_b0p, l_b0b = _pl_los(dtot, geom, inp.f_ghz, inp.time_pct, b0)
    l_dp, l_d50 = _dl_p(inp, geom, omega, b0, ae, ab)

    l_bd50 = l_bfs + l_d50  # Eq. (42)
    l_bd = l_b0p + l_dp  # Eq. (43)

    if inp.time_pct >= b0:
        fi = _inv_cum_norm(inp.time_pct / 100.0) / _inv_cum_norm(b0 / 100.0)
        l_minb0p = l_bd50 + (l_b0b + (1.0 - omega) * l_dp - l_bd50) * fi  # Eq. (59)
    else:
        l_minb0p = l_b0p + (1.0 - omega) * l_dp

    l_ba = _tl_anomalous(dtot, inp, geom, dlm, omega, ae, b0)
    l_minbap = _log_sum_exp_scaled(l_ba, l_b0p, 2.5)  # Eq. (60)

    if l_minbap <= l_bd:
        l_bda = l_minbap + (l_bd - l_minbap) * fk  # Eq. (61)
    else:
        l_bda = l_bd

    l_bam = l_bda + (l_minb0p - l_bda) * fj  # Eq. (62)
    l_bs = _tl_tropo(dtot, geom.theta_tot, inp.f_ghz, inp.time_pct, n0_val)
    l_bc = _combine_power_losses(l_bs, l_bam)  # Eq. (63)

    rx_at_sea = inp.zone is not None and int(inp.zone[-1]) == _ZONE_SEA
    l_loc = (
        0.0
        if rx_at_sea
        else (-_inv_cum_norm(inp.location_pct / 100.0) * inp.sigma_location_db)
    )

    lb = max(l_b0p, l_bc + l_loc)  # Eq. (69)
    ep = (
        199.36
        + 20.0 * math.log10(inp.f_ghz)
        - lb
        + 10.0 * math.log10(inp.tx_power_kw)
        + inp.tx_gain_dbi
        + inp.rx_gain_dbi
    )  # Eq. (70) scaled by Ptx, Gtx, Grx

    result = P1812Result(
        basic_transmission_loss_db=float(lb),
        field_strength_dbuv_m=float(ep),
        free_space_loss_db=float(l_bfs),
        diffraction_loss_db=float(l_dp),
        ld50_db=float(l_d50),
        ducting_loss_db=float(l_ba),
        troposcatter_loss_db=float(l_bs),
        path_type=geom.path_type,
        dn=float(dn_val),
        n0=float(n0_val),
        dn_source=dn_source,
        n0_source=n0_source,
    )

    intermediates: Optional[dict[str, float]] = None
    if collect_intermediates:
        intermediates = {
            "Lb": float(lb),
            "Ep": float(ep),
            "Lbfs": float(l_bfs),
            "Lb0p": float(l_b0p),
            "Ld50": float(l_d50),
            "Lbd": float(l_bd),
            "Lbam": float(l_bam),
            "dlt": float(geom.dlt),
            "dlr": float(geom.dlr),
            "theta_t": float(geom.theta_t),
            "theta_r": float(geom.theta_r),
            "hm": float(geom.hm),
            "dtm": float(dtm),
            "dlm": float(dlm),
            "omega": float(omega),
            "b0": float(b0),
        }

    return result, intermediates


def _p1812_with_intermediates(
    *args: Any,
    **kwargs: Any,
) -> Tuple[P1812Result, dict[str, float]]:
    """Evaluate ITU-R P.1812-8 and return both ``P1812Result`` and intermediates.

    Private helper for white-box parity tests against upstream ``Py1812``.
    Accepts the same arguments as :func:`p1812_path_loss`.
    """
    inp = _validate_inputs(*args, **kwargs)
    result, intermediates = _evaluate_p1812(inp, collect_intermediates=True)
    assert intermediates is not None
    return result, intermediates


def p1812_path_loss(
    distances_km: ArrayLike,
    elevations_m: ArrayLike,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    *,
    time_pct: float = 50.0,
    location_pct: float = 50.0,
    sigma_location_db: float = 0.0,
    polarization: P1812Polarization = "V",
    clutter_heights_m: Optional[ArrayLike] = None,
    zone: Optional[ArrayLike] = None,
    dct_km: float = 500.0,
    dcr_km: float = 500.0,
    dn: Optional[float] = None,
    n0: Optional[float] = None,
    tx_power_kw: float = 1.0,
    tx_gain_dbi: float = 0.0,
    rx_gain_dbi: float = 0.0,
    flag4: bool = False,
) -> P1812Result:
    """Compute ITU-R P.1812-8 basic transmission loss and field strength for one profile.

    Parameters
    ----------
    distances_km : array-like
        1D strictly increasing cumulative distances from TX in km, starting at
        ``0.0`` with length ``>= 5``. Paths shorter than ``0.25`` km emit a
        ``UserWarning`` because ITU-R P.1812-8 Table 1 specifies a 0.25 km
        lower bound.
    elevations_m : array-like
        1D terrain height ``h`` AMSL in meters (with SRTM, surface-model
        elevation used as ``h``), matching ``distances_km``.
    tx_height_m : float
        TX antenna center height above ground level (m), within ``[1, 3000]``.
    rx_height_m : float
        RX antenna center height above ground level (m), within ``[1, 3000]``.
    frequency_mhz : float
        Carrier frequency in MHz, within ``[30, 6000]``.
    tx_lat, tx_lon : float
        TX WGS84 coordinates in decimal degrees (``lat`` in ``[-80, 80]``,
        ``lon`` in ``[-180, 180]``).
    rx_lat, rx_lon : float
        RX WGS84 coordinates in decimal degrees (``lat`` in ``[-80, 80]``,
        ``lon`` in ``[-180, 180]``).
    time_pct : float, default=50.0
        Time percentage not exceeded (%), within ``[1, 50]``.
    location_pct : float, default=50.0
        Location percentage not exceeded (%), within ``(0, 100)``. Accepts the
        open interval ``(0, 100)``, wider than ITU-R P.1812-8 Table 1's 1% to
        99% range, matching upstream ``Py1812``.
    sigma_location_db : float, default=0.0
        Location variability standard deviation in dB (``>= 0``).
    polarization : {"H", "V"}, default="V"
        Signal polarization.
    clutter_heights_m : array-like, optional
        1D non-negative representative clutter heights (m) matching
        ``distances_km``. Added to interior points only (indices ``1`` through
        ``n - 2``); endpoints ``0`` and ``-1`` stay at terrain height ``h`` per
        ITU-R P.1812-8 Section 3.2.1. Defaults to ``None`` (no added clutter).
        When ``frequency_mhz >= 3000.0`` and ``clutter_heights_m is None``, a
        ``UserWarning`` is emitted; pass an explicit array (including zeros) to
        silence it.
    zone : array-like, optional
        1D radio-climatic zone codes matching ``distances_km`` with values in
        ``{1, 3, 4}`` (1=sea, 3=coastal land, 4=inland). Defaults to ``None``,
        which treats the entire path as inland (``4``) with
        ``dct_km = dcr_km = 500.0`` km. Per ITU-R P.1812-8 Section 3.3, that
        inland assumption does not model coastal or over-sea ducting; pass
        explicit ``zone``, ``dct_km``, and ``dcr_km`` for coastal or maritime
        paths.
    dct_km, dcr_km : float, default=500.0
        Land distances from TX and RX to the coast (km, ``>= 0``). Each is
        automatically set to ``0.0`` if the corresponding endpoint has
        ``zone == 1``.
    dn : float, optional
        Positive 1 km median vertical refractivity lapse rate ``DN``
        (N-units/km, within ``(0, 157)``). When omitted, resolves via optional
        ``itur.models.itu453.DN1(mid_lat, mid_lon, 50)`` (negated) or
        climate-zone fallback.
    n0 : float, optional
        Sea-level surface refractivity ``N0`` (N-units). Defaults to ``325.0``.
    tx_power_kw : float, default=1.0
        Transmitter power in kW (``> 0``) used to scale ``field_strength_dbuv_m``.
    tx_gain_dbi, rx_gain_dbi : float, default=0.0
        TX and RX antenna gains (dBi) applied to ``field_strength_dbuv_m``.
    flag4 : bool, default=False
        If ``True``, use Attachment 4 analytical smooth-Earth Bullington method.

    Returns
    -------
    P1812Result
        Frozen dataclass containing basic transmission loss, scaled field
        strength, mechanism losses (including median diffraction ``ld50_db``),
        path type, and resolved ``DN`` / ``N0`` provenance.

    Raises
    ------
    ValueError
        If any input is non-finite or outside the valid ITU-R P.1812-8 domain.

    Warns
    -----
    UserWarning
        Emitted when ``frequency_mhz >= 3000.0`` and
        ``clutter_heights_m is None`` (a GigaSpatial heuristic, not an ITU-R
        P.1812-8 rule, noting that clutter should be supplied only with
        bare-earth ``h`` and that ``R = 0`` is recommended with SRTM; silenced
        by passing any explicit ``clutter_heights_m`` array including zeros),
        and when ``distances_km[-1] < 0.25`` km (below ITU-R P.1812-8 Table 1's
        lower path-length bound).
    """
    inp = _validate_inputs(
        distances_km=distances_km,
        elevations_m=elevations_m,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        frequency_mhz=frequency_mhz,
        tx_lat=tx_lat,
        tx_lon=tx_lon,
        rx_lat=rx_lat,
        rx_lon=rx_lon,
        time_pct=time_pct,
        location_pct=location_pct,
        sigma_location_db=sigma_location_db,
        polarization=polarization,
        clutter_heights_m=clutter_heights_m,
        zone=zone,
        dct_km=dct_km,
        dcr_km=dcr_km,
        dn=dn,
        n0=n0,
        tx_power_kw=tx_power_kw,
        tx_gain_dbi=tx_gain_dbi,
        rx_gain_dbi=rx_gain_dbi,
        flag4=flag4,
    )

    if inp.frequency_mhz >= _CLUTTER_WARNING_FREQUENCY_MHZ and not inp.clutter_provided:
        warnings.warn(
            f"p1812_path_loss called at {inp.frequency_mhz:g} MHz without "
            "clutter_heights_m (a GigaSpatial heuristic at >= 3000 MHz, not an "
            "ITU-R P.1812-8 rule). Supply clutter_heights_m only when h is "
            "bare-earth terrain; with SRTM (a surface model), R = 0 is the "
            "recommended input. Pass an explicit clutter_heights_m array "
            "(for example np.zeros_like(elevations_m)) to silence this warning.",
            UserWarning,
            stacklevel=2,
        )

    dtot = float(inp.d[-1])
    if dtot < _MIN_RECOMMENDED_DISTANCE_KM:
        warnings.warn(
            f"Path length {dtot:.4g} km is shorter than 0.25 km, the lower bound "
            "of Recommendation ITU-R P.1812-8 Table 1.",
            UserWarning,
            stacklevel=2,
        )

    result, _ = _evaluate_p1812(inp, collect_intermediates=False)
    return result
