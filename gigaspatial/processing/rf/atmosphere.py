"""Optional ITU-R atmospheric lookups via ``itur`` with tri-state skip handling.

Provides lazy wrappers around optional ``itur`` digital maps for:
- ITU-R P.453 1% point refractivity gradient in the lowest 65 m (``DN65``)
- ITU-R P.676 gaseous attenuation on terrestrial paths
- ITU-R P.837 0.01% point rainfall rate (``R_0.01``)

Importing this module never imports ``itur`` eagerly and never imports
``gigaspatial.processing.elevation``.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Literal, Optional, Tuple
import warnings

import numpy as np

from gigaspatial.processing.rf._validation import (
    Polarization,
    validate_elevation_angle,
    validate_finite_scalar,
    validate_itu_frequency_mhz,
    validate_lat_lon,
    validate_non_negative_scalar,
    validate_polarization,
    validate_positive_scalar,
)
from gigaspatial.processing.rf.rain import compute_rain_loss_and_outage

RF_INSTALL_HINT: str = "pip install 'giga-spatial[rf]'"
HIGH_FREQUENCY_WARNING_MHZ: float = 10_000.0

GasSource = Literal["itu-r-p676", "skipped"]
RainSource = Literal["explicit", "itu-r-p837", "skipped"]
GeoclimaticSource = Literal["explicit", "itu-r-p453", "climate_zone_fallback"]

# Conservative climate-zone point refractivity gradient in the lowest 65 m not
# exceeded for 1% of an average year (N-units/km, ITU-R P.453 / P.530).
# More negative values yield larger geoclimatic factors K (conservative).
_ZONE_DN65_1PCT: dict[str, float] = {
    "tropical": -250.0,
    "subtropical_dry": -220.0,
    "temperate": -200.0,
    "polar": -180.0,
}


@dataclass(frozen=True)
class GasAttenuationResult:
    """Resolved ITU-R P.676 gaseous attenuation and metadata flags.

    Attributes
    ----------
    gas_loss_db : float or None
        Gaseous attenuation in dB, or ``None`` when gaseous attenuation was
        skipped (never ``0.0`` for skipped lookups).
    skipped : bool
        ``True`` if gaseous attenuation was skipped.
    source : {"itu-r-p676", "skipped"}
        Origin of ``gas_loss_db``.
    """

    gas_loss_db: Optional[float]
    skipped: bool
    source: GasSource


@dataclass(frozen=True)
class RainOutageResult:
    """Resolved ITU-R P.838/P.530 rain attenuation, outage, and metadata flags.

    Attributes
    ----------
    rain_rate_mm_hr : float or None
        0.01% rainfall rate ``R_0.01`` (mm/h) used, or ``None`` if skipped.
    rain_loss_001_db : float or None
        ITU-R P.530 rain attenuation exceeded 0.01% of the time (dB), or
        ``None`` if skipped (never ``0.0`` for skipped lookups).
    p_rain : float or None
        Annual rain outage probability in ``[0, 1]``, or ``None`` if skipped
        (never ``0.0`` for skipped lookups).
    skipped : bool
        ``True`` if rain attenuation and outage were skipped.
    multipath_only : bool
        ``True`` when rain outage was skipped so downstream availability is
        computed from multipath fading alone.
    source : {"explicit", "itu-r-p837", "skipped"}
        Origin of the rainfall rate used.
    """

    rain_rate_mm_hr: Optional[float]
    rain_loss_001_db: Optional[float]
    p_rain: Optional[float]
    skipped: bool
    multipath_only: bool
    source: RainSource


def _get_itur_model(model_name: str) -> Optional[Any]:
    """Lazily load ``itur.models.<model_name>``, or return ``None`` if ``itur`` is absent."""
    try:
        itur_pkg = importlib.import_module("itur")
    except ImportError:
        return None
    if itur_pkg is None:
        return None
    models = getattr(itur_pkg, "models", None)
    if models is not None and hasattr(models, model_name):
        return getattr(models, model_name)
    try:
        return importlib.import_module(f"itur.models.{model_name}")
    except ImportError:
        return None


def _to_float(value: Any, label: str) -> float:
    """Extract a finite Python float from a scalar or astropy Quantity."""
    raw = getattr(value, "value", value)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"Expected scalar value for {label}, got shape {arr.shape}.")
    result = float(arr.reshape(()))
    if not np.isfinite(result):
        raise ValueError(f"Non-finite value returned for {label}: {result!r}.")
    return result


def _validate_tristate(flag: Optional[bool], name: str) -> Optional[bool]:
    if flag is not None and not isinstance(flag, bool):
        raise ValueError(f"{name} must be None, True, or False; got {flag!r}.")
    return flag


def _classify_climate_zone(lat: float, lon: float) -> str:
    """Classify coordinates into broad ITU climate zones without importing elevation."""
    abs_lat = abs(lat)
    if abs_lat >= 60.0:
        return "polar"
    if abs_lat >= 35.0:
        return "temperate"
    if abs_lat >= 23.0:
        lon_norm = lon % 360.0
        sahara_middle_east = lon_norm >= 340.0 or lon_norm <= 60.0
        australian_interior = 115.0 <= lon_norm <= 155.0 and lat < 0.0
        atacama = 282.0 <= lon_norm <= 292.0 and lat < 0.0
        if sahara_middle_east or australian_interior or atacama:
            return "subtropical_dry"
        return "temperate"
    return "tropical"


def resolve_refractivity_gradient_1pct(
    lat: float,
    lon: float,
    *,
    allow_fallback: bool = True,
) -> Tuple[float, Literal["itu-r-p453", "climate_zone_fallback"]]:
    """Resolve 1% refractivity gradient ``dN1`` and its data source."""
    lat_val, lon_val = validate_lat_lon(lat, lon)
    itu453 = _get_itur_model("itu453")
    if itu453 is not None:
        return (
            _to_float(itu453.DN65(lat_val, lon_val, 1), "ITU-R P.453 DN65(1%)"),
            "itu-r-p453",
        )

    if not allow_fallback:
        raise ImportError(
            "ITU-R P.453 refractivity gradient lookup requires the optional 'itur' "
            f"package. Install it with: {RF_INSTALL_HINT}"
        )

    return _ZONE_DN65_1PCT[_classify_climate_zone(lat_val, lon_val)], "climate_zone_fallback"


def refractivity_gradient_1pct(
    lat: float,
    lon: float,
    *,
    allow_fallback: bool = True,
) -> float:
    """Look up the 1% vertical refractivity gradient in the lowest 65 m (N-units/km).

    Uses ``itur.models.itu453.DN65(lat, lon, 1)`` when ``itur`` is installed,
    and falls back to a conservative climate-zone estimate when ``itur`` is
    absent and ``allow_fallback=True``.

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees within ``[-90, 90]``.
    lon : float
        Longitude in decimal degrees within ``[-180, 180]``.
    allow_fallback : bool, default=True
        If ``True``, return a conservative climate-zone gradient when ``itur``
        is not installed. If ``False``, raise ``ImportError`` with an install
        hint.

    Returns
    -------
    float
        Point refractivity gradient ``dN1`` in the lowest 65 m not exceeded
        for 1% of an average year (N-units/km, typically negative).
    """
    dn1, _ = resolve_refractivity_gradient_1pct(
        lat, lon, allow_fallback=allow_fallback
    )
    return dn1


def _validate_gas_inputs(
    distance_km: float,
    frequency_mhz: float,
    elevation_angle_deg: float,
    water_vapor_density_g_m3: float,
    pressure_hpa: float,
    temperature_k: float,
) -> Tuple[float, float, float, float, float, float]:
    d_km = validate_positive_scalar(distance_km, "distance_km")
    freq_mhz = validate_itu_frequency_mhz(frequency_mhz)
    el_deg = validate_elevation_angle(elevation_angle_deg)
    rho = validate_non_negative_scalar(
        water_vapor_density_g_m3, "water_vapor_density_g_m3"
    )
    press = validate_positive_scalar(pressure_hpa, "pressure_hpa")
    temp = validate_positive_scalar(temperature_k, "temperature_k")
    return d_km, freq_mhz, el_deg, rho, press, temp


def _compute_gaseous_attenuation_itur(
    itu676: Any,
    d_km: float,
    freq_mhz: float,
    el_deg: float,
    rho: float,
    press: float,
    temp: float,
) -> float:
    loss_qty = itu676.gaseous_attenuation_terrestrial_path(
        d_km, freq_mhz / 1000.0, el_deg, rho, press, temp, "exact"
    )
    return max(0.0, _to_float(loss_qty, "ITU-R P.676 gaseous attenuation"))


def _lookup_rainfall_rate_itur(itu837: Any, lat_val: float, lon_val: float) -> float:
    rate_qty = itu837.rainfall_rate(lat_val, lon_val, 0.01)
    return max(0.0, _to_float(rate_qty, "ITU-R P.837 rainfall rate R_0.01"))


def gaseous_attenuation(
    distance_km: float,
    frequency_mhz: float,
    *,
    elevation_angle_deg: float = 0.0,
    water_vapor_density_g_m3: float = 7.5,
    pressure_hpa: float = 1013.25,
    temperature_k: float = 288.15,
) -> float:
    """Compute ITU-R P.676 gaseous attenuation on a terrestrial path in dB via ``itur``.

    Uses ``itur.models.itu676.gaseous_attenuation_terrestrial_path`` in exact
    line-by-line mode (valid across 1-1000 GHz and smooth at sub-GHz
    frequencies without elevation-angle approximation warnings).

    Parameters
    ----------
    distance_km : float
        Path length in kilometers (finite, > 0).
    frequency_mhz : float
        Carrier frequency in MHz (finite, > 0, <= 1,000,000 MHz).
    elevation_angle_deg : float, default=0.0
        Path elevation angle in degrees within ``[-90, 90]``.
    water_vapor_density_g_m3 : float, default=7.5
        Surface water vapor density in g/m^3 (standard atmosphere = 7.5).
    pressure_hpa : float, default=1013.25
        Total atmospheric pressure in hPa (standard atmosphere = 1013.25).
    temperature_k : float, default=288.15
        Atmospheric temperature in Kelvin (standard atmosphere = 288.15 K).

    Returns
    -------
    float
        Total gaseous attenuation along the path in non-negative dB.

    Raises
    ------
    ImportError
        If the optional ``itur`` package is not installed.
    """
    d_km, freq_mhz, el_deg, rho, press, temp = _validate_gas_inputs(
        distance_km=distance_km,
        frequency_mhz=frequency_mhz,
        elevation_angle_deg=elevation_angle_deg,
        water_vapor_density_g_m3=water_vapor_density_g_m3,
        pressure_hpa=pressure_hpa,
        temperature_k=temperature_k,
    )
    itu676 = _get_itur_model("itu676")
    if itu676 is None:
        raise ImportError(
            "ITU-R P.676 gaseous attenuation requires the optional 'itur' "
            f"package. Install it with: {RF_INSTALL_HINT}"
        )
    return _compute_gaseous_attenuation_itur(
        itu676, d_km, freq_mhz, el_deg, rho, press, temp
    )


def rainfall_rate_001(lat: float, lon: float) -> float:
    """Look up ITU-R P.837 0.01% point rainfall rate ``R_0.01`` (mm/h) via ``itur``.

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees within ``[-90, 90]``.
    lon : float
        Longitude in decimal degrees within ``[-180, 180]``.

    Returns
    -------
    float
        Rainfall rate exceeded 0.01% of an average year in mm/h (>= 0.0).

    Raises
    ------
    ImportError
        If the optional ``itur`` package is not installed.
    """
    lat_val, lon_val = validate_lat_lon(lat, lon)
    itu837 = _get_itur_model("itu837")
    if itu837 is None:
        raise ImportError(
            "ITU-R P.837 rainfall rate lookup requires the optional 'itur' "
            f"package. Install it with: {RF_INSTALL_HINT}"
        )
    return _lookup_rainfall_rate_itur(itu837, lat_val, lon_val)


def _warn_if_high_frequency_skipped(
    frequency_mhz: float,
    term: Literal["gaseous attenuation", "rain attenuation"],
    reason: str,
) -> None:
    """Emit a ``UserWarning`` when gas or rain attenuation is skipped at >= 10 GHz."""
    if frequency_mhz < HIGH_FREQUENCY_WARNING_MHZ:
        return

    freq_ghz = frequency_mhz / 1000.0
    if reason == "itur not installed":
        if term == "rain attenuation":
            guidance = (
                f"Install optional support with {RF_INSTALL_HINT} or supply an "
                "explicit rain_rate_mm_hr."
            )
        else:
            guidance = f"Install optional support with {RF_INSTALL_HINT}."
        message = (
            f"Skipping {term} at {freq_ghz:.2f} GHz ({reason}). "
            f"At frequencies >= 10 GHz, {term} can materially affect link "
            f"margin and availability. {guidance}"
        )
    else:
        message = (
            f"Skipping {term} at {freq_ghz:.2f} GHz ({reason}). "
            f"At frequencies >= 10 GHz, {term} can materially affect link "
            "margin and availability."
        )
    warnings.warn(message, UserWarning, stacklevel=3)


def _skipped_gas_result(frequency_mhz: float, reason: str) -> GasAttenuationResult:
    _warn_if_high_frequency_skipped(frequency_mhz, "gaseous attenuation", reason)
    return GasAttenuationResult(gas_loss_db=None, skipped=True, source="skipped")


def _skipped_rain_result(frequency_mhz: float, reason: str) -> RainOutageResult:
    _warn_if_high_frequency_skipped(frequency_mhz, "rain attenuation", reason)
    return RainOutageResult(
        rain_rate_mm_hr=None,
        rain_loss_001_db=None,
        p_rain=None,
        skipped=True,
        multipath_only=True,
        source="skipped",
    )


def resolve_gaseous_attenuation(
    distance_km: float,
    frequency_mhz: float,
    *,
    include_gas: Optional[bool] = None,
    elevation_angle_deg: float = 0.0,
    water_vapor_density_g_m3: float = 7.5,
    pressure_hpa: float = 1013.25,
    temperature_k: float = 288.15,
) -> GasAttenuationResult:
    """Resolve ITU-R P.676 gaseous attenuation with tri-state ``include_gas`` handling.

    - ``include_gas=None``: compute via ``itur`` if installed, otherwise skip.
    - ``include_gas=True``: require ``itur`` and raise ``ImportError`` with an
      install hint if unavailable.
    - ``include_gas=False``: skip even when ``itur`` is installed.

    Skipped lookups return ``gas_loss_db=None`` (never ``0.0``) with
    ``skipped=True`` and emit a ``UserWarning`` when ``frequency_mhz >= 10000.0``.
    """
    flag = _validate_tristate(include_gas, "include_gas")
    d_km, freq_mhz, el_deg, rho, press, temp = _validate_gas_inputs(
        distance_km=distance_km,
        frequency_mhz=frequency_mhz,
        elevation_angle_deg=elevation_angle_deg,
        water_vapor_density_g_m3=water_vapor_density_g_m3,
        pressure_hpa=pressure_hpa,
        temperature_k=temperature_k,
    )

    if flag is False:
        return _skipped_gas_result(freq_mhz, "include_gas=False")

    itu676 = _get_itur_model("itu676")
    if itu676 is None:
        if flag is True:
            raise ImportError(
                "include_gas=True requires the optional 'itur' package for "
                f"ITU-R P.676 gaseous attenuation. Install it with: {RF_INSTALL_HINT}"
            )
        return _skipped_gas_result(freq_mhz, "itur not installed")

    loss_db = _compute_gaseous_attenuation_itur(
        itu676, d_km, freq_mhz, el_deg, rho, press, temp
    )
    return GasAttenuationResult(gas_loss_db=loss_db, skipped=False, source="itu-r-p676")


def resolve_rain_outage(
    fade_margin_db: float,
    distance_km: float,
    frequency_mhz: float,
    *,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    include_rain: Optional[bool] = None,
    rain_rate_mm_hr: Optional[float] = None,
    polarization: Polarization = "V",
    elevation_angle_deg: float = 0.0,
) -> RainOutageResult:
    """Resolve ITU-R P.838/P.530 rain attenuation and outage with tri-state ``include_rain``.

    - ``include_rain=None``: use explicit ``rain_rate_mm_hr`` if supplied, else
      look up ``R_0.01`` via ``itur`` P.837 if both ``itur`` and ``lat``/``lon``
      are available, else skip.
    - ``include_rain=True``: use explicit ``rain_rate_mm_hr`` if supplied (no
      ``itur`` needed), else require ``itur`` P.837 and ``lat``/``lon`` (raising
      ``ImportError`` with an install hint if ``itur`` is absent or
      ``ValueError`` if coordinates are omitted).
    - ``include_rain=False``: skip even when ``itur`` or ``rain_rate_mm_hr`` is
      available.

    Skipped lookups return ``rain_loss_001_db=None`` and ``p_rain=None``
    (never ``0.0``), set ``skipped=True`` and ``multipath_only=True``, and emit
    a ``UserWarning`` when ``frequency_mhz >= 10000.0``.
    """
    flag = _validate_tristate(include_rain, "include_rain")
    margin = validate_finite_scalar(fade_margin_db, "fade_margin_db")
    d_km = validate_positive_scalar(distance_km, "distance_km")
    freq_mhz = validate_itu_frequency_mhz(frequency_mhz)
    validate_polarization(polarization)
    el_deg = validate_elevation_angle(elevation_angle_deg)
    validated_rate = (
        validate_non_negative_scalar(rain_rate_mm_hr, "rain_rate_mm_hr")
        if rain_rate_mm_hr is not None
        else None
    )

    if flag is False:
        return _skipped_rain_result(freq_mhz, "include_rain=False")

    if validated_rate is not None:
        source: RainSource = "explicit"
        rate_mm_hr = validated_rate
    else:
        itu837 = _get_itur_model("itu837")
        if itu837 is None:
            if flag is True:
                raise ImportError(
                    "include_rain=True without an explicit rain_rate_mm_hr requires "
                    "the optional 'itur' package for ITU-R P.837 rainfall lookup. "
                    f"Install it with: {RF_INSTALL_HINT}"
                )
            return _skipped_rain_result(freq_mhz, "itur not installed")
        if lat is None or lon is None:
            if flag is True:
                raise ValueError(
                    "lat and lon are required to look up ITU-R P.837 rainfall rate "
                    "when rain_rate_mm_hr is not provided."
                )
            return _skipped_rain_result(freq_mhz, "lat/lon not provided")
        lat_val, lon_val = validate_lat_lon(lat, lon)
        rate_mm_hr = _lookup_rainfall_rate_itur(itu837, lat_val, lon_val)
        source = "itu-r-p837"

    rain_loss_001_db, p_rain = compute_rain_loss_and_outage(
        fade_margin_db=margin,
        distance_km=d_km,
        frequency_mhz=freq_mhz,
        rain_rate_mm_hr=rate_mm_hr,
        polarization=polarization,
        elevation_angle_deg=el_deg,
    )
    return RainOutageResult(
        rain_rate_mm_hr=rate_mm_hr,
        rain_loss_001_db=rain_loss_001_db,
        p_rain=p_rain,
        skipped=False,
        multipath_only=False,
        source=source,
    )
