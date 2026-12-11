"""Point-to-point RF link-budget configuration, result, and analyzer.

Composes ``LOSAnalyzer`` from ``gigaspatial.processing.elevation`` with the
pure-NumPy ITU-R P.525, P.526-15, P.838, and P.530 propagation models and
optional ``itur`` atmospheric lookups in ``gigaspatial.processing.rf``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.handlers.nasa.srtm import NasaSRTMDownloader
from gigaspatial.processing.elevation.los_analyzer import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    LOSResult,
)
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.rf._validation import (
    MAX_ITU_FREQUENCY_MHZ,
    Polarization,
    validate_non_negative_scalar,
    validate_positive_scalar,
)
from gigaspatial.processing.rf.atmosphere import (
    resolve_gaseous_attenuation,
    resolve_rain_outage,
)
from gigaspatial.processing.rf.diffraction import (
    delta_bullington_diffraction,
    single_knife_edge_diffraction,
)
from gigaspatial.processing.rf.free_space import free_space_path_loss
from gigaspatial.processing.rf.multipath import compute_multipath_outage_and_source

DiffractionModel = Literal["delta_bullington", "knife_edge"]
LinkStatus = Literal["clear", "marginal", "blocked"]


class RadioConfig(BaseModel):
    """Hardware and carrier specification for a point-to-point radio link.

    Parameters
    ----------
    frequency_mhz : float
        Carrier frequency in MHz (strictly positive, <= 1,000,000 MHz).
    tx_power_dbm : float
        Transmitter output power in dBm.
    tx_gain_dbi : float
        Transmitter antenna gain in dBi.
    rx_gain_dbi : float
        Receiver antenna gain in dBi.
    tx_loss_db : float, default=0.0
        Transmitter feeder/connector loss in dB (>= 0).
    rx_loss_db : float, default=0.0
        Receiver feeder/connector loss in dB (>= 0).
    rx_sensitivity_dbm : float
        Receiver minimum usable signal threshold in dBm.
    polarization : {"H", "V", "C"}, default="V"
        Wave polarization: horizontal (``"H"``), vertical (``"V"``), or
        circular (``"C"``).
    """

    model_config = ConfigDict(extra="forbid")

    frequency_mhz: float = Field(
        ..., gt=0.0, le=MAX_ITU_FREQUENCY_MHZ, allow_inf_nan=False
    )
    tx_power_dbm: float = Field(..., allow_inf_nan=False)
    tx_gain_dbi: float = Field(..., allow_inf_nan=False)
    rx_gain_dbi: float = Field(..., allow_inf_nan=False)
    tx_loss_db: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    rx_loss_db: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    rx_sensitivity_dbm: float = Field(..., allow_inf_nan=False)
    polarization: Polarization = "V"


class LinkBudgetConfig(BaseModel):
    """Analysis settings for point-to-point link-budget evaluation.

    Parameters
    ----------
    diffraction : {"delta_bullington", "knife_edge"}, default="delta_bullington"
        ITU-R P.526-15 diffraction model applied to terrain profiles.
    include_gas : bool or None, default=None
        Tri-state ITU-R P.676 gaseous attenuation toggle: ``None`` uses
        ``itur`` when available and skips otherwise, ``True`` requires
        ``itur``, and ``False`` skips even if ``itur`` is installed.
    include_rain : bool or None, default=None
        Tri-state ITU-R P.838/P.530 rain outage toggle: ``None`` uses explicit
        ``rain_rate_mm_hr`` or ``itur`` P.837 when available and skips
        otherwise, ``True`` requires either explicit ``rain_rate_mm_hr`` or
        ``itur``, and ``False`` skips even when available.
    rain_rate_mm_hr : float or None, default=None
        Optional explicit 0.01% point rainfall rate ``R_0.01`` in mm/h (>= 0).
        Bypasses ``itur`` P.837 lookup when provided.
    geoclimatic_factor : float or None, default=None
        Optional explicit ITU-R P.530 geoclimatic factor ``K`` (> 0).
    target_availability_pct : float, default=99.9
        Minimum annual availability percentage required for a ``"clear"``
        verdict (within ``[0, 100]``).
    min_fade_margin_db : float, default=10.0
        Minimum clear-air fade margin in dB required for a ``"clear"``
        verdict (>= 0).
    los_config : LOSAnalyzerConfig or None, default=None
        Optional configuration forwarded to the composed ``LOSAnalyzer``.
    """

    model_config = ConfigDict(extra="forbid")

    diffraction: DiffractionModel = "delta_bullington"
    include_gas: Optional[bool] = None
    include_rain: Optional[bool] = None
    rain_rate_mm_hr: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    geoclimatic_factor: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )
    target_availability_pct: float = Field(
        default=99.9, ge=0.0, le=100.0, allow_inf_nan=False
    )
    min_fade_margin_db: float = Field(default=10.0, ge=0.0, allow_inf_nan=False)
    los_config: Optional[LOSAnalyzerConfig] = None


@dataclass(frozen=True)
class LinkBudgetResult:
    """Immutable result of a single point-to-point RF link-budget analysis.

    Attributes
    ----------
    fspl_db : float
        ITU-R P.525 free-space path loss in dB.
    diffraction_loss_db : float
        ITU-R P.526-15 terrain diffraction loss in dB.
    gas_loss_db : float or None
        ITU-R P.676 gaseous attenuation in dB, or ``None`` when skipped.
    rain_loss_001_db : float or None
        ITU-R P.530 rain attenuation exceeded 0.01% of the time in dB, or
        ``None`` when rain modeling was skipped. Excluded from ``path_loss_db``.
    path_loss_db : float
        Clear-air path loss in dB:
        ``fspl_db + diffraction_loss_db + (gas_loss_db or 0.0)``.
    rx_power_dbm : float
        Clear-air received signal level at the receiver input in dBm.
    fade_margin_db : float
        Clear-air fade margin ``rx_power_dbm - rx_sensitivity_dbm`` in dB.
    p_multipath : float
        Annual ITU-R P.530 multipath fade outage probability in ``[0, 1]``.
    p_rain : float or None
        Annual ITU-R P.530 rain outage probability in ``[0, 1]``, or ``None``
        when rain modeling was skipped.
    availability_pct : float
        Estimated annual link availability percentage in ``[0, 100]``.
    status : {"clear", "marginal", "blocked"}
        Three-tier operational link verdict.
    los_result : LOSResult
        Underlying dual-state geometric and Fresnel clearance result.
    metadata : dict
        Audit metadata recording model settings, resolved k-factors, and
        whether atmospheric terms or rain availability were skipped.
    """

    fspl_db: float
    diffraction_loss_db: float
    gas_loss_db: Optional[float]
    rain_loss_001_db: Optional[float]
    path_loss_db: float
    rx_power_dbm: float
    fade_margin_db: float
    p_multipath: float
    p_rain: Optional[float]
    availability_pct: float
    status: LinkStatus
    los_result: LOSResult
    metadata: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        """Return a concise summary dictionary of the link-budget result."""
        distance_km = float(
            self.metadata.get(
                "distance_km",
                self.los_result.profile["distance_km"].iloc[-1],
            )
        )
        return {
            "status": self.status,
            "distance_km": round(distance_km, 3),
            "frequency_mhz": self.los_result.frequency_mhz,
            "fspl_db": round(self.fspl_db, 2),
            "diffraction_loss_db": round(self.diffraction_loss_db, 2),
            "gas_loss_db": (
                round(self.gas_loss_db, 2) if self.gas_loss_db is not None else None
            ),
            "rain_loss_001_db": (
                round(self.rain_loss_001_db, 2)
                if self.rain_loss_001_db is not None
                else None
            ),
            "path_loss_db": round(self.path_loss_db, 2),
            "rx_power_dbm": round(self.rx_power_dbm, 2),
            "fade_margin_db": round(self.fade_margin_db, 2),
            "p_multipath": self.p_multipath,
            "p_rain": self.p_rain,
            "availability_pct": round(self.availability_pct, 5),
            "is_visual_los": self.los_result.is_visual_los,
            "passes_worst_case_clearance": self.los_result.passes_worst_case_clearance,
            "gas_skipped": self.metadata.get("gas_skipped"),
            "rain_skipped": self.metadata.get("rain_skipped"),
            "availability_multipath_only": self.metadata.get(
                "availability_multipath_only"
            ),
        }


def _resolve_config(
    config: Optional[LinkBudgetConfig],
    config_kwargs: dict[str, Any],
) -> LinkBudgetConfig:
    if config is not None and config_kwargs:
        raise ValueError(
            "Cannot pass both 'config' and keyword config overrides to LinkBudgetAnalyzer."
        )
    if config is not None:
        return config
    return LinkBudgetConfig(**config_kwargs)


class LinkBudgetAnalyzer:
    """Point-to-point RF link-budget analyzer composing ``LOSAnalyzer``.

    Computes ITU-R P.525 free-space path loss, ITU-R P.526-15 terrain
    diffraction, optional ITU-R P.676 gaseous attenuation, clear-air received
    power and fade margin, ITU-R P.530 multipath and rain outage probabilities,
    annual availability, and a three-tier ``"clear"`` / ``"marginal"`` /
    ``"blocked"`` verdict.

    Antenna heights (``tx_height_m`` and ``rx_height_m``) and ``radio`` are
    call-time parameters so one analyzer instance (and its underlying SRTM
    tile cache) can be reused across many links.
    """

    logger = global_config.get_logger(__name__)

    def __init__(
        self,
        srtm_directory: Union[str, Path] = global_config.get_path(
            "nasa_srtm", "bronze"
        ),
        downloader: Optional[NasaSRTMDownloader] = None,
        cache_size: int = 10,
        data_store: Optional[DataStore] = None,
        config: Optional[LinkBudgetConfig] = None,
        logger: Any = None,
        **config_kwargs: Any,
    ) -> None:
        self.config = _resolve_config(config, config_kwargs)
        self.logger = logger or self.logger
        self.los_analyzer = LOSAnalyzer(
            srtm_directory=srtm_directory,
            downloader=downloader,
            cache_size=cache_size,
            data_store=data_store,
            config=self.config.los_config,
            logger=self.logger,
        )
        self.logger.debug("LinkBudgetAnalyzer initialized with config: %s", self.config)

    @classmethod
    def from_los_analyzer(
        cls,
        los_analyzer: LOSAnalyzer,
        config: Optional[LinkBudgetConfig] = None,
        logger: Any = None,
        **config_kwargs: Any,
    ) -> "LinkBudgetAnalyzer":
        """Construct a ``LinkBudgetAnalyzer`` composing an existing ``LOSAnalyzer``.

        Raises ``ValueError`` if an explicit ``config.los_config`` (or
        ``los_config`` keyword argument) conflicts with ``los_analyzer.config``.
        """
        if not isinstance(los_analyzer, LOSAnalyzer):
            raise TypeError(
                f"los_analyzer must be a LOSAnalyzer, got {type(los_analyzer).__name__}."
            )
        resolved_cfg = _resolve_config(config, config_kwargs)
        if (
            resolved_cfg.los_config is not None
            and resolved_cfg.los_config != los_analyzer.config
        ):
            raise ValueError(
                "Explicit config.los_config conflicts with the supplied "
                "LOSAnalyzer.config. Omit los_config or pass a matching "
                "LOSAnalyzerConfig."
            )

        instance = cls.__new__(cls)
        instance.config = resolved_cfg
        instance.los_analyzer = los_analyzer
        instance.logger = logger or cls.logger
        instance.logger.debug(
            "LinkBudgetAnalyzer created from existing LOSAnalyzer with config: %s",
            instance.config,
        )
        return instance

    @classmethod
    def from_manager(
        cls,
        manager: SRTMManager,
        config: Optional[LinkBudgetConfig] = None,
        logger: Any = None,
        **config_kwargs: Any,
    ) -> "LinkBudgetAnalyzer":
        """Construct a ``LinkBudgetAnalyzer`` sharing an existing ``SRTMManager``."""
        resolved_cfg = _resolve_config(config, config_kwargs)
        resolved_logger = logger or cls.logger
        los_analyzer = LOSAnalyzer.from_manager(
            manager=manager,
            config=resolved_cfg.los_config,
            logger=resolved_logger,
        )
        return cls.from_los_analyzer(
            los_analyzer=los_analyzer,
            config=resolved_cfg,
            logger=resolved_logger,
        )

    @property
    def manager(self) -> SRTMManager:
        """Underlying ``SRTMManager`` owned by the composed ``LOSAnalyzer``."""
        return self.los_analyzer.manager

    def analyze(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        radio: RadioConfig,
        tx_height_m: float = 10.0,
        rx_height_m: float = 10.0,
        num_points: int = 200,
    ) -> LinkBudgetResult:
        """Fetch an SRTM elevation profile and compute the point-to-point link budget.

        Parameters
        ----------
        start_lat : float
            Transmitter latitude in decimal degrees.
        start_lon : float
            Transmitter longitude in decimal degrees.
        end_lat : float
            Receiver latitude in decimal degrees.
        end_lon : float
            Receiver longitude in decimal degrees.
        radio : RadioConfig
            Hardware and carrier specification for the link.
        tx_height_m : float, default=10.0
            Transmitter antenna height above ground level (AGL) in meters.
        rx_height_m : float, default=10.0
            Receiver antenna height above ground level (AGL) in meters.
        num_points : int, default=200
            Number of elevation profile sample points along the path.

        Returns
        -------
        LinkBudgetResult
            Frozen link-budget result for the link.
        """
        profile = self.manager.get_elevation_profile(
            start_lat=start_lat,
            start_lon=start_lon,
            end_lat=end_lat,
            end_lon=end_lon,
            num_points=num_points,
        )
        return self.analyze_profile(
            profile=profile,
            radio=radio,
            tx_height_m=tx_height_m,
            rx_height_m=rx_height_m,
        )

    def analyze_profile(
        self,
        profile: pd.DataFrame,
        radio: RadioConfig,
        tx_height_m: float = 10.0,
        rx_height_m: float = 10.0,
    ) -> LinkBudgetResult:
        """Evaluate a point-to-point RF link budget over an elevation profile.

        Parameters
        ----------
        profile : pd.DataFrame
            Elevation profile with columns ``distance_km``, ``latitude``,
            ``longitude``, and ``elevation``.
        radio : RadioConfig
            Hardware and carrier specification for the link.
        tx_height_m : float, default=10.0
            Transmitter antenna height above ground level (AGL) in meters.
        rx_height_m : float, default=10.0
            Receiver antenna height above ground level (AGL) in meters.

        Returns
        -------
        LinkBudgetResult
            Frozen link-budget result with clear-air path loss, fade margin,
            availability, status verdict, underlying ``LOSResult``, and metadata.
        """
        if not isinstance(radio, RadioConfig):
            raise TypeError(f"radio must be a RadioConfig, got {type(radio).__name__}.")
        tx_h = validate_non_negative_scalar(tx_height_m, "tx_height_m")
        rx_h = validate_non_negative_scalar(rx_height_m, "rx_height_m")

        LOSAnalyzer._validate_profile(profile)
        raw_distances = np.asarray(profile["distance_km"].to_numpy(), dtype=np.float64)
        total_distance_km = validate_positive_scalar(
            float(raw_distances[-1]), "total_distance_km"
        )

        los_result = self.los_analyzer.analyze_profile(
            profile=profile,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            frequency_mhz=radio.frequency_mhz,
        )

        distances_km = np.asarray(
            los_result.profile["distance_km"].to_numpy(), dtype=np.float64
        )
        elevations_m = np.asarray(
            los_result.profile["elevation"].to_numpy(), dtype=np.float64
        )
        lats = np.asarray(los_result.profile["latitude"].to_numpy(), dtype=np.float64)
        lons = np.asarray(los_result.profile["longitude"].to_numpy(), dtype=np.float64)

        mid_distance_km = total_distance_km / 2.0
        mid_lat = float(np.interp(mid_distance_km, distances_km, lats))
        mid_lon = float(np.interp(mid_distance_km, distances_km, lons))

        tx_elevation_m = float(elevations_m[0]) + tx_h
        rx_elevation_m = float(elevations_m[-1]) + rx_h
        elevation_angle_deg = float(los_result.elevation_angle_deg)

        fspl_db = float(free_space_path_loss(total_distance_km, radio.frequency_mhz))

        if self.config.diffraction == "delta_bullington":
            diffraction_loss_db = delta_bullington_diffraction(
                distances_km=distances_km,
                elevations_m=elevations_m,
                tx_height_m=tx_h,
                rx_height_m=rx_h,
                frequency_mhz=radio.frequency_mhz,
                k=los_result.k_factor_median,
                polarization=radio.polarization,
            )
        else:
            diffraction_loss_db = single_knife_edge_diffraction(
                distances_km=distances_km,
                elevations_m=elevations_m,
                tx_height_m=tx_h,
                rx_height_m=rx_h,
                frequency_mhz=radio.frequency_mhz,
                k=los_result.k_factor_median,
            )

        gas_result = resolve_gaseous_attenuation(
            distance_km=total_distance_km,
            frequency_mhz=radio.frequency_mhz,
            include_gas=self.config.include_gas,
            elevation_angle_deg=elevation_angle_deg,
        )
        gas_loss_db = gas_result.gas_loss_db

        # Clear-air path loss explicitly excludes rain attenuation.
        path_loss_db = float(
            fspl_db
            + diffraction_loss_db
            + (gas_loss_db if gas_loss_db is not None else 0.0)
        )
        rx_power_dbm = float(
            radio.tx_power_dbm
            + radio.tx_gain_dbi
            - radio.tx_loss_db
            - path_loss_db
            + radio.rx_gain_dbi
            - radio.rx_loss_db
        )
        fade_margin_db = float(rx_power_dbm - radio.rx_sensitivity_dbm)

        p_multipath, geoclimatic_source = compute_multipath_outage_and_source(
            fade_margin_db=fade_margin_db,
            distance_km=total_distance_km,
            frequency_mhz=radio.frequency_mhz,
            tx_elevation_m=tx_elevation_m,
            rx_elevation_m=rx_elevation_m,
            lat=mid_lat,
            lon=mid_lon,
            geoclimatic_factor=self.config.geoclimatic_factor,
        )

        rain_result = resolve_rain_outage(
            fade_margin_db=fade_margin_db,
            distance_km=total_distance_km,
            frequency_mhz=radio.frequency_mhz,
            lat=mid_lat,
            lon=mid_lon,
            include_rain=self.config.include_rain,
            rain_rate_mm_hr=self.config.rain_rate_mm_hr,
            polarization=radio.polarization,
            elevation_angle_deg=elevation_angle_deg,
        )
        rain_loss_001_db = rain_result.rain_loss_001_db
        p_rain = rain_result.p_rain

        p_total = float(
            np.clip(
                p_multipath + (p_rain if p_rain is not None else 0.0),
                0.0,
                1.0,
            )
        )
        availability_pct = float(np.clip((1.0 - p_total) * 100.0, 0.0, 100.0))

        status = self._classify_status(
            fade_margin_db=fade_margin_db,
            availability_pct=availability_pct,
            passes_worst_case_clearance=los_result.passes_worst_case_clearance,
        )

        metadata: dict[str, Any] = {
            "distance_km": total_distance_km,
            "frequency_mhz": radio.frequency_mhz,
            "polarization": radio.polarization,
            "diffraction_model": self.config.diffraction,
            "k_factor_median": los_result.k_factor_median,
            "k_factor_min": los_result.k_factor_min,
            "gas_skipped": gas_result.skipped,
            "gas_source": gas_result.source,
            "rain_skipped": rain_result.skipped,
            "rain_source": rain_result.source,
            "rain_rate_mm_hr": rain_result.rain_rate_mm_hr,
            "availability_multipath_only": rain_result.multipath_only,
            "geoclimatic_source": geoclimatic_source,
            "target_availability_pct": self.config.target_availability_pct,
            "min_fade_margin_db": self.config.min_fade_margin_db,
        }

        return LinkBudgetResult(
            fspl_db=fspl_db,
            diffraction_loss_db=diffraction_loss_db,
            gas_loss_db=gas_loss_db,
            rain_loss_001_db=rain_loss_001_db,
            path_loss_db=path_loss_db,
            rx_power_dbm=rx_power_dbm,
            fade_margin_db=fade_margin_db,
            p_multipath=p_multipath,
            p_rain=p_rain,
            availability_pct=availability_pct,
            status=status,
            los_result=los_result,
            metadata=metadata,
        )

    def _classify_status(
        self,
        *,
        fade_margin_db: float,
        availability_pct: float,
        passes_worst_case_clearance: Optional[bool],
    ) -> LinkStatus:
        if fade_margin_db < 0.0:
            return "blocked"
        if (
            fade_margin_db >= self.config.min_fade_margin_db
            and availability_pct >= self.config.target_availability_pct
            and passes_worst_case_clearance is True
        ):
            return "clear"
        return "marginal"

    def __repr__(self) -> str:
        return (
            f"LinkBudgetAnalyzer("
            f"diffraction={self.config.diffraction!r}, "
            f"target_availability_pct={self.config.target_availability_pct}, "
            f"min_fade_margin_db={self.config.min_fade_margin_db}, "
            f"los_analyzer={self.los_analyzer!r})"
        )
