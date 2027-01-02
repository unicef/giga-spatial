from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
import plotly.graph_objects as go

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.handlers.nasa.srtm import NasaSRTMDownloader
from gigaspatial.processing.elevation.srtm_manager import SRTMManager


# ---------------------------------------------------------------------------
# Fresnel zone geometry
# ---------------------------------------------------------------------------


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate that a scalar value is a finite strictly positive float."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}."
        )
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}."
        ) from exc
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}."
        )
    return parsed


def _compute_fresnel_radius(
    distances_km: NDArray[np.float64],
    total_distance_km: float,
    wavelength_m: float,
    zone_number: int = 1,
) -> NDArray[np.float64]:
    """Compute the nth Fresnel zone radius in meters from wavelength."""
    d1 = distances_km * 1000.0
    d2 = (total_distance_km - distances_km) * 1000.0

    denominator = d1 + d2
    safe_denom = np.where(denominator > 0, denominator, np.inf)

    return np.asarray(
        np.sqrt(zone_number * wavelength_m * np.maximum(d1 * d2, 0.0) / safe_denom),
        dtype=np.float64,
    )


def fresnel_radius(
    distances_km: ArrayLike,
    total_distance_km: float,
    frequency_mhz: float,
    zone_number: int = 1,
) -> NDArray[np.float64]:
    """Compute the nth Fresnel zone radius at each point along a path.

    Evaluates:

        r_n(d) = sqrt(n * wavelength_m * d1 * d2 / (d1 + d2))

    with ``wavelength_m = 300.0 / frequency_mhz``, where ``d1`` is the distance
    from the transmitter (m) and ``d2`` is the distance to the receiver (m).

    Parameters
    ----------
    distances_km : array-like
        Cumulative distances from the transmitter in kilometers.
    total_distance_km : float
        Total path length in kilometers. Must be finite and strictly positive.
    frequency_mhz : float
        Carrier frequency in MHz. Must be finite and strictly positive.
    zone_number : int, default=1
        Fresnel zone number (1 is the first Fresnel zone). Must be an integer
        greater than or equal to 1.

    Returns
    -------
    np.ndarray
        Fresnel zone radius in meters at each distance, with 0.0 at the
        transmitter and receiver endpoints.

    Raises
    ------
    ValueError
        If ``frequency_mhz`` or ``total_distance_km`` is not finite and
        strictly positive, if ``zone_number`` is not an integer >= 1, or if
        ``distances_km`` contains non-finite or boolean values.
    """
    total_km = _validate_positive_float(total_distance_km, "total_distance_km")
    freq_mhz = _validate_positive_float(frequency_mhz, "frequency_mhz")

    if isinstance(zone_number, (bool, np.bool_)) or not isinstance(
        zone_number, (int, np.integer)
    ):
        raise ValueError(
            f"zone_number must be an integer >= 1, got {zone_number!r}."
        )
    zone = int(zone_number)
    if zone < 1:
        raise ValueError(
            f"zone_number must be an integer >= 1, got {zone_number!r}."
        )

    raw_distances = np.asarray(distances_km)
    if raw_distances.dtype == np.bool_:
        raise ValueError("distances_km must contain numeric values, not booleans.")
    try:
        d_km = np.asarray(raw_distances, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"distances_km must contain numeric values, got {distances_km!r}."
        ) from exc
    if not np.all(np.isfinite(d_km)):
        raise ValueError("distances_km must contain only finite values.")

    wavelength_m = 300.0 / freq_mhz
    return _compute_fresnel_radius(
        distances_km=d_km,
        total_distance_km=total_km,
        wavelength_m=wavelength_m,
        zone_number=zone,
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class LOSAnalyzerConfig(BaseModel):
    """
    Configuration for rigorous dual-state Line-of-Sight and Fresnel zone analysis.

    Validates infrastructure-grade links against both standard (median) atmospheric
    conditions and sub-refractive (worst-case) conditions to ensure high availability.

    Parameters
    ----------
    k_factors : {"fixed", "itu-r-p453"}, default="fixed"
        Source of the effective Earth radius k-factors. ``"fixed"`` uses
        ``k_factor_median`` and ``k_factor_min`` directly; ``"itu-r-p453"``
        derives them at the path midpoint using ITU-R P.453 / P.530
        refractivity helpers (cannot be combined with explicit
        ``k_factor_median`` or ``k_factor_min`` overrides).
    k_factor_median : float
        Effective Earth radius multiplier for median/standard atmospheric
        refraction (ITU-R standard atmosphere = 4/3 or ~1.333).
    fresnel_clearance_median : float
        Minimum required clearance expressed as a fraction of the Fresnel
        zone radius under median k-factor conditions. Typically 1.0 (100%).
    k_factor_min : float
        Effective Earth radius multiplier for worst-case sub-refractive
        conditions (Earth bulging). Typically 0.6 to 0.8 depending on path length.
    fresnel_clearance_min : float
        Minimum required clearance expressed as a fraction of the Fresnel
        zone radius under worst-case k-factor conditions. ITU-R P.530 recommends 0.6 (60%).
    apply_earth_curvature : bool
        Whether to apply Earth curvature + refraction correction to terrain heights.
    fresnel_zone_number : int
        Fresnel zone number to compute the radius for. Default is 1 (first Fresnel zone).
    """

    model_config = ConfigDict(extra="forbid")

    k_factors: Literal["fixed", "itu-r-p453"] = "fixed"
    k_factor_median: float = Field(default=4.0 / 3.0, gt=0)
    fresnel_clearance_median: float = Field(default=1.0, ge=0.0, le=1.0)
    k_factor_min: float = Field(default=0.6, gt=0)
    fresnel_clearance_min: float = Field(default=0.6, ge=0.0, le=1.0)
    apply_earth_curvature: bool = True
    fresnel_zone_number: int = Field(default=1, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_effective_earth_factor(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "effective_earth_factor" in data:
            raise ValueError(
                "'effective_earth_factor' is not a valid LOSAnalyzerConfig field; "
                "use 'k_factor_median' instead."
            )
        return data

    @model_validator(mode="after")
    def _validate_k_factor_mode(self) -> "LOSAnalyzerConfig":
        if self.k_factors == "itu-r-p453":
            explicit_k = self.model_fields_set & {"k_factor_median", "k_factor_min"}
            if explicit_k:
                fields = ", ".join(sorted(explicit_k))
                raise ValueError(
                    f"Cannot combine k_factors='itu-r-p453' with explicit {fields}. "
                    "Omit explicit k-factor overrides when using ITU-R P.453 lookup, "
                    "or use k_factors='fixed'."
                )
        return self


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class LOSResult:
    r"""
    Result of a dual-state Line-of-Sight analysis between two points.

    Attributes
    ----------
    profile : pd.DataFrame
        Full per-sample profile. Contains base geometry, plus dual-state
        curvature corrections and clearance boundaries if frequency is provided.
    is_visual_los : bool
        True if the path has an unobstructed optical line of sight (ignoring
        Fresnel zones but accounting for curvature at the median k-factor).
    passes_median_clearance : bool or None
        True if the terrain clears the requested Fresnel fraction under
        median atmospheric conditions (k_factor_median). None if no frequency.
    passes_worst_case_clearance : bool or None
        True if the terrain clears the requested Fresnel fraction under
        worst-case sub-refraction (k_factor_min). None if no frequency.
    margin_median_m : float
        Minimum vertical margin (meters) between the terrain and the required
        median clearance boundary. Negative values indicate obstruction.
    margin_worst_case_m : float
        Minimum vertical margin (meters) between the terrain and the required
        worst-case clearance boundary. Negative values indicate obstruction.
    bottleneck_distance_median_km : float
        Distance from the transmitter where the median margin is minimized.
    bottleneck_distance_worst_case_km : float
        Distance from the transmitter where the worst-case margin is minimized.
    obstruction_count_worst_case : int
        Number of sample points where terrain breaches the worst-case clearance.
    knife_edge_loss_worst_case_db : float or None
        Estimated knife-edge diffraction loss (dB) at the worst-case bottleneck
        (ITU-R P.526 approximation). None if path clears or frequency is missing.
    azimuth_deg : float
        The initial compass bearing (forward azimuth) from the transmitter
        (start point) to the receiver (end point) in decimal degrees. Measured
        clockwise from True North ($0^\circ = \text{North}$, $90^\circ = \text{East}$,
        $180^\circ = \text{South}$, $270^\circ = \text{West}$) and normalized
        to the range $[0, 360)$.
    elevation_angle_deg : float
        The mechanical elevation angle (tilt) from the transmitter to the receiver
        in decimal degrees. Positive values indicate a "tilt up" requirement,
        while negative values indicate a "tilt down" requirement.
        This is calculated based on the ground distance, absolute antenna heights,
        and the atmospheric refraction constant ($k$-factor).
    tx_height_m : float
        Transmitter antenna height above ground used in the analysis.
    rx_height_m : float
        Receiver antenna height above ground used in the analysis.
    frequency_mhz : float or None
        Carrier frequency used in the analysis, if provided.
    config : LOSAnalyzerConfig
        The configuration used to produce this result.
    k_factor_median : float
        Effective median Earth radius factor applied in this analysis.
    k_factor_min : float
        Effective worst-case sub-refractive Earth radius factor applied in this analysis.
    """

    profile: pd.DataFrame
    is_visual_los: bool
    passes_median_clearance: Optional[bool]
    passes_worst_case_clearance: Optional[bool]
    margin_median_m: float
    margin_worst_case_m: float
    bottleneck_distance_median_km: float
    bottleneck_distance_worst_case_km: float
    obstruction_count_worst_case: int
    knife_edge_loss_worst_case_db: Optional[float]
    azimuth_deg: float
    elevation_angle_deg: float
    tx_height_m: float
    rx_height_m: float
    frequency_mhz: Optional[float]
    config: LOSAnalyzerConfig
    k_factor_median: float
    k_factor_min: float

    @property
    def is_highly_available(self) -> Optional[bool]:
        """
        Final verdict for infrastructure-grade deployments.
        Requires passing both standard median and worst-case sub-refractive checks.
        """
        if (
            self.passes_median_clearance is None
            or self.passes_worst_case_clearance is None
        ):
            return None

        return self.passes_median_clearance and self.passes_worst_case_clearance

    def summary(self) -> dict:
        """
        Return a concise summary dictionary of the dual-state analysis result.

        Returns
        -------
        dict
            Key metrics indicating path viability and critical bottlenecks.
        """
        return {
            "is_highly_available": self.is_highly_available,
            "is_visual_los": self.is_visual_los,
            "azimuth_deg": round(self.azimuth_deg, 2),
            "elevation_angle_deg": round(self.elevation_angle_deg, 2),
            "passes_median_clearance": self.passes_median_clearance,
            "passes_worst_case_clearance": self.passes_worst_case_clearance,
            "margin_median_m": round(self.margin_median_m, 2),
            "margin_worst_case_m": round(self.margin_worst_case_m, 2),
            "bottleneck_distance_worst_case_km": round(
                self.bottleneck_distance_worst_case_km, 3
            ),
            "obstruction_count_worst_case": self.obstruction_count_worst_case,
            "knife_edge_loss_worst_case_db": (
                round(self.knife_edge_loss_worst_case_db, 2)
                if self.knife_edge_loss_worst_case_db is not None
                else None
            ),
            "k_factor_median": self.k_factor_median,
            "k_factor_min": self.k_factor_min,
            "tx_height_m": self.tx_height_m,
            "rx_height_m": self.rx_height_m,
            "frequency_mhz": self.frequency_mhz,
        }

    def plot(self) -> go.Figure:
        """
        Generate an interactive 2D visualization of the path profile.

        Plots the effective terrain (including Earth curvature), the visual
        line of sight, the 1st Fresnel zone (if frequency was provided),
        and highlights any obstruction points.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive plot configured with a dark theme.
        """
        df = self.profile
        dist = df["distance_km"]
        terrain = df["effective_terrain_median_m"]
        los = df["los_height_m"]

        # 1. Initialize Figure with Dark Theme
        fig = go.Figure(
            layout=go.Layout(
                template="plotly_dark",
                title="Line of Sight & Fresnel Zone Analysis",
                xaxis_title="Distance from Transmitter (km)",
                yaxis_title="Elevation + Earth Bulge (m AMSL)",
                hovermode="x unified",
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                ),
            )
        )

        # 2. Add Effective Terrain (Filled Area)
        fig.add_trace(
            go.Scatter(
                x=dist,
                y=terrain,
                mode="lines",
                fill="tozeroy",
                name="Effective Terrain (Median k)",
                line=dict(color="#535c68", width=2),  # Slate grey
                fillcolor="rgba(83, 92, 104, 0.5)",
            )
        )

        # 3. Add Line of Sight (Dashed Line)
        fig.add_trace(
            go.Scatter(
                x=dist,
                y=los,
                mode="lines",
                name="Visual Line of Sight",
                line=dict(color="#00d2d3", width=2, dash="dash"),  # Cyan
            )
        )

        # 4. Add Fresnel Zone and identify obstructions
        if self.frequency_mhz is not None:
            fresnel_radius = df["fresnel_radius_m"]

            # Upper Fresnel Boundary
            fig.add_trace(
                go.Scatter(
                    x=dist,
                    y=los + fresnel_radius,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

            # Lower Fresnel Boundary (Filled to upper)
            fig.add_trace(
                go.Scatter(
                    x=dist,
                    y=los - fresnel_radius,
                    mode="lines",
                    fill="tonexty",
                    name="1st Fresnel Zone",
                    line=dict(width=0),
                    fillcolor="rgba(0, 210, 211, 0.15)",  # Transparent Cyan
                )
            )

            # Required Clearance Boundary (e.g., 60% of Fresnel)
            req_clearance_radius = fresnel_radius * self.config.fresnel_clearance_median
            fig.add_trace(
                go.Scatter(
                    x=dist,
                    y=los - req_clearance_radius,
                    mode="lines",
                    name=f"Req. Clearance ({self.config.fresnel_clearance_median*100}%)",
                    line=dict(color="#feca57", width=1, dash="dot"),  # Warning Yellow
                )
            )

            # Obstructions are where terrain breaks the required Fresnel margin
            obstruction_mask = df["fresnel_margin_median_m"] < 0
        else:
            # Obstructions are purely visual LOS blockages
            obstruction_mask = df["clearance_median_m"] < 0

        # 5. Mark Obstructions (Red Scatter Points)
        if obstruction_mask.any():
            obs_points = df[obstruction_mask]
            fig.add_trace(
                go.Scatter(
                    x=obs_points["distance_km"],
                    y=obs_points["effective_terrain_median_m"],
                    mode="markers",
                    name="Obstruction Points",
                    marker=dict(color="#ff6b6b", size=6, symbol="cross"),  # Soft Red
                    hoverinfo="skip",
                )
            )

        # 6. Adjust Axes for visual scaling
        min_y = max(0, terrain.min() - 50)
        max_y = max(los.max(), terrain.max()) + 50
        fig.update_yaxes(range=[min_y, max_y])

        return fig


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------


class LOSAnalyzer:
    """
    Line-of-Sight and Fresnel zone analyzer for radio link paths.

    Combines SRTM elevation data access with geometric LOS analysis,
    Fresnel zone radii, Earth curvature correction, and knife-edge
    diffraction estimation.

    The analyzer is stateless with respect to per-link parameters: antenna
    heights and frequency are passed at call time to ``analyze()`` or
    ``analyze_profile()``, so a single instance can be reused efficiently
    across many school-to-tower pairs.

    Parameters
    ----------
    srtm_directory : str or Path
        Directory containing SRTM ``.hgt.zip`` files.
    downloader : NasaSRTMDownloader, optional
        Downloader instance for auto-downloading missing tiles.
    cache_size : int, default=10
        Maximum number of SRTM tiles to keep in memory (LRU cache).
    data_store : DataStore, optional
        Data store for reading files. See ``SRTMManager`` for priority rules.
    config : LOSAnalyzerConfig, optional
        Analysis configuration. If omitted, a default config is created.
    **config_kwargs
        Keyword arguments forwarded to ``LOSAnalyzerConfig`` when no
        ``config`` object is supplied (e.g. ``k_factor_median=1.0``).

    Examples
    --------
    Standard usage - analyzer owns its SRTM manager:

    >>> from gigaspatial.processing.elevation.los_analyzer import (
    ...     LOSAnalyzer, LOSAnalyzerConfig
    ... )
    >>>
    >>> analyzer = LOSAnalyzer(
    ...     srtm_directory="/data/srtm",
    ...     apply_earth_curvature=True,
    ... )
    >>>
    >>> # Coordinate-based: profile is fetched internally
    >>> result = analyzer.analyze(
    ...     start_lat=36.8, start_lon=30.7,
    ...     end_lat=36.9,   end_lon=30.9,
    ...     tx_height_m=30.0,
    ...     rx_height_m=15.0,
    ...     frequency_mhz=5800.0,
    ... )
    >>> print(result.summary())
    >>>
    >>> # Profile-based: pass a pre-fetched profile directly
    >>> profile = analyzer.manager.get_elevation_profile(
    ...     36.8, 30.7, 36.9, 30.9
    ... )
    >>> result = analyzer.analyze_profile(
    ...     profile,
    ...     tx_height_m=30.0,
    ...     rx_height_m=15.0,
    ...     frequency_mhz=5800.0,
    ... )
    >>>
    >>> # Reuse across many links
    >>> for school, tower in school_tower_pairs:
    ...     result = analyzer.analyze(
    ...         school.lat, school.lon,
    ...         tower.lat, tower.lon,
    ...         tx_height_m=tower.antenna_height_m,
    ...         rx_height_m=school.antenna_height_m,
    ...         frequency_mhz=tower.frequency_mhz,
    ...     )
    ...     print(result.summary())
    >>>
    >>> # Inject a pre-configured SRTMManager (e.g. shared across analyzers)
    >>> from gigaspatial.processing.elevation.srtm_manager import SRTMManager
    >>> manager = SRTMManager("/data/srtm", cache_size=50)
    >>> analyzer = LOSAnalyzer.from_manager(manager)
    """

    EARTH_RADIUS_KM = 6371.0
    logger = global_config.get_logger(__name__)

    def __init__(
        self,
        srtm_directory: Union[str, Path] = global_config.get_path(
            "nasa_srtm", "bronze"
        ),
        downloader: Optional[NasaSRTMDownloader] = None,
        cache_size: int = 10,
        data_store: Optional[DataStore] = None,
        config: Optional[LOSAnalyzerConfig] = None,
        logger=None,
        **config_kwargs,
    ):
        self.manager = SRTMManager(
            srtm_directory=srtm_directory,
            downloader=downloader,
            cache_size=cache_size,
            data_store=data_store,
        )
        self.config = config or LOSAnalyzerConfig(**config_kwargs)
        self.logger = logger or self.logger
        self.logger.debug("LOSAnalyzer initialized with config: %s", self.config)

    # ------------------------------------------------------------------
    # Alternative constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_manager(
        cls,
        manager: SRTMManager,
        config: Optional[LOSAnalyzerConfig] = None,
        logger=None,
        **config_kwargs,
    ) -> "LOSAnalyzer":
        """
        Construct a ``LOSAnalyzer`` from an existing ``SRTMManager`` instance.

        Use this when the manager is already configured and potentially shared
        across multiple analyzers or other components.

        Parameters
        ----------
        manager : SRTMManager
            Initialized SRTM manager instance.
        config : LOSAnalyzerConfig, optional
            Analysis configuration. If omitted, built from ``config_kwargs``.
        **config_kwargs
            Forwarded to ``LOSAnalyzerConfig`` when no ``config`` is supplied.

        Returns
        -------
        LOSAnalyzer
        """
        instance = cls.__new__(cls)
        instance.manager = manager
        instance.config = config or LOSAnalyzerConfig(**config_kwargs)
        instance.logger = logger or cls.logger
        instance.logger.debug(
            "LOSAnalyzer created from existing manager with config: %s",
            instance.config,
        )
        return instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        tx_height_m: float = 10.0,
        rx_height_m: float = 10.0,
        frequency_mhz: Optional[float] = None,
        num_points: int = 200,
    ) -> LOSResult:
        """
        Fetch an elevation profile and perform LOS analysis in one call.

        Convenience wrapper around ``analyze_profile()`` for the common case
        where coordinates are known but no profile has been pre-fetched.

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
        tx_height_m : float, default=10.0
            Transmitter antenna height above ground in meters.
        rx_height_m : float, default=10.0
            Receiver antenna height above ground in meters.
        frequency_mhz : float, optional
            Carrier frequency in MHz. Enables Fresnel zone and diffraction
            output when provided.
        num_points : int, default=200
            Number of sample points along the path.

        Returns
        -------
        LOSResult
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
            tx_height_m=tx_height_m,
            rx_height_m=rx_height_m,
            frequency_mhz=frequency_mhz,
        )

    def as_bridge_filter(
        self,
        tx_height_m: float = 10.0,
        rx_height_m: float = 10.0,
        frequency_mhz: Optional[float] = None,
        require_worst_case: bool = True,
        num_points: int = 200,
    ) -> Callable[[pd.DataFrame], np.ndarray]:
        """Build a batch ``bridge_filter`` callable for ``ConnectionPlanner``.

        Evaluates each candidate bridge in ``candidates_df`` (expecting
        ``start_lat``, ``start_lon``, ``end_lat``, and ``end_lon`` columns)
        with :meth:`analyze` and returns a 1D boolean NumPy array indicating
        which bridges pass line-of-sight clearance.

        Parameters
        ----------
        tx_height_m : float, default=10.0
            Transmitter antenna height above ground in meters (>= 0).
        rx_height_m : float, default=10.0
            Receiver antenna height above ground in meters (>= 0).
        frequency_mhz : float, optional
            Carrier frequency in MHz (> 0). When provided, checks Fresnel
            clearance; when omitted, checks geometric visual line of sight.
        require_worst_case : bool, default=True
            When ``True``, requires passing both median and worst-case
            sub-refractive clearance (``is_highly_available`` when
            ``frequency_mhz`` is set, or visual LOS under both median and
            worst-case k-factors when ``frequency_mhz`` is ``None``). When
            ``False``, requires only median clearance.
        num_points : int, default=200
            Number of elevation profile sample points along each candidate path.

        Returns
        -------
        Callable[[pd.DataFrame], np.ndarray]
            Callable conforming to the ``ConnectionPlanner`` ``bridge_filter``
            contract.
        """
        if isinstance(tx_height_m, bool) or not np.isfinite(tx_height_m) or tx_height_m < 0:
            raise ValueError(f"tx_height_m must be a finite number >= 0, got {tx_height_m!r}.")
        if isinstance(rx_height_m, bool) or not np.isfinite(rx_height_m) or rx_height_m < 0:
            raise ValueError(f"rx_height_m must be a finite number >= 0, got {rx_height_m!r}.")
        if frequency_mhz is not None and (
            isinstance(frequency_mhz, bool)
            or not np.isfinite(frequency_mhz)
            or frequency_mhz <= 0
        ):
            raise ValueError(
                f"frequency_mhz must be a finite positive number or None, got {frequency_mhz!r}."
            )
        if not isinstance(require_worst_case, bool):
            raise TypeError(
                f"require_worst_case must be a bool, got {type(require_worst_case).__name__}."
            )
        if isinstance(num_points, bool) or not isinstance(num_points, int) or num_points < 2:
            raise ValueError(f"num_points must be an integer >= 2, got {num_points!r}.")

        tx_h = float(tx_height_m)
        rx_h = float(rx_height_m)
        freq = None if frequency_mhz is None else float(frequency_mhz)
        n_points = int(num_points)
        required_cols = ("start_lat", "start_lon", "end_lat", "end_lon")

        def _filter(candidates: pd.DataFrame) -> np.ndarray:
            if not isinstance(candidates, pd.DataFrame):
                raise TypeError(
                    f"candidates must be a pandas DataFrame, got {type(candidates).__name__}."
                )
            missing = [col for col in required_cols if col not in candidates.columns]
            if missing:
                raise ValueError(
                    f"candidates is missing required columns: {missing}."
                )
            if candidates.empty:
                return np.empty(0, dtype=bool)

            start_lats = candidates["start_lat"].to_numpy(dtype=np.float64)
            start_lons = candidates["start_lon"].to_numpy(dtype=np.float64)
            end_lats = candidates["end_lat"].to_numpy(dtype=np.float64)
            end_lons = candidates["end_lon"].to_numpy(dtype=np.float64)

            mask = np.empty(len(candidates), dtype=bool)
            for idx in range(len(candidates)):
                result = self.analyze(
                    start_lat=float(start_lats[idx]),
                    start_lon=float(start_lons[idx]),
                    end_lat=float(end_lats[idx]),
                    end_lon=float(end_lons[idx]),
                    tx_height_m=tx_h,
                    rx_height_m=rx_h,
                    frequency_mhz=freq,
                    num_points=n_points,
                )
                if freq is not None:
                    mask[idx] = bool(
                        result.is_highly_available
                        if require_worst_case
                        else result.passes_median_clearance
                    )
                else:
                    mask[idx] = bool(
                        result.is_visual_los and result.margin_worst_case_m >= 0.0
                        if require_worst_case
                        else result.is_visual_los
                    )
            return mask

        return _filter

    def analyze_profile(
        self,
        profile: pd.DataFrame,
        tx_height_m: float = 10.0,
        rx_height_m: float = 10.0,
        frequency_mhz: Optional[float] = None,
    ) -> LOSResult:
        """
        Perform dual-state LOS and Fresnel zone analysis on an elevation profile.

        Evaluates the path against both median atmospheric conditions and
        worst-case sub-refractive conditions simultaneously to ensure
        high-availability infrastructure planning.

        Parameters
        ----------
        profile : pd.DataFrame
            DataFrame with columns: ``distance_km``, ``latitude``,
            ``longitude``, ``elevation``.
        tx_height_m : float, default=10.0
            Transmitter antenna height above ground in meters.
        rx_height_m : float, default=10.0
            Receiver antenna height above ground in meters.
        frequency_mhz : float, optional
            Carrier frequency in MHz. Required to calculate Fresnel zones and margins.

        Returns
        -------
        LOSResult
            Comprehensive dual-state analysis result.

        Notes
        -----
        Output profile columns
        ~~~~~~~~~~~~~~~~~~~~~~
        ==============================  =============================================================
        Column                          Description
        ==============================  =============================================================
        distance_km                     Cumulative distance from TX (km)
        elevation                       Raw SRTM terrain elevation (m)
        los_height_m                    LOS visual straight-line height at this point (m AMSL)
        earth_correction_median_m       Earth bulge added to terrain at median k (m)
        earth_correction_worst_case_m   Earth bulge added to terrain at worst-case k (m)
        effective_terrain_median_m      elevation + earth_correction_median_m
        effective_terrain_worst_case_m  elevation + earth_correction_worst_case_m
        clearance_median_m              los_height_m − effective_terrain_median_m
        clearance_worst_case_m          los_height_m − effective_terrain_worst_case_m
        fresnel_radius_m                First Fresnel zone radius (m) [if freq given]
        fresnel_margin_median_m         Vertical gap between terrain and median req. boundary (m)
        fresnel_margin_worst_case_m     Vertical gap between terrain and worst-case req. boundary (m)
        ==============================  =============================================================
        """
        self._validate_profile(profile)

        profile = profile.copy()
        distances_km = profile["distance_km"].values
        elevations = profile["elevation"].values
        lats = profile["latitude"].values
        lons = profile["longitude"].values

        total_distance_km = float(distances_km[-1])

        # Calculate Azimuth
        azimuth = self._calculate_azimuth(
            lat1=lats[0], lon1=lons[0], lat2=lats[-1], lon2=lons[-1]
        )

        self.logger.info(
            "Analyzing LOS for %.3f km path (%d points), "
            "tx_height=%.1f m, rx_height=%.1f m, freq=%s MHz",
            total_distance_km,
            len(profile),
            tx_height_m,
            rx_height_m,
            frequency_mhz,
        )

        # 1. Resolve effective k-factors
        if self.config.k_factors == "itu-r-p453":
            from gigaspatial.processing.elevation.refractivity import (
                get_clearance_k_factors,
            )

            mid_distance_km = total_distance_km / 2.0
            mid_lat = float(np.interp(mid_distance_km, distances_km, lats))
            mid_lon = float(np.interp(mid_distance_km, distances_km, lons))
            resolved_k = get_clearance_k_factors(mid_lat, mid_lon, total_distance_km)
            k_factor_median = float(resolved_k["k_factor_median"])
            k_factor_min = float(resolved_k["k_factor_min"])
        else:
            k_factor_median = self.config.k_factor_median
            k_factor_min = self.config.k_factor_min

        # 2. Absolute antenna heights
        tx_abs = elevations[0] + tx_height_m
        rx_abs = elevations[-1] + rx_height_m

        # Calculate Elevation Angle
        elevation_angle = self._calculate_elevation_angle(
            total_distance_km, tx_abs, rx_abs, k_factor_median
        )

        # 3. LOS visual line height at each point (Linear interpolation)
        t = distances_km / total_distance_km
        los_height = tx_abs + t * (rx_abs - tx_abs)
        profile["los_height_m"] = los_height

        # 4. Dual Earth curvature corrections
        if self.config.apply_earth_curvature:
            bulge_median = self._earth_curvature_correction(
                distances_km, total_distance_km, k_factor_median
            )
            bulge_worst = self._earth_curvature_correction(
                distances_km, total_distance_km, k_factor_min
            )
        else:
            bulge_median = bulge_worst = np.zeros_like(distances_km)

        profile["earth_correction_median_m"] = bulge_median
        profile["earth_correction_worst_case_m"] = bulge_worst

        # 5. Effective terrain
        eff_terrain_median = elevations + bulge_median
        eff_terrain_worst = elevations + bulge_worst
        profile["effective_terrain_median_m"] = eff_terrain_median
        profile["effective_terrain_worst_case_m"] = eff_terrain_worst

        # 6. Base Clearances (Distance from LOS straight line to effective terrain)
        clearance_median = los_height - eff_terrain_median
        clearance_worst = los_height - eff_terrain_worst
        profile["clearance_median_m"] = clearance_median
        profile["clearance_worst_case_m"] = clearance_worst

        # Visual LOS relies purely on the median clearance > 0
        # We slice [1:-1] to ignore the exact TX and RX mast locations when interior points exist
        has_interior = len(profile) > 2
        inner = slice(1, -1) if has_interior else slice(None)
        idx_offset = 1 if has_interior else 0
        is_visual_los = bool((clearance_median[inner] >= 0.0).all())

        # 7. Optional RF Fresnel Analysis
        wavelength_m: Optional[float] = None
        if frequency_mhz is not None:
            fresnel_radii = self.fresnel_radius(
                distances_km=distances_km,
                total_distance_km=total_distance_km,
                frequency_mhz=frequency_mhz,
                zone_number=self.config.fresnel_zone_number,
            )
            wavelength_m = 300.0 / float(frequency_mhz)

            profile["fresnel_radius_m"] = fresnel_radii

            # Required clearance boundaries (Fraction of Fresnel Zone)
            req_clearance_median = fresnel_radii * self.config.fresnel_clearance_median
            req_clearance_worst = fresnel_radii * self.config.fresnel_clearance_min

            # Vertical margin: > 0 means clearing the boundary. < 0 means obstruction.
            margin_median = clearance_median - req_clearance_median
            margin_worst = clearance_worst - req_clearance_worst
            profile["fresnel_margin_median_m"] = margin_median
            profile["fresnel_margin_worst_case_m"] = margin_worst

            # Calculate pass/fail using the internal span [1:-1] when interior points exist
            passes_median = bool((margin_median[inner] >= 0.0).all())
            passes_worst = bool((margin_worst[inner] >= 0.0).all())

            # Bottleneck identification
            min_margin_median = float(np.min(margin_median[inner]))
            min_margin_worst = float(np.min(margin_worst[inner]))

            # Map argmin index back to original array
            bottleneck_idx_median = int(np.argmin(margin_median[inner])) + idx_offset
            bottleneck_idx_worst = int(np.argmin(margin_worst[inner])) + idx_offset

            obstruction_count_worst = int((margin_worst[inner] < 0.0).sum())

        else:
            passes_median = None
            passes_worst = None
            min_margin_median = float(np.min(clearance_median[inner]))
            min_margin_worst = float(np.min(clearance_worst[inner]))

            bottleneck_idx_median = int(np.argmin(clearance_median[inner])) + idx_offset
            bottleneck_idx_worst = int(np.argmin(clearance_worst[inner])) + idx_offset

            obstruction_count_worst = int((clearance_worst[inner] < 0.0).sum())

        # Extract bottleneck distances
        bottleneck_dist_median_km = float(distances_km[bottleneck_idx_median])
        bottleneck_dist_worst_km = float(distances_km[bottleneck_idx_worst])

        # 8. Knife-edge diffraction loss (calculated at worst-case physical bottleneck)
        knife_edge_loss_db = None
        if passes_worst is False and wavelength_m is not None:
            # ITU-R P.526 expects the height of the obstacle *above the LOS straight line*
            h_obstruction_m = -clearance_worst[bottleneck_idx_worst]
            knife_edge_loss_db = self._knife_edge_loss(
                h_obstruction_m=h_obstruction_m,
                d1_km=bottleneck_dist_worst_km,
                d2_km=total_distance_km - bottleneck_dist_worst_km,
                wavelength_m=wavelength_m,
            )

        self.logger.info(
            "LOS analysis complete: passes_median=%s, passes_worst=%s, "
            "worst_margin=%.1f m, worst_bottleneck_dist=%.2f km",
            passes_median,
            passes_worst,
            min_margin_worst,
            bottleneck_dist_worst_km,
        )

        return LOSResult(
            profile=profile,
            is_visual_los=is_visual_los,
            passes_median_clearance=passes_median,
            passes_worst_case_clearance=passes_worst,
            margin_median_m=min_margin_median,
            margin_worst_case_m=min_margin_worst,
            bottleneck_distance_median_km=bottleneck_dist_median_km,
            bottleneck_distance_worst_case_km=bottleneck_dist_worst_km,
            obstruction_count_worst_case=obstruction_count_worst,
            knife_edge_loss_worst_case_db=knife_edge_loss_db,
            azimuth_deg=azimuth,
            elevation_angle_deg=elevation_angle,
            tx_height_m=tx_height_m,
            rx_height_m=rx_height_m,
            frequency_mhz=frequency_mhz,
            config=self.config,
            k_factor_median=k_factor_median,
            k_factor_min=k_factor_min,
        )

    # ------------------------------------------------------------------
    # Geometric helpers
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_radio_horizon_km(
        tx_height_m,
        rx_height_m,
        k_factor: float = 4.0 / 3.0,
        earth_radius_km: float = 6371.0,
    ):
        """
        Calculate the maximum theoretical LOS distance over a smooth Earth.

        Acts as an efficient $O(1)$ spatial pre-filter. If the distance between
        two points exceeds this horizon, the link is mathematically blocked by
        the Earth's curvature (assuming flat surrounding terrain).

        If terrain is mountainous, inputs should ideally be heights Above Mean
        Sea Level (AMSL). Otherwise, use Heights Above Ground Level (AGL) for
        a conservative smooth-earth upper bound.

        Supports both scalar and vectorized (numpy array/pandas Series) inputs.

        Parameters
        ----------
        tx_height_m : float, int, np.ndarray, pd.Series
            Effective height of the transmitter in meters.
        rx_height_m : float, int, np.ndarray, pd.Series
            Effective height of the target/receiver in meters.
        k_factor : float, default=1.333...
            Atmospheric refraction k-factor. Defaults to standard atmosphere (4/3).
        earth_radius_km : float, default=6371.0
            Mean Earth radius in kilometers.

        Returns
        -------
        float
            Maximum visual radio horizon distance in kilometers.
        """
        # Convert heights to km
        h1_km = tx_height_m / 1000.0
        h2_km = rx_height_m / 1000.0

        # Effective Earth radius
        r_eff = earth_radius_km * k_factor

        # Distance to horizon from each point: d = sqrt(2 * R_eff * h)
        d_tx = np.sqrt(2.0 * r_eff * h1_km)
        d_rx = np.sqrt(2.0 * r_eff * h2_km)

        return d_tx + d_rx

    def _earth_curvature_correction(
        self,
        distances_km: np.ndarray,
        total_distance_km: float,
        k_factor: float,
    ) -> np.ndarray:
        """
        Compute per-point Earth bulge correction in meters for a specific k-factor.

        The terrain effectively rises relative to a flat visual LOS line due to
        Earth's curvature and atmospheric refraction.

        Formula:
            h_curve(d) = (d * (D - d)) / (2 * k * Re) * 1000   [meters]

        where:
        - d  : distance from TX (km)
        - D  : total path length (km)
        - k  : effective Earth radius factor (dimensionless)
        - Re : mean Earth radius (km) -> self.EARTH_RADIUS_KM

        Parameters
        ----------
        distances_km : np.ndarray
            Cumulative distances from TX in km.
        total_distance_km : float
            Total path length in km.
        k_factor : float
            The specific atmospheric k-factor to evaluate (e.g., 1.333 or 0.6).

        Returns
        -------
        np.ndarray
            Earth curvature correction in meters per sample point.
            All zeros when ``apply_earth_curvature`` is False.
        """
        if not self.config.apply_earth_curvature:
            return np.zeros_like(distances_km)

        d = distances_km
        D = total_distance_km
        Re = self.EARTH_RADIUS_KM

        # Division safely handled as k_factor and Re are constrained to be > 0
        return (d * (D - d)) / (2.0 * k_factor * Re) * 1000.0

    @staticmethod
    def fresnel_radius(
        distances_km: ArrayLike,
        total_distance_km: float,
        frequency_mhz: float,
        zone_number: int = 1,
    ) -> NDArray[np.float64]:
        """Compute the nth Fresnel zone radius at each point along a path.

        Delegates to :func:`gigaspatial.processing.elevation.fresnel_radius`.

        Parameters
        ----------
        distances_km : array-like
            Cumulative distances from the transmitter in kilometers.
        total_distance_km : float
            Total path length in kilometers. Must be finite and strictly positive.
        frequency_mhz : float
            Carrier frequency in MHz. Must be finite and strictly positive.
        zone_number : int, default=1
            Fresnel zone number (1 is the first Fresnel zone). Must be an
            integer greater than or equal to 1.

        Returns
        -------
        np.ndarray
            Fresnel zone radius in meters at each distance, with 0.0 at the
            transmitter and receiver endpoints.

        Raises
        ------
        ValueError
            If ``frequency_mhz`` or ``total_distance_km`` is not finite and
            strictly positive, if ``zone_number`` is not an integer >= 1, or if
            ``distances_km`` contains non-finite or boolean values.
        """
        return fresnel_radius(
            distances_km=distances_km,
            total_distance_km=total_distance_km,
            frequency_mhz=frequency_mhz,
            zone_number=zone_number,
        )

    @staticmethod
    def _fresnel_radius(
        distances_km: np.ndarray,
        total_distance_km: float,
        wavelength_m: float,
        zone_number: int = 1,
    ) -> np.ndarray:
        """Internal wavelength-based compatibility wrapper for Fresnel radius.

        Use :meth:`fresnel_radius` or
        :func:`gigaspatial.processing.elevation.fresnel_radius` in new code.
        """
        return _compute_fresnel_radius(
            distances_km=np.asarray(distances_km, dtype=np.float64),
            total_distance_km=float(total_distance_km),
            wavelength_m=float(wavelength_m),
            zone_number=int(zone_number),
        )

    @staticmethod
    def _knife_edge_loss(
        h_obstruction_m: float,
        d1_km: float,
        d2_km: float,
        wavelength_m: float,
    ) -> float:
        """
        Estimate knife-edge diffraction loss using the Fresnel-Kirchhoff
        diffraction parameter ν (nu).

            nu = h * sqrt(2 * (d1 + d2) / (lambda * d1 * d2))

        Loss J(nu) approximated per ITU-R P.526 piecewise formula:

        ============  =======================================================
        ν range       J(ν) formula
        ============  =======================================================
        ν ≤ −0.7      0 dB
        −0.7 < ν ≤ 0  −20·log10(0.5 − 0.62·ν)
        0 < ν ≤ 1     −20·log10(0.5·exp(−0.95·ν))
        1 < ν ≤ 2.4   −20·log10(0.4 − √(0.1184 − (0.38 − 0.1·ν)²))
        ν > 2.4       −20·log10(0.225 / ν)
        ============  =======================================================

        Parameters
        ----------
        h_obstruction_m : float
            Height of the obstruction above the LOS line in meters.
            Positive = above LOS (blocking), negative = below (clear).
        d1_km : float
            Distance from TX to the obstruction point in km.
        d2_km : float
            Distance from the obstruction point to RX in km.
        wavelength_m : float
            Carrier wavelength in meters.

        Returns
        -------
        float
            Estimated diffraction loss in dB (positive = attenuation).
            Returns 0.0 if geometry is degenerate.
        """
        d1 = d1_km * 1000.0
        d2 = d2_km * 1000.0

        if d1 <= 0 or d2 <= 0 or wavelength_m <= 0:
            return 0.0

        nu = h_obstruction_m * np.sqrt(2.0 * (d1 + d2) / (wavelength_m * d1 * d2))

        if nu <= -0.7:
            return 0.0
        elif nu <= 0.0:
            return float(-20.0 * np.log10(0.5 - 0.62 * nu))
        elif nu <= 1.0:
            return float(-20.0 * np.log10(0.5 * np.exp(-0.95 * nu)))
        elif nu <= 2.4:
            inner = 0.1184 - (0.38 - 0.1 * nu) ** 2
            return float(-20.0 * np.log10(0.4 - np.sqrt(max(inner, 0.0))))
        else:
            return float(-20.0 * np.log10(0.225 / nu))

    @staticmethod
    def _calculate_azimuth(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate the initial compass bearing (forward azimuth) from point 1 to point 2.

        Parameters
        ----------
        lat1, lon1 : float
            Transmitter coordinates in decimal degrees.
        lat2, lon2 : float
            Receiver coordinates in decimal degrees.

        Returns
        -------
        float
            Azimuth angle in degrees, normalized to [0, 360).
            0 = North, 90 = East, 180 = South, 270 = West.
        """
        # Convert decimal degrees to radians
        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        delta_lon = np.radians(lon2 - lon1)

        # Forward azimuth formula
        x = np.sin(delta_lon) * np.cos(lat2_rad)
        y = np.cos(lat1_rad) * np.sin(lat2_rad) - (
            np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(delta_lon)
        )

        initial_bearing_rad = np.arctan2(x, y)

        # Convert to degrees and normalize to 0-360
        initial_bearing_deg = np.degrees(initial_bearing_rad)
        compass_bearing = (initial_bearing_deg + 360) % 360

        return float(compass_bearing)

    @staticmethod
    def _calculate_elevation_angle(
        d_km: float, tx_abs_m: float, rx_abs_m: float, k_factor: float
    ) -> float:
        """
        Calculate the mechanical elevation (tilt) angle from TX to RX.

        Accounts for the target dropping below the local horizontal plane
        due to Earth's curvature.

        Parameters
        ----------
        d_km : float
            Ground distance between TX and RX in km.
        tx_abs_m : float
            Transmitter absolute height (terrain + mast) in meters.
        rx_abs_m : float
            Receiver absolute height (terrain + mast) in meters.
        k_factor : float
            Atmospheric refraction k-factor (typically median, e.g., 1.333).

        Returns
        -------
        float
            Elevation angle in degrees.
            Positive = tilt up, Negative = tilt down.
        """
        if d_km <= 0:
            return 0.0

        # 1. Earth curvature drop at the receiver location (meters)
        earth_radius_km = 6371.0
        drop_m = (d_km**2 * 1000.0) / (2.0 * k_factor * earth_radius_km)

        # 2. Effective vertical difference relative to TX horizontal plane
        effective_delta_h_m = (rx_abs_m - tx_abs_m) - drop_m

        # 3. Trigonometry (arctan(opposite / adjacent))
        angle_rad = np.arctan2(effective_delta_h_m, d_km * 1000.0)

        return float(np.degrees(angle_rad))

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_profile(profile: pd.DataFrame) -> None:
        """
        Validate that the input profile DataFrame has the required columns
        and sufficient rows.

        Parameters
        ----------
        profile : pd.DataFrame
            Input elevation profile to validate.

        Raises
        ------
        ValueError
            If required columns are missing or the profile has fewer than
            2 rows.
        """
        required = {"distance_km", "latitude", "longitude", "elevation"}
        missing = required - set(profile.columns)
        if missing:
            raise ValueError(
                f"Profile is missing required columns: {missing}. "
                "Expected output from SRTMManager.get_elevation_profile()."
            )
        if len(profile) < 2:
            raise ValueError("Profile must contain at least 2 sample points.")

    def __repr__(self) -> str:
        if self.config.k_factors == "itu-r-p453":
            k_desc = "k_factors='itu-r-p453'"
        else:
            k_desc = (
                f"k_median={self.config.k_factor_median:.3f}, "
                f"k_min={self.config.k_factor_min:.3f}"
            )
        return (
            f"LOSAnalyzer("
            f"earth_curve={self.config.apply_earth_curvature}, "
            f"{k_desc}, "
            f"fresnel_zone={self.config.fresnel_zone_number}, "
            f"manager={self.manager!r})"
        )
