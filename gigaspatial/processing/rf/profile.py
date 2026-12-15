"""SRTM elevation and clutter profile builder for ITU-R P.1812-8 RF links.

Composes ``SRTMManager`` from ``gigaspatial.processing.elevation`` with an
optional ``ClutterSource`` inside ``gigaspatial.processing.rf``, keeping
``gigaspatial.processing.elevation`` free of clutter handler imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.handlers.nasa.srtm import NasaSRTMDownloader
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.rf._validation import (
    validate_int_min,
    validate_non_negative_scalar,
    validate_positive_scalar,
)
from gigaspatial.processing.rf.clutter import (
    ClutterInput,
    ClutterSource,
    resolve_clutter_source,
    validate_clutter_heights,
)

DEFAULT_P1812_SPACING_M: float = 30.0
DEFAULT_MAX_VOID_GAP: int = 10
_MIN_CLUTTER_SPACING_M: float = 30.0
_VALID_RADIO_ZONES = (1, 3, 4)
_DEFAULT_COASTAL_DISTANCE_KM: float = 500.0
_UNSET: Any = object()


def _validate_zone_array(zone: ArrayLike, expected_len: int) -> NDArray[np.int64]:
    """Validate scalar or 1D ITU-R P.1812-8 radio-climatic zone codes ({1, 3, 4})."""
    raw = np.asarray(zone)
    if raw.dtype == np.bool_ or (
        raw.dtype == object
        and any(isinstance(v, (bool, np.bool_)) for v in raw.ravel().tolist())
    ):
        raise ValueError("zone must contain integer codes in {1, 3, 4}, not booleans.")

    if raw.ndim == 0:
        val = raw.item()
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, np.integer)
        ):
            raise ValueError(f"zone must be an integer in {{1, 3, 4}}, got {val!r}.")
        code = int(val)
        if code not in _VALID_RADIO_ZONES:
            raise ValueError(
                f"zone codes must be in {{1 (sea), 3 (coastal land), 4 (inland)}}, "
                f"got {code}."
            )
        return np.full(expected_len, code, dtype=np.int64)

    if raw.ndim != 1 or len(raw) != expected_len:
        raise ValueError(
            f"zone must be a scalar or 1D array of length {expected_len}, "
            f"got shape {raw.shape}."
        )
    if not np.issubdtype(raw.dtype, np.integer):
        try:
            float_arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "zone must contain integer codes in {1, 3, 4}."
            ) from exc
        if not np.all(np.isfinite(float_arr)) or not np.all(
            np.floor(float_arr) == float_arr
        ):
            raise ValueError("zone must contain integer codes in {1, 3, 4}.")
        arr = float_arr.astype(np.int64)
    else:
        arr = raw.astype(np.int64)

    invalid = set(np.unique(arr).tolist()) - set(_VALID_RADIO_ZONES)
    if invalid:
        raise ValueError(
            f"zone codes must be in {{1 (sea), 3 (coastal land), 4 (inland)}}, "
            f"got invalid code(s) {sorted(invalid)}."
        )
    return arr


def attach_clutter_sample(
    profile: pd.DataFrame,
    clutter_source: ClutterSource,
) -> tuple[NDArray[np.float64], str, dict[str, float], dict[str, Any]]:
    """Sample ``clutter_source`` onto ``profile`` per ITU-R P.1812-8 Section 3.2.1.

    Mutates ``profile`` in place to add ``clutter_height_m`` (zeroed at terminal
    endpoints ``0`` and ``-1``) and nullable ``Int64`` ``land_cover_class`` at
    all points when the clutter source provides categorical classes.
    """
    n = len(profile)
    lats = np.asarray(profile["latitude"].to_numpy(), dtype=np.float64)
    lons = np.asarray(profile["longitude"].to_numpy(), dtype=np.float64)
    sample = clutter_source.sample(lats, lons)
    raw_heights = validate_clutter_heights(
        sample.clutter_heights_m,
        expected_len=n,
        name="clutter_heights_m",
    )
    ignored_endpoints = {
        "tx": float(raw_heights[0]),
        "rx": float(raw_heights[-1]),
    }
    clutter_heights = raw_heights.copy()
    clutter_heights[0] = 0.0
    clutter_heights[-1] = 0.0
    profile["clutter_height_m"] = clutter_heights

    if sample.land_cover_class is not None:
        land_cover = pd.array(sample.land_cover_class, dtype="Int64")
        if len(land_cover) != n:
            raise ValueError(
                f"land_cover_class length ({len(land_cover)}) must match "
                f"profile length ({n})."
            )
        profile["land_cover_class"] = land_cover

    return clutter_heights, sample.source_name, ignored_endpoints, dict(sample.metadata)


def resolve_zone_inputs(
    zone: Optional[ArrayLike],
    expected_len: int,
    dct_km: float = _DEFAULT_COASTAL_DISTANCE_KM,
    dcr_km: float = _DEFAULT_COASTAL_DISTANCE_KM,
) -> tuple[Optional[NDArray[np.int64]], str, float, float]:
    """Validate radio-climatic zone inputs and zero coastal distances on sea endpoints."""
    resolved_dct_km = validate_non_negative_scalar(dct_km, "dct_km")
    resolved_dcr_km = validate_non_negative_scalar(dcr_km, "dcr_km")
    if zone is None:
        return None, "default_inland", resolved_dct_km, resolved_dcr_km
    zone_arr = _validate_zone_array(zone, expected_len=expected_len)
    if zone_arr[0] == 1:
        resolved_dct_km = 0.0
    if zone_arr[-1] == 1:
        resolved_dcr_km = 0.0
    return zone_arr, "explicit", resolved_dct_km, resolved_dcr_km


class PathProfileBuilder:
    """Build SRTM surface-model elevation and clutter profiles for RF links.

    SRTM 30 m is a C-band radar surface model (not bare-earth terrain).
    ``PathProfileBuilder`` leaves the sampled SRTM surface-model elevation
    untouched in the ``elevation`` column (used as ``h`` in ITU-R P.1812-8)
    and attaches representative clutter heights in ``clutter_height_m`` without
    mixing clutter handlers into ``gigaspatial.processing.elevation``.

    Following Recommendation ITU-R P.1812-8 Section 3.2.1:

    - Sample spacing defaults to ``30.0`` m. Requesting ``spacing_m < 30.0``
      together with clutter emits a ``UserWarning`` citing Section 3.2.1.
    - ``clutter_height_m`` is set to ``0.0`` at terminal endpoints (indices
      ``0`` and ``-1``) and populated across interior points ``1 .. n-2``.
      The ignored raw endpoint clutter heights are recorded in
      ``profile.attrs["ignored_endpoint_clutter_m"]``.
    - When a categorical land-cover source is sampled, ``land_cover_class`` is
      attached as a nullable integer (``Int64``) column across all samples
      ``0 .. n-1`` including both endpoints.
    - Radio-climatic zone provenance (``zone_source``, ``dct_km``, ``dcr_km``)
      is recorded in ``profile.attrs`` (defaulting to inland ``4`` with
      ``dct_km = dcr_km = 500.0`` km).
    """

    def __init__(
        self,
        manager: Optional[SRTMManager] = None,
        *,
        srtm_directory: Union[str, Path] = global_config.get_path(
            "nasa_srtm", "bronze"
        ),
        downloader: Optional[NasaSRTMDownloader] = None,
        cache_size: int = 10,
        data_store: Optional[DataStore] = None,
        clutter: ClutterInput = None,
        class_heights: Optional[Mapping[int, float]] = None,
        spacing_m: float = DEFAULT_P1812_SPACING_M,
        interpolate_voids: bool = True,
        max_void_gap: int = DEFAULT_MAX_VOID_GAP,
    ) -> None:
        if manager is not None:
            if not isinstance(manager, SRTMManager):
                raise TypeError(
                    f"manager must be an SRTMManager, got {type(manager).__name__}."
                )
            self.manager = manager
        else:
            self.manager = SRTMManager(
                srtm_directory=srtm_directory,
                downloader=downloader,
                cache_size=cache_size,
                data_store=data_store,
            )

        self.clutter_source: Optional[ClutterSource] = resolve_clutter_source(
            clutter, class_heights=class_heights
        )
        self.spacing_m = validate_positive_scalar(spacing_m, "spacing_m")
        if not isinstance(interpolate_voids, bool):
            raise ValueError(
                "interpolate_voids must be a bool, "
                f"got {type(interpolate_voids).__name__}."
            )
        self.interpolate_voids = interpolate_voids
        self.max_void_gap = validate_int_min(max_void_gap, "max_void_gap", 0)

    @classmethod
    def from_manager(
        cls,
        manager: SRTMManager,
        *,
        clutter: ClutterInput = None,
        class_heights: Optional[Mapping[int, float]] = None,
        spacing_m: float = DEFAULT_P1812_SPACING_M,
        interpolate_voids: bool = True,
        max_void_gap: int = DEFAULT_MAX_VOID_GAP,
    ) -> "PathProfileBuilder":
        """Construct a ``PathProfileBuilder`` reusing an existing ``SRTMManager``."""
        return cls(
            manager=manager,
            clutter=clutter,
            class_heights=class_heights,
            spacing_m=spacing_m,
            interpolate_voids=interpolate_voids,
            max_void_gap=max_void_gap,
        )

    def build(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        *,
        spacing_m: Optional[float] = None,
        num_points: Optional[int] = None,
        interpolate_voids: Optional[bool] = None,
        max_void_gap: Optional[int] = None,
        clutter: Any = _UNSET,
        class_heights: Optional[Mapping[int, float]] = None,
        zone: Optional[ArrayLike] = None,
        dct_km: float = _DEFAULT_COASTAL_DISTANCE_KM,
        dcr_km: float = _DEFAULT_COASTAL_DISTANCE_KM,
    ) -> pd.DataFrame:
        """Build an elevation and optional clutter profile between two WGS84 points.

        Parameters
        ----------
        start_lat, start_lon : float
            Transmitter coordinates in decimal degrees (WGS84).
        end_lat, end_lon : float
            Receiver coordinates in decimal degrees (WGS84).
        spacing_m : float, optional
            Target metric sample spacing in meters (> 0). Defaults to the
            builder's ``spacing_m`` (``30.0`` m) when ``num_points`` is omitted.
            Mutually exclusive with ``num_points``.
        num_points : int, optional
            Explicit sample count (>= 2). Mutually exclusive with ``spacing_m``.
        interpolate_voids : bool, optional
            Override the builder's void interpolation flag (default ``True``).
        max_void_gap : int, optional
            Override the maximum contiguous NaN void run length (default ``10``).
        clutter : ClutterInput, optional
            Per-call clutter source override (``"global_stack"`` for the
            experimental WorldCover 2020 + ETH Canopy Height + GHSL
            ``GHS_BUILT_H_ANBH`` stack for bare-earth ``h`` only,
            ``ClutterSource``, ``TifProcessor``, GeoTIFF path, callable, or
            ``None`` to disable clutter for this call; omit to use the
            builder's configured ``clutter_source``).
        class_heights : Mapping[int, float], optional
            Optional class-code-to-height mapping used when ``clutter`` is a
            per-call raster input.
        zone : int or ArrayLike, optional
            Optional ITU-R P.1812-8 radio-climatic zone code (``1`` sea,
            ``3`` coastal land, ``4`` inland) as a scalar or 1D array matching
            profile length. Defaults to all-inland (``zone_source="default_inland"``).
        dct_km : float, default=500.0
            Distance over land from transmitter toward the coast (km). Zeroed
            automatically when the transmitter lies in sea zone ``1``.
        dcr_km : float, default=500.0
            Distance over land from receiver toward the coast (km). Zeroed
            automatically when the receiver lies in sea zone ``1``.

        Returns
        -------
        pd.DataFrame
            Profile DataFrame with untouched SRTM surface-model ``elevation``,
            plus ``clutter_height_m`` (zeroed at indices ``0`` and ``-1``) when
            a clutter source is active, nullable ``Int64`` ``land_cover_class``
            at all samples when a categorical source is sampled, and optional
            ``zone``. Audit metadata is stored in ``profile.attrs``.
        """
        if spacing_m is not None and num_points is not None:
            raise ValueError(
                "Cannot specify both 'num_points' and 'spacing_m'."
            )

        resolved_interp = (
            self.interpolate_voids
            if interpolate_voids is None
            else interpolate_voids
        )
        if not isinstance(resolved_interp, bool):
            raise ValueError(
                "interpolate_voids must be a bool, "
                f"got {type(resolved_interp).__name__}."
            )

        resolved_max_gap = validate_int_min(
            self.max_void_gap if max_void_gap is None else max_void_gap,
            "max_void_gap",
            0,
        )
        validate_non_negative_scalar(dct_km, "dct_km")
        validate_non_negative_scalar(dcr_km, "dcr_km")

        if clutter is _UNSET:
            if class_heights is not None:
                raise ValueError(
                    "class_heights requires an explicit raster clutter argument."
                )
            active_clutter = self.clutter_source
        else:
            active_clutter = resolve_clutter_source(
                clutter, class_heights=class_heights
            )

        requested_spacing_m: Optional[float]
        if num_points is not None:
            requested_spacing_m = None
            profile = self.manager.get_elevation_profile(
                start_lat=start_lat,
                start_lon=start_lon,
                end_lat=end_lat,
                end_lon=end_lon,
                num_points=num_points,
                interpolate_voids=resolved_interp,
                max_void_gap=resolved_max_gap,
            )
        else:
            requested_spacing_m = (
                self.spacing_m
                if spacing_m is None
                else validate_positive_scalar(spacing_m, "spacing_m")
            )
            profile = self.manager.get_elevation_profile(
                start_lat=start_lat,
                start_lon=start_lon,
                end_lat=end_lat,
                end_lon=end_lon,
                spacing_m=requested_spacing_m,
                interpolate_voids=resolved_interp,
                max_void_gap=resolved_max_gap,
            )

        if (
            active_clutter is not None
            and requested_spacing_m is not None
            and requested_spacing_m < _MIN_CLUTTER_SPACING_M
        ):
            warnings.warn(
                f"Requested spacing_m={requested_spacing_m:g} m is finer than "
                "30 m with clutter enabled. Recommendation ITU-R P.1812-8 "
                "Section 3.2.1 advises profile spacing no less than the order "
                "of 30 m when adding representative clutter heights R.",
                UserWarning,
                stacklevel=2,
            )

        n = len(profile)

        clutter_source_name = "none"
        clutter_skipped = True
        ignored_endpoints: Optional[dict[str, float]] = None
        extra_clutter_meta: dict[str, Any] = {}

        if active_clutter is not None:
            (
                _,
                clutter_source_name,
                ignored_endpoints,
                extra_clutter_meta,
            ) = attach_clutter_sample(profile, active_clutter)
            clutter_skipped = False

        zone_arr, zone_source, resolved_dct_km, resolved_dcr_km = resolve_zone_inputs(
            zone, expected_len=n, dct_km=dct_km, dcr_km=dcr_km
        )
        if zone_arr is not None:
            profile["zone"] = zone_arr

        total_distance_km = float(profile["distance_km"].iloc[-1])
        actual_spacing_m = (
            (total_distance_km * 1000.0) / (n - 1) if n > 1 else 0.0
        )

        profile.attrs.update(
            {
                "elevation_source": "srtm_surface_model",
                "spacing_m": requested_spacing_m,
                "actual_spacing_m": actual_spacing_m,
                "interpolate_voids": resolved_interp,
                "max_void_gap": resolved_max_gap,
                "clutter_source": clutter_source_name,
                "clutter_skipped": clutter_skipped,
                "ignored_endpoint_clutter_m": ignored_endpoints,
                "zone_source": zone_source,
                "dct_km": resolved_dct_km,
                "dcr_km": resolved_dcr_km,
                **extra_clutter_meta,
            }
        )
        return profile
