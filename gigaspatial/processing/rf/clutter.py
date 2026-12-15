"""Representative clutter height sources for ITU-R P.1812-8 path profiles.

Provides the abstract ``ClutterSource`` interface, the experimental global
composite stack ``GlobalStackClutterSource`` (ESA WorldCover 2020 + ETH Global
Canopy Height 2020 + GHSL ``GHS_BUILT_H_ANBH`` 2018 at 100 m with fixed
ITU-R P.1812 Table 2 fallbacks, for bare-earth terrain ``h`` only), and
user-supplied implementations wrapping a GeoTIFF / ``TifProcessor`` or a Python
callable ``(lats, lons) -> clutter_heights_m``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Optional, Union
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform
from shapely.geometry import MultiPoint, Point

from gigaspatial.core.io.data_store import DataStore
from gigaspatial.processing.rf._validation import (
    validate_int_min,
    validate_non_negative_scalar,
)
from gigaspatial.processing.tif_processor import TifProcessor

_WGS84_CRS = CRS.from_epsg(4326)

_WORLDCOVER_NODATA: float = 0.0
_WORLDCOVER_TREE_COVER: int = 10
_WORLDCOVER_SHRUBLAND: int = 20
_WORLDCOVER_GRASSLAND: int = 30
_WORLDCOVER_CROPLAND: int = 40
_WORLDCOVER_BUILT_UP: int = 50
_WORLDCOVER_BARE: int = 60
_WORLDCOVER_SNOW_ICE: int = 70
_WORLDCOVER_WATER: int = 80
_WORLDCOVER_WETLAND: int = 90
_WORLDCOVER_MANGROVES: int = 95
_WORLDCOVER_MOSS_LICHEN: int = 100

_ETH_CANOPY_NODATA: float = 255.0
_ZERO_CLUTTER_CLASSES: frozenset[int] = frozenset(
    {_WORLDCOVER_SNOW_ICE, _WORLDCOVER_WATER}
)

# Fixed ITU-R P.1812 Table 2 fallback heights (m) by ESA WorldCover 2020 class.
WORLDCOVER_TABLE2_HEIGHTS_M: Mapping[int, float] = MappingProxyType(
    {
        _WORLDCOVER_TREE_COVER: 15.0,
        _WORLDCOVER_SHRUBLAND: 0.0,
        _WORLDCOVER_GRASSLAND: 0.0,
        _WORLDCOVER_CROPLAND: 0.0,
        _WORLDCOVER_BUILT_UP: 10.0,
        _WORLDCOVER_BARE: 0.0,
        _WORLDCOVER_SNOW_ICE: 0.0,
        _WORLDCOVER_WATER: 0.0,
        _WORLDCOVER_WETLAND: 0.0,
        _WORLDCOVER_MANGROVES: 15.0,
        _WORLDCOVER_MOSS_LICHEN: 0.0,
    }
)


@dataclass(frozen=True)
class ClutterSample:
    """Sampled representative clutter heights and optional land-cover classes.

    Attributes
    ----------
    clutter_heights_m : np.ndarray
        1D ``float64`` array of non-negative finite representative clutter
        heights in meters aligned to the sampled profile coordinates.
    land_cover_class : pandas.arrays.IntegerArray or None, default=None
        Optional nullable ``Int64`` array of sampled categorical land-cover
        codes aligned to every profile point (with ``pd.NA`` for nodata or
        out-of-bounds pixels).
    source_name : str, default="custom"
        Short provenance label recorded in profile and link-budget metadata.
    metadata : dict, default={}
        Optional additional source provenance metadata.
    """

    clutter_heights_m: NDArray[np.float64]
    land_cover_class: Optional[pd.arrays.IntegerArray] = None
    source_name: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_clutter_heights(
    values: Any,
    expected_len: int,
    *,
    name: str = "clutter_heights_m",
) -> NDArray[np.float64]:
    """Validate a 1D array of finite, non-negative clutter heights in meters."""
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array of length {expected_len}, "
            f"got shape {raw.shape}."
        )
    if len(raw) != expected_len:
        raise ValueError(
            f"{name} length ({len(raw)}) must match profile length ({expected_len})."
        )
    if raw.dtype == np.bool_ or (
        raw.dtype == object
        and any(isinstance(v, (bool, np.bool_)) for v in raw.tolist())
    ):
        raise ValueError(f"{name} must contain numeric heights, not booleans.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values in meters.") from exc

    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} must contain only finite values (no NaN or +/-inf)."
        )
    if np.any(arr < 0.0):
        min_val = float(np.min(arr))
        raise ValueError(
            f"{name} must be >= 0 meters (no negative heights); got min {min_val:g} m."
        )
    return arr


def _validate_lat_lon_inputs(
    lats: ArrayLike, lons: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.ndim != 1 or lon_arr.ndim != 1 or len(lat_arr) != len(lon_arr):
        raise ValueError(
            "lats and lons must be 1D arrays of equal length, "
            f"got shapes {lat_arr.shape} and {lon_arr.shape}."
        )
    if not (np.all(np.isfinite(lat_arr)) and np.all(np.isfinite(lon_arr))):
        raise ValueError("lats and lons must contain only finite values.")
    return lat_arr, lon_arr


class ClutterSource(ABC):
    """Abstract interface for sampling representative clutter heights along a path."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Short provenance label recorded in profile and link-budget metadata."""

    @abstractmethod
    def sample(
        self,
        lats: NDArray[np.float64],
        lons: NDArray[np.float64],
    ) -> ClutterSample:
        """Sample representative clutter heights in meters at WGS84 coordinates.

        Parameters
        ----------
        lats : np.ndarray
            1D array of WGS84 latitudes in decimal degrees.
        lons : np.ndarray
            1D array of WGS84 longitudes in decimal degrees.

        Returns
        -------
        ClutterSample
            Finite, non-negative representative clutter heights in meters (and
            optional nullable ``Int64`` land-cover classes) aligned to the
            requested coordinates.
        """


class RasterClutterSource(ClutterSource):
    """Sample representative clutter heights from a GeoTIFF or ``TifProcessor``.

    Supports two raster conventions:

    - **Continuous heights** (``class_heights=None``): pixel values are
      interpreted directly as clutter heights in meters. Declared raster
      nodata and out-of-bounds pixels fall back to ``default_height_m``;
      non-finite or negative data pixels raise ``ValueError``.
    - **Categorical land cover** (``class_heights`` provided): integer pixel
      codes are recorded as nullable ``Int64`` in ``land_cover_class`` and
      mapped to heights in meters via ``class_heights`` (with nodata,
      out-of-bounds, and unmapped codes falling back to ``default_height_m``).

    Sample coordinates in WGS84 (``EPSG:4326``) are reprojected automatically
    into the raster's native CRS when the raster uses a projected or
    non-WGS84 CRS.
    """

    def __init__(
        self,
        raster: Union[TifProcessor, str, Path],
        *,
        class_heights: Optional[Mapping[int, float]] = None,
        default_height_m: float = 0.0,
        nodata: Optional[float] = None,
        band: int = 1,
        name: Optional[str] = None,
    ) -> None:
        self._default_height_m = validate_non_negative_scalar(
            default_height_m, "default_height_m"
        )
        self._band = validate_int_min(band, "band", 1)

        if nodata is not None:
            if isinstance(nodata, (bool, np.bool_)):
                raise ValueError(f"nodata must be numeric or None, got {nodata!r}.")
            try:
                self._nodata: Optional[float] = float(nodata)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"nodata must be numeric or None, got {nodata!r}."
                ) from exc
        else:
            self._nodata = None

        self._class_heights: Optional[dict[int, float]] = None
        if class_heights is not None:
            if not isinstance(class_heights, Mapping):
                raise TypeError(
                    f"class_heights must be a mapping of int -> float, "
                    f"got {type(class_heights).__name__}."
                )
            validated_map: dict[int, float] = {}
            for code, height in class_heights.items():
                if isinstance(code, (bool, np.bool_)) or not isinstance(
                    code, (int, np.integer)
                ):
                    raise ValueError(
                        f"class_heights keys must be integers, got {code!r}."
                    )
                validated_map[int(code)] = validate_non_negative_scalar(
                    height, f"class_heights[{code}]"
                )
            self._class_heights = validated_map

        if isinstance(raster, TifProcessor):
            self._tif_processor: Optional[TifProcessor] = raster
            self._path: Optional[Path] = None
            default_name = (
                f"raster:{raster.dataset_paths[0].name}"
                if getattr(raster, "dataset_paths", None)
                else "raster:tif_processor"
            )
        elif isinstance(raster, (str, Path)):
            path = Path(raster)
            if not path.exists():
                raise FileNotFoundError(f"Clutter raster not found: {path}")
            self._tif_processor = None
            self._path = path
            default_name = f"raster:{path.name}"
        else:
            raise TypeError(
                "raster must be a TifProcessor, str, or Path, "
                f"got {type(raster).__name__}."
            )

        self._name = name if name is not None else default_name

    @property
    def source_name(self) -> str:
        return self._name

    @contextmanager
    def _open_dataset(self) -> Iterator[rasterio.DatasetReader]:
        if self._tif_processor is not None:
            with self._tif_processor.open_dataset() as src:
                yield src
        else:
            assert self._path is not None
            with rasterio.open(self._path) as src:
                yield src

    def sample(
        self,
        lats: NDArray[np.float64],
        lons: NDArray[np.float64],
    ) -> ClutterSample:
        lat_arr, lon_arr = _validate_lat_lon_inputs(lats, lons)
        n = len(lat_arr)
        if n == 0:
            return ClutterSample(
                clutter_heights_m=np.empty(0, dtype=np.float64),
                land_cover_class=(
                    pd.array([], dtype="Int64")
                    if self._class_heights is not None
                    else None
                ),
                source_name=self.source_name,
            )

        with self._open_dataset() as src:
            if self._band > src.count:
                raise ValueError(
                    f"Requested band {self._band} exceeds raster band count {src.count}."
                )
            if src.crs is not None and src.crs != _WGS84_CRS:
                xs, ys = warp_transform(
                    _WGS84_CRS, src.crs, lon_arr.tolist(), lat_arr.tolist()
                )
                coords = list(zip(xs, ys))
            else:
                coords = list(zip(lon_arr.tolist(), lat_arr.tolist()))

            sampled = list(src.sample(coords, indexes=self._band, masked=True))

        explicit_nodata_is_nan = (
            self._nodata is not None and np.isnan(self._nodata)
        )

        def _is_missing(item: Any) -> bool:
            if bool(np.ma.is_masked(item)):
                return True
            if self._nodata is not None:
                val = float(np.asarray(item.data).ravel()[0])
                if explicit_nodata_is_nan:
                    return bool(np.isnan(val))
                return val == self._nodata
            return False

        if self._class_heights is None:
            heights = np.empty(n, dtype=np.float64)
            for idx, item in enumerate(sampled):
                if _is_missing(item):
                    heights[idx] = self._default_height_m
                else:
                    heights[idx] = float(np.asarray(item.data).ravel()[0])
            heights = validate_clutter_heights(
                heights, expected_len=n, name="clutter_heights_m"
            )
            return ClutterSample(
                clutter_heights_m=heights,
                land_cover_class=None,
                source_name=self.source_name,
            )

        heights = np.empty(n, dtype=np.float64)
        classes: list[Optional[int]] = []
        for idx, item in enumerate(sampled):
            if _is_missing(item):
                classes.append(None)
                heights[idx] = self._default_height_m
            else:
                val = float(np.asarray(item.data).ravel()[0])
                if not np.isfinite(val) or not val.is_integer():
                    raise ValueError(
                        f"Categorical clutter raster contains non-integer value {val!r}."
                    )
                code = int(val)
                classes.append(code)
                heights[idx] = self._class_heights.get(code, self._default_height_m)

        return ClutterSample(
            clutter_heights_m=heights,
            land_cover_class=pd.array(classes, dtype="Int64"),
            source_name=self.source_name,
        )


class CallableClutterSource(ClutterSource):
    """Adapter wrapping a user callable ``(lats, lons) -> clutter_heights_m``."""

    def __init__(
        self,
        func: Callable[[NDArray[np.float64], NDArray[np.float64]], Any],
        *,
        name: Optional[str] = None,
    ) -> None:
        if not callable(func):
            raise TypeError(
                f"func must be callable, got {type(func).__name__}."
            )
        self._func = func
        if name is not None:
            self._name = name
        else:
            fn_name = getattr(func, "__name__", None)
            self._name = (
                fn_name
                if isinstance(fn_name, str) and fn_name and fn_name != "<lambda>"
                else "callable"
            )

    @property
    def source_name(self) -> str:
        return self._name

    def sample(
        self,
        lats: NDArray[np.float64],
        lons: NDArray[np.float64],
    ) -> ClutterSample:
        lat_arr, lon_arr = _validate_lat_lon_inputs(lats, lons)
        n = len(lat_arr)
        raw = self._func(lat_arr, lon_arr)
        if isinstance(raw, ClutterSample):
            heights = validate_clutter_heights(
                raw.clutter_heights_m, expected_len=n, name="clutter_heights_m"
            )
            land_cover = raw.land_cover_class
            if land_cover is not None:
                land_cover = pd.array(land_cover, dtype="Int64")
                if len(land_cover) != n:
                    raise ValueError(
                        f"land_cover_class length ({len(land_cover)}) must match "
                        f"profile length ({n})."
                    )
            return ClutterSample(
                clutter_heights_m=heights,
                land_cover_class=land_cover,
                source_name=raw.source_name or self.source_name,
                metadata=dict(raw.metadata),
            )

        heights = validate_clutter_heights(
            raw, expected_len=n, name="clutter_heights_m"
        )
        return ClutterSample(
            clutter_heights_m=heights,
            land_cover_class=None,
            source_name=self.source_name,
        )


def _points_query_geometry(
    lats: NDArray[np.float64], lons: NDArray[np.float64]
) -> Union[Point, MultiPoint]:
    if len(lats) == 1:
        return Point(float(lons[0]), float(lats[0]))
    return MultiPoint(list(zip(lons.tolist(), lats.tolist())))


def _load_handler_processors(
    handler: Any,
    query_geom: Union[Point, MultiPoint],
    *,
    ensure_available: bool,
    extra_kwargs: Optional[dict[str, Any]] = None,
) -> list[TifProcessor]:
    kwargs: dict[str, Any] = {
        "crop_to_source": False,
        "ensure_available": ensure_available,
        "merge_rasters": False,
    }
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    loaded = handler.load_data(query_geom, **kwargs)
    if loaded is None:
        return []
    if isinstance(loaded, TifProcessor):
        return [loaded]
    return [proc for proc in loaded if proc is not None]


def _sample_tif_processors(
    processors: list[TifProcessor],
    lats: NDArray[np.float64],
    lons: NDArray[np.float64],
    *,
    extra_nodata: Optional[float] = None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Sample band 1 at WGS84 coordinates across one or more ``TifProcessor`` tiles."""
    n = len(lats)
    values = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if n == 0 or not processors:
        return values, valid

    try:
        for proc in processors:
            remaining = np.flatnonzero(~valid)
            if remaining.size == 0:
                break
            with proc.open_dataset() as src:
                rem_lons = lons[remaining]
                rem_lats = lats[remaining]
                if src.crs is not None and src.crs != _WGS84_CRS:
                    xs_list, ys_list = warp_transform(
                        _WGS84_CRS, src.crs, rem_lons.tolist(), rem_lats.tolist()
                    )
                    xs = np.asarray(xs_list, dtype=np.float64)
                    ys = np.asarray(ys_list, dtype=np.float64)
                else:
                    xs = rem_lons
                    ys = rem_lats

                left, bottom, right, top = src.bounds
                in_bounds = (
                    (xs >= left) & (xs <= right) & (ys >= bottom) & (ys <= top)
                )
                sub_indices = np.flatnonzero(in_bounds)
                if sub_indices.size == 0:
                    continue

                coords = list(zip(xs[sub_indices].tolist(), ys[sub_indices].tolist()))
                sampled = list(src.sample(coords, indexes=1, masked=True))

            for local_pos, item in enumerate(sampled):
                if bool(np.ma.is_masked(item)):
                    continue
                val = float(np.asarray(item.data).ravel()[0])
                if not np.isfinite(val):
                    continue
                if extra_nodata is not None and val == extra_nodata:
                    continue
                target_idx = int(remaining[sub_indices[local_pos]])
                values[target_idx] = val
                valid[target_idx] = True
    finally:
        for proc in processors:
            proc.cleanup()

    return values, valid


_GLOBAL_STACK_WARNING_EMITTED: bool = False
_GLOBAL_STACK_WARNING_MESSAGE: str = (
    "GlobalStackClutterSource is experimental and must be paired with "
    "bare-earth terrain h. On SRTM (a surface model), it biased P.1812 "
    "path loss by about +13 dB in the UK Ofcom benchmark "
    "(https://github.com/unicef/giga-spatial/blob/main/benchmarks/rf_p1812/results.md). "
    "With SRTM, use R = 0 (clutter=None) instead."
)


def _warn_global_stack_once(*, stacklevel: int = 3) -> None:
    """Emit the experimental global clutter stack warning once per process."""
    global _GLOBAL_STACK_WARNING_EMITTED
    if not _GLOBAL_STACK_WARNING_EMITTED:
        _GLOBAL_STACK_WARNING_EMITTED = True
        warnings.warn(
            _GLOBAL_STACK_WARNING_MESSAGE,
            UserWarning,
            stacklevel=stacklevel,
        )


class GlobalStackClutterSource(ClutterSource):
    """Experimental global composite clutter stack for ITU-R P.1812-8 profiles.

    Intended only for bare-earth terrain ``h``. Do not pair with SRTM (a
    surface model that already embeds partial canopy and building height); in
    the UK Ofcom benchmark on SRTM 30 m, this stack biased P.1812 path loss by
    about +13 dB at both 915.95 MHz and 5850.00 MHz. Constructing this class
    emits a ``UserWarning`` once per process.

    Combines three global, no-login, CC BY 4.0 datasets using GigaSpatial's
    existing handlers:

    1. ``ESAWorldCoverHandler(year=2020)`` (10 m land cover, pinned to 2020
       to match ETH Global Canopy Height's WorldCover 2020 mask).
    2. ``ETHCanopyHeightHandler()`` (10 m, 2020, ``layer="height"``, whole
       meters in ``uint8`` with ``255`` as nodata).
    3. ``GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)``
       (100 m / 3 arc-second WGS84 average net building height in meters).

    Combination rule and fixed ITU-R P.1812 Table 2 fallbacks:

    - Permanent water (``80``) and snow/ice (``70``) always yield ``0.0`` m.
    - Built-up (``50``) uses GHSL ``GHS_BUILT_H_ANBH`` when enabled and valid
      ``> 0.0`` m, falling back to ``10.0`` m when GHSL is absent, nodata,
      or ``0``.
    - All other WorldCover classes use ETH canopy height when enabled and valid
      (``!= 255``), falling back to Table 2 heights: tree cover (``10``) and
      mangroves (``95``) map to ``15.0`` m; shrubland (``20``), grassland
      (``30``), cropland (``40``), bare/sparse vegetation (``60``), herbaceous
      wetland (``90``), moss and lichen (``100``), and nodata (``0``) map to
      ``0.0`` m.

    Handlers are instantiated lazily on first ``sample()`` call unless
    pre-configured instances are passed explicitly.

    Parameters
    ----------
    worldcover_handler : ESAWorldCoverHandler, optional
        Pre-configured WorldCover handler. When omitted, instantiates
        ``ESAWorldCoverHandler(year=2020)`` on first use.
    eth_handler : ETHCanopyHeightHandler, optional
        Pre-configured ETH canopy height handler. When omitted and
        ``use_eth_canopy=True``, instantiates ``ETHCanopyHeightHandler()`` on
        first use.
    ghsl_handler : GHSLDataHandler, optional
        Pre-configured GHSL handler. When omitted and
        ``use_ghsl_buildings=True``, instantiates
        ``GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)``
        on first use.
    use_eth_canopy : bool, default=True
        Whether to sample ETH Global Canopy Height 2020 on non-built-up,
        non-water, non-snow classes.
    use_ghsl_buildings : bool, default=True
        Whether to sample GHSL ``GHS_BUILT_H_ANBH`` on WorldCover built-up
        (``50``) pixels.
    data_store : DataStore, optional
        Optional data store passed to lazily created handlers.
    ensure_available : bool, default=True
        Forwarded to each handler's ``load_data`` call.
    name : str, optional
        Optional provenance label overriding the default stack identifier.
    """

    def __init__(
        self,
        *,
        worldcover_handler: Optional[Any] = None,
        eth_handler: Optional[Any] = None,
        ghsl_handler: Optional[Any] = None,
        use_eth_canopy: bool = True,
        use_ghsl_buildings: bool = True,
        data_store: Optional[DataStore] = None,
        ensure_available: bool = True,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(use_eth_canopy, bool):
            raise ValueError(
                "use_eth_canopy must be a bool, "
                f"got {type(use_eth_canopy).__name__}."
            )
        if not isinstance(use_ghsl_buildings, bool):
            raise ValueError(
                "use_ghsl_buildings must be a bool, "
                f"got {type(use_ghsl_buildings).__name__}."
            )
        if not isinstance(ensure_available, bool):
            raise ValueError(
                "ensure_available must be a bool, "
                f"got {type(ensure_available).__name__}."
            )
        if not use_eth_canopy and eth_handler is not None:
            raise ValueError(
                "Cannot supply eth_handler when use_eth_canopy=False."
            )
        if not use_ghsl_buildings and ghsl_handler is not None:
            raise ValueError(
                "Cannot supply ghsl_handler when use_ghsl_buildings=False."
            )

        self._worldcover_handler = worldcover_handler
        self._eth_handler = eth_handler
        self._ghsl_handler = ghsl_handler
        self._use_eth_canopy = use_eth_canopy
        self._use_ghsl_buildings = use_ghsl_buildings
        self._data_store = data_store
        self._ensure_available = ensure_available

        datasets = ["esa_worldcover_2020"]
        if self._use_eth_canopy:
            datasets.append("eth_canopy_height_2020")
        if self._use_ghsl_buildings:
            datasets.append("ghsl_built_h_anbh_2018_100m")
        self._clutter_stack: tuple[str, ...] = tuple(datasets)
        self._name = name if name is not None else "+".join(self._clutter_stack)
        _warn_global_stack_once(stacklevel=3)

    @property
    def clutter_stack(self) -> tuple[str, ...]:
        """Ordered dataset identifiers active in this composite clutter stack."""
        return self._clutter_stack

    @property
    def source_name(self) -> str:
        return self._name

    def _get_worldcover_handler(self) -> Any:
        if self._worldcover_handler is None:
            from gigaspatial.handlers.esa_worldcover import ESAWorldCoverHandler

            if self._data_store is not None:
                self._worldcover_handler = ESAWorldCoverHandler(
                    year=2020, data_store=self._data_store
                )
            else:
                self._worldcover_handler = ESAWorldCoverHandler(year=2020)
        return self._worldcover_handler

    def _get_eth_handler(self) -> Any:
        if self._eth_handler is None:
            from gigaspatial.handlers.eth_canopy_height import (
                ETHCanopyHeightHandler,
            )

            if self._data_store is not None:
                self._eth_handler = ETHCanopyHeightHandler(
                    data_store=self._data_store
                )
            else:
                self._eth_handler = ETHCanopyHeightHandler()
        return self._eth_handler

    def _get_ghsl_handler(self) -> Any:
        if self._ghsl_handler is None:
            from gigaspatial.handlers.ghsl import GHSLDataHandler

            if self._data_store is not None:
                self._ghsl_handler = GHSLDataHandler(
                    product="GHS_BUILT_H_ANBH",
                    year=2018,
                    resolution=100,
                    data_store=self._data_store,
                )
            else:
                self._ghsl_handler = GHSLDataHandler(
                    product="GHS_BUILT_H_ANBH",
                    year=2018,
                    resolution=100,
                )
        return self._ghsl_handler

    def _sample_subset(
        self,
        handler: Any,
        lat_arr: NDArray[np.float64],
        lon_arr: NDArray[np.float64],
        indices: list[int],
        *,
        strictly_positive: bool = False,
        extra_nodata: Optional[float] = None,
        load_kwargs: Optional[dict[str, Any]] = None,
    ) -> dict[int, float]:
        idx_arr = np.asarray(indices, dtype=np.intp)
        sub_lats = lat_arr[idx_arr]
        sub_lons = lon_arr[idx_arr]
        processors = _load_handler_processors(
            handler,
            _points_query_geometry(sub_lats, sub_lons),
            ensure_available=self._ensure_available,
            extra_kwargs=load_kwargs,
        )
        vals, valid = _sample_tif_processors(
            processors,
            sub_lats,
            sub_lons,
            extra_nodata=extra_nodata,
        )
        results: dict[int, float] = {}
        for pos, orig_idx in enumerate(indices):
            if not valid[pos]:
                continue
            val = float(vals[pos])
            if (val > 0.0) if strictly_positive else (val >= 0.0):
                results[orig_idx] = val
        return results

    def sample(
        self,
        lats: NDArray[np.float64],
        lons: NDArray[np.float64],
    ) -> ClutterSample:
        lat_arr, lon_arr = _validate_lat_lon_inputs(lats, lons)
        n = len(lat_arr)
        meta = {"clutter_stack": list(self._clutter_stack)}
        if n == 0:
            return ClutterSample(
                clutter_heights_m=np.empty(0, dtype=np.float64),
                land_cover_class=pd.array([], dtype="Int64"),
                source_name=self.source_name,
                metadata=meta,
            )

        wc_handler = self._get_worldcover_handler()
        wc_geom = _points_query_geometry(lat_arr, lon_arr)
        wc_processors = _load_handler_processors(
            wc_handler,
            wc_geom,
            ensure_available=self._ensure_available,
        )
        wc_vals, wc_valid = _sample_tif_processors(
            wc_processors,
            lat_arr,
            lon_arr,
            extra_nodata=_WORLDCOVER_NODATA,
        )

        land_cover_codes: list[Optional[int]] = []
        built_up_indices: list[int] = []
        canopy_indices: list[int] = []
        for idx in range(n):
            if not wc_valid[idx]:
                land_cover_codes.append(None)
                continue
            val = float(wc_vals[idx])
            if not val.is_integer():
                raise ValueError(
                    f"WorldCover raster contains non-integer class code {val!r}."
                )
            code = int(val)
            land_cover_codes.append(code)
            if code == _WORLDCOVER_BUILT_UP:
                built_up_indices.append(idx)
            elif code not in _ZERO_CLUTTER_CLASSES:
                canopy_indices.append(idx)

        ghsl_by_idx: dict[int, float] = {}
        if self._use_ghsl_buildings and built_up_indices:
            ghsl_by_idx = self._sample_subset(
                self._get_ghsl_handler(),
                lat_arr,
                lon_arr,
                built_up_indices,
                strictly_positive=True,
            )

        eth_by_idx: dict[int, float] = {}
        if self._use_eth_canopy and canopy_indices:
            eth_by_idx = self._sample_subset(
                self._get_eth_handler(),
                lat_arr,
                lon_arr,
                canopy_indices,
                extra_nodata=_ETH_CANOPY_NODATA,
                load_kwargs={"layer": "height"},
            )

        heights = np.zeros(n, dtype=np.float64)
        for idx, code in enumerate(land_cover_codes):
            if code is None or code in _ZERO_CLUTTER_CLASSES:
                heights[idx] = 0.0
            elif code == _WORLDCOVER_BUILT_UP:
                heights[idx] = ghsl_by_idx.get(
                    idx, WORLDCOVER_TABLE2_HEIGHTS_M[_WORLDCOVER_BUILT_UP]
                )
            elif idx in eth_by_idx:
                heights[idx] = eth_by_idx[idx]
            else:
                heights[idx] = WORLDCOVER_TABLE2_HEIGHTS_M.get(code, 0.0)

        heights = validate_clutter_heights(
            heights, expected_len=n, name="clutter_heights_m"
        )
        return ClutterSample(
            clutter_heights_m=heights,
            land_cover_class=pd.array(land_cover_codes, dtype="Int64"),
            source_name=self.source_name,
            metadata=meta,
        )


ClutterInput = Union[
    None,
    ClutterSource,
    TifProcessor,
    str,
    Path,
    Callable[[NDArray[np.float64], NDArray[np.float64]], Any],
]


def resolve_clutter_source(
    clutter: ClutterInput,
    *,
    class_heights: Optional[Mapping[int, float]] = None,
) -> Optional[ClutterSource]:
    """Normalize a user-supplied ``clutter`` argument into a ``ClutterSource``."""
    if clutter is None:
        if class_heights is not None:
            raise ValueError(
                "class_heights requires a raster clutter input "
                "(TifProcessor or GeoTIFF path)."
            )
        return None
    if isinstance(clutter, ClutterSource):
        if class_heights is not None:
            raise ValueError(
                "Cannot pass class_heights together with a ClutterSource instance; "
                "pass class_heights to RasterClutterSource instead."
            )
        return clutter
    if isinstance(clutter, TifProcessor):
        return RasterClutterSource(clutter, class_heights=class_heights)
    if isinstance(clutter, str):
        if clutter == "default":
            raise ValueError(
                "clutter='default' is not supported; use clutter='global_stack' "
                "for the experimental WorldCover + ETH + GHSL stack (with "
                "bare-earth h), or clutter=None with SRTM."
            )
        if clutter == "global_stack":
            if class_heights is not None:
                raise ValueError(
                    "Cannot pass class_heights together with clutter='global_stack'; "
                    "the global clutter stack uses fixed ITU-R P.1812 Table 2 fallbacks."
                )
            return GlobalStackClutterSource()
        return RasterClutterSource(clutter, class_heights=class_heights)
    if isinstance(clutter, Path):
        return RasterClutterSource(clutter, class_heights=class_heights)
    if callable(clutter):
        if class_heights is not None:
            raise ValueError(
                "Cannot pass class_heights together with a callable clutter source."
            )
        return CallableClutterSource(clutter)
    raise TypeError(
        "clutter must be None, 'global_stack', a ClutterSource, a TifProcessor, a "
        f"GeoTIFF path, or a callable (lats, lons) -> clutter_heights_m, got "
        f"{type(clutter).__name__}."
    )
