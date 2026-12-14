"""Representative clutter height sources for ITU-R P.1812-8 path profiles.

Provides the abstract ``ClutterSource`` interface along with user-supplied
implementations wrapping a GeoTIFF / ``TifProcessor`` (continuous height
meters or categorical land-cover codes mapped via ``class_heights``) or a
Python callable ``(lats, lons) -> clutter_heights_m``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform

from gigaspatial.processing.rf._validation import (
    validate_int_min,
    validate_non_negative_scalar,
)
from gigaspatial.processing.tif_processor import TifProcessor

_WGS84_CRS = CRS.from_epsg(4326)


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
            raise NotImplementedError(
                "clutter='default' (WorldCover 2020 + ETH + GHSL ANBH stack) "
                "is not yet implemented."
            )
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
        "clutter must be None, a ClutterSource, a TifProcessor, a GeoTIFF "
        f"path, or a callable (lats, lons) -> clutter_heights_m, got "
        f"{type(clutter).__name__}."
    )
