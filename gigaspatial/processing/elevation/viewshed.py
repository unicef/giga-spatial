"""Pure-NumPy single-observer viewshed analysis over local metric grids.

Provides ``ViewshedConfig``, ``ViewshedResult``, and ``ViewshedAnalyzer`` in
``gigaspatial.processing.elevation`` with zero external viewshed backends and
zero clutter handler imports. Supports effective Earth-radius ``k``-factor
curvature (fixed ``4/3`` or ITU-R P.453 via ``refractivity``), optional
first-Fresnel zone clearance (reusing public :func:`fresnel_radius`), optional
clutter rasters or callables, GeoTIFF / :class:`TifProcessor` export, and
candidate point sampling for towers and clinics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal, Optional, Union
import weakref

import geopandas as gpd
import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pyproj import Transformer
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, array_bounds
from rasterio.warp import Resampling, reproject
from shapely.geometry import Point

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.handlers.nasa.srtm import NasaSRTMDownloader
from gigaspatial.processing.elevation.los_analyzer import fresnel_radius
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.tif_processor import TifProcessor

_EARTH_RADIUS_M: float = 6_371_000.0
_WGS84_CRS: CRS = CRS.from_epsg(4326)
DEFAULT_MAX_CELLS: int = 4_500_000

_VISIBLE_COLOR: str = "#00d2d3"
_OBSTRUCTED_COLOR: str = "#ff6b6b"
_OBSERVER_COLOR: str = "#feca57"
# (fill, outline, symbol); must contrast with both heatmap colour scales.
_TARGET_MARKERS: dict[str, tuple[str, str, str]] = {
    "visible": ("#ffffff", "#000000", "circle"),
    "obstructed": ("#000000", "#ffffff", "x"),
    "outside": ("#bdbdbd", "#000000", "square"),
}
_AXIS_MARGIN: float = 0.03
_CLEARANCE_COLOR_PERCENTILE: float = 95.0
# RdBu ends with a hard break at 0 m instead of a white midpoint, so the sign
# of small clearances stays visible when deep obstructions set the range.
_CLEARANCE_COLORSCALE: list[list[Any]] = [
    [0.0, "#67001f"],
    [0.5, "#f4a582"],
    [0.5, "#92c5de"],
    [1.0, "#053061"],
]

ClutterInput = Union[
    NDArray[np.floating],
    TifProcessor,
    str,
    Path,
    Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    strict_min: bool = False,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if min_value is not None:
        if strict_min and parsed <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {value!r}.")
        if not strict_min and parsed < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value!r}.")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}.")
    return parsed


def _validate_lat_lon(lat: Any, lon: Any) -> tuple[float, float]:
    lat_val = _validate_finite_float(
        lat, "lat", min_value=-90.0, max_value=90.0
    )
    lon_val = _validate_finite_float(
        lon, "lon", min_value=-180.0, max_value=180.0
    )
    return lat_val, lon_val


def _validate_class_heights(
    class_heights: Optional[Mapping[int, float]],
) -> Optional[dict[int, float]]:
    if class_heights is None:
        return None
    if not isinstance(class_heights, Mapping) or len(class_heights) == 0:
        raise ValueError(
            "class_heights must be a non-empty mapping of integer class codes "
            "to non-negative heights in meters."
        )
    validated: dict[int, float] = {}
    for code, height in class_heights.items():
        if isinstance(code, (bool, np.bool_)) or not isinstance(
            code, (int, np.integer)
        ):
            raise ValueError(
                f"class_heights keys must be integer class codes, got {code!r}."
            )
        h_val = _validate_finite_float(
            height, f"class_heights[{code!r}]", min_value=0.0
        )
        validated[int(code)] = h_val
    return validated


def _perimeter_cell_count(height: int, width: int) -> int:
    """Return the number of boundary cells on an ``(height, width)`` grid."""
    if height <= 0 or width <= 0:
        return 0
    if height == 1 or width == 1:
        return height * width
    return 2 * (height - 1) + 2 * (width - 1)


def _build_aeqd_grid(
    observer_lat: float,
    observer_lon: float,
    radius_km: float,
    resolution_m: float,
) -> tuple[Affine, CRS, int, int]:
    """Construct a centered local Azimuthal Equidistant metric grid."""
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={observer_lat:.10f} +lon_0={observer_lon:.10f} "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    radius_m = radius_km * 1000.0
    half_cells = max(1, int(math.ceil(radius_m / resolution_m - 1e-9)))
    size = 2 * half_cells + 1
    origin = (half_cells + 0.5) * resolution_m
    transform = Affine.translation(-origin, origin) * Affine.scale(
        resolution_m, -resolution_m
    )
    return transform, crs, size, size


def _check_max_cells(height: int, width: int, max_cells: int) -> None:
    n_cells = int(height) * int(width)
    if n_cells > max_cells:
        raise ValueError(
            f"Requested viewshed grid ({height} x {width} = {n_cells:,} cells) "
            f"exceeds max_cells={max_cells:,}. Use a coarser resolution_m or "
            "smaller radius_km, or use gdal_viewshed for larger grids."
        )


def _check_geometric_radials(
    n_radials: Optional[int], height: int, width: int
) -> int:
    perimeter = _perimeter_cell_count(height, width)
    if n_radials is not None and n_radials < perimeter:
        raise ValueError(
            f"Geometric viewshed requires n_radials >= perimeter cell count "
            f"({perimeter:,} for a {height} x {width} grid), got n_radials={n_radials:,}."
        )
    return perimeter


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ViewshedConfig(BaseModel):
    """Configuration for pure-NumPy single-observer viewshed analysis.

    Parameters
    ----------
    k_factors : {"fixed", "itu-r-p453"}, default="fixed"
        Effective Earth-radius k-factor source. ``"fixed"`` uses ``k_factor``
        directly; ``"itu-r-p453"`` looks up the observer's median k-factor via
        :func:`gigaspatial.processing.elevation.get_median_k_factor` and
        cannot be combined with an explicit ``k_factor`` override.
    k_factor : float, default=4/3
        Effective Earth-radius multiplier for atmospheric refraction (> 0).
    apply_earth_curvature : bool, default=True
        Whether to apply Earth curvature drop ``r^2 / (2 * k * R_e)``.
    fresnel_clearance : float, default=0.6
        Required fraction of the Fresnel zone radius when ``frequency_mhz`` is
        supplied (in ``[0.0, 1.0]``).
    fresnel_zone_number : int, default=1
        Fresnel zone number (integer >= 1; 1 is the first Fresnel zone).
    n_radials : int, optional
        Number of radial rays. In geometric mode (``frequency_mhz=None``),
        defaults to the grid perimeter cell count and rejects smaller values
        with ``ValueError``. In Fresnel mode, defaults to the full pixel-spaced
        circumference at the analysis radius.
    max_cells : int, default=4_500_000
        Hard upper bound on grid cell count (``height * width``). Larger grids
        fail fast with ``ValueError`` before allocating arrays.
    """

    model_config = ConfigDict(extra="forbid")

    k_factors: Literal["fixed", "itu-r-p453"] = "fixed"
    k_factor: float = Field(default=4.0 / 3.0, gt=0)
    apply_earth_curvature: bool = True
    fresnel_clearance: float = Field(default=0.6, ge=0.0, le=1.0)
    fresnel_zone_number: int = Field(default=1, ge=1)
    n_radials: Optional[int] = Field(default=None, ge=1)
    max_cells: int = Field(default=DEFAULT_MAX_CELLS, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_numbers(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for field_name in (
                "k_factor",
                "fresnel_clearance",
                "fresnel_zone_number",
                "n_radials",
                "max_cells",
            ):
                if field_name in data and isinstance(
                    data[field_name], (bool, np.bool_)
                ):
                    raise ValueError(
                        f"{field_name} must be numeric, not bool."
                    )
        return data

    @model_validator(mode="after")
    def _validate_fields(self) -> "ViewshedConfig":
        if not math.isfinite(self.k_factor):
            raise ValueError(
                f"k_factor must be a finite positive number, got {self.k_factor!r}."
            )
        if not math.isfinite(self.fresnel_clearance):
            raise ValueError(
                "fresnel_clearance must be a finite number in [0.0, 1.0], "
                f"got {self.fresnel_clearance!r}."
            )
        if self.k_factors == "itu-r-p453" and "k_factor" in self.model_fields_set:
            raise ValueError(
                "Cannot combine k_factors='itu-r-p453' with an explicit "
                "k_factor override. Omit k_factor or use k_factors='fixed'."
            )
        return self


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ViewshedResult:
    """Frozen result of a single-observer viewshed analysis.

    Attributes
    ----------
    visible : np.ndarray
        2D ``bool`` array of shape ``(height, width)`` indicating visibility.
    clearance_m : np.ndarray
        2D ``float32`` array of shape ``(height, width)`` giving vertical
        clearance in meters above (positive) or below (negative) the horizon or
        required Fresnel boundary at the target antenna height ``rx_height_m``.
        Cells outside ``radius_km`` or over DEM nodata are ``NaN``.
    transform : rasterio.Affine
        Affine geotransform mapping pixel coordinates to ``crs``.
    crs : rasterio.crs.CRS
        Projected metric coordinate reference system of the viewshed grid.
    bounds : tuple of (float, float, float, float)
        Spatial extent ``(left, bottom, right, top)`` in ``crs`` units.
    metadata : dict
        Audit metadata recording observer coordinates, antenna heights,
        resolved ``k_factor``, ``frequency_mhz``, ``resolution_m``,
        ``radius_km``, ``n_radials``, ``n_cells``, and ``clutter_source``.
    """

    visible: NDArray[np.bool_]
    clearance_m: NDArray[np.float32]
    transform: Affine
    crs: CRS
    bounds: tuple[float, float, float, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_tif(
        self,
        path: Union[str, Path],
        *,
        layer: Literal["visible", "clearance", "both"] = "visible",
        compress: Optional[str] = "LZW",
    ) -> Path:
        """Write the viewshed raster to a georeferenced GeoTIFF in ``self.crs``.

        Parameters
        ----------
        path : str or Path
            Destination GeoTIFF path. Parent directories are created if needed.
        layer : {"visible", "clearance", "both"}, default="visible"
            Which raster band(s) to write:

            - ``"visible"``: 1-band ``uint8`` mask (``1`` = visible,
              ``0`` = obstructed, ``255`` = nodata outside radius or DEM void).
            - ``"clearance"``: 1-band ``float32`` vertical clearance in meters
              (``NaN`` = nodata).
            - ``"both"``: 2-band ``float32`` GeoTIFF with band 1 as ``visible``
              (``1.0`` / ``0.0`` / ``NaN``) and band 2 as ``clearance_m``.
        compress : str or None, default="LZW"
            GDAL GeoTIFF compression algorithm (or ``None`` for uncompressed).

        Returns
        -------
        Path
            Path to the written GeoTIFF file.
        """
        if layer not in ("visible", "clearance", "both"):
            raise ValueError(
                f"layer must be 'visible', 'clearance', or 'both', got {layer!r}."
            )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = self.visible.shape
        evaluated = np.isfinite(self.clearance_m)

        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "crs": self.crs,
            "transform": self.transform,
        }
        if compress and compress.upper() != "NONE":
            profile["compress"] = compress.upper()

        tags = {
            str(k): str(v)
            for k, v in self.metadata.items()
            if v is not None
        }

        if layer == "visible":
            data = np.where(evaluated, self.visible.astype(np.uint8), np.uint8(255))
            profile.update(count=1, dtype="uint8", nodata=255)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
                dst.set_band_description(1, "visible")
                dst.update_tags(**tags)
        elif layer == "clearance":
            data = self.clearance_m.astype(np.float32, copy=False)
            profile.update(count=1, dtype="float32", nodata=np.nan)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
                dst.set_band_description(1, "clearance_m")
                dst.update_tags(**tags)
        else:
            vis_f = np.where(
                evaluated, self.visible.astype(np.float32), np.float32(np.nan)
            )
            clr_f = self.clearance_m.astype(np.float32, copy=False)
            profile.update(count=2, dtype="float32", nodata=np.nan)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(vis_f, 1)
                dst.write(clr_f, 2)
                dst.set_band_description(1, "visible")
                dst.set_band_description(2, "clearance_m")
                dst.update_tags(**tags)

        return out_path

    def to_tif_processor(
        self,
        path: Optional[Union[str, Path]] = None,
        *,
        layer: Literal["visible", "clearance", "both"] = "visible",
        compress: Optional[str] = "LZW",
    ) -> TifProcessor:
        """Export the viewshed to a GeoTIFF and wrap it in a :class:`TifProcessor`.

        Parameters
        ----------
        path : str or Path, optional
            Destination path for the GeoTIFF. When omitted, writes to a
            temporary directory cleaned up when the returned processor is
            garbage-collected.
        layer : {"visible", "clearance", "both"}, default="visible"
            Raster band selection forwarded to :meth:`to_tif`. ``"both"`` opens
            the processor with ``mode="multi"``; single-band layers use
            ``mode="single"``.
        compress : str or None, default="LZW"
            GeoTIFF compression forwarded to :meth:`to_tif`.

        Returns
        -------
        TifProcessor
            Processor pointing at the exported GeoTIFF in ``self.crs``.
        """
        tmp_dir: Optional[str] = None
        if path is None:
            tmp_dir = tempfile.mkdtemp(prefix="viewshed_tif_")
            tif_path = Path(tmp_dir) / f"viewshed_{layer}.tif"
        else:
            tif_path = Path(path)

        written = self.to_tif(tif_path, layer=layer, compress=compress)
        mode: Literal["single", "multi"] = "multi" if layer == "both" else "single"
        processor = TifProcessor(dataset_path=written, mode=mode)
        if tmp_dir is not None:
            weakref.finalize(processor, shutil.rmtree, tmp_dir, ignore_errors=True)
        return processor

    def _project_targets(
        self,
        targets: Union[gpd.GeoDataFrame, pd.DataFrame],
        *,
        lat_col: str,
        lon_col: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Validate point targets and return their ``(x, y)`` in ``self.crs``."""
        if isinstance(targets, gpd.GeoDataFrame):
            if targets.crs is None:
                raise ValueError("targets GeoDataFrame must have a CRS set.")
            geoms = targets.geometry
            if geoms.isna().any() or not all(
                isinstance(g, Point) and not g.is_empty for g in geoms
            ):
                raise ValueError(
                    "targets GeoDataFrame must contain non-empty Point geometries."
                )
            projected = targets.to_crs(self.crs)
            xs = projected.geometry.x.to_numpy(dtype=np.float64)
            ys = projected.geometry.y.to_numpy(dtype=np.float64)
        else:
            resolved_lat = lat_col
            resolved_lon = lon_col
            if (
                resolved_lat not in targets.columns
                or resolved_lon not in targets.columns
            ):
                if (
                    lat_col == "latitude"
                    and lon_col == "longitude"
                    and "lat" in targets.columns
                    and "lon" in targets.columns
                ):
                    resolved_lat, resolved_lon = "lat", "lon"
                else:
                    raise ValueError(
                        f"targets DataFrame must contain '{lat_col}' and '{lon_col}' "
                        f"columns (found {list(targets.columns)})."
                    )
            lats = targets[resolved_lat].to_numpy(dtype=np.float64)
            lons = targets[resolved_lon].to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))):
                raise ValueError("targets coordinates must be finite numbers.")
            transformer = Transformer.from_crs(_WGS84_CRS, self.crs, always_xy=True)
            xs, ys = transformer.transform(lons, lats)
            xs = np.asarray(xs, dtype=np.float64)
            ys = np.asarray(ys, dtype=np.float64)
        return xs, ys

    def sample_points(
        self,
        targets: Union[gpd.GeoDataFrame, pd.DataFrame],
        *,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
    ) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """Sample visibility and clearance at candidate point targets.

        Use this to screen candidate clinics, towers, or remote stations against
        the computed viewshed raster.

        Parameters
        ----------
        targets : geopandas.GeoDataFrame or pandas.DataFrame
            Point targets to query. A ``GeoDataFrame`` must have a CRS and
            ``Point`` geometries (automatically reprojected to ``self.crs``).
            A plain ``DataFrame`` must contain WGS84 coordinate columns
            (``lat_col`` / ``lon_col``, falling back to ``"lat"`` / ``"lon"``
            when the default names are absent).
        lat_col : str, default="latitude"
            Latitude column name for plain ``DataFrame`` inputs.
        lon_col : str, default="longitude"
            Longitude column name for plain ``DataFrame`` inputs.

        Returns
        -------
        geopandas.GeoDataFrame or pandas.DataFrame
            Copy of ``targets`` with ``visible`` (bool), ``clearance_m``
            (float64), ``required_rx_height_m`` (float64), and ``in_bounds``
            (bool) columns attached. Out-of-bounds or unevaluated points have
            ``visible=False`` and ``NaN`` clearances.
        """
        if not isinstance(targets, pd.DataFrame):
            raise TypeError(
                f"targets must be a DataFrame or GeoDataFrame, got {type(targets).__name__}."
            )

        out = targets.copy()
        n = len(out)
        if n == 0:
            out["visible"] = pd.Series(dtype=bool)
            out["clearance_m"] = pd.Series(dtype=np.float64)
            out["required_rx_height_m"] = pd.Series(dtype=np.float64)
            out["in_bounds"] = pd.Series(dtype=bool)
            return out

        xs, ys = self._project_targets(targets, lat_col=lat_col, lon_col=lon_col)

        finite_xy = np.isfinite(xs) & np.isfinite(ys)
        cols = np.full(n, -1, dtype=np.intp)
        rows = np.full(n, -1, dtype=np.intp)
        if np.any(finite_xy):
            inv_transform = ~self.transform
            cols_f, rows_f = inv_transform * (xs[finite_xy], ys[finite_xy])
            cols[finite_xy] = np.floor(
                np.asarray(cols_f, dtype=np.float64)
            ).astype(np.intp)
            rows[finite_xy] = np.floor(
                np.asarray(rows_f, dtype=np.float64)
            ).astype(np.intp)

        height, width = self.visible.shape
        in_grid = (
            finite_xy
            & (rows >= 0)
            & (rows < height)
            & (cols >= 0)
            & (cols < width)
        )

        vis_out = np.zeros(n, dtype=bool)
        clr_out = np.full(n, np.nan, dtype=np.float64)
        if np.any(in_grid):
            r_valid = rows[in_grid]
            c_valid = cols[in_grid]
            vis_out[in_grid] = self.visible[r_valid, c_valid]
            clr_out[in_grid] = self.clearance_m[r_valid, c_valid].astype(np.float64)

        rx_h = float(self.metadata.get("rx_height_m", 0.0))
        finite_clr = np.isfinite(clr_out)
        req_rx = np.full(n, np.nan, dtype=np.float64)
        req_rx[finite_clr] = np.maximum(rx_h, rx_h - clr_out[finite_clr])

        out["visible"] = vis_out
        out["clearance_m"] = clr_out
        out["required_rx_height_m"] = req_rx
        out["in_bounds"] = in_grid
        return out

    def plot(
        self,
        layer: Literal["visible", "clearance"] = "visible",
        targets: Optional[Union[gpd.GeoDataFrame, pd.DataFrame]] = None,
        *,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
        max_pixels: int = 1_000_000,
    ) -> go.Figure:
        """Draw the viewshed as an interactive Plotly heatmap around the observer.

        Axes are east and north offsets in km from the observer (at ``0, 0``)
        on the local metric grid, with equal aspect ratio and ranges fixed to
        the grid extent plus a small margin. Cells outside ``radius_km`` or
        over DEM nodata are transparent.

        Parameters
        ----------
        layer : {"visible", "clearance"}, default="visible"
            ``"visible"`` draws the boolean visibility mask in two colours.
            ``"clearance"`` draws ``clearance_m`` with a diverging colour scale
            that breaks from red to blue at 0 m, limited to the 95th
            percentile of absolute finite clearance; the colour bar says when
            values are clipped.
        targets : geopandas.GeoDataFrame or pandas.DataFrame, optional
            Candidate towers or clinics to overlay. Sampled with
            :meth:`sample_points` and coloured by ``visible``. Targets inside
            the grid but not evaluated, or outside the grid but within the
            axis margin, are drawn in grey. Targets beyond the plotted axes
            are not drawn; the legend gives their count.
        lat_col : str, default="latitude"
            Latitude column name for plain ``DataFrame`` targets.
        lon_col : str, default="longitude"
            Longitude column name for plain ``DataFrame`` targets.
        max_pixels : int, default=1_000_000
            Maximum number of heatmap cells to draw. Larger grids are shown
            with an integer stride (every ``n``-th row and column), noted in
            the title. The result arrays are not modified.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive figure using the ``plotly_dark`` template.
        """
        if layer not in ("visible", "clearance"):
            raise ValueError(
                f"layer must be 'visible' or 'clearance', got {layer!r}."
            )
        if (
            isinstance(max_pixels, (bool, np.bool_))
            or not isinstance(max_pixels, (int, np.integer))
            or max_pixels < 1
        ):
            raise ValueError(
                f"max_pixels must be an integer >= 1, got {max_pixels!r}."
            )

        meta = self.metadata
        height, width = self.visible.shape
        unit_km = float(self.crs.linear_units_factor[1]) / 1000.0

        obs_lat = meta.get("observer_lat")
        obs_lon = meta.get("observer_lon")
        if obs_lat is not None and obs_lon is not None:
            to_grid = Transformer.from_crs(_WGS84_CRS, self.crs, always_xy=True)
            obs_x, obs_y = (float(v) for v in to_grid.transform(obs_lon, obs_lat))
        else:
            left, bottom, right, top = self.bounds
            obs_x, obs_y = (left + right) / 2.0, (bottom + top) / 2.0

        stride = max(1, math.ceil(math.sqrt(height * width / max_pixels)))
        while math.ceil(height / stride) * math.ceil(width / stride) > max_pixels:
            stride += 1

        xs_km = (
            self.transform.c
            + (np.arange(0, width, stride, dtype=np.float64) + 0.5) * self.transform.a
            - obs_x
        ) * unit_km
        ys_km = (
            self.transform.f
            + (np.arange(0, height, stride, dtype=np.float64) + 0.5) * self.transform.e
            - obs_y
        ) * unit_km
        clearance = self.clearance_m[::stride, ::stride].astype(np.float64)
        hover_xy = "East %{x:.2f} km<br>North %{y:.2f} km<br>"

        if layer == "visible":
            z = np.where(
                np.isfinite(clearance),
                self.visible[::stride, ::stride].astype(np.float64),
                np.nan,
            )
            layer_style: dict[str, Any] = dict(
                zmin=0,
                zmax=1,
                colorscale=[
                    [0.0, _OBSTRUCTED_COLOR],
                    [0.5, _OBSTRUCTED_COLOR],
                    [0.5, _VISIBLE_COLOR],
                    [1.0, _VISIBLE_COLOR],
                ],
                colorbar=dict(
                    tickvals=[0.25, 0.75],
                    ticktext=["Obstructed", "Visible"],
                ),
                hovertemplate=hover_xy + "Visible %{z}<extra></extra>",
            )
        else:
            z = clearance
            limit, clipped = self._clearance_color_limit()
            colorbar_title = "Clearance (m)"
            if clipped:
                limit_label = f"{limit:,.0f}" if limit >= 10.0 else f"{limit:.2g}"
                colorbar_title += f"<br>clipped at ±{limit_label} m"
            layer_style = dict(
                colorscale=_CLEARANCE_COLORSCALE,
                zmin=-limit,
                zmax=limit,
                colorbar=dict(title=colorbar_title),
                hovertemplate=hover_xy + "Clearance %{z:.1f} m<extra></extra>",
            )
        heatmap = go.Heatmap(
            z=z[::-1],
            x=xs_km,
            y=ys_km[::-1],
            name="Viewshed",
            hoverongaps=False,
            **layer_style,
        )

        freq = meta.get("frequency_mhz")
        mode = "geometric line of sight" if freq is None else f"Fresnel at {freq:g} MHz"
        radius_km = meta.get("radius_km")
        extent = "full grid" if radius_km is None else f"radius {radius_km:g} km"
        title = f"Viewshed, {layer} layer: {mode}, {extent}"
        if stride > 1:
            title += (
                f"<br><sup>Display stride {stride} (1 of every {stride} rows "
                "and columns drawn); result arrays unchanged</sup>"
            )

        left, bottom, right, top = self.bounds
        x_lo, x_hi = (left - obs_x) * unit_km, (right - obs_x) * unit_km
        y_lo, y_hi = (bottom - obs_y) * unit_km, (top - obs_y) * unit_km
        pad = _AXIS_MARGIN * max(x_hi - x_lo, y_hi - y_lo)
        x_range = (x_lo - pad, x_hi + pad)
        y_range = (y_lo - pad, y_hi + pad)

        fig = go.Figure(
            layout=go.Layout(
                template="plotly_dark",
                title=title,
                xaxis_title="East of observer (km)",
                yaxis_title="North of observer (km)",
                legend=dict(
                    orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5
                ),
                margin=dict(b=120),
            )
        )
        fig.add_trace(heatmap)

        def _fmt(value: Any, spec: str) -> str:
            return "n/a" if value is None else format(value, spec)

        observer_hover = (
            f"Observer<br>lat {_fmt(obs_lat, '.5f')}, lon {_fmt(obs_lon, '.5f')}"
            f"<br>Antenna height {_fmt(meta.get('tx_height_m'), '.1f')} m"
        )
        fig.add_trace(
            go.Scatter(
                x=[0.0],
                y=[0.0],
                mode="markers",
                name="Observer",
                marker=dict(
                    color=_OBSERVER_COLOR,
                    size=14,
                    symbol="star",
                    line=dict(color="white", width=1),
                ),
                hovertext=[observer_hover],
                hoverinfo="text",
            )
        )

        if targets is not None:
            sampled = self.sample_points(targets, lat_col=lat_col, lon_col=lon_col)
            if len(sampled) > 0:
                self._add_target_traces(
                    fig,
                    targets,
                    sampled,
                    lat_col,
                    lon_col,
                    obs_x,
                    obs_y,
                    unit_km,
                    x_range,
                    y_range,
                )

        fig.update_xaxes(range=x_range, autorange=False, constrain="domain")
        fig.update_yaxes(
            range=y_range,
            autorange=False,
            constrain="domain",
            scaleanchor="x",
            scaleratio=1,
        )
        return fig

    def _clearance_color_limit(self) -> tuple[float, bool]:
        """Return a symmetric colour limit for ``clearance_m`` and whether it clips."""
        finite_abs = np.abs(self.clearance_m[np.isfinite(self.clearance_m)])
        if finite_abs.size == 0:
            return 1.0, False
        max_abs = float(finite_abs.max())
        limit = float(np.percentile(finite_abs, _CLEARANCE_COLOR_PERCENTILE))
        if limit <= 0.0:
            limit = max_abs if max_abs > 0.0 else 1.0
        return limit, max_abs > limit

    def _add_target_traces(
        self,
        fig: go.Figure,
        targets: Union[gpd.GeoDataFrame, pd.DataFrame],
        sampled: Union[gpd.GeoDataFrame, pd.DataFrame],
        lat_col: str,
        lon_col: str,
        obs_x: float,
        obs_y: float,
        unit_km: float,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        xs, ys = self._project_targets(targets, lat_col=lat_col, lon_col=lon_col)
        x_km = (xs - obs_x) * unit_km
        y_km = (ys - obs_y) * unit_km
        on_axes = (
            (x_km >= x_range[0])
            & (x_km <= x_range[1])
            & (y_km >= y_range[0])
            & (y_km <= y_range[1])
        )
        visible = sampled["visible"].to_numpy(dtype=bool)
        clearance = sampled["clearance_m"].to_numpy(dtype=np.float64)
        in_bounds = sampled["in_bounds"].to_numpy(dtype=bool)
        evaluated = in_bounds & np.isfinite(clearance)
        labels = [str(idx) for idx in sampled.index]

        hover = []
        for i, label in enumerate(labels):
            if not in_bounds[i]:
                status = "out of bounds"
            elif not evaluated[i]:
                status = "not evaluated (outside radius or nodata)"
            else:
                status = (
                    f"{'visible' if visible[i] else 'obstructed'}"
                    f"<br>clearance_m {clearance[i]:.2f} m"
                )
            hover.append(f"Target {label}<br>{status}")

        groups = (
            ("Targets: visible", evaluated & visible, _TARGET_MARKERS["visible"]),
            ("Targets: obstructed", evaluated & ~visible, _TARGET_MARKERS["obstructed"]),
            ("Targets: outside viewshed", ~evaluated, _TARGET_MARKERS["outside"]),
        )
        for name, mask, (fill, outline, symbol) in groups:
            if not mask.any():
                continue
            idx = np.flatnonzero(mask & on_axes)
            n_hidden = int(np.count_nonzero(mask & ~on_axes))
            if n_hidden:
                name += f" ({n_hidden} not shown)"
            fig.add_trace(
                go.Scatter(
                    x=x_km[idx] if idx.size else [None],
                    y=y_km[idx] if idx.size else [None],
                    mode="markers",
                    name=name,
                    marker=dict(
                        color=fill,
                        size=12,
                        symbol=symbol,
                        line=dict(color=outline, width=2),
                    ),
                    hovertext=[hover[i] for i in idx],
                    hoverinfo="text",
                )
            )


# ---------------------------------------------------------------------------
# Pure-NumPy sweep engines
# ---------------------------------------------------------------------------


def _bilinear_sample_point(
    grid: NDArray[np.float64], row: float, col: float
) -> float:
    """Bilinearly sample ``grid`` at fractional pixel-center coordinates."""
    height, width = grid.shape
    r = float(np.clip(row, 0.0, height - 1.0))
    c = float(np.clip(col, 0.0, width - 1.0))
    r0 = int(math.floor(r))
    c0 = int(math.floor(c))
    r1 = min(r0 + 1, height - 1)
    c1 = min(c0 + 1, width - 1)
    rf = r - r0
    cf = c - c0

    if rf == 0.0 and cf == 0.0:
        return float(grid[r0, c0])
    v00 = float(grid[r0, c0])
    v01 = float(grid[r0, c1])
    v10 = float(grid[r1, c0])
    v11 = float(grid[r1, c1])
    return (
        v00 * (1.0 - rf) * (1.0 - cf)
        + v01 * (1.0 - rf) * cf
        + v10 * rf * (1.0 - cf)
        + v11 * rf * cf
    )


def _interpolate_running_slope(
    max_slope: NDArray[np.float64], u: NDArray[np.float64], n_rays: int
) -> NDArray[np.float64]:
    """Interpolate ray running-max slopes without -inf * 0 NaN warnings."""
    u0 = np.floor(u).astype(np.intp)
    u1 = np.minimum(u0 + 1, n_rays - 1)
    frac = u - u0
    ms0 = max_slope[u0]
    ms1 = max_slope[u1]
    fin0 = np.isfinite(ms0)
    fin1 = np.isfinite(ms1)
    both = fin0 & fin1
    safe_ms0 = np.where(both, ms0, 0.0)
    safe_ms1 = np.where(both, ms1, 0.0)
    interp_val = safe_ms0 + frac * (safe_ms1 - safe_ms0)
    fallback = np.where(fin0, ms0, np.where(fin1, ms1, -np.inf))
    return np.where(both, interp_val, fallback)


def _update_wedge_slopes(
    max_slope: NDArray[np.float64],
    line_surface: NDArray[np.float64],
    pos: NDArray[np.float64],
    d_ray: NDArray[np.float64],
    tx_abs: float,
    inv_2kR: float,
) -> None:
    """In-place update of running maximum slope along one R2 wedge step."""
    max_idx = line_surface.shape[0] - 1
    in_bounds = (pos >= 0.0) & (pos <= float(max_idx))
    pos_c = np.clip(pos, 0.0, float(max_idx))
    p0 = np.floor(pos_c).astype(np.intp)
    p1 = np.minimum(p0 + 1, max_idx)
    pf = pos_c - p0
    z0 = line_surface[p0]
    z1 = line_surface[p1]
    z_ray = np.where(pf == 0.0, z0, z0 + pf * (z1 - z0))
    slope = (z_ray - (d_ray * d_ray) * inv_2kR - tx_abs) / d_ray
    slope = np.where(in_bounds, slope, np.nan)
    np.fmax(max_slope, slope, out=max_slope)


def _compute_target_clearance(
    z_tgt: NDArray[np.float64],
    dist: NDArray[np.float64],
    ms: NDArray[np.float64],
    tx_abs: float,
    rx_height_m: float,
    inv_2kR: float,
) -> NDArray[np.float64]:
    """Compute vertical clearance at target cells from interpolated horizon slope."""
    has_obs = np.isfinite(ms)
    safe_ms = np.where(has_obs, ms, 0.0)
    c_val = (z_tgt + rx_height_m - (dist * dist) * inv_2kR) - (
        tx_abs + dist * safe_ms
    )
    c_out = np.where(has_obs, c_val, rx_height_m)
    return np.where(np.isfinite(z_tgt), c_out, np.nan)


def _sweep_r2_wedge(
    *,
    clearance: NDArray[np.float32],
    dem: NDArray[np.float64],
    surface: NDArray[np.float64],
    axis: Literal["col", "row"],
    step_indices: range,
    obs_major: float,
    obs_minor: float,
    major_m: float,
    minor_m: float,
    minor_size: int,
    include_diagonal: bool,
    n_intervals: int,
    tx_abs: float,
    rx_height_m: float,
    inv_2kR: float,
) -> None:
    """Sweep one R2 quadrant wedge along its major axis (column or row)."""
    n_rays = n_intervals + 1
    t_vals = np.linspace(-1.0, 1.0, n_rays, dtype=np.float64)
    step_dist_factor = np.hypot(major_m, t_vals * minor_m)
    max_slope = np.full(n_rays, -np.inf, dtype=np.float64)

    for idx in step_indices:
        d_major = abs(idx - obs_major)
        if include_diagonal:
            m_min = max(0, int(math.ceil(obs_minor - d_major - 1e-12)))
            m_max = min(minor_size - 1, int(math.floor(obs_minor + d_major + 1e-12)))
        else:
            m_min = max(0, int(math.floor(obs_minor - d_major + 1e-12)) + 1)
            m_max = min(
                minor_size - 1, int(math.ceil(obs_minor + d_major - 1e-12)) - 1
            )

        if m_min <= m_max:
            m_idx = np.arange(m_min, m_max + 1, dtype=np.intp)
            d_minor = m_idx - obs_minor
            t_cells = np.clip(d_minor / d_major, -1.0, 1.0)
            u = (t_cells + 1.0) * (0.5 * (n_rays - 1))
            ms = _interpolate_running_slope(max_slope, u, n_rays)
            dist = np.hypot(d_major * major_m, d_minor * minor_m)
            z_tgt = dem[m_idx, idx] if axis == "col" else dem[idx, m_idx]
            c_out = _compute_target_clearance(
                z_tgt, dist, ms, tx_abs, rx_height_m, inv_2kR
            ).astype(np.float32)
            if axis == "col":
                clearance[m_idx, idx] = c_out
            else:
                clearance[idx, m_idx] = c_out

        pos = obs_minor + t_vals * d_major
        d_ray = d_major * step_dist_factor
        line_surface = surface[:, idx] if axis == "col" else surface[idx, :]
        _update_wedge_slopes(max_slope, line_surface, pos, d_ray, tx_abs, inv_2kR)


def _run_geometric_r2_sweep(
    dem: NDArray[np.float64],
    surface: NDArray[np.float64],
    obs_row: float,
    obs_col: float,
    dx_m: float,
    dy_m: float,
    tx_abs: float,
    rx_height_m: float,
    inv_2kR: float,
    n_radials_override: Optional[int],
) -> tuple[NDArray[np.float32], int]:
    """Run a pure-NumPy 4-wedge R2 geometric LOS sweep."""
    height, width = dem.shape
    clearance = np.full((height, width), np.nan, dtype=np.float32)

    c_start_e = int(math.floor(obs_col)) + 1
    c_start_w = int(math.ceil(obs_col)) - 1
    r_start_s = int(math.floor(obs_row)) + 1
    r_start_n = int(math.ceil(obs_row)) - 1

    if (
        abs(obs_row - round(obs_row)) <= 1e-9
        and abs(obs_col - round(obs_col)) <= 1e-9
    ):
        r_obs_i = int(round(obs_row))
        c_obs_i = int(round(obs_col))
        if 0 <= r_obs_i < height and 0 <= c_obs_i < width:
            clearance[r_obs_i, c_obs_i] = np.float32(rx_height_m)

    wedges: list[tuple[Literal["col", "row"], range, float, float, float, float, int, bool, int]] = []
    if c_start_e < width:
        n_e = (width - 1) - c_start_e + 1
        wedges.append(("col", range(c_start_e, width), obs_col, obs_row, dx_m, dy_m, height, True, n_e))
    if c_start_w >= 0:
        n_w = c_start_w + 1
        wedges.append(("col", range(c_start_w, -1, -1), obs_col, obs_row, dx_m, dy_m, height, True, n_w))
    if r_start_s < height:
        n_s = (height - 1) - r_start_s + 1
        wedges.append(("row", range(r_start_s, height), obs_row, obs_col, dy_m, dx_m, width, False, n_s))
    if r_start_n >= 0:
        n_n = r_start_n + 1
        wedges.append(("row", range(r_start_n, -1, -1), obs_row, obs_col, dy_m, dx_m, width, False, n_n))

    perimeter = _perimeter_cell_count(height, width)
    min_wedge_intervals = 0
    if n_radials_override is not None and wedges:
        min_wedge_intervals = int(math.ceil(n_radials_override / len(wedges)))

    total_radials = 0
    for (
        axis,
        step_indices,
        obs_major,
        obs_minor,
        major_m,
        minor_m,
        minor_size,
        include_diagonal,
        n_steps,
    ) in wedges:
        n_intervals = max(2 * n_steps, min_wedge_intervals, 2)
        total_radials += n_intervals
        _sweep_r2_wedge(
            clearance=clearance,
            dem=dem,
            surface=surface,
            axis=axis,
            step_indices=step_indices,
            obs_major=obs_major,
            obs_minor=obs_minor,
            major_m=major_m,
            minor_m=minor_m,
            minor_size=minor_size,
            include_diagonal=include_diagonal,
            n_intervals=n_intervals,
            tx_abs=tx_abs,
            rx_height_m=rx_height_m,
            inv_2kR=inv_2kR,
        )

    return clearance, max(total_radials, perimeter)


def _run_fresnel_polar_sweep(
    dem: NDArray[np.float64],
    surface: NDArray[np.float64],
    obs_row: float,
    obs_col: float,
    dx_m: float,
    dy_m: float,
    tx_abs: float,
    rx_height_m: float,
    inv_2kR: float,
    frequency_mhz: float,
    fresnel_clearance: float,
    fresnel_zone_number: int,
    radius_m: Optional[float],
    n_radials_override: Optional[int],
) -> tuple[NDArray[np.float32], int]:
    """Run a pure-NumPy polar sweep with Fresnel clearance via public ``fresnel_radius``."""
    height, width = dem.shape
    dr = min(dx_m, dy_m)

    if radius_m is not None:
        r_max_m = float(radius_m)
    else:
        corners_r = np.array([0.0, 0.0, height - 1.0, height - 1.0])
        corners_c = np.array([0.0, width - 1.0, 0.0, width - 1.0])
        r_max_m = float(
            np.max(np.hypot((corners_c - obs_col) * dx_m, (corners_r - obs_row) * dy_m))
        )

    n_steps = max(2, int(math.ceil(r_max_m / dr)))
    if n_radials_override is not None:
        n_radials = int(n_radials_override)
    else:
        n_radials = max(360, int(math.ceil(2.0 * math.pi * n_steps)))

    angles = np.linspace(0.0, 2.0 * math.pi, n_radials, endpoint=False, dtype=np.float64)
    radii_m = np.arange(1, n_steps + 1, dtype=np.float64) * dr
    radii_km = radii_m / 1000.0

    # Sample blocking surface onto polar grid via bilinear interpolation.
    rr = obs_row - np.sin(angles)[:, None] * (radii_m[None, :] / dy_m)
    cc = obs_col + np.cos(angles)[:, None] * (radii_m[None, :] / dx_m)
    in_grid = (
        (rr >= 0.0)
        & (rr <= height - 1.0)
        & (cc >= 0.0)
        & (cc <= width - 1.0)
    )
    rr_c = np.clip(rr, 0.0, height - 1.0)
    cc_c = np.clip(cc, 0.0, width - 1.0)
    r0 = np.floor(rr_c).astype(np.intp)
    c0 = np.floor(cc_c).astype(np.intp)
    r1 = np.minimum(r0 + 1, height - 1)
    c1 = np.minimum(c0 + 1, width - 1)
    rf = rr_c - r0
    cf = cc_c - c0

    w00 = (1.0 - rf) * (1.0 - cf)
    w01 = (1.0 - rf) * cf
    w10 = rf * (1.0 - cf)
    w11 = rf * cf
    z_pol = (
        np.where(w00 > 0.0, surface[r0, c0] * w00, 0.0)
        + np.where(w01 > 0.0, surface[r0, c1] * w01, 0.0)
        + np.where(w10 > 0.0, surface[r1, c0] * w10, 0.0)
        + np.where(w11 > 0.0, surface[r1, c1] * w11, 0.0)
    )
    z_pol = np.where(in_grid, z_pol, np.nan)

    drop = (radii_m * radii_m) * inv_2kR
    slopes = (z_pol - drop[None, :] - tx_abs) / radii_m[None, :]

    # Precompute upper-triangular Fresnel height penalty F[j, k] for j < k
    # directly via public fresnel_radius (reused once for all radials).
    fresnel_penalty = np.full((n_steps, n_steps), -np.inf, dtype=np.float64)
    for k in range(1, n_steps):
        rn = fresnel_radius(
            distances_km=radii_km[:k],
            total_distance_km=float(radii_km[k]),
            frequency_mhz=frequency_mhz,
            zone_number=fresnel_zone_number,
        )
        fresnel_penalty[:k, k] = (
            fresnel_clearance * (radii_m[k] / radii_m[:k]) * rn
        )

    # Exact record-maxima pruning: since F[j, k] is strictly decreasing in j,
    # any obstacle j2 > j1 with s[j2] <= s[j1] is strictly dominated for all k > j2.
    h_req = np.full((n_radials, n_steps), -np.inf, dtype=np.float64)
    for i in range(n_radials):
        s_row = slopes[i]
        finite_s = np.isfinite(s_row)
        if not np.any(finite_s):
            continue
        s_clean = np.where(finite_s, s_row, -np.inf)
        run_max = np.maximum.accumulate(s_clean)
        is_rec = np.empty(n_steps, dtype=bool)
        is_rec[0] = finite_s[0]
        is_rec[1:] = finite_s[1:] & (s_clean[1:] > run_max[:-1])
        idx = np.flatnonzero(is_rec)
        if idx.size == 0:
            continue
        cand = s_clean[idx, None] * radii_m[None, :] + fresnel_penalty[idx, :]
        h_req[i, 1:] = tx_abs + np.max(cand[:, 1:], axis=0)
        if finite_s[0]:
            h_req[i, 0] = tx_abs + radii_m[0] * s_clean[0]
        else:
            h_req[i, 0] = h_req[i, 1]

    # Rasterize required target height H_req onto Cartesian grid and subtract
    # from exact per-pixel target antenna height.
    yy, xx = np.mgrid[0:height, 0:width]
    dy_grid = (obs_row - yy) * dy_m
    dx_grid = (xx - obs_col) * dx_m
    dist_m = np.hypot(dx_grid, dy_grid)
    theta = np.arctan2(dy_grid, dx_grid) % (2.0 * math.pi)

    ti = theta * (n_radials / (2.0 * math.pi))
    t0 = np.floor(ti).astype(np.intp) % n_radials
    t1 = (t0 + 1) % n_radials
    tf = ti - np.floor(ti)

    ri = np.clip((dist_m / dr) - 1.0, 0.0, float(n_steps - 1))
    r0i = np.floor(ri).astype(np.intp)
    r1i = np.minimum(r0i + 1, n_steps - 1)
    rf2 = ri - r0i

    h00 = h_req[t0, r0i]
    h01 = h_req[t0, r1i]
    h10 = h_req[t1, r0i]
    h11 = h_req[t1, r1i]
    all_fin = (
        np.isfinite(h00)
        & np.isfinite(h01)
        & np.isfinite(h10)
        & np.isfinite(h11)
    )
    hreq_interp = (
        np.where(all_fin, h00, 0.0) * (1.0 - tf) * (1.0 - rf2)
        + np.where(all_fin, h01, 0.0) * (1.0 - tf) * rf2
        + np.where(all_fin, h10, 0.0) * tf * (1.0 - rf2)
        + np.where(all_fin, h11, 0.0) * tf * rf2
    )
    hreq_fallback = np.fmax(np.fmax(h00, h01), np.fmax(h10, h11))
    hreq_grid = np.where(all_fin, hreq_interp, hreq_fallback)

    has_req = np.isfinite(hreq_grid)
    safe_hreq = np.where(has_req, hreq_grid, 0.0)
    raw_clearance = (dem + rx_height_m - (dist_m * dist_m) * inv_2kR) - safe_hreq
    clearance = np.where(
        dist_m <= dr + 1e-9,
        rx_height_m,
        np.where(has_req, raw_clearance, rx_height_m),
    )
    clearance = np.where(np.isfinite(dem), clearance, np.nan)
    return clearance.astype(np.float32), n_radials


# ---------------------------------------------------------------------------
# Clutter sampling helpers (raster / callable / array only; zero handlers)
# ---------------------------------------------------------------------------


def _validate_clutter_input(
    clutter: Optional[ClutterInput],
    class_heights: Optional[Mapping[int, float]],
) -> Optional[dict[int, float]]:
    validated_ch = _validate_class_heights(class_heights)
    if clutter is None:
        if validated_ch is not None:
            raise ValueError(
                "class_heights requires a raster clutter input (TifProcessor or GeoTIFF path)."
            )
        return None
    if isinstance(clutter, (TifProcessor, str, Path)):
        return validated_ch
    if isinstance(clutter, np.ndarray) or callable(clutter):
        if validated_ch is not None:
            raise ValueError(
                "class_heights can only be used with raster clutter inputs "
                "(TifProcessor or GeoTIFF path)."
            )
        return None
    raise TypeError(
        "clutter must be None, a 2D NumPy array, a TifProcessor, a GeoTIFF path, "
        f"or a callable (lats, lons) -> clutter_heights_m; got {type(clutter).__name__}."
    )


def _sample_raster_clutter(
    clutter: Union[TifProcessor, str, Path],
    shape: tuple[int, int],
    transform: Affine,
    crs: CRS,
    class_heights: Optional[dict[int, float]],
) -> NDArray[np.float64]:
    """Reproject/resample a continuous or categorical clutter GeoTIFF onto the viewshed grid."""
    height, width = shape

    def _read_and_reproject(src: rasterio.io.DatasetReader) -> NDArray[np.float64]:
        if src.crs is None:
            raise ValueError("Clutter raster must have a CRS set.")
        src_data = src.read(1).astype(np.float64)
        src_nodata = src.nodata
        if src_nodata is not None and not (
            isinstance(src_nodata, float) and math.isnan(src_nodata)
        ):
            src_data = np.where(src_data == float(src_nodata), np.nan, src_data)

        dst = np.full((height, width), np.nan, dtype=np.float64)
        reproject(
            source=src_data,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        return dst

    if isinstance(clutter, TifProcessor):
        with clutter.open_dataset() as src:
            sampled = _read_and_reproject(src)
    else:
        path = Path(clutter)
        if not path.exists():
            raise FileNotFoundError(f"Clutter GeoTIFF not found: {path}")
        with rasterio.open(path) as src:
            sampled = _read_and_reproject(src)

    if class_heights is not None:
        out = np.zeros((height, width), dtype=np.float64)
        finite = np.isfinite(sampled)
        if np.any(finite):
            codes = np.rint(sampled[finite]).astype(np.int64)
            mapped = np.zeros(codes.shape, dtype=np.float64)
            for code, h_val in class_heights.items():
                mapped[codes == code] = h_val
            out[finite] = mapped
        return out

    finite = np.isfinite(sampled)
    if np.any(sampled[finite] < 0.0):
        min_val = float(np.min(sampled[finite]))
        raise ValueError(
            f"Clutter raster contains negative height ({min_val:g} m); "
            "heights must be >= 0 m."
        )
    return np.where(finite, sampled, 0.0)


def _resolve_clutter_grid(
    clutter: Optional[ClutterInput],
    class_heights: Optional[dict[int, float]],
    shape: tuple[int, int],
    transform: Affine,
    crs: CRS,
    lats_lons: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None,
) -> tuple[Optional[NDArray[np.float64]], str]:
    """Resolve optional clutter input to a 2D float64 array aligned with ``shape``."""
    if clutter is None:
        return None, "none"

    height, width = shape
    if isinstance(clutter, np.ndarray):
        if clutter.shape != shape:
            raise ValueError(
                f"Clutter array shape {clutter.shape} must match DEM shape {shape}."
            )
        if clutter.dtype == np.bool_:
            raise ValueError("Clutter array must contain numeric heights, not booleans.")
        arr = np.asarray(clutter, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Clutter array must contain only finite values.")
        if np.any(arr < 0.0):
            raise ValueError(
                f"Clutter array must be >= 0 m, got min {float(np.min(arr)):g} m."
            )
        return arr, "array"

    if isinstance(clutter, (TifProcessor, str, Path)):
        arr = _sample_raster_clutter(clutter, shape, transform, crs, class_heights)
        return arr, "raster"

    if callable(clutter):
        if lats_lons is None:
            lats_flat, lons_flat = _grid_wgs84_coords(shape, transform, crs)
        else:
            lats_flat, lons_flat = lats_lons
        raw = np.asarray(clutter(lats_flat, lons_flat))
        if raw.ndim != 1 or len(raw) != height * width:
            raise ValueError(
                f"Clutter callable must return a 1D array of length {height * width}, "
                f"got shape {raw.shape}."
            )
        if raw.dtype == np.bool_:
            raise ValueError(
                "Clutter callable must return numeric heights, not booleans."
            )
        arr_1d = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr_1d)):
            raise ValueError("Clutter callable returned non-finite values.")
        if np.any(arr_1d < 0.0):
            raise ValueError(
                f"Clutter callable returned negative height ({float(np.min(arr_1d)):g} m)."
            )
        return arr_1d.reshape(shape), "callable"

    raise TypeError(f"Unsupported clutter input type: {type(clutter).__name__}.")


def _grid_wgs84_coords(
    shape: tuple[int, int], transform: Affine, crs: CRS
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute flattened WGS84 ``(lats, lons)`` for every pixel center of a grid."""
    height, width = shape
    xs = transform.c + (np.arange(width, dtype=np.float64) + 0.5) * transform.a
    ys = transform.f + (np.arange(height, dtype=np.float64) + 0.5) * transform.e
    xx, yy = np.meshgrid(xs, ys)
    transformer = Transformer.from_crs(crs, _WGS84_CRS, always_xy=True)
    lons, lats = transformer.transform(xx.ravel(), yy.ravel())
    return np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------


class ViewshedAnalyzer:
    """Pure-NumPy single-observer viewshed analyzer.

    Computes geometric line-of-sight (R2 radial sweep) or Fresnel-zone
    clearance viewsheds over a local Azimuthal Equidistant metric grid with
    Earth curvature (``k``-factor) and optional clutter rasters or callables.

    Parameters
    ----------
    srtm_directory : str or Path
        Directory containing SRTM ``.hgt.zip`` tiles.
    downloader : NasaSRTMDownloader, optional
        Optional downloader for fetching missing SRTM tiles.
    cache_size : int, default=10
        Maximum number of SRTM tiles kept in the ``SRTMManager`` LRU cache.
    data_store : DataStore, optional
        Data store passed to ``SRTMManager``.
    config : ViewshedConfig, optional
        Viewshed configuration. Mutually exclusive with ``**config_kwargs``.
    clutter : TifProcessor, str, Path, callable, or np.ndarray, optional
        Optional clutter height input (meters above ground) added to interior
        blocking terrain. Accepts a GeoTIFF path or :class:`TifProcessor`
        (continuous meters, or categorical with ``class_heights``), or a
        callable ``(lats, lons) -> clutter_heights_m``.
    class_heights : Mapping[int, float], optional
        Class-to-height mapping (meters) when ``clutter`` is a categorical
        raster.
    logger : logging.Logger, optional
        Custom logger instance.
    **config_kwargs
        Forwarded to :class:`ViewshedConfig` when ``config`` is not supplied.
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
        config: Optional[ViewshedConfig] = None,
        clutter: Optional[ClutterInput] = None,
        class_heights: Optional[Mapping[int, float]] = None,
        logger=None,
        **config_kwargs,
    ):
        if config is not None and config_kwargs:
            raise ValueError(
                "Pass either 'config' or keyword config overrides, not both."
            )
        self.config = config or ViewshedConfig(**config_kwargs)
        self.clutter = clutter
        self.class_heights = _validate_clutter_input(clutter, class_heights)
        self.manager = SRTMManager(
            srtm_directory=srtm_directory,
            downloader=downloader,
            cache_size=cache_size,
            data_store=data_store,
        )
        self.logger = logger or self.logger

    @classmethod
    def from_manager(
        cls,
        manager: SRTMManager,
        config: Optional[ViewshedConfig] = None,
        clutter: Optional[ClutterInput] = None,
        class_heights: Optional[Mapping[int, float]] = None,
        logger=None,
        **config_kwargs,
    ) -> "ViewshedAnalyzer":
        """Construct a :class:`ViewshedAnalyzer` from an existing :class:`SRTMManager`.

        Parameters
        ----------
        manager : SRTMManager
            Pre-configured SRTM manager (shared tile cache).
        config : ViewshedConfig, optional
            Viewshed configuration. Mutually exclusive with ``**config_kwargs``.
        clutter : TifProcessor, str, Path, callable, or np.ndarray, optional
            Optional default clutter input.
        class_heights : Mapping[int, float], optional
            Optional class-to-height mapping for categorical clutter rasters.
        logger : logging.Logger, optional
            Custom logger instance.
        **config_kwargs
            Forwarded to :class:`ViewshedConfig` when ``config`` is not supplied.

        Returns
        -------
        ViewshedAnalyzer
        """
        if config is not None and config_kwargs:
            raise ValueError(
                "Pass either 'config' or keyword config overrides, not both."
            )
        instance = cls.__new__(cls)
        instance.manager = manager
        instance.config = config or ViewshedConfig(**config_kwargs)
        instance.clutter = clutter
        instance.class_heights = _validate_clutter_input(clutter, class_heights)
        instance.logger = logger or cls.logger
        return instance

    def _resolve_k_factor(self, observer_lat: float, observer_lon: float) -> float:
        if self.config.k_factors == "itu-r-p453":
            from gigaspatial.processing.elevation.refractivity import (
                get_median_k_factor,
            )

            return float(get_median_k_factor(observer_lat, observer_lon))
        return float(self.config.k_factor)

    def _sample_srtm_grid(
        self, lats_flat: NDArray[np.float64], lons_flat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Vectorized SRTM elevation sampling grouped by 1x1 degree tile."""
        n = len(lats_flat)
        elevations = np.full(n, np.nan, dtype=np.float64)
        if hasattr(self.manager, "_get_parser_cached"):
            lat_tiles = np.floor(lats_flat).astype(np.int64)
            lon_tiles = np.floor(lons_flat).astype(np.int64)
            keys = lat_tiles * 1000 + lon_tiles
            unique_keys = np.unique(keys)
            for key in unique_keys:
                mask = keys == key
                lt = int(lat_tiles[mask][0])
                ln = int(lon_tiles[mask][0])
                parser = self.manager._get_parser_cached(lt, ln)
                coords = np.column_stack((lats_flat[mask], lons_flat[mask]))
                elevations[mask] = parser.get_elevation_batch(coords)
        else:
            coords = np.column_stack((lats_flat, lons_flat))
            elevations = np.asarray(
                self.manager.get_elevation_batch(coords), dtype=np.float64
            )
        return elevations

    def analyze(
        self,
        lat: float,
        lon: float,
        tx_height_m: float = 10.0,
        rx_height_m: float = 1.5,
        radius_km: float = 15.0,
        resolution_m: float = 30.0,
        frequency_mhz: Optional[float] = None,
        *,
        clutter: Optional[ClutterInput] = None,
        class_heights: Optional[Mapping[int, float]] = None,
    ) -> ViewshedResult:
        """Compute a single-observer viewshed over SRTM terrain.

        Builds a local Azimuthal Equidistant metric grid centered on
        ``(lat, lon)`` covering ``[-radius_km, +radius_km]`` at ``resolution_m``,
        samples SRTM elevations (and optional clutter), and evaluates visibility
        and vertical clearance.

        Parameters
        ----------
        lat : float
            Observer latitude in decimal degrees (WGS84).
        lon : float
            Observer longitude in decimal degrees (WGS84).
        tx_height_m : float, default=10.0
            Observer antenna height above ground in meters (>= 0).
        rx_height_m : float, default=1.5
            Target receiver height above ground in meters (>= 0).
        radius_km : float, default=15.0
            Analysis radius in kilometers (> 0).
        resolution_m : float, default=30.0
            Grid pixel spacing in meters (> 0).
        frequency_mhz : float, optional
            Carrier frequency in MHz (> 0). When provided, enforces Fresnel
            zone clearance (``config.fresnel_clearance``); when omitted, runs
            geometric line-of-sight analysis.
        clutter : TifProcessor, str, Path, callable, or np.ndarray, optional
            Per-call clutter override. Defaults to ``self.clutter``.
        class_heights : Mapping[int, float], optional
            Per-call class-to-height mapping for categorical clutter rasters.

        Returns
        -------
        ViewshedResult
        """
        obs_lat, obs_lon = _validate_lat_lon(lat, lon)
        tx_h = _validate_finite_float(tx_height_m, "tx_height_m", min_value=0.0)
        rx_h = _validate_finite_float(rx_height_m, "rx_height_m", min_value=0.0)
        rad_km = _validate_finite_float(
            radius_km, "radius_km", min_value=0.0, strict_min=True
        )
        res_m = _validate_finite_float(
            resolution_m, "resolution_m", min_value=0.0, strict_min=True
        )
        freq = (
            None
            if frequency_mhz is None
            else _validate_finite_float(
                frequency_mhz, "frequency_mhz", min_value=0.0, strict_min=True
            )
        )

        effective_clutter = self.clutter if clutter is None else clutter
        effective_ch = (
            self.class_heights
            if clutter is None and class_heights is None
            else _validate_clutter_input(effective_clutter, class_heights)
        )

        transform, crs, height, width = _build_aeqd_grid(
            obs_lat, obs_lon, rad_km, res_m
        )
        # Fail fast before allocating grids or loading SRTM tiles.
        _check_max_cells(height, width, self.config.max_cells)
        if freq is None:
            _check_geometric_radials(self.config.n_radials, height, width)

        lats_flat, lons_flat = _grid_wgs84_coords((height, width), transform, crs)
        dem = self._sample_srtm_grid(lats_flat, lons_flat).reshape((height, width))

        clutter_grid, clutter_source = _resolve_clutter_grid(
            effective_clutter,
            effective_ch,
            (height, width),
            transform,
            crs,
            lats_lons=(lats_flat, lons_flat),
        )

        return self._analyze_grid_core(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=obs_lat,
            observer_lon=obs_lon,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            radius_km=rad_km,
            frequency_mhz=freq,
            clutter_grid=clutter_grid,
            clutter_source=clutter_source,
        )

    def analyze_grid(
        self,
        dem: ArrayLike,
        transform: Affine,
        crs: Any,
        observer_lat: float,
        observer_lon: float,
        tx_height_m: float = 10.0,
        rx_height_m: float = 1.5,
        radius_km: Optional[float] = None,
        frequency_mhz: Optional[float] = None,
        *,
        clutter: Optional[ClutterInput] = None,
        class_heights: Optional[Mapping[int, float]] = None,
    ) -> ViewshedResult:
        """Compute a single-observer viewshed directly on an in-memory metric DEM.

        Parameters
        ----------
        dem : array-like
            2D elevation grid in meters (shape ``(height, width)``). ``NaN``
            cells represent DEM voids.
        transform : rasterio.Affine
            North-up axis-aligned affine transform for ``dem``.
        crs : rasterio.crs.CRS or Any
            Projected metric CRS for ``dem``.
        observer_lat : float
            Observer latitude in decimal degrees (WGS84).
        observer_lon : float
            Observer longitude in decimal degrees (WGS84).
        tx_height_m : float, default=10.0
            Observer antenna height above ground in meters (>= 0).
        rx_height_m : float, default=1.5
            Target receiver height above ground in meters (>= 0).
        radius_km : float, optional
            Optional maximum analysis radius in kilometers (> 0). Cells beyond
            ``radius_km`` are marked ``visible=False`` with ``clearance_m=NaN``.
            When omitted, evaluates the entire grid.
        frequency_mhz : float, optional
            Carrier frequency in MHz (> 0) for Fresnel-zone clearance mode.
        clutter : np.ndarray, TifProcessor, str, Path, or callable, optional
            Optional clutter heights in meters added to interior blocking
            terrain (defaults to ``self.clutter``).
        class_heights : Mapping[int, float], optional
            Class-to-height mapping for categorical clutter rasters.

        Returns
        -------
        ViewshedResult
        """
        raw_dem = np.asarray(dem)
        if raw_dem.ndim != 2 or raw_dem.size == 0:
            raise ValueError(
                f"dem must be a non-empty 2D array, got shape {raw_dem.shape}."
            )
        height, width = raw_dem.shape
        # Check max_cells before copying or allocating large float64 arrays.
        _check_max_cells(height, width, self.config.max_cells)

        obs_lat, obs_lon = _validate_lat_lon(observer_lat, observer_lon)
        tx_h = _validate_finite_float(tx_height_m, "tx_height_m", min_value=0.0)
        rx_h = _validate_finite_float(rx_height_m, "rx_height_m", min_value=0.0)
        rad_km = (
            None
            if radius_km is None
            else _validate_finite_float(
                radius_km, "radius_km", min_value=0.0, strict_min=True
            )
        )
        freq = (
            None
            if frequency_mhz is None
            else _validate_finite_float(
                frequency_mhz, "frequency_mhz", min_value=0.0, strict_min=True
            )
        )

        if freq is None:
            _check_geometric_radials(self.config.n_radials, height, width)

        if not isinstance(transform, Affine):
            transform = Affine(*transform[:6])
        if transform.b != 0.0 or transform.d != 0.0:
            raise ValueError(
                "analyze_grid requires a north-up axis-aligned Affine transform "
                f"(no rotation/shear), got {transform!r}."
            )
        if transform.a <= 0.0 or transform.e >= 0.0:
            raise ValueError(
                "analyze_grid requires a north-up Affine transform with "
                f"a > 0 and e < 0, got a={transform.a}, e={transform.e}."
            )

        crs_obj = CRS.from_user_input(crs)
        if not crs_obj.is_projected:
            raise ValueError(
                "analyze_grid requires a projected metric CRS; "
                f"got non-projected CRS {crs_obj!r}."
            )

        effective_clutter = self.clutter if clutter is None else clutter
        effective_ch = (
            self.class_heights
            if clutter is None and class_heights is None
            else _validate_clutter_input(effective_clutter, class_heights)
        )
        clutter_grid, clutter_source = _resolve_clutter_grid(
            effective_clutter,
            effective_ch,
            (height, width),
            transform,
            crs_obj,
        )

        dem_f64 = np.asarray(raw_dem, dtype=np.float64)
        return self._analyze_grid_core(
            dem=dem_f64,
            transform=transform,
            crs=crs_obj,
            observer_lat=obs_lat,
            observer_lon=obs_lon,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            radius_km=rad_km,
            frequency_mhz=freq,
            clutter_grid=clutter_grid,
            clutter_source=clutter_source,
        )

    def _analyze_grid_core(
        self,
        *,
        dem: NDArray[np.float64],
        transform: Affine,
        crs: CRS,
        observer_lat: float,
        observer_lon: float,
        tx_height_m: float,
        rx_height_m: float,
        radius_km: Optional[float],
        frequency_mhz: Optional[float],
        clutter_grid: Optional[NDArray[np.float64]],
        clutter_source: str,
    ) -> ViewshedResult:
        height, width = dem.shape
        unit_scale = float(crs.linear_units_factor[1])
        dx_m = abs(float(transform.a)) * unit_scale
        dy_m = abs(float(transform.e)) * unit_scale

        to_grid = Transformer.from_crs(_WGS84_CRS, crs, always_xy=True)
        obs_x, obs_y = to_grid.transform(observer_lon, observer_lat)
        col_edge, row_edge = ~transform * (float(obs_x), float(obs_y))
        if not (0.0 <= col_edge <= width and 0.0 <= row_edge <= height):
            raise ValueError(
                f"Observer ({observer_lat}, {observer_lon}) projects outside the "
                f"DEM grid bounds (pixel col={col_edge:.2f}, row={row_edge:.2f}, "
                f"shape=({height}, {width}))."
            )
        obs_col = float(col_edge) - 0.5
        obs_row = float(row_edge) - 0.5

        z_obs = _bilinear_sample_point(dem, obs_row, obs_col)
        if not math.isfinite(z_obs):
            raise ValueError(
                f"Observer elevation at ({observer_lat}, {observer_lon}) is NaN / nodata."
            )

        resolved_k = self._resolve_k_factor(observer_lat, observer_lon)
        inv_2kR = (
            1.0 / (2.0 * resolved_k * _EARTH_RADIUS_M)
            if self.config.apply_earth_curvature
            else 0.0
        )
        tx_abs = z_obs + tx_height_m

        # Clutter is added to interior blocking terrain only; zero out the
        # observer cell itself so the tower's own clutter pixel does not block
        # immediate neighbors or blend into diagonal ring-0 samples.
        if clutter_grid is None:
            surface = dem
        else:
            surface = dem + clutter_grid
            obs_r_px = int(np.clip(math.floor(row_edge), 0, height - 1))
            obs_c_px = int(np.clip(math.floor(col_edge), 0, width - 1))
            surface[obs_r_px, obs_c_px] = dem[obs_r_px, obs_c_px]

        if frequency_mhz is None:
            clearance, used_radials = _run_geometric_r2_sweep(
                dem=dem,
                surface=surface,
                obs_row=obs_row,
                obs_col=obs_col,
                dx_m=dx_m,
                dy_m=dy_m,
                tx_abs=tx_abs,
                rx_height_m=rx_height_m,
                inv_2kR=inv_2kR,
                n_radials_override=self.config.n_radials,
            )
        else:
            clearance, used_radials = _run_fresnel_polar_sweep(
                dem=dem,
                surface=surface,
                obs_row=obs_row,
                obs_col=obs_col,
                dx_m=dx_m,
                dy_m=dy_m,
                tx_abs=tx_abs,
                rx_height_m=rx_height_m,
                inv_2kR=inv_2kR,
                frequency_mhz=frequency_mhz,
                fresnel_clearance=self.config.fresnel_clearance,
                fresnel_zone_number=self.config.fresnel_zone_number,
                radius_m=None if radius_km is None else radius_km * 1000.0,
                n_radials_override=self.config.n_radials,
            )

        if radius_km is not None:
            radius_m = radius_km * 1000.0
            dy_m_vec = (np.arange(height, dtype=np.float64) - obs_row) * dy_m
            dx_m_vec = (np.arange(width, dtype=np.float64) - obs_col) * dx_m
            dist_sq = dy_m_vec[:, None] ** 2 + dx_m_vec[None, :] ** 2
            outside = dist_sq > (radius_m + 1e-6) ** 2
            clearance[outside] = np.nan

        evaluated = np.isfinite(clearance)
        visible = np.zeros((height, width), dtype=bool)
        visible[evaluated] = clearance[evaluated] >= 0.0

        bounds_tuple = tuple(float(v) for v in array_bounds(height, width, transform))
        resolution_meta = dx_m if abs(dx_m - dy_m) <= 1e-9 else (dx_m, dy_m)
        metadata: dict[str, Any] = {
            "observer_lat": observer_lat,
            "observer_lon": observer_lon,
            "observer_elevation_m": z_obs,
            "tx_height_m": tx_height_m,
            "rx_height_m": rx_height_m,
            "k_factor": resolved_k,
            "k_factors_mode": self.config.k_factors,
            "apply_earth_curvature": self.config.apply_earth_curvature,
            "frequency_mhz": frequency_mhz,
            "fresnel_clearance": (
                self.config.fresnel_clearance if frequency_mhz is not None else None
            ),
            "fresnel_zone_number": (
                self.config.fresnel_zone_number if frequency_mhz is not None else None
            ),
            "resolution_m": resolution_meta,
            "radius_km": radius_km,
            "n_radials": int(used_radials),
            "n_cells": int(height * width),
            "clutter_source": clutter_source,
            "evaluated_cells": int(np.count_nonzero(evaluated)),
            "visible_cells": int(np.count_nonzero(visible)),
        }

        return ViewshedResult(
            visible=visible,
            clearance_m=clearance,
            transform=transform,
            crs=crs,
            bounds=bounds_tuple,  # type: ignore[arg-type]
            metadata=metadata,
        )

    def __repr__(self) -> str:
        return (
            f"ViewshedAnalyzer("
            f"k_factors={self.config.k_factors!r}, "
            f"earth_curve={self.config.apply_earth_curvature}, "
            f"max_cells={self.config.max_cells:,}, "
            f"manager={self.manager!r})"
        )
