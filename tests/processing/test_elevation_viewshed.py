"""Tests for pure-NumPy single-observer viewshed analysis."""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from pydantic import ValidationError
from pyproj import Transformer
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Point

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.elevation import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    SRTMManager,
    ViewshedAnalyzer,
    ViewshedConfig,
    ViewshedResult,
    get_median_k_factor,
)
from gigaspatial.processing.tif_processor import TifProcessor


def _aeqd_grid(
    lat: float,
    lon: float,
    half_cells: int,
    resolution_m: float = 30.0,
) -> tuple[Affine, CRS, int]:
    """Build a centered local Azimuthal Equidistant transform and CRS."""
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat:.10f} +lon_0={lon:.10f} "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    size = 2 * half_cells + 1
    origin = (half_cells + 0.5) * resolution_m
    transform = Affine.translation(-origin, origin) * Affine.scale(
        resolution_m, -resolution_m
    )
    return transform, crs, size


def _synthetic_hilly_dem(size: int, resolution_m: float = 30.0) -> np.ndarray:
    """Deterministic smooth hilly terrain with ridges and valleys (meters)."""
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    x_km = (xx - half) * resolution_m / 1000.0
    y_km = (half - yy) * resolution_m / 1000.0
    dem = (
        180.0
        + 45.0 * np.sin(0.9 * x_km + 0.3) * np.cos(0.8 * y_km - 0.2)
        + 28.0 * np.exp(-((x_km - 1.1) ** 2 + (y_km - 0.4) ** 2) / 0.25)
        + 35.0 * np.exp(-((x_km + 1.3) ** 2 + (y_km + 0.9) ** 2) / 0.30)
        - 20.0 * np.exp(-((x_km - 0.6) ** 2 + (y_km + 1.2) ** 2) / 0.40)
        + 12.0 * np.sin(2.1 * x_km - 1.7 * y_km)
    )
    return dem.astype(np.float64)


def _create_synthetic_srtm3_zip(
    tile_stem: str,
    elevation_matrix: np.ndarray,
) -> bytes:
    """Create in-memory bytes for a synthetic 1201x1201 SRTM-3 tile."""
    matrix = np.asarray(elevation_matrix, dtype=">i2")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{tile_stem}.hgt", matrix.tobytes())
    return buf.getvalue()


def _los_oracle_on_metric_dem(
    dem: np.ndarray,
    transform: Affine,
    crs: CRS,
    obs_row: float,
    obs_col: float,
    target_row: int,
    target_col: int,
    *,
    los_analyzer: LOSAnalyzer,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float | None = None,
):
    """Run per-cell LOSAnalyzer oracle on the exact same resampled metric DEM."""
    height, width = dem.shape
    dx_m = abs(float(transform.a))
    dy_m = abs(float(transform.e))
    dist_m = math.hypot((target_col - obs_col) * dx_m, (target_row - obs_row) * dy_m)
    step_m = min(dx_m, dy_m)
    n_pts = max(5, int(round(dist_m / step_m)) + 1)

    rows = np.linspace(obs_row, float(target_row), n_pts)
    cols = np.linspace(obs_col, float(target_col), n_pts)
    interp = RegularGridInterpolator(
        (np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64)),
        dem,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    elevs = interp(np.column_stack((rows, cols)))
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    to_wgs = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    lons, lats = to_wgs.transform(xs, ys)
    distances_km = np.linspace(0.0, dist_m / 1000.0, n_pts, dtype=np.float64)

    profile = pd.DataFrame(
        {
            "distance_km": distances_km,
            "latitude": np.asarray(lats, dtype=np.float64),
            "longitude": np.asarray(lons, dtype=np.float64),
            "elevation": np.asarray(elevs, dtype=np.float64),
        }
    )
    los_res = los_analyzer.analyze_profile(
        profile=profile,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        frequency_mhz=frequency_mhz,
    )
    d_inner = distances_km[1:-1]
    d_total = float(distances_km[-1])
    if frequency_mhz is None:
        margin_inner = los_res.profile["clearance_median_m"].to_numpy()[1:-1]
        oracle_visible = bool(los_res.is_visual_los)
    else:
        margin_inner = los_res.profile["fresnel_margin_median_m"].to_numpy()[1:-1]
        oracle_visible = bool(los_res.passes_median_clearance)
    oracle_target_clearance_m = float(np.min((d_total / d_inner) * margin_inner))
    return los_res, oracle_visible, oracle_target_clearance_m


# ---------------------------------------------------------------------------
# Config and fail-fast guards
# ---------------------------------------------------------------------------


def test_viewshed_config_defaults_and_validation():
    cfg = ViewshedConfig()
    assert cfg.k_factors == "fixed"
    assert cfg.k_factor == pytest.approx(4.0 / 3.0)
    assert cfg.apply_earth_curvature is True
    assert cfg.fresnel_clearance == pytest.approx(0.6)
    assert cfg.fresnel_zone_number == 1
    assert cfg.n_radials is None
    assert cfg.max_cells == 4_500_000

    p453_cfg = ViewshedConfig(k_factors="itu-r-p453")
    assert p453_cfg.k_factors == "itu-r-p453"

    with pytest.raises(ValidationError):
        ViewshedConfig(unknown_flag=True)

    with pytest.raises(ValueError, match="itu-r-p453"):
        ViewshedConfig(k_factors="itu-r-p453", k_factor=1.5)

    with pytest.raises(ValidationError):
        ViewshedConfig(k_factor=0.0)

    with pytest.raises(ValidationError):
        ViewshedConfig(k_factor=float("nan"))

    with pytest.raises(ValidationError):
        ViewshedConfig(fresnel_clearance=1.2)

    with pytest.raises(ValidationError):
        ViewshedConfig(fresnel_zone_number=0)

    with pytest.raises(ValidationError):
        ViewshedConfig(max_cells=0)

    with pytest.raises(ValidationError):
        ViewshedConfig(n_radials=0)

    with pytest.raises(ValidationError):
        ViewshedConfig(k_factor=True)


def test_viewshed_max_cells_guard_fails_fast_before_allocation(tmp_path):
    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, max_cells=10_000)

    # 30 km at 30 m is 2001 x 2001 = 4,004,001 cells; must fail before touching SRTM.
    with pytest.raises(ValueError, match="gdal_viewshed"):
        analyzer.analyze(
            lat=36.5,
            lon=30.5,
            radius_km=30.0,
            resolution_m=30.0,
        )

    with pytest.raises(ValueError, match="resolution_m"):
        analyzer.analyze(
            lat=36.5,
            lon=30.5,
            radius_km=30.0,
            resolution_m=30.0,
        )

    # Also enforced in analyze_grid before allocating output arrays.
    transform, crs, size = _aeqd_grid(36.5, 30.5, half_cells=60, resolution_m=30.0)
    dem = np.zeros((size, size), dtype=np.float32)  # 121 x 121 = 14,641 > 10,000
    with pytest.raises(ValueError, match="gdal_viewshed"):
        analyzer.analyze_grid(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=36.5,
            observer_lon=30.5,
        )


def test_viewshed_geometric_mode_enforces_n_radials_at_least_perimeter(tmp_path):
    transform, crs, size = _aeqd_grid(36.5, 30.5, half_cells=25, resolution_m=30.0)
    dem = np.zeros((size, size), dtype=np.float32)
    perimeter = 2 * (size - 1) + 2 * (size - 1)  # 200

    too_few = ViewshedAnalyzer(srtm_directory=tmp_path, n_radials=perimeter - 1)
    with pytest.raises(ValueError, match="perimeter"):
        too_few.analyze_grid(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=36.5,
            observer_lon=30.5,
        )

    exact = ViewshedAnalyzer(srtm_directory=tmp_path, n_radials=perimeter)
    result = exact.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=36.5,
        observer_lon=30.5,
    )
    assert isinstance(result, ViewshedResult)
    assert result.metadata["n_radials"] >= perimeter

    # Larger explicit override is honored in geometric mode.
    extra = ViewshedAnalyzer(srtm_directory=tmp_path, n_radials=perimeter + 120)
    extra_res = extra.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=36.5,
        observer_lon=30.5,
    )
    assert extra_res.metadata["n_radials"] >= perimeter + 120


# ---------------------------------------------------------------------------
# Analytic and LOSAnalyzer oracle accuracy tests
# ---------------------------------------------------------------------------


def test_flat_earth_geometric_horizon_matches_los_radio_horizon_km(tmp_path):
    lat, lon = 36.5, 30.5
    tx_h, rx_h = 4.0, 1.0
    k = 4.0 / 3.0
    expected_horizon_km = float(
        LOSAnalyzer.calculate_radio_horizon_km(tx_h, rx_h, k_factor=k)
    )
    # ~12.37 km horizon; use 15 km radius at 100 m spacing (301 x 301).
    resolution_m = 100.0
    half_cells = 150
    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = np.full((size, size), 120.0, dtype=np.float64)

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, k_factor=k)
    result = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=15.0,
    )

    yy, xx = np.mgrid[0:size, 0:size]
    dist_km = np.hypot(xx - half_cells, yy - half_cells) * (resolution_m / 1000.0)
    in_radius = dist_km <= 15.0 - 1e-6

    clearly_inside = in_radius & (dist_km < expected_horizon_km - 0.15)
    clearly_beyond = in_radius & (dist_km > expected_horizon_km + 0.15)
    assert np.any(clearly_inside) and np.any(clearly_beyond)
    assert bool(np.all(result.visible[clearly_inside]))
    assert bool(np.all(result.clearance_m[clearly_inside] > 0.0))
    assert bool(np.all(~result.visible[clearly_beyond]))
    assert bool(np.all(result.clearance_m[clearly_beyond] < 0.0))

    # Measure empirical horizon distance on cardinal East axis.
    east_vis = result.visible[half_cells, half_cells:]
    last_vis_idx = int(np.flatnonzero(east_vis)[-1])
    measured_horizon_km = last_vis_idx * (resolution_m / 1000.0)
    assert measured_horizon_km == pytest.approx(expected_horizon_km, abs=0.15)

    # Without Earth curvature, all evaluated cells on flat terrain are visible.
    flat_analyzer = ViewshedAnalyzer(
        srtm_directory=tmp_path, apply_earth_curvature=False
    )
    flat_res = flat_analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=15.0,
    )
    assert bool(np.all(flat_res.visible[in_radius]))


def test_200_random_far_range_cells_match_los_analyzer_oracle_geometric(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 120
    resolution_m = 30.0
    radius_km = 3.6
    tx_h, rx_h = 25.0, 2.0
    k = 4.0 / 3.0

    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = _synthetic_hilly_dem(size, resolution_m)

    vs_analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, k_factor=k)
    vs = vs_analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=radius_km,
    )

    los_analyzer = LOSAnalyzer(
        srtm_directory=tmp_path,
        config=LOSAnalyzerConfig(
            k_factor_median=k,
            k_factor_min=k,
            apply_earth_curvature=True,
        ),
    )

    yy, xx = np.mgrid[0:size, 0:size]
    dist_km = np.hypot(xx - half_cells, yy - half_cells) * (resolution_m / 1000.0)
    far_mask = (dist_km >= 0.5 * radius_km) & (dist_km <= 0.98 * radius_km)
    far_rows, far_cols = np.nonzero(far_mask)

    rng = np.random.default_rng(42)
    near_band = np.flatnonzero(np.abs(vs.clearance_m[far_rows, far_cols]) < 0.5)
    pick_near = (
        rng.choice(near_band, size=min(20, len(near_band)), replace=False)
        if len(near_band) > 0
        else np.array([], dtype=np.intp)
    )
    remaining = np.setdiff1d(np.arange(len(far_rows)), pick_near)
    pick_rest = rng.choice(remaining, size=200 - len(pick_near), replace=False)
    picks = np.concatenate([pick_near, pick_rest])
    assert len(picks) == 200

    outside_band_count = 0
    inside_band_count = 0
    for idx in picks:
        r = int(far_rows[idx])
        c = int(far_cols[idx])
        los_res, oracle_vis, oracle_target_clr = _los_oracle_on_metric_dem(
            dem,
            transform,
            crs,
            float(half_cells),
            float(half_cells),
            r,
            c,
            los_analyzer=los_analyzer,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            frequency_mhz=None,
        )
        vs_clr = float(vs.clearance_m[r, c])
        vs_vis = bool(vs.visible[r, c])
        if abs(vs_clr) >= 0.5:
            outside_band_count += 1
            assert vs_vis == oracle_vis, (
                f"Cell ({r}, {c}): viewshed visible={vs_vis} (clr={vs_clr:.3f} m) "
                f"!= LOS oracle visible={oracle_vis} (target_clr={oracle_target_clr:.3f} m)"
            )
        else:
            inside_band_count += 1
            assert abs(vs_clr - oracle_target_clr) < 0.5, (
                f"Near-horizon cell ({r}, {c}): viewshed clr={vs_clr:.3f} m "
                f"vs oracle target_clr={oracle_target_clr:.3f} m"
            )
            assert abs(los_res.margin_median_m) < 0.5

    assert outside_band_count >= 150
    assert inside_band_count > 0


def test_fresnel_mode_narrows_visibility_at_lower_frequency_and_matches_oracle(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 90
    resolution_m = 30.0
    radius_km = 2.7
    tx_h, rx_h = 20.0, 2.0
    k = 4.0 / 3.0

    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = _synthetic_hilly_dem(size, resolution_m)

    analyzer = ViewshedAnalyzer(
        srtm_directory=tmp_path,
        k_factor=k,
        fresnel_clearance=0.6,
        n_radials=720,
    )
    geo = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=radius_km,
        frequency_mhz=None,
    )
    f5800 = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=radius_km,
        frequency_mhz=5800.0,
    )
    f900 = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=radius_km,
        frequency_mhz=900.0,
    )

    assert f900.visible.sum() < f5800.visible.sum() < geo.visible.sum()
    evaluated = np.isfinite(f900.clearance_m)
    assert bool(np.all(f900.clearance_m[evaluated] <= f5800.clearance_m[evaluated] + 1e-4))
    assert f5800.metadata["frequency_mhz"] == pytest.approx(5800.0)
    assert f5800.metadata["fresnel_clearance"] == pytest.approx(0.6)
    assert f5800.metadata["fresnel_zone_number"] == 1

    # Cross-check 60 random far-range cells in Fresnel 5800 MHz mode against LOSAnalyzer.
    los_analyzer = LOSAnalyzer(
        srtm_directory=tmp_path,
        config=LOSAnalyzerConfig(
            k_factor_median=k,
            k_factor_min=k,
            fresnel_clearance_median=0.6,
            fresnel_clearance_min=0.6,
            apply_earth_curvature=True,
        ),
    )
    yy, xx = np.mgrid[0:size, 0:size]
    dist_km = np.hypot(xx - half_cells, yy - half_cells) * (resolution_m / 1000.0)
    far_rows, far_cols = np.nonzero(
        (dist_km >= 0.5 * radius_km) & (dist_km <= 0.98 * radius_km)
    )
    rng = np.random.default_rng(7)
    picks = rng.choice(len(far_rows), size=60, replace=False)
    for idx in picks:
        r = int(far_rows[idx])
        c = int(far_cols[idx])
        _, oracle_vis, oracle_target_clr = _los_oracle_on_metric_dem(
            dem,
            transform,
            crs,
            float(half_cells),
            float(half_cells),
            r,
            c,
            los_analyzer=los_analyzer,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            frequency_mhz=5800.0,
        )
        vs_clr = float(f5800.clearance_m[r, c])
        if abs(vs_clr) >= 0.5:
            assert bool(f5800.visible[r, c]) == oracle_vis
        else:
            assert abs(vs_clr - oracle_target_clr) < 0.5


def test_viewshed_k_factors_itu_r_p453_uses_refractivity(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)
    lat, lon = 5.0, 20.0  # Tropical zone
    transform, crs, size = _aeqd_grid(lat, lon, half_cells=20, resolution_m=30.0)
    dem = np.full((size, size), 50.0, dtype=np.float64)

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, k_factors="itu-r-p453")
    result = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
    )
    expected_k = get_median_k_factor(lat, lon)
    assert result.metadata["k_factors_mode"] == "itu-r-p453"
    assert result.metadata["k_factor"] == pytest.approx(expected_k)


# ---------------------------------------------------------------------------
# Clutter inputs (array, continuous/categorical GeoTIFF, TifProcessor, callable)
# ---------------------------------------------------------------------------


def test_explicit_clutter_obstacle_blocks_affected_pixels_all_input_forms(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 40
    resolution_m = 30.0
    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = np.full((size, size), 100.0, dtype=np.float64)

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    baseline = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
    )
    assert bool(np.all(baseline.visible))
    assert baseline.metadata["clutter_source"] == "none"

    # Place a 40 m clutter wall east of the observer (columns half+10 .. half+12).
    clutter_arr = np.zeros((size, size), dtype=np.float64)
    clutter_arr[half_cells - 4 : half_cells + 5, half_cells + 10 : half_cells + 13] = 40.0

    # 1. Direct 2D NumPy array clutter
    res_arr = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
        clutter=clutter_arr,
    )
    assert res_arr.metadata["clutter_source"] == "array"
    # Behind the wall (east) is blocked; in front of wall and west stay visible.
    assert bool(res_arr.visible[half_cells, half_cells + 25]) is False
    assert float(res_arr.clearance_m[half_cells, half_cells + 25]) < 0.0
    assert bool(res_arr.visible[half_cells, half_cells + 5]) is True
    assert bool(res_arr.visible[half_cells, half_cells - 25]) is True

    # 2. Continuous GeoTIFF path and TifProcessor
    cont_tif = tmp_path / "clutter_continuous.tif"
    with rasterio.open(
        cont_tif,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(clutter_arr.astype(np.float32), 1)

    res_path = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
        clutter=cont_tif,
    )
    assert res_path.metadata["clutter_source"] == "raster"
    assert np.array_equal(res_path.visible, res_arr.visible)

    tp = TifProcessor(cont_tif)
    try:
        res_tp = analyzer.analyze_grid(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=lat,
            observer_lon=lon,
            tx_height_m=10.0,
            rx_height_m=2.0,
            clutter=tp,
        )
        assert res_tp.metadata["clutter_source"] == "raster"
        assert np.array_equal(res_tp.visible, res_arr.visible)
    finally:
        tp.cleanup()

    # 3. Categorical GeoTIFF with class_heights
    cat_arr = np.full((size, size), 30, dtype=np.uint8)  # grassland -> 0 m
    cat_arr[half_cells - 4 : half_cells + 5, half_cells + 10 : half_cells + 13] = 10
    cat_tif = tmp_path / "clutter_cat.tif"
    with rasterio.open(
        cat_tif,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=0,
    ) as dst:
        dst.write(cat_arr, 1)

    res_cat = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
        clutter=cat_tif,
        class_heights={10: 40.0, 30: 0.0},
    )
    assert res_cat.metadata["clutter_source"] == "raster"
    assert np.array_equal(res_cat.visible, res_arr.visible)

    # 4. Callable (lats, lons) -> clutter_heights_m
    def _callable_wall(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        # Block pixels slightly east of observer longitude.
        east_band = (lons > lon + 0.0025) & (lons < lon + 0.0045) & (np.abs(lats - lat) < 0.0015)
        return np.where(east_band, 40.0, 0.0)

    res_call = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
        clutter=_callable_wall,
    )
    assert res_call.metadata["clutter_source"] == "callable"
    assert bool(res_call.visible[half_cells, half_cells + 25]) is False
    assert bool(res_call.visible[half_cells, half_cells - 25]) is True

    # Observer-cell clutter should not block neighboring pixels in geometric or Fresnel mode.
    obs_clutter = np.zeros((size, size), dtype=np.float64)
    obs_clutter[half_cells, half_cells] = 50.0
    res_obs_fresnel = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=10.0,
        rx_height_m=2.0,
        frequency_mhz=5800.0,
        clutter=obs_clutter,
    )
    assert bool(res_obs_fresnel.visible[half_cells + 5, half_cells + 5]) is True

    # Negative clutter heights are rejected.
    bad_clutter = clutter_arr.copy()
    bad_clutter[0, 0] = -1.0
    with pytest.raises(ValueError, match=">= 0"):
        analyzer.analyze_grid(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=lat,
            observer_lon=lon,
            clutter=bad_clutter,
        )


# ---------------------------------------------------------------------------
# Off-center observer, voids, and SRTM analyze / from_manager end-to-end
# ---------------------------------------------------------------------------


def test_off_center_fractional_observer_and_dem_voids(tmp_path):
    lat, lon = 36.5, 30.5
    transform, crs, size = _aeqd_grid(lat, lon, half_cells=25, resolution_m=30.0)
    dem = np.full((size, size), 100.0, dtype=np.float64)

    # Shift observer off-center by a fractional number of pixels.
    to_wgs = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    off_lon, off_lat = to_wgs.transform(192.0, -137.0)

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    res_full = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=float(off_lat),
        observer_lon=float(off_lon),
        tx_height_m=15.0,
        rx_height_m=2.0,
    )
    assert bool(np.all(np.isfinite(res_full.clearance_m)))
    assert bool(np.all(res_full.visible))

    # Isolated NaN void pixel should stay NaN/not-visible without wiping out the ray.
    dem_void = dem.copy()
    dem_void[25, 30] = np.nan
    res_void = analyzer.analyze_grid(
        dem=dem_void,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=15.0,
        rx_height_m=2.0,
    )
    assert np.isnan(res_void.clearance_m[25, 30])
    assert bool(res_void.visible[25, 30]) is False
    assert bool(res_void.visible[25, 45]) is True

    # Observer outside grid fails fast.
    with pytest.raises(ValueError, match="outside"):
        analyzer.analyze_grid(
            dem=dem,
            transform=transform,
            crs=crs,
            observer_lat=lat + 5.0,
            observer_lon=lon,
        )


def test_srtm_analyze_and_from_manager_end_to_end(tmp_path):
    # Create synthetic SRTM-3 tile N36E030 (36..37 N, 30..31 E) with a tall ridge east of (36.5, 30.5).
    tile = np.full((1201, 1201), 100, dtype=">i2")
    # Row 600 is lat=36.5; col 600 is lon=30.5. Place a ridge at cols 606..610 (~500-800 m east).
    tile[590:611, 606:611] = 220
    (tmp_path / "N36E030.SRTMGL1.hgt.zip").write_bytes(
        _create_synthetic_srtm3_zip("N36E030", tile)
    )

    store = LocalDataStore(base_path=tmp_path)
    manager = SRTMManager(srtm_directory=tmp_path, data_store=store)
    analyzer = ViewshedAnalyzer.from_manager(manager, k_factor=4.0 / 3.0)

    res = analyzer.analyze(
        lat=36.5,
        lon=30.5,
        tx_height_m=15.0,
        rx_height_m=2.0,
        radius_km=1.5,
        resolution_m=30.0,
    )
    assert res.visible.shape == (101, 101)
    assert res.crs.is_projected
    assert "aeqd" in res.crs.to_proj4()
    assert res.metadata["observer_elevation_m"] == pytest.approx(100.0, abs=1.0)
    # West of tower is flat and visible; behind east ridge (~1.2 km east = col 90) is blocked.
    assert bool(res.visible[50, 15]) is True
    assert bool(res.visible[50, 90]) is False


# ---------------------------------------------------------------------------
# GeoTIFF / TifProcessor round-trip and .sample_points()
# ---------------------------------------------------------------------------


def test_to_tif_and_to_tif_processor_round_trip_in_metric_crs(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 30
    resolution_m = 30.0
    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = _synthetic_hilly_dem(size, resolution_m)

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path)
    result = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=20.0,
        rx_height_m=2.0,
        radius_km=0.9,
    )

    # 1. Default single-band visible GeoTIFF round-trip through TifProcessor.
    vis_path = result.to_tif(tmp_path / "viewshed_visible.tif")
    assert vis_path.exists()
    tp_vis = TifProcessor(vis_path)
    try:
        assert tp_vis.crs == result.crs
        assert tp_vis.transform == result.transform
        assert tp_vis.bounds == pytest.approx(result.bounds)
        assert tp_vis.count == 1
        with tp_vis.open_dataset() as src:
            band = src.read(1)
        evaluated = np.isfinite(result.clearance_m)
        assert np.array_equal(band[evaluated] == 1, result.visible[evaluated])
        assert np.all(band[~evaluated] == 255)
    finally:
        tp_vis.cleanup()

    # 2. Clearance single-band GeoTIFF via to_tif_processor(path=None).
    tp_clr = result.to_tif_processor(layer="clearance")
    try:
        assert tp_clr.crs == result.crs
        assert tp_clr.count == 1
        with tp_clr.open_dataset() as src:
            clr_band = src.read(1)
        np.testing.assert_allclose(
            clr_band[evaluated], result.clearance_m[evaluated], rtol=0, atol=1e-5
        )
        assert np.all(np.isnan(clr_band[~evaluated]))
    finally:
        tp_clr.cleanup()

    # 3. Two-band GeoTIFF (visible + clearance_m) via to_tif_processor(layer="both").
    both_path = tmp_path / "viewshed_both.tif"
    tp_both = result.to_tif_processor(path=both_path, layer="both")
    try:
        assert both_path.exists()
        assert tp_both.mode == "multi"
        assert tp_both.count == 2
        with tp_both.open_dataset() as src:
            b1 = src.read(1)
            b2 = src.read(2)
            assert src.descriptions == ("visible", "clearance_m")
        assert np.array_equal(b1[evaluated] == 1.0, result.visible[evaluated])
        np.testing.assert_allclose(
            b2[evaluated], result.clearance_m[evaluated], rtol=0, atol=1e-5
        )
    finally:
        tp_both.cleanup()


def test_sample_points_for_candidate_clinics_and_towers(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 40
    resolution_m = 30.0
    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = np.full((size, size), 100.0, dtype=np.float64)
    # Build a 35 m ridge east of tower so eastern clinic is blocked, western clinic is clear.
    dem[half_cells - 5 : half_cells + 6, half_cells + 10 : half_cells + 13] = 135.0

    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    rx_h = 2.0
    result = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=15.0,
        rx_height_m=rx_h,
        radius_km=1.2,
    )

    to_wgs = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    west_lon, west_lat = to_wgs.transform(-600.0, 0.0)
    east_lon, east_lat = to_wgs.transform(660.0, 0.0)
    far_lon, far_lat = to_wgs.transform(5000.0, 0.0)

    clinics_gdf = gpd.GeoDataFrame(
        {"clinic_id": ["clinic_west", "clinic_east", "clinic_far"]},
        geometry=[
            Point(west_lon, west_lat),
            Point(east_lon, east_lat),
            Point(far_lon, far_lat),
        ],
        crs="EPSG:4326",
    )

    sampled_gdf = result.sample_points(clinics_gdf)
    assert isinstance(sampled_gdf, gpd.GeoDataFrame)
    assert sampled_gdf.crs == clinics_gdf.crs
    assert list(sampled_gdf["clinic_id"]) == ["clinic_west", "clinic_east", "clinic_far"]
    assert list(sampled_gdf["visible"]) == [True, False, False]
    assert list(sampled_gdf["in_bounds"]) == [True, True, False]
    assert float(sampled_gdf.loc[0, "clearance_m"]) > 0.0
    assert float(sampled_gdf.loc[0, "required_rx_height_m"]) == pytest.approx(rx_h)
    blocked_clr = float(sampled_gdf.loc[1, "clearance_m"])
    req_mast = float(sampled_gdf.loc[1, "required_rx_height_m"])
    assert blocked_clr < 0.0
    assert req_mast == pytest.approx(rx_h - blocked_clr)
    assert math.isnan(float(sampled_gdf.loc[2, "clearance_m"]))

    # Re-running with rx_height_m just above required_rx_height_m makes clinic_east visible.
    raised = analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=15.0,
        rx_height_m=req_mast + 0.5,
        radius_km=1.2,
    )
    raised_sample = raised.sample_points(clinics_gdf)
    assert bool(raised_sample.loc[1, "visible"]) is True

    # Also accepts non-WGS84 projected GeoDataFrame and plain DataFrame.
    projected_clinics = clinics_gdf.to_crs("EPSG:3857")
    sampled_proj = result.sample_points(projected_clinics)
    assert sampled_proj.crs == projected_clinics.crs
    assert list(sampled_proj["visible"]) == [True, False, False]

    clinics_df = pd.DataFrame(
        {
            "clinic_id": ["clinic_west", "clinic_east"],
            "latitude": [west_lat, east_lat],
            "longitude": [west_lon, east_lon],
        }
    )
    sampled_df = result.sample_points(clinics_df)
    assert type(sampled_df) is pd.DataFrame
    assert list(sampled_df["visible"]) == [True, False]

    # Empty DataFrame preserves schema.
    empty_sampled = result.sample_points(clinics_df.iloc[0:0])
    assert len(empty_sampled) == 0
    assert {"visible", "clearance_m", "required_rx_height_m", "in_bounds"} <= set(
        empty_sampled.columns
    )


def test_sample_points_accuracy_against_los_analyzer_on_hilly_dem(tmp_path):
    lat, lon = 36.5, 30.5
    half_cells = 80
    resolution_m = 30.0
    radius_km = 2.4
    tx_h, rx_h = 22.0, 2.0
    k = 4.0 / 3.0

    transform, crs, size = _aeqd_grid(lat, lon, half_cells, resolution_m)
    dem = _synthetic_hilly_dem(size, resolution_m)

    vs_analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, k_factor=k)
    vs = vs_analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=tx_h,
        rx_height_m=rx_h,
        radius_km=radius_km,
    )

    los_analyzer = LOSAnalyzer(
        srtm_directory=tmp_path,
        config=LOSAnalyzerConfig(
            k_factor_median=k,
            k_factor_min=k,
            apply_earth_curvature=True,
        ),
    )

    # Pick 20 candidate clinics across all quadrants and verify .sample_points() against LOSAnalyzer.
    rng = np.random.default_rng(19)
    yy, xx = np.mgrid[0:size, 0:size]
    dist_km = np.hypot(xx - half_cells, yy - half_cells) * (resolution_m / 1000.0)
    far_rows, far_cols = np.nonzero(
        (dist_km >= 0.4 * radius_km) & (dist_km <= 0.95 * radius_km)
    )
    picks = rng.choice(len(far_rows), size=20, replace=False)
    to_wgs = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)

    clinic_rows = []
    for i, idx in enumerate(picks):
        r = int(far_rows[idx])
        c = int(far_cols[idx])
        x = transform.c + (c + 0.5) * transform.a
        y = transform.f + (r + 0.5) * transform.e
        c_lon, c_lat = to_wgs.transform(x, y)
        clinic_rows.append(
            {
                "clinic_id": f"clinic_{i:02d}",
                "row": r,
                "col": c,
                "geometry": Point(float(c_lon), float(c_lat)),
            }
        )

    clinics = gpd.GeoDataFrame(clinic_rows, crs="EPSG:4326")
    sampled = vs.sample_points(clinics)

    for row_data in sampled.itertuples(index=False):
        _, oracle_vis, oracle_target_clr = _los_oracle_on_metric_dem(
            dem,
            transform,
            crs,
            float(half_cells),
            float(half_cells),
            int(row_data.row),
            int(row_data.col),
            los_analyzer=los_analyzer,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            frequency_mhz=None,
        )
        assert bool(row_data.in_bounds) is True
        if abs(float(row_data.clearance_m)) >= 0.5:
            assert bool(row_data.visible) == oracle_vis
        else:
            assert abs(float(row_data.clearance_m) - oracle_target_clr) < 0.5


# ---------------------------------------------------------------------------
# ViewshedResult.plot()
# ---------------------------------------------------------------------------


def _ridge_viewshed(tmp_path, frequency_mhz=None):
    """81 x 81 flat grid with a ridge east of a tower at the grid centre."""
    lat, lon = 36.5, 30.5
    half_cells = 40
    transform, crs, size = _aeqd_grid(lat, lon, half_cells, 30.0)
    dem = np.full((size, size), 100.0, dtype=np.float64)
    dem[half_cells - 5 : half_cells + 6, half_cells + 10 : half_cells + 13] = 135.0
    analyzer = ViewshedAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    return analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=lat,
        observer_lon=lon,
        tx_height_m=15.0,
        rx_height_m=2.0,
        radius_km=1.2,
        frequency_mhz=frequency_mhz,
    )


def _trace(fig, name):
    matches = [t for t in fig.data if t.name == name]
    assert len(matches) == 1, f"expected one trace named {name!r}"
    return matches[0]


def test_plot_visible_layer_heatmap_and_observer(tmp_path):
    result = _ridge_viewshed(tmp_path)

    fig = result.plot()
    assert isinstance(fig, go.Figure)
    assert fig.layout.template == pio.templates["plotly_dark"]

    heatmap = _trace(fig, "Viewshed")
    assert isinstance(heatmap, go.Heatmap)
    z = np.asarray(heatmap.z, dtype=np.float64)
    assert z.shape == result.visible.shape
    # Heatmap rows run south to north; result rows run north to south.
    expected = np.where(
        np.isfinite(result.clearance_m), result.visible.astype(np.float64), np.nan
    )[::-1]
    np.testing.assert_array_equal(np.isnan(z), np.isnan(expected))
    np.testing.assert_array_equal(z[~np.isnan(z)], expected[~np.isnan(expected)])
    assert set(np.unique(z[~np.isnan(z)])) == {0.0, 1.0}
    assert (heatmap.zmin, heatmap.zmax) == (0, 1)

    x = np.asarray(heatmap.x, dtype=np.float64)
    y = np.asarray(heatmap.y, dtype=np.float64)
    assert x[40] == pytest.approx(0.0, abs=1e-9)
    assert y[40] == pytest.approx(0.0, abs=1e-9)
    assert x[0] == pytest.approx(-1.2) and x[-1] == pytest.approx(1.2)
    assert np.all(np.diff(y) > 0)
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.layout.yaxis.scaleratio == 1

    observer = _trace(fig, "Observer")
    assert list(observer.x) == [0.0] and list(observer.y) == [0.0]
    hover = observer.hovertext[0]
    assert "36.5" in hover and "30.5" in hover
    assert "15.0 m" in hover

    title = fig.layout.title.text
    assert "visible" in title.lower() and "clearance" not in title.lower()
    assert "geometric" in title.lower()
    assert "1.2 km" in title
    assert "stride" not in title.lower()

    # Axes follow the grid extent (81 cells x 30 m = +/-1.215 km) plus a margin.
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        lo, hi = axis.range
        assert axis.autorange is False
        assert -1.215 - 0.1 < lo < -1.215
        assert 1.215 < hi < 1.215 + 0.1
    assert fig.layout.legend.y < 0
    assert fig.layout.legend.yanchor == "top"


def test_plot_clearance_layer_clipped_symmetric_scale_breaks_at_zero(tmp_path):
    result = _ridge_viewshed(tmp_path, frequency_mhz=5800.0)
    clearance_before = result.clearance_m.copy()

    fig = result.plot(layer="clearance")
    heatmap = _trace(fig, "Viewshed")
    z = np.asarray(heatmap.z, dtype=np.float64)
    expected = result.clearance_m.astype(np.float64)[::-1]
    np.testing.assert_array_equal(np.isnan(z), np.isnan(expected))
    np.testing.assert_allclose(z[~np.isnan(z)], expected[~np.isnan(expected)])
    assert np.isnan(z).any()
    assert (z[~np.isnan(z)] < 0).any() and (z[~np.isnan(z)] > 0).any()

    finite_abs = np.abs(result.clearance_m[np.isfinite(result.clearance_m)])
    limit = float(np.percentile(finite_abs, 95))
    assert heatmap.zmin == pytest.approx(-limit)
    assert heatmap.zmax == pytest.approx(limit)
    assert float(finite_abs.max()) > limit
    assert "clipped" in heatmap.colorbar.title.text
    at_zero = [c[1] for c in heatmap.colorscale if c[0] == 0.5]
    assert len(at_zero) == 2 and at_zero[0] != at_zero[1]
    np.testing.assert_array_equal(result.clearance_m, clearance_before)

    title = fig.layout.title.text
    assert "clearance" in title.lower() and "visible" not in title.lower()
    assert "Fresnel" in title and "5800 MHz" in title
    assert "1.2 km" in title


def test_plot_clearance_scale_not_marked_clipped_when_range_fits(tmp_path):
    result = _ridge_viewshed(tmp_path)
    clearance = np.where(np.isfinite(result.clearance_m), 5.0, np.nan).astype(
        np.float32
    )
    flat = ViewshedResult(
        visible=result.visible,
        clearance_m=clearance,
        transform=result.transform,
        crs=result.crs,
        bounds=result.bounds,
        metadata=result.metadata,
    )
    heatmap = _trace(flat.plot(layer="clearance"), "Viewshed")
    assert (heatmap.zmin, heatmap.zmax) == (pytest.approx(-5.0), pytest.approx(5.0))
    assert "clipped" not in heatmap.colorbar.title.text


def test_plot_targets_follow_sample_points(tmp_path, monkeypatch):
    result = _ridge_viewshed(tmp_path)
    to_wgs = Transformer.from_crs(result.crs, CRS.from_epsg(4326), always_xy=True)
    points = []
    for x_m in (-600.0, 660.0, 5000.0):
        t_lon, t_lat = to_wgs.transform(x_m, 0.0)
        points.append(Point(t_lon, t_lat))
    clinics = gpd.GeoDataFrame(
        {"clinic_id": ["clinic_west", "clinic_east", "clinic_far"]},
        geometry=points,
        crs="EPSG:4326",
    )

    calls = []
    original = ViewshedResult.sample_points

    def spy(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        calls.append(out)
        return out

    monkeypatch.setattr(ViewshedResult, "sample_points", spy)
    fig = result.plot(targets=clinics)
    assert len(calls) == 1
    sampled = calls[0]
    assert list(sampled["visible"]) == [True, False, False]
    assert list(sampled["in_bounds"]) == [True, True, False]

    visible = _trace(fig, "Targets: visible")
    obstructed = _trace(fig, "Targets: obstructed")
    # clinic_far is 5 km east, beyond the +/-1.2 km axes: counted, not drawn.
    outside = _trace(fig, "Targets: outside viewshed (1 not shown)")
    assert [v for v in outside.x if v is not None] == []

    assert list(visible.x) == pytest.approx([-0.6], abs=1e-6)
    assert list(obstructed.x) == pytest.approx([0.66], abs=1e-6)
    assert f"{sampled.loc[0, 'clearance_m']:.2f} m" in visible.hovertext[0]
    assert f"{sampled.loc[1, 'clearance_m']:.2f} m" in obstructed.hovertext[0]
    assert fig.layout.xaxis.range[1] < 1.5

    heatmap_colors = {c[1].lower() for c in _trace(fig, "Viewshed").colorscale}
    groups = (visible, obstructed, outside)
    fills = [t.marker.color.lower() for t in groups]
    symbols = [t.marker.symbol for t in groups]
    assert len(set(fills)) == 3 and len(set(symbols)) == 3
    assert not set(fills) & heatmap_colors
    for t in groups:
        assert t.marker.line.width >= 2
        assert t.marker.line.color.lower() not in heatmap_colors

    # Plain DataFrame targets with custom column names go through the same path.
    clinics_df = pd.DataFrame(
        {
            "y": [p.y for p in points[:2]],
            "x": [p.x for p in points[:2]],
        }
    )
    fig_df = result.plot(targets=clinics_df, lat_col="y", lon_col="x")
    assert len(calls) == 2
    assert list(_trace(fig_df, "Targets: visible").x) == pytest.approx([-0.6], abs=1e-6)
    assert not [t for t in fig_df.data if t.name.startswith("Targets: outside")]


def test_plot_unevaluated_target_inside_grid_is_grey(tmp_path):
    result = _ridge_viewshed(tmp_path)
    to_wgs = Transformer.from_crs(result.crs, CRS.from_epsg(4326), always_xy=True)
    # (1.1, 1.1) km is inside the +/-1.215 km grid but 1.56 km from the tower,
    # beyond radius_km=1.2, so its clearance is NaN.
    c_lon, c_lat = to_wgs.transform(1100.0, 1100.0)
    clinics = pd.DataFrame({"latitude": [c_lat], "longitude": [c_lon]})
    sampled = result.sample_points(clinics)
    assert bool(sampled.loc[0, "in_bounds"]) is True
    assert math.isnan(float(sampled.loc[0, "clearance_m"]))

    fig = result.plot(targets=clinics)
    outside = _trace(fig, "Targets: outside viewshed")
    assert list(outside.x) == pytest.approx([1.1], abs=1e-6)
    assert list(outside.y) == pytest.approx([1.1], abs=1e-6)
    assert "not evaluated" in outside.hovertext[0]
    assert "out of bounds" not in outside.hovertext[0]
    rgb = [int(outside.marker.color[i : i + 2], 16) for i in (1, 3, 5)]
    assert max(rgb) - min(rgb) <= 8, "neutral marker should be grey"
    assert not [t for t in fig.data if t.name in ("Targets: visible", "Targets: obstructed")]


def test_plot_decimates_for_display_only(tmp_path):
    result = _ridge_viewshed(tmp_path)
    visible_before = result.visible.copy()
    clearance_before = result.clearance_m.copy()
    visible_id = id(result.visible)
    clearance_id = id(result.clearance_m)
    assert result.visible.size == 81 * 81

    for layer in ("visible", "clearance"):
        fig = result.plot(layer=layer, max_pixels=1_000)
        z = np.asarray(_trace(fig, "Viewshed").z, dtype=np.float64)
        assert z.shape == (27, 27)
        assert z.size <= 1_000
        x = np.asarray(_trace(fig, "Viewshed").x, dtype=np.float64)
        assert x[1] - x[0] == pytest.approx(3 * 0.03)
        assert "stride 3" in fig.layout.title.text

    assert id(result.visible) == visible_id
    assert id(result.clearance_m) == clearance_id
    np.testing.assert_array_equal(result.visible, visible_before)
    np.testing.assert_array_equal(result.clearance_m, clearance_before)
    assert result.visible.shape == (81, 81)

    fig_exact = result.plot(max_pixels=81 * 81)
    assert np.asarray(_trace(fig_exact, "Viewshed").z).shape == (81, 81)
    assert "stride" not in fig_exact.layout.title.text.lower()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layer": "both"},
        {"layer": "elevation"},
        {"max_pixels": 0},
        {"max_pixels": -5},
        {"max_pixels": True},
        {"max_pixels": 10.5},
    ],
)
def test_plot_rejects_invalid_arguments(tmp_path, kwargs):
    result = _ridge_viewshed(tmp_path)
    with pytest.raises(ValueError):
        result.plot(**kwargs)

