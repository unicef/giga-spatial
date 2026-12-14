"""Offline tests for batch P2P link analysis (analyze_pairs and analyze_point_sets)."""

from __future__ import annotations

import io
from types import SimpleNamespace
import warnings
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.elevation.los_analyzer import LOSAnalyzer
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.rf import atmosphere as rf_atmosphere
from gigaspatial.processing.rf import (
    LinkBudgetAnalyzer,
    RadioConfig,
)

EXPECTED_BATCH_COLUMNS = [
    "origin_id",
    "target_id",
    "distance_km",
    "fspl_db",
    "diffraction_loss_db",
    "gas_loss_db",
    "rain_loss_001_db",
    "path_loss_db",
    "rx_power_dbm",
    "fade_margin_db",
    "p_multipath",
    "p_rain",
    "availability_pct",
    "status",
    "is_visual_los",
    "passes_median_clearance",
    "passes_worst_case_clearance",
    "margin_median_m",
    "margin_worst_case_m",
    "geometry",
]


def _create_synthetic_srtm3_zip(
    tile_stem: str = "N36E030",
    elevation_matrix: np.ndarray | None = None,
) -> bytes:
    """Create in-memory bytes for a synthetic 1201x1201 SRTM-3 tile."""
    if elevation_matrix is None:
        matrix = np.full((1201, 1201), 100, dtype=">i2")
    else:
        matrix = np.asarray(elevation_matrix, dtype=">i2")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{tile_stem}.hgt", matrix.tobytes())
    return buf.getvalue()


def _make_5800mhz_radio(**overrides) -> RadioConfig:
    defaults = dict(
        frequency_mhz=5800.0,
        tx_power_dbm=20.0,
        tx_gain_dbi=24.0,
        rx_gain_dbi=24.0,
        tx_loss_db=1.5,
        rx_loss_db=1.5,
        rx_sensitivity_dbm=-82.0,
        polarization="V",
    )
    defaults.update(overrides)
    return RadioConfig(**defaults)


def _make_ridge_srtm_manager(tmp_path) -> SRTMManager:
    """SRTM-3 tile N36E030: 100 m flat ground with a 450 m ridge at lat 36.4..36.6, lon ~30.05."""
    store = LocalDataStore(base_path=tmp_path)
    elev = np.full((1201, 1201), 100, dtype=">i2")
    # Row 0 is lat 37.0, row 1200 is lat 36.0; col 0 is lon 30.0, col 1200 is lon 31.0.
    elev[480:721, 55:66] = 450
    (tmp_path / "N36E030.hgt.zip").write_bytes(
        _create_synthetic_srtm3_zip("N36E030", elev)
    )
    return SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)


def _make_hill_srtm_manager(tmp_path) -> SRTMManager:
    """SRTM-3 tile N36E030: 100 m flat ground with a 25 m hill (125 m) along lon ~30.05."""
    store = LocalDataStore(base_path=tmp_path)
    elev = np.full((1201, 1201), 100, dtype=">i2")
    elev[:, 58:63] = 125
    (tmp_path / "N36E030.hgt.zip").write_bytes(
        _create_synthetic_srtm3_zip("N36E030", elev)
    )
    return SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)


class TestAnalyzePairsCore:
    def test_analyze_pairs_returns_wgs84_geodataframe_reuses_cache_and_uses_nan_for_skipped(
        self, tmp_path
    ):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio()

        pairs = pd.DataFrame(
            {
                "origin_id": ["school_flat", "school_ridge"],
                "target_id": ["tower_flat", "tower_ridge"],
                "origin_lat": [36.10, 36.50],
                "origin_lon": [30.01, 30.01],
                "target_lat": [36.10, 36.50],
                "target_lon": [30.10, 30.10],
            }
        )

        gdf = analyzer.analyze_pairs(
            pairs,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=60,
        )

        assert isinstance(gdf, gpd.GeoDataFrame)
        assert gdf.crs is not None
        assert gdf.crs.to_epsg() == 4326
        assert list(gdf.columns) == EXPECTED_BATCH_COLUMNS
        assert len(gdf) == 2

        # Geometry check: WGS84 LineStrings from (origin_lon, origin_lat) to (target_lon, target_lat)
        assert all(isinstance(geom, LineString) for geom in gdf.geometry)
        assert list(gdf.geometry.iloc[0].coords) == [(30.01, 36.10), (30.10, 36.10)]
        assert list(gdf.geometry.iloc[1].coords) == [(30.01, 36.50), (30.10, 36.50)]

        # Row 0: clear flat link
        row0 = gdf.iloc[0]
        assert row0["origin_id"] == "school_flat"
        assert row0["target_id"] == "tower_flat"
        assert row0["status"] == "clear"
        assert bool(row0["is_visual_los"]) is True
        assert bool(row0["passes_median_clearance"]) is True
        assert bool(row0["passes_worst_case_clearance"]) is True
        assert row0["margin_median_m"] > 0.0
        assert row0["margin_worst_case_m"] > 0.0
        assert row0["diffraction_loss_db"] == pytest.approx(0.0, abs=1e-6)

        # Row 1: ridge-obstructed blocked link
        row1 = gdf.iloc[1]
        assert row1["origin_id"] == "school_ridge"
        assert row1["target_id"] == "tower_ridge"
        assert row1["status"] == "blocked"
        assert bool(row1["is_visual_los"]) is False
        assert bool(row1["passes_worst_case_clearance"]) is False
        assert row1["diffraction_loss_db"] > 30.0
        assert row1["fade_margin_db"] < 0.0

        # Skipped atmospheric terms must be float64 NaN (never 0.0 or None)
        for col in ("gas_loss_db", "rain_loss_001_db", "p_rain"):
            assert gdf[col].dtype == np.float64
            assert gdf[col].isna().all()

        # Exact consistency with single-link analyze()
        single = analyzer.analyze(
            start_lat=36.10,
            start_lon=30.01,
            end_lat=36.10,
            end_lon=30.10,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=60,
        )
        assert row0["fspl_db"] == pytest.approx(single.fspl_db)
        assert row0["path_loss_db"] == pytest.approx(single.path_loss_db)
        assert row0["rx_power_dbm"] == pytest.approx(single.rx_power_dbm)
        assert row0["fade_margin_db"] == pytest.approx(single.fade_margin_db)
        assert row0["p_multipath"] == pytest.approx(single.p_multipath)
        assert row0["availability_pct"] == pytest.approx(single.availability_pct)

        # SRTM tile cache reused across all batch pairs (only 1 tile miss)
        cache_info = manager.get_cache_info()
        assert cache_info.currsize == 1
        assert cache_info.misses == 1
        assert cache_info.hits >= 2

    def test_analyze_pairs_supports_per_row_overrides_and_nan_fallback(self, tmp_path):
        manager = _make_hill_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        base_radio = _make_5800mhz_radio(tx_power_dbm=20.0, rx_sensitivity_dbm=-82.0)

        pairs = pd.DataFrame(
            {
                "origin_id": ["p_default", "p_tall_masts", "p_radio_override"],
                "target_id": ["t0", "t1", "t2"],
                "origin_lat": [36.20, 36.20, 36.20],
                "origin_lon": [30.01, 30.01, 30.01],
                "target_lat": [36.20, 36.20, 36.20],
                "target_lon": [30.10, 30.10, 30.10],
                "origin_height_m": [np.nan, 60.0, 60.0],
                "target_height_m": [np.nan, 60.0, 60.0],
                "frequency_mhz": [np.nan, np.nan, 2400.0],
                "tx_power_dbm": [np.nan, np.nan, 25.0],
                "rx_sensitivity_dbm": [np.nan, np.nan, -90.0],
            }
        )

        gdf = analyzer.analyze_pairs(
            pairs,
            radio=base_radio,
            tx_height_m=10.0,
            rx_height_m=10.0,
            num_points=60,
        )

        # Row 0 fell back to 10 m masts (obstructed by the 25 m hill)
        assert bool(gdf.iloc[0]["is_visual_los"]) is False
        assert gdf.iloc[0]["diffraction_loss_db"] > 0.0

        # Row 1 overrode heights to 60 m masts (clears the 25 m hill completely)
        assert bool(gdf.iloc[1]["is_visual_los"]) is True
        assert bool(gdf.iloc[1]["passes_worst_case_clearance"]) is True
        assert gdf.iloc[1]["status"] == "clear"
        assert gdf.iloc[1]["diffraction_loss_db"] == pytest.approx(0.0, abs=1e-6)

        # Row 2 overrode frequency (2400 MHz -> lower FSPL), tx_power (+5 dB), rx_sensitivity (-8 dB)
        # Verify exact agreement with a single-link call using overridden RadioConfig
        expected_row2 = analyzer.analyze(
            start_lat=36.20,
            start_lon=30.01,
            end_lat=36.20,
            end_lon=30.10,
            radio=_make_5800mhz_radio(
                frequency_mhz=2400.0,
                tx_power_dbm=25.0,
                rx_sensitivity_dbm=-90.0,
            ),
            tx_height_m=60.0,
            rx_height_m=60.0,
            num_points=60,
        )
        assert gdf.iloc[2]["fspl_db"] == pytest.approx(expected_row2.fspl_db)
        assert gdf.iloc[2]["rx_power_dbm"] == pytest.approx(expected_row2.rx_power_dbm)
        assert gdf.iloc[2]["fade_margin_db"] == pytest.approx(
            expected_row2.fade_margin_db
        )
        # Lower frequency + higher power + better sensitivity yields much larger margin than row 1
        assert gdf.iloc[2]["fade_margin_db"] > gdf.iloc[1]["fade_margin_db"] + 15.0

    def test_analyze_pairs_empty_table_returns_empty_geodataframe_with_full_schema(
        self, tmp_path
    ):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
        )
        empty_pairs = pd.DataFrame(
            columns=[
                "origin_id",
                "target_id",
                "origin_lat",
                "origin_lon",
                "target_lat",
                "target_lon",
            ]
        )

        gdf = analyzer.analyze_pairs(empty_pairs, radio=_make_5800mhz_radio())

        assert isinstance(gdf, gpd.GeoDataFrame)
        assert gdf.empty
        assert gdf.crs is not None
        assert gdf.crs.to_epsg() == 4326
        assert list(gdf.columns) == EXPECTED_BATCH_COLUMNS
        assert gdf["gas_loss_db"].dtype == np.float64
        assert gdf["rain_loss_001_db"].dtype == np.float64
        assert gdf["p_rain"].dtype == np.float64

    def test_analyze_pairs_validation_errors(self, tmp_path):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
        )
        radio = _make_5800mhz_radio()

        # Missing required columns (e.g., non-canonical tx_lat/rx_lat names)
        bad_cols = pd.DataFrame(
            {
                "origin_id": ["a"],
                "target_id": ["b"],
                "tx_lat": [36.1],
                "tx_lon": [30.1],
                "rx_lat": [36.2],
                "rx_lon": [30.2],
            }
        )
        with pytest.raises(ValueError, match="missing required columns"):
            analyzer.analyze_pairs(bad_cols, radio=radio)

        # Degenerate zero-length pair (origin == target)
        zero_len = pd.DataFrame(
            {
                "origin_id": ["same_1"],
                "target_id": ["same_2"],
                "origin_lat": [36.10],
                "origin_lon": [30.05],
                "target_lat": [36.10],
                "target_lon": [30.05],
            }
        )
        with pytest.raises(ValueError, match="zero-length"):
            analyzer.analyze_pairs(zero_len, radio=radio)

        # Out-of-range coordinate
        bad_coord = pd.DataFrame(
            {
                "origin_id": ["a"],
                "target_id": ["b"],
                "origin_lat": [95.0],
                "origin_lon": [30.05],
                "target_lat": [36.10],
                "target_lon": [30.10],
            }
        )
        with pytest.raises(ValueError, match="lat"):
            analyzer.analyze_pairs(bad_coord, radio=radio)

        # Invalid num_points
        valid_empty = pd.DataFrame(
            columns=[
                "origin_id",
                "target_id",
                "origin_lat",
                "origin_lon",
                "target_lat",
                "target_lon",
            ]
        )
        with pytest.raises(ValueError, match="num_points"):
            analyzer.analyze_pairs(valid_empty, radio=radio, num_points=1)

        # Boolean value in per-row radio override is rejected
        bool_override = pd.DataFrame(
            {
                "origin_id": ["a"],
                "target_id": ["b"],
                "origin_lat": [36.10],
                "origin_lon": [30.01],
                "target_lat": [36.10],
                "target_lon": [30.10],
                "tx_power_dbm": [True],
            }
        )
        with pytest.raises(ValueError, match="tx_power_dbm"):
            analyzer.analyze_pairs(bool_override, radio=radio)


class TestAnalyzePointSets:
    def test_analyze_point_sets_filters_by_max_distance_and_k_nearest(self, tmp_path):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio()

        origins = gpd.GeoDataFrame(
            {"school_id": ["S1", "S2"]},
            geometry=[Point(30.01, 36.10), Point(30.80, 36.80)],
            crs="EPSG:4326",
        )
        targets = gpd.GeoDataFrame(
            {"tower_id": ["T_near", "T_mid", "T_far"]},
            geometry=[
                Point(30.06, 36.10),  # ~4.5 km from S1
                Point(30.11, 36.10),  # ~9.0 km from S1
                Point(30.40, 36.10),  # ~35.0 km from S1
            ],
            crs="EPSG:4326",
        )

        # Within 12 km, k=None: S1 reaches T_near and T_mid; S2 reaches nothing
        res_dist = analyzer.analyze_point_sets(
            origins,
            targets,
            radio=radio,
            max_distance_km=12.0,
            k=None,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
            origin_id_column="school_id",
            target_id_column="tower_id",
        )
        assert isinstance(res_dist, gpd.GeoDataFrame)
        assert res_dist.crs is not None
        assert res_dist.crs.to_epsg() == 4326
        assert list(res_dist.columns) == EXPECTED_BATCH_COLUMNS
        assert list(zip(res_dist["origin_id"], res_dist["target_id"])) == [
            ("S1", "T_near"),
            ("S1", "T_mid"),
        ]
        assert (res_dist["distance_km"] <= 12.0).all()
        assert res_dist["distance_km"].iloc[0] < res_dist["distance_km"].iloc[1]

        # Within 50 km, k=1: S1 picks T_near, S2 still > 50 km from all targets
        res_k1 = analyzer.analyze_point_sets(
            origins,
            targets,
            radio=radio,
            max_distance_km=50.0,
            k=1,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
            origin_id_column="school_id",
            target_id_column="tower_id",
        )
        assert list(zip(res_k1["origin_id"], res_k1["target_id"])) == [
            ("S1", "T_near"),
        ]

        # Within 100 km, k=2: both S1 (T_near, T_mid) and S2 (T_far, T_mid) get 2 targets
        res_k2 = analyzer.analyze_point_sets(
            origins,
            targets,
            radio=radio,
            max_distance_km=100.0,
            k=2,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
            origin_id_column="school_id",
            target_id_column="tower_id",
        )
        assert len(res_k2) == 4
        assert list(res_k2[res_k2["origin_id"] == "S1"]["target_id"]) == [
            "T_near",
            "T_mid",
        ]
        assert list(res_k2[res_k2["origin_id"] == "S2"]["target_id"]) == [
            "T_far",
            "T_mid",
        ]

        # Tile cache reused across all point-set queries
        cache_info = manager.get_cache_info()
        assert cache_info.misses == 1
        assert cache_info.hits >= 6

    def test_analyze_point_sets_reprojects_projected_crs_to_wgs84(self, tmp_path):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio()

        origins_wgs84 = gpd.GeoDataFrame(
            index=pd.Index(["O1"], name="origin"),
            geometry=[Point(30.01, 36.10)],
            crs="EPSG:4326",
        )
        targets_wgs84 = gpd.GeoDataFrame(
            index=pd.Index(["T1"], name="target"),
            geometry=[Point(30.10, 36.10)],
            crs="EPSG:4326",
        )

        # UTM Zone 36N covers lon 30..36 E, northern hemisphere
        origins_utm = origins_wgs84.to_crs("EPSG:32636")
        targets_utm = targets_wgs84.to_crs("EPSG:32636")

        res_wgs84 = analyzer.analyze_point_sets(
            origins_wgs84,
            targets_wgs84,
            radio=radio,
            max_distance_km=20.0,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
        )
        res_utm = analyzer.analyze_point_sets(
            origins_utm,
            targets_utm,
            radio=radio,
            max_distance_km=20.0,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
        )

        assert res_utm.crs is not None
        assert res_utm.crs.to_epsg() == 4326
        assert len(res_utm) == 1
        assert res_utm.iloc[0]["origin_id"] == "O1"
        assert res_utm.iloc[0]["target_id"] == "T1"
        assert res_utm.iloc[0]["distance_km"] == pytest.approx(
            res_wgs84.iloc[0]["distance_km"], abs=1e-5
        )
        assert res_utm.iloc[0]["fspl_db"] == pytest.approx(
            res_wgs84.iloc[0]["fspl_db"], abs=1e-4
        )
        assert res_utm.iloc[0]["fade_margin_db"] == pytest.approx(
            res_wgs84.iloc[0]["fade_margin_db"], abs=1e-3
        )
        assert res_utm.iloc[0]["status"] == res_wgs84.iloc[0]["status"]
        coords = list(res_utm.geometry.iloc[0].coords)
        assert coords[0] == pytest.approx((30.01, 36.10), abs=1e-6)
        assert coords[1] == pytest.approx((30.10, 36.10), abs=1e-6)

    def test_analyze_point_sets_accepts_coordinate_dataframes_and_height_columns(
        self, tmp_path
    ):
        manager = _make_hill_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio()

        origins_df = pd.DataFrame(
            {"lat": [36.20], "lon": [30.01], "mast_m": [60.0]},
            index=["school_a"],
        )
        targets_df = pd.DataFrame(
            {"latitude": [36.20], "longitude": [30.10], "tower_m": [60.0]},
            index=["tower_b"],
        )

        gdf = analyzer.analyze_point_sets(
            origins_df,
            targets_df,
            radio=radio,
            max_distance_km=20.0,
            tx_height_m=10.0,
            rx_height_m=10.0,
            num_points=50,
            origin_height_column="mast_m",
            target_height_column="tower_m",
        )
        assert len(gdf) == 1
        assert gdf.iloc[0]["origin_id"] == "school_a"
        assert gdf.iloc[0]["target_id"] == "tower_b"
        assert gdf.iloc[0]["status"] == "clear"
        assert bool(gdf.iloc[0]["is_visual_los"]) is True

    def test_analyze_point_sets_empty_result_has_full_schema(self, tmp_path):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
        )
        radio = _make_5800mhz_radio()

        origins = gpd.GeoDataFrame(
            {"id": ["S1"]}, geometry=[Point(30.01, 36.10)], crs="EPSG:4326"
        )
        targets = gpd.GeoDataFrame(
            {"id": ["T1"]}, geometry=[Point(30.40, 36.10)], crs="EPSG:4326"
        )

        # No candidate pairs within 1 km
        empty_no_match = analyzer.analyze_point_sets(
            origins,
            targets,
            radio=radio,
            max_distance_km=1.0,
            origin_id_column="id",
            target_id_column="id",
        )
        assert isinstance(empty_no_match, gpd.GeoDataFrame)
        assert empty_no_match.empty
        assert empty_no_match.crs is not None
        assert empty_no_match.crs.to_epsg() == 4326
        assert list(empty_no_match.columns) == EXPECTED_BATCH_COLUMNS

        # Empty origins GeoDataFrame
        empty_origins = origins.iloc[0:0]
        empty_from_empty = analyzer.analyze_point_sets(
            empty_origins,
            targets,
            radio=radio,
            max_distance_km=50.0,
            origin_id_column="id",
            target_id_column="id",
        )
        assert empty_from_empty.empty
        assert list(empty_from_empty.columns) == EXPECTED_BATCH_COLUMNS

    def test_mountainous_link_exceeding_smooth_earth_agl_horizon_is_not_dropped(
        self, tmp_path
    ):
        """A ridge-to-valley link beyond smooth-Earth AGL horizon must still be evaluated and clear."""
        store = LocalDataStore(base_path=tmp_path)
        # SRTM-3 tile N36E030: 100 m flat valley, plus a 1200 m mountain crest at (36.50, 30.05)
        # Row 0 = lat 37.0, row 1200 = lat 36.0 -> lat 36.50 is row 600
        # Col 0 = lon 30.0, col 1200 = lon 31.0 -> lon 30.05 is col 60
        elev = np.full((1201, 1201), 100, dtype=">i2")
        elev[595:606, 58:62] = 1200
        (tmp_path / "N36E030.hgt.zip").write_bytes(
            _create_synthetic_srtm3_zip("N36E030", elev)
        )
        manager = SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        # Long-range microwave link that closes easily at ~36 km in free space
        radio = RadioConfig(
            frequency_mhz=5800.0,
            tx_power_dbm=27.0,
            tx_gain_dbi=30.0,
            rx_gain_dbi=30.0,
            rx_sensitivity_dbm=-85.0,
        )

        # Two 10 m masts have a smooth-Earth AGL radio horizon of ~26.07 km at k=4/3
        smooth_agl_horizon_km = LOSAnalyzer.calculate_radio_horizon_km(
            tx_height_m=10.0, rx_height_m=10.0, k_factor=4.0 / 3.0
        )
        assert smooth_agl_horizon_km < 27.0

        # Peak origin at (36.50, 30.05) [1200 m] -> valley target at (36.50, 30.45) [100 m] (~35.8 km)
        origins = gpd.GeoDataFrame(
            {"id": ["mountain_tower"]},
            geometry=[Point(30.05, 36.50)],
            crs="EPSG:4326",
        )
        targets = gpd.GeoDataFrame(
            {"id": ["valley_school"]},
            geometry=[Point(30.45, 36.50)],
            crs="EPSG:4326",
        )

        gdf = analyzer.analyze_point_sets(
            origins,
            targets,
            radio=radio,
            max_distance_km=50.0,
            tx_height_m=10.0,
            rx_height_m=10.0,
            num_points=80,
            origin_id_column="id",
            target_id_column="id",
        )

        assert len(gdf) == 1
        row = gdf.iloc[0]
        assert row["distance_km"] > smooth_agl_horizon_km + 5.0
        assert row["distance_km"] <= 50.0
        assert bool(row["is_visual_los"]) is True
        assert bool(row["passes_worst_case_clearance"]) is True
        assert row["status"] == "clear"
        assert row["fade_margin_db"] >= analyzer.config.min_fade_margin_db

    def test_batch_active_vs_skipped_atmospheric_terms_and_high_freq_warning(
        self, tmp_path, monkeypatch
    ):
        manager = _make_ridge_srtm_manager(tmp_path)
        pairs = pd.DataFrame(
            {
                "origin_id": ["s1"],
                "target_id": ["t1"],
                "origin_lat": [36.10],
                "origin_lon": [30.01],
                "target_lat": [36.10],
                "target_lon": [30.10],
            }
        )

        # Case 1: active explicit rain_rate_mm_hr + skipped gas (itur absent) at 15 GHz
        monkeypatch.setattr(rf_atmosphere, "_get_itur_model", lambda _: None)
        analyzer_rain_only = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=None,
            include_rain=True,
            rain_rate_mm_hr=30.0,
            geoclimatic_factor=1e-4,
        )
        radio_15ghz = _make_5800mhz_radio(frequency_mhz=15000.0)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gdf_rain = analyzer_rain_only.analyze_pairs(
                pairs,
                radio=radio_15ghz,
                tx_height_m=30.0,
                rx_height_m=30.0,
                num_points=40,
            )

        assert any(issubclass(w.category, UserWarning) for w in caught)
        assert gdf_rain["gas_loss_db"].dtype == np.float64
        assert np.isnan(gdf_rain.iloc[0]["gas_loss_db"])
        assert np.isfinite(gdf_rain.iloc[0]["rain_loss_001_db"])
        assert gdf_rain.iloc[0]["rain_loss_001_db"] > 0.0
        assert np.isfinite(gdf_rain.iloc[0]["p_rain"])
        assert 0.0 <= gdf_rain.iloc[0]["p_rain"] <= 1.0

        # Case 2: active mocked itur gas + skipped rain
        fake_itu676 = SimpleNamespace(
            gaseous_attenuation_terrestrial_path=lambda d, f, el, rho, p, t, mode: 0.42
        )

        def _fake_import(name: str):
            if name == "itu676":
                return fake_itu676
            return None

        monkeypatch.setattr(rf_atmosphere, "_get_itur_model", _fake_import)
        analyzer_gas_only = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=True,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        gdf_gas = analyzer_gas_only.analyze_pairs(
            pairs,
            radio=_make_5800mhz_radio(),
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=40,
        )
        assert gdf_gas.iloc[0]["gas_loss_db"] == pytest.approx(0.42)
        assert np.isnan(gdf_gas.iloc[0]["rain_loss_001_db"])
        assert np.isnan(gdf_gas.iloc[0]["p_rain"])

    def test_analyze_point_sets_validation_errors(self, tmp_path):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path, include_gas=False, include_rain=False
        )
        radio = _make_5800mhz_radio()
        origins = gpd.GeoDataFrame(
            {"id": ["S1"]}, geometry=[Point(30.01, 36.10)], crs="EPSG:4326"
        )
        targets = gpd.GeoDataFrame(
            {"id": ["T1"]}, geometry=[Point(30.10, 36.10)], crs="EPSG:4326"
        )

        with pytest.raises(ValueError, match="max_distance_km"):
            analyzer.analyze_point_sets(origins, targets, radio, max_distance_km=0.0)

        with pytest.raises(ValueError, match="k must be"):
            analyzer.analyze_point_sets(origins, targets, radio, k=0)

        with pytest.raises(ValueError, match="k must be"):
            analyzer.analyze_point_sets(origins, targets, radio, k=True)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="ID column"):
            analyzer.analyze_point_sets(
                origins, targets, radio, origin_id_column="missing_col"
            )

        with pytest.raises(ValueError, match="height column"):
            analyzer.analyze_point_sets(
                origins, targets, radio, target_height_column="missing_h"
            )

        poly_gdf = gpd.GeoDataFrame(
            {"id": ["P1"]},
            geometry=[Polygon([(30.0, 36.0), (30.1, 36.0), (30.1, 36.1), (30.0, 36.0)])],
            crs="EPSG:4326",
        )
        with pytest.raises(ValueError, match="Point geometries"):
            analyzer.analyze_point_sets(poly_gdf, targets, radio)

        # Coincident origin and target in point sets triggers degenerate zero-length ValueError
        with pytest.raises(ValueError, match="zero-length"):
            analyzer.analyze_point_sets(origins, origins, radio, max_distance_km=10.0)


class TestLinkBudgetBridgeFilter:
    def test_as_bridge_filter_filters_clear_marginal_and_blocked_reusing_analyze_pairs(
        self, tmp_path, monkeypatch
    ):
        store = LocalDataStore(base_path=tmp_path)
        elev = np.full((1201, 1201), 100, dtype=">i2")
        # Row 0 is lat 37.0, row 1200 is lat 36.0; col 0 is lon 30.0, col 1200 is lon 31.0.
        # lat 36.30 -> row 840: 15 m hill (115 m) along lon ~30.05 -> marginal (NLOS/grazing, positive margin)
        elev[800:881, 58:63] = 115
        # lat 36.50 -> row 600: 350 m ridge (450 m) along lon ~30.05 -> blocked (negative margin)
        elev[540:661, 55:66] = 450
        (tmp_path / "N36E030.hgt.zip").write_bytes(
            _create_synthetic_srtm3_zip("N36E030", elev)
        )
        manager = SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio()

        candidates = pd.DataFrame(
            {
                "u": ["w_clear", "w_marginal", "w_blocked"],
                "v": ["e_clear", "e_marginal", "e_blocked"],
                "start_lat": [36.10, 36.30, 36.50],
                "start_lon": [30.01, 30.01, 30.01],
                "end_lat": [36.10, 36.30, 36.50],
                "end_lon": [30.10, 30.10, 30.10],
                "length": [8100.0, 8100.0, 8100.0],
            }
        )

        # Spy on analyze_pairs to confirm reuse without altering behavior.
        analyze_pairs_calls = []
        orig_analyze_pairs = analyzer.analyze_pairs

        def _spy_analyze_pairs(*args, **kwargs):
            analyze_pairs_calls.append((args, kwargs))
            return orig_analyze_pairs(*args, **kwargs)

        monkeypatch.setattr(analyzer, "analyze_pairs", _spy_analyze_pairs)

        strict_filter = analyzer.as_bridge_filter(
            radio=radio,
            tx_height_m=15.0,
            rx_height_m=15.0,
            allow_marginal=False,
            num_points=60,
        )
        permissive_filter = analyzer.as_bridge_filter(
            radio=radio,
            tx_height_m=15.0,
            rx_height_m=15.0,
            allow_marginal=True,
            num_points=60,
        )

        strict_mask = strict_filter(candidates)
        permissive_mask = permissive_filter(candidates)

        assert len(analyze_pairs_calls) == 2
        assert isinstance(strict_mask, np.ndarray)
        assert strict_mask.ndim == 1 and strict_mask.dtype == np.bool_
        assert strict_mask.tolist() == [True, False, False]

        assert isinstance(permissive_mask, np.ndarray)
        assert permissive_mask.ndim == 1 and permissive_mask.dtype == np.bool_
        assert permissive_mask.tolist() == [True, True, False]

        # Empty candidates return empty boolean ndarray without failing.
        empty_mask = strict_filter(candidates.iloc[:0])
        assert isinstance(empty_mask, np.ndarray)
        assert empty_mask.dtype == np.bool_
        assert len(empty_mask) == 0

    def test_as_bridge_filter_validates_arguments_and_dataframe(self, tmp_path):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path, include_gas=False, include_rain=False
        )
        radio = _make_5800mhz_radio()

        with pytest.raises(TypeError, match="RadioConfig"):
            analyzer.as_bridge_filter(radio={"frequency_mhz": 5800.0})  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.as_bridge_filter(radio=radio, tx_height_m=-1.0)
        with pytest.raises(ValueError, match="rx_height_m"):
            analyzer.as_bridge_filter(radio=radio, rx_height_m=-1.0)
        with pytest.raises(TypeError, match="allow_marginal"):
            analyzer.as_bridge_filter(radio=radio, allow_marginal="yes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_points"):
            analyzer.as_bridge_filter(radio=radio, num_points=1)

        fn = analyzer.as_bridge_filter(radio=radio)
        with pytest.raises(TypeError, match="DataFrame"):
            fn([{"start_lat": 36.1}])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="missing required columns"):
            fn(pd.DataFrame({"start_lat": [36.1], "start_lon": [30.1]}))


class TestP1812BatchAndOnError:
    def test_p1812_end_to_end_pairs_point_sets_and_bridge_filter(self, tmp_path):
        store = LocalDataStore(base_path=tmp_path)
        elev = np.full((1201, 1201), 100, dtype=">i2")
        # lat 36.30 -> row 840: 15 m hill (115 m) along lon ~30.05
        elev[800:881, 58:63] = 115
        # lat 36.50 -> row 600: 350 m ridge (450 m) along lon ~30.05
        elev[540:661, 55:66] = 450
        (tmp_path / "N36E030.hgt.zip").write_bytes(
            _create_synthetic_srtm3_zip("N36E030", elev)
        )
        manager = SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio(frequency_mhz=900.0, tx_power_dbm=20.0)

        # 1. analyze_pairs under default on_error="raise" preserves schema & 3 statuses
        pairs = pd.DataFrame(
            {
                "origin_id": ["tower_clear", "tower_marginal", "tower_blocked"],
                "target_id": ["clinic_clear", "clinic_marginal", "clinic_blocked"],
                "origin_lat": [36.10, 36.30, 36.50],
                "origin_lon": [30.01, 30.01, 30.01],
                "target_lat": [36.10, 36.30, 36.50],
                "target_lon": [30.10, 30.10, 30.10],
            }
        )
        gdf_pairs = analyzer.analyze_pairs(
            pairs,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=25.0,
            num_points=60,
        )
        assert list(gdf_pairs.columns) == EXPECTED_BATCH_COLUMNS
        assert "error" not in gdf_pairs.columns
        assert set(gdf_pairs["status"]).issubset({"clear", "marginal", "blocked"})
        assert gdf_pairs.iloc[0]["status"] == "clear"
        assert gdf_pairs.iloc[2]["status"] in ("marginal", "blocked")

        # 2. analyze_point_sets with synthetic towers and clinics
        towers = gpd.GeoDataFrame(
            {"tower_id": ["T1"]},
            geometry=[Point(30.01, 36.10)],
            crs="EPSG:4326",
        )
        clinics = gpd.GeoDataFrame(
            {"clinic_id": ["C1", "C2"]},
            geometry=[Point(30.06, 36.10), Point(30.10, 36.10)],
            crs="EPSG:4326",
        )
        gdf_pts = analyzer.analyze_point_sets(
            towers,
            clinics,
            radio=radio,
            max_distance_km=15.0,
            tx_height_m=30.0,
            rx_height_m=25.0,
            num_points=60,
            origin_id_column="tower_id",
            target_id_column="clinic_id",
        )
        assert list(gdf_pts.columns) == EXPECTED_BATCH_COLUMNS
        assert len(gdf_pts) == 2
        assert (gdf_pts["status"] == "clear").all()

        # 3. as_bridge_filter under propagation_model="p1812"
        radio_5800 = _make_5800mhz_radio(frequency_mhz=5800.0)
        candidates = pd.DataFrame(
            {
                "u": ["tower_clear", "tower_blocked"],
                "v": ["clinic_clear", "clinic_blocked"],
                "start_lat": [36.10, 36.50],
                "start_lon": [30.01, 30.01],
                "end_lat": [36.10, 36.50],
                "end_lon": [30.10, 30.10],
                "length": [8100.0, 8100.0],
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bridge_fn = analyzer.as_bridge_filter(
                radio=radio_5800,
                tx_height_m=20.0,
                rx_height_m=15.0,
                allow_marginal=False,
                num_points=60,
            )
            mask = bridge_fn(candidates)
        assert mask.dtype == np.bool_
        assert mask.tolist() == [True, False]
        # Exactly one missing-clutter warning per evaluated link
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 2

    def test_analyze_pairs_on_error_row_records_per_profile_errors_and_keeps_upfront_validation(
        self, tmp_path
    ):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio(frequency_mhz=900.0)

        # Row 0 valid, Row 1 invalid per-row height (< 1 m for P.1812),
        # Row 2 invalid per-row frequency (> 6000 MHz for P.1812)
        pairs = pd.DataFrame(
            {
                "origin_id": ["tower_ok", "tower_low_h", "tower_hi_freq"],
                "target_id": ["clinic_ok", "clinic_low_h", "clinic_hi_freq"],
                "origin_lat": [36.10, 36.10, 36.10],
                "origin_lon": [30.01, 30.01, 30.01],
                "target_lat": [36.10, 36.10, 36.10],
                "target_lon": [30.10, 30.10, 30.10],
                "origin_height_m": [30.0, 0.5, 30.0],
                "frequency_mhz": [900.0, 900.0, 18000.0],
            }
        )

        # Default on_error="raise" aborts with ValueError
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.analyze_pairs(
                pairs, radio=radio, tx_height_m=30.0, rx_height_m=25.0, num_points=60
            )

        # Opt-in on_error="row" converts per-profile ValueErrors into error rows
        gdf = analyzer.analyze_pairs(
            pairs,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=25.0,
            num_points=60,
            on_error="row",
        )
        assert len(gdf) == 3
        assert "error" in gdf.columns
        assert list(gdf.columns) == EXPECTED_BATCH_COLUMNS[:-1] + ["error", "geometry"]

        # Row 0 succeeded
        assert gdf.iloc[0]["status"] == "clear"
        assert pd.isna(gdf.iloc[0]["error"])
        assert np.isfinite(gdf.iloc[0]["path_loss_db"])
        assert bool(gdf.iloc[0]["is_visual_los"]) is True

        # Rows 1 & 2 are error rows with numeric metrics NaN and error messages recorded
        numeric_cols = [
            "distance_km",
            "fspl_db",
            "diffraction_loss_db",
            "gas_loss_db",
            "rain_loss_001_db",
            "path_loss_db",
            "rx_power_dbm",
            "fade_margin_db",
            "p_multipath",
            "p_rain",
            "availability_pct",
            "margin_median_m",
            "margin_worst_case_m",
        ]
        for bad_idx, expected_substr in ((1, "tx_height_m"), (2, "frequency_mhz")):
            row = gdf.iloc[bad_idx]
            assert row["status"] == "error"
            assert isinstance(row["error"], str) and expected_substr in row["error"]
            for col in numeric_cols:
                assert np.isnan(row[col]), f"Expected NaN for {col} on error row"
            assert pd.isna(row["is_visual_los"])
            assert pd.isna(row["passes_median_clearance"])
            assert pd.isna(row["passes_worst_case_clearance"])
            assert isinstance(row.geometry, LineString)

        # Upfront table/schema validation still raises ValueError under on_error="row"
        bad_cols = pd.DataFrame({"origin_id": ["a"], "target_id": ["b"]})
        with pytest.raises(ValueError, match="missing required columns"):
            analyzer.analyze_pairs(bad_cols, radio=radio, on_error="row")

        bad_coord = pd.DataFrame(
            {
                "origin_id": ["a"],
                "target_id": ["b"],
                "origin_lat": [95.0],
                "origin_lon": [30.01],
                "target_lat": [36.10],
                "target_lon": [30.10],
            }
        )
        with pytest.raises(ValueError, match="lat"):
            analyzer.analyze_pairs(bad_coord, radio=radio, on_error="row")

        # Invalid on_error value raises ValueError
        with pytest.raises(ValueError, match="on_error"):
            analyzer.analyze_pairs(
                pairs.iloc[:0], radio=radio, on_error="ignore"  # type: ignore[arg-type]
            )

        # Empty table under on_error="row" preserves error column in schema
        empty_row = analyzer.analyze_pairs(
            pairs.iloc[:0], radio=radio, on_error="row"
        )
        assert empty_row.empty
        assert list(empty_row.columns) == EXPECTED_BATCH_COLUMNS[:-1] + [
            "error",
            "geometry",
        ]

    def test_analyze_point_sets_on_error_row_handles_per_profile_errors(
        self, tmp_path, monkeypatch
    ):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio(frequency_mhz=900.0)

        # Inject a per-profile extraction ValueError for one specific target coordinate
        orig_get_profile = manager.get_elevation_profile

        def _failing_profile(*args, **kwargs):
            if abs(kwargs.get("end_lon", 0.0) - 30.10) < 1e-6:
                raise ValueError("SRTM void gap exceeds max_void_gap")
            return orig_get_profile(*args, **kwargs)

        monkeypatch.setattr(manager, "get_elevation_profile", _failing_profile)

        towers = gpd.GeoDataFrame(
            {"tower_id": ["T1"]},
            geometry=[Point(30.01, 36.10)],
            crs="EPSG:4326",
        )
        clinics = gpd.GeoDataFrame(
            {"clinic_id": ["C_ok", "C_void"]},
            geometry=[Point(30.06, 36.10), Point(30.10, 36.10)],
            crs="EPSG:4326",
        )

        # Default on_error="raise" aborts
        with pytest.raises(ValueError, match="SRTM void gap"):
            analyzer.analyze_point_sets(
                towers,
                clinics,
                radio=radio,
                max_distance_km=15.0,
                tx_height_m=20.0,
                rx_height_m=15.0,
                num_points=60,
                origin_id_column="tower_id",
                target_id_column="clinic_id",
            )

        # on_error="row" yields 1 clear row and 1 error row
        gdf = analyzer.analyze_point_sets(
            towers,
            clinics,
            radio=radio,
            max_distance_km=15.0,
            tx_height_m=20.0,
            rx_height_m=15.0,
            num_points=60,
            origin_id_column="tower_id",
            target_id_column="clinic_id",
            on_error="row",
        )
        assert len(gdf) == 2
        assert list(gdf["target_id"]) == ["C_ok", "C_void"]
        assert gdf.iloc[0]["status"] == "clear"
        assert pd.isna(gdf.iloc[0]["error"])
        assert gdf.iloc[1]["status"] == "error"
        assert "SRTM void gap" in gdf.iloc[1]["error"]
        assert np.isnan(gdf.iloc[1]["path_loss_db"])

    def test_as_bridge_filter_raises_if_any_error_rows_exist(
        self, tmp_path, monkeypatch
    ):
        manager = _make_ridge_srtm_manager(tmp_path)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        radio = _make_5800mhz_radio(frequency_mhz=900.0)

        # Upfront P.1812 domain validation when constructing bridge filter
        with pytest.raises(ValueError, match="frequency_mhz"):
            analyzer.as_bridge_filter(
                radio=_make_5800mhz_radio(frequency_mhz=18000.0),
                tx_height_m=20.0,
                rx_height_m=15.0,
            )
        with pytest.raises(ValueError, match="polarization"):
            analyzer.as_bridge_filter(
                radio=_make_5800mhz_radio(frequency_mhz=900.0, polarization="C"),
                tx_height_m=20.0,
                rx_height_m=15.0,
            )
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.as_bridge_filter(
                radio=radio, tx_height_m=0.5, rx_height_m=15.0
            )

        candidates = pd.DataFrame(
            {
                "u": ["T1", "T2"],
                "v": ["C1", "C2"],
                "start_lat": [36.10, 36.10],
                "start_lon": [30.01, 30.01],
                "end_lat": [36.10, 36.10],
                "end_lon": [30.06, 30.10],
                "length": [4500.0, 8100.0],
            }
        )

        # Even if analyze_pairs returns error rows (e.g., via on_error="row"),
        # as_bridge_filter must raise ValueError rather than silently returning False.
        orig_analyze_pairs = analyzer.analyze_pairs

        def _pairs_with_error_row(pairs_df, **kwargs):
            # Force one link to error under on_error="row"
            patched = pairs_df.copy()
            patched["origin_height_m"] = [20.0, 0.5]
            return orig_analyze_pairs(patched, **{**kwargs, "on_error": "row"})

        monkeypatch.setattr(analyzer, "analyze_pairs", _pairs_with_error_row)
        bridge_fn = analyzer.as_bridge_filter(
            radio=radio, tx_height_m=20.0, rx_height_m=15.0, num_points=60
        )
        with pytest.raises(ValueError, match="tx_height_m"):
            bridge_fn(candidates)



