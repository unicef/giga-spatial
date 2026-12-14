"""Offline tests for PathProfileBuilder, custom clutter sources, and P.1812 wiring."""

from __future__ import annotations

import io
from pathlib import Path
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.rf import (
    CallableClutterSource,
    ClutterSample,
    ClutterSource,
    LinkBudgetAnalyzer,
    PathProfileBuilder,
    RadioConfig,
    RasterClutterSource,
)
from gigaspatial.processing.tif_processor import TifProcessor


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


def _make_srtm_manager(
    tmp_path: Path, elevation_matrix: np.ndarray | None = None
) -> SRTMManager:
    store = LocalDataStore(base_path=tmp_path)
    (tmp_path / "N36E030.hgt.zip").write_bytes(
        _create_synthetic_srtm3_zip("N36E030", elevation_matrix)
    )
    return SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)


def _write_geotiff(
    path: Path,
    array: np.ndarray,
    *,
    bounds: tuple[float, float, float, float] = (30.0, 36.0, 30.2, 36.2),
    crs: str = "EPSG:4326",
    nodata: float | int | None = None,
) -> Path:
    arr = np.asarray(array)
    height, width = arr.shape
    transform = from_bounds(*bounds, width=width, height=height)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=arr.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
    return path


class TestPathProfileBuilderAndClutterSources:
    def test_default_30m_spacing_without_clutter_preserves_srtm_and_metadata(
        self, tmp_path
    ):
        # Gentle east-west ramp so elevation is easy to check untouched.
        cols = np.arange(1201, dtype=np.int16)
        elev = np.broadcast_to(100 + cols, (1201, 1201)).astype(">i2").copy()
        manager = _make_srtm_manager(tmp_path, elev)

        builder = PathProfileBuilder(manager)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            profile = builder.build(36.10, 30.01, 36.10, 30.06)

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == []

        assert list(profile.columns) == [
            "distance_km",
            "latitude",
            "longitude",
            "elevation",
        ]
        total_km = float(profile["distance_km"].iloc[-1])
        expected_n = max(5, int(round(total_km * 1000.0 / 30.0)) + 1)
        assert len(profile) == expected_n

        # SRTM surface-model elevation matches direct manager extraction.
        direct = manager.get_elevation_profile(
            36.10, 30.01, 36.10, 30.06, spacing_m=30.0, interpolate_voids=True
        )
        np.testing.assert_allclose(
            profile["elevation"].to_numpy(), direct["elevation"].to_numpy()
        )

        assert profile.attrs["elevation_source"] == "srtm_surface_model"
        assert profile.attrs["spacing_m"] == pytest.approx(30.0)
        assert profile.attrs["clutter_source"] == "none"
        assert profile.attrs["clutter_skipped"] is True
        assert profile.attrs["ignored_endpoint_clutter_m"] is None
        assert profile.attrs["zone_source"] == "default_inland"
        assert profile.attrs["dct_km"] == pytest.approx(500.0)
        assert profile.attrs["dcr_km"] == pytest.approx(500.0)

        # Mutual exclusion between spacing_m and num_points.
        with pytest.raises(ValueError, match="num_points.*spacing_m|spacing_m.*num_points"):
            builder.build(36.10, 30.01, 36.10, 30.06, spacing_m=30.0, num_points=50)

        # Finer than 30 m without clutter stays silent.
        with warnings.catch_warnings(record=True) as fine_caught:
            warnings.simplefilter("always")
            fine_profile = builder.build(36.10, 30.01, 36.10, 30.03, spacing_m=15.0)
        assert [w for w in fine_caught if issubclass(w.category, UserWarning)] == []
        assert fine_profile.attrs["spacing_m"] == pytest.approx(15.0)

    def test_continuous_raster_path_and_tif_processor_zero_endpoints_and_record_ignored(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        # 4 horizontal columns across lon 30.00..30.20:
        # col 0 (30.00..30.05): 12.0 m (TX endpoint sits here)
        # col 1 (30.05..30.10): 18.5 m (interior)
        # col 2 (30.10..30.15): -9999.0 nodata -> 0.0 m (interior)
        # col 3 (30.15..30.20): 7.5 m (RX endpoint sits here)
        raster_data = np.tile(
            np.array([[12.0, 18.5, -9999.0, 7.5]], dtype=np.float32), (4, 1)
        )
        tif_path = _write_geotiff(
            tmp_path / "canopy_m.tif", raster_data, nodata=-9999.0
        )

        # 1) Pass GeoTIFF path directly
        builder_path = PathProfileBuilder(manager, clutter=tif_path)
        prof_path = builder_path.build(36.10, 30.02, 36.10, 30.18, num_points=9)

        # SRTM surface-model elevation stays untouched at 100.0 m.
        np.testing.assert_allclose(prof_path["elevation"].to_numpy(), 100.0)
        assert "clutter_height_m" in prof_path.columns
        assert "land_cover_class" not in prof_path.columns

        clutter = prof_path["clutter_height_m"].to_numpy()
        assert clutter[0] == 0.0
        assert clutter[-1] == 0.0
        # Interior points include 12.0, 18.5, 0.0 (nodata), and 7.5.
        assert np.any(np.isclose(clutter[1:-1], 18.5))
        assert np.any(np.isclose(clutter[1:-1], 0.0))
        assert prof_path.attrs["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(12.0),
            "rx": pytest.approx(7.5),
        }
        assert prof_path.attrs["clutter_skipped"] is False
        assert "canopy_m.tif" in prof_path.attrs["clutter_source"]

        # 2) Pass TifProcessor directly
        tif_proc = TifProcessor(tif_path)
        try:
            builder_tif = PathProfileBuilder.from_manager(manager, clutter=tif_proc)
            prof_tif = builder_tif.build(36.10, 30.02, 36.10, 30.18, num_points=9)
            np.testing.assert_allclose(
                prof_tif["clutter_height_m"].to_numpy(), clutter
            )
            assert prof_tif.attrs["ignored_endpoint_clutter_m"] == {
                "tx": pytest.approx(12.0),
                "rx": pytest.approx(7.5),
            }
        finally:
            tif_proc.cleanup()

    def test_categorical_raster_attaches_nullable_int_land_cover_at_all_points(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        # 4 columns across lon 30.00..30.20:
        # col 0: 50 (built-up -> 10 m, TX endpoint)
        # col 1: 10 (tree -> 15 m, interior)
        # col 2: 255 (nodata -> pd.NA, 0 m, interior)
        # col 3: 30 (grass -> unmapped -> 0 m, RX endpoint)
        classes = np.tile(np.array([[50, 10, 255, 30]], dtype=np.uint8), (4, 1))
        tif_path = _write_geotiff(
            tmp_path / "land_cover.tif", classes, nodata=255
        )
        class_heights = {10: 15.0, 50: 10.0}

        source = RasterClutterSource(tif_path, class_heights=class_heights)
        builder = PathProfileBuilder(manager, clutter=source)
        profile = builder.build(36.10, 30.02, 36.10, 30.18, num_points=9)

        assert profile["land_cover_class"].dtype == pd.Int64Dtype()
        # Endpoints retain their land_cover_class while clutter_height_m is 0.0.
        assert profile["land_cover_class"].iloc[0] == 50
        assert profile["land_cover_class"].iloc[-1] == 30
        assert profile["clutter_height_m"].iloc[0] == 0.0
        assert profile["clutter_height_m"].iloc[-1] == 0.0
        # Interior has tree (10 -> 15 m) and nodata (pd.NA -> 0 m).
        assert (profile["land_cover_class"] == 10).any()
        assert profile["land_cover_class"].isna().any()
        tree_mask = (profile["land_cover_class"] == 10).fillna(False).to_numpy()
        assert np.allclose(profile["clutter_height_m"].to_numpy()[tree_mask], 15.0)
        nodata_mask = profile["land_cover_class"].isna().to_numpy()
        assert np.allclose(profile["clutter_height_m"].to_numpy()[nodata_mask], 0.0)
        assert profile.attrs["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(10.0),
            "rx": pytest.approx(0.0),
        }

        # Also works via class_heights kwarg alongside a GeoTIFF path or TifProcessor.
        builder_kw = PathProfileBuilder(
            manager, clutter=str(tif_path), class_heights=class_heights
        )
        profile_kw = builder_kw.build(36.10, 30.02, 36.10, 30.18, num_points=9)
        pd.testing.assert_series_equal(
            profile_kw["land_cover_class"], profile["land_cover_class"]
        )
        np.testing.assert_allclose(
            profile_kw["clutter_height_m"].to_numpy(),
            profile["clutter_height_m"].to_numpy(),
        )

    def test_projected_crs_raster_samples_wgs84_profile_correctly(self, tmp_path):
        manager = _make_srtm_manager(tmp_path)
        bounds_3857 = transform_bounds(
            CRS.from_epsg(4326), CRS.from_epsg(3857), 30.0, 36.0, 30.2, 36.2
        )
        arr = np.full((8, 8), 14.0, dtype=np.float32)
        tif_path = _write_geotiff(
            tmp_path / "clutter_3857.tif",
            arr,
            bounds=bounds_3857,
            crs="EPSG:3857",
            nodata=-9999.0,
        )

        builder = PathProfileBuilder(manager, clutter=tif_path)
        profile = builder.build(36.10, 30.02, 36.10, 30.18, num_points=11)
        np.testing.assert_allclose(
            profile["clutter_height_m"].to_numpy()[1:-1], 14.0
        )
        assert profile["clutter_height_m"].iloc[0] == 0.0
        assert profile["clutter_height_m"].iloc[-1] == 0.0
        assert profile.attrs["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(14.0),
            "rx": pytest.approx(14.0),
        }

    def test_callable_and_custom_clutter_source_and_validation(self, tmp_path):
        manager = _make_srtm_manager(tmp_path)

        def my_clutter(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            return np.linspace(5.0, 20.0, len(lats))

        builder = PathProfileBuilder(manager, clutter=my_clutter)
        profile = builder.build(36.10, 30.01, 36.10, 30.05, num_points=7)
        expected_raw = np.linspace(5.0, 20.0, 7)
        assert profile["clutter_height_m"].iloc[0] == 0.0
        assert profile["clutter_height_m"].iloc[-1] == 0.0
        np.testing.assert_allclose(
            profile["clutter_height_m"].to_numpy()[1:-1], expected_raw[1:-1]
        )
        assert profile.attrs["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(5.0),
            "rx": pytest.approx(20.0),
        }
        assert profile.attrs["clutter_source"] == "my_clutter"

        # Custom ClutterSource subclass with land_cover_class
        class CustomLandCover(ClutterSource):
            @property
            def source_name(self) -> str:
                return "custom_lidar"

            def sample(self, lats: np.ndarray, lons: np.ndarray) -> ClutterSample:
                n = len(lats)
                return ClutterSample(
                    clutter_heights_m=np.full(n, 9.0, dtype=np.float64),
                    land_cover_class=pd.array([10] * n, dtype="Int64"),
                    source_name=self.source_name,
                )

        prof_custom = PathProfileBuilder(manager, clutter=CustomLandCover()).build(
            36.10, 30.01, 36.10, 30.05, num_points=7
        )
        assert prof_custom.attrs["clutter_source"] == "custom_lidar"
        assert prof_custom["clutter_height_m"].iloc[0] == 0.0
        assert prof_custom["clutter_height_m"].iloc[-1] == 0.0
        assert prof_custom["land_cover_class"].tolist() == [10] * 7

        # Negative, NaN, inf, wrong-length, or boolean callable outputs rejected.
        for bad_fn in (
            lambda lats, lons: np.full(len(lats), -1.0),
            lambda lats, lons: np.array([0.0, np.nan, 0.0, 0.0, 0.0]),
            lambda lats, lons: np.array([0.0, np.inf, 0.0, 0.0, 0.0]),
            lambda lats, lons: np.zeros(len(lats) + 1),
            lambda lats, lons: np.ones(len(lats), dtype=bool),
        ):
            bad_builder = PathProfileBuilder(manager, clutter=bad_fn)
            with pytest.raises(ValueError):
                bad_builder.build(36.10, 30.01, 36.10, 30.02, num_points=5)

        # Negative or non-finite raster values (not declared nodata) rejected.
        neg_tif = _write_geotiff(
            tmp_path / "neg.tif", np.full((4, 4), -3.0, dtype=np.float32), nodata=-9999.0
        )
        with pytest.raises(ValueError, match="negative|>= 0"):
            PathProfileBuilder(manager, clutter=neg_tif).build(
                36.10, 30.02, 36.10, 30.10, num_points=5
            )

        nan_tif = _write_geotiff(
            tmp_path / "nan.tif", np.full((4, 4), np.nan, dtype=np.float32), nodata=None
        )
        with pytest.raises(ValueError, match="finite"):
            PathProfileBuilder(manager, clutter=nan_tif).build(
                36.10, 30.02, 36.10, 30.10, num_points=5
            )

        # Negative class_heights rejected immediately.
        with pytest.raises(ValueError, match="class_heights"):
            RasterClutterSource(neg_tif, class_heights={10: -2.0})

        # CallableClutterSource wraps callables directly.
        wrapped = CallableClutterSource(my_clutter, name="lidar_fn")
        assert wrapped.source_name == "lidar_fn"

    def test_spacing_below_30m_with_clutter_warns_citing_rec_321_and_zone_metadata(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        clutter_fn = lambda lats, lons: np.full(len(lats), 8.0)
        builder = PathProfileBuilder(manager, clutter=clutter_fn)

        # spacing_m=30.0 with clutter stays silent.
        with warnings.catch_warnings(record=True) as caught_30:
            warnings.simplefilter("always")
            builder.build(36.10, 30.01, 36.10, 30.02, spacing_m=30.0)
        assert [w for w in caught_30 if issubclass(w.category, UserWarning)] == []

        # spacing_m < 30.0 with clutter emits UserWarning citing ITU-R P.1812-8 Section 3.2.1.
        with warnings.catch_warnings(record=True) as caught_15:
            warnings.simplefilter("always")
            prof = builder.build(
                36.10,
                30.01,
                36.10,
                30.02,
                spacing_m=15.0,
                zone=3,
                dct_km=12.5,
                dcr_km=25.0,
            )
        user_warnings = [w for w in caught_15 if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        msg = str(user_warnings[0].message)
        assert "P.1812-8" in msg
        assert "3.2.1" in msg

        assert prof.attrs["zone_source"] == "explicit"
        assert prof.attrs["dct_km"] == pytest.approx(12.5)
        assert prof.attrs["dcr_km"] == pytest.approx(25.0)
        assert (prof["zone"].to_numpy() == 3).all()

        # Sea endpoint zeroes its coastal distance per Section 3.3.
        sea_prof = builder.build(
            36.10, 30.01, 36.10, 30.02, spacing_m=30.0, zone=1, dct_km=50.0, dcr_km=50.0
        )
        assert sea_prof.attrs["zone_source"] == "explicit"
        assert sea_prof.attrs["dct_km"] == 0.0
        assert sea_prof.attrs["dcr_km"] == 0.0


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


class TestLinkBudgetAnalyzerClutterAndSpacingWiring:
    def test_p1812_defaults_to_30m_spacing_while_p526_keeps_200_points(self, tmp_path):
        manager = _make_srtm_manager(tmp_path)
        radio_900 = _make_5800mhz_radio(frequency_mhz=900.0)

        p526_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="itu_p526",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        p526_res = p526_analyzer.analyze(
            36.10, 30.01, 36.10, 30.05, radio=radio_900, tx_height_m=20.0, rx_height_m=15.0
        )
        assert len(p526_res.los_result.profile) == 200

        p1812_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        p1812_res = p1812_analyzer.analyze(
            36.10, 30.01, 36.10, 30.05, radio=radio_900, tx_height_m=20.0, rx_height_m=15.0
        )
        total_km = float(p1812_res.los_result.profile["distance_km"].iloc[-1])
        expected_n = max(5, int(round(total_km * 1000.0 / 30.0)) + 1)
        assert len(p1812_res.los_result.profile) == expected_n
        assert expected_n != 200
        assert p1812_res.metadata["zone_source"] == "default_inland"
        assert p1812_res.metadata["dct_km"] == pytest.approx(500.0)
        assert p1812_res.metadata["dcr_km"] == pytest.approx(500.0)
        assert p1812_res.metadata["ignored_endpoint_clutter_m"] is None

        # Explicit num_points overrides 30 m default on P.1812.
        override_res = p1812_analyzer.analyze(
            36.10,
            30.01,
            36.10,
            30.05,
            radio=radio_900,
            tx_height_m=20.0,
            rx_height_m=15.0,
            num_points=45,
        )
        assert len(override_res.los_result.profile) == 45

        # Mutual exclusion between num_points and spacing_m.
        with pytest.raises(ValueError, match="num_points.*spacing_m|spacing_m.*num_points"):
            p1812_analyzer.analyze(
                36.10,
                30.01,
                36.10,
                30.05,
                radio=radio_900,
                num_points=45,
                spacing_m=30.0,
            )

    def test_custom_clutter_sources_in_link_budget_analyzer_propagate_metadata_and_loss(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        radio_5800 = _make_5800mhz_radio(frequency_mhz=5800.0)

        # Baseline uncluttered link (emits 1 warning at 5800 MHz).
        bare_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        with warnings.catch_warnings(record=True) as bare_caught:
            warnings.simplefilter("always")
            bare_res = bare_analyzer.analyze(
                36.10, 30.02, 36.10, 30.10, radio=radio_5800, tx_height_m=15.0, rx_height_m=5.0
            )
        assert len([w for w in bare_caught if issubclass(w.category, UserWarning)]) == 1

        # 1) Categorical GeoTIFF + class_heights via LinkBudgetAnalyzer
        classes = np.tile(np.array([[50, 10, 10, 50]], dtype=np.uint8), (4, 1))
        tif_path = _write_geotiff(
            tmp_path / "town_trees.tif",
            classes,
            bounds=(30.0, 36.0, 30.12, 36.2),
            nodata=255,
        )
        class_heights = {10: 15.0, 50: 10.0}

        clutter_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter=tif_path,
            class_heights=class_heights,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clutter_res = clutter_analyzer.analyze(
                36.10, 30.02, 36.10, 30.10, radio=radio_5800, tx_height_m=15.0, rx_height_m=5.0
            )
        # Custom clutter suppresses >= 3000 MHz missing-clutter warning.
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert clutter_res.path_loss_db > bare_res.path_loss_db + 10.0
        assert clutter_res.metadata["clutter_skipped"] is False
        assert "town_trees.tif" in clutter_res.metadata["clutter_source"]
        assert clutter_res.metadata["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(10.0),
            "rx": pytest.approx(10.0),
        }
        assert clutter_res.metadata["zone_source"] == "default_inland"
        assert clutter_res.metadata["dct_km"] == pytest.approx(500.0)
        assert clutter_res.metadata["dcr_km"] == pytest.approx(500.0)
        # Underlying profile keeps untouched SRTM elevation and nullable Int64 land_cover_class.
        np.testing.assert_allclose(
            clutter_res.los_result.profile["elevation"].to_numpy(), 100.0
        )
        assert clutter_res.los_result.profile["land_cover_class"].dtype == pd.Int64Dtype()
        assert clutter_res.los_result.profile["clutter_height_m"].iloc[0] == 0.0
        assert clutter_res.los_result.profile["clutter_height_m"].iloc[-1] == 0.0

        # 2) Callable clutter via LinkBudgetAnalyzer(..., clutter=fn)
        def canopy_fn(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            return np.full(len(lats), 12.0)

        fn_analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            data_store=manager.data_store,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter=canopy_fn,
        )
        with warnings.catch_warnings(record=True) as fine_caught:
            warnings.simplefilter("always")
            fn_res = fn_analyzer.analyze(
                36.10,
                30.02,
                36.10,
                30.05,
                radio=radio_5800,
                tx_height_m=15.0,
                rx_height_m=5.0,
                spacing_m=15.0,
            )
        # spacing_m < 30 with clutter emits Rec 3.2.1 warning (not missing-clutter warning).
        rec_warnings = [w for w in fine_caught if issubclass(w.category, UserWarning)]
        assert len(rec_warnings) == 1
        assert "3.2.1" in str(rec_warnings[0].message)
        assert fn_res.metadata["clutter_source"] == "canopy_fn"
        assert fn_res.metadata["clutter_skipped"] is False
        assert fn_res.metadata["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(12.0),
            "rx": pytest.approx(12.0),
        }

        # 3) TifProcessor + RasterClutterSource via analyze_pairs
        tif_proc = TifProcessor(tif_path)
        try:
            src = RasterClutterSource(tif_proc, class_heights=class_heights, name="local_lc")
            batch_analyzer = LinkBudgetAnalyzer.from_manager(
                manager,
                propagation_model="p1812",
                include_gas=False,
                include_rain=False,
                geoclimatic_factor=1e-4,
                clutter=src,
            )
            pairs = pd.DataFrame(
                {
                    "origin_id": ["T1"],
                    "target_id": ["C1"],
                    "origin_lat": [36.10],
                    "origin_lon": [30.02],
                    "target_lat": [36.10],
                    "target_lon": [30.10],
                }
            )
            gdf = batch_analyzer.analyze_pairs(
                pairs, radio=radio_5800, tx_height_m=15.0, rx_height_m=5.0
            )
            assert len(gdf) == 1
            assert gdf["path_loss_db"].iloc[0] == pytest.approx(
                clutter_res.path_loss_db, rel=1e-9
            )
        finally:
            tif_proc.cleanup()

    def test_analyze_profile_propagates_builder_zone_and_clutter_metadata(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        clutter_fn = lambda lats, lons: np.full(len(lats), 6.0)
        builder = PathProfileBuilder(manager, clutter=clutter_fn)
        profile = builder.build(
            36.10,
            30.01,
            36.10,
            30.08,
            zone=3,
            dct_km=5.0,
            dcr_km=8.0,
        )

        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        res = analyzer.analyze_profile(
            profile,
            radio=_make_5800mhz_radio(frequency_mhz=5800.0),
            tx_height_m=20.0,
            rx_height_m=15.0,
        )
        assert res.metadata["clutter_source"] == "callable"
        assert res.metadata["clutter_skipped"] is False
        assert res.metadata["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(6.0),
            "rx": pytest.approx(6.0),
        }
        assert res.metadata["zone_source"] == "explicit"
        assert res.metadata["dct_km"] == pytest.approx(5.0)
        assert res.metadata["dcr_km"] == pytest.approx(8.0)

        # Analyzer with configured clutter also samples offline profiles lacking clutter_height_m.
        offline_profile = manager.get_elevation_profile(
            36.10, 30.01, 36.10, 30.08, spacing_m=30.0
        )
        cluttered_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter=clutter_fn,
        )
        res_offline = cluttered_analyzer.analyze_profile(
            offline_profile,
            radio=_make_5800mhz_radio(frequency_mhz=5800.0),
            tx_height_m=20.0,
            rx_height_m=15.0,
        )
        assert res_offline.metadata["clutter_source"] == "callable"
        assert res_offline.metadata["clutter_skipped"] is False
        assert res_offline.metadata["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(6.0),
            "rx": pytest.approx(6.0),
        }

    def test_from_los_analyzer_clutter_and_batch_on_error_row_with_voids(self, tmp_path):
        from gigaspatial.processing.elevation.los_analyzer import LOSAnalyzer

        # Inject a >10-sample contiguous void strip on lat 36.30, flat 100 m on lat 36.10.
        elev = np.full((1201, 1201), 100, dtype=">i2")
        elev[835:846, 50:80] = -32768
        manager = _make_srtm_manager(tmp_path, elev)
        los_analyzer = LOSAnalyzer.from_manager(manager)

        clutter_fn = lambda lats, lons: np.full(len(lats), 4.0)
        analyzer = LinkBudgetAnalyzer.from_los_analyzer(
            los_analyzer,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter=clutter_fn,
        )

        pairs = pd.DataFrame(
            {
                "origin_id": ["T1", "T2"],
                "target_id": ["C_ok", "C_void"],
                "origin_lat": [36.10, 36.30],
                "origin_lon": [30.02, 30.02],
                "target_lat": [36.10, 36.30],
                "target_lon": [30.08, 30.08],
            }
        )
        gdf = analyzer.analyze_pairs(
            pairs,
            radio=_make_5800mhz_radio(frequency_mhz=5800.0),
            tx_height_m=20.0,
            rx_height_m=15.0,
            on_error="row",
        )
        assert list(gdf["status"]) == ["clear", "error"]
        assert pd.isna(gdf["error"].iloc[0])
        assert "max_void_gap" in str(gdf["error"].iloc[1])
        assert np.isnan(gdf["path_loss_db"].iloc[1])

    def test_per_call_clutter_none_override_itu_p526_guard_and_bool_spacing(
        self, tmp_path
    ):
        manager = _make_srtm_manager(tmp_path)
        clutter_fn = lambda lats, lons: np.full(len(lats), 12.0)

        # Clutter is rejected fail-fast under propagation_model="itu_p526".
        with pytest.raises(ValueError, match="itu_p526"):
            LinkBudgetAnalyzer.from_manager(
                manager,
                propagation_model="itu_p526",
                clutter=clutter_fn,
            )

        p526_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="itu_p526",
            include_gas=False,
            include_rain=False,
        )
        with pytest.raises(ValueError, match="itu_p526"):
            p526_analyzer.analyze(
                36.10,
                30.01,
                36.10,
                30.05,
                radio=_make_5800mhz_radio(),
                clutter=clutter_fn,
            )

        # Boolean spacing_m is rejected in PathProfileBuilder and LinkBudgetAnalyzer.
        with pytest.raises(ValueError, match="spacing_m"):
            PathProfileBuilder(manager, spacing_m=True)  # type: ignore[arg-type]

        p1812_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter=clutter_fn,
        )
        with pytest.raises(ValueError, match="spacing_m"):
            p1812_analyzer.analyze(
                36.10,
                30.01,
                36.10,
                30.05,
                radio=_make_5800mhz_radio(),
                spacing_m=True,  # type: ignore[arg-type]
            )

        # Per-call clutter=None disables configured clutter for that call.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_none = p1812_analyzer.analyze(
                36.10,
                30.01,
                36.10,
                30.05,
                radio=_make_5800mhz_radio(frequency_mhz=5800.0),
                tx_height_m=20.0,
                rx_height_m=15.0,
                clutter=None,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert res_none.metadata["clutter_source"] == "none"
        assert res_none.metadata["clutter_skipped"] is True
        assert res_none.metadata["ignored_endpoint_clutter_m"] is None
        assert "clutter_height_m" not in res_none.los_result.profile.columns

