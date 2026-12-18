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
    GlobalStackClutterSource,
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


def _write_multiband_geotiff(
    path: Path,
    bands: np.ndarray,
    *,
    bounds: tuple[float, float, float, float] = (30.0, 36.0, 30.2, 36.2),
    nodata: float | None = None,
) -> Path:
    arr = np.asarray(bands)
    count, height, width = arr.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=arr.dtype,
        crs="EPSG:4326",
        transform=from_bounds(*bounds, width=width, height=height),
        nodata=nodata,
    ) as dst:
        dst.write(arr)
    return path


# Column centres of a 4-column raster over lon 30.0..30.2, then a point east
# of it.
_RASTER_LONS = np.array([30.025, 30.075, 30.125, 30.175, 30.5])
_RASTER_LATS = np.full(5, 36.1)


@pytest.fixture
def created_temp_dirs(monkeypatch):
    import gigaspatial.processing.tif_processor as tif_mod

    created: list[str] = []
    real_mkdtemp = tif_mod.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        created.append(real_mkdtemp(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(tif_mod.tempfile, "mkdtemp", recording_mkdtemp)
    return created


class TestRasterClutterSourceSampling:
    """Valid, nodata, NaN and out-of-raster pixels for every raster input."""

    @staticmethod
    def _raster(tmp_path, kind: str, row: list[float], nodata: float):
        """A clutter input of `kind` whose sampled band holds `row`, and its band."""
        data = np.tile(np.array([row], dtype=np.float32), (4, 1))
        if kind in ("path", "tif_processor"):
            path = _write_geotiff(tmp_path / "single.tif", data, nodata=nodata)
            band = 1
        else:
            junk = np.full_like(data, 99.0)
            path = _write_multiband_geotiff(
                tmp_path / "multi.tif", np.stack([junk, data]), nodata=nodata
            )
            band = 2
        if kind.endswith("tif_processor"):
            mode = "single" if band == 1 else "multi"
            return TifProcessor(path, mode=mode), band
        return path, band

    @pytest.mark.parametrize(
        "kind", ["path", "multiband_path", "tif_processor", "multiband_tif_processor"]
    )
    def test_continuous_heights_fall_back_on_nodata_nan_and_out_of_raster(
        self, tmp_path, kind
    ):
        raster, band = self._raster(
            tmp_path, kind, [12.0, -9999.0, np.nan, 7.5], nodata=-9999.0
        )
        source = RasterClutterSource(raster, default_height_m=1.5, band=band)

        sample = source.sample(_RASTER_LATS, _RASTER_LONS)

        np.testing.assert_array_equal(
            sample.clutter_heights_m, [12.0, 1.5, 1.5, 7.5, 1.5]
        )
        assert sample.land_cover_class is None

    @pytest.mark.parametrize(
        "kind", ["path", "multiband_path", "tif_processor", "multiband_tif_processor"]
    )
    def test_categorical_classes_are_na_on_nodata_nan_and_out_of_raster(
        self, tmp_path, kind
    ):
        raster, band = self._raster(
            tmp_path, kind, [10.0, 255.0, np.nan, 50.0], nodata=255.0
        )
        source = RasterClutterSource(
            raster, class_heights={10: 15.0, 50: 10.0}, default_height_m=2.0, band=band
        )

        sample = source.sample(_RASTER_LATS, _RASTER_LONS)

        np.testing.assert_array_equal(
            sample.clutter_heights_m, [15.0, 2.0, 2.0, 10.0, 2.0]
        )
        assert sample.land_cover_class.dtype == pd.Int64Dtype()
        assert sample.land_cover_class.tolist() == [10, pd.NA, pd.NA, 50, pd.NA]

    @pytest.mark.parametrize(
        "kind", ["path", "multiband_path", "tif_processor", "multiband_tif_processor"]
    )
    @pytest.mark.parametrize("inf", [np.inf, -np.inf])
    @pytest.mark.parametrize(
        ("class_heights", "match"),
        [(None, "finite"), ({10: 15.0}, "non-integer")],
    )
    def test_infinite_pixel_raises(self, tmp_path, kind, inf, class_heights, match):
        raster, band = self._raster(
            tmp_path, kind, [10.0, inf, 10.0, 10.0], nodata=-9999.0
        )
        source = RasterClutterSource(raster, class_heights=class_heights, band=band)

        with pytest.raises(ValueError, match=match):
            source.sample(_RASTER_LATS, _RASTER_LONS)

    def test_explicit_nodata_override_falls_back(self, tmp_path):
        raster, _ = self._raster(
            tmp_path, "path", [12.0, -9999.0, np.nan, 7.5], nodata=-9999.0
        )
        source = RasterClutterSource(raster, nodata=7.5, default_height_m=1.5)

        sample = source.sample(_RASTER_LATS, _RASTER_LONS)

        np.testing.assert_array_equal(
            sample.clutter_heights_m, [12.0, 1.5, 1.5, 1.5, 1.5]
        )

    @pytest.mark.parametrize("kind", ["path", "multiband_path"])
    def test_band_beyond_count_raises(self, tmp_path, kind):
        raster, band = self._raster(tmp_path, kind, [1.0, 2.0, 3.0, 4.0], nodata=-9999.0)
        source = RasterClutterSource(raster, band=band + 1)

        with pytest.raises(ValueError, match="exceeds raster band count"):
            source.sample(_RASTER_LATS, _RASTER_LONS)

    @pytest.mark.parametrize("kind", ["path", "multiband_path"])
    def test_path_input_leaves_no_temp_dir_after_sampling_or_error(
        self, tmp_path, kind, created_temp_dirs
    ):
        raster, band = self._raster(tmp_path, kind, [1.0, 2.0, 3.0, 4.0], nodata=-9999.0)
        (tmp_path / "inf").mkdir()
        inf_raster, _ = self._raster(
            tmp_path / "inf", kind, [np.inf] * 4, nodata=-9999.0
        )

        RasterClutterSource(raster, band=band).sample(_RASTER_LATS, _RASTER_LONS)
        with pytest.raises(ValueError, match="finite"):
            RasterClutterSource(inf_raster, band=band).sample(
                _RASTER_LATS, _RASTER_LONS
            )

        assert len(created_temp_dirs) == 2
        assert not any(Path(d).exists() for d in created_temp_dirs)

    def test_caller_tif_processor_stays_readable(self, tmp_path):
        processor, _ = self._raster(
            tmp_path, "tif_processor", [1.0, 2.0, 3.0, 4.0], nodata=-9999.0
        )
        try:
            RasterClutterSource(processor).sample(_RASTER_LATS, _RASTER_LONS)

            assert Path(processor._temp_dir).exists()
            np.testing.assert_array_equal(
                processor.sample_by_coordinates([(30.025, 36.1)]), [1.0]
            )
        finally:
            processor.cleanup()

    def test_raster_without_crs_raises(self, tmp_path):
        path = _write_geotiff(
            tmp_path / "no_crs.tif", np.full((4, 4), 5.0, dtype=np.float32), crs=None
        )

        with pytest.raises(ValueError, match="no CRS"):
            RasterClutterSource(path).sample(_RASTER_LATS, _RASTER_LONS)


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
        nan_source = RasterClutterSource(nan_tif, default_height_m=3.0)
        nan_profile = PathProfileBuilder(manager, clutter=nan_source).build(
            36.10, 30.02, 36.10, 30.10, num_points=5
        )
        np.testing.assert_array_equal(
            nan_profile["clutter_height_m"].to_numpy(), [0.0, 3.0, 3.0, 3.0, 0.0]
        )

        inf_tif = _write_geotiff(
            tmp_path / "inf.tif", np.full((4, 4), np.inf, dtype=np.float32), nodata=None
        )
        with pytest.raises(ValueError, match="finite"):
            PathProfileBuilder(manager, clutter=inf_tif).build(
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


class _StubRasterHandler:
    """Offline stand-in for ESAWorldCoverHandler / ETHCanopyHeightHandler / GHSLDataHandler."""

    def __init__(self, tif_paths: list[Path] | Path | None) -> None:
        if tif_paths is None:
            self._paths: list[Path] = []
        elif isinstance(tif_paths, Path):
            self._paths = [tif_paths]
        else:
            self._paths = list(tif_paths)
        self.calls: list[dict] = []
        self.processors: list[TifProcessor] = []

    def load_data(
        self,
        source,
        *,
        crop_to_source: bool = False,
        ensure_available: bool = True,
        **kwargs,
    ):
        self.calls.append(
            {
                "source": source,
                "crop_to_source": crop_to_source,
                "ensure_available": ensure_available,
                **kwargs,
            }
        )
        if not self._paths:
            return None
        processors = [TifProcessor(p) for p in self._paths]
        self.processors.extend(processors)
        return processors[0] if len(processors) == 1 else processors


class TestGlobalStackClutterSource:
    def test_combination_rule_and_table2_fallbacks_on_synthetic_rasters(self, tmp_path):
        # 14 columns spanning lon 30.00..30.14 (each column 0.01 deg wide).
        # Column centres sit at 30.005, 30.015, ..., 30.135.
        wc_row = np.array(
            [[80, 70, 50, 50, 50, 10, 10, 10, 95, 95, 20, 20, 30, 0]],
            dtype=np.uint8,
        )
        eth_row = np.array(
            [[18, 12, 22, 255, 255, 24, 0, 255, 19, 255, 4, 255, 2, 11]],
            dtype=np.uint8,
        )
        ghsl_row = np.array(
            [[14.0, 9.0, 18.5, 0.0, -9999.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0]],
            dtype=np.float32,
        )
        bounds = (30.00, 36.00, 30.14, 36.10)
        wc_tif = _write_geotiff(
            tmp_path / "wc2020.tif", np.tile(wc_row, (4, 1)), bounds=bounds, nodata=0
        )
        eth_tif = _write_geotiff(
            tmp_path / "eth2020.tif", np.tile(eth_row, (4, 1)), bounds=bounds, nodata=255
        )
        ghsl_tif = _write_geotiff(
            tmp_path / "ghsl_anbh.tif",
            np.tile(ghsl_row, (4, 1)),
            bounds=bounds,
            nodata=-9999.0,
        )

        wc_handler = _StubRasterHandler(wc_tif)
        eth_handler = _StubRasterHandler(eth_tif)
        ghsl_handler = _StubRasterHandler(ghsl_tif)

        source = GlobalStackClutterSource(
            worldcover_handler=wc_handler,
            eth_handler=eth_handler,
            ghsl_handler=ghsl_handler,
        )
        lons = np.arange(14, dtype=np.float64) * 0.01 + 30.005
        lats = np.full(14, 36.05, dtype=np.float64)
        sample = source.sample(lats, lons)

        expected_heights = np.array(
            [
                0.0,   # 80 permanent water -> always 0.0 (ignores ETH 18 / GHSL 14)
                0.0,   # 70 snow/ice -> always 0.0 (ignores ETH 12 / GHSL 9)
                18.5,  # 50 built-up + GHSL 18.5 > 0 -> 18.5 (ignores ETH 22)
                10.0,  # 50 built-up + GHSL 0.0 -> Table 2 fallback 10.0
                10.0,  # 50 built-up + GHSL nodata -> Table 2 fallback 10.0
                24.0,  # 10 tree cover + ETH 24 -> 24.0
                0.0,   # 10 tree cover + ETH 0 (valid != 255) -> 0.0
                15.0,  # 10 tree cover + ETH 255 -> Table 2 fallback 15.0
                19.0,  # 95 mangroves + ETH 19 -> 19.0
                15.0,  # 95 mangroves + ETH 255 -> Table 2 fallback 15.0
                4.0,   # 20 shrubland + ETH 4 -> 4.0
                0.0,   # 20 shrubland + ETH 255 -> Table 2 fallback 0.0
                2.0,   # 30 grassland + ETH 2 -> 2.0
                0.0,   # 0 nodata -> 0.0
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(sample.clutter_heights_m, expected_heights)
        assert sample.land_cover_class is not None
        assert sample.land_cover_class.dtype == pd.Int64Dtype()
        expected_lc = [80, 70, 50, 50, 50, 10, 10, 10, 95, 95, 20, 20, 30, pd.NA]
        for actual, expected in zip(sample.land_cover_class.tolist(), expected_lc):
            if pd.isna(expected):
                assert pd.isna(actual)
            else:
                assert actual == expected

        # ETH load_data explicitly requests layer="height" without cropping/merging.
        assert eth_handler.calls[0]["layer"] == "height"
        assert eth_handler.calls[0]["crop_to_source"] is False
        assert eth_handler.calls[0]["merge_rasters"] is False
        assert sample.metadata["clutter_stack"] == [
            "esa_worldcover_2020",
            "eth_canopy_height_2020",
            "ghsl_built_h_anbh_2018_100m",
        ]

        # Remaining WorldCover open/rural classes (40, 60, 90, 100) fall back to 0.0 m
        # when ETH and GHSL tiles are absent (load_data returns None).
        rural_row = np.array([[40, 60, 90, 100, 50, 10, 95, 20]], dtype=np.uint8)
        rural_tif = _write_geotiff(
            tmp_path / "wc_rural.tif",
            np.tile(rural_row, (4, 1)),
            bounds=(30.00, 36.00, 30.08, 36.10),
            nodata=0,
        )
        absent_source = GlobalStackClutterSource(
            worldcover_handler=_StubRasterHandler(rural_tif),
            eth_handler=_StubRasterHandler(None),
            ghsl_handler=_StubRasterHandler(None),
        )
        rural_lons = np.arange(8, dtype=np.float64) * 0.01 + 30.005
        rural_lats = np.full(8, 36.05, dtype=np.float64)
        rural_sample = absent_source.sample(rural_lats, rural_lons)
        np.testing.assert_allclose(
            rural_sample.clutter_heights_m,
            [0.0, 0.0, 0.0, 0.0, 10.0, 15.0, 15.0, 0.0],
        )

    def test_multi_tile_and_projected_ghsl_sampling(self, tmp_path):
        # Two adjacent WorldCover tiles spanning 30.00..30.05 and 30.05..30.10.
        wc_left = _write_geotiff(
            tmp_path / "wc_left.tif",
            np.full((4, 4), 10, dtype=np.uint8),
            bounds=(30.00, 36.00, 30.05, 36.10),
            nodata=0,
        )
        wc_right = _write_geotiff(
            tmp_path / "wc_right.tif",
            np.full((4, 4), 50, dtype=np.uint8),
            bounds=(30.05, 36.00, 30.10, 36.10),
            nodata=0,
        )
        # ETH without raster nodata tag still treats 255 as nodata -> 15.0 m fallback.
        eth_left = _write_geotiff(
            tmp_path / "eth_left.tif",
            np.full((4, 4), 255, dtype=np.uint8),
            bounds=(30.00, 36.00, 30.05, 36.10),
            nodata=None,
        )
        # GHSL in projected CRS (EPSG:3857) covering the right tile.
        bounds_3857 = transform_bounds(
            CRS.from_epsg(4326), CRS.from_epsg(3857), 30.05, 36.00, 30.10, 36.10
        )
        ghsl_right = _write_geotiff(
            tmp_path / "ghsl_3857.tif",
            np.full((4, 4), 13.25, dtype=np.float32),
            bounds=bounds_3857,
            crs="EPSG:3857",
            nodata=-9999.0,
        )
        source = GlobalStackClutterSource(
            worldcover_handler=_StubRasterHandler([wc_left, wc_right]),
            eth_handler=_StubRasterHandler([eth_left]),
            ghsl_handler=_StubRasterHandler([ghsl_right]),
        )
        lats = np.array([36.05, 36.05, 36.05])
        lons = np.array([30.02, 30.07, 30.15])  # left tile, right tile, out-of-bounds
        sample = source.sample(lats, lons)
        np.testing.assert_allclose(sample.clutter_heights_m, [15.0, 13.25, 0.0])
        assert sample.land_cover_class[0] == 10
        assert sample.land_cover_class[1] == 50
        assert pd.isna(sample.land_cover_class[2])

    def test_clutter_global_stack_instantiates_exact_handlers_and_wires_builder_and_analyzer(
        self, tmp_path, monkeypatch
    ):
        import gigaspatial.handlers.esa_worldcover as wc_mod
        import gigaspatial.handlers.eth_canopy_height as eth_mod
        import gigaspatial.handlers.ghsl as ghsl_mod

        manager = _make_srtm_manager(tmp_path)
        # 4 columns across lon 30.00..30.12:
        # col 0 (TX endpoint, lon 30.02): 50 built-up, GHSL 14.0 m -> ignored tx=14.0
        # col 1 (interior, lon 30.05):    10 tree cover, ETH 22 m -> 22.0 m
        # col 2 (interior, lon 30.08):    80 permanent water, ETH 15 / GHSL 12 -> 0.0 m
        # col 3 (RX endpoint, lon 30.10): 10 tree cover, ETH 255 -> fallback 15.0 m -> ignored rx=15.0
        bounds = (30.00, 36.00, 30.12, 36.20)
        wc_tif = _write_geotiff(
            tmp_path / "wc_2020_link.tif",
            np.tile(np.array([[50, 10, 80, 10]], dtype=np.uint8), (4, 1)),
            bounds=bounds,
            nodata=0,
        )
        eth_tif = _write_geotiff(
            tmp_path / "eth_2020_link.tif",
            np.tile(np.array([[255, 22, 15, 255]], dtype=np.uint8), (4, 1)),
            bounds=bounds,
            nodata=255,
        )
        ghsl_tif = _write_geotiff(
            tmp_path / "ghsl_2018_link.tif",
            np.tile(np.array([[14.0, 9.0, 12.0, 9.0]], dtype=np.float32), (4, 1)),
            bounds=bounds,
            nodata=-9999.0,
        )

        init_calls: dict[str, list[tuple[tuple, dict]]] = {
            "wc": [],
            "eth": [],
            "ghsl": [],
        }

        def make_wc(*args, **kwargs):
            init_calls["wc"].append((args, kwargs))
            return _StubRasterHandler(wc_tif)

        def make_eth(*args, **kwargs):
            init_calls["eth"].append((args, kwargs))
            return _StubRasterHandler(eth_tif)

        def make_ghsl(*args, **kwargs):
            init_calls["ghsl"].append((args, kwargs))
            return _StubRasterHandler(ghsl_tif)

        monkeypatch.setattr(wc_mod, "ESAWorldCoverHandler", make_wc)
        monkeypatch.setattr(eth_mod, "ETHCanopyHeightHandler", make_eth)
        monkeypatch.setattr(ghsl_mod, "GHSLDataHandler", make_ghsl)

        # 1) PathProfileBuilder with clutter="global_stack"
        builder = PathProfileBuilder(manager, clutter="global_stack")
        assert isinstance(builder.clutter_source, GlobalStackClutterSource)
        # Handlers are instantiated lazily (not during __init__).
        assert init_calls == {"wc": [], "eth": [], "ghsl": []}

        profile = builder.build(36.10, 30.02, 36.10, 30.10, num_points=9)
        assert init_calls["wc"] == [((), {"year": 2020})]
        assert init_calls["eth"] == [((), {})]
        assert init_calls["ghsl"] == [
            ((), {"product": "GHS_BUILT_H_ANBH", "year": 2018, "resolution": 100})
        ]

        # Endpoints 0 and -1 stay 0.0 m with ignored heights recorded, while
        # land_cover_class keeps sampled WorldCover 2020 codes at every point.
        assert profile["clutter_height_m"].iloc[0] == 0.0
        assert profile["clutter_height_m"].iloc[-1] == 0.0
        assert profile["land_cover_class"].dtype == pd.Int64Dtype()
        assert profile["land_cover_class"].iloc[0] == 50
        assert profile["land_cover_class"].iloc[-1] == 10
        assert (profile["land_cover_class"] == 80).any()
        assert profile.attrs["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(14.0),
            "rx": pytest.approx(15.0),
        }
        assert profile.attrs["clutter_skipped"] is False
        assert profile.attrs["clutter_stack"] == [
            "esa_worldcover_2020",
            "eth_canopy_height_2020",
            "ghsl_built_h_anbh_2018_100m",
        ]
        assert "esa_worldcover_2020" in profile.attrs["clutter_source"]
        assert "eth_canopy_height_2020" in profile.attrs["clutter_source"]
        assert "ghsl_built_h_anbh_2018_100m" in profile.attrs["clutter_source"]

        # 2) LinkBudgetAnalyzer with clutter="global_stack" at 5800 MHz suppresses
        #    the >= 3000 MHz missing-clutter warning and propagates metadata.
        radio_5800 = _make_5800mhz_radio(frequency_mhz=5800.0)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            clutter="global_stack",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = analyzer.analyze(
                36.10,
                30.02,
                36.10,
                30.10,
                radio=radio_5800,
                tx_height_m=15.0,
                rx_height_m=5.0,
            )
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert res.metadata["clutter_skipped"] is False
        assert res.metadata["clutter_stack"] == [
            "esa_worldcover_2020",
            "eth_canopy_height_2020",
            "ghsl_built_h_anbh_2018_100m",
        ]
        assert res.metadata["clutter_source"] == (
            "esa_worldcover_2020+eth_canopy_height_2020+ghsl_built_h_anbh_2018_100m"
        )
        assert res.metadata["ignored_endpoint_clutter_m"] == {
            "tx": pytest.approx(14.0),
            "rx": pytest.approx(15.0),
        }
        assert res.los_result.profile["clutter_height_m"].iloc[0] == 0.0
        assert res.los_result.profile["clutter_height_m"].iloc[-1] == 0.0
        assert res.los_result.profile["land_cover_class"].iloc[0] == 50
        assert res.los_result.profile["land_cover_class"].iloc[-1] == 10

        # 3) analyze_profile on a pre-built PathProfileBuilder profile propagates clutter_stack.
        plain_analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        with warnings.catch_warnings(record=True) as prebuilt_caught:
            warnings.simplefilter("always")
            res_prebuilt = plain_analyzer.analyze_profile(
                profile, radio=radio_5800, tx_height_m=15.0, rx_height_m=5.0
            )
        assert [w for w in prebuilt_caught if issubclass(w.category, UserWarning)] == []
        assert res_prebuilt.metadata["clutter_skipped"] is False
        assert res_prebuilt.metadata["clutter_stack"] == [
            "esa_worldcover_2020",
            "eth_canopy_height_2020",
            "ghsl_built_h_anbh_2018_100m",
        ]

        # 4) analyze_profile on an offline profile without clutter_height_m samples configured default stack.
        offline_prof = manager.get_elevation_profile(
            36.10, 30.02, 36.10, 30.10, num_points=9
        )
        with warnings.catch_warnings(record=True) as offline_caught:
            warnings.simplefilter("always")
            res_offline = analyzer.analyze_profile(
                offline_prof, radio=radio_5800, tx_height_m=15.0, rx_height_m=5.0
            )
        assert [w for w in offline_caught if issubclass(w.category, UserWarning)] == []
        assert res_offline.metadata["clutter_skipped"] is False
        assert res_offline.metadata["clutter_stack"] == [
            "esa_worldcover_2020",
            "eth_canopy_height_2020",
            "ghsl_built_h_anbh_2018_100m",
        ]

        # 5) Guard: class_heights cannot be combined with clutter="global_stack".
        with pytest.raises(ValueError, match="class_heights"):
            PathProfileBuilder(manager, clutter="global_stack", class_heights={10: 15.0})

    def test_sample_snapshot_overlapping_tiles_mixed_crs_ghsl_zero_out_of_bounds(
        self, tmp_path
    ):
        bounds_4326 = (30.00, 36.00, 30.08, 36.10)
        bounds_3857 = transform_bounds(
            CRS.from_epsg(4326), CRS.from_epsg(3857), *bounds_4326
        )

        def tile(name, row, dtype, *, projected, nodata):
            return _write_geotiff(
                tmp_path / name,
                np.tile(np.array([row], dtype=dtype), (4, 1)),
                bounds=bounds_3857 if projected else bounds_4326,
                crs="EPSG:3857" if projected else "EPSG:4326",
                nodata=nodata,
            )

        # The first tile of each layer stores its nodata without declaring it.
        wc_tiles = [
            tile("wc_a.tif", [0, 50, 10, 50, 50, 0, 95, 80], np.uint8,
                 projected=False, nodata=None),
            tile("wc_b.tif", [10, 10, 10, 10, 10, 0, 10, 10], np.uint8,
                 projected=True, nodata=0),
        ]
        eth_tiles = [
            tile("eth_a.tif", [255, 255, 17, 255, 255, 255, 255, 255], np.uint8,
                 projected=False, nodata=None),
            tile("eth_b.tif", [21, 3, 3, 3, 3, 3, 255, 3], np.uint8,
                 projected=True, nodata=255),
        ]
        ghsl_tiles = [
            tile("ghsl_a.tif", [5.0, 0.0, 5.0, -9999.0, 8.25, 5.0, 5.0, 5.0],
                 np.float32, projected=False, nodata=-9999.0),
            tile("ghsl_b.tif", [12.5] * 8, np.float32, projected=True,
                 nodata=-9999.0),
        ]
        wc_handler = _StubRasterHandler(wc_tiles)
        eth_handler = _StubRasterHandler(eth_tiles)
        ghsl_handler = _StubRasterHandler(ghsl_tiles)
        source = GlobalStackClutterSource(
            worldcover_handler=wc_handler,
            eth_handler=eth_handler,
            ghsl_handler=ghsl_handler,
        )
        lons = np.append(np.arange(8, dtype=np.float64) * 0.01 + 30.005, 30.25)
        lats = np.full(9, 36.05, dtype=np.float64)

        sample = source.sample(lats, lons)

        np.testing.assert_array_equal(
            sample.clutter_heights_m,
            [21.0, 10.0, 17.0, 12.5, 8.25, 0.0, 15.0, 0.0, 0.0],
        )
        assert sample.land_cover_class.tolist() == [
            10, 50, 10, 50, 50, pd.NA, 95, 80, pd.NA
        ]
        for handler in (wc_handler, eth_handler, ghsl_handler):
            assert handler.processors
            for proc in handler.processors:
                assert not Path(proc._temp_dir).exists()

    def test_table2_only_mode_and_empty_coordinates_and_validation(self, tmp_path):
        wc_tif = _write_geotiff(
            tmp_path / "wc_t2.tif",
            np.tile(np.array([[10, 50, 95, 20, 80]], dtype=np.uint8), (4, 1)),
            bounds=(30.00, 36.00, 30.05, 36.10),
            nodata=0,
        )
        t2_source = GlobalStackClutterSource(
            worldcover_handler=_StubRasterHandler(wc_tif),
            use_eth_canopy=False,
            use_ghsl_buildings=False,
        )
        lons = np.arange(5, dtype=np.float64) * 0.01 + 30.005
        lats = np.full(5, 36.05, dtype=np.float64)
        sample = t2_source.sample(lats, lons)
        np.testing.assert_allclose(
            sample.clutter_heights_m, [15.0, 10.0, 15.0, 0.0, 0.0]
        )
        assert sample.source_name == "esa_worldcover_2020"
        assert t2_source.clutter_stack == ("esa_worldcover_2020",)
        assert sample.metadata["clutter_stack"] == ["esa_worldcover_2020"]

        # Empty coordinate arrays return empty ClutterSample without calling handlers.
        empty_handler = _StubRasterHandler(wc_tif)
        empty_source = GlobalStackClutterSource(worldcover_handler=empty_handler)
        empty_sample = empty_source.sample(np.array([]), np.array([]))
        assert len(empty_sample.clutter_heights_m) == 0
        assert len(empty_sample.land_cover_class) == 0
        assert empty_handler.calls == []

        # Conflicting disabled flags + explicit handlers fail fast.
        with pytest.raises(ValueError, match="use_eth_canopy"):
            GlobalStackClutterSource(
                eth_handler=_StubRasterHandler(None), use_eth_canopy=False
            )
        with pytest.raises(ValueError, match="use_ghsl_buildings"):
            GlobalStackClutterSource(
                ghsl_handler=_StubRasterHandler(None), use_ghsl_buildings=False
            )

    def test_clutter_default_raises_value_error_and_no_alias_exists(self, tmp_path):
        import gigaspatial.processing.rf as rf
        import gigaspatial.processing.rf.clutter as clutter_mod

        assert "GlobalStackClutterSource" in rf.__all__
        assert "DefaultClutterSource" not in rf.__all__
        assert not hasattr(rf, "DefaultClutterSource")
        assert not hasattr(clutter_mod, "DefaultClutterSource")

        manager = _make_srtm_manager(tmp_path)
        with pytest.raises(ValueError, match="global_stack"):
            PathProfileBuilder(manager, clutter="default")
        with pytest.raises(ValueError, match="global_stack"):
            LinkBudgetAnalyzer.from_manager(
                manager, propagation_model="p1812", clutter="default"
            )
        with pytest.raises(ValueError, match="global_stack"):
            clutter_mod.resolve_clutter_source("default")

    def test_global_stack_emits_experimental_warning_once_per_process(
        self, tmp_path, monkeypatch
    ):
        import gigaspatial.processing.rf.clutter as clutter_mod

        monkeypatch.setattr(clutter_mod, "_GLOBAL_STACK_WARNING_EMITTED", False)

        # Invalid arguments raise ValueError without consuming the once-per-process warning.
        with warnings.catch_warnings(record=True) as err_caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="use_eth_canopy"):
                GlobalStackClutterSource(
                    eth_handler=_StubRasterHandler(None), use_eth_canopy=False
                )
        assert [w for w in err_caught if issubclass(w.category, UserWarning)] == []

        # First valid construction emits exactly one UserWarning.
        with warnings.catch_warnings(record=True) as first_caught:
            warnings.simplefilter("always")
            GlobalStackClutterSource()
        first_user = [w for w in first_caught if issubclass(w.category, UserWarning)]
        assert len(first_user) == 1
        msg = str(first_user[0].message)
        assert "experimental" in msg.lower()
        assert "bare-earth" in msg.lower()
        assert "+13 dB" in msg
        assert "srtm" in msg.lower()
        assert "benchmarks/rf_p1812/results.md" in msg

        # Second construction (directly or via clutter="global_stack") stays silent.
        manager = _make_srtm_manager(tmp_path)
        with warnings.catch_warnings(record=True) as second_caught:
            warnings.simplefilter("always")
            GlobalStackClutterSource()
            PathProfileBuilder(manager, clutter="global_stack")
        assert [w for w in second_caught if issubclass(w.category, UserWarning)] == []



