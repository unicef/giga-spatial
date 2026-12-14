import io
import zipfile
from pathlib import Path
from typing import Optional, get_type_hints
from unittest.mock import MagicMock, patch

from pydantic import ValidationError
import numpy as np
import pandas as pd
import pytest

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.base import DownloadOptions
from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig, NasaSRTMDownloader
from gigaspatial.processing.elevation.los_analyzer import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    LOSResult,
)
from gigaspatial.processing.elevation.srtm_manager import SRTMManager


def _create_synthetic_srtm3_zip(
    tile_stem: str = "N36E030",
    elevation_matrix: Optional[np.ndarray] = None,
) -> bytes:
    """Create in-memory bytes for a synthetic 1201x1201 SRTM-3 tile."""
    if elevation_matrix is None:
        matrix = np.full((1201, 1201), 100, dtype=">i2")
    else:
        matrix = np.asarray(elevation_matrix, dtype=">i2")
    hgt_bytes = matrix.tobytes()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{tile_stem}.hgt", hgt_bytes)
    return buf.getvalue()


def test_nasa_srtm_downloader_accepts_optional_options():
    downloader = NasaSRTMDownloader()
    tile_info = {
        "tile_id": "N36E030",
        "tile_url": "https://example.test/N36E030.zip",
    }

    with patch("gigaspatial.handlers.nasa.srtm.stream_to_store") as mock_stream:
        # Call with 1 argument (options omitted)
        downloader.download_data_unit(tile_info)
        assert mock_stream.call_count == 1
        assert mock_stream.call_args.kwargs["show_progress"] is True

        # Call with 2 arguments (explicit options)
        downloader.download_data_unit(
            tile_info, DownloadOptions(show_progress=False)
        )
        assert mock_stream.call_count == 2
        assert mock_stream.call_args.kwargs["show_progress"] is False


def test_srtm_manager_passes_options_to_downloader(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    mock_downloader = MagicMock()
    mock_downloader.config._tile_name.return_value = "N36E030"
    mock_downloader.config.get_tile_url.return_value = "https://example.test/N36E030.zip"
    mock_downloader.options_type = DownloadOptions
    mock_downloader.data_store = store

    # Mock download_data_unit to write the synthetic zip into tmp_path
    def _fake_download(tile_info, options=None):
        out_path = tmp_path / "N36E030.SRTMGL1.hgt.zip"
        out_path.write_bytes(_create_synthetic_srtm3_zip("N36E030"))
        return out_path

    mock_downloader.download_data_unit.side_effect = _fake_download

    manager = SRTMManager(
        srtm_directory=tmp_path, downloader=mock_downloader, data_store=store
    )
    elev = manager.get_elevation(36.5, 30.5)

    assert elev == pytest.approx(100.0)
    assert mock_downloader.download_data_unit.call_count == 1
    args, kwargs = mock_downloader.download_data_unit.call_args
    assert args[0]["tile_id"] == "N36E030"
    # Verify options is passed with show_progress=False
    options = kwargs.get("options") or (args[1] if len(args) > 1 else None)
    assert isinstance(options, DownloadOptions)
    assert options.show_progress is False


def test_los_analyzer_auto_download_e2e(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    config = NasaSRTMConfig(base_path=tmp_path)
    downloader = NasaSRTMDownloader(config=config, data_store=store)

    def _fake_stream(tile_url, target_path, data_store, **kwargs):
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(_create_synthetic_srtm3_zip("N36E030"))
        return target_path

    with patch("gigaspatial.handlers.nasa.srtm.stream_to_store", side_effect=_fake_stream):
        analyzer = LOSAnalyzer(
            srtm_directory=tmp_path, downloader=downloader, data_store=store
        )
        result = analyzer.analyze(
            start_lat=36.0,
            start_lon=30.0,
            end_lat=36.01,
            end_lon=30.01,
            tx_height_m=20.0,
            rx_height_m=10.0,
            frequency_mhz=5800.0,
            num_points=50,
        )

        assert isinstance(result, LOSResult)
        assert result.is_visual_los is True
        summary = result.summary()
        assert "is_highly_available" in summary
        assert "margin_median_m" in summary


def test_los_config_forbids_unknown_kwargs():
    with pytest.raises(ValidationError):
        LOSAnalyzerConfig(unknown_option=1.23)


def test_los_config_rejects_effective_earth_factor_naming_k_factor_median():
    with pytest.raises(ValueError, match="k_factor_median"):
        LOSAnalyzerConfig(effective_earth_factor=1.0)


def test_los_analyzer_forwards_config_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="k_factor_median"):
        LOSAnalyzer(srtm_directory=tmp_path, effective_earth_factor=1.0)

    with pytest.raises(ValidationError):
        LOSAnalyzer(srtm_directory=tmp_path, k_factor_typo=1.33)


def test_los_config_k_factors_defaults_to_fixed_and_accepts_itu_r_p453():
    default_cfg = LOSAnalyzerConfig()
    assert default_cfg.k_factors == "fixed"
    assert default_cfg.k_factor_median == pytest.approx(4.0 / 3.0)
    assert default_cfg.k_factor_min == pytest.approx(0.6)

    p453_cfg = LOSAnalyzerConfig(k_factors="itu-r-p453")
    assert p453_cfg.k_factors == "itu-r-p453"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_factors": "itu-r-p453", "k_factor_median": 1.5},
        {"k_factors": "itu-r-p453", "k_factor_min": 0.7},
        {"k_factors": "itu-r-p453", "k_factor_median": 4.0 / 3.0},
        {"k_factors": "itu-r-p453", "k_factor_min": 0.6},
        {"k_factors": "itu-r-p453", "k_factor_median": 1.2, "k_factor_min": 0.8},
    ],
)
def test_los_config_rejects_itu_r_p453_with_explicit_k_factor_overrides(kwargs):
    with pytest.raises(ValueError):
        LOSAnalyzerConfig(**kwargs)


def _make_flat_profile(
    total_distance_km: float = 10.0,
    start_lat: float = 70.0,
    end_lat: float = 70.0,
    start_lon: float = 10.0,
    end_lon: float = 10.1,
    elevation_m: float = 100.0,
    num_points: int = 51,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "distance_km": np.linspace(0.0, total_distance_km, num_points),
            "latitude": np.linspace(start_lat, end_lat, num_points),
            "longitude": np.linspace(start_lon, end_lon, num_points),
            "elevation": np.full(num_points, elevation_m, dtype=float),
        }
    )


def test_los_result_is_highly_available_annotation_and_none_without_frequency(tmp_path):
    hints = get_type_hints(LOSResult.is_highly_available.fget)
    assert hints["return"] == Optional[bool]

    analyzer = LOSAnalyzer(srtm_directory=tmp_path)
    result = analyzer.analyze_profile(_make_flat_profile(), frequency_mhz=None)
    assert result.is_highly_available is None


def test_los_analyzer_fixed_k_factors_remain_default_and_recorded_on_result(tmp_path):
    analyzer = LOSAnalyzer(srtm_directory=tmp_path)
    profile = _make_flat_profile(total_distance_km=10.0, start_lat=70.0, end_lat=70.0)
    result = analyzer.analyze_profile(profile, tx_height_m=30.0, rx_height_m=30.0)

    assert result.k_factor_median == pytest.approx(4.0 / 3.0)
    assert result.k_factor_min == pytest.approx(0.6)
    summary = result.summary()
    assert summary["k_factor_median"] == pytest.approx(4.0 / 3.0)
    assert summary["k_factor_min"] == pytest.approx(0.6)

    mid = len(profile) // 2
    assert result.profile["earth_correction_median_m"].iloc[mid] == pytest.approx(
        1.47151154, rel=1e-6
    )
    assert result.profile["earth_correction_worst_case_m"].iloc[mid] == pytest.approx(
        3.27002564, rel=1e-6
    )
    assert result.elevation_angle_deg == pytest.approx(-0.03372456, rel=1e-5)


def test_los_analyzer_itu_r_p453_resolves_midpoint_k_factors_and_applies_to_geometry(
    tmp_path, monkeypatch
):
    from gigaspatial.processing.elevation import refractivity

    # Force deterministic offline climate-zone LUT regardless of whether itur is installed
    monkeypatch.setattr(refractivity, "_HAS_ITUR", False)

    analyzer = LOSAnalyzer(srtm_directory=tmp_path, k_factors="itu-r-p453")
    # 10 km polar path: dn1=27 -> k_median ~ 1.207754, short path (<=15 km) -> k_min = 0.8
    profile = _make_flat_profile(total_distance_km=10.0, start_lat=70.0, end_lat=70.0)
    result = analyzer.analyze_profile(profile, tx_height_m=30.0, rx_height_m=30.0)

    expected_k_median = 1.207754265486127
    expected_k_min = 0.8

    assert result.k_factor_median == pytest.approx(expected_k_median, rel=1e-6)
    assert result.k_factor_min == pytest.approx(expected_k_min)
    summary = result.summary()
    assert summary["k_factor_median"] == pytest.approx(expected_k_median, rel=1e-6)
    assert summary["k_factor_min"] == pytest.approx(expected_k_min)

    mid = len(profile) // 2
    assert result.profile["earth_correction_median_m"].iloc[mid] == pytest.approx(
        1.62451538, rel=1e-6
    )
    assert result.profile["earth_correction_worst_case_m"].iloc[mid] == pytest.approx(
        2.45251923, rel=1e-6
    )
    assert result.elevation_angle_deg == pytest.approx(-0.03723115, rel=1e-5)


def test_los_analyzer_itu_r_p453_uses_profile_midpoint_not_endpoints(
    tmp_path, monkeypatch
):
    from gigaspatial.processing.elevation import refractivity

    monkeypatch.setattr(refractivity, "_HAS_ITUR", False)
    analyzer = LOSAnalyzer(srtm_directory=tmp_path, k_factors="itu-r-p453")

    # Starts in temperate (58 deg), midpoint in polar (62 deg), ends in polar (66 deg)
    polar_mid_profile = _make_flat_profile(
        total_distance_km=25.0, start_lat=58.0, end_lat=66.0, num_points=20
    )
    polar_res = analyzer.analyze_profile(polar_mid_profile)
    # Polar dn1=27 -> k_median ~ 1.207754; 25 km (15 < d <= 50) -> k_min = 0.7
    assert polar_res.k_factor_median == pytest.approx(1.207754265486127, rel=1e-6)
    assert polar_res.k_factor_min == pytest.approx(0.7)

    # Starts in temperate (50 deg), midpoint in temperate (56 deg), ends in polar (62 deg)
    temp_mid_profile = _make_flat_profile(
        total_distance_km=60.0, start_lat=50.0, end_lat=62.0, num_points=20
    )
    temp_res = analyzer.analyze_profile(temp_mid_profile)
    # Temperate dn1=40 -> k_median = 1/(1 - 6371*40e-6) = 1.3419936657; >50 km -> k_min = 0.6
    assert temp_res.k_factor_median == pytest.approx(1.3419936657, rel=1e-6)
    assert temp_res.k_factor_min == pytest.approx(0.6)


def test_los_analyzer_itu_r_p453_negates_negative_itur_dn1(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gigaspatial.processing.elevation import refractivity

    fake_itur = SimpleNamespace(
        models=SimpleNamespace(
            itu453=SimpleNamespace(
                DN1=lambda lat, lon, p=50: SimpleNamespace(value=-37.6)
            )
        )
    )
    monkeypatch.setattr(refractivity, "_HAS_ITUR", True)
    monkeypatch.setattr(refractivity, "itur", fake_itur)

    analyzer = LOSAnalyzer(srtm_directory=tmp_path, k_factors="itu-r-p453")
    profile = _make_flat_profile(
        total_distance_km=10.0,
        start_lat=52.98,
        end_lat=52.98,
        start_lon=-0.02,
        end_lon=0.10,
    )
    result = analyzer.analyze_profile(profile, tx_height_m=30.0, rx_height_m=30.0)

    # ΔN₁ = +37.6 N-units/km -> k_median = 1 / (1 - 6371 * 37.6e-6) = 1.31501016...
    assert result.k_factor_median == pytest.approx(1.31501016, rel=1e-6)
    assert result.k_factor_min == pytest.approx(0.8)


def _make_peaked_profile(
    peak_elevation_m: float,
    total_distance_km: float = 10.0,
    num_points: int = 51,
) -> pd.DataFrame:
    profile = _make_flat_profile(
        total_distance_km=total_distance_km,
        start_lat=36.0,
        end_lat=36.0,
        start_lon=30.0,
        end_lon=30.1,
        elevation_m=0.0,
        num_points=num_points,
    )
    profile.loc[num_points // 2, "elevation"] = peak_elevation_m
    return profile


def test_los_analyzer_clear_path_keeps_knife_edge_loss_none(tmp_path):
    analyzer = LOSAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    result = analyzer.analyze_profile(
        _make_peaked_profile(peak_elevation_m=0.0),
        tx_height_m=50.0,
        rx_height_m=50.0,
        frequency_mhz=3000.0,
    )

    assert result.passes_worst_case_clearance is True
    assert result.knife_edge_loss_worst_case_db is None
    assert result.summary()["knife_edge_loss_worst_case_db"] is None


@pytest.mark.parametrize(
    ("peak_elevation_m", "expected_loss_db"),
    [
        # 10 km path, 3000 MHz (lambda = 0.1 m), TX/RX at 50 m AMSL, midpoint peak:
        (45.0, 2.188547),   # -0.7 < nu <= 0  (nu = -0.4472)
        (50.0, 6.020600),   # grazing LOS     (nu = 0.0)
        (56.0, 10.448881),  # 0 < nu <= 1     (nu = 0.5367)
        (70.0, 18.358709),  # 1 < nu <= 2.4   (nu = 1.7889)
        (90.0, 24.028505),  # nu > 2.4        (nu = 3.5777)
    ],
)
def test_los_analyzer_obstructed_knife_edge_loss_is_positive_attenuation(
    tmp_path, peak_elevation_m, expected_loss_db
):
    analyzer = LOSAnalyzer(srtm_directory=tmp_path, apply_earth_curvature=False)
    result = analyzer.analyze_profile(
        _make_peaked_profile(peak_elevation_m=peak_elevation_m),
        tx_height_m=50.0,
        rx_height_m=50.0,
        frequency_mhz=3000.0,
    )

    assert result.passes_worst_case_clearance is False
    assert result.knife_edge_loss_worst_case_db is not None
    assert result.knife_edge_loss_worst_case_db > 0.0
    assert result.knife_edge_loss_worst_case_db == pytest.approx(
        expected_loss_db, abs=1e-4
    )
    assert result.summary()["knife_edge_loss_worst_case_db"] == pytest.approx(
        round(expected_loss_db, 2)
    )


@pytest.mark.parametrize(
    ("zone_number", "expected_mid_radius_m"),
    [
        # 10 km path at 3000 MHz (lambda = 0.1 m): r_n = sqrt(n * 0.1 * 5000 * 5000 / 10000)
        (1, 15.8113883),  # sqrt(250); differs from inline 17.32 approximation (15.8109245)
        (2, 22.3606798),  # sqrt(500)
    ],
)
def test_los_analyzer_fresnel_radius_uses_exact_wavelength_formula(
    tmp_path, zone_number, expected_mid_radius_m
):
    analyzer = LOSAnalyzer(
        srtm_directory=tmp_path,
        apply_earth_curvature=False,
        fresnel_zone_number=zone_number,
    )
    profile = _make_flat_profile(total_distance_km=10.0, num_points=51)
    result = analyzer.analyze_profile(
        profile, tx_height_m=50.0, rx_height_m=50.0, frequency_mhz=3000.0
    )

    radii = result.profile["fresnel_radius_m"]
    assert radii.iloc[0] == 0.0
    assert radii.iloc[-1] == 0.0
    assert radii.iloc[len(profile) // 2] == pytest.approx(
        expected_mid_radius_m, rel=1e-6
    )


def test_los_as_bridge_filter_filters_clear_and_obstructed_candidates(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    elev = np.full((1201, 1201), 100, dtype=">i2")
    # Place a 300 m ridge blocking lat ~36.50 along lon ~30.05, leaving lat ~36.10 flat.
    elev[540:661, 55:66] = 300
    (tmp_path / "N36E030.hgt.zip").write_bytes(_create_synthetic_srtm3_zip("N36E030", elev))

    analyzer = LOSAnalyzer(srtm_directory=tmp_path, data_store=store)
    bridge_filter = analyzer.as_bridge_filter(
        tx_height_m=20.0,
        rx_height_m=20.0,
        frequency_mhz=5800.0,
        require_worst_case=True,
        num_points=60,
    )

    candidates = pd.DataFrame(
        {
            "u": ["west_flat", "west_ridge"],
            "v": ["east_flat", "east_ridge"],
            "start_lat": [36.10, 36.50],
            "start_lon": [30.01, 30.01],
            "end_lat": [36.10, 36.50],
            "end_lon": [30.09, 30.09],
            "length": [7200.0, 7200.0],
        }
    )

    mask = bridge_filter(candidates)
    assert isinstance(mask, np.ndarray)
    assert mask.ndim == 1
    assert mask.dtype == np.bool_
    assert mask.tolist() == [True, False]

    empty_mask = bridge_filter(candidates.iloc[:0])
    assert isinstance(empty_mask, np.ndarray)
    assert empty_mask.dtype == np.bool_
    assert len(empty_mask) == 0


def test_los_as_bridge_filter_require_worst_case_flag_with_and_without_frequency(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    (tmp_path / "N36E030.hgt.zip").write_bytes(_create_synthetic_srtm3_zip("N36E030"))
    analyzer = LOSAnalyzer(srtm_directory=tmp_path, data_store=store)

    # ~30 km flat path at lat 36.5 (lon 30.05 to 30.38):
    # At 5800 MHz with 36 m masts, median clearance (k=4/3, 100% F1) passes while
    # worst-case clearance (k=0.6, 60% F1) fails due to Earth bulge.
    long_candidate = pd.DataFrame(
        {
            "u": ["A"],
            "v": ["B"],
            "start_lat": [36.50],
            "start_lon": [30.05],
            "end_lat": [36.50],
            "end_lon": [30.38],
            "length": [29500.0],
        }
    )
    strict_rf = analyzer.as_bridge_filter(
        tx_height_m=36.0, rx_height_m=36.0, frequency_mhz=5800.0, require_worst_case=True, num_points=60
    )
    median_rf = analyzer.as_bridge_filter(
        tx_height_m=36.0, rx_height_m=36.0, frequency_mhz=5800.0, require_worst_case=False, num_points=60
    )
    assert strict_rf(long_candidate).tolist() == [False]
    assert median_rf(long_candidate).tolist() == [True]

    # Without frequency (visual LOS only), 20 m masts clear median bulge (~13 m)
    # but fail worst-case bulge (~29 m).
    strict_vis = analyzer.as_bridge_filter(
        tx_height_m=20.0, rx_height_m=20.0, frequency_mhz=None, require_worst_case=True, num_points=60
    )
    median_vis = analyzer.as_bridge_filter(
        tx_height_m=20.0, rx_height_m=20.0, frequency_mhz=None, require_worst_case=False, num_points=60
    )
    assert strict_vis(long_candidate).tolist() == [False]
    assert median_vis(long_candidate).tolist() == [True]


def test_los_as_bridge_filter_validates_arguments_and_dataframe(tmp_path):
    analyzer = LOSAnalyzer(srtm_directory=tmp_path)
    with pytest.raises(ValueError, match="tx_height_m"):
        analyzer.as_bridge_filter(tx_height_m=-1.0)
    with pytest.raises(ValueError, match="rx_height_m"):
        analyzer.as_bridge_filter(rx_height_m=-5.0)
    with pytest.raises(ValueError, match="frequency_mhz"):
        analyzer.as_bridge_filter(frequency_mhz=0.0)
    with pytest.raises(ValueError, match="num_points"):
        analyzer.as_bridge_filter(num_points=1)
    with pytest.raises(TypeError, match="require_worst_case"):
        analyzer.as_bridge_filter(require_worst_case="yes")  # type: ignore[arg-type]

    fn = analyzer.as_bridge_filter()
    with pytest.raises(TypeError, match="DataFrame"):
        fn([{"start_lat": 36.1}])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required columns"):
        fn(pd.DataFrame({"start_lat": [36.1], "start_lon": [30.1]}))
