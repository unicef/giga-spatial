"""Offline unit tests for benchmarks/rf_p1812/ofcom_accuracy.py."""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zipfile

import numpy as np
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "rf_p1812" / "ofcom_accuracy.py"
)


@pytest.fixture(scope="module")
def ofcom() -> ModuleType:
    module_name = "_rf_p1812_ofcom_benchmark"
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, (
        f"Expected benchmark script at {_SCRIPT_PATH}"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _write_synthetic_ofcom_csv(
    path: Path,
    *,
    site_name: str = "Merthyr",
    tx_lat: float = 51.7575,
    tx_lon: float = -3.4494,
    frequency_mhz: float = 915.95,
    tx_height_m: float = 17.0,
    adjusted_eirp_dbm: float = 47.3,
    rx_height_m: float = 1.5,
    noise_floor_dbm: float = -124.0,
    rows: list[tuple[str, str, float, float, float]],
) -> Path:
    lines = [
        f"Site name: {site_name} ,,,,",
        f"Site latitude (deg): {tx_lat} ,,,,",
        f"Site longitude (deg): {tx_lon} ,,,,",
        f"Frequency (MHz): {frequency_mhz} ,,,,",
        f"Tx antenna height (m): {tx_height_m:g} ,,,,",
        f"Adjusted e.i.r.p. (dBm): {adjusted_eirp_dbm} ,,,,",
        f"Rx antenna height (m): {rx_height_m:g} ,,,,",
        f"System noise floor (dBm): {noise_floor_dbm:g} ,,,,",
        f"Number of records: {len(rows)} ,,,,",
        "Date (dd.mm.yyyy), Time (hh:mm:ss), Rx Latitude (deg), Rx Longitude (deg), Local mean measurement (dBm) ",
    ]
    for date_str, time_str, rx_lat, rx_lon, rx_dbm in rows:
        lines.append(f"{date_str}, {time_str},{rx_lat},{rx_lon},{rx_dbm}")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return path


def test_load_ofcom_measurements_parses_header_computes_loss_and_filters(ofcom, tmp_path):
    csv_path = _write_synthetic_ofcom_csv(
        tmp_path / "merthyr915.csv",
        site_name="Merthyr",
        tx_lat=51.7575,
        tx_lon=-3.4494,
        frequency_mhz=915.95,
        tx_height_m=17.0,
        adjusted_eirp_dbm=47.3,
        rx_height_m=1.5,
        noise_floor_dbm=-124.0,
        rows=[
            # ~0.11 km north of TX -> dropped by min_distance_km=0.25
            ("01.09.2017", "09:18:11", 51.7585, -3.4494, -40.0),
            # ~1.11 km north, below raw noise floor (-124.0) -> dropped
            ("01.09.2017", "09:18:16", 51.7675, -3.4494, -124.5),
            # ~2.22 km north, above raw noise floor but below +6 dB margin (-118.0)
            ("01.09.2017", "09:18:20", 51.7775, -3.4494, -121.0),
            # ~3.34 km north, exactly at +6 dB threshold (-118.0) -> kept
            ("01.09.2017", "09:18:23", 51.7875, -3.4494, -118.0),
            # ~5.56 km north, strong valid signal -> kept
            ("01.09.2017", "09:18:25", 51.8075, -3.4494, -70.2),
        ],
    )

    dataset = ofcom.load_ofcom_measurements(csv_path)

    assert dataset.metadata.site_name == "Merthyr"
    assert dataset.metadata.tx_lat == pytest.approx(51.7575)
    assert dataset.metadata.tx_lon == pytest.approx(-3.4494)
    assert dataset.metadata.frequency_mhz == pytest.approx(915.95)
    assert dataset.metadata.tx_height_m == pytest.approx(17.0)
    assert dataset.metadata.adjusted_eirp_dbm == pytest.approx(47.3)
    assert dataset.metadata.rx_height_m == pytest.approx(1.5)
    assert dataset.metadata.noise_floor_dbm == pytest.approx(-124.0)
    assert dataset.metadata.declared_records == 5

    assert dataset.total_rows == 5
    assert dataset.noise_threshold_dbm == pytest.approx(-118.0)
    assert dataset.min_distance_km == pytest.approx(0.25)
    assert dataset.dropped_short_distance == 1
    assert dataset.dropped_noise_floor == 2
    assert dataset.dropped_invalid == 0
    assert dataset.valid_count == 2
    # Basic transmission loss = Adjusted e.i.r.p. - Local mean measurement
    assert dataset.measured_loss_db == pytest.approx(np.array([165.3, 117.5]))
    assert np.all(dataset.distances_km >= 0.25)

    # With noise_margin_db=0.0, only measurements strictly below CSV noise floor (-124) drop.
    raw_dataset = ofcom.load_ofcom_measurements(csv_path, noise_margin_db=0.0)
    assert raw_dataset.noise_threshold_dbm == pytest.approx(-124.0)
    assert raw_dataset.valid_count == 3
    assert raw_dataset.dropped_noise_floor == 1
    assert raw_dataset.measured_loss_db == pytest.approx(np.array([168.3, 165.3, 117.5]))


def test_load_ofcom_measurements_uses_5850_adjusted_eirp_directly_and_rejects_malformed_header(
    ofcom, tmp_path
):
    csv_5850 = _write_synthetic_ofcom_csv(
        tmp_path / "boston5850.csv",
        site_name="Boston",
        tx_lat=52.9267,
        tx_lon=-0.18293,
        frequency_mhz=5850.0,
        adjusted_eirp_dbm=92.6,
        noise_floor_dbm=-91.0,
        rows=[
            ("22.03.2018", "09:33:40", 52.929381, -0.162307, -24.7),
        ],
    )
    dataset = ofcom.load_ofcom_measurements(csv_5850)
    assert dataset.valid_count == 1
    # 92.6 - (-24.7) = 117.3 dB (Adjusted e.i.r.p. already folds in Rx path gain/LNA)
    assert dataset.measured_loss_db[0] == pytest.approx(117.3)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("Site name: Boston,,,,\nnot enough header rows\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        ofcom.load_ofcom_measurements(bad_csv)


def test_stratified_distance_sample_balances_strata_is_deterministic_and_handles_edges(
    ofcom, tmp_path
):
    # 200 near points (~1 km), 40 mid points (~10 km), 10 far points (~19 km)
    rows: list[tuple[str, str, float, float, float]] = []
    tx_lat, tx_lon = 52.9267, -0.18293
    for i in range(200):
        rows.append(("13.02.2018", "10:00:00", tx_lat + 0.008 + i * 1e-5, tx_lon, -60.0 - i * 0.01))
    for i in range(40):
        rows.append(("13.02.2018", "10:10:00", tx_lat + 0.090 + i * 2e-4, tx_lon, -80.0 - i * 0.05))
    for i in range(10):
        rows.append(("13.02.2018", "10:20:00", tx_lat + 0.170 + i * 5e-4, tx_lon, -95.0 - i * 0.1))

    csv_path = _write_synthetic_ofcom_csv(
        tmp_path / "boston915.csv",
        site_name="Boston",
        tx_lat=tx_lat,
        tx_lon=tx_lon,
        rows=rows,
    )
    dataset = ofcom.load_ofcom_measurements(csv_path)
    assert dataset.valid_count == 250

    sample_a = ofcom.stratified_distance_sample(dataset, n_samples=30, n_bins=5, seed=42)
    sample_b = ofcom.stratified_distance_sample(dataset, n_samples=30, n_bins=5, seed=42)
    sample_other = ofcom.stratified_distance_sample(dataset, n_samples=30, n_bins=5, seed=99)

    assert sample_a.count == 30
    assert np.array_equal(sample_a.rx_lats, sample_b.rx_lats)
    assert np.array_equal(sample_a.measured_loss_db, sample_b.measured_loss_db)
    assert not np.array_equal(sample_a.rx_lats, sample_other.rx_lats)

    # With 3 populated distance bands (near, mid, far) and quota 30, each gets 10 samples.
    assert int(np.count_nonzero(sample_a.distances_km < 5.0)) == 10
    assert int(np.count_nonzero((sample_a.distances_km >= 5.0) & (sample_a.distances_km < 15.0))) == 10
    assert int(np.count_nonzero(sample_a.distances_km >= 15.0)) == 10
    assert sum(sample_a.bin_counts) == 30
    # Selected points are distinct (no duplicates)
    assert len(set(sample_a.rx_lats.tolist())) == 30

    # When valid_count <= n_samples, all valid records are kept.
    full = ofcom.stratified_distance_sample(dataset, n_samples=1000, n_bins=10, seed=0)
    assert full.count == 250

    # Equal-distance edge case does not divide by zero.
    equal_rows = [
        ("13.02.2018", "10:00:00", tx_lat + 0.01, tx_lon, -65.0 - i * 0.1)
        for i in range(12)
    ]
    equal_csv = _write_synthetic_ofcom_csv(
        tmp_path / "equal.csv",
        site_name="Boston",
        tx_lat=tx_lat,
        tx_lon=tx_lon,
        rows=equal_rows,
    )
    equal_ds = ofcom.load_ofcom_measurements(equal_csv)
    equal_sample = ofcom.stratified_distance_sample(equal_ds, n_samples=5, n_bins=10, seed=0)
    assert equal_sample.count == 5

    with pytest.raises(ValueError, match="n_samples"):
        ofcom.stratified_distance_sample(dataset, n_samples=0)
    with pytest.raises(ValueError, match="n_bins"):
        ofcom.stratified_distance_sample(dataset, n_samples=10, n_bins=0)


def test_compute_accuracy_metrics_and_frequency_review_targets(ofcom):
    measured = np.array([100.0, 110.0, 120.0, 130.0, 140.0])
    predicted = np.array([96.0, 108.0, 120.0, 134.0, 132.0])

    metrics = ofcom.compute_accuracy_metrics(predicted, measured, frequency_mhz=915.95)
    assert metrics.sample_count == 5
    assert metrics.mean_bias_db == pytest.approx(-2.0)
    assert metrics.rmse_db == pytest.approx(np.sqrt(20.0))
    assert metrics.mae_db == pytest.approx(3.6)
    assert metrics.p90_abs_error_db == pytest.approx(6.4)
    assert metrics.rmse_target_db == pytest.approx(15.0)
    assert metrics.bias_min_db == pytest.approx(-10.0)
    assert metrics.bias_max_db == pytest.approx(6.0)
    assert metrics.meets_rmse_target is True
    assert metrics.meets_bias_target is True
    assert metrics.meets_targets is True

    # 15.5 dB RMSE fails 915 MHz target (<= 15.0 dB) but passes 5850 MHz target (<= 16.0 dB).
    meas_split = np.array([100.0, 100.0])
    pred_split = np.array([115.5, 84.5])
    m915 = ofcom.compute_accuracy_metrics(pred_split, meas_split, frequency_mhz=915.95)
    m5850 = ofcom.compute_accuracy_metrics(pred_split, meas_split, frequency_mhz=5850.0)
    assert m915.rmse_db == pytest.approx(15.5)
    assert m915.mean_bias_db == pytest.approx(0.0)
    assert m915.meets_rmse_target is False
    assert m915.meets_bias_target is True
    assert m915.meets_targets is False
    assert m5850.rmse_target_db == pytest.approx(16.0)
    assert m5850.meets_rmse_target is True
    assert m5850.meets_targets is True

    # Positive bias beyond +6.0 dB fails bias target even with low RMSE.
    pred_hi_bias = np.array([107.0, 107.0])
    m_bias = ofcom.compute_accuracy_metrics(pred_hi_bias, meas_split, frequency_mhz=915.95)
    assert m_bias.mean_bias_db == pytest.approx(7.0)
    assert m_bias.meets_rmse_target is True
    assert m_bias.meets_bias_target is False
    assert m_bias.meets_targets is False

    with pytest.raises(ValueError, match="empty"):
        ofcom.compute_accuracy_metrics(np.array([]), np.array([]), frequency_mhz=915.95)
    with pytest.raises(ValueError, match="shape"):
        ofcom.compute_accuracy_metrics(np.array([100.0]), np.array([100.0, 101.0]), frequency_mhz=915.95)
    with pytest.raises(ValueError, match="finite"):
        ofcom.compute_accuracy_metrics(np.array([np.nan]), np.array([100.0]), frequency_mhz=915.95)


def _write_synthetic_srtm_tile(
    srtm_dir: Path,
    *,
    tile_stem: str = "N52W001",
    resolution: str = "90m",
    elevation_m: int = 25,
    ridge_height_m: int = 0,
    void_cell: tuple[int, int] | None = None,
) -> Path:
    size = 3601 if resolution == "30m" else 1201
    product = "SRTMGL1" if resolution == "30m" else "SRTMGL3"
    grid = np.full((size, size), elevation_m, dtype=">i2")
    if ridge_height_m > 0:
        mid = size // 2
        grid[mid - 5 : mid + 5, :] = elevation_m + ridge_height_m
    if void_cell is not None:
        grid[void_cell[0], void_cell[1]] = -32768

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{tile_stem}.hgt", grid.tobytes())
    srtm_dir.mkdir(parents=True, exist_ok=True)
    out = srtm_dir / f"{tile_stem}.{product}.hgt.zip"
    out.write_bytes(buf.getvalue())
    return out


def _install_fake_itur(monkeypatch: pytest.MonkeyPatch, dn1_value: float = -37.61) -> None:
    fake_itu453 = ModuleType("itur.models.itu453")

    class _Qty:
        def __init__(self, val: float) -> None:
            self.value = val

    fake_itu453.DN1 = lambda lat, lon, p=50: _Qty(dn1_value)  # type: ignore[attr-defined]
    fake_models = ModuleType("itur.models")
    fake_models.itu453 = fake_itu453  # type: ignore[attr-defined]
    fake_itur = ModuleType("itur")
    fake_itur.models = fake_models  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "itur", fake_itur)
    monkeypatch.setitem(sys.modules, "itur.models", fake_models)
    monkeypatch.setitem(sys.modules, "itur.models.itu453", fake_itu453)


def test_extract_elevation_profile_uses_native_30m_and_90m_spacing_and_handles_voids(
    ofcom, tmp_path
):
    srtm_30_dir = tmp_path / "srtm30"
    srtm_90_dir = tmp_path / "srtm90"
    _write_synthetic_srtm_tile(srtm_30_dir, tile_stem="N52W001", resolution="30m", elevation_m=30)
    # Place a single void cell midway along lat ~52.50, lon ~-0.50 (row 600, col 600)
    _write_synthetic_srtm_tile(
        srtm_90_dir,
        tile_stem="N52W001",
        resolution="90m",
        elevation_m=30,
        void_cell=(600, 600),
    )

    mgr_30 = ofcom.create_srtm_manager(srtm_30_dir, resolution="30m")
    mgr_90 = ofcom.create_srtm_manager(srtm_90_dir, resolution="90m")

    # ~1.8 km path centered near (52.50, -0.50)
    d30, h30 = ofcom.extract_elevation_profile(
        mgr_30, 52.492, -0.50, 52.508, -0.50, resolution="30m", allow_download=False
    )
    d90, h90 = ofcom.extract_elevation_profile(
        mgr_90, 52.492, -0.50, 52.508, -0.50, resolution="90m", allow_download=False
    )

    assert d30[0] == pytest.approx(0.0)
    assert d90[0] == pytest.approx(0.0)
    assert np.all(np.diff(d30) > 0.0)
    assert np.all(np.diff(d90) > 0.0)
    assert d30[-1] == pytest.approx(d90[-1], abs=0.01)
    # Native 30 m profile has roughly 3x the sample density of 90 m.
    assert 55 <= len(d30) <= 65
    assert 18 <= len(d90) <= 24
    assert np.all(np.isfinite(h30))
    assert np.all(np.isfinite(h90))
    assert h30 == pytest.approx(np.full_like(h30, 30.0))
    assert h90 == pytest.approx(np.full_like(h90, 30.0))

    # Mismatched SRTM tile resolution in --srtm-dir is rejected rather than silently mislabeled.
    with pytest.raises(ValueError, match="resolution mismatch"):
        ofcom.create_srtm_manager(srtm_90_dir, resolution="30m")


def _setup_minimal_boston_fixture(tmp_path: Path) -> tuple[Path, Path]:
    ofcom_dir = tmp_path / "ofcom"
    ofcom_dir.mkdir(exist_ok=True)
    srtm_dir = tmp_path / "srtm90"
    _write_synthetic_srtm_tile(
        srtm_dir, tile_stem="N52W001", resolution="90m", elevation_m=20
    )
    tx_lat, tx_lon = 52.50, -0.50
    _write_synthetic_ofcom_csv(
        ofcom_dir / "boston915.csv",
        site_name="Boston",
        tx_lat=tx_lat,
        tx_lon=tx_lon,
        frequency_mhz=915.95,
        adjusted_eirp_dbm=47.3,
        noise_floor_dbm=-124.0,
        rows=[
            ("13.02.2018", "10:00:00", tx_lat + 0.005 * i, tx_lon, -55.0 - 3.0 * i)
            for i in range(1, 9)
        ],
    )
    return ofcom_dir, srtm_dir


def test_run_ofcom_benchmark_end_to_end_reuses_srtm_manager_and_compares_dn_modes(
    ofcom, tmp_path, monkeypatch
):
    _install_fake_itur(monkeypatch, dn1_value=-37.61)

    ofcom_dir, srtm_dir = _setup_minimal_boston_fixture(tmp_path)
    tx_lat, tx_lon = 52.50, -0.50
    _write_synthetic_ofcom_csv(
        ofcom_dir / "boston5850.csv",
        site_name="Boston",
        tx_lat=tx_lat,
        tx_lon=tx_lon,
        frequency_mhz=5850.0,
        adjusted_eirp_dbm=92.6,
        noise_floor_dbm=-91.0,
        rows=[
            ("22.03.2018", "10:00:00", tx_lat + 0.005 * i, tx_lon, -25.0 - 3.0 * i)
            for i in range(1, 9)
        ],
    )

    report = ofcom.run_ofcom_benchmark(
        ofcom_dir=ofcom_dir,
        srtm_dir=srtm_dir,
        resolution="90m",
        samples_per_file=6,
        seed=0,
        dn_modes=("itur", "climate_zone_fallback"),
        allow_srtm_download=False,
        dataset_keys=("boston_915", "boston_5850"),
    )

    assert report.itur_available is True
    assert report.skipped_dn_modes == ()
    assert len(report.results) == 4  # 2 files x 2 DN modes

    # Single reused SRTMManager loads N52W001 once and hits cache on all remaining queries.
    assert report.srtm_cache_info["misses"] == 1
    assert report.srtm_cache_info["hits"] >= 11

    by_key_mode = {(r.dataset_key, r.dn_mode): r for r in report.results}
    r_itur = by_key_mode[("boston_915", "itur")]
    r_fb = by_key_mode[("boston_915", "climate_zone_fallback")]
    assert r_itur.dn_source_observed == "itu-r-p453"
    assert r_itur.mean_dn == pytest.approx(37.61)
    assert r_fb.dn_source_observed == "climate_zone_fallback"
    assert r_fb.mean_dn == pytest.approx(40.0)
    assert r_itur.evaluated_rows == 6
    assert r_fb.evaluated_rows == 6
    assert r_itur.los_count + r_itur.transhorizon_count == 6
    assert r_itur.resolution == "90m"
    assert r_itur.metrics.sample_count == 6
    assert np.isfinite(r_itur.metrics.rmse_db)
    assert np.isfinite(r_itur.metrics.mean_bias_db)

    r_5850 = by_key_mode[("boston_5850", "climate_zone_fallback")]
    assert r_5850.frequency_mhz == pytest.approx(5850.0)
    assert r_5850.metrics.rmse_target_db == pytest.approx(16.0)


def test_run_ofcom_benchmark_skips_itur_cleanly_when_itur_unavailable(
    ofcom, tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "itur", None)
    monkeypatch.setitem(sys.modules, "itur.models", None)
    monkeypatch.setitem(sys.modules, "itur.models.itu453", None)

    ofcom_dir, srtm_dir = _setup_minimal_boston_fixture(tmp_path)

    report = ofcom.run_ofcom_benchmark(
        ofcom_dir=ofcom_dir,
        srtm_dir=srtm_dir,
        resolution="90m",
        samples_per_file=4,
        seed=0,
        dn_modes=("itur", "climate_zone_fallback"),
        allow_srtm_download=False,
        dataset_keys=("boston_915",),
    )

    assert report.itur_available is False
    assert report.skipped_dn_modes == ("itur",)
    assert len(report.results) == 1
    assert report.results[0].dn_mode == "climate_zone_fallback"
    assert report.results[0].dn_source_observed == "climate_zone_fallback"


def test_resolve_ofcom_files_prefers_ofcom_dir_and_matches_renamed_headers(ofcom, tmp_path):
    cache_dir = tmp_path / ".cache"
    cached_ofcom = cache_dir / "ofcom"
    cached_ofcom.mkdir(parents=True)
    explicit_dir = tmp_path / "manual_ofcom"
    explicit_dir.mkdir()

    _write_synthetic_ofcom_csv(
        cached_ofcom / "boston915.csv",
        site_name="Boston",
        frequency_mhz=915.95,
        rows=[("13.02.2018", "10:00:00", 52.94, -0.18, -60.0)],
    )
    renamed_explicit = _write_synthetic_ofcom_csv(
        explicit_dir / "my_custom_boston_915_export.csv",
        site_name="Boston",
        frequency_mhz=915.95,
        rows=[("13.02.2018", "10:00:00", 52.94, -0.18, -60.0)],
    )

    from_explicit = ofcom.resolve_ofcom_files(
        ofcom_dir=explicit_dir,
        cache_dir=cache_dir,
        dataset_keys=("boston_915",),
    )
    assert from_explicit["boston_915"] == renamed_explicit

    from_cache = ofcom.resolve_ofcom_files(
        ofcom_dir=None,
        cache_dir=cache_dir,
        dataset_keys=("boston_915",),
    )
    assert from_cache["boston_915"] == cached_ofcom / "boston915.csv"

    with pytest.raises(FileNotFoundError, match="--ofcom-dir"):
        ofcom.resolve_ofcom_files(
            ofcom_dir=explicit_dir,
            cache_dir=cache_dir,
            dataset_keys=("boston_915", "scarhill_5850"),
        )


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        url: str = "https://example.test/",
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.url = url

    @property
    def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    def iter_content(self, chunk_size: int = 65536):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, responses: dict[str, _FakeResponse]) -> None:
        self._responses = responses
        self.requested_urls: list[str] = []

    def get(self, url: str, **kwargs) -> _FakeResponse:
        self.requested_urls.append(url)
        return self._responses[url]


def test_download_ofcom_files_handles_cloudflare_403_and_caches_valid_csvs(ofcom, tmp_path):
    portal_url = ofcom.OFCOM_OPEN_DATA_PAGE_URL
    cf_session = _FakeSession(
        {
            portal_url: _FakeResponse(
                status_code=403,
                headers={"cf-mitigated": "challenge", "server": "cloudflare"},
                body=b"<html>Cloudflare challenge</html>",
                url=portal_url,
            )
        }
    )

    with pytest.raises(ofcom.OfcomDownloadError) as exc_info:
        ofcom.download_ofcom_files(
            cache_dir=tmp_path / ".cache_cf",
            dataset_keys=("boston_915",),
            portal_url=portal_url,
            session=cf_session,
        )
    msg = str(exc_info.value)
    assert "403" in msg
    assert "Cloudflare" in msg
    assert "--ofcom-dir" in msg
    assert "boston915.csv" in msg

    # When portal HTML exposes CSV links (or explicit URLs are given), downloads cache cleanly.
    valid_csv_path = _write_synthetic_ofcom_csv(
        tmp_path / "src_boston915.csv",
        site_name="Boston",
        tx_lat=52.9267,
        tx_lon=-0.18293,
        frequency_mhz=915.95,
        rows=[("13.02.2018", "10:00:00", 52.94, -0.18, -60.0)],
    )
    csv_url = "https://downloads.example.test/data/boston915.csv"
    ok_session = _FakeSession(
        {
            portal_url: _FakeResponse(
                status_code=200,
                body=f'<a href="{csv_url}">Boston 915</a>'.encode("utf-8"),
                url=portal_url,
            ),
            csv_url: _FakeResponse(
                status_code=200,
                body=valid_csv_path.read_bytes(),
                headers={"content-type": "text/csv"},
                url=csv_url,
            ),
        }
    )

    cache_dir = tmp_path / ".cache_ok"
    downloaded = ofcom.download_ofcom_files(
        cache_dir=cache_dir,
        dataset_keys=("boston_915",),
        portal_url=portal_url,
        session=ok_session,
    )
    assert downloaded["boston_915"] == cache_dir / "ofcom" / "boston915.csv"
    assert downloaded["boston_915"].is_file()
    assert len(ok_session.requested_urls) == 2

    # Second call reuses cache with zero network requests.
    reused = ofcom.download_ofcom_files(
        cache_dir=cache_dir,
        dataset_keys=("boston_915",),
        portal_url=portal_url,
        session=ok_session,
    )
    assert reused["boston_915"] == downloaded["boston_915"]
    assert len(ok_session.requested_urls) == 2


def test_cli_parse_args_markdown_report_and_gitignore_contract(ofcom, tmp_path, monkeypatch):
    defaults = ofcom.parse_args([])
    assert defaults.resolution == "30m"
    assert defaults.samples == 1000
    assert defaults.download is False
    assert defaults.ofcom_dir is None
    assert defaults.dn_mode == "both"

    parsed = ofcom.parse_args(
        [
            "--ofcom-dir",
            str(tmp_path),
            "--resolution",
            "90m",
            "--samples",
            "250",
            "--seed",
            "7",
            "--noise-margin-db",
            "0",
            "--dn-mode",
            "fallback",
            "--no-srtm-download",
        ]
    )
    assert parsed.ofcom_dir == str(tmp_path)
    assert parsed.resolution == "90m"
    assert parsed.samples == 250
    assert parsed.seed == 7
    assert parsed.noise_margin_db == pytest.approx(0.0)
    assert parsed.dn_mode == "fallback"
    assert parsed.no_srtm_download is True

    # Build a small report and verify Markdown + JSON formatting and zero em dashes.
    _install_fake_itur(monkeypatch, dn1_value=-37.61)
    ofcom_dir, srtm_dir = _setup_minimal_boston_fixture(tmp_path)
    report = ofcom.run_ofcom_benchmark(
        ofcom_dir=ofcom_dir,
        srtm_dir=srtm_dir,
        resolution="90m",
        samples_per_file=4,
        seed=0,
        dn_modes=("itur", "climate_zone_fallback"),
        allow_srtm_download=False,
        dataset_keys=("boston_915",),
    )
    encoded = json.dumps(asdict(report))
    assert "climate_zone_fallback" in encoded
    md = ofcom.format_markdown_report(report)
    assert "Boston" in md
    assert "915.95" in md
    assert "RMSE (dB)" in md
    assert "p90 |err| (dB)" in md
    assert "<= 15.0 dB" in md
    assert "\u2014" not in md

    # Script and README must contain zero em dashes.
    assert "\u2014" not in _SCRIPT_PATH.read_text(encoding="utf-8")
    readme_path = _SCRIPT_PATH.with_name("README.md")
    assert readme_path.is_file()
    assert "\u2014" not in readme_path.read_text(encoding="utf-8")

    # Verify CLI main() succeeds offline with --ofcom-dir + --srtm-dir + --json-out.
    json_out = tmp_path / "report.json"
    exit_code = ofcom.main(
        [
            "--ofcom-dir",
            str(ofcom_dir),
            "--srtm-dir",
            str(srtm_dir),
            "--resolution",
            "90m",
            "--samples",
            "4",
            "--datasets",
            "boston_915",
            "--no-srtm-download",
            "--json-out",
            str(json_out),
        ]
    )
    assert exit_code == 0
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(saved["results"]) == 2
    assert saved["srtm_cache_info"]["misses"] == 1

    # Verify CLI main() returns exit code 1 cleanly when files are missing.
    missing_exit = ofcom.main(
        [
            "--ofcom-dir",
            str(tmp_path / "does_not_exist"),
            "--no-srtm-download",
        ]
    )
    assert missing_exit == 1

    # Verify benchmarks/rf_p1812/.cache/ is gitignored for both Ofcom CSVs and SRTM tiles.
    repo_root = Path(__file__).resolve().parents[2]
    for sample_cached_path in (
        "benchmarks/rf_p1812/.cache/ofcom/boston915.csv",
        "benchmarks/rf_p1812/.cache/srtm/30m/N52W001.SRTMGL1.hgt.zip",
    ):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", sample_cached_path],
            cwd=repo_root,
            check=False,
        )
        assert proc.returncode == 0, f"Expected {sample_cached_path} to be gitignored."




