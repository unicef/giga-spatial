"""Fast offline smoke tests for benchmarks/rf_p1812/speed.py."""

from __future__ import annotations

import ast
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "rf_p1812" / "speed.py"
)


@pytest.fixture(scope="module")
def speed() -> ModuleType:
    module_name = "_rf_p1812_speed_benchmark"
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, (
        f"Expected benchmark script at {_SCRIPT_PATH}"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_distance_grid_and_ring_indices_match_90m_and_30m_specs(speed):
    d_90m = speed.build_distance_grid_km(max_distance_km=15.0, n_samples=167)
    assert d_90m.shape == (167,)
    assert d_90m[0] == pytest.approx(0.0)
    assert d_90m[-1] == pytest.approx(15.0)
    assert np.all(np.diff(d_90m) > 0.0)

    rings_90m = speed.ring_end_indices(d_90m, min_distance_km=0.25, min_points=5)
    # Index 3 is ~0.271 km (>= 0.25 km) but only 4 points, so min_points=5 binds.
    assert int(rings_90m[0]) == 4
    assert int(rings_90m[-1]) == 166
    assert rings_90m.shape == (163,)
    assert 360 * len(rings_90m) == 58_680

    d_30m = speed.build_distance_grid_km(max_distance_km=15.0, n_samples=500)
    assert d_30m.shape == (500,)
    assert d_30m[0] == pytest.approx(0.0)
    assert d_30m[-1] == pytest.approx(15.0)

    rings_30m = speed.ring_end_indices(d_30m, min_distance_km=0.25, min_points=5)
    # Index 8 is ~0.240 km (< 0.25 km); index 9 is ~0.271 km (>= 0.25 km), so distance binds.
    assert int(rings_30m[0]) == 9
    assert int(rings_30m[-1]) == 499
    assert rings_30m.shape == (491,)
    assert 360 * len(rings_30m) == 176_760


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r_km * np.arcsin(np.sqrt(a)))


def test_generate_synthetic_radials_is_deterministic_mixed_flat_and_hilly(speed):
    radials_a = speed.generate_synthetic_radials(
        n_radials=8,
        n_samples=167,
        max_distance_km=15.0,
        tx_lat=52.98,
        tx_lon=-0.02,
        seed=7,
    )
    radials_b = speed.generate_synthetic_radials(
        n_radials=8,
        n_samples=167,
        max_distance_km=15.0,
        tx_lat=52.98,
        tx_lon=-0.02,
        seed=7,
    )
    radials_other_seed = speed.generate_synthetic_radials(
        n_radials=8,
        n_samples=167,
        max_distance_km=15.0,
        tx_lat=52.98,
        tx_lon=-0.02,
        seed=99,
    )

    assert len(radials_a) == 8
    kinds = [r.terrain_kind for r in radials_a]
    assert kinds.count("flat") == 4
    assert kinds.count("hilly") == 4

    for ra, rb in zip(radials_a, radials_b):
        assert ra.distances_km.shape == (167,)
        assert ra.elevations_m.shape == (167,)
        assert np.all(np.isfinite(ra.elevations_m))
        assert np.array_equal(ra.elevations_m, rb.elevations_m)
        assert np.array_equal(ra.rx_lats, rb.rx_lats)
        assert np.array_equal(ra.rx_lons, rb.rx_lons)
        assert ra.rx_lats[0] == pytest.approx(52.98)
        assert ra.rx_lons[0] == pytest.approx(-0.02)
        end_dist_km = _haversine_km(52.98, -0.02, float(ra.rx_lats[-1]), float(ra.rx_lons[-1]))
        assert end_dist_km == pytest.approx(15.0, abs=0.05)

    assert not all(
        np.array_equal(ra.elevations_m, rc.elevations_m)
        for ra, rc in zip(radials_a, radials_other_seed)
    )

    flat_relief = np.mean([float(np.ptp(r.elevations_m)) for r in radials_a if r.terrain_kind == "flat"])
    hilly_relief = np.mean([float(np.ptp(r.elevations_m)) for r in radials_a if r.terrain_kind == "hilly"])
    assert hilly_relief > flat_relief * 3.0


def test_benchmark_single_profile_measures_mixed_terrain_without_itur(speed, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)

    summary = speed.benchmark_single_profile(
        spacing_m=90,
        n_samples=167,
        n_profiles=10,
        seed=0,
        warmup_calls=1,
    )

    assert isinstance(summary, speed.SingleProfileSummary)
    assert summary.spacing_m == 90
    assert summary.n_samples == 167
    assert summary.distance_km == pytest.approx(15.0)
    assert summary.n_profiles == 10
    assert np.isfinite(summary.median_ms) and summary.median_ms > 0.0
    assert np.isfinite(summary.p95_ms) and summary.p95_ms >= summary.median_ms
    assert np.isfinite(summary.mean_ms) and summary.mean_ms > 0.0
    assert np.isfinite(summary.total_s) and summary.total_s > 0.0
    assert summary.los_profiles + summary.transhorizon_profiles == 10
    assert summary.los_profiles > 0
    assert summary.transhorizon_profiles > 0


def test_benchmark_radial_coverage_counts_rings_scaling_and_gate_statuses(speed, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)

    summary = speed.benchmark_radial_coverage(
        spacing_m=90,
        samples_per_radial=167,
        target_radials=20,
        measured_radials=2,
        gate_limit_s=60.0,
        seed=0,
        warmup_calls=1,
    )

    assert isinstance(summary, speed.RadialWorkloadSummary)
    assert summary.spacing_m == 90
    assert summary.samples_per_radial == 167
    assert summary.rings_per_radial == 163
    assert summary.target_radials == 20
    assert summary.measured_radials == 2
    assert summary.scale_factor == pytest.approx(10.0)
    assert summary.measured_calls == 326
    assert summary.equivalent_calls == 3_260
    assert summary.measured_wall_s > 0.0
    assert summary.equivalent_wall_s == pytest.approx(summary.measured_wall_s * 10.0)
    assert summary.ms_per_call == pytest.approx((summary.measured_wall_s / 326) * 1000.0)
    assert summary.los_calls + summary.transhorizon_calls == 326
    assert summary.los_calls > 0
    assert summary.transhorizon_calls > 0
    assert summary.gate_limit_s == pytest.approx(60.0)
    assert summary.gate_status == "PASS"

    fail_summary = speed.benchmark_radial_coverage(
        spacing_m=90,
        samples_per_radial=12,
        target_radials=2,
        measured_radials=2,
        gate_limit_s=1e-9,
        seed=0,
        warmup_calls=0,
    )
    assert fail_summary.gate_status == "FAIL"

    info_summary = speed.benchmark_radial_coverage(
        spacing_m=30,
        samples_per_radial=12,
        target_radials=2,
        measured_radials=2,
        gate_limit_s=None,
        seed=0,
        warmup_calls=0,
    )
    assert info_summary.gate_limit_s is None
    assert info_summary.gate_status == "INFO"

    with pytest.raises(ValueError, match="measured_radials"):
        speed.benchmark_radial_coverage(
            spacing_m=90,
            samples_per_radial=12,
            target_radials=2,
            measured_radials=3,
        )


def test_parse_args_supports_full_30m_flag_and_seed(speed):
    default_args = speed.parse_args([])
    assert default_args.full_30m is False
    assert default_args.seed == 0

    full_args = speed.parse_args(["--full-30m", "--seed", "17"])
    assert full_args.full_30m is True
    assert full_args.seed == 17


def test_run_speed_benchmark_and_markdown_output_structure(speed, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)

    report = speed.run_speed_benchmark(
        full_30m=False,
        seed=0,
        single_profiles=6,
        target_radials=10,
        measured_radials_90m=2,
        warmup_calls=1,
    )

    assert isinstance(report, speed.SpeedBenchmarkReport)
    assert [(s.spacing_m, s.n_samples) for s in report.single_profile] == [
        (90, 167),
        (30, 500),
    ]
    assert [(w.spacing_m, w.samples_per_radial, w.rings_per_radial) for w in report.radial_workloads] == [
        (90, 167, 163),
        (30, 500, 491),
    ]

    w90, w30 = report.radial_workloads
    assert w90.measured_radials == 2
    assert w90.target_radials == 10
    assert w90.gate_limit_s == pytest.approx(60.0)
    assert w90.gate_status == "PASS"

    # Default full_30m=False scales 10% of target radials by x10.
    assert w30.measured_radials == 1
    assert w30.target_radials == 10
    assert w30.scale_factor == pytest.approx(10.0)
    assert w30.measured_calls == 491
    assert w30.equivalent_calls == 4_910
    assert w30.gate_limit_s is None
    assert w30.gate_status == "INFO"

    assert report.go_gate_passed is True
    assert report.go_gate_status == "PASS"
    assert report.go_gate_limit_s == pytest.approx(60.0)
    assert report.go_gate_90m_wall_s == pytest.approx(w90.equivalent_wall_s)

    payload = asdict(report)
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["go_gate_status"] == "PASS"
    assert len(decoded["single_profile"]) == 2
    assert len(decoded["radial_workloads"]) == 2
    assert decoded["parameters"]["full_30m"] is False

    md = speed.format_markdown_report(report)
    assert "| spacing |" in md.lower()
    assert "167" in md
    assert "500" in md
    assert "ms/call" in md
    assert "PASS" in md
    assert "60.0 s" in md
    assert "\u2014" not in md


def test_run_speed_benchmark_full_30m_executes_all_target_radials_directly(speed, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)

    report = speed.run_speed_benchmark(
        full_30m=True,
        seed=0,
        single_profiles=4,
        target_radials=2,
        warmup_calls=0,
    )

    w90, w30 = report.radial_workloads
    assert w90.measured_radials == 2
    assert w90.scale_factor == pytest.approx(1.0)
    assert w30.measured_radials == 2
    assert w30.target_radials == 2
    assert w30.scale_factor == pytest.approx(1.0)
    assert w30.measured_calls == w30.equivalent_calls == 982
    assert report.parameters["full_30m"] is True


def test_run_speed_benchmark_reports_explicit_fail_when_90m_gate_is_exceeded(speed, monkeypatch):
    monkeypatch.setitem(sys.modules, "itur", None)

    report = speed.run_speed_benchmark(
        full_30m=False,
        seed=0,
        single_profiles=2,
        target_radials=10,
        measured_radials_90m=1,
        measured_radials_30m=1,
        gate_limit_90m_s=1e-9,
        warmup_calls=0,
    )

    assert report.go_gate_passed is False
    assert report.go_gate_status == "FAIL"
    assert report.radial_workloads[0].gate_status == "FAIL"
    md = speed.format_markdown_report(report)
    assert "FAIL" in md


def test_speed_script_has_zero_multiprocessing_and_zero_em_dashes():
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in source

    tree = ast.parse(source)
    forbidden = {"multiprocessing", "concurrent", "threading", "joblib", "dask"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Unexpected parallel imports: {imported & forbidden}"




