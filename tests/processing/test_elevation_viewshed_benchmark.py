"""Fast offline tests for benchmarks/elevation_viewshed/speed.py."""

from __future__ import annotations

import ast
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "elevation_viewshed"
    / "speed.py"
)


@pytest.fixture(scope="module")
def speed() -> ModuleType:
    module_name = "_elevation_viewshed_speed_benchmark"
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, (
        f"Expected benchmark script at {_SCRIPT_PATH}"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_default_gate_specs_match_preregistered_budgets(speed):
    assert speed.DEFAULT_GATE_A.radius_km == pytest.approx(30.0)
    assert speed.DEFAULT_GATE_A.resolution_m == pytest.approx(30.0)
    assert speed.DEFAULT_GATE_A.frequency_mhz is None
    assert speed.DEFAULT_GATE_A.gate_limit_s == pytest.approx(5.0)

    assert speed.DEFAULT_GATE_B.radius_km == pytest.approx(15.0)
    assert speed.DEFAULT_GATE_B.resolution_m == pytest.approx(30.0)
    assert speed.DEFAULT_GATE_B.frequency_mhz == pytest.approx(5800.0)
    assert speed.DEFAULT_GATE_B.gate_limit_s == pytest.approx(15.0)


def test_synthesize_metric_dem_is_deterministic_and_properly_georeferenced(speed):
    dem_a, tf_a, crs_a = speed.synthesize_metric_dem(
        radius_km=1.5, resolution_m=30.0, seed=5
    )
    dem_b, tf_b, crs_b = speed.synthesize_metric_dem(
        radius_km=1.5, resolution_m=30.0, seed=5
    )
    dem_c, _, _ = speed.synthesize_metric_dem(
        radius_km=1.5, resolution_m=30.0, seed=9
    )

    assert dem_a.shape == (101, 101)
    assert np.array_equal(dem_a, dem_b)
    assert not np.array_equal(dem_a, dem_c)
    assert np.all(np.isfinite(dem_a))
    assert float(np.ptp(dem_a)) > 20.0
    assert tf_a == tf_b
    assert crs_a == crs_b
    assert crs_a.is_projected


def test_benchmark_viewshed_gate_pass_fail_info_and_max_cells_guard(speed):
    small_geo = speed.GateSpec(
        name="Small Geo",
        mode="geometric",
        radius_km=1.2,
        resolution_m=30.0,
        frequency_mhz=None,
        gate_limit_s=60.0,
    )
    pass_res = speed.benchmark_viewshed_gate(
        small_geo, seed=0, repeats=1, warmup=False
    )
    assert pass_res.height == 81
    assert pass_res.width == 81
    assert pass_res.n_cells == 6561
    assert pass_res.n_radials >= 320
    assert pass_res.evaluated_cells > 0
    assert 0.0 < pass_res.visible_pct <= 100.0
    assert pass_res.gate_status == "PASS"

    fail_geo = speed.GateSpec(
        name="Tiny Limit",
        mode="geometric",
        radius_km=1.2,
        resolution_m=30.0,
        frequency_mhz=None,
        gate_limit_s=1e-9,
    )
    fail_res = speed.benchmark_viewshed_gate(
        fail_geo, seed=0, repeats=1, warmup=False
    )
    assert fail_res.gate_status == "FAIL"

    info_fresnel = speed.GateSpec(
        name="Info Fresnel",
        mode="fresnel",
        radius_km=1.2,
        resolution_m=30.0,
        frequency_mhz=5800.0,
        gate_limit_s=None,
    )
    info_res = speed.benchmark_viewshed_gate(
        info_fresnel, seed=0, repeats=1, warmup=False
    )
    assert info_res.gate_limit_s is None
    assert info_res.gate_status == "INFO"

    # Enforces max_cells guard before allocating large viewshed arrays.
    with pytest.raises(ValueError, match="gdal_viewshed"):
        speed.benchmark_viewshed_gate(
            small_geo, seed=0, repeats=1, max_cells=1000, warmup=False
        )


def test_run_viewshed_speed_benchmark_report_and_markdown_structure(speed):
    gate_a = speed.GateSpec(
        name="Gate A (geometric LOS)",
        mode="geometric",
        radius_km=1.2,
        resolution_m=30.0,
        frequency_mhz=None,
        gate_limit_s=60.0,
    )
    gate_b = speed.GateSpec(
        name="Gate B (Fresnel 5800 MHz)",
        mode="fresnel",
        radius_km=1.2,
        resolution_m=30.0,
        frequency_mhz=5800.0,
        gate_limit_s=60.0,
    )
    report = speed.run_viewshed_speed_benchmark(
        seed=0, repeats=1, gate_a=gate_a, gate_b=gate_b, warmup=False
    )

    assert report.all_gates_passed is True
    assert report.overall_status == "PASS"
    assert len(report.gates) == 2

    decoded = json.loads(json.dumps(asdict(report)))
    assert decoded["overall_status"] == "PASS"
    assert len(decoded["gates"]) == 2

    md = speed.format_markdown_report(report)
    assert "Gate A (geometric LOS)" in md
    assert "Gate B (Fresnel 5800 MHz)" in md
    assert "PASS" in md
    assert "5800 MHz" in md
    assert "\u2014" not in md


def test_parse_args_supports_seed_and_repeats(speed):
    default_args = speed.parse_args([])
    assert default_args.seed == 0
    assert default_args.repeats == 1

    custom = speed.parse_args(["--seed", "11", "--repeats", "3"])
    assert custom.seed == 11
    assert custom.repeats == 3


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
    assert imported.isdisjoint(forbidden), (
        f"Unexpected parallel imports: {imported & forbidden}"
    )


@pytest.mark.skipif(
    os.environ.get("GIGASPATIAL_RUN_TIMING_GATES") != "1",
    reason="Set GIGASPATIAL_RUN_TIMING_GATES=1 to assert real 1-core Gate A/B wall-clock limits.",
)
def test_real_timing_gates_pass_on_single_core():
    import subprocess

    repo_root = _SCRIPT_PATH.parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), "--seed", "0", "--repeats", "1"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "Overall verdict: PASS" in proc.stdout
    assert "FAIL" not in proc.stdout
