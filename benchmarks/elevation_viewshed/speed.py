"""Offline 1-core speed benchmark for pure-NumPy single-observer viewshed.

Usage:
    PYTHONPATH=. python benchmarks/elevation_viewshed/speed.py [--seed 0] [--repeats 1]

Runs 100% offline on deterministic synthetic metric DEM arrays (rolling hills
and ridges) on a single CPU core (zero multiprocessing, single-threaded BLAS)
and checks the pre-registered Phase 2b timing gates:

- Gate A (geometric LOS with k = 4/3): 30 km radius at 30 m (2001 x 2001,
  4,004,001 cells) <= 5.0 s on 1 CPU core.
- Gate B (Fresnel clearance at 5800 MHz, 60% first Fresnel zone): 15 km radius
  at 30 m (1001 x 1001, 1,002,001 cells) <= 15.0 s on 1 CPU core.

Pre-registered fail rule: if either gate fails on reference hardware, lower
``ViewshedConfig.max_cells`` until the largest permitted grid passes rather
than relaxing the time limits.
"""

from __future__ import annotations

import os

# Enforce single-core BLAS/OpenMP execution when invoked as a benchmark script.
if __name__ == "__main__":
    for _env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_env_var] = "1"

import argparse
from dataclasses import asdict, dataclass
import gc
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.transform import Affine
import scipy

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gigaspatial.processing.elevation import (  # noqa: E402
    ViewshedAnalyzer,
    ViewshedConfig,
)

GATE_A_RADIUS_KM: float = 30.0
GATE_A_RESOLUTION_M: float = 30.0
GATE_A_LIMIT_S: float = 5.0

GATE_B_RADIUS_KM: float = 15.0
GATE_B_RESOLUTION_M: float = 30.0
GATE_B_FREQUENCY_MHZ: float = 5800.0
GATE_B_LIMIT_S: float = 15.0

DEFAULT_OBSERVER_LAT: float = 52.98
DEFAULT_OBSERVER_LON: float = -0.02
DEFAULT_TX_HEIGHT_M: float = 30.0
DEFAULT_RX_HEIGHT_M: float = 1.5
DEFAULT_K_FACTOR: float = 4.0 / 3.0
DEFAULT_FRESNEL_CLEARANCE: float = 0.6

GateStatus = Literal["PASS", "FAIL", "INFO"]
OverallVerdict = Literal["PASS", "FAIL"]


@dataclass(frozen=True, slots=True)
class GateSpec:
    """Configuration for a single viewshed timing gate."""

    name: str
    mode: Literal["geometric", "fresnel"]
    radius_km: float
    resolution_m: float
    frequency_mhz: Optional[float]
    gate_limit_s: Optional[float]


DEFAULT_GATE_A = GateSpec(
    name="Gate A (geometric LOS)",
    mode="geometric",
    radius_km=GATE_A_RADIUS_KM,
    resolution_m=GATE_A_RESOLUTION_M,
    frequency_mhz=None,
    gate_limit_s=GATE_A_LIMIT_S,
)

DEFAULT_GATE_B = GateSpec(
    name="Gate B (Fresnel 5800 MHz)",
    mode="fresnel",
    radius_km=GATE_B_RADIUS_KM,
    resolution_m=GATE_B_RESOLUTION_M,
    frequency_mhz=GATE_B_FREQUENCY_MHZ,
    gate_limit_s=GATE_B_LIMIT_S,
)


@dataclass(frozen=True, slots=True)
class GateResult:
    """Measured runtime and output summary for one viewshed gate."""

    name: str
    mode: Literal["geometric", "fresnel"]
    radius_km: float
    resolution_m: float
    frequency_mhz: Optional[float]
    height: int
    width: int
    n_cells: int
    n_radials: int
    repeats: int
    wall_s: float
    min_wall_s: float
    max_wall_s: float
    evaluated_cells: int
    visible_cells: int
    visible_pct: float
    gate_limit_s: Optional[float]
    gate_status: GateStatus


@dataclass(frozen=True, slots=True)
class ViewshedSpeedReport:
    """Complete structured output from the pure-NumPy viewshed timing benchmark."""

    environment: dict[str, str]
    parameters: dict[str, Any]
    gates: tuple[GateResult, ...]
    all_gates_passed: bool
    overall_status: OverallVerdict
    default_max_cells: int


def synthesize_metric_dem(
    radius_km: float,
    resolution_m: float,
    *,
    observer_lat: float = DEFAULT_OBSERVER_LAT,
    observer_lon: float = DEFAULT_OBSERVER_LON,
    seed: int = 0,
) -> tuple[NDArray[np.float64], Affine, CRS]:
    """Generate a deterministic hilly local AEQD DEM covering ``[-radius_km, +radius_km]``."""
    if radius_km <= 0.0:
        raise ValueError("radius_km must be strictly positive.")
    if resolution_m <= 0.0:
        raise ValueError("resolution_m must be strictly positive.")

    half_cells = max(1, int(math.ceil((radius_km * 1000.0) / resolution_m - 1e-9)))
    size = 2 * half_cells + 1
    origin = (half_cells + 0.5) * resolution_m
    transform = Affine.translation(-origin, origin) * Affine.scale(
        resolution_m, -resolution_m
    )
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={observer_lat:.10f} +lon_0={observer_lon:.10f} "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )

    rng = np.random.default_rng(seed)
    phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase3 = float(rng.uniform(0.0, 2.0 * math.pi))

    coords_km = (
        (np.arange(size, dtype=np.float64) - half_cells) * resolution_m / 1000.0
    )
    x_km = coords_km[None, :]
    y_km = (-coords_km)[:, None]

    # Rolling regional relief plus ridges so visibility mixes LOS and shadowed valleys.
    dem = (
        160.0
        + 45.0 * np.sin(0.28 * x_km + phase1) * np.cos(0.25 * y_km + phase2)
        + 25.0 * np.sin(0.75 * x_km - 0.60 * y_km + phase3)
        + 12.0 * np.cos(1.40 * x_km + 1.15 * y_km)
        + 40.0 * np.exp(-((x_km - 0.35 * radius_km) ** 2 + (y_km - 0.15 * radius_km) ** 2) / (0.04 * radius_km * radius_km))
        + 35.0 * np.exp(-((x_km + 0.40 * radius_km) ** 2 + (y_km + 0.25 * radius_km) ** 2) / (0.05 * radius_km * radius_km))
    )
    return np.maximum(dem, 5.0).astype(np.float64, copy=False), transform, crs


def _run_warmup(analyzer: ViewshedAnalyzer) -> None:
    """Run one tiny untimed viewshed so imports and NumPy caches settle."""
    dem, transform, crs = synthesize_metric_dem(
        radius_km=0.6, resolution_m=30.0, seed=999
    )
    analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=DEFAULT_OBSERVER_LAT,
        observer_lon=DEFAULT_OBSERVER_LON,
        tx_height_m=DEFAULT_TX_HEIGHT_M,
        rx_height_m=DEFAULT_RX_HEIGHT_M,
        radius_km=0.6,
        frequency_mhz=None,
    )
    analyzer.analyze_grid(
        dem=dem,
        transform=transform,
        crs=crs,
        observer_lat=DEFAULT_OBSERVER_LAT,
        observer_lon=DEFAULT_OBSERVER_LON,
        tx_height_m=DEFAULT_TX_HEIGHT_M,
        rx_height_m=DEFAULT_RX_HEIGHT_M,
        radius_km=0.6,
        frequency_mhz=GATE_B_FREQUENCY_MHZ,
    )


def benchmark_viewshed_gate(
    spec: GateSpec,
    *,
    seed: int = 0,
    repeats: int = 1,
    observer_lat: float = DEFAULT_OBSERVER_LAT,
    observer_lon: float = DEFAULT_OBSERVER_LON,
    tx_height_m: float = DEFAULT_TX_HEIGHT_M,
    rx_height_m: float = DEFAULT_RX_HEIGHT_M,
    k_factor: float = DEFAULT_K_FACTOR,
    fresnel_clearance: float = DEFAULT_FRESNEL_CLEARANCE,
    max_cells: Optional[int] = None,
    warmup: bool = True,
) -> GateResult:
    """Measure one viewshed timing gate on a single CPU core."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if spec.gate_limit_s is not None and spec.gate_limit_s <= 0.0:
        raise ValueError("gate_limit_s must be strictly positive when provided.")

    config_kwargs: dict[str, Any] = {
        "k_factors": "fixed",
        "k_factor": k_factor,
        "apply_earth_curvature": True,
        "fresnel_clearance": fresnel_clearance,
    }
    if max_cells is not None:
        config_kwargs["max_cells"] = max_cells

    dem, transform, crs = synthesize_metric_dem(
        radius_km=spec.radius_km,
        resolution_m=spec.resolution_m,
        observer_lat=observer_lat,
        observer_lon=observer_lon,
        seed=seed,
    )
    height, width = dem.shape

    with tempfile.TemporaryDirectory(prefix="viewshed_bench_") as tmp_dir:
        analyzer = ViewshedAnalyzer(
            srtm_directory=tmp_dir,
            config=ViewshedConfig(**config_kwargs),
        )
        if warmup:
            _run_warmup(analyzer)

        timings: list[float] = []
        last_result = None
        for _ in range(repeats):
            gc.collect()
            t0 = time.perf_counter()
            last_result = analyzer.analyze_grid(
                dem=dem,
                transform=transform,
                crs=crs,
                observer_lat=observer_lat,
                observer_lon=observer_lon,
                tx_height_m=tx_height_m,
                rx_height_m=rx_height_m,
                radius_km=spec.radius_km,
                frequency_mhz=spec.frequency_mhz,
            )
            timings.append(time.perf_counter() - t0)

    assert last_result is not None
    median_s = float(np.median(timings))
    min_s = float(np.min(timings))
    max_s = float(np.max(timings))
    evaluated = int(last_result.metadata["evaluated_cells"])
    visible = int(last_result.metadata["visible_cells"])
    visible_pct = (100.0 * visible / evaluated) if evaluated > 0 else 0.0

    if spec.gate_limit_s is None:
        gate_status: GateStatus = "INFO"
    elif median_s <= spec.gate_limit_s:
        gate_status = "PASS"
    else:
        gate_status = "FAIL"

    return GateResult(
        name=spec.name,
        mode=spec.mode,
        radius_km=float(spec.radius_km),
        resolution_m=float(spec.resolution_m),
        frequency_mhz=spec.frequency_mhz,
        height=height,
        width=width,
        n_cells=height * width,
        n_radials=int(last_result.metadata["n_radials"]),
        repeats=int(repeats),
        wall_s=median_s,
        min_wall_s=min_s,
        max_wall_s=max_s,
        evaluated_cells=evaluated,
        visible_cells=visible,
        visible_pct=visible_pct,
        gate_limit_s=spec.gate_limit_s,
        gate_status=gate_status,
    )


def _collect_environment() -> dict[str, str]:
    """Capture host and library versions for reproducible benchmark reporting."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine() or "unknown",
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "execution_mode": "1 CPU core (pure NumPy, zero multiprocessing)",
    }


def run_viewshed_speed_benchmark(
    *,
    seed: int = 0,
    repeats: int = 1,
    gate_a: GateSpec = DEFAULT_GATE_A,
    gate_b: GateSpec = DEFAULT_GATE_B,
    max_cells: Optional[int] = None,
    warmup: bool = True,
) -> ViewshedSpeedReport:
    """Run Gate A and Gate B on 1 CPU core and evaluate both timing budgets."""
    res_a = benchmark_viewshed_gate(
        gate_a,
        seed=seed,
        repeats=repeats,
        max_cells=max_cells,
        warmup=warmup,
    )
    res_b = benchmark_viewshed_gate(
        gate_b,
        seed=seed + 1,
        repeats=repeats,
        max_cells=max_cells,
        warmup=False,
    )

    gates = (res_a, res_b)
    all_passed = all(g.gate_status != "FAIL" for g in gates)
    overall: OverallVerdict = "PASS" if all_passed else "FAIL"
    default_max = ViewshedConfig().max_cells

    return ViewshedSpeedReport(
        environment=_collect_environment(),
        parameters={
            "observer_lat": DEFAULT_OBSERVER_LAT,
            "observer_lon": DEFAULT_OBSERVER_LON,
            "tx_height_m": DEFAULT_TX_HEIGHT_M,
            "rx_height_m": DEFAULT_RX_HEIGHT_M,
            "k_factor": DEFAULT_K_FACTOR,
            "fresnel_clearance": DEFAULT_FRESNEL_CLEARANCE,
            "seed": int(seed),
            "repeats": int(repeats),
            "max_cells": default_max if max_cells is None else int(max_cells),
        },
        gates=gates,
        all_gates_passed=all_passed,
        overall_status=overall,
        default_max_cells=default_max,
    )


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_gate_cell(gate: GateResult) -> str:
    if gate.gate_limit_s is None:
        return "INFO"
    op = "<=" if gate.gate_status == "PASS" else ">"
    return f"{gate.gate_status} ({op} {gate.gate_limit_s:.1f} s)"


def format_markdown_report(report: ViewshedSpeedReport) -> str:
    """Format structured viewshed timing results as Markdown."""
    env = report.environment
    params = report.parameters

    rows = [
        [
            g.name,
            f"{g.radius_km:.1f} km @ {g.resolution_m:.0f} m",
            f"{g.height} x {g.width} ({g.n_cells:,})",
            f"{g.n_radials:,}",
            "-" if g.frequency_mhz is None else f"{g.frequency_mhz:.0f} MHz",
            f"{g.visible_pct:.1f}%",
            f"{g.wall_s:.3f} s",
            _format_gate_cell(g),
        ]
        for g in report.gates
    ]

    lines = [
        "## Pure-NumPy viewshed timing benchmark",
        "",
        (
            f"Environment: {env['platform']} ({env['machine']}, {env['cpu_count']} CPUs available); "
            f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}; "
            f"{env['execution_mode']}."
        ),
        (
            f"Parameters: tx_height={params['tx_height_m']:.1f} m, "
            f"rx_height={params['rx_height_m']:.1f} m, k={params['k_factor']:.4f}, "
            f"fresnel_clearance={params['fresnel_clearance']:.2f}, "
            f"max_cells={params['max_cells']:,}, seed={params['seed']}, repeats={params['repeats']}."
        ),
        "",
        _format_table(
            [
                "Gate",
                "Extent",
                "Grid (cells)",
                "Radials",
                "Frequency",
                "Visible",
                "Wall time",
                "Status",
            ],
            rows,
        ),
        "",
        (
            f"Overall verdict: {report.overall_status} "
            f"(ViewshedConfig.max_cells = {report.default_max_cells:,})."
        ),
    ]
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the viewshed timing benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Offline 1-core pure-NumPy viewshed timing benchmark verifying "
            "Gate A (30 km at 30 m geometric LOS <= 5.0 s) and "
            "Gate B (15 km at 30 m Fresnel 5800 MHz <= 15.0 s)."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic RNG seed for synthetic hilly DEMs (default: 0).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of timed repetitions per gate; reports median wall time (default: 1).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint printing Markdown benchmark results to stdout."""
    args = parse_args(argv)
    report = run_viewshed_speed_benchmark(seed=args.seed, repeats=args.repeats)
    print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
