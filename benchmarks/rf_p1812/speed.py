"""Offline pure-NumPy speed benchmark for internal ITU-R P.1812-8 propagation.

Usage:
    PYTHONPATH=. python benchmarks/rf_p1812/speed.py [--full-30m] [--seed 0]

Runs 100% offline on deterministic synthetic elevation profiles (mixed flat and
hilly terrain) on a single CPU core (zero multiprocessing, single-threaded BLAS)
using explicit refractivity (``dn=40.0``, ``n0=325.0``) to isolate pure-NumPy
``p1812_path_loss`` performance without per-call ``itur`` lookups.

Measures:
1. Single-profile latency (median and p95 ms/profile over 1,000 profiles) at
   167 samples (90 m over 15 km) and 500 samples (30 m over 15 km).
2. Realistic every-ring 360-radial x 15 km coverage workloads evaluating every
   ring with distance >= 250 m and >= 5 profile points:
   - 90 m spacing: full 360 radials (58,680 calls), evaluated against the
     <= 60 s per-transmitter Go/Stop gate.
   - 30 m spacing: 36 radials scaled x10 (176,760 equivalent calls) by default,
     or all 360 radials directly with ``--full-30m``.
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
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
from numpy.typing import NDArray
import scipy

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gigaspatial.processing.rf.p1812 import p1812_path_loss  # noqa: E402

_EARTH_RADIUS_KM: float = 6371.0
SPACING_90M: int = 90
SAMPLES_90M: int = 167
SPACING_30M: int = 30
SAMPLES_30M: int = 500
DEFAULT_SINGLE_PROFILES: int = 1000
DEFAULT_TARGET_RADIALS: int = 360
DEFAULT_30M_SCALE_DIVISOR: int = 10
GO_GATE_90M_SECONDS: float = 60.0
TerrainKind = Literal["flat", "hilly"]
GateStatus = Literal["PASS", "FAIL", "INFO"]
GoGateVerdict = Literal["PASS", "FAIL"]


@dataclass(frozen=True, slots=True)
class BenchmarkScenario:
    """Shared propagation and geometry parameters for pure-NumPy speed runs."""

    max_distance_km: float = 15.0
    min_ring_distance_km: float = 0.25
    min_points: int = 5
    frequency_mhz: float = 915.95
    tx_height_m: float = 30.0
    rx_height_m: float = 10.0
    tx_lat: float = 52.98
    tx_lon: float = -0.02
    dn: float = 40.0
    n0: float = 325.0


DEFAULT_SCENARIO = BenchmarkScenario()


@dataclass(frozen=True, slots=True)
class SyntheticRadial:
    """Deterministic synthetic elevation profile and coordinates along one radial."""

    azimuth_deg: float
    terrain_kind: TerrainKind
    distances_km: NDArray[np.float64]
    elevations_m: NDArray[np.float64]
    rx_lats: NDArray[np.float64]
    rx_lons: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SingleProfileSummary:
    """Latency summary over repeated full-length single-profile P.1812 calls."""

    spacing_m: int
    n_samples: int
    distance_km: float
    n_profiles: int
    median_ms: float
    p95_ms: float
    mean_ms: float
    total_s: float
    los_profiles: int
    transhorizon_profiles: int


@dataclass(frozen=True, slots=True)
class RadialWorkloadSummary:
    """Runtime summary for an every-ring radial coverage workload on 1 CPU core."""

    spacing_m: int
    samples_per_radial: int
    rings_per_radial: int
    target_radials: int
    measured_radials: int
    scale_factor: float
    measured_calls: int
    equivalent_calls: int
    measured_wall_s: float
    equivalent_wall_s: float
    ms_per_call: float
    los_calls: int
    transhorizon_calls: int
    gate_limit_s: Optional[float]
    gate_status: GateStatus


@dataclass(frozen=True, slots=True)
class SpeedBenchmarkReport:
    """Complete structured output from the pure-NumPy P.1812 speed benchmark."""

    environment: dict[str, str]
    parameters: dict[str, Any]
    single_profile: tuple[SingleProfileSummary, ...]
    radial_workloads: tuple[RadialWorkloadSummary, ...]
    go_gate_passed: bool
    go_gate_status: GoGateVerdict
    go_gate_90m_wall_s: float
    go_gate_limit_s: float


def build_distance_grid_km(max_distance_km: float, n_samples: int) -> NDArray[np.float64]:
    """Build a strictly increasing 1D cumulative distance array from 0 to ``max_distance_km``."""
    if max_distance_km <= 0.0:
        raise ValueError("max_distance_km must be strictly positive.")
    if n_samples < 5:
        raise ValueError("n_samples must be at least 5.")
    return np.linspace(0.0, float(max_distance_km), int(n_samples), dtype=np.float64)


def ring_end_indices(
    distances_km: NDArray[np.float64],
    *,
    min_distance_km: float = 0.25,
    min_points: int = 5,
) -> NDArray[np.intp]:
    """Return all ring end-indices ``k`` with ``distances_km[k] >= min_distance_km`` and ``k + 1 >= min_points``."""
    d = np.asarray(distances_km, dtype=np.float64)
    if d.ndim != 1 or d.shape[0] < min_points:
        raise ValueError("distances_km must be a 1D array with at least min_points samples.")
    if min_distance_km < 0.0:
        raise ValueError("min_distance_km must be non-negative.")
    if min_points < 5:
        raise ValueError("min_points must be at least 5 for ITU-R P.1812.")
    indices = np.arange(d.shape[0], dtype=np.intp)
    mask = (indices >= (min_points - 1)) & (d >= float(min_distance_km))
    return indices[mask]


def _radial_coordinates(
    tx_lat: float,
    tx_lon: float,
    azimuth_deg: float,
    distances_km: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute spherical destination coordinates along a bearing for every distance sample."""
    lat1 = math.radians(tx_lat)
    lon1 = math.radians(tx_lon)
    bearing = math.radians(azimuth_deg)
    ang = distances_km / _EARTH_RADIUS_KM

    sin_lat1 = math.sin(lat1)
    cos_lat1 = math.cos(lat1)
    sin_ang = np.sin(ang)
    cos_ang = np.cos(ang)

    sin_lat2 = np.clip(sin_lat1 * cos_ang + cos_lat1 * sin_ang * math.cos(bearing), -1.0, 1.0)
    lat2 = np.arcsin(sin_lat2)
    lon2 = lon1 + np.arctan2(
        math.sin(bearing) * sin_ang * cos_lat1,
        cos_ang - sin_lat1 * sin_lat2,
    )
    rx_lats = np.degrees(lat2)
    rx_lons = ((np.degrees(lon2) + 180.0) % 360.0) - 180.0
    return rx_lats, rx_lons


def _synthesize_elevation_profile(
    distances_km: NDArray[np.float64],
    terrain_kind: TerrainKind,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Generate one deterministic bare-earth elevation profile (AMSL meters)."""
    max_d = float(distances_km[-1])
    u = distances_km / max_d

    if terrain_kind == "flat":
        base = float(rng.uniform(25.0, 75.0))
        slope = float(rng.uniform(-4.0, 4.0))
        amp1 = float(rng.uniform(1.0, 3.5))
        phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
        amp2 = float(rng.uniform(0.4, 1.5))
        phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
        ripple = rng.normal(0.0, 0.4, size=distances_km.shape)
        elev = (
            base
            + slope * u
            + amp1 * np.sin(2.0 * math.pi * u + phase1)
            + amp2 * np.cos(5.0 * math.pi * u + phase2)
            + ripple
        )
    else:
        base = float(rng.uniform(120.0, 260.0))
        slope = float(rng.uniform(-25.0, 25.0))
        amp1 = float(rng.uniform(25.0, 60.0))
        phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
        amp2 = float(rng.uniform(10.0, 28.0))
        phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
        ridge1_pos = float(rng.uniform(0.18, 0.52))
        ridge1_height = float(rng.uniform(70.0, 150.0))
        ridge1_width = float(rng.uniform(0.05, 0.14))
        ridge2_pos = float(rng.uniform(0.55, 0.85))
        ridge2_height = float(rng.uniform(55.0, 130.0))
        ridge2_width = float(rng.uniform(0.05, 0.14))
        ripple = rng.normal(0.0, 3.0, size=distances_km.shape)
        elev = (
            base
            + slope * u
            + amp1 * np.sin(3.0 * math.pi * u + phase1)
            + amp2 * np.cos(8.0 * math.pi * u + phase2)
            + ridge1_height * np.exp(-0.5 * ((u - ridge1_pos) / ridge1_width) ** 2)
            + ridge2_height * np.exp(-0.5 * ((u - ridge2_pos) / ridge2_width) ** 2)
            + ripple
        )

    return np.maximum(elev, 5.0).astype(np.float64, copy=False)


def generate_synthetic_radials(
    n_radials: int,
    n_samples: int,
    *,
    max_distance_km: float = 15.0,
    tx_lat: float = 52.98,
    tx_lon: float = -0.02,
    seed: int = 0,
) -> list[SyntheticRadial]:
    """Generate deterministic mixed flat/hilly radials evenly spaced around 360 degrees."""
    if n_radials < 1:
        raise ValueError("n_radials must be at least 1.")
    distances_km = build_distance_grid_km(max_distance_km=max_distance_km, n_samples=n_samples)
    rng = np.random.default_rng(seed)
    radials: list[SyntheticRadial] = []
    for idx in range(n_radials):
        azimuth_deg = idx * (360.0 / n_radials)
        terrain_kind: TerrainKind = "flat" if idx % 2 == 0 else "hilly"
        elevations_m = _synthesize_elevation_profile(distances_km, terrain_kind, rng)
        rx_lats, rx_lons = _radial_coordinates(tx_lat, tx_lon, azimuth_deg, distances_km)
        radials.append(
            SyntheticRadial(
                azimuth_deg=azimuth_deg,
                terrain_kind=terrain_kind,
                distances_km=distances_km,
                elevations_m=elevations_m,
                rx_lats=rx_lats,
                rx_lons=rx_lons,
            )
        )
    return radials


def _run_warmup(
    radials: list[SyntheticRadial],
    scenario: BenchmarkScenario,
    warmup_calls: int,
) -> None:
    """Execute a small untimed warmup so import/interpreter caches settle."""
    if warmup_calls <= 0 or not radials:
        return
    for idx in range(min(warmup_calls, len(radials))):
        radial = radials[idx]
        p1812_path_loss(
            distances_km=radial.distances_km,
            elevations_m=radial.elevations_m,
            tx_height_m=scenario.tx_height_m,
            rx_height_m=scenario.rx_height_m,
            frequency_mhz=scenario.frequency_mhz,
            tx_lat=scenario.tx_lat,
            tx_lon=scenario.tx_lon,
            rx_lat=float(radial.rx_lats[-1]),
            rx_lon=float(radial.rx_lons[-1]),
            dn=scenario.dn,
            n0=scenario.n0,
        )


def benchmark_single_profile(
    spacing_m: int,
    n_samples: int,
    *,
    n_profiles: int = 1000,
    scenario: BenchmarkScenario = DEFAULT_SCENARIO,
    seed: int = 0,
    warmup_calls: int = 5,
) -> SingleProfileSummary:
    """Measure per-profile latency (median and p95 ms) over synthetic mixed terrain."""
    if n_profiles < 1:
        raise ValueError("n_profiles must be at least 1.")
    radials = generate_synthetic_radials(
        n_radials=n_profiles,
        n_samples=n_samples,
        max_distance_km=scenario.max_distance_km,
        tx_lat=scenario.tx_lat,
        tx_lon=scenario.tx_lon,
        seed=seed,
    )
    _run_warmup(radials, scenario, warmup_calls)

    latencies_ms = np.empty(n_profiles, dtype=np.float64)
    los_profiles = 0
    transhorizon_profiles = 0

    gc.collect()
    suite_start = time.perf_counter()
    for idx, radial in enumerate(radials):
        rx_lat = float(radial.rx_lats[-1])
        rx_lon = float(radial.rx_lons[-1])
        t0 = time.perf_counter()
        result = p1812_path_loss(
            distances_km=radial.distances_km,
            elevations_m=radial.elevations_m,
            tx_height_m=scenario.tx_height_m,
            rx_height_m=scenario.rx_height_m,
            frequency_mhz=scenario.frequency_mhz,
            tx_lat=scenario.tx_lat,
            tx_lon=scenario.tx_lon,
            rx_lat=rx_lat,
            rx_lon=rx_lon,
            dn=scenario.dn,
            n0=scenario.n0,
        )
        latencies_ms[idx] = (time.perf_counter() - t0) * 1000.0
        if not math.isfinite(result.basic_transmission_loss_db):
            raise RuntimeError("p1812_path_loss returned non-finite basic transmission loss.")
        if result.path_type == "los":
            los_profiles += 1
        else:
            transhorizon_profiles += 1
    total_s = time.perf_counter() - suite_start

    return SingleProfileSummary(
        spacing_m=int(spacing_m),
        n_samples=int(n_samples),
        distance_km=float(scenario.max_distance_km),
        n_profiles=int(n_profiles),
        median_ms=float(np.median(latencies_ms)),
        p95_ms=float(np.percentile(latencies_ms, 95)),
        mean_ms=float(np.mean(latencies_ms)),
        total_s=float(total_s),
        los_profiles=los_profiles,
        transhorizon_profiles=transhorizon_profiles,
    )


def benchmark_radial_coverage(
    spacing_m: int,
    samples_per_radial: int,
    *,
    target_radials: int = 360,
    measured_radials: int = 360,
    scenario: BenchmarkScenario = DEFAULT_SCENARIO,
    gate_limit_s: Optional[float] = None,
    seed: int = 0,
    warmup_calls: int = 5,
) -> RadialWorkloadSummary:
    """Measure an every-ring radial coverage workload on a single CPU core."""
    if target_radials < 1:
        raise ValueError("target_radials must be at least 1.")
    if measured_radials < 1 or measured_radials > target_radials:
        raise ValueError("measured_radials must be within [1, target_radials].")
    if gate_limit_s is not None and gate_limit_s <= 0.0:
        raise ValueError("gate_limit_s must be strictly positive when provided.")

    radials = generate_synthetic_radials(
        n_radials=measured_radials,
        n_samples=samples_per_radial,
        max_distance_km=scenario.max_distance_km,
        tx_lat=scenario.tx_lat,
        tx_lon=scenario.tx_lon,
        seed=seed,
    )
    ring_indices = ring_end_indices(
        radials[0].distances_km,
        min_distance_km=scenario.min_ring_distance_km,
        min_points=scenario.min_points,
    )
    if ring_indices.size == 0:
        raise ValueError("No valid rings satisfy min_ring_distance_km and min_points.")

    _run_warmup(radials, scenario, warmup_calls)

    ring_index_list = [int(i) for i in ring_indices]
    prepared_radials = [
        (r.distances_km, r.elevations_m, r.rx_lats.tolist(), r.rx_lons.tolist())
        for r in radials
    ]

    los_calls = 0
    transhorizon_calls = 0

    gc.collect()
    started = time.perf_counter()
    for d, h, rx_lats, rx_lons in prepared_radials:
        for end_idx in ring_index_list:
            stop = end_idx + 1
            result = p1812_path_loss(
                distances_km=d[:stop],
                elevations_m=h[:stop],
                tx_height_m=scenario.tx_height_m,
                rx_height_m=scenario.rx_height_m,
                frequency_mhz=scenario.frequency_mhz,
                tx_lat=scenario.tx_lat,
                tx_lon=scenario.tx_lon,
                rx_lat=rx_lats[end_idx],
                rx_lon=rx_lons[end_idx],
                dn=scenario.dn,
                n0=scenario.n0,
            )
            if not math.isfinite(result.basic_transmission_loss_db):
                raise RuntimeError("p1812_path_loss returned non-finite basic transmission loss.")
            if result.path_type == "los":
                los_calls += 1
            else:
                transhorizon_calls += 1
    measured_wall_s = time.perf_counter() - started

    rings_per_radial = len(ring_index_list)
    measured_calls = measured_radials * rings_per_radial
    equivalent_calls = target_radials * rings_per_radial
    scale_factor = float(target_radials) / float(measured_radials)
    equivalent_wall_s = measured_wall_s * scale_factor
    ms_per_call = (measured_wall_s / measured_calls) * 1000.0

    if gate_limit_s is None:
        gate_status: GateStatus = "INFO"
    elif equivalent_wall_s <= gate_limit_s:
        gate_status = "PASS"
    else:
        gate_status = "FAIL"

    return RadialWorkloadSummary(
        spacing_m=int(spacing_m),
        samples_per_radial=int(samples_per_radial),
        rings_per_radial=rings_per_radial,
        target_radials=int(target_radials),
        measured_radials=int(measured_radials),
        scale_factor=scale_factor,
        measured_calls=measured_calls,
        equivalent_calls=equivalent_calls,
        measured_wall_s=float(measured_wall_s),
        equivalent_wall_s=float(equivalent_wall_s),
        ms_per_call=float(ms_per_call),
        los_calls=los_calls,
        transhorizon_calls=transhorizon_calls,
        gate_limit_s=gate_limit_s,
        gate_status=gate_status,
    )


def _collect_environment() -> dict[str, str]:
    """Capture host and library versions for reproducible benchmark reporting."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine() or "unknown",
        "cpu_count": str(os.cpu_count() or 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "execution_mode": "1 CPU core (pure NumPy, zero multiprocessing)",
    }


def run_speed_benchmark(
    *,
    full_30m: bool = False,
    seed: int = 0,
    scenario: BenchmarkScenario = DEFAULT_SCENARIO,
    single_profiles: int = DEFAULT_SINGLE_PROFILES,
    target_radials: int = DEFAULT_TARGET_RADIALS,
    measured_radials_90m: Optional[int] = None,
    measured_radials_30m: Optional[int] = None,
    gate_limit_90m_s: float = GO_GATE_90M_SECONDS,
    warmup_calls: int = 5,
) -> SpeedBenchmarkReport:
    """Execute single-profile and every-ring radial benchmarks and evaluate the 90 m Go gate."""
    radials_90m = target_radials if measured_radials_90m is None else measured_radials_90m
    if measured_radials_30m is not None:
        radials_30m = measured_radials_30m
    elif full_30m:
        radials_30m = target_radials
    else:
        radials_30m = max(1, target_radials // DEFAULT_30M_SCALE_DIVISOR)

    single_90m = benchmark_single_profile(
        spacing_m=SPACING_90M,
        n_samples=SAMPLES_90M,
        n_profiles=single_profiles,
        scenario=scenario,
        seed=seed,
        warmup_calls=warmup_calls,
    )
    single_30m = benchmark_single_profile(
        spacing_m=SPACING_30M,
        n_samples=SAMPLES_30M,
        n_profiles=single_profiles,
        scenario=scenario,
        seed=seed + 1,
        warmup_calls=warmup_calls,
    )

    workload_90m = benchmark_radial_coverage(
        spacing_m=SPACING_90M,
        samples_per_radial=SAMPLES_90M,
        target_radials=target_radials,
        measured_radials=radials_90m,
        scenario=scenario,
        gate_limit_s=gate_limit_90m_s,
        seed=seed + 2,
        warmup_calls=warmup_calls,
    )
    workload_30m = benchmark_radial_coverage(
        spacing_m=SPACING_30M,
        samples_per_radial=SAMPLES_30M,
        target_radials=target_radials,
        measured_radials=radials_30m,
        scenario=scenario,
        gate_limit_s=None,
        seed=seed + 3,
        warmup_calls=warmup_calls,
    )

    go_gate_passed = workload_90m.gate_status == "PASS"
    go_gate_status: GoGateVerdict = "PASS" if go_gate_passed else "FAIL"

    return SpeedBenchmarkReport(
        environment=_collect_environment(),
        parameters={
            **asdict(scenario),
            "single_profiles": single_profiles,
            "target_radials": target_radials,
            "full_30m": bool(full_30m),
            "seed": int(seed),
        },
        single_profile=(single_90m, single_30m),
        radial_workloads=(workload_90m, workload_30m),
        go_gate_passed=go_gate_passed,
        go_gate_status=go_gate_status,
        go_gate_90m_wall_s=workload_90m.equivalent_wall_s,
        go_gate_limit_s=float(gate_limit_90m_s),
    )


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_gate_cell(workload: RadialWorkloadSummary) -> str:
    if workload.gate_limit_s is None:
        return "INFO (Phase 2b input)"
    op = "<=" if workload.gate_status == "PASS" else ">"
    return f"{workload.gate_status} ({op} {workload.gate_limit_s:.1f} s)"


def format_markdown_report(report: SpeedBenchmarkReport) -> str:
    """Format structured benchmark metrics as Markdown suitable for results.md."""
    env = report.environment
    params = report.parameters

    single_rows = [
        [
            f"{s.spacing_m} m",
            f"{s.n_samples:,}",
            f"{s.distance_km:.1f} km",
            f"{s.n_profiles:,}",
            f"{s.median_ms:.4f}",
            f"{s.p95_ms:.4f}",
            f"{s.mean_ms:.4f}",
            f"{s.total_s:.3f}",
            f"{s.los_profiles:,} / {s.transhorizon_profiles:,}",
        ]
        for s in report.single_profile
    ]

    radial_rows = [
        [
            f"{w.spacing_m} m",
            f"{w.samples_per_radial:,}",
            f"{w.rings_per_radial:,}",
            f"{w.measured_radials} / {w.target_radials}",
            f"{w.scale_factor:.1f}x",
            f"{w.measured_calls:,}",
            f"{w.equivalent_calls:,}",
            f"{w.measured_wall_s:.2f}",
            f"{w.equivalent_wall_s:.2f}",
            f"{w.ms_per_call:.4f}",
            f"{w.los_calls:,} / {w.transhorizon_calls:,}",
            _format_gate_cell(w),
        ]
        for w in report.radial_workloads
    ]

    sections = [
        "## Pure-NumPy ITU-R P.1812-8 Speed Benchmark",
        "",
        (
            f"Environment: {env['platform']} ({env['machine']}, {env['cpu_count']} CPUs available); "
            f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}; "
            f"{env['execution_mode']}."
        ),
        (
            f"Parameters: f={params['frequency_mhz']:.2f} MHz, tx_height={params['tx_height_m']:.1f} m, "
            f"rx_height={params['rx_height_m']:.1f} m, explicit DN={params['dn']:.1f}, N0={params['n0']:.1f}, "
            f"range={params['max_distance_km']:.1f} km (rings >= {params['min_ring_distance_km'] * 1000:.0f} m "
            f"and >= {params['min_points']} points), mixed 50/50 flat/hilly terrain, seed={params['seed']}."
        ),
        "",
        "### Single-profile latency (ms/profile)",
        "",
        _format_table(
            [
                "spacing",
                "samples",
                "distance",
                "profiles",
                "median ms/profile",
                "p95 ms/profile",
                "mean ms/profile",
                "total s",
                "LOS / transhorizon",
            ],
            single_rows,
        ),
        "",
        f"### Every-ring {params['target_radials']}-radial x {params['max_distance_km']:.0f} km coverage workload (1 CPU core)",
        "",
        _format_table(
            [
                "spacing",
                "samples/radial",
                "rings/radial",
                "measured radials",
                "scale",
                "measured calls",
                "equivalent calls",
                "measured s",
                "equivalent s",
                "ms/call",
                "LOS / transhorizon",
                "gate status",
            ],
            radial_rows,
        ),
        "",
        (
            f"**90 m Go/Stop gate (<= {report.go_gate_limit_s:.1f} s on 1 CPU core):** "
            f"{report.go_gate_status} ({report.go_gate_90m_wall_s:.2f} s)"
        ),
    ]
    return "\n".join(sections)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the pure-NumPy P.1812 speed benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Offline 1-core pure-NumPy ITU-R P.1812-8 speed benchmark "
            "(single-profile latency and every-ring 360-radial x 15 km coverage)."
        )
    )
    parser.add_argument(
        "--full-30m",
        action="store_true",
        help=(
            "Execute all 360 radials directly for the 30 m workload instead of "
            "measuring 36 radials scaled x10."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic RNG seed for synthetic mixed flat/hilly terrain (default: 0).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint printing Markdown benchmark results to stdout."""
    args = parse_args(argv)
    report = run_speed_benchmark(full_30m=args.full_30m, seed=args.seed)
    print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
