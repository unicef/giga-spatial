"""Offline UK Ofcom rural accuracy benchmark for ITU-R P.1812-8 over SRTM.

Evaluates SRTM surface-model elevation used as ``h`` (with optional clutter
through ``PathProfileBuilder``) against Ofcom sub-6 GHz drive-test measurements
at Boston, Merthyr Tydfil, and Scar Hill (915.95 MHz and 5850.00 MHz).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import importlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any, Iterator, Literal, Mapping, Optional, Sequence
from urllib.parse import urljoin
import zipfile

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import requests
import scipy

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gigaspatial.core.io.local_data_store import LocalDataStore  # noqa: E402
from gigaspatial.handlers.esa_worldcover import ESAWorldCoverHandler  # noqa: E402
from gigaspatial.handlers.eth_canopy_height import ETHCanopyHeightHandler  # noqa: E402
from gigaspatial.handlers.ghsl import GHSLDataHandler  # noqa: E402
from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig, NasaSRTMDownloader  # noqa: E402
from gigaspatial.processing.elevation.srtm_manager import SRTMManager  # noqa: E402
from gigaspatial.processing.rf.clutter import (  # noqa: E402
    WORLDCOVER_TABLE2_HEIGHTS_M,
    CallableClutterSource,
    ClutterSource,
    GlobalStackClutterSource,
)
from gigaspatial.processing.rf.p1812 import p1812_path_loss  # noqa: E402
from gigaspatial.processing.rf.profile import PathProfileBuilder  # noqa: E402

SRTMResolution = Literal["30m", "90m"]
DNMode = Literal["itur", "climate_zone_fallback"]
ClutterMode = Literal["none", "global_stack", "table2"]

_EARTH_RADIUS_KM: float = 6371.0
MIN_DISTANCE_KM: float = 0.25
DEFAULT_NOISE_MARGIN_DB: float = 6.0
DEFAULT_SAMPLES: int = 1000
DEFAULT_DISTANCE_BINS: int = 10
RMSE_TARGET_915_DB: float = 15.0
RMSE_TARGET_5850_DB: float = 16.0
BIAS_TARGET_MIN_DB: float = -10.0
BIAS_TARGET_MAX_DB: float = 6.0
GRID_OFFSET_DIAGNOSTIC_M: float = 15.0

# Pre-registered Phase 2b confirmatory gates (frozen prior to benchmark run).
GATE_5850_POOLED_RMSE_DB: float = 13.5
GATE_5850_POOLED_BIAS_MIN_DB: float = -4.0
GATE_5850_POOLED_BIAS_MAX_DB: float = 4.0
GATE_5850_SITE_RMSE_DB: float = 15.5
GATE_5850_SITE_BIAS_MIN_DB: float = -7.5
GATE_5850_SITE_BIAS_MAX_DB: float = 5.0
GATE_915_POOLED_RMSE_DB: float = 9.5
GATE_915_SITE_RMSE_DB: float = 11.0
GATE_915_POOLED_BIAS_MIN_DB: float = -4.0
GATE_915_POOLED_BIAS_MAX_DB: float = 4.0

LandCoverStratum = Literal["vegetated_dominant", "built_up_dominant", "open_uncluttered"]
ClutterPositionStratum = Literal["near_terminal", "interior_only", "uncluttered"]
LAND_COVER_STRATA_ORDER: tuple[LandCoverStratum, ...] = (
    "vegetated_dominant",
    "built_up_dominant",
    "open_uncluttered",
)
CLUTTER_POSITION_STRATA_ORDER: tuple[ClutterPositionStratum, ...] = (
    "near_terminal",
    "interior_only",
    "uncluttered",
)
_WORLDCOVER_BUILT_UP_CODE: int = 50
DEFAULT_CACHE_DIR: Path = Path(__file__).resolve().parent / ".cache"
DEFAULT_OFCOM_SUBDIR: str = "ofcom"
DEFAULT_SRTM_SUBDIR: str = "srtm"
DEFAULT_CLUTTER_SUBDIR: str = "clutter"
DEFAULT_SRTM_CACHE_SIZE: int = 16
OFCOM_OPEN_DATA_PAGE_URL: str = "https://www.ofcom.org.uk/about-ofcom/our-research/opendata"
OFCOM_DATASET_TITLE: str = (
    "UK radiowave propagation measurement data for frequencies below 6 GHz"
)
RESOLUTION_SPACING_M: dict[SRTMResolution, float] = {
    "30m": 30.0,
    "90m": 90.0,
}
_EXPECTED_HGT_BYTES: dict[SRTMResolution, int] = {
    "30m": 3601 * 3601 * 2,
    "90m": 1201 * 1201 * 2,
}


@dataclass(frozen=True, slots=True)
class OfcomDatasetSpec:
    """Canonical definition of one UK Ofcom rural location-frequency CSV."""

    key: str
    location: str
    site_aliases: tuple[str, ...]
    frequency_mhz: float
    filename: str
    terrain: str
    rmse_target_db: float
    bias_min_db: float = BIAS_TARGET_MIN_DB
    bias_max_db: float = BIAS_TARGET_MAX_DB


OFCOM_DATASETS: tuple[OfcomDatasetSpec, ...] = (
    OfcomDatasetSpec(
        key="boston_915",
        location="Boston",
        site_aliases=("boston",),
        frequency_mhz=915.95,
        filename="boston915.csv",
        terrain="flat",
        rmse_target_db=RMSE_TARGET_915_DB,
    ),
    OfcomDatasetSpec(
        key="boston_5850",
        location="Boston",
        site_aliases=("boston",),
        frequency_mhz=5850.0,
        filename="boston5850.csv",
        terrain="flat",
        rmse_target_db=RMSE_TARGET_5850_DB,
    ),
    OfcomDatasetSpec(
        key="merthyr_915",
        location="Merthyr Tydfil",
        site_aliases=("merthyr", "merthyr tydfil", "merthyrtydfil"),
        frequency_mhz=915.95,
        filename="merthyr915.csv",
        terrain="hilly",
        rmse_target_db=RMSE_TARGET_915_DB,
    ),
    OfcomDatasetSpec(
        key="merthyr_5850",
        location="Merthyr Tydfil",
        site_aliases=("merthyr", "merthyr tydfil", "merthyrtydfil"),
        frequency_mhz=5850.0,
        filename="merthyr5850.csv",
        terrain="hilly",
        rmse_target_db=RMSE_TARGET_5850_DB,
    ),
    OfcomDatasetSpec(
        key="scarhill_915",
        location="Scar Hill",
        site_aliases=("scar hill", "scarhill"),
        frequency_mhz=915.95,
        filename="scarhill915.csv",
        terrain="rural/hilly",
        rmse_target_db=RMSE_TARGET_915_DB,
    ),
    OfcomDatasetSpec(
        key="scarhill_5850",
        location="Scar Hill",
        site_aliases=("scar hill", "scarhill"),
        frequency_mhz=5850.0,
        filename="scarhill5850.csv",
        terrain="rural/hilly",
        rmse_target_db=RMSE_TARGET_5850_DB,
    ),
)
OFCOM_DATASETS_BY_KEY: dict[str, OfcomDatasetSpec] = {
    spec.key: spec for spec in OFCOM_DATASETS
}

_REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "site name",
    "site latitude (deg)",
    "site longitude (deg)",
    "frequency (mhz)",
    "tx antenna height (m)",
    "adjusted e.i.r.p. (dbm)",
    "rx antenna height (m)",
    "system noise floor (dbm)",
    "number of records",
)


@dataclass(frozen=True, slots=True)
class OfcomMetadata:
    """Parsed 9-row metadata header from an Ofcom sub-6 GHz measurement CSV."""

    site_name: str
    tx_lat: float
    tx_lon: float
    frequency_mhz: float
    tx_height_m: float
    adjusted_eirp_dbm: float
    rx_height_m: float
    noise_floor_dbm: float
    declared_records: int
    source_path: Path


@dataclass(frozen=True, slots=True)
class OfcomDataset:
    """Filtered Ofcom drive-test measurements and measured basic transmission loss."""

    metadata: OfcomMetadata
    total_rows: int
    dropped_short_distance: int
    dropped_noise_floor: int
    dropped_invalid: int
    noise_threshold_dbm: float
    min_distance_km: float
    rx_lats: NDArray[np.float64]
    rx_lons: NDArray[np.float64]
    distances_km: NDArray[np.float64]
    received_power_dbm: NDArray[np.float64]
    measured_loss_db: NDArray[np.float64]

    @property
    def valid_count(self) -> int:
        return int(self.measured_loss_db.shape[0])


@dataclass(frozen=True, slots=True)
class _OfcomColumns:
    """Zero-based column indices in row 10 of an Ofcom measurement CSV."""

    rx_lat: int
    rx_lon: int
    local_mean_dbm: int


def _haversine_km(
    tx_lat: float,
    tx_lon: float,
    rx_lats: NDArray[np.float64] | float,
    rx_lons: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Compute great-circle distance (km) from TX to RX coordinate(s)."""
    lat1 = math.radians(tx_lat)
    lon1 = math.radians(tx_lon)
    lat2 = np.radians(np.asarray(rx_lats, dtype=np.float64))
    lon2 = np.radians(np.asarray(rx_lons, dtype=np.float64))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(0.5 * dlat) ** 2
        + math.cos(lat1) * np.cos(lat2) * (np.sin(0.5 * dlon) ** 2)
    )
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _parse_float_header(raw_meta: dict[str, str], key: str, path: Path) -> float:
    raw = raw_meta[key]
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Malformed Ofcom CSV header in {path}: expected float for '{key}', got {raw!r}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Malformed Ofcom CSV header in {path}: non-finite value for '{key}'."
        )
    return value


def _parse_int_header(raw_meta: dict[str, str], key: str, path: Path) -> int:
    raw = raw_meta[key].replace(" ", "")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Malformed Ofcom CSV header in {path}: expected integer for '{key}', got {raw!r}."
        ) from exc
    if value < 0:
        raise ValueError(
            f"Malformed Ofcom CSV header in {path}: negative integer for '{key}'."
        )
    return value


def _find_column_index(columns: list[str], candidates: tuple[str, ...], path: Path) -> int:
    normalized = [col.strip().lower() for col in columns]
    for candidate in candidates:
        if candidate in normalized:
            return normalized.index(candidate)
    raise ValueError(
        f"Malformed Ofcom CSV header in {path}: missing expected column matching {candidates}."
    )


def parse_ofcom_header(csv_path: Path | str) -> tuple[OfcomMetadata, _OfcomColumns]:
    """Parse the 10-row Ofcom CSV metadata and column header block."""
    path = Path(csv_path)
    raw_meta: dict[str, str] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_idx in range(1, 10):
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"Malformed Ofcom CSV header in {path}: ended early at row {row_idx}."
                )
            first_field = line.split(",", 1)[0].strip()
            if ":" not in first_field:
                raise ValueError(
                    f"Malformed Ofcom CSV header in {path} at row {row_idx}: expected 'Key: Value'."
                )
            key, value = first_field.split(":", 1)
            raw_meta[key.strip().lower()] = value.strip()

        col_line = handle.readline()
        if not col_line:
            raise ValueError(
                f"Malformed Ofcom CSV header in {path}: missing row 10 column header."
            )

    missing_keys = [k for k in _REQUIRED_METADATA_KEYS if k not in raw_meta]
    if missing_keys:
        raise ValueError(
            f"Malformed Ofcom CSV header in {path}: missing keys {missing_keys}."
        )

    columns = [col.strip() for col in col_line.strip().split(",")]
    lat_idx = _find_column_index(columns, ("rx latitude (deg)", "rx latitude"), path)
    lon_idx = _find_column_index(columns, ("rx longitude (deg)", "rx longitude"), path)
    power_idx = _find_column_index(
        columns,
        ("local mean measurement (dbm)", "received power (dbm)"),
        path,
    )

    metadata = OfcomMetadata(
        site_name=raw_meta["site name"],
        tx_lat=_parse_float_header(raw_meta, "site latitude (deg)", path),
        tx_lon=_parse_float_header(raw_meta, "site longitude (deg)", path),
        frequency_mhz=_parse_float_header(raw_meta, "frequency (mhz)", path),
        tx_height_m=_parse_float_header(raw_meta, "tx antenna height (m)", path),
        adjusted_eirp_dbm=_parse_float_header(raw_meta, "adjusted e.i.r.p. (dbm)", path),
        rx_height_m=_parse_float_header(raw_meta, "rx antenna height (m)", path),
        noise_floor_dbm=_parse_float_header(raw_meta, "system noise floor (dbm)", path),
        declared_records=_parse_int_header(raw_meta, "number of records", path),
        source_path=path,
    )
    return metadata, _OfcomColumns(
        rx_lat=lat_idx,
        rx_lon=lon_idx,
        local_mean_dbm=power_idx,
    )


def load_ofcom_measurements(
    csv_path: Path | str,
    *,
    min_distance_km: float = MIN_DISTANCE_KM,
    noise_margin_db: float = DEFAULT_NOISE_MARGIN_DB,
) -> OfcomDataset:
    """Load an Ofcom sub-6 GHz CSV, filter noise/short links, and compute basic transmission loss.

    Per Ofcom's technical specification (``sub-6ghz-propagation-measurement-data.pdf``,
    Tables 2, 3, A1.1, and A1.2), ``Adjusted e.i.r.p. (dBm)`` already includes both
    transmit e.i.r.p. and total receive path gain (Rx antenna gain, feeder/filter/splitter
    losses, and external LNA gain where fitted), so:

        measured_loss_db = adjusted_eirp_dbm - local_mean_measurement_dbm

    Section 6 of the Ofcom specification recommends a 6 dB margin above the CSV
    ``System noise floor (dBm)`` (configurable via ``noise_margin_db``; pass ``0.0``
    to filter strictly at the raw CSV noise floor).
    """
    if min_distance_km < 0.0 or not math.isfinite(min_distance_km):
        raise ValueError("min_distance_km must be finite and non-negative.")
    if noise_margin_db < 0.0 or not math.isfinite(noise_margin_db):
        raise ValueError("noise_margin_db must be finite and non-negative.")

    path = Path(csv_path)
    metadata, cols = parse_ofcom_header(path)
    noise_threshold_dbm = metadata.noise_floor_dbm + float(noise_margin_db)

    try:
        frame = pd.read_csv(
            path,
            skiprows=10,
            header=None,
            usecols=[cols.rx_lat, cols.rx_lon, cols.local_mean_dbm],
            encoding="utf-8-sig",
        )
    except pd.errors.EmptyDataError:
        empty = np.empty(0, dtype=np.float64)
        return OfcomDataset(
            metadata=metadata,
            total_rows=0,
            dropped_short_distance=0,
            dropped_noise_floor=0,
            dropped_invalid=0,
            noise_threshold_dbm=noise_threshold_dbm,
            min_distance_km=float(min_distance_km),
            rx_lats=empty,
            rx_lons=empty,
            distances_km=empty,
            received_power_dbm=empty,
            measured_loss_db=empty,
        )

    total_rows = int(len(frame))
    rx_lats_raw = pd.to_numeric(frame[cols.rx_lat], errors="coerce").to_numpy(dtype=np.float64)
    rx_lons_raw = pd.to_numeric(frame[cols.rx_lon], errors="coerce").to_numpy(dtype=np.float64)
    rx_dbm_raw = pd.to_numeric(frame[cols.local_mean_dbm], errors="coerce").to_numpy(dtype=np.float64)

    finite_mask = (
        np.isfinite(rx_lats_raw)
        & np.isfinite(rx_lons_raw)
        & np.isfinite(rx_dbm_raw)
        & (np.abs(rx_lats_raw) <= 80.0)
        & (np.abs(rx_lons_raw) <= 180.0)
    )
    dropped_invalid = int(np.count_nonzero(~finite_mask))

    rx_lats_f = rx_lats_raw[finite_mask]
    rx_lons_f = rx_lons_raw[finite_mask]
    rx_dbm_f = rx_dbm_raw[finite_mask]

    distances_f = _haversine_km(
        metadata.tx_lat, metadata.tx_lon, rx_lats_f, rx_lons_f
    )
    dist_ok = distances_f >= float(min_distance_km)
    dropped_short_distance = int(np.count_nonzero(~dist_ok))

    noise_ok = rx_dbm_f >= noise_threshold_dbm
    dropped_noise_floor = int(np.count_nonzero(dist_ok & ~noise_ok))

    keep = dist_ok & noise_ok
    rx_lats = rx_lats_f[keep]
    rx_lons = rx_lons_f[keep]
    distances_km = distances_f[keep]
    received_power_dbm = rx_dbm_f[keep]
    measured_loss_db = metadata.adjusted_eirp_dbm - received_power_dbm

    return OfcomDataset(
        metadata=metadata,
        total_rows=total_rows,
        dropped_short_distance=dropped_short_distance,
        dropped_noise_floor=dropped_noise_floor,
        dropped_invalid=dropped_invalid,
        noise_threshold_dbm=noise_threshold_dbm,
        min_distance_km=float(min_distance_km),
        rx_lats=rx_lats,
        rx_lons=rx_lons,
        distances_km=distances_km,
        received_power_dbm=received_power_dbm,
        measured_loss_db=measured_loss_db,
    )


@dataclass(frozen=True, slots=True)
class StratifiedSample:
    """Deterministic distance-stratified subset of valid Ofcom measurements."""

    rx_lats: NDArray[np.float64]
    rx_lons: NDArray[np.float64]
    distances_km: NDArray[np.float64]
    measured_loss_db: NDArray[np.float64]
    bin_counts: tuple[int, ...]

    @property
    def count(self) -> int:
        return int(self.measured_loss_db.shape[0])


def _allocate_bin_quotas(capacities: list[int], target: int) -> list[int]:
    """Water-fill sample quotas across non-empty distance bins up to ``target``."""
    allocations = [0] * len(capacities)
    remaining = target
    while remaining > 0:
        active = [
            idx for idx, cap in enumerate(capacities) if allocations[idx] < cap
        ]
        if not active:
            break
        share = remaining // len(active)
        if share == 0:
            # Spread leftover slots evenly across active strata.
            positions = np.linspace(0, len(active) - 1, remaining)
            chosen_slots = [active[int(round(pos))] for pos in positions]
            # Deduplicate while preserving deterministic spread.
            seen: set[int] = set()
            unique_slots: list[int] = []
            for slot in chosen_slots:
                if slot not in seen:
                    seen.add(slot)
                    unique_slots.append(slot)
            for slot in active:
                if len(unique_slots) == remaining:
                    break
                if slot not in seen:
                    seen.add(slot)
                    unique_slots.append(slot)
            for slot in unique_slots[:remaining]:
                allocations[slot] += 1
            remaining = 0
        else:
            for idx in active:
                add = min(share, capacities[idx] - allocations[idx])
                allocations[idx] += add
                remaining -= add
    return allocations


def stratified_distance_sample(
    dataset: OfcomDataset,
    *,
    n_samples: int = DEFAULT_SAMPLES,
    n_bins: int = DEFAULT_DISTANCE_BINS,
    seed: int = 0,
) -> StratifiedSample:
    """Draw a deterministic distance-stratified subsample from valid Ofcom measurements."""
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    if dataset.valid_count == 0:
        raise ValueError("Cannot sample from an OfcomDataset with zero valid measurements.")

    distances = dataset.distances_km
    d_min = float(np.min(distances))
    d_max = float(np.max(distances))

    if d_max <= d_min or n_bins == 1:
        bin_edges = np.array([d_min, d_max], dtype=np.float64)
        bin_ids = np.zeros(dataset.valid_count, dtype=np.intp)
        actual_bins = 1
    else:
        bin_edges = np.linspace(d_min, d_max, n_bins + 1, dtype=np.float64)
        # Right-inclusive upper edge so d_max falls in the last bin.
        bin_ids = np.searchsorted(bin_edges[1:-1], distances, side="right")
        actual_bins = n_bins

    bin_members = [
        np.flatnonzero(bin_ids == b) for b in range(actual_bins)
    ]
    capacities = [int(members.size) for members in bin_members]
    target = min(int(n_samples), dataset.valid_count)
    quotas = _allocate_bin_quotas(capacities, target)

    rng = np.random.default_rng(seed)
    selected_chunks: list[NDArray[np.intp]] = []
    for members, quota in zip(bin_members, quotas):
        if quota <= 0:
            continue
        if quota == members.size:
            chosen = members
        else:
            chosen = np.sort(rng.choice(members, size=quota, replace=False))
        selected_chunks.append(chosen)

    selected = np.sort(np.concatenate(selected_chunks))
    return StratifiedSample(
        rx_lats=dataset.rx_lats[selected],
        rx_lons=dataset.rx_lons[selected],
        distances_km=dataset.distances_km[selected],
        measured_loss_db=dataset.measured_loss_db[selected],
        bin_counts=tuple(quotas),
    )


@dataclass(frozen=True, slots=True)
class AccuracyMetrics:
    """Error summary statistics comparing predicted vs measured basic transmission loss."""

    sample_count: int
    mean_bias_db: float
    rmse_db: float
    mae_db: float
    p90_abs_error_db: float
    rmse_target_db: float
    bias_min_db: float
    bias_max_db: float
    meets_rmse_target: bool
    meets_bias_target: bool
    meets_targets: bool


def rmse_target_for_frequency(frequency_mhz: float) -> float:
    """Return the spec RMSE review target (dB) for 915.95 MHz vs 5850.00 MHz."""
    if frequency_mhz < 2000.0:
        return RMSE_TARGET_915_DB
    return RMSE_TARGET_5850_DB


def compute_accuracy_metrics(
    predicted_db: NDArray[np.float64] | list[float],
    measured_db: NDArray[np.float64] | list[float],
    *,
    frequency_mhz: float,
    rmse_target_db: Optional[float] = None,
    bias_min_db: float = BIAS_TARGET_MIN_DB,
    bias_max_db: float = BIAS_TARGET_MAX_DB,
) -> AccuracyMetrics:
    """Compute mean bias (predicted - measured), RMSE, MAE, p90 |error|, and review targets."""
    pred = np.asarray(predicted_db, dtype=np.float64)
    meas = np.asarray(measured_db, dtype=np.float64)
    if pred.ndim != 1 or meas.ndim != 1 or pred.shape != meas.shape:
        raise ValueError("predicted_db and measured_db must be 1D arrays with matching shape.")
    if pred.size == 0:
        raise ValueError("Cannot compute accuracy metrics on empty arrays.")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(meas))):
        raise ValueError("predicted_db and measured_db must contain only finite values.")

    errors = pred - meas
    abs_errors = np.abs(errors)
    mean_bias = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors * errors)))
    mae = float(np.mean(abs_errors))
    p90 = float(np.percentile(abs_errors, 90))

    target_rmse = (
        rmse_target_for_frequency(frequency_mhz)
        if rmse_target_db is None
        else float(rmse_target_db)
    )
    meets_rmse = rmse <= target_rmse
    meets_bias = bias_min_db <= mean_bias <= bias_max_db
    return AccuracyMetrics(
        sample_count=int(pred.size),
        mean_bias_db=mean_bias,
        rmse_db=rmse,
        mae_db=mae,
        p90_abs_error_db=p90,
        rmse_target_db=target_rmse,
        bias_min_db=float(bias_min_db),
        bias_max_db=float(bias_max_db),
        meets_rmse_target=meets_rmse,
        meets_bias_target=meets_bias,
        meets_targets=meets_rmse and meets_bias,
    )


@dataclass(frozen=True, slots=True)
class FileEvaluationSummary:
    """Accuracy and execution summary for one location-frequency pair and DN mode."""

    dataset_key: str
    location: str
    terrain: str
    frequency_mhz: float
    dn_mode: DNMode
    dn_source_observed: str
    mean_dn: float
    resolution: SRTMResolution
    total_rows: int
    valid_rows: int
    evaluated_rows: int
    skipped_profile_rows: int
    los_count: int
    transhorizon_count: int
    noise_threshold_dbm: float
    metrics: AccuracyMetrics
    wall_s: float


@dataclass(frozen=True, slots=True)
class PooledEvaluationSummary:
    """Pooled error statistics across all evaluated sites for one arm, frequency, and DN mode."""

    arm: str
    frequency_mhz: float
    dn_mode: DNMode
    sample_count: int
    mean_bias_db: float
    rmse_db: float
    mae_db: float
    p90_abs_error_db: float


@dataclass(frozen=True, slots=True)
class StratumSummary:
    """Error summary statistics for one stratified subset of links."""

    stratum: str
    sample_count: int
    mean_bias_db: Optional[float]
    rmse_db: Optional[float]
    mae_db: Optional[float]
    p90_abs_error_db: Optional[float]
    mean_delta_loss_db: Optional[float] = None
    baseline_mean_bias_db: Optional[float] = None
    baseline_rmse_db: Optional[float] = None


@dataclass(frozen=True, slots=True)
class StratifiedBreakdown:
    """Collection of stratum error summaries for one scope (pooled or site) and frequency."""

    scope: str
    frequency_mhz: float
    dn_mode: DNMode
    strata: tuple[StratumSummary, ...]


@dataclass(frozen=True, slots=True)
class GateCheckResult:
    """Pass/fail record for one pre-registered Phase 2b confirmatory gate."""

    gate_id: str
    description: str
    frequency_mhz: float
    scope: str
    metric: str
    measured_value: float
    threshold_desc: str
    passed: bool


def classify_land_cover_dominance(
    clutter_heights_m: NDArray[np.float64],
    land_cover_class: Optional[pd.arrays.IntegerArray],
) -> LandCoverStratum:
    """Classify a path by dominant interior clutter type (built-up vs vegetated vs open).

    Inspects interior samples ``1 .. n-2`` (matching ITU-R P.1812-8 Section 3.2.1):
    - ``"open_uncluttered"`` when every interior clutter height is ``0.0`` m.
    - ``"built_up_dominant"`` when total interior clutter height on ESA WorldCover
      class ``50`` (Built-up) strictly exceeds total interior clutter height on
      all non-built-up classes.
    - ``"vegetated_dominant"`` otherwise (non-zero interior clutter dominated by
      tree cover / canopy height).
    """
    r = np.asarray(clutter_heights_m, dtype=np.float64)
    if r.ndim != 1 or r.size < 3:
        return "open_uncluttered"
    interior_r = r[1:-1]
    if not np.any(interior_r > 0.0):
        return "open_uncluttered"
    if land_cover_class is None:
        return "vegetated_dominant"

    interior_lc = land_cover_class[1:-1]
    is_built = np.asarray(
        [
            (not pd.isna(code)) and int(code) == _WORLDCOVER_BUILT_UP_CODE
            for code in interior_lc
        ],
        dtype=bool,
    )
    built_sum = float(np.sum(interior_r[is_built]))
    veg_sum = float(np.sum(interior_r[~is_built]))
    if built_sum > veg_sum:
        return "built_up_dominant"
    return "vegetated_dominant"


def classify_clutter_position(
    clutter_heights_m: NDArray[np.float64],
) -> ClutterPositionStratum:
    """Classify a path by whether clutter appears at near-terminal samples ``R[1]``/``R[n-2]``."""
    r = np.asarray(clutter_heights_m, dtype=np.float64)
    if r.ndim != 1 or r.size < 3:
        return "uncluttered"
    if float(r[1]) > 0.0 or float(r[-2]) > 0.0:
        return "near_terminal"
    if r.size > 4 and np.any(r[2:-2] > 0.0):
        return "interior_only"
    return "uncluttered"


def summarize_stratified_errors(
    predicted_db: NDArray[np.float64] | Sequence[float],
    measured_db: NDArray[np.float64] | Sequence[float],
    labels: Sequence[str],
    *,
    baseline_predicted_db: Optional[NDArray[np.float64] | Sequence[float]] = None,
    strata_order: Optional[Sequence[str]] = None,
) -> tuple[StratumSummary, ...]:
    """Compute per-stratum bias, RMSE, MAE, p90 |err|, and optional baseline delta."""
    pred = np.asarray(predicted_db, dtype=np.float64)
    meas = np.asarray(measured_db, dtype=np.float64)
    base = (
        np.asarray(baseline_predicted_db, dtype=np.float64)
        if baseline_predicted_db is not None
        else None
    )
    if pred.shape != meas.shape or len(labels) != pred.size:
        raise ValueError("predicted_db, measured_db, and labels must have matching lengths.")
    if base is not None and base.shape != pred.shape:
        raise ValueError("baseline_predicted_db must match predicted_db shape.")

    label_arr = np.asarray(list(labels), dtype=object)
    ordered_names = (
        list(strata_order)
        if strata_order is not None
        else sorted(set(labels))
    )
    summaries: list[StratumSummary] = []
    for name in ordered_names:
        mask = label_arr == name
        count = int(np.count_nonzero(mask))
        if count == 0:
            summaries.append(
                StratumSummary(
                    stratum=name,
                    sample_count=0,
                    mean_bias_db=None,
                    rmse_db=None,
                    mae_db=None,
                    p90_abs_error_db=None,
                    mean_delta_loss_db=None,
                    baseline_mean_bias_db=None,
                    baseline_rmse_db=None,
                )
            )
            continue
        err = pred[mask] - meas[mask]
        abs_err = np.abs(err)
        mean_delta: Optional[float] = None
        base_bias: Optional[float] = None
        base_rmse: Optional[float] = None
        if base is not None:
            mean_delta = float(np.mean(pred[mask] - base[mask]))
            base_err = base[mask] - meas[mask]
            base_bias = float(np.mean(base_err))
            base_rmse = float(np.sqrt(np.mean(base_err * base_err)))
        summaries.append(
            StratumSummary(
                stratum=name,
                sample_count=count,
                mean_bias_db=float(np.mean(err)),
                rmse_db=float(np.sqrt(np.mean(err * err))),
                mae_db=float(np.mean(abs_err)),
                p90_abs_error_db=float(np.percentile(abs_err, 90)),
                mean_delta_loss_db=mean_delta,
                baseline_mean_bias_db=base_bias,
                baseline_rmse_db=base_rmse,
            )
        )
    return tuple(summaries)


def _slugify_scope(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def evaluate_confirmatory_gates(
    per_site_results: Sequence[FileEvaluationSummary],
    pooled_results: Sequence[PooledEvaluationSummary],
    *,
    dn_mode: DNMode,
) -> tuple[GateCheckResult, ...]:
    """Evaluate all pre-registered Phase 2b confirmatory gates without modification."""
    checks: list[GateCheckResult] = []

    pooled_by_freq = {
        round(p.frequency_mhz, 2): p
        for p in pooled_results
        if p.dn_mode == dn_mode
    }
    site_5850 = [
        r
        for r in per_site_results
        if r.dn_mode == dn_mode and r.frequency_mhz >= 2000.0
    ]
    site_915 = [
        r
        for r in per_site_results
        if r.dn_mode == dn_mode and r.frequency_mhz < 2000.0
    ]

    pooled_5850 = next(
        (p for freq, p in pooled_by_freq.items() if freq >= 2000.0), None
    )
    if pooled_5850 is not None:
        checks.append(
            GateCheckResult(
                gate_id="5850_pooled_rmse",
                description="5850.00 MHz pooled RMSE",
                frequency_mhz=pooled_5850.frequency_mhz,
                scope="pooled",
                metric="rmse_db",
                measured_value=pooled_5850.rmse_db,
                threshold_desc=f"<= {GATE_5850_POOLED_RMSE_DB:.1f} dB",
                passed=pooled_5850.rmse_db <= GATE_5850_POOLED_RMSE_DB,
            )
        )
        checks.append(
            GateCheckResult(
                gate_id="5850_pooled_bias",
                description="5850.00 MHz pooled mean bias",
                frequency_mhz=pooled_5850.frequency_mhz,
                scope="pooled",
                metric="mean_bias_db",
                measured_value=pooled_5850.mean_bias_db,
                threshold_desc=(
                    f"in [{GATE_5850_POOLED_BIAS_MIN_DB:+.1f}, "
                    f"{GATE_5850_POOLED_BIAS_MAX_DB:+.1f}] dB"
                ),
                passed=(
                    GATE_5850_POOLED_BIAS_MIN_DB
                    <= pooled_5850.mean_bias_db
                    <= GATE_5850_POOLED_BIAS_MAX_DB
                ),
            )
        )

    for r in site_5850:
        slug = _slugify_scope(r.location)
        checks.append(
            GateCheckResult(
                gate_id=f"5850_site_rmse_{slug}",
                description=f"5850.00 MHz {r.location} RMSE",
                frequency_mhz=r.frequency_mhz,
                scope=r.location,
                metric="rmse_db",
                measured_value=r.metrics.rmse_db,
                threshold_desc=f"<= {GATE_5850_SITE_RMSE_DB:.1f} dB",
                passed=r.metrics.rmse_db <= GATE_5850_SITE_RMSE_DB,
            )
        )
        checks.append(
            GateCheckResult(
                gate_id=f"5850_site_bias_{slug}",
                description=f"5850.00 MHz {r.location} mean bias",
                frequency_mhz=r.frequency_mhz,
                scope=r.location,
                metric="mean_bias_db",
                measured_value=r.metrics.mean_bias_db,
                threshold_desc=(
                    f"in [{GATE_5850_SITE_BIAS_MIN_DB:+.1f}, "
                    f"{GATE_5850_SITE_BIAS_MAX_DB:+.1f}] dB"
                ),
                passed=(
                    GATE_5850_SITE_BIAS_MIN_DB
                    <= r.metrics.mean_bias_db
                    <= GATE_5850_SITE_BIAS_MAX_DB
                ),
            )
        )

    pooled_915 = next(
        (p for freq, p in pooled_by_freq.items() if freq < 2000.0), None
    )
    if pooled_915 is not None:
        checks.append(
            GateCheckResult(
                gate_id="915_pooled_rmse",
                description="915.95 MHz pooled RMSE",
                frequency_mhz=pooled_915.frequency_mhz,
                scope="pooled",
                metric="rmse_db",
                measured_value=pooled_915.rmse_db,
                threshold_desc=f"<= {GATE_915_POOLED_RMSE_DB:.1f} dB",
                passed=pooled_915.rmse_db <= GATE_915_POOLED_RMSE_DB,
            )
        )
        checks.append(
            GateCheckResult(
                gate_id="915_pooled_bias",
                description="915.95 MHz pooled mean bias",
                frequency_mhz=pooled_915.frequency_mhz,
                scope="pooled",
                metric="mean_bias_db",
                measured_value=pooled_915.mean_bias_db,
                threshold_desc=(
                    f"in [{GATE_915_POOLED_BIAS_MIN_DB:+.1f}, "
                    f"{GATE_915_POOLED_BIAS_MAX_DB:+.1f}] dB"
                ),
                passed=(
                    GATE_915_POOLED_BIAS_MIN_DB
                    <= pooled_915.mean_bias_db
                    <= GATE_915_POOLED_BIAS_MAX_DB
                ),
            )
        )

    for r in site_915:
        slug = _slugify_scope(r.location)
        checks.append(
            GateCheckResult(
                gate_id=f"915_site_rmse_{slug}",
                description=f"915.95 MHz {r.location} RMSE",
                frequency_mhz=r.frequency_mhz,
                scope=r.location,
                metric="rmse_db",
                measured_value=r.metrics.rmse_db,
                threshold_desc=f"<= {GATE_915_SITE_RMSE_DB:.1f} dB",
                passed=r.metrics.rmse_db <= GATE_915_SITE_RMSE_DB,
            )
        )

    return tuple(checks)


@dataclass(frozen=True, slots=True)
class OfcomBenchmarkReport:
    """Complete structured output from the UK Ofcom rural accuracy benchmark."""

    environment: dict[str, str]
    parameters: dict[str, Any]
    results: tuple[FileEvaluationSummary, ...]
    itur_available: bool
    skipped_dn_modes: tuple[str, ...]
    srtm_cache_info: dict[str, int]
    pooled_results: tuple[PooledEvaluationSummary, ...] = ()
    baseline_results: tuple[FileEvaluationSummary, ...] = ()
    land_cover_stratification_5850: tuple[StratifiedBreakdown, ...] = ()
    near_terminal_stratification: tuple[StratifiedBreakdown, ...] = ()
    table2_diagnostic_results: tuple[FileEvaluationSummary, ...] = ()
    table2_diagnostic_pooled: tuple[PooledEvaluationSummary, ...] = ()
    grid_offset_diagnostic_results: tuple[FileEvaluationSummary, ...] = ()
    grid_offset_diagnostic_pooled: tuple[PooledEvaluationSummary, ...] = ()
    gate_checks: tuple[GateCheckResult, ...] = ()
    gates_dn_mode: Optional[DNMode] = None
    gates_all_passed: Optional[bool] = None


def _itur_is_available() -> bool:
    """Return True when optional ``itur.models.itu453`` is importable."""
    try:
        itur_pkg = importlib.import_module("itur")
    except ImportError:
        return False
    if itur_pkg is None:
        return False
    models = getattr(itur_pkg, "models", None)
    if models is not None and getattr(models, "itu453", None) is not None:
        return True
    try:
        itu453 = importlib.import_module("itur.models.itu453")
    except ImportError:
        return False
    return itu453 is not None


@contextlib.contextmanager
def _without_itur() -> Iterator[None]:
    """Temporarily mask ``itur`` imports so ``p1812_path_loss`` uses climate-zone fallback."""
    saved: dict[str, Any] = {}
    keys = [k for k in list(sys.modules) if k == "itur" or k.startswith("itur.")]
    for key in keys:
        saved[key] = sys.modules[key]
        sys.modules[key] = None  # type: ignore[assignment]
    if "itur" not in saved:
        sys.modules["itur"] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        for key in keys:
            sys.modules[key] = saved[key]
        if "itur" not in saved:
            sys.modules.pop("itur", None)


def _validate_srtm_tile_resolutions(
    srtm_dir: Path,
    resolution: SRTMResolution,
) -> None:
    """Ensure local ``.hgt.zip`` tiles in ``srtm_dir`` match the requested SRTM resolution."""
    expected_bytes = _EXPECTED_HGT_BYTES[resolution]
    for tile_path in sorted(srtm_dir.glob("*.hgt.zip")):
        try:
            with zipfile.ZipFile(tile_path, "r") as zf:
                hgt_infos = [info for info in zf.infolist() if info.filename.endswith(".hgt")]
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Corrupt SRTM archive: {tile_path}") from exc
        if not hgt_infos:
            raise ValueError(f"SRTM archive {tile_path} does not contain a .hgt file.")
        actual_bytes = hgt_infos[0].file_size
        if actual_bytes != expected_bytes:
            actual_res = (
                "30m"
                if actual_bytes == _EXPECTED_HGT_BYTES["30m"]
                else ("90m" if actual_bytes == _EXPECTED_HGT_BYTES["90m"] else f"{actual_bytes} bytes")
            )
            raise ValueError(
                f"SRTM tile resolution mismatch in {srtm_dir}: {tile_path.name} is {actual_res}, "
                f"but --resolution {resolution} was requested."
            )


def create_srtm_manager(
    srtm_dir: Path | str,
    *,
    resolution: SRTMResolution = "30m",
    cache_size: int = DEFAULT_SRTM_CACHE_SIZE,
) -> SRTMManager:
    """Create one ``SRTMManager`` instance configured for ``30m`` (SRTMGL1) or ``90m`` (SRTMGL3)."""
    if resolution not in RESOLUTION_SPACING_M:
        raise ValueError(f"resolution must be '30m' or '90m', got {resolution!r}.")
    resolved_dir = Path(srtm_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    _validate_srtm_tile_resolutions(resolved_dir, resolution)
    data_store = LocalDataStore(base_path=resolved_dir)
    srtm_config = NasaSRTMConfig(base_path=resolved_dir, resolution=resolution)
    downloader = NasaSRTMDownloader(config=srtm_config, data_store=data_store)
    return SRTMManager(
        srtm_directory=resolved_dir,
        downloader=downloader,
        cache_size=cache_size,
        data_store=data_store,
    )


def _tile_name(lat_tile: int, lon_tile: int) -> str:
    ns = "N" if lat_tile >= 0 else "S"
    ew = "E" if lon_tile >= 0 else "W"
    return f"{ns}{abs(lat_tile):02d}{ew}{abs(lon_tile):03d}"


def _zero_clutter_heights(
    lats: NDArray[np.float64], lons: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return an explicit zero clutter height array matching ``lats``."""
    return np.zeros(len(lats), dtype=np.float64)


def create_benchmark_clutter_source(
    clutter_mode: ClutterMode,
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    clutter_cache_dir: Optional[Path | str] = None,
    ensure_available: bool = True,
) -> ClutterSource:
    """Create a benchmark ``ClutterSource`` with all tiles kept under the gitignored cache."""
    if clutter_mode == "none":
        return CallableClutterSource(_zero_clutter_heights, name="none_explicit_zeros")
    if clutter_mode not in ("global_stack", "table2"):
        raise ValueError(
            f"clutter_mode must be 'none', 'global_stack', or 'table2', got {clutter_mode!r}."
        )

    clutter_root = (
        Path(clutter_cache_dir).resolve()
        if clutter_cache_dir is not None
        else (Path(cache_dir).resolve() / DEFAULT_CLUTTER_SUBDIR)
    )
    wc_dir = clutter_root / "esa_worldcover"
    wc_dir.mkdir(parents=True, exist_ok=True)
    wc_handler = ESAWorldCoverHandler(
        year=2020,
        base_path=wc_dir,
        data_store=LocalDataStore(base_path=wc_dir),
    )
    if clutter_mode == "table2":
        return GlobalStackClutterSource(
            worldcover_handler=wc_handler,
            use_eth_canopy=False,
            use_ghsl_buildings=False,
            ensure_available=ensure_available,
        )

    eth_dir = clutter_root / "eth_canopy_height"
    ghsl_dir = clutter_root / "ghsl"
    eth_dir.mkdir(parents=True, exist_ok=True)
    ghsl_dir.mkdir(parents=True, exist_ok=True)
    eth_handler = ETHCanopyHeightHandler(
        base_path=eth_dir,
        data_store=LocalDataStore(base_path=eth_dir),
    )
    ghsl_handler = GHSLDataHandler(
        product="GHS_BUILT_H_ANBH",
        year=2018,
        resolution=100,
        base_path=ghsl_dir,
        data_store=LocalDataStore(base_path=ghsl_dir),
    )
    return GlobalStackClutterSource(
        worldcover_handler=wc_handler,
        eth_handler=eth_handler,
        ghsl_handler=ghsl_handler,
        use_eth_canopy=True,
        use_ghsl_buildings=True,
        ensure_available=ensure_available,
    )


def _check_srtm_tiles_present(
    srtm_manager: SRTMManager,
    lats: NDArray[np.float64],
    lons: NDArray[np.float64],
    resolution: SRTMResolution,
) -> None:
    """Fail fast when required local SRTM tiles are absent and downloads are disabled."""
    tile_coords = set(
        zip(np.floor(lats).astype(int).tolist(), np.floor(lons).astype(int).tolist())
    )
    missing = sorted(
        _tile_name(lat_t, lon_t)
        for lat_t, lon_t in tile_coords
        if not srtm_manager.check_coverage(float(lat_t) + 0.5, float(lon_t) + 0.5)
    )
    if missing:
        raise FileNotFoundError(
            f"Missing SRTM {resolution} tile(s) {missing} in {srtm_manager.srtm_directory}."
        )


def extract_path_profile(
    srtm_manager: SRTMManager,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    *,
    resolution: SRTMResolution = "30m",
    allow_download: bool = True,
    clutter_source: Optional[ClutterSource] = None,
    profile_builder: Optional[PathProfileBuilder] = None,
) -> pd.DataFrame:
    """Extract an SRTM surface-model and clutter profile through ``PathProfileBuilder``."""
    if resolution not in RESOLUTION_SPACING_M:
        raise ValueError(f"resolution must be '30m' or '90m', got {resolution!r}.")

    distance_km = float(_haversine_km(tx_lat, tx_lon, rx_lat, rx_lon))
    if distance_km <= 0.0:
        raise ValueError("TX and RX coordinates must be distinct.")

    spacing_m = RESOLUTION_SPACING_M[resolution]
    num_points = max(5, int(round((distance_km * 1000.0) / spacing_m)) + 1)

    if not allow_download:
        lats = np.linspace(tx_lat, rx_lat, num_points)
        lons = np.linspace(tx_lon, rx_lon, num_points)
        _check_srtm_tiles_present(srtm_manager, lats, lons, resolution)

    builder = (
        profile_builder
        if profile_builder is not None
        else PathProfileBuilder.from_manager(
            srtm_manager,
            clutter=(
                clutter_source
                if clutter_source is not None
                else CallableClutterSource(
                    _zero_clutter_heights, name="none_explicit_zeros"
                )
            ),
            spacing_m=spacing_m,
            interpolate_voids=True,
            max_void_gap=10,
        )
    )
    return builder.build(tx_lat, tx_lon, rx_lat, rx_lon, spacing_m=spacing_m)


def table2_clutter_from_land_cover(
    land_cover_class: Optional[pd.arrays.IntegerArray],
    *,
    expected_len: Optional[int] = None,
) -> NDArray[np.float64]:
    """Map ESA WorldCover 2020 class codes to fixed ITU-R P.1812 Table 2 heights (zeroed at endpoints)."""
    if land_cover_class is None:
        if expected_len is None:
            raise ValueError("expected_len is required when land_cover_class is None.")
        return np.zeros(expected_len, dtype=np.float64)
    n = len(land_cover_class)
    heights = np.zeros(n, dtype=np.float64)
    for idx, code in enumerate(land_cover_class):
        if pd.isna(code):
            heights[idx] = 0.0
        else:
            heights[idx] = float(WORLDCOVER_TABLE2_HEIGHTS_M.get(int(code), 0.0))
    if n >= 1:
        heights[0] = 0.0
        heights[-1] = 0.0
    return heights


def extract_grid_offset_profile(
    srtm_manager: SRTMManager,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    *,
    clutter_source: ClutterSource,
    resolution: SRTMResolution = "30m",
    offset_m: float = GRID_OFFSET_DIAGNOSTIC_M,
    allow_download: bool = True,
) -> pd.DataFrame:
    """Extract a grid-offset diagnostic profile shifting interior points by ``offset_m`` with fixed endpoints."""
    if resolution not in RESOLUTION_SPACING_M:
        raise ValueError(f"resolution must be '30m' or '90m', got {resolution!r}.")
    if not math.isfinite(offset_m) or offset_m < 0.0:
        raise ValueError(f"offset_m must be finite and non-negative, got {offset_m!r}.")

    distance_km = float(_haversine_km(tx_lat, tx_lon, rx_lat, rx_lon))
    if distance_km <= 0.0:
        raise ValueError("TX and RX coordinates must be distinct.")

    spacing_m = RESOLUTION_SPACING_M[resolution]
    num_points = max(5, int(round((distance_km * 1000.0) / spacing_m)) + 1)

    t = np.linspace(0.0, 1.0, num_points, dtype=np.float64)
    shift_frac = min(offset_m / (distance_km * 1000.0), 0.99 / float(num_points - 1))
    t_shifted = t.copy()
    t_shifted[1:-1] = t[1:-1] + shift_frac

    lats = tx_lat + t_shifted * (rx_lat - tx_lat)
    lons = tx_lon + t_shifted * (rx_lon - tx_lon)
    lats[0], lons[0] = tx_lat, tx_lon
    lats[-1], lons[-1] = rx_lat, rx_lon

    if not allow_download:
        _check_srtm_tiles_present(srtm_manager, lats, lons, resolution)

    coords = np.column_stack((lats, lons))
    elevations = srtm_manager.get_elevation_batch(coords)
    distances = srtm_manager._calculate_cumulative_distances(lats, lons)
    elevations = srtm_manager._interpolate_elevation_voids(distances, elevations, 10)

    sample = clutter_source.sample(lats, lons)
    clutter_heights = np.asarray(sample.clutter_heights_m, dtype=np.float64).copy()
    clutter_heights[0] = 0.0
    clutter_heights[-1] = 0.0

    profile = pd.DataFrame(
        {
            "distance_km": distances,
            "latitude": lats,
            "longitude": lons,
            "elevation": elevations,
            "clutter_height_m": clutter_heights,
        }
    )
    if sample.land_cover_class is not None:
        profile["land_cover_class"] = pd.array(sample.land_cover_class, dtype="Int64")
    return profile


def extract_elevation_profile(
    srtm_manager: SRTMManager,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    *,
    resolution: SRTMResolution = "30m",
    allow_download: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract an SRTM surface-model elevation profile at native 30 m or 90 m spacing."""
    profile_df = extract_path_profile(
        srtm_manager,
        tx_lat,
        tx_lon,
        rx_lat,
        rx_lon,
        resolution=resolution,
        allow_download=allow_download,
    )
    distances_km = profile_df["distance_km"].to_numpy(dtype=np.float64)
    elevations_m = profile_df["elevation"].to_numpy(dtype=np.float64)
    return distances_km, elevations_m


def _normalize_site_name(site_name: str) -> str:
    return " ".join(site_name.strip().lower().split())


def _select_dataset_specs(
    dataset_keys: Optional[Sequence[str]],
) -> tuple[OfcomDatasetSpec, ...]:
    if dataset_keys is None:
        return OFCOM_DATASETS
    specs: list[OfcomDatasetSpec] = []
    for key in dataset_keys:
        if key not in OFCOM_DATASETS_BY_KEY:
            valid = ", ".join(OFCOM_DATASETS_BY_KEY)
            raise ValueError(f"Unknown Ofcom dataset key {key!r}. Valid keys: {valid}.")
        specs.append(OFCOM_DATASETS_BY_KEY[key])
    return tuple(specs)


def resolve_ofcom_files(
    *,
    ofcom_dir: Optional[Path | str] = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    dataset_keys: Optional[Sequence[str]] = None,
) -> dict[str, Path]:
    """Locate the required Ofcom CSV files in ``ofcom_dir`` or the gitignored cache."""
    specs = _select_dataset_specs(dataset_keys)
    search_dir = (
        Path(ofcom_dir)
        if ofcom_dir is not None
        else Path(cache_dir) / DEFAULT_OFCOM_SUBDIR
    )
    if not search_dir.exists() or not search_dir.is_dir():
        raise FileNotFoundError(
            f"Ofcom CSV directory does not exist: {search_dir}. "
            "Pass --ofcom-dir <path> pointing to the downloaded Ofcom CSVs, or place them "
            f"in {Path(cache_dir) / DEFAULT_OFCOM_SUBDIR}."
        )

    csv_files = sorted(
        p for p in search_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
    )
    by_lower_name = {p.name.lower(): p for p in csv_files}

    resolved: dict[str, Path] = {}
    unresolved: list[OfcomDatasetSpec] = []
    for spec in specs:
        match = by_lower_name.get(spec.filename.lower())
        if match is not None:
            resolved[spec.key] = match
        else:
            unresolved.append(spec)

    if unresolved and csv_files:
        # Fallback: inspect the 10-row Ofcom metadata header in case files were renamed.
        parsed_headers: list[tuple[Path, OfcomMetadata]] = []
        used_paths = set(resolved.values())
        for candidate in csv_files:
            if candidate in used_paths:
                continue
            try:
                meta, _ = parse_ofcom_header(candidate)
            except ValueError:
                continue
            parsed_headers.append((candidate, meta))

        still_missing: list[OfcomDatasetSpec] = []
        for spec in unresolved:
            matched_path: Optional[Path] = None
            for candidate, meta in parsed_headers:
                site_norm = _normalize_site_name(meta.site_name)
                if (
                    site_norm in spec.site_aliases
                    and abs(meta.frequency_mhz - spec.frequency_mhz) <= 1.0
                ):
                    matched_path = candidate
                    break
            if matched_path is not None:
                resolved[spec.key] = matched_path
            else:
                still_missing.append(spec)
        unresolved = still_missing

    if unresolved:
        missing_names = ", ".join(spec.filename for spec in unresolved)
        raise FileNotFoundError(
            f"Missing Ofcom CSV file(s) in {search_dir}: {missing_names}. "
            "Download the UK sub-6 GHz measurement CSVs from Ofcom Open Data and pass "
            "--ofcom-dir <path> or place them in benchmarks/rf_p1812/.cache/ofcom/."
        )

    return resolved


@dataclass(frozen=True, slots=True)
class _ExtractedProfile:
    """Elevation and clutter profile paired with its sampled Ofcom RX point."""

    distances_km: NDArray[np.float64]
    elevations_m: NDArray[np.float64]
    clutter_heights_m: NDArray[np.float64]
    land_cover_class: Optional[pd.arrays.IntegerArray]
    rx_lat: float
    rx_lon: float
    measured_loss_db: float


def _evaluate_profiles_for_dn_mode(
    extracted: Sequence[_ExtractedProfile],
    meta: OfcomMetadata,
    *,
    dn_mode: DNMode,
    clutter_override: Optional[Sequence[NDArray[np.float64]]] = None,
    use_zero_clutter: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    str,
    int,
    int,
    float,
]:
    if dn_mode not in ("itur", "climate_zone_fallback"):
        raise ValueError(f"Unsupported dn_mode {dn_mode!r}.")

    n = len(extracted)
    predicted = np.empty(n, dtype=np.float64)
    measured = np.empty(n, dtype=np.float64)
    dn_values = np.empty(n, dtype=np.float64)
    dn_sources: set[str] = set()
    los_count = 0
    transhorizon_count = 0

    cm = (
        _without_itur()
        if dn_mode == "climate_zone_fallback"
        else contextlib.nullcontext()
    )
    eval_t0 = time.perf_counter()
    with cm:
        for idx, profile in enumerate(extracted):
            if use_zero_clutter:
                clutter_arr = np.zeros_like(profile.elevations_m, dtype=np.float64)
            elif clutter_override is not None:
                clutter_arr = clutter_override[idx]
            else:
                clutter_arr = profile.clutter_heights_m
            res = p1812_path_loss(
                distances_km=profile.distances_km,
                elevations_m=profile.elevations_m,
                tx_height_m=meta.tx_height_m,
                rx_height_m=meta.rx_height_m,
                frequency_mhz=meta.frequency_mhz,
                tx_lat=meta.tx_lat,
                tx_lon=meta.tx_lon,
                rx_lat=profile.rx_lat,
                rx_lon=profile.rx_lon,
                time_pct=50.0,
                location_pct=50.0,
                sigma_location_db=0.0,
                polarization="V",
                clutter_heights_m=clutter_arr,
                zone=None,
                dct_km=500.0,
                dcr_km=500.0,
            )
            predicted[idx] = res.basic_transmission_loss_db
            measured[idx] = profile.measured_loss_db
            dn_values[idx] = res.dn
            dn_sources.add(res.dn_source)
            if res.path_type == "los":
                los_count += 1
            else:
                transhorizon_count += 1
    eval_wall_s = time.perf_counter() - eval_t0
    return (
        predicted,
        measured,
        dn_values,
        ",".join(sorted(dn_sources)),
        los_count,
        transhorizon_count,
        float(eval_wall_s),
    )


def _compute_pooled_summaries(
    arm: str,
    pooled_buffers: Mapping[tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]],
) -> tuple[PooledEvaluationSummary, ...]:
    summaries: list[PooledEvaluationSummary] = []
    for (freq_mhz, dn_mode) in sorted(pooled_buffers.keys()):
        pred_chunks, meas_chunks = pooled_buffers[(freq_mhz, dn_mode)]
        if not pred_chunks:
            continue
        pred = np.concatenate(pred_chunks)
        meas = np.concatenate(meas_chunks)
        metrics = compute_accuracy_metrics(pred, meas, frequency_mhz=freq_mhz)
        summaries.append(
            PooledEvaluationSummary(
                arm=arm,
                frequency_mhz=freq_mhz,
                dn_mode=dn_mode,
                sample_count=metrics.sample_count,
                mean_bias_db=metrics.mean_bias_db,
                rmse_db=metrics.rmse_db,
                mae_db=metrics.mae_db,
                p90_abs_error_db=metrics.p90_abs_error_db,
            )
        )
    return tuple(summaries)


def evaluate_ofcom_file(
    spec: OfcomDatasetSpec,
    csv_path: Path | str,
    srtm_manager: SRTMManager,
    *,
    resolution: SRTMResolution = "30m",
    samples_per_file: int = DEFAULT_SAMPLES,
    n_bins: int = DEFAULT_DISTANCE_BINS,
    seed: int = 0,
    min_distance_km: float = MIN_DISTANCE_KM,
    noise_margin_db: float = DEFAULT_NOISE_MARGIN_DB,
    dn_modes: Sequence[DNMode] = ("itur", "climate_zone_fallback"),
    allow_srtm_download: bool = True,
    clutter_source: Optional[ClutterSource] = None,
    _pooled_buffers: Optional[
        dict[tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]]
    ] = None,
) -> list[FileEvaluationSummary]:
    """Evaluate one Ofcom CSV against SRTM P.1812 across requested DN modes."""
    dataset = load_ofcom_measurements(
        csv_path,
        min_distance_km=min_distance_km,
        noise_margin_db=noise_margin_db,
    )
    sample = stratified_distance_sample(
        dataset,
        n_samples=samples_per_file,
        n_bins=n_bins,
        seed=seed,
    )
    meta = dataset.metadata

    active_clutter = (
        clutter_source
        if clutter_source is not None
        else CallableClutterSource(_zero_clutter_heights, name="none_explicit_zeros")
    )
    spacing_m = RESOLUTION_SPACING_M[resolution]
    profile_builder = PathProfileBuilder.from_manager(
        srtm_manager,
        clutter=active_clutter,
        spacing_m=spacing_m,
        interpolate_voids=True,
        max_void_gap=10,
    )

    # Extract SRTM + clutter profiles once per sampled link so DN modes compare identical paths.
    extracted: list[_ExtractedProfile] = []
    skipped_profiles = 0
    profile_t0 = time.perf_counter()
    for idx in range(sample.count):
        rx_lat = float(sample.rx_lats[idx])
        rx_lon = float(sample.rx_lons[idx])
        meas_loss = float(sample.measured_loss_db[idx])
        try:
            profile_df = extract_path_profile(
                srtm_manager,
                meta.tx_lat,
                meta.tx_lon,
                rx_lat,
                rx_lon,
                resolution=resolution,
                allow_download=allow_srtm_download,
                profile_builder=profile_builder,
            )
        except ValueError:
            skipped_profiles += 1
            continue
        d_km = profile_df["distance_km"].to_numpy(dtype=np.float64)
        h_m = profile_df["elevation"].to_numpy(dtype=np.float64)
        r_m = (
            profile_df["clutter_height_m"].to_numpy(dtype=np.float64)
            if "clutter_height_m" in profile_df.columns
            else np.zeros_like(h_m, dtype=np.float64)
        )
        lc = (
            profile_df["land_cover_class"].array
            if "land_cover_class" in profile_df.columns
            else None
        )
        extracted.append(
            _ExtractedProfile(
                distances_km=d_km,
                elevations_m=h_m,
                clutter_heights_m=r_m,
                land_cover_class=lc,
                rx_lat=rx_lat,
                rx_lon=rx_lon,
                measured_loss_db=meas_loss,
            )
        )
    profile_wall_s = time.perf_counter() - profile_t0

    if not extracted:
        raise RuntimeError(
            f"All {sample.count} sampled profiles failed SRTM extraction for {spec.key}."
        )

    summaries: list[FileEvaluationSummary] = []
    for dn_mode in dn_modes:
        (
            predicted,
            measured,
            dn_values,
            dn_source_observed,
            los_count,
            transhorizon_count,
            eval_wall_s,
        ) = _evaluate_profiles_for_dn_mode(extracted, meta, dn_mode=dn_mode)

        if _pooled_buffers is not None:
            buf = _pooled_buffers.setdefault((meta.frequency_mhz, dn_mode), ([], []))
            buf[0].append(predicted)
            buf[1].append(measured)

        metrics = compute_accuracy_metrics(
            predicted,
            measured,
            frequency_mhz=meta.frequency_mhz,
            rmse_target_db=spec.rmse_target_db,
            bias_min_db=spec.bias_min_db,
            bias_max_db=spec.bias_max_db,
        )
        summaries.append(
            FileEvaluationSummary(
                dataset_key=spec.key,
                location=spec.location,
                terrain=spec.terrain,
                frequency_mhz=meta.frequency_mhz,
                dn_mode=dn_mode,
                dn_source_observed=dn_source_observed,
                mean_dn=float(np.mean(dn_values)),
                resolution=resolution,
                total_rows=dataset.total_rows,
                valid_rows=dataset.valid_count,
                evaluated_rows=len(extracted),
                skipped_profile_rows=skipped_profiles,
                los_count=los_count,
                transhorizon_count=transhorizon_count,
                noise_threshold_dbm=dataset.noise_threshold_dbm,
                metrics=metrics,
                wall_s=float(profile_wall_s + eval_wall_s),
            )
        )

    return summaries


def _collect_environment() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine() or "unknown",
        "cpu_count": str(os.cpu_count() or 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }


def _summarize_near_terminal_strata(
    predicted_db: NDArray[np.float64],
    measured_db: NDArray[np.float64],
    baseline_predicted_db: Optional[NDArray[np.float64]],
    position_labels: Sequence[str],
    has_r1: NDArray[np.bool_],
    has_rn2: NDArray[np.bool_],
) -> tuple[StratumSummary, ...]:
    primary = list(
        summarize_stratified_errors(
            predicted_db,
            measured_db,
            position_labels,
            baseline_predicted_db=baseline_predicted_db,
            strata_order=CLUTTER_POSITION_STRATA_ORDER,
        )
    )
    for subset_name, mask in (("r1_nonzero", has_r1), ("rn2_nonzero", has_rn2)):
        sub_labels = [subset_name if flag else "_other" for flag in mask.tolist()]
        sub_summary = summarize_stratified_errors(
            predicted_db,
            measured_db,
            sub_labels,
            baseline_predicted_db=baseline_predicted_db,
            strata_order=(subset_name,),
        )[0]
        primary.append(sub_summary)
    return tuple(primary)


def _build_file_summary(
    spec: OfcomDatasetSpec,
    dataset: OfcomDataset,
    *,
    dn_mode: DNMode,
    dn_source_observed: str,
    mean_dn: float,
    resolution: SRTMResolution,
    evaluated_rows: int,
    skipped_profiles: int,
    los_count: int,
    transhorizon_count: int,
    predicted: NDArray[np.float64],
    measured: NDArray[np.float64],
    wall_s: float,
) -> FileEvaluationSummary:
    metrics = compute_accuracy_metrics(
        predicted,
        measured,
        frequency_mhz=dataset.metadata.frequency_mhz,
        rmse_target_db=spec.rmse_target_db,
        bias_min_db=spec.bias_min_db,
        bias_max_db=spec.bias_max_db,
    )
    return FileEvaluationSummary(
        dataset_key=spec.key,
        location=spec.location,
        terrain=spec.terrain,
        frequency_mhz=dataset.metadata.frequency_mhz,
        dn_mode=dn_mode,
        dn_source_observed=dn_source_observed,
        mean_dn=mean_dn,
        resolution=resolution,
        total_rows=dataset.total_rows,
        valid_rows=dataset.valid_count,
        evaluated_rows=evaluated_rows,
        skipped_profile_rows=skipped_profiles,
        los_count=los_count,
        transhorizon_count=transhorizon_count,
        noise_threshold_dbm=dataset.noise_threshold_dbm,
        metrics=metrics,
        wall_s=float(wall_s),
    )


def run_ofcom_benchmark(
    *,
    ofcom_dir: Optional[Path | str] = None,
    srtm_dir: Optional[Path | str] = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    clutter_cache_dir: Optional[Path | str] = None,
    resolution: SRTMResolution = "30m",
    samples_per_file: int = DEFAULT_SAMPLES,
    n_bins: int = DEFAULT_DISTANCE_BINS,
    seed: int = 0,
    min_distance_km: float = MIN_DISTANCE_KM,
    noise_margin_db: float = DEFAULT_NOISE_MARGIN_DB,
    dn_modes: Sequence[DNMode] = ("itur", "climate_zone_fallback"),
    allow_srtm_download: bool = True,
    allow_clutter_download: bool = True,
    dataset_keys: Optional[Sequence[str]] = None,
    clutter_mode: ClutterMode = "none",
    clutter_source: Optional[ClutterSource] = None,
    run_diagnostics: Optional[bool] = None,
    progress: bool = False,
) -> OfcomBenchmarkReport:
    """Execute the UK Ofcom rural accuracy benchmark over SRTM with a single reused SRTMManager."""
    if resolution not in RESOLUTION_SPACING_M:
        raise ValueError(f"resolution must be '30m' or '90m', got {resolution!r}.")
    if clutter_mode not in ("none", "global_stack", "table2"):
        raise ValueError(
            f"clutter_mode must be 'none', 'global_stack', or 'table2', got {clutter_mode!r}."
        )

    specs = _select_dataset_specs(dataset_keys)
    resolved_files = resolve_ofcom_files(
        ofcom_dir=ofcom_dir,
        cache_dir=cache_dir,
        dataset_keys=[spec.key for spec in specs],
    )

    itur_avail = _itur_is_available()
    active_modes: list[DNMode] = []
    skipped_modes: list[str] = []
    for mode in dn_modes:
        if mode == "itur" and not itur_avail:
            skipped_modes.append(mode)
        else:
            active_modes.append(mode)
    if not active_modes:
        raise RuntimeError(
            "No runnable DN modes remain (requested 'itur' only, but optional itur is not installed)."
        )

    resolved_srtm_dir = (
        Path(srtm_dir)
        if srtm_dir is not None
        else Path(cache_dir) / DEFAULT_SRTM_SUBDIR / resolution
    )
    srtm_manager = create_srtm_manager(resolved_srtm_dir, resolution=resolution)

    active_clutter = (
        clutter_source
        if clutter_source is not None
        else create_benchmark_clutter_source(
            clutter_mode,
            cache_dir=cache_dir,
            clutter_cache_dir=clutter_cache_dir,
            ensure_available=allow_clutter_download,
        )
    )
    arm_label = (
        "no_clutter"
        if clutter_mode == "none"
        else ("global_stack" if clutter_mode == "global_stack" else "table2_only")
    )
    is_confirmatory = clutter_mode == "global_stack"
    do_diagnostics = (
        is_confirmatory if run_diagnostics is None else (bool(run_diagnostics) and is_confirmatory)
    )
    primary_dn_mode: DNMode = "itur" if "itur" in active_modes else active_modes[0]

    spacing_m = RESOLUTION_SPACING_M[resolution]
    profile_builder = PathProfileBuilder.from_manager(
        srtm_manager,
        clutter=active_clutter,
        spacing_m=spacing_m,
        interpolate_voids=True,
        max_void_gap=10,
    )

    pooled_main: dict[
        tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]
    ] = {}
    pooled_baseline: dict[
        tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]
    ] = {}
    pooled_table2: dict[
        tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]
    ] = {}
    pooled_grid_offset: dict[
        tuple[float, DNMode], tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]
    ] = {}

    # Buffers for pooled stratification (primary DN mode).
    lc_5850_buf: dict[str, list[Any]] = {
        "pred": [],
        "meas": [],
        "base": [],
        "labels": [],
    }
    nt_buf: dict[float, dict[str, list[Any]]] = {}

    all_summaries: list[FileEvaluationSummary] = []
    baseline_summaries: list[FileEvaluationSummary] = []
    table2_summaries: list[FileEvaluationSummary] = []
    grid_offset_summaries: list[FileEvaluationSummary] = []
    land_cover_5850_breakdowns: list[StratifiedBreakdown] = []
    near_terminal_breakdowns: list[StratifiedBreakdown] = []

    for spec in specs:
        if progress:
            print(
                f"[ofcom] {spec.key} ({spec.location}, {spec.frequency_mhz:.2f} MHz, clutter={clutter_mode})...",
                file=sys.stderr,
                flush=True,
            )
        dataset = load_ofcom_measurements(
            resolved_files[spec.key],
            min_distance_km=min_distance_km,
            noise_margin_db=noise_margin_db,
        )
        sample = stratified_distance_sample(
            dataset,
            n_samples=samples_per_file,
            n_bins=n_bins,
            seed=seed,
        )
        meta = dataset.metadata

        extracted: list[_ExtractedProfile] = []
        skipped_profiles = 0
        profile_t0 = time.perf_counter()
        for idx in range(sample.count):
            rx_lat = float(sample.rx_lats[idx])
            rx_lon = float(sample.rx_lons[idx])
            meas_loss = float(sample.measured_loss_db[idx])
            try:
                profile_df = extract_path_profile(
                    srtm_manager,
                    meta.tx_lat,
                    meta.tx_lon,
                    rx_lat,
                    rx_lon,
                    resolution=resolution,
                    allow_download=allow_srtm_download,
                    profile_builder=profile_builder,
                )
            except ValueError:
                skipped_profiles += 1
                continue
            d_km = profile_df["distance_km"].to_numpy(dtype=np.float64)
            h_m = profile_df["elevation"].to_numpy(dtype=np.float64)
            r_m = (
                profile_df["clutter_height_m"].to_numpy(dtype=np.float64)
                if "clutter_height_m" in profile_df.columns
                else np.zeros_like(h_m, dtype=np.float64)
            )
            lc = (
                profile_df["land_cover_class"].array
                if "land_cover_class" in profile_df.columns
                else None
            )
            extracted.append(
                _ExtractedProfile(
                    distances_km=d_km,
                    elevations_m=h_m,
                    clutter_heights_m=r_m,
                    land_cover_class=lc,
                    rx_lat=rx_lat,
                    rx_lon=rx_lon,
                    measured_loss_db=meas_loss,
                )
            )
        profile_wall_s = time.perf_counter() - profile_t0

        if progress:
            print(
                f"[ofcom] {spec.key} extracted {len(extracted)}/{sample.count} profiles in {profile_wall_s:.1f}s",
                file=sys.stderr,
                flush=True,
            )
        if not extracted:
            raise RuntimeError(
                f"All {sample.count} sampled profiles failed SRTM extraction for {spec.key}."
            )

        table2_arrays: Optional[list[NDArray[np.float64]]] = None
        if do_diagnostics:
            table2_arrays = [
                table2_clutter_from_land_cover(
                    p.land_cover_class, expected_len=p.elevations_m.size
                )
                for p in extracted
            ]

        grid_offset_extracted: list[_ExtractedProfile] = []
        grid_offset_profile_wall_s = 0.0
        grid_offset_skipped = 0
        if do_diagnostics:
            go_t0 = time.perf_counter()
            for idx in range(sample.count):
                rx_lat = float(sample.rx_lats[idx])
                rx_lon = float(sample.rx_lons[idx])
                meas_loss = float(sample.measured_loss_db[idx])
                try:
                    go_df = extract_grid_offset_profile(
                        srtm_manager,
                        meta.tx_lat,
                        meta.tx_lon,
                        rx_lat,
                        rx_lon,
                        clutter_source=active_clutter,
                        resolution=resolution,
                        offset_m=GRID_OFFSET_DIAGNOSTIC_M,
                        allow_download=allow_srtm_download,
                    )
                except ValueError:
                    grid_offset_skipped += 1
                    continue
                grid_offset_extracted.append(
                    _ExtractedProfile(
                        distances_km=go_df["distance_km"].to_numpy(dtype=np.float64),
                        elevations_m=go_df["elevation"].to_numpy(dtype=np.float64),
                        clutter_heights_m=go_df["clutter_height_m"].to_numpy(dtype=np.float64),
                        land_cover_class=(
                            go_df["land_cover_class"].array
                            if "land_cover_class" in go_df.columns
                            else None
                        ),
                        rx_lat=rx_lat,
                        rx_lon=rx_lon,
                        measured_loss_db=meas_loss,
                    )
                )
            grid_offset_profile_wall_s = time.perf_counter() - go_t0
            if progress:
                print(
                    f"[ofcom] {spec.key} grid-offset extracted {len(grid_offset_extracted)}/{sample.count} profiles in {grid_offset_profile_wall_s:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        lc_labels: list[str] = []
        pos_labels: list[str] = []
        has_r1 = np.zeros(len(extracted), dtype=bool)
        has_rn2 = np.zeros(len(extracted), dtype=bool)
        if is_confirmatory:
            for idx, prof in enumerate(extracted):
                lc_labels.append(
                    classify_land_cover_dominance(
                        prof.clutter_heights_m, prof.land_cover_class
                    )
                )
                pos_labels.append(classify_clutter_position(prof.clutter_heights_m))
                if prof.clutter_heights_m.size >= 3:
                    has_r1[idx] = float(prof.clutter_heights_m[1]) > 0.0
                    has_rn2[idx] = float(prof.clutter_heights_m[-2]) > 0.0

        for dn_mode in active_modes:
            (
                pred,
                meas,
                dn_vals,
                dn_src,
                los_n,
                trans_n,
                eval_s,
            ) = _evaluate_profiles_for_dn_mode(extracted, meta, dn_mode=dn_mode)
            buf = pooled_main.setdefault((meta.frequency_mhz, dn_mode), ([], []))
            buf[0].append(pred)
            buf[1].append(meas)
            all_summaries.append(
                _build_file_summary(
                    spec,
                    dataset,
                    dn_mode=dn_mode,
                    dn_source_observed=dn_src,
                    mean_dn=float(np.mean(dn_vals)),
                    resolution=resolution,
                    evaluated_rows=len(extracted),
                    skipped_profiles=skipped_profiles,
                    los_count=los_n,
                    transhorizon_count=trans_n,
                    predicted=pred,
                    measured=meas,
                    wall_s=profile_wall_s + eval_s,
                )
            )

            base_pred: Optional[NDArray[np.float64]] = None
            if is_confirmatory:
                (
                    base_pred,
                    base_meas,
                    base_dn_vals,
                    base_dn_src,
                    base_los_n,
                    base_trans_n,
                    base_eval_s,
                ) = _evaluate_profiles_for_dn_mode(
                    extracted, meta, dn_mode=dn_mode, use_zero_clutter=True
                )
                bbuf = pooled_baseline.setdefault((meta.frequency_mhz, dn_mode), ([], []))
                bbuf[0].append(base_pred)
                bbuf[1].append(base_meas)
                baseline_summaries.append(
                    _build_file_summary(
                        spec,
                        dataset,
                        dn_mode=dn_mode,
                        dn_source_observed=base_dn_src,
                        mean_dn=float(np.mean(base_dn_vals)),
                        resolution=resolution,
                        evaluated_rows=len(extracted),
                        skipped_profiles=skipped_profiles,
                        los_count=base_los_n,
                        transhorizon_count=base_trans_n,
                        predicted=base_pred,
                        measured=base_meas,
                        wall_s=base_eval_s,
                    )
                )

                if dn_mode == primary_dn_mode:
                    if meta.frequency_mhz >= 2000.0:
                        site_lc = summarize_stratified_errors(
                            pred,
                            meas,
                            lc_labels,
                            baseline_predicted_db=base_pred,
                            strata_order=LAND_COVER_STRATA_ORDER,
                        )
                        land_cover_5850_breakdowns.append(
                            StratifiedBreakdown(
                                scope=spec.location,
                                frequency_mhz=meta.frequency_mhz,
                                dn_mode=dn_mode,
                                strata=site_lc,
                            )
                        )
                        lc_5850_buf["pred"].append(pred)
                        lc_5850_buf["meas"].append(meas)
                        lc_5850_buf["base"].append(base_pred)
                        lc_5850_buf["labels"].extend(lc_labels)

                    site_nt = _summarize_near_terminal_strata(
                        pred, meas, base_pred, pos_labels, has_r1, has_rn2
                    )
                    near_terminal_breakdowns.append(
                        StratifiedBreakdown(
                            scope=spec.location,
                            frequency_mhz=meta.frequency_mhz,
                            dn_mode=dn_mode,
                            strata=site_nt,
                        )
                    )
                    f_buf = nt_buf.setdefault(
                        meta.frequency_mhz,
                        {"pred": [], "meas": [], "base": [], "labels": [], "r1": [], "rn2": []},
                    )
                    f_buf["pred"].append(pred)
                    f_buf["meas"].append(meas)
                    f_buf["base"].append(base_pred)
                    f_buf["labels"].extend(pos_labels)
                    f_buf["r1"].append(has_r1)
                    f_buf["rn2"].append(has_rn2)

            if do_diagnostics and table2_arrays is not None:
                (
                    t2_pred,
                    t2_meas,
                    t2_dn_vals,
                    t2_dn_src,
                    t2_los_n,
                    t2_trans_n,
                    t2_eval_s,
                ) = _evaluate_profiles_for_dn_mode(
                    extracted, meta, dn_mode=dn_mode, clutter_override=table2_arrays
                )
                t2buf = pooled_table2.setdefault((meta.frequency_mhz, dn_mode), ([], []))
                t2buf[0].append(t2_pred)
                t2buf[1].append(t2_meas)
                table2_summaries.append(
                    _build_file_summary(
                        spec,
                        dataset,
                        dn_mode=dn_mode,
                        dn_source_observed=t2_dn_src,
                        mean_dn=float(np.mean(t2_dn_vals)),
                        resolution=resolution,
                        evaluated_rows=len(extracted),
                        skipped_profiles=skipped_profiles,
                        los_count=t2_los_n,
                        transhorizon_count=t2_trans_n,
                        predicted=t2_pred,
                        measured=t2_meas,
                        wall_s=t2_eval_s,
                    )
                )

            if do_diagnostics and grid_offset_extracted:
                (
                    go_pred,
                    go_meas,
                    go_dn_vals,
                    go_dn_src,
                    go_los_n,
                    go_trans_n,
                    go_eval_s,
                ) = _evaluate_profiles_for_dn_mode(
                    grid_offset_extracted, meta, dn_mode=dn_mode
                )
                gobuf = pooled_grid_offset.setdefault(
                    (meta.frequency_mhz, dn_mode), ([], [])
                )
                gobuf[0].append(go_pred)
                gobuf[1].append(go_meas)
                grid_offset_summaries.append(
                    _build_file_summary(
                        spec,
                        dataset,
                        dn_mode=dn_mode,
                        dn_source_observed=go_dn_src,
                        mean_dn=float(np.mean(go_dn_vals)),
                        resolution=resolution,
                        evaluated_rows=len(grid_offset_extracted),
                        skipped_profiles=grid_offset_skipped,
                        los_count=go_los_n,
                        transhorizon_count=go_trans_n,
                        predicted=go_pred,
                        measured=go_meas,
                        wall_s=grid_offset_profile_wall_s + go_eval_s,
                    )
                )

    cache_stats = srtm_manager.get_cache_info()
    srtm_cache_info = {
        "hits": int(cache_stats.hits),
        "misses": int(cache_stats.misses),
        "maxsize": int(cache_stats.maxsize or 0),
        "currsize": int(cache_stats.currsize),
    }

    pooled_all: list[PooledEvaluationSummary] = []
    if is_confirmatory:
        pooled_all.extend(_compute_pooled_summaries("no_clutter", pooled_baseline))
    pooled_main_tuple = _compute_pooled_summaries(arm_label, pooled_main)
    pooled_all.extend(pooled_main_tuple)

    if is_confirmatory and lc_5850_buf["pred"]:
        pooled_lc_strata = summarize_stratified_errors(
            np.concatenate(lc_5850_buf["pred"]),
            np.concatenate(lc_5850_buf["meas"]),
            lc_5850_buf["labels"],
            baseline_predicted_db=np.concatenate(lc_5850_buf["base"]),
            strata_order=LAND_COVER_STRATA_ORDER,
        )
        land_cover_5850_breakdowns.insert(
            0,
            StratifiedBreakdown(
                scope="pooled",
                frequency_mhz=5850.0,
                dn_mode=primary_dn_mode,
                strata=pooled_lc_strata,
            ),
        )

    if is_confirmatory and nt_buf:
        pooled_nt_items: list[StratifiedBreakdown] = []
        for freq_mhz in sorted(nt_buf.keys()):
            f_buf = nt_buf[freq_mhz]
            pooled_nt_strata = _summarize_near_terminal_strata(
                np.concatenate(f_buf["pred"]),
                np.concatenate(f_buf["meas"]),
                np.concatenate(f_buf["base"]),
                f_buf["labels"],
                np.concatenate(f_buf["r1"]),
                np.concatenate(f_buf["rn2"]),
            )
            pooled_nt_items.append(
                StratifiedBreakdown(
                    scope="pooled",
                    frequency_mhz=freq_mhz,
                    dn_mode=primary_dn_mode,
                    strata=pooled_nt_strata,
                )
            )
        near_terminal_breakdowns = pooled_nt_items + near_terminal_breakdowns

    t2_pooled = (
        _compute_pooled_summaries("table2_only", pooled_table2)
        if do_diagnostics
        else ()
    )
    go_pooled = (
        _compute_pooled_summaries("grid_offset_15m", pooled_grid_offset)
        if do_diagnostics
        else ()
    )

    gate_checks: tuple[GateCheckResult, ...] = ()
    gates_dn_mode: Optional[DNMode] = None
    gates_all_passed: Optional[bool] = None
    if is_confirmatory:
        gates_dn_mode = primary_dn_mode
        gate_checks = evaluate_confirmatory_gates(
            all_summaries, pooled_main_tuple, dn_mode=primary_dn_mode
        )
        gates_all_passed = all(g.passed for g in gate_checks)

    p1812_desc = (
        "R=0 (explicit zeros), zone=4, dct=dcr=500 km, time_pct=50, location_pct=50, sigma_location_db=0, pol=V"
        if clutter_mode == "none"
        else f"clutter={active_clutter.source_name}, R[0]=R[-1]=0, zone=4, dct=dcr=500 km, time_pct=50, location_pct=50, sigma_location_db=0, pol=V"
    )

    return OfcomBenchmarkReport(
        environment=_collect_environment(),
        parameters={
            "resolution": resolution,
            "clutter_mode": clutter_mode,
            "clutter_source": active_clutter.source_name,
            "samples_per_file": int(samples_per_file),
            "n_bins": int(n_bins),
            "seed": int(seed),
            "min_distance_km": float(min_distance_km),
            "noise_margin_db": float(noise_margin_db),
            "dn_modes": list(active_modes),
            "diagnostics_enabled": bool(do_diagnostics),
            "grid_offset_diagnostic_m": float(GRID_OFFSET_DIAGNOSTIC_M),
            "p1812_defaults": p1812_desc,
        },
        results=tuple(all_summaries),
        itur_available=itur_avail,
        skipped_dn_modes=tuple(skipped_modes),
        srtm_cache_info=srtm_cache_info,
        pooled_results=tuple(pooled_all),
        baseline_results=tuple(baseline_summaries),
        land_cover_stratification_5850=tuple(land_cover_5850_breakdowns),
        near_terminal_stratification=tuple(near_terminal_breakdowns),
        table2_diagnostic_results=tuple(table2_summaries),
        table2_diagnostic_pooled=t2_pooled,
        grid_offset_diagnostic_results=tuple(grid_offset_summaries),
        grid_offset_diagnostic_pooled=go_pooled,
        gate_checks=gate_checks,
        gates_dn_mode=gates_dn_mode,
        gates_all_passed=gates_all_passed,
    )


class OfcomDownloadError(RuntimeError):
    """Raised when automated Ofcom CSV download fails or hits a Cloudflare challenge."""


def _manual_download_guidance(
    target_dir: Path,
    missing_specs: Sequence[OfcomDatasetSpec],
    *,
    reason: str,
    portal_url: str = OFCOM_OPEN_DATA_PAGE_URL,
) -> str:
    filenames = ", ".join(spec.filename for spec in missing_specs)
    return (
        f"Could not download Ofcom CSV(s) ({reason}).\n"
        f"Manual fallback:\n"
        f"  1. Open {portal_url} in a browser.\n"
        f"  2. Locate '{OFCOM_DATASET_TITLE}' and download: {filenames}.\n"
        f"  3. Save the CSVs into {target_dir} (gitignored) and re-run, "
        f"or pass --ofcom-dir <directory>."
    )


def _is_cloudflare_challenge(
    status_code: int,
    headers: Mapping[str, str],
    body_prefix: str = "",
) -> bool:
    lower_headers = {k.lower(): v.lower() for k, v in headers.items()}
    if "challenge" in lower_headers.get("cf-mitigated", ""):
        return True
    if status_code == 403 and "cloudflare" in lower_headers.get("server", ""):
        return True
    lower_body = body_prefix.lower()
    if "challenges.cloudflare.com" in lower_body or "cf-challenge" in lower_body:
        return True
    return False


def _check_http_response(
    response: Any,
    *,
    url: str,
    target_dir: Path,
    specs: Sequence[OfcomDatasetSpec],
    portal_url: str,
    body_prefix: str = "",
) -> None:
    """Raise ``OfcomDownloadError`` on Cloudflare anti-bot challenges or non-200 HTTP status."""
    status_code = int(getattr(response, "status_code", 0))
    headers = getattr(response, "headers", {}) or {}
    if _is_cloudflare_challenge(status_code, headers, body_prefix):
        raise OfcomDownloadError(
            _manual_download_guidance(
                target_dir,
                specs,
                reason=f"HTTP {status_code} Cloudflare anti-bot challenge on {url}",
                portal_url=portal_url,
            )
        )
    if status_code != 200:
        raise OfcomDownloadError(
            _manual_download_guidance(
                target_dir,
                specs,
                reason=f"HTTP {status_code} fetching {url}",
                portal_url=portal_url,
            )
        )


def _discover_ofcom_csv_urls(
    portal_url: str,
    specs: Sequence[OfcomDatasetSpec],
    *,
    session: Any,
    timeout: float,
    target_dir: Path,
) -> dict[str, str]:
    """Inspect the Ofcom Open Data portal page for direct CSV links matching expected filenames."""
    try:
        response = session.get(portal_url, timeout=timeout)
    except Exception as exc:
        raise OfcomDownloadError(
            _manual_download_guidance(
                target_dir,
                specs,
                reason=f"network error fetching {portal_url}: {exc}",
                portal_url=portal_url,
            )
        ) from exc

    text = getattr(response, "text", "") or ""
    _check_http_response(
        response,
        url=portal_url,
        target_dir=target_dir,
        specs=specs,
        portal_url=portal_url,
        body_prefix=text[:4096],
    )

    base_url = getattr(response, "url", None) or portal_url
    hrefs = re.findall(r"""href\s*=\s*["']([^"']+)["']""", text, flags=re.IGNORECASE)
    discovered: dict[str, str] = {}
    for spec in specs:
        target_name = spec.filename.lower()
        for href in hrefs:
            clean = href.split("?", 1)[0].split("#", 1)[0].lower()
            if clean.endswith("/" + target_name) or clean == target_name:
                discovered[spec.key] = urljoin(base_url, href)
                break
    return discovered


def download_ofcom_files(
    *,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    dataset_keys: Optional[Sequence[str]] = None,
    urls: Optional[Mapping[str, str]] = None,
    portal_url: str = OFCOM_OPEN_DATA_PAGE_URL,
    session: Optional[Any] = None,
    timeout: float = 30.0,
) -> dict[str, Path]:
    """Download missing Ofcom CSVs into the gitignored cache with clean Cloudflare 403 fallback.

    Already-cached CSVs under ``<cache_dir>/ofcom/`` are reused without network access.
    When automated download is blocked by Cloudflare (HTTP 403) or links cannot be
    discovered, raises ``OfcomDownloadError`` with manual download and ``--ofcom-dir``
    fallback instructions.
    """
    specs = _select_dataset_specs(dataset_keys)
    target_dir = Path(cache_dir) / DEFAULT_OFCOM_SUBDIR
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved: dict[str, Path] = {}
    missing: list[OfcomDatasetSpec] = []
    for spec in specs:
        dest = target_dir / spec.filename
        if dest.is_file() and dest.stat().st_size > 0:
            resolved[spec.key] = dest
        else:
            missing.append(spec)

    if not missing:
        return resolved

    http = session if session is not None else requests.Session()
    url_map: dict[str, str] = dict(urls) if urls is not None else {}

    need_discovery = [spec for spec in missing if spec.key not in url_map]
    if need_discovery:
        discovered = _discover_ofcom_csv_urls(
            portal_url,
            need_discovery,
            session=http,
            timeout=timeout,
            target_dir=target_dir,
        )
        url_map.update(discovered)

    still_unresolved = [spec for spec in missing if spec.key not in url_map]
    if still_unresolved:
        raise OfcomDownloadError(
            _manual_download_guidance(
                target_dir,
                still_unresolved,
                reason=f"could not locate CSV links on {portal_url}",
                portal_url=portal_url,
            )
        )

    for spec in missing:
        csv_url = url_map[spec.key]
        dest = target_dir / spec.filename
        part_path = target_dir / f".{spec.filename}.part"
        try:
            with http.get(csv_url, stream=True, timeout=timeout) as resp:
                _check_http_response(
                    resp,
                    url=csv_url,
                    target_dir=target_dir,
                    specs=missing,
                    portal_url=portal_url,
                )
                with part_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            handle.write(chunk)
            # Validate downloaded content is a real Ofcom CSV, not an HTML challenge page.
            try:
                parse_ofcom_header(part_path)
            except ValueError as exc:
                prefix = part_path.read_text(encoding="utf-8", errors="ignore")[:2048]
                reason = (
                    f"Cloudflare HTML challenge returned instead of CSV from {csv_url}"
                    if _is_cloudflare_challenge(200, {}, prefix)
                    else f"invalid Ofcom CSV header from {csv_url}: {exc}"
                )
                raise OfcomDownloadError(
                    _manual_download_guidance(
                        target_dir,
                        [spec],
                        reason=reason,
                        portal_url=portal_url,
                    )
                ) from exc
            part_path.replace(dest)
            resolved[spec.key] = dest
        except OfcomDownloadError:
            part_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            raise OfcomDownloadError(
                _manual_download_guidance(
                    target_dir,
                    [spec],
                    reason=f"download failed for {csv_url}: {exc}",
                    portal_url=portal_url,
                )
            ) from exc

    return resolved


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_target_status(metrics: AccuracyMetrics) -> str:
    rmse_ok = "OK" if metrics.meets_rmse_target else "REVIEW"
    bias_ok = "OK" if metrics.meets_bias_target else "REVIEW"
    overall = "PASS" if metrics.meets_targets else "REVIEW"
    return (
        f"{overall} (RMSE {rmse_ok} <= {metrics.rmse_target_db:.1f} dB; "
        f"bias {bias_ok} in [{metrics.bias_min_db:+.1f}, {metrics.bias_max_db:+.1f}] dB)"
    )


def _format_diagnostic_arm_section(
    heading: str,
    site_results: Sequence[FileEvaluationSummary],
    pooled_results: Sequence[PooledEvaluationSummary],
) -> list[str]:
    rows = [
        [
            r.location,
            f"{r.frequency_mhz:.2f}",
            r.dn_mode,
            f"{r.metrics.sample_count:,}",
            f"{r.metrics.mean_bias_db:+.2f}",
            f"{r.metrics.rmse_db:.2f}",
            f"{r.metrics.mae_db:.2f}",
            f"{r.metrics.p90_abs_error_db:.2f}",
        ]
        for r in site_results
    ]
    for p in pooled_results:
        rows.append(
            [
                "Pooled",
                f"{p.frequency_mhz:.2f}",
                p.dn_mode,
                f"{p.sample_count:,}",
                f"{p.mean_bias_db:+.2f}",
                f"{p.rmse_db:.2f}",
                f"{p.mae_db:.2f}",
                f"{p.p90_abs_error_db:.2f}",
            ]
        )
    return [
        "",
        heading,
        "",
        _format_table(
            [
                "scope",
                "freq (MHz)",
                "DN mode",
                "N",
                "mean bias (dB)",
                "RMSE (dB)",
                "MAE (dB)",
                "p90 |err| (dB)",
            ],
            rows,
        ),
    ]


def _fmt_opt(value: Optional[float], spec: str = ".2f") -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return format(value, spec)


def format_markdown_report(report: OfcomBenchmarkReport) -> str:
    """Format structured Ofcom accuracy benchmark metrics as Markdown for results.md."""
    env = report.environment
    params = report.parameters
    cache = report.srtm_cache_info
    clutter_mode = params.get("clutter_mode", "none")

    title = (
        "## UK Ofcom Rural Accuracy Benchmark (Confirmatory Global Clutter Stack, ITU-R P.1812-8)"
        if clutter_mode == "global_stack"
        else "## UK Ofcom Rural Accuracy Benchmark (SRTM Surface-Model P.1812-8)"
    )

    sections = [
        title,
        "",
        (
            f"Environment: {env['platform']} ({env['machine']}, {env['cpu_count']} CPUs); "
            f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, "
            f"Pandas {env['pandas']}."
        ),
        (
            f"Parameters: SRTM {params['resolution']} native spacing, "
            f"clutter_mode={clutter_mode}, clutter_source={params.get('clutter_source', 'none')}, "
            f"samples/file={params['samples_per_file']:,} ({params['n_bins']} distance strata, "
            f"seed={params['seed']}), min_distance={params['min_distance_km']:.2f} km, "
            f"noise_margin=+{params['noise_margin_db']:.1f} dB above CSV System noise floor, "
            f"{params['p1812_defaults']}."
        ),
        (
            "Measured basic transmission loss: "
            "Lb_measured = Adjusted e.i.r.p. (dBm) - Local mean measurement (dBm) "
            "(per Ofcom technical guide Tables 2, 3, A1.1, and A1.2; Adjusted e.i.r.p. already "
            "incorporates Rx antenna gain, feeder/filter/splitter losses, and external LNA gain)."
        ),
        (
            f"SRTMManager cache reuse: hits={cache['hits']:,}, misses={cache['misses']:,}, "
            f"loaded_tiles={cache['currsize']}/{cache['maxsize']}."
        ),
    ]
    if report.skipped_dn_modes:
        sections.append(
            f"Skipped DN modes (optional dependency unavailable): {', '.join(report.skipped_dn_modes)}."
        )

    if report.baseline_results:
        base_by_key = {(r.dataset_key, r.dn_mode): r for r in report.baseline_results}
        side_rows: list[list[str]] = []
        for r in report.results:
            b = base_by_key.get((r.dataset_key, r.dn_mode))
            side_rows.append(
                [
                    r.location,
                    f"{r.frequency_mhz:.2f}",
                    r.dn_mode,
                    f"{r.metrics.sample_count:,}",
                    _fmt_opt(b.metrics.mean_bias_db if b else None, "+.2f"),
                    _fmt_opt(b.metrics.rmse_db if b else None, ".2f"),
                    _fmt_opt(b.metrics.mae_db if b else None, ".2f"),
                    _fmt_opt(b.metrics.p90_abs_error_db if b else None, ".2f"),
                    f"{r.metrics.mean_bias_db:+.2f}",
                    f"{r.metrics.rmse_db:.2f}",
                    f"{r.metrics.mae_db:.2f}",
                    f"{r.metrics.p90_abs_error_db:.2f}",
                    _fmt_opt((r.metrics.rmse_db - b.metrics.rmse_db) if b else None, "+.2f"),
                ]
            )
        pooled_by_arm = {
            (p.arm, round(p.frequency_mhz, 2), p.dn_mode): p
            for p in report.pooled_results
        }
        for (freq_r, dn_mode) in sorted(
            {(round(p.frequency_mhz, 2), p.dn_mode) for p in report.pooled_results}
        ):
            pb = pooled_by_arm.get(("no_clutter", freq_r, dn_mode))
            pc = pooled_by_arm.get(("global_stack", freq_r, dn_mode))
            if pc is None:
                continue
            side_rows.append(
                [
                    "Pooled",
                    f"{pc.frequency_mhz:.2f}",
                    dn_mode,
                    f"{pc.sample_count:,}",
                    _fmt_opt(pb.mean_bias_db if pb else None, "+.2f"),
                    _fmt_opt(pb.rmse_db if pb else None, ".2f"),
                    _fmt_opt(pb.mae_db if pb else None, ".2f"),
                    _fmt_opt(pb.p90_abs_error_db if pb else None, ".2f"),
                    f"{pc.mean_bias_db:+.2f}",
                    f"{pc.rmse_db:.2f}",
                    f"{pc.mae_db:.2f}",
                    f"{pc.p90_abs_error_db:.2f}",
                    _fmt_opt((pc.rmse_db - pb.rmse_db) if pb else None, "+.2f"),
                ]
            )
        sections.extend(
            [
                "",
                "### Side-by-Side Scorecard: No-Clutter (R=0) vs Global Clutter Stack",
                "",
                _format_table(
                    [
                        "scope",
                        "freq (MHz)",
                        "DN mode",
                        "N",
                        "R=0 bias (dB)",
                        "R=0 RMSE (dB)",
                        "R=0 MAE (dB)",
                        "R=0 p90 |err| (dB)",
                        "clutter bias (dB)",
                        "clutter RMSE (dB)",
                        "clutter MAE (dB)",
                        "clutter p90 |err| (dB)",
                        "delta RMSE (dB)",
                    ],
                    side_rows,
                ),
            ]
        )
    else:
        rows = [
            [
                r.location,
                r.terrain,
                f"{r.frequency_mhz:.2f}",
                r.dn_mode,
                r.dn_source_observed,
                f"{r.mean_dn:.2f}",
                f"{r.metrics.sample_count:,}",
                f"{r.metrics.mean_bias_db:+.2f}",
                f"{r.metrics.rmse_db:.2f}",
                f"{r.metrics.mae_db:.2f}",
                f"{r.metrics.p90_abs_error_db:.2f}",
                _format_target_status(r.metrics),
            ]
            for r in report.results
        ]
        sections.extend(
            [
                "",
                _format_table(
                    [
                        "location",
                        "terrain",
                        "freq (MHz)",
                        "DN mode",
                        "DN source",
                        "mean DN",
                        "N",
                        "mean bias (dB)",
                        "RMSE (dB)",
                        "MAE (dB)",
                        "p90 |err| (dB)",
                        "review target",
                    ],
                    rows,
                ),
            ]
        )
        if report.pooled_results:
            pooled_rows = [
                [
                    p.arm,
                    f"{p.frequency_mhz:.2f}",
                    p.dn_mode,
                    f"{p.sample_count:,}",
                    f"{p.mean_bias_db:+.2f}",
                    f"{p.rmse_db:.2f}",
                    f"{p.mae_db:.2f}",
                    f"{p.p90_abs_error_db:.2f}",
                ]
                for p in report.pooled_results
            ]
            sections.extend(
                [
                    "",
                    "### Pooled Summary",
                    "",
                    _format_table(
                        [
                            "arm",
                            "freq (MHz)",
                            "DN mode",
                            "N",
                            "mean bias (dB)",
                            "RMSE (dB)",
                            "MAE (dB)",
                            "p90 |err| (dB)",
                        ],
                        pooled_rows,
                    ),
                ]
            )
        sections.extend(
            [
                "",
                (
                    "Review targets (SRTM surface-model R=0): "
                    f"RMSE <= {RMSE_TARGET_915_DB:.1f} dB at 915.95 MHz, "
                    f"RMSE <= {RMSE_TARGET_5850_DB:.1f} dB at 5850.00 MHz, "
                    f"mean bias (predicted - measured) in "
                    f"[{BIAS_TARGET_MIN_DB:+.1f}, {BIAS_TARGET_MAX_DB:+.1f}] dB."
                ),
            ]
        )

    if report.gate_checks:
        overall = "PASS" if report.gates_all_passed else "FAIL"
        gate_rows = [
            [
                g.gate_id,
                g.description,
                f"{g.measured_value:+.2f}" if g.metric == "mean_bias_db" else f"{g.measured_value:.2f}",
                g.threshold_desc,
                "PASS" if g.passed else "FAIL",
            ]
            for g in report.gate_checks
        ]
        sections.extend(
            [
                "",
                f"### Pre-Registered Confirmatory Gates (DN mode: {report.gates_dn_mode}; Overall: {overall})",
                "",
                _format_table(
                    ["gate", "check", "measured (dB)", "threshold", "status"],
                    gate_rows,
                ),
            ]
        )

    if report.land_cover_stratification_5850:
        lc_rows: list[list[str]] = []
        for breakdown in report.land_cover_stratification_5850:
            for s in breakdown.strata:
                lc_rows.append(
                    [
                        breakdown.scope,
                        s.stratum,
                        f"{s.sample_count:,}",
                        _fmt_opt(s.baseline_mean_bias_db, "+.2f"),
                        _fmt_opt(s.baseline_rmse_db, ".2f"),
                        _fmt_opt(s.mean_bias_db, "+.2f"),
                        _fmt_opt(s.rmse_db, ".2f"),
                        _fmt_opt(s.mae_db, ".2f"),
                        _fmt_opt(s.mean_delta_loss_db, "+.2f"),
                    ]
                )
        sections.extend(
            [
                "",
                "### 5850.00 MHz Land-Cover Stratification (Global Clutter Stack)",
                "",
                _format_table(
                    [
                        "scope",
                        "stratum",
                        "N",
                        "R=0 bias (dB)",
                        "R=0 RMSE (dB)",
                        "clutter bias (dB)",
                        "clutter RMSE (dB)",
                        "clutter MAE (dB)",
                        "mean delta Lb (dB)",
                    ],
                    lc_rows,
                ),
            ]
        )

    if (
        report.near_terminal_stratification
        or report.table2_diagnostic_results
        or report.grid_offset_diagnostic_results
    ):
        sections.extend(
            [
                "",
                "### Pre-Registered Reporting-Only Diagnostics (Never Used to Pick a Configuration)",
            ]
        )

    if report.near_terminal_stratification:
        nt_rows: list[list[str]] = []
        for breakdown in report.near_terminal_stratification:
            for s in breakdown.strata:
                nt_rows.append(
                    [
                        breakdown.scope,
                        f"{breakdown.frequency_mhz:.2f}",
                        s.stratum,
                        f"{s.sample_count:,}",
                        _fmt_opt(s.baseline_mean_bias_db, "+.2f"),
                        _fmt_opt(s.mean_bias_db, "+.2f"),
                        _fmt_opt(s.rmse_db, ".2f"),
                        _fmt_opt(s.mean_delta_loss_db, "+.2f"),
                    ]
                )
        sections.extend(
            [
                "",
                "#### Near-Terminal Clutter Stratification (R[1]/R[n-2] vs Interior-Only)",
                "",
                _format_table(
                    [
                        "scope",
                        "freq (MHz)",
                        "stratum",
                        "N",
                        "R=0 bias (dB)",
                        "clutter bias (dB)",
                        "clutter RMSE (dB)",
                        "mean delta Lb (dB)",
                    ],
                    nt_rows,
                ),
            ]
        )

    if report.table2_diagnostic_results:
        sections.extend(
            _format_diagnostic_arm_section(
                "#### WorldCover 2020 Table-2-Only Arm (Reporting-Only)",
                report.table2_diagnostic_results,
                report.table2_diagnostic_pooled,
            )
        )

    if report.grid_offset_diagnostic_results:
        sections.extend(
            _format_diagnostic_arm_section(
                "#### 15 m Grid-Offset Arm (Reporting-Only, Endpoints Fixed)",
                report.grid_offset_diagnostic_results,
                report.grid_offset_diagnostic_pooled,
            )
        )

    return "\n".join(sections)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the UK Ofcom rural accuracy benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Offline UK Ofcom rural accuracy benchmark for ITU-R P.1812-8 over SRTM "
            "surface-model elevation used as h, with optional clutter through PathProfileBuilder "
            "(Boston, Merthyr Tydfil, Scar Hill at 915.95 MHz and 5850.00 MHz)."
        )
    )
    parser.add_argument(
        "--ofcom-dir",
        type=str,
        default=None,
        help=(
            "Directory containing pre-downloaded Ofcom CSVs (defaults to gitignored "
            "benchmarks/rf_p1812/.cache/ofcom/)."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=(
            "Attempt to download missing Ofcom CSVs into benchmarks/rf_p1812/.cache/ofcom/ "
            "before running; exits cleanly with --ofcom-dir instructions if blocked by Cloudflare."
        ),
    )
    parser.add_argument(
        "--srtm-dir",
        type=str,
        default=None,
        help=(
            "Directory containing SRTM .hgt.zip tiles (defaults to gitignored "
            "benchmarks/rf_p1812/.cache/srtm/<resolution>/)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(DEFAULT_CACHE_DIR),
        help="Root gitignored cache directory (default: benchmarks/rf_p1812/.cache).",
    )
    parser.add_argument(
        "--resolution",
        choices=("30m", "90m"),
        default="30m",
        help="SRTM resolution and native profile spacing (default: 30m / SRTMGL1).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help="Deterministic distance-stratified valid points per CSV file (default: 1000).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_DISTANCE_BINS,
        help="Number of distance strata for stratified sampling (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic RNG seed for distance-stratified sampling (default: 0).",
    )
    parser.add_argument(
        "--min-distance-km",
        type=float,
        default=MIN_DISTANCE_KM,
        help="Minimum TX-to-RX distance in km (default: 0.25).",
    )
    parser.add_argument(
        "--noise-margin-db",
        type=float,
        default=DEFAULT_NOISE_MARGIN_DB,
        help=(
            "Margin above CSV System noise floor in dB (default: 6.0 per Ofcom Section 6; "
            "pass 0.0 to filter strictly at the raw CSV noise floor)."
        ),
    )
    parser.add_argument(
        "--dn-mode",
        choices=("both", "itur", "fallback"),
        default="both",
        help="DN refractivity mode(s) to evaluate (default: both).",
    )
    parser.add_argument(
        "--clutter",
        choices=("none", "global_stack", "table2"),
        default="none",
        help=(
            "Clutter stack to evaluate through PathProfileBuilder: 'none' passes "
            "explicit zero clutter arrays, 'global_stack' evaluates WorldCover 2020 + "
            "ETH Canopy Height + GHSL ANBH alongside the R=0 baseline and reporting-only "
            "diagnostics, and 'table2' evaluates WorldCover 2020 Table-2-only heights "
            "(default: none)."
        ),
    )
    parser.add_argument(
        "--clutter-cache-dir",
        type=str,
        default=None,
        help=(
            "Directory for cached clutter GeoTIFFs (defaults to gitignored "
            "benchmarks/rf_p1812/.cache/clutter/)."
        ),
    )
    parser.add_argument(
        "--no-clutter-download",
        action="store_true",
        help="Fail fast if required clutter tiles are not already present locally.",
    )
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Skip reporting-only diagnostics (15 m grid offset and Table-2-only arm).",
    )
    parser.add_argument(
        "--no-srtm-download",
        action="store_true",
        help="Fail fast if required SRTM tiles are not already present locally.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(OFCOM_DATASETS_BY_KEY.keys()),
        default=None,
        help="Optional subset of location-frequency dataset keys to evaluate.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write the structured benchmark report as JSON.",
    )
    return parser.parse_args(argv)


def _dn_modes_from_flag(flag: str) -> tuple[DNMode, ...]:
    if flag == "both":
        return ("itur", "climate_zone_fallback")
    if flag == "itur":
        return ("itur",)
    return ("climate_zone_fallback",)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint running the UK Ofcom rural accuracy benchmark."""
    args = parse_args(argv)
    cache_dir = Path(args.cache_dir)
    logging.disable(logging.INFO)

    try:
        if args.download and args.ofcom_dir is None:
            download_ofcom_files(
                cache_dir=cache_dir,
                dataset_keys=args.datasets,
            )

        report = run_ofcom_benchmark(
            ofcom_dir=args.ofcom_dir,
            srtm_dir=args.srtm_dir,
            cache_dir=cache_dir,
            clutter_cache_dir=args.clutter_cache_dir,
            resolution=args.resolution,
            samples_per_file=args.samples,
            n_bins=args.bins,
            seed=args.seed,
            min_distance_km=args.min_distance_km,
            noise_margin_db=args.noise_margin_db,
            dn_modes=_dn_modes_from_flag(args.dn_mode),
            allow_srtm_download=not args.no_srtm_download,
            allow_clutter_download=not args.no_clutter_download,
            dataset_keys=args.datasets,
            clutter_mode=args.clutter,
            run_diagnostics=not args.skip_diagnostics,
            progress=True,
        )
    except (OfcomDownloadError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        logging.disable(logging.NOTSET)

    print(format_markdown_report(report))
    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(asdict(report), indent=2, allow_nan=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




