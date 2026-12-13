"""Offline UK Ofcom rural accuracy benchmark for internal ITU-R P.1812-8 over SRTM.

Evaluates bare-earth SRTM ITU-R P.1812-8 predictions against Ofcom sub-6 GHz
drive-test measurements at Boston, Merthyr Tydfil, and Scar Hill (915.95 MHz
and 5850.00 MHz).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import importlib
import json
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
from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig, NasaSRTMDownloader  # noqa: E402
from gigaspatial.processing.elevation.srtm_manager import SRTMManager  # noqa: E402
from gigaspatial.processing.rf.p1812 import p1812_path_loss  # noqa: E402

SRTMResolution = Literal["30m", "90m"]
DNMode = Literal["itur", "climate_zone_fallback"]

_EARTH_RADIUS_KM: float = 6371.0
MIN_DISTANCE_KM: float = 0.25
DEFAULT_NOISE_MARGIN_DB: float = 6.0
DEFAULT_SAMPLES: int = 1000
DEFAULT_DISTANCE_BINS: int = 10
RMSE_TARGET_915_DB: float = 15.0
RMSE_TARGET_5850_DB: float = 16.0
BIAS_TARGET_MIN_DB: float = -10.0
BIAS_TARGET_MAX_DB: float = 6.0
DEFAULT_CACHE_DIR: Path = Path(__file__).resolve().parent / ".cache"
DEFAULT_OFCOM_SUBDIR: str = "ofcom"
DEFAULT_SRTM_SUBDIR: str = "srtm"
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
class OfcomBenchmarkReport:
    """Complete structured output from the UK Ofcom rural accuracy benchmark."""

    environment: dict[str, str]
    parameters: dict[str, Any]
    results: tuple[FileEvaluationSummary, ...]
    itur_available: bool
    skipped_dn_modes: tuple[str, ...]
    srtm_cache_info: dict[str, int]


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


def _interpolate_voids(elevations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fill isolated SRTM void NaNs via linear interpolation; reject all-NaN profiles."""
    finite_mask = np.isfinite(elevations)
    if np.all(finite_mask):
        return elevations
    if not np.any(finite_mask):
        raise ValueError("SRTM elevation profile contains only void/NaN samples.")
    indices = np.arange(elevations.size, dtype=np.float64)
    filled = elevations.copy()
    filled[~finite_mask] = np.interp(
        indices[~finite_mask], indices[finite_mask], elevations[finite_mask]
    )
    return filled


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
    """Extract a bare-earth SRTM elevation profile at native 30 m or 90 m spacing."""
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

    profile_df = srtm_manager.get_elevation_profile(
        start_lat=tx_lat,
        start_lon=tx_lon,
        end_lat=rx_lat,
        end_lon=rx_lon,
        num_points=num_points,
    )
    distances_km = profile_df["distance_km"].to_numpy(dtype=np.float64)
    elevations_m = _interpolate_voids(
        profile_df["elevation"].to_numpy(dtype=np.float64)
    )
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
    """Bare-earth elevation profile paired with its sampled Ofcom RX point."""

    distances_km: NDArray[np.float64]
    elevations_m: NDArray[np.float64]
    rx_lat: float
    rx_lon: float
    measured_loss_db: float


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
) -> list[FileEvaluationSummary]:
    """Evaluate one Ofcom CSV against bare-earth SRTM P.1812 across requested DN modes."""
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

    # Extract SRTM profiles once per sampled link so DN modes compare identical paths.
    extracted: list[_ExtractedProfile] = []
    skipped_profiles = 0
    profile_t0 = time.perf_counter()
    for idx in range(sample.count):
        rx_lat = float(sample.rx_lats[idx])
        rx_lon = float(sample.rx_lons[idx])
        meas_loss = float(sample.measured_loss_db[idx])
        try:
            d_km, h_m = extract_elevation_profile(
                srtm_manager,
                meta.tx_lat,
                meta.tx_lon,
                rx_lat,
                rx_lon,
                resolution=resolution,
                allow_download=allow_srtm_download,
            )
        except ValueError:
            skipped_profiles += 1
            continue
        extracted.append(
            _ExtractedProfile(
                distances_km=d_km,
                elevations_m=h_m,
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
        if dn_mode not in ("itur", "climate_zone_fallback"):
            raise ValueError(f"Unsupported dn_mode {dn_mode!r}.")

        predicted = np.empty(len(extracted), dtype=np.float64)
        measured = np.empty(len(extracted), dtype=np.float64)
        dn_values = np.empty(len(extracted), dtype=np.float64)
        dn_sources: set[str] = set()
        los_count = 0
        transhorizon_count = 0

        cm = _without_itur() if dn_mode == "climate_zone_fallback" else contextlib.nullcontext()
        eval_t0 = time.perf_counter()
        with cm:
            for idx, profile in enumerate(extracted):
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
                    clutter_heights_m=None,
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
                dn_source_observed=",".join(sorted(dn_sources)),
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


def run_ofcom_benchmark(
    *,
    ofcom_dir: Optional[Path | str] = None,
    srtm_dir: Optional[Path | str] = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    resolution: SRTMResolution = "30m",
    samples_per_file: int = DEFAULT_SAMPLES,
    n_bins: int = DEFAULT_DISTANCE_BINS,
    seed: int = 0,
    min_distance_km: float = MIN_DISTANCE_KM,
    noise_margin_db: float = DEFAULT_NOISE_MARGIN_DB,
    dn_modes: Sequence[DNMode] = ("itur", "climate_zone_fallback"),
    allow_srtm_download: bool = True,
    dataset_keys: Optional[Sequence[str]] = None,
) -> OfcomBenchmarkReport:
    """Execute the UK Ofcom rural accuracy benchmark over SRTM with a single reused SRTMManager."""
    if resolution not in RESOLUTION_SPACING_M:
        raise ValueError(f"resolution must be '30m' or '90m', got {resolution!r}.")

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

    all_summaries: list[FileEvaluationSummary] = []
    for spec in specs:
        file_summaries = evaluate_ofcom_file(
            spec,
            resolved_files[spec.key],
            srtm_manager,
            resolution=resolution,
            samples_per_file=samples_per_file,
            n_bins=n_bins,
            seed=seed,
            min_distance_km=min_distance_km,
            noise_margin_db=noise_margin_db,
            dn_modes=active_modes,
            allow_srtm_download=allow_srtm_download,
        )
        all_summaries.extend(file_summaries)

    cache_stats = srtm_manager.get_cache_info()
    srtm_cache_info = {
        "hits": int(cache_stats.hits),
        "misses": int(cache_stats.misses),
        "maxsize": int(cache_stats.maxsize or 0),
        "currsize": int(cache_stats.currsize),
    }

    return OfcomBenchmarkReport(
        environment=_collect_environment(),
        parameters={
            "resolution": resolution,
            "samples_per_file": int(samples_per_file),
            "n_bins": int(n_bins),
            "seed": int(seed),
            "min_distance_km": float(min_distance_km),
            "noise_margin_db": float(noise_margin_db),
            "dn_modes": list(active_modes),
            "p1812_defaults": "R=0, zone=4, dct=dcr=500 km, time_pct=50, location_pct=50, sigma_location_db=0, pol=V",
        },
        results=tuple(all_summaries),
        itur_available=itur_avail,
        skipped_dn_modes=tuple(skipped_modes),
        srtm_cache_info=srtm_cache_info,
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


def format_markdown_report(report: OfcomBenchmarkReport) -> str:
    """Format structured Ofcom accuracy benchmark metrics as Markdown for results.md."""
    env = report.environment
    params = report.parameters
    cache = report.srtm_cache_info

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

    sections = [
        "## UK Ofcom Rural Accuracy Benchmark (Bare-Earth SRTM P.1812-8)",
        "",
        (
            f"Environment: {env['platform']} ({env['machine']}, {env['cpu_count']} CPUs); "
            f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, "
            f"Pandas {env['pandas']}."
        ),
        (
            f"Parameters: SRTM {params['resolution']} native spacing, "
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
            "",
            (
                "Review targets (bare-earth SRTM): "
                f"RMSE <= {RMSE_TARGET_915_DB:.1f} dB at 915.95 MHz, "
                f"RMSE <= {RMSE_TARGET_5850_DB:.1f} dB at 5850.00 MHz, "
                f"mean bias (predicted - measured) in "
                f"[{BIAS_TARGET_MIN_DB:+.1f}, {BIAS_TARGET_MAX_DB:+.1f}] dB."
            ),
        ]
    )
    return "\n".join(sections)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the UK Ofcom rural accuracy benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Offline UK Ofcom rural accuracy benchmark for bare-earth SRTM ITU-R P.1812-8 "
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
            resolution=args.resolution,
            samples_per_file=args.samples,
            n_bins=args.bins,
            seed=args.seed,
            min_distance_km=args.min_distance_km,
            noise_margin_db=args.noise_margin_db,
            dn_modes=_dn_modes_from_flag(args.dn_mode),
            allow_srtm_download=not args.no_srtm_download,
            dataset_keys=args.datasets,
        )
    except (OfcomDownloadError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_markdown_report(report))
    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




