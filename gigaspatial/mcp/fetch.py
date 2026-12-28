"""Offline data bundle command for ``python -m gigaspatial.mcp fetch``.

This is the only module in ``gigaspatial.mcp`` that imports dataset handlers
and downloads files from remote sources. Neither ``gigaspatial.mcp.server`` nor
``gigaspatial.mcp.tools`` imports this module.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union, get_args

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pycountry
import pyproj
import rasterio
import shapely
from pydantic import ValidationError
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from gigaspatial.config import config as global_config
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.base.options import RasterReadOptions
from gigaspatial.handlers.boundaries import AdminBoundaries
from gigaspatial.handlers.google_ms_combined_buildings import (
    GoogleMSBuildingsHandler,
    _decode_geometry_chunk,
    _extract_geo_metadata,
    _resolve_geometry_column,
)
from gigaspatial.handlers.nasa.srtm import NasaSRTMHandler
from gigaspatial.handlers.osm.roads import OSMRoadsHandler
from gigaspatial.handlers.worldpop import WPPopulationHandler
from gigaspatial.mcp.centroids import COORDS_KEY
from gigaspatial.mcp.crs import WGS84, bounds_fit_wgs84, crs_authority_code
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import MANIFEST_FILENAME, _extract_geojson_polygons
from gigaspatial.mcp.models import (
    CENTROIDS_SUFFIX,
    DataManifest,
    DatasetKind,
    ManifestEntry,
)
from gigaspatial.mcp.paths import (
    check_confined_entry,
    hash_path_in_store,
    validate_relative_path,
)
from gigaspatial.processing.elevation import SRTMManager

__all__ = [
    "DEFAULT_WORLDPOP_YEAR",
    "FETCHABLE_KINDS",
    "SRTM_LPDAAC_ATTRIBUTION",
    "FetchError",
    "FetchResult",
    "fetch_datasets",
    "normalize_country_iso3",
    "normalize_kinds",
]

FETCHABLE_KINDS: tuple[DatasetKind, ...] = tuple(get_args(DatasetKind))
DEFAULT_WORLDPOP_YEAR: int = 2025
WORLDPOP_RESOLUTIONS: tuple[int, ...] = (100, 1000)

GEOBOUNDARIES_LICENCE = "CC-BY-4.0"
GEOBOUNDARIES_ATTRIBUTION = "geoBoundaries (Runfola et al., 2020, PLOS ONE)"
GEOBOUNDARIES_SOURCE_URL = "https://www.geoboundaries.org/"

WORLDPOP_LICENCE = "CC-BY-4.0"
WORLDPOP_ATTRIBUTION = "WorldPop (www.worldpop.org)"
WORLDPOP_SOURCE_URL = "https://www.worldpop.org/"

VIDA_BUILDINGS_LICENCE = "CC-BY-4.0 + ODbL-1.0"
VIDA_BUILDINGS_ATTRIBUTION = (
    "VIDA, Google Open Buildings V3 (CC BY 4.0), "
    "Microsoft Global Building Footprints (ODbL 1.0)"
)
VIDA_BUILDINGS_SOURCE_URL = "https://source.coop/vida/google-microsoft-open-buildings"

OSM_ROADS_LICENCE = "ODbL-1.0"
OSM_ROADS_SOURCE_URL = "https://download.geofabrik.de/"

SRTM_LICENCE = "Public Domain (NASA EOSDIS LP DAAC)"
SRTM_LPDAAC_ATTRIBUTION = (
    "NASA JPL (2013). NASA Shuttle Radar Topography Mission Global 1 arc second "
    "[Data set]. NASA EOSDIS LP DAAC. https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003"
)
SRTM_SOURCE_URL = "https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003"
SRTM_NODATA = -32768.0
SRTM_YEAR = 2013
SRTM_RESOLUTION_M = 30.0

ROADS_INSTALL_HINT = (
    "Fetching roads requires the optional 'roads' extra. Install it with:\n"
    '    pip install "giga-spatial[roads]"'
)
HDX_INSTALL_HINT = (
    "Fetching geoBoundaries requires the optional 'hdx' extra. Install it with:\n"
    '    pip install "giga-spatial[hdx]"'
)
EARTHDATA_LOGIN_HINT = (
    "Fetching elevation requires a NASA Earthdata login. "
    "Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in your environment "
    "(or point GIGASPATIAL_ENV_FILE at a .env file containing them)."
)

_YEAR_PREFIX_RE = re.compile(r"^(\d{4})\b")


class FetchError(Exception):
    """User-facing error raised by ``python -m gigaspatial.mcp fetch``."""


@dataclass(frozen=True)
class FetchResult:
    """Summary of one ``fetch_datasets`` invocation."""

    country: str
    country_label: str
    data_dir: Path
    added: tuple[ManifestEntry, ...]
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class _StagedFile:
    """A completed staged file or directory ready to install into ``data_dir``."""

    staged_path: Path
    target_rel: str


@dataclass(frozen=True)
class _FetchContext:
    """Shared country, coverage, and staging state for dataset fetch steps."""

    iso3: str
    country_label: str
    coverage_path: str
    coverage_label: str
    stage_store: LocalDataStore

    @property
    def code(self) -> str:
        return self.iso3.lower()

    @property
    def stage_dir(self) -> Path:
        return self.stage_store.base_path


def _population_resolution_tag(resolution_m: int) -> tuple[str, str]:
    if resolution_m == 1000:
        return "1km", "1 km"
    return f"{resolution_m}m", f"{resolution_m} m"


def _boundary_dataset_id(code: str, admin_level: int) -> str:
    return f"geoboundaries-{code}-adm{admin_level}"


def _population_dataset_id(code: str, year: int, resolution_m: int) -> str:
    res_tag, _ = _population_resolution_tag(resolution_m)
    return f"worldpop-{code}-{year}-{res_tag}"


def _buildings_dataset_id(code: str) -> str:
    return f"vida-{code}-buildings"


def _roads_dataset_id(code: str) -> str:
    return f"osm-{code}-roads"


def _elevation_dataset_id(code: str) -> str:
    return f"nasa-srtm-{code}-30m"


def normalize_country_iso3(country: str) -> tuple[str, str]:
    """Validate an ISO 3166-1 alpha-3 country code and return ``(iso3, label)``."""
    if not isinstance(country, str):
        raise FetchError("Country code must be an ISO 3166-1 alpha-3 string (for example RWA).")
    code = country.strip().upper()
    if len(code) != 3 or not code.isascii() or not code.isalpha():
        raise FetchError(
            f"Invalid country code '{country}'. Pass an ISO 3166-1 alpha-3 code such as RWA."
        )
    match = pycountry.countries.get(alpha_3=code)
    if match is None:
        raise FetchError(
            f"Unknown ISO 3166-1 alpha-3 country code '{code}'. "
            "Pass a valid 3-letter country code such as RWA."
        )
    label = getattr(match, "common_name", None) or match.name
    return code, str(label)


def normalize_kinds(kinds: Sequence[str]) -> tuple[DatasetKind, ...]:
    """Validate and deduplicate requested ``DatasetKind`` values while preserving order."""
    if not kinds:
        raise FetchError(
            f"At least one --kind is required ({', '.join(FETCHABLE_KINDS)})."
        )
    seen: list[DatasetKind] = []
    for raw in kinds:
        if raw not in FETCHABLE_KINDS:
            raise FetchError(
                f"Unsupported dataset kind '{raw}'. Choose from: {', '.join(FETCHABLE_KINDS)}."
            )
        kind: DatasetKind = raw  # type: ignore[assignment]
        if kind not in seen:
            seen.append(kind)
    return tuple(seen)


def _has_roads_extra() -> bool:
    """Return True if the optional ``osmium`` package from ``giga-spatial[roads]`` is importable."""
    try:
        mod = importlib.import_module("osmium")
    except ImportError:
        return False
    return mod is not None


def _resolve_earthdata_credentials() -> tuple[str, str]:
    """Return ``(username, password)`` for NASA Earthdata or raise ``FetchError``."""
    username = (os.environ.get("EARTHDATA_USERNAME") or global_config.EARTHDATA_USERNAME or "").strip()
    password = (os.environ.get("EARTHDATA_PASSWORD") or global_config.EARTHDATA_PASSWORD or "").strip()
    if not username or not password:
        raise FetchError(EARTHDATA_LOGIN_HINT)
    return username, password


def _load_existing_manifest(data_dir: Path) -> DataManifest:
    """Load and validate an existing ``manifest.json``, or return an empty manifest."""
    if data_dir.exists() and not data_dir.is_dir():
        raise FetchError(f"Data directory path is not a folder: {data_dir}")

    manifest_path = data_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return DataManifest(datasets=[])

    if not manifest_path.is_file():
        raise FetchError("Existing manifest.json in the data directory is not a regular file.")

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as err:
        raise FetchError(
            f"Existing manifest.json could not be read as valid JSON: {err}"
        ) from err

    try:
        return DataManifest.model_validate(parsed)
    except ValidationError as err:
        raise FetchError(
            f"Existing manifest.json failed schema validation: {err}"
        ) from err


def _find_country_boundary_entry(
    manifest: DataManifest,
    iso3: str,
    country_label: str,
) -> Optional[ManifestEntry]:
    """Find an existing boundary entry for ``iso3`` in ``manifest``, if present."""
    code = iso3.lower()
    exact_id = _boundary_dataset_id(code, 0)
    for entry in manifest.datasets:
        if entry.kind == "boundary" and entry.dataset_id == exact_id:
            return entry

    label_folded = country_label.casefold()
    for entry in manifest.datasets:
        if entry.kind != "boundary":
            continue
        entry_id_lower = entry.dataset_id.lower()
        if (
            entry.coverage_label.casefold() == label_folded
            or f"-{code}-" in entry_id_lower
            or entry_id_lower.endswith(f"-{code}")
        ):
            return entry
    return None


def _load_existing_coverage_polygon(
    data_dir: Path,
    boundary_entry: ManifestEntry,
) -> BaseGeometry:
    """Load and validate the existing WGS84 coverage polygon referenced by ``boundary_entry``."""
    store = LocalDataStore(base_path=data_dir)
    try:
        cov_rel = validate_relative_path(boundary_entry.coverage_path)
        check_confined_entry(store, cov_rel)
        cov_posix = cov_rel.as_posix()
        if not store.is_file(cov_posix):
            raise FetchError(
                f"Coverage file '{cov_posix}' for '{boundary_entry.dataset_id}' was not found."
            )
        cov_json = json.loads(str(store.read_file(cov_posix, encoding="utf-8")))
        return _extract_geojson_polygons(cov_json, boundary_entry.dataset_id)
    except McpToolError as err:
        raise FetchError(err.format_text()) from err
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(
            f"Could not read existing coverage file '{boundary_entry.coverage_path}': {err}"
        ) from err


def _collect_polygons(geom: BaseGeometry, out: list[Polygon]) -> None:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        out.append(geom)
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            _collect_polygons(part, out)


def _clean_boundary_gdf(
    gdf: gpd.GeoDataFrame,
    *,
    iso3: str,
    admin_level: int,
    country_label: str,
) -> tuple[gpd.GeoDataFrame, list[Polygon]]:
    """Normalize a boundary GeoDataFrame to valid WGS84 polygons with GeoJSON-safe columns."""
    if not isinstance(gdf, gpd.GeoDataFrame) or gdf.empty or gdf.active_geometry_name is None:
        raise FetchError(
            f"Boundary data for {iso3} ADM{admin_level} contains no geometries."
        )

    work = gdf.copy()
    if work.crs is None:
        work = work.set_crs(WGS84)
    elif pyproj.CRS.from_user_input(work.crs) != WGS84:
        work = work.to_crs(WGS84)

    valid_mask = ~(work.geometry.isna() | work.geometry.is_empty)
    work = work.loc[valid_mask].reset_index(drop=True)
    if work.empty:
        raise FetchError(
            f"Boundary data for {iso3} ADM{admin_level} contains only empty geometries."
        )

    repaired_geoms: list[BaseGeometry] = []
    all_polygons: list[Polygon] = []
    keep_rows: list[int] = []
    for idx, geom in enumerate(work.geometry):
        fixed = geom if geom.is_valid else shapely.make_valid(geom)
        row_polys: list[Polygon] = []
        _collect_polygons(fixed, row_polys)
        if not row_polys:
            continue
        merged_row = row_polys[0] if len(row_polys) == 1 else shapely.unary_union(row_polys)
        if merged_row.is_empty or merged_row.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        repaired_geoms.append(merged_row)
        all_polygons.extend(row_polys)
        keep_rows.append(idx)

    if not repaired_geoms:
        raise FetchError(
            f"Boundary data for {iso3} ADM{admin_level} contains no valid polygon geometries."
        )

    kept = work.iloc[keep_rows].reset_index(drop=True)
    boundary_ids = (
        kept["boundary_id"].fillna("").astype(str).tolist()
        if "boundary_id" in kept.columns
        else [f"{iso3}-ADM{admin_level}-{i}" for i in range(len(kept))]
    )
    names = (
        kept["name"].fillna(country_label).astype(str).tolist()
        if "name" in kept.columns
        else [country_label] * len(kept)
    )
    clean = gpd.GeoDataFrame(
        {
            "boundary_id": boundary_ids,
            "name": names,
            "country_iso": [iso3] * len(kept),
            "admin_level": [int(admin_level)] * len(kept),
        },
        geometry=repaired_geoms,
        crs="EPSG:4326",
    )
    return clean, all_polygons


def _build_coverage_polygon(polygons: Sequence[Polygon], iso3: str) -> Union[Polygon, MultiPolygon]:
    """Union polygons into a validated WGS84 coverage geometry."""
    merged = shapely.unary_union(list(polygons))
    if not merged.is_valid:
        merged = shapely.make_valid(merged)
        recollected: list[Polygon] = []
        _collect_polygons(merged, recollected)
        if not recollected:
            raise FetchError(f"Could not build a valid coverage polygon for {iso3}.")
        merged = shapely.unary_union(recollected)

    if not isinstance(merged, (Polygon, MultiPolygon)) or merged.is_empty:
        raise FetchError(f"Coverage geometry for {iso3} is not a non-empty polygon.")

    minx, miny, maxx, maxy = merged.bounds
    if not bounds_fit_wgs84(float(minx), float(miny), float(maxx), float(maxy)):
        raise FetchError(f"Coverage geometry for {iso3} falls outside WGS84 degree bounds.")

    shapely.prepare(merged)
    return merged


def _resolve_store_path(store: LocalDataStore, path: Union[str, Path]) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (store.base_path / candidate)


def _stage_boundary_level(
    gdf: gpd.GeoDataFrame,
    *,
    ctx: _FetchContext,
    admin_level: int,
) -> tuple[ManifestEntry, _StagedFile]:
    """Write one geoBoundaries GeoJSON level into staging and build its manifest entry."""
    rel_path = f"boundaries/geoboundaries_{ctx.code}_adm{admin_level}.geojson"
    staged_path = ctx.stage_dir / rel_path
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(staged_path, driver="GeoJSON")
    noun = "boundary" if admin_level == 0 else "boundaries"
    entry = ManifestEntry(
        dataset_id=_boundary_dataset_id(ctx.code, admin_level),
        kind="boundary",
        title=f"{ctx.country_label} administrative {noun} (ADM{admin_level})",
        licence=GEOBOUNDARIES_LICENCE,
        attribution=GEOBOUNDARIES_ATTRIBUTION,
        source_url=GEOBOUNDARIES_SOURCE_URL,
        path=rel_path,
        sha256=hash_path_in_store(ctx.stage_store, rel_path),
        crs="EPSG:4326",
        coverage_path=ctx.coverage_path,
        coverage_label=ctx.coverage_label,
    )
    return entry, _StagedFile(staged_path=staged_path, target_rel=rel_path)


def _fetch_boundaries(
    iso3: str,
    country_label: str,
    *,
    stage_store: LocalDataStore,
    existing_ids: set[str],
    existing_coverage_path: Optional[str] = None,
    existing_coverage_label: Optional[str] = None,
    existing_coverage_geom: Optional[BaseGeometry] = None,
) -> tuple[list[ManifestEntry], list[_StagedFile], BaseGeometry, str, str]:
    """Download missing geoBoundaries ADM0/ADM1 levels and write coverage GeoJSON if needed."""
    code = iso3.lower()
    stage_dir = stage_store.base_path
    fetch_adm0 = _boundary_dataset_id(code, 0) not in existing_ids
    fetch_adm1 = _boundary_dataset_id(code, 1) not in existing_ids

    adm0_gdf: Optional[gpd.GeoDataFrame] = None
    adm0_polys: list[Polygon] = []
    if fetch_adm0:
        try:
            adm0 = AdminBoundaries.from_geoboundaries(iso3, admin_level=0)
        except ImportError as err:
            raise FetchError(HDX_INSTALL_HINT) from err
        except FetchError:
            raise
        except Exception as err:
            raise FetchError(
                f"Failed to download geoBoundaries ADM0 for {iso3}: {err}"
            ) from err

        if adm0 is None or not adm0.entities:
            raise FetchError(
                f"Failed to download geoBoundaries ADM0 for {iso3}: no boundary features returned."
            )
        adm0_gdf, adm0_polys = _clean_boundary_gdf(
            adm0.to_geodataframe(),
            iso3=iso3,
            admin_level=0,
            country_label=country_label,
        )

    adm1_gdf: Optional[gpd.GeoDataFrame] = None
    adm1_polys: list[Polygon] = []
    if fetch_adm1:
        try:
            adm1 = AdminBoundaries.from_geoboundaries(iso3, admin_level=1)
        except ImportError as err:
            raise FetchError(HDX_INSTALL_HINT) from err
        except ValueError as err:
            if "No geoBoundaries resource" in str(err):
                adm1 = None
            else:
                raise FetchError(
                    f"Failed to download geoBoundaries ADM1 for {iso3}: {err}"
                ) from err
        except FetchError:
            raise
        except Exception as err:
            raise FetchError(
                f"Failed to download geoBoundaries ADM1 for {iso3}: {err}"
            ) from err

        if adm1 is not None:
            if not adm1.entities:
                raise FetchError(
                    f"Failed to download geoBoundaries ADM1 for {iso3}: no boundary features returned."
                )
            adm1_gdf, adm1_polys = _clean_boundary_gdf(
                adm1.to_geodataframe(),
                iso3=iso3,
                admin_level=1,
                country_label=country_label,
            )

    staged_files: list[_StagedFile] = []
    if existing_coverage_path is not None and existing_coverage_geom is not None:
        coverage_rel = existing_coverage_path
        coverage_label = existing_coverage_label or country_label
        coverage_geom = existing_coverage_geom
    else:
        coverage_geom = _build_coverage_polygon([*adm0_polys, *adm1_polys], iso3)
        coverage_rel = f"coverage/{code}.geojson"
        coverage_label = country_label
        coverage_staged = stage_dir / coverage_rel
        coverage_staged.parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame(
            {"country_iso": [iso3], "name": [country_label]},
            geometry=[coverage_geom],
            crs="EPSG:4326",
        ).to_file(coverage_staged, driver="GeoJSON")
        staged_files.append(_StagedFile(staged_path=coverage_staged, target_rel=coverage_rel))

    ctx = _FetchContext(
        iso3=iso3,
        country_label=country_label,
        coverage_path=coverage_rel,
        coverage_label=coverage_label,
        stage_store=stage_store,
    )
    entries: list[ManifestEntry] = []
    for level, level_gdf in ((0, adm0_gdf), (1, adm1_gdf)):
        if level_gdf is not None:
            entry, staged = _stage_boundary_level(level_gdf, ctx=ctx, admin_level=level)
            entries.append(entry)
            staged_files.append(staged)

    return entries, staged_files, coverage_geom, coverage_rel, coverage_label


def _fetch_population_resolution(
    ctx: _FetchContext,
    *,
    year: int,
    resolution_m: int,
) -> tuple[ManifestEntry, _StagedFile]:
    """Download one WorldPop population GeoTIFF via ``WPPopulationHandler``."""
    res_tag, res_label = _population_resolution_tag(resolution_m)
    dataset_id = _population_dataset_id(ctx.code, year, resolution_m)

    try:
        handler = WPPopulationHandler(
            release="GR2",
            project="pop",
            year=year,
            resolution=resolution_m,
            un_adjusted=False,
            constrained=True,
            data_store=ctx.stage_store,
            base_path=Path("_raw") / f"worldpop_{resolution_m}",
        )
        available = handler.ensure_data_available(ctx.iso3)
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(
            f"Failed to download WorldPop {year} ({res_label}) for {ctx.iso3}: {err}"
        ) from err

    if not available:
        raise FetchError(
            f"Failed to download WorldPop {year} ({res_label}) for {ctx.iso3}."
        )

    try:
        source_paths = handler.reader.resolve_source_paths(ctx.iso3)
    except Exception as err:
        raise FetchError(
            f"Could not resolve stored WorldPop files for {ctx.iso3}: {err}"
        ) from err

    if not source_paths:
        raise FetchError(
            f"WorldPop handler returned no raster files for {ctx.iso3} ({year}, {res_label})."
        )

    source_url = WORLDPOP_SOURCE_URL
    try:
        units = handler.config.get_relevant_data_units(ctx.iso3)
        if units and isinstance(units[0], str) and units[0].startswith(("http://", "https://")):
            source_url = units[0]
    except Exception:
        pass

    target_rel = f"population/worldpop_{ctx.code}_{year}_{res_tag}.tif"
    staged_tif = ctx.stage_dir / target_rel
    staged_tif.parent.mkdir(parents=True, exist_ok=True)

    if len(source_paths) == 1:
        src_file = _resolve_store_path(ctx.stage_store, source_paths[0])
        if not src_file.is_file():
            raise FetchError(
                f"Stored WorldPop raster for {ctx.iso3} ({res_label}) is missing."
            )
        shutil.copy2(src_file, staged_tif)
    else:
        try:
            merged = handler.reader.load_from_paths(
                source_paths, RasterReadOptions(merge_rasters=True)
            )
            processors = merged if isinstance(merged, list) else [merged]
            try:
                if len(processors) != 1:
                    raise FetchError(
                        f"Expected one merged WorldPop raster for {ctx.iso3} ({res_label}), "
                        f"got {len(processors)}."
                    )
                processors[0].save_to_file(target_rel)
            finally:
                for proc in processors:
                    proc.cleanup()
        except FetchError:
            raise
        except Exception as err:
            raise FetchError(
                f"Failed to merge WorldPop rasters for {ctx.iso3} ({res_label}): {err}"
            ) from err

    try:
        with rasterio.open(staged_tif) as src:
            if src.crs is None:
                raise FetchError(
                    f"Stored WorldPop raster '{dataset_id}' has no CRS metadata."
                )
            crs_code = crs_authority_code(src.crs)
            raw_nodata = src.nodata
            nodata = (
                float(raw_nodata)
                if raw_nodata is not None and math.isfinite(float(raw_nodata))
                else None
            )
    except McpToolError as err:
        raise FetchError(err.format_text()) from err
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(
            f"Stored WorldPop raster '{dataset_id}' could not be opened: {err}"
        ) from err

    sha256 = hash_path_in_store(ctx.stage_store, target_rel)
    entry = ManifestEntry(
        dataset_id=dataset_id,
        kind="population",
        title=f"WorldPop {ctx.country_label} {year} ({res_label})",
        licence=WORLDPOP_LICENCE,
        attribution=WORLDPOP_ATTRIBUTION,
        source_url=source_url,
        path=target_rel,
        sha256=sha256,
        crs=crs_code,
        unit="people",
        nodata=nodata,
        year=year,
        resolution_m=float(resolution_m),
        coverage_path=ctx.coverage_path,
        coverage_label=ctx.coverage_label,
    )
    return entry, _StagedFile(staged_path=staged_tif, target_rel=target_rel)


def _geoparquet_crs(geo_meta: Optional[dict[str, Any]], geometry_col: str) -> pyproj.CRS:
    if not geo_meta:
        return WGS84
    col_meta = geo_meta.get("columns", {}).get(geometry_col, {})
    raw_crs = col_meta.get("crs")
    if raw_crs is None:
        return WGS84
    if isinstance(raw_crs, dict):
        return pyproj.CRS.from_json_dict(raw_crs)
    return pyproj.CRS.from_user_input(raw_crs)


def _write_building_centroids_npz(
    source_files: Sequence[Path],
    output_path: Path,
    *,
    iso3: str,
) -> None:
    """Stream GeoParquet building files row-group by row-group into one ``.npz`` of centroids.

    Coordinates stay float64. The handler's own cache uses float32, which moves
    some buildings into a neighbouring H3 cell.
    """
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    for src_file in source_files:
        if not src_file.is_file():
            raise FetchError(f"Stored building file for {iso3} is missing.")
        try:
            parquet_file = pq.ParquetFile(src_file)
            schema = parquet_file.schema_arrow
            geo_meta = _extract_geo_metadata(parquet_file)
            geometry_col = _resolve_geometry_column(schema, geo_meta)
            src_crs = _geoparquet_crs(geo_meta, geometry_col)
            transformer = (
                pyproj.Transformer.from_crs(src_crs, WGS84, always_xy=True)
                if src_crs != WGS84
                else None
            )

            for rg_idx in range(parquet_file.num_row_groups):
                chunk_table = parquet_file.read_row_group(rg_idx, columns=[geometry_col])
                if chunk_table.num_rows == 0:
                    continue
                geoms = _decode_geometry_chunk(chunk_table, geometry_col, geo_meta)
                valid_mask = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
                if not np.any(valid_mask):
                    continue
                centroids = shapely.centroid(geoms[valid_mask])
                cx = shapely.get_x(centroids).astype(np.float64, copy=False)
                cy = shapely.get_y(centroids).astype(np.float64, copy=False)
                finite_mask = np.isfinite(cx) & np.isfinite(cy)
                if not np.any(finite_mask):
                    continue
                cx = cx[finite_mask]
                cy = cy[finite_mask]
                if transformer is not None:
                    tx, ty = transformer.transform(cx, cy)
                    cx = np.asarray(tx, dtype=np.float64)
                    cy = np.asarray(ty, dtype=np.float64)
                    tx_finite = np.isfinite(cx) & np.isfinite(cy)
                    cx = cx[tx_finite]
                    cy = cy[tx_finite]
                if cx.size > 0:
                    x_chunks.append(cx)
                    y_chunks.append(cy)
        except FetchError:
            raise
        except Exception as err:
            raise FetchError(
                f"Failed to convert building geometries to centroids for {iso3}: {err}"
            ) from err

    if not x_chunks:
        raise FetchError(f"No valid building geometries were found for {iso3}.")

    xs = np.concatenate(x_chunks)
    ys = np.concatenate(y_chunks)
    if not bounds_fit_wgs84(
        float(np.min(xs)),
        float(np.min(ys)),
        float(np.max(xs)),
        float(np.max(ys)),
    ):
        raise FetchError(f"Building centroids for {iso3} fall outside WGS84 degree bounds.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **{COORDS_KEY: np.column_stack([xs, ys])})


def _fetch_buildings(ctx: _FetchContext) -> tuple[ManifestEntry, _StagedFile]:
    """Download VIDA building footprints via ``GoogleMSBuildingsHandler`` and save centroids."""
    dataset_id = _buildings_dataset_id(ctx.code)

    try:
        handler = GoogleMSBuildingsHandler(
            data_format="geoparquet",
            partition_strategy="country",
            download_strategy="s3",
            data_store=ctx.stage_store,
            base_path=Path("_raw") / "buildings",
        )
        available = handler.ensure_data_available(ctx.iso3)
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(f"Failed to download VIDA buildings for {ctx.iso3}: {err}") from err

    if not available:
        raise FetchError(f"Failed to download VIDA buildings for {ctx.iso3}.")

    try:
        source_paths = handler.reader.resolve_source_paths(ctx.iso3)
    except Exception as err:
        raise FetchError(
            f"Could not resolve stored building files for {ctx.iso3}: {err}"
        ) from err

    if not source_paths:
        raise FetchError(f"Buildings handler returned no files for {ctx.iso3}.")

    local_sources = [_resolve_store_path(ctx.stage_store, p) for p in source_paths]
    target_rel = f"buildings/{ctx.code}_centroids{CENTROIDS_SUFFIX}"
    staged_npz = ctx.stage_dir / target_rel
    _write_building_centroids_npz(local_sources, staged_npz, iso3=ctx.iso3)

    sha256 = hash_path_in_store(ctx.stage_store, target_rel)
    entry = ManifestEntry(
        dataset_id=dataset_id,
        kind="buildings",
        title=f"VIDA {ctx.country_label} Building Centroids",
        licence=VIDA_BUILDINGS_LICENCE,
        attribution=VIDA_BUILDINGS_ATTRIBUTION,
        source_url=VIDA_BUILDINGS_SOURCE_URL,
        path=target_rel,
        sha256=sha256,
        crs="EPSG:4326",
        coverage_path=ctx.coverage_path,
        coverage_label=ctx.coverage_label,
    )
    return entry, _StagedFile(staged_path=staged_npz, target_rel=target_rel)


def _parse_year(date_str: Any) -> Optional[int]:
    if not isinstance(date_str, str):
        return None
    match = _YEAR_PREFIX_RE.match(date_str.strip())
    return int(match.group(1)) if match else None


def _fetch_roads(
    ctx: _FetchContext,
    *,
    coverage_geom: BaseGeometry,
) -> tuple[ManifestEntry, _StagedFile]:
    """Download and build an OSM road network via ``OSMRoadsHandler`` and save it."""
    dataset_id = _roads_dataset_id(ctx.code)

    # Provide the manifest coverage polygon as an explicit AdminBoundaries file so
    # countries without their own Geofabrik extract crop against geoBoundaries
    # coverage instead of falling back to GADM over the network.
    roads_boundary_rel = "_raw/roads_boundary.geojson"
    roads_boundary_path = ctx.stage_dir / roads_boundary_rel
    roads_boundary_path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            "boundary_id": [ctx.iso3],
            "name": [ctx.country_label],
            "country_iso": [ctx.iso3],
        },
        geometry=[coverage_geom],
        crs="EPSG:4326",
    ).to_file(roads_boundary_path, driver="GeoJSON")

    try:
        handler = OSMRoadsHandler(
            data_store=ctx.stage_store,
            base_path=Path("_raw") / "osm",
        )
        network = handler.load_data(
            ctx.iso3,
            ensure_available=True,
            country_geom_path=roads_boundary_rel,
            country_data_store=ctx.stage_store,
        )
    except ImportError as err:
        raise FetchError(ROADS_INSTALL_HINT) from err
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(
            f"Failed to download or build OSM road network for {ctx.iso3}: {err}"
        ) from err

    if network is None or len(network.edges) == 0:
        raise FetchError(f"OSM road network for {ctx.iso3} is empty.")

    target_rel = f"roads/{ctx.code}"
    staged_dir = ctx.stage_dir / target_rel
    staged_dir.parent.mkdir(parents=True, exist_ok=True)
    network.save(target_rel, data_store=ctx.stage_store)

    extract_meta = network.metadata.get("extract") or {}
    raw_date = extract_meta.get("date")
    extract_date = str(raw_date).strip() if isinstance(raw_date, str) and raw_date.strip() else None
    raw_url = extract_meta.get("url")
    source_url = (
        str(raw_url).strip()
        if isinstance(raw_url, str) and raw_url.strip().startswith(("http://", "https://"))
        else OSM_ROADS_SOURCE_URL
    )

    title = (
        f"OpenStreetMap {ctx.country_label} Road Network ({extract_date})"
        if extract_date
        else f"OpenStreetMap {ctx.country_label} Road Network"
    )
    attribution = (
        f"Map data (c) OpenStreetMap contributors (ODbL 1.0), extract {extract_date}"
        if extract_date
        else "Map data (c) OpenStreetMap contributors (ODbL 1.0)"
    )

    try:
        crs_code = crs_authority_code(network.crs) if network.crs is not None else "EPSG:4326"
    except McpToolError as err:
        raise FetchError(err.format_text()) from err

    sha256 = hash_path_in_store(ctx.stage_store, target_rel)
    entry = ManifestEntry(
        dataset_id=dataset_id,
        kind="roads",
        title=title,
        licence=OSM_ROADS_LICENCE,
        attribution=attribution,
        source_url=source_url,
        path=target_rel,
        sha256=sha256,
        crs=crs_code,
        year=_parse_year(extract_date),
        coverage_path=ctx.coverage_path,
        coverage_label=ctx.coverage_label,
    )
    return entry, _StagedFile(staged_path=staged_dir, target_rel=target_rel)


def _fetch_elevation(
    ctx: _FetchContext,
    *,
    coverage_geom: BaseGeometry,
    earthdata_username: str,
    earthdata_password: str,
) -> tuple[ManifestEntry, _StagedFile]:
    """Download NASA SRTMGL1 30 m tiles covering ``coverage_geom`` via ``NasaSRTMHandler``."""
    dataset_id = _elevation_dataset_id(ctx.code)

    try:
        handler = NasaSRTMHandler(
            resolution="30m",
            earthdata_username=earthdata_username,
            earthdata_password=earthdata_password,
            data_store=ctx.stage_store,
            base_path=Path("_raw") / "srtm",
        )
        available = handler.ensure_data_available(coverage_geom)
    except FetchError:
        raise
    except Exception as err:
        raise FetchError(
            f"Failed to download NASA SRTM elevation tiles for {ctx.iso3}: {err}"
        ) from err

    if not available:
        raise FetchError(
            f"Failed to download one or more NASA SRTM elevation tiles for {ctx.iso3}."
        )

    try:
        source_paths = handler.reader.resolve_source_paths(coverage_geom)
    except Exception as err:
        raise FetchError(
            f"Could not resolve stored NASA SRTM tiles for {ctx.iso3}: {err}"
        ) from err

    target_rel = f"elevation/srtm_{ctx.code}"
    staged_elev_dir = ctx.stage_dir / target_rel
    staged_elev_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src_rel in source_paths:
        src_file = _resolve_store_path(ctx.stage_store, src_rel)
        if not src_file.is_file():
            raise FetchError(
                f"Expected NASA SRTM tile '{src_file.name}' was not found after download."
            )
        shutil.copy2(src_file, staged_elev_dir / src_file.name)
        copied += 1

    if copied == 0:
        raise FetchError(f"No NASA SRTM tiles were found for {ctx.iso3}.")

    manager = SRTMManager(
        srtm_directory=target_rel,
        downloader=False,  # type: ignore[arg-type]
        data_store=ctx.stage_store,
    )
    try:
        if not manager.tile_index:
            raise FetchError(
                f"Stored elevation directory for {ctx.iso3} contains no valid SRTM .hgt.zip tiles."
            )
    finally:
        manager._temp_dir.cleanup()

    sha256 = hash_path_in_store(ctx.stage_store, target_rel)
    entry = ManifestEntry(
        dataset_id=dataset_id,
        kind="elevation",
        title=f"NASA SRTM Global 1 arc-second (30 m), {ctx.country_label}",
        licence=SRTM_LICENCE,
        attribution=SRTM_LPDAAC_ATTRIBUTION,
        source_url=SRTM_SOURCE_URL,
        path=target_rel,
        sha256=sha256,
        crs="EPSG:4326",
        unit="m",
        nodata=SRTM_NODATA,
        year=SRTM_YEAR,
        resolution_m=SRTM_RESOLUTION_M,
        coverage_path=ctx.coverage_path,
        coverage_label=ctx.coverage_label,
    )
    return entry, _StagedFile(staged_path=staged_elev_dir, target_rel=target_rel)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temp sibling file, fsync, and ``os.replace``."""
    tmp_path = path.parent / f".tmp-{path.name}-{secrets.token_hex(8)}"
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _commit_staged_updates(
    *,
    data_dir: Path,
    stage_dir: Path,
    existing_manifest: DataManifest,
    new_entries: Sequence[ManifestEntry],
    staged_files: Sequence[_StagedFile],
) -> None:
    """Install staged files and atomically replace ``manifest.json``, rolling back on failure."""
    updated_manifest = DataManifest(
        datasets=[*existing_manifest.datasets, *new_entries]
    )

    protected_paths: set[str] = set()
    for entry in existing_manifest.datasets:
        protected_paths.add(validate_relative_path(entry.path).as_posix())
        protected_paths.add(validate_relative_path(entry.coverage_path).as_posix())

    for staged in staged_files:
        rel_posix = validate_relative_path(staged.target_rel).as_posix()
        if rel_posix in protected_paths:
            raise FetchError(
                f"Refusing to overwrite '{rel_posix}', which is already referenced by manifest.json."
            )

    backup_root = stage_dir / "_rollback"
    installed: list[tuple[Path, Optional[Path]]] = []
    try:
        for idx, staged in enumerate(staged_files):
            rel = validate_relative_path(staged.target_rel)
            target = data_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)

            backup_path: Optional[Path] = None
            if os.path.lexists(target):
                backup_root.mkdir(parents=True, exist_ok=True)
                backup_path = backup_root / f"prev_{idx}_{target.name}"
                os.replace(target, backup_path)

            os.replace(staged.staged_path, target)
            installed.append((target, backup_path))

        _atomic_write_json(
            data_dir / MANIFEST_FILENAME,
            updated_manifest.model_dump(mode="json", exclude_none=True),
        )
    except BaseException:
        for target, backup_path in reversed(installed):
            _remove_path(target)
            if backup_path is not None and os.path.lexists(backup_path):
                try:
                    os.replace(backup_path, target)
                except OSError:
                    pass
        raise


def fetch_datasets(
    country: str,
    kinds: Sequence[str],
    data_dir: Union[str, Path],
) -> FetchResult:
    """Download datasets for ``country`` into ``data_dir`` and atomically update ``manifest.json``.

    Parameters
    ----------
    country
        ISO 3166-1 alpha-3 country code (for example ``"RWA"``).
    kinds
        One or more ``DatasetKind`` values to fetch.
    data_dir
        Target data bundle directory holding ``manifest.json``.

    Returns
    -------
    FetchResult
        Added manifest entries and skipped dataset IDs.
    """
    iso3, country_label = normalize_country_iso3(country)
    requested_kinds = normalize_kinds(kinds)
    resolved_dir = Path(data_dir).expanduser().resolve()
    code = iso3.lower()

    existing_manifest = _load_existing_manifest(resolved_dir)
    existing_ids = {entry.dataset_id for entry in existing_manifest.datasets}
    existing_boundary = _find_country_boundary_entry(
        existing_manifest, iso3, country_label
    )

    adm0_id = _boundary_dataset_id(code, 0)
    adm1_id = _boundary_dataset_id(code, 1)

    skipped: list[str] = []
    need_boundary_fetch = False
    needed_pop_resolutions: list[int] = []
    need_buildings = False
    need_roads = False
    need_elevation = False

    if "boundary" in requested_kinds:
        if adm0_id in existing_ids:
            skipped.append(adm0_id)
            if adm1_id in existing_ids:
                skipped.append(adm1_id)
        else:
            if adm1_id in existing_ids:
                skipped.append(adm1_id)
            need_boundary_fetch = True

    if "population" in requested_kinds:
        for res_m in WORLDPOP_RESOLUTIONS:
            pop_id = _population_dataset_id(code, DEFAULT_WORLDPOP_YEAR, res_m)
            if pop_id in existing_ids:
                skipped.append(pop_id)
            else:
                needed_pop_resolutions.append(res_m)

    if "buildings" in requested_kinds:
        bld_id = _buildings_dataset_id(code)
        if bld_id in existing_ids:
            skipped.append(bld_id)
        else:
            need_buildings = True

    if "roads" in requested_kinds:
        roads_id = _roads_dataset_id(code)
        if roads_id in existing_ids:
            skipped.append(roads_id)
        else:
            need_roads = True

    if "elevation" in requested_kinds:
        elev_id = _elevation_dataset_id(code)
        if elev_id in existing_ids:
            skipped.append(elev_id)
        else:
            need_elevation = True

    has_non_boundary_work = bool(
        needed_pop_resolutions or need_buildings or need_roads or need_elevation
    )
    if has_non_boundary_work and existing_boundary is None:
        need_boundary_fetch = True

    if not need_boundary_fetch and not has_non_boundary_work:
        return FetchResult(
            country=iso3,
            country_label=country_label,
            data_dir=resolved_dir,
            added=(),
            skipped=tuple(skipped),
        )

    # Check optional extras and credentials BEFORE creating directories or downloading anything.
    if need_roads and not _has_roads_extra():
        raise FetchError(ROADS_INSTALL_HINT)

    earthdata_creds: Optional[tuple[str, str]] = None
    if need_elevation:
        earthdata_creds = _resolve_earthdata_credentials()

    # Load existing country coverage when reusing an existing boundary entry.
    coverage_geom: Optional[BaseGeometry] = None
    coverage_path: Optional[str] = None
    coverage_label: str = country_label
    if existing_boundary is not None:
        coverage_path = existing_boundary.coverage_path
        coverage_label = existing_boundary.coverage_label
        if need_boundary_fetch or need_roads or need_elevation:
            coverage_geom = _load_existing_coverage_polygon(
                resolved_dir, existing_boundary
            )

    existed_before = resolved_dir.exists()
    try:
        resolved_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = resolved_dir / f".tmp-fetch-{secrets.token_hex(8)}"
        stage_dir.mkdir(parents=False, exist_ok=False)
    except OSError as err:
        raise FetchError(
            f"Could not create staging directory inside '{resolved_dir}': {err}"
        ) from err

    stage_store = LocalDataStore(base_path=stage_dir)
    new_entries: list[ManifestEntry] = []
    staged_files: list[_StagedFile] = []

    try:
        if need_boundary_fetch:
            b_entries, b_files, coverage_geom, coverage_path, coverage_label = _fetch_boundaries(
                iso3,
                country_label,
                stage_store=stage_store,
                existing_ids=existing_ids,
                existing_coverage_path=coverage_path,
                existing_coverage_label=coverage_label if existing_boundary is not None else None,
                existing_coverage_geom=coverage_geom,
            )
            new_entries.extend(b_entries)
            staged_files.extend(b_files)

        assert coverage_path is not None
        ctx = _FetchContext(
            iso3=iso3,
            country_label=country_label,
            coverage_path=coverage_path,
            coverage_label=coverage_label,
            stage_store=stage_store,
        )

        for res_m in needed_pop_resolutions:
            pop_entry, pop_file = _fetch_population_resolution(
                ctx,
                year=DEFAULT_WORLDPOP_YEAR,
                resolution_m=res_m,
            )
            new_entries.append(pop_entry)
            staged_files.append(pop_file)

        if need_buildings:
            bld_entry, bld_file = _fetch_buildings(ctx)
            new_entries.append(bld_entry)
            staged_files.append(bld_file)

        if need_roads:
            assert coverage_geom is not None
            roads_entry, roads_file = _fetch_roads(ctx, coverage_geom=coverage_geom)
            new_entries.append(roads_entry)
            staged_files.append(roads_file)

        if need_elevation:
            assert coverage_geom is not None
            assert earthdata_creds is not None
            elev_entry, elev_file = _fetch_elevation(
                ctx,
                coverage_geom=coverage_geom,
                earthdata_username=earthdata_creds[0],
                earthdata_password=earthdata_creds[1],
            )
            new_entries.append(elev_entry)
            staged_files.append(elev_file)

        _commit_staged_updates(
            data_dir=resolved_dir,
            stage_dir=stage_dir,
            existing_manifest=existing_manifest,
            new_entries=new_entries,
            staged_files=staged_files,
        )
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if not existed_before:
            try:
                if resolved_dir.is_dir() and not any(resolved_dir.iterdir()):
                    resolved_dir.rmdir()
            except OSError:
                pass
        raise
    else:
        shutil.rmtree(stage_dir, ignore_errors=True)

    return FetchResult(
        country=iso3,
        country_label=country_label,
        data_dir=resolved_dir,
        added=tuple(new_entries),
        skipped=tuple(skipped),
    )
