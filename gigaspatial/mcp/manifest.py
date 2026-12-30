"""Read-only data manifest loader and polygon coverage checks.

The manifest is read from ``data_dir/manifest.json`` through a confined
``LocalDataStore(base_path=data_dir)`` without writing to ``data_dir``.
Coverage checks compare against each dataset's WGS84 coverage polygon, never
its bounding box.
"""

from __future__ import annotations

import difflib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from pydantic import ValidationError
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.mcp.boundaries import (
    MAX_LISTED_BOUNDARIES,
    BoundaryIndex,
    IndexedBoundary,
    index_boundaries,
)
from gigaspatial.mcp.crs import (
    WGS84,
    bounds_fit_wgs84,
    buffer_geometries_meters,
    geodesic_area_km2,
    parse_authority_crs,
)
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import (
    CatalogEntry,
    CatalogResult,
    DataManifest,
    DatasetKind,
    DatasetUsed,
    ManifestEntry,
    ToolWarning,
)
from gigaspatial.mcp.paths import (
    check_confined_entry,
    hash_path_in_store,
    validate_relative_path,
)

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
_AREA_SLIVER_REL_TOL = 1e-9
_AREA_SLIVER_ABS_TOL = 1e-12


@dataclass(frozen=True)
class LoadedDataset:
    """Validated manifest entry paired with its prepared WGS84 coverage polygon."""

    entry: ManifestEntry
    coverage: BaseGeometry
    coverage_bbox: tuple[float, float, float, float]

    @property
    def dataset_id(self) -> str:
        return self.entry.dataset_id

    @property
    def kind(self) -> DatasetKind:
        return self.entry.kind

    @property
    def path(self) -> str:
        return self.entry.path

    @property
    def sha256(self) -> str:
        return self.entry.sha256

    @property
    def coverage_label(self) -> str:
        return self.entry.coverage_label

    def to_catalog_entry(self) -> CatalogEntry:
        """Convert to the public ``CatalogEntry`` returned by ``list_catalog``."""
        return CatalogEntry(
            dataset_id=self.entry.dataset_id,
            kind=self.entry.kind,
            title=self.entry.title,
            coverage=self.entry.coverage_label,
            coverage_bbox=self.coverage_bbox,
            year=self.entry.year,
            resolution_m=self.entry.resolution_m,
            crs=self.entry.crs,
            unit=self.entry.unit,
            nodata=self.entry.nodata,
            licence=self.entry.licence,
            attribution=self.entry.attribution,
        )

    def to_dataset_used(self) -> DatasetUsed:
        """Convert to the provenance ``DatasetUsed`` summary model."""
        return DatasetUsed(
            dataset_id=self.entry.dataset_id,
            year=self.entry.year,
            resolution_m=self.entry.resolution_m,
            attribution=self.entry.attribution,
        )


def _extract_geojson_polygons(payload: object, dataset_id: str) -> BaseGeometry:
    if not isinstance(payload, dict) or "type" not in payload:
        raise McpToolError(
            "invalid_file",
            f"Coverage file for dataset '{dataset_id}' is not valid GeoJSON",
            "Provide a WGS84 GeoJSON Polygon or MultiPolygon coverage file.",
        )

    geo_type = payload["type"]
    raw_geoms: list[dict] = []
    if geo_type == "FeatureCollection":
        features = payload.get("features")
        if not isinstance(features, list):
            raise McpToolError(
                "invalid_file",
                f"Coverage FeatureCollection for dataset '{dataset_id}' has no feature list",
                "Provide a valid GeoJSON coverage polygon.",
            )
        for feat in features:
            if isinstance(feat, dict) and isinstance(feat.get("geometry"), dict):
                raw_geoms.append(feat["geometry"])
    elif geo_type == "Feature":
        geom_obj = payload.get("geometry")
        if isinstance(geom_obj, dict):
            raw_geoms.append(geom_obj)
    else:
        raw_geoms.append(payload)

    if not raw_geoms:
        raise McpToolError(
            "invalid_file",
            f"Coverage file for dataset '{dataset_id}' contains no geometries",
            "Provide at least one Polygon or MultiPolygon in WGS84.",
        )

    polygons: list[BaseGeometry] = []
    for raw in raw_geoms:
        try:
            geom = shape(raw)
        except Exception as err:
            raise McpToolError(
                "invalid_file",
                f"Coverage geometry for dataset '{dataset_id}' could not be parsed",
                "Provide a valid WGS84 GeoJSON Polygon or MultiPolygon.",
            ) from err
        if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
            raise McpToolError(
                "invalid_file",
                f"Coverage for dataset '{dataset_id}' must be non-empty Polygon or MultiPolygon",
                "Export the dataset coverage as a WGS84 Polygon or MultiPolygon GeoJSON.",
            )
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        polygons.append(geom)

    coverage = shapely.unary_union(polygons)
    if coverage.is_empty or coverage.geom_type not in ("Polygon", "MultiPolygon"):
        raise McpToolError(
            "invalid_file",
            f"Coverage union for dataset '{dataset_id}' is not a valid polygon",
            "Check the dataset coverage GeoJSON.",
        )

    minx, miny, maxx, maxy = coverage.bounds
    if not bounds_fit_wgs84(float(minx), float(miny), float(maxx), float(maxy)):
        raise McpToolError(
            "invalid_file",
            f"Coverage polygon for dataset '{dataset_id}' is outside WGS84 degree bounds",
            "Coverage GeoJSON must be in WGS84 (EPSG:4326).",
        )

    shapely.prepare(coverage)
    return coverage


class DataManifestStore:
    """In-memory snapshot of ``manifest.json`` loaded read-only from a data directory."""

    def __init__(
        self,
        data_store: LocalDataStore,
        datasets: Sequence[LoadedDataset],
    ) -> None:
        self.data_store: LocalDataStore = data_store
        self._datasets: tuple[LoadedDataset, ...] = tuple(datasets)
        self._by_id: dict[str, LoadedDataset] = {d.dataset_id: d for d in self._datasets}
        self._boundary_indexes: dict[str, Optional[BoundaryIndex]] = {}

    @classmethod
    def from_data_dir(
        cls,
        data_dir: Union[str, Path],
        *,
        verify_checksums: bool = False,
    ) -> "DataManifestStore":
        """Load ``manifest.json`` from ``data_dir`` using a confined ``LocalDataStore``."""
        resolved = Path(data_dir).expanduser().resolve()
        data_store = LocalDataStore(base_path=resolved)
        return cls.from_data_store(data_store, verify_checksums=verify_checksums)

    @classmethod
    def from_data_store(
        cls,
        data_store: LocalDataStore,
        *,
        verify_checksums: bool = False,
    ) -> "DataManifestStore":
        """Load and validate ``manifest.json`` from an existing confined ``LocalDataStore``."""
        manifest_rel = validate_relative_path(MANIFEST_FILENAME)
        check_confined_entry(data_store, manifest_rel)
        if not data_store.is_file(MANIFEST_FILENAME):
            raise McpToolError(
                "invalid_file",
                "Manifest file 'manifest.json' was not found in the data directory",
                "Prepare a data bundle with manifest.json before starting.",
            )

        try:
            raw_text = data_store.read_file(MANIFEST_FILENAME, encoding="utf-8")
            parsed = json.loads(raw_text)
        except Exception as err:
            raise McpToolError(
                "invalid_file",
                "Could not read or parse manifest.json",
                "Check that manifest.json is valid UTF-8 JSON.",
            ) from err

        try:
            manifest = DataManifest.model_validate(parsed)
        except ValidationError as err:
            raise McpToolError(
                "invalid_file",
                "manifest.json failed schema validation",
                "Verify every dataset entry has required fields, authority CRS, and raster unit, "
                "and that buildings are an .npz file in EPSG:4326.",
            ) from err

        loaded: list[LoadedDataset] = []
        for entry in manifest.datasets:
            parse_authority_crs(entry.crs)

            data_rel = validate_relative_path(entry.path)
            check_confined_entry(data_store, data_rel)
            data_posix = data_rel.as_posix()
            if not data_store.exists(data_posix):
                raise McpToolError(
                    "invalid_file",
                    f"Data path for dataset '{entry.dataset_id}' was not found in the data directory",
                    "Ensure all files listed in manifest.json exist inside the data directory.",
                )

            cov_rel = validate_relative_path(entry.coverage_path)
            check_confined_entry(data_store, cov_rel)
            cov_posix = cov_rel.as_posix()
            if not data_store.is_file(cov_posix):
                raise McpToolError(
                    "invalid_file",
                    f"Coverage file for dataset '{entry.dataset_id}' was not found",
                    "Ensure coverage_path points to a GeoJSON file inside the data directory.",
                )

            try:
                cov_text = data_store.read_file(cov_posix, encoding="utf-8")
                cov_json = json.loads(cov_text)
            except Exception as err:
                raise McpToolError(
                    "invalid_file",
                    f"Could not read coverage GeoJSON for dataset '{entry.dataset_id}'",
                    "Verify the coverage file is valid UTF-8 GeoJSON.",
                ) from err

            coverage = _extract_geojson_polygons(cov_json, entry.dataset_id)
            minx, miny, maxx, maxy = coverage.bounds
            bbox = (float(minx), float(miny), float(maxx), float(maxy))

            if verify_checksums:
                actual = hash_path_in_store(data_store, data_posix)
                if actual != entry.sha256:
                    raise McpToolError(
                        "invalid_file",
                        f"Checksum mismatch for dataset '{entry.dataset_id}'",
                        "Re-fetch or restore the data bundle so files match manifest.json.",
                    )

            loaded.append(LoadedDataset(entry=entry, coverage=coverage, coverage_bbox=bbox))

        return cls(data_store=data_store, datasets=loaded)

    def get(self, dataset_id: str) -> LoadedDataset:
        """Look up a dataset by ``dataset_id`` or raise ``unknown_dataset``."""
        dataset = self._by_id.get(dataset_id)
        if dataset is None:
            similar = difflib.get_close_matches(dataset_id, self._by_id, n=3)
            closest = f"Closest: {', '.join(similar)}. " if similar else ""
            raise McpToolError(
                "unknown_dataset",
                "No dataset with that id is in the data manifest",
                f"{closest}Call list_catalog to see what datasets are available.",
            )
        return dataset

    def list_datasets(self, kind: Optional[DatasetKind] = None) -> list[LoadedDataset]:
        """List loaded datasets, optionally filtered by ``kind``."""
        if kind is None:
            return list(self._datasets)
        return [d for d in self._datasets if d.kind == kind]

    def to_catalog_result(self, kind: Optional[DatasetKind] = None) -> CatalogResult:
        """Build the ``CatalogResult`` payload for ``list_catalog``."""
        return CatalogResult(
            datasets=[self._catalog_entry(d) for d in self.list_datasets(kind=kind)]
        )

    def _catalog_entry(self, dataset: LoadedDataset) -> CatalogEntry:
        entry = dataset.to_catalog_entry()
        index = self.boundary_index(dataset)
        if index is None or len(index.boundaries) < 2:
            return entry
        labels = index.labels()
        return entry.model_copy(
            update={
                "boundary_names": labels[:MAX_LISTED_BOUNDARIES],
                "boundary_count": len(labels),
                "boundaries_truncated": len(labels) > MAX_LISTED_BOUNDARIES,
            }
        )

    def read_vector(self, dataset: LoadedDataset) -> gpd.GeoDataFrame:
        """Read a vector dataset from the read-only data store by explicit path, in WGS84."""
        try:
            loaded = read_dataset(
                dataset.path,
                data_store=self.data_store,
                validate_crs=False,
            )
        except McpToolError:
            raise
        except Exception as err:
            raise McpToolError(
                "invalid_file",
                f"Could not read dataset '{dataset.dataset_id}' from the data directory",
                "Verify the dataset file is readable and matches manifest.json.",
            ) from err

        if not isinstance(loaded, gpd.GeoDataFrame) or loaded.active_geometry_name is None:
            raise McpToolError(
                "invalid_file",
                f"Dataset '{dataset.dataset_id}' is not a readable vector dataset",
                "Verify the dataset file in the data directory has a geometry column.",
            )

        if loaded.crs is None:
            loaded = loaded.set_crs(dataset.entry.crs)
        if pyproj.CRS.from_user_input(loaded.crs) != WGS84:
            loaded = loaded.to_crs(WGS84)
        return loaded

    def boundary_index(
        self,
        dataset: LoadedDataset,
        gdf: Optional[gpd.GeoDataFrame] = None,
    ) -> Optional[BoundaryIndex]:
        """Return the boundaries inside ``dataset``, or None if it has no readable names.

        The file is read on first use and the index is kept, like the rest of the snapshot.
        A caller that has already read the file passes it as ``gdf``.
        """
        if dataset.kind != "boundary":
            return None
        if gdf is not None or dataset.dataset_id not in self._boundary_indexes:
            try:
                index = index_boundaries(gdf if gdf is not None else self.read_vector(dataset))
            except Exception:
                # One bad file must not stop list_catalog from listing the others.
                logger.warning("Could not index the boundaries of %r", dataset.dataset_id)
                index = None
            self._boundary_indexes[dataset.dataset_id] = index
        return self._boundary_indexes[dataset.dataset_id]

    def find_boundary_name(
        self,
        name: str,
        *,
        country_iso: Optional[str] = None,
    ) -> list[tuple[LoadedDataset, IndexedBoundary]]:
        """Find ``name`` in the boundary datasets, once per country at its lowest admin level.

        Datasets that do not state one country and one admin level are left out.
        """
        best: dict[str, tuple[int, LoadedDataset, IndexedBoundary]] = {}
        for dataset in self.list_datasets(kind="boundary"):
            index = self.boundary_index(dataset)
            if index is None or index.country_iso is None or index.admin_level is None:
                continue
            if country_iso is not None and index.country_iso != country_iso:
                continue
            matches = index.find_by_name(name)
            if not matches:
                continue
            current = best.get(index.country_iso)
            if current is None or index.admin_level < current[0]:
                best[index.country_iso] = (index.admin_level, dataset, matches[0])
        return [(dataset, match) for _, dataset, match in best.values()]

    def coverage_labels_for_kind(self, kind: DatasetKind) -> list[str]:
        """Return unique coverage labels available for ``kind`` in manifest order."""
        labels: list[str] = []
        for dataset in self._datasets:
            if dataset.kind == kind and dataset.coverage_label not in labels:
                labels.append(dataset.coverage_label)
        return labels

    def verify_entry_checksum(self, dataset_id: str) -> bool:
        """Verify that a manifest entry's stored data matches its declared SHA-256."""
        dataset = self.get(dataset_id)
        actual = hash_path_in_store(self.data_store, dataset.path)
        return actual == dataset.sha256

    def select_covering_dataset(
        self,
        kind: DatasetKind,
        area_geom: BaseGeometry,
        *,
        target_resolution_m: Optional[float] = None,
    ) -> LoadedDataset:
        """Select the manifest dataset of ``kind`` covering ``area_geom`` before computing."""
        candidates = self.list_datasets(kind=kind)
        if not candidates:
            raise McpToolError(
                "unknown_dataset",
                f"No {kind} dataset is available in the data manifest",
                "Call list_catalog to see what datasets are available.",
            )

        covering = [
            (idx, ds) for idx, ds in enumerate(candidates) if _area_is_covered(area_geom, ds)
        ]
        if not covering:
            labels = self.coverage_labels_for_kind(kind)
            shares = [_share_outside(area_geom, ds) for ds in candidates]
            if len(labels) == 1 or min(shares) < 1.0:
                closest = candidates[shares.index(min(shares))]
                check_area_coverage(area_geom, closest, available_labels=labels)
            raise McpToolError(
                "out_of_coverage",
                f"The area is outside available {kind} coverage ({', '.join(labels)})",
                "Call list_catalog to see what is available.",
            )

        if target_resolution_m is not None:
            return min(
                covering,
                key=lambda item: (
                    0 if item[1].entry.resolution_m is not None else 1,
                    abs((item[1].entry.resolution_m or 0.0) - target_resolution_m),
                    -(item[1].entry.year or 0),
                    item[0],
                ),
            )[1]

        return min(
            covering,
            key=lambda item: (-(item[1].entry.year or 0), item[0]),
        )[1]

    def select_covering_dataset_for_points(
        self,
        kind: DatasetKind,
        points: Union[gpd.GeoDataFrame, Sequence[Optional[BaseGeometry]]],
        *,
        prefer_finest: bool = False,
        point_label: str = "point",
    ) -> LoadedDataset:
        """Select the manifest dataset of ``kind`` covering every non-null point."""
        candidates = self.list_datasets(kind=kind)
        if not candidates:
            raise McpToolError(
                "unknown_dataset",
                f"No {kind} dataset is available in the data manifest",
                "Call list_catalog to see what datasets are available.",
            )

        geoms, _ = _extract_wgs84_points(points)
        if geoms.size == 0:
            raise McpToolError(
                "invalid_argument",
                f"No valid {point_label} geometries were provided for coverage checking",
                "Provide at least one row with valid coordinates.",
            )

        covering: list[tuple[int, LoadedDataset]] = []
        outside_counts: list[tuple[int, int, LoadedDataset]] = []
        any_covered = np.zeros(geoms.size, dtype=bool)
        for idx, ds in enumerate(candidates):
            covered = shapely.covers(ds.coverage, geoms)
            any_covered |= covered
            outside = int(np.count_nonzero(~covered))
            if outside == 0:
                covering.append((idx, ds))
            else:
                outside_counts.append((outside, idx, ds))

        if not covering:
            labels = self.coverage_labels_for_kind(kind)
            if len(labels) == 1:
                _, _, best_ds = min(outside_counts, key=lambda item: (item[0], item[1]))
                check_points_coverage(
                    points,
                    best_ds,
                    available_labels=labels,
                    point_label=point_label,
                )

            outside_all = int(np.count_nonzero(~any_covered))
            if outside_all > 0:
                subject = (
                    f"1 {point_label} is"
                    if outside_all == 1
                    else f"{outside_all} {point_label}s are"
                )
                raise McpToolError(
                    "out_of_coverage",
                    f"{subject} outside available {kind} coverage ({', '.join(labels)})",
                    "Call list_catalog to see what is available.",
                )

            min_outside, _, _ = min(outside_counts, key=lambda item: (item[0], item[1]))
            subject = (
                f"1 {point_label} lies"
                if min_outside == 1
                else f"{min_outside} {point_label}s lie"
            )
            raise McpToolError(
                "out_of_coverage",
                f"{subject} outside any single {kind} dataset ({', '.join(labels)})",
                "Split the points by coverage area or call list_catalog to see what is available.",
            )

        if prefer_finest:
            return min(
                covering,
                key=lambda item: (
                    0 if item[1].entry.resolution_m is not None else 1,
                    item[1].entry.resolution_m
                    if item[1].entry.resolution_m is not None
                    else float("inf"),
                    -(item[1].entry.year or 0),
                    item[0],
                ),
            )[1]

        return min(
            covering,
            key=lambda item: (-(item[1].entry.year or 0), item[0]),
        )[1]


def _format_coverage_phrase(
    dataset: LoadedDataset,
    available_labels: Optional[Sequence[str]] = None,
) -> str:
    unique_labels = (
        list(dict.fromkeys(available_labels))
        if available_labels is not None
        else [dataset.coverage_label]
    )
    if unique_labels == [dataset.coverage_label]:
        return (
            f"outside {dataset.coverage_label}, the only place with "
            f"{dataset.kind} data here"
        )
    return f"outside {dataset.coverage_label} coverage for {dataset.kind} data"


def _area_is_covered(
    area_geom: BaseGeometry,
    dataset: LoadedDataset,
) -> bool:
    """Return True if a non-empty WGS84 area geometry lies within ``dataset.coverage``."""
    if area_geom is None or area_geom.is_empty:
        return False

    if shapely.covers(dataset.coverage, area_geom):
        return True

    outside = area_geom.difference(dataset.coverage)
    if outside.is_empty:
        return True
    return bool(
        area_geom.area > 0
        and outside.area / area_geom.area <= _AREA_SLIVER_REL_TOL
        and outside.area <= _AREA_SLIVER_ABS_TOL
    )


def _share_outside(area_geom: BaseGeometry, dataset: LoadedDataset) -> float:
    """Return the share of the area outside ``dataset.coverage``, and 1.0 without any overlap."""
    total_km2 = geodesic_area_km2(area_geom)
    if total_km2 == 0 or geodesic_area_km2(area_geom.intersection(dataset.coverage)) == 0:
        return 1.0
    return geodesic_area_km2(area_geom.difference(dataset.coverage)) / total_km2


def _format_share(share: float) -> str:
    percent = share * 100.0
    if percent < 1.0:
        return "Less than 1%"
    if percent > 99.0:
        return "More than 99%"
    return f"{percent:.0f}%"


def check_area_coverage(
    area_geom: BaseGeometry,
    dataset: LoadedDataset,
    *,
    available_labels: Optional[Sequence[str]] = None,
) -> None:
    """Verify a WGS84 area geometry lies within ``dataset.coverage`` (polygon check)."""
    if area_geom is None or area_geom.is_empty:
        raise McpToolError(
            "invalid_argument",
            "Requested area geometry is empty",
            "Provide a non-empty boundary dataset or zones artifact.",
        )

    if _area_is_covered(area_geom, dataset):
        return

    phrase = _format_coverage_phrase(dataset, available_labels)
    share = _share_outside(area_geom, dataset)
    if share < 1.0:
        raise McpToolError(
            "out_of_coverage",
            f"{_format_share(share)} of the area is {phrase}",
            "The tool does not count part of an area. Use an area fully inside "
            f"{dataset.coverage_label}, or call list_catalog to see what is available.",
        )
    raise McpToolError(
        "out_of_coverage",
        f"The area is {phrase}",
        "Call list_catalog to see what is available.",
    )


def _extract_wgs84_points(
    points: Union[gpd.GeoDataFrame, Sequence[Optional[BaseGeometry]]],
) -> tuple[np.ndarray, Optional[gpd.GeoDataFrame]]:
    """Return non-null WGS84 point geometries array and optional filtered WGS84 GeoDataFrame."""
    if isinstance(points, gpd.GeoDataFrame):
        if points.crs is None:
            raise McpToolError(
                "crs_missing",
                "Points do not declare a CRS for coverage checking",
                "Normalize the points dataset to EPSG:4326 first.",
            )
        valid_mask = ~(points.geometry.isna() | points.geometry.is_empty)
        valid_gdf = points.loc[valid_mask]
        if valid_gdf.empty:
            return np.array([], dtype=object), valid_gdf
        if pyproj.CRS.from_user_input(valid_gdf.crs) != WGS84:
            valid_gdf = valid_gdf.to_crs(WGS84)
        return valid_gdf.geometry.to_numpy(), valid_gdf

    valid_list = [g for g in points if g is not None and not g.is_empty]
    return np.array(valid_list, dtype=object), None


def check_points_coverage(
    points: Union[gpd.GeoDataFrame, Sequence[Optional[BaseGeometry]]],
    dataset: LoadedDataset,
    *,
    available_labels: Optional[Sequence[str]] = None,
    point_label: str = "point",
) -> None:
    """Verify every non-null point lies inside ``dataset.coverage`` (polygon check).

    On failure, raises ``out_of_coverage`` with only the count of outside
    points — never which rows, identifiers, or coordinates failed.
    """
    geoms, _ = _extract_wgs84_points(points)
    if geoms.size == 0:
        return

    covered = shapely.covers(dataset.coverage, geoms)
    outside_count = int(np.count_nonzero(~covered))
    if outside_count == 0:
        return

    phrase = _format_coverage_phrase(dataset, available_labels)
    subject = (
        f"1 {point_label} is"
        if outside_count == 1
        else f"{outside_count} {point_label}s are"
    )
    raise McpToolError(
        "out_of_coverage",
        f"{subject} {phrase}",
        "Call list_catalog to see what is available.",
    )


def check_buffer_coverage(
    points_gdf: gpd.GeoDataFrame,
    radius_m: float,
    dataset: LoadedDataset,
) -> Optional[ToolWarning]:
    """Return a ``buffer_crosses_coverage`` warning if any point buffer leaves coverage."""
    _, valid_wgs84 = _extract_wgs84_points(points_gdf)
    if valid_wgs84 is None or valid_wgs84.empty:
        return None

    buffered = buffer_geometries_meters(valid_wgs84, radius_m)
    covered = shapely.covers(dataset.coverage, buffered.geometry.to_numpy())
    crossing_count = int(np.count_nonzero(~covered))
    if crossing_count == 0:
        return None

    noun = "point buffer extends" if crossing_count == 1 else "point buffers extend"
    return ToolWarning(
        code="buffer_crosses_coverage",
        message=(
            f"{crossing_count} {noun} beyond {dataset.coverage_label} coverage; "
            "values reflect only the covered portion."
        ),
    )
