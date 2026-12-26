"""
Engine for large-scale building data processing.
Provides partitioned processing for Google and Microsoft building datasets,
supporting zonal counts and nearest-building searches for POIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Literal, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS

from gigaspatial.config import config
from gigaspatial.processing.geo import buffer_geodataframe
from gigaspatial.processing.geodesy import GreatCircleIndex

LOGGER = config.get_logger("GoogleMSBuildingsEngine")
_BUILDINGS_CRS = CRS.from_epsg(4326)


@dataclass(frozen=True)
class BuildingCountsResult:
    """Result of counting buildings per zone."""

    counts: pd.Series


@dataclass(frozen=True)
class NearestBuildingsResult:
    """Result of nearest-building search for POIs."""

    distances_m: pd.Series


class GoogleMSBuildingsEngine:
    """
    Shared building-processing engine used by multiple view generators.

    This module intentionally contains the "heavy" logic (partitioning, job creation,
    per-tile scans, and accumulation) so generator classes can remain focused on
    view orchestration and UX.
    """

    # -----------------------------
    # Shared S2 job creation
    # -----------------------------
    @staticmethod
    def _align_to_buildings_crs(
        gdf: gpd.GeoDataFrame,
        *,
        name: str,
    ) -> gpd.GeoDataFrame:
        """Validate that ``gdf`` has a CRS and return it in EPSG:4326 without mutating ``gdf``."""
        if gdf.crs is None:
            raise ValueError(
                f"{name} must have a defined CRS; assign a CRS before calling GoogleMSBuildingsEngine."
            )
        if CRS.from_user_input(gdf.crs).equals(_BUILDINGS_CRS):
            return gdf
        return gdf.to_crs(_BUILDINGS_CRS)

    @staticmethod
    def _s2_grid_gdf_from_building_files(
        building_files: Sequence[Path],
    ) -> gpd.GeoDataFrame:
        """
        Build an S2 grid GeoDataFrame with a `filepath` column from S2-tile filenames.
        """
        from gigaspatial.grid.s2 import S2Cells

        cells = {int(p.stem): p for p in building_files}
        s2_grid = S2Cells.from_cells(cells.keys())
        grid_gdf = s2_grid.to_geodataframe()
        grid_gdf["filepath"] = grid_gdf.cell_id.map(cells)
        return grid_gdf

    @classmethod
    def create_partitioned_jobs_for_zones(
        cls,
        zones_gdf: gpd.GeoDataFrame,
        building_files: Sequence[Path],
        *,
        predicate: Literal["intersects"] = "intersects",
    ) -> List[Tuple[Path, np.ndarray]]:
        """
        Create job list for partitioned building data by finding intersecting S2 cells.

        Args:
            zones_gdf: GeoDataFrame of administrative or grid zones.
            building_files: Sequence of building file paths.
            predicate: Spatial predicate for matching.

        Returns:
            List of (filepath, zone_id_array) tuples.
        """
        zones_aligned = cls._align_to_buildings_crs(zones_gdf, name="zones_gdf")
        grid_gdf = cls._s2_grid_gdf_from_building_files(building_files)

        zone_to_cell_map = gpd.sjoin(
            zones_aligned,
            grid_gdf,
            how="inner",
            predicate=predicate,
        )

        if len(zone_to_cell_map) == 0:
            return []

        jobs: List[Tuple[Path, np.ndarray]] = []
        for filepath, group in zone_to_cell_map.groupby("filepath"):
            jobs.append((filepath, group.zone_id.values))
        return jobs

    @classmethod
    def create_partitioned_jobs_for_pois(
        cls,
        pois_gdf: gpd.GeoDataFrame,
        building_files: Sequence[Path],
        *,
        search_radius_m: float,
        predicate: Literal["intersects"] = "intersects",
    ) -> List[Tuple[Path, np.ndarray]]:
        """
        Create job list for partitioned building data by buffering POIs.

        Args:
            pois_gdf: GeoDataFrame of Points of Interest.
            building_files: Sequence of building file paths.
            search_radius_m: Buffer radius in meters.
            predicate: Spatial predicate for matching.

        Returns:
            List of (filepath, poi_id_array) tuples.
        """
        pois_aligned = cls._align_to_buildings_crs(pois_gdf, name="pois_gdf")
        grid_gdf = cls._s2_grid_gdf_from_building_files(building_files)

        buffered_pois = buffer_geodataframe(
            pois_aligned,
            buffer_distance_meters=search_radius_m,
        )

        poi_to_cell_map = gpd.sjoin(
            buffered_pois,
            grid_gdf,
            how="inner",
            predicate=predicate,
        )

        if len(poi_to_cell_map) == 0:
            return []

        jobs: List[Tuple[Path, np.ndarray]] = []
        for filepath, group in poi_to_cell_map.groupby("filepath"):
            jobs.append((filepath, group.poi_id.values))
        return jobs

    @staticmethod
    def _load_building_centroids(handler, filepath: Path, logger) -> np.ndarray:
        """Load centroid coordinates for ``filepath`` or raise with file context."""
        try:
            centroid_data = handler.load_centroids(filepath)
            return centroid_data.get("coords", np.empty((0, 2), dtype=np.float32))
        except Exception as exc:
            logger.error(f"Failed to load building centroids from {filepath}: {exc}")
            raise RuntimeError(
                f"Failed to load building centroids from {filepath}: {exc}"
            ) from exc

    # -----------------------------
    # Zonal: count buildings
    # -----------------------------
    @classmethod
    def count_buildings_in_zones(
        cls,
        *,
        handler,
        building_files: Sequence[Path],
        zones_gdf: gpd.GeoDataFrame,
        logger=None,
    ) -> BuildingCountsResult:
        """
        Count buildings intersecting each zone using high-performance centroid caching.

        Args:
            handler: The building data handler.
            building_files: Sequence of building file paths.
            zones_gdf: GeoDataFrame with 'zone_id' and 'geometry'.
            logger: Optional logger.

        Returns:
            BuildingCountsResult containing the per-zone counts.

        Raises:
            ValueError: If ``zones_gdf`` does not have a defined CRS.
            RuntimeError: If loading or decoding building centroids fails for any file.
        """
        from shapely.strtree import STRtree

        logger = logger or LOGGER
        zones_aligned = cls._align_to_buildings_crs(zones_gdf, name="zones_gdf")

        global_counts = pd.Series(0, index=zones_aligned.zone_id, dtype=int)

        def _iter_jobs() -> Iterable[Tuple[Path, np.ndarray, bool]]:
            if len(building_files) == 1:
                yield (building_files[0], zones_aligned.zone_id.values, True)
                return
            jobs = cls.create_partitioned_jobs_for_zones(zones_aligned, building_files)
            for fp, zone_ids in jobs:
                yield (fp, zone_ids, False)

        jobs_list = list(_iter_jobs())
        if len(building_files) > 1 and len(jobs_list) == 0:
            return BuildingCountsResult(counts=global_counts)

        logger.info(f"Processing {len(jobs_list)} building file(s)...")

        for filepath, zone_ids, is_single_file in jobs_list:
            # Load lightweight numpy centroids instead of heavy parquet files
            b_coords = cls._load_building_centroids(handler, filepath, logger)

            if len(b_coords) == 0:
                logger.debug(f"No buildings in {filepath.name}")
                continue

            subset_zones = zones_aligned.loc[
                zones_aligned.zone_id.isin(zone_ids)
            ].copy()
            subset_zones = subset_zones.reset_index(drop=True)

            # Instantly vectorize 2D numpy array into Shapely C-struct points
            points = shapely.points(b_coords[:, 0], b_coords[:, 1])
            tree = STRtree(points)

            zone_idxs, _ = tree.query(subset_zones.geometry, predicate="intersects")
            building_counts = np.bincount(zone_idxs, minlength=len(subset_zones))

            zone_id_array = subset_zones.zone_id.values
            if is_single_file:
                global_counts.loc[zone_id_array] = building_counts
            else:
                global_counts.loc[zone_id_array] += building_counts

            updated_zones = int((building_counts > 0).sum())
            logger.info(
                f"Processed {filepath.name} - {updated_zones}/{len(subset_zones)} zones have buildings"
            )

        return BuildingCountsResult(counts=global_counts)

    # -----------------------------
    # POI: nearest building distance
    # -----------------------------
    @classmethod
    def nearest_buildings_to_pois(
        cls,
        *,
        handler,
        building_files: Sequence[Path],
        pois_gdf: gpd.GeoDataFrame,
        search_radius_m: float,
        logger=None,
    ) -> NearestBuildingsResult:
        """
        Find the great-circle distance in meters from each POI to its nearest building.

        Args:
            handler: The building data handler.
            building_files: Sequence of building file paths.
            pois_gdf: GeoDataFrame with 'poi_id' and 'geometry'.
            search_radius_m: Search distance for partitioned optimization.
            logger: Optional logger.

        Returns:
            NearestBuildingsResult containing distances in meters.

        Raises:
            ValueError: If ``pois_gdf`` does not have a defined CRS, or if a POI
                or a building centroid has a non-finite latitude or longitude.
            RuntimeError: If loading or decoding building centroids fails for any file.
        """
        logger = logger or LOGGER
        pois_aligned = cls._align_to_buildings_crs(pois_gdf, name="pois_gdf")

        global_min_dists = pd.Series(np.inf, index=pois_aligned.poi_id, dtype=float)

        if len(building_files) == 1:
            jobs: List[Tuple[Path, np.ndarray, bool]] = [
                (building_files[0], pois_aligned.poi_id.values, True)
            ]
        else:
            jobs_list = cls.create_partitioned_jobs_for_pois(
                pois_aligned,
                building_files,
                search_radius_m=search_radius_m,
            )
            jobs = [(fp, poi_ids, False) for fp, poi_ids in jobs_list]

        if len(building_files) > 1 and len(jobs) == 0:
            return NearestBuildingsResult(distances_m=global_min_dists)

        logger.info(f"Processing {len(jobs)} building file(s)...")

        for filepath, poi_ids, is_single_file in jobs:
            # Load lightweight numpy centroids
            b_coords = cls._load_building_centroids(handler, filepath, logger)

            if len(b_coords) == 0:
                logger.debug(f"No buildings in {filepath.name}")
                continue

            subset_pois = pois_aligned.loc[pois_aligned.poi_id.isin(poi_ids)]
            if len(subset_pois) == 0:
                continue

            index = GreatCircleIndex(b_coords[:, 1], b_coords[:, 0])
            distances_meters, _ = index.query(
                subset_pois.geometry.y.values, subset_pois.geometry.x.values
            )

            poi_id_array = subset_pois.poi_id.values
            if is_single_file:
                global_min_dists.loc[poi_id_array] = distances_meters
            else:
                current_bests = global_min_dists.loc[poi_id_array].values
                improvement_mask = distances_meters < current_bests
                if improvement_mask.any():
                    improved_poi_ids = poi_id_array[improvement_mask]
                    improved_dists = distances_meters[improvement_mask]
                    global_min_dists.loc[improved_poi_ids] = improved_dists

            logger.info(
                f"Processed {filepath.name} - updated {len(poi_id_array)} POIs"
            )

        return NearestBuildingsResult(distances_m=global_min_dists)
