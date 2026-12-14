import re
from pathlib import Path
from typing import Tuple, List, Optional, Union
from functools import lru_cache
import numpy as np
import pandas as pd
import tempfile
import threading

from gigaspatial.processing.elevation.srtm_parser import SRTMParser
from gigaspatial.handlers.nasa.srtm import NasaSRTMDownloader, NasaSRTMConfig
from gigaspatial.handlers.base import DownloadOptions
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.config import config


class SRTMManager:
    """
    Manager for accessing elevation data across multiple SRTM .hgt.zip files.

    Implements lazy loading with LRU caching for efficient memory usage.
    Automatically handles multiple tiles for elevation profiles.

    WARNING: The LRU cache and Tier-2 temporary disk cache are bound to this instance. 
    To benefit from caching and avoid redundant network downloads, you MUST reuse 
    a single instance of SRTMManager (or LOSAnalyzer) across multiple queries/loops. 
    Do not instantiate this class repeatedly inside a loop.
    """

    def __init__(
        self,
        srtm_directory: Union[str, Path] = config.get_path("nasa_srtm", "bronze"),
        downloader: NasaSRTMDownloader = None,
        cache_size: int = 10,
        data_store: Optional[DataStore] = None,
    ):
        """
        Initialize the SRTM Manager.

        Parameters
        ----------
        srtm_directory : str or Path
            Directory containing .hgt.zip files
        downloader : optional
            Downloader instance for auto-downloading missing tiles
        cache_size : int, default=10
            Maximum number of SRTM tiles to keep in memory (LRU cache)
        data_store : DataStore, optional
            Data store for reading files. Priority: provided data_store >
            downloader.data_store > LocalDataStore()
        """
        self.srtm_directory = Path(srtm_directory)

        # Set data_store: use provided, otherwise downloader's, otherwise LocalDataStore
        if data_store is not None:
            self.data_store = data_store
        elif downloader is not None and hasattr(downloader, "data_store"):
            self.data_store = downloader.data_store
        else:
            self.data_store = LocalDataStore()

        if downloader is not None:
            self.downloader = downloader
        else:
            self.downloader = NasaSRTMDownloader(
                config=NasaSRTMConfig(base_path=self.srtm_directory),
                data_store=self.data_store,
            )

        # Concurrency locks
        self._global_lock = threading.Lock()
        self._tile_locks = {}

        # Tier-2 local disk cache bound to the lifecycle of this instance
        self._temp_dir = tempfile.TemporaryDirectory(prefix="srtm_cache_")

        # Build index of available tiles
        self.tile_index = self._build_tile_index()

        # Set up LRU cache for lazy loading
        self._get_parser_cached = lru_cache(maxsize=cache_size)(self._load_parser)

    def _build_tile_index(self) -> dict:
        """
        Build an index of available SRTM tiles in the directory.

        Returns
        -------
        dict
            Mapping of (lat, lon) tuple to file path
        """
        tile_index = {}

        # Pattern to match SRTM filenames: N00E000 or S00W000
        pattern = re.compile(r"^([NS])(\d{2})([EW])(\d{3})")

        # List files using DataStore
        file_list = self.data_store.list_files(str(self.srtm_directory))

        for file_path_str in file_list:
            if file_path_str.endswith(".hgt.zip"):
                # Extract just the filename for pattern matching
                file_name = Path(file_path_str).name
                file_stem = Path(file_name).stem

                match = pattern.match(file_stem)

                if match:
                    lat_dir, lat_val, lon_dir, lon_val = match.groups()

                    lat = int(lat_val) if lat_dir == "N" else -int(lat_val)
                    lon = int(lon_val) if lon_dir == "E" else -int(lon_val)

                    # Use the path as returned by DataStore (will be used for reading)
                    tile_index[(lat, lon)] = file_path_str

        return tile_index

    def _get_tile_coordinates(
        self, latitude: float, longitude: float
    ) -> Tuple[int, int]:
        """
        Get the tile coordinates (southwest corner) for a given lat/lon.

        Parameters
        ----------
        latitude : float
            Latitude in decimal degrees
        longitude : float
            Longitude in decimal degrees

        Returns
        -------
        tuple of (lat_tile, lon_tile)
            Southwest corner coordinates of the tile
        """
        # SRTM tiles are 1x1 degree, named by their southwest corner
        lat_tile = int(np.floor(latitude))
        lon_tile = int(np.floor(longitude))

        return lat_tile, lon_tile

    def _load_parser(self, lat_tile: int, lon_tile: int):
        """
        Load a SRTMParser for a specific tile (used with LRU cache).

        Parameters
        ----------
        lat_tile : int
            Tile latitude (southwest corner)
        lon_tile : int
            Tile longitude (southwest corner)

        Returns
        -------
        SRTMParser
            Parser instance for the tile
        """
        tile_key = (lat_tile, lon_tile)

        # 1. Ensure a lock exists for this specific tile
        with self._global_lock:
            if tile_key not in self._tile_locks:
                self._tile_locks[tile_key] = threading.Lock()

        # 2. Acquire the tile-specific lock to prevent thundering herd
        with self._tile_locks[tile_key]:
            # Double-check index inside lock
            if tile_key not in self.tile_index:
                if self.downloader:
                    # Auto-download missing tile
                    from shapely.geometry import box

                    # Create tile_info following the pattern from NasaSRTMConfig
                    tile_id = self.downloader.config._tile_name(lat_tile, lon_tile)
                    tile_url = self.downloader.config.get_tile_url(tile_id)

                    tile_info = {
                        "tile_id": tile_id,
                        "geometry": box(lon_tile, lat_tile, lon_tile + 1, lat_tile + 1),
                        "tile_url": tile_url,
                        "tile_uri": tile_url,
                    }

                    # Use download_data_unit for direct download
                    options = (
                        self.downloader.options_type(show_progress=False)
                        if hasattr(self.downloader, "options_type")
                        else DownloadOptions(show_progress=False)
                    )
                    self.downloader.download_data_unit(tile_info, options=options)

                    # Rebuild index to find new tile
                    self.tile_index = self._build_tile_index()

                    # Check if tile is now available
                    if tile_key not in self.tile_index:
                        raise FileNotFoundError(
                            f"SRTM tile for ({lat_tile}, {lon_tile}) could not be downloaded to {self.srtm_directory}"
                        )
                else:
                    raise FileNotFoundError(
                        f"SRTM tile for ({lat_tile}, {lon_tile}) not found in {self.srtm_directory}"
                    )

            return SRTMParser(
                self.tile_index[tile_key], 
                data_store=self.data_store,
                local_cache_dir=Path(self._temp_dir.name)
            )

    def get_elevation(self, latitude: float, longitude: float) -> float:
        """
        Get interpolated elevation for a specific coordinate.

        Automatically finds and loads the correct SRTM tile.

        Parameters
        ----------
        latitude : float
            Latitude in decimal degrees (-90 to 90)
        longitude : float
            Longitude in decimal degrees (-180 to 180)

        Returns
        -------
        float
            Interpolated elevation in meters

        Raises
        ------
        FileNotFoundError
            If the required SRTM tile is not available
        """
        # Get tile coordinates
        lat_tile, lon_tile = self._get_tile_coordinates(latitude, longitude)

        # Load parser (cached)
        parser = self._get_parser_cached(lat_tile, lon_tile)

        # Get elevation
        return parser.get_elevation(latitude, longitude)

    def get_elevation_batch(self, coordinates: np.ndarray) -> np.ndarray:
        """
        Get elevations for multiple coordinates efficiently.

        Groups coordinates by tile to minimize parser loads.

        Parameters
        ----------
        coordinates : np.ndarray of shape (n, 2)
            Array of (latitude, longitude) pairs

        Returns
        -------
        np.ndarray of shape (n,)
            Elevations in meters

        Raises
        ------
        FileNotFoundError
            If any required SRTM tile is not available
        """
        elevations = np.zeros(len(coordinates))

        # Group coordinates by tile
        tile_groups = {}
        for i, (lat, lon) in enumerate(coordinates):
            tile_key = self._get_tile_coordinates(lat, lon)
            if tile_key not in tile_groups:
                tile_groups[tile_key] = []
            tile_groups[tile_key].append((i, lat, lon))

        # Process each tile group
        for tile_key, coords_list in tile_groups.items():
            parser = self._get_parser_cached(*tile_key)

            # Extract coordinates for this tile
            indices = [c[0] for c in coords_list]
            tile_coords = np.array([[c[1], c[2]] for c in coords_list])

            # Get elevations
            tile_elevations = parser.get_elevation_batch(tile_coords)

            # Store results
            elevations[indices] = tile_elevations

        return elevations

    def get_elevation_profile(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        num_points: Optional[int] = None,
        *,
        spacing_m: Optional[float] = None,
        interpolate_voids: bool = False,
        max_void_gap: int = 10,
    ) -> pd.DataFrame:
        """
        Get an SRTM surface-model elevation profile between two points.

        Samples points linearly in latitude and longitude across one or more
        SRTM tiles. SRTM is a C-band radar digital surface model (not
        bare-earth terrain), and the returned ``elevation`` values are raw
        sampled heights in meters.

        Parameters
        ----------
        start_lat : float
            Starting latitude in decimal degrees.
        start_lon : float
            Starting longitude in decimal degrees.
        end_lat : float
            Ending latitude in decimal degrees.
        end_lon : float
            Ending longitude in decimal degrees.
        num_points : int, optional
            Number of sample points along the path (integer >= 2). Defaults to
            ``100`` when neither ``num_points`` nor ``spacing_m`` is given.
            Mutually exclusive with ``spacing_m``.
        spacing_m : float, optional
            Target sample spacing along the path in meters (> 0). Computes
            ``max(5, round(distance_km * 1000 / spacing_m) + 1)`` samples.
            Mutually exclusive with ``num_points``.
        interpolate_voids : bool, default=False
            When ``True``, linearly fill isolated NaN SRTM void runs up to
            ``max_void_gap`` contiguous samples. Raises ``ValueError`` if all
            samples are NaN or any contiguous void run exceeds ``max_void_gap``.
        max_void_gap : int, default=10
            Maximum contiguous NaN void run length (in samples) permitted when
            ``interpolate_voids=True``.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: distance_km, latitude, longitude, elevation.

        Raises
        ------
        ValueError
            If both ``num_points`` and ``spacing_m`` are provided, if any
            sampling parameter is invalid, or if ``interpolate_voids=True``
            encounters an all-NaN profile or a contiguous void run longer than
            ``max_void_gap``.
        FileNotFoundError
            If any required SRTM tile along the path is not available.
        """
        if num_points is not None and spacing_m is not None:
            raise ValueError(
                "Cannot specify both 'num_points' and 'spacing_m'."
            )
        if not isinstance(interpolate_voids, bool):
            raise ValueError(
                f"interpolate_voids must be a bool, got {type(interpolate_voids).__name__}."
            )
        if isinstance(max_void_gap, (bool, np.bool_)) or not isinstance(
            max_void_gap, (int, np.integer)
        ) or int(max_void_gap) < 0:
            raise ValueError(
                f"max_void_gap must be an integer >= 0, got {max_void_gap!r}."
            )
        resolved_max_void_gap = int(max_void_gap)

        if spacing_m is not None:
            if isinstance(spacing_m, (bool, np.bool_)):
                raise ValueError(
                    f"spacing_m must be a finite positive number, got {spacing_m!r}."
                )
            try:
                spacing_val = float(spacing_m)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"spacing_m must be a finite positive number, got {spacing_m!r}."
                ) from exc
            if not np.isfinite(spacing_val) or spacing_val <= 0.0:
                raise ValueError(
                    f"spacing_m must be a finite positive number, got {spacing_m!r}."
                )
            total_distance_km = self._haversine_distance_km(
                start_lat, start_lon, end_lat, end_lon
            )
            resolved_num_points = max(
                5, int(round(total_distance_km * 1000.0 / spacing_val)) + 1
            )
        elif num_points is not None:
            if isinstance(num_points, (bool, np.bool_)) or not isinstance(
                num_points, (int, np.integer)
            ) or int(num_points) < 2:
                raise ValueError(
                    f"num_points must be an integer >= 2, got {num_points!r}."
                )
            resolved_num_points = int(num_points)
        else:
            resolved_num_points = 100

        # Generate points along the path (linear interpolation)
        lats = np.linspace(start_lat, end_lat, resolved_num_points)
        lons = np.linspace(start_lon, end_lon, resolved_num_points)

        coordinates = np.column_stack((lats, lons))

        # Get elevations for all points
        elevations = self.get_elevation_batch(coordinates)

        # Calculate distances using Haversine formula
        distances = self._calculate_cumulative_distances(lats, lons)

        if interpolate_voids:
            elevations = self._interpolate_elevation_voids(
                distances, elevations, resolved_max_void_gap
            )

        # Create DataFrame
        profile = pd.DataFrame(
            {
                "distance_km": distances,
                "latitude": lats,
                "longitude": lons,
                "elevation": elevations,
            }
        )

        return profile

    @staticmethod
    def _haversine_distance_km(
        start_lat: float, start_lon: float, end_lat: float, end_lon: float
    ) -> float:
        """Compute great-circle distance in kilometers between two WGS84 points."""
        R = 6371.0
        lat1, lon1 = np.radians(start_lat), np.radians(start_lon)
        lat2, lon2 = np.radians(end_lat), np.radians(end_lon)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return float(R * c)

    @staticmethod
    def _interpolate_elevation_voids(
        distances: np.ndarray, elevations: np.ndarray, max_void_gap: int
    ) -> np.ndarray:
        """Linearly fill NaN void runs up to ``max_void_gap`` contiguous samples."""
        elev = np.asarray(elevations, dtype=np.float64).copy()
        nan_mask = np.isnan(elev)
        if not nan_mask.any():
            return elev
        if nan_mask.all():
            raise ValueError(
                "Elevation profile contains only NaN void samples; cannot interpolate."
            )

        padded = np.concatenate(([False], nan_mask, [False]))
        transitions = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        max_run = int((ends - starts).max())
        if max_run > max_void_gap:
            raise ValueError(
                f"Elevation profile contains a contiguous NaN void run of {max_run} "
                f"samples, exceeding max_void_gap={max_void_gap}."
            )

        x = (
            distances
            if len(distances) > 1 and np.all(np.diff(distances) > 0.0)
            else np.arange(len(elev), dtype=np.float64)
        )
        elev[nan_mask] = np.interp(x[nan_mask], x[~nan_mask], elev[~nan_mask])
        return elev

    @staticmethod
    def _calculate_cumulative_distances(
        lats: np.ndarray, lons: np.ndarray
    ) -> np.ndarray:
        """
        Calculate cumulative distances along a path using Haversine formula.

        Parameters
        ----------
        lats : np.ndarray
            Array of latitudes
        lons : np.ndarray
            Array of longitudes

        Returns
        -------
        np.ndarray
            Cumulative distances in kilometers
        """
        distances = np.zeros(len(lats))

        for i in range(1, len(lats)):
            distances[i] = distances[i - 1] + SRTMManager._haversine_distance_km(
                float(lats[i - 1]),
                float(lons[i - 1]),
                float(lats[i]),
                float(lons[i]),
            )

        return distances

    def get_available_tiles(self) -> List[Tuple[int, int]]:
        """
        Get list of available SRTM tiles.

        Returns
        -------
        list of tuples
            List of (lat, lon) tile coordinates
        """
        return list(self.tile_index.keys())

    def check_coverage(self, latitude: float, longitude: float) -> bool:
        """
        Check if a specific coordinate has SRTM coverage.

        Parameters
        ----------
        latitude : float
            Latitude in decimal degrees
        longitude : float
            Longitude in decimal degrees

        Returns
        -------
        bool
            True if tile is available, False otherwise
        """
        tile_key = self._get_tile_coordinates(latitude, longitude)
        return tile_key in self.tile_index

    def clear_cache(self):
        """Clear the LRU cache of loaded parsers."""
        self._get_parser_cached.cache_clear()

    def get_cache_info(self):
        """
        Get cache statistics.

        Returns
        -------
        CacheInfo
            Named tuple with hits, misses, maxsize, currsize
        """
        return self._get_parser_cached.cache_info()

    def __repr__(self):
        return (
            f"SRTMManager(directory={self.srtm_directory}, "
            f"tiles={len(self.tile_index)}, "
            f"cache_size={self._get_parser_cached.cache_info().maxsize}, "
            f"data_store={type(self.data_store).__name__})"
        )
