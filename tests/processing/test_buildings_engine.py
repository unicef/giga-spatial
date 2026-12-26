"""Regression tests for GoogleMSBuildingsEngine and centroid loading."""

from __future__ import annotations

import errno
import logging
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Sequence

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from pyproj import CRS
from rasterio.transform import from_bounds
from shapely.geometry import MultiPolygon, Point, Polygon, box

from gigaspatial import GoogleMSBuildingsHandler, ZonalViewGenerator
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.grid.s2 import S2Cells
from gigaspatial.processing.buildings_engine import GoogleMSBuildingsEngine
from gigaspatial.processing.geo import calculate_distance


def _synthetic_s2_building_tiles(
    tmp_path: Path,
    coords_by_point: Sequence[tuple[float, float]],
    level: int = 11,
) -> tuple[list[Path], Dict[Path, np.ndarray]]:
    """Create deterministic local synthetic S2 tile paths and centroid lookup."""
    tile_coords: Dict[int, list[tuple[float, float]]] = {}
    for lon, lat in coords_by_point:
        cell_id = S2Cells.get_cells_from_points([(lon, lat)], level=level)[0]
        tile_coords.setdefault(cell_id, []).append((lon, lat))

    building_files: list[Path] = []
    centroids_by_file: Dict[Path, np.ndarray] = {}
    for cell_id, pts in tile_coords.items():
        fp = tmp_path / f"{cell_id}.parquet"
        fp.write_bytes(b"")
        building_files.append(fp)
        centroids_by_file[fp] = np.array(pts, dtype=float)
    return building_files, centroids_by_file


def _make_fake_handler(centroids_by_file: Dict[Path, np.ndarray], building_files: Sequence[Path]):
    """Build an offline handler stub serving pre-defined centroids per S2 file."""
    return SimpleNamespace(
        config=SimpleNamespace(),
        reader=SimpleNamespace(resolve_source_paths=lambda country, **kw: list(building_files)),
        select_options=lambda kw, cfg=None: {},
        ensure_data_available=lambda country, **kw: True,
        load_centroids=lambda fp: {"coords": centroids_by_file[Path(fp)]},
    )


def _kigali_zones_4326() -> gpd.GeoDataFrame:
    """Zones around Kigali spanning multiple level-11 S2 cells in EPSG:4326."""
    return gpd.GeoDataFrame(
        {
            "zone_id": ["zone_nw", "zone_ne", "zone_sw", "zone_empty"],
            "geometry": [
                box(30.04, -1.97, 30.08, -1.93),
                box(30.18, -1.97, 30.22, -1.93),
                box(30.04, -2.07, 30.08, -2.03),
                box(30.30, -2.15, 30.34, -2.11),
            ],
        },
        crs="EPSG:4326",
    )


def _kigali_building_coords() -> list[tuple[float, float]]:
    return [
        (30.05, -1.95),
        (30.06, -1.94),
        (30.20, -1.95),
        (30.06, -2.05),
        (30.065, -2.055),
        (30.07, -2.04),
    ]


def _kigali_pois_4326() -> gpd.GeoDataFrame:
    """POIs with non-alphabetical IDs spanning multiple level-11 S2 cells."""
    return gpd.GeoDataFrame(
        {
            "poi_id": ["poi_z", "poi_a", "poi_m"],
            "geometry": [
                Point(30.201, -1.951),
                Point(30.051, -1.951),
                Point(30.061, -2.051),
            ],
        },
        crs="EPSG:4326",
    )


def _assert_gdf_unchanged(original: gpd.GeoDataFrame, snapshot: gpd.GeoDataFrame) -> None:
    assert original.crs == snapshot.crs
    assert list(original.columns) == list(snapshot.columns)
    assert original.index.equals(snapshot.index)
    for col in original.columns:
        if col == "geometry":
            assert original.geometry.geom_equals_exact(snapshot.geometry, 0.0).all()
        else:
            assert original[col].equals(snapshot[col])


@pytest.mark.parametrize("target_crs", ["ESRI:54009", "EPSG:32735"])
@pytest.mark.parametrize("single_file", [False, True])
def test_count_buildings_in_zones_projected_matches_4326(
    tmp_path, target_crs: str, single_file: bool
):
    coords = _kigali_building_coords()
    if single_file:
        fp = tmp_path / "1863544940609404928.parquet"
        fp.write_bytes(b"")
        building_files = [fp]
        centroids_by_file = {fp: np.array(coords, dtype=float)}
    else:
        building_files, centroids_by_file = _synthetic_s2_building_tiles(tmp_path, coords)
        assert len(building_files) >= 2

    handler = _make_fake_handler(centroids_by_file, building_files)
    zones_4326 = _kigali_zones_4326()
    zones_proj = zones_4326.to_crs(target_crs)
    zones_proj_snapshot = zones_proj.copy(deep=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_4326 = GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler,
            building_files=building_files,
            zones_gdf=zones_4326,
        )
        res_proj = GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler,
            building_files=building_files,
            zones_gdf=zones_proj,
        )

    assert res_proj.counts.equals(res_4326.counts)
    assert res_proj.counts.to_dict() == {
        "zone_nw": 2,
        "zone_ne": 1,
        "zone_sw": 3,
        "zone_empty": 0,
    }
    crs_warnings = [
        w for w in caught if "CRS" in str(w.message) or "crs" in str(w.message).lower()
    ]
    assert not crs_warnings
    _assert_gdf_unchanged(zones_proj, zones_proj_snapshot)


@pytest.mark.parametrize("target_crs", ["ESRI:54009", "EPSG:32735"])
def test_create_partitioned_jobs_for_zones_projected_matches_4326(tmp_path, target_crs: str):
    building_files, _ = _synthetic_s2_building_tiles(tmp_path, _kigali_building_coords())
    assert len(building_files) >= 2

    zones_4326 = _kigali_zones_4326()
    zones_proj = zones_4326.to_crs(target_crs)
    zones_proj_snapshot = zones_proj.copy(deep=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jobs_4326 = GoogleMSBuildingsEngine.create_partitioned_jobs_for_zones(
            zones_4326, building_files
        )
        jobs_proj = GoogleMSBuildingsEngine.create_partitioned_jobs_for_zones(
            zones_proj, building_files
        )

    map_4326 = {fp: set(ids.tolist()) for fp, ids in jobs_4326}
    map_proj = {fp: set(ids.tolist()) for fp, ids in jobs_proj}
    assert map_proj == map_4326
    assert len(map_proj) >= 2
    crs_warnings = [w for w in caught if "CRS" in str(w.message)]
    assert not crs_warnings
    _assert_gdf_unchanged(zones_proj, zones_proj_snapshot)


@pytest.mark.parametrize("target_crs", ["ESRI:54009", "EPSG:32735"])
@pytest.mark.parametrize("single_file", [False, True])
def test_zonal_view_generator_projected_and_from_raster_map_buildings_parity(
    tmp_path, target_crs: str, single_file: bool
):
    coords = _kigali_building_coords()
    if single_file:
        fp = tmp_path / "1863544940609404928.parquet"
        fp.write_bytes(b"")
        building_files = [fp]
        centroids_by_file = {fp: np.array(coords, dtype=float)}
    else:
        building_files, centroids_by_file = _synthetic_s2_building_tiles(tmp_path, coords)
        assert len(building_files) >= 2

    handler = _make_fake_handler(centroids_by_file, building_files)
    store = LocalDataStore(base_path=tmp_path)

    # 1. Direct projected GeoDataFrame ZonalViewGenerator
    zones_4326 = _kigali_zones_4326()
    zones_proj = zones_4326.to_crs(target_crs)
    gen_4326 = ZonalViewGenerator(zones_4326, zone_data_crs="EPSG:4326", data_store=store)
    gen_proj = ZonalViewGenerator(zones_proj, zone_data_crs=target_crs, data_store=store)

    view_4326 = gen_4326.map_buildings(country="RWA", handler=handler)
    view_proj = gen_proj.map_buildings(country="RWA", handler=handler)

    assert view_proj["zone_id"].tolist() == view_4326["zone_id"].tolist()
    assert view_proj["building_count"].tolist() == view_4326["building_count"].tolist()
    assert gen_proj.zone_data_crs == target_crs
    assert CRS.from_user_input(gen_proj.to_geodataframe().crs).equals(
        CRS.from_user_input(target_crs)
    )

    # 2. ZonalViewGenerator.from_raster on a projected GeoTIFF
    bounds_proj = tuple(zones_proj.total_bounds)
    tif_path = tmp_path / f"grid_{target_crs.replace(':', '_')}.tif"
    raster_data = np.ones((4, 4), dtype=np.float32)
    transform = from_bounds(*bounds_proj, width=4, height=4)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs=target_crs,
        transform=transform,
    ) as dst:
        dst.write(raster_data, 1)

    gen_raster_proj = ZonalViewGenerator.from_raster(tif_path, data_store=store)
    expected_ids = gen_raster_proj.view["zone_id"].tolist()
    gen_raster_4326 = ZonalViewGenerator(
        gen_raster_proj.to_geodataframe().to_crs("EPSG:4326")[["zone_id", "geometry"]],
        zone_data_crs="EPSG:4326",
        data_store=store,
    )

    raster_view_proj = gen_raster_proj.map_buildings(country="RWA", handler=handler)
    raster_view_4326 = gen_raster_4326.map_buildings(country="RWA", handler=handler)

    assert raster_view_proj["zone_id"].tolist() == expected_ids
    assert raster_view_proj["building_count"].tolist() == raster_view_4326["building_count"].tolist()
    assert raster_view_proj["building_count"].sum() == len(coords)
    assert CRS.from_user_input(gen_raster_proj.zone_data_crs).equals(
        CRS.from_user_input(target_crs)
    )
    assert CRS.from_user_input(gen_raster_proj.to_geodataframe().crs).equals(
        CRS.from_user_input(target_crs)
    )


@pytest.mark.parametrize("target_crs", ["ESRI:54009", "EPSG:32735"])
@pytest.mark.parametrize("single_file", [False, True])
def test_nearest_buildings_to_pois_projected_matches_4326_and_maps_by_poi_id(
    tmp_path, target_crs: str, single_file: bool
):
    coords = _kigali_building_coords()
    if single_file:
        fp = tmp_path / "1863544940609404928.parquet"
        fp.write_bytes(b"")
        building_files = [fp]
        centroids_by_file = {fp: np.array(coords, dtype=float)}
    else:
        building_files, centroids_by_file = _synthetic_s2_building_tiles(tmp_path, coords)
        assert len(building_files) >= 2

    handler = _make_fake_handler(centroids_by_file, building_files)
    pois_4326 = _kigali_pois_4326()
    pois_proj = pois_4326.to_crs(target_crs)
    pois_proj_snapshot = pois_proj.copy(deep=True)

    res_4326 = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler,
        building_files=building_files,
        pois_gdf=pois_4326,
        search_radius_m=5000.0,
    )
    res_proj = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler,
        building_files=building_files,
        pois_gdf=pois_proj,
        search_radius_m=5000.0,
    )

    assert list(res_proj.distances_m.index) == ["poi_z", "poi_a", "poi_m"]
    np.testing.assert_allclose(
        res_proj.distances_m.values,
        res_4326.distances_m.values,
        rtol=1e-6,
        atol=1e-4,
    )

    # Independent check against Haversine distances in meters.
    expected = {
        "poi_z": float(
            calculate_distance(lat1=-1.951, lon1=30.201, lat2=-1.95, lon2=30.20)
        ),
        "poi_a": float(
            calculate_distance(lat1=-1.951, lon1=30.051, lat2=-1.95, lon2=30.05)
        ),
        "poi_m": float(
            calculate_distance(lat1=-2.051, lon1=30.061, lat2=-2.05, lon2=30.06)
        ),
    }
    for poi_id, expected_m in expected.items():
        assert res_proj.distances_m[poi_id] == pytest.approx(expected_m, rel=1e-5)

    _assert_gdf_unchanged(pois_proj, pois_proj_snapshot)


def test_nearest_buildings_to_pois_multi_file_shuffled_poi_ids_mapped_by_id(tmp_path):
    """Ensure multi-tile groupby ordering differing from GeoDataFrame row order maps by poi_id."""
    building_files, centroids_by_file = _synthetic_s2_building_tiles(
        tmp_path,
        [(30.05, -1.95), (30.20, -1.95)],
    )
    assert len(building_files) == 2

    # Put both POIs in the same tile in an order opposite to their IDs and coordinates.
    cell_a = S2Cells.get_cells_from_points([(30.05, -1.95)], level=11)[0]
    cell_b = S2Cells.get_cells_from_points([(30.20, -1.95)], level=11)[0]
    assert cell_a != cell_b

    # All three POIs in two tiles with deliberately mixed distances and IDs.
    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["p_last", "p_first", "p_mid"],
            "geometry": [
                Point(30.205, -1.950),  # ~556 m from (30.20, -1.95)
                Point(30.050, -1.950),  # 0 m from (30.05, -1.95)
                Point(30.052, -1.950),  # ~222 m from (30.05, -1.95)
            ],
        },
        crs="EPSG:4326",
    ).to_crs("EPSG:32735")

    handler = _make_fake_handler(centroids_by_file, building_files)
    res = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler,
        building_files=building_files,
        pois_gdf=pois,
        search_radius_m=5000.0,
    )

    assert res.distances_m["p_first"] == pytest.approx(0.0, abs=1e-3)
    assert res.distances_m["p_mid"] == pytest.approx(
        float(calculate_distance(-1.950, 30.052, -1.950, 30.050)), rel=1e-5
    )
    assert res.distances_m["p_last"] == pytest.approx(
        float(calculate_distance(-1.950, 30.205, -1.950, 30.200)), rel=1e-5
    )

    # Also verify cross-tile minimum selection when a POI's search buffer hits 2 tiles
    # and the closer building is in the other tile.
    p_boundary_to_a = float(calculate_distance(-1.950, 30.125, -1.950, 30.050))
    p_boundary_to_b = float(calculate_distance(-1.950, 30.125, -1.950, 30.200))
    pois_boundary = gpd.GeoDataFrame(
        {
            "poi_id": ["p_far", "p_near"],
            "geometry": [
                Point(30.220, -1.950),
                Point(30.125, -1.950),
            ],
        },
        index=[10, 2],
        crs="EPSG:4326",
    ).to_crs("EPSG:32735")
    res_boundary = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler,
        building_files=building_files,
        pois_gdf=pois_boundary,
        search_radius_m=15000.0,
    )
    assert res_boundary.distances_m["p_near"] == pytest.approx(
        min(p_boundary_to_a, p_boundary_to_b), rel=1e-5
    )
    assert res_boundary.distances_m["p_far"] == pytest.approx(
        float(calculate_distance(-1.950, 30.220, -1.950, 30.200)), rel=1e-5
    )


@pytest.mark.parametrize("target_crs", ["ESRI:54009", "EPSG:32735"])
def test_create_partitioned_jobs_for_pois_projected_matches_4326(tmp_path, target_crs: str):
    building_files, _ = _synthetic_s2_building_tiles(tmp_path, _kigali_building_coords())
    pois_4326 = _kigali_pois_4326()
    pois_proj = pois_4326.to_crs(target_crs)
    pois_proj_snapshot = pois_proj.copy(deep=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jobs_4326 = GoogleMSBuildingsEngine.create_partitioned_jobs_for_pois(
            pois_4326, building_files, search_radius_m=500.0
        )
        jobs_proj = GoogleMSBuildingsEngine.create_partitioned_jobs_for_pois(
            pois_proj, building_files, search_radius_m=500.0
        )

    assert {fp: set(ids.tolist()) for fp, ids in jobs_proj} == {
        fp: set(ids.tolist()) for fp, ids in jobs_4326
    }
    crs_warnings = [w for w in caught if "CRS" in str(w.message)]
    assert not crs_warnings
    _assert_gdf_unchanged(pois_proj, pois_proj_snapshot)


@pytest.mark.parametrize(
    "equivalent_crs",
    [
        "EPSG:4326",
        "epsg:4326",
        CRS.from_epsg(4326),
        CRS.from_epsg(4326).to_wkt(),
    ],
)
def test_semantic_4326_equivalents_skip_reprojection(tmp_path, monkeypatch, equivalent_crs):
    building_files, centroids_by_file = _synthetic_s2_building_tiles(
        tmp_path, _kigali_building_coords()
    )
    handler = _make_fake_handler(centroids_by_file, building_files)

    zones = _kigali_zones_4326().set_crs(equivalent_crs, allow_override=True)
    pois = _kigali_pois_4326().set_crs(equivalent_crs, allow_override=True)
    zones_snapshot = zones.copy(deep=True)
    pois_snapshot = pois.copy(deep=True)

    to_crs_calls: list[object] = []
    orig_to_crs = gpd.GeoDataFrame.to_crs

    def spy_to_crs(self, crs=None, *args, **kwargs):
        to_crs_calls.append(crs)
        return orig_to_crs(self, crs, *args, **kwargs)

    monkeypatch.setattr(gpd.GeoDataFrame, "to_crs", spy_to_crs)

    GoogleMSBuildingsEngine.create_partitioned_jobs_for_zones(zones, building_files)
    GoogleMSBuildingsEngine.count_buildings_in_zones(
        handler=handler, building_files=building_files, zones_gdf=zones
    )
    assert to_crs_calls == []

    # buffer_geodataframe calls to_crs(utm) and to_crs(input_crs) twice total;
    # GoogleMSBuildingsEngine itself must add zero extra to_crs calls.
    GoogleMSBuildingsEngine.create_partitioned_jobs_for_pois(
        pois, building_files, search_radius_m=500.0
    )
    GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler,
        building_files=building_files,
        pois_gdf=pois,
        search_radius_m=500.0,
    )
    assert len(to_crs_calls) == 4
    _assert_gdf_unchanged(zones, zones_snapshot)
    _assert_gdf_unchanged(pois, pois_snapshot)


@pytest.mark.parametrize("single_file", [False, True])
def test_missing_crs_raises_value_error_across_all_entry_points(tmp_path, single_file: bool):
    coords = _kigali_building_coords()
    if single_file:
        fp = tmp_path / "1863544940609404928.parquet"
        fp.write_bytes(b"")
        building_files = [fp]
        centroids_by_file = {fp: np.array(coords, dtype=float)}
    else:
        building_files, centroids_by_file = _synthetic_s2_building_tiles(tmp_path, coords)

    handler = _make_fake_handler(centroids_by_file, building_files)
    zones_no_crs = _kigali_zones_4326().set_crs(None, allow_override=True)
    pois_no_crs = _kigali_pois_4326().set_crs(None, allow_override=True)

    with pytest.raises(ValueError, match="CRS"):
        GoogleMSBuildingsEngine.create_partitioned_jobs_for_zones(
            zones_no_crs, building_files
        )

    with pytest.raises(ValueError, match="CRS"):
        GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler, building_files=building_files, zones_gdf=zones_no_crs
        )

    with pytest.raises(ValueError, match="CRS"):
        GoogleMSBuildingsEngine.create_partitioned_jobs_for_pois(
            pois_no_crs, building_files, search_radius_m=500.0
        )

    with pytest.raises(ValueError, match="CRS"):
        GoogleMSBuildingsEngine.nearest_buildings_to_pois(
            handler=handler,
            building_files=building_files,
            pois_gdf=pois_no_crs,
            search_radius_m=500.0,
        )


def _single_file_engine_inputs(tmp_path, centroids: np.ndarray):
    fp = tmp_path / "buildings.parquet"
    fp.write_bytes(b"")
    return [fp], _make_fake_handler({fp: centroids}, [fp])


def test_nearest_buildings_to_pois_uses_great_circle_distance(tmp_path, great_circle_case):
    from gigaspatial.processing.geodesy import haversine

    case = great_circle_case
    building_files, handler = _single_file_engine_inputs(
        tmp_path, np.column_stack([case.target_lon, case.target_lat])
    )
    pois = gpd.GeoDataFrame(
        {"poi_id": ["arctic", "fiji"]},
        geometry=gpd.points_from_xy(case.query_lon, case.query_lat),
        crs="EPSG:4326",
    )
    res = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=handler, building_files=building_files, pois_gdf=pois, search_radius_m=50_000.0
    )

    nearest = [case.target_ids.index(i) for i in case.nearest]
    expected = haversine(
        case.query_lat, case.query_lon, case.target_lat[nearest], case.target_lon[nearest]
    )
    np.testing.assert_allclose(
        res.distances_m.loc[["arctic", "fiji"]].values, expected, rtol=0, atol=1e-6
    )


def test_nearest_buildings_to_pois_raises_on_non_finite_coordinates(tmp_path):
    pois = gpd.GeoDataFrame(
        {"poi_id": ["a", "b"]}, geometry=[Point(30.0, -1.95), Point(30.1, -1.95)], crs="EPSG:4326"
    )
    building_files, handler = _single_file_engine_inputs(
        tmp_path, np.array([[30.0, -1.95], [np.nan, -1.95]])
    )
    with pytest.raises(ValueError, match="1 of 2 indexed rows"):
        GoogleMSBuildingsEngine.nearest_buildings_to_pois(
            handler=handler, building_files=building_files, pois_gdf=pois, search_radius_m=500.0
        )

    building_files, handler = _single_file_engine_inputs(tmp_path, np.array([[30.0, -1.95]]))
    pois.loc[1, "geometry"] = Point(np.nan, np.nan)
    with pytest.raises(ValueError, match="1 of 2 query rows"):
        GoogleMSBuildingsEngine.nearest_buildings_to_pois(
            handler=handler, building_files=building_files, pois_gdf=pois, search_radius_m=500.0
        )


def _kigali_building_footprints_gdf(multipolygon: bool = False) -> gpd.GeoDataFrame:
    """Small square building footprints centered at each Kigali building coordinate."""
    half = 0.0002
    geoms = []
    for lon, lat in _kigali_building_coords():
        poly = box(lon - half, lat - half, lon + half, lat + half)
        geoms.append(MultiPolygon([poly]) if multipolygon else poly)
    return gpd.GeoDataFrame(
        {
            "bf_source": ["google"] * len(geoms),
            "confidence": [0.9] * len(geoms),
            "geometry": geoms,
        },
        crs="EPSG:4326",
    )


def _write_geoarrow_without_field_extension(
    gdf: gpd.GeoDataFrame, path: Path, *, footer_meta_only: bool = False
) -> None:
    """Write a GeoParquet 1.1 GeoArrow file whose Arrow field lacks extension metadata."""
    tmp_file = path.with_suffix(".tmp.parquet")
    gdf.to_parquet(
        tmp_file,
        geometry_encoding="geoarrow",
        schema_version="1.1.0",
        row_group_size=2,
    )
    table = pq.read_table(tmp_file)
    geom_idx = table.schema.get_field_index("geometry")
    stripped_field = table.schema.field(geom_idx).with_metadata(None)
    if footer_meta_only:
        geo_bytes = table.schema.metadata[b"geo"]
        clean_schema = pa.schema([stripped_field])
        clean_table = pa.Table.from_arrays([table.column(geom_idx)], schema=clean_schema)
        with pq.ParquetWriter(path, clean_schema) as writer:
            writer.write_table(clean_table, row_group_size=2)
            writer.add_key_value_metadata({b"geo": geo_bytes})
    else:
        stripped_table = pa.Table.from_arrays(
            table.columns, schema=table.schema.set(geom_idx, stripped_field)
        )
        pq.write_table(stripped_table, path, row_group_size=2)
    tmp_file.unlink()


@pytest.mark.parametrize(
    "variant",
    [
        "wkb",
        "geoarrow_polygon",
        "geoarrow_multipolygon",
        "geoarrow_meta_only",
        "geoarrow_footer_meta_only",
    ],
)
def test_load_centroids_and_count_buildings_supports_wkb_and_geoarrow(
    tmp_path, variant: str
):
    parquet_path = tmp_path / f"buildings_{variant}.parquet"
    if variant == "wkb":
        _kigali_building_footprints_gdf().to_parquet(
            parquet_path, geometry_encoding="WKB", schema_version="1.1.0", row_group_size=2
        )
    elif variant == "geoarrow_polygon":
        _kigali_building_footprints_gdf().to_parquet(
            parquet_path,
            geometry_encoding="geoarrow",
            schema_version="1.1.0",
            row_group_size=2,
        )
    elif variant == "geoarrow_multipolygon":
        _kigali_building_footprints_gdf(multipolygon=True).to_parquet(
            parquet_path,
            geometry_encoding="geoarrow",
            schema_version="1.1.0",
            row_group_size=2,
        )
    elif variant == "geoarrow_meta_only":
        _write_geoarrow_without_field_extension(
            _kigali_building_footprints_gdf(), parquet_path
        )
    elif variant == "geoarrow_footer_meta_only":
        _write_geoarrow_without_field_extension(
            _kigali_building_footprints_gdf(), parquet_path, footer_meta_only=True
        )
        assert pq.ParquetFile(parquet_path).schema_arrow.metadata is None

    store = LocalDataStore(base_path=tmp_path)
    handler = GoogleMSBuildingsHandler(data_store=store, base_path=tmp_path)

    loaded = handler.load_centroids(parquet_path)
    coords = loaded["coords"]
    expected_coords = np.array(_kigali_building_coords(), dtype=np.float32)

    assert coords.dtype == np.float32
    assert coords.shape == expected_coords.shape
    np.testing.assert_allclose(coords, expected_coords, rtol=0, atol=1e-5)

    res = GoogleMSBuildingsEngine.count_buildings_in_zones(
        handler=handler,
        building_files=[parquet_path],
        zones_gdf=_kigali_zones_4326(),
    )
    assert res.counts.to_dict() == {
        "zone_nw": 2,
        "zone_ne": 1,
        "zone_sw": 3,
        "zone_empty": 0,
    }


@pytest.mark.parametrize("empty_kind", ["empty_wkb_row_group", "zero_row_groups_geoarrow"])
def test_load_centroids_and_count_buildings_handles_empty_parquet(
    tmp_path, empty_kind: str
):
    parquet_path = tmp_path / f"{empty_kind}.parquet"
    if empty_kind == "empty_wkb_row_group":
        gpd.GeoDataFrame(geometry=[], crs="EPSG:4326").to_parquet(parquet_path)
    else:
        sample = tmp_path / "sample.parquet"
        _kigali_building_footprints_gdf().to_parquet(
            sample, geometry_encoding="geoarrow", schema_version="1.1.0"
        )
        geoarrow_schema = pq.ParquetFile(sample).schema_arrow
        sample.unlink()
        with pq.ParquetWriter(parquet_path, geoarrow_schema):
            pass
        assert pq.ParquetFile(parquet_path).num_row_groups == 0

    store = LocalDataStore(base_path=tmp_path)
    handler = GoogleMSBuildingsHandler(data_store=store, base_path=tmp_path)

    loaded = handler.load_centroids(parquet_path)
    assert loaded["coords"].dtype == np.float32
    assert loaded["coords"].shape == (0, 2)

    res = GoogleMSBuildingsEngine.count_buildings_in_zones(
        handler=handler,
        building_files=[parquet_path],
        zones_gdf=_kigali_zones_4326(),
    )
    assert res.counts.to_dict() == {
        "zone_nw": 0,
        "zone_ne": 0,
        "zone_sw": 0,
        "zone_empty": 0,
    }


@pytest.mark.parametrize("encoding", ["WKB", "geoarrow"])
def test_load_centroids_and_count_buildings_in_read_only_directory(
    tmp_path, caplog, encoding: str
):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("Root user bypasses POSIX directory permission bits")

    ro_dir = tmp_path / f"readonly_{encoding.lower()}"
    ro_dir.mkdir()
    parquet_path = ro_dir / "1863544940609404928.parquet"
    cache_path = ro_dir / "1863544940609404928_centroids.npz"

    _kigali_building_footprints_gdf().to_parquet(
        parquet_path, geometry_encoding=encoding, schema_version="1.1.0"
    )
    parquet_path.chmod(0o444)
    ro_dir.chmod(0o555)

    try:
        store = LocalDataStore(base_path=ro_dir)
        handler = GoogleMSBuildingsHandler(data_store=store, base_path=ro_dir)

        with caplog.at_level(logging.WARNING):
            loaded = handler.load_centroids(parquet_path)

        coords = loaded["coords"]
        expected_coords = np.array(_kigali_building_coords(), dtype=np.float32)
        assert coords.dtype == np.float32
        assert coords.shape == expected_coords.shape
        np.testing.assert_allclose(coords, expected_coords, rtol=0, atol=1e-5)
        assert not cache_path.exists()
        assert any(
            rec.levelno == logging.WARNING and "cache" in rec.message.lower()
            for rec in caplog.records
        )

        res = GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler,
            building_files=[parquet_path],
            zones_gdf=_kigali_zones_4326(),
        )
        assert res.counts.to_dict() == {
            "zone_nw": 2,
            "zone_ne": 1,
            "zone_sw": 3,
            "zone_empty": 0,
        }
        assert not cache_path.exists()
    finally:
        ro_dir.chmod(0o755)
        parquet_path.chmod(0o644)


def test_load_centroids_skips_cache_on_oserror_and_cleans_partial_write(
    tmp_path, caplog
):
    parquet_path = tmp_path / "1863544940609404928.parquet"
    cache_path = tmp_path / "1863544940609404928_centroids.npz"
    _kigali_building_footprints_gdf().to_parquet(
        parquet_path, geometry_encoding="WKB", schema_version="1.1.0"
    )

    class ReadOnlyOpenStore(LocalDataStore):
        def open(self, path, mode="r", encoding=None):
            if "w" in mode:
                raise OSError(errno.EROFS, "Read-only file system", str(path))
            return super().open(path, mode=mode, encoding=encoding)

    handler = GoogleMSBuildingsHandler(
        data_store=ReadOnlyOpenStore(base_path=tmp_path), base_path=tmp_path
    )
    with caplog.at_level(logging.WARNING):
        loaded = handler.load_centroids(parquet_path)

    expected_coords = np.array(_kigali_building_coords(), dtype=np.float32)
    assert loaded["coords"].dtype == np.float32
    np.testing.assert_allclose(loaded["coords"], expected_coords, rtol=0, atol=1e-5)
    assert not cache_path.exists()
    assert any(
        rec.levelno == logging.WARNING and "cache" in rec.message.lower()
        for rec in caplog.records
    )

    counts_res = GoogleMSBuildingsEngine.count_buildings_in_zones(
        handler=handler,
        building_files=[parquet_path],
        zones_gdf=_kigali_zones_4326(),
    )
    assert counts_res.counts.to_dict() == {
        "zone_nw": 2,
        "zone_ne": 1,
        "zone_sw": 3,
        "zone_empty": 0,
    }
    assert not cache_path.exists()

    class FailingWriteHandle:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

    class MidWriteFailStore(LocalDataStore):
        def open(self, path, mode="r", encoding=None):
            handle = super().open(path, mode=mode, encoding=encoding)
            if "w" in mode:
                return FailingWriteHandle(handle)
            return handle

    caplog.clear()
    mid_fail_handler = GoogleMSBuildingsHandler(
        data_store=MidWriteFailStore(base_path=tmp_path), base_path=tmp_path
    )
    with caplog.at_level(logging.WARNING):
        loaded_mid = mid_fail_handler.load_centroids(parquet_path)

    np.testing.assert_allclose(loaded_mid["coords"], expected_coords, rtol=0, atol=1e-5)
    assert not cache_path.exists()
    assert any(
        rec.levelno == logging.WARNING and "cache" in rec.message.lower()
        for rec in caplog.records
    )


def _make_failing_load_inputs(
    tmp_path: Path, single_file: bool, exc: Exception
) -> tuple[list[Path], Path, SimpleNamespace]:
    """Build single- or multi-tile inputs where one tile's ``load_centroids`` raises ``exc``."""
    coords = _kigali_building_coords()
    if single_file:
        fp = tmp_path / "1863544940609404928.parquet"
        fp.write_bytes(b"")
        building_files = [fp]
        centroids_by_file = {fp: np.array(coords, dtype=float)}
        failing_fp = fp
    else:
        building_files, centroids_by_file = _synthetic_s2_building_tiles(tmp_path, coords)
        assert len(building_files) >= 2
        failing_fp = building_files[-1]

    def failing_load(path):
        if Path(path) == failing_fp:
            raise exc
        return {"coords": centroids_by_file[Path(path)]}

    return building_files, failing_fp, SimpleNamespace(load_centroids=failing_load)


@pytest.mark.parametrize("single_file", [True, False])
def test_count_buildings_in_zones_raises_on_load_centroids_failure(
    tmp_path, single_file: bool
):
    original_exc = ValueError("corrupt geometry chunk")
    building_files, failing_fp, handler = _make_failing_load_inputs(
        tmp_path, single_file, original_exc
    )

    with pytest.raises(RuntimeError) as exc_info:
        GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler,
            building_files=building_files,
            zones_gdf=_kigali_zones_4326(),
        )

    assert str(failing_fp) in str(exc_info.value)
    assert "corrupt geometry chunk" in str(exc_info.value)
    assert exc_info.value.__cause__ is original_exc


@pytest.mark.parametrize("single_file", [True, False])
def test_nearest_buildings_to_pois_raises_on_load_centroids_failure(
    tmp_path, single_file: bool
):
    original_exc = OSError("unreadable parquet tile")
    building_files, failing_fp, handler = _make_failing_load_inputs(
        tmp_path, single_file, original_exc
    )

    with pytest.raises(RuntimeError) as exc_info:
        GoogleMSBuildingsEngine.nearest_buildings_to_pois(
            handler=handler,
            building_files=building_files,
            pois_gdf=_kigali_pois_4326(),
            search_radius_m=5000.0,
        )

    assert str(failing_fp) in str(exc_info.value)
    assert "unreadable parquet tile" in str(exc_info.value)
    assert exc_info.value.__cause__ is original_exc


def test_buildings_engine_raises_on_corrupt_parquet_with_real_handler(tmp_path):
    corrupt_path = tmp_path / "1863544940609404928.parquet"
    corrupt_path.write_bytes(b"not a valid parquet file")

    store = LocalDataStore(base_path=tmp_path)
    handler = GoogleMSBuildingsHandler(data_store=store, base_path=tmp_path)

    with pytest.raises(RuntimeError, match=corrupt_path.name):
        GoogleMSBuildingsEngine.count_buildings_in_zones(
            handler=handler,
            building_files=[corrupt_path],
            zones_gdf=_kigali_zones_4326(),
        )

    with pytest.raises(RuntimeError, match=corrupt_path.name):
        GoogleMSBuildingsEngine.nearest_buildings_to_pois(
            handler=handler,
            building_files=[corrupt_path],
            pois_gdf=_kigali_pois_4326(),
            search_radius_m=5000.0,
        )
