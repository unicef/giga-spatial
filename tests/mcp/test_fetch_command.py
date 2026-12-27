"""Offline unit tests, isolation checks, and live test for ``python -m gigaspatial.mcp fetch``."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.core.schemas.admin_boundary import AdminBoundary
from gigaspatial.handlers.boundaries import AdminBoundaries
from gigaspatial.mcp import __main__ as mcp_cli
from gigaspatial.mcp import fetch as mcp_fetch
from gigaspatial.mcp.fetch import (
    SRTM_LPDAAC_ATTRIBUTION,
    FetchError,
    fetch_datasets,
)
from gigaspatial.mcp.manifest import DataManifestStore
from gigaspatial.mcp.paths import hash_path_in_store
from gigaspatial.mcp.tools import (
    run_analyze_road_network,
    run_build_h3_view,
    run_enrich_points,
    run_evaluate_rf_link,
    run_inspect_dataset,
    run_list_catalog,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.network.core import SpatialNetwork
from gigaspatial.processing.tif_processor import TifProcessor
from tests.mcp.conftest import (
    KIGALI_ROADS_FIXTURE,
    KIGALI_SRTM_FIXTURE,
    SECTOR_BOUNDARY_POLYGON,
    block_itur_optional_dep,
    block_roads_optional_deps,
    readonly_tree,
    write_coverage_geojson,
    write_h3_data_bundle,
    write_manifest_json,
    write_sample_data_bundle,
)
from tests.mcp.test_models import _imports_fetch_module


def _make_admin_boundaries(
    iso3: str,
    admin_level: int,
    polygons: list[tuple[str, str, Polygon]],
) -> AdminBoundaries:
    entities = [
        AdminBoundary(
            boundary_id=bid,
            name=name,
            country_iso=iso3,
            admin_level=admin_level,
            geometry=poly,
        )
        for bid, name, poly in polygons
    ]
    return AdminBoundaries(entities=entities)


def _install_bundle_backed_stubs(
    monkeypatch: pytest.MonkeyPatch,
    bundled_dir: Path,
    *,
    adm0_poly: Polygon,
    adm1_polys: list[tuple[str, str, Polygon]] | None = None,
    buildings_as_footprints: bool = True,
    buildings_encoding: str = "WKB",
    buildings_crs: str = "EPSG:4326",
) -> dict[str, list[Any]]:
    """Stub all five dataset handlers using local files from ``bundled_dir`` (zero network)."""
    calls: dict[str, list[Any]] = {
        "boundary": [],
        "population": [],
        "buildings": [],
        "roads": [],
        "elevation": [],
    }

    # 1. geoBoundaries via AdminBoundaries.from_geoboundaries
    def _fake_from_geoboundaries(cls, country_code: str, admin_level: int = 0):
        calls["boundary"].append((country_code, admin_level))
        if admin_level == 0:
            return _make_admin_boundaries(
                country_code,
                0,
                [(f"{country_code}-ADM0", "Kigali Sector", adm0_poly)],
            )
        if admin_level == 1:
            if adm1_polys is None:
                raise ValueError(f"No geoBoundaries resource for {country_code} ADM1.")
            return _make_admin_boundaries(country_code, 1, adm1_polys)
        raise ValueError(f"No geoBoundaries resource for {country_code} ADM{admin_level}.")

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_fake_from_geoboundaries),
    )

    # 2. WorldPop via WPPopulationHandler
    class _StubWorldPopHandler:
        def __init__(self, *, year: int, resolution: int, data_store, base_path: Path, **_kwargs):
            self.year = year
            self.resolution = resolution
            self.data_store = data_store
            self.base_path = Path(base_path)
            self._rel_file = self.base_path / f"rwa_{year}_{resolution}m.tif"
            self.config = types.SimpleNamespace(
                get_relevant_data_units=lambda iso3: [
                    f"https://data.worldpop.org/GIS/Population/{iso3}_{year}_{resolution}m.tif"
                ]
            )
            self.reader = types.SimpleNamespace(
                resolve_source_paths=lambda iso3: [self._rel_file]
            )

        def ensure_data_available(self, iso3: str) -> bool:
            calls["population"].append((iso3, self.year, self.resolution))
            res_tag = "1km" if self.resolution == 1000 else f"{self.resolution}m"
            src = bundled_dir / "population" / f"worldpop_2025_{res_tag}.tif"
            dst = self.data_store.base_path / self._rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return True

    monkeypatch.setattr(mcp_fetch, "WPPopulationHandler", _StubWorldPopHandler)

    # 3. VIDA Buildings via GoogleMSBuildingsHandler
    class _StubBuildingsHandler:
        def __init__(self, *, data_store, base_path: Path, **_kwargs):
            self.data_store = data_store
            self.base_path = Path(base_path)
            self._rel_file = self.base_path / "rwa_buildings.parquet"
            self.reader = types.SimpleNamespace(
                resolve_source_paths=lambda iso3: [self._rel_file]
            )

        def ensure_data_available(self, iso3: str) -> bool:
            calls["buildings"].append(iso3)
            src_gdf = gpd.read_parquet(bundled_dir / "buildings" / "rwa_centroids.parquet")
            if buildings_as_footprints:
                # Turn each centroid into a symmetric square footprint whose centroid equals the point
                half = 0.00005
                polys = [
                    box(pt.x - half, pt.y - half, pt.x + half, pt.y + half)
                    for pt in src_gdf.geometry
                ]
                out_gdf = gpd.GeoDataFrame(
                    {"source": ["google"] * len(polys), "confidence": [0.9] * len(polys)},
                    geometry=polys,
                    crs="EPSG:4326",
                )
            else:
                out_gdf = src_gdf.copy()

            if buildings_crs != "EPSG:4326":
                out_gdf = out_gdf.to_crs(buildings_crs)

            dst = self.data_store.base_path / self._rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            out_gdf.to_parquet(dst, index=False, geometry_encoding=buildings_encoding)
            return True

    monkeypatch.setattr(mcp_fetch, "GoogleMSBuildingsHandler", _StubBuildingsHandler)

    # 4. OSM Roads via OSMRoadsHandler
    class _StubOSMRoadsHandler:
        def __init__(self, *, data_store, base_path: Path, **_kwargs):
            self.data_store = data_store
            self.base_path = Path(base_path)

        def load_data(
            self,
            iso3: str,
            ensure_available: bool = True,
            country_geom_path: str | None = None,
            country_data_store=None,
        ) -> SpatialNetwork:
            calls["roads"].append(
                (iso3, ensure_available, country_geom_path, country_data_store is self.data_store)
            )
            assert country_geom_path is not None
            assert self.data_store.is_file(country_geom_path)
            return SpatialNetwork.load(KIGALI_ROADS_FIXTURE)

    monkeypatch.setattr(mcp_fetch, "OSMRoadsHandler", _StubOSMRoadsHandler)
    monkeypatch.setattr(mcp_fetch, "_has_roads_extra", lambda: True)

    # 5. NASA SRTM via NasaSRTMHandler
    class _StubSRTMHandler:
        def __init__(
            self,
            *,
            resolution: str,
            earthdata_username: str,
            earthdata_password: str,
            data_store,
            base_path: Path,
            **_kwargs,
        ):
            self.resolution = resolution
            self.username = earthdata_username
            self.password = earthdata_password
            self.data_store = data_store
            self.base_path = Path(base_path)
            self._tiles: list[Path] = []
            self.reader = types.SimpleNamespace(
                resolve_source_paths=lambda geom: list(self._tiles)
            )

        def ensure_data_available(self, geom) -> bool:
            calls["elevation"].append((self.username, self.resolution, geom.bounds))
            dst_dir = self.data_store.base_path / self.base_path
            dst_dir.mkdir(parents=True, exist_ok=True)
            self._tiles = []
            for tile in sorted(KIGALI_SRTM_FIXTURE.glob("*.hgt.zip")):
                shutil.copy2(tile, dst_dir / tile.name)
                self._tiles.append(self.base_path / tile.name)
            return True

    monkeypatch.setattr(mcp_fetch, "NasaSRTMHandler", _StubSRTMHandler)
    monkeypatch.setenv("EARTHDATA_USERNAME", "test-earthdata-user")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "test-earthdata-pass")
    return calls


def test_fetched_datasets_match_bundled_datasets_across_all_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """A fetched bundle produces the exact same tool results as a bundled dataset."""
    bundled_dir = write_h3_data_bundle(
        tmp_path / "bundled_data",
        l_shaped_coverage_polygon,
        boundary_poly=SECTOR_BOUNDARY_POLYGON,
        include_1km=True,
        include_100m=True,
        include_buildings=True,
        include_roads=True,
        include_elevation=True,
    )

    # ADM0 is SECTOR_BOUNDARY_POLYGON, ADM1 is the L-shaped coverage polygon so their union
    # equals l_shaped_coverage_polygon (and ADM0 matches bundled geoboundaries-rwa-sector).
    calls = _install_bundle_backed_stubs(
        monkeypatch,
        bundled_dir,
        adm0_poly=SECTOR_BOUNDARY_POLYGON,
        adm1_polys=[("RWA-ADM1-1", "Kigali", l_shaped_coverage_polygon)],
        buildings_as_footprints=True,
        buildings_encoding="geoarrow",
    )

    fetched_dir = tmp_path / "fetched_data"
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)
    exit_code = mcp_cli.main(
        [
            "fetch",
            "RWA",
            "--kind",
            "population",
            "--kind",
            "buildings",
            "--kind",
            "roads",
            "--kind",
            "elevation",
            "--data-dir",
            str(fetched_dir),
        ]
    )
    assert exit_code == 0

    # Boundaries were auto-fetched first even though --kind boundary was omitted
    assert calls["boundary"] == [("RWA", 0), ("RWA", 1)]
    assert calls["population"] == [("RWA", 2025, 100), ("RWA", 2025, 1000)]
    assert calls["buildings"] == ["RWA"]
    assert calls["roads"] == [("RWA", True, "_raw/roads_boundary.geojson", True)]
    assert len(calls["elevation"]) == 1

    # Verify fetched manifest checksums, WKB buildings encoding, and read-only compatibility
    with readonly_tree(fetched_dir):
        bundled_ws = Workspace(tmp_path / "ws_bundled", data_dir=bundled_dir)
        bundled_manifest = bundled_ws.load_manifest(verify_checksums=True)

        fetched_ws = Workspace(tmp_path / "ws_fetched", data_dir=fetched_dir)
        fetched_manifest = fetched_ws.load_manifest(verify_checksums=True)

        # Verify buildings parquet uses WKB encoding and contains only Point centroids
        bld_entry = fetched_manifest.get("vida-rwa-buildings")
        bld_parquet = pq.ParquetFile(fetched_dir / bld_entry.path)
        geo_meta = json.loads(bld_parquet.schema_arrow.metadata[b"geo"].decode("utf-8"))
        assert geo_meta["columns"]["geometry"]["encoding"] == "WKB"
        bld_gdf = gpd.read_parquet(fetched_dir / bld_entry.path)
        assert set(bld_gdf.geometry.geom_type.unique()) == {"Point"}

        # Verify elevation entry carries exact LP DAAC attribution
        elev_entry = fetched_manifest.get("nasa-srtm-rwa-30m")
        assert elev_entry.entry.attribution == SRTM_LPDAAC_ATTRIBUTION
        assert elev_entry.entry.unit == "m"

        # 1. list_catalog has all 5 dataset kinds
        fetched_catalog = run_list_catalog(fetched_manifest)
        assert {d.kind for d in fetched_catalog.datasets} == {
            "boundary",
            "population",
            "buildings",
            "roads",
            "elevation",
        }

        # 2. build_h3_view at res 6 (uses 1 km population) and res 8 (uses 100 m population + buildings)
        for res in (6, 8):
            res_bundled = run_build_h3_view(
                bundled_ws,
                bundled_manifest,
                area="geoboundaries-rwa-sector",
                h3_resolution=res,
                metrics=["population", "building_count"],
            )
            res_fetched = run_build_h3_view(
                fetched_ws,
                fetched_manifest,
                area="geoboundaries-rwa-adm0",
                h3_resolution=res,
                metrics=["population", "building_count"],
            )
            assert res_fetched.h3_resolution == res_bundled.h3_resolution
            assert res_fetched.area_km2 == pytest.approx(res_bundled.area_km2)
            assert res_fetched.cell_count == res_bundled.cell_count
            assert res_fetched.totals == res_bundled.totals
            assert res_fetched.top_cells == res_bundled.top_cells
            assert [w.code for w in res_fetched.warnings] == [w.code for w in res_bundled.warnings]
            pd.testing.assert_frame_equal(
                fetched_ws.artifacts.read_table(res_fetched.artifact.uri),
                bundled_ws.artifacts.read_table(res_bundled.artifact.uri),
            )

        # 3. enrich_points (population_in_radius + nearest_building)
        pts_df = pd.DataFrame(
            {
                "site_id": [f"S{i}" for i in range(6)],
                "latitude": [-1.950, -1.948, -1.945, -1.943, -1.941, -1.946],
                "longitude": [30.060, 30.063, 30.066, 30.069, 30.072, 30.065],
            }
        )
        pts_df.to_csv(bundled_ws.root / "inputs" / "sites.csv", index=False)
        pts_df.to_csv(fetched_ws.root / "inputs" / "sites.csv", index=False)

        b_pts = run_inspect_dataset(bundled_ws, file_name="sites.csv")
        f_pts = run_inspect_dataset(fetched_ws, file_name="sites.csv")

        b_enrich = run_enrich_points(
            bundled_ws,
            bundled_manifest,
            points=b_pts.artifact.uri,
            metrics=["population_in_radius", "nearest_building"],
            radius_m=1000,
        )
        f_enrich = run_enrich_points(
            fetched_ws,
            fetched_manifest,
            points=f_pts.artifact.uri,
            metrics=["population_in_radius", "nearest_building"],
            radius_m=1000,
        )
        assert f_enrich.point_count == b_enrich.point_count
        assert f_enrich.radius_m == b_enrich.radius_m
        assert [w.code for w in f_enrich.warnings] == [w.code for w in b_enrich.warnings]
        b_tbl = bundled_ws.artifacts.read_table(b_enrich.artifact.uri)
        f_tbl = fetched_ws.artifacts.read_table(f_enrich.artifact.uri)
        pd.testing.assert_series_equal(f_tbl["population_1000m"], b_tbl["population_1000m"])
        pd.testing.assert_series_equal(
            f_tbl["nearest_building_distance"],
            b_tbl["nearest_building_distance"],
            rtol=1e-6,
            atol=1e-6,
        )

        # 4. analyze_road_network (without osmnx/osmium installed!)
        block_roads_optional_deps(monkeypatch)
        targets_df = pd.DataFrame(
            {
                "clinic_id": ["C1", "C2"],
                "latitude": [-1.944, -1.953],
                "longitude": [30.062, 30.070],
            }
        )
        targets_df.to_csv(bundled_ws.root / "inputs" / "clinics.csv", index=False)
        targets_df.to_csv(fetched_ws.root / "inputs" / "clinics.csv", index=False)
        b_tgt = run_inspect_dataset(bundled_ws, file_name="clinics.csv")
        f_tgt = run_inspect_dataset(fetched_ws, file_name="clinics.csv")

        b_roads = run_analyze_road_network(
            bundled_ws,
            bundled_manifest,
            origins=b_pts.artifact.uri,
            targets=b_tgt.artifact.uri,
            minimise="travel_time",
            nearest_k=1,
        )
        f_roads = run_analyze_road_network(
            fetched_ws,
            fetched_manifest,
            origins=f_pts.artifact.uri,
            targets=f_tgt.artifact.uri,
            minimise="travel_time",
            nearest_k=1,
        )
        assert f_roads.origin_count == b_roads.origin_count
        assert f_roads.origins_without_target == b_roads.origins_without_target
        assert f_roads.median_distance_m == pytest.approx(b_roads.median_distance_m)
        assert f_roads.median_travel_time_min == pytest.approx(b_roads.median_travel_time_min)
        assert f_roads.speed_sources == b_roads.speed_sources
        assert [w.code for w in f_roads.warnings] == [w.code for w in b_roads.warnings]
        pd.testing.assert_frame_equal(
            fetched_ws.artifacts.read_table(f_roads.routes.uri),
            bundled_ws.artifacts.read_table(b_roads.routes.uri),
        )

        # 5. evaluate_rf_link (deterministic without itur)
        block_itur_optional_dep(monkeypatch)
        rf_kwargs = dict(
            tx_lat=-1.945,
            tx_lon=30.055,
            rx_lat=-1.965,
            rx_lon=30.075,
            tx_height_m=30.0,
            rx_height_m=20.0,
            frequency_mhz=5800.0,
            tx_power_dbm=20.0,
            tx_gain_dbi=15.0,
            rx_gain_dbi=15.0,
            rx_sensitivity_dbm=-85.0,
            propagation_model="itu_p526",
            polarization="V",
        )
        b_rf = run_evaluate_rf_link(bundled_ws, bundled_manifest, **rf_kwargs)
        f_rf = run_evaluate_rf_link(fetched_ws, fetched_manifest, **rf_kwargs)
        assert f_rf.status == b_rf.status
        assert f_rf.distance_km == pytest.approx(b_rf.distance_km)
        assert f_rf.fspl_db == pytest.approx(b_rf.fspl_db)
        assert f_rf.path_loss_db == pytest.approx(b_rf.path_loss_db)
        assert f_rf.rx_power_dbm == pytest.approx(b_rf.rx_power_dbm)
        assert f_rf.fade_margin_db == pytest.approx(b_rf.fade_margin_db)
        assert f_rf.availability_pct == pytest.approx(b_rf.availability_pct)
        assert f_rf.availability_scope == b_rf.availability_scope
        assert f_rf.line_of_sight == b_rf.line_of_sight
        assert [w.code for w in f_rf.warnings] == [w.code for w in b_rf.warnings]
        pd.testing.assert_frame_equal(
            fetched_ws.artifacts.read_table(f_rf.profile.uri),
            bundled_ws.artifacts.read_table(b_rf.profile.uri),
        )


def test_boundary_coverage_unions_adm0_and_adm1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Coverage polygon is the union of ADM0 and ADM1 so ADM1 overhangs are covered."""
    adm0_poly = box(30.0, -2.0, 30.2, -1.8)
    adm1_extra = box(30.18, -2.0, 30.25, -1.8)  # extends east past ADM0

    def _fake_from_geoboundaries(cls, country_code: str, admin_level: int = 0):
        if admin_level == 0:
            return _make_admin_boundaries(country_code, 0, [("ADM0", "Rwanda", adm0_poly)])
        return _make_admin_boundaries(country_code, 1, [("ADM1", "East", adm1_extra)])

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_fake_from_geoboundaries),
    )

    data_dir = tmp_path / "data"
    result = fetch_datasets("rwa", ["boundary"], data_dir)
    assert result.country == "RWA"
    assert [e.dataset_id for e in result.added] == [
        "geoboundaries-rwa-adm0",
        "geoboundaries-rwa-adm1",
    ]
    assert result.skipped == ()

    manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    adm0_ds = manifest.get("geoboundaries-rwa-adm0")
    # Point inside ADM1 overhang (outside ADM0 alone) must lie inside coverage
    assert adm0_ds.coverage.covers(Point(30.23, -1.9))
    assert adm0_ds.coverage.covers(Point(30.05, -1.9))


def test_skip_existing_datasets_and_reuse_existing_country_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """Datasets already in manifest.json are skipped, and existing country boundaries are reused."""
    bundled_dir = write_h3_data_bundle(tmp_path / "bundled", l_shaped_coverage_polygon)
    calls = _install_bundle_backed_stubs(
        monkeypatch,
        bundled_dir,
        adm0_poly=SECTOR_BOUNDARY_POLYGON,
        adm1_polys=[("RWA-ADM1", "Kigali", l_shaped_coverage_polygon)],
    )

    data_dir = tmp_path / "data"
    # First fetch: boundaries only
    res1 = fetch_datasets("RWA", ["boundary"], data_dir)
    assert [e.dataset_id for e in res1.added] == [
        "geoboundaries-rwa-adm0",
        "geoboundaries-rwa-adm1",
    ]
    assert len(calls["boundary"]) == 2

    # Second fetch: boundaries again -> skipped, zero handler calls, manifest unchanged
    manifest_path = data_dir / "manifest.json"
    before_bytes = manifest_path.read_bytes()
    res2 = fetch_datasets("RWA", ["boundary"], data_dir)
    assert res2.added == ()
    assert res2.skipped == ("geoboundaries-rwa-adm0", "geoboundaries-rwa-adm1")
    assert len(calls["boundary"]) == 2
    assert manifest_path.read_bytes() == before_bytes

    # Third fetch: population -> reuses existing RWA boundary without calling geoBoundaries
    res3 = fetch_datasets("RWA", ["population"], data_dir)
    assert [e.dataset_id for e in res3.added] == [
        "worldpop-rwa-2025-100m",
        "worldpop-rwa-2025-1km",
    ]
    assert len(calls["boundary"]) == 2
    assert all(e.coverage_path == "coverage/rwa.geojson" for e in res3.added)

    # Fourth fetch: population again -> skipped, zero additional population calls
    before_pop_calls = len(calls["population"])
    res4 = fetch_datasets("RWA", ["population"], data_dir)
    assert res4.added == ()
    assert res4.skipped == ("worldpop-rwa-2025-100m", "worldpop-rwa-2025-1km")
    assert len(calls["population"]) == before_pop_calls


def test_failed_download_leaves_existing_manifest_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """Any failed download leaves an existing manifest.json byte-for-byte untouched."""
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    manifest_path = data_dir / "manifest.json"
    original_bytes = manifest_path.read_bytes()
    original_entries = set(p.relative_to(data_dir).as_posix() for p in data_dir.rglob("*"))

    class _FailingBuildingsHandler:
        def __init__(self, **_kwargs):
            pass

        def ensure_data_available(self, iso3: str) -> bool:
            raise RuntimeError("simulated network disconnect mid-download")

    monkeypatch.setattr(mcp_fetch, "GoogleMSBuildingsHandler", _FailingBuildingsHandler)

    with pytest.raises(FetchError, match="Failed to download VIDA buildings"):
        fetch_datasets("RWA", ["buildings"], data_dir)

    assert manifest_path.read_bytes() == original_bytes
    assert set(p.relative_to(data_dir).as_posix() for p in data_dir.rglob("*")) == original_entries


def test_failed_second_kind_leaves_manifest_and_data_dir_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """When a multi-kind fetch fails on the second kind, neither kind modifies manifest.json."""
    bundled_dir = write_h3_data_bundle(tmp_path / "bundled", l_shaped_coverage_polygon)
    _install_bundle_backed_stubs(
        monkeypatch,
        bundled_dir,
        adm0_poly=SECTOR_BOUNDARY_POLYGON,
        adm1_polys=None,
    )

    class _ReturnsFalseBuildingsHandler:
        def __init__(self, **_kwargs):
            pass

        def ensure_data_available(self, iso3: str) -> bool:
            return False

    monkeypatch.setattr(mcp_fetch, "GoogleMSBuildingsHandler", _ReturnsFalseBuildingsHandler)

    # Case 1: Existing manifest stays untouched
    existing_dir = write_sample_data_bundle(tmp_path / "existing", l_shaped_coverage_polygon)
    existing_manifest = existing_dir / "manifest.json"
    before_bytes = existing_manifest.read_bytes()
    before_files = set(p.relative_to(existing_dir).as_posix() for p in existing_dir.rglob("*"))

    with pytest.raises(FetchError, match="VIDA buildings"):
        fetch_datasets("RWA", ["population", "buildings"], existing_dir)

    assert existing_manifest.read_bytes() == before_bytes
    assert set(p.relative_to(existing_dir).as_posix() for p in existing_dir.rglob("*")) == before_files

    # Case 2: Brand new directory has no manifest.json and no leftover temp folders
    fresh_dir = tmp_path / "fresh"
    with pytest.raises(FetchError, match="VIDA buildings"):
        fetch_datasets("RWA", ["population", "buildings"], fresh_dir)
    assert not (fresh_dir / "manifest.json").exists()
    assert not list(fresh_dir.glob(".tmp-*")) if fresh_dir.exists() else True


def test_commit_failure_rolls_back_installed_files_and_keeps_manifest_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """A failure while atomically writing manifest.json rolls back newly placed files."""
    bundled_dir = write_h3_data_bundle(tmp_path / "bundled", l_shaped_coverage_polygon)
    _install_bundle_backed_stubs(
        monkeypatch,
        bundled_dir,
        adm0_poly=SECTOR_BOUNDARY_POLYGON,
        adm1_polys=None,
    )

    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    manifest_path = data_dir / "manifest.json"
    before_bytes = manifest_path.read_bytes()

    def _boom_atomic_write(path: Path, payload: dict[str, Any]) -> None:
        raise OSError("simulated disk full during manifest replace")

    monkeypatch.setattr(mcp_fetch, "_atomic_write_json", _boom_atomic_write)

    with pytest.raises(OSError, match="simulated disk full"):
        fetch_datasets("RWA", ["buildings"], data_dir)

    assert manifest_path.read_bytes() == before_bytes
    assert not (data_dir / "buildings" / "rwa_centroids.parquet").exists()
    assert not list(data_dir.glob(".tmp-*"))


def test_missing_roads_extra_fails_fast_with_install_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Missing roads extra prints the pip install hint and never downloads boundaries."""
    block_roads_optional_deps(monkeypatch)
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)

    boundary_called = False

    def _should_not_fetch_boundary(cls, country_code: str, admin_level: int = 0):
        nonlocal boundary_called
        boundary_called = True
        raise AssertionError("boundaries should not be fetched when roads extra is missing")

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_should_not_fetch_boundary),
    )

    data_dir = tmp_path / "data"
    exit_code = mcp_cli.main(
        ["fetch", "RWA", "--kind", "roads", "--data-dir", str(data_dir)]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert 'pip install "giga-spatial[roads]"' in captured.err
    assert "Traceback" not in captured.err
    assert not boundary_called
    assert not data_dir.exists()


def test_missing_earthdata_login_fails_fast_with_env_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Missing Earthdata credentials print the env var hint and never download boundaries."""
    monkeypatch.delenv("EARTHDATA_USERNAME", raising=False)
    monkeypatch.delenv("EARTHDATA_PASSWORD", raising=False)
    monkeypatch.setattr(mcp_fetch.global_config, "EARTHDATA_USERNAME", "")
    monkeypatch.setattr(mcp_fetch.global_config, "EARTHDATA_PASSWORD", "")
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)

    boundary_called = False

    def _should_not_fetch_boundary(cls, country_code: str, admin_level: int = 0):
        nonlocal boundary_called
        boundary_called = True
        raise AssertionError("boundaries should not be fetched when Earthdata login is missing")

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_should_not_fetch_boundary),
    )

    data_dir = tmp_path / "data"
    exit_code = mcp_cli.main(
        ["fetch", "RWA", "--kind", "elevation", "--data-dir", str(data_dir)]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "EARTHDATA_USERNAME" in captured.err
    assert "EARTHDATA_PASSWORD" in captured.err
    assert "Traceback" not in captured.err
    assert not boundary_called
    assert not data_dir.exists()


def test_buildings_reprojects_projected_footprints_to_wgs84_wkb_centroids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """Building footprints in a projected CRS are converted to WGS84 WKB centroids."""
    bundled_dir = write_h3_data_bundle(tmp_path / "bundled", l_shaped_coverage_polygon)
    _install_bundle_backed_stubs(
        monkeypatch,
        bundled_dir,
        adm0_poly=SECTOR_BOUNDARY_POLYGON,
        adm1_polys=None,
        buildings_as_footprints=True,
        buildings_encoding="WKB",
        buildings_crs="EPSG:32736",
    )

    data_dir = tmp_path / "data"
    result = fetch_datasets("RWA", ["buildings"], data_dir)
    bld_entry = next(e for e in result.added if e.kind == "buildings")
    gdf = gpd.read_parquet(data_dir / bld_entry.path)
    expected = gpd.read_parquet(bundled_dir / "buildings" / "rwa_centroids.parquet")

    assert gdf.crs.to_epsg() == 4326
    assert len(gdf) == len(expected)
    assert set(gdf.geometry.geom_type.unique()) == {"Point"}
    assert gdf.geometry.x.to_numpy() == pytest.approx(expected.geometry.x.to_numpy(), abs=1e-5)
    assert gdf.geometry.y.to_numpy() == pytest.approx(expected.geometry.y.to_numpy(), abs=1e-5)


def test_server_and_tools_never_import_fetch_at_ast_or_runtime():
    """Hard isolation: server.py and tools.py never import gigaspatial.mcp.fetch."""
    mcp_dir = Path(mcp_fetch.__file__).parent
    assert not _imports_fetch_module(mcp_dir / "server.py")
    assert not _imports_fetch_module(mcp_dir / "tools.py")

    code = "\n".join(
        [
            "import sys",
            "import gigaspatial.mcp.tools",
            "loaded = ['gigaspatial.mcp.fetch' in sys.modules]",
            "try:",
            "    import gigaspatial.mcp.server",
            "except ImportError:",
            "    pass",
            "loaded.append('gigaspatial.mcp.fetch' in sys.modules)",
            "print(loaded)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "[False, False]"


def test_partial_existing_boundary_skips_adm1_and_reuses_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """When ADM1 already exists without ADM0, fetching boundary adds ADM0 and skips ADM1."""
    data_dir = tmp_path / "partial"
    adm1_path = data_dir / "boundaries" / "geoboundaries_rwa_adm1.geojson"
    write_coverage_geojson(adm1_path, l_shaped_coverage_polygon)
    cov_path = data_dir / "coverage" / "rwa.geojson"
    write_coverage_geojson(cov_path, l_shaped_coverage_polygon)
    store = LocalDataStore(base_path=data_dir)
    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "geoboundaries-rwa-adm1",
                "kind": "boundary",
                "title": "Rwanda administrative boundaries (ADM1)",
                "licence": "CC-BY-4.0",
                "attribution": "geoBoundaries",
                "source_url": "https://www.geoboundaries.org/",
                "path": "boundaries/geoboundaries_rwa_adm1.geojson",
                "sha256": hash_path_in_store(store, "boundaries/geoboundaries_rwa_adm1.geojson"),
                "crs": "EPSG:4326",
                "coverage_path": "coverage/rwa.geojson",
                "coverage_label": "Rwanda",
            }
        ],
    )

    called_levels: list[int] = []

    def _fake_from_geoboundaries(cls, country_code: str, admin_level: int = 0):
        called_levels.append(admin_level)
        return _make_admin_boundaries(
            country_code,
            admin_level,
            [(f"{country_code}-ADM0", "Rwanda", SECTOR_BOUNDARY_POLYGON)],
        )

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_fake_from_geoboundaries),
    )

    result = fetch_datasets("RWA", ["boundary"], data_dir)
    assert called_levels == [0]
    assert [e.dataset_id for e in result.added] == ["geoboundaries-rwa-adm0"]
    assert result.skipped == ("geoboundaries-rwa-adm1",)
    manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    assert {d.dataset_id for d in manifest.list_datasets()} == {
        "geoboundaries-rwa-adm0",
        "geoboundaries-rwa-adm1",
    }


def test_worldpop_multi_tile_merge_saves_valid_geotiff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    l_shaped_coverage_polygon: Polygon,
):
    """When WorldPop returns multiple raster tiles, fetch merges them via TifProcessor.save_to_file."""
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)

    class _MultiTileWorldPopHandler:
        def __init__(self, *, year: int, resolution: int, data_store, base_path: Path, **_kwargs):
            self.year = year
            self.resolution = resolution
            self.data_store = data_store
            self.base_path = Path(base_path)
            self._tiles = [
                self.base_path / f"tile_left_{resolution}.tif",
                self.base_path / f"tile_right_{resolution}.tif",
            ]
            self.config = types.SimpleNamespace(
                get_relevant_data_units=lambda iso3: [
                    f"https://data.worldpop.org/GIS/{iso3}_{resolution}.tif"
                ]
            )
            self.reader = types.SimpleNamespace(
                resolve_source_paths=lambda iso3: list(self._tiles),
                load_from_paths=lambda paths, options: TifProcessor(
                    [str(p) for p in paths], data_store=self.data_store
                ),
            )

        def ensure_data_available(self, iso3: str) -> bool:
            for idx, rel in enumerate(self._tiles):
                dst = self.data_store.base_path / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(
                    dst,
                    "w",
                    driver="GTiff",
                    height=10,
                    width=10,
                    count=1,
                    dtype="float32",
                    crs="EPSG:4326",
                    transform=from_origin(30.0 + idx * 0.1, -1.8, 0.01, 0.01),
                    nodata=-99999.0,
                ) as out:
                    out.write(np.full((10, 10), 5.0 + idx, dtype=np.float32), 1)
            return True

    monkeypatch.setattr(mcp_fetch, "WPPopulationHandler", _MultiTileWorldPopHandler)

    # worldpop-rwa-2025-100m is already in write_sample_data_bundle, so 1km is fetched via merge
    result = fetch_datasets("RWA", ["population"], data_dir)
    assert result.skipped == ("worldpop-rwa-2025-100m",)
    assert [e.dataset_id for e in result.added] == ["worldpop-rwa-2025-1km"]

    manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    pop_1km = manifest.get("worldpop-rwa-2025-1km")
    with rasterio.open(data_dir / pop_1km.path) as src:
        assert src.width == 20
        assert src.height == 10
        assert src.crs.to_epsg() == 4326


def test_multi_country_fetch_preserves_prior_country_and_fetches_new_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Fetching a second country into the same data directory keeps existing entries intact."""
    rwa_poly = box(29.0, -2.5, 30.8, -1.0)
    ken_poly = box(34.0, -4.5, 41.5, 4.5)

    def _fake_from_geoboundaries(cls, country_code: str, admin_level: int = 0):
        poly = rwa_poly if country_code == "RWA" else ken_poly
        if admin_level == 0:
            return _make_admin_boundaries(country_code, 0, [(f"{country_code}-0", country_code, poly)])
        raise ValueError(f"No geoBoundaries resource for {country_code} ADM1.")

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_fake_from_geoboundaries),
    )

    data_dir = tmp_path / "multi"
    res_rwa = fetch_datasets("RWA", ["boundary"], data_dir)
    assert [e.dataset_id for e in res_rwa.added] == ["geoboundaries-rwa-adm0"]

    # Re-running ADM0-only country skips without network calls
    res_rwa_again = fetch_datasets("RWA", ["boundary"], data_dir)
    assert res_rwa_again.added == ()
    assert res_rwa_again.skipped == ("geoboundaries-rwa-adm0",)

    res_ken = fetch_datasets("KEN", ["boundary"], data_dir)
    assert [e.dataset_id for e in res_ken.added] == ["geoboundaries-ken-adm0"]

    manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    assert [d.dataset_id for d in manifest.list_datasets()] == [
        "geoboundaries-rwa-adm0",
        "geoboundaries-ken-adm0",
    ]
    assert manifest.get("geoboundaries-rwa-adm0").entry.coverage_path == "coverage/rwa.geojson"
    assert manifest.get("geoboundaries-ken-adm0").entry.coverage_path == "coverage/ken.geojson"


def test_missing_hdx_extra_and_corrupt_manifest_fail_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Missing hdx extra reports install hint; corrupt existing manifest.json is not modified."""
    def _no_hdx(cls, country_code: str, admin_level: int = 0):
        raise ImportError("HDX operations require 'hdx-python-api'.")

    monkeypatch.setattr(
        mcp_fetch.AdminBoundaries,
        "from_geoboundaries",
        classmethod(_no_hdx),
    )

    with pytest.raises(FetchError, match='giga-spatial\\[hdx\\]'):
        fetch_datasets("RWA", ["boundary"], tmp_path / "no_hdx")

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    corrupt_manifest = corrupt_dir / "manifest.json"
    corrupt_manifest.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(FetchError, match="Existing manifest.json"):
        fetch_datasets("RWA", ["boundary"], corrupt_dir)
    assert corrupt_manifest.read_text(encoding="utf-8") == "{not valid json"


@pytest.mark.live
def test_live_fetch_rwanda_boundary_and_population(tmp_path: Path):
    """Real-network download test for geoBoundaries + WorldPop Rwanda."""
    data_dir = tmp_path / "live_rwa"
    result = fetch_datasets("RWA", ["boundary", "population"], data_dir)

    added_ids = {e.dataset_id for e in result.added}
    assert "geoboundaries-rwa-adm0" in added_ids
    assert "worldpop-rwa-2025-100m" in added_ids
    assert "worldpop-rwa-2025-1km" in added_ids

    manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    ws = Workspace(tmp_path / "live_ws", data_dir=data_dir)
    h3_res = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-adm0",
        h3_resolution=6,
        metrics=["population"],
    )
    assert h3_res.cell_count > 0
    assert h3_res.totals[0].in_area > 0
