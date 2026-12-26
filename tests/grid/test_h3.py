import h3
from shapely.geometry import MultiPolygon, Point, box

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.generators.zonal.h3 import H3ViewGenerator
from gigaspatial.grid.h3 import H3Hexagons


def _overlapping_cell_multipolygon() -> MultiPolygon:
    """Two disjoint polygons close enough to share resolution-5 H3 cells."""
    return MultiPolygon(
        [
            box(0.0, 0.0, 0.01, 0.01),
            box(0.02, 0.0, 0.03, 0.01),
        ]
    )


def test_from_geometry_single_point_passes_resolution_and_kwargs(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    point = Point(2.3522, 48.8566)

    result = H3Hexagons.from_geometry(point, resolution=7, data_store=store)

    assert result.resolution == 7
    assert len(result.hexagons) == 1
    assert result.to_geoms()[0].contains(point)
    assert result.data_store is store


def test_from_geometry_multipolygon_returns_unique_cells():
    multipolygon = _overlapping_cell_multipolygon()
    part_a, part_b = multipolygon.geoms
    cells_a = set(H3Hexagons.from_geometry(part_a, resolution=5).hexagons)
    cells_b = set(H3Hexagons.from_geometry(part_b, resolution=5).hexagons)
    assert cells_a & cells_b

    result = H3Hexagons.from_geometry(multipolygon, resolution=5)

    assert result.resolution == 5
    assert len(result.hexagons) == len(set(result.hexagons))
    assert set(result.hexagons) == cells_a | cells_b
    assert h3.latlng_to_cell(0.005, 0.005, 5) in result.hexagons
    assert h3.latlng_to_cell(0.005, 0.025, 5) in result.hexagons


def test_from_geometry_deduplicates_preserving_order(monkeypatch):
    cells = [
        h3.latlng_to_cell(0.0, 0.0, 5),
        h3.latlng_to_cell(0.0, 0.5, 5),
        h3.latlng_to_cell(0.5, 0.0, 5),
    ]
    assert len(set(cells)) == 3

    monkeypatch.setattr(
        h3,
        "h3shape_to_cells_experimental",
        lambda shape, res, contain="overlap": [
            cells[0],
            cells[1],
            cells[0],
            cells[2],
            cells[1],
        ],
    )

    result = H3Hexagons.from_geometry(box(0.0, 0.0, 0.01, 0.01), resolution=5)

    assert result.hexagons == cells


def test_h3_view_generator_initializes_on_multipolygon_with_shared_cells(tmp_path):
    multipolygon = _overlapping_cell_multipolygon()

    gen = H3ViewGenerator(
        multipolygon,
        resolution=5,
        data_store=LocalDataStore(base_path=tmp_path),
    )

    assert len(gen.view) > 0
    assert gen.view["zone_id"].is_unique


def test_filter_hexagons_accepts_one_shot_iterators():
    grid = H3Hexagons.from_points([(0.0, 0.0), (30.0, 10.0)], 8)
    keep = grid.hexagons[0]

    result = grid.filter_hexagons(iter([keep, keep]))

    assert result.hexagons == [keep]
    assert grid.filter_hexagons(iter([])).hexagons == []
