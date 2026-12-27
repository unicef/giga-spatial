"""Tests for privacy-filtered artifact summaries, k-anonymity, median, bbox, and top_cells."""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from gigaspatial.mcp.models import AreaTotal, DatasetUsed, H3ViewResult
from gigaspatial.mcp.summaries import (
    SummaryBuildResult,
    build_artifact_summary,
    compute_top_cells,
    round_bbox_outwards,
)


def _uri(hex_id: str = "0123456789abcdef") -> str:
    return f"gigaspatial://artifacts/{hex_id}"


def test_round_bbox_outwards_exact_and_negative_coordinates():
    assert round_bbox_outwards((30.05, -2.03, 30.12, -1.94)) == (30.0, -2.1, 30.2, -1.9)
    # Exact 0.1 multiples stay exact without float drift
    assert round_bbox_outwards((30.1, -2.1, 30.3, -1.9)) == (30.1, -2.1, 30.3, -1.9)
    # Tiny fraction past 0.1 rounds strictly outwards
    assert round_bbox_outwards((30.099999, -2.000001, 30.100001, -1.899999)) == (30.0, -2.1, 30.2, -1.8)
    # Clamps to WGS84 limits
    assert round_bbox_outwards((-180.0, -90.0, 180.0, 90.0)) == (-180.0, -90.0, 180.0, 90.0)


def test_private_marker_values_never_appear_in_summary_json():
    """Fixture with even row count and marker values leaks zero markers into summary."""
    long_col = "x_" + "MARKER_LONG_COL_" * 5  # > 64 chars
    ctrl_col = "MARKER_CTRL\nCOL"

    # 6 rows (even) so median of [10111, 20222, 30333, 40444, 50555, 60666] is 35388.5
    df = gpd.GeoDataFrame(
        {
            "facility_id": [f"MARKER_ID_{i}" for i in range(6)],
            "facility_name": [f"MARKER_NAME_{i}" for i in range(6)],
            "lat": [-1.91234, -1.92345, -1.93456, -1.94567, -1.95678, -1.96789],
            "lon": [30.01234, 30.02345, 30.03456, 30.04567, 30.05678, 30.06789],
            "category_with_rare": ["common", "common", "common", "common", "common", "MARKER_RARE"],
            "safe_category": ["alpha", "alpha", "alpha", "alpha", "alpha", "alpha"],
            "budget": [10111.0, 20222.0, 30333.0, 40444.0, 50555.0, 60666.0],
            "small_numeric": [77777.0, 88888.0, 99999.0, 66666.0, None, None],  # 4 non-null (<5)
            long_col: [1, 2, 3, 4, 5, 6],
            ctrl_col: ["a", "b", "c", "d", "e", "f"],
        },
        geometry=[
            Point(30.01234, -1.91234),
            Point(30.02345, -1.92345),
            Point(30.03456, -1.93456),
            Point(30.04567, -1.94567),
            Point(30.05678, -1.95678),
            Point(30.06789, -1.96789),
        ],
        crs="EPSG:4326",
    )

    built: SummaryBuildResult = build_artifact_summary(
        df,
        uri=_uri(),
        kind="points",
        title="Private facilities",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
        coordinate_columns=("lat", "lon"),
        id_columns=("facility_id",),
    )

    summary = built.summary
    payload = json.dumps(summary.model_dump(mode="json"))

    forbidden_markers = [
        "MARKER_ID_",
        "MARKER_NAME_",
        "MARKER_RARE",
        "MARKER_LONG_COL_",
        "MARKER_CTRL",
        "10111",
        "20222",
        "30333",
        "40444",
        "50555",
        "60666",
        "77777",
        "88888",
        "99999",
        "30.01234",
        "-1.96789",
    ]
    for marker in forbidden_markers:
        assert marker not in payload, f"Marker {marker!r} leaked into private summary!"

    # Rounded bbox outwards to 0.1 degrees
    assert summary.bbox == (30.0, -2.0, 30.1, -1.9)

    cols = {c.name: c for c in summary.columns}
    # Active geometry excluded from attribute columns
    assert "geometry" not in cols
    # Coordinate and ID columns never have values or stats
    for protected in ("facility_id", "lat", "lon"):
        assert cols[protected].values is None
        assert cols[protected].stats is None

    # category_with_rare had 5 'common' and 1 'MARKER_RARE' -> whole column values must be None
    assert cols["category_with_rare"].values is None
    # safe_category has 6 'alpha' (>= 5) -> allowed
    assert cols["safe_category"].values == {"alpha": 6}

    # budget has 6 non-null -> sum, mean, median allowed; min/max MUST be None; values MUST be None
    assert cols["budget"].values is None
    assert cols["budget"].stats is not None
    assert cols["budget"].stats.sum == pytest.approx(212331.0)
    assert cols["budget"].stats.mean == pytest.approx(212331.0 / 6)
    assert cols["budget"].stats.median == pytest.approx(35388.5)
    assert cols["budget"].stats.min is None
    assert cols["budget"].stats.max is None

    # small_numeric has 4 non-null (< 5) -> stats must be None
    assert cols["small_numeric"].stats is None
    assert cols["small_numeric"].values is None

    # Column names > 64 chars or with control chars renamed to column_1, column_2 and mapped for step.json
    assert built.column_name_map == {"column_1": long_col, "column_2": ctrl_col}
    assert "column_1" in cols
    assert "column_2" in cols


def test_k_anonymity_values_boundary_cases():
    # Exactly 20 distinct values, each appearing 5 times -> allowed in private
    vals_20 = [f"cat_{i:02d}" for i in range(20) for _ in range(5)]
    df_ok = pd.DataFrame({"cat": vals_20, "flag": [True] * 50 + [False] * 50})
    res_ok = build_artifact_summary(
        df_ok,
        uri=_uri(),
        kind="table",
        title="20 cats",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    cols_ok = {c.name: c for c in res_ok.columns}
    assert cols_ok["cat"].values is not None
    assert len(cols_ok["cat"].values) == 20
    # Boolean column gets values, never numeric stats
    assert cols_ok["flag"].values == {"True": 50, "False": 50}
    assert cols_ok["flag"].stats is None

    # 21 distinct values -> values is None even when public
    vals_21 = [f"cat_{i:02d}" for i in range(21) for _ in range(5)]
    df_21 = pd.DataFrame({"cat": vals_21})
    res_21 = build_artifact_summary(
        df_21,
        uri=_uri(),
        kind="table",
        title="21 cats",
        private=False,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert res_21.columns[0].values is None

    # Private column with 10 'common' and 4 'almost' (< 5) suppresses the whole column
    df_10_4 = pd.DataFrame({"cat": ["common"] * 10 + ["almost"] * 4})
    res_10_4 = build_artifact_summary(
        df_10_4,
        uri=_uri(),
        kind="table",
        title="10 and 4",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert res_10_4.columns[0].values is None

    # Mixed raw types (int 1 x3 + str "1" x2) must not merge past the 5-row floor
    df_mixed = pd.DataFrame({"mixed": pd.Series([1, 1, 1, "1", "1"], dtype=object)})
    res_mixed = build_artifact_summary(
        df_mixed,
        uri=_uri(),
        kind="table",
        title="Mixed object",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert res_mixed.columns[0].values is None

    # Object-dtype string column containing None normalizes dtype to "string" (pandas 2/3 parity)
    df_obj_str = pd.DataFrame({"label": pd.Series(["a", "a", "a", "a", "a", None], dtype=object)})
    res_obj_str = build_artifact_summary(
        df_obj_str,
        uri=_uri(),
        kind="table",
        title="Object strings",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert res_obj_str.columns[0].dtype == "string"
    assert res_obj_str.columns[0].values == {"a": 5}

    # Nullable pandas dtypes (Int64, boolean, string) with nulls preserve counts and rules
    df_nullable = pd.DataFrame(
        {
            "count": pd.Series([10, 20, 30, 40, 50, pd.NA], dtype="Int64"),
            "active": pd.Series([True, True, True, True, True, pd.NA], dtype="boolean"),
            "tier": pd.Series(["a", "a", "a", "a", "a", pd.NA], dtype="string"),
        }
    )
    res_null = build_artifact_summary(
        df_nullable,
        uri=_uri(),
        kind="table",
        title="Nullable dtypes",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    ncols = {c.name: c for c in res_null.columns}
    assert ncols["count"].null_count == 1
    assert ncols["count"].stats is not None
    assert ncols["count"].stats.median == 30.0
    assert ncols["count"].stats.min is None
    assert ncols["active"].null_count == 1
    assert ncols["active"].values == {"True": 5}
    assert ncols["active"].stats is None
    assert ncols["tier"].null_count == 1
    assert ncols["tier"].values == {"a": 5}

    # Numeric column with only 2 distinct values repeated 5 times must NOT populate values
    # (otherwise private min/max would leak via values!)
    df_num = pd.DataFrame({"secret_score": [10] * 5 + [999] * 5})
    res_num = build_artifact_summary(
        df_num,
        uri=_uri(),
        kind="table",
        title="Numeric",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert res_num.columns[0].values is None
    assert res_num.columns[0].stats is not None
    assert res_num.columns[0].stats.min is None
    assert res_num.columns[0].stats.max is None


def test_public_vs_private_median_and_stats_thresholds():
    df_4 = pd.DataFrame({"population": [10.0, 20.0, 30.0, 40.0, None]})
    df_5 = pd.DataFrame({"population": [10.0, 20.0, 30.0, 40.0, 50.0]})

    # Public with 4 non-null: sum/mean/min/max present, median MUST be None
    pub_4 = build_artifact_summary(
        df_4,
        uri=_uri(),
        kind="table",
        title="Public 4",
        private=False,
        data_path="artifacts/0123456789abcdef/data.parquet",
        units={"population": "people"},
    ).summary
    st = pub_4.columns[0].stats
    assert pub_4.columns[0].unit == "people"
    assert st is not None
    assert st.sum == 100.0
    assert st.mean == 25.0
    assert st.median is None
    assert st.min == 10.0
    assert st.max == 40.0

    # Public with 5 non-null: all 5 stats present including median
    pub_5 = build_artifact_summary(
        df_5,
        uri=_uri(),
        kind="table",
        title="Public 5",
        private=False,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    st5 = pub_5.columns[0].stats
    assert st5 is not None
    assert st5.median == 30.0
    assert st5.min == 10.0
    assert st5.max == 50.0

    # Private with 4 non-null: stats is None
    priv_4 = build_artifact_summary(
        df_4,
        uri=_uri(),
        kind="table",
        title="Private 4",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert priv_4.columns[0].stats is None

    # Private with 5 non-null: sum/mean/median present, min/max None
    priv_5 = build_artifact_summary(
        df_5,
        uri=_uri(),
        kind="table",
        title="Private 5",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    pst5 = priv_5.columns[0].stats
    assert pst5 is not None
    assert pst5.sum == 150.0
    assert pst5.mean == 30.0
    assert pst5.median == 30.0
    assert pst5.min is None
    assert pst5.max is None


def test_column_name_sanitization_avoids_collisions():
    bad_col = "a" * 70
    df = pd.DataFrame({"column_1": [1, 2, 3, 4, 5], bad_col: [6, 7, 8, 9, 10]})
    built = build_artifact_summary(
        df,
        uri=_uri(),
        kind="table",
        title="Collision check",
        private=True,
        data_path="artifacts/0123456789abcdef/data.parquet",
    )
    assert built.column_name_map == {"column_2": bad_col}
    assert [c.name for c in built.summary.columns] == ["column_1", "column_2"]


def test_compute_top_cells_public_vs_private_tie_breaking_and_nulls():
    df = pd.DataFrame(
        {
            "zone_id": [
                "876ad8135ffffff",
                "876ad8131ffffff",
                "876ad8132ffffff",
                "876ad8133ffffff",
                "876ad8134ffffff",
                "876ad8136ffffff",
                "876ad8137ffffff",
            ],
            "population": [500.0, 500.0, 100.0, 200.0, None, 300.0, 400.0],
        }
    )

    # Private ALWAYS returns None
    assert compute_top_cells(df, ["population"], private=True) is None

    # Public returns top 5, highest first, ties broken ascending by zone_id, nulls omitted
    top = compute_top_cells(df, ["population"], private=False)
    assert top is not None
    assert len(top) == 1
    assert top[0].metric == "population"
    assert [(c.zone_id, c.value) for c in top[0].cells] == [
        ("876ad8131ffffff", 500.0),
        ("876ad8135ffffff", 500.0),
        ("876ad8137ffffff", 400.0),
        ("876ad8136ffffff", 300.0),
        ("876ad8133ffffff", 200.0),
    ]

    # Public H3ViewResult accepts top_cells; private accepts None
    pub_summary = build_artifact_summary(
        df,
        uri=_uri(),
        kind="h3_view",
        title="H3 public",
        private=False,
        data_path="artifacts/0123456789abcdef/data.parquet",
    ).summary
    assert pub_summary.geometry_type == "H3"
    # zone_id is an ID column -> no values or stats
    zone_col = next(c for c in pub_summary.columns if c.name == "zone_id")
    assert zone_col.values is None
    assert zone_col.stats is None

    H3ViewResult(
        artifact=pub_summary,
        h3_resolution=7,
        area_km2=10.0,
        cell_count=7,
        totals=[AreaTotal(metric="population", unit="people", in_area=2000.0, in_cells=2000.0)],
        top_cells=top,
        datasets=[DatasetUsed(dataset_id="worldpop-rwa-2025-100m", attribution="WorldPop")],
    )
