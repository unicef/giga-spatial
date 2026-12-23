"""Build the Kigali test fixture in the saved-network layout of ADR 0005.

Reads G_small.pkl from step0.py, crops it to central Kigali, normalises the OSM
attributes as section 8 of docs/design/spatial-network.md describes, and writes
tests/data/spatial_network/kigali/{nodes.parquet, edges.parquet, network.json}.

Usage: GS_BENCH_DIR=/tmp/gs_bench python make_fixture.py [raw | speeds]

With ``raw``, it instead cuts the same box from G_large_raw.pkl, saves it to
tests/data/spatial_network/kigali_raw/ with SpatialNetwork.save, and records
what osmnx's simplify_graph makes of it in kigali_raw_osmnx.json.

With ``speeds``, it reads the committed kigali fixture, needs no benchmark data,
and records osmnx's edge speeds and travel times in kigali_osmnx_speeds.parquet.
"""
import datetime
import json
import os
import pickle
import sys

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("GS_BENCH_DIR", "/tmp/gs_bench")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "data", "spatial_network", "kigali")
BOX = (30.045, -1.965, 30.085, -1.935)  # west, south, east, north: central Kigali

SPECIAL = {"osmid", "oneway", "reversed", "length", "geometry"}


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _join(value):
    if isinstance(value, list):
        return ";".join(dict.fromkeys(str(x) for x in value))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value)


def main():
    with open(f"{ROOT}/G_small.pkl", "rb") as f:
        G = pickle.load(f)
    G = ox.truncate.truncate_graph_bbox(G, BOX, truncate_by_edge=False)

    ids = np.fromiter(G.nodes, dtype=np.int64, count=G.number_of_nodes())
    data = G.nodes
    nodes = pd.DataFrame(
        {
            "node_id": ids,
            "x": np.fromiter((data[n]["x"] for n in ids), np.float64, len(ids)),
            "y": np.fromiter((data[n]["y"] for n in ids), np.float64, len(ids)),
            "kind": pd.Categorical(["road"] * len(ids), categories=["road", "point", "split"]),
            "street_count": np.fromiter(
                (data[n].get("street_count", 0) for n in ids), np.int16, len(ids)
            ),
        }
    )

    rows = list(G.edges(keys=True, data=True))
    attrs = [r[3] for r in rows]
    text_columns = sorted({k for a in attrs for k in a} - SPECIAL)
    columns = {
        "u": np.fromiter((r[0] for r in rows), np.int64, len(rows)),
        "v": np.fromiter((r[1] for r in rows), np.int64, len(rows)),
        "key": np.fromiter((r[2] for r in rows), np.int16, len(rows)),
        "length": np.fromiter((a["length"] for a in attrs), np.float64, len(rows)),
        "kind": pd.Categorical(
            ["road"] * len(rows),
            categories=["road", "split", "connection", "point_link", "component_link", "added"],
        ),
        "osmid": [[int(x) for x in _as_list(a["osmid"])] for a in attrs],
        "oneway": [all(_as_list(a.get("oneway", False))) for a in attrs],
        "reversed": [any(_as_list(a.get("reversed", False))) for a in attrs],
    }
    for name in text_columns:
        columns[name] = pd.Categorical([_join(a.get(name)) for a in attrs])
    edges = gpd.GeoDataFrame(
        columns, geometry=[a.get("geometry") for a in attrs], crs="EPSG:4326"
    )

    os.makedirs(OUT, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(nodes, preserve_index=False),
        os.path.join(OUT, "nodes.parquet"),
        compression="zstd",
    )
    edges.to_parquet(os.path.join(OUT, "edges.parquet"), compression="zstd", index=False)
    meta = {
        "format": "gigaspatial.spatial_network",
        "format_version": 1,
        "directed": True,
        "crs": "EPSG:4326",
        "weight": "length",
        "metadata": {
            "source": "Geofabrik africa/rwanda-latest.osm.pbf, built by step0.py",
            "network_type": "drive_service (step0.py filter)",
            "simplify": True,
            "bbox": list(BOX),
        },
        "library_version": None,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(OUT, "network.json"), "w") as f:
        json.dump(meta, f, indent=2)

    size = sum(os.path.getsize(os.path.join(OUT, p)) for p in os.listdir(OUT)) / 1e3
    print(f"{len(nodes):,} nodes, {len(edges):,} edges, {size:.0f} KB in {OUT}")
    print(f"text columns: {text_columns}")


def raw():
    """The same box from the unsimplified network, saved with the library, and what osmnx simplifies it to."""
    sys.path.insert(0, REPO)
    from gigaspatial.processing.network import SpatialNetwork

    with open(f"{ROOT}/G_large_raw.pkl", "rb") as f:
        G = pickle.load(f)
    G = ox.truncate.truncate_graph_bbox(G, BOX, truncate_by_edge=False)
    folder = os.path.join(REPO, "tests", "data", "spatial_network", "kigali_raw")
    SpatialNetwork.from_networkx(G).save(folder)
    simplified = ox.simplify_graph(G)
    expected = {
        "nodes": sorted(int(n) for n in simplified.nodes),
        "edges": simplified.number_of_edges(),
        "edge_lengths": sorted(round(float(d["length"]), 6) for *_, d in simplified.edges(data=True)),
    }
    with open(os.path.join(REPO, "tests", "data", "spatial_network", "kigali_raw_osmnx.json"), "w") as f:
        json.dump(expected, f)
    size = sum(os.path.getsize(os.path.join(folder, p)) for p in os.listdir(folder)) / 1e3
    print(f"raw: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges, {size:.0f} KB in {folder}")
    print(f"osmnx simplified: {len(expected['nodes']):,} nodes, {expected['edges']:,} edges")


def speeds():
    """osmnx's speeds and travel times for the committed fixture, without and with speeds given.

    Edges whose maxspeed or highway is joined with ";" are left out: osmnx
    keeps such values as lists and cannot read the joined text.
    """
    sys.path.insert(0, REPO)
    from gigaspatial.processing.network import SpatialNetwork

    network = SpatialNetwork.load(OUT)
    edges = network.edges
    joined = edges[["highway", "maxspeed"]].apply(lambda c: c.astype(object).str.contains(";", na=False)).any(axis=1)
    table = edges.loc[~joined, ["u", "v", "key"]].reset_index(drop=True)
    keys = list(table.itertuples(index=False, name=None))
    # The arguments are repeated in tests/processing/test_spatial_network_speeds.py.
    runs = {"default": {}, "given": {"hwy_speeds": {"residential": 30, "primary": 70}, "fallback": 25}}
    for name, arguments in runs.items():
        G = ox.add_edge_travel_times(ox.add_edge_speeds(network.to_networkx(), **arguments))
        data = [G.edges[key] for key in keys]
        table[f"speed_kph_{name}"] = [float(d["speed_kph"]) for d in data]
        table[f"travel_time_{name}"] = [float(d["travel_time"]) for d in data]
    path = os.path.join(REPO, "tests", "data", "spatial_network", "kigali_osmnx_speeds.parquet")
    stored = pa.Table.from_pandas(table, preserve_index=False)
    pq.write_table(stored.replace_schema_metadata({"osmnx": ox.__version__}), path, compression="zstd")
    print(f"osmnx {ox.__version__}: {len(table):,} edges, {int(joined.sum())} joined ones left out, "
          f"{os.path.getsize(path) / 1e3:.0f} KB in {path}")


if __name__ == "__main__":
    modes = {(): main, ("raw",): raw, ("speeds",): speeds}
    mode = modes.get(tuple(sys.argv[1:]))
    sys.exit(mode() if mode else __doc__)
