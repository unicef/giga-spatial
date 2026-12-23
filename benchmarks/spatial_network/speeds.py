"""Edge speeds and travel times on Rwanda's simplified drive_service network.

Usage: speeds.py [reps]
Needs only $GS_BENCH_DIR/rwanda.osm.pbf, which step0.py downloads. The library
builds the network from it (as benchmarks/osm_roads/build_rwanda.py does), so
osmnx is not used.
"""
import os, sys, warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

from gigaspatial.handlers.osm.pbf import build_road_network

PBF = f"{ROOT}/rwanda.osm.pbf"


def main(reps):
    seconds, net = timeit(lambda: build_road_network(PBF, network_type="drive_service", simplify=True))
    edges = net.edges
    log(f"\n### Edge speeds and travel times, simplified Rwanda ({len(net):,} nodes, {len(edges):,} edges), mean of {reps}\n")
    log(f"- built by build_road_network(network_type='drive_service', simplify=True) in {seconds:.1f} s; "
        f"OSM data of {net.metadata['extract']['replication_timestamp']}")
    tagged = edges["maxspeed"].notna()
    log(f"- {tagged.sum():,} edges have a maxspeed ({tagged.mean():.1%}), with {edges['maxspeed'].nunique():,} distinct values; "
        f"{edges['highway'].nunique():,} distinct highway values\n")
    rows = []

    def add(label, fn):
        t, out = timeit(fn, reps)
        rows.append([label, f"{t:.4f}"])
        return out

    timed = add("add_edge_speeds()", net.add_edge_speeds)
    add("add_edge_speeds(fallback=4.5, use_maxspeed=False)", lambda: net.add_edge_speeds(fallback=4.5, use_maxspeed=False))
    add("add_edge_travel_times()", timed.add_edge_travel_times)
    table(["operation", "s"], rows)
    counts = ", ".join(f"{rule} {n:,}" for rule, n in timed.metadata["speeds"]["counts"].items())
    log(f"- edges by rule after add_edge_speeds(): {counts}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
