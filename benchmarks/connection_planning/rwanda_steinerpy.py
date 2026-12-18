"""Benchmark one Rwanda STP export with SteinerPy 1.1.0 (optional benchmark dependency).

    PYTHONPATH=. python benchmarks/connection_planning/rwanda_steinerpy.py rwanda_100.stp gurobi
"""

import argparse
import json
import math
import os
import resource
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__":
    for name in ("STEINERPY_REDUCE_JOBS", "STEINERPY_SEP_THREADS", "STEINERPY_ASCENT_JOBS",
                 "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from steinerpy import Problem, mathematical_model

from gigaspatial.processing.network.algorithms import Graph
from gigaspatial.processing.network.planning import _dual_ascent, _shortest_path_edges, _steiner_edges, _Tree


def read_stp(path):
    graph, terminals = nx.Graph(), []
    with path.open() as lines:
        for line in lines:
            fields = line.split()
            if fields[:1] == ["Nodes"]:
                graph.add_nodes_from(range(1, int(fields[1]) + 1))
            elif fields[:1] == ["E"]:
                graph.add_edge(int(fields[1]), int(fields[2]), weight=float(fields[3]))
            elif fields[:1] == ["T"]:
                terminals.append(int(fields[1]))
    return graph, terminals


def planner_start(problem):
    graph = problem.graph
    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    terminals = np.array([index[node] for node in problem.terminal_groups[0]])
    matrix = csr_matrix(nx.to_scipy_sparse_array(graph, nodelist=nodes, weight="weight", format="csr"))
    matrix.sort_indices()
    rows = np.repeat(np.arange(len(nodes)), np.diff(matrix.indptr))
    keys = rows * len(nodes) + matrix.indices
    view = Graph(matrix, keys, np.arange(len(keys)), matrix.data, len(nodes))
    lower, complete = _dual_ascent(view, terminals[0], terminals[1:], math.inf)
    assert complete
    best_cost, best_edges = math.inf, []
    for method in ("shortest_path", "steiner"):
        if method == "shortest_path":
            a, b, _ = _shortest_path_edges(view, terminals[1:], terminals[:1])
        else:
            a, b = _steiner_edges(view, np.unique(terminals))
        tree = _Tree(view, a, b, terminals)
        tree.search(time.perf_counter() + 30)
        edges = [(nodes[u], nodes[v]) for u, v in zip(*tree.edges())]
        cost = math.fsum(graph.edges[e]["weight"] for e in edges)
        if cost < best_cost:
            best_cost, best_edges = cost, edges
    return lower, best_edges


def checked_tree(problem, graph, terminals, edges):
    cost = math.fsum(problem.graph.edges[e]["weight"] for e in edges)
    reduced, original, value, _ = problem._finalize_exact_incumbent(edges, cost, math.inf)
    tree = graph.edge_subgraph(original)
    assert set(terminals) <= nx.node_connected_component(tree, terminals[0])
    assert math.isclose(tree.size(weight="weight"), value, rel_tol=1e-10)
    return reduced, value


def run(path, solver, seconds, wall_limit, memory_gib):
    start = time.perf_counter()

    def peak_gib():
        scale = 2**30 if sys.platform == "darwin" else 2**20
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale

    def report(event, **data):
        result = dict(event=event, wall_s=time.perf_counter() - start, peak_GiB=peak_gib(), **data)
        print(json.dumps(result), flush=True)

    def guard():
        while True:
            time.sleep(0.25)
            if peak_gib() > memory_gib:
                report("memory limit")
                os._exit(1)
            if time.perf_counter() - start > wall_limit:
                report("wall limit")
                os._exit(1)

    threading.Thread(target=guard, daemon=True).start()
    graph, terminals = read_stp(path)
    problem = Problem(graph, terminals=terminals, preprocess=True, heavy=True).implementation
    lower, edges = planner_start(problem)
    edges, upper = checked_tree(problem, graph, terminals, edges)
    fixed = problem._fixed_cost()
    report("planner start", upper_m=upper, lower_m=lower + fixed)
    arcs = set(nx.bfs_edges(problem.graph.edge_subgraph(edges), problem.roots[0]))
    assert len(arcs) == len(edges)
    undirected = arcs | {(v, u) for u, v in arcs}
    gurobi = solver == "gurobi"
    build = mathematical_model.build_model_gurobi if gurobi else mathematical_model.build_model
    model, x, y1, y2, z = build(problem, time_limit=seconds, threads=1)
    if gurobi:
        import gurobipy as gp

        model.Params.MIPGap = 0
        total = gp.quicksum
    else:
        os.environ["STEINERPY_LP_CUT_ROUNDS"] = "0"
        model.setOptionValue("mip_rel_gap", 0)
        total = model.qsum
    model.addConstr(total(problem.graph.edges[e]["weight"] * v for e, v in x.items()) >= lower - 0.001)
    starts = [(x, [e in undirected for e in x]), (y1, [a in arcs for a in y1]),
              (y2, [a in arcs for _, a in y2]), (z, [1] * len(z))]
    if gurobi:
        for variables, values in starts:
            model.setAttr("Start", list(variables.values()), values)
        solve = mathematical_model.run_model_gurobi
    else:
        import highspy

        indices = np.array([v.index for variables, _ in starts for v in variables.values()], dtype=np.int32)
        values = np.array([value for _, group in starts for value in group], dtype=float)
        assert model.setSolution(len(indices), indices, values) == highspy.HighsStatus.kOk
        solve = mathematical_model.run_model
    _, _, _, selected, status = solve(model, problem, x, y2, z, return_status=True)
    if selected:
        _, candidate = checked_tree(problem, graph, terminals, selected)
        upper = min(upper, candidate)
    bound = model.ObjBound if gurobi else model.getInfo().mip_dual_bound
    native_gap = None
    if selected:
        gap = model.MIPGap if gurobi else model.getInfo().mip_gap
        native_gap = gap if math.isfinite(gap) else None
    lower = (max(lower, bound) if math.isfinite(bound) else lower) + fixed
    if lower > upper + 0.01:
        raise ValueError("Solver bound exceeds the verified tree length")
    report(status, upper_m=upper, lower_m=lower, full_gap=max(0.0, upper - lower) / upper,
           native_mip_gap=native_gap,
           backend_status=str(model.Status if gurobi else model.getModelStatus()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stp", type=Path)
    parser.add_argument("solver", choices=["highs", "gurobi"])
    parser.add_argument("--time-limit", type=int, default=120, help="solver seconds")
    parser.add_argument("--wall-limit", type=float, default=285, help="end-to-end seconds")
    parser.add_argument("--memory-gib", type=float, default=3.5, help="peak process RSS guard")
    args = parser.parse_args()
    run(args.stp, args.solver, args.time_limit, args.wall_limit, args.memory_gib)
