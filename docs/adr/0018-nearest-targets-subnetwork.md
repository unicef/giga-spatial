# The subnetwork from origins to their nearest targets is a union of shortest paths

`SpatialNetwork.nearest_targets_subnetwork` answers "which roads take each origin to its `k` nearest targets within `max_distance`?". The result is the union of one shortest path per selected origin-target pair, not a Steiner tree, so every selected pair keeps the network distance it was selected by and `max_distance` still holds inside the result. A Steiner tree breaks that: with edges `r-t1` = 100, `r-t2` = 100, and `t1-t2` = 10, both of the planner's Steiner methods cost 110 but put `t2` at 110 from `r`, past a limit of 100. The union costs 200 and keeps both targets at 100.

It is a method of its own because `ConnectionPlanner` and `connecting_subnetwork` treat all roots as one and ignore directions ([ADR 0008](0008-connection-planning.md)). Here each origin makes its own selection, and one-way roads count. The arguments are called origins and targets, as in `nearest_by_network` and `distance_table`, because a root is by definition part of one existing network.

## Contract

```python
network.nearest_targets_subnetwork(
    origins, targets, k=1, max_distance=None,
    weight=None, directed=None, simplify=True, return_pairs=False,
)
```

- **Selection.** Each origin gets at most `k` targets, nearest first. Ties go to the target that comes first in the network's node order, for every `k`, so raising `k` only adds targets. An origin is never its own target. Distances are compared exactly, without a tolerance.
- **`k=None`** selects every target within `max_distance`, and raises `ValueError` when `max_distance` is also `None`. `max_distance=np.inf` asks for every reachable target explicitly.
- **`max_distance`** is inclusive. `None` means no limit, and `np.inf` is allowed. Negative values and NaN raise `ValueError`, as does `k < 1`.
- **Weight.** One edge column chooses the paths, ranks the targets, and sets the units of `max_distance`. With `weight="cost"`, `max_distance=5000` is 5,000 units of cost, not metres.
- **Direction.** Paths run from origin to target. The search respects one-way roads when the network is directed, unless `directed=False`, and the returned network is directed exactly when the search was.
- **Nodes.** Every origin is kept, and one that reaches no target has no paths of its own. Targets that no origin selected are left out, unless a selected path passes through one, which takes a tie across zero-weight edges. A target selected by several origins, and an edge shared by several paths, appear once.
- **`simplify=True`** contracts the result to the origins, the selected targets, and the nodes where paths branch, and adds up `length` and the weight column. The ends of `component_link` and `bridge` edges are also passed to `simplify()` in `keep`, so a link across a gap stays an edge of its own kind. Nodes of kind `point` and `split` on a path also stay, because `simplify()` never removes them. `SpatialNetwork.simplify()` itself does not change. `simplify=False` returns the original edges with their attributes.
- **`return_pairs=True`** returns `(network, pairs)`. `pairs` has the columns `origin`, `target`, and `distance`, sorted by origin and then nearest first. Origins without a target have no rows. When nothing is selected, it is an empty DataFrame with the same three columns.
- **IDs.** Repeated IDs count once and unknown IDs raise `KeyError`. Empty `targets` returns the origins without edges, and empty `origins` returns an empty network. Between equally short paths one is kept, and which one is unspecified.

## Considered options

- **A Steiner tree over the selected targets.** Rejected: it is shorter in total, but it can take a target past `max_distance`, as above. To share cost, pass the selected targets to `ConnectionPlanner` as terminals, which gives up the per-pair distance.
- **`k` targets or pairs over all origins.** Rejected: one dense area could use up the whole selection and leave other origins with nothing.
- **New options on `connecting_subnetwork`.** Rejected: it is documented as the network of `ConnectionPlanner.plan`, undirected and with all roots as one, and this result is neither.
- **A method on `ConnectionPlanner` that returns a `ConnectionPlan`.** Rejected: a plan's cost, bound, gap, and `improve()` describe one shared plan, and nothing shared is minimised here.
- **Reusing `nearest_by_network` for `k=1`.** Rejected: its single search from all targets breaks ties differently from `k > 1`, and an origin that is also a target finds itself at distance 0. `nearest_by_network` keeps its behaviour.
- **Keeping every target tied at the k-th distance.** Rejected: the number of targets per origin would no longer be bounded by `k`.
- **Bridge options.** Rejected: the planner prices its bridges as part of a shared plan. Here, run `connect_components(max_distance=...)` first and the links are ordinary edges.
- **Minimising one column under a limit on another**, such as the cheapest path under 5 km. Rejected: that is the constrained shortest path problem, which is NP-hard.

## Consequences

- The result can contain cycles and separate parts, and it can be longer in total than a connection plan for the same points, as in the example above.
- Contracting adds lengths up in another order, so a distance measured again inside the result can differ from the one in `pairs` by a rounding error. `pairs` holds the distances that were compared with `max_distance`.
- In a directed result, a two-way road used in one direction appears in that direction only, so the way back may be missing. Searching from targets to origins is not offered. It can be added later without changing this contract.
- Each origin needs its own Dijkstra search, where `nearest_by_network(k=1)` needs one search in total. On Rwanda's roads a search takes about 25 ms per origin without a limit and about 0.8 ms within 5 km ([measured times](../concepts/spatial-networks/performance.md)), so the docstring should recommend setting `max_distance`.
- `k` counts the choices of an origin and is not a capacity: any number of origins may select the same target. Capacities, demands, prizes, and budgets stay inputs of `ConnectionPlanner`, as ADR 0008 plans, and are never added here.
