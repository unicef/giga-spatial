# Edge speeds and travel times are native columns, and `travel_time` always adds up

`SpatialNetwork` gets `add_edge_speeds()` and `add_edge_travel_times()` in v0.15.0, so time-weighted routing no longer needs networkx or osmnx. They write osmnx's columns, `speed_kph` (km/h) and `travel_time` (seconds), and follow osmnx's order for filling in missing speeds. The library treats `travel_time` as additive, as it treats `length`: joining edges sums it and splitting an edge shares it by length, whichever column is the network's default weight.

Before this, the library averaged a column named `travel_time` when it joined edges, and copied it to both pieces when it split one, unless it was the network's weight. With speeds of 30 and 50 km/h on the unsimplified Kigali fixture, `simplify()` reduced the total from 34,384 s to 9,490 s. After `insert_points()`, both pieces of a split road carried the whole road's time. Neither raised an error, so the only sign was wrong travel times.

This reverses the deferral of travel speeds in the [spatial networks design](../design/spatial-network.md). The full contract is in its section on edge speeds and travel times.

## Considered options

- **Documenting "compute travel times last".** Rejected: a wrong order gives plausible numbers and no error.
- **Computing travel times on each call and never storing them.** Rejected: every method takes a weight column, and a stored column is what osmnx, networkx, and Parquet readers expect.
- **Making `travel_time` the default weight once it exists.** Rejected: `max_distance=5000` would change from 5 km to 5,000 seconds without the call changing. Time-weighted routing always names `weight="travel_time"`.
- **Calling osmnx.** Rejected: it stays an optional dependency, and it cannot read this library's networks. `simplify()` and `save()` store differing tags as `"50;60"`, which osmnx 2.2.0 treats as missing.
- **Taking the first type of a joined `highway` value, as osmnx does.** Rejected: `simplify()` joins each direction of a two-way road separately. On the Kigali fixture, all 18 joined edges with a reverse twin list their types in the opposite order, so the two directions could get different speeds. A joined type gets the mean of its types' speeds instead.
- **A combined method for both steps.** Rejected: chaining the two is one line, and separate steps let users check or replace speeds before computing times.
- **A built-in table of typical speeds.** Rejected: they vary by country. When a network has no usable `maxspeed` and the caller gives no speeds, the method raises.
- **Giving new connections a time equal to their length**, as other weights get. Rejected: that is 1 m/s, or 3.6 km/h, whatever the network is for. New edges have no speed or time until the two methods run again, and routing by time raises until then.

## Consequences

- `travel_time` is a reserved name for seconds. A user's own column with that name is now summed by `simplify()`, not averaged.
- `simplify()` sets `speed_kph` on a joined edge to its length divided by its time, so the two columns agree. A length-weighted mean of speeds was up to 2.5 km/h off on the Kigali fixture.
- Results can differ from osmnx for joined tags, joined road types, values in knots (osmnx 2.2.0 reads `"5 knots"` as 5 km/h), a `maxspeed` of 0, and road types in `hwy_speeds` that the network does not have. osmnx counts those types in the overall mean; this library ignores them.
- `travel_time` depends only on `length` and `speed_kph`. Slope-adjusted speeds can be added later by writing `speed_kph`. They will need a directed network, because an undirected one has a single row, and so a single speed, for both directions.
- Travel times are free-flow and usually optimistic. On the Kigali fixture 87% of edges have no `maxspeed`, so `metadata["speeds"]` records how many speeds came from each rule.
- The table of country-specific limits, such as `DE:urban`, is copied from osmnx, so `NOTICE` must carry its MIT licence and provenance in the pull request that adds the table.
- The stored columns are ordinary numbers, so neither the storage format version nor the OSM builder's `BUILD_VERSION` changes.
