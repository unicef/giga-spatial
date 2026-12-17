# Geodesy lives in one internal module, with two Earth radii and unit-vector nearest neighbours

Status: Accepted.

Great-circle distance, line lengths, unit vectors, chord conversions, the `WGS84` constant, and `GreatCircleIndex` live in one internal module, `gigaspatial/processing/geodesy.py`. The spatial network, RF, the view generators, `EntityTable`, and the buildings engine all use it. It replaces `processing/network/geodesy.py` without a re-export, because that path was already internal ([ADR 0003](0003-public-import-paths.md)) and RF should not depend on the network package. Nothing new is exported from `gigaspatial.processing`; `calculate_distance` stays the public distance function.

Distances default to a sphere of 6,371,009 m, the radius osmnx uses for road lengths, so a great-circle distance and a road length in the same spatial network agree. Every length function takes `earth_radius_m`. Code that implements ITU-R recommendations (P.1812, P.526 diffraction, P.453 refractivity, `LOSAnalyzer`, and the viewshed) keeps the 6,371 km radius those recommendations use. So do the two distances that feed it: `SRTMManager` profile distances, which become P.1812's `d`, and RF candidate-pair screening. Both pass `earth_radius_m=6_371_000.0`. The radii differ by 9 m, about 0.14 m per 100 km.

Nearest neighbours come from a KD-tree on 3D unit vectors, wrapped in `GreatCircleIndex`, which takes `earth_radius_m` like the length functions. Chord length rises monotonically with great-circle distance, so the nearest point by chord is the nearest point on the sphere, including across the antimeridian and near the poles. `map_nearest_points`, `EntityTable.get_nearest_neighbors`, and `GoogleMSBuildingsEngine` used to build the tree on latitude and longitude in degrees, which over-weights east-west offsets away from the equator. On 2,006 Namibia schools and 152 transmission nodes, that picked a farther node for 33 schools (1.65%): 480 m farther at the median, 7,860 m at most. The unit-vector tree picked none.

## Considered options

- **Keep the degree tree and re-rank the k nearest by haversine.** Rejected: k=5 gave no mismatches on the Namibia data and k=2 or k=3 left 3, so the safe k depends on the data, and no k fixes the antimeridian.
- **Project to a local metric CRS such as UTM before building the tree.** Rejected: each input needs a CRS choice, distortion grows outside one zone, and unit vectors work for any extent.
- **One radius everywhere.** Rejected: 6,371 km in `calculate_distance` disagrees with road lengths in a spatial network, and 6,371,009 m in the ITU-R code departs from the recommendations and would move the Ofcom benchmark.
- **Keep `processing/network/geodesy.py` as a re-export.** Rejected: the path is internal, every importer is in this repository, and RF would still import from the network package.
- **Have RF candidate-pair screening call the network's `cross_set_links`.** Rejected: it would make RF import from the network package to save one short function, and RF keeps its own sort, `k` with `max_distance_km` handling, and full-sphere branch anyway.
- **Make the module public.** Rejected: users reach the behaviour through `calculate_distance`, `map_nearest_points`, `EntityTable`, and `SpatialNetwork`, and an internal module can change its interface freely.
- **Merge `LOSAnalyzer`'s chord bulge `d(D-d)/(2kRe)` with the viewshed's tangent drop `d^2/(2kRe)`.** Rejected: they are the same effective-Earth model in different reference frames, a chord between two antennas and a horizontal plane at the observer.

## Consequences

- `calculate_distance` defaults to 6,371,009 m instead of 6,371,000 m and clamps its haversine term to 1, so near-antipodal points no longer return NaN. Some nearest-neighbour IDs and distances change. Both are listed in `CHANGELOG.md`.
- `meters_to_chord` returns 2.0 at or beyond half the Earth's circumference, so a search with `max_distance >= pi * earth_radius_m` no longer drops the farthest targets.
- `LOSAnalyzer` with `k_factors="itu-r-p453"` takes the median k at the path midpoint plus a worst-case k by path length (0.8 up to 15 km, 0.7 up to 50 km, 0.6 beyond). The viewshed takes one median k at the observer. The difference stays: a viewshed has no single midpoint or path length, the median changes very little within the 30 km grid cap, and a fixed `k_factor=0.6` already gives a worst-case viewshed.
- Each ITU-R module keeps its own 6,371 km constant, and `p1812.py` stays standalone ([ADR 0016](0016-rf-p1812-clutter-and-viewshed.md)).
