# Terrain profiles and line-of-sight

Geometric line-of-sight analysis answers a fast screening question: does terrain stay clear of the radio beam between two antennas under both typical and adverse atmospheric conditions? In GigaSpatial, that job belongs to `SRTMManager` and `LOSAnalyzer` in `gigaspatial.processing.elevation`.

## Elevation profiles from SRTM

An elevation profile is a sampled sequence of terrain heights and cumulative distances along the great-circle path between two points. `SRTMManager.get_elevation_profile` builds one from NASA SRTM 1-arc-second (30 m) or 3-arc-second (90 m) tiles.

Two properties of SRTM matter for every downstream model:

1. **SRTM is a surface model, not bare earth.** C-band radar reflects off partial tree canopy and buildings as well as the ground. That helps geometric screening in wooded areas, because some canopy height is already baked into the profile, though it misses narrow hedgerows and individual structures. It also affects how clutter should be handled in [ITU-R P.1812-8](p1812-and-clutter.md#why-r-0-is-recommended-on-srtm).
2. **Sampling spacing and voids.** By default, `LOSAnalyzer` and P.526 link budgets sample `num_points=200` evenly spaced points along the path. You can also request a metric `spacing_m` (for example `30.0` m, which P.1812-8 uses by default). `SRTMManager.get_elevation_profile` can linearly interpolate short SRTM voids up to a configurable `max_void_gap` (default 10 consecutive samples) rather than failing on isolated missing pixels.

## Beyond a straight line on flat terrain

Drawing a straight line on a raw elevation plot misses two physical effects that govern microwave links between towers, clinics, substations, or monitoring sites:

1. **Earth curvature and atmospheric refraction.** Earth curves away between two antennas, while vertical air-density gradients bend radio waves slightly downward. Rather than tracing a curved ray, propagation models scale Earth's radius $R_e$ by an effective Earth-radius factor $k$ and add the chord bulge $d(D - d) / (2 k R_e)$ to terrain height, where $D$ is total path length and $d$ is distance from the transmitter. Standard median conditions use $k = 4/3$, while sub-refractive conditions (`k_factor_min = 0.6` by default) bend rays upward relative to Earth and make terrain bulge more sharply.
2. **Fresnel zone clearance.** Radio energy travels in a cigar-shaped volume around the direct ray, widest at mid-span and pinching to zero at each antenna. The first Fresnel zone radius at distance $d_1$ from the transmitter and $d_2$ from the receiver is $r_1 = \sqrt{\lambda d_1 d_2 / (d_1 + d_2)}$, where $\lambda = 300 / f_{\text{MHz}}$ in `fresnel_radius`. Even when terrain sits below the direct optical ray, an obstacle intruding into the first Fresnel zone scatters energy and weakens the signal.

## Dual-state refraction in `LOSAnalyzer`

A link that clears terrain on a calm afternoon can fade out during a morning temperature inversion. `LOSAnalyzer` checks both states in one pass:

- **Median state:** 100% of the first Fresnel zone must clear effective terrain at `k_factor_median` (default `4/3`).
- **Worst-case sub-refractive state:** 60% of the first Fresnel zone must clear effective terrain at `k_factor_min` (default `0.6`).

The figure below runs `LOSAnalyzer.analyze_profile` on a synthetic 28 km path at 5.8 GHz between two 35 m masts over a gentle 2 m central rise. Under median refraction ($k = 4/3$), Earth bulge at mid-span is 11.54 m and the path clears 100% of the first Fresnel zone by +2.44 m. Under sub-refraction ($k = 0.6$), mid-span Earth bulge grows to 25.64 m and the same terrain fails 60% first Fresnel clearance by -4.05 m.

![Synthetic 28 km 5.8 GHz path profile comparing median k = 4/3 with 100% F1 against sub-refractive k = 0.6 with 60% F1](../../assets/rf-link-analysis/earth-curvature-fresnel-light.svg#only-light)
![Synthetic 28 km 5.8 GHz path profile comparing median k = 4/3 with 100% F1 against sub-refractive k = 0.6 with 60% F1](../../assets/rf-link-analysis/earth-curvature-fresnel-dark.svg#only-dark)

`LOSAnalyzerConfig` sets `extra="forbid"` so typos in configuration keys fail immediately instead of silently running defaults ([ADR 0015](../../adr/0015-rf-link-analysis-architecture.md)).

```python
from gigaspatial.processing.elevation import LOSAnalyzer, LOSAnalyzerConfig

analyzer = LOSAnalyzer(config=LOSAnalyzerConfig(k_factors="fixed"))
result = analyzer.analyze_profile(
    profile_df,
    tx_height_m=35.0,
    rx_height_m=35.0,
    frequency_mhz=5800.0,
)
print(result.passes_median_clearance, result.passes_worst_case_clearance)
```

For offline profiles without NASA Earthdata credentials, pass a DataFrame with `distance_km`, `latitude`, `longitude`, and `elevation` columns to `analyze_profile`. When you also want to filter candidate microwave hops in `ConnectionPlanner` on geometry alone, call `analyzer.as_bridge_filter(...)` (see [Microwave bridges in ConnectionPlanner](link-budgets.md#microwave-bridges-in-connectionplanner)).

## Earth radii and k-factor lookups

GigaSpatial uses two Earth radii on purpose ([ADR 0017](../../adr/0017-shared-geodesy-and-earth-radii.md)). Great-circle distances (`calculate_distance`) and road lengths in `SpatialNetwork` use 6,371,009 m, the radius osmnx uses, so network and straight-line distances agree inside one spatial network. Code implementing ITU-R recommendations (P.1812, P.526 diffraction, P.453 refractivity, `LOSAnalyzer`, and `ViewshedAnalyzer`) uses the 6,371 km radius specified in those recommendations. `SRTMManager` profile distances and RF candidate-pair screening use 6,371 km as well so they feed P.1812 and `LOSAnalyzer` consistently. The two radii differ by 9 m, or about 0.14 m per 100 km.

By default (`k_factors="fixed"`), `LOSAnalyzerConfig` uses `k_factor_median = 4/3` and `k_factor_min = 0.6`. Setting `k_factors="itu-r-p453"` derives both values from the path midpoint and length via `gigaspatial.processing.elevation.refractivity`:

- `k_factor_median` comes from `itur` ITU-R P.453 1 km refractivity data when installed, falling back to a four-zone latitude/longitude table otherwise (`tropical`, `subtropical_dry`, `temperate`, `polar`).
- `k_factor_min` steps by path length: `0.8` up to 15 km, `0.7` up to 50 km, and `0.6` beyond 50 km.

Resolved k-factors are stored on `LOSResult` (`k_factor_median`, `k_factor_min`), and combining `k_factors="itu-r-p453"` with explicit `k_factor_median` or `k_factor_min` overrides raises a validation error.

## When `LOSAnalyzer` is not enough

`LOSAnalyzer` checks geometry alone: it does not know transmit power, antenna gain, receiver sensitivity, or rain attenuation. A path that passes worst-case Fresnel clearance can still fail if the radio lacks power over a long span or fades out in tropical rain, while a low-frequency path clipped by a ridge can still close with diffraction loss. Those cases belong to [Link budgets and microwave bridges](link-budgets.md).

See the [Elevation and line-of-sight API](../../api/processing.md#elevation-and-line-of-sight-analysis) for `LOSAnalyzer`, `LOSAnalyzerConfig`, `LOSResult`, `fresnel_radius`, and `SRTMManager` signatures.
