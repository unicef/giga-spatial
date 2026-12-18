# Terrain and RF: concepts and methods

GigaSpatial splits terrain geometry and radio propagation across two lazy-loaded subpackages:

- `gigaspatial.processing.elevation` extracts SRTM elevation profiles, checks dual-state line-of-sight and Fresnel clearance (`LOSAnalyzer`), looks up ITU-R P.453 refractivity k-factors, and computes pure-NumPy single-observer viewsheds (`ViewshedAnalyzer`). It stays free of land-cover and clutter handlers.
- `gigaspatial.processing.rf` computes path loss, link budgets, and annual availability (`LinkBudgetAnalyzer`, `p1812_path_loss`), builds terrain-plus-clutter profiles (`PathProfileBuilder`), and supplies clutter sources (`RasterClutterSource`, `CallableClutterSource`, `GlobalStackClutterSource`).

This section explains how those models work, when to choose one over another, and where terrain data or model assumptions break down. It is written for geospatial analysts, data scientists, and infrastructure planners using Python, pandas, and geopandas, with no radio-engineering background assumed. For signatures, parameter bounds, and defaults, see the [RF link analysis API](../../api/rf.md) and [Elevation and line-of-sight API](../../api/processing.md#elevation-and-line-of-sight-analysis).

## How the pieces fit together

Both subpackages standardize on `frequency_mhz` for carrier frequency and use the 6,371 km Earth radius from the ITU-R recommendations (see [Earth radii](terrain-and-los.md#earth-radii-and-k-factor-lookups)). Pure-NumPy propagation math runs offline with no extra dependencies; installing `giga-spatial[rf]` (or `[elevation]`) adds `itur` for ITU-R P.676 gaseous absorption, P.837 rainfall rates, and P.453 refractivity gradients.

```mermaid
flowchart LR
    S["SRTMManager\n(elevation profiles)"] --> L["LOSAnalyzer\n(dual-state Fresnel clearance)"]
    S --> V["ViewshedAnalyzer\n(single-observer visibility grid)"]
    S --> PB["PathProfileBuilder\n(profile + optional clutter)"]
    L --> B["LinkBudgetAnalyzer\n(P.526 or P.1812, fade margin, availability)"]
    PB --> B
    L -->|"as_bridge_filter()"| C["ConnectionPlanner\n(feasible microwave bridges)"]
    B -->|"as_bridge_filter()"| C
```

`ConnectionPlanner` in `gigaspatial.processing.network` never imports `elevation` or `rf`. Instead, it accepts a generic `bridge_filter` callable over candidate bridges, and both `LOSAnalyzer` and `LinkBudgetAnalyzer` expose `.as_bridge_filter(...)` to produce one ([ADR 0015](../../adr/0015-rf-link-analysis-architecture.md)).

## Choosing the right tool

| Question | Tool | Package | Offline mode |
|---|---|---|---|
| Sample terrain height along a path | `SRTMManager.get_elevation_profile` | `processing.elevation` | Local `.hgt` tiles |
| Screen geometric and Fresnel clearance for a link | `LOSAnalyzer` | `processing.elevation` | `analyze_profile(df, ...)` |
| Map visible area and required mast heights around one tower | `ViewshedAnalyzer` | `processing.elevation` | `analyze_grid(dem, ...)` |
| Estimate link budget, fade margin, and rain/multipath availability | `LinkBudgetAnalyzer` (`propagation_model="itu_p526"`) | `processing.rf` | `analyze_profile(df, ...)` |
| Model 30 MHz to 6 GHz path loss with ducting, troposcatter, or clutter | `LinkBudgetAnalyzer` (`propagation_model="p1812"`) or `p1812_path_loss` | `processing.rf` | `analyze_profile(df, ...)` or 1D NumPy arrays |
| Filter straight-line microwave bridges across disconnected road components | `as_bridge_filter` with `ConnectionPlanner` | `processing.elevation` or `processing.rf` | Custom `SRTMManager` with local tiles |

Online calls (`SRTMManager`, `LOSAnalyzer.analyze`, `ViewshedAnalyzer.analyze`, `LinkBudgetAnalyzer.analyze`, `analyze_pairs`, `analyze_point_sets`) download NASA SRTM tiles on demand when tiles are not already cached locally, which requires NASA Earthdata credentials (`EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD`). Offline methods (`analyze_profile`, `analyze_grid`, `p1812_path_loss`) run on any array or table you supply.

## Contents

1. Overview and tool choice: this page.
2. [Terrain profiles and line-of-sight](terrain-and-los.md): SRTM surface-model profiles, Earth curvature and dual-state refraction, Fresnel zone clearance, the two Earth radii, and `LOSAnalyzer`.
3. [Viewsheds](viewsheds.md): single-observer geometric and Fresnel viewsheds, local Azimuthal Equidistant grids, optional clutter, scale caps, and point sampling.
4. [Link budgets and microwave bridges](link-budgets.md): ITU-R P.526-15 diffraction, clear-air loss vs. rain and multipath outage, three-tier verdicts, optional `itur`, batch screening, `ConnectionPlanner` bridge filtering, and four worked scenarios.
5. [ITU-R P.1812-8 and clutter](p1812-and-clutter.md): when to switch from P.526 to P.1812-8, `PathProfileBuilder`, why `R = 0` is recommended on SRTM, custom clutter sources, and the experimental global clutter stack.
6. [Accuracy, speed, and pitfalls](accuracy-and-pitfalls.md): ITU-R SG3 numerical parity, single-core timings, UK Ofcom field accuracy, and known limitations.

## Where to go next

- API reference: [RF link analysis API](../../api/rf.md), [Elevation and line-of-sight API](../../api/processing.md#elevation-and-line-of-sight-analysis), and [Connection planning API](../../api/network.md#connection-planning).
- Architecture records: [ADR 0015](../../adr/0015-rf-link-analysis-architecture.md), [ADR 0016](../../adr/0016-rf-p1812-clutter-and-viewshed.md), and [ADR 0017](../../adr/0017-shared-geodesy-and-earth-radii.md).
