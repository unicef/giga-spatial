# Link budgets and microwave bridges

Geometric clearance tells you whether terrain stays out of the beam, not whether the radio can close the link. `LinkBudgetAnalyzer` in `gigaspatial.processing.rf` composes `LOSAnalyzer` with hardware parameters (`RadioConfig`) and propagation models to compute path loss, received signal level, fade margin, annual availability, and a three-tier verdict (`"clear"`, `"marginal"`, or `"blocked"`).

By default (`propagation_model="itu_p526"`), `LinkBudgetAnalyzer` uses pure-NumPy ITU-R P.525 free-space loss, P.526-15 terrain diffraction (`"delta_bullington"` by default, or `"knife_edge"`), P.838 rain attenuation, and P.530 multipath and rain outage. For 30 MHz to 6 GHz paths where ducting, troposcatter, or explicit clutter matters, you can switch to `propagation_model="p1812"` (see [ITU-R P.1812-8 and clutter](p1812-and-clutter.md)).

## Clear-air loss vs. outage probability

`LinkBudgetAnalyzer` separates steady clear-air losses from statistical fade outages so rain is never double-counted ([ADR 0015](../../adr/0015-rf-link-analysis-architecture.md)):

- **Clear-air path loss (`path_loss_db`):** under `"itu_p526"`, the sum of ITU-R P.525 free-space path loss (`fspl_db`), ITU-R P.526-15 terrain diffraction (`diffraction_loss_db`), and optional ITU-R P.676 gaseous absorption (`gas_loss_db`).
- **Received power and fade margin:** `rx_power_dbm` adds antenna gains (`tx_gain_dbi`, `rx_gain_dbi`) to `tx_power_dbm` and subtracts feeder losses (`tx_loss_db`, `rx_loss_db`) and `path_loss_db`. Subtracting `rx_sensitivity_dbm` gives `fade_margin_db`, the headroom available to survive atmospheric fading.
- **Annual availability (`availability_pct`):** ITU-R P.838 and P.530 compute the rain attenuation exceeded 0.01% of the year (`rain_loss_001_db`), then compare `fade_margin_db` against that rain attenuation and P.530 multipath fading to estimate outage probabilities `p_rain` and `p_multipath` and overall annual availability.

## Three-tier status verdicts

Every single-link evaluation assigns one of three `status` values:

- `"blocked"`: `fade_margin_db` is below zero, so the link cannot close even in clear air.
- `"clear"`: `fade_margin_db` meets `min_fade_margin_db` (default 10.0 dB), `availability_pct` meets `target_availability_pct` (default 99.9%), and `passes_worst_case_clearance` on `los_result` is `True`.
- `"marginal"`: `fade_margin_db` is non-negative when at least one `"clear"` condition fails. A diffracted non-line-of-sight link can close as `"marginal"`, never `"clear"`.

## Four worked scenarios

The four tabs below are synthetic scenarios evaluated with `LinkBudgetAnalyzer.analyze_profile` (with `include_gas=True` and `include_rain=True`). Together they show how geometric line-of-sight and the full link budget diverge across frequency, distance, climate, and terrain.

=== "A: 5.8 GHz, 12 km"

    ![Illustrative synthetic 5.8 GHz 12 km clear path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-a-light.svg#only-light)
    ![Illustrative synthetic 5.8 GHz 12 km clear path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-a-dark.svg#only-dark)

    Synthetic 5.8 GHz link between a 20 m tower and a 15 m clinic mast across smooth 12 km terrain (23.0 dBm TX, 23.0 dBi antennas, 1.5 dB feeder loss per end, -82.0 dBm sensitivity). Worst-case clearance stays positive by +4.94 m at 7.2 km, diffraction loss is 0.0 dB, clear-air path loss is 129.41 dB, fade margin is +18.59 dB, and availability is 99.99876%, so `status` is `"clear"`.

=== "B: 18 GHz rain, 18 km"

    ![Illustrative synthetic 18 GHz 18 km rain-limited path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-b-light.svg#only-light)
    ![Illustrative synthetic 18 GHz 18 km rain-limited path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-b-dark.svg#only-dark)

    Synthetic 18 GHz link across an open 18 km tropical path between two 25 m masts (20.0 dBm TX, 34.0 dBi dishes, 1.5 dB feeder loss per end, -75.0 dBm sensitivity). Geometric clearance passes by +5.21 m at 9.0 km and clear-air fade margin is +16.31 dB, yet 62.84 dB of 0.01% rain attenuation pulls annual availability down to 99.77192% (below the 99.9% target), leaving `status` at `"marginal"`.

=== "C: 5.8 GHz, 35 km"

    ![Illustrative synthetic 5.8 GHz 35 km power-blocked path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-c-light.svg#only-light)
    ![Illustrative synthetic 5.8 GHz 35 km power-blocked path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-c-dark.svg#only-dark)

    Synthetic 5.8 GHz link across a 35 km valley between 25 m masts at two remote substations (20.0 dBm TX, 17.0 dBi antennas, 1.5 dB feeder loss per end, -82.0 dBm sensitivity). Terrain clears the worst-case Fresnel boundary by +17.21 m at 17.5 km, yet 138.60 dB of free-space loss and 0.33 dB of gas loss leave received power at -87.92 dBm (-5.92 dB fade margin), so `status` is `"blocked"`.

=== "D: 900 MHz ridge, 15 km"

    ![Illustrative synthetic 900 MHz 15 km ridge-diffracted path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-d-light.svg#only-light)
    ![Illustrative synthetic 900 MHz 15 km ridge-diffracted path profile and link budget waterfall](../../assets/rf-link-analysis/scenario-d-dark.svg#only-dark)

    Synthetic 900 MHz link across a 15 km path between 30 m masts where a ridge crest at 6.8 km rises above the direct line of sight (33.0 dBm TX, 12.0 dBi antennas, 2.0 dB feeder loss per end, -95.0 dBm sensitivity). `LOSAnalyzer` fails the path (-38.41 m worst-case margin), yet at 900 MHz delta-Bullington diffraction loss is 19.10 dB, received power reaches -81.23 dBm (+13.77 dB fade margin, 99.99932% availability), and the link closes as `"marginal"`.

## Optional `itur` and tri-state atmospheric flags

All core propagation formulas run in pure NumPy with no extra dependencies. Installing `giga-spatial[rf]` adds `itur` for ITU-R P.676 gaseous absorption, P.837 rainfall rates, and P.453 refractivity gradients.

`LinkBudgetConfig` controls atmospheric lookups with two tri-state flags, `include_gas` and `include_rain`:

- `None` (default): use `itur` (or an explicit `rain_rate_mm_hr`) when available and skip otherwise.
- `True`: require the term and raise `ImportError` with an install hint if `itur` (and any explicit `rain_rate_mm_hr`) is missing.
- `False`: skip even when `itur` is installed.

Skipped terms are recorded as `None` on `LinkBudgetResult` (`NaN` in batch GeoDataFrames) rather than `0.0`, so missing weather data is never mistaken for a negligible loss. When rain is skipped, `metadata["availability_multipath_only"]` is set to `True`, and links at 10 GHz (10,000 MHz) and above emit a `UserWarning`.

```python
from gigaspatial.processing.rf import LinkBudgetAnalyzer, RadioConfig

radio = RadioConfig(
    frequency_mhz=5800.0,
    tx_power_dbm=23.0,
    tx_gain_dbi=23.0,
    rx_gain_dbi=23.0,
    tx_loss_db=1.5,
    rx_loss_db=1.5,
    rx_sensitivity_dbm=-82.0,
)
analyzer = LinkBudgetAnalyzer()
result = analyzer.analyze_profile(profile_df, radio=radio, tx_height_m=20.0, rx_height_m=15.0)
print(result.summary())
```

## Batch screening and microwave bridges

For many links at once, `LinkBudgetAnalyzer` offers two batch methods:

- `analyze_pairs` evaluates an explicit table of origin-to-target links.
- `analyze_point_sets` screens candidate pairs between two GeoDataFrames (`origins` as transmitters, `targets` as receivers) within `max_distance_km` and up to `k` nearest targets per origin, using unit-vector nearest-neighbor search on the 6,371 km sphere ([ADR 0017](../../adr/0017-shared-geodesy-and-earth-radii.md)).

Both return a WGS84 (`EPSG:4326`) `GeoDataFrame` with `LineString` geometries keyed by `origin_id` and `target_id`. Pass `on_error="row"` instead of the default `"raise"` when you want per-profile `ValueError`s recorded as `status="error"` rows rather than aborting the batch.

### Microwave bridges in `ConnectionPlanner`

When road networks have disconnected components, `ConnectionPlanner` can offer straight-line bridges across the gaps. To keep `gigaspatial.processing.network` decoupled from terrain and RF code, `ConnectionPlanner` takes a generic `bridge_filter(candidates_df) -> bool array` callback ([ADR 0015](../../adr/0015-rf-link-analysis-architecture.md)).

Both `LOSAnalyzer.as_bridge_filter(...)` (geometric screening) and `LinkBudgetAnalyzer.as_bridge_filter(...)` (full link budget, with `allow_marginal=False` or `True`) return a compatible callable you can pass straight into `ConnectionPlanner(..., bridge_filter=bridge_filter)`. Unlike batch table methods, `as_bridge_filter` raises `ValueError` if any candidate link fails to evaluate so broken terrain profiles never pass or fail silently.

See the [RF link analysis API](../../api/rf.md#link-budget-analyzer) and [Connection planning API](../../api/network.md#connection-planning) for full signatures.
