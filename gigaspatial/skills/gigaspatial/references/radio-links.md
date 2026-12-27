# Radio links and line of sight

Terrain access and line-of-sight classes live in `gigaspatial.processing.elevation`. Radio propagation and link-budget classes live in `gigaspatial.processing.rf`. Neither subpackage is re-exported at the top level of `gigaspatial`.

The core package runs elevation profiles, line of sight, ITU-R P.526-15 diffraction, ITU-R P.1812-8 propagation, P.530 multipath outage, and viewsheds offline. Optional ITU-R digital maps (P.453 refractivity, P.676 gaseous absorption, and P.837 rainfall rate) need `pip install "giga-spatial[rf]"` (which installs `itur`).

## Pick a propagation model

| Model | `propagation_model` | Frequency range | Notes |
| --- | --- | --- | --- |
| ITU-R P.525 + P.526-15 | `"itu_p526"` (default) | 30 MHz to 1,000 GHz | Point-to-point microwave backhaul; delta-Bullington diffraction |
| ITU-R P.1812-8 | `"p1812"` | 30 to 6,000 MHz | Sub-6 GHz links; linear `"H"` or `"V"` polarization, antenna heights 1 to 3,000 m |

## Get SRTM elevation tiles

SRTM 1-arc-second (30 m) tiles come from NASA LP DAAC as `.hgt.zip` files. Downloading tiles requires an Earthdata Login account set in `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` before importing `gigaspatial`.

```python
from gigaspatial import LocalDataStore, NasaSRTMHandler

store = LocalDataStore(base_path="data")
handler = NasaSRTMHandler(data_store=store)
tiles = handler.load_data("RWA")
```

When tiles are already stored in a folder such as `data/elevation/srtm`, pass `downloader=False` to `SRTMManager` so missing tiles raise `FileNotFoundError` instead of contacting NASA.

## Evaluate a single link offline

This runs offline on a folder of `.hgt.zip` tiles in `data/elevation/srtm`.

```python
from gigaspatial import LocalDataStore
from gigaspatial.processing.elevation import SRTMManager
from gigaspatial.processing.rf import LinkBudgetAnalyzer, LinkBudgetConfig, RadioConfig

store = LocalDataStore(base_path="data")
elevation = SRTMManager(
    srtm_directory="elevation/srtm",
    downloader=False,
    data_store=store,
)
radio = RadioConfig(
    frequency_mhz=5800.0,
    tx_power_dbm=23.0,
    tx_gain_dbi=25.0,
    rx_gain_dbi=25.0,
    rx_sensitivity_dbm=-80.0,
    polarization="V",
)
config = LinkBudgetConfig(propagation_model="itu_p526")
analyzer = LinkBudgetAnalyzer.from_manager(elevation, config=config)

link = analyzer.analyze(
    start_lat=-1.9658,
    start_lon=30.0392,
    end_lat=-1.9500,
    end_lon=30.0600,
    radio=radio,
    tx_height_m=20.0,
    rx_height_m=15.0,
)
print(link.status, link.path_loss_db, link.fade_margin_db, link.availability_pct)
print(link.los_result.is_visual_los, link.metadata["availability_multipath_only"])
```

- For sub-6 GHz links with ITU-R P.1812-8, set `LinkBudgetConfig(propagation_model="p1812", p1812_time_pct=50.0, p1812_location_pct=50.0)`. P.1812 samples the profile at `spacing_m=30.0` by default; `"itu_p526"` uses `num_points=200`.
- `link.los_result.profile` is a table of terrain heights, Earth curvature corrections, clearances, and first-Fresnel margins along `distance_km`.
- Check `link.metadata` for `gas_skipped`, `rain_skipped`, `availability_multipath_only`, `geoclimatic_source`, and (under P.1812) `dn_source`.

## Batch links, bridges, geometric LOS, and viewsheds

```python
from gigaspatial import ConnectionPlanner, LocalDataStore, SpatialNetwork, read_dataset
from gigaspatial.processing.elevation import LOSAnalyzer, SRTMManager, ViewshedAnalyzer
from gigaspatial.processing.rf import LinkBudgetAnalyzer, RadioConfig

store = LocalDataStore(base_path="data")
elevation = SRTMManager("elevation/srtm", downloader=False, data_store=store)
radio = RadioConfig(
    frequency_mhz=5800.0,
    tx_power_dbm=23.0,
    tx_gain_dbi=25.0,
    rx_gain_dbi=25.0,
    rx_sensitivity_dbm=-80.0,
)

analyzer = LinkBudgetAnalyzer.from_manager(elevation)
schools = read_dataset("schools.csv", data_store=store)
towers = read_dataset("towers.csv", data_store=store)
links = analyzer.analyze_point_sets(
    schools,
    towers,
    radio=radio,
    max_distance_km=25.0,
    k=3,
    tx_height_m=15.0,
    rx_height_m=30.0,
)

# Pass a link-budget bridge filter into ConnectionPlanner
roads = SpatialNetwork.load("roads/kigali", data_store=store)
planner = ConnectionPlanner(
    roads,
    terminals=school_ids,
    roots=tower_ids,
    bridge_cost=5.0,
    bridge_max_distance=10000.0,
    bridge_filter=analyzer.as_bridge_filter(radio=radio, tx_height_m=15.0, rx_height_m=30.0),
)

# Geometric line of sight only, or a single-observer viewshed
los = LOSAnalyzer.from_manager(elevation).analyze(
    -1.9658, 30.0392, -1.9500, 30.0600, tx_height_m=20.0, rx_height_m=15.0, frequency_mhz=5800.0
)
viewshed = ViewshedAnalyzer.from_manager(elevation).analyze(
    lat=-1.9658, lon=30.0392, tx_height_m=20.0, rx_height_m=1.5, radius_km=10.0, resolution_m=30.0
)
```

- For explicit origin-to-target tables, use `analyze_pairs()` with columns `origin_id`, `target_id`, `origin_lat`, `origin_lon`, `target_lat`, and `target_lon`. Pass `on_error="row"` to record per-link failures instead of stopping the batch.
- For custom clutter heights or coastal radio-climatic zones (`zone`, `dct_km`, `dcr_km`), build profiles with `PathProfileBuilder` from `gigaspatial.processing.rf` and pass them to `analyze_profile()`.

## Pitfalls

- Pass frequencies in MHz (`frequency_mhz`), not GHz. 5.8 GHz is `5800.0`.
- Without `itur`, `gas_loss_db` and `rain_loss_001_db` are None (never `0.0`), `availability_pct` counts multipath fading only (`availability_multipath_only` is True), and refractivity falls back to climate zones (`geoclimatic_source`, plus `dn_source` under P.1812). At 10 GHz and above, omitted rain and gas losses can hide large fade shortfalls.
- Reuse one `SRTMManager`, `LOSAnalyzer`, or `LinkBudgetAnalyzer` across loops. Each instance owns its tile LRU cache and temporary unzip folder.
- SRTM is a C-band surface model that already retains partial tree canopy and buildings, not bare-earth terrain. Leave clutter off (`clutter=None`) on SRTM; `GlobalStackClutterSource` (`clutter="global_stack"`) is experimental and meant only for bare-earth terrain `h`.
- Clear-air `path_loss_db` excludes `rain_loss_001_db` so rain is not double-counted when computing `availability_pct`. Under `propagation_model="p1812"`, `path_loss_db` equals `p1812_result.basic_transmission_loss_db + (gas_loss_db or 0.0)`, not `fspl_db + diffraction_loss_db + gas_loss_db`.
- P.1812 rejects frequencies outside 30 to 6,000 MHz, circular polarization (`"C"`), heights outside 1 to 3,000 m, and latitudes beyond 80 degrees. Setting `p1812_time_pct` below `50.0` models enhanced signal levels (ducting or interference), not median fade margin.
- P.1812 assumes all-inland terrain (`dct_km = dcr_km = 500.0`) unless you pass `zone`, `dct_km`, and `dcr_km`. That assumption misses coastal and over-sea ducting near coasts.
- `LOSAnalyzerConfig` rejects unknown keyword arguments. Set `k_factor_median`; the old `effective_earth_factor` name raises `ValueError`.
