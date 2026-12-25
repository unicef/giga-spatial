# ITU-R P.1812-8 validation benchmarks

Offline benchmarks and verification commands for the internal pure-NumPy ITU-R P.1812-8 propagation module (`gigaspatial/processing/rf/p1812.py`), supporting the Step 2a Go/Stop validation spike. Measured scorecard numbers and the Go/Stop verdict are published in `results.md`.

Run scripts from the repository root with `PYTHONPATH=.` so they import the working tree rather than an installed package:

```bash
# Gate 1: ITU-R SG3 63-case validation suite, no-bundled-ITU-maps guard, and full pytest suite
python -m pytest tests/processing/test_rf_p1812.py -v
python -m pytest

# Gate 2: Pure-NumPy 1-core speed benchmark (default scaled 30 m, or direct unscaled --full-30m)
PYTHONPATH=. python benchmarks/rf_p1812/speed.py
PYTHONPATH=. python benchmarks/rf_p1812/speed.py --full-30m

# Gate 3: UK Ofcom rural accuracy benchmark over SRTM 30 m (default) and 90 m
PYTHONPATH=. python benchmarks/rf_p1812/ofcom_accuracy.py --ofcom-dir benchmarks/rf_p1812/.cache/ofcom --resolution 30m --clutter none
PYTHONPATH=. python benchmarks/rf_p1812/ofcom_accuracy.py --ofcom-dir benchmarks/rf_p1812/.cache/ofcom --resolution 30m --clutter global_stack
PYTHONPATH=. python benchmarks/rf_p1812/ofcom_accuracy.py --ofcom-dir benchmarks/rf_p1812/.cache/ofcom --resolution 90m --clutter none
```

## Environment

Requires Python >= 3.11 with core dependencies from `pyproject.toml` (NumPy, SciPy, Pandas, GeoPandas), plus optional `itur>=0.4.0` (`giga-spatial[rf]`) to include the `itu-r-p453` `DN` comparison. When `itur` is not installed, `ofcom_accuracy.py` automatically skips the `itur` mode and evaluates `climate_zone_fallback`. Exact hardware and package versions for the published run are recorded in `results.md`.

## Scripts

| Script | What it measures | Inputs |
|---|---|---|
| `speed.py` | 1-core pure-NumPy single-profile latency (167 and 500 samples) and every-ring 360-radial x 15 km workloads at 90 m (`<= 60 s` Go gate) and 30 m (`--full-30m` optional) | 100% synthetic offline profiles |
| `ofcom_accuracy.py` | SRTM surface-model (`h`) P.1812-8 accuracy against UK Ofcom sub-6 GHz drive-test measurements (`--clutter none`, `--clutter global_stack`, `--clutter table2`) through `PathProfileBuilder`, with side-by-side baseline comparison, stratification, reporting-only diagnostics, and pre-registered confirmatory gate checks | UK Ofcom Open Data CSVs + SRTM `.hgt.zip` tiles + optional clutter GeoTIFFs |

## UK Ofcom Open Data acquisition

The accuracy benchmark evaluates 3 rural UK sites (Boston, Merthyr Tydfil, Scar Hill) at 915.95 MHz and 5850.00 MHz from Ofcom's **"UK radiowave propagation measurement data for frequencies below 6 GHz"** (published 2 August 2019 under the UK Open Government Licence):

- Portal URL: `https://www.ofcom.org.uk/about-ofcom/our-research/opendata`

Note: `www.ofcom.org.uk` currently enforces a Cloudflare anti-bot challenge (`HTTP 403`, `cf-mitigated: challenge`) for automated HTTP clients. When `--download` encounters a Cloudflare 403, it exits cleanly with fallback instructions rather than failing silently.

### Manual download (recommended)

1. Open `https://www.ofcom.org.uk/about-ofcom/our-research/opendata` in a browser and locate **"UK radiowave propagation measurement data for frequencies below 6 GHz"**.
2. Download the 6 rural CSVs (and optionally the technical guide `sub-6ghz-propagation-measurement-data.pdf`):
   - `boston915.csv` (Boston, 915.95 MHz, flat terrain)
   - `boston5850.csv` (Boston, 5850.00 MHz, flat terrain)
   - `merthyr915.csv` (Merthyr Tydfil, 915.95 MHz, hilly terrain)
   - `merthyr5850.csv` (Merthyr Tydfil, 5850.00 MHz, hilly terrain)
   - `scarhill915.csv` (Scar Hill, 915.95 MHz, rural/hilly terrain)
   - `scarhill5850.csv` (Scar Hill, 5850.00 MHz, rural/hilly terrain)
3. Place the 6 CSVs in the gitignored default cache `benchmarks/rf_p1812/.cache/ofcom/`, or keep them anywhere and pass `--ofcom-dir /path/to/ofcom_csvs`.

### Optional `--download` helper

`ofcom_accuracy.py --download` checks `benchmarks/rf_p1812/.cache/ofcom/` first and reuses any already-cached CSVs without network access. If files are missing, it tries the Ofcom Open Data portal and prints the manual `--ofcom-dir` fallback if blocked by Cloudflare 403.

## Verified Ofcom CSV conventions

Verified directly against all 6 downloaded CSV files and Ofcom's companion technical document (`sub-6ghz-propagation-measurement-data.pdf`, Tables 2, 3, A1.1, and A1.2):

- **Header block (rows 1 to 9):** `Key: Value ,,,,` metadata rows (`Site name`, `Site latitude (deg)`, `Site longitude (deg)`, `Frequency (MHz)`, `Tx antenna height (m)` = 17 m, `Adjusted e.i.r.p. (dBm)`, `Rx antenna height (m)` = 1.5 m, `System noise floor (dBm)`, `Number of records`). Note that Merthyr Tydfil files use `Site name: Merthyr`.
- **Column header (row 10):** `Date (dd.mm.yyyy), Time (hh:mm:ss), Rx Latitude (deg), Rx Longitude (deg), Local mean measurement (dBm)`.
- **Polarization:** Vertically polarized omnidirectional TX and RX antennas (`polarization="V"`).
- **Basic transmission loss:** `Adjusted e.i.r.p. (dBm)` already equals `Tx e.i.r.p. + Rx path gain` (incorporating Rx antenna gain, cable/feeder/filter/splitter losses, and the ~43 dB external LNA at 5850 MHz). Measured basic transmission loss is therefore:
  `Lb_measured (dB) = Adjusted e.i.r.p. (dBm) - Local mean measurement (dBm)`
- **Filtering:** Excludes links shorter than `0.25 km` and records below `System noise floor (dBm) + noise_margin_db`. Following Section 6 of Ofcom's technical guide, `--noise-margin-db` defaults to `6.0` dB above the CSV noise floor (`-124 + 6 = -118 dBm` at 915.95 MHz, `-91 + 6 = -85 dBm` at 5850.00 MHz); pass `--noise-margin-db 0` to filter strictly at the raw CSV noise floor.
- **Sampling:** Deterministic distance-stratified subsample (`N = 1,000` valid points per file across 10 equal-width distance bins by default, configurable via `--samples`, `--bins`, and `--seed`).

## SRTM cache and resolution options

Elevation profiles are extracted through a single reused `SRTMManager` instance at native profile spacing. Fetching missing NASA LP DAAC SRTM tiles (`N51W004`, `N52E000`, `N52W001`, `N53E000`, `N53W001`, `N57W003`, `N57W004` for the 3 UK Ofcom sites) uses NASA Earthdata credentials configured via `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` in the process environment, or in the file `GIGASPATIAL_ENV_FILE` names. Once cached locally, runs can execute strictly offline with `--no-srtm-download`:

- `--resolution 30m` (default): SRTM 1 arc-second (`SRTMGL1`), tiles cached under `benchmarks/rf_p1812/.cache/srtm/30m/`.
- `--resolution 90m`: SRTM 3 arc-second (`SRTMGL3`), tiles cached under `benchmarks/rf_p1812/.cache/srtm/90m/`.
- `--srtm-dir <path>`: Use an existing local directory of `.hgt.zip` tiles (combine with `--no-srtm-download` for strict offline execution).

## Clutter modes, diagnostics, and clutter cache

- `--clutter none` (default): Routes profiles through `PathProfileBuilder` with explicit zero clutter arrays (`R = 0`), reproducing the Step 2a baseline without triggering the `>= 3000` MHz missing-clutter warning.
- `--clutter global_stack`: Evaluates the experimental global clutter stack (`ESAWorldCoverHandler(year=2020)` + `ETHCanopyHeightHandler()` + `GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)`) side-by-side against `R = 0`, checks the pre-registered confirmatory gates automatically, reports 5850.00 MHz land-cover stratification (`vegetated_dominant`, `built_up_dominant`, `open_uncluttered`), and runs the pre-registered reporting-only diagnostics (`R[1]`/`R[n-2]` vs interior-only stratification, WorldCover 2020 Table-2-only arm, and 15 m grid-offset run). Pass `--skip-diagnostics` to omit the Table-2-only and 15 m grid-offset arms.
- `--clutter table2`: Evaluates ESA WorldCover 2020 mapped strictly with fixed ITU-R P.1812 Table 2 heights (`10`/`95` -> 15 m, `50` -> 10 m, other classes -> 0 m).
- `--clutter-cache-dir <path>` and `--no-clutter-download`: Clutter tiles default to `benchmarks/rf_p1812/.cache/clutter/{esa_worldcover,eth_canopy_height,ghsl}/`. Once cached, pass `--no-clutter-download` alongside `--no-srtm-download` for offline reruns.

The entire `benchmarks/rf_p1812/.cache/` tree is gitignored via the repository `.gitignore` (`.cache/`) so Ofcom CSVs, SRTM tiles, and clutter tiles are never committed.
