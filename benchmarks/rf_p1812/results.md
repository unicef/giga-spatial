# ITU-R P.1812-8 Validation Spike Scorecard (Step 2a)

> **Note added 2026-12-23.** The Step 2a text and measured numbers below are kept as recorded on 2026-12-13. Two points differ from current `main`:
>
> - **"Bare-earth"** in the Step 2a verdict, scorecard, and findings means that no clutter was added (`R = 0`). The terrain input was SRTM, a radar surface model that already includes part of the tree canopy and building height, so these were not runs on bare-earth terrain. See [Why `R = 0` is recommended on SRTM](../../docs/concepts/terrain-and-rf/p1812-and-clutter.md#why-r--0-is-recommended-on-srtm).
> - **The `<= 1e-4 dB` SG3 gate** is now `<= 1e-6 dB` in `tests/processing/test_rf_p1812.py`. The maximum errors recorded below (`4.80e-9 dB` for `Ep`, `4.41e-8 dB` for `Lb`) pass both.
>
> The SG3 gate checks that the code reproduces ITU-R reference calculations. Accuracy against field measurements is a separate question, covered by the Ofcom results.

## Verdict: GO for Phase 2b

All three hard Go/Stop gates pass with wide margins on real data, and the bare-earth UK Ofcom accuracy review targets pass at 915.95 MHz across every site and pass pooled across all three sites at 5850.00 MHz. Proceed to Phase 2b using pure-NumPy `p1812_path_loss` at native 30 m terrain spacing with optional `itur` refractivity and optional clutter height inputs for 5 GHz+ low-antenna links.

## Environment and Provenance

- **Run date:** 2026-12-13
- **Branch:** `spike/p1812-validation`
- **Measured code commit:** `47cdeea` (`47cdeea3d9edc6d743bcb2fdfc55e65b1fe5f8e7`)
- **Hardware:** Apple M1 Pro, 8 CPUs, 16 GiB RAM (`arm64`), macOS 15.8.3 (build `24H241`)
- **Runtime:** Python 3.14.6, NumPy 2.5.2, SciPy 1.18.0, Pandas 3.0.3, `itur` 0.4.0, pytest 9.1.1

## Go/Stop Scorecard

| Check | Metric | Measured Result | Gate / Target | Policy | Status |
|---|---|---|---|---|---|
| ITU-R SG3 validation suite | Max `\|predicted - reference\|` across 63 cases (19 profiles) | `Ep`: `4.80e-9 dB` max (`2.64e-9 dB` median); `Lb`: `4.41e-8 dB` max | `<= 1e-4 dB` | **Hard Go/Stop** | **PASS** |
| No bundled ITU maps | Repo scan + setuptools discovery + built wheel/sdist manifest check (`DN50`, `N050`, `P1812.npz`, `maps/`, `*.npz`) | `0` restricted matches; `NOTICE` shipped in wheel and sdist; SG3 fixtures excluded from wheel | `0` matches | **Hard Go/Stop** | **PASS** |
| Pure-NumPy speed (90 m) | 1-core 360-radial x 15 km every-ring workload (`58,680` calls) | `4.59 s` (`--full-30m` run) / `4.80 s` (default run); `0.0782` to `0.0818 ms/call` | `<= 60.0 s` per TX | **Hard Go/Stop** | **PASS** |
| Pure-NumPy speed (30 m) | 1-core 360-radial x 15 km every-ring workload (`176,760` calls) | `14.94 s` direct unscaled (`--full-30m`); `15.61 s` scaled x10 (default); `0.0845` to `0.0883 ms/call` | Reported explicitly | **Phase 2b input** | **INFO** |
| Ofcom rural accuracy (915.95 MHz, SRTM 30 m) | Bare-earth `R=0` RMSE and mean bias across Boston, Merthyr Tydfil, Scar Hill (`N = 1,000`/site, `3,000` pooled) | Per-site RMSE `7.29` to `9.41 dB` (pooled `8.33 dB`); bias `-2.73` to `+0.26 dB` (pooled `-1.53 dB`) | RMSE `<= 15.0 dB`, bias in `[-10.0, +6.0] dB` | **Review target** | **PASS** |
| Ofcom rural accuracy (5850.00 MHz, SRTM 30 m) | Bare-earth `R=0` RMSE and mean bias across Boston, Merthyr Tydfil, Scar Hill (`N = 1,000`/site, `3,000` pooled) | Pooled RMSE `15.17 dB`, bias `-5.96 dB`; Scar Hill PASS (`10.62 dB`, `-0.36 dB`); Merthyr REVIEW (`17.00 dB`, `-5.22 dB`); Boston REVIEW (`16.97 dB`, `-12.29 dB`) | RMSE `<= 16.0 dB`, bias in `[-10.0, +6.0] dB` | **Review target** | **REVIEW (GO)** |

---

## Gate 1: ITU-R SG3 63-Case Validation Suite and Packaging Compliance

Invocations (see `README.md` for full setup): `python -m pytest tests/processing/test_rf_p1812.py -v` and `python -m pytest`.

### Pytest Verification Summary

| Suite | Result | Notes |
|---|---|---|
| `tests/processing/test_rf_p1812.py` | **159 passed** (7.40 s) | Covers core math, defaults, strict validation, `DN`/`N0` cascade, real `itur 0.4.0` smoke test, lazy-import isolation, `NOTICE` packaging, all 63 SG3 cases, and all 4 no-maps guards |
| `tests/processing/test_rf_p1812_speed_benchmark.py` | **9 passed** | Offline smoke and unit tests for `speed.py` |
| `tests/processing/test_rf_p1812_ofcom_benchmark.py` | **10 passed** | Offline unit and synthetic end-to-end tests for `ofcom_accuracy.py` |
| `tests/test_public_api.py` | **29 passed** | Confirms `gigaspatial.processing.rf.__all__` and top-level public API are unchanged |
| Full repository pytest suite (`-m 'not live'`) | **1,876 passed**, 11 skipped, 9 deselected, 3 xfailed (136.89 s) | Zero failures or regressions |

### Exact ITU-R SG3 Numerical Parity (19 Profiles, 63 Cases)

| Quantity | Cases Compared | Max Abs Error (dB) | Median Abs Error (dB) | Worst Case | Gate |
|---|---|---|---|---|---|
| Field strength `Ep` (`dBuV/m`) | 63 / 63 | `4.8045e-9` | `2.6371e-9` | `b2iseac_vertical.csv` case 2 (95.3 MHz, 50%, V: `19.4599730852` vs `19.45997309`) | `<= 1e-4 dB` (**PASS**) |
| Basic transmission loss `Lb` (`dB`) | 63 / 63 | `4.4072e-8` | `2.1226e-9` | `b2iseac.csv` case 0 (95.3 MHz, 1%, H: `129.0969125559` vs `129.0969126`) | `<= 1e-4 dB` (**PASS**) |

Residuals sit purely at the decimal rounding precision of the SG3 reference CSVs (8 decimal places for `Ep`, 7 decimal places for `Lb`).

### No-Bundled-ITU-Maps and Attribution Compliance

- `TestP1812NoBundledITUMaps` passed all 4 checks: zero matches for `DN50*`, `N050*`, `P1812.npz`, `maps/`, or `*.npz` under `gigaspatial/processing/rf/` in the repository tree, setuptools package discovery, built wheel, and built sdist.
- Built wheel contains `gigaspatial/processing/rf/p1812.py` and `NOTICE`, excludes `tests/` and `p1812_validation_profiles`, and contains zero non-Python files under `gigaspatial/processing/rf/`.
- Built sdist includes `NOTICE` (via `pyproject.toml` `license-files = ["LICENSE", "NOTICE"]` and `MANIFEST.in` `include NOTICE`).
- Lazy-import isolation verified in fresh subprocesses: importing `gigaspatial.processing.rf.p1812` imports neither `itur` nor `gigaspatial.processing.elevation`, and importing `gigaspatial.processing.rf` does not load `p1812`.

---

## Gate 2: Pure-NumPy 1-Core Speed Benchmark

Invocations (`speed.py` and `speed.py --full-30m`; 1 CPU core, single-threaded BLAS/OpenMP, zero multiprocessing, synthetic 50/50 flat/hilly terrain, `f = 915.95 MHz`, `tx_height = 30 m`, `rx_height = 10 m`, explicit `DN = 40.0`, `N0 = 325.0`, `seed = 0`).

### Single-Profile Latency (`N = 1,000` profiles per spacing, 15.0 km, 500 LOS / 500 transhorizon)

| Run | Spacing | Samples | Median (`ms/profile`) | p95 (`ms/profile`) | Mean (`ms/profile`) | Total (`s`) |
|---|---|---|---|---|---|---|
| `speed.py` (default) | 90 m | 167 | 0.0813 | 0.0900 | 0.0833 | 0.084 |
| `speed.py` (default) | 30 m | 500 | 0.0878 | 0.1546 | 0.1139 | 0.115 |
| `speed.py --full-30m` | 90 m | 167 | 0.0831 | 0.0939 | 0.0857 | 0.086 |
| `speed.py --full-30m` | 30 m | 500 | 0.0889 | 0.1062 | 0.0920 | 0.093 |

### Every-Ring 360-Radial x 15 km Coverage Workload (1 CPU Core)

Every distance ring satisfying `distance >= 250 m` and `>= 5` profile points is evaluated independently via `p1812_path_loss`.

| Run | Spacing | Samples / Radial | Rings / Radial | Measured Radials | Scale | Measured Calls | Equivalent Calls | Measured (`s`) | Equivalent (`s`) | `ms/call` | LOS / Transhorizon | Gate Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `speed.py` (default) | 90 m | 167 | 163 | 360 / 360 | 1.0x | 58,680 | 58,680 | 4.80 | **4.80** | 0.0818 | 38,555 / 20,125 | **PASS (`<= 60.0 s`)** |
| `speed.py` (default) | 30 m | 500 | 491 | 36 / 360 | 10.0x | 17,676 | 176,760 | 1.56 | **15.61** | 0.0883 | 11,261 / 6,415 | **INFO (Phase 2b input)** |
| `speed.py --full-30m` | 90 m | 167 | 163 | 360 / 360 | 1.0x | 58,680 | 58,680 | 4.59 | **4.59** | 0.0782 | 38,555 / 20,125 | **PASS (`<= 60.0 s`)** |
| `speed.py --full-30m` | 30 m | 500 | 491 | 360 / 360 | 1.0x | 176,760 | 176,760 | 14.94 | **14.94** | 0.0845 | 113,058 / 63,702 | **INFO (Phase 2b input)** |

### Phase 2b Performance Implications

- **90 m Go gate cleared by ~12.5x to 13.1x:** Full 360-radial x 15 km every-ring evaluation completes in `4.59 s` to `4.80 s` on a single core vs the `<= 60.0 s` gate.
- **30 m unscaled is already ~15 s per transmitter on 1 core:** Evaluating all 176,760 every-ring profiles directly at 30 m took `14.94 s` (`0.0845 ms/call`), which is 4x under the 90 m budget without any compiled code or ring skipping.
- **No compiled backend needed:** Cython, Numba, Rust, or C extensions are unnecessary for Phase 2b; pure NumPy keeps packaging and cross-platform wheel distribution simple.
- **Ring-stride and radial-prefix vectorization are optional optimizations, not blockers:** Phase 2b can start with single-profile pure-NumPy `p1812_path_loss` at native 30 m spacing and scale multi-transmitter batches trivially across CPU cores (e.g., 8 cores gives ~2 s/TX at 30 m and ~0.6 s/TX at 90 m). Radial-prefix vectorization or configurable ring striding can be deferred unless country-scale multi-hundred-tower workloads profile P.1812 (rather than DEM extraction and rasterization) as the bottleneck.

---

## Gate 3: UK Ofcom Rural Accuracy Benchmark over Real SRTM

Invocations (`ofcom_accuracy.py --ofcom-dir benchmarks/rf_p1812/.cache/ofcom --resolution 30m` and `--resolution 90m`).

### Benchmark Configuration and Dataset Summary

- **P.1812 settings:** Bare-earth inland defaults (`R = 0`, `zone = 4`, `dct = dcr = 500 km`, `time_pct = 50%`, `location_pct = 50%`, `sigma_location_db = 0`, `polarization = "V"`), `tx_height = 17.0 m`, `rx_height = 1.5 m` (vehicle roof), `n0 = 325.0` (`default`).
- **Measured basic transmission loss:** `Lb_measured = Adjusted e.i.r.p. (dBm) - Local mean measurement (dBm)` per Ofcom technical guide Tables 2, 3, A1.1, and A1.2.
- **Filtering and sampling:** Excludes links `< 0.25 km` and records `< System noise floor + 6.0 dB` (`-118.0 dBm` at 915.95 MHz, `-85.0 dBm` at 5850.00 MHz); deterministic 10-bin distance-stratified subsample of `N = 1,000` points per file (`seed = 0`, `0` skipped SRTM profiles).
- **SRTM tile coverage and cache reuse:** 7 real NASA LP DAAC tiles fetched cleanly for each resolution (`N51W004`, `N52E000`, `N52W001`, `N53E000`, `N53W001`, `N57W003`, `N57W004` in `SRTMGL1` 30 m and `SRTMGL3` 90 m) into gitignored `benchmarks/rf_p1812/.cache/srtm/{30m,90m}/`. Single reused `SRTMManager`: `hits = 8,090`, `misses = 7`, `loaded_tiles = 7/16`.

| Dataset | Location (Terrain) | Freq (MHz) | Total CSV Rows | Valid Rows | Noise Threshold (dBm) | Sampled Distance (min / med / max km) |
|---|---|---|---|---|---|---|
| `boston915.csv` | Boston (flat) | 915.95 | 140,310 | 115,513 | -118.0 | 0.27 / 28.88 / 57.49 |
| `boston5850.csv` | Boston (flat) | 5850.00 | 620,907 | 547,651 | -85.0 | 0.30 / 16.72 / 33.06 |
| `merthyr915.csv` | Merthyr Tydfil (hilly) | 915.95 | 78,946 | 42,400 | -118.0 | 0.33 / 15.08 / 29.95 |
| `merthyr5850.csv` | Merthyr Tydfil (hilly) | 5850.00 | 435,613 | 177,332 | -85.0 | 0.25 / 10.83 / 26.63 |
| `scarhill915.csv` | Scar Hill (rural/hilly) | 915.95 | 143,541 | 115,866 | -118.0 | 0.26 / 15.62 / 31.08 |
| `scarhill5850.csv` | Scar Hill (rural/hilly) | 5850.00 | 622,049 | 290,580 | -85.0 | 0.25 / 14.24 / 31.10 |

### Primary Results: SRTM 30 m (`SRTMGL1`) Native Spacing

| Location | Terrain | Freq (MHz) | DN Mode | DN Source | Mean DN | N | LOS / Transhorizon | Mean Bias (dB) | RMSE (dB) | MAE (dB) | p90 `\|err\|` (dB) | Review Target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Boston | flat | 915.95 | `itur` | `itu-r-p453` | 37.62 | 1,000 | 244 / 756 | -2.11 | **8.15** | 6.42 | 13.83 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Boston | flat | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 244 / 756 | -2.26 | **8.17** | 6.43 | 13.81 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Boston | flat | 5850.00 | `itur` | `itu-r-p453` | 37.55 | 1,000 | 403 / 597 | -12.29 | **16.97** | 13.85 | 28.43 | **REVIEW** (RMSE `> 16.0`, bias `< -10.0`) |
| Boston | flat | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 409 / 591 | -12.44 | **17.03** | 13.90 | 28.57 | **REVIEW** (RMSE `> 16.0`, bias `< -10.0`) |
| Merthyr Tydfil | hilly | 915.95 | `itur` | `itu-r-p453` | 39.19 | 1,000 | 121 / 879 | -2.73 | **9.41** | 7.46 | 14.99 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Merthyr Tydfil | hilly | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 121 / 879 | -2.73 | **9.41** | 7.46 | 15.00 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Merthyr Tydfil | hilly | 5850.00 | `itur` | `itu-r-p453` | 39.14 | 1,000 | 178 / 822 | -5.22 | **17.00** | 12.47 | 31.29 | **REVIEW** (RMSE `> 16.0`, bias OK) |
| Merthyr Tydfil | hilly | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 178 / 822 | -5.22 | **17.00** | 12.47 | 31.29 | **REVIEW** (RMSE `> 16.0`, bias OK) |
| Scar Hill | rural/hilly | 915.95 | `itur` | `itu-r-p453` | 36.41 | 1,000 | 137 / 863 | +0.26 | **7.29** | 5.70 | 11.60 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Scar Hill | rural/hilly | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 137 / 863 | +0.25 | **7.29** | 5.70 | 11.60 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Scar Hill | rural/hilly | 5850.00 | `itur` | `itu-r-p453` | 36.41 | 1,000 | 174 / 826 | -0.36 | **10.62** | 7.99 | 16.78 | **PASS** (RMSE `<= 16.0`, bias OK) |
| Scar Hill | rural/hilly | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 174 / 826 | -0.37 | **10.62** | 7.99 | 16.78 | **PASS** (RMSE `<= 16.0`, bias OK) |

### Comparison Results: SRTM 90 m (`SRTMGL3`) Native Spacing

| Location | Terrain | Freq (MHz) | DN Mode | DN Source | Mean DN | N | LOS / Transhorizon | Mean Bias (dB) | RMSE (dB) | MAE (dB) | p90 `\|err\|` (dB) | Review Target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Boston | flat | 915.95 | `itur` | `itu-r-p453` | 37.62 | 1,000 | 302 / 698 | -2.46 | **8.47** | 6.68 | 14.14 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Boston | flat | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 303 / 697 | -2.60 | **8.50** | 6.70 | 14.22 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Boston | flat | 5850.00 | `itur` | `itu-r-p453` | 37.55 | 1,000 | 516 / 484 | -14.44 | **18.64** | 15.30 | 30.02 | **REVIEW** (RMSE `> 16.0`, bias `< -10.0`) |
| Boston | flat | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 518 / 482 | -14.59 | **18.70** | 15.36 | 30.17 | **REVIEW** (RMSE `> 16.0`, bias `< -10.0`) |
| Merthyr Tydfil | hilly | 915.95 | `itur` | `itu-r-p453` | 39.19 | 1,000 | 133 / 867 | -3.32 | **9.89** | 7.81 | 15.98 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Merthyr Tydfil | hilly | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 133 / 867 | -3.33 | **9.90** | 7.82 | 15.98 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Merthyr Tydfil | hilly | 5850.00 | `itur` | `itu-r-p453` | 39.14 | 1,000 | 193 / 807 | -6.01 | **17.64** | 12.91 | 32.66 | **REVIEW** (RMSE `> 16.0`, bias OK) |
| Merthyr Tydfil | hilly | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 193 / 807 | -6.01 | **17.64** | 12.91 | 32.66 | **REVIEW** (RMSE `> 16.0`, bias OK) |
| Scar Hill | rural/hilly | 915.95 | `itur` | `itu-r-p453` | 36.41 | 1,000 | 148 / 852 | -0.46 | **7.63** | 5.93 | 12.18 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Scar Hill | rural/hilly | 915.95 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 148 / 852 | -0.47 | **7.63** | 5.93 | 12.18 | **PASS** (RMSE `<= 15.0`, bias OK) |
| Scar Hill | rural/hilly | 5850.00 | `itur` | `itu-r-p453` | 36.41 | 1,000 | 190 / 810 | -1.25 | **11.28** | 8.32 | 18.80 | **PASS** (RMSE `<= 16.0`, bias OK) |
| Scar Hill | rural/hilly | 5850.00 | `climate_zone_fallback` | `climate_zone_fallback` | 40.00 | 1,000 | 190 / 810 | -1.27 | **11.28** | 8.32 | 18.84 | **PASS** (RMSE `<= 16.0`, bias OK) |

### Pooled Accuracy Summary (30 m vs 90 m SRTM and `itur` vs Fallback `DN`)

| SRTM Resolution | Freq (MHz) | DN Mode | Pooled N | Pooled Bias (dB) | Pooled RMSE (dB) | Pooled MAE (dB) |
|---|---|---|---|---|---|---|
| 30 m (`SRTMGL1`) | 915.95 | `itur` | 3,000 | -1.53 | **8.33** | 6.52 |
| 30 m (`SRTMGL1`) | 915.95 | `climate_zone_fallback` | 3,000 | -1.58 | **8.34** | 6.53 |
| 30 m (`SRTMGL1`) | 5850.00 | `itur` | 3,000 | -5.96 | **15.17** | 11.43 |
| 30 m (`SRTMGL1`) | 5850.00 | `climate_zone_fallback` | 3,000 | -6.01 | **15.19** | 11.45 |
| 90 m (`SRTMGL3`) | 915.95 | `itur` | 3,000 | -2.08 | **8.71** | 6.81 |
| 90 m (`SRTMGL3`) | 915.95 | `climate_zone_fallback` | 3,000 | -2.13 | **8.72** | 6.81 |
| 90 m (`SRTMGL3`) | 5850.00 | `itur` | 3,000 | -7.23 | **16.19** | 12.18 |
| 90 m (`SRTMGL3`) | 5850.00 | `climate_zone_fallback` | 3,000 | -7.29 | **16.21** | 12.20 |

### Key Field Accuracy Findings

1. **Strong sub-1 GHz rural fidelity:** At 915.95 MHz over SRTM 30 m, every site is far inside the `<= 15.0 dB` RMSE target (`7.29 dB` Scar Hill, `8.15 dB` Boston, `9.41 dB` Merthyr Tydfil; pooled `8.33 dB`) with near-zero bias (`-2.73` to `+0.26 dB`), outperforming published ~11 to 15 dB bare-earth P.1812 benchmarks even on links extending 30 to 57 km.
2. **Expected bare-earth clutter effect at 5850 MHz (1.5 m vehicle RX):** Pooled 30 m metrics (`15.17 dB` RMSE, `-5.96 dB` bias) satisfy both review targets and Scar Hill passes outright (`10.62 dB` RMSE, `-0.36 dB` bias). The two `REVIEW` rows are physically consistent with bare-earth `R = 0` modeling of a 1.5 m drive-test antenna at 5.85 GHz:
   - At flat **Boston**, 40.3% of sampled links are bare-earth LoS, so roadside hedgerows, trees, farm buildings, and embankments not present in bare-earth SRTM cause systematic under-prediction (`-12.29 dB` mean bias; removing the bias yields a `11.70 dB` residual standard deviation).
   - At hilly **Merthyr Tydfil**, mean bias stays within target (`-5.22 dB`) and RMSE (`17.00 dB`) sits `1.00 dB` above the 16.0 dB review threshold.
   - School connectivity installations (6 to 30 m mast/rooftop RX heights) clear most roadside clutter seen by a 1.5 m vehicle antenna, and `p1812_path_loss` already accepts `clutter_heights_m` when Phase 2b integrates optional land-cover clutter.
3. **SRTM 30 m consistently beats SRTM 90 m:** Switching from 90 m to 30 m improves RMSE on all 6 location-frequency pairs (`-0.38 dB` pooled at 915.95 MHz, `-1.02 dB` pooled at 5850.00 MHz, and `-1.67 dB` on Boston 5850). SRTM 90 m smooths terrain crests and embankments, shifting links from transhorizon to apparent LoS (e.g., Boston 5850 LoS count rises from `403` at 30 m to `516` at 90 m, deepening negative bias from `-12.29` to `-14.44 dB`).
4. **No-maps `DN` cascade validated (`itur` vs `climate_zone_fallback`):** Across all 6 datasets at 30 m SRTM, `itur` `DN1(mid_lat, mid_lon, 50)` (`36.41` to `39.19 N-units/km`) and temperate `climate_zone_fallback` (`40.00 N-units/km`) agree within `0.052 dB` RMSE and `0.150 dB` mean bias (`0.064 dB` RMSE and `0.154 dB` bias at 90 m). Keeping `itur` as an optional dependency (`giga-spatial[rf]`) is safe for temperate median-time planning, while still offering ITU-R P.453 regional gradients for tropical/subtropical and low-time-percentage (`p <= 10%`) deployments.

---

## Recommendations for Phase 2b

1. **Proceed with pure-NumPy `p1812_path_loss` as the Phase 2b propagation core.** Do not add Cython, Numba, Rust, or C extensions.
2. **Default Phase 2b radial elevation extraction to 30 m spacing** (SRTM 30 m / Copernicus GLO-30) rather than 90 m: 30 m is measurably more accurate at both 915 MHz and 5850 MHz and completes a full 360-radial x 15 km every-ring sweep in ~15 s on 1 core.
3. **Expose optional clutter height support in Phase 2b** (e.g., land-cover-derived `clutter_heights_m` or documented bare-earth optimism caveats for `>= 5 GHz` low-RX deployments).
4. **Defer Phase 2b public API and docs promotion to Phase 2b tickets:** Keep `gigaspatial/processing/rf/__init__.py`, `gigaspatial/processing/rf/diffraction.py`, `gigaspatial/processing/elevation/refractivity.py`, `GLOSSARY.md`, and `docs/adr/` untouched in Step 2a, and track the separate `DN1` sign bugfix in `gigaspatial/processing/elevation/refractivity.py` in its own PR.

## Phase 2b confirmatory UK Ofcom clutter benchmark

### Verdict: FAIL on pre-registered gates (clutter ships as documented)

The confirmatory run evaluated the frozen Phase 2b default clutter stack (`ESAWorldCoverHandler(year=2020)` + `ETHCanopyHeightHandler()` + `GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)`) over NASA SRTM 30 m surface-model elevation used as `h` across Boston, Merthyr Tydfil, and Scar Hill at 915.95 MHz and 5850.00 MHz (`N = 1,000`/site, `3,000` pooled per frequency, `seed = 0`, `itur` `DN`).

Under the pre-registered confirmatory gates, **1 of 13 checks passed** (Merthyr Tydfil 5850.00 MHz RMSE `15.12 <= 15.5` dB) and **12 of 13 checks failed**. Adding the default clutter stack on top of SRTM 30 m surface-model elevation swung mean bias from under-prediction to strong positive over-prediction at both frequencies (`-1.53` to `+13.02` dB pooled at 915.95 MHz; `-5.96` to `+13.61` dB pooled at 5850.00 MHz). Per the pre-registered fail rule, the gates, Table 2 fallbacks, combination rule, spacing, and endpoint handling were not modified, and the default clutter stack ships with these measured results documented verbatim.

Note: After this run, `clutter="default"` (`DefaultClutterSource`) was renamed to `clutter="global_stack"` (`GlobalStackClutterSource`), and `--clutter default` became `--clutter global_stack`.

### Environment and provenance

- **Run date:** 2026-12-15
- **Branch:** `feat/rf-ofcom-clutter-benchmark` (base commit `0b605a6`)
- **Hardware:** Apple M1 Pro, 8 CPUs, 16 GiB RAM (`arm64`), macOS 15.8.3
- **Runtime:** Python 3.14.6, NumPy 2.5.2, SciPy 1.18.0, Pandas 3.0.3, `itur` 0.4.0, pytest 9.1.1
- **Clutter tile cache (gitignored):** `benchmarks/rf_p1812/.cache/clutter/` holding 5 ESA WorldCover 2020 tiles (`N51E000`, `N51W003`, `N51W006`, `N57W003`, `N57W006`), 5 matching ETH Global Canopy Height 2020 tiles, and 2 GHSL `GHS_BUILT_H_ANBH` 2018 100 m tiles (`R4_C18`, `R4_C19`).
- **Live download fix discovered during run:** `GHSLDataConfig._get_product_info` originally built `GHS_BUILT_H_ANBH_GLOBE_R2023A/`, which returned HTTP 404 from JRC; JRC publishes both `GHS_BUILT_H_ANBH` and `GHS_BUILT_H_AGBH` under `GHS_BUILT_H_GLOBE_R2023A/`. Fixing that folder mapping in `gigaspatial/handlers/ghsl.py` resolved the 404 without changing any sampling or clutter rules.

### Step 2a baseline reproduction (`--clutter none` via `PathProfileBuilder`)

Routing `--clutter none` through `PathProfileBuilder` with explicit zero clutter arrays (`clutter_source="none_explicit_zeros"`, `spacing_m=30.0`, `interpolate_voids=True`, `max_void_gap=10`) reproduced the Step 2a SRTM 30 m scorecard to 0.00 dB across all 6 datasets (`0` skipped profiles, `0` P.1812 missing-clutter warnings, `SRTMManager` cache `hits = 8,090`, `misses = 7`):

- **915.95 MHz (`itur`):** pooled `8.33` dB RMSE / `-1.53` dB bias (Boston `8.15` / `-2.11`, Merthyr Tydfil `9.41` / `-2.73`, Scar Hill `7.29` / `+0.26`).
- **5850.00 MHz (`itur`):** pooled `15.17` dB RMSE / `-5.96` dB bias (Boston `16.97` / `-12.29`, Merthyr Tydfil `17.00` / `-5.22`, Scar Hill `10.62` / `-0.36`).

### Side-by-side scorecard: no-clutter (`R = 0`) vs default clutter

Evaluated on identical SRTM 30 m profiles (`1,000`/site, `3,000` pooled per frequency, `seed = 0`, `R[0] = R[-1] = 0`, `zone = 4`, `dct = dcr = 500` km, `time_pct = 50%`, `location_pct = 50%`, `pol = V`).

| Scope | Freq (MHz) | DN mode | N | `R = 0` bias (dB) | `R = 0` RMSE (dB) | `R = 0` MAE (dB) | `R = 0` p90 `\|err\|` (dB) | Clutter bias (dB) | Clutter RMSE (dB) | Clutter MAE (dB) | Clutter p90 `\|err\|` (dB) | Delta RMSE (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Boston | 915.95 | `itur` | 1,000 | -2.11 | 8.15 | 6.42 | 13.83 | +14.75 | 15.89 | 14.79 | 22.71 | +7.74 |
| Boston | 915.95 | `climate_zone_fallback` | 1,000 | -2.26 | 8.17 | 6.43 | 13.81 | +14.68 | 15.84 | 14.73 | 22.68 | +7.66 |
| Merthyr Tydfil | 915.95 | `itur` | 1,000 | -2.73 | 9.41 | 7.46 | 14.99 | +11.57 | 13.86 | 11.86 | 20.97 | +4.45 |
| Merthyr Tydfil | 915.95 | `climate_zone_fallback` | 1,000 | -2.73 | 9.41 | 7.46 | 15.00 | +11.57 | 13.86 | 11.85 | 20.97 | +4.45 |
| Scar Hill | 915.95 | `itur` | 1,000 | +0.26 | 7.29 | 5.70 | 11.60 | +12.74 | 15.48 | 12.97 | 24.51 | +8.19 |
| Scar Hill | 915.95 | `climate_zone_fallback` | 1,000 | +0.25 | 7.29 | 5.70 | 11.60 | +12.73 | 15.48 | 12.97 | 24.51 | +8.19 |
| **Pooled** | **915.95** | **`itur`** | **3,000** | **-1.53** | **8.33** | **6.52** | **13.45** | **+13.02** | **15.11** | **13.21** | **22.59** | **+6.78** |
| **Pooled** | **915.95** | **`climate_zone_fallback`** | **3,000** | **-1.58** | **8.34** | **6.53** | **13.45** | **+12.99** | **15.08** | **13.18** | **22.59** | **+6.75** |
| Boston | 5850.00 | `itur` | 1,000 | -12.29 | 16.97 | 13.85 | 28.43 | +13.66 | 15.82 | 13.87 | 22.92 | -1.15 |
| Boston | 5850.00 | `climate_zone_fallback` | 1,000 | -12.44 | 17.03 | 13.90 | 28.57 | +13.61 | 15.79 | 13.84 | 22.92 | -1.24 |
| Merthyr Tydfil | 5850.00 | `itur` | 1,000 | -5.22 | 17.00 | 12.47 | 31.29 | +12.88 | 15.12 | 13.13 | 22.23 | -1.89 |
| Merthyr Tydfil | 5850.00 | `climate_zone_fallback` | 1,000 | -5.22 | 17.00 | 12.47 | 31.29 | +12.87 | 15.11 | 13.13 | 22.23 | -1.89 |
| Scar Hill | 5850.00 | `itur` | 1,000 | -0.36 | 10.62 | 7.99 | 16.78 | +14.28 | 16.60 | 14.56 | 23.03 | +5.98 |
| Scar Hill | 5850.00 | `climate_zone_fallback` | 1,000 | -0.37 | 10.62 | 7.99 | 16.78 | +14.28 | 16.59 | 14.55 | 23.02 | +5.97 |
| **Pooled** | **5850.00** | **`itur`** | **3,000** | **-5.96** | **15.17** | **11.43** | **26.66** | **+13.61** | **15.86** | **13.85** | **22.74** | **+0.69** |
| **Pooled** | **5850.00** | **`climate_zone_fallback`** | **3,000** | **-6.01** | **15.19** | **11.45** | **26.71** | **+13.59** | **15.84** | **13.84** | **22.73** | **+0.66** |

### Pre-registered confirmatory gates (`itur` DN mode)

| Gate | Check | Measured (dB) | Threshold | Status |
|---|---|---|---|---|
| `5850_pooled_rmse` | 5850.00 MHz pooled RMSE | 15.86 | `<= 13.5` dB | **FAIL** |
| `5850_pooled_bias` | 5850.00 MHz pooled mean bias | +13.61 | `in [-4.0, +4.0]` dB | **FAIL** |
| `5850_site_rmse_boston` | 5850.00 MHz Boston RMSE | 15.82 | `<= 15.5` dB | **FAIL** |
| `5850_site_bias_boston` | 5850.00 MHz Boston mean bias | +13.66 | `in [-7.5, +5.0]` dB | **FAIL** |
| `5850_site_rmse_merthyr_tydfil` | 5850.00 MHz Merthyr Tydfil RMSE | 15.12 | `<= 15.5` dB | **PASS** |
| `5850_site_bias_merthyr_tydfil` | 5850.00 MHz Merthyr Tydfil mean bias | +12.88 | `in [-7.5, +5.0]` dB | **FAIL** |
| `5850_site_rmse_scar_hill` | 5850.00 MHz Scar Hill RMSE | 16.60 | `<= 15.5` dB | **FAIL** |
| `5850_site_bias_scar_hill` | 5850.00 MHz Scar Hill mean bias | +14.28 | `in [-7.5, +5.0]` dB | **FAIL** |
| `915_pooled_rmse` | 915.95 MHz pooled RMSE | 15.11 | `<= 9.5` dB | **FAIL** |
| `915_pooled_bias` | 915.95 MHz pooled mean bias | +13.02 | `in [-4.0, +4.0]` dB | **FAIL** |
| `915_site_rmse_boston` | 915.95 MHz Boston RMSE | 15.89 | `<= 11.0` dB | **FAIL** |
| `915_site_rmse_merthyr_tydfil` | 915.95 MHz Merthyr Tydfil RMSE | 13.86 | `<= 11.0` dB | **FAIL** |
| `915_site_rmse_scar_hill` | 915.95 MHz Scar Hill RMSE | 15.48 | `<= 11.0` dB | **FAIL** |

### 5850.00 MHz land-cover stratification (default clutter, `itur`)

Paths are classified over interior samples `1 .. n-2`: `open_uncluttered` when every interior sample has `R = 0`, `built_up_dominant` when total interior clutter height on WorldCover class `50` exceeds all non-built-up classes, and `vegetated_dominant` otherwise.

| Scope | Stratum | N | `R = 0` bias (dB) | `R = 0` RMSE (dB) | Clutter bias (dB) | Clutter RMSE (dB) | Clutter MAE (dB) | Mean delta `Lb` (dB) |
|---|---|---|---|---|---|---|---|---|
| Pooled | `vegetated_dominant` | 3,000 | -5.96 | 15.17 | +13.61 | 15.86 | 13.85 | +19.56 |
| Pooled | `built_up_dominant` | 0 | - | - | - | - | - | - |
| Pooled | `open_uncluttered` | 0 | - | - | - | - | - | - |
| Boston | `vegetated_dominant` | 1,000 | -12.29 | 16.97 | +13.66 | 15.82 | 13.87 | +25.95 |
| Merthyr Tydfil | `vegetated_dominant` | 1,000 | -5.22 | 17.00 | +12.88 | 15.12 | 13.13 | +18.10 |
| Scar Hill | `vegetated_dominant` | 1,000 | -0.36 | 10.62 | +14.28 | 16.60 | 14.56 | +14.64 |

Every sampled rural UK path landed in `vegetated_dominant` (`0` in `built_up_dominant`, `0` in `open_uncluttered`) because ETH Global Canopy Height 2020 returns non-zero meter values across nearly all rural WorldCover grassland (`30`) and cropland (`40`) pixels, swamping both zero-clutter open paths and sparse rural built-up pixels.

### Pre-registered reporting-only diagnostics

All three diagnostics below were pre-registered as reporting-only and were not used to pick or tune a configuration.

#### Near-terminal clutter stratification (`R[1]`/`R[n-2]` vs interior-only, `itur`)

| Scope | Freq (MHz) | Stratum | N | `R = 0` bias (dB) | Clutter bias (dB) | Clutter RMSE (dB) | Mean delta `Lb` (dB) |
|---|---|---|---|---|---|---|---|
| Pooled | 915.95 | `near_terminal` (`R[1] > 0` or `R[n-2] > 0`) | 3,000 | -1.53 | +13.02 | 15.11 | +14.55 |
| Pooled | 915.95 | `interior_only` / `uncluttered` | 0 / 0 | - | - | - | - |
| Pooled | 915.95 | `r1_nonzero` (`R[1] > 0`) | 3,000 | -1.53 | +13.02 | 15.11 | +14.55 |
| Pooled | 915.95 | `rn2_nonzero` (`R[n-2] > 0`) | 2,966 | -1.56 | +13.04 | 15.13 | +14.60 |
| Pooled | 5850.00 | `near_terminal` (`R[1] > 0` or `R[n-2] > 0`) | 3,000 | -5.96 | +13.61 | 15.86 | +19.56 |
| Pooled | 5850.00 | `interior_only` / `uncluttered` | 0 / 0 | - | - | - | - |
| Pooled | 5850.00 | `r1_nonzero` (`R[1] > 0`) | 3,000 | -5.96 | +13.61 | 15.86 | +19.56 |
| Pooled | 5850.00 | `rn2_nonzero` (`R[n-2] > 0`) | 2,947 | -5.91 | +13.70 | 15.92 | +19.61 |
| Boston | 915.95 | `rn2_nonzero` | 971 | -2.18 | +14.86 | 15.96 | +17.03 |
| Boston | 5850.00 | `rn2_nonzero` | 953 | -12.36 | +13.94 | 16.00 | +26.30 |
| Merthyr Tydfil | 915.95 | `rn2_nonzero` | 998 | -2.73 | +11.57 | 13.87 | +14.30 |
| Merthyr Tydfil | 5850.00 | `rn2_nonzero` | 999 | -5.24 | +12.87 | 15.11 | +18.11 |
| Scar Hill | 915.95 | `rn2_nonzero` | 997 | +0.22 | +12.74 | 15.49 | +12.52 |
| Scar Hill | 5850.00 | `rn2_nonzero` | 995 | -0.41 | +14.30 | 16.62 | +14.71 |

#### WorldCover 2020 Table-2-only arm (reporting-only, `itur`)

Maps ESA WorldCover 2020 classes directly to fixed ITU-R P.1812 Table 2 heights (`10`/`95` -> `15.0` m, `50` -> `10.0` m, all other classes -> `0.0` m), without ETH Canopy Height or GHSL `ANBH`.

| Scope | Freq (MHz) | N | Mean bias (dB) | RMSE (dB) | MAE (dB) | p90 `\|err\|` (dB) |
|---|---|---|---|---|---|---|
| Boston | 915.95 | 1,000 | +9.11 | 11.68 | 9.78 | 18.32 |
| Merthyr Tydfil | 915.95 | 1,000 | +8.76 | 11.92 | 9.66 | 19.11 |
| Scar Hill | 915.95 | 1,000 | +6.91 | 10.59 | 8.23 | 17.02 |
| **Pooled** | **915.95** | **3,000** | **+8.26** | **11.41** | **9.22** | **18.33** |
| Boston | 5850.00 | 1,000 | +5.98 | 10.55 | 8.66 | 15.72 |
| Merthyr Tydfil | 5850.00 | 1,000 | +8.90 | 12.57 | 10.30 | 19.94 |
| Scar Hill | 5850.00 | 1,000 | +6.34 | 10.69 | 8.70 | 16.68 |
| **Pooled** | **5850.00** | **3,000** | **+7.07** | **11.31** | **9.22** | **17.98** |

#### 15 m grid-offset arm (reporting-only, endpoints fixed, `itur`)

Shifts interior sample positions `1 .. n-2` by `+15.0` m along the path while holding TX (`0`) and RX (`n-1`) fixed, moving `R[n-2]` from ~30 m to ~15 m from the 1.5 m RX.

| Scope | Freq (MHz) | N | Mean bias (dB) | RMSE (dB) | MAE (dB) | p90 `\|err\|` (dB) |
|---|---|---|---|---|---|---|
| Boston | 915.95 | 1,000 | +16.77 | 17.88 | 16.77 | 25.24 |
| Merthyr Tydfil | 915.95 | 1,000 | +14.68 | 16.77 | 14.82 | 24.52 |
| Scar Hill | 915.95 | 1,000 | +16.42 | 18.76 | 16.46 | 29.27 |
| **Pooled** | **915.95** | **3,000** | **+15.95** | **17.82** | **16.02** | **26.03** |
| Boston | 5850.00 | 1,000 | +16.13 | 18.18 | 16.26 | 26.55 |
| Merthyr Tydfil | 5850.00 | 1,000 | +16.08 | 17.92 | 16.15 | 25.38 |
| Scar Hill | 5850.00 | 1,000 | +18.17 | 20.16 | 18.31 | 27.80 |
| **Pooled** | **5850.00** | **3,000** | **+16.80** | **18.78** | **16.91** | **26.36** |

### Diagnostic findings and physical interpretation

1. **Near-terminal `R[n-2]` diffraction at 1.5 m RX height:** Under ITU-R P.1812-8 Section 3.2.1 (`g[0] = h[0]`, `g[-1] = h[-1]`, `g[1:-1] = h[1:-1] + R[1:-1]`), 98.9% of 915.95 MHz paths (`2,966/3,000`) and 98.2% of 5850.00 MHz paths (`2,947/3,000`) had non-zero clutter at `R[n-2]` ~30 m from the 1.5 m vehicle-roof receiver, and 100% (`3,000/3,000`) had non-zero clutter at `R[1]`. Shifting interior samples `+15` m toward RX (placing `R[n-2]` ~15 m from the 1.5 m RX) increased pooled positive bias by another `+2.93` dB at 915.95 MHz (`+13.02` to `+15.95` dB) and `+3.19` dB at 5850.00 MHz (`+13.61` to `+16.80` dB), directly confirming the near-terminal diffraction angle sensitivity documented in ADR 0016.
2. **SRTM partial-DSM double-counting:** Even in the WorldCover 2020 Table-2-only arm (where grassland `30` and cropland `40` have `R = 0`), pooled bias remained positive (`+8.26` dB at 915.95 MHz, `+7.07` dB at 5850.00 MHz) because SRTM 30 m is a C-band radar surface model whose elevations already embed partial tree and building heights across both interior points `h[1:-1]` and terminal heights `hts`/`hrs`. Adding representative clutter `R` on top of SRTM surface-model `h` partially double-counts obstructions.
3. **ETH Canopy Height over open rural land cover:** Comparing Table-2-only against the default stack isolates the incremental effect of ETH Canopy Height (plus GHSL `ANBH`): ETH adds `+4.76` dB of positive bias at 915.95 MHz (`+8.26` to `+13.02` dB) and `+6.54` dB at 5850.00 MHz (`+7.07` to `+13.61` dB). Because ETH outputs small non-zero canopy heights over rural cropland and grassland pixels that WorldCover classes as open (`30`/`40`), every sampled path receives near-terminal clutter at a 1.5 m RX. Elevated mast-to-mast links (e.g., 15 to 30 m antennas) clear low-lying near-terminal clutter much more readily than a 1.5 m vehicle antenna.
4. **ITU-R P.1812-8 Section 3.3 coastal caveat for Boston:** The benchmark leaves `zone=None` (all-inland `zone = 4`, `dct_km = dcr_km = 500.0` km). Boston sits next to The Wash coast, so coastal and over-sea propagation effects under Section 3.3 are not modeled here.

### Published literature context

The studies below evaluated earlier P.1812 revisions on UK Ofcom measurements with different clutter sources, elevation models, site selections, and sampling schemes. Their numbers are **not directly comparable** to GigaSpatial's SRTM + global clutter P.1812-8 run over three rural sites, and GigaSpatial does not claim to outperform them.

| Study | P.1812 version | Geospatial inputs and scope | Published RMSE (dB) |
|---|---|---|---|
| Dempsey, Ethier, and Yanikomeroglu (`arXiv:2411.17752`, *IEEE AWPL* 2025, Table III) | P.1812-6 | 2D obstruction maps across 6 UK Ofcom cities | 8.8 to 13.4 (11.3 mean; 11.4 Boston, 13.4 Merthyr Tydfil) |
| Florea, Chateauvert, and Ethier (`arXiv:2501.11708`) | P.1812-7 | Rural low-RX UK Ofcom sites across 1 m to 100 m resolutions | 11.3 to 12.2 (GFCH); 13.9 to 15.3 (HAG) |

