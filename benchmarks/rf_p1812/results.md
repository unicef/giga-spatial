# ITU-R P.1812-8 Validation Spike Scorecard (Step 2a)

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
