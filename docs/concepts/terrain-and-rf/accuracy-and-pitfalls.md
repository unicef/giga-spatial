# Accuracy, speed, and pitfalls

Every propagation model is only as accurate as its terrain, clutter, and atmospheric inputs. This page summarizes how GigaSpatial's ITU-R P.1812-8 and viewshed code were verified, what they cost on one CPU core, and the failure modes to watch for in practice. Full benchmark tables and scripts live in [benchmarks/rf_p1812/results.md](https://github.com/unicef/giga-spatial/blob/main/benchmarks/rf_p1812/results.md).

## Numerical parity and single-core speed

**ITU-R SG3 reference suite.** Across all 63 test cases in the 19 official ITU-R Study Group 3 reference profiles, `p1812_path_loss` matches reference field strength `Ep` within `4.80e-9` dB max error (`2.64e-9` dB median) and basic transmission loss `Lb` within `4.41e-8` dB max error (`2.12e-9` dB median), well inside the `1e-6` dB gate. Residuals sit at the decimal rounding precision of the reference CSVs. Restricted ITU digital map files (`DN50`, `N050`, `P1812.npz`) are never bundled; vertical refractivity lapse rate `DN` cascades from explicit input to optional `itur` P.453 `DN1` to a four-zone climate fallback (`27` to `55` N-units/km), and surface refractivity `N0` defaults to `325.0` N-units.

**Fixture provenance.** The 19 profiles come from [eeveetza/Py1812](https://github.com/eeveetza/Py1812) and were compared on 2026-12-23 with the [P.1812-8 validation examples v8.0](https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Software%20Products/P_1812_8.zip) published by ITU-R Working Party 3M. 15 of the 19 files are byte-identical. Two differ only in trailing empty CSV cells. The other two (`b2iseac.csv` and `b2iseac_vertical.csv`) also differ in the final newline and in the TX and RX coordinates, which the ITU copies give with one or two fewer digits; that changes results by less than `2e-10` dB. Inputs and reference values otherwise match for all 63 cases, and running the ITU copies gives the same maximum errors as above. File-level details are in [NOTICE](https://github.com/unicef/giga-spatial/blob/main/NOTICE).

**Delta-Bullington examples.** ITU-R also publishes [20 delta-Bullington validation cases (v13.2)](https://www.itu.int/en/ITU-R/study-groups/rsg3/rwp3m/Validation%20Example/Validation%20examples%20for%20the%20delta%20Bullington%20diffraction%20prediction%20method.docx) on four terrain paths. In a one-off comparison on 2026-12-23 with an 8,500 km effective Earth radius, GigaSpatial's total diffraction loss matched all 20 within `0.005` dB for horizontal polarization and `0.025` dB for vertical (the workbook does not state which it uses). The workbook takes the wavelength as `0.3 / f` (`f` in GHz) where GigaSpatial uses `0.2998 / f`; with that constant changed to `0.3`, the Bullington terms agree within `1e-12` dB. What remains is in the spherical-Earth term, where the workbook uses a different form of the ITU-R P.526-15 equations that it describes as equally valid.

Those 20 cases include three combinations of diffraction branches that the 63 SG3 cases and the 6 `Py1812` golden cases do not reach: a low TX with a high RX in the spherical-Earth height gain, an obstructed path where only the RX smooth-surface height is clamped to the terrain, and an obstructed path whose smooth profile is line-of-sight but still has loss. Two offline tests in `tests/processing/test_rf_p1812.py` cover them with synthetic profiles and reference values from `Py1812`.

These checks show that the code reproduces reference calculations. They say nothing about how close predictions come to field measurements; the [UK Ofcom benchmark](#uk-ofcom-field-accuracy) tests that separately. They do not imply endorsement by the ITU or the author of `Py1812`.

**P.1812-8 single-core speed.** On one Apple M1 Pro CPU core (single-threaded BLAS/OpenMP, pure NumPy, zero multiprocessing), evaluating every distance ring along 360 radials out to 15 km took:

| Workload (1 CPU core, Apple M1 Pro) | Spacing | Calls | Runtime | Per-call latency |
|---|---|---|---|---|
| 360 radials x 15 km, every ring (`>= 250` m) | 90 m | 58,680 | 4.59 s to 4.80 s | 0.078 ms to 0.082 ms |
| 360 radials x 15 km, every ring (`>= 250` m) | 30 m | 176,760 | 14.94 s (unscaled) | 0.085 ms |

**Viewshed timing gates.** Pure-NumPy `ViewshedAnalyzer` is bounded by `ViewshedConfig.max_cells = 4_500_000` (a 30 km radius at 30 m resolution) and gated at `<= 5.0` s for a 30 km geometric LOS sweep at 30 m and `<= 15.0` s for a 15 km Fresnel sweep at 30 m on one CPU core ([ADR 0016](../../adr/0016-rf-p1812-clutter-and-viewshed.md)).

## UK Ofcom field accuracy

The field benchmark evaluates P.1812-8 (`zone = 4` inland defaults, `dct = dcr = 500` km, 17 m TX, 1.5 m vehicle-roof RX, vertical polarization, `itur` `DN`) over NASA SRTM 30 m surface-model elevation used as `h` at three rural UK sites (Boston, Merthyr Tydfil, and Scar Hill) at 915.95 MHz and 5850.00 MHz, drawing deterministic 10-bin distance-stratified subsamples of 1,000 valid measurements per site (3,000 pooled per frequency, `seed = 0`).

Two configurations were run on identical profiles through `PathProfileBuilder`: uncluttered SRTM (`--clutter none`, explicit `R = 0`, the recommended SRTM setup) and the experimental three-layer global clutter stack (`--clutter global_stack`: ESA WorldCover 2020 + ETH Global Canopy Height 2020 + GHSL `GHS_BUILT_H_ANBH` 2018 at 100 m, zeroed at endpoints `0` and `-1`).

![UK Ofcom uncluttered SRTM 30 m surface-model benchmark showing RMSE and mean bias by site and frequency](../../assets/rf-link-analysis/ofcom-benchmark-light.svg#only-light)
![UK Ofcom uncluttered SRTM 30 m surface-model benchmark showing RMSE and mean bias by site and frequency](../../assets/rf-link-analysis/ofcom-benchmark-dark.svg#only-dark)

| Location (terrain) | Frequency (MHz) | `R = 0` bias (dB) | `R = 0` RMSE (dB) | `R = 0` MAE (dB) | Global stack bias (dB) | Global stack RMSE (dB) | Global stack MAE (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Boston (flat) | 915.95 | -2.11 | 8.15 | 6.42 | +14.75 | 15.89 | 14.79 |
| Merthyr Tydfil (hilly) | 915.95 | -2.73 | 9.41 | 7.46 | +11.57 | 13.86 | 11.86 |
| Scar Hill (rural/hilly) | 915.95 | +0.26 | 7.29 | 5.70 | +12.74 | 15.48 | 12.97 |
| **Pooled (N = 3,000)** | **915.95** | **-1.53** | **8.33** | **6.52** | **+13.02** | **15.11** | **13.21** |
| Boston (flat) | 5850.00 | -12.29 | 16.97 | 13.85 | +13.66 | 15.82 | 13.87 |
| Merthyr Tydfil (hilly) | 5850.00 | -5.22 | 17.00 | 12.47 | +12.88 | 15.12 | 13.13 |
| Scar Hill (rural/hilly) | 5850.00 | -0.36 | 10.62 | 7.99 | +14.28 | 16.60 | 14.56 |
| **Pooled (N = 3,000)** | **5850.00** | **-5.96** | **15.17** | **11.43** | **+13.61** | **15.86** | **13.85** |

Under the pre-registered Phase 2b confirmatory gates for the global clutter stack (5850.00 MHz pooled RMSE `<= 13.5` dB and bias in `[-4.0, +4.0]` dB, per-site RMSE `<= 15.5` dB and bias in `[-7.5, +5.0]` dB; 915.95 MHz pooled RMSE `<= 9.5` dB, per-site RMSE `<= 11.0` dB, pooled bias in `[-4.0, +4.0]` dB), 1 of 13 checks passed (Merthyr Tydfil 5850.00 MHz RMSE `15.12 <= 15.5` dB) and 12 failed. Adding global clutter on top of SRTM 30 m over-predicted loss by `+13.02` dB at 915.95 MHz and `+13.61` dB at 5850.00 MHz. Pre-registered reporting-only diagnostics (not used to tune the stack) explain why:

- **Near-terminal `R[n-2]` diffraction at 1.5 m RX:** 98.9% of 915.95 MHz paths (`2,966/3,000`) and 98.2% of 5850.00 MHz paths (`2,947/3,000`) had non-zero clutter at `R[n-2]` (about 30 m from the 1.5 m RX), and 100% had non-zero clutter at `R[1]`. Shifting interior sample positions `+15` m toward RX (holding endpoints fixed, so `R[n-2]` sits about 15 m from the 1.5 m RX) pushed pooled bias up to `+15.95` dB (`17.82` dB RMSE) at 915.95 MHz and `+16.80` dB (`18.78` dB RMSE) at 5850.00 MHz.
- **SRTM partial-DSM double-counting and ETH over open rural land:** In the WorldCover 2020 Table-2-only arm (no ETH or GHSL, so grassland `30` and cropland `40` are `0.0` m), pooled bias stayed positive (`+8.26` dB / `11.41` dB RMSE at 915.95 MHz; `+7.07` dB / `11.31` dB RMSE at 5850.00 MHz), reflecting SRTM's partial surface height plus near-terminal `R[n-2]` diffraction. Adding ETH Canopy Height over rural grassland and cropland added another `+4.76` dB bias at 915.95 MHz and `+6.54` dB at 5850.00 MHz, placing all 3,000 sampled 5850.00 MHz paths in the `vegetated_dominant` stratum.

Two other comparisons from the same benchmark guide input choices:

- **SRTM 30 m vs. 90 m (`R = 0`):** Switching from 90 m to 30 m reduces pooled RMSE by 0.38 dB at 915.95 MHz and 1.02 dB at 5850.00 MHz (1.67 dB at flat Boston 5850 MHz, where 90 m smooths crests and shifts links into apparent line-of-sight).
- **`itur` `DN` vs. climate-zone fallback:** Across all six 30 m `R = 0` datasets, `itur` `DN1` and the temperate `40.0` N-units/km fallback agree within `0.052` dB RMSE (and within `0.05` dB RMSE on the global clutter stack datasets).

Published P.1812 evaluations on Ofcom measurements give context, though the numbers are not directly comparable because the P.1812 revisions, clutter inputs, elevation models, site sets, and sampling differ from GigaSpatial's SRTM P.1812-8 runs over three rural sites, and GigaSpatial does not claim to outperform them:

| Study | P.1812 version | Geospatial inputs and scope | Published RMSE (dB) |
| --- | --- | --- | --- |
| Dempsey, Ethier, and Yanikomeroglu ([arXiv:2411.17752](https://arxiv.org/abs/2411.17752), *IEEE Antennas and Wireless Propagation Letters*, 2025, Table III) | P.1812-6 | 2D obstruction maps across 6 UK Ofcom cities | 8.8 to 13.4 (11.3 mean; 11.4 Boston, 13.4 Merthyr Tydfil) |
| Florea, Chateauvert, and Ethier ([arXiv:2501.11708](https://arxiv.org/abs/2501.11708)) | P.1812-7 | Rural low-RX UK Ofcom sites across 1 m to 100 m resolutions | 11.3 to 12.2 (GFCH); 13.9 to 15.3 (HAG) |

## Pitfalls and known limitations

**SRTM 5.8 GHz low-antenna negative bias.** Even though SRTM 30 m with `R = 0` is the recommended setup for built-in profiles, SRTM misses narrow hedgerows, individual trees, farm buildings, and embankments. With a 1.5 m receiver at 5850.00 MHz, pooled mean bias is -5.96 dB (15.17 dB RMSE), and flat Boston reaches -12.29 dB bias (16.97 dB RMSE) where 40.3% (403 of 1,000) of sampled links appear line-of-sight on SRTM. Elevated tower or rooftop masts clear much of the near-ground clutter seen at 1.5 m, though you should still watch for optimistic predictions on 5 GHz links with low antennas.

**Double-counting clutter on SRTM.** Do not combine `GlobalStackClutterSource` (or any full-height canopy/building raster) with SRTM surface-model elevations. Pair `GlobalStackClutterSource`, `RasterClutterSource`, or a custom callable with a bare-earth terrain profile `h` supplied offline.

**Profile sampling sensitivity with clutter.** When clutter is enabled, P.1812-8 loss depends on where interior samples fall relative to the endpoints. Shifting interior positions by `+15` m along the path while holding TX and RX fixed moved pooled mean bias by about 3 dB (`+2.93` dB at 915.95 MHz, `+3.19` dB at 5850.00 MHz). Keep `spacing_m >= 30.0` (the Section 3.2.1 floor) and treat single-path cluttered predictions for low antennas as sensitive to exact terminal placement.

**Inland radio-climatic zone default (ITU-R P.1812-8 Section 3.3).** When `zone=None`, `p1812_path_loss`, `PathProfileBuilder`, and `LinkBudgetAnalyzer` treat every sample as inland (`zone=4`) with `dct_km = dcr_km = 500.0` km (`zone_source="default_inland"`). That misses coastal and over-sea ducting at sites such as Boston, UK. GigaSpatial does not derive radio-climatic zones from coastlines automatically; pass explicit `zone`, `dct_km`, and `dcr_km` on coastal or maritime links.

**Missing atmospheric data without `itur`.** When `itur` is not installed and no `rain_rate_mm_hr` is supplied, `gas_loss_db`, `rain_loss_001_db`, and `p_rain` are `None` (`NaN` in batch GeoDataFrames) and `availability_pct` reflects multipath only. Install `giga-spatial[rf]` whenever you model links at 10 GHz or above or in high-rain climates.

**Viewshed scale cap and single-observer k-factor.** `ViewshedAnalyzer` hard-caps grids at `max_cells = 4_500_000` (30 km at 30 m) and uses a single median k-factor at the observer under `k_factors="itu-r-p453"`. For worst-case sub-refractive viewsheds, set `ViewshedConfig(k_factors="fixed", k_factor=0.6)`; for country-scale geometric grids above `max_cells`, use a coarser `resolution_m` or external `gdal_viewshed`.

**Two Earth radii across subpackages.** Distances in `SpatialNetwork` and `calculate_distance` use 6,371,009 m, while ITU-R elevation and RF code uses 6,371 km (0.14 m difference per 100 km). Do not expect bit-identical distance values when comparing a road network straight-line distance against an `SRTMManager` profile length.
