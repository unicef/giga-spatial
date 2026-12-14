"""Generate light and dark SVG figures for docs/concepts/rf-link-analysis.md.

Run from the repository root with PYTHONPATH=. :

    python docs/scripts/rf_link_analysis_figures.py

Outputs 10 SVG files under docs/assets/rf-link-analysis/:
- scenario-{a,b,c,d}-{light,dark}.svg
- ofcom-benchmark-{light,dark}.svg
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "giga-spatial-rf-concepts"
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gigaspatial.processing.elevation.los_analyzer import LOSAnalyzer  # noqa: E402
from gigaspatial.processing.rf import (  # noqa: E402
    LinkBudgetAnalyzer,
    LinkBudgetConfig,
    RadioConfig,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "assets" / "rf-link-analysis"

# Primary SRTM 30 m (itur DN) numbers from benchmarks/rf_p1812/results.md
OFCOM_SRTM30_ITUR = {
    "locations": [
        "Boston\n(flat)",
        "Merthyr Tydfil\n(hilly)",
        "Scar Hill\n(rural/hilly)",
        "Pooled\n(N = 3,000)",
    ],
    "rmse_915": [8.15, 9.41, 7.29, 8.33],
    "rmse_5850": [16.97, 17.00, 10.62, 15.17],
    "bias_915": [-2.11, -2.73, 0.26, -1.53],
    "bias_5850": [-12.29, -5.22, -0.36, -5.96],
}

THEMES = {
    "light": {
        "fig_bg": "#ffffff",
        "card_bg": "#f7f7f7",
        "card_border": "#dde1e7",
        "text": "#1a1a1a",
        "muted": "#5f6672",
        "grid": "#e2e6ec",
        "zero_grid": "#bfc7d4",
        "blue": "#277aff",
        "amber": "#d97706",
        "terrain_fill": "#d97706",
        "terrain_alpha": 0.18,
        "teal": "#0d9488",
        "fresnel_fill": "#0d9488",
        "fresnel_alpha": 0.14,
        "red": "#dc2626",
        "k_min_line": "#475569",
        "sens_line": "#64748b",
        "mast": "#1a1a1a",
        "dot_fill": "#ffffff",
        "dot_edge": "#1a1a1a",
    },
    "dark": {
        "fig_bg": "#1c1e22",
        "card_bg": "#16181c",
        "card_border": "#2b2f38",
        "text": "#e8eaed",
        "muted": "#9aa0a8",
        "grid": "#262a33",
        "zero_grid": "#434a59",
        "blue": "#6aa6ff",
        "amber": "#e59326",
        "terrain_fill": "#b45309",
        "terrain_alpha": 0.28,
        "teal": "#2eb89b",
        "fresnel_fill": "#2eb89b",
        "fresnel_alpha": 0.15,
        "red": "#ef5350",
        "k_min_line": "#cbd5e1",
        "sens_line": "#9aa0a8",
        "mast": "#e8eaed",
        "dot_fill": "#16181c",
        "dot_edge": "#ffffff",
    },
}


@dataclass(frozen=True)
class ScenarioSpec:
    key: str
    label: str
    radio: RadioConfig
    tx_height_m: float
    rx_height_m: float
    profile: pd.DataFrame
    bottleneck_label: str


def _make_profile(
    distance_km: float,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    elevations_m: np.ndarray,
) -> pd.DataFrame:
    n = len(elevations_m)
    return pd.DataFrame(
        {
            "distance_km": np.linspace(0.0, distance_km, n),
            "latitude": np.linspace(start_lat, end_lat, n),
            "longitude": np.linspace(start_lon, end_lon, n),
            "elevation": elevations_m,
        }
    )


def build_scenarios() -> list[tuple[ScenarioSpec, object]]:
    """Build and evaluate four illustrative scenarios via analyze_profile."""
    analyzer = LinkBudgetAnalyzer(
        config=LinkBudgetConfig(include_gas=True, include_rain=True)
    )

    # Scenario A: 5.8 GHz, 12 km, clear path, status == "clear"
    d_a = np.linspace(0.0, 12.0, 201)
    elev_a = 25.0 - 2.0 * np.cos(np.pi * d_a / 12.0)
    spec_a = ScenarioSpec(
        key="a",
        label="A: 5.8 GHz, 12 km (clear)",
        radio=RadioConfig(
            frequency_mhz=5800.0,
            tx_power_dbm=23.0,
            tx_gain_dbi=23.0,
            rx_gain_dbi=23.0,
            tx_loss_db=1.5,
            rx_loss_db=1.5,
            rx_sensitivity_dbm=-82.0,
            polarization="V",
        ),
        tx_height_m=20.0,
        rx_height_m=15.0,
        profile=_make_profile(12.0, 52.98, -0.02, 53.08, 0.04, elev_a),
        bottleneck_label="Tightest point",
    )
    res_a = analyzer.analyze_profile(
        spec_a.profile,
        radio=spec_a.radio,
        tx_height_m=spec_a.tx_height_m,
        rx_height_m=spec_a.rx_height_m,
    )
    assert res_a.los_result.passes_median_clearance is True
    assert res_a.los_result.passes_worst_case_clearance is True
    assert res_a.diffraction_loss_db == 0.0
    assert res_a.fade_margin_db >= 10.0
    assert res_a.availability_pct >= 99.9
    assert res_a.status == "clear"

    # Scenario B: 18 GHz, 18 km, clear path, rain outage makes it "marginal"
    d_b = np.linspace(0.0, 18.0, 201)
    # Gentle plateau with a low broad rise at mid-span so worst-case clearance passes
    # cleanly and the tightest point sits near mid-span.
    elev_b = 40.0 + 4.0 * np.sin(np.pi * d_b / 18.0)
    spec_b = ScenarioSpec(
        key="b",
        label="B: 18 GHz, 18 km (rain marginal)",
        radio=RadioConfig(
            frequency_mhz=18000.0,
            tx_power_dbm=20.0,
            tx_gain_dbi=34.0,
            rx_gain_dbi=34.0,
            tx_loss_db=1.5,
            rx_loss_db=1.5,
            rx_sensitivity_dbm=-75.0,
            polarization="V",
        ),
        tx_height_m=25.0,
        rx_height_m=25.0,
        profile=_make_profile(18.0, 1.30, 103.80, 1.44, 103.88, elev_b),
        bottleneck_label="Tightest point",
    )
    res_b = analyzer.analyze_profile(
        spec_b.profile,
        radio=spec_b.radio,
        tx_height_m=spec_b.tx_height_m,
        rx_height_m=spec_b.rx_height_m,
    )
    assert res_b.los_result.passes_median_clearance is True
    assert res_b.los_result.passes_worst_case_clearance is True
    assert res_b.diffraction_loss_db == 0.0
    assert res_b.fade_margin_db >= 10.0
    assert res_b.p_rain is not None and res_b.p_rain > res_b.p_multipath
    assert res_b.availability_pct < 99.9
    assert res_b.status == "marginal"

    # Scenario C: 5.8 GHz, 35 km, clear path, fade margin < 0 ("blocked")
    d_c = np.linspace(0.0, 35.0, 201)
    # Valley with a low broad central rise so tightest clearance sits near mid-span
    # while comfortably clearing 60% F1 under k = 0.6.
    elev_c = (
        135.0
        - 100.0 * np.sin(np.pi * d_c / 35.0)
        + 55.0 * np.exp(-0.5 * ((d_c - 17.5) / 4.5) ** 2)
    )
    spec_c = ScenarioSpec(
        key="c",
        label="C: 5.8 GHz, 35 km (blocked)",
        radio=RadioConfig(
            frequency_mhz=5800.0,
            tx_power_dbm=20.0,
            tx_gain_dbi=17.0,
            rx_gain_dbi=17.0,
            tx_loss_db=1.5,
            rx_loss_db=1.5,
            rx_sensitivity_dbm=-82.0,
            polarization="V",
        ),
        tx_height_m=25.0,
        rx_height_m=25.0,
        profile=_make_profile(35.0, 52.90, -0.10, 53.18, 0.12, elev_c),
        bottleneck_label="Tightest point",
    )
    res_c = analyzer.analyze_profile(
        spec_c.profile,
        radio=spec_c.radio,
        tx_height_m=spec_c.tx_height_m,
        rx_height_m=spec_c.rx_height_m,
    )
    assert res_c.los_result.passes_median_clearance is True
    assert res_c.los_result.passes_worst_case_clearance is True
    assert res_c.diffraction_loss_db == 0.0
    assert res_c.fade_margin_db < 0.0
    assert res_c.status == "blocked"

    # Scenario D: 900 MHz, 15 km, ridge fails LOSAnalyzer, link still closes ("marginal")
    d_d = np.linspace(0.0, 15.0, 201)
    baseline_d = 300.0 - 14.0 * (d_d / 15.0)
    ridge_d = 40.0 * np.exp(-0.5 * ((d_d - 6.8) / 0.95) ** 2)
    spec_d = ScenarioSpec(
        key="d",
        label="D: 900 MHz, 15 km (ridge marginal)",
        radio=RadioConfig(
            frequency_mhz=900.0,
            tx_power_dbm=33.0,
            tx_gain_dbi=12.0,
            rx_gain_dbi=12.0,
            tx_loss_db=2.0,
            rx_loss_db=2.0,
            rx_sensitivity_dbm=-95.0,
            polarization="V",
        ),
        tx_height_m=30.0,
        rx_height_m=30.0,
        profile=_make_profile(15.0, 52.95, -0.05, 53.07, 0.05, baseline_d + ridge_d),
        bottleneck_label="Ridge crest",
    )
    res_d = analyzer.analyze_profile(
        spec_d.profile,
        radio=spec_d.radio,
        tx_height_m=spec_d.tx_height_m,
        rx_height_m=spec_d.rx_height_m,
    )
    assert res_d.los_result.is_visual_los is False
    assert res_d.los_result.passes_worst_case_clearance is False
    assert res_d.diffraction_loss_db > 5.0
    assert res_d.fade_margin_db > 5.0
    assert res_d.status == "marginal"

    scenarios = [(spec_a, res_a), (spec_b, res_b), (spec_c, res_c), (spec_d, res_d)]
    for spec, res in scenarios:
        df = res.los_result.profile
        los = df["los_height_m"].to_numpy()
        f1 = df["fresnel_radius_m"].to_numpy()
        upper = los + f1
        lower = los - f1
        band_width = upper - lower
        assert band_width[0] <= 1e-6 and band_width[-1] <= 1e-6, (
            f"Scenario {spec.key} Fresnel band must pinch to 0 at TX/RX"
        )
        mid_idx = len(band_width) // 2
        assert band_width[mid_idx] > 0.0 and np.isclose(
            np.max(band_width), band_width[mid_idx], rtol=1e-3
        ), f"Scenario {spec.key} Fresnel band must be widest at mid-path"
        assert np.allclose(0.5 * (upper + lower), los), (
            f"Scenario {spec.key} Fresnel band must center on LOS slope"
        )

    return scenarios


def _draw_card_background(fig: plt.Figure, rect: list[float], t: dict) -> None:
    """Draw a rounded card background in figure coordinates behind an axes."""
    x0, y0, w, h = rect
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        transform=fig.transFigure,
        facecolor=t["card_bg"],
        edgecolor=t["card_border"],
        linewidth=1.1,
        zorder=0,
    )
    fig.patches.append(patch)


def _inline_legend(
    fig: plt.Figure,
    x_start: float,
    y_pos: float,
    items: list[tuple[str, str]],
    t: dict,
) -> None:
    """Draw compact inline legend dashes + labels matching reference style."""
    cursor = x_start
    for color, label in items:
        fig.text(
            cursor,
            y_pos,
            "—",
            color=color,
            fontsize=11.0,
            fontweight="bold",
            va="center",
            ha="left",
        )
        fig.text(
            cursor + 0.017,
            y_pos,
            label,
            color=t["muted"],
            fontsize=8.6,
            va="center",
            ha="left",
        )
        cursor += 0.025 + len(label) * 0.0056


def _plot_path_profile(
    fig: plt.Figure,
    ax: plt.Axes,
    card_rect: list[float],
    spec: ScenarioSpec,
    res: object,
    t: dict,
) -> None:
    """Render the left Path profile card."""
    ax.set_facecolor(t["card_bg"])
    df = res.los_result.profile
    d = df["distance_km"].to_numpy()
    eff_med = df["effective_terrain_median_m"].to_numpy()
    eff_wc = df["effective_terrain_worst_case_m"].to_numpy()
    los = df["los_height_m"].to_numpy()
    f1 = df["fresnel_radius_m"].to_numpy()

    # Vertical bounds with clean padding
    all_y = np.concatenate([eff_med, eff_wc, los - f1, los + f1])
    y_min_raw = float(np.min(all_y))
    y_max_raw = float(np.max(all_y))
    span = max(y_max_raw - y_min_raw, 15.0)
    y_low = np.floor((y_min_raw - 0.12 * span) / 5.0) * 5.0
    y_high = np.ceil((y_max_raw + 0.14 * span) / 5.0) * 5.0

    # Gridlines: horizontal only, ~3 clean ticks
    yticks = np.linspace(y_low, y_high, 4)
    yticks = np.round(yticks / 5.0) * 5.0
    yticks = np.unique(yticks)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{int(v)} m" for v in yticks], color=t["muted"], fontsize=8.2)
    ax.grid(True, axis="y", color=t["grid"], linewidth=0.8, zorder=1)
    ax.grid(False, axis="x")

    total_km = float(d[-1])

    # First Fresnel zone from LOSAnalyzer._fresnel_radius on a cosine-clustered grid
    # so the zero-width endpoints pinch smoothly at TX and RX while remaining exact.
    d_fres = total_km * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 401)))
    los_fres = np.interp(d_fres, d, los)
    wavelength_m = 300.0 / spec.radio.frequency_mhz
    f1_fres = LOSAnalyzer._fresnel_radius(d_fres, total_km, wavelength_m, zone_number=1)
    assert f1_fres[0] == 0.0 and f1_fres[-1] == 0.0

    # Fresnel zone ellipse around the sloped LOS line
    poly_x = np.concatenate([d_fres, d_fres[::-1]])
    poly_y = np.concatenate([los_fres + f1_fres, (los_fres - f1_fres)[::-1]])
    ax.fill(
        poly_x,
        poly_y,
        facecolor=t["fresnel_fill"],
        alpha=t["fresnel_alpha"],
        edgecolor="none",
        zorder=2,
    )
    ax.plot(d_fres, los_fres + f1_fres, color=t["teal"], alpha=0.35, linewidth=0.8, zorder=2)
    ax.plot(d_fres, los_fres - f1_fres, color=t["teal"], alpha=0.35, linewidth=0.8, zorder=2)

    # Median terrain + Earth bulge fill & curve
    ax.fill_between(
        d,
        y_low,
        eff_med,
        color=t["terrain_fill"],
        alpha=t["terrain_alpha"],
        zorder=3,
    )
    ax.plot(d, eff_med, color=t["amber"], linewidth=1.6, zorder=4)

    # Dashed worst-case k = 0.6 curve
    ax.plot(
        d,
        eff_wc,
        color=t["k_min_line"],
        linewidth=1.1,
        linestyle="--",
        alpha=0.85,
        zorder=5,
    )

    # Line of sight
    ax.plot(d, los, color=t["blue"], linewidth=1.8, zorder=6)

    # Masts
    ax.plot([d[0], d[0]], [eff_med[0], los[0]], color=t["mast"], linewidth=2.2, zorder=7)
    ax.plot([d[-1], d[-1]], [eff_med[-1], los[-1]], color=t["mast"], linewidth=2.2, zorder=7)
    ax.text(
        d[0] + 0.015 * d[-1],
        los[0] + 0.03 * (y_high - y_low),
        f"TX {spec.tx_height_m:.0f} m",
        color=t["text"],
        fontsize=8.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        zorder=8,
    )
    ax.text(
        d[-1] - 0.015 * d[-1],
        los[-1] + 0.03 * (y_high - y_low),
        f"RX {spec.rx_height_m:.0f} m",
        color=t["text"],
        fontsize=8.0,
        fontweight="bold",
        va="bottom",
        ha="right",
        zorder=8,
    )

    # Tightest-point marker on median terrain at worst-case bottleneck distance
    bn_km = float(res.los_result.bottleneck_distance_worst_case_km)
    bn_idx = int(np.argmin(np.abs(d - bn_km)))
    bn_x = float(d[bn_idx])
    bn_y = float(eff_med[bn_idx])
    ax.scatter(
        [bn_x],
        [bn_y],
        s=34,
        facecolor=t["dot_fill"],
        edgecolor=t["dot_edge"],
        linewidth=1.8,
        zorder=9,
    )
    # Place label cleanly above ridge crest (above k=0.6) or above/below tightest point
    if res.los_result.is_visual_los is False:
        label_y = float(eff_wc[bn_idx]) + 0.045 * (y_high - y_low)
        va = "bottom"
    elif bn_y > 0.62 * (y_low + y_high):
        label_y = bn_y - 0.075 * (y_high - y_low)
        va = "top"
    else:
        label_y = bn_y + 0.055 * (y_high - y_low)
        va = "bottom"
    ha = "center"
    if bn_x < 0.20 * d[-1]:
        ha = "left"
    elif bn_x > 0.80 * d[-1]:
        ha = "right"
    ax.text(
        bn_x,
        label_y,
        f"{spec.bottleneck_label}, {bn_x:.1f} km",
        color=t["text"],
        fontsize=7.9,
        fontweight="bold",
        ha=ha,
        va=va,
        zorder=10,
    )

    mid_km = total_km / 2.0
    mid_lbl = f"{mid_km:g} km"
    ax.set_xticks([0.0, mid_km, total_km])
    ax.set_xticklabels(
        ["0 km", mid_lbl, f"{total_km:g} km"],
        color=t["muted"],
        fontsize=8.2,
    )
    ax.set_xlim(-0.025 * total_km, 1.025 * total_km)
    ax.set_ylim(y_low, y_high)
    ax.tick_params(axis="both", length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Card title, inline legend, and footer
    x0, y0, w, h = card_rect
    fig.text(
        x0 + 0.022,
        y0 + h - 0.055,
        "Path profile",
        color=t["text"],
        fontsize=11.0,
        fontweight="bold",
        va="top",
        ha="left",
    )
    _inline_legend(
        fig,
        x0 + 0.022,
        y0 + h - 0.125,
        [
            (t["blue"], "Line of sight"),
            (t["amber"], "Terrain with Earth bulge"),
            (t["teal"], "First Fresnel zone"),
        ],
        t,
    )
    fig.text(
        x0 + 0.022,
        y0 + 0.028,
        "Illustrative synthetic profile (k = 4/3; dashed k = 0.6). Vertical scale exaggerated.",
        color=t["muted"],
        fontsize=6.9,
        va="bottom",
        ha="left",
    )


def _plot_waterfall(
    fig: plt.Figure,
    ax: plt.Axes,
    card_rect: list[float],
    spec: ScenarioSpec,
    res: object,
    t: dict,
) -> None:
    """Render the right Link budget horizontal waterfall card."""
    ax.set_facecolor(t["card_bg"])
    radio = spec.radio
    feeder_loss = -(radio.tx_loss_db + radio.rx_loss_db)
    gas = -float(res.gas_loss_db or 0.0)
    sens = float(radio.rx_sensitivity_dbm)
    rx = float(res.rx_power_dbm)
    margin = float(res.fade_margin_db)

    # Build cumulative steps
    # Each tuple: (label, start, end, color_key, value_str)
    rows: list[tuple[str, float, float, str, str]] = []
    cur = 0.0

    # 1. TX power
    rows.append(("TX power", 0.0, radio.tx_power_dbm, "blue", f"{radio.tx_power_dbm:+.1f} dBm"))
    cur = radio.tx_power_dbm

    # 2. TX antenna gain
    nxt = cur + radio.tx_gain_dbi
    rows.append(("TX antenna gain", cur, nxt, "blue", f"{radio.tx_gain_dbi:+.1f} dB"))
    cur = nxt

    # 3. RX antenna gain
    nxt = cur + radio.rx_gain_dbi
    rows.append(("RX antenna gain", cur, nxt, "blue", f"{radio.rx_gain_dbi:+.1f} dB"))
    cur = nxt

    # 4. Feeder losses
    nxt = cur + feeder_loss
    rows.append(("Feeder losses", cur, nxt, "amber", f"{feeder_loss:+.1f} dB"))
    cur = nxt

    # 5. Free-space loss
    nxt = cur - res.fspl_db
    rows.append(("Free-space loss", cur, nxt, "amber", f"{-res.fspl_db:+.1f} dB"))
    cur = nxt

    # 6. Diffraction
    nxt = cur - res.diffraction_loss_db
    diff_str = f"{-res.diffraction_loss_db:+.1f} dB" if res.diffraction_loss_db > 0 else "0.0 dB"
    rows.append(("Diffraction", cur, nxt, "amber", diff_str))
    cur = nxt

    # 7. Gas absorption
    nxt = cur + gas
    rows.append(("Gas absorption", cur, nxt, "amber", f"{gas:+.1f} dB"))
    cur = nxt

    # 8. Received power (result from 0 to rx)
    rows.append(("Received power", 0.0, rx, "teal", f"{rx:+.1f} dBm"))

    # 9. Fade margin (between sensitivity and rx_power)
    margin_color = "teal" if margin >= 0.0 else "red"
    rows.append(("Fade margin", sens, rx, margin_color, f"{margin:+.1f} dB"))

    # Determine clean x-axis limits
    all_x = [v for _, s, e, _, _ in rows for v in (s, e)] + [sens, 0.0]
    x_min_raw = min(all_x)
    x_max_raw = max(all_x)
    x_min = np.floor((x_min_raw - 12.0) / 25.0) * 25.0
    x_max = np.ceil((x_max_raw + 12.0) / 25.0) * 25.0

    # Vertical gridlines
    step = 50.0 if (x_max - x_min) >= 130.0 else 25.0
    xticks = np.arange(
        np.ceil(x_min / step) * step,
        np.floor(x_max / step) * step + 0.1,
        step,
    )
    for xt in xticks:
        col = t["zero_grid"] if abs(xt) < 1e-6 else t["grid"]
        lw = 1.0 if abs(xt) < 1e-6 else 0.75
        ax.axvline(xt, color=col, linewidth=lw, zorder=1)

    # Sensitivity vertical dashed line
    ax.axvline(sens, color=t["sens_line"], linestyle="--", linewidth=1.2, zorder=2)

    n_rows = len(rows)
    bar_h = 0.56
    min_vis_w = 0.012 * (x_max - x_min)

    for idx, (label, start, end, ckey, val_str) in enumerate(rows):
        y = n_rows - 1 - idx
        left = min(start, end)
        width = abs(end - start)
        if width < min_vis_w:
            # Center thin visible sliver so zero/small steps (e.g., gas, 0 dB diffraction) stay crisp
            left = 0.5 * (start + end) - 0.5 * min_vis_w
            width = min_vis_w

        patch = FancyBboxPatch(
            (left, y - bar_h / 2),
            width,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            mutation_aspect=0.12,
            facecolor=t[ckey],
            edgecolor="none",
            zorder=4,
        )
        ax.add_patch(patch)

        # Left gutter label
        ax.text(
            -0.02,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            color=t["text"] if idx >= n_rows - 2 else t["muted"],
            fontweight="bold" if idx >= n_rows - 2 else "normal",
            fontsize=8.2,
            va="center",
            ha="right",
            clip_on=False,
        )
        # Right gutter signed value
        val_color = t["red"] if (idx == n_rows - 1 and margin < 0.0) else t["text"]
        ax.text(
            1.02,
            y,
            val_str,
            transform=ax.get_yaxis_transform(),
            color=val_color,
            fontweight="bold" if idx >= n_rows - 2 else "normal",
            fontsize=8.2,
            va="center",
            ha="left",
            clip_on=False,
        )

    # Sensitivity label cleanly above top bar inside plot
    ax.text(
        sens,
        n_rows - 0.15,
        f"Sensitivity {sens:.1f} dBm",
        color=t["muted"],
        fontsize=7.8,
        va="bottom",
        ha="center",
        clip_on=False,
    )

    # Make fade margin clearly visible with a subtle callout badge next to the Fade margin bar
    margin_y = 0.0
    badge_x = max(sens, rx) + 0.025 * (x_max - x_min)
    ha_badge = "left"
    if badge_x > x_max - 0.22 * (x_max - x_min):
        badge_x = min(sens, rx) - 0.025 * (x_max - x_min)
        ha_badge = "right"
    ax.text(
        badge_x,
        margin_y,
        f"Margin {margin:+.1f} dB",
        color=t["red"] if margin < 0.0 else t["teal"],
        fontsize=7.6,
        fontweight="bold",
        va="center",
        ha=ha_badge,
        zorder=6,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.7, n_rows - 0.25)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(v)}" for v in xticks], color=t["muted"], fontsize=8.0)
    ax.set_yticks([])
    ax.set_xlabel("Signal level (dBm)", color=t["muted"], fontsize=8.3, labelpad=4)
    ax.tick_params(axis="x", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    x0, y0, w, h = card_rect
    fig.text(
        x0 + 0.022,
        y0 + h - 0.055,
        "Link budget",
        color=t["text"],
        fontsize=11.0,
        fontweight="bold",
        va="top",
        ha="left",
    )
    _inline_legend(
        fig,
        x0 + 0.022,
        y0 + h - 0.125,
        [
            (t["blue"], "Gain"),
            (t["amber"], "Loss"),
            (t["teal"], "Result"),
        ],
        t,
    )


def render_scenario_svg(
    spec: ScenarioSpec, res: object, theme_name: str, out_path: Path
) -> None:
    """Render one scenario SVG in either light or dark theme."""
    t = THEMES[theme_name]
    fig = plt.figure(figsize=(12.2, 4.9), facecolor=t["fig_bg"])

    left_card = [0.012, 0.03, 0.478, 0.94]
    right_card = [0.510, 0.03, 0.478, 0.94]

    _draw_card_background(fig, left_card, t)
    _draw_card_background(fig, right_card, t)

    has_rain_callout = (
        res.rain_loss_001_db is not None
        and res.p_rain is not None
        and res.availability_pct < 99.9
    )

    ax_left = fig.add_axes([0.072, 0.185, 0.400, 0.595])
    if has_rain_callout:
        ax_right = fig.add_axes([0.628, 0.245, 0.268, 0.545])
    else:
        ax_right = fig.add_axes([0.628, 0.165, 0.268, 0.625])
    ax_left.set_zorder(2)
    ax_right.set_zorder(2)

    _plot_path_profile(fig, ax_left, left_card, spec, res, t)
    _plot_waterfall(fig, ax_right, right_card, spec, res, t)

    if has_rain_callout:
        callout = FancyBboxPatch(
            (0.526, 0.048),
            0.446,
            0.090,
            boxstyle="round,pad=0.0,rounding_size=0.014",
            transform=fig.transFigure,
            facecolor=t["terrain_fill"],
            alpha=0.14 if theme_name == "light" else 0.22,
            edgecolor=t["amber"],
            linewidth=0.9,
            zorder=3,
        )
        fig.patches.append(callout)
        rain_text = (
            f"Rain at 0.01% of the year: {res.rain_loss_001_db:.1f} dB, "
            f"more than the {res.fade_margin_db:.1f} dB fade margin.\n"
            f"Availability {res.availability_pct:.2f}%."
        )
        fig.text(
            0.538,
            0.093,
            rain_text,
            color=t["text"],
            fontsize=7.6,
            fontweight="bold",
            va="center",
            ha="left",
            linespacing=1.35,
            zorder=4,
        )

    fig.savefig(
        out_path,
        format="svg",
        facecolor=t["fig_bg"],
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Date": None},
    )
    plt.close(fig)


def render_ofcom_svg(theme_name: str, out_path: Path) -> None:
    """Render the UK Ofcom SRTM 30 m benchmark SVG in light or dark theme."""
    t = THEMES[theme_name]
    locs = OFCOM_SRTM30_ITUR["locations"]
    x = np.arange(len(locs))
    width = 0.35

    fig = plt.figure(figsize=(12.2, 4.7), facecolor=t["fig_bg"])
    left_card = [0.012, 0.03, 0.478, 0.94]
    right_card = [0.510, 0.03, 0.478, 0.94]
    _draw_card_background(fig, left_card, t)
    _draw_card_background(fig, right_card, t)

    ax_rmse = fig.add_axes([0.072, 0.175, 0.398, 0.615])
    ax_bias = fig.add_axes([0.575, 0.175, 0.395, 0.615])
    ax_rmse.set_zorder(2)
    ax_bias.set_zorder(2)

    for ax, card_rect, title, v915, v5850, ylabel, ylim, is_bias in [
        (
            ax_rmse,
            left_card,
            "Ofcom rural RMSE (SRTM 30 m, lower is better)",
            OFCOM_SRTM30_ITUR["rmse_915"],
            OFCOM_SRTM30_ITUR["rmse_5850"],
            "RMSE (dB)",
            (0.0, 20.5),
            False,
        ),
        (
            ax_bias,
            right_card,
            "Ofcom rural mean bias (predicted - measured)",
            OFCOM_SRTM30_ITUR["bias_915"],
            OFCOM_SRTM30_ITUR["bias_5850"],
            "Mean bias (dB)",
            (-15.5, 3.0),
            True,
        ),
    ]:
        ax.set_facecolor(t["card_bg"])
        b1 = ax.bar(x - width / 2, v915, width, color=t["blue"], zorder=3)
        b2 = ax.bar(x + width / 2, v5850, width, color=t["amber"], zorder=3)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h >= 0:
                    lbl = f"+{h:.2f}" if is_bias else f"{h:.2f}"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 0.35,
                        lbl,
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        color=t["text"],
                    )
                else:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h - 0.35,
                        f"{h:.2f}",
                        ha="center",
                        va="top",
                        fontsize=8.2,
                        color=t["text"],
                    )

        if is_bias:
            ax.axhline(0.0, color=t["zero_grid"], linewidth=1.1, zorder=2)

        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(locs, color=t["muted"], fontsize=8.1)
        ax.set_ylabel(ylabel, color=t["muted"], fontsize=8.5)
        ax.tick_params(axis="y", colors=t["muted"], labelsize=8.1, length=0)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.grid(True, axis="y", color=t["grid"], linewidth=0.8, zorder=1)
        ax.grid(False, axis="x")
        for spine in ax.spines.values():
            spine.set_visible(False)

        x0, y0, w, h = card_rect
        fig.text(
            x0 + 0.022,
            y0 + h - 0.055,
            title,
            color=t["text"],
            fontsize=10.3,
            fontweight="bold",
            va="top",
            ha="left",
        )
        _inline_legend(
            fig,
            x0 + 0.022,
            y0 + h - 0.125,
            [(t["blue"], "915.95 MHz"), (t["amber"], "5850.00 MHz")],
            t,
        )

    fig.savefig(
        out_path,
        format="svg",
        facecolor=t["fig_bg"],
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Date": None},
    )
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = build_scenarios()

    report: dict[str, dict] = {}
    for spec, res in scenarios:
        for theme_name in ("light", "dark"):
            out_path = OUT_DIR / f"scenario-{spec.key}-{theme_name}.svg"
            render_scenario_svg(spec, res, theme_name, out_path)

        report[spec.key] = {
            "label": spec.label,
            "radio": spec.radio.model_dump(),
            "tx_height_m": spec.tx_height_m,
            "rx_height_m": spec.rx_height_m,
            "summary": res.summary(),
            "los": {
                "is_visual_los": res.los_result.is_visual_los,
                "passes_median_clearance": res.los_result.passes_median_clearance,
                "passes_worst_case_clearance": res.los_result.passes_worst_case_clearance,
                "margin_median_m": round(res.los_result.margin_median_m, 2),
                "margin_worst_case_m": round(res.los_result.margin_worst_case_m, 2),
                "bottleneck_distance_worst_case_km": round(
                    res.los_result.bottleneck_distance_worst_case_km, 2
                ),
                "k_factor_median": round(res.los_result.k_factor_median, 4),
                "k_factor_min": round(res.los_result.k_factor_min, 4),
            },
        }

    for theme_name in ("light", "dark"):
        render_ofcom_svg(theme_name, OUT_DIR / f"ofcom-benchmark-{theme_name}.svg")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
