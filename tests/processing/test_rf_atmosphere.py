"""Offline unit tests and optional itur smoke tests for ITU-R P.838, P.530, and atmospheric lookups."""

from __future__ import annotations

import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from gigaspatial.processing.rf import (
    GasAttenuationResult,
    RainOutageResult,
    gaseous_attenuation,
    multipath_outage_probability,
    rain_attenuation_001,
    rain_outage_probability,
    rain_specific_attenuation,
    rain_specific_attenuation_coefficients,
    rainfall_rate_001,
    refractivity_gradient_1pct,
    resolve_gaseous_attenuation,
    resolve_rain_outage,
)


# ---------------------------------------------------------------------------
# ITU-R P.838-3 Specific Rain Attenuation
# ---------------------------------------------------------------------------


class TestRainSpecificAttenuation:
    @pytest.mark.parametrize(
        ("frequency_mhz", "polarization", "expected_k", "expected_alpha"),
        [
            # Published ITU-R P.838-3 Table 5 reference coefficients (el=0 deg)
            (1_000.0, "H", 0.0000259, 0.9691),
            (1_000.0, "V", 0.0000308, 0.8592),
            (6_000.0, "H", 0.0007056, 1.5900),
            (6_000.0, "V", 0.0004878, 1.5728),
            (10_000.0, "H", 0.01217, 1.2571),
            (10_000.0, "V", 0.01129, 1.2156),
            (18_000.0, "H", 0.07078, 1.0818),
            (18_000.0, "V", 0.07708, 1.0025),
            (38_000.0, "H", 0.4001, 0.8816),
            (38_000.0, "V", 0.3844, 0.8552),
            (100_000.0, "H", 1.3671, 0.6815),
            (100_000.0, "V", 1.3680, 0.6765),
        ],
    )
    def test_coefficients_match_itu_r_p838_3_table_5(
        self, frequency_mhz, polarization, expected_k, expected_alpha
    ):
        k, alpha = rain_specific_attenuation_coefficients(
            frequency_mhz=frequency_mhz,
            polarization=polarization,
            elevation_angle_deg=0.0,
        )
        assert isinstance(k, float)
        assert isinstance(alpha, float)
        assert k == pytest.approx(expected_k, rel=1e-3)
        assert alpha == pytest.approx(expected_alpha, rel=1e-3)

    def test_circular_polarization_and_elevation_angle_invariants(self):
        k_h, a_h = rain_specific_attenuation_coefficients(18_000.0, "H", elevation_angle_deg=0.0)
        k_v, a_v = rain_specific_attenuation_coefficients(18_000.0, "V", elevation_angle_deg=0.0)
        k_c, a_c = rain_specific_attenuation_coefficients(18_000.0, "C", elevation_angle_deg=0.0)

        # At el=0, circular (tau=45 deg) gives arithmetic mean for k and k-weighted mean for alpha
        assert k_c == pytest.approx(0.5 * (k_h + k_v), rel=1e-12)
        assert a_c == pytest.approx((k_h * a_h + k_v * a_v) / (k_h + k_v), rel=1e-12)

        # Circular polarization is invariant to path elevation angle
        k_c_45, a_c_45 = rain_specific_attenuation_coefficients(
            18_000.0, "C", elevation_angle_deg=45.0
        )
        assert k_c_45 == pytest.approx(k_c, rel=1e-12)
        assert a_c_45 == pytest.approx(a_c, rel=1e-12)

        # At vertical elevation (90 deg), H, V, and C converge to the same coefficients
        k_h_90, a_h_90 = rain_specific_attenuation_coefficients(
            18_000.0, "H", elevation_angle_deg=90.0
        )
        k_v_90, a_v_90 = rain_specific_attenuation_coefficients(
            18_000.0, "V", elevation_angle_deg=90.0
        )
        assert k_h_90 == pytest.approx(k_c, rel=1e-12)
        assert k_v_90 == pytest.approx(k_c, rel=1e-12)
        assert a_h_90 == pytest.approx(a_c, rel=1e-12)
        assert a_v_90 == pytest.approx(a_c, rel=1e-12)

        # Elevation angle symmetry: +theta and -theta produce identical values
        k_pos, a_pos = rain_specific_attenuation_coefficients(
            18_000.0, "H", elevation_angle_deg=15.0
        )
        k_neg, a_neg = rain_specific_attenuation_coefficients(
            18_000.0, "H", elevation_angle_deg=-15.0
        )
        assert k_pos == pytest.approx(k_neg, rel=1e-12)
        assert a_pos == pytest.approx(a_neg, rel=1e-12)

    def test_specific_attenuation_matches_reference_and_monotonic_invariants(self):
        # At 18 GHz, V-pol, el=0, R=42 mm/hr: k=0.077076, alpha=1.0025 -> ~3.2676 dB/km
        gamma = rain_specific_attenuation(
            frequency_mhz=18_000.0,
            rain_rate_mm_hr=42.0,
            polarization="V",
            elevation_angle_deg=0.0,
        )
        assert isinstance(gamma, float)
        assert gamma == pytest.approx(3.2676, rel=1e-3)

        # Zero rain rate produces zero attenuation
        assert rain_specific_attenuation(18_000.0, 0.0, "V") == 0.0

        # Strictly monotonic with rain rate (vectorized)
        rates = np.array([0.0, 5.0, 20.0, 50.0, 100.0])
        gammas_by_rate = rain_specific_attenuation(18_000.0, rates, "H")
        assert isinstance(gammas_by_rate, np.ndarray)
        assert gammas_by_rate[0] == 0.0
        assert np.all(np.diff(gammas_by_rate) > 0.0)

        # Monotonic with frequency from sub-GHz through 100 GHz (no blow-up below 1 GHz)
        freqs = np.array([100.0, 400.0, 900.0, 1_000.0, 5_000.0, 10_000.0, 18_000.0, 38_000.0, 100_000.0])
        gammas_by_freq = rain_specific_attenuation(freqs, 42.0, "V")
        assert isinstance(gammas_by_freq, np.ndarray)
        assert np.all(gammas_by_freq > 0.0)
        assert np.all(np.diff(gammas_by_freq) > 0.0)
        assert gammas_by_freq[0] < 1e-4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"frequency_mhz": 0.0},
            {"frequency_mhz": -1000.0},
            {"frequency_mhz": 1_000_001.0},
            {"frequency_mhz": np.nan},
            {"rain_rate_mm_hr": -1.0},
            {"rain_rate_mm_hr": np.inf},
            {"polarization": "X"},
            {"polarization": "h"},
            {"elevation_angle_deg": 91.0},
            {"elevation_angle_deg": -91.0},
            {"elevation_angle_deg": np.nan},
        ],
    )
    def test_rejects_invalid_inputs(self, kwargs):
        defaults = {
            "frequency_mhz": 18_000.0,
            "rain_rate_mm_hr": 25.0,
            "polarization": "V",
            "elevation_angle_deg": 0.0,
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError):
            rain_specific_attenuation(**defaults)


# ---------------------------------------------------------------------------
# ITU-R P.530 Rain Attenuation (0.01%) and Rain Outage Probability
# ---------------------------------------------------------------------------


class TestRainAttenuationAndOutage:
    @pytest.mark.parametrize(
        ("distance_km", "frequency_mhz", "rain_rate_mm_hr", "expected_db"),
        [
            # ITU-R P.530-17 Section 2.4.1 Eq. (32)-(33) reference values (V-pol, el=0)
            (10.0, 6_000.0, 42.0, 1.046),
            (10.0, 10_000.0, 42.0, 6.931),
            (10.0, 18_000.0, 42.0, 20.602),
            (10.0, 38_000.0, 42.0, 52.498),
        ],
    )
    def test_rain_attenuation_001_matches_itu_r_p530_reference_values(
        self, distance_km, frequency_mhz, rain_rate_mm_hr, expected_db
    ):
        a001 = rain_attenuation_001(
            distance_km=distance_km,
            frequency_mhz=frequency_mhz,
            rain_rate_mm_hr=rain_rate_mm_hr,
            polarization="V",
            elevation_angle_deg=0.0,
        )
        assert isinstance(a001, float)
        assert a001 == pytest.approx(expected_db, rel=1e-3)

    def test_rain_attenuation_001_handles_negative_distance_factor_denominator_and_zero_rain(self):
        # At d=20 km, f=1 GHz, R=42 mm/hr, Eq. (32) denominator is negative (-0.016);
        # ITU-R P.530 clamps r = 2.5, so d_eff = 50 km and A_0.01 stays positive.
        a001 = rain_attenuation_001(
            distance_km=20.0,
            frequency_mhz=1_000.0,
            rain_rate_mm_hr=42.0,
            polarization="V",
        )
        gamma = rain_specific_attenuation(1_000.0, 42.0, "V")
        assert a001 > 0.0
        assert a001 == pytest.approx(gamma * 2.5 * 20.0, rel=1e-12)

        assert rain_attenuation_001(10.0, 18_000.0, 0.0) == 0.0

    def test_rain_attenuation_001_monotonic_with_distance_frequency_and_rain_rate(self):
        by_dist = [
            rain_attenuation_001(d, 18_000.0, 42.0, "V")
            for d in (0.5, 2.0, 5.0, 10.0, 20.0, 40.0)
        ]
        assert np.all(np.diff(by_dist) > 0.0)

        by_freq = [
            rain_attenuation_001(10.0, f, 42.0, "V")
            for f in (2_000.0, 6_000.0, 10_000.0, 18_000.0, 38_000.0)
        ]
        assert np.all(np.diff(by_freq) > 0.0)

        by_rain = [
            rain_attenuation_001(10.0, 18_000.0, r, "V")
            for r in (0.0, 5.0, 20.0, 42.0, 100.0)
        ]
        assert np.all(np.diff(by_rain) > 0.0)

    def test_rain_outage_probability_at_a001_equals_approx_1e_minus_4(self):
        # When fade_margin_db == rain_loss_001_db, exceedance is ~0.01% -> p_rain ~ 1e-4.
        a001 = rain_attenuation_001(10.0, 18_000.0, 42.0, "V")
        p_rain = rain_outage_probability(
            fade_margin_db=a001,
            distance_km=10.0,
            frequency_mhz=18_000.0,
            rain_rate_mm_hr=42.0,
            polarization="V",
        )
        assert isinstance(p_rain, float)
        assert p_rain == pytest.approx(0.00009946, rel=1e-3)

    def test_rain_outage_probability_boundary_and_monotonic_invariants(self):
        # Zero rain rate -> zero rain outage even at low or non-positive fade margin
        assert rain_outage_probability(10.0, 10.0, 18_000.0, 0.0) == 0.0
        assert rain_outage_probability(-5.0, 10.0, 18_000.0, 0.0) == 0.0

        # Non-positive fade margin with positive rain -> 100% outage (1.0)
        assert rain_outage_probability(0.0, 10.0, 18_000.0, 42.0) == 1.0
        assert rain_outage_probability(-3.0, 10.0, 18_000.0, 42.0) == 1.0

        # Enormous fade margin -> effectively zero rain outage (never crashes or NaN)
        p_huge_margin = rain_outage_probability(500.0, 10.0, 38_000.0, 42.0)
        assert p_huge_margin == 0.0

        # Higher fade margin strictly decreases rain outage probability
        margins = [2.0, 5.0, 10.0, 20.0, 35.0]
        outages_by_margin = [
            rain_outage_probability(m, 10.0, 18_000.0, 42.0, "V") for m in margins
        ]
        assert all(0.0 <= p <= 1.0 for p in outages_by_margin)
        assert np.all(np.diff(outages_by_margin) < 0.0)

        # Higher rain rate, distance, and frequency strictly increase rain outage
        outages_by_rain = [
            rain_outage_probability(15.0, 10.0, 18_000.0, r, "V")
            for r in (10.0, 25.0, 42.0, 80.0)
        ]
        assert np.all(np.diff(outages_by_rain) > 0.0)

        outages_by_dist = [
            rain_outage_probability(15.0, d, 18_000.0, 42.0, "V")
            for d in (2.0, 5.0, 10.0, 20.0)
        ]
        assert np.all(np.diff(outages_by_dist) > 0.0)

        outages_by_freq = [
            rain_outage_probability(15.0, 10.0, f, 42.0, "V")
            for f in (6_000.0, 10_000.0, 18_000.0, 38_000.0)
        ]
        assert np.all(np.diff(outages_by_freq) > 0.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"distance_km": 0.0},
            {"distance_km": -5.0},
            {"distance_km": np.nan},
            {"fade_margin_db": np.nan},
            {"fade_margin_db": np.inf},
            {"rain_rate_mm_hr": -1.0},
            {"frequency_mhz": 0.0},
            {"polarization": "Z"},
        ],
    )
    def test_rain_outage_rejects_invalid_inputs(self, kwargs):
        defaults = {
            "fade_margin_db": 15.0,
            "distance_km": 10.0,
            "frequency_mhz": 18_000.0,
            "rain_rate_mm_hr": 42.0,
            "polarization": "V",
            "elevation_angle_deg": 0.0,
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError):
            rain_outage_probability(**defaults)


# ---------------------------------------------------------------------------
# ITU-R P.530 Multipath Fade Outage Probability
# ---------------------------------------------------------------------------


class TestMultipathOutage:
    def test_deep_and_shallow_fading_match_p530_annual_and_are_continuous_at_transition(self):
        # 15 km flat path at 6 GHz, h_e = h_r = 100 m, K = 10^(-4.06) = 8.7096e-5:
        # p0 = K * 15^3.1 * 6^0.8 * 10^(-0.089) = 1.3164%, At = 25.14317 dB.
        # Worst-month to annual conversion (P.530 Section 2.3.3, conservative lat=None -> |cos(2*lat)|=1):
        # Delta_G = 10.5 - 5.6 * log10(2.1) - 2.7 * log10(15) = 5.5159 dB -> divisor = 3.5612.
        k_val = 10.0 ** (-4.6 - 0.0027 * (-200.0))

        # Deep fading (A = 30 dB > At): p_W / 100 = 1.3164e-5 -> p_annual = 3.6966e-6
        p_deep = multipath_outage_probability(
            fade_margin_db=30.0,
            distance_km=15.0,
            frequency_mhz=6_000.0,
            tx_elevation_m=100.0,
            rx_elevation_m=100.0,
            geoclimatic_factor=k_val,
        )
        assert isinstance(p_deep, float)
        assert p_deep == pytest.approx(3.6966e-6, rel=1e-3)

        # Shallow fading (A = 10 dB < At): p_W / 100 = 1.579e-3 -> p_annual = 4.434e-4
        p_shallow = multipath_outage_probability(
            fade_margin_db=10.0,
            distance_km=15.0,
            frequency_mhz=6_000.0,
            tx_elevation_m=100.0,
            rx_elevation_m=100.0,
            geoclimatic_factor=k_val,
        )
        assert p_shallow == pytest.approx(4.434e-4, rel=1e-2)

        # Continuity across transition fade depth At = 25.143 dB
        at_db = 25.14317
        p_below = multipath_outage_probability(
            fade_margin_db=at_db - 1e-3,
            distance_km=15.0,
            frequency_mhz=6_000.0,
            tx_elevation_m=100.0,
            rx_elevation_m=100.0,
            geoclimatic_factor=k_val,
        )
        p_at = multipath_outage_probability(
            fade_margin_db=at_db,
            distance_km=15.0,
            frequency_mhz=6_000.0,
            tx_elevation_m=100.0,
            rx_elevation_m=100.0,
            geoclimatic_factor=k_val,
        )
        p_above = multipath_outage_probability(
            fade_margin_db=at_db + 1e-3,
            distance_km=15.0,
            frequency_mhz=6_000.0,
            tx_elevation_m=100.0,
            rx_elevation_m=100.0,
            geoclimatic_factor=k_val,
        )
        assert p_below > p_at > p_above
        assert abs(p_below - p_above) / p_at < 1e-3

    def test_multipath_physical_invariants_and_boundary_conditions(self):
        k_val = 8.7e-5

        # Non-positive fade margin -> 100% outage (1.0)
        assert multipath_outage_probability(0.0, 15.0, 6_000.0, 100.0, 100.0, geoclimatic_factor=k_val) == 1.0
        assert multipath_outage_probability(-5.0, 15.0, 6_000.0, 100.0, 100.0, geoclimatic_factor=k_val) == 1.0

        # Higher fade margin strictly reduces outage
        by_margin = [
            multipath_outage_probability(m, 15.0, 6_000.0, 100.0, 100.0, geoclimatic_factor=k_val)
            for m in (2.0, 10.0, 20.0, 30.0, 45.0)
        ]
        assert all(0.0 <= p <= 1.0 for p in by_margin)
        assert np.all(np.diff(by_margin) < 0.0)

        # Longer path, higher frequency, and higher K strictly increase outage
        by_dist = [
            multipath_outage_probability(25.0, d, 6_000.0, 100.0, 100.0, geoclimatic_factor=k_val)
            for d in (2.0, 5.0, 15.0, 30.0, 50.0)
        ]
        assert np.all(np.diff(by_dist) > 0.0)

        by_freq = [
            multipath_outage_probability(25.0, 15.0, f, 100.0, 100.0, geoclimatic_factor=k_val)
            for f in (900.0, 2_400.0, 6_000.0, 18_000.0)
        ]
        assert np.all(np.diff(by_freq) > 0.0)

        by_k = [
            multipath_outage_probability(25.0, 15.0, 6_000.0, 100.0, 100.0, geoclimatic_factor=k)
            for k in (3.0e-5, 8.0e-5, 2.0e-4)
        ]
        assert np.all(np.diff(by_k) > 0.0)

        # Steeper path inclination and higher lower-antenna elevation reduce multipath outage
        p_flat = multipath_outage_probability(25.0, 15.0, 6_000.0, 100.0, 100.0, geoclimatic_factor=k_val)
        p_inclined = multipath_outage_probability(25.0, 15.0, 6_000.0, 100.0, 400.0, geoclimatic_factor=k_val)
        p_high_alt = multipath_outage_probability(25.0, 15.0, 6_000.0, 1500.0, 1500.0, geoclimatic_factor=k_val)
        assert p_inclined < p_flat
        assert p_high_alt < p_flat

    def test_uses_climate_zone_fallback_when_itur_is_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)

        # Climate-zone 1% refractivity gradient fallback ordering: tropical more negative than polar
        dn_tropical = refractivity_gradient_1pct(-1.95, 30.06, allow_fallback=True)
        dn_subtropical = refractivity_gradient_1pct(24.71, 46.67, allow_fallback=True)
        dn_temperate = refractivity_gradient_1pct(40.42, -3.70, allow_fallback=True)
        dn_polar = refractivity_gradient_1pct(69.65, 18.96, allow_fallback=True)
        assert dn_tropical < dn_subtropical < dn_temperate < dn_polar < 0.0

        p_tropical = multipath_outage_probability(
            25.0, 15.0, 6_000.0, 100.0, 100.0, lat=-1.95, lon=30.06
        )
        p_subtropical_dry = multipath_outage_probability(
            25.0, 15.0, 6_000.0, 100.0, 100.0, lat=24.71, lon=46.67
        )
        p_temperate = multipath_outage_probability(
            25.0, 15.0, 6_000.0, 100.0, 100.0, lat=40.42, lon=-3.70
        )
        assert p_tropical > p_subtropical_dry > p_temperate > 0.0

    def test_uses_itur_p453_dn65_when_available_and_honors_explicit_geoclimatic_override(
        self, monkeypatch
    ):
        calls = []

        def fake_dn65(lat, lon, p):
            calls.append((lat, lon, p))
            return SimpleNamespace(value=-310.0)

        fake_itur = SimpleNamespace(
            models=SimpleNamespace(itu453=SimpleNamespace(DN65=fake_dn65))
        )
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        p_from_itur = multipath_outage_probability(
            25.0, 15.0, 6_000.0, 100.0, 100.0, lat=40.0, lon=-3.0
        )
        assert calls == [(40.0, -3.0, 1)]

        k_expected = 10.0 ** (-4.6 - 0.0027 * (-310.0))
        expected_from_explicit = multipath_outage_probability(
            25.0,
            15.0,
            6_000.0,
            100.0,
            100.0,
            lat=40.0,
            lon=-3.0,
            geoclimatic_factor=k_expected,
        )
        assert p_from_itur == pytest.approx(expected_from_explicit, rel=1e-12)
        # Explicit geoclimatic_factor override must not invoke itur
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lat": None, "lon": None, "geoclimatic_factor": None},
            {"lat": 40.0, "lon": None},
            {"lat": 95.0, "lon": 0.0},
            {"lat": 0.0, "lon": 185.0},
            {"geoclimatic_factor": 0.0},
            {"geoclimatic_factor": -1e-4},
            {"distance_km": 0.0},
            {"frequency_mhz": -100.0},
            {"fade_margin_db": np.nan},
            {"tx_elevation_m": np.inf},
            {"rx_elevation_m": np.nan},
        ],
    )
    def test_multipath_rejects_invalid_inputs(self, kwargs):
        defaults = {
            "fade_margin_db": 20.0,
            "distance_km": 15.0,
            "frequency_mhz": 6_000.0,
            "tx_elevation_m": 100.0,
            "rx_elevation_m": 100.0,
            "lat": 40.0,
            "lon": -3.0,
            "geoclimatic_factor": None,
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError):
            multipath_outage_probability(**defaults)


# ---------------------------------------------------------------------------
# Optional itur Wrappers and Tri-State Atmospheric Resolution
# ---------------------------------------------------------------------------


def _make_fake_itur(
    *,
    gas_db: float = 0.58,
    rain_rate: float = 42.0,
    dn65: float = -195.0,
):
    calls: dict[str, list[tuple]] = {"itu676": [], "itu837": [], "itu453": []}

    def fake_gas(r, f, el, rho, P, T, mode):
        calls["itu676"].append((r, f, el, rho, P, T, mode))
        return SimpleNamespace(value=gas_db)

    def fake_rain_rate(lat, lon, p):
        calls["itu837"].append((lat, lon, p))
        return SimpleNamespace(value=rain_rate)

    def fake_dn65(lat, lon, p):
        calls["itu453"].append((lat, lon, p))
        return SimpleNamespace(value=dn65)

    fake_pkg = SimpleNamespace(
        models=SimpleNamespace(
            itu676=SimpleNamespace(gaseous_attenuation_terrestrial_path=fake_gas),
            itu837=SimpleNamespace(rainfall_rate=fake_rain_rate),
            itu453=SimpleNamespace(DN65=fake_dn65),
        )
    )
    return fake_pkg, calls


class TestOptionalIturWrappers:
    def test_direct_wrappers_call_expected_itur_signatures(self, monkeypatch):
        fake_itur, calls = _make_fake_itur(gas_db=0.575, rain_rate=49.57, dn65=-193.5)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        gas = gaseous_attenuation(distance_km=10.0, frequency_mhz=18_000.0, elevation_angle_deg=1.5)
        assert gas == pytest.approx(0.575)
        assert calls["itu676"] == [(10.0, 18.0, 1.5, 7.5, 1013.25, 288.15, "exact")]

        r001 = rainfall_rate_001(lat=-1.95, lon=30.06)
        assert r001 == pytest.approx(49.57)
        assert calls["itu837"] == [(-1.95, 30.06, 0.01)]

        dn1 = refractivity_gradient_1pct(lat=-1.95, lon=30.06, allow_fallback=False)
        assert dn1 == pytest.approx(-193.5)
        assert calls["itu453"] == [(-1.95, 30.06, 1)]

    def test_direct_wrappers_raise_import_error_with_install_hint_when_itur_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)

        with pytest.raises(ImportError, match=r"pip install 'giga-spatial\[rf\]'"):
            gaseous_attenuation(distance_km=10.0, frequency_mhz=18_000.0)

        with pytest.raises(ImportError, match=r"pip install 'giga-spatial\[rf\]'"):
            rainfall_rate_001(lat=-1.95, lon=30.06)

        with pytest.raises(ImportError, match=r"pip install 'giga-spatial\[rf\]'"):
            refractivity_gradient_1pct(lat=-1.95, lon=30.06, allow_fallback=False)

    @pytest.mark.parametrize("include_gas", [None, True])
    def test_resolve_gas_uses_itur_when_present(self, monkeypatch, include_gas):
        fake_itur, calls = _make_fake_itur(gas_db=0.61)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = resolve_gaseous_attenuation(
                distance_km=10.0, frequency_mhz=18_000.0, include_gas=include_gas
            )

        assert isinstance(res, GasAttenuationResult)
        assert res.gas_loss_db == pytest.approx(0.61)
        assert res.skipped is False
        assert res.source == "itu-r-p676"
        assert len(calls["itu676"]) == 1
        assert caught == []

    def test_resolve_gas_true_raises_import_error_when_itur_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)

        with pytest.raises(ImportError, match=r"pip install 'giga-spatial\[rf\]'"):
            resolve_gaseous_attenuation(
                distance_km=10.0, frequency_mhz=5_800.0, include_gas=True
            )

    @pytest.mark.parametrize("itur_present", [False, True])
    def test_resolve_gas_false_skips_even_when_itur_installed(self, monkeypatch, itur_present):
        if itur_present:
            fake_itur, calls = _make_fake_itur(gas_db=0.61)
            monkeypatch.setitem(sys.modules, "itur", fake_itur)
        else:
            calls = {"itu676": []}
            monkeypatch.setitem(sys.modules, "itur", None)

        # Below 10 GHz: skipped silently, returns None (never 0.0)
        with warnings.catch_warnings(record=True) as caught_low:
            warnings.simplefilter("always")
            low = resolve_gaseous_attenuation(
                distance_km=10.0, frequency_mhz=5_800.0, include_gas=False
            )
        assert low.gas_loss_db is None
        assert low.skipped is True
        assert low.source == "skipped"
        assert caught_low == []

        # At 10 GHz and above: emits UserWarning
        for freq_mhz in (10_000.0, 18_000.0):
            with pytest.warns(UserWarning, match=r"gaseous attenuation"):
                high = resolve_gaseous_attenuation(
                    distance_km=10.0, frequency_mhz=freq_mhz, include_gas=False
                )
            assert high.gas_loss_db is None
            assert high.skipped is True
            assert high.source == "skipped"

        assert calls["itu676"] == []

    def test_resolve_gas_none_skips_with_warning_at_or_above_10ghz_when_itur_absent(
        self, monkeypatch
    ):
        monkeypatch.setitem(sys.modules, "itur", None)

        with warnings.catch_warnings(record=True) as caught_low:
            warnings.simplefilter("always")
            low = resolve_gaseous_attenuation(
                distance_km=10.0, frequency_mhz=9_999.0, include_gas=None
            )
        assert low.gas_loss_db is None
        assert low.skipped is True
        assert low.source == "skipped"
        assert caught_low == []

        with pytest.warns(UserWarning, match=r"gaseous attenuation"):
            high = resolve_gaseous_attenuation(
                distance_km=10.0, frequency_mhz=10_000.0, include_gas=None
            )
        assert high.gas_loss_db is None
        assert high.skipped is True
        assert high.source == "skipped"

    @pytest.mark.parametrize("include_rain", [None, True])
    def test_resolve_rain_uses_itur_p837_when_present_and_no_explicit_rate(
        self, monkeypatch, include_rain
    ):
        fake_itur, calls = _make_fake_itur(rain_rate=42.0)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = resolve_rain_outage(
                fade_margin_db=20.602,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                lat=-1.95,
                lon=30.06,
                include_rain=include_rain,
            )

        assert isinstance(res, RainOutageResult)
        assert res.rain_rate_mm_hr == pytest.approx(42.0)
        assert res.rain_loss_001_db == pytest.approx(20.602, rel=1e-3)
        assert res.p_rain == pytest.approx(0.00009946, rel=1e-2)
        assert res.skipped is False
        assert res.multipath_only is False
        assert res.source == "itu-r-p837"
        assert calls["itu837"] == [(-1.95, 30.06, 0.01)]
        assert caught == []

    @pytest.mark.parametrize("include_rain", [None, True])
    @pytest.mark.parametrize("itur_present", [False, True])
    def test_resolve_rain_explicit_rate_satisfies_none_and_true_offline_and_online(
        self, monkeypatch, include_rain, itur_present
    ):
        if itur_present:
            fake_itur, calls = _make_fake_itur(rain_rate=99.0)
            monkeypatch.setitem(sys.modules, "itur", fake_itur)
        else:
            calls = {"itu837": []}
            monkeypatch.setitem(sys.modules, "itur", None)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = resolve_rain_outage(
                fade_margin_db=20.602,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                include_rain=include_rain,
                rain_rate_mm_hr=42.0,
            )

        assert res.rain_rate_mm_hr == pytest.approx(42.0)
        assert res.rain_loss_001_db == pytest.approx(20.602, rel=1e-3)
        assert res.p_rain == pytest.approx(0.00009946, rel=1e-2)
        assert res.skipped is False
        assert res.multipath_only is False
        assert res.source == "explicit"
        assert calls["itu837"] == []
        assert caught == []

    def test_resolve_rain_true_without_explicit_rate_raises_import_error_when_itur_absent(
        self, monkeypatch
    ):
        monkeypatch.setitem(sys.modules, "itur", None)

        with pytest.raises(ImportError, match=r"pip install 'giga-spatial\[rf\]'"):
            resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                lat=-1.95,
                lon=30.06,
                include_rain=True,
            )

    def test_resolve_rain_none_without_rate_skips_when_itur_absent(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)

        with warnings.catch_warnings(record=True) as caught_low:
            warnings.simplefilter("always")
            low = resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=5_800.0,
                lat=-1.95,
                lon=30.06,
                include_rain=None,
            )
        assert low.rain_rate_mm_hr is None
        assert low.rain_loss_001_db is None
        assert low.p_rain is None
        assert low.skipped is True
        assert low.multipath_only is True
        assert low.source == "skipped"
        assert caught_low == []

        with pytest.warns(UserWarning, match=r"rain attenuation"):
            high = resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=10_000.0,
                lat=-1.95,
                lon=30.06,
                include_rain=None,
            )
        assert high.rain_loss_001_db is None
        assert high.p_rain is None
        assert high.skipped is True
        assert high.multipath_only is True
        assert high.source == "skipped"

    @pytest.mark.parametrize("itur_present", [False, True])
    @pytest.mark.parametrize("explicit_rate", [None, 42.0])
    def test_resolve_rain_false_skips_even_when_itur_or_rate_provided(
        self, monkeypatch, itur_present, explicit_rate
    ):
        if itur_present:
            fake_itur, calls = _make_fake_itur(rain_rate=42.0)
            monkeypatch.setitem(sys.modules, "itur", fake_itur)
        else:
            calls = {"itu837": []}
            monkeypatch.setitem(sys.modules, "itur", None)

        with warnings.catch_warnings(record=True) as caught_low:
            warnings.simplefilter("always")
            low = resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=5_800.0,
                lat=-1.95,
                lon=30.06,
                include_rain=False,
                rain_rate_mm_hr=explicit_rate,
            )
        assert low.rain_rate_mm_hr is None
        assert low.rain_loss_001_db is None
        assert low.p_rain is None
        assert low.skipped is True
        assert low.multipath_only is True
        assert low.source == "skipped"
        assert caught_low == []

        with pytest.warns(UserWarning, match=r"rain attenuation"):
            high = resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                lat=-1.95,
                lon=30.06,
                include_rain=False,
                rain_rate_mm_hr=explicit_rate,
            )
        assert high.rain_loss_001_db is None
        assert high.p_rain is None
        assert high.skipped is True
        assert high.multipath_only is True
        assert high.source == "skipped"
        assert calls["itu837"] == []

    def test_resolve_rain_without_lat_lon_skips_when_none_and_raises_when_true(self, monkeypatch):
        fake_itur, calls = _make_fake_itur(rain_rate=42.0)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        # include_rain=True requires lat/lon when rain_rate_mm_hr is omitted
        with pytest.raises(ValueError, match="lat and lon"):
            resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                include_rain=True,
            )

        # include_rain=None skips cleanly without coordinates (warning at >= 10 GHz)
        with pytest.warns(UserWarning, match=r"rain attenuation"):
            res = resolve_rain_outage(
                fade_margin_db=15.0,
                distance_km=10.0,
                frequency_mhz=18_000.0,
                include_rain=None,
            )
        assert res.skipped is True
        assert res.multipath_only is True
        assert res.rain_loss_001_db is None
        assert res.p_rain is None
        assert calls["itu837"] == []

    def test_high_frequency_warning_copy_matches_term_and_reason(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)

        with pytest.warns(UserWarning) as gas_missing:
            resolve_gaseous_attenuation(10.0, 18_000.0, include_gas=None)
        gas_msg = str(gas_missing[0].message)
        assert "giga-spatial[rf]" in gas_msg
        assert "rain_rate_mm_hr" not in gas_msg

        with pytest.warns(UserWarning) as gas_disabled:
            resolve_gaseous_attenuation(10.0, 18_000.0, include_gas=False)
        assert "pip install" not in str(gas_disabled[0].message)

        with pytest.warns(UserWarning) as rain_missing:
            resolve_rain_outage(15.0, 10.0, 18_000.0, lat=0.0, lon=0.0, include_rain=None)
        rain_msg = str(rain_missing[0].message)
        assert "giga-spatial[rf]" in rain_msg
        assert "rain_rate_mm_hr" in rain_msg

        with pytest.warns(UserWarning) as rain_disabled:
            resolve_rain_outage(15.0, 10.0, 18_000.0, include_rain=False)
        assert "pip install" not in str(rain_disabled[0].message)

    def test_resolve_rain_validates_upper_frequency_bound_even_when_skipped(self):
        with pytest.raises(ValueError, match="frequency_mhz"):
            resolve_rain_outage(15.0, 10.0, 1_500_000.0, include_rain=False)


# ---------------------------------------------------------------------------
# Optional Real itur Integration Smoke Test
# ---------------------------------------------------------------------------


def test_real_itur_smoke_p676_p837_p453():
    pytest.importorskip("itur")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gas_db = gaseous_attenuation(distance_km=10.0, frequency_mhz=18_000.0)
        r001 = rainfall_rate_001(lat=-1.95, lon=30.06)
        dn65 = refractivity_gradient_1pct(lat=-1.95, lon=30.06, allow_fallback=False)
        gas_res = resolve_gaseous_attenuation(
            distance_km=10.0, frequency_mhz=18_000.0, include_gas=True
        )
        rain_res = resolve_rain_outage(
            fade_margin_db=25.0,
            distance_km=10.0,
            frequency_mhz=18_000.0,
            lat=-1.95,
            lon=30.06,
            include_rain=True,
        )
        p_mp = multipath_outage_probability(
            fade_margin_db=25.0,
            distance_km=10.0,
            frequency_mhz=18_000.0,
            tx_elevation_m=1500.0,
            rx_elevation_m=1500.0,
            lat=-1.95,
            lon=30.06,
        )

    assert isinstance(gas_db, float) and 0.1 < gas_db < 2.0
    assert isinstance(r001, float) and 20.0 < r001 < 120.0
    assert isinstance(dn65, float) and -400.0 < dn65 < 0.0
    assert gas_res.source == "itu-r-p676" and gas_res.gas_loss_db == pytest.approx(gas_db)
    assert rain_res.source == "itu-r-p837"
    assert rain_res.rain_loss_001_db is not None and rain_res.rain_loss_001_db > 5.0
    assert rain_res.p_rain is not None and 0.0 < rain_res.p_rain < 0.1
    assert 0.0 < p_mp < 0.1
    assert caught == []
