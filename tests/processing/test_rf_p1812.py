"""Offline unit tests and optional itur smoke test for ITU-R P.1812-8 propagation."""

from __future__ import annotations

import ast
import contextlib
import csv
from dataclasses import FrozenInstanceError, dataclass
import importlib
import io
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tomllib
from types import SimpleNamespace
from typing import Iterable, Literal
import warnings
import zipfile

import numpy as np
import pytest

from gigaspatial.processing.rf.p1812 import P1812Result, p1812_path_loss


def _flat_profile(distance_km: float = 10.0, n: int = 101, elev_m: float = 50.0):
    d = np.linspace(0.0, distance_km, n)
    h = np.full_like(d, elev_m)
    return d, h


def _make_fake_itur(dn1_value: float = -37.6):
    calls: list[tuple[float, float, int]] = []

    def fake_dn1(lat, lon, p):
        calls.append((lat, lon, p))
        return SimpleNamespace(value=dn1_value)

    fake_pkg = SimpleNamespace(
        models=SimpleNamespace(
            itu453=SimpleNamespace(DN1=fake_dn1),
        )
    )
    return fake_pkg, calls


# ---------------------------------------------------------------------------
# Core Propagation, Bare-Earth Defaults, Zones, Clutter, and Attachment 4
# ---------------------------------------------------------------------------


class TestP1812CoreAndDefaults:
    def test_bare_earth_inland_defaults_match_reference_los(self):
        d, h = _flat_profile(distance_km=10.0, n=101, elev_m=50.0)

        res = p1812_path_loss(
            distances_km=d,
            elevations_m=h,
            tx_height_m=30.0,
            rx_height_m=10.0,
            frequency_mhz=915.95,
            tx_lat=52.98,
            tx_lon=-0.02,
            rx_lat=53.05,
            rx_lon=0.05,
            dn=40.0,
            n0=325.0,
        )

        assert isinstance(res, P1812Result)
        assert res.path_type == "los"
        assert res.basic_transmission_loss_db == pytest.approx(111.63745271, abs=1e-6)
        assert res.field_strength_dbuv_m == pytest.approx(86.95998263, abs=1e-6)
        assert res.dn == pytest.approx(40.0)
        assert res.n0 == pytest.approx(325.0)
        assert res.dn_source == "explicit"
        assert res.n0_source == "explicit"

        # Explicit bare-earth inland arrays produce identical results to defaults
        res_explicit = p1812_path_loss(
            distances_km=d,
            elevations_m=h,
            tx_height_m=30.0,
            rx_height_m=10.0,
            frequency_mhz=915.95,
            tx_lat=52.98,
            tx_lon=-0.02,
            rx_lat=53.05,
            rx_lon=0.05,
            clutter_heights_m=np.zeros_like(h),
            zone=np.full(h.shape, 4, dtype=int),
            dct_km=500.0,
            dcr_km=500.0,
            time_pct=50.0,
            location_pct=50.0,
            sigma_location_db=0.0,
            polarization="V",
            tx_power_kw=1.0,
            tx_gain_dbi=0.0,
            rx_gain_dbi=0.0,
            flag4=False,
            dn=40.0,
            n0=325.0,
        )
        assert res == res_explicit

        # Every numeric output is a native Python float
        for attr in (
            "basic_transmission_loss_db",
            "field_strength_dbuv_m",
            "free_space_loss_db",
            "diffraction_loss_db",
            "ducting_loss_db",
            "troposcatter_loss_db",
            "dn",
            "n0",
        ):
            val = getattr(res, attr)
            assert type(val) is float, f"{attr} should be float, got {type(val)}"
            assert np.isfinite(val)

        # Result is frozen / immutable
        with pytest.raises(FrozenInstanceError):
            res.basic_transmission_loss_db = 0.0  # type: ignore[misc]

    def test_hilly_transhorizon_with_time_location_and_power_scaling_matches_reference(self):
        d = np.linspace(0.0, 20.0, 201)
        h = 100.0 + 250.0 * np.exp(-((d - 10.0) / 2.0) ** 2)

        res = p1812_path_loss(
            distances_km=d,
            elevations_m=h,
            tx_height_m=25.0,
            rx_height_m=10.0,
            frequency_mhz=2400.0,
            tx_lat=51.75,
            tx_lon=-3.38,
            rx_lat=51.90,
            rx_lon=-3.20,
            time_pct=10.0,
            location_pct=90.0,
            sigma_location_db=5.5,
            polarization="H",
            tx_power_kw=2.0,
            tx_gain_dbi=12.0,
            rx_gain_dbi=3.0,
            dn=45.0,
            n0=330.0,
        )

        assert res.path_type == "transhorizon"
        assert res.basic_transmission_loss_db == pytest.approx(177.34577826, abs=1e-6)
        assert res.field_strength_dbuv_m == pytest.approx(47.62874653, abs=1e-6)
        assert res.diffraction_loss_db > 0.0
        assert res.free_space_loss_db > 0.0
        assert res.ducting_loss_db > 0.0
        assert res.troposcatter_loss_db > 0.0

    def test_over_sea_polarization_and_coastal_auto_zeroing_match_reference(self):
        d = np.linspace(0.0, 35.0, 141)
        h = np.zeros_like(d)
        sea_zone = np.ones(d.shape, dtype=int)

        res_h = p1812_path_loss(
            d, h, 20.0, 10.0, 450.0, 50.0, 1.0, 50.3, 1.2,
            time_pct=1.0, polarization="H", zone=sea_zone,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        res_v = p1812_path_loss(
            d, h, 20.0, 10.0, 450.0, 50.0, 1.0, 50.3, 1.2,
            time_pct=1.0, polarization="V", zone=sea_zone,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        res_v_zero = p1812_path_loss(
            d, h, 20.0, 10.0, 450.0, 50.0, 1.0, 50.3, 1.2,
            time_pct=1.0, polarization="V", zone=sea_zone,
            dct_km=0.0, dcr_km=0.0, dn=42.0, n0=340.0,
        )

        assert res_h.basic_transmission_loss_db == pytest.approx(113.77572713, abs=1e-6)
        assert res_h.field_strength_dbuv_m == pytest.approx(78.64852315, abs=1e-6)
        assert res_v.basic_transmission_loss_db == pytest.approx(113.77852610, abs=1e-6)
        assert res_v.field_strength_dbuv_m == pytest.approx(78.64572418, abs=1e-6)
        # Auto-zeroed dct/dcr matches explicit 0.0 identically
        assert res_v == res_v_zero

        # Switching TX endpoint from coastal land (zone=3, dct=500) to sea (zone=1, dct auto-zeroed)
        # activates over-sea surface duct coupling and lowers ducting loss.
        d_c = np.linspace(0.0, 40.0, 81)
        h_c = np.zeros_like(d_c)
        z_tx_coast = np.ones(d_c.shape, dtype=int)
        z_tx_coast[0] = 3
        z_tx_sea = np.ones(d_c.shape, dtype=int)

        res_tx_coast = p1812_path_loss(
            d_c, h_c, 15.0, 10.0, 450.0, 50.0, 1.0, 50.35, 1.2,
            time_pct=1.0, polarization="V", zone=z_tx_coast,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        res_tx_sea = p1812_path_loss(
            d_c, h_c, 15.0, 10.0, 450.0, 50.0, 1.0, 50.35, 1.2,
            time_pct=1.0, polarization="V", zone=z_tx_sea,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        assert res_tx_coast.basic_transmission_loss_db == pytest.approx(115.53596242, abs=1e-6)
        assert res_tx_sea.basic_transmission_loss_db == pytest.approx(114.74319802, abs=1e-6)
        assert res_tx_sea.ducting_loss_db < res_tx_coast.ducting_loss_db

        # Isolating RX-only coastal auto-zeroing (TX stays coastal land zone=3;
        # switching RX from coastal land zone=3 to sea zone=1 auto-zeroes dcr_km).
        z_both_coast = np.ones(d_c.shape, dtype=int)
        z_both_coast[0] = 3
        z_both_coast[-1] = 3
        z_rx_sea_only = z_both_coast.copy()
        z_rx_sea_only[-1] = 1

        res_both_coast = p1812_path_loss(
            d_c, h_c, 15.0, 10.0, 450.0, 50.0, 1.0, 50.35, 1.2,
            time_pct=1.0, polarization="V", zone=z_both_coast,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        res_rx_sea_auto = p1812_path_loss(
            d_c, h_c, 15.0, 10.0, 450.0, 50.0, 1.0, 50.35, 1.2,
            time_pct=1.0, polarization="V", zone=z_rx_sea_only,
            dct_km=500.0, dcr_km=500.0, dn=42.0, n0=340.0,
        )
        res_rx_sea_explicit = p1812_path_loss(
            d_c, h_c, 15.0, 10.0, 450.0, 50.0, 1.0, 50.35, 1.2,
            time_pct=1.0, polarization="V", zone=z_rx_sea_only,
            dct_km=500.0, dcr_km=0.0, dn=42.0, n0=340.0,
        )
        assert res_rx_sea_auto == res_rx_sea_explicit
        assert res_rx_sea_auto.ducting_loss_db < res_both_coast.ducting_loss_db

        # Over sea (zone[-1] == 1), location variability is disabled per Section 4.8
        res_sea_loc = p1812_path_loss(
            d, h, 20.0, 10.0, 450.0, 50.0, 1.0, 50.3, 1.2,
            time_pct=1.0, location_pct=90.0, sigma_location_db=5.5,
            polarization="V", zone=sea_zone, dn=42.0, n0=340.0,
        )
        assert res_sea_loc.basic_transmission_loss_db == pytest.approx(
            res_v.basic_transmission_loss_db, abs=1e-12
        )

    def test_mixed_zones_clutter_polar_latitude_and_flag4_match_reference(self):
        # Mixed inland/coastal/sea with clutter (float zone array also accepted)
        d4 = np.linspace(0.0, 25.0, 51)
        h4 = 20.0 * np.sin(np.pi * d4 / 25.0)
        r4 = np.full_like(d4, 15.0)
        z4 = np.where(d4 < 8.0, 4.0, np.where(d4 < 15.0, 3.0, 1.0))

        res_mixed = p1812_path_loss(
            d4, h4, 30.0, 12.0, 5850.0, 43.0, 5.0, 43.2, 5.1,
            time_pct=20.0, clutter_heights_m=r4, zone=z4,
            dct_km=15.0, dcr_km=500.0, dn=50.0, n0=350.0,
        )
        assert res_mixed.basic_transmission_loss_db == pytest.approx(166.82952554, abs=1e-6)
        assert res_mixed.field_strength_dbuv_m == pytest.approx(47.87359178, abs=1e-6)

        # Endpoint clutter is ignored per Section 3.2; interior clutter increases loss
        r_endpoints_only = np.zeros_like(d4)
        r_endpoints_only[0] = 25.0
        r_endpoints_only[-1] = 25.0
        res_bare = p1812_path_loss(
            d4, h4, 30.0, 12.0, 5850.0, 43.0, 5.0, 43.2, 5.1,
            time_pct=20.0, zone=z4, dct_km=15.0, dcr_km=500.0, dn=50.0, n0=350.0,
        )
        res_end_clutter = p1812_path_loss(
            d4, h4, 30.0, 12.0, 5850.0, 43.0, 5.0, 43.2, 5.1,
            time_pct=20.0, clutter_heights_m=r_endpoints_only, zone=z4,
            dct_km=15.0, dcr_km=500.0, dn=50.0, n0=350.0,
        )
        assert res_end_clutter == res_bare
        assert res_mixed.basic_transmission_loss_db > res_bare.basic_transmission_loss_db

        # Polar latitude (|phi| > 70 deg branch of beta0)
        d_pol = np.linspace(0.0, 15.0, 31)
        h_pol = np.full_like(d_pol, 20.0)
        res_pol = p1812_path_loss(
            d_pol, h_pol, 20.0, 10.0, 300.0, 74.0, 20.0, 74.15, 20.1,
            time_pct=5.0, dn=27.0, n0=325.0,
        )
        assert res_pol.basic_transmission_loss_db == pytest.approx(118.86445489, abs=1e-6)
        assert res_pol.field_strength_dbuv_m == pytest.approx(70.03797021, abs=1e-6)

        # Attachment 4 analytical smooth-Earth Bullington: transhorizon (dtot >= dlos)
        d5 = np.array([0.0, 5.0, 10.0, 55.0, 60.0])
        h5 = np.zeros_like(d5)
        res_f4_false_nlos = p1812_path_loss(
            d5, h5, 15.0, 10.0, 800.0, 50.0, 0.0, 50.5, 0.0,
            flag4=False, dn=40.0, n0=325.0,
        )
        res_f4_true_nlos = p1812_path_loss(
            d5, h5, 15.0, 10.0, 800.0, 50.0, 0.0, 50.5, 0.0,
            flag4=True, dn=40.0, n0=325.0,
        )
        assert res_f4_false_nlos.basic_transmission_loss_db == pytest.approx(172.77839353, abs=1e-6)
        assert res_f4_true_nlos.basic_transmission_loss_db == pytest.approx(170.86778099, abs=1e-6)

        # Attachment 4 analytical smooth-Earth Bullington: LoS (dtot < dlos)
        d6 = np.array([0.0, 1.0, 2.0, 14.0, 15.0])
        h6 = np.zeros_like(d6)
        res_f4_false_los = p1812_path_loss(
            d6, h6, 30.0, 10.0, 800.0, 50.0, 0.0, 50.1, 0.0,
            flag4=False, dn=40.0, n0=325.0,
        )
        res_f4_true_los = p1812_path_loss(
            d6, h6, 30.0, 10.0, 800.0, 50.0, 0.0, 50.1, 0.0,
            flag4=True, dn=40.0, n0=325.0,
        )
        assert res_f4_false_los.basic_transmission_loss_db == pytest.approx(119.61828529, abs=1e-6)
        assert res_f4_true_los.basic_transmission_loss_db == pytest.approx(115.52551925, abs=1e-6)

        # Attachment 4 exact grazing boundary dtot == dlos stays finite and continuous
        ae = 6371.0 * (157.0 / (157.0 - 40.0))
        dlos_exact = np.sqrt(2.0 * ae) * (np.sqrt(0.030) + np.sqrt(0.010))
        d_grazing = np.linspace(0.0, float(dlos_exact), 21)
        h_grazing = np.zeros_like(d_grazing)
        res_grazing = p1812_path_loss(
            d_grazing, h_grazing, 30.0, 10.0, 800.0, 50.0, 0.0, 50.2, 0.0,
            flag4=True, dn=40.0, n0=325.0,
        )
        assert np.isfinite(res_grazing.basic_transmission_loss_db)
        assert np.isfinite(res_grazing.diffraction_loss_db)

        # Extreme synthetic roughness keeps ducting_loss_db finite (no float overflow)
        d_rough = np.linspace(0.0, 100.0, 21)
        h_rough = np.zeros_like(d_rough)
        h_rough[10] = 50_000.0
        res_rough = p1812_path_loss(
            d_rough, h_rough, 30.0, 10.0, 900.0, 50.0, 0.0, 50.5, 0.0,
            dn=40.0, n0=325.0,
        )
        assert np.isfinite(res_rough.ducting_loss_db)
        assert np.isfinite(res_rough.basic_transmission_loss_db)

    def test_exact_domain_boundaries_succeed_and_do_not_mutate_inputs(self, capsys):
        d = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        h = np.array([10.0, 12.0, 15.0, 11.0, 10.0], dtype=np.float64)
        clutter = np.array([5.0, 2.0, 3.0, 1.0, 5.0], dtype=np.float64)
        zone = np.array([4, 4, 3, 3, 4], dtype=np.int64)

        d_orig, h_orig, c_orig, z_orig = d.copy(), h.copy(), clutter.copy(), zone.copy()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_low = p1812_path_loss(
                d, h, 1.0, 1.0, 30.0, -80.0, -180.0, -79.97, -179.95,
                time_pct=1.0, location_pct=1.0, sigma_location_db=0.0,
                clutter_heights_m=clutter, zone=zone, dct_km=0.0, dcr_km=0.0,
                dn=27.0, n0=325.0,
            )
            res_high = p1812_path_loss(
                d, h, 3000.0, 3000.0, 6000.0, 80.0, 180.0, 79.97, 179.95,
                time_pct=50.0, location_pct=99.0, sigma_location_db=10.0,
                clutter_heights_m=clutter, zone=zone, dn=55.0, n0=350.0,
            )

        assert np.isfinite(res_low.basic_transmission_loss_db)
        assert np.isfinite(res_high.basic_transmission_loss_db)
        assert np.array_equal(d, d_orig)
        assert np.array_equal(h, h_orig)
        assert np.array_equal(clutter, c_orig)
        assert np.array_equal(zone, z_orig)
        assert caught == []
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


# ---------------------------------------------------------------------------
# Physical Monotonicity and Scaling Invariants
# ---------------------------------------------------------------------------


class TestP1812PhysicalInvariants:
    def test_loss_increases_monotonically_with_distance_frequency_and_obstacle_height(self):
        # Monotonic with path distance on flat bare earth
        losses_by_dist = []
        for dist_km in (2.0, 5.0, 10.0, 20.0, 40.0):
            d, h = _flat_profile(distance_km=dist_km, n=101, elev_m=50.0)
            res = p1812_path_loss(
                d, h, 30.0, 10.0, 900.0, 52.0, 0.0, 52.1, 0.0, dn=40.0, n0=325.0
            )
            losses_by_dist.append(res.basic_transmission_loss_db)
        assert np.all(np.diff(losses_by_dist) > 0.0)

        # Monotonic with carrier frequency across the P.1812 domain
        d, h = _flat_profile(distance_km=10.0, n=101, elev_m=50.0)
        losses_by_freq = [
            p1812_path_loss(
                d, h, 30.0, 10.0, freq_mhz, 52.0, 0.0, 52.1, 0.0, dn=40.0, n0=325.0
            ).basic_transmission_loss_db
            for freq_mhz in (100.0, 450.0, 900.0, 2400.0, 5850.0)
        ]
        assert np.all(np.diff(losses_by_freq) > 0.0)

        # Monotonic with mid-path obstacle height
        losses_by_obs = []
        diff_by_obs = []
        for obs_m in (0.0, 20.0, 50.0, 100.0, 200.0):
            h_obs = 50.0 + obs_m * np.exp(-((d - 5.0) / 0.8) ** 2)
            res = p1812_path_loss(
                d, h_obs, 30.0, 10.0, 1800.0, 52.0, 0.0, 52.1, 0.0, dn=40.0, n0=325.0
            )
            losses_by_obs.append(res.basic_transmission_loss_db)
            diff_by_obs.append(res.diffraction_loss_db)
        assert np.all(np.diff(losses_by_obs) > 0.0)
        assert np.all(np.diff(diff_by_obs) > 0.0)

    def test_power_gain_time_and_location_scaling_invariants(self):
        d = np.linspace(0.0, 15.0, 151)
        h = 50.0 + 120.0 * np.exp(-((d - 7.5) / 1.5) ** 2)

        # Power and antenna gains shift field strength linearly without changing Lb
        base = p1812_path_loss(
            d, h, 30.0, 10.0, 1800.0, 52.0, 0.0, 52.1, 0.0, dn=40.0, n0=325.0
        )
        scaled = p1812_path_loss(
            d, h, 30.0, 10.0, 1800.0, 52.0, 0.0, 52.1, 0.0,
            tx_power_kw=10.0, tx_gain_dbi=15.0, rx_gain_dbi=4.5, dn=40.0, n0=325.0,
        )
        assert scaled.basic_transmission_loss_db == pytest.approx(
            base.basic_transmission_loss_db, abs=1e-12
        )
        assert scaled.field_strength_dbuv_m == pytest.approx(
            base.field_strength_dbuv_m + 10.0 + 15.0 + 4.5, abs=1e-12
        )

        # Lower time percentage yields lower (or equal) loss not exceeded
        losses_by_time = [
            p1812_path_loss(
                d, h, 30.0, 10.0, 1800.0, 52.0, 0.0, 52.1, 0.0,
                time_pct=t_pct, dn=40.0, n0=325.0,
            ).basic_transmission_loss_db
            for t_pct in (1.0, 10.0, 50.0)
        ]
        assert losses_by_time[0] <= losses_by_time[1] <= losses_by_time[2]

        # Higher location percentage with positive sigma increases loss over land
        losses_by_loc = [
            p1812_path_loss(
                d, h, 30.0, 10.0, 1800.0, 52.0, 0.0, 52.1, 0.0,
                location_pct=p_loc, sigma_location_db=5.5, dn=40.0, n0=325.0,
            ).basic_transmission_loss_db
            for p_loc in (10.0, 50.0, 90.0)
        ]
        assert losses_by_loc[0] < losses_by_loc[1] < losses_by_loc[2]


# ---------------------------------------------------------------------------
# Strict Input Validation (Zero Stdout Output)
# ---------------------------------------------------------------------------


class TestP1812Validation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"frequency_mhz": 29.99},
            {"frequency_mhz": 6000.01},
            {"frequency_mhz": 0.0},
            {"frequency_mhz": -100.0},
            {"frequency_mhz": np.nan},
            {"frequency_mhz": np.inf},
            {"frequency_mhz": True},
            {"distances_km": np.array([0.0, 1.0, 2.0, 3.0]), "elevations_m": np.zeros(4)},
            {"distances_km": np.array([0.5, 1.0, 2.0, 3.0, 4.0]), "elevations_m": np.zeros(5)},
            {"distances_km": np.array([-0.1, 1.0, 2.0, 3.0, 4.0]), "elevations_m": np.zeros(5)},
            {"distances_km": np.array([0.0, 1.0, 1.0, 3.0, 4.0]), "elevations_m": np.zeros(5)},
            {"distances_km": np.array([0.0, 2.0, 1.0, 3.0, 4.0]), "elevations_m": np.zeros(5)},
            {"distances_km": np.array([0.0, 1.0, np.nan, 3.0, 4.0]), "elevations_m": np.zeros(5)},
            {"distances_km": np.zeros((2, 5)), "elevations_m": np.zeros(5)},
            {"elevations_m": np.zeros(6)},
            {"elevations_m": np.array([0.0, 1.0, np.inf, 3.0, 4.0])},
            {"elevations_m": np.zeros((1, 5))},
            {"tx_height_m": 0.99},
            {"tx_height_m": 3000.01},
            {"tx_height_m": np.nan},
            {"tx_height_m": True},
            {"rx_height_m": 0.5},
            {"rx_height_m": 3001.0},
            {"rx_height_m": np.inf},
            {"tx_lat": -80.1},
            {"tx_lat": 80.1},
            {"rx_lat": 85.0},
            {"tx_lon": -180.1},
            {"rx_lon": 180.1},
            {"tx_lat": np.nan},
            {"time_pct": 0.99},
            {"time_pct": 50.01},
            {"time_pct": np.nan},
            {"location_pct": 0.0},
            {"location_pct": 100.0},
            {"location_pct": -5.0},
            {"location_pct": np.nan},
            {"sigma_location_db": -0.1},
            {"sigma_location_db": np.nan},
            {"polarization": "C"},
            {"polarization": "v"},
            {"polarization": 2},
            {"zone": np.array([4, 4, 2, 4, 4])},
            {"zone": np.array([4, 4, 0, 4, 4])},
            {"zone": np.array([4.0, 4.0, 3.5, 4.0, 4.0])},
            {"zone": np.array([4, 4, 4, 4])},
            {"zone": np.array([True, True, True, True, True])},
            {"clutter_heights_m": np.array([0.0, 0.0, -1.0, 0.0, 0.0])},
            {"clutter_heights_m": np.array([0.0, np.nan, 0.0, 0.0, 0.0])},
            {"clutter_heights_m": np.zeros(4)},
            {"dct_km": -0.01},
            {"dcr_km": -1.0},
            {"dct_km": np.nan},
            {"dct_km": -1.0, "zone": np.array([1, 1, 1, 1, 1])},
            {"dcr_km": -1.0, "zone": np.array([1, 1, 1, 1, 1])},
            {"tx_power_kw": 0.0},
            {"tx_power_kw": -1.0},
            {"tx_power_kw": np.inf},
            {"tx_gain_dbi": np.nan},
            {"rx_gain_dbi": np.inf},
            {"dn": 0.0},
            {"dn": -40.0},
            {"dn": 157.0},
            {"dn": 200.0},
            {"dn": np.nan},
            {"dn": True},
            {"n0": np.nan},
            {"n0": np.inf},
            {"n0": False},
            {"flag4": 1},
            {"flag4": "yes"},
        ],
    )
    def test_invalid_inputs_raise_value_error_without_stdout(self, overrides, capsys):
        base = {
            "distances_km": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "elevations_m": np.array([10.0, 10.0, 10.0, 10.0, 10.0]),
            "tx_height_m": 20.0,
            "rx_height_m": 10.0,
            "frequency_mhz": 900.0,
            "tx_lat": 52.0,
            "tx_lon": 0.0,
            "rx_lat": 52.03,
            "rx_lon": 0.02,
            "dn": 40.0,
            "n0": 325.0,
        }
        base.update(overrides)

        with pytest.raises(ValueError):
            p1812_path_loss(**base)

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


# ---------------------------------------------------------------------------
# No-Maps DN / N0 Resolution Cascade (Mocked itur + Fallback + Real Smoke)
# ---------------------------------------------------------------------------


class TestP1812RefractivityCascade:
    def test_explicit_dn_and_n0_bypass_itur(self, monkeypatch):
        fake_itur, calls = _make_fake_itur(dn1_value=-99.0)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        d, h = _flat_profile()
        res = p1812_path_loss(
            d, h, 30.0, 10.0, 915.95, 52.98, -0.02, 53.05, 0.05,
            dn=42.5, n0=340.0,
        )
        assert res.dn == pytest.approx(42.5)
        assert res.n0 == pytest.approx(340.0)
        assert res.dn_source == "explicit"
        assert res.n0_source == "explicit"
        assert calls == []

    def test_mocked_itur_negates_dn1_at_midpoint_and_uses_default_n0(self, monkeypatch):
        fake_itur, calls = _make_fake_itur(dn1_value=-37.61)
        monkeypatch.setitem(sys.modules, "itur", fake_itur)

        d, h = _flat_profile(distance_km=10.0, n=51, elev_m=50.0)
        res = p1812_path_loss(
            d, h, 30.0, 10.0, 915.95, 52.90, -0.10, 52.99, -0.10,
        )

        assert res.dn == pytest.approx(37.61)
        assert res.dn_source == "itu-r-p453"
        assert res.n0 == pytest.approx(325.0)
        assert res.n0_source == "default"
        assert len(calls) == 1
        mid_lat, mid_lon, pct = calls[0]
        assert pct == 50
        assert mid_lat == pytest.approx(52.94497, abs=1e-3)
        assert mid_lon == pytest.approx(-0.10, abs=1e-3)

    def test_mocked_itur_with_wrong_sign_or_non_finite_dn1_raises(self, monkeypatch):
        d, h = _flat_profile()

        for bad_dn1 in (40.0, 0.0, -200.0, np.nan):
            fake_itur, _ = _make_fake_itur(dn1_value=bad_dn1)
            monkeypatch.setitem(sys.modules, "itur", fake_itur)
            with pytest.raises(ValueError):
                p1812_path_loss(d, h, 30.0, 10.0, 915.95, 52.98, -0.02, 53.05, 0.05)

    @pytest.mark.parametrize(
        ("zone_name", "lat", "lon", "expected_dn"),
        [
            ("tropical", -1.95, 30.06, 55.0),
            ("subtropical_dry", 24.71, 46.68, 32.0),
            ("temperate", 52.98, -0.02, 40.0),
            ("polar", 69.65, 18.96, 27.0),
        ],
    )
    def test_climate_zone_fallback_when_itur_absent(
        self, monkeypatch, zone_name, lat, lon, expected_dn
    ):
        monkeypatch.setitem(sys.modules, "itur", None)

        d, h = _flat_profile(distance_km=10.0, n=51, elev_m=50.0)
        res = p1812_path_loss(
            d, h, 30.0, 10.0, 915.95, lat, lon, lat + 0.05, lon + 0.05,
        )

        assert res.dn == pytest.approx(expected_dn), f"mismatch for {zone_name}"
        assert res.dn_source == "climate_zone_fallback"
        assert res.n0 == pytest.approx(325.0)
        assert res.n0_source == "default"

    def test_mixed_explicit_dn_and_default_n0_and_vice_versa(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "itur", None)
        d, h = _flat_profile()

        res_dn_only = p1812_path_loss(
            d, h, 30.0, 10.0, 915.95, 52.98, -0.02, 53.05, 0.05, dn=44.0
        )
        assert res_dn_only.dn == pytest.approx(44.0)
        assert res_dn_only.dn_source == "explicit"
        assert res_dn_only.n0 == pytest.approx(325.0)
        assert res_dn_only.n0_source == "default"

        res_n0_only = p1812_path_loss(
            d, h, 30.0, 10.0, 915.95, 52.98, -0.02, 53.05, 0.05, n0=350.0
        )
        assert res_n0_only.dn == pytest.approx(40.0)
        assert res_n0_only.dn_source == "climate_zone_fallback"
        assert res_n0_only.n0 == pytest.approx(350.0)
        assert res_n0_only.n0_source == "explicit"

    def test_real_itur_dn1_smoke_test(self):
        pytest.importorskip("itur")

        d, h = _flat_profile(distance_km=10.0, n=51, elev_m=50.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = p1812_path_loss(
                d, h, 30.0, 10.0, 915.95, 52.98, -0.02, 53.05, 0.05
            )

        assert res.dn_source == "itu-r-p453"
        assert res.n0_source == "default"
        assert res.n0 == pytest.approx(325.0)
        # Boston UK real ITU-R P.453 median 1 km lapse rate is ~37.6 N-units/km
        assert 20.0 < res.dn < 60.0
        assert res.dn == pytest.approx(37.6, abs=2.0)
        assert caught == []


# ---------------------------------------------------------------------------
# Lazy-Import Isolation, Internal Visibility, and NOTICE Packaging
# ---------------------------------------------------------------------------


class TestP1812IsolationAndAttribution:
    def test_importing_p1812_does_not_load_itur_or_elevation(self):
        code = (
            "import sys; before = set(sys.modules); "
            "import gigaspatial.processing.rf.p1812; "
            "forbidden = ['itur', 'gigaspatial.processing.elevation']; "
            "print(','.join(m for m in forbidden if m in sys.modules and m not in before))"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == ""

    def test_p1812_module_ast_has_no_elevation_or_itur_imports_or_file_io(self):
        p1812_path = Path(
            importlib.import_module("gigaspatial.processing.rf.p1812").__file__
        )
        source = p1812_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "elevation" not in alias.name
                    assert alias.name != "itur" and not alias.name.startswith("itur.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "elevation" not in mod
                assert mod != "itur" and not mod.startswith("itur.")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"open", "print"}

    def test_p1812_remains_unexported_from_public_rf_init(self):
        import gigaspatial
        import gigaspatial.processing.rf as rf

        for symbol in ("p1812", "p1812_path_loss", "P1812Result"):
            assert symbol not in rf.__all__
            assert symbol not in gigaspatial.__all__
        for symbol in ("p1812_path_loss", "P1812Result"):
            assert not hasattr(rf, symbol)

        # In a fresh interpreter, importing gigaspatial.processing.rf never loads p1812
        code = (
            "import sys, gigaspatial.processing.rf as rf; "
            "print('gigaspatial.processing.rf.p1812' in sys.modules, hasattr(rf, 'p1812'))"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "False False"

    def test_notice_attribution_and_packaging_registration(self):
        repo_root = Path(__file__).resolve().parents[2]
        notice_path = repo_root / "NOTICE"
        assert notice_path.is_file()

        notice_text = notice_path.read_text(encoding="utf-8")
        normalized = " ".join(notice_text.split())
        assert "eeveetza/Py1812" in normalized
        assert "Ivica Stevanovic" in normalized
        assert "Federal Office of Communications" in normalized
        assert "OFCOM" in normalized
        assert "\u2014" not in notice_text

        pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        license_files = pyproject["project"]["license-files"]
        assert "LICENSE" in license_files
        assert "NOTICE" in license_files

        manifest_lines = [
            line.strip()
            for line in (repo_root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
        ]
        assert "include NOTICE" in manifest_lines


# ---------------------------------------------------------------------------
# ITU-R SG3 19-Profile Validation Suite (63 Cases, <= 1e-4 dB)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SG3_PROFILES_DIR = _REPO_ROOT / "tests" / "data" / "p1812_validation_profiles"
_SG3_EXPECTED_FILE_COUNT = 19
_SG3_EXPECTED_CASE_COUNT = 63
_SG3_TOLERANCE_DB = 1e-4
_SG3_POLARIZATION_MAP: dict[int, Literal["H", "V"]] = {1: "H", 2: "V"}


@dataclass(frozen=True)
class _SG3ValidationCase:
    case_index: int
    frequency_mhz: float
    tx_height_m: float
    rx_height_m: float
    polarization: Literal["H", "V"]
    tx_power_kw: float
    time_pct: float
    ref_field_strength_dbuv_m: float
    ref_basic_transmission_loss_db: float | None


@dataclass(frozen=True)
class _SG3ValidationProfile:
    filename: str
    tx_lat: float
    tx_lon: float
    rx_lat: float
    rx_lon: float
    dn: float
    n0: float
    distances_km: np.ndarray
    elevations_m: np.ndarray
    clutter_heights_m: np.ndarray
    zone: np.ndarray
    cases: tuple[_SG3ValidationCase, ...]


def _load_sg3_validation_profile(csv_path: Path) -> _SG3ValidationProfile:
    """Parse an ITU-R SG3 Fryderyk-CSV validation profile fixture."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))

    tx_lat = tx_lon = rx_lat = rx_lon = dn = n0 = None
    first_point_tx = True
    distances = elevations = clutter = zones = None
    cases: list[_SG3ValidationCase] = []

    idx = 0
    while idx < len(rows):
        row = rows[idx]
        key = row[0].strip().lower() if row else ""

        if key == "tx lat:":
            tx_lat = float(row[1])
        elif key == "tx lon:":
            tx_lon = float(row[1])
        elif key == "rx lat:":
            rx_lat = float(row[1])
        elif key == "rx lon:":
            rx_lon = float(row[1])
        elif key == "first point tx or rx:":
            first_point_tx = row[1].strip().upper() == "T"
        elif key == "average annual values dn (n-units/km):":
            dn = float(row[1])
        elif key == "average annual sea-level surface refractivity no (n-units):":
            n0 = float(row[1])
        elif key == "number of points:":
            n_points = int(row[1])
            profile_rows = rows[idx + 1 : idx + 1 + n_points]
            if len(profile_rows) != n_points:
                raise ValueError(f"{csv_path.name}: truncated profile table")
            end_marker = rows[idx + 1 + n_points][0].strip().lower()
            if end_marker != "{end of profile}":
                raise ValueError(f"{csv_path.name}: expected {{End of Profile}}, got {end_marker!r}")

            distances = np.fromiter((float(r[0]) for r in profile_rows), dtype=np.float64, count=n_points)
            elevations = np.fromiter((float(r[1]) for r in profile_rows), dtype=np.float64, count=n_points)
            clutter = np.fromiter((float(r[3]) for r in profile_rows), dtype=np.float64, count=n_points)
            zones = np.fromiter((int(float(r[4])) for r in profile_rows), dtype=np.int64, count=n_points)
            idx += n_points + 1
        elif key == "{begin of measurements}":
            idx += 1
            case_idx = 0
            while idx < len(rows):
                meas_row = rows[idx]
                meas_key = meas_row[0].strip().lower() if meas_row else ""
                if meas_key == "{end of measurements}":
                    break
                pol_code = int(float(meas_row[4]))
                if pol_code not in _SG3_POLARIZATION_MAP:
                    raise ValueError(f"{csv_path.name}: unsupported polarization code {pol_code}")
                erp_dbw = float(meas_row[12])
                ref_lb_cell = meas_row[17].strip() if len(meas_row) > 17 else ""
                cases.append(
                    _SG3ValidationCase(
                        case_index=case_idx,
                        frequency_mhz=float(meas_row[0]),
                        tx_height_m=float(meas_row[1]),
                        rx_height_m=float(meas_row[3]),
                        polarization=_SG3_POLARIZATION_MAP[pol_code],
                        tx_power_kw=10.0 ** (erp_dbw / 10.0) * 1e-3,
                        time_pct=float(meas_row[14]),
                        ref_field_strength_dbuv_m=float(meas_row[16]),
                        ref_basic_transmission_loss_db=float(ref_lb_cell) if ref_lb_cell else None,
                    )
                )
                case_idx += 1
                idx += 1

        idx += 1

    if not first_point_tx:
        raise ValueError(f"{csv_path.name}: expected TX as first profile point")
    if any(
        v is None
        for v in (tx_lat, tx_lon, rx_lat, rx_lon, dn, n0, distances, elevations, clutter, zones)
    ):
        raise ValueError(f"{csv_path.name}: incomplete SG3 validation profile")
    if not cases:
        raise ValueError(f"{csv_path.name}: no measurement validation cases found")

    return _SG3ValidationProfile(
        filename=csv_path.name,
        tx_lat=tx_lat,  # type: ignore[arg-type]
        tx_lon=tx_lon,  # type: ignore[arg-type]
        rx_lat=rx_lat,  # type: ignore[arg-type]
        rx_lon=rx_lon,  # type: ignore[arg-type]
        dn=dn,  # type: ignore[arg-type]
        n0=n0,  # type: ignore[arg-type]
        distances_km=distances,  # type: ignore[arg-type]
        elevations_m=elevations,  # type: ignore[arg-type]
        clutter_heights_m=clutter,  # type: ignore[arg-type]
        zone=zones,  # type: ignore[arg-type]
        cases=tuple(cases),
    )


def _collect_sg3_validation_cases() -> list[tuple[_SG3ValidationProfile, _SG3ValidationCase]]:
    csv_files = sorted(_SG3_PROFILES_DIR.glob("*.csv"))
    collected: list[tuple[_SG3ValidationProfile, _SG3ValidationCase]] = []
    for csv_path in csv_files:
        profile = _load_sg3_validation_profile(csv_path)
        for case in profile.cases:
            collected.append((profile, case))
    return collected


_SG3_VALIDATION_CASES = _collect_sg3_validation_cases()


def _sg3_case_id(item: tuple[_SG3ValidationProfile, _SG3ValidationCase]) -> str:
    profile, case = item
    return (
        f"{profile.filename}::case{case.case_index}"
        f"[{case.frequency_mhz:g}MHz-{case.time_pct:g}%-{case.polarization}]"
    )


class TestP1812ITUSG3Validation:
    def test_sg3_fixture_inventory_and_notice_acknowledgment(self):
        csv_files = sorted(_SG3_PROFILES_DIR.glob("*.csv"))
        assert len(csv_files) == _SG3_EXPECTED_FILE_COUNT
        assert len(_SG3_VALIDATION_CASES) == _SG3_EXPECTED_CASE_COUNT

        notice_text = (_REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        assert "tests/data/p1812_validation_profiles/" in notice_text

    @pytest.mark.parametrize(
        "profile_and_case",
        _SG3_VALIDATION_CASES,
        ids=_sg3_case_id,
    )
    def test_sg3_validation_case_within_tolerance(self, profile_and_case):
        profile, case = profile_and_case
        res = p1812_path_loss(
            distances_km=profile.distances_km,
            elevations_m=profile.elevations_m,
            tx_height_m=case.tx_height_m,
            rx_height_m=case.rx_height_m,
            frequency_mhz=case.frequency_mhz,
            tx_lat=profile.tx_lat,
            tx_lon=profile.tx_lon,
            rx_lat=profile.rx_lat,
            rx_lon=profile.rx_lon,
            time_pct=case.time_pct,
            location_pct=50.0,
            sigma_location_db=0.0,
            polarization=case.polarization,
            clutter_heights_m=profile.clutter_heights_m,
            zone=profile.zone,
            dct_km=500.0,
            dcr_km=500.0,
            dn=profile.dn,
            n0=profile.n0,
            tx_power_kw=case.tx_power_kw,
            tx_gain_dbi=0.0,
            rx_gain_dbi=0.0,
            flag4=False,
        )

        assert res.dn_source == "explicit"
        assert res.n0_source == "explicit"
        assert res.dn == pytest.approx(profile.dn)
        assert res.n0 == pytest.approx(profile.n0)

        ep_err = abs(res.field_strength_dbuv_m - case.ref_field_strength_dbuv_m)
        assert ep_err <= _SG3_TOLERANCE_DB, (
            f"{profile.filename} case {case.case_index}: "
            f"Ep predicted={res.field_strength_dbuv_m:.8f} vs "
            f"ref={case.ref_field_strength_dbuv_m:.8f} (err={ep_err:.3e} dB)"
        )

        if case.ref_basic_transmission_loss_db is not None:
            lb_err = abs(res.basic_transmission_loss_db - case.ref_basic_transmission_loss_db)
            assert lb_err <= _SG3_TOLERANCE_DB, (
                f"{profile.filename} case {case.case_index}: "
                f"Lb predicted={res.basic_transmission_loss_db:.8f} vs "
                f"ref={case.ref_basic_transmission_loss_db:.8f} (err={lb_err:.3e} dB)"
            )


# ---------------------------------------------------------------------------
# No-Bundled-ITU-Maps Repository and Packaging Compliance Guard
# ---------------------------------------------------------------------------

_BUILD_AND_CACHE_SKIP_DIRS = frozenset(
    {".git", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist", ".venv", "venv"}
)
_RF_PACKAGE_PARTS = ("gigaspatial", "processing", "rf")


def _is_restricted_itu_map_path(rel_path: str) -> bool:
    """Return True if a repo or archive path matches a restricted ITU digital map artifact."""
    parts = tuple(p.lower() for p in PurePosixPath(rel_path).parts)
    if not parts:
        return False

    if any(p.startswith(("dn50", "n050")) for p in parts) or parts[-1] == "p1812.npz":
        return True

    for idx in range(len(parts) - len(_RF_PACKAGE_PARTS) + 1):
        if parts[idx : idx + len(_RF_PACKAGE_PARTS)] == _RF_PACKAGE_PARTS:
            rf_subparts = parts[idx + len(_RF_PACKAGE_PARTS) :]
            if rf_subparts and (rf_subparts[-1].endswith(".npz") or "maps" in rf_subparts):
                return True

    return False


def _find_restricted_itu_map_paths(paths: Iterable[str]) -> list[str]:
    return sorted(p for p in paths if _is_restricted_itu_map_path(p))


class TestP1812NoBundledITUMaps:
    def test_restricted_itu_map_matcher_catches_forbidden_artifacts(self):
        forbidden_samples = [
            "DN50.TXT",
            "gigaspatial/processing/rf/DN50.csv",
            "pkg/DN50/grid.txt",
            "N050.TXT",
            "pkg/N050/grid.txt",
            "data/n050_map.npz",
            "P1812.npz",
            "gigaspatial/processing/rf/P1812.npz",
            "gigaspatial/processing/rf/custom_table.npz",
            "gigaspatial/processing/rf/maps",
            "gigaspatial/processing/rf/maps/grid.txt",
            "giga_spatial-0.13.0/gigaspatial/processing/rf/maps/DN50.txt",
            "giga_spatial-0.13.0/gigaspatial/processing/rf/extra.npz",
        ]
        assert _find_restricted_itu_map_paths(forbidden_samples) == sorted(forbidden_samples)

        allowed_samples = [
            "gigaspatial/processing/rf/p1812.py",
            "tests/data/p1812_validation_profiles/b2iseac.csv",
            "NOTICE",
        ]
        assert _find_restricted_itu_map_paths(allowed_samples) == []

    def test_repo_tree_contains_zero_restricted_itu_map_artifacts(self):
        repo_paths: list[str] = []
        for root, dirs, files in os.walk(_REPO_ROOT):
            dirs[:] = [
                d
                for d in dirs
                if d not in _BUILD_AND_CACHE_SKIP_DIRS and not d.endswith(".egg-info")
            ]
            rel_root = Path(root).relative_to(_REPO_ROOT)
            for entry in (*dirs, *files):
                rel = entry if rel_root == Path(".") else (rel_root / entry).as_posix()
                repo_paths.append(rel)

        assert _find_restricted_itu_map_paths(repo_paths) == []

    def test_setuptools_package_discovery_and_package_data_exclude_maps_and_tests(
        self, monkeypatch
    ):
        from setuptools.config.pyprojecttoml import (
            apply_configuration as apply_pyproject_configuration,
        )
        from setuptools.dist import Distribution as SetuptoolsDistribution

        monkeypatch.chdir(_REPO_ROOT)
        dist = SetuptoolsDistribution()
        apply_pyproject_configuration(dist, str(_REPO_ROOT / "pyproject.toml"))

        packages = list(dist.packages or [])
        assert "gigaspatial.processing.rf" in packages
        assert all(
            pkg == "gigaspatial" or pkg.startswith("gigaspatial.") for pkg in packages
        ), f"unexpected non-gigaspatial packages: {packages}"

        package_data = dist.package_data or {}
        for pkg, patterns in package_data.items():
            pkg_path = pkg.replace(".", "/")
            for pattern in patterns:
                candidate = f"{pkg_path}/{pattern}"
                assert not _is_restricted_itu_map_path(candidate), (
                    f"unexpected ITU map package_data entry {pkg!r}: {pattern!r}"
                )
                assert "p1812_validation_profiles" not in candidate.lower(), (
                    f"unexpected SG3 fixture package_data entry {pkg!r}: {pattern!r}"
                )

        assert not dist.data_files

    def test_built_wheel_and_sdist_exclude_itu_maps_and_wheel_excludes_sg3_fixtures(
        self, tmp_path, monkeypatch
    ):
        from setuptools import build_meta as setuptools_build_meta

        stage_dir = tmp_path / "src"
        dist_dir = tmp_path / "dist"
        stage_dir.mkdir()
        dist_dir.mkdir()

        for entry in _REPO_ROOT.iterdir():
            if entry.name in _BUILD_AND_CACHE_SKIP_DIRS or entry.name.endswith(".egg-info"):
                continue
            (stage_dir / entry.name).symlink_to(entry)

        monkeypatch.chdir(stage_dir)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            wheel_name = setuptools_build_meta.build_wheel(str(dist_dir))
            sdist_name = setuptools_build_meta.build_sdist(str(dist_dir))

        wheel_path = dist_dir / wheel_name
        sdist_path = dist_dir / sdist_name

        with zipfile.ZipFile(wheel_path) as zf:
            wheel_entries = zf.namelist()

        assert "gigaspatial/processing/rf/p1812.py" in wheel_entries
        assert any(
            name == "NOTICE" or name.endswith("/NOTICE") for name in wheel_entries
        ), "NOTICE must ship in the built wheel"
        assert _find_restricted_itu_map_paths(wheel_entries) == []

        wheel_test_entries = [
            name
            for name in wheel_entries
            if name.startswith("tests/") or "p1812_validation_profiles" in name
        ]
        assert wheel_test_entries == [], (
            f"SG3 validation fixtures or tests leaked into wheel: {wheel_test_entries}"
        )

        wheel_rf_non_py = [
            name
            for name in wheel_entries
            if name.startswith("gigaspatial/processing/rf/") and not name.endswith(".py")
        ]
        assert wheel_rf_non_py == [], (
            f"unexpected non-Python files under gigaspatial/processing/rf/ in wheel: {wheel_rf_non_py}"
        )

        with tarfile.open(sdist_path, "r:gz") as tf:
            sdist_entries = tf.getnames()

        assert any(
            name.endswith("/NOTICE") for name in sdist_entries
        ), "NOTICE must ship in the built sdist"
        assert _find_restricted_itu_map_paths(sdist_entries) == []
