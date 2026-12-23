"""Offline unit tests and optional itur smoke test for ITU-R P.1812-8 propagation."""

from __future__ import annotations

import ast
import contextlib
import csv
from dataclasses import FrozenInstanceError, dataclass
import importlib
import io
import math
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

from gigaspatial.processing.rf import P1812Result, p1812_path_loss
from gigaspatial.processing.rf import p1812 as p1812_mod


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
            "ld50_db",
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
        assert res.ld50_db > 0.0
        assert res.ld50_db != pytest.approx(res.diffraction_loss_db, abs=1e-6)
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
        with pytest.warns(UserWarning, match="clutter"):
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
        zeros = np.zeros_like(h)
        losses_by_freq = [
            p1812_path_loss(
                d, h, 30.0, 10.0, freq_mhz, 52.0, 0.0, 52.1, 0.0,
                clutter_heights_m=zeros, dn=40.0, n0=325.0,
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
# Domain Warnings (>= 3000 MHz Missing Clutter and < 0.25 km Short Paths)
# ---------------------------------------------------------------------------


class TestP1812Warnings:
    @pytest.mark.parametrize("frequency_mhz", [3000.0, 3500.0, 5850.0, 6000.0])
    def test_missing_clutter_at_or_above_3ghz_emits_user_warning(self, frequency_mhz):
        d, h = _flat_profile(distance_km=5.0, n=51, elev_m=50.0)
        with pytest.warns(UserWarning, match="clutter_heights_m") as record:
            res = p1812_path_loss(
                d, h, 20.0, 1.5, frequency_mhz, 52.98, -0.02, 53.02, 0.0,
                dn=40.0, n0=325.0,
            )
        msg = str(record[0].message)
        assert "under-predict" not in msg.lower()
        assert "bare-earth" in msg.lower()
        assert "srtm" in msg.lower()
        assert "R = 0" in msg
        assert np.isfinite(res.basic_transmission_loss_db)

    @pytest.mark.parametrize("frequency_mhz", [30.0, 915.95, 2400.0, 2999.99])
    def test_missing_clutter_below_3ghz_is_silent(self, frequency_mhz):
        d, h = _flat_profile(distance_km=5.0, n=51, elev_m=50.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p1812_path_loss(
                d, h, 20.0, 1.5, frequency_mhz, 52.98, -0.02, 53.02, 0.0,
                dn=40.0, n0=325.0,
            )
        assert caught == []

    @pytest.mark.parametrize("clutter_fill", [0.0, 10.0])
    def test_explicit_clutter_including_zeros_at_or_above_3ghz_is_silent(
        self, clutter_fill
    ):
        d, h = _flat_profile(distance_km=5.0, n=51, elev_m=50.0)
        clutter = np.full_like(h, clutter_fill)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p1812_path_loss(
                d, h, 20.0, 1.5, 5850.0, 52.98, -0.02, 53.02, 0.0,
                clutter_heights_m=clutter, dn=40.0, n0=325.0,
            )
        assert caught == []

    def test_short_path_below_0_25_km_emits_user_warning_and_boundary_is_silent(self):
        d_short, h_short = _flat_profile(distance_km=0.20, n=11, elev_m=50.0)
        with pytest.warns(UserWarning, match="0.25 km"):
            res_short = p1812_path_loss(
                d_short, h_short, 15.0, 1.5, 915.95, 52.98, -0.02, 52.982, -0.02,
                dn=40.0, n0=325.0,
            )
        assert np.isfinite(res_short.basic_transmission_loss_db)

        d_exact, h_exact = _flat_profile(distance_km=0.25, n=11, elev_m=50.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p1812_path_loss(
                d_exact, h_exact, 15.0, 1.5, 915.95, 52.98, -0.02, 52.982, -0.02,
                dn=40.0, n0=325.0,
            )
        assert caught == []

    def test_short_path_and_missing_3ghz_clutter_emit_both_warnings(self):
        d_short, h_short = _flat_profile(distance_km=0.20, n=11, elev_m=50.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p1812_path_loss(
                d_short, h_short, 15.0, 1.5, 5850.0, 52.98, -0.02, 52.982, -0.02,
                dn=40.0, n0=325.0,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 2

    def test_validation_error_precedes_warnings(self):
        d_short, h_short = _flat_profile(distance_km=0.20, n=11, elev_m=50.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                p1812_path_loss(
                    d_short, h_short, 15.0, 1.5, 5850.0, 52.98, -0.02, 52.982, -0.02,
                    polarization="C",  # type: ignore[arg-type]
                    dn=40.0, n0=325.0,
                )
        assert caught == []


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

    def test_p1812_is_lazily_exported_from_rf_and_absent_from_top_level(self):
        import gigaspatial
        import gigaspatial.processing.rf as rf

        for symbol in ("p1812_path_loss", "P1812Result"):
            assert symbol in rf.__all__
            assert symbol not in gigaspatial.__all__
            assert getattr(rf, symbol) is not None
        assert "p1812" not in rf.__all__
        assert "p1812" not in gigaspatial.__all__
        assert rf.p1812_path_loss is p1812_path_loss
        assert rf.P1812Result is P1812Result

        # In a fresh interpreter, importing gigaspatial.processing.rf loads lazily
        # without eagerly importing p1812, itur, or elevation.
        code = (
            "import sys; before = set(sys.modules); "
            "import gigaspatial.processing.rf; "
            "forbidden = ['gigaspatial.processing.rf.p1812', 'itur', "
            "'gigaspatial.processing.elevation']; "
            "print(','.join(m for m in forbidden if m in sys.modules and m not in before))"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == ""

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
# ITU-R SG3 19-Profile Validation Suite (63 Cases, <= 1e-6 dB)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SG3_PROFILES_DIR = _REPO_ROOT / "tests" / "data" / "p1812_validation_profiles"
_SG3_EXPECTED_FILE_COUNT = 19
_SG3_EXPECTED_CASE_COUNT = 63
_SG3_TOLERANCE_DB = 1e-6
_SG3_POLARIZATION_MAP: dict[int, Literal["H", "V"]] = {1: "H", 2: "V"}
# Known-bad upstream SG3 fixtures where the profile was truncated to 1/10/100 km
# without updating the header RX coordinates from the 235.1 km b2iseac parent path.
_SG3_KNOWN_BAD_TRUNCATED_FIXTURES = frozenset(
    {
        "b2iseac_rural_land_1km_eqdist",
        "b2iseac_rural_land_10km_eqdist",
        "b2iseac_rural_land_100km_eqdist",
    }
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.asin(math.sqrt(a))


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


def _run_sg3_case(
    profile: _SG3ValidationProfile, case: _SG3ValidationCase
) -> P1812Result:
    return p1812_path_loss(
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
        res = _run_sg3_case(profile, case)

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

    def test_sg3_gate_fails_when_p2001_light_factor_is_replaced_with_0_3(
        self, monkeypatch
    ):
        monkeypatch.setattr(p1812_mod, "_P2001_LIGHT_FACTOR", 0.3)

        max_err_db = 0.0
        for profile, case in _SG3_VALIDATION_CASES:
            res = _run_sg3_case(profile, case)
            max_err_db = max(
                max_err_db, abs(res.field_strength_dbuv_m - case.ref_field_strength_dbuv_m)
            )
            if case.ref_basic_transmission_loss_db is not None:
                max_err_db = max(
                    max_err_db,
                    abs(
                        res.basic_transmission_loss_db
                        - case.ref_basic_transmission_loss_db
                    ),
                )

        assert max_err_db > _SG3_TOLERANCE_DB

    def test_sg3_fixture_haversine_matches_profile_length(self):
        csv_files = sorted(_SG3_PROFILES_DIR.glob("*.csv"))
        seen_allowlisted: set[str] = set()

        for csv_path in csv_files:
            profile = _load_sg3_validation_profile(csv_path)
            stem = csv_path.stem
            dtot = float(profile.distances_km[-1])
            hav_km = _haversine_km(
                profile.tx_lat, profile.tx_lon, profile.rx_lat, profile.rx_lon
            )
            rel_err = abs(hav_km - dtot) / dtot

            if stem in _SG3_KNOWN_BAD_TRUNCATED_FIXTURES:
                seen_allowlisted.add(stem)
                assert rel_err > 0.01, (
                    f"Allowlisted fixture {stem} unexpectedly agrees within 1% "
                    f"(hav={hav_km:.4f} km vs d[-1]={dtot:.4f} km)"
                )
            else:
                assert rel_err <= 0.01, (
                    f"SG3 fixture {stem}: haversine={hav_km:.4f} km differs from "
                    f"d[-1]={dtot:.4f} km by {rel_err * 100:.2f}% (> 1%)"
                )

        assert seen_allowlisted == _SG3_KNOWN_BAD_TRUNCATED_FIXTURES


# ---------------------------------------------------------------------------
# Upstream Py1812 Golden Cases (30 m, 1.5 m RX, 5850 MHz) and Edge-Case Tests
# ---------------------------------------------------------------------------

# Upstream eeveetza/Py1812 commits pinned for independent reference values:
# - Issue #9 beta0 polar fix (mu1 ^ 0.3 -> mu1 ** 0.3 for |lat| > 70):
#   3dd9d6f9f148f9a78bab70cd3c37460b8c1b282a
#   (merged via PR #10 a5205e6a65db27391a8ba79bd5a365e5391f9fdf)
# - Reference commit (v8.0, includes Issue #9 beta0 fix and Issue #11 Lbda copy fix):
#   6c9061dd022e93c84169059a016643926ce89964
_UPSTREAM_PY1812_BETA0_FIX_SHA = "3dd9d6f9f148f9a78bab70cd3c37460b8c1b282a"
_UPSTREAM_PY1812_REF_SHA = "6c9061dd022e93c84169059a016643926ce89964"

_GOLDEN_INTERMEDIATE_KEYS = (
    "Lb",
    "Ep",
    "Lbfs",
    "Lb0p",
    "Ld50",
    "Lbd",
    "Lbam",
    "dlt",
    "dlr",
    "theta_t",
    "theta_r",
    "hm",
)


def _build_py1812_golden_cases() -> list[tuple[str, dict, dict[str, float]]]:
    """Six 30 m, 1.5 m RX, 5850 MHz golden cases with non-zero R[1] and R[n-2].

    Expected outputs generated directly from upstream eeveetza/Py1812 at
    commit 6c9061dd022e93c84169059a016643926ce89964.
    """
    cases: list[tuple[str, dict, dict[str, float]]] = []

    # Case 1: Flat 3.0 km (101 pts, 30 m), near-terminal + scattered clutter, 50%, V
    d1 = np.arange(101, dtype=np.float64) * 0.03
    h1 = np.full_like(d1, 4.0)
    r1 = np.zeros_like(d1)
    r1[1] = 10.0
    r1[40:55] = 15.0
    r1[-2] = 12.0
    cases.append(
        (
            "flat_near_terminal_clutter_50pct_v",
            {
                "distances_km": d1,
                "elevations_m": h1,
                "tx_height_m": 17.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 52.98,
                "tx_lon": -0.02,
                "rx_lat": 53.005,
                "rx_lon": 0.0,
                "time_pct": 50.0,
                "polarization": "V",
                "clutter_heights_m": r1,
                "zone": np.full(d1.shape, 4, dtype=np.int64),
                "dn": 40.0,
                "n0": 325.0,
            },
            {
                "Lb": 162.20347350416986,
                "Ep": 52.49964381747375,
                "Lbfs": 117.28565834698871,
                "Lb0p": 117.28565834698871,
                "Ld50": 44.993563489086995,
                "Lbd": 162.2792218360757,
                "Lbam": 162.27922183556626,
                "dlt": 2.76,
                "dlr": 0.24,
                "theta_t": -5.342072511401169,
                "theta_r": 4.991168557778874,
                "hm": 0.0,
            },
        )
    )

    # Case 2: Hilly transhorizon 6.0 km (201 pts, 30 m), 10%, H, location variability,
    # non-zero endpoint clutter R[0], R[-1] ignored per Section 3.2.1.
    d2 = np.arange(201, dtype=np.float64) * 0.03
    h2 = 120.0 + 180.0 * np.exp(-((d2 - 2.7) / 0.9) ** 2) + 40.0 * np.sin(np.pi * d2 / 6.0)
    r2 = np.zeros_like(d2)
    r2[0] = 20.0
    r2[1] = 8.0
    r2[85:105] = 14.0
    r2[-2] = 15.0
    r2[-1] = 20.0
    cases.append(
        (
            "hilly_transhorizon_clutter_10pct_h",
            {
                "distances_km": d2,
                "elevations_m": h2,
                "tx_height_m": 25.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 51.75,
                "tx_lon": -3.38,
                "rx_lat": 51.80,
                "rx_lon": -3.34,
                "time_pct": 10.0,
                "location_pct": 90.0,
                "sigma_location_db": 5.5,
                "polarization": "H",
                "clutter_heights_m": r2,
                "zone": np.full(d2.shape, 4, dtype=np.int64),
                "dn": 45.0,
                "n0": 330.0,
            },
            {
                "Lb": 192.20906979643956,
                "Ep": 22.494047525204053,
                "Lbfs": 123.30620907531355,
                "Lb0p": 122.51662889172376,
                "Ld50": 62.648894459113066,
                "Lbd": 185.159561300746,
                "Lbam": 185.159561300746,
                "dlt": 2.55,
                "dlr": 3.15,
                "theta_t": 73.81752680023286,
                "theta_r": 67.48141878035642,
                "hm": 219.49519866161108,
            },
        )
    )

    # Case 3: Coastal/sea mixed 4.5 km (151 pts, 30 m), 1%, V, explicit dct/dcr
    d3 = np.arange(151, dtype=np.float64) * 0.03
    h3 = np.where((d3 >= 1.2) & (d3 <= 3.3), 0.0, 15.0 * np.sin(np.pi * d3 / 4.5) + 5.0)
    r3 = np.zeros_like(d3)
    r3[1] = 14.0
    r3[10:25] = 10.0
    r3[-2] = 10.0
    z3 = np.where(d3 < 0.6, 4, np.where(d3 < 1.2, 3, np.where(d3 <= 3.3, 1, 3)))
    cases.append(
        (
            "coastal_mixed_zone_1pct_v",
            {
                "distances_km": d3,
                "elevations_m": h3,
                "tx_height_m": 30.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 50.80,
                "tx_lon": -0.50,
                "rx_lat": 50.84,
                "rx_lon": -0.48,
                "time_pct": 1.0,
                "polarization": "V",
                "clutter_heights_m": r3,
                "zone": z3,
                "dct_km": 1.2,
                "dcr_km": 0.5,
                "dn": 52.0,
                "n0": 345.0,
            },
            {
                "Lb": 156.38472538338294,
                "Ep": 58.318391938260675,
                "Lbfs": 120.80754179399908,
                "Lb0p": 119.2666028707562,
                "Ld50": 42.794611414357085,
                "Lbd": 162.05761743021105,
                "Lbam": 159.74740339484083,
                "dlt": 3.33,
                "dlr": 0.96,
                "theta_t": -5.9000799086334235,
                "theta_r": 8.092369861089182,
                "hm": 10.934529411321176,
            },
        )
    )

    # Case 4: LoS valley 1.5 km (51 pts, 30 m), bare-earth LoS with clutter at 1 and n-2
    d4 = np.arange(51, dtype=np.float64) * 0.03
    h4 = 60.0 - 25.0 * np.sin(np.pi * d4 / 1.5)
    r4 = np.zeros_like(d4)
    r4[1] = 6.0
    r4[25] = 12.0
    r4[-2] = 9.0
    cases.append(
        (
            "los_valley_clutter_50pct_v",
            {
                "distances_km": d4,
                "elevations_m": h4,
                "tx_height_m": 20.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 53.30,
                "tx_lon": -1.70,
                "rx_lat": 53.313,
                "rx_lon": -1.69,
                "time_pct": 50.0,
                "polarization": "V",
                "clutter_heights_m": r4,
                "zone": np.full(d4.shape, 4, dtype=np.int64),
                "dn": 38.0,
                "n0": 325.0,
            },
            {
                "Lb": 150.1847988429696,
                "Ep": 64.51831847867402,
                "Lbfs": 111.26560306268118,
                "Lb0p": 111.26560306268118,
                "Ld50": 38.92390201772925,
                "Lbd": 150.1895050804104,
                "Lbam": 150.189505080138,
                "dlt": 1.47,
                "dlr": 0.03,
                "theta_t": -12.421922336514886,
                "theta_r": 12.243493556600672,
                "hm": 14.340494988654136,
            },
        )
    )

    # Case 5: Short sloped 0.9 km (31 pts, 30 m), 20%, H, flag4=True, non-unit Ptx/Gtx/Grx
    d5 = np.arange(31, dtype=np.float64) * 0.03
    h5 = 200.0 - 40.0 * (d5 / 0.9) + 8.0 * np.sin(2.0 * np.pi * d5 / 0.9)
    r5 = np.zeros_like(d5)
    r5[1] = 11.0
    r5[12:18] = 15.0
    r5[-2] = 10.0
    cases.append(
        (
            "short_sloped_flag4_20pct_h",
            {
                "distances_km": d5,
                "elevations_m": h5,
                "tx_height_m": 15.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 47.00,
                "tx_lon": 8.30,
                "rx_lat": 47.008,
                "rx_lon": 8.305,
                "time_pct": 20.0,
                "polarization": "H",
                "clutter_heights_m": r5,
                "zone": np.full(d5.shape, 4, dtype=np.int64),
                "tx_power_kw": 0.5,
                "tx_gain_dbi": 10.0,
                "rx_gain_dbi": 2.0,
                "dn": 42.0,
                "n0": 320.0,
                "flag4": True,
            },
            {
                "Lb": 152.00165745268848,
                "Ep": 71.69115991231533,
                "Lbfs": 106.84328687188226,
                "Lb0p": 106.7542362871954,
                "Ld50": 46.08900571040629,
                "Lbd": 152.84123277421804,
                "Lbam": 152.8238698696025,
                "dlt": 0.27,
                "dlr": 0.63,
                "theta_t": -59.42612894731118,
                "theta_r": 59.32301885972259,
                "hm": 9.891899599374653,
            },
        )
    )

    # Case 6: Rolling 12.0 km (401 pts, 30 m) ending at sea (zone[-1]=1), 5%, V
    d6 = np.arange(401, dtype=np.float64) * 0.03
    h6 = np.where(d6 > 9.0, 0.0, 35.0 + 25.0 * np.cos(2.0 * np.pi * d6 / 9.0))
    r6 = np.zeros_like(d6)
    r6[1] = 15.0
    r6[100:130] = 18.0
    r6[-2] = 7.5
    z6 = np.where(d6 <= 6.0, 4, np.where(d6 <= 9.0, 3, 1))
    cases.append(
        (
            "rolling_sea_rx_5pct_v",
            {
                "distances_km": d6,
                "elevations_m": h6,
                "tx_height_m": 40.0,
                "rx_height_m": 1.5,
                "frequency_mhz": 5850.0,
                "tx_lat": 53.05,
                "tx_lon": 0.15,
                "rx_lat": 53.15,
                "rx_lon": 0.25,
                "time_pct": 5.0,
                "location_pct": 95.0,
                "sigma_location_db": 6.0,
                "polarization": "V",
                "clutter_heights_m": r6,
                "zone": z6,
                "dct_km": 9.0,
                "dcr_km": 500.0,
                "dn": 48.0,
                "n0": 340.0,
            },
            {
                "Lb": 175.0632609976698,
                "Ep": 39.63985632397382,
                "Lbfs": 129.32703484618588,
                "Lb0p": 127.5101397971576,
                "Ld50": 48.59279261397194,
                "Lbd": 175.99957135291498,
                "Lbam": 175.64910487317223,
                "dlt": 9.0,
                "dlr": 3.0,
                "theta_t": -4.9347832630498765,
                "theta_r": 19.33413092599963,
                "hm": 48.525093749999996,
            },
        )
    )

    return cases


_PY1812_GOLDEN_CASES = _build_py1812_golden_cases()


class TestP1812UpstreamGoldenAndEdgeCases:
    @pytest.mark.parametrize(
        ("case_name", "kwargs", "expected"),
        _PY1812_GOLDEN_CASES,
        ids=[c[0] for c in _PY1812_GOLDEN_CASES],
    )
    def test_upstream_py1812_golden_case_matches_intermediates(
        self, case_name, kwargs, expected
    ):
        assert len(_UPSTREAM_PY1812_REF_SHA) == 40
        # Confirm every golden case meets the 30 m, 1.5 m RX, 5850 MHz, R[1]/R[n-2] spec
        d = kwargs["distances_km"]
        r = kwargs["clutter_heights_m"]
        assert np.allclose(np.diff(d), 0.03, atol=1e-12)
        assert kwargs["rx_height_m"] == 1.5
        assert kwargs["frequency_mhz"] == 5850.0
        assert r[1] > 0.0 and r[-2] > 0.0

        res, intermediates = p1812_mod._p1812_with_intermediates(**kwargs)
        pub_res = p1812_path_loss(**kwargs)
        assert pub_res == res
        assert res.ld50_db == pytest.approx(expected["Ld50"], abs=1e-6)

        for key in _GOLDEN_INTERMEDIATE_KEYS:
            assert intermediates[key] == pytest.approx(expected[key], abs=1e-6), (
                f"{case_name}: intermediate {key} mismatch "
                f"(got {intermediates[key]!r}, expected {expected[key]!r})"
            )

    def test_unequally_spaced_radio_climatic_zone_fractions(self):
        # Unequally spaced profile with mixed inland (4), coastal (3), and sea (1):
        # Analytical midpoint-boundary lengths:
        #   sea (idx 3..4, d=4.4..11.2): (11.2 - 4.4) + 0.5*(4.4 - 3.6) + 0.5*(16.0 - 11.2) = 9.6 km
        #   -> omega = 9.6 / 24.0 = 0.4 (vs naive point fraction 2/7 = 0.2857)
        #   land (idx 5..6, d=16.0..24.0): (24.0 - 16.0) + 0.5*(16.0 - 11.2) = 10.4 km -> dtm = 10.4
        #   inland (idx 6, d=24.0): 0.0 + 0.5*(24.0 - 16.0) = 4.0 km -> dlm = 4.0
        # Verified against eeveetza/Py1812 at commit 6c9061dd022e93c84169059a016643926ce89964.
        d = np.array([0.0, 0.8, 3.6, 4.4, 11.2, 16.0, 24.0], dtype=np.float64)
        h = np.array([20.0, 35.0, 110.0, 0.0, 0.0, 95.0, 18.0], dtype=np.float64)
        zone = np.array([4, 4, 3, 1, 1, 3, 4], dtype=np.int64)

        res, intermediates = p1812_mod._p1812_with_intermediates(
            distances_km=d,
            elevations_m=h,
            tx_height_m=25.0,
            rx_height_m=10.0,
            frequency_mhz=900.0,
            tx_lat=51.0,
            tx_lon=1.0,
            rx_lat=51.2,
            rx_lon=1.2,
            time_pct=5.0,
            polarization="V",
            zone=zone,
            dct_km=4.0,
            dcr_km=10.0,
            dn=42.0,
            n0=335.0,
        )

        assert intermediates["omega"] == pytest.approx(0.4, abs=1e-12)
        assert intermediates["dtm"] == pytest.approx(10.4, abs=1e-12)
        assert intermediates["dlm"] == pytest.approx(4.0, abs=1e-12)
        assert res.basic_transmission_loss_db == pytest.approx(155.145970966291, abs=1e-6)
        assert res.field_strength_dbuv_m == pytest.approx(43.298879222495, abs=1e-6)
        assert intermediates["Ld50"] == pytest.approx(39.39582774, abs=1e-6)
        assert intermediates["dlt"] == pytest.approx(3.6, abs=1e-12)
        assert intermediates["dlr"] == pytest.approx(8.0, abs=1e-12)

        # Confirm the zone fractions materially change Lb relative to an all-inland path
        res_inland = p1812_path_loss(
            distances_km=d,
            elevations_m=h,
            tx_height_m=25.0,
            rx_height_m=10.0,
            frequency_mhz=900.0,
            tx_lat=51.0,
            tx_lon=1.0,
            rx_lat=51.2,
            rx_lon=1.2,
            time_pct=5.0,
            polarization="V",
            dct_km=4.0,
            dcr_km=10.0,
            dn=42.0,
            n0=335.0,
        )
        assert res.basic_transmission_loss_db < res_inland.basic_transmission_loss_db

    def test_horizons_at_index_1_and_index_n_minus_2(self):
        # Sharp ridges at interior indices 1 and n-2 force TX horizon lt=1 and RX horizon lr=n-2.
        # Verified against eeveetza/Py1812 at commit 6c9061dd022e93c84169059a016643926ce89964.
        d = np.array([0.0, 0.3, 2.0, 5.0, 8.0, 9.7, 10.0], dtype=np.float64)
        h = np.array([50.0, 140.0, 60.0, 55.0, 60.0, 135.0, 50.0], dtype=np.float64)

        res, intermediates = p1812_mod._p1812_with_intermediates(
            distances_km=d,
            elevations_m=h,
            tx_height_m=20.0,
            rx_height_m=10.0,
            frequency_mhz=1800.0,
            tx_lat=46.5,
            tx_lon=7.5,
            rx_lat=46.58,
            rx_lon=7.55,
            time_pct=10.0,
            polarization="H",
            dn=40.0,
            n0=325.0,
        )

        assert res.path_type == "transhorizon"
        assert intermediates["dlt"] == pytest.approx(float(d[1]), abs=1e-12)
        assert intermediates["dlr"] == pytest.approx(float(d[-1] - d[-2]), abs=1e-12)

        expected = {
            "Lb": 178.97376277630525,
            "Ep": 25.491687325760893,
            "Lbfs": 117.50545444500877,
            "Lb0p": 117.39962185005463,
            "Ld50": 61.584032170204544,
            "Lbd": 178.97376277630525,
            "Lbam": 178.97376277630525,
            "dlt": 0.3,
            "dlr": 0.3,
            "theta_t": 229.21529348678695,
            "theta_r": 244.9621494904829,
            "hm": 90.0,
        }
        for key in _GOLDEN_INTERMEDIATE_KEYS:
            assert intermediates[key] == pytest.approx(expected[key], abs=1e-6), key

    @pytest.mark.parametrize(
        ("hemisphere", "kwargs", "expected_b0", "expected"),
        [
            (
                "north_polar",
                {
                    "tx_height_m": 20.0,
                    "rx_height_m": 10.0,
                    "frequency_mhz": 300.0,
                    "tx_lat": 74.5,
                    "tx_lon": 16.0,
                    "rx_lat": 74.63,
                    "rx_lon": 16.1,
                    "time_pct": 5.0,
                    "polarization": "V",
                    "dn": 27.0,
                    "n0": 325.0,
                },
                2.2410973372960727,
                {
                    "Lb": 123.93883841629487,
                    "Ep": 64.9635866780984,
                    "Lbfs": 105.46425220570416,
                    "Lb0p": 103.53827688338347,
                    "Ld50": 21.61121364592794,
                    "Lbd": 123.93984093945514,
                    "Lbam": 123.93984097046751,
                    "dlt": 7.5,
                    "dlr": 6.0,
                    "theta_t": -1.154045771573225,
                    "theta_r": 0.32107091925088505,
                    "hm": 15.0,
                },
            ),
            (
                "south_polar",
                {
                    "tx_height_m": 25.0,
                    "rx_height_m": 10.0,
                    "frequency_mhz": 450.0,
                    "tx_lat": -76.0,
                    "tx_lon": 10.0,
                    "rx_lat": -76.13,
                    "rx_lon": 10.1,
                    "time_pct": 10.0,
                    "polarization": "H",
                    "dn": 27.0,
                    "n0": 325.0,
                },
                2.2410973372960727,
                {
                    "Lb": 124.46897146380876,
                    "Ep": 67.95527881169814,
                    "Lbfs": 108.98607979956316,
                    "Lb0p": 107.59504753603316,
                    "Ld50": 17.840566439996934,
                    "Lbd": 124.46803481766207,
                    "Lbam": 124.46902373433784,
                    "dlt": 8.5,
                    "dlr": 6.0,
                    "theta_t": -1.76739537169776,
                    "theta_r": 0.32107091925088505,
                    "hm": 14.672214011007082,
                },
            ),
        ],
        ids=["north_polar_74.5N", "south_polar_76.0S"],
    )
    def test_polar_latitude_matches_upstream_after_beta0_fix(
        self, hemisphere, kwargs, expected_b0, expected
    ):
        # Expected values generated from eeveetza/Py1812 at commit
        # 6c9061dd022e93c84169059a016643926ce89964, which includes the Issue #9
        # beta0 polar fix (3dd9d6f9f148f9a78bab70cd3c37460b8c1b282a: mu1 ^ 0.3 -> mu1 ** 0.3).
        assert _UPSTREAM_PY1812_BETA0_FIX_SHA == "3dd9d6f9f148f9a78bab70cd3c37460b8c1b282a"
        assert _UPSTREAM_PY1812_REF_SHA == "6c9061dd022e93c84169059a016643926ce89964"

        d = np.linspace(0.0, 15.0, 31)
        h = 20.0 + 15.0 * np.sin(np.pi * d / 15.0)
        res, intermediates = p1812_mod._p1812_with_intermediates(
            distances_km=d,
            elevations_m=h,
            **kwargs,
        )

        # b0 == 2.241097... confirms mu1 < 1 so mu4 = mu1 ** 0.3 is non-trivial
        assert intermediates["b0"] == pytest.approx(expected_b0, abs=1e-9), hemisphere
        assert res.ld50_db == pytest.approx(expected["Ld50"], abs=1e-6), hemisphere
        for key in _GOLDEN_INTERMEDIATE_KEYS:
            assert intermediates[key] == pytest.approx(expected[key], abs=1e-6), (
                f"{hemisphere}: {key} mismatch"
            )

    def test_low_tx_and_high_rx_height_gain_beyond_horizon(self):
        # The TX stands on the fitted smooth surface (h'ts = 20 m) and the RX about 113 m
        # above it (h'rs = 132.8 m), so the spherical-Earth height gain (Eq. 34) takes the
        # B <= 2 form at the TX and the B > 2 form at the RX. ITU's delta-Bullington v13.2
        # cases 6, 8 and 9 do this; none of the 63 SG3 or 6 golden cases do.
        # Expected values generated from eeveetza/Py1812 at commit
        # 6c9061dd022e93c84169059a016643926ce89964.
        d = np.linspace(0.0, 120.0, 241)
        h = (
            100.0
            + 40.0 * np.sin(np.pi * d / 120.0) ** 2
            + 160.0 * np.exp(-(((d - 120.0) / 6.0) ** 2))
        )

        res, intermediates = p1812_mod._p1812_with_intermediates(
            distances_km=d,
            elevations_m=h,
            tx_height_m=20.0,
            rx_height_m=20.0,
            frequency_mhz=600.0,
            tx_lat=47.0,
            tx_lon=7.0,
            rx_lat=47.9,
            rx_lon=7.9,
            time_pct=50.0,
            polarization="V",
            dn=40.0,
            n0=325.0,
        )

        assert res.path_type == "transhorizon"
        expected = {
            "Lb": 180.37101921743312,
            "Ep": 14.552005790239775,
            "Lbfs": 129.54665764940933,
            "Lb0p": 129.54665764940933,
            "Ld50": 57.121426365840904,
            "Lbd": 186.66808401525023,
            "Lbam": 186.66808401525023,
            "dlt": 22.5,
            "dlr": 52.5,
            "theta_t": -1.65608650351609,
            "theta_r": -5.76609262437891,
            "hm": 17.846020910105167,
        }
        for key in _GOLDEN_INTERMEDIATE_KEYS:
            assert intermediates[key] == pytest.approx(expected[key], abs=1e-6), key

    def test_obstructed_path_with_rx_in_valley_and_line_of_sight_smooth_profile(self):
        # The RX sits in a valley below the fitted smooth surface, so on this obstructed
        # path only the RX smooth-surface height is clamped to the terrain (Eq. 91). The
        # real profile is transhorizon while the smooth one is line of sight with non-zero
        # loss. ITU's delta-Bullington v13.2 cases 1-5 and 11 have the first property and
        # cases 4 and 15 the second; none of the 63 SG3 or 6 golden cases have either.
        # Expected values generated from eeveetza/Py1812 at commit
        # 6c9061dd022e93c84169059a016643926ce89964.
        d = np.linspace(0.0, 40.0, 161)
        h = (
            300.0
            + 50.0 * np.exp(-((d / 3.0) ** 2))
            - 100.0 * np.exp(-(((d - 40.0) / 3.0) ** 2))
        )

        res, intermediates = p1812_mod._p1812_with_intermediates(
            distances_km=d,
            elevations_m=h,
            tx_height_m=40.0,
            rx_height_m=30.0,
            frequency_mhz=300.0,
            tx_lat=46.5,
            tx_lon=7.5,
            rx_lat=46.8,
            rx_lon=7.78,
            time_pct=10.0,
            polarization="H",
            dn=40.0,
            n0=325.0,
        )

        assert res.path_type == "transhorizon"
        expected = {
            "Lb": 138.97635226619462,
            "Ep": 49.92607282819864,
            "Lbfs": 113.98369440751372,
            "Lb0p": 112.21019366440578,
            "Ld50": 28.11586397422388,
            "Lbd": 138.9766585013983,
            "Lbam": 138.9766585013983,
            "dlt": 33.0,
            "dlr": 4.25,
            "theta_t": -4.670353689093406,
            "theta_r": 13.058959633964873,
            "hm": 79.62897067198054,
        }
        for key in _GOLDEN_INTERMEDIATE_KEYS:
            assert intermediates[key] == pytest.approx(expected[key], abs=1e-6), key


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
