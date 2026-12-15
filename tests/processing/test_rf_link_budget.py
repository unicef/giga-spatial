"""Offline tests for single-link LinkBudgetAnalyzer, configs, and frozen results."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
from types import SimpleNamespace
import warnings
import zipfile

from pydantic import ValidationError
import numpy as np
import pandas as pd
import pytest

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.elevation.los_analyzer import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    LOSResult,
)
from gigaspatial.processing.elevation.srtm_manager import SRTMManager
from gigaspatial.processing.rf import atmosphere as rf_atmosphere
from gigaspatial.processing.rf import (
    LinkBudgetAnalyzer,
    LinkBudgetConfig,
    LinkBudgetResult,
    P1812Result,
    RadioConfig,
    p1812_path_loss,
)


def _create_synthetic_srtm3_zip(
    tile_stem: str = "N36E030",
    elevation_matrix: np.ndarray | None = None,
) -> bytes:
    """Create in-memory bytes for a synthetic 1201x1201 SRTM-3 tile."""
    if elevation_matrix is None:
        matrix = np.full((1201, 1201), 100, dtype=">i2")
    else:
        matrix = np.asarray(elevation_matrix, dtype=">i2")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{tile_stem}.hgt", matrix.tobytes())
    return buf.getvalue()


def _make_profile(
    total_distance_km: float = 10.0,
    elevation_m: float = 100.0,
    start_lat: float = 40.0,
    end_lat: float = 40.0,
    start_lon: float = 10.0,
    end_lon: float = 10.1,
    num_points: int = 51,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "distance_km": np.linspace(0.0, total_distance_km, num_points),
            "latitude": np.linspace(start_lat, end_lat, num_points),
            "longitude": np.linspace(start_lon, end_lon, num_points),
            "elevation": np.full(num_points, elevation_m, dtype=float),
        }
    )


def _make_5800mhz_radio(**overrides) -> RadioConfig:
    defaults = dict(
        frequency_mhz=5800.0,
        tx_power_dbm=20.0,
        tx_gain_dbi=24.0,
        rx_gain_dbi=24.0,
        tx_loss_db=1.5,
        rx_loss_db=1.5,
        rx_sensitivity_dbm=-82.0,
        polarization="V",
    )
    defaults.update(overrides)
    return RadioConfig(**defaults)


class TestConfigs:
    def test_radio_config_defaults_and_validation(self):
        radio = RadioConfig(
            frequency_mhz=5800.0,
            tx_power_dbm=20.0,
            tx_gain_dbi=24.0,
            rx_gain_dbi=24.0,
            rx_sensitivity_dbm=-82.0,
        )
        assert radio.frequency_mhz == 5800.0
        assert radio.tx_power_dbm == 20.0
        assert radio.tx_gain_dbi == 24.0
        assert radio.rx_gain_dbi == 24.0
        assert radio.tx_loss_db == 0.0
        assert radio.rx_loss_db == 0.0
        assert radio.rx_sensitivity_dbm == -82.0
        assert radio.polarization == "V"

        with pytest.raises(ValidationError):
            RadioConfig(
                frequency_mhz=5800.0,
                tx_power_dbm=20.0,
                tx_gain_dbi=24.0,
                rx_gain_dbi=24.0,
                rx_sensitivity_dbm=-82.0,
                unknown_field=123,
            )

        with pytest.raises(ValidationError):
            RadioConfig(
                frequency_mhz=0.0,
                tx_power_dbm=20.0,
                tx_gain_dbi=24.0,
                rx_gain_dbi=24.0,
                rx_sensitivity_dbm=-82.0,
            )

        with pytest.raises(ValidationError):
            RadioConfig(
                frequency_mhz=5800.0,
                tx_power_dbm=20.0,
                tx_gain_dbi=24.0,
                rx_gain_dbi=24.0,
                tx_loss_db=-1.0,
                rx_sensitivity_dbm=-82.0,
            )

        with pytest.raises(ValidationError):
            RadioConfig(
                frequency_mhz=5800.0,
                tx_power_dbm=20.0,
                tx_gain_dbi=24.0,
                rx_gain_dbi=24.0,
                rx_sensitivity_dbm=-82.0,
                polarization="X",  # type: ignore[arg-type]
            )

    def test_link_budget_config_defaults_and_validation(self):
        cfg = LinkBudgetConfig()
        assert cfg.diffraction == "delta_bullington"
        assert cfg.include_gas is None
        assert cfg.include_rain is None
        assert cfg.rain_rate_mm_hr is None
        assert cfg.geoclimatic_factor is None
        assert cfg.target_availability_pct == 99.9
        assert cfg.min_fade_margin_db == 10.0
        assert cfg.los_config is None

        custom = LinkBudgetConfig(
            diffraction="knife_edge",
            include_gas=False,
            include_rain=True,
            rain_rate_mm_hr=42.0,
            geoclimatic_factor=1e-4,
            target_availability_pct=99.99,
            min_fade_margin_db=15.0,
            los_config=LOSAnalyzerConfig(k_factors="itu-r-p453"),
        )
        assert custom.diffraction == "knife_edge"
        assert custom.los_config is not None
        assert custom.los_config.k_factors == "itu-r-p453"

        with pytest.raises(ValidationError):
            LinkBudgetConfig(unknown_option=True)

        with pytest.raises(ValidationError):
            LinkBudgetConfig(diffraction="deygout")  # type: ignore[arg-type]

        with pytest.raises(ValidationError):
            LinkBudgetConfig(rain_rate_mm_hr=-5.0)

        with pytest.raises(ValidationError):
            LinkBudgetConfig(geoclimatic_factor=0.0)

        with pytest.raises(ValidationError):
            LinkBudgetConfig(target_availability_pct=101.0)

    def test_link_budget_config_p1812_defaults_and_strict_validation(self):
        default_cfg = LinkBudgetConfig()
        assert default_cfg.propagation_model == "itu_p526"
        assert default_cfg.p1812_time_pct == 50.0
        assert default_cfg.p1812_location_pct == 50.0
        assert default_cfg.p1812_sigma_location_db == 0.0

        # Round-tripping default values under itu_p526 succeeds
        roundtrip = LinkBudgetConfig(**default_cfg.model_dump())
        assert roundtrip == default_cfg

        # Valid p1812 config with custom parameters
        p1812_cfg = LinkBudgetConfig(
            propagation_model="p1812",
            p1812_time_pct=10.0,
            p1812_location_pct=90.0,
            p1812_sigma_location_db=5.5,
        )
        assert p1812_cfg.propagation_model == "p1812"
        assert p1812_cfg.p1812_time_pct == 10.0
        assert p1812_cfg.p1812_location_pct == 90.0
        assert p1812_cfg.p1812_sigma_location_db == 5.5

        # Non-default p1812_* overrides under itu_p526 raise ValueError
        with pytest.raises(ValueError, match="p1812_time_pct"):
            LinkBudgetConfig(propagation_model="itu_p526", p1812_time_pct=10.0)
        with pytest.raises(ValueError, match="p1812_location_pct"):
            LinkBudgetConfig(p1812_location_pct=90.0)
        with pytest.raises(ValueError, match="p1812_sigma_location_db"):
            LinkBudgetConfig(p1812_sigma_location_db=4.0)

        # Explicit diffraction="knife_edge" under p1812 raises ValueError
        with pytest.raises(ValueError, match="knife_edge"):
            LinkBudgetConfig(propagation_model="p1812", diffraction="knife_edge")

        # Domain bounds on p1812_* fields
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="p1812", p1812_time_pct=0.5)
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="p1812", p1812_time_pct=55.0)
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="p1812", p1812_location_pct=0.0)
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="p1812", p1812_location_pct=100.0)
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="p1812", p1812_sigma_location_db=-1.0)
        with pytest.raises(ValueError):
            LinkBudgetConfig(propagation_model="invalid")  # type: ignore[arg-type]


class TestP1812Validation:
    def test_p1812_rejects_out_of_domain_radio_and_heights_without_fallback(
        self, tmp_path
    ):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
        )
        profile = _make_profile(total_distance_km=5.0, elevation_m=100.0, num_points=21)
        valid_radio = _make_5800mhz_radio(frequency_mhz=900.0)

        # Frequency outside [30.0, 6000.0] MHz
        with pytest.raises(ValueError, match="frequency_mhz"):
            analyzer.analyze_profile(
                profile,
                _make_5800mhz_radio(frequency_mhz=29.9),
                tx_height_m=15.0,
                rx_height_m=10.0,
            )
        with pytest.raises(ValueError, match="frequency_mhz"):
            analyzer.analyze_profile(
                profile,
                _make_5800mhz_radio(frequency_mhz=6000.1),
                tx_height_m=15.0,
                rx_height_m=10.0,
            )

        # Circular polarization is rejected
        with pytest.raises(ValueError, match="polarization"):
            analyzer.analyze_profile(
                profile,
                _make_5800mhz_radio(frequency_mhz=900.0, polarization="C"),
                tx_height_m=15.0,
                rx_height_m=10.0,
            )

        # Antenna heights outside [1.0, 3000.0] m
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.analyze_profile(
                profile, valid_radio, tx_height_m=0.5, rx_height_m=10.0
            )
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.analyze_profile(
                profile, valid_radio, tx_height_m=3001.0, rx_height_m=10.0
            )
        with pytest.raises(ValueError, match="rx_height_m"):
            analyzer.analyze_profile(
                profile, valid_radio, tx_height_m=10.0, rx_height_m=0.9
            )
        with pytest.raises(ValueError, match="rx_height_m"):
            analyzer.analyze_profile(
                profile, valid_radio, tx_height_m=10.0, rx_height_m=3500.0
            )

        # analyze() also fails fast before touching SRTM tiles
        with pytest.raises(ValueError, match="frequency_mhz"):
            analyzer.analyze(
                36.1,
                30.01,
                36.1,
                30.10,
                radio=_make_5800mhz_radio(frequency_mhz=18000.0),
                tx_height_m=15.0,
                rx_height_m=10.0,
            )


class TestP1812AnalyzeProfile:
    def test_p1812_accounting_gas_rain_metadata_and_docstring(
        self, tmp_path, monkeypatch
    ):
        assert LinkBudgetResult.__doc__ is not None
        assert "fspl_db + diffraction_loss_db + (gas_loss_db or 0.0) != path_loss_db" in (
            LinkBudgetResult.__doc__
        )

        fake_models = {
            "itu676": SimpleNamespace(
                gaseous_attenuation_terrestrial_path=lambda d, f, el, rho, p, t, mode: 0.35
            ),
            "itu453": SimpleNamespace(
                DN1=lambda lat, lon, p: -42.0,
                DN65=lambda lat, lon, p: -200.0,
            ),
        }
        monkeypatch.setattr(
            rf_atmosphere, "_get_itur_model", lambda name: fake_models.get(name)
        )

        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0, num_points=51)
        profile["clutter_height_m"] = 0.0
        radio = _make_5800mhz_radio()

        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            propagation_model="p1812",
            include_gas=True,
            include_rain=True,
            rain_rate_mm_hr=45.0,
            geoclimatic_factor=1e-4,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyzer.analyze_profile(
                profile, radio, tx_height_m=30.0, rx_height_m=30.0
            )

        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert isinstance(result.p1812_result, P1812Result)
        assert result.gas_loss_db == pytest.approx(0.35)
        assert result.path_loss_db - (result.gas_loss_db or 0.0) == pytest.approx(
            result.p1812_result.basic_transmission_loss_db, rel=1e-12
        )
        assert result.fspl_db == pytest.approx(
            result.p1812_result.free_space_loss_db, rel=1e-12
        )
        assert result.diffraction_loss_db == pytest.approx(
            result.p1812_result.diffraction_loss_db, rel=1e-12
        )
        assert result.rain_loss_001_db is not None and result.rain_loss_001_db > 0.0
        assert result.p_rain is not None and result.p_rain >= 0.0
        assert 0.0 <= result.p_multipath <= 1.0
        assert 0.0 <= result.availability_pct <= 100.0
        assert result.status == "clear"

        # Independent parity with standalone p1812_path_loss
        direct = p1812_path_loss(
            distances_km=profile["distance_km"].to_numpy(),
            elevations_m=profile["elevation"].to_numpy(),
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=radio.frequency_mhz,
            tx_lat=float(profile["latitude"].iloc[0]),
            tx_lon=float(profile["longitude"].iloc[0]),
            rx_lat=float(profile["latitude"].iloc[-1]),
            rx_lon=float(profile["longitude"].iloc[-1]),
            polarization="V",
            clutter_heights_m=profile["clutter_height_m"].to_numpy(),
        )
        assert result.p1812_result == direct

        # Metadata provenance next to dn_source
        meta = result.metadata
        assert meta["propagation_model"] == "p1812"
        assert meta["p1812_time_pct"] == 50.0
        assert meta["p1812_location_pct"] == 50.0
        assert meta["p1812_sigma_location_db"] == 0.0
        assert meta["p1812_enhanced_signal_mode"] is False
        assert meta["dn"] == pytest.approx(direct.dn)
        assert meta["dn_source"] == direct.dn_source
        assert meta["n0"] == pytest.approx(direct.n0)
        assert meta["n0_source"] == direct.n0_source
        assert meta["zone_source"] == "default_inland"
        assert meta["dct_km"] == pytest.approx(500.0)
        assert meta["dcr_km"] == pytest.approx(500.0)
        assert meta["clutter_source"] == "profile"
        assert meta["clutter_skipped"] is False
        assert result.summary()["propagation_model"] == "p1812"

        # Verify skipped gas leaves path_loss_db == basic_transmission_loss_db
        dry_analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        dry_res = dry_analyzer.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert dry_res.gas_loss_db is None
        assert dry_res.p1812_result is not None
        assert dry_res.path_loss_db - (dry_res.gas_loss_db or 0.0) == pytest.approx(
            dry_res.p1812_result.basic_transmission_loss_db, rel=1e-12
        )

    def test_p1812_clear_verdict_uses_ld50_regardless_of_time_pct(self, tmp_path):
        # Clean 10 km flat path: passes first-Fresnel clearance and has ld50_db <= 0.5 dB
        clean_profile = _make_profile(
            total_distance_km=10.0, elevation_m=100.0, num_points=51
        )
        clean_profile["clutter_height_m"] = 0.0
        radio = _make_5800mhz_radio(tx_power_dbm=28.0, rx_sensitivity_dbm=-90.0)

        for time_pct in (50.0, 10.0, 1.0):
            analyzer = LinkBudgetAnalyzer(
                srtm_directory=tmp_path,
                propagation_model="p1812",
                p1812_time_pct=time_pct,
                include_gas=False,
                include_rain=False,
                geoclimatic_factor=1e-4,
            )
            res = analyzer.analyze_profile(
                clean_profile, radio, tx_height_m=30.0, rx_height_m=30.0
            )
            assert res.los_result.passes_worst_case_clearance is True
            assert res.p1812_result is not None
            assert res.p1812_result.ld50_db <= 0.5
            assert res.status == "clear"
            assert res.metadata["p1812_enhanced_signal_mode"] is (time_pct < 50.0)

        # Bare terrain h still clears first Fresnel zone, but interior clutter causes
        # median diffraction ld50_db > 0.5 dB -> must be "marginal", NEVER "clear",
        # even at low p1812_time_pct < 50.0 where super-refraction drives Ldp to 0.0 dB.
        cluttered_profile = _make_profile(
            total_distance_km=10.0, elevation_m=100.0, num_points=51
        )
        clutter = np.zeros(51, dtype=float)
        clutter[25] = 23.0  # ld50_db ~ 1.29 dB, while Ldp at time_pct=1.0 is 0.0 dB
        cluttered_profile["clutter_height_m"] = clutter

        for time_pct in (50.0, 5.0, 1.0):
            analyzer = LinkBudgetAnalyzer(
                srtm_directory=tmp_path,
                propagation_model="p1812",
                p1812_time_pct=time_pct,
                include_gas=False,
                include_rain=False,
                geoclimatic_factor=1e-4,
            )
            res = analyzer.analyze_profile(
                cluttered_profile, radio, tx_height_m=30.0, rx_height_m=30.0
            )
            assert res.los_result.passes_worst_case_clearance is True
            assert res.p1812_result is not None
            assert res.p1812_result.ld50_db > 0.5
            if time_pct == 1.0:
                assert res.p1812_result.diffraction_loss_db == pytest.approx(0.0)
            assert res.fade_margin_db >= analyzer.config.min_fade_margin_db
            assert res.availability_pct >= analyzer.config.target_availability_pct
            assert res.status == "marginal"

    def test_p1812_missing_clutter_warning_deduplicated_and_metadata(self, tmp_path):
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0, num_points=51)
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )

        # >= 3000 MHz without clutter_height_m emits exactly ONE UserWarning
        for freq_mhz in (3000.0, 5800.0):
            radio = _make_5800mhz_radio(frequency_mhz=freq_mhz)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = analyzer.analyze_profile(
                    profile, radio, tx_height_m=30.0, rx_height_m=30.0
                )
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            assert len(user_warnings) == 1
            msg = str(user_warnings[0].message)
            assert "clutter" in msg.lower()
            assert "under-predict" not in msg.lower()
            assert "bare-earth" in msg.lower()
            assert "srtm" in msg.lower()
            assert "R = 0" in msg
            assert res.metadata["clutter_source"] == "none"
            assert res.metadata["clutter_skipped"] is True

        # Below 3000 MHz without clutter stays silent while still recording metadata
        radio_900 = _make_5800mhz_radio(frequency_mhz=900.0)
        with warnings.catch_warnings(record=True) as caught_low:
            warnings.simplefilter("always")
            res_low = analyzer.analyze_profile(
                profile, radio_900, tx_height_m=30.0, rx_height_m=30.0
            )
        assert not [w for w in caught_low if issubclass(w.category, UserWarning)]
        assert res_low.metadata["clutter_source"] == "none"
        assert res_low.metadata["clutter_skipped"] is True

        # Explicit clutter_height_m (including zeros) silences the >= 3000 MHz warning
        zero_clutter_profile = profile.copy()
        zero_clutter_profile["clutter_height_m"] = 0.0
        with warnings.catch_warnings(record=True) as caught_zero:
            warnings.simplefilter("always")
            res_zero = analyzer.analyze_profile(
                zero_clutter_profile,
                _make_5800mhz_radio(frequency_mhz=5800.0),
                tx_height_m=30.0,
                rx_height_m=30.0,
            )
        assert not [w for w in caught_zero if issubclass(w.category, UserWarning)]
        assert res_zero.metadata["clutter_source"] == "profile"
        assert res_zero.metadata["clutter_skipped"] is False

        # Invalid clutter column raises ValueError
        bad_clutter_profile = profile.copy()
        bad_clutter_profile["clutter_height_m"] = -1.0
        with pytest.raises(ValueError, match="clutter"):
            analyzer.analyze_profile(
                bad_clutter_profile, radio_900, tx_height_m=30.0, rx_height_m=30.0
            )

        bool_clutter_profile = profile.copy()
        bool_clutter_profile["clutter_height_m"] = False
        with pytest.raises(ValueError, match="clutter_height_m"):
            analyzer.analyze_profile(
                bool_clutter_profile, radio_900, tx_height_m=30.0, rx_height_m=30.0
            )

        # Rejected P.1812 profile (< 5 points) at >= 3000 MHz raises without spurious warning
        short_profile = _make_profile(total_distance_km=5.0, num_points=4)
        with warnings.catch_warnings(record=True) as caught_short:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="5 sample points"):
                analyzer.analyze_profile(
                    short_profile,
                    _make_5800mhz_radio(frequency_mhz=5800.0),
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                )
        assert not [w for w in caught_short if issubclass(w.category, UserWarning)]


class TestAnalyzeProfileClearAir:
    def test_clear_flat_terrain_accounting_frozen_result_and_summary(self, tmp_path):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        radio = _make_5800mhz_radio()

        result = analyzer.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )

        assert isinstance(result, LinkBudgetResult)
        assert isinstance(result.los_result, LOSResult)
        assert result.p1812_result is None
        assert result.metadata["propagation_model"] == "itu_p526"

        # Independent ITU-R P.525 FSPL(10 km, 5800 MHz) = 127.716346 dB
        assert result.fspl_db == pytest.approx(127.716346, abs=1e-3)
        assert result.diffraction_loss_db == pytest.approx(0.0, abs=1e-6)
        assert result.gas_loss_db is None
        assert result.rain_loss_001_db is None
        assert result.p_rain is None

        # Clear-air path loss = FSPL + diffraction + 0 (gas skipped)
        assert result.path_loss_db == pytest.approx(127.716346, abs=1e-3)
        # rx_power = 20 + 24 - 1.5 - 127.716346 + 24 - 1.5 = -62.716346 dBm
        assert result.rx_power_dbm == pytest.approx(-62.716346, abs=1e-3)
        # fade_margin = -62.716346 - (-82.0) = 19.283654 dB
        assert result.fade_margin_db == pytest.approx(19.283654, abs=1e-3)

        assert 0.0 <= result.p_multipath < 1e-3
        assert result.availability_pct == pytest.approx(
            (1.0 - result.p_multipath) * 100.0, rel=1e-9
        )
        assert result.status == "clear"
        assert result.los_result.passes_worst_case_clearance is True

        # Metadata flags skipped atmospheric terms and multipath-only availability
        assert result.metadata["gas_skipped"] is True
        assert result.metadata["rain_skipped"] is True
        assert result.metadata["availability_multipath_only"] is True
        assert result.metadata["gas_source"] == "skipped"
        assert result.metadata["rain_source"] == "skipped"

        # Frozen immutability
        with pytest.raises(FrozenInstanceError):
            result.status = "blocked"  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            result.fade_margin_db = 0.0  # type: ignore[misc]

        # Summary dictionary
        summary = result.summary()
        assert summary["status"] == "clear"
        assert summary["fspl_db"] == pytest.approx(127.72)
        assert summary["gas_loss_db"] is None
        assert summary["rain_loss_001_db"] is None
        assert summary["p_rain"] is None
        assert summary["fade_margin_db"] == pytest.approx(19.28)
        assert summary["availability_multipath_only"] is True

    def test_clear_air_path_loss_excludes_rain_while_rain_affects_availability(
        self, tmp_path
    ):
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        radio = _make_5800mhz_radio()

        dry = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        ).analyze_profile(profile, radio, tx_height_m=30.0, rx_height_m=30.0)

        wet = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=True,
            rain_rate_mm_hr=60.0,
            geoclimatic_factor=1e-4,
        ).analyze_profile(profile, radio, tx_height_m=30.0, rx_height_m=30.0)

        # Rain is NEVER added to clear-air path_loss_db, rx_power_dbm, or fade_margin_db
        assert wet.path_loss_db == pytest.approx(dry.path_loss_db, rel=1e-12)
        assert wet.rx_power_dbm == pytest.approx(dry.rx_power_dbm, rel=1e-12)
        assert wet.fade_margin_db == pytest.approx(dry.fade_margin_db, rel=1e-12)
        assert wet.rain_loss_001_db is not None
        assert wet.rain_loss_001_db > 0.0
        assert wet.p_rain is not None
        assert wet.p_rain >= 0.0
        assert wet.availability_pct <= dry.availability_pct
        assert wet.metadata["rain_skipped"] is False
        assert wet.metadata["availability_multipath_only"] is False
        assert wet.metadata["rain_source"] == "explicit"
        assert wet.metadata["rain_rate_mm_hr"] == pytest.approx(60.0)


class TestTerrainDiffractionAndStatusSemantics:
    def test_grazing_fresnel_intrusion_is_marginal_even_with_high_margin(self, tmp_path):
        # 10 km flat terrain at 0 m, 5800 MHz (R1_mid ~ 11.37 m, 60% R1 ~ 6.82 m).
        # TX/RX at 30 m -> LOS height at midpoint is 30 m.
        # Median Earth bulge ~ 1.47 m, worst-case bulge ~ 3.27 m.
        # Put a midpoint hill at 23.0 m:
        #   median eff terrain = 24.47 m < 30 m (visual LOS = True)
        #   worst-case eff terrain = 26.27 m -> clearance = 3.73 m < 6.82 m (fails worst-case Fresnel!)
        profile = _make_profile(total_distance_km=10.0, elevation_m=0.0, num_points=51)
        profile.loc[25, "elevation"] = 23.0

        radio = _make_5800mhz_radio(tx_power_dbm=25.0, rx_sensitivity_dbm=-90.0)
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            min_fade_margin_db=10.0,
            target_availability_pct=99.9,
        )
        result = analyzer.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )

        assert result.los_result.is_visual_los is True
        assert result.los_result.passes_worst_case_clearance is False
        assert result.fade_margin_db >= 10.0
        assert result.availability_pct >= 99.9
        assert result.status == "marginal"

    def test_low_frequency_diffracted_nlos_with_positive_margin_is_marginal(
        self, tmp_path
    ):
        # 10 km path at 400 MHz (long wavelength = 0.75 m, forgiving diffraction)
        # over a midpoint ridge that blocks visual LOS (hill = 55 m, TX/RX = 30 m).
        profile = _make_profile(total_distance_km=10.0, elevation_m=0.0, num_points=51)
        profile.loc[25, "elevation"] = 55.0

        radio = RadioConfig(
            frequency_mhz=400.0,
            tx_power_dbm=30.0,
            tx_gain_dbi=12.0,
            rx_gain_dbi=12.0,
            rx_sensitivity_dbm=-110.0,
            polarization="V",
        )
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            min_fade_margin_db=10.0,
            target_availability_pct=99.0,
        )
        result = analyzer.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )

        assert result.los_result.is_visual_los is False
        assert result.los_result.passes_worst_case_clearance is False
        assert result.diffraction_loss_db > 6.0
        assert result.fade_margin_db > 10.0
        assert result.availability_pct >= 99.0
        # Diffracted NLOS link with strong positive fade margin must land in "marginal", never "clear"
        assert result.status == "marginal"

    def test_blocked_status_on_negative_fade_margin(self, tmp_path):
        # Case 1: Heavy single-peak obstruction driving fade margin negative
        obstructed = _make_profile(total_distance_km=10.0, elevation_m=0.0, num_points=51)
        obstructed.loc[25, "elevation"] = 180.0

        radio = _make_5800mhz_radio()
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        res_obstructed = analyzer.analyze_profile(
            obstructed, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert res_obstructed.diffraction_loss_db > 25.0
        assert res_obstructed.fade_margin_db < 0.0
        assert res_obstructed.p_multipath == pytest.approx(1.0)
        assert res_obstructed.availability_pct == pytest.approx(0.0)
        assert res_obstructed.status == "blocked"

        # Case 2: Clear flat terrain, but TX power too low to close link
        flat = _make_profile(total_distance_km=10.0, elevation_m=100.0, num_points=51)
        weak_radio = _make_5800mhz_radio(tx_power_dbm=-10.0, rx_sensitivity_dbm=-82.0)
        res_weak = analyzer.analyze_profile(
            flat, weak_radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert res_weak.los_result.passes_worst_case_clearance is True
        assert res_weak.fade_margin_db < 0.0
        assert res_weak.status == "blocked"

    def test_marginal_when_margin_or_availability_below_target(self, tmp_path):
        flat = _make_profile(total_distance_km=10.0, elevation_m=100.0, num_points=51)
        # Positive fade margin (~5 dB) but below default min_fade_margin_db=10.0
        low_margin_radio = _make_5800mhz_radio(tx_power_dbm=6.0, rx_sensitivity_dbm=-82.0)
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            min_fade_margin_db=10.0,
            target_availability_pct=90.0,
        )
        res_low_margin = analyzer.analyze_profile(
            flat, low_margin_radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert 0.0 < res_low_margin.fade_margin_db < 10.0
        assert res_low_margin.los_result.passes_worst_case_clearance is True
        assert res_low_margin.status == "marginal"

        # High fade margin (>= 10 dB) and clear LOS, but extreme rain causes availability < target
        high_freq_radio = _make_5800mhz_radio(
            frequency_mhz=18_000.0,
            tx_power_dbm=20.0,
            tx_gain_dbi=34.0,
            rx_gain_dbi=34.0,
            rx_sensitivity_dbm=-80.0,
        )
        rain_analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=True,
            rain_rate_mm_hr=120.0,
            geoclimatic_factor=1e-4,
            min_fade_margin_db=10.0,
            target_availability_pct=99.99,
        )
        with pytest.warns(UserWarning, match="gaseous attenuation"):
            res_low_avail = rain_analyzer.analyze_profile(
                flat, high_freq_radio, tx_height_m=30.0, rx_height_m=30.0
            )
        assert res_low_avail.los_result.passes_worst_case_clearance is True
        assert res_low_avail.fade_margin_db >= 10.0
        assert res_low_avail.availability_pct < 99.99
        assert res_low_avail.status == "marginal"

    def test_delta_bullington_vs_knife_edge_on_single_and_multi_peak_profiles(
        self, tmp_path
    ):
        # Double-ridge obstruction at 3 km and 7 km along a 10 km path
        multi_peak = _make_profile(
            total_distance_km=10.0, elevation_m=0.0, num_points=101
        )
        multi_peak.loc[30, "elevation"] = 60.0
        multi_peak.loc[70, "elevation"] = 60.0

        # Single peak obstruction at 5 km along a 10 km path
        single_peak = _make_profile(
            total_distance_km=10.0, elevation_m=0.0, num_points=101
        )
        single_peak.loc[50, "elevation"] = 60.0

        radio = _make_5800mhz_radio()
        db_analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            diffraction="delta_bullington",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        ke_analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            diffraction="knife_edge",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )

        res_single_db = db_analyzer.analyze_profile(
            single_peak, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        res_single_ke = ke_analyzer.analyze_profile(
            single_peak, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert res_single_db.diffraction_loss_db > 0.0
        assert res_single_ke.diffraction_loss_db > 0.0
        assert res_single_db.metadata["diffraction_model"] == "delta_bullington"
        assert res_single_ke.metadata["diffraction_model"] == "knife_edge"

        # On a double ridge, delta-Bullington produces strictly higher diffraction loss
        # than single knife-edge (which only evaluates one peak).
        res_multi_db = db_analyzer.analyze_profile(
            multi_peak, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        res_multi_ke = ke_analyzer.analyze_profile(
            multi_peak, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert res_multi_db.diffraction_loss_db > res_multi_ke.diffraction_loss_db
        assert res_multi_db.path_loss_db > res_multi_ke.path_loss_db
        assert res_multi_db.rx_power_dbm < res_multi_ke.rx_power_dbm

    def test_sloped_terrain_profile_inclination_reduces_multipath_outage(
        self, tmp_path
    ):
        # 20 km flat path at 100 m vs 20 km sloped path rising from 100 m to 900 m.
        # Higher path inclination |epsilon_p| = |h_r - h_e| / d lowers multipath outage.
        flat = _make_profile(total_distance_km=20.0, elevation_m=100.0, num_points=51)
        sloped = flat.copy()
        sloped["elevation"] = np.linspace(100.0, 900.0, len(sloped))

        radio = _make_5800mhz_radio(tx_power_dbm=25.0, rx_sensitivity_dbm=-85.0)
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        res_flat = analyzer.analyze_profile(
            flat, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        res_sloped = analyzer.analyze_profile(
            sloped, radio, tx_height_m=30.0, rx_height_m=30.0
        )

        assert res_sloped.status == "clear"
        assert res_sloped.los_result.elevation_angle_deg > 2.0
        assert res_sloped.p_multipath < res_flat.p_multipath

    def test_itu_r_p453_k_factors_flow_into_los_diffraction_and_metadata(
        self, tmp_path, monkeypatch
    ):
        from gigaspatial.processing.elevation import refractivity

        monkeypatch.setattr(refractivity, "_HAS_ITUR", False)
        profile = _make_profile(
            total_distance_km=10.0,
            elevation_m=100.0,
            start_lat=70.0,
            end_lat=70.0,
        )
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
            los_config=LOSAnalyzerConfig(k_factors="itu-r-p453"),
        )
        result = analyzer.analyze_profile(
            profile, _make_5800mhz_radio(), tx_height_m=30.0, rx_height_m=30.0
        )

        # Polar 10 km path: k_median ~ 1.207754, k_min = 0.8
        assert result.los_result.k_factor_median == pytest.approx(1.207754, rel=1e-5)
        assert result.los_result.k_factor_min == pytest.approx(0.8)
        assert result.metadata["k_factor_median"] == pytest.approx(1.207754, rel=1e-5)
        assert result.metadata["k_factor_min"] == pytest.approx(0.8)
        assert result.status == "clear"


class TestAtmosphereIntegration:
    def test_skipped_gas_and_rain_at_10ghz_plus_warns_and_flags_metadata(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(rf_atmosphere, "_get_itur_model", lambda name: None)
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        radio = _make_5800mhz_radio(
            frequency_mhz=18_000.0,
            tx_gain_dbi=34.0,
            rx_gain_dbi=34.0,
        )
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=None,
            include_rain=None,
            geoclimatic_factor=1e-4,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyzer.analyze_profile(
                profile, radio, tx_height_m=30.0, rx_height_m=30.0
            )

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 2
        messages = " ".join(str(w.message) for w in user_warnings)
        assert "gaseous attenuation" in messages
        assert "rain attenuation" in messages

        assert result.gas_loss_db is None
        assert result.rain_loss_001_db is None
        assert result.p_rain is None
        assert result.metadata["gas_skipped"] is True
        assert result.metadata["rain_skipped"] is True
        assert result.metadata["availability_multipath_only"] is True

    def test_active_itur_gas_and_rain_update_path_loss_and_metadata(
        self, tmp_path, monkeypatch
    ):
        fake_models = {
            "itu676": SimpleNamespace(
                gaseous_attenuation_terrestrial_path=lambda d, f, el, rho, p, t, mode: 1.25
            ),
            "itu837": SimpleNamespace(rainfall_rate=lambda lat, lon, p: 45.0),
            "itu453": SimpleNamespace(DN65=lambda lat, lon, p: -210.0),
        }
        monkeypatch.setattr(
            rf_atmosphere, "_get_itur_model", lambda name: fake_models.get(name)
        )

        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        radio = _make_5800mhz_radio(
            frequency_mhz=18_000.0,
            tx_gain_dbi=34.0,
            rx_gain_dbi=34.0,
        )
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=None,
            include_rain=None,
        )
        result = analyzer.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )

        assert result.gas_loss_db == pytest.approx(1.25)
        assert result.path_loss_db == pytest.approx(
            result.fspl_db + result.diffraction_loss_db + 1.25, rel=1e-12
        )
        assert result.rain_loss_001_db is not None
        assert result.rain_loss_001_db > 0.0
        assert result.p_rain is not None
        assert result.metadata["gas_skipped"] is False
        assert result.metadata["gas_source"] == "itu-r-p676"
        assert result.metadata["rain_skipped"] is False
        assert result.metadata["rain_source"] == "itu-r-p837"
        assert result.metadata["rain_rate_mm_hr"] == pytest.approx(45.0)
        assert result.metadata["availability_multipath_only"] is False
        assert result.metadata["geoclimatic_source"] == "itu-r-p453"

    def test_required_gas_or_rain_without_itur_raises_import_error_with_hint(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(rf_atmosphere, "_get_itur_model", lambda name: None)
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        radio = _make_5800mhz_radio()

        gas_required = LinkBudgetAnalyzer(
            srtm_directory=tmp_path, include_gas=True, include_rain=False
        )
        with pytest.raises(ImportError, match=r"giga-spatial\[rf\]"):
            gas_required.analyze_profile(profile, radio)

        rain_required = LinkBudgetAnalyzer(
            srtm_directory=tmp_path, include_gas=False, include_rain=True
        )
        with pytest.raises(ImportError, match=r"giga-spatial\[rf\]"):
            rain_required.analyze_profile(profile, radio)

        # Explicit rain_rate_mm_hr satisfies include_rain=True even when itur is absent
        explicit_rain = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=True,
            rain_rate_mm_hr=35.0,
        )
        res_explicit = explicit_rain.analyze_profile(
            profile, radio, tx_height_m=30.0, rx_height_m=30.0
        )
        assert res_explicit.rain_loss_001_db is not None
        assert res_explicit.p_rain is not None
        assert res_explicit.metadata["rain_source"] == "explicit"
        assert res_explicit.metadata["geoclimatic_source"] == "climate_zone_fallback"

    def test_explicit_false_skips_gas_and_rain_even_when_itur_is_present(
        self, tmp_path, monkeypatch
    ):
        fake_models = {
            "itu676": SimpleNamespace(
                gaseous_attenuation_terrestrial_path=lambda d, f, el, rho, p, t, mode: 2.0
            ),
            "itu837": SimpleNamespace(rainfall_rate=lambda lat, lon, p: 50.0),
            "itu453": SimpleNamespace(DN65=lambda lat, lon, p: -200.0),
        }
        monkeypatch.setattr(
            rf_atmosphere, "_get_itur_model", lambda name: fake_models.get(name)
        )
        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            include_gas=False,
            include_rain=False,
            rain_rate_mm_hr=50.0,
        )
        result = analyzer.analyze_profile(
            profile, _make_5800mhz_radio(), tx_height_m=30.0, rx_height_m=30.0
        )
        assert result.gas_loss_db is None
        assert result.rain_loss_001_db is None
        assert result.p_rain is None
        assert result.metadata["gas_skipped"] is True
        assert result.metadata["rain_skipped"] is True
        assert result.metadata["availability_multipath_only"] is True

    def test_analyze_profile_rejects_degenerate_zero_distance_and_invalid_inputs(
        self, tmp_path
    ):
        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path, include_gas=False, include_rain=False
        )
        radio = _make_5800mhz_radio()
        zero_dist = _make_profile(total_distance_km=0.0, num_points=5)

        with pytest.raises(ValueError, match="total_distance_km"):
            analyzer.analyze_profile(zero_dist, radio)

        valid_profile = _make_profile(total_distance_km=5.0)
        with pytest.raises(ValueError, match="tx_height_m"):
            analyzer.analyze_profile(valid_profile, radio, tx_height_m=-1.0)

        with pytest.raises(TypeError, match="RadioConfig"):
            analyzer.analyze_profile(valid_profile, {"frequency_mhz": 5800.0})  # type: ignore[arg-type]


class TestConstructorsAndTileBackedAnalyze:
    def test_from_los_analyzer_reuses_instance_and_rejects_conflicting_los_config(
        self, tmp_path
    ):
        custom_los_cfg = LOSAnalyzerConfig(k_factor_median=1.25, k_factor_min=0.75)
        los_analyzer = LOSAnalyzer(srtm_directory=tmp_path, config=custom_los_cfg)

        # Default (los_config=None) adopts the supplied LOSAnalyzer without conflict
        analyzer_default = LinkBudgetAnalyzer.from_los_analyzer(
            los_analyzer, include_gas=False, include_rain=False, geoclimatic_factor=1e-4
        )
        assert analyzer_default.los_analyzer is los_analyzer
        assert analyzer_default.manager is los_analyzer.manager

        profile = _make_profile(total_distance_km=10.0, elevation_m=100.0)
        res = analyzer_default.analyze_profile(
            profile, _make_5800mhz_radio(), tx_height_m=30.0, rx_height_m=30.0
        )
        assert res.los_result.k_factor_median == pytest.approx(1.25)
        assert res.los_result.k_factor_min == pytest.approx(0.75)
        assert res.metadata["k_factor_median"] == pytest.approx(1.25)
        assert res.metadata["k_factor_min"] == pytest.approx(0.75)

        # Explicit matching los_config succeeds
        matching_cfg = LinkBudgetConfig(
            include_gas=False, include_rain=False, los_config=custom_los_cfg
        )
        analyzer_match = LinkBudgetAnalyzer.from_los_analyzer(
            los_analyzer, config=matching_cfg
        )
        assert analyzer_match.los_analyzer is los_analyzer

        # Explicit conflicting los_config via LinkBudgetConfig raises ValueError
        conflicting_cfg = LinkBudgetConfig(
            los_config=LOSAnalyzerConfig(k_factor_median=1.5)
        )
        with pytest.raises(ValueError, match="los_config"):
            LinkBudgetAnalyzer.from_los_analyzer(los_analyzer, config=conflicting_cfg)

        # Explicit conflicting los_config via kwargs raises ValueError
        with pytest.raises(ValueError, match="los_config"):
            LinkBudgetAnalyzer.from_los_analyzer(
                los_analyzer, los_config=LOSAnalyzerConfig(k_factors="itu-r-p453")
            )

        # Non-LOSAnalyzer raises TypeError
        with pytest.raises(TypeError, match="LOSAnalyzer"):
            LinkBudgetAnalyzer.from_los_analyzer("not_an_analyzer")  # type: ignore[arg-type]

    def test_from_manager_shares_srtm_cache_and_analyze_reads_local_srtm_tiles(
        self, tmp_path
    ):
        store = LocalDataStore(base_path=tmp_path)
        # Create a 1201x1201 SRTM-3 tile for N36E030 (lat 36..37, lon 30..31)
        # Flat 100 m everywhere, plus a 450 m north-south ridge along lon ~ 30.05 (col ~ 60)
        # restricted to lat 36.4..36.6 (rows ~ 480..720).
        elev = np.full((1201, 1201), 100, dtype=">i2")
        elev[480:721, 55:66] = 450
        tile_path = tmp_path / "N36E030.hgt.zip"
        tile_path.write_bytes(_create_synthetic_srtm3_zip("N36E030", elev))

        manager = SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        assert analyzer.manager is manager

        radio = _make_5800mhz_radio()

        # Clear path in southern flat portion of tile (lat=36.10, lon 30.01 -> 30.10, ~8.1 km)
        clear_result = analyzer.analyze(
            start_lat=36.10,
            start_lon=30.01,
            end_lat=36.10,
            end_lon=30.10,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=60,
        )
        assert isinstance(clear_result, LinkBudgetResult)
        assert clear_result.status == "clear"
        assert clear_result.los_result.is_visual_los is True
        assert clear_result.los_result.passes_worst_case_clearance is True
        assert clear_result.diffraction_loss_db == pytest.approx(0.0, abs=1e-6)
        first_cache = manager.get_cache_info()
        assert first_cache.currsize == 1
        assert first_cache.misses == 1

        # Blocked path crossing the 450 m ridge (lat=36.50, lon 30.01 -> 30.10)
        blocked_result = analyzer.analyze(
            start_lat=36.50,
            start_lon=30.01,
            end_lat=36.50,
            end_lon=30.10,
            radio=radio,
            tx_height_m=30.0,
            rx_height_m=30.0,
            num_points=60,
        )
        assert blocked_result.status == "blocked"
        assert blocked_result.los_result.is_visual_los is False
        assert blocked_result.diffraction_loss_db > 30.0
        assert blocked_result.fade_margin_db < 0.0
        # Tile cache was reused across both links without reloading
        second_cache = manager.get_cache_info()
        assert second_cache.currsize == 1
        assert second_cache.misses == 1
        assert second_cache.hits >= 1

    def test_init_tile_backed_analyze_and_conflicting_config_kwargs(self, tmp_path):
        store = LocalDataStore(base_path=tmp_path)
        (tmp_path / "N36E030.hgt.zip").write_bytes(
            _create_synthetic_srtm3_zip("N36E030")
        )

        analyzer = LinkBudgetAnalyzer(
            srtm_directory=tmp_path,
            data_store=store,
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        result = analyzer.analyze(
            start_lat=36.2,
            start_lon=30.2,
            end_lat=36.25,
            end_lon=30.25,
            radio=_make_5800mhz_radio(),
            tx_height_m=25.0,
            rx_height_m=25.0,
            num_points=40,
        )
        assert result.status == "clear"
        assert "LinkBudgetAnalyzer(" in repr(analyzer)

        with pytest.raises(ValueError, match="Cannot pass both"):
            LinkBudgetAnalyzer(
                srtm_directory=tmp_path,
                config=LinkBudgetConfig(),
                min_fade_margin_db=5.0,
            )

    def test_tile_backed_analyze_under_p1812_tower_to_clinic(self, tmp_path):
        store = LocalDataStore(base_path=tmp_path)
        elev = np.full((1201, 1201), 100, dtype=">i2")
        elev[480:721, 55:66] = 450
        (tmp_path / "N36E030.hgt.zip").write_bytes(
            _create_synthetic_srtm3_zip("N36E030", elev)
        )
        manager = SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)
        analyzer = LinkBudgetAnalyzer.from_manager(
            manager,
            propagation_model="p1812",
            include_gas=False,
            include_rain=False,
            geoclimatic_factor=1e-4,
        )
        # 900 MHz avoids >= 3000 MHz uncluttered warning; 5800 MHz emits exactly one.
        radio_900 = _make_5800mhz_radio(frequency_mhz=900.0)
        clear_res = analyzer.analyze(
            start_lat=36.10,
            start_lon=30.01,
            end_lat=36.10,
            end_lon=30.10,
            radio=radio_900,
            tx_height_m=30.0,
            rx_height_m=15.0,
            num_points=60,
        )
        assert clear_res.status == "clear"
        assert isinstance(clear_res.p1812_result, P1812Result)
        assert clear_res.metadata["propagation_model"] == "p1812"
        assert clear_res.metadata["clutter_source"] == "none"
        assert clear_res.metadata["clutter_skipped"] is True

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blocked_res = analyzer.analyze(
                start_lat=36.50,
                start_lon=30.01,
                end_lat=36.50,
                end_lon=30.10,
                radio=_make_5800mhz_radio(frequency_mhz=5800.0),
                tx_height_m=30.0,
                rx_height_m=15.0,
                num_points=60,
            )
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert blocked_res.status == "blocked"
        assert isinstance(blocked_res.p1812_result, P1812Result)
        assert blocked_res.fade_margin_db < 0.0



