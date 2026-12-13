"""Tests for ITU-R P.453 refractivity k-factor estimation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gigaspatial.processing.elevation import refractivity
from gigaspatial.processing.elevation.refractivity import get_median_k_factor


def test_get_median_k_factor_with_real_itur_mid_latitude_is_between_1_2_and_1_45():
    pytest.importorskip("itur")

    # Boston, UK (mid-latitude temperate): ITU-R P.453 median DN1 is ~ -37.6 N/km -> k ~ 1.315
    k = get_median_k_factor(52.98, -0.02)

    assert 1.2 < k < 1.45
    # Ensure itur was used rather than silently falling back to the temperate LUT (dn1=40 -> 1.341994)
    assert k != pytest.approx(1.341994, rel=1e-3)


def test_get_median_k_factor_negates_negative_itur_dn1_offline(monkeypatch):
    def fake_dn1(lat: float, lon: float, p: int = 50):
        assert p == 50
        return SimpleNamespace(value=-37.6)

    fake_itur = SimpleNamespace(
        models=SimpleNamespace(
            itu453=SimpleNamespace(DN1=fake_dn1),
        )
    )
    monkeypatch.setattr(refractivity, "_HAS_ITUR", True)
    monkeypatch.setattr(refractivity, "itur", fake_itur)

    k = get_median_k_factor(52.98, -0.02)

    # Positive lapse rate ΔN₁ = +37.6 N-units/km -> k = 1 / (1 - 6371 * 37.6e-6) = 1.31501016...
    assert k == pytest.approx(1.31501016, rel=1e-6)
