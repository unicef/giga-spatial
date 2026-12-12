"""Offline unit tests for pure-NumPy ITU-R P.525 and P.526-15 RF propagation primitives."""

import numpy as np
import pytest

from gigaspatial.processing.rf import (
    delta_bullington_diffraction,
    free_space_path_loss,
    knife_edge_loss,
    single_knife_edge_diffraction,
)


# ---------------------------------------------------------------------------
# ITU-R P.525 Free-Space Path Loss
# ---------------------------------------------------------------------------


class TestFreeSpacePathLoss:
    @pytest.mark.parametrize(
        ("distance_km", "frequency_mhz", "expected_db"),
        [
            # Published ITU-R P.525 / RF link reference points (c = 299,792,458 m/s)
            (1.0, 1000.0, 92.4478),
            (1.0, 2400.0, 100.0520),
            (10.0, 5800.0, 127.7163),
            (20.0, 100.0, 98.4684),
        ],
    )
    def test_matches_published_itu_r_p525_reference_values(
        self, distance_km, frequency_mhz, expected_db
    ):
        loss = free_space_path_loss(distance_km=distance_km, frequency_mhz=frequency_mhz)
        assert isinstance(loss, float)
        assert loss > 0.0
        assert loss == pytest.approx(expected_db, abs=1e-3)

    def test_doubling_distance_or_frequency_adds_6_02_db(self):
        base = free_space_path_loss(distance_km=5.0, frequency_mhz=2000.0)
        double_dist = free_space_path_loss(distance_km=10.0, frequency_mhz=2000.0)
        double_freq = free_space_path_loss(distance_km=5.0, frequency_mhz=4000.0)

        assert double_dist - base == pytest.approx(6.0206, abs=1e-4)
        assert double_freq - base == pytest.approx(6.0206, abs=1e-4)

    def test_strictly_monotonic_with_distance_and_frequency(self):
        distances = np.array([0.5, 1.0, 5.0, 20.0, 100.0])
        losses_by_dist = free_space_path_loss(distance_km=distances, frequency_mhz=5800.0)
        assert isinstance(losses_by_dist, np.ndarray)
        assert np.all(np.diff(losses_by_dist) > 0.0)

        freqs = np.array([150.0, 900.0, 2400.0, 5800.0, 18000.0])
        losses_by_freq = free_space_path_loss(distance_km=10.0, frequency_mhz=freqs)
        assert isinstance(losses_by_freq, np.ndarray)
        assert np.all(np.diff(losses_by_freq) > 0.0)

    @pytest.mark.parametrize(
        ("distance_km", "frequency_mhz"),
        [
            (0.0, 1000.0),
            (-1.0, 1000.0),
            (1.0, 0.0),
            (1.0, -500.0),
            (np.nan, 1000.0),
            (np.inf, 1000.0),
            (1.0, np.nan),
            (1.0, np.inf),
            (np.array([1.0, 0.0, 2.0]), 1000.0),
            (1.0, np.array([1000.0, -10.0])),
        ],
    )
    def test_rejects_non_positive_or_non_finite_inputs(self, distance_km, frequency_mhz):
        with pytest.raises(ValueError):
            free_space_path_loss(distance_km=distance_km, frequency_mhz=frequency_mhz)


# ---------------------------------------------------------------------------
# ITU-R P.526-15 Single Knife-Edge Diffraction
# ---------------------------------------------------------------------------


class TestKnifeEdgeLoss:
    @pytest.mark.parametrize(
        ("nu", "expected_db"),
        [
            # ITU-R P.526-15 Section 2, Eq. (31): J(nu)
            (-2.0, 0.0),
            (-0.78, 0.0),
            (-0.5, 1.9593),
            (0.0, 6.0330),
            (1.0, 13.9257),
            (2.0, 19.0429),
            (3.0, 22.4161),
        ],
    )
    def test_matches_itu_r_p526_reference_values(self, nu, expected_db):
        loss = knife_edge_loss(nu)
        assert isinstance(loss, float)
        assert loss >= 0.0
        assert loss == pytest.approx(expected_db, abs=1e-3)

    def test_continuous_across_grazing_and_non_negative(self):
        below = knife_edge_loss(-1e-4)
        at_grazing = knife_edge_loss(0.0)
        above = knife_edge_loss(1e-4)

        assert abs(at_grazing - below) < 1e-2
        assert abs(above - at_grazing) < 1e-2
        assert below < at_grazing < above

    def test_monotonic_and_vectorized(self):
        nus = np.array([-2.0, -0.78, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0])
        losses = knife_edge_loss(nus)
        assert isinstance(losses, np.ndarray)
        assert np.all(losses >= 0.0)
        assert np.all(np.diff(losses) >= 0.0)
        assert np.all(np.diff(losses[1:]) > 0.0)

    @pytest.mark.parametrize("bad_nu", [np.nan, np.inf, -np.inf, np.array([0.0, np.nan])])
    def test_rejects_non_finite_nu(self, bad_nu):
        with pytest.raises(ValueError):
            knife_edge_loss(bad_nu)


class TestSingleKnifeEdgeDiffraction:
    def test_clear_flat_path_has_zero_diffraction_loss(self):
        distances = np.linspace(0.0, 10.0, 101)
        elevations = np.zeros_like(distances)

        loss = single_knife_edge_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=50.0,
            rx_height_m=50.0,
            frequency_mhz=5800.0,
            k=4.0 / 3.0,
        )
        assert loss == 0.0

    def test_grazing_obstacle_gives_about_6_db_and_is_continuous(self):
        distances = np.linspace(0.0, 10.0, 101)
        # Earth bulge at midpoint (d1=d2=5 km, k=4/3, Re=6371 km):
        # 500 * 5 * 5 / (6371 * 4/3) = 1.47151 m
        bulge_mid_m = 500.0 * 5.0 * 5.0 / (6371.0 * (4.0 / 3.0))
        grazing_peak = 30.0 - bulge_mid_m

        losses = []
        for delta in (-0.01, 0.0, 0.01):
            elevations = np.zeros_like(distances)
            elevations[50] = grazing_peak + delta
            losses.append(
                single_knife_edge_diffraction(
                    distances_km=distances,
                    elevations_m=elevations,
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                    frequency_mhz=2000.0,
                    k=4.0 / 3.0,
                )
            )

        assert losses[1] == pytest.approx(6.0330, abs=1e-3)
        assert losses[0] < losses[1] < losses[2]
        assert abs(losses[2] - losses[0]) < 0.05

    def test_known_sharp_obstacle_matches_analytical_value(self):
        distances = np.linspace(0.0, 10.0, 101)
        elevations = np.zeros_like(distances)
        elevations[50] = 50.0

        loss = single_knife_edge_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=2000.0,
            k=4.0 / 3.0,
        )
        assert loss == pytest.approx(17.1252, abs=1e-3)

    def test_monotonic_with_obstacle_height_and_frequency(self):
        distances = np.linspace(0.0, 10.0, 101)

        losses_by_height = []
        for peak_m in (25.0, 35.0, 50.0, 80.0):
            elevations = np.zeros_like(distances)
            elevations[50] = peak_m
            losses_by_height.append(
                single_knife_edge_diffraction(
                    distances_km=distances,
                    elevations_m=elevations,
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                    frequency_mhz=2000.0,
                    k=4.0 / 3.0,
                )
            )
        assert np.all(np.diff(losses_by_height) > 0.0)

        elevations = np.zeros_like(distances)
        elevations[50] = 50.0
        losses_by_freq = [
            single_knife_edge_diffraction(
                distances_km=distances,
                elevations_m=elevations,
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=freq,
                k=4.0 / 3.0,
            )
            for freq in (400.0, 900.0, 2400.0, 5800.0)
        ]
        assert np.all(np.diff(losses_by_freq) > 0.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"distances_km": [0.0], "elevations_m": [0.0]},
            {"distances_km": [0.0, 5.0, 10.0], "elevations_m": [0.0, 0.0]},
            {"distances_km": [1.0, 5.0, 10.0], "elevations_m": [0.0, 0.0, 0.0]},
            {"distances_km": [-1e-13, 0.0, 10.0], "elevations_m": [0.0, 0.0, 0.0]},
            {"distances_km": [0.0, 5.0, 5.0], "elevations_m": [0.0, 0.0, 0.0]},
            {"distances_km": [0.0, 10.0, 5.0], "elevations_m": [0.0, 0.0, 0.0]},
            {"distances_km": [0.0, 5.0, 10.0], "elevations_m": [0.0, np.nan, 0.0]},
            {"tx_height_m": -1.0},
            {"rx_height_m": -1.0},
            {"frequency_mhz": 0.0},
            {"k": 0.0},
        ],
    )
    def test_validates_profile_and_rf_inputs(self, kwargs):
        defaults = {
            "distances_km": np.array([0.0, 5.0, 10.0]),
            "elevations_m": np.array([0.0, 10.0, 0.0]),
            "tx_height_m": 20.0,
            "rx_height_m": 20.0,
            "frequency_mhz": 2000.0,
            "k": 4.0 / 3.0,
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError):
            single_knife_edge_diffraction(**defaults)


# ---------------------------------------------------------------------------
# ITU-R P.526-15 Delta-Bullington Multi-Obstacle Diffraction
# ---------------------------------------------------------------------------


class TestDeltaBullingtonDiffraction:
    def test_clear_flat_path_has_zero_diffraction_loss(self):
        distances = np.linspace(0.0, 10.0, 101)
        elevations = np.zeros_like(distances)

        loss = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=50.0,
            rx_height_m=50.0,
            frequency_mhz=5800.0,
            k=4.0 / 3.0,
        )
        assert isinstance(loss, float)
        assert loss == 0.0

    def test_smooth_trans_horizon_earth_matches_itu_r_p526_spherical_diffraction(self):
        # 60 km flat smooth Earth, h_tx = h_rx = 30 m, f = 1000 MHz, k = 4/3.
        # d_los = 45.15 km < 60 km (trans-horizon).
        # ITU-R P.526-15 Section 3.1.1: X = 3.151, Y_t = Y_r = 1.407,
        # F(X) = -39.474 dB, G(Y) = +4.535 dB -> L_dsph = 30.404 dB.
        # On a flat smooth Earth, L_ba == L_bs, so delta-Bullington equals L_dsph.
        distances = np.linspace(0.0, 60.0, 121)
        elevations = np.zeros_like(distances)

        loss = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=1000.0,
            k=4.0 / 3.0,
            polarization="V",
        )
        assert loss == pytest.approx(30.40, abs=0.15)

    def test_reduces_to_single_knife_edge_on_isolated_sharp_obstacle(self):
        # Short 10 km flat path with high clearance on the smooth-Earth baseline
        # (L_dsph = L_bs = 0) and one isolated sharp knife-edge at midpoint.
        # Both sub-path LoS intrusion (peak=29 m) and trans-horizon obstruction
        # (peak=50 m) must collapse to the single knife-edge parameter nu, so
        # delta-Bullington equals L_ke + [1 - exp(-L_ke / 6)] * (10 + 0.02 * d).
        distances = np.linspace(0.0, 10.0, 101)
        for peak_m in (25.0, 29.0, 50.0, 80.0):
            elevations = np.zeros_like(distances)
            elevations[50] = peak_m

            ke_loss = single_knife_edge_diffraction(
                distances_km=distances,
                elevations_m=elevations,
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=2000.0,
                k=4.0 / 3.0,
            )
            db_loss = delta_bullington_diffraction(
                distances_km=distances,
                elevations_m=elevations,
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=2000.0,
                k=4.0 / 3.0,
            )
            expected_bullington_from_ke = ke_loss + (
                1.0 - np.exp(-ke_loss / 6.0)
            ) * (10.0 + 0.02 * 10.0)
            assert db_loss == pytest.approx(expected_bullington_from_ke, abs=1e-9)

    def test_multi_obstacle_exceeds_single_obstacle(self):
        distances = np.linspace(0.0, 20.0, 201)
        single_peak = np.zeros_like(distances)
        single_peak[60] = 70.0  # 6 km from TX

        double_peak = single_peak.copy()
        double_peak[140] = 70.0  # 14 km from TX (symmetric twin ridges)

        loss_single = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=single_peak,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=2000.0,
            k=4.0 / 3.0,
        )
        loss_double = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=double_peak,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=2000.0,
            k=4.0 / 3.0,
        )
        # Twin ridges raise the Bullington apex above either single ridge alone.
        # Analytical ITU-R P.526-15 twin-ridge value: d_b = 10 km, h_b = 74.91 m,
        # nu_b = 3.870, J(nu_b) = 24.595 dB, L_ba = 34.823 dB (L_dsph = L_bs = 0).
        assert loss_double > loss_single > 0.0
        assert loss_double == pytest.approx(34.823, abs=0.02)

    def test_irregular_trans_horizon_profile_exercises_smooth_earth_regression_and_delta_term(self):
        # 60 km sloped terrain with a valley below endpoints (so least-squares
        # smooth-Earth line sits below h_0 and h_n, increasing h_te/h_re above
        # AGL heights) and a low mid-path hill. Because the smooth-Earth baseline
        # is still trans-horizon, max(L_dsph - L_bs, 0) adds spherical-Earth
        # diffraction on top of L_ba, and the lowered smooth-Earth baseline gives
        # strictly lower loss than a flat 60 km profile with the same obstacle.
        distances = np.linspace(0.0, 60.0, 121)
        flat_with_hill = np.zeros_like(distances)
        flat_with_hill[60] = 20.0

        # Bowl/valley terrain: endpoints at 100 m, interior drops to 70 m, mid-hill at 120 m
        valley_with_hill = 100.0 - 30.0 * np.sin(np.pi * distances / 60.0)
        valley_with_hill[60] = 120.0  # same +20 m obstacle above endpoint line

        loss_flat_hill = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=flat_with_hill,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=1000.0,
            k=4.0 / 3.0,
        )
        loss_valley_hill = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=valley_with_hill,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=1000.0,
            k=4.0 / 3.0,
        )
        ke_only = single_knife_edge_diffraction(
            distances_km=distances,
            elevations_m=flat_with_hill,
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=1000.0,
            k=4.0 / 3.0,
        )
        # Actual Bullington L_ba is identical for both profiles (+20 m peak above
        # 100 m vs 0 m endpoint baseline), while the valley lowers h_std/h_srd
        # (raising h_te/h_re above smooth Earth) and reduces the spherical-Earth
        # delta term max(L_dsph - L_bs, 0).
        bullington_only = ke_only + (1.0 - np.exp(-ke_only / 6.0)) * (10.0 + 0.02 * 60.0)
        assert loss_flat_hill > bullington_only
        assert loss_flat_hill > loss_valley_hill > bullington_only

    def test_grazing_continuity_across_los_to_trans_horizon_transition(self):
        distances = np.linspace(0.0, 10.0, 101)
        bulge_mid_m = 500.0 * 5.0 * 5.0 / (6371.0 * (4.0 / 3.0))
        grazing_peak = 30.0 - bulge_mid_m

        losses = []
        for delta in (-0.01, 0.0, 0.01):
            elevations = np.zeros_like(distances)
            elevations[50] = grazing_peak + delta
            losses.append(
                delta_bullington_diffraction(
                    distances_km=distances,
                    elevations_m=elevations,
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                    frequency_mhz=2000.0,
                    k=4.0 / 3.0,
                )
            )

        assert losses[0] > 0.0
        assert losses[0] < losses[1] < losses[2]
        assert abs(losses[2] - losses[0]) < 0.1

    def test_monotonic_with_frequency_distance_obstacle_height_and_subrefraction(self):
        # Monotonic with frequency
        distances = np.linspace(0.0, 15.0, 151)
        elevations = np.zeros_like(distances)
        elevations[75] = 60.0
        losses_by_freq = [
            delta_bullington_diffraction(
                distances_km=distances,
                elevations_m=elevations,
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=freq,
                k=4.0 / 3.0,
            )
            for freq in (400.0, 900.0, 2400.0, 5800.0)
        ]
        assert np.all(np.diff(losses_by_freq) > 0.0)

        # Monotonic with distance on trans-horizon smooth Earth
        losses_by_dist = []
        for total_d in (45.0, 55.0, 70.0, 90.0):
            d = np.linspace(0.0, total_d, 101)
            losses_by_dist.append(
                delta_bullington_diffraction(
                    distances_km=d,
                    elevations_m=np.zeros_like(d),
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                    frequency_mhz=1000.0,
                    k=4.0 / 3.0,
                )
            )
        assert np.all(np.diff(losses_by_dist) > 0.0)

        # Monotonic with obstacle height
        losses_by_height = []
        for peak_m in (25.0, 35.0, 55.0, 90.0):
            e = np.zeros_like(distances)
            e[75] = peak_m
            losses_by_height.append(
                delta_bullington_diffraction(
                    distances_km=distances,
                    elevations_m=e,
                    tx_height_m=30.0,
                    rx_height_m=30.0,
                    frequency_mhz=2000.0,
                    k=4.0 / 3.0,
                )
            )
        assert np.all(np.diff(losses_by_height) > 0.0)

        # Decreasing k (stronger Earth bulge) increases diffraction loss
        losses_by_k = [
            delta_bullington_diffraction(
                distances_km=distances,
                elevations_m=elevations,
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=2000.0,
                k=k_val,
            )
            for k_val in (2.0, 4.0 / 3.0, 0.8, 0.6)
        ]
        assert np.all(np.diff(losses_by_k) > 0.0)

    def test_handles_zero_antenna_height_and_polarizations(self):
        distances = np.linspace(0.0, 30.0, 61)
        elevations = np.zeros_like(distances)

        loss_h = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=0.0,
            rx_height_m=30.0,
            frequency_mhz=100.0,
            k=4.0 / 3.0,
            polarization="H",
        )
        loss_v = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=0.0,
            rx_height_m=30.0,
            frequency_mhz=100.0,
            k=4.0 / 3.0,
            polarization="V",
        )
        loss_c = delta_bullington_diffraction(
            distances_km=distances,
            elevations_m=elevations,
            tx_height_m=0.0,
            rx_height_m=30.0,
            frequency_mhz=100.0,
            k=4.0 / 3.0,
            polarization="C",
        )
        assert np.isfinite(loss_h) and loss_h >= 0.0
        assert np.isfinite(loss_v) and loss_v >= 0.0
        assert loss_c == pytest.approx(0.5 * (loss_h + loss_v), abs=1e-9)

    def test_smooth_earth_continuous_across_radio_horizon_and_two_point_profile(self):
        # h_tx = h_rx = 20 m, f = 300 MHz, k = 4/3 -> d_los = 36.867 km.
        # Exercises sub-path spherical-Earth diffraction (d < d_los) and verifies
        # continuity into trans-horizon diffraction (d >= d_los).
        d_los_km = float(2.0 * np.sqrt(2.0 * (6371.0 * 4.0 / 3.0) * 0.02))
        losses = []
        for total_d in (d_los_km - 0.05, d_los_km, d_los_km + 0.05):
            d = np.linspace(0.0, total_d, 81)
            losses.append(
                delta_bullington_diffraction(
                    distances_km=d,
                    elevations_m=np.zeros_like(d),
                    tx_height_m=20.0,
                    rx_height_m=20.0,
                    frequency_mhz=300.0,
                    k=4.0 / 3.0,
                )
            )
        assert losses[0] > 0.0
        assert losses[0] < losses[1] < losses[2]
        assert abs(losses[2] - losses[0]) < 0.2

        # Two-point smooth profile (no intermediate samples) still evaluates spherical term.
        two_pt = delta_bullington_diffraction(
            distances_km=[0.0, 60.0],
            elevations_m=[0.0, 0.0],
            tx_height_m=30.0,
            rx_height_m=30.0,
            frequency_mhz=1000.0,
            k=4.0 / 3.0,
        )
        assert two_pt == pytest.approx(30.40, abs=0.15)

    def test_rejects_invalid_polarization(self):
        with pytest.raises(ValueError, match="polarization"):
            delta_bullington_diffraction(
                distances_km=[0.0, 5.0, 10.0],
                elevations_m=[0.0, 0.0, 0.0],
                tx_height_m=30.0,
                rx_height_m=30.0,
                frequency_mhz=2000.0,
                polarization="X",  # type: ignore[arg-type]
            )
