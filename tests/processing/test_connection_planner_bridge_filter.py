"""End-to-end offline tests pairing ConnectionPlanner with LOS and RF bridge filters."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.elevation import LOSAnalyzer, SRTMManager
from gigaspatial.processing.network import ConnectionPlanner, SpatialNetwork
from gigaspatial.processing.rf import LinkBudgetAnalyzer, RadioConfig


def _create_synthetic_srtm3_zip(
    tile_stem: str, elevation_matrix: np.ndarray
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            f"{tile_stem}.hgt", np.asarray(elevation_matrix, dtype=">i2").tobytes()
        )
    return buf.getvalue()


def _make_ridge_terrain_manager(tmp_path, *, valley_hill_m: int = 100) -> SRTMManager:
    """Create SRTM-3 tile N36E030 with flat 100 m terrain and a 500 m ridge.

    The ridge sits across lat 36.46..36.54, lon 30.04..30.06, obstructing the
    direct W_ridge <-> E_ridge bridge while leaving the southern valley route
    (W_valley <-> S_west and S_east <-> E_ridge) unobstructed unless
    ``valley_hill_m`` places a lower hill across W_valley <-> S_west.
    """
    store = LocalDataStore(base_path=tmp_path)
    elev = np.full((1201, 1201), 100, dtype=">i2")
    # Row 0 = lat 37.0, row 1200 = lat 36.0; col 0 = lon 30.0, col 1200 = lon 31.0.
    # 500 m mountain ridge blocking lat 36.46..36.54, lon 30.04..30.06.
    elev[552:649, 48:73] = 500
    if valley_hill_m != 100:
        # Optional hill blocking Fresnel clearance along lat ~36.38, lon ~30.035.
        elev[720:769, 40:45] = valley_hill_m
    (tmp_path / "N36E030.hgt.zip").write_bytes(
        _create_synthetic_srtm3_zip("N36E030", elev)
    )
    return SRTMManager(srtm_directory=tmp_path, cache_size=4, data_store=store)


def _make_three_component_network() -> SpatialNetwork:
    """Build three disconnected road components around the synthetic mountain ridge.

    - West component (root R_west): W_ridge (north, near ridge) and W_valley (south)
    - South relay component: S_west -- S_east in the flat valley
    - East component (terminal T_east): E_ridge -- T_east

    Without terrain filtering, the direct bridge W_ridge <-> E_ridge (~5.4 km)
    is cheaper than routing south around the ridge via W_valley <-> S_west
    (~2.7 km) and S_east <-> E_ridge (~8.9 km).
    """
    nodes = pd.DataFrame(
        {
            "x": [30.01, 30.02, 30.02, 30.05, 30.08, 30.08, 30.10],
            "y": [36.50, 36.50, 36.38, 36.38, 36.42, 36.50, 36.50],
        },
        index=[
            "R_west",
            "W_ridge",
            "W_valley",
            "S_west",
            "S_east",
            "E_ridge",
            "T_east",
        ],
    )
    edges = pd.DataFrame(
        {
            "u": ["R_west", "W_ridge", "S_west", "E_ridge"],
            "v": ["W_ridge", "W_valley", "S_east", "T_east"],
            "length": [1000.0, 15000.0, 2000.0, 1000.0],
        }
    )
    return SpatialNetwork(nodes, edges, directed=False)


def _make_microwave_radio() -> RadioConfig:
    return RadioConfig(
        frequency_mhz=5800.0,
        tx_power_dbm=20.0,
        tx_gain_dbi=24.0,
        rx_gain_dbi=24.0,
        tx_loss_db=1.5,
        rx_loss_db=1.5,
        rx_sensitivity_dbm=-82.0,
        polarization="V",
    )


def _bridge_node_pairs(plan) -> set[frozenset[str]]:
    bridges = plan.edges[plan.edges["kind"] == "bridge"]
    return {frozenset((row.u, row.v)) for row in bridges.itertuples(index=False)}


def test_connection_planner_with_los_bridge_filter_routes_around_mountain_ridge(
    tmp_path,
):
    network = _make_three_component_network()
    manager = _make_ridge_terrain_manager(tmp_path)
    los = LOSAnalyzer.from_manager(manager)

    # Unfiltered baseline picks the shortest direct ridge-crossing hop.
    unfiltered = ConnectionPlanner(
        network,
        ["T_east"],
        roots=["R_west"],
        bridge_cost=1.0,
        bridge_max_distance=12000.0,
    ).plan()
    assert unfiltered.terminals.loc["T_east", "status"] == "connected"
    assert _bridge_node_pairs(unfiltered) == {frozenset(("W_ridge", "E_ridge"))}
    assert unfiltered.metadata["bridges"] == {"candidates": 3, "offered": 3, "used": 1}

    # With LOSAnalyzer.as_bridge_filter, the ridge hop is rejected and the plan
    # connects T_east through the clear southern valley hops instead.
    filtered = ConnectionPlanner(
        network,
        ["T_east"],
        roots=["R_west"],
        bridge_cost=1.0,
        bridge_max_distance=12000.0,
        bridge_filter=los.as_bridge_filter(
            tx_height_m=20.0,
            rx_height_m=20.0,
            frequency_mhz=5800.0,
            require_worst_case=True,
            num_points=60,
        ),
    ).plan()
    assert filtered.terminals.loc["T_east", "status"] == "connected"
    assert bool(filtered.terminals.loc["T_east", "bridged"]) is True
    assert _bridge_node_pairs(filtered) == {
        frozenset(("W_valley", "S_west")),
        frozenset(("S_east", "E_ridge")),
    }
    assert filtered.metadata["bridges"] == {"candidates": 3, "offered": 2, "used": 2}
    assert filtered.cost > unfiltered.cost


def test_connection_planner_with_link_budget_bridge_filter_routes_around_mountain_ridge(
    tmp_path,
):
    network = _make_three_component_network()
    manager = _make_ridge_terrain_manager(tmp_path)
    analyzer = LinkBudgetAnalyzer.from_manager(
        manager,
        include_gas=False,
        include_rain=False,
        geoclimatic_factor=1e-4,
    )
    radio = _make_microwave_radio()

    plan = ConnectionPlanner(
        network,
        ["T_east"],
        roots=["R_west"],
        bridge_cost=1.0,
        bridge_max_distance=12000.0,
        bridge_filter=analyzer.as_bridge_filter(
            radio=radio,
            tx_height_m=20.0,
            rx_height_m=20.0,
            allow_marginal=False,
            num_points=60,
        ),
    ).plan()

    assert plan.terminals.loc["T_east", "status"] == "connected"
    assert bool(plan.terminals.loc["T_east", "bridged"]) is True
    assert _bridge_node_pairs(plan) == {
        frozenset(("W_valley", "S_west")),
        frozenset(("S_east", "E_ridge")),
    }
    assert plan.metadata["bridges"] == {"candidates": 3, "offered": 2, "used": 2}
    # Shared SRTM tile cache loaded once and reused across all three candidate bridges.
    assert manager.get_cache_info().misses == 1


def test_connection_planner_with_link_budget_filter_respects_allow_marginal(tmp_path):
    network = _make_three_component_network()
    # Add a 15 m hill (115 m) across W_valley <-> S_west so 15 m masts graze
    # Fresnel clearance -> "marginal" (positive fade margin, failed clearance).
    manager = _make_ridge_terrain_manager(tmp_path, valley_hill_m=115)
    analyzer = LinkBudgetAnalyzer.from_manager(
        manager,
        include_gas=False,
        include_rain=False,
        geoclimatic_factor=1e-4,
    )
    radio = _make_microwave_radio()

    strict_plan = ConnectionPlanner(
        network,
        ["T_east"],
        roots=["R_west"],
        bridge_cost=1.0,
        bridge_max_distance=12000.0,
        bridge_filter=analyzer.as_bridge_filter(
            radio=radio,
            tx_height_m=15.0,
            rx_height_m=15.0,
            allow_marginal=False,
            num_points=60,
        ),
    ).plan()
    assert strict_plan.terminals.loc["T_east", "status"] == "unreachable"
    assert strict_plan.metadata["bridges"] == {"candidates": 3, "offered": 1, "used": 0}

    permissive_plan = ConnectionPlanner(
        network,
        ["T_east"],
        roots=["R_west"],
        bridge_cost=1.0,
        bridge_max_distance=12000.0,
        bridge_filter=analyzer.as_bridge_filter(
            radio=radio,
            tx_height_m=15.0,
            rx_height_m=15.0,
            allow_marginal=True,
            num_points=60,
        ),
    ).plan()
    assert permissive_plan.terminals.loc["T_east", "status"] == "connected"
    assert _bridge_node_pairs(permissive_plan) == {
        frozenset(("W_valley", "S_west")),
        frozenset(("S_east", "E_ridge")),
    }
    assert permissive_plan.metadata["bridges"] == {
        "candidates": 3,
        "offered": 2,
        "used": 2,
    }
