import numpy as np
import pytest

from ecmwf_s2s_quest.model import (
    check_simplex_invariants,
    compute_rps_grid,
    extract_teleconnection_indices,
    gaussian_quintile_probs,
    weighted_rpss,
)


def test_gaussian_quintile_probs_standard_normal_gives_uniform() -> None:
    q_z = np.broadcast_to(
        np.array([-0.84162123, -0.2533471, 0.2533471, 0.84162123])[:, None, None],
        (4, 10, 12),
    )
    probs = gaussian_quintile_probs(np.zeros((10, 12)), np.ones((10, 12)), q_z)
    check_simplex_invariants(probs, tol=1e-12)
    assert np.allclose(probs, 0.2, atol=1e-6)


def test_gaussian_quintile_probs_handles_degenerate_desert_thresholds() -> None:
    q_z = np.zeros((4, 6, 8))
    probs = gaussian_quintile_probs(np.full((6, 8), 1.5), np.ones((6, 8)), q_z)
    check_simplex_invariants(probs, tol=1e-12)


def test_rps_and_rpss_climatology_identity_and_desert_mask() -> None:
    rng = np.random.default_rng(7)
    H, W = 11, 20
    lats = np.linspace(90.0, -90.0, H)
    lsm = np.ones((H, W))
    q_bounds = np.sort(rng.normal(size=(4, H, W)), axis=0)
    q_bounds[:, 0, 0] = 0.0  # desert cell (all bounds identical -> must be masked as NaN)
    obs = rng.normal(size=(H, W))

    clim = np.full((5, H, W), 0.2)
    clim_rps = compute_rps_grid(clim, obs, q_bounds)
    assert np.isnan(clim_rps[0, 0])
    assert np.all(np.isfinite(clim_rps[1:, :]))
    assert weighted_rpss(clim_rps, clim_rps, "pr", lsm, lats) == pytest.approx(0.0, abs=1e-12)

    # Perfect deterministic forecast must achieve RPSS == 1.0
    perfect = np.zeros((5, H, W))
    perfect[0] = (obs < q_bounds[0]).astype(float)
    perfect[1] = ((obs >= q_bounds[0]) & (obs < q_bounds[1])).astype(float)
    perfect[2] = ((obs >= q_bounds[1]) & (obs < q_bounds[2])).astype(float)
    perfect[3] = ((obs >= q_bounds[2]) & (obs < q_bounds[3])).astype(float)
    perfect[4] = (obs >= q_bounds[3]).astype(float)
    perf_rps = compute_rps_grid(perfect, obs, q_bounds)
    assert weighted_rpss(perf_rps, clim_rps, "tas", lsm, lats) == pytest.approx(1.0, abs=1e-12)


def test_teleconnection_indices_signs() -> None:
    lats = np.linspace(90.0, -90.0, 121)
    lons = np.linspace(0.0, 358.5, 240)
    tas = np.zeros((121, 240))
    mslp = np.zeros((121, 240))
    # Positive Nino 3.4 warming
    lat2d = lats[:, None]
    lon2d = lons[None, :]
    tas[(lat2d >= -5) & (lat2d <= 5) & (lon2d >= 190) & (lon2d <= 240)] = 2.0
    # Positive NAO (Azores high, Iceland low)
    mslp[(lat2d >= 30) & (lat2d <= 45) & (lon2d >= 320) & (lon2d <= 355)] = 1.5
    mslp[(lat2d >= 55) & (lat2d <= 70) & (lon2d >= 320) & (lon2d <= 355)] = -1.5
    idx = extract_teleconnection_indices(tas, mslp, lats, lons)
    assert idx[0] == pytest.approx(2.0, abs=1e-6)
    assert idx[2] == pytest.approx(3.0, abs=1e-6)


def test_simplex_invariants_rejects_bad_sum() -> None:
    bad = np.full((5, 4, 4), 0.25)
    with pytest.raises(ValueError, match="deviate from 1.0"):
        check_simplex_invariants(bad)
