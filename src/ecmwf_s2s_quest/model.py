"""Core causal feature extraction, calibrated quintile projection, and exact ECMWF RPSS evaluation."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def compute_rps_grid(
    fc_probs: np.ndarray,
    obs_vals: np.ndarray,
    q_bounds: np.ndarray,
) -> np.ndarray:
    """Compute per-cell Ranked Probability Score matching ECMWF AI Weather Quest rules.

    Parameters
    ----------
    fc_probs:
        Forecast quintile probabilities of shape ``(5, H, W)``.
    obs_vals:
        Observed weekly mean/sum field of shape ``(H, W)``.
    q_bounds:
        Four 20-year quintile thresholds ``(0.2, 0.4, 0.6, 0.8)`` of shape ``(4, H, W)``.

    Returns
    -------
    np.ndarray
        Per-cell RPS of shape ``(H, W)``, with ``NaN`` masked where all four quintile
        bounds are identical (dry desert cells for precipitation) or observations are non-finite.
    """
    obs_probs = np.zeros_like(fc_probs, dtype=np.float64)
    obs_probs[0] = (obs_vals < q_bounds[0]).astype(np.float64)
    obs_probs[1] = ((obs_vals >= q_bounds[0]) & (obs_vals < q_bounds[1])).astype(np.float64)
    obs_probs[2] = ((obs_vals >= q_bounds[1]) & (obs_vals < q_bounds[2])).astype(np.float64)
    obs_probs[3] = ((obs_vals >= q_bounds[2]) & (obs_vals < q_bounds[3])).astype(np.float64)
    obs_probs[4] = (obs_vals >= q_bounds[3]).astype(np.float64)

    fc_cum = np.cumsum(fc_probs, axis=0)
    obs_cum = np.cumsum(obs_probs, axis=0)
    rps = np.sum((fc_cum - obs_cum) ** 2, axis=0)

    all_eq = (np.min(q_bounds, axis=0) == np.max(q_bounds, axis=0)) | ~np.isfinite(obs_vals)
    rps[all_eq] = np.nan
    return rps


def weighted_rpss(
    fc_rps: np.ndarray,
    clim_rps: np.ndarray,
    variable: str,
    land_sea_mask: np.ndarray,
    lats: np.ndarray,
) -> float:
    """Compute cosine-latitude area-weighted RPSS with ECMWF's land-sea mask for tas and pr."""
    w1d = np.cos(np.deg2rad(lats))[:, None]
    w2d = np.broadcast_to(w1d, fc_rps.shape)
    mask = np.isfinite(fc_rps) & np.isfinite(clim_rps)
    if variable in ("tas", "pr"):
        mask &= land_sea_mask >= 0.5
    w_valid = w2d[mask]
    w_norm = w_valid / np.mean(w_valid)
    mean_fc = float(np.mean(fc_rps[mask] * w_norm))
    mean_cl = float(np.mean(clim_rps[mask] * w_norm))
    return 1.0 - (mean_fc / mean_cl)


def gaussian_quintile_probs(
    mu_shift: np.ndarray,
    sigma_scale: np.ndarray,
    q_z: np.ndarray,
) -> np.ndarray:
    """Map standardized shift and spread onto exact monotonic 5-quintile probabilities.

    Guarantees every probability lies in ``[0, 1]`` and sums to ``1.0`` across axis 0.
    """
    z = (q_z - mu_shift[None, :, :]) / np.maximum(sigma_scale[None, :, :], 0.25)
    cdf = np.maximum.accumulate(ndtr(z), axis=0)
    probs = np.empty((5,) + mu_shift.shape, dtype=np.float64)
    probs[0] = cdf[0]
    probs[1] = cdf[1] - cdf[0]
    probs[2] = cdf[2] - cdf[1]
    probs[3] = cdf[3] - cdf[2]
    probs[4] = 1.0 - cdf[3]
    probs = np.clip(probs, 0.0, 1.0)
    probs /= np.sum(probs, axis=0, keepdims=True)
    return probs


def extract_teleconnection_indices(
    tas_anom_z: np.ndarray,
    mslp_anom_z: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> np.ndarray:
    """Extract five area-weighted planetary sub-seasonal teleconnection indices.

    1. Nino 3.4 2mT anomaly proxy (5S to 5N, 190E to 240E)
    2. Tropical Indian Ocean west-minus-east dipole proxy
    3. North Atlantic Oscillation (Azores minus Iceland MSLP dipole)
    4. Arctic Oscillation (mid-latitude minus polar cap MSLP)
    5. Global area-weighted 2mT anomaly (60S to 75N)
    """
    lat2d = lats[:, None]
    lon2d = lons[None, :]
    cosw = np.cos(np.deg2rad(lat2d))

    def box_mean(field: np.ndarray, lat_lo: float, lat_hi: float, lon_lo: float, lon_hi: float) -> float:
        m = (lat2d >= lat_lo) & (lat2d <= lat_hi) & (lon2d >= lon_lo) & (lon2d <= lon_hi)
        w = np.broadcast_to(cosw, field.shape)[m]
        return float(np.sum(field[m] * w) / np.sum(w))

    nino34 = box_mean(tas_anom_z, -5.0, 5.0, 190.0, 240.0)
    iod = box_mean(tas_anom_z, -10.0, 10.0, 50.0, 90.0) - box_mean(tas_anom_z, -10.0, 10.0, 90.0, 120.0)
    nao = box_mean(mslp_anom_z, 30.0, 45.0, 320.0, 355.0) - box_mean(mslp_anom_z, 55.0, 70.0, 320.0, 355.0)
    ao = box_mean(mslp_anom_z, 35.0, 55.0, 0.0, 360.0) - box_mean(mslp_anom_z, 65.0, 90.0, 0.0, 360.0)
    gmean = box_mean(tas_anom_z, -60.0, 75.0, 0.0, 360.0)
    return np.array([nino34, iod, nao, ao, gmean], dtype=np.float64)


def check_simplex_invariants(probs: np.ndarray, tol: float = 1e-6) -> None:
    """Assert strict probability-simplex invariants expected by ECMWF AI Weather Quest."""
    if probs.ndim != 3 or probs.shape[0] != 5:
        raise ValueError(f"Expected (5, H, W) probabilities, got {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite forecast probabilities detected")
    if float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
        raise ValueError(f"Probabilities out of [0, 1]: [{probs.min()}, {probs.max()}]")
    max_err = float(np.max(np.abs(np.sum(probs, axis=0) - 1.0)))
    if max_err > tol:
        raise ValueError(f"Quintile probabilities deviate from 1.0 by {max_err:.3e}")
