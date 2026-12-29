# ecmwf-s2s-quest

<p>
  <a href="https://github.com/zuhalsicim/ecmwf-s2s-quest/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/ecmwf-s2s-quest/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/zuhalsicim/ecmwf-s2s-quest"><img src="https://codecov.io/gh/zuhalsicim/ecmwf-s2s-quest/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/ecmwf-s2s-quest"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Strictly causal, leave-one-year-out cross-validated sub-seasonal quintile forecast baseline for the [ECMWF AI Weather Quest](https://aiweatherquest.ecmwf.int/) (DJF 2026/2027 cycle, team `karadavut`, model `zks2sbaseline`).

## Design

Sub-seasonal forecasting at Weeks 3 and 4 (Days 19 to 25 and Days 26 to 32) sits past deterministic weather predictability. Naive regression overfits quickly and scores worse than uniform quintile climatology (`0.2` per bin) under the Ranked Probability Skill Score (RPSS).

This baseline stays strictly causal and avoids post-initialization leakage:

- **Causal inputs (`<= 2026-12-20`, four days before the `2026-12-24 00Z` cutoff):** exponentially weighted trailing three-week ERA5/observation anomalies (weeks starting `2026-11-30`, `2026-12-07`, `2026-12-14`), five low-dimensional planetary teleconnection indices (Nino 3.4, tropical Indian Ocean dipole, NAO, AO, global 2mT anomaly), and linear secular trend against the 20-year rolling baseline.
- **Calibrated quintile projection:** ridge-regularized standardized shift projected onto ECMWF's official 20-year quintile boundaries via monotonic Gaussian cumulative probabilities blended toward climatology (`0.2`), with dry desert precipitation cells (`min == max` across all four bounds) masked identically to `AI_WQ_package.forecast_evaluation`.
- **Verification gates:** every submitted NetCDF array passes `AI_WQ_package.check_fc_submission.all_checks`, strict `[0, 1]` bounds, exact simplex sum (`max |sum(p) - 1| < 1e-6`), and unit-consistency checks across training, observation, and climatology files.

## 21-Year Leave-One-Year-Out Cross-Validation (2005 to 2025)

![21-Winter LOYO RPSS and Live Quintile Calibration](docs/loyo_rpss_summary.svg)

Evaluated with ECMWF's exact area-weighted RPSS (`cos(lat)` weighting, `land_sea_mask >= 0.5` for `tas` and `pr`, global for `mslp`, exact 20-year fold-local quintile thresholds):

| Variable | Lead Period | Target Week | LOYO Pooled RPSS | Positive Winters | Selected Predictors |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `tas` | Period 1 (Days 19 to 25) | `2027-01-11` | `+0.03500` | `17 / 21` | trend + persistence + teleconnections (`lam=40`, `blend=0.90`) |
| `tas` | Period 2 (Days 26 to 32) | `2027-01-18` | `+0.02954` | `19 / 21` | persistence + teleconnections (`lam=60`, `blend=0.85`) |
| `mslp` | Period 1 (Days 19 to 25) | `2027-01-11` | `+0.01993` | `15 / 21` | trend + persistence (`lam=30`, `blend=0.90`) |
| `mslp` | Period 2 (Days 26 to 32) | `2027-01-18` | `+0.04433` | `16 / 21` | trend + persistence + teleconnections (`lam=40`, `blend=0.90`) |
| `pr` | Period 1 (Days 19 to 25) | `2027-01-11` | `+0.01665` | `21 / 21` | persistence + teleconnections (`lam=150`, `blend=0.60`) |
| `pr` | Period 2 (Days 26 to 32) | `2027-01-18` | `+0.01904` | `21 / 21` | persistence + teleconnections (`lam=150`, `blend=0.60`) |

## Live Submissions (`fc_start_date = 20261224`)

All six official NetCDF files were uploaded to ECMWF ECBox and confirmed via `AI_WQ_check_submission` on 27 December 2026 (within the `20261224` competition window):

- `tas_20261224_p1_karadavut_zks2sbaseline.nc`
- `tas_20261224_p2_karadavut_zks2sbaseline.nc`
- `mslp_20261224_p1_karadavut_zks2sbaseline.nc`
- `mslp_20261224_p2_karadavut_zks2sbaseline.nc`
- `pr_20261224_p1_karadavut_zks2sbaseline.nc`
- `pr_20261224_p2_karadavut_zks2sbaseline.nc`

## Scope and Limits

- This is a clean statistical-physical baseline (`zks2sbaseline`), not a global neural weather emulator. Skill comes from low-frequency persistence, planetary teleconnections, and warming drift against the trailing 20-year climatology.
- Hyperparameters are selected on the 21-winter LOYO grid rather than a separate outer nested split, so live out-of-sample RPSS on DJF 2026/2027 will only be known once ECMWF scores January 2027 observations.
- Competition credentials are read exclusively from the `ECMWF_AIWQ_PASSWORD` environment variable and are never stored in this repository.

## Running Locally

```bash
pip install -e ".[dev]"
pytest -v
```
