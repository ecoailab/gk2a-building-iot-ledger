# Provenance tiers

This repository separates values by provenance tier.

## Tier A: exact arithmetic

Tier A values are recomputed from explicit formulas and scalar manuscript inputs:

- `n_eff = n * (1 - rho) / (1 + rho)` with `n=2007`, `rho=0.88`.
- Partial-F power/MDE using base predictors `p=5`, one added predictor `q=1`, `alpha=0.05`, target power `0.80`, and manuscript convention `lambda = f2 * df2`.

Golden values are tested in `tests/test_arithmetic.py` and checked by `gk2a-verify-arithmetic`.

## Tier B: deterministic synthetic algorithms

Tier B code implements validation algorithms on deterministic synthetic fixtures only:

- Gaussian conditional mutual information, validated only on deterministic synthetic Gaussian triplets.
- IID permutation tests that keep load fixed, shuffle the satellite series, and compute `(1 + exceedances) / (B + 1)`.
- Circular-shift tests that keep load fixed, shift the satellite series, exclude zero shift, sample shifts deterministically from `1..n-1`, and compute `(1 + exceedances) / (B + 1)`.
- Blocked time-series folds with configurable purge/embargo plus a deterministic nearest-time leakage demonstration.
- Moving-block bootstrap for a typed statistic callable, returning percentile confidence intervals.
- AR(1), coupled load/satellite/calendar, and Gaussian-triplet deterministic fixtures.

These tests validate algorithm behavior and determinism. They are not evidence about GK-2A/IoT empirical performance and do not reproduce manuscript MI/CV values.

## Tier C: manuscript-reported empirical constants

Tier C values are stored as labelled constants only to regenerate the validation-pitfall figure:

- Shindo `sat_lst_k`: conditional MI `0.0977`, iid p `0.001`, block-null p95 `0.1200`, block p `0.204`.
- Shindo `sat_ir087`: conditional MI `0.0443`, iid p `0.007`, block-null p95 `0.0671`, block p `0.328`.
- Dongtan `sat_ir087`: conditional MI `0.0586`, iid p `0.001`, block-null p95 `0.0669`, block p `0.117`.

The raw data, original pipeline, and original metric JSON files were not available locally. Tier C constants must not be used to claim empirical reproduction.
