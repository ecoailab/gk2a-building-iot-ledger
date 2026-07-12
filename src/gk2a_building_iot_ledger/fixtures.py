"""Deterministic synthetic fixtures for Tier B algorithm tests."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SyntheticSeries:
    """Synthetic load, satellite-like predictor, and calendar baseline arrays."""

    load: FloatArray
    satellite: FloatArray
    calendar: FloatArray


@dataclass(frozen=True, slots=True)
class GaussianTriplet:
    """Synthetic Gaussian variables for Tier B CMI validation."""

    x: FloatArray
    y: FloatArray
    z: FloatArray


def synthetic_series(*, length: int, seed: int) -> SyntheticSeries:
    """Return deterministic autocorrelated synthetic series with no empirical provenance."""
    rng = np.random.default_rng(seed)
    time = np.arange(length, dtype=np.float64)
    daily = np.sin(2.0 * math.pi * time / 24.0)
    slower = np.cos(2.0 * math.pi * time / 12.0)
    noise = rng.normal(0.0, 0.08, size=length)
    satellite = 0.7 * daily + 0.2 * slower + rng.normal(0.0, 0.05, size=length)
    load = 0.5 * daily + 0.1 * satellite + noise
    calendar = daily
    return SyntheticSeries(
        load=np.asarray(load, dtype=np.float64),
        satellite=np.asarray(satellite, dtype=np.float64),
        calendar=np.asarray(calendar, dtype=np.float64),
    )


def ar1_series(*, length: int, seed: int, rho: float) -> FloatArray:
    """Return a deterministic stationary AR(1)-like synthetic series."""
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0.0, math.sqrt(1.0 - rho * rho), size=length)
    values = np.empty(length, dtype=np.float64)
    values[0] = innovations[0]
    for index in range(1, length):
        values[index] = rho * values[index - 1] + innovations[index]
    return np.asarray(values, dtype=np.float64)


def coupled_series(*, length: int, seed: int, effect: float) -> SyntheticSeries:
    """Return deterministic coupled load/satellite synthetic data with calendar confounding."""
    rng = np.random.default_rng(seed)
    time = np.arange(length, dtype=np.float64)
    calendar = np.sin(2.0 * math.pi * time / 24.0)
    satellite = 0.65 * calendar + rng.normal(0.0, 0.35, size=length)
    autocorrelated_noise = ar1_series(length=length, seed=seed + 1, rho=0.55) * 0.25
    load = 0.55 * calendar + effect * satellite + autocorrelated_noise
    return SyntheticSeries(
        load=np.asarray(load, dtype=np.float64),
        satellite=np.asarray(satellite, dtype=np.float64),
        calendar=np.asarray(calendar, dtype=np.float64),
    )


def gaussian_triplet(*, length: int, seed: int, coupling: float) -> GaussianTriplet:
    """Return Gaussian X,Y,Z where X and Y remain coupled after conditioning on Z."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=length)
    shared = rng.normal(0.0, 1.0, size=length)
    x = 0.8 * z + coupling * shared + rng.normal(0.0, 0.65, size=length)
    y = -0.4 * z + coupling * shared + rng.normal(0.0, 0.65, size=length)
    return GaussianTriplet(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
    )
