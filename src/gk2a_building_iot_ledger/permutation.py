"""IID and circular-shift permutation tests for Tier B synthetic validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gk2a_building_iot_ledger.exceptions import NumericBoundaryError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Statistic = Callable[[FloatArray, FloatArray], float]
MIN_SHIFT_LENGTH = 2


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """Observed statistic, null distribution, and finite-sample permutation p-value."""

    observed: float
    null: FloatArray
    p_value: float


@dataclass(frozen=True, slots=True)
class CircularShiftResult:
    """Circular-shift result with sampled nonzero shift offsets."""

    observed: float
    null: FloatArray
    p_value: float
    shifted_series: str
    shifts: IntArray


def _finite_sample_p_value(observed: float, null: FloatArray) -> float:
    exceedances = int(np.sum(null >= observed))
    return (1.0 + exceedances) / (float(null.size) + 1.0)


def iid_permutation_test(
    load: FloatArray,
    satellite: FloatArray,
    *,
    statistic: Statistic,
    draws: int,
    seed: int,
) -> PermutationResult:
    """Shuffle the satellite series IID; the load series is kept fixed."""
    if draws <= 0:
        raise NumericBoundaryError("draws", "> 0", float(draws))
    rng = np.random.default_rng(seed)
    observed = statistic(load, satellite)
    values = np.empty(draws, dtype=np.float64)
    for draw_index in range(draws):
        permuted = rng.permutation(satellite)
        values[draw_index] = statistic(load, np.asarray(permuted, dtype=np.float64))
    return PermutationResult(observed, values, _finite_sample_p_value(observed, values))


def circular_shift_test(
    load: FloatArray,
    satellite: FloatArray,
    *,
    statistic: Statistic,
    draws: int,
    seed: int,
) -> CircularShiftResult:
    """Circularly shift the satellite series by sampled nonzero shifts from 1..n-1."""
    if draws <= 0:
        raise NumericBoundaryError("draws", "> 0", float(draws))
    if satellite.size < MIN_SHIFT_LENGTH:
        raise NumericBoundaryError("satellite length", ">= 2", float(satellite.size))
    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, int(satellite.size), size=draws, dtype=np.int64)
    observed = statistic(load, satellite)
    values = np.empty(draws, dtype=np.float64)
    for shift_index, shift in enumerate(shifts):
        shifted = np.roll(satellite, int(shift))
        values[shift_index] = statistic(load, np.asarray(shifted, dtype=np.float64))
    return CircularShiftResult(
        observed,
        values,
        _finite_sample_p_value(observed, values),
        "satellite",
        shifts,
    )


def iid_permutation_null(
    load: FloatArray,
    satellite: FloatArray,
    *,
    statistic: Statistic,
    draws: int,
    seed: int,
) -> FloatArray:
    """Return IID permutation-null statistic draws for backward compatibility."""
    return iid_permutation_test(load, satellite, statistic=statistic, draws=draws, seed=seed).null


def circular_shift_null(
    load: FloatArray,
    satellite: FloatArray,
    *,
    statistic: Statistic,
    shifts: tuple[int, ...] | list[int],
) -> FloatArray:
    """Return circular-shift null draws for explicit caller-provided nonzero shifts."""
    n = int(satellite.size)
    invalid = [shift for shift in shifts if not 0 < shift < n]
    if invalid:
        raise NumericBoundaryError(
            "shifts",
            "each shift satisfies 0 < shift < n",
            float(invalid[0]),
        )
    values = np.empty(len(shifts), dtype=np.float64)
    for shift_index, shift in enumerate(shifts):
        shifted = np.roll(satellite, shift)
        values[shift_index] = statistic(load, np.asarray(shifted, dtype=np.float64))
    return values
