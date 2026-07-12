"""Moving-block bootstrap algorithms for deterministic synthetic validation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gk2a_building_iot_ledger.exceptions import NumericBoundaryError

FloatArray = NDArray[np.float64]
Statistic = Callable[[FloatArray], np.float64 | float]


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Bootstrap statistic draws and percentile confidence interval."""

    observed: float
    draws: FloatArray
    lower: float
    upper: float

    @property
    def width(self) -> float:
        """Return CI width."""
        return self.upper - self.lower


def moving_block_bootstrap(
    series: FloatArray,
    *,
    statistic: Statistic,
    block_length: int,
    draws: int,
    seed: int,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Return moving-block bootstrap statistic draws and percentile CI."""
    if block_length <= 0:
        raise NumericBoundaryError("block_length", "> 0", float(block_length))
    if draws <= 0:
        raise NumericBoundaryError("draws", "> 0", float(draws))
    if not 0.0 < confidence < 1.0:
        raise NumericBoundaryError("confidence", "0 < confidence < 1", confidence)
    if block_length > int(series.size):
        raise NumericBoundaryError("block_length", "<= series length", float(block_length))
    rng = np.random.default_rng(seed)
    start_count = int(series.size) - block_length + 1
    blocks_per_draw = math.ceil(float(series.size) / float(block_length))
    values = np.empty(draws, dtype=np.float64)
    for draw_index in range(draws):
        starts = rng.integers(0, start_count, size=blocks_per_draw)
        pieces = [series[int(start) : int(start) + block_length] for start in starts]
        sampled = np.concatenate(pieces)[: int(series.size)]
        values[draw_index] = float(statistic(np.asarray(sampled, dtype=np.float64)))
    alpha = (1.0 - confidence) / 2.0
    return BootstrapResult(
        observed=float(statistic(series)),
        draws=values,
        lower=float(np.quantile(values, alpha)),
        upper=float(np.quantile(values, 1.0 - alpha)),
    )


def moving_block_bootstrap_mean(
    series: FloatArray,
    *,
    block_length: int,
    draws: int,
    seed: int,
) -> FloatArray:
    """Return moving-block bootstrap means for backward compatibility."""
    return moving_block_bootstrap(
        series,
        statistic=np.mean,
        block_length=block_length,
        draws=draws,
        seed=seed,
    ).draws
