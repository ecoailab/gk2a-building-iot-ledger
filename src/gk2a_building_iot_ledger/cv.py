"""Blocked time-series cross-validation helpers with purge/embargo support."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gk2a_building_iot_ledger.exceptions import NumericBoundaryError

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Fold:
    """Train/test indices for one blocked time-series fold."""

    train: IntArray
    test: IntArray


@dataclass(frozen=True, slots=True)
class LeakageDemoScores:
    """Observable blocked-CV leakage demonstration summary."""

    fold_r2: FloatArray

    @property
    def mean_r2(self) -> float:
        """Return mean fold R²."""
        return float(np.mean(self.fold_r2))


def blocked_time_series_folds(
    indices: IntArray,
    *,
    fold_count: int,
    embargo: int = 0,
) -> tuple[Fold, ...]:
    """Split ordered indices into contiguous test blocks and purged training indices."""
    if fold_count <= 0:
        raise NumericBoundaryError("fold_count", "> 0", float(fold_count))
    if embargo < 0:
        raise NumericBoundaryError("embargo", ">= 0", float(embargo))
    if fold_count > int(indices.size):
        raise NumericBoundaryError("fold_count", "<= number of indices", float(fold_count))
    boundaries = np.linspace(0, int(indices.size), fold_count + 1, dtype=np.int64)
    folds: list[Fold] = []
    for fold_index in range(fold_count):
        start = int(boundaries[fold_index])
        stop = int(boundaries[fold_index + 1])
        test = indices[start:stop]
        purge_start = max(0, start - embargo)
        purge_stop = min(int(indices.size), stop + embargo)
        mask = np.ones(int(indices.size), dtype=np.bool_)
        mask[purge_start:purge_stop] = False
        folds.append(
            Fold(
                train=np.asarray(indices[mask], dtype=np.int64),
                test=np.asarray(test, dtype=np.int64),
            ),
        )
    return tuple(folds)


def _nearest_neighbor_predict(
    train_x: IntArray,
    train_y: FloatArray,
    test_x: IntArray,
) -> FloatArray:
    predictions = np.empty(int(test_x.size), dtype=np.float64)
    for index, value in enumerate(test_x):
        distances = np.abs(train_x - value)
        predictions[index] = train_y[int(np.argmin(distances))]
    return predictions


def _r2_score(actual: FloatArray, predicted: FloatArray) -> float:
    residual = float(np.sum((actual - predicted) ** 2.0))
    centered = actual - np.mean(actual)
    total = float(np.sum(centered**2.0))
    if math.isclose(total, 0.0):
        return 0.0
    return 1.0 - residual / total


def leakage_demo_scores(series: FloatArray, *, fold_count: int, embargo: int) -> LeakageDemoScores:
    """Evaluate nearest-time interpolation to demonstrate temporal leakage on synthetic data."""
    indices = np.arange(int(series.size), dtype=np.int64)
    folds = blocked_time_series_folds(indices, fold_count=fold_count, embargo=embargo)
    values = np.empty(len(folds), dtype=np.float64)
    for fold_index, fold in enumerate(folds):
        predicted = _nearest_neighbor_predict(fold.train, series[fold.train], fold.test)
        values[fold_index] = _r2_score(series[fold.test], predicted)
    return LeakageDemoScores(values)
