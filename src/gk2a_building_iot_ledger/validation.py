"""Small deterministic statistics used by resampling algorithms."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def pearson_correlation(left: FloatArray, right: FloatArray) -> float:
    """Return Pearson correlation with zero for degenerate deterministic inputs."""
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def difference_in_correlation(load: FloatArray, satellite: FloatArray) -> float:
    """Return squared-correlation proxy used only for deterministic null tests."""
    correlation = pearson_correlation(load, satellite)
    return correlation * correlation
