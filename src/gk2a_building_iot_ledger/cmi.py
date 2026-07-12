"""Tier B reference conditional mutual-information estimators."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from gk2a_building_iot_ledger.exceptions import NumericBoundaryError
from gk2a_building_iot_ledger.validation import pearson_correlation

FloatArray = NDArray[np.float64]
MIN_GAUSSIAN_CMI_LENGTH = 4


def _residualize(target: FloatArray, covariate: FloatArray) -> FloatArray:
    covariate_centered = covariate - np.mean(covariate)
    target_centered = target - np.mean(target)
    denominator = float(np.dot(covariate_centered, covariate_centered))
    if denominator <= 0.0:
        return np.asarray(target_centered, dtype=np.float64)
    slope = float(np.dot(target_centered, covariate_centered) / denominator)
    return np.asarray(target_centered - slope * covariate_centered, dtype=np.float64)


def gaussian_conditional_mutual_information(x: FloatArray, y: FloatArray, z: FloatArray) -> float:
    """Estimate Gaussian CMI I(X;Y|Z) from one-dimensional residual correlation.

    This is Tier B reference code validated on deterministic synthetic Gaussian triplets;
    it is not used to reproduce empirical GK-2A/building-IoT manuscript values.
    """
    if x.size != y.size or x.size != z.size:
        raise NumericBoundaryError("array sizes", "equal lengths", float(x.size))
    if x.size < MIN_GAUSSIAN_CMI_LENGTH:
        raise NumericBoundaryError("length", ">= 4", float(x.size))
    residual_x = _residualize(x, z)
    residual_y = _residualize(y, z)
    rho = max(-0.999999, min(0.999999, pearson_correlation(residual_x, residual_y)))
    return -0.5 * math.log1p(-(rho * rho))
