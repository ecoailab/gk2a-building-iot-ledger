"""Tier A effective-sample-size and partial-F power arithmetic."""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import f, ncf

from gk2a_building_iot_ledger.exceptions import NumericBoundaryError


@dataclass(frozen=True, slots=True)
class MdeConfig:
    """Partial-F design constants under the manuscript convention."""

    base_predictors: int
    added_predictors: int
    alpha: float
    target_power: float


DEFAULT_MDE_CONFIG = MdeConfig(base_predictors=5, added_predictors=1, alpha=0.05, target_power=0.80)
MDE_UPPER_BOUND = 0.5
REQUIRED_NEFF_UPPER_BOUND = 10_000.0


def effective_sample_size(nominal_count: int, lag1_autocorrelation: float) -> float:
    """Return AR(1) effective sample size n * (1-rho) / (1+rho)."""
    if nominal_count <= 0:
        raise NumericBoundaryError("nominal_count", "> 0", float(nominal_count))
    if not -1.0 < lag1_autocorrelation < 1.0:
        raise NumericBoundaryError("lag1_autocorrelation", "(-1, 1)", lag1_autocorrelation)
    return nominal_count * (1.0 - lag1_autocorrelation) / (1.0 + lag1_autocorrelation)


def denominator_degrees_of_freedom(n_eff: float, config: MdeConfig) -> float:
    """Return denominator degrees of freedom for one-block partial-F arithmetic."""
    return max(1.0, n_eff - config.base_predictors - config.added_predictors - 1.0)


def partial_f_power(
    *,
    n_eff: float,
    delta_r2: float,
    config: MdeConfig = DEFAULT_MDE_CONFIG,
) -> float:
    """Return noncentral-F power using lambda=f2*df2 as in the manuscript ledger."""
    if n_eff <= 0.0:
        raise NumericBoundaryError("n_eff", "> 0", n_eff)
    if not 0.0 < delta_r2 < 1.0:
        raise NumericBoundaryError("delta_r2", "0 < delta_r2 < 1", delta_r2)
    df1 = float(config.added_predictors)
    df2 = denominator_degrees_of_freedom(n_eff, config)
    f2_effect = delta_r2 / (1.0 - delta_r2)
    noncentrality = f2_effect * df2
    critical_value = f.ppf(1.0 - config.alpha, df1, df2)
    return float(1.0 - ncf.cdf(critical_value, df1, df2, noncentrality))


def mde_delta_r2(n_eff: float, config: MdeConfig = DEFAULT_MDE_CONFIG) -> float:
    """Solve minimum detectable incremental R² for target power by bisection."""
    if partial_f_power(n_eff=n_eff, delta_r2=MDE_UPPER_BOUND, config=config) < config.target_power:
        raise NumericBoundaryError(
            "mde_delta_r2 bracket",
            "upper bound reaches target power",
            n_eff,
        )
    low = 0.0
    high = MDE_UPPER_BOUND
    for _ in range(80):
        midpoint = (low + high) / 2.0
        if partial_f_power(n_eff=n_eff, delta_r2=midpoint, config=config) < config.target_power:
            low = midpoint
        else:
            high = midpoint
    return high


def required_effective_sample_size(
    delta_r2: float,
    config: MdeConfig = DEFAULT_MDE_CONFIG,
) -> float:
    """Solve effective sample size required to detect a target incremental R²."""
    low = float(config.base_predictors + config.added_predictors + 2)
    high = REQUIRED_NEFF_UPPER_BOUND
    if partial_f_power(n_eff=high, delta_r2=delta_r2, config=config) < config.target_power:
        raise NumericBoundaryError(
            "required n_eff bracket",
            "upper bound reaches target power",
            delta_r2,
        )
    for _ in range(80):
        midpoint = (low + high) / 2.0
        if partial_f_power(n_eff=midpoint, delta_r2=delta_r2, config=config) < config.target_power:
            low = midpoint
        else:
            high = midpoint
    return high
