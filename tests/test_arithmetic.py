from __future__ import annotations

from gk2a_building_iot_ledger.power import (
    MdeConfig,
    effective_sample_size,
    mde_delta_r2,
    partial_f_power,
    required_effective_sample_size,
)


def test_effective_sample_size_when_shindo_nominal_and_rho() -> None:
    # Given: the manuscript Shindo nominal timestamp count and lag-1 autocorrelation.
    nominal_count = 2_007
    lag1_autocorrelation = 0.88

    # When: the AR(1) effective sample size approximation is applied.
    result = effective_sample_size(nominal_count, lag1_autocorrelation)

    # Then: the Tier A golden value is reproduced.
    assert result == 128.10638297872342


def test_mde_table_when_manuscript_power_convention() -> None:
    # Given: manuscript partial-F convention and target 80% power.
    config = MdeConfig(base_predictors=5, added_predictors=1, alpha=0.05, target_power=0.80)

    # When: MDE is computed over the manuscript effective sample-size grid.
    result = [mde_delta_r2(value, config) for value in [128.1, 133.0, 250.0, 500.0, 1000.0, 2000.0]]

    # Then: rounded values match the manuscript arithmetic ledger.
    assert [round(value, 4) for value in result] == [0.0618, 0.0595, 0.0315, 0.0157, 0.0079, 0.0039]


def test_required_neff_table_when_manuscript_power_convention() -> None:
    # Given: target incremental R2 values.
    config = MdeConfig(base_predictors=5, added_predictors=1, alpha=0.05, target_power=0.80)

    # When: required effective sample size is solved by bisection.
    result = [
        required_effective_sample_size(value, config)
        for value in [0.01, 0.02, 0.03, 0.05, 0.06]
    ]

    # Then: rounded values match the Tier A golden values.
    assert [round(value, 1) for value in result] == [786.0, 393.5, 262.7, 158.0, 131.9]


def test_power_when_observed_and_large_effects_at_neff_133() -> None:
    # Given: the manuscript convention lambda=f2*df2.
    config = MdeConfig(base_predictors=5, added_predictors=1, alpha=0.05, target_power=0.80)

    # When: power is computed at the observed naive increment and the large-effect MDE scale.
    observed_power = partial_f_power(n_eff=133.0, delta_r2=0.01, config=config)
    large_power = partial_f_power(n_eff=133.0, delta_r2=0.06, config=config)

    # Then: values match the manuscript arithmetic ledger.
    assert round(observed_power, 3) == 0.201
    assert round(large_power, 3) == 0.804
