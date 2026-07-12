from __future__ import annotations

import numpy as np
import pytest

from gk2a_building_iot_ledger.bootstrap import moving_block_bootstrap, moving_block_bootstrap_mean
from gk2a_building_iot_ledger.cmi import gaussian_conditional_mutual_information
from gk2a_building_iot_ledger.cv import blocked_time_series_folds, leakage_demo_scores
from gk2a_building_iot_ledger.exceptions import NumericBoundaryError
from gk2a_building_iot_ledger.fixtures import ar1_series, coupled_series, gaussian_triplet
from gk2a_building_iot_ledger.permutation import (
    circular_shift_null,
    circular_shift_test,
    iid_permutation_test,
)
from gk2a_building_iot_ledger.power import (
    effective_sample_size,
    mde_delta_r2,
    partial_f_power,
    required_effective_sample_size,
)
from gk2a_building_iot_ledger.validation import difference_in_correlation, pearson_correlation


def test_gaussian_cmi_when_triplet_has_conditional_coupling() -> None:
    triplet = gaussian_triplet(length=20_000, seed=101, coupling=0.60)

    result = gaussian_conditional_mutual_information(triplet.x, triplet.y, triplet.z)

    assert 0.10 < result < 0.14


def test_blocked_cv_when_embargo_then_leakage_score_decreases() -> None:
    series = coupled_series(length=90, seed=17, effect=0.8)

    leaky = leakage_demo_scores(series.load, fold_count=5, embargo=0)
    purged = leakage_demo_scores(series.load, fold_count=5, embargo=3)

    assert purged.mean_r2 < leaky.mean_r2
    assert blocked_time_series_folds(np.arange(12), fold_count=3, embargo=1)[1].train.tolist() == [
        0,
        1,
        2,
        9,
        10,
        11,
    ]


def test_permutation_tests_when_fixed_seed_then_include_finite_sample_p_value() -> None:
    series = coupled_series(length=32, seed=23, effect=0.4)

    iid = iid_permutation_test(
        series.load,
        series.satellite,
        statistic=difference_in_correlation,
        draws=19,
        seed=5,
    )
    shifted = circular_shift_test(
        series.load,
        series.satellite,
        statistic=difference_in_correlation,
        draws=19,
        seed=5,
    )

    assert iid.observed > 0.0
    assert iid.null.shape == (19,)
    assert not hasattr(iid, "shifts")
    assert shifted.shifted_series == "satellite"
    assert 0 not in shifted.shifts.tolist()
    assert iid.p_value == (1 + int(np.sum(iid.null >= iid.observed))) / 20
    assert shifted.p_value == (1 + int(np.sum(shifted.null >= shifted.observed))) / 20


def test_moving_block_bootstrap_when_block_one_and_ar1_then_uncertainty_widens() -> None:
    iid_like = ar1_series(length=120, seed=29, rho=0.0)
    autocorrelated = ar1_series(length=120, seed=29, rho=0.85)

    block_one = moving_block_bootstrap(
        iid_like,
        statistic=np.mean,
        block_length=1,
        draws=50,
        seed=7,
    )
    ar_ci = moving_block_bootstrap(
        autocorrelated,
        statistic=np.mean,
        block_length=12,
        draws=50,
        seed=7,
    )
    iid_ci = moving_block_bootstrap(iid_like, statistic=np.mean, block_length=12, draws=50, seed=7)

    assert np.round(block_one.draws[:3], 6).tolist() == [-0.038986, 0.022119, 0.094009]
    assert ar_ci.width > iid_ci.width
    assert np.isclose(
        moving_block_bootstrap_mean(iid_like, block_length=1, draws=3, seed=7)[0],
        block_one.draws[0],
    )


def test_fixtures_when_requested_then_target_effects_are_visible() -> None:
    ar = ar1_series(length=2_000, seed=31, rho=0.7)
    coupled = coupled_series(length=500, seed=37, effect=0.6)

    assert 0.65 < pearson_correlation(ar[:-1], ar[1:]) < 0.75
    assert pearson_correlation(coupled.load, coupled.satellite) > 0.45


def test_numeric_boundaries_when_invalid_inputs_then_typed_exception() -> None:
    with pytest.raises(NumericBoundaryError):
        effective_sample_size(10, 1.0)
    with pytest.raises(NumericBoundaryError):
        partial_f_power(n_eff=20.0, delta_r2=1.0)
    with pytest.raises(NumericBoundaryError):
        blocked_time_series_folds(np.arange(5), fold_count=0)
    with pytest.raises(NumericBoundaryError):
        moving_block_bootstrap_mean(np.arange(5, dtype=np.float64), block_length=0, draws=3, seed=1)


def test_power_solvers_when_bracket_cannot_reach_target_then_typed_exception() -> None:
    with pytest.raises(NumericBoundaryError):
        mde_delta_r2(8.0)
    with pytest.raises(NumericBoundaryError):
        required_effective_sample_size(0.000001)


def test_circular_shift_null_when_shift_outside_nonzero_range_then_typed_exception() -> None:
    series = coupled_series(length=8, seed=41, effect=0.3)

    with pytest.raises(NumericBoundaryError):
        circular_shift_null(
            series.load,
            series.satellite,
            statistic=difference_in_correlation,
            shifts=[8],
        )
