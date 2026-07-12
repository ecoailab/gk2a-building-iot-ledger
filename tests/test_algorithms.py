from __future__ import annotations

import numpy as np

from gk2a_building_iot_ledger.bootstrap import moving_block_bootstrap_mean
from gk2a_building_iot_ledger.cv import blocked_time_series_folds
from gk2a_building_iot_ledger.fixtures import synthetic_series
from gk2a_building_iot_ledger.permutation import circular_shift_null, iid_permutation_null
from gk2a_building_iot_ledger.validation import difference_in_correlation


def test_blocked_time_series_folds_when_deterministic_series() -> None:
    # Given: twelve ordered observations and three folds.
    indices = np.arange(12)

    # When: blocked time-series folds are generated.
    folds = blocked_time_series_folds(indices, fold_count=3)

    # Then: each test block is contiguous and training indices exclude it.
    assert [fold.test.tolist() for fold in folds] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert folds[1].train.tolist() == [0, 1, 2, 3, 8, 9, 10, 11]


def test_permutation_nulls_when_fixed_rng_seed() -> None:
    # Given: deterministic synthetic load and satellite-like channel.
    fixture = synthetic_series(length=24, seed=7)

    # When: IID and circular-shift nulls are generated from the same statistic.
    iid = iid_permutation_null(
        fixture.load,
        fixture.satellite,
        statistic=difference_in_correlation,
        draws=5,
        seed=11,
    )
    shifted = circular_shift_null(
        fixture.load,
        fixture.satellite,
        statistic=difference_in_correlation,
        shifts=[1, 3, 5, 7, 9],
    )

    # Then: both are deterministic and preserve the requested draw count.
    assert np.round(iid, 6).tolist() == [0.003141, 0.081647, 0.016026, 0.027496, 0.028371]
    assert np.round(shifted, 6).tolist() == [0.882281, 0.465316, 0.057958, 0.060274, 0.428198]


def test_moving_block_bootstrap_when_fixed_rng_seed() -> None:
    # Given: a deterministic synthetic load series.
    fixture = synthetic_series(length=20, seed=3)

    # When: moving-block bootstrap means are generated.
    result = moving_block_bootstrap_mean(fixture.load, block_length=5, draws=4, seed=13)

    # Then: the bootstrap is deterministic for the fixture and seed.
    assert np.round(result, 6).tolist() == [-0.423224, -0.007048, -0.019062, 0.085704]
