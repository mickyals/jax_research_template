from dataclasses import replace
from math import sqrt

import pytest

from jrt.evaluation import evaluate, mae, prices, rmse


def score(answers, refs):
    return evaluate(answers, refs, ("a", "b", "c"), {"r": rmse(), "m": mae()}, "test", True)


def test_unequal_batches_align_by_key_before_global_reduction():
    scores, answer = score([prices("ca", [5., 4.]), prices("b", [2.])],
                           {"c": 1., "b": 2., "a": 6.})
    assert answer.values == (4., 2., 5.)
    assert scores["test/m"].value == 2
    assert scores["test/r"].value == sqrt(20 / 3)
    assert scores["test/r"].numerator == 20 and scores["test/m"].count == 3


@pytest.mark.parametrize("keys, reference_keys", [
    ("ab", "ab"), ("abd", "abd"), ("ab", "abc"), ("abd", "abc"), ("aac", "abc"),
])
def test_independent_expected_keys_prevent_matching_omissions_and_duplicates(keys, reference_keys):
    with pytest.raises(ValueError):
        score([prices(keys, [1.] * len(keys))], dict.fromkeys(reference_keys, 0.))


def test_units_validity_and_nonfinite_answer_are_checked():
    answer = prices("abc", [1., 2., 3.])
    for invalid in [replace(answer, unit="K"), replace(answer, valid=(True, False, True)),
                    replace(answer, values=(1., 2., float("nan")))]:
        with pytest.raises(ValueError):
            score([invalid], dict.fromkeys("abc", 0.))


@pytest.mark.parametrize("padding", [1000., -1e30, float("nan"), float("inf")])
def test_key_04_padding_has_no_error_or_population_weight(padding):
    from jrt.evaluation import masked_scores

    scores = masked_scores([0., 2., padding], [0., 0., padding],
                           [True, True, False], {"mae": mae(), "rmse": rmse()})
    assert scores["mae"].value == 1
    assert scores["rmse"].value == sqrt(2)
    for score in scores.values():
        assert score.count == 2 and score.excluded == 1
