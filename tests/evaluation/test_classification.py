"""Check labelled answers against the Phase 3 digits, independently of training."""

from math import exp, fsum, log, nextafter
from pathlib import Path

import pytest
import yaml

from jrt.datamodel import Attribute
from jrt.evaluation import accuracy, negative_log_likelihood
from jrt.representation import ClassIndex


def test_cls_02_permutation_preserves_cls_01_named_probabilities_and_scores():
    spec = Path(__file__).resolve().parents[2] / "docs/jrt-v3/Specifications"
    cases = yaml.safe_load((spec / "JRT-v3-phase-3-cases.yaml").read_text())
    fixture = cases["fixtures"]["digits"]
    digit = Attribute("categorical", meaning="Digit", levels=fixture["labels"])
    truth, expected = fixture["truth"], fixture["expected"]
    limits = cases["rules"]["float64"]
    answers = []
    for order in (range(10), (7, 9, 1, 4, 2, 8, 6, 3, 0, 5)):
        mapping = ClassIndex(digit, labels=[digit.levels[i] for i in order])
        answer = mapping.distribution([fixture["logits"][i] for i in order])
        assert answer.winners() == (truth,)
        assert set(answer.probabilities) == set(digit.levels)
        for label, p in answer.probabilities.items():
            reference = expected["p_true" if label == truth else "p_each_other"]
            assert abs(p - reference) <= limits["atol"] + limits["rtol"] * abs(reference)
        assert abs(fsum(answer.probabilities.values()) - 1) <= limits["atol"] + limits["rtol"]
        assert accuracy()(truth, answer) == expected["accuracy"]
        nll = negative_log_likelihood()(truth, answer)
        assert abs(nll - expected["nll"]) <= limits["atol"] + limits["rtol"] * expected["nll"]
        answers.append((answer.probabilities, nll))
    assert answers[0] == answers[1]


def test_prediction_and_accuracy_choose_independently_in_original_order(monkeypatch):
    import numpy as np

    from jrt.representation import classification

    attribute = Attribute("categorical", meaning="Colour", levels=("red", "blue", "green"))
    mapping = ClassIndex(attribute, labels=("green", "blue", "red"))
    answer = mapping.distribution(np.array([0., 1., 1.], dtype=np.float32))
    monkeypatch.setattr(classification, "exp", lambda _: pytest.fail("Decoded logits again"))
    assert answer.winners() == ("red", "blue")
    assert answer.winners(policy="first_declared") == ("red",)
    first = accuracy(policy="first_declared")
    for truth, fractional, single in [("red", .5, 1), ("blue", .5, 0), ("green", 0, 0)]:
        assert accuracy()(truth, answer) == fractional
        assert first(truth, answer) == single
    assert len(answer.probabilities) == 3
    assert negative_log_likelihood()("blue", answer) == pytest.approx(log(2 + exp(-1)))


def test_probability_gap_is_inclusive_and_does_not_change_log_loss():
    attribute = Attribute("categorical", meaning="State", levels=("a", "b", "c"))
    answer = ClassIndex(attribute).distribution([log(2), log(3), 0.])
    gap = answer.probabilities["b"] - answer.probabilities["a"]
    assert answer.winners(tol=nextafter(gap, 0.)) == ("b",)
    assert answer.winners(tol=gap) == ("a", "b")
    assert accuracy()("a", answer) == 0
    assert accuracy(tol=gap)("a", answer) == .5
    assert accuracy(tol=gap, policy="first_declared")("a", answer) == 1
    assert accuracy(tol=1)("c", answer) == 1 / 3
    assert negative_log_likelihood()("a", answer) == pytest.approx(log(3))
    with pytest.raises(ValueError, match="prediction"):
        answer.winners(policy="random")
    with pytest.raises(ValueError, match="accuracy"):
        accuracy(policy="all")


def test_extreme_logits_keep_log_loss_after_probability_underflow():
    labels = Attribute("categorical", meaning="State", levels=(True, False))
    answer = ClassIndex(labels).distribution([1000., -1000.])
    assert answer.probabilities == {True: 1., False: 0.}
    assert negative_log_likelihood()(False, answer) == 2000.
    equal = ClassIndex(labels).distribution([1e30, 1e30])
    assert negative_log_likelihood()(True, equal) == pytest.approx(log(2))


def test_lookalike_numeric_truth_cannot_score_as_a_boolean():
    flag = Attribute("categorical", meaning="Flag", levels=(True, False))
    answer = ClassIndex(flag).distribution([1, 0])
    for metric in (accuracy(), negative_log_likelihood()):
        with pytest.raises(ValueError, match="Invalid label"):
            metric(1, answer)
