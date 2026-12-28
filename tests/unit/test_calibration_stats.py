import pytest

from evals.calibration.stats import agreement, kappa


def pairs(tt, tf, ft, ff):
    # (human, judge)
    return [(True, True)] * tt + [(True, False)] * tf + [(False, True)] * ft + [(False, False)] * ff


def test_agreement():
    assert agreement(pairs(4, 1, 1, 4)) == 0.8


def test_kappa_balanced_labels():
    # po 0.8, both raters 5/5 so chance agreement is 0.5
    assert kappa(pairs(4, 1, 1, 4)) == pytest.approx(0.6)


def test_kappa_perfect():
    assert kappa(pairs(3, 0, 0, 3)) == pytest.approx(1.0)


def test_kappa_undefined_when_one_class_only():
    assert kappa(pairs(5, 0, 0, 0)) is None


def test_kappa_judge_that_always_says_correct_is_zero():
    # high raw agreement, no skill
    assert kappa(pairs(8, 0, 2, 0)) == pytest.approx(0.0)
