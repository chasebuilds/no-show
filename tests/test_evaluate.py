import math
from datetime import date, timedelta

import pytest
from helpers import policy, visit

from no_show.evaluate import coefficients, fit_model, split_date
from no_show.features import add_history


def months(n, per=40, base=0.2):
    out = []
    for m in range(n):
        for i in range(per):
            d = date(2026, 1 + m, 1) + timedelta(days=i % 27)
            out.append(visit(f"V{m}-{i}", day=d, row=len(out) + 2,
                             status="no_show" if (i * 7 + m) % 100 < base * 100 else "completed",
                             patient=f"P{i % 13}", lead=1 + i % 40))
    return add_history(out)


def test_split_date_default_uses_last_months():
    assert split_date(months(6), policy(test_months=3)) == date(2026, 4, 1)
    assert split_date(months(6), policy(test_months=1)) == date(2026, 6, 1)


def test_split_date_never_takes_every_month_for_test():
    assert split_date(months(2), policy(test_months=5)) == date(2026, 2, 1)


def test_split_date_single_month_is_none():
    assert split_date(months(1), policy()) is None


def test_split_date_explicit_wins():
    assert split_date(months(6), policy(test_start=date(2026, 3, 15))) == date(2026, 3, 15)


def test_fit_model_splits_by_date_without_overlap():
    vs = months(6)
    m = fit_model(vs, policy(test_months=2))
    assert m.split == date(2026, 5, 1)
    assert m.n_train + m.n_test == len(vs)
    assert all(s.visit.day >= m.split for s in m.scored)
    assert m.n_test == len(m.scored)
    assert sum(1 for v in vs if v.day < m.split) == m.n_train


def test_fit_model_none_when_a_side_is_empty():
    assert fit_model(months(3), policy(test_start=date(2027, 1, 1))) is None
    assert fit_model(months(3), policy(test_start=date(2025, 1, 1))) is None
    assert fit_model(months(1), policy()) is None


def test_fit_model_is_deterministic():
    a = fit_model(months(6), policy())
    b = fit_model(months(6), policy())
    assert a.beta == b.beta and [s.p for s in a.scored] == [s.p for s in b.scored]


def test_predictions_are_probabilities():
    m = fit_model(months(6), policy())
    assert all(0 < s.p < 1 for s in m.scored)


def test_calibration_bins_cover_the_test_rows():
    m = fit_model(months(6), policy())
    assert sum(b.n for b in m.calibration) == m.n_test


def test_base_rates_and_reference_brier():
    m = fit_model(months(6), policy())
    assert 0 < m.base_train < 1 and 0 < m.base_test < 1
    assert m.brier_reference == pytest.approx(
        sum((m.base_train - s.y) ** 2 for s in m.scored) / m.n_test)


def test_skill_formula():
    m = fit_model(months(6), policy())
    assert m.skill == pytest.approx(1 - m.brier_test / m.brier_reference)


def test_coefficients_pair_names_and_odds_ratios():
    m = fit_model(months(6), policy())
    cs = coefficients(m)
    assert cs[0][0] == "intercept" and cs[0][2] is None
    assert len(cs) == len(m.beta)
    for _, b, o in cs[1:]:
        assert o == pytest.approx(math.exp(b))


def test_demo_auc_is_modest_but_real(demo_an):
    m = demo_an.model
    assert 0.70 <= m.auc_test <= 0.75
    assert m.auc_test < 0.80  # not a perfect model


def test_demo_model_beats_constant_rate(demo_an):
    m = demo_an.model
    assert m.brier_test < m.brier_reference and m.skill > 0.05


def test_demo_split_and_sizes(demo_an):
    m = demo_an.model
    assert m.split == date(2026, 9, 1) and m.converged
    assert m.n_train > 10_000 and m.n_test > 3_000


def test_demo_calibration_has_ten_increasing_bins(demo_an):
    cal = demo_an.model.calibration
    assert len(cal) == 10
    preds = [b.mean_pred for b in cal]
    assert preds == sorted(preds)
    assert cal[-1].observed > cal[0].observed * 3


def test_demo_mean_prediction_close_to_test_rate(demo_an):
    m = demo_an.model
    mean_p = sum(s.p for s in m.scored) / len(m.scored)
    assert abs(mean_p - m.base_test) < 0.04


def test_demo_prior_history_has_positive_coefficients(demo_an):
    m = demo_an.model
    c = {n: b for n, b, _ in coefficients(m)}
    assert c["prior=2+ prior no-shows"] > c["prior=1 prior no-show"] > 0
    assert c["lead=31+ days"] > 0
