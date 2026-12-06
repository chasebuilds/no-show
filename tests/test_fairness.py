from datetime import date

import pytest
from helpers import policy, visit

from no_show.evaluate import Scored
from no_show.fairness import GROUPS, NOTE, exposure_rows, group_rows
from no_show.overbook import Plan

SESSION_DAY = date(2026, 9, 3)


def sc(vid, p, status, **kw):
    return Scored(visit(vid, status=status, **kw), p)


def rows_for(payer, n_show, n_ns, p_show, p_ns):
    return [sc(f"{payer}s{i}", p_show, "completed", payer=payer) for i in range(n_show)] + \
           [sc(f"{payer}n{i}", p_ns, "no_show", payer=payer) for i in range(n_ns)]


def payer_row(rows, key, pol=None):
    return next(g for g in group_rows(rows, pol or policy(min_group=1))
                if g.dim == "payer" and g.key == key)


def test_group_rates_hand_worked():
    rows = rows_for("Medicare", 8, 2, 0.1, 0.3)  # n=10, 2 no-shows
    g = payer_row(rows, "Medicare")
    assert (g.n, g.no_shows) == (10, 2)
    assert g.observed == pytest.approx(0.2)
    assert g.mean_pred == pytest.approx((8 * 0.1 + 2 * 0.3) / 10)
    assert g.gap == pytest.approx(g.mean_pred - 0.2)


def test_false_positive_and_negative_rates_use_the_threshold():
    t = 0.2
    rows = ([sc(f"s{i}", 0.25, "completed", payer="Medicaid") for i in range(2)]
            + [sc(f"t{i}", 0.10, "completed", payer="Medicaid") for i in range(6)]
            + [sc("n0", 0.50, "no_show", payer="Medicaid")]
            + [sc("n1", 0.10, "no_show", payer="Medicaid")])
    g = payer_row(rows, "Medicaid", policy(min_group=1, outreach_threshold=t))
    assert g.fpr == pytest.approx(2 / 8)  # flagged among 8 who came
    assert g.fnr == pytest.approx(1 / 2)  # missed among 2 who did not
    assert g.flagged == pytest.approx(3 / 10)


def test_threshold_is_inclusive():
    rows = [sc("a", 0.2, "completed", payer="Medicaid"), sc("b", 0.2, "no_show", payer="Medicaid")]
    g = payer_row(rows, "Medicaid", policy(min_group=1, outreach_threshold=0.2))
    assert g.fpr == 1.0 and g.fnr == 0.0


def test_rates_are_none_without_the_denominator():
    g = payer_row([sc("a", 0.1, "completed", payer="Other")], "Other")
    assert g.fnr is None and g.fpr is not None
    g = payer_row([sc("a", 0.1, "no_show", payer="Other")], "Other")
    assert g.fpr is None and g.fnr is not None


def test_small_groups_are_shown_not_judged():
    rows = rows_for("Other", 4, 1, 0.9, 0.9)  # badly calibrated but tiny
    g = payer_row(rows, "Other", policy(min_group=100))
    assert g.small and g.review == ()


def test_calibration_review_when_gap_exceeds_tolerance():
    rows = rows_for("Medicare", 18, 2, 0.30, 0.30)  # observed 10%, predicted 30%
    g = payer_row(rows, "Medicare", policy(min_group=1, calibration_tolerance=0.03))
    assert "calibration" in g.review
    ok = payer_row(rows, "Medicare", policy(min_group=1, calibration_tolerance=0.5))
    assert "calibration" not in ok.review


def test_error_rate_review_compares_to_everyone():
    rows = rows_for("Medicare", 20, 5, 0.9, 0.9) + rows_for("Medicaid", 20, 5, 0.01, 0.01)
    g = payer_row(rows, "Medicare", policy(min_group=1, error_rate_tolerance=0.10))
    assert "false positive rate" in g.review
    h = payer_row(rows, "Medicaid", policy(min_group=1, error_rate_tolerance=0.10))
    assert "false negative rate" in h.review


def test_group_dimensions_and_order():
    rows = [sc("a", 0.1, "completed", payer="Medicaid", age=70, language="Spanish"),
            sc("b", 0.1, "completed", payer="Medicare", age=5, language="English")]
    gs = group_rows(rows, policy(min_group=1))
    assert {g.dim for g in gs} == set(GROUP_KEYS := GROUPS)
    assert [g.key for g in gs if g.dim == "payer"] == ["Medicare", "Medicaid"]
    assert [g.key for g in gs if g.dim == "age-band"] == ["0-17", "65+"]
    assert [g.key for g in gs if g.dim == "language"] == ["English", "Spanish"]
    assert GROUP_KEYS


def test_each_dimension_partitions_the_rows():
    rows = rows_for("Medicare", 5, 1, 0.1, 0.1) + rows_for("Medicaid", 4, 2, 0.1, 0.1)
    gs = group_rows(rows, policy(min_group=1))
    for dim in GROUPS:
        assert sum(g.n for g in gs if g.dim == dim) == len(rows)


def plan(clinic, day, half, extra):
    return Plan(clinic, day, half, 3, 3, 0.8, extra, 0, 0, 0, 0, 0, 0, 2)


def test_exposure_hand_worked():
    rows = [sc("a", 0.1, "completed", payer="Medicaid", day=SESSION_DAY),
            sc("b", 0.1, "completed", payer="Medicaid", day=SESSION_DAY, clinic="C2"),
            sc("c", 0.1, "completed", payer="Medicare", day=SESSION_DAY, clinic="C2"),
            sc("d", 0.1, "completed", payer="Medicare", day=SESSION_DAY, clinic="C2")]
    plans = [plan("C1", SESSION_DAY, "AM", 2), plan("C2", SESSION_DAY, "AM", 0)]
    ex = {(e.dim, e.key): e for e in exposure_rows(rows, plans)}
    assert ex[("payer", "Medicaid")].in_overbooked == 1 and ex[("payer", "Medicaid")].share == 0.5
    assert ex[("payer", "Medicare")].in_overbooked == 0 and ex[("payer", "Medicare")].ratio == 0.0
    assert ex[("payer", "Medicaid")].ratio == pytest.approx(0.5 / 0.25)


def test_exposure_without_overbooked_sessions_has_no_ratio():
    rows = [sc("a", 0.1, "completed", payer="Medicaid", day=SESSION_DAY)]
    (e,) = [e for e in exposure_rows(rows, [plan("C1", SESSION_DAY, "AM", 0)])
            if e.dim == "payer"]
    assert e.share == 0.0 and e.ratio is None


def test_note_says_outreach_and_never_denying_care_and_equity_risk():
    low = NOTE.lower()
    assert "outreach" in low or "reminder calls" in low
    assert "never" in low and "deny" in low
    assert "equity risk" in low and "overbooking by group" in low


def test_demo_has_all_three_group_dimensions(demo_an):
    assert {g.dim for g in demo_an.groups} == {"age-band", "payer", "language"}


def test_demo_groups_partition_the_test_rows(demo_an):
    for dim in GROUPS:
        assert sum(g.n for g in demo_an.groups if g.dim == dim) == demo_an.model.n_test


def test_demo_model_overpredicts_for_older_and_medicare_patients(demo_an):
    by = {(g.dim, g.key): g for g in demo_an.groups}
    assert by[("age-band", "65+")].gap > 0.03
    assert by[("payer", "Medicare")].gap > 0.03
    assert "calibration" in by[("age-band", "65+")].review


def test_demo_exposure_rows_cover_every_group(demo_an):
    assert {(e.dim, e.key) for e in demo_an.exposure} == \
        {(g.dim, g.key) for g in demo_an.groups}
