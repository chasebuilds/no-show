from datetime import date, timedelta

import pytest
from helpers import DAY, visit

from no_show.features import DIMS, active, add_history, fit_encoder, level
from no_show.model import PRIOR_BANDS


def hist(*specs):
    """specs: (patient, day offset, status). Returns prior band per row in order."""
    vs = [visit(f"V{i}", patient=p, day=DAY + timedelta(days=d), status=s, row=i + 2)
          for i, (p, d, s) in enumerate(specs)]
    out = {v.appointment_id: v.prior for v in add_history(vs)}
    return [out[f"V{i}"] for i in range(len(specs))]


def test_first_visit_is_new_patient():
    assert hist(("A", 0, "completed")) == ["New patient"]


def test_prior_clean_then_one_then_two_plus():
    got = hist(("A", 0, "completed"), ("A", 1, "no_show"), ("A", 2, "no_show"),
               ("A", 3, "completed"))
    assert got == ["New patient", "No prior no-shows", "1 prior no-show", "2+ prior no-shows"]


def test_same_day_visits_do_not_see_each_other():
    assert hist(("A", 0, "no_show"), ("A", 0, "completed")) == ["New patient", "New patient"]


def test_patients_are_tracked_separately():
    assert hist(("A", 0, "no_show"), ("B", 1, "completed"), ("A", 2, "completed")) == \
        ["New patient", "New patient", "1 prior no-show"]


def test_blank_patient_is_always_new():
    assert hist(("", 0, "no_show"), ("", 1, "no_show"), ("", 2, "completed")) == \
        ["New patient"] * 3


def test_history_does_not_use_the_future():
    first = hist(("A", 0, "completed"), ("A", 5, "no_show"))
    again = hist(("A", 0, "completed"), ("A", 5, "no_show"), ("A", 9, "no_show"))
    assert first == again[:2]


def test_history_output_is_sorted_by_day_then_row():
    vs = [visit("late", day=DAY + timedelta(days=3), row=2), visit("early", row=3)]
    assert [v.appointment_id for v in add_history(vs)] == ["early", "late"]


def test_prior_bands_cover_all_levels():
    got = hist(("A", 0, "no_show"), ("A", 1, "completed"), ("B", 0, "completed"),
               ("B", 1, "completed"))
    assert set(got) <= set(PRIOR_BANDS)


def sample():
    return [visit(f"V{i}", day=date(2026, 2, 2 + i % 5), hour=8 + i % 6,
                  lead=1 + 5 * (i % 7), clinic=("C1", "C1", "C2")[i % 3],
                  visit_type=("Follow-up", "New patient")[i % 2]) for i in range(40)]


def test_encoder_names_unique_and_intercept_first():
    enc = fit_encoder(sample())
    assert enc.names[0] == "intercept"
    assert len(set(enc.names)) == len(enc.names)
    assert len(enc.names) == 1 + len(enc.index)


def test_encoder_reference_is_the_most_common_level():
    rows = [visit(f"a{i}", clinic="C1") for i in range(5)] + [visit("b", clinic="C2")]
    enc = fit_encoder(rows)
    assert enc.refs["clinic"] == "C1"
    assert ("clinic", "C2") in enc.index and ("clinic", "C1") not in enc.index


def test_encoder_reference_ties_break_alphabetically():
    rows = [visit("a", clinic="C2"), visit("b", clinic="C1")]
    assert fit_encoder(rows).refs["clinic"] == "C1"


def test_active_always_includes_intercept():
    enc = fit_encoder(sample())
    for v in sample():
        assert active(enc, v)[0] == 0


def test_active_for_reference_levels_is_only_intercept_and_others():
    rows = [visit(f"a{i}") for i in range(5)]
    enc = fit_encoder(rows)
    assert active(enc, rows[0]) == (0,)


def test_unseen_level_has_no_dummy():
    enc = fit_encoder([visit("a"), visit("b")])
    assert active(enc, visit("c", clinic="C9")) == (0,)


def test_active_indices_are_in_range_and_distinct():
    enc = fit_encoder(sample())
    for v in sample():
        idx = active(enc, v)
        assert len(set(idx)) == len(idx) and max(idx) < len(enc.names)


@pytest.mark.parametrize("dim", DIMS)
def test_level_returns_text_for_each_dimension(dim):
    assert isinstance(level(visit("a"), dim), str)


def test_model_never_uses_payer_age_or_language():
    assert not {"payer", "age", "language", "age_band"} & set(DIMS)
