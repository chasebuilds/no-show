from datetime import date, timedelta

import pytest
from helpers import CLINICS, DAY, appt, rules, run

from no_show.model import Clinic
from no_show.quality import (
    ALLOWED_STATUSES,
    LEFT_OUT_RULES,
    NO_EFFECT_RULES,
    RULES,
)

ALL_RULES = [f"NS{i:03d}" for i in range(1, 15)]


def test_rule_catalogue():
    assert list(RULES) == ALL_RULES
    assert all(sev in ("error", "warning") for _, sev in RULES.values())


def test_every_rule_either_leaves_out_or_not():
    assert LEFT_OUT_RULES | NO_EFFECT_RULES == set(RULES)
    assert not LEFT_OUT_RULES & NO_EFFECT_RULES


def test_allowed_statuses():
    assert ALLOWED_STATUSES == ("completed", "no_show", "cancelled")


def test_clean_data_has_no_flags():
    an = run([appt("A1"), appt("A2", patient="P2")])
    assert an.flags == [] and an.totals["counted"] == 2 and an.totals["left_out"] == 0


# (rule, appointment fields, expect row left out)
CASES = [
    ("NS002", dict(status=""), True),
    ("NS003", dict(status="scheduled"), True),
    ("NS003", dict(status="pending"), True),
    ("NS004", dict(booked=DAY + timedelta(days=1)), True),
    ("NS005", dict(clinic="ZZ"), True),
    ("NS005", dict(clinic=""), True),
    ("NS007", dict(day=date(2026, 12, 5)), True),
    ("NS007", dict(day=date(2026, 12, 5), status="no_show"), True),
    ("NS008", dict(bad=("booked_date",)), True),
    ("NS008", dict(bad=("age", "appointment_time")), True),
    ("NS008", dict(bad=("appointment_id",), ), True),
    ("NS009", dict(patient=""), False),
    ("NS010", dict(status="no_show", cancel=DAY - timedelta(days=2)), True),
    ("NS013", dict(payer="Unknown"), False),
    ("NS014", dict(age=-3), False),
    ("NS014", dict(age=130), False),
]


@pytest.mark.parametrize("rule,fields,left_out", CASES)
def test_rule_fires_once_on_the_row(rule, fields, left_out):
    an = run([appt("A1"), appt("A2", **fields)])
    assert rules(an) == [rule]
    f = an.flags[0]
    assert f.id == f"{rule}-001" and f.severity == RULES[rule][1] and f.source == "appointments"
    assert f.row == 3
    assert (3 in an.left_out) is left_out
    assert an.totals["counted"] == (1 if left_out else 2)


@pytest.mark.parametrize("rule,fields,left_out", CASES)
def test_rule_effect_matches_the_catalogue(rule, fields, left_out):
    assert (rule in LEFT_OUT_RULES) is left_out


def test_duplicate_id_flags_the_later_row_only():
    an = run([appt("A1"), appt("A1", patient="P2")])
    assert rules(an) == ["NS001"] and an.flags[0].row == 3 and an.left_out == {3: "NS001"}


def test_duplicate_id_gets_only_ns001_even_if_also_bad():
    an = run([appt("A1"), appt("A1", status="scheduled")])
    assert rules(an) == ["NS001"]


def test_unreadable_wins_over_status_and_clinic_checks():
    an = run([appt("A1", status="", clinic="ZZ", bad=("age",))])
    assert rules(an) == ["NS008"]


def test_status_checked_before_clinic():
    assert rules(run([appt("A1", status="pending", clinic="ZZ")])) == ["NS003"]


def test_clinic_checked_before_date_order():
    assert rules(run([appt("A1", clinic="ZZ", booked=DAY + timedelta(days=3))])) == ["NS005"]


def test_cancelled_future_visit_is_fine():
    an = run([appt("A1", day=date(2026, 12, 20), status="cancelled",
                   booked=date(2026, 12, 2))])
    assert an.flags == [] and an.totals["cancelled"] == 1 and an.totals["counted"] == 0


def test_visit_on_the_as_of_date_is_not_future():
    assert run([appt("A1", day=date(2026, 12, 1))]).flags == []


def test_same_day_booking_is_allowed():
    assert run([appt("A1", booked=DAY)]).flags == []


def test_missing_booking_date_is_not_flagged_and_lead_is_none():
    an = run([appt("A1", booked=None)])
    assert an.flags == [] and an.visits[0].lead is None


def test_cancelled_row_is_not_counted_but_kept():
    an = run([appt("A1", status="cancelled"), appt("A2")])
    assert an.totals["cancelled"] == 1 and an.totals["counted"] == 1 and an.flags == []


def test_cancelled_with_cancel_date_is_fine():
    assert run([appt("A1", status="cancelled", cancel=DAY - timedelta(days=1))]).flags == []


def test_completed_with_cancel_date_is_not_ns010():
    assert run([appt("A1", status="completed", cancel=DAY - timedelta(days=1))]).flags == []


def test_age_boundaries():
    an = run([appt("A1", age=0), appt("A2", age=110), appt("A3", age=111, patient="P3")])
    assert rules(an) == ["NS014"] and an.flags[0].subject == "A3"


def test_implausible_age_becomes_unknown_but_visit_counts():
    an = run([appt("A1", age=250)])
    assert an.visits[0].age is None and an.visits[0].age_band == "Unknown"


def test_max_age_follows_policy():
    from helpers import policy

    an = run([appt("A1", age=95)], pol=policy(max_age=90))
    assert rules(an) == ["NS014"]


def test_missing_age_is_not_flagged():
    assert run([appt("A1", age=None)]).flags == []


@pytest.mark.parametrize("missing,rule,fields", [
    ("patient_key", "NS009", dict(patient="")),
    ("payer", "NS013", dict(payer="Unknown")),
    ("age", "NS014", dict(age=500)),
])
def test_absent_column_suppresses_its_rule(missing, rule, fields):
    from helpers import ALL_COLUMNS

    cols = ALL_COLUMNS - {missing}
    assert run([appt("A1", **fields)], cols=cols).flags == []
    assert rules(run([appt("A1", **fields)])) == [rule]


def test_over_capacity_flags_once_per_session_on_first_overflow_row():
    an = run([appt(f"A{i}", patient=f"P{i}") for i in range(5)])  # C1 has 3 slots
    assert rules(an) == ["NS006"]
    f = an.flags[0]
    assert f.row == 5 and f.subject == "C1 2026-01-12 AM"
    assert "5 booked in 3 slots" in f.message
    assert an.totals["counted"] == 5


def test_exactly_full_session_is_fine():
    assert run([appt(f"A{i}", patient=f"P{i}") for i in range(3)]).flags == []


def test_cancelled_rows_do_not_count_toward_capacity():
    rows = [appt(f"A{i}", patient=f"P{i}") for i in range(3)] + [appt("A9", status="cancelled")]
    assert run(rows).flags == []


def test_am_and_pm_are_separate_sessions():
    rows = [appt(f"A{i}", patient=f"P{i}", hour=9) for i in range(3)] + \
           [appt(f"B{i}", patient=f"Q{i}", hour=14) for i in range(3)]
    assert run(rows).flags == []


def test_two_over_capacity_sessions_give_two_flags():
    rows = [appt(f"A{i}", hour=9) for i in range(4)] + [appt(f"B{i}", hour=14) for i in range(4)]
    assert rules(run(rows)) == ["NS006", "NS006"]


def test_left_out_rows_do_not_count_toward_capacity():
    rows = [appt(f"A{i}") for i in range(3)] + [appt("X", status="pending")]
    assert rules(run(rows)) == ["NS003"]


def test_clinic_two_has_its_own_capacity():
    rows = [appt(f"A{i}", clinic="C2") for i in range(3)]
    assert rules(run(rows)) == ["NS006"]


def test_unusable_clinic_row_and_duplicate_clinic_row():
    clinics = [*CLINICS, Clinic(4, "C9", "Bad", "x", None, ("slots",)),
               Clinic(5, "C1", "Again", "x", 9)]
    an = run([appt("A1")], clinics=clinics)
    assert sorted(rules(an)) == ["NS011", "NS012"]
    assert {f.source for f in an.flags} == {"clinics"}
    assert an.totals["clinics"] == 2
    assert an.clinics["C1"].slots == 3  # the first row wins


def test_unusable_clinic_makes_its_appointments_unknown():
    clinics = [*CLINICS, Clinic(4, "C9", "Bad", "x", None, ("slots",))]
    assert sorted(rules(run([appt("A1", clinic="C9")], clinics=clinics))) == ["NS005", "NS011"]


def test_flag_ids_count_up_per_rule_and_sort_by_rule():
    an = run([appt("A1", status=""), appt("A2", status=""), appt("A3", status="pending")])
    assert [f.id for f in an.flags] == ["NS002-001", "NS002-002", "NS003-001"]


def test_counts_in_totals():
    an = run([appt("A1", status="no_show"), appt("A2"), appt("A3", status="cancelled"),
              appt("A4", status="")])
    t = an.totals
    assert (t["appointments_read"], t["counted"], t["no_shows"], t["cancelled"],
            t["left_out"], t["flags"], t["errors"]) == (4, 2, 1, 1, 1, 1, 1)


def test_visit_fields_are_derived():
    an = run([appt("A1", day=date(2026, 1, 12), booked=date(2026, 1, 5), hour=15, age=70)])
    v = an.visits[0]
    assert v.lead == 7 and v.lead_band == "4-7 days" and v.weekday == "Mon"
    assert v.hour_band == "14 or later" and v.age_band == "65+" and v.month == "2026-01"
    assert v.session == ("C1", date(2026, 1, 12), "PM")


def test_blank_provider_becomes_unknown():
    assert run([appt("A1", provider="")]).visits[0].provider == "Unknown"
