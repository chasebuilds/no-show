from datetime import date

import pytest

from no_show.loader import (
    InputError,
    load_appointments,
    load_clinics,
    load_dataset,
    load_policy,
    normalize_header,
    normalize_language,
    normalize_payer,
    normalize_status,
    parse_date,
    parse_hour,
    parse_int,
    parse_month,
    parse_test_start,
)

HEADER = ("appointment_id,patient_key,clinic,provider,visit_type,payer,language,age,"
          "booked_date,appointment_date,appointment_time,status,cancel_date\n")
GOOD = "A1,P1,C1,PRV1,Follow-up,Medicare,English,40,2026-01-05,2026-01-12,09:30,completed,\n"


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.mark.parametrize("raw,want", [
    ("2026-03-04", date(2026, 3, 4)), (" 2026-03-04 ", date(2026, 3, 4)), ("", None),
    (None, None)])
def test_parse_date_ok(raw, want):
    assert parse_date(raw) == want


@pytest.mark.parametrize("raw", ["2026-02-30", "14-Mar-2026", "yesterday", "2026-3-4",
                                 "20260304"])
def test_parse_date_bad(raw):
    with pytest.raises(ValueError):
        parse_date(raw)


@pytest.mark.parametrize("raw,want", [("09:30", 9), ("9:05", 9), ("14:00:59", 14),
                                      ("00:00", 0), ("23:59", 23), ("", None), (None, None)])
def test_parse_hour_ok(raw, want):
    assert parse_hour(raw) == want


@pytest.mark.parametrize("raw", ["9am", "25:00", "12:60", "12", "ab:cd", "12:30:61", "9:5"])
def test_parse_hour_bad(raw):
    with pytest.raises(ValueError):
        parse_hour(raw)


@pytest.mark.parametrize("raw,want", [("40", 40), ("40.0", 40), (" 7 ", 7), ("1,000", 1000),
                                      ("-3", -3), ("", None)])
def test_parse_int_ok(raw, want):
    assert parse_int(raw) == want


@pytest.mark.parametrize("raw", ["forty", "4.5", "nan", "inf", "1e999"])
def test_parse_int_bad(raw):
    with pytest.raises(ValueError):
        parse_int(raw)


@pytest.mark.parametrize("raw,want", [("2026-03", date(2026, 3, 1)),
                                      ("2026-03-17", date(2026, 3, 1)), ("", None)])
def test_parse_month(raw, want):
    assert parse_month(raw) == want


@pytest.mark.parametrize("raw", ["2026", "March", "2026-3"])
def test_parse_month_bad(raw):
    with pytest.raises(ValueError):
        parse_month(raw)


def test_parse_test_start_forms():
    assert parse_test_start("2026-09", "x") == date(2026, 9, 1)
    assert parse_test_start("2026-09-15", "x") == date(2026, 9, 15)
    assert parse_test_start(date(2026, 9, 2), "x") == date(2026, 9, 2)
    with pytest.raises(InputError):
        parse_test_start("soon", "--test-start")


@pytest.mark.parametrize("raw,want", [
    ("Medicare", "Medicare"), ("medicaid", "Medicaid"), ("MEDICAID", "Medicaid"),
    ("Self-pay", "Self-pay"), ("self pay", "Self-pay"), ("SelfPay", "Self-pay"),
    ("commercial", "Commercial"), ("Private", "Commercial"), ("mcare", "Medicare"),
    ("other", "Other"), ("", "Unknown"), (None, "Unknown"), ("???", "Unknown"),
    ("UNK-7", "Unknown"), ("Unknown", "Unknown")])
def test_normalize_payer(raw, want):
    assert normalize_payer(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("English", "English"), ("en", "English"), ("ES", "Spanish"), ("Spanish", "Spanish"),
    ("other", "Other"), ("", "Unknown"), ("Klingon", "Unknown"), (None, "Unknown")])
def test_normalize_language(raw, want):
    assert normalize_language(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("completed", "completed"), ("Attended", "completed"), ("SEEN", "completed"),
    ("no_show", "no_show"), ("No-Show", "no_show"), ("no show", "no_show"),
    ("DNA", "no_show"), ("did not attend", "no_show"), ("Cancelled", "cancelled"),
    ("canceled", "cancelled"), ("CXL", "cancelled"), ("", ""), (None, ""),
    ("scheduled", "scheduled"), ("  pending ", "pending")])
def test_normalize_status(raw, want):
    assert normalize_status(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("Appointment ID", "appointment_id"), ("appt_id", "appointment_id"),
    ("Patient-ID", "patient_key"), ("Clinic Code", "clinic"),
    ("Appt Date", "appointment_date"), ("Outcome", "status"), ("weird col", "weird_col")])
def test_normalize_header_aliases(raw, want):
    from no_show.loader import APPT_ALIASES

    assert normalize_header(raw, APPT_ALIASES) == want


def test_load_appointments_reads_a_row(tmp_path):
    p = write(tmp_path, "appointments.csv", HEADER + GOOD)
    rows, cols = load_appointments(p)
    a = rows[0]
    assert (a.appointment_id, a.patient_key, a.clinic, a.hour, a.age) == ("A1", "P1", "C1", 9, 40)
    assert a.day == date(2026, 1, 12) and a.booked == date(2026, 1, 5)
    assert a.status == "completed" and a.bad == () and a.row == 2
    assert "patient_key" in cols and "cancel_date" in cols


def test_load_appointments_marks_unreadable_fields(tmp_path):
    line = "A1,P1,C1,PRV1,Follow-up,Medicare,English,forty,2026-02-30,2026-01-12,9am,completed,x\n"
    a = load_appointments(write(tmp_path, "a.csv", HEADER + line))[0][0]
    assert set(a.bad) == {"age", "booked_date", "appointment_time", "cancel_date"}
    assert a.age is None and a.booked is None and a.hour is None


def test_blank_appointment_date_is_unreadable(tmp_path):
    line = "A1,P1,C1,PRV1,Follow-up,Medicare,English,40,2026-01-05,,09:30,completed,\n"
    a = load_appointments(write(tmp_path, "a.csv", HEADER + line))[0][0]
    assert "appointment_date" in a.bad


def test_blank_appointment_id_is_unreadable(tmp_path):
    line = ",P1,C1,PRV1,Follow-up,Medicare,English,40,2026-01-05,2026-01-12,09:30,completed,\n"
    assert load_appointments(write(tmp_path, "a.csv", HEADER + line))[0][0].bad == \
        ("appointment_id",)


def test_blank_lines_are_skipped_and_line_numbers_kept(tmp_path):
    p = write(tmp_path, "a.csv", HEADER + GOOD + ",,,,,,,,,,,,\n" + GOOD.replace("A1", "A2"))
    rows, _ = load_appointments(p)
    assert [r.row for r in rows] == [2, 4]


def test_bom_and_aliased_headers(tmp_path):
    text = "﻿ID,Patient,Site,Appt Date,Outcome\nA1,P1,c1,2026-01-12,Attended\n"
    rows, cols = load_appointments(write(tmp_path, "a.csv", text))
    assert rows[0].clinic == "C1" and rows[0].status == "completed"
    assert "payer" not in cols


def test_missing_required_column(tmp_path):
    with pytest.raises(InputError, match="missing required column.*status"):
        load_appointments(write(tmp_path, "a.csv", "appointment_id,clinic,appointment_date\n"))


def test_duplicate_column_after_alias(tmp_path):
    with pytest.raises(InputError, match="appears twice"):
        load_appointments(write(tmp_path, "a.csv",
                                "appointment_id,id,clinic,appointment_date,status\n"))


def test_missing_and_empty_files(tmp_path):
    with pytest.raises(InputError, match="file not found"):
        load_appointments(tmp_path / "nope.csv")
    with pytest.raises(InputError, match="empty"):
        load_appointments(write(tmp_path, "e.csv", ""))


def test_load_clinics(tmp_path):
    p = write(tmp_path, "clinics.csv",
              "clinic,name,specialty,slots\nc1,One,Primary,12\nC2,Two,Cardio,0\nC3,x,y,n/a\n")
    cs = load_clinics(p)
    assert cs[0].clinic == "C1" and cs[0].slots == 12 and cs[0].bad == ()
    assert cs[1].slots is None and cs[1].bad == ("slots",)
    assert cs[2].bad == ("slots",)


def test_clinic_aliases(tmp_path):
    p = write(tmp_path, "clinics.csv", "Clinic ID,Capacity\nC1,8\n")
    assert load_clinics(p)[0].slots == 8


def test_blank_clinic_code_is_an_error(tmp_path):
    with pytest.raises(InputError, match="blank clinic"):
        load_clinics(write(tmp_path, "clinics.csv", "clinic,slots\n,8\n"))


def test_missing_policy_file_is_default(tmp_path):
    assert load_policy(tmp_path / "none.toml").overbook_threshold == 0.25
    assert load_policy(None).max_extra == 3


def test_policy_reads_every_section(tmp_path):
    p = write(tmp_path, "policy.toml", """
org_name = "  Test   Org "
as_of = 2026-12-01
[quality]
max_age = 100
[model]
test_start = "2026-09"
test_months = 2
ridge = 2.5
[overbooking]
threshold = 0.5
max_extra = 2
[fairness]
outreach_threshold = 0.3
min_group = 50
calibration_tolerance = 0.05
error_rate_tolerance = 0.2
""")
    pol = load_policy(p)
    assert pol.org_name == "Test Org" and pol.as_of == date(2026, 12, 1)
    assert (pol.max_age, pol.test_start, pol.test_months, pol.ridge) == \
        (100, date(2026, 9, 1), 2, 2.5)
    assert (pol.overbook_threshold, pol.max_extra) == (0.5, 2)
    assert (pol.outreach_threshold, pol.min_group, pol.calibration_tolerance,
            pol.error_rate_tolerance) == (0.3, 50, 0.05, 0.2)


@pytest.mark.parametrize("text,msg", [
    ("typo = 1\n", "unknown key typo"),
    ("[quality]\nmax_agee = 1\n", "unknown key"),
    ("[bogus]\nx = 1\n", "unknown key bogus"),
    ("quality = 3\n", "must be a table"),
    ("[model]\ntest_start = 5\n", "test_start"),
    ("[overbooking]\nthreshold = -1\n", "between"),
    ("[overbooking]\nmax_extra = 99\n", "between"),
    ("[overbooking]\nmax_extra = true\n", "expected a number"),
    ("[fairness]\noutreach_threshold = 1.5\n", "between"),
    ("[fairness]\nmin_group = 0\n", "between"),
    ("[quality]\nmax_age = 5\n", "between"),
    ("as_of = 2026-12-01T10:00:00\n", "date-time"),
    ("as_of = \"soon\"\n", "not a date"),
    ("[model\n", "policy.toml"),
])
def test_policy_errors(tmp_path, text, msg):
    with pytest.raises(InputError, match=msg):
        load_policy(write(tmp_path, "policy.toml", text))


def test_load_dataset_folder(tmp_path):
    write(tmp_path, "clinics.csv", "clinic,slots\nC1,3\n")
    write(tmp_path, "appointments.csv", HEADER + GOOD)
    ds = load_dataset(tmp_path)
    assert len(ds.clinics) == 1 and len(ds.appts) == 1 and "payer" in ds.columns


def test_load_dataset_not_a_folder(tmp_path):
    with pytest.raises(InputError, match="not a folder"):
        load_dataset(tmp_path / "missing")


def test_load_dataset_explicit_policy_must_exist(tmp_path):
    write(tmp_path, "clinics.csv", "clinic,slots\nC1,3\n")
    write(tmp_path, "appointments.csv", HEADER + GOOD)
    with pytest.raises(InputError, match="file not found"):
        load_dataset(tmp_path, tmp_path / "other.toml")


def test_load_dataset_uses_folder_policy(tmp_path):
    write(tmp_path, "clinics.csv", "clinic,slots\nC1,3\n")
    write(tmp_path, "appointments.csv", HEADER + GOOD)
    write(tmp_path, "policy.toml", "[overbooking]\nmax_extra = 1\n")
    assert load_dataset(tmp_path).policy.max_extra == 1
