"""The generator is seeded, deterministic, and matches the committed examples byte for byte."""

import csv
import random
import re
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from no_show.analysis import analyze
from no_show.cli import write_outputs
from no_show.demo import (
    AS_OF,
    CLINICS,
    FIRST,
    LAST,
    PLANTED,
    POLICY_TOML,
    SEED,
    build,
    generate,
    make_patients,
    write_demo,
)
from no_show.loader import load_dataset
from no_show.quality import RULES

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "demo"
INPUTS = ["appointments.csv", "clinics.csv", "policy.toml"]
OUTPUTS = ["report.txt", "report.json", "report.html", "rates.csv", "calibration.csv",
           "coefficients.csv", "overbooking_clinics.csv", "overbooking_sessions.csv",
           "fairness.csv", "overbooking_exposure.csv", "scores.csv", "flags.csv"]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo") / "demo"
    write_demo(d)
    write_outputs(d, d / "out")
    return d


@pytest.fixture(scope="module")
def built():
    return build(SEED)


@pytest.fixture(scope="module")
def appts():
    with (EX / "appointments.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("name", INPUTS)
def test_inputs_match_committed_examples_byte_for_byte(demo, name):
    assert (demo / name).read_bytes() == (EX / name).read_bytes()


@pytest.mark.parametrize("name", OUTPUTS)
def test_outputs_match_committed_examples_byte_for_byte(demo, name):
    assert (demo / "out" / name).read_bytes() == (EX / "out" / name).read_bytes()


def test_docs_report_matches_the_generated_html(demo):
    assert (ROOT / "docs" / "example-report.html").read_bytes() == \
        (demo / "out" / "report.html").read_bytes()


def test_committed_examples_have_no_extra_files():
    assert sorted(p.name for p in EX.iterdir() if p.is_file()) == INPUTS
    assert sorted(p.name for p in (EX / "out").iterdir()) == sorted(OUTPUTS)


def test_generation_is_deterministic():
    assert generate(SEED) == generate(SEED)


def test_a_different_seed_changes_the_data():
    assert generate(SEED + 1)["appointments.csv"] != generate(SEED)["appointments.csv"]


def test_policy_text_is_the_committed_policy():
    assert POLICY_TOML == (EX / "policy.toml").read_text(encoding="utf-8")


def test_write_demo_returns_three_paths(tmp_path):
    paths = write_demo(tmp_path / "x")
    assert sorted(p.name for p in paths) == INPUTS


def test_patients_are_seeded_and_split_kids_adults():
    kids, adults = make_patients(random.Random(1))
    again, _ = make_patients(random.Random(1))
    assert [p.u for p in kids] == [p.u for p in again]
    assert all(p.age < 18 for p in kids) and all(p.age >= 18 for p in adults)


@pytest.mark.parametrize("rule", sorted(PLANTED))
def test_every_rule_fires_exactly_its_planted_count(demo_an, rule):
    assert sum(1 for f in demo_an.flags if f.rule == rule) == PLANTED[rule]


@pytest.mark.parametrize("rule", sorted(PLANTED))
def test_flags_land_on_exactly_the_planted_subjects(demo_an, built, rule):
    got = sorted(f.subject for f in demo_an.flags if f.rule == rule)
    assert got == sorted(built[1].flags[rule])


def test_no_unplanted_rule_fires(demo_an):
    assert {f.rule for f in demo_an.flags} == set(PLANTED) == set(RULES)
    assert len(demo_an.flags) == sum(PLANTED.values()) == 62


def test_severity_split(demo_an):
    assert (demo_an.totals["errors"], demo_an.totals["warnings"]) == (31, 31)


def test_left_out_count_is_the_blocking_rules_total(demo_an):
    blocking = ("NS001", "NS002", "NS003", "NS004", "NS005", "NS007", "NS008", "NS010")
    assert demo_an.totals["left_out"] == sum(PLANTED[r] for r in blocking) == 34


def test_truth_covers_every_planted_rule(built):
    assert set(built[1].flags) == set(PLANTED)
    assert {r: len(v) for r, v in built[1].flags.items()} == PLANTED


def test_row_count_and_columns(appts):
    assert 15_000 < len(appts) < 16_500
    assert list(appts[0]) == ["appointment_id", "patient_key", "clinic", "provider",
                              "visit_type", "payer", "language", "age", "booked_date",
                              "appointment_date", "appointment_time", "status", "cancel_date"]


def test_appointment_ids_are_placeholders_and_unique_except_planted_duplicates(appts):
    ids = [r["appointment_id"] for r in appts]
    assert all(re.fullmatch(r"APT\d{6}", i) for i in ids)
    dups = [i for i, n in Counter(ids).items() if n > 1]
    assert len(dups) == PLANTED["NS001"]


def test_patient_keys_are_placeholders(appts):
    keys = {r["patient_key"] for r in appts if r["patient_key"]}
    assert all(re.fullmatch(r"PT\d{5}", k) for k in keys)
    assert sum(1 for r in appts if not r["patient_key"]) == PLANTED["NS009"]


def test_provider_codes_are_placeholders(appts):
    assert all(re.fullmatch(r"PRV\d[A-C]", r["provider"]) for r in appts)


def test_clinics_file_has_all_clinics_and_planted_bad_rows():
    with (EX / "clinics.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["clinic"] for r in rows] == [c[0] for c in CLINICS] + ["C97", "C98", "C03"]
    assert all("(fictional)" in r["name"] for r in rows)


def test_weekdays_only_and_dates_in_range(demo_an):
    assert all(v.day.weekday() < 5 for v in demo_an.visits)
    days = [v.day for v in demo_an.visits]
    assert FIRST <= min(days) and max(days) <= LAST
    assert AS_OF == date(2026, 12, 1)


def test_status_mix(demo_an):
    t = demo_an.totals
    assert 0.05 < t["cancelled"] / t["appointments_read"] < 0.10
    assert 0.14 < t["no_shows"] / t["counted"] < 0.19


def test_visits_are_within_session_capacity_except_planted(demo_an):
    n = Counter(v.session for v in demo_an.visits)
    over = [k for k, c in n.items() if c > demo_an.clinics[k[0]].slots]
    assert len(over) == PLANTED["NS006"]


def test_hour_range(demo_an):
    assert {v.hour for v in demo_an.visits if v.hour is not None} <= set(range(8, 17))


def test_every_lead_and_hour_band_is_populated(demo_an):
    assert len(demo_an.rates["lead"]) == 5 and len(demo_an.rates["hour"]) == 4
    assert len(demo_an.rates["weekday"]) == 5


def test_every_visit_type_and_payer_appears(demo_an):
    assert len(demo_an.rates["visit-type"]) == 5
    assert {r.key for r in demo_an.rates["payer"]} >= {"Medicare", "Medicaid", "Commercial",
                                                        "Self-pay", "Other"}


def test_patients_have_repeat_visits(demo_an):
    assert demo_an.totals["counted"] / demo_an.totals["patients"] > 4


def test_loaded_example_equals_a_fresh_analysis(demo_ds, demo_an):
    again = analyze(load_dataset(EX), demo_ds.policy.as_of)
    assert again.totals == demo_an.totals and again.model.beta == demo_an.model.beta


def test_demo_is_seeded_with_an_explicit_random():
    from no_show import demo

    assert demo.SEED == 20261210
