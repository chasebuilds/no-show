import csv
import io
import json
import re

import pytest
from helpers import appt, run

from no_show import reports as rp
from no_show.model import Flag
from no_show.quality import RULES


def rows(text):
    return list(csv.reader(io.StringIO(text)))


@pytest.fixture(scope="module")
def text(demo_an):
    return rp.to_text(demo_an)


def test_text_report_sections(text):
    for s in ("Summary", "No-show rate by clinic", "No-show rate by lead time",
              "No-show rate by prior no-show history", "Calibration of the model",
              "Overbooking plan on the test period", "Fairness: calibration",
              "Share of each group's appointments", "Flags (62)"):
        assert s in text


def test_text_report_states_synthetic_and_outreach(text):
    assert "Synthetic data only" in text and "never for denying care" in text


def test_text_report_numbers_match_analysis(text, demo_an):
    assert f"{demo_an.totals['counted']:,}" in text
    assert f"{demo_an.model.auc_test:.3f}" in text


def test_text_limit_cuts_rows_and_zero_means_all(demo_an):
    short = rp.to_text(demo_an, 3)
    full = rp.to_text(demo_an, 0)
    assert "more (use the flags command)" in short and "more (use the flags command)" not in full
    assert len(short) < len(full)


def test_text_report_has_no_trailing_spaces_or_tabs(text):
    assert all(line == line.rstrip() for line in text.splitlines())
    assert "\t" not in text


def test_json_is_valid_and_structured(demo_an):
    d = json.loads(rp.to_json(demo_an))
    assert d["synthetic"] is True and d["totals"]["flags"] == 62
    assert set(d["rules"]) == set(RULES)
    assert d["model"]["auc_test"] == round(demo_an.model.auc_test, rp.JSON_DECIMALS)
    assert len(d["model"]["calibration"]) == 10
    assert d["overbooking"]["total"]["extra_bookings"] == demo_an.plan_total.extra
    assert set(d["rates"]) >= {"clinic", "lead", "prior"}
    assert len(d["flags"]) == 62


def test_json_model_is_null_when_not_fitted():
    d = json.loads(rp.to_json(run([appt("A1")])))
    assert d["model"] is None and d["fairness"]["groups"] == []
    assert d["overbooking"]["total"] is None


def test_rates_csv_all_and_filtered(demo_an):
    allr = rows(rp.rates_csv(demo_an))
    assert allr[0] == ["dimension", "key", "appointments", "no_shows", "rate", "ci_low",
                       "ci_high", "share", "lift"]
    assert {r[0] for r in allr[1:]} == set(demo_an.rates)
    only = rows(rp.rates_csv(demo_an, ["payer"]))
    assert {r[0] for r in only[1:]} == {"payer"}


def test_calibration_and_coefficients_csv(demo_an):
    cal = rows(rp.calibration_csv(demo_an.model))
    assert cal[0] == ["bin", "appointments", "mean_predicted", "observed", "gap"]
    assert len(cal) == 11
    co = rows(rp.coefficients_csv(demo_an.model))
    assert co[1][0] == "intercept" and co[1][2] == ""
    assert len(co) == 1 + len(demo_an.model.beta)


def test_model_csvs_are_header_only_without_a_model():
    assert len(rows(rp.calibration_csv(None))) == 1
    assert len(rows(rp.coefficients_csv(None))) == 1
    assert len(rows(rp.scores_csv(None))) == 1


def test_scores_csv_has_one_row_per_test_appointment(demo_an):
    assert len(rows(rp.scores_csv(demo_an.model))) == demo_an.model.n_test + 1


def test_overbooking_csvs(demo_an):
    s = rows(rp.overbook_sessions_csv(demo_an.plans))
    assert len(s) == len(demo_an.plans) + 1 and "extra" in s[0]
    c = rows(rp.overbook_clinics_csv(demo_an))
    assert c[-1][0] == "All" and len(c) == 1 + len(demo_an.clinic_plans) + 1


def test_fairness_and_exposure_csv(demo_an):
    f = rows(rp.fairness_csv(demo_an))
    assert f[0][:3] == ["group", "key", "appointments"] and len(f) == len(demo_an.groups) + 1
    e = rows(rp.exposure_csv(demo_an))
    assert len(e) == len(demo_an.exposure) + 1


def test_flags_text_and_csv():
    fl = [Flag("NS002", "error", "appointments", 5, "APT1", "status is blank", "NS002-001")]
    assert "NS002-001" in rp.flags_text(fl) and "appointments:5" in rp.flags_text(fl)
    assert rp.flags_text([]) == "No flags.\n"
    assert rows(rp.flags_csv(fl))[1] == ["NS002-001", "NS002", "error", "appointments", "5",
                                         "APT1", "status is blank"]
    assert "1 more" in rp.flags_text(fl * 3, 2)


def test_flag_dict_keys():
    f = Flag("NS002", "error", "appointments", 5, "APT1", "m", "NS002-001")
    assert list(rp.flag_dict(f)) == ["id", "rule", "severity", "source", "row", "subject",
                                     "message"]


def test_table_alignment():
    t = rp.table(["A", "Bee"], [["x", "1"], ["yy", "22"]])
    assert t == ["  A   Bee", "  x     1", "  yy   22"]


def test_group_line_marks_small_and_review(demo_an):
    small = next(g for g in demo_an.groups if g.small)
    assert rp.group_line(small)[-1] == "too small"
    flagged = next(g for g in demo_an.groups if g.review)
    assert rp.group_line(flagged)[-1] == ", ".join(flagged.review)


def test_tidy_rounds_floats_and_drops_negative_zero():
    got = rp.tidy({"a": 0.12634445092375474, "b": [-1e-17, 2, True, None, "x"], "c": (1.5,)})
    assert got == {"a": 0.1263444509, "b": [0.0, 2, True, None, "x"], "c": [1.5]}
    assert json.dumps(rp.tidy(-0.0)) == "0.0"


def test_json_floats_stop_at_ten_decimals(demo_an):
    for m in re.finditer(r"-?\d+\.(\d+)", rp.to_json(demo_an)):
        assert len(m.group(1)) <= rp.JSON_DECIMALS, m.group(0)


def test_text_report_without_a_model_still_renders():
    out = rp.to_text(run([appt("A1")]))
    assert "no-show report" in out and "Calibration" not in out
