"""README claims are backed by real output: hand-worked numbers, sample block, links."""

import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
from helpers import appt, visit

from no_show.cli import build_parser
from no_show.features import add_history
from no_show.model import Policy
from no_show.overbook import expected_idle_overflow, recommend_extra
from no_show.quality import LEFT_OUT_RULES, RULES
from no_show.reports import to_text
from no_show.stats import auc, brier, pb_pmf, wilson

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
FLAT = " ".join(README.split())

ALLOWED_URLS: set[str] = set()
ALLOWED_PREFIXES = ("https://github.com/chasebuilds/", "https://img.shields.io/",
                    "https://chasebuilds.github.io/")


def test_first_line():
    assert README.splitlines()[0] == "# no-show"


def test_badge_line_is_second_block():
    badge = README.split("\n\n")[1]
    assert badge.startswith("[![ci](https://github.com/chasebuilds/no-show/actions/workflows/"
                            "ci.yml/badge.svg)](https://github.com/chasebuilds/no-show/actions)")
    assert "python-3.11%2B-blue" in badge and "license-MIT-green" in badge


def test_top_section_order():
    order = ["**Who it's for:**", "**All data in this repository is synthetic.**",
             "**Responsible use.**",
             "![Overview of the no-show report, light theme](docs/overview-light.png)",
             "![Overbooking plan, dark theme](docs/overbooking-dark.png)",
             "[Live example report](https://chasebuilds.github.io/no-show/example-report.html)",
             "## What it answers"]
    at_ = [README.index(s) for s in order]
    assert at_ == sorted(at_)


@pytest.mark.parametrize("heading", [
    "## What it answers", "## Quickstart", "## Input", "## Policy file",
    "## How the measures are built", "## Flags", "## Hand-worked examples", "## Sample output",
    "## Development", "## Honest limits", "## License"])
def test_sections_present(heading):
    assert f"\n{heading}\n" in README


@pytest.mark.parametrize("name", ["case-mix", "hai-rates", "ed-flow", "bed-census"])
def test_related_line_links_sibling_repos(name):
    assert f"[{name}](https://github.com/chasebuilds/{name})" in FLAT
    assert "- Related: " in README


@pytest.mark.parametrize("png", ["docs/overview-light.png", "docs/overbooking-dark.png"])
def test_screenshots_exist_and_are_real_images(png):
    data = (ROOT / png).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 50_000


def test_only_the_two_documented_screenshots_exist():
    assert sorted(p.name for p in (ROOT / "docs").glob("*.png")) == \
        ["overbooking-dark.png", "overview-light.png"]


def test_what_it_answers_has_four_to_six_questions():
    sec = README.split("## What it answers")[1].split("\n\n- Stdlib")[0]
    questions = [ln for ln in sec.splitlines() if ln.startswith("- ") and "?" in ln]
    assert 4 <= len(questions) <= 6


def test_auc_example():
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert "3 / 4 = **0.75**" in FLAT


def test_brier_example():
    assert brier([0.2, 0.8], [1, 1]) == pytest.approx(0.34)
    assert "(0.64 + 0.04) / 2 = **0.34**" in FLAT


def test_poisson_binomial_example():
    assert pb_pmf([0.5] * 3) == pytest.approx([0.125, 0.375, 0.375, 0.125])
    idle, over, p = expected_idle_overflow([0.5] * 3, 2)
    assert (idle, over, p) == pytest.approx((0.625, 0.125, 0.125))
    for s in ("0.125, 0.375, 0.375, 0.125", "2 x 0.125 + 1 x 0.375 = **0.625**",
              "1 x 0.125 = **0.125**", "chance of any overflow patient is **0.125**"):
        assert s in FLAT, s


def test_extra_bookings_example():
    shows = [0.85] * 10
    assert recommend_extra(shows, 0.85, 10, 0.25, 8) == 1
    idle, over, _ = expected_idle_overflow(shows + [0.85], 10)
    assert (round(over, 3), round(idle, 3)) == (0.167, 0.817)
    assert round(expected_idle_overflow(shows + [0.85] * 2, 10)[1], 3) == 0.586
    for s in ("is **1** (expected overflow 0.167, expected idle slots 0.817)",
              "expected overflow to 0.586"):
        assert s in FLAT, s


def test_idle_minus_overflow_example():
    idle, over, _ = expected_idle_overflow([0.5] * 3, 2)
    assert idle - over == pytest.approx(0.5) == pytest.approx(2 - 1.5)
    assert "0.625 - 0.125 = 2 - 1.5 = **0.5**" in FLAT


def test_wilson_example():
    lo, hi = wilson(50, 100)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (40.4, 59.6)
    assert "**40.4% to 59.6%**" in FLAT


def test_prior_history_example():
    vs = [visit(f"V{i}", day=date(2026, 1, 1) + timedelta(days=i), status=s, row=i + 2)
          for i, s in enumerate(["completed", "no_show", "no_show", "completed"])]
    bands = [v.prior for v in add_history(vs)]
    assert bands == ["New patient", "No prior no-shows", "1 prior no-show",
                     "2+ prior no-shows"]
    assert "prior bands New patient, No prior no-shows, 1 prior no-show" in FLAT
    assert "fourth appointment is in the 2+ prior no-shows band" in FLAT


def test_demo_what_it_answers_numbers(demo_an):
    an, t, m, o = demo_an, demo_an.totals, demo_an.model, demo_an.overall
    r = {d: {x.key: x for x in rows} for d, rows in an.rates.items()}
    assert (round(100 * o.rate, 1), t["counted"], t["no_shows"]) == (16.3, 14446, 2355)
    assert round(100 * r["lead"]["0-3 days"].rate, 1) == 9.1
    assert round(100 * r["lead"]["31+ days"].rate, 1) == 26.6
    assert round(100 * r["prior"]["2+ prior no-shows"].rate, 1) == 29.2
    assert round(100 * r["prior"]["No prior no-shows"].rate, 1) == 10.0
    assert round(100 * r["payer"]["Medicaid"].rate, 1) == 21.6
    assert round(100 * r["payer"]["Medicare"].rate, 1) == 10.3
    assert round(100 * r["clinic"]["C06"].rate, 1) == 22.2
    assert round(100 * r["clinic"]["C04"].rate, 1) == 12.8
    assert (m.n_train, m.n_test, str(m.split)) == (10859, 3587, "2026-09-01")
    assert (round(m.auc_test, 3), round(m.auc_train, 3)) == (0.716, 0.695)
    assert (round(m.brier_test, 4), round(m.brier_reference, 4)) == (0.1263, 0.1388)
    d8 = m.calibration[7]
    assert (round(100 * d8.mean_pred, 1), round(100 * d8.observed, 1)) == (25.7, 19.5)
    p = an.plan_total
    assert (p.extra, p.sessions_with_extra, p.sessions_overbooked, p.sessions) == \
        (952, 397, 173, 468)
    assert (round(p.idle0), round(p.idle), round(p.over0, 1), round(p.over, 1)) == \
        (1462, 678, 0.1, 10.8)
    assert (an.policy.max_extra, an.policy.overbook_threshold) == (4, 0.10)
    g = {(x.dim, x.key): x for x in an.groups}
    assert round(100 * g[("age-band", "65+")].gap, 1) == 5.3
    assert round(100 * g[("payer", "Medicare")].gap, 1) == 4.8
    assert round(100 * g[("payer", "Self-pay")].fpr, 1) == 43.6
    assert g[("payer", "Self-pay")].review == ("false positive rate",)
    assert [t["appointments_read"], t["counted"], t["left_out"], t["cancelled"]] == \
        [15586, 14446, 34, 1106]
    assert [t["flags"], t["errors"], t["warnings"]] == [62, 31, 31]
    for s in ("16.3% of 14,446 counted appointments (2,355 no-shows)",
              "9.1% at 0-3 days, 26.6% at 31+ days",
              "miss 29.2% of visits against 10.0% for patients with prior visits and no no-shows",
              "Medicaid is 21.6% against 10.3% for Medicare",
              "Behavioral Health (C06) is 22.2% against 12.8% in Cardiology (C04)",
              "Fit on 10,859 appointments before 2026-09-01, scored on 3,587",
              "AUC 0.716 (0.695 on the training rows)",
              "Brier score 0.1263 against 0.1388",
              "predicts 25.7% in the eighth decile where 19.5% no-showed",
              "952 extra bookings across 397 of 468 test sessions, at most 4 per session",
              "at most 0.10 expected overflow patients per session",
              "Expected idle slots fall from 1,462 to 678",
              "expected overflow rises from 0.1 to 10.8 patients",
              "patients 65 and older (+5.3 points) and Medicare patients (+4.8 points)",
              "Self-pay patients get a false positive rate of 43.6%",
              "15,586 appointments were read, 14,446 counted, 34 left out and 1,106 cancelled",
              "62 flags (31 error, 31 warning) cover every rule"):
        assert s in FLAT, s


def test_demo_totals_line_in_hand_examples():
    for s in ("The no-show rate is **16.3%**, the AUC **0.716**", "**0.1263**",
              "adds **952** extra bookings", "62 flags, with every rule firing"):
        assert s in FLAT, s


def test_sample_output_matches_real_report(demo_an):
    m = re.search(r"<!-- sample-start -->\n```text\n(.*?)```\n<!-- sample-end -->", README, re.S)
    assert m, "sample block missing"
    assert to_text(demo_an).startswith(m.group(1))


def test_policy_block_matches_demo_policy():
    text = (ROOT / "examples" / "demo" / "policy.toml").read_text(encoding="utf-8")
    block = re.search(r"## Policy file\n\n```toml\n(.*?)```", README, re.S).group(1)
    assert block == text


@pytest.mark.parametrize("rule", list(RULES))
def test_flag_table_lists_every_rule_with_the_right_severity(rule):
    title, sev = RULES[rule]
    m = re.search(rf"\| {rule} \| (.*?) \| (error|warning) \| (yes|no) \|", README)
    assert m and m.group(1) == title and m.group(2) == sev
    assert m.group(3) == ("yes" if rule in LEFT_OUT_RULES else "no")


def test_rule_range_stated():
    assert "`NS001` to `NS014`" in README and len(RULES) == 14


def test_urls_are_allowlisted():
    urls = re.findall(r"https?://[^\s)\]>\"'`]+", README)
    assert urls
    for url in urls:
        assert url in ALLOWED_URLS or url.startswith(ALLOWED_PREFIXES), url


def test_quickstart_commands_exist():
    parser = build_parser()
    cmds = set(parser._subparsers._group_actions[0].choices)
    block = README.split("## Quickstart")[1].split("```sh")[1].split("```")[0]
    used = set(re.findall(r"^no-show (\w+)", block, re.M))
    assert used == cmds


@pytest.mark.parametrize("phrase", [
    "synthetic data only", "not a verdict on a person", "equity risk",
    "expectations, not guarantees",
    "not a reporting or compliance", "not affiliated", "not medical, legal or compliance advice",
    "prediction is not causation", "leaves out payer, age and language on purpose"])
def test_honest_limits_content(phrase):
    limits = " ".join(README.split("## Honest limits")[1].split("## License")[0].lower().split())
    assert phrase in limits


def test_synthetic_and_no_phi_stated():
    assert "All data in this repository is synthetic" in FLAT
    assert "no real patient" in FLAT.lower() and "protected health information (PHI)" in FLAT


def test_responsible_use_note():
    sec = FLAT.split("**Responsible use.**")[1].split("![")[0]
    assert "support outreach" in sec and "never be used to deny, delay or double-book care" in sec
    assert "Overbooking by group is a known equity risk" in sec


@pytest.mark.parametrize("word", ["hometown", "my school", "university", "college", "my family",
                                  "athlet", "varsity"])
def test_no_personal_context_in_readme(word):
    assert word not in README.lower()


def test_relative_links_resolve():
    for target in re.findall(r"\]\(([^)#:]+)\)", README):
        assert (ROOT / target).exists(), target


def test_readme_defaults_match_policy_defaults():
    d = Policy()
    assert (d.max_age, d.test_months, d.overbook_threshold, d.max_extra) == (110, 3, 0.25, 3)
    assert "`threshold` 0.25" in README and "`max_extra` 3" in README
    for s in ("max_age = 110", "ridge = 1.0", "min_group = 100", "outreach_threshold = 0.20"):
        assert s in README


def test_wording_uses_flags_and_review():
    assert "flag" in README.lower() and "review" in README.lower()


def test_example_appt_helper_is_synthetic():
    assert appt("A1").appointment_id == "A1"


def test_stated_test_count_is_not_more_than_the_suite_holds():
    m = re.search(r"The suite has (\d+) tests", README)
    assert m, "test count missing from the Development section"
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    n = int(re.search(r"(\d+) tests? collected", out).group(1))
    assert n >= int(m.group(1)) >= 500
