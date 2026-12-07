import re

import pytest
from helpers import appt, policy, run

from no_show.html_report import hbars, line_chart, reliability, to_html
from no_show.quality import RULES
from no_show.stats import CalBin


@pytest.fixture(scope="module")
def html(demo_an):
    return to_html(demo_an)


def test_document_shell(html):
    assert html.startswith("<!doctype html>") and '<html lang="en">' in html
    assert "<title>No-show: " in html and 'name="viewport"' in html


def test_self_contained_no_external_references(html):
    assert not re.search(r"<script[^>]+src=", html)
    assert "<link" not in html and "@import" not in html
    assert not re.search(r"""(src|href)\s*=\s*["']https?:""", html)
    assert "url(http" not in html
    assert set(re.findall(r"https?://[^\s\"'<>)]+", html)) <= {"http://www.w3.org/2000/svg"}


@pytest.mark.parametrize("tab", ["overview", "rates", "model", "overbooking", "fairness",
                                 "flags"])
def test_each_tab_has_a_section_and_a_nav_link(html, tab):
    assert f'<section id="{tab}">' in html
    assert f'href="#{tab}"' in html
    assert f"'{tab}'" in html  # in the script's tab list


def test_theme_support(html):
    assert "prefers-color-scheme:dark" in html and "data-theme" in html
    assert 'id="theme"' in html and "backdrop-filter:blur" in html


def test_charts_are_inline_svg_with_labels(html):
    svgs = re.findall(r"<svg [^>]*>", html)
    assert len(svgs) >= 20
    assert all("role=\"img\"" in s and "aria-label=" in s for s in svgs)


def test_charts_and_tables_scroll_on_their_own_and_headers_have_scope(html):
    assert html.count("<svg") == html.count('<div class="scroll chart"><svg')
    assert html.count("<table") == html.count('<div class="scroll"><table')
    assert "<th>" not in html and html.count("<th ") == html.count('<th scope="col"')


def test_reliability_chart_present(html):
    assert "Reliability chart" in html and 'class="dia"' in html


def test_every_rule_in_the_rule_table(html):
    for rule in RULES:
        assert f'<td class="mono">{rule}</td>' in html


def test_flag_rows_match_flag_count(html, demo_an):
    assert html.count("<tr data-rule=") == len(demo_an.flags) == 62


def test_rule_filter_buttons(html):
    assert 'data-k="all"' in html and 'data-k="NS006"' in html


def test_equity_and_outreach_language_is_in_the_report(html):
    assert "never use them to deny" in html.lower()
    assert "equity risk" in html.lower() and "overbooking by group" in html.lower()
    assert "Poisson-binomial" in html


def test_headline_numbers_appear(html, demo_an):
    assert f"{demo_an.model.auc_test:.3f}" in html
    assert f"{demo_an.totals['counted']:,}" in html


def test_text_is_escaped():
    an = run([appt("X<1>", status="pending")], pol=policy(org_name="Test <b>&Co"))
    h = to_html(an)
    assert "Test &lt;b&gt;&amp;Co" in h and "<b>&Co" not in h
    assert "X<1>" not in h and "X&lt;1&gt;" in h


def test_report_without_a_model_says_so():
    h = to_html(run([appt("A1")]))
    assert "cannot be split" in h and "Not available" in h


def test_no_em_dash(html):
    assert chr(0x2014) not in html


def test_line_chart_basic_and_empty():
    svg = line_chart([("2026-01", 10.0), ("2026-02", 12.0)], "aria text", "unit")
    assert svg.startswith('<div class="scroll chart"><svg')
    assert "aria text" in svg and "<path" in svg
    assert "No data" in line_chart([], "a", "u")


def test_line_chart_flat_series_does_not_divide_by_zero():
    assert "<path" in line_chart([("2026-01", 5.0), ("2026-02", 5.0)], "a", "u")


def test_line_chart_single_point():
    assert "<circle" in line_chart([("2026-01", 5.0)], "a", "u")


def test_hbars_single_and_paired():
    one = hbars([("A", 0.1, None), ("B", 0.2, None)], "x")
    assert one.count("<rect") == 2 and "10.0%" in one
    two = hbars([("A", 0.1, 0.3)], "x", names=("p", "q"), sep=" to ")
    assert two.count("<rect") == 2 and "10.0% to 30.0%" in two
    assert "No data" in hbars([], "x")


def test_hbars_all_zero_values():
    assert "<rect" in hbars([("A", 0.0, None)], "x")


def test_reliability_points_and_empty():
    bins = [CalBin(1, 10, 0.1, 0.08), CalBin(2, 10, 0.3, 0.35)]
    svg = reliability(bins)
    assert svg.count("<circle") == 2 and "perfect calibration" in svg
    assert "No data" in reliability([])
