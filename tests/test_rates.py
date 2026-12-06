import pytest
from helpers import visit

from no_show import rates as rt
from no_show.model import WEEKDAYS

DAYS = rt.DIMENSIONS


def sample():
    from datetime import date

    out = []
    for i in range(30):
        out.append(visit(f"V{i}", day=date(2026, 1, 5 + i % 5), clinic=("C1", "C2")[i % 2],
                         status="no_show" if i % 3 == 0 else "completed",
                         payer=("Medicare", "Medicaid", "Commercial")[i % 3],
                         lead=(2, 6, 10, 20, 40)[i % 5], hour=(8, 10, 12, 15)[i % 4]))
    return out


def test_rate_rows_counts_and_rates():
    rows = rt.by(sample(), "clinic")
    assert [r.key for r in rows] == ["C1", "C2"]
    assert sum(r.n for r in rows) == 30 and sum(r.no_shows for r in rows) == 10
    for r in rows:
        assert r.rate == r.no_shows / r.n


def test_overall_row():
    o = rt.overall_row(sample())
    assert (o.n, o.no_shows, o.share, o.lift) == (30, 10, 1.0, 1.0)
    assert o.rate == pytest.approx(10 / 30) and o.lo < o.rate < o.hi


def test_overall_row_empty():
    o = rt.overall_row([])
    assert o.n == 0 and o.rate is None and o.share is None


def test_lift_is_rate_over_overall_rate():
    rows = rt.by(sample(), "payer")
    overall = 10 / 30
    for r in rows:
        assert r.lift == pytest.approx(r.rate / overall)


def test_shares_sum_to_one():
    for dim in DAYS:
        assert sum(r.share for r in rt.by(sample(), dim)) == pytest.approx(1.0)


def test_weekday_order_is_calendar_order():
    keys = [r.key for r in rt.by(sample(), "weekday")]
    assert keys == [d for d in WEEKDAYS if d in keys]


def test_lead_order_is_banded_order():
    assert [r.key for r in rt.by(sample(), "lead")] == \
        ["0-3 days", "4-7 days", "8-14 days", "15-30 days", "31+ days"]


def test_hour_order():
    assert [r.key for r in rt.by(sample(), "hour")] == \
        ["Before 9", "9-11", "12-13", "14 or later"]


def test_unlisted_keys_sort_after_ordered_ones_alphabetically():
    rows = rt.rate_rows([visit("a", payer="Zed"), visit("b", payer="Alpha"),
                         visit("c", payer="Medicare")], lambda v: v.payer, ("Medicare",))
    assert [r.key for r in rows] == ["Medicare", "Alpha", "Zed"]


@pytest.mark.parametrize("dim", list(DAYS))
def test_every_dimension_runs_and_conserves_counts(dim):
    rows = rt.by(sample(), dim)
    assert sum(r.n for r in rows) == 30 and sum(r.no_shows for r in rows) == 10


@pytest.mark.parametrize("dim", list(DAYS))
def test_interval_brackets_rate(dim):
    for r in rt.by(sample(), dim):
        assert r.lo <= r.rate <= r.hi


def test_zero_no_show_group_has_zero_rate_and_lift():
    rows = rt.rate_rows([visit("a"), visit("b", status="no_show", clinic="C2")],
                        lambda v: v.clinic)
    assert rows[0].rate == 0.0 and rows[0].lift == 0.0


def test_dimension_names_cover_the_spec():
    assert {"clinic", "provider", "weekday", "hour", "lead", "visit-type", "payer", "prior"} \
        <= set(DAYS)


def test_demo_prior_history_is_monotone(demo_an):
    r = {x.key: x.rate for x in demo_an.rates["prior"]}
    assert r["No prior no-shows"] < r["1 prior no-show"] < r["2+ prior no-shows"]


def test_demo_lead_time_is_monotone(demo_an):
    rates = [r.rate for r in demo_an.rates["lead"]]
    assert rates == sorted(rates)


def test_demo_payer_ordering(demo_an):
    r = {x.key: x.rate for x in demo_an.rates["payer"]}
    assert r["Medicare"] < r["Commercial"] < r["Medicaid"] < r["Self-pay"]


def test_demo_behavioral_health_is_highest_clinic(demo_an):
    top = max(demo_an.rates["clinic"], key=lambda r: r.rate)
    assert top.key == "C06"
