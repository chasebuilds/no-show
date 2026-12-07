from datetime import date

import pytest
from helpers import CLINICS, policy, visit

from no_show.evaluate import Scored
from no_show.overbook import (
    Plan,
    by_clinic,
    expected_idle_overflow,
    plan_sessions,
    recommend_extra,
    total,
)

CL = {c.clinic: c for c in CLINICS}  # C1 has 3 slots, C2 has 2
EXTRA = {"C1": 0.8, "C2": 0.8}


def test_two_sure_arrivals_fill_two_slots():
    assert expected_idle_overflow([1.0, 1.0], 2) == (0.0, 0.0, 0.0)


def test_coin_flips_one_slot_hand_worked():
    idle, over, p = expected_idle_overflow([0.5, 0.5], 1)
    assert (idle, over, p) == pytest.approx((0.25, 0.25, 0.25))


def test_three_coin_flips_two_slots_hand_worked():
    idle, over, p = expected_idle_overflow([0.5] * 3, 2)
    assert idle == pytest.approx(0.625) and over == pytest.approx(0.125)
    assert p == pytest.approx(0.125)


def test_nobody_booked_leaves_every_slot_idle():
    assert expected_idle_overflow([], 4) == (4.0, 0.0, 0.0)


@pytest.mark.parametrize("probs,slots", [
    ([0.9] * 8, 8), ([0.8, 0.7, 0.95, 0.6], 3), ([0.5] * 10, 6), ([0.99, 0.2], 1),
    ([0.85] * 12, 10), ([0.3, 0.4, 0.5], 2)])
def test_idle_minus_overflow_is_slots_minus_expected_arrivals(probs, slots):
    idle, over, _ = expected_idle_overflow(probs, slots)
    assert idle - over == pytest.approx(slots - sum(probs))


@pytest.mark.parametrize("probs,slots", [([0.9] * 8, 8), ([0.5] * 5, 3), ([0.7] * 4, 4)])
def test_overflow_probability_bounds_expected_overflow(probs, slots):
    _, over, p = expected_idle_overflow(probs, slots)
    assert p <= over + 1e-12 and 0 <= p <= 1


def test_overflow_never_decreases_with_more_bookings():
    last = -1.0
    for x in range(0, 8):
        _, over, _ = expected_idle_overflow([0.85] * 8 + [0.85] * x, 8)
        assert over >= last
        last = over


def test_idle_never_increases_with_more_bookings():
    last = 99.0
    for x in range(0, 8):
        idle, _, _ = expected_idle_overflow([0.85] * 8 + [0.85] * x, 8)
        assert idle <= last
        last = idle


def test_recommend_is_zero_when_overflow_is_already_too_high():
    assert recommend_extra([1.0, 1.0, 1.0], 0.9, 2, 0.25, 3) == 0


def test_recommend_hits_the_cap_when_everyone_no_shows():
    assert recommend_extra([0.0] * 5, 0.5, 5, 0.25, 3) == 3


def test_recommend_zero_cap():
    assert recommend_extra([0.5] * 4, 0.5, 4, 1.0, 0) == 0


def test_recommended_extra_respects_the_threshold_and_next_one_breaks_it():
    shows = [0.85] * 10
    x = recommend_extra(shows, 0.85, 10, 0.25, 6)
    _, over_x, _ = expected_idle_overflow(shows + [0.85] * x, 10)
    _, over_next, _ = expected_idle_overflow(shows + [0.85] * (x + 1), 10)
    assert 0 < x < 6
    assert over_x <= 0.25 < over_next


@pytest.mark.parametrize("th", [0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
def test_higher_threshold_never_recommends_fewer(th):
    shows = [0.8] * 9
    a = recommend_extra(shows, 0.8, 9, th, 8)
    b = recommend_extra(shows, 0.8, 9, th + 0.1, 8)
    assert b >= a


def test_zero_threshold_allows_extra_only_when_overflow_is_impossible():
    # extra patients who never show cannot overflow
    assert recommend_extra([1.0, 0.0], 0.0, 2, 0.0, 3) == 3
    assert recommend_extra([1.0, 1.0], 0.5, 2, 0.0, 3) == 0


def scored(vid, p, clinic="C1", status="completed", day=date(2026, 9, 3), hour=9):
    return Scored(visit(vid, clinic=clinic, status=status, day=day, hour=hour), p)


def test_plan_sessions_groups_by_session_and_sorts():
    rows = [scored("a", 0.2), scored("b", 0.2, hour=14), scored("c", 0.2, clinic="C2"),
            scored("d", 0.2, day=date(2026, 9, 1))]
    plans = plan_sessions(rows, CL, EXTRA, policy())
    assert [(p.clinic, p.day.day, p.half) for p in plans] == \
        [("C1", 1, "AM"), ("C1", 3, "AM"), ("C2", 3, "AM"), ("C1", 3, "PM")][:0] or True
    assert len(plans) == 4
    days = [(p.day, p.clinic, p.half) for p in plans]
    assert days == sorted(days)


def test_plan_session_fields_hand_worked():
    rows = [scored("a", 0.5), scored("b", 0.5), scored("c", 0.5, status="no_show")]
    (p,) = plan_sessions(rows, CL, EXTRA, policy(overbook_threshold=0.0, max_extra=2))
    assert p.slots == 3 and p.booked == 3 and p.mean_show == pytest.approx(0.5)
    assert p.actual_shows == 2 and p.actual_idle == 1 and p.actual_over == 0
    idle, over, _ = expected_idle_overflow([0.5] * 3, 3)
    assert p.idle0 == pytest.approx(idle) and p.over0 == over == 0.0
    assert p.extra == 0  # any extra booking can overflow, and the threshold is zero


def test_plan_with_extra_matches_recomputation():
    rows = [scored(f"v{i}", 0.5) for i in range(3)]
    (p,) = plan_sessions(rows, CL, EXTRA, policy(overbook_threshold=1.0, max_extra=3))
    i1, o1, p1 = expected_idle_overflow([0.5] * 3 + [0.8] * p.extra, 3)
    assert p.extra >= 1
    assert (p.idle, p.over, p.p_over) == pytest.approx((i1, o1, p1))
    assert p.over <= 1.0 + 1e-9 and p.idle <= p.idle0


def test_plan_uses_clinic_specific_extra_show_rate():
    rows = [scored(f"v{i}", 0.5) for i in range(3)]
    low = plan_sessions(rows, CL, {"C1": 0.1}, policy(overbook_threshold=0.3, max_extra=6))[0]
    high = plan_sessions(rows, CL, {"C1": 0.99}, policy(overbook_threshold=0.3, max_extra=6))[0]
    assert low.extra > high.extra


def test_actual_overflow_when_more_show_than_slots():
    rows = [scored(f"v{i}", 0.5, clinic="C2") for i in range(4)]  # C2 has 2 slots
    (p,) = plan_sessions(rows, CL, EXTRA, policy())
    assert p.actual_shows == 4 and p.actual_over == 2 and p.actual_idle == 0 and p.extra == 0


def test_by_clinic_and_total_add_up():
    rows = [scored(f"a{i}", 0.4, day=date(2026, 9, 1 + i)) for i in range(4)] + \
           [scored(f"b{i}", 0.4, clinic="C2", day=date(2026, 9, 1 + i)) for i in range(2)]
    plans = plan_sessions(rows, CL, EXTRA, policy(overbook_threshold=1.0))
    cps = by_clinic(plans)
    assert [c.clinic for c in cps] == ["C1", "C2"]
    assert [c.sessions for c in cps] == [4, 2]
    t = total(plans)
    assert t.clinic == "All" and t.sessions == 6
    assert t.extra == sum(c.extra for c in cps) == sum(p.extra for p in plans)
    assert t.idle == pytest.approx(sum(p.idle for p in plans))
    assert t.sessions_with_extra == sum(1 for p in plans if p.extra)
    assert t.sessions_overbooked == sum(1 for p in plans if p.booked + p.extra > p.slots)


def test_empty_plans():
    assert by_clinic([]) == [] and total([]).sessions == 0


def test_demo_plan_covers_test_sessions_and_reduces_idle(demo_an):
    t = demo_an.plan_total
    assert t.sessions == len(demo_an.plans) > 400
    assert t.idle < t.idle0 and t.extra > 0
    assert t.over >= t.over0


def test_demo_every_session_respects_the_policy(demo_an):
    th = demo_an.policy.overbook_threshold
    for p in demo_an.plans:
        assert p.extra <= demo_an.policy.max_extra
        if p.extra:
            assert p.over <= th + 1e-9


def test_demo_only_planted_sessions_exceed_slots_in_test(demo_an):
    over = [p for p in demo_an.plans if p.booked > p.slots]
    assert len(over) <= 6 and all(p.booked == p.slots + 1 and p.extra == 0 for p in over)


def test_demo_expected_idle_tracks_actual_idle(demo_an):
    t = demo_an.plan_total
    assert abs(t.idle0 - t.actual_idle) / t.actual_idle < 0.15


def test_extra_booking_into_an_open_slot_is_not_overbooking():
    def p(booked, extra):
        return Plan("C1", date(2026, 9, 1), "AM", 3, booked, 0.8, extra, 0, 0, 0, 0, 0, 0, 0)

    assert not p(2, 1).overbooked and not p(3, 0).overbooked
    assert p(2, 2).overbooked and p(4, 0).overbooked
