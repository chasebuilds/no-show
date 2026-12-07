"""Overbooking simulator: exact Poisson-binomial distribution of arrivals per session."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import fsum

from no_show.evaluate import Scored
from no_show.model import Clinic, Policy
from no_show.stats import pb_pmf


def expected_idle_overflow(shows: list[float], slots: int) -> tuple[float, float, float]:
    """(expected idle slots, expected overflow patients, P(at least one overflow patient)).

    `shows` are the probabilities that each booked patient arrives. The number of arrivals
    follows the exact Poisson-binomial distribution; nothing is simulated.
    """
    pmf = pb_pmf(shows)
    idle = fsum((slots - s) * m for s, m in enumerate(pmf) if s < slots)
    over = fsum((s - slots) * m for s, m in enumerate(pmf) if s > slots)
    p_over = fsum(m for s, m in enumerate(pmf) if s > slots)
    return idle, over, p_over


def recommend_extra(shows: list[float], extra_show: float, slots: int, threshold: float,
                    max_extra: int) -> int:
    """The most extra bookings (0..max_extra) that keep expected overflow at or under threshold.

    Expected overflow only grows as bookings are added, so the scan stops at the first miss.
    Extra patients are assumed to arrive with probability `extra_show`.
    """
    best = 0
    for x in range(1, max_extra + 1):
        _, over, _ = expected_idle_overflow(shows + [extra_show] * x, slots)
        if over > threshold + 1e-12:
            break
        best = x
    return best


@dataclass(frozen=True)
class Plan:
    clinic: str
    day: date
    half: str
    slots: int
    booked: int
    mean_show: float
    extra: int
    idle0: float
    over0: float
    p_over0: float
    idle: float
    over: float
    p_over: float
    actual_shows: int

    @property
    def overbooked(self) -> bool:
        """True when the plan books more patients than the session has slots.

        Extra bookings that only fill open slots (booked below capacity) are not overbooking:
        nobody can be left without a slot by them.
        """
        return self.booked + self.extra > self.slots

    @property
    def actual_idle(self) -> int:
        return max(0, self.slots - self.actual_shows)

    @property
    def actual_over(self) -> int:
        return max(0, self.actual_shows - self.slots)


def plan_sessions(scored: list[Scored], clinics: dict[str, Clinic],
                  extra_show: dict[str, float], pol: Policy) -> list[Plan]:
    """One plan per clinic session in the scored (test) rows."""
    groups: dict[tuple[str, date, str], list[Scored]] = defaultdict(list)
    for s in scored:
        groups[s.visit.session].append(s)
    plans = []
    for key in sorted(groups, key=lambda k: (k[1], k[0], k[2])):
        rows = groups[key]
        slots = clinics[key[0]].slots or 0
        shows = [1 - s.p for s in rows]
        ex = extra_show[key[0]]
        x = recommend_extra(shows, ex, slots, pol.overbook_threshold, pol.max_extra)
        i0, o0, p0 = expected_idle_overflow(shows, slots)
        i1, o1, p1 = expected_idle_overflow(shows + [ex] * x, slots)
        plans.append(Plan(key[0], key[1], key[2], slots, len(rows), fsum(shows) / len(shows),
                          x, i0, o0, p0, i1, o1, p1,
                          sum(1 for s in rows if not s.visit.no_show)))
    return plans


@dataclass(frozen=True)
class ClinicPlan:
    clinic: str
    sessions: int
    booked: int
    slots: int
    extra: int
    idle0: float
    over0: float
    idle: float
    over: float
    sessions_with_extra: int  # sessions where the plan adds any booking
    sessions_overbooked: int  # sessions the plan books past their slot capacity
    actual_idle: int
    actual_over: int


def by_clinic(plans: list[Plan]) -> list[ClinicPlan]:
    groups: dict[str, list[Plan]] = defaultdict(list)
    for p in plans:
        groups[p.clinic].append(p)
    out = []
    for c in sorted(groups):
        ps = groups[c]
        out.append(ClinicPlan(
            c, len(ps), sum(p.booked for p in ps), sum(p.slots for p in ps),
            sum(p.extra for p in ps), fsum(p.idle0 for p in ps), fsum(p.over0 for p in ps),
            fsum(p.idle for p in ps), fsum(p.over for p in ps),
            sum(1 for p in ps if p.extra > 0), sum(1 for p in ps if p.overbooked),
            sum(p.actual_idle for p in ps),
            sum(p.actual_over for p in ps)))
    return out


def total(plans: list[Plan]) -> ClinicPlan:
    rows = by_clinic(plans)
    return ClinicPlan(
        "All", sum(r.sessions for r in rows), sum(r.booked for r in rows),
        sum(r.slots for r in rows), sum(r.extra for r in rows), fsum(r.idle0 for r in rows),
        fsum(r.over0 for r in rows), fsum(r.idle for r in rows), fsum(r.over for r in rows),
        sum(r.sessions_with_extra for r in rows), sum(r.sessions_overbooked for r in rows),
        sum(r.actual_idle for r in rows),
        sum(r.actual_over for r in rows))
