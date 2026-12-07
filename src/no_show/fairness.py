"""Fairness checks by age band, payer and language, plus who sits in overbooked sessions
(sessions the plan books past their slot capacity).

These checks exist so the model supports outreach (reminder calls, transport help, flexible
scheduling). They are never a basis to deny or delay care.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from math import fsum

from no_show.evaluate import Scored
from no_show.model import AGE_BANDS, LANGUAGES, PAYERS, UNKNOWN, Policy
from no_show.overbook import Plan
from no_show.stats import safe_div

GROUPS: dict[str, tuple[str, Callable[[Scored], str], tuple[str, ...]]] = {
    "age-band": ("Age band", lambda s: s.visit.age_band, (*AGE_BANDS, UNKNOWN)),
    "payer": ("Payer", lambda s: s.visit.payer, (*PAYERS, UNKNOWN)),
    "language": ("Language", lambda s: s.visit.language, (*LANGUAGES, UNKNOWN)),
}

NOTE = ("Use these scores to offer reminder calls, transport help and easier rescheduling. "
        "Never use them to deny, delay or double-book care for a group. Overbooking by group "
        "is a known equity risk: patients the model rates as likely no-shows are the ones put "
        "in crowded sessions, so the exposure table below should be reviewed before any "
        "overbooking is switched on.")


@dataclass(frozen=True)
class GroupRow:
    dim: str
    key: str
    n: int
    no_shows: int
    observed: float | None
    mean_pred: float | None
    gap: float | None  # mean predicted minus observed
    flagged: float | None  # share of the group at or above the outreach threshold
    fpr: float | None  # flagged among patients who showed up
    fnr: float | None  # not flagged among patients who no-showed
    small: bool
    review: tuple[str, ...]


def _rate(num: int, den: int) -> float | None:
    return safe_div(num, den)


def group_rows(scored: list[Scored], pol: Policy) -> list[GroupRow]:
    t = pol.outreach_threshold
    all_shows = sum(1 for s in scored if not s.y)
    all_ns = len(scored) - all_shows
    all_fpr = _rate(sum(1 for s in scored if not s.y and s.p >= t), all_shows)
    all_fnr = _rate(sum(1 for s in scored if s.y and s.p < t), all_ns)
    out: list[GroupRow] = []
    for dim, (_, key, order) in GROUPS.items():
        groups: dict[str, list[Scored]] = defaultdict(list)
        for s in scored:
            groups[key(s)].append(s)
        rank = {k: i for i, k in enumerate(order)}
        for k in sorted(groups, key=lambda k: (rank.get(k, len(rank)), k)):
            rows = groups[k]
            n = len(rows)
            ns = sum(s.y for s in rows)
            shows = n - ns
            fpr = _rate(sum(1 for s in rows if not s.y and s.p >= t), shows)
            fnr = _rate(sum(1 for s in rows if s.y and s.p < t), ns)
            obs = safe_div(ns, n)
            pred = safe_div(fsum(s.p for s in rows), n)
            gap = None if obs is None or pred is None else pred - obs
            small = n < pol.min_group
            why = []
            if not small:
                if gap is not None and abs(gap) > pol.calibration_tolerance:
                    why.append("calibration")
                if fpr is not None and all_fpr is not None \
                        and abs(fpr - all_fpr) > pol.error_rate_tolerance:
                    why.append("false positive rate")
                if fnr is not None and all_fnr is not None \
                        and abs(fnr - all_fnr) > pol.error_rate_tolerance:
                    why.append("false negative rate")
            out.append(GroupRow(dim, k, n, ns, obs, pred, gap,
                                safe_div(sum(1 for s in rows if s.p >= t), n), fpr, fnr, small,
                                tuple(why)))
    return out


@dataclass(frozen=True)
class Exposure:
    dim: str
    key: str
    n: int
    in_overbooked: int  # appointments in sessions the plan books past slot capacity
    share: float | None  # in_overbooked / n
    ratio: float | None  # share divided by the all-patients share


def exposure_rows(scored: list[Scored], plans: list[Plan]) -> list[Exposure]:
    over: dict[tuple[str, date, str], bool] = {(p.clinic, p.day, p.half): p.overbooked
                                               for p in plans}
    overall = safe_div(sum(1 for s in scored if over.get(s.visit.session)), len(scored))
    out = []
    for dim, (_, key, order) in GROUPS.items():
        groups: dict[str, list[Scored]] = defaultdict(list)
        for s in scored:
            groups[key(s)].append(s)
        rank = {k: i for i, k in enumerate(order)}
        for k in sorted(groups, key=lambda k: (rank.get(k, len(rank)), k)):
            rows = groups[k]
            hit = sum(1 for s in rows if over.get(s.visit.session))
            share = safe_div(hit, len(rows))
            out.append(Exposure(dim, k, len(rows), hit, share,
                                safe_div(share, overall) if share is not None and overall
                                else None))
    return out
