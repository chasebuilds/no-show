"""No-show rates by clinic, provider, weekday, hour, lead time, visit type, payer and more."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from no_show.model import (
    AGE_BANDS,
    HOUR_BANDS,
    LANGUAGES,
    LEAD_BANDS,
    PAYERS,
    PRIOR_BANDS,
    UNKNOWN,
    WEEKDAYS,
    Visit,
)
from no_show.stats import safe_div, wilson


@dataclass(frozen=True)
class Row:
    key: str
    n: int
    no_shows: int
    rate: float | None
    lo: float | None
    hi: float | None
    share: float | None
    lift: float | None  # rate divided by the overall rate


DIMENSIONS: dict[str, tuple[str, Callable[[Visit], str], tuple[str, ...]]] = {
    "clinic": ("Clinic", lambda v: v.clinic, ()),
    "provider": ("Provider", lambda v: v.provider, ()),
    "weekday": ("Weekday", lambda v: v.weekday, WEEKDAYS),
    "hour": ("Hour of day", lambda v: v.hour_band, HOUR_BANDS),
    "lead": ("Lead time", lambda v: v.lead_band, LEAD_BANDS),
    "visit-type": ("Visit type", lambda v: v.visit_type, ()),
    "payer": ("Payer", lambda v: v.payer, (*PAYERS, UNKNOWN)),
    "prior": ("Prior no-show history", lambda v: v.prior, PRIOR_BANDS),
    "age-band": ("Age band", lambda v: v.age_band, (*AGE_BANDS, UNKNOWN)),
    "language": ("Language", lambda v: v.language, (*LANGUAGES, UNKNOWN)),
    "month": ("Month", lambda v: v.month, ()),
}


def rate_rows(visits: Iterable[Visit], key: Callable[[Visit], str],
              order: tuple[str, ...] = ()) -> list[Row]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total = ns = 0
    for v in visits:
        c = counts[key(v)]
        c[0] += 1
        c[1] += v.y
        total += 1
        ns += v.y
    overall = safe_div(ns, total)
    rank = {k: i for i, k in enumerate(order)}
    rows = []
    for k in sorted(counts, key=lambda k: (rank.get(k, len(rank)), k)):
        n, s = counts[k]
        lo, hi = wilson(s, n)
        r = safe_div(s, n)
        rows.append(Row(k, n, s, r, lo, hi, safe_div(n, total),
                        safe_div(r, overall) if r is not None and overall else None))
    return rows


def by(visits: list[Visit], dim: str) -> list[Row]:
    _, key, order = DIMENSIONS[dim]
    return rate_rows(visits, key, order)


def overall_row(visits: list[Visit]) -> Row:
    n = len(visits)
    s = sum(v.y for v in visits)
    lo, hi = wilson(s, n)
    return Row("All", n, s, safe_div(s, n), lo, hi, 1.0 if n else None, 1.0 if s else None)
