"""Prior no-show history and the binary feature encoding used by the model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from no_show.model import Visit, prior_band

# The model never sees payer, age or language: those are checked in the fairness report.
DIMS = ("weekday", "hour", "lead", "clinic", "visit_type", "prior")


def add_history(visits: list[Visit]) -> list[Visit]:
    """Fill `prior` from strictly earlier days only, in (day, row) order."""
    seen: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    out: list[Visit] = []
    ordered = sorted(visits, key=lambda v: (v.day, v.row))
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j].day == ordered[i].day:
            j += 1
        day = ordered[i:j]
        for v in day:
            n, ns = seen[v.patient] if v.patient else (0, 0)
            out.append(replace(v, prior=prior_band(n, ns)))
        for v in day:
            if v.patient:
                seen[v.patient][0] += 1
                seen[v.patient][1] += v.y
        i = j
    return out


def level(v: Visit, dim: str) -> str:
    return {"weekday": v.weekday, "hour": v.hour_band, "lead": v.lead_band, "clinic": v.clinic,
            "visit_type": v.visit_type, "prior": v.prior}[dim]


@dataclass(frozen=True)
class Encoder:
    names: tuple[str, ...]  # names[0] is the intercept
    index: dict[tuple[str, str], int]
    refs: dict[str, str]


def fit_encoder(rows: list[Visit]) -> Encoder:
    """One dummy per level of each dimension; the most common level is the reference."""
    names = ["intercept"]
    index: dict[tuple[str, str], int] = {}
    refs: dict[str, str] = {}
    for dim in DIMS:
        counts: dict[str, int] = defaultdict(int)
        for v in rows:
            counts[level(v, dim)] += 1
        if not counts:
            continue
        ref = min(counts, key=lambda k: (-counts[k], k))
        refs[dim] = ref
        for lv in sorted(counts):
            if lv != ref:
                index[(dim, lv)] = len(names)
                names.append(f"{dim}={lv}")
    return Encoder(tuple(names), index, refs)


def active(enc: Encoder, v: Visit) -> tuple[int, ...]:
    """Indices of the features that are 1 for this visit (always includes the intercept)."""
    out = [0]
    for dim in DIMS:
        i = enc.index.get((dim, level(v, dim)))
        if i is not None:
            out.append(i)
    return tuple(out)
