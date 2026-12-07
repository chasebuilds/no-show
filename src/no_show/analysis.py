"""Run every analysis on a dataset: quality, rates, model, overbooking, fairness."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from no_show import fairness as fr
from no_show import overbook as ob
from no_show import rates as rt
from no_show.evaluate import ModelResult, fit_model
from no_show.features import add_history
from no_show.model import Clinic, Dataset, Flag, Policy, Visit
from no_show.quality import check
from no_show.stats import safe_div


@dataclass(frozen=True)
class Analysis:
    org: str
    as_of: date
    policy: Policy
    flags: list[Flag]
    totals: dict[str, int]
    clinics: dict[str, Clinic]
    visits: list[Visit]
    overall: rt.Row
    rates: dict[str, list[rt.Row]]
    model: ModelResult | None
    plans: list[ob.Plan]
    clinic_plans: list[ob.ClinicPlan]
    plan_total: ob.ClinicPlan | None
    groups: list[fr.GroupRow]
    exposure: list[fr.Exposure]
    first: date | None
    last: date | None
    left_out: dict[int, str]


def analyze(ds: Dataset, as_of: date) -> Analysis:
    pol = ds.policy
    ck = check(ds, as_of)
    visits = add_history(ck.visits)
    rates = {dim: rt.by(visits, dim) for dim in rt.DIMENSIONS}
    model = fit_model(visits, pol)
    plans: list[ob.Plan] = []
    groups: list[fr.GroupRow] = []
    exposure: list[fr.Exposure] = []
    if model:
        train = [v for v in visits if v.day < model.split]
        by_clinic: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for v in train:
            by_clinic[v.clinic][0] += 1
            by_clinic[v.clinic][1] += v.y
        clinic_ns = {c: safe_div(by_clinic[c][1], by_clinic[c][0]) for c in ck.clinics}
        extra_show = {c: 1 - (model.base_train if r is None else r) for c, r in clinic_ns.items()}
        plans = ob.plan_sessions(model.scored, ck.clinics, extra_show, pol)
        groups = fr.group_rows(model.scored, pol)
        exposure = fr.exposure_rows(model.scored, plans)
    sev = [f.severity for f in ck.flags]
    totals = {
        "appointments_read": len(ds.appts),
        "counted": len(visits),
        "no_shows": sum(v.y for v in visits),
        "cancelled": ck.cancelled,
        "left_out": len(ck.left_out),
        "clinics": len(ck.clinics),
        "patients": len({v.patient for v in visits if v.patient}),
        "sessions": len({v.session for v in visits}),
        "flags": len(ck.flags),
        "errors": sev.count("error"),
        "warnings": sev.count("warning"),
    }
    days = [v.day for v in visits]
    return Analysis(
        org=pol.org_name, as_of=as_of, policy=pol, flags=ck.flags, totals=totals,
        clinics=ck.clinics, visits=visits, overall=rt.overall_row(visits), rates=rates,
        model=model, plans=plans, clinic_plans=ob.by_clinic(plans),
        plan_total=ob.total(plans) if plans else None, groups=groups, exposure=exposure,
        first=min(days) if days else None, last=max(days) if days else None,
        left_out=ck.left_out)


