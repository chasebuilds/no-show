"""Text, JSON and CSV output."""

from __future__ import annotations

import csv
import io
import json

from no_show import __version__
from no_show import fairness as fr
from no_show import overbook as ob
from no_show.analysis import Analysis
from no_show.evaluate import ModelResult, coefficients
from no_show.model import Flag
from no_show.quality import RULES
from no_show.rates import DIMENSIONS, Row
from no_show.util import iso, no_neg_zero, num, pct, signed

NOTE = ("Synthetic data only. Rates describe the appointments in the file, not any real "
        "clinic. The model is for outreach (reminder calls, transport help, easier "
        "rescheduling), never for denying care. Overbooking by group is an equity risk. "
        "Flags are for review.")

TEXT_DIMS = ("clinic", "weekday", "hour", "lead", "visit-type", "payer", "prior")


def table(headers: list[str], rows: list[list[str]], left: int = 1) -> list[str]:
    """Plain-text table; the first `left` columns are left-aligned."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(headers)]

    def fmt(cells: list[str]) -> str:
        return "  " + "  ".join(c.ljust(w) if i < left else c.rjust(w)
                                for i, (c, w) in enumerate(zip(cells, widths, strict=True)))

    return [fmt(headers)] + [fmt(r) for r in rows]


RATE_HEADERS = ["Appts", "No-shows", "Rate", "95% interval", "Share", "Lift"]


def rate_line(r: Row) -> list[str]:
    return [r.key, f"{r.n:,}", f"{r.no_shows:,}", pct(r.rate), f"{pct(r.lo)} to {pct(r.hi)}",
            pct(r.share), num(r.lift, 2)]


CAL_HEADERS = ["Bin", "Appts", "Mean predicted", "Observed", "Gap"]


def cal_lines(m: ModelResult) -> list[list[str]]:
    return [[str(b.bin), f"{b.n:,}", pct(b.mean_pred), pct(b.observed),
             signed(100 * b.gap, 1) + " pts"] for b in m.calibration]


CLINIC_HEADERS = ["Sessions", "Booked", "Slots", "Extra", "Idle now", "Idle plan",
                  "Overflow now", "Overflow plan", "Sessions with extra",
                  "Sessions past capacity"]


def clinic_plan_line(c: ob.ClinicPlan) -> list[str]:
    return [c.clinic, f"{c.sessions:,}", f"{c.booked:,}", f"{c.slots:,}", f"{c.extra:,}",
            num(c.idle0, 0), num(c.idle, 0), num(c.over0, 1), num(c.over, 1),
            f"{c.sessions_with_extra:,}", f"{c.sessions_overbooked:,}"]


GROUP_HEADERS = ["Appts", "Observed", "Predicted", "Gap", "Flagged", "FPR", "FNR", "Review"]


def group_line(g: fr.GroupRow) -> list[str]:
    note = "too small" if g.small else ", ".join(g.review) or "ok"
    gap = "-" if g.gap is None else signed(100 * g.gap, 1) + " pts"
    return [g.key, f"{g.n:,}", pct(g.observed), pct(g.mean_pred), gap, pct(g.flagged),
            pct(g.fpr), pct(g.fnr), note]


EXPOSURE_HEADERS = ["Appts", "In sessions past capacity", "Share", "Ratio to all"]


def exposure_line(e: fr.Exposure) -> list[str]:
    return [e.key, f"{e.n:,}", f"{e.in_overbooked:,}", pct(e.share), num(e.ratio, 2)]


def flags_text(flags: list[Flag], limit: int | None = None) -> str:
    if not flags:
        return "No flags.\n"
    shown = flags if not limit else flags[:limit]
    lines = [f"  {f.id}  {f.severity:<7} {f.source}:{f.row}  {f.subject}  {f.message}"
             for f in shown]
    if len(shown) < len(flags):
        lines.append(f"  ... {len(flags) - len(shown)} more (use the flags command)")
    return "\n".join(lines) + "\n"


def to_text(an: Analysis, limit: int | None = 12) -> str:
    t, o, m = an.totals, an.overall, an.model
    span = f"{an.first:%Y-%m} to {an.last:%Y-%m}" if an.first and an.last else "no usable days"
    L = [f"no-show report: {an.org}", f"As of {an.as_of}. {NOTE}", "", "Summary"]
    rows = [
        ("Period / clinics", f"{span}, {t['clinics']} clinics"),
        ("Appointments read / counted",
         f"{t['appointments_read']:,} / {t['counted']:,} ({t['left_out']:,} left out, "
         f"{t['cancelled']:,} cancelled not counted)"),
        ("No-show rate", f"{pct(o.rate)} ({t['no_shows']:,} of {t['counted']:,}, "
                         f"95% interval {pct(o.lo)} to {pct(o.hi)})"),
        ("Patients / sessions", f"{t['patients']:,} / {t['sessions']:,}"),
    ]
    if m:
        rows += [
            ("Model train / test", f"{m.n_train:,} before {m.split} / {m.n_test:,} from {m.split}"),
            ("AUC test (train)", f"{num(m.auc_test, 3)} ({num(m.auc_train, 3)})"),
            ("Brier test / constant rate", f"{num(m.brier_test, 4)} / {num(m.brier_reference, 4)}"),
        ]
    if an.plan_total:
        p = an.plan_total
        rows.append(("Overbooking plan", f"{p.extra:,} extra bookings in {p.sessions_with_extra:,}"
                     f" of {p.sessions:,} sessions ({p.sessions_overbooked:,} past capacity)"))
    rows.append(("Flags", f"{t['flags']} ({t['errors']} error, {t['warnings']} warning)"))
    w = max(len(k) for k, _ in rows)
    L += [f"  {k.ljust(w)}  {v}" for k, v in rows]
    for dim in TEXT_DIMS:
        data = an.rates[dim]
        shown = data if not limit else data[:limit]
        L += ["", f"No-show rate by {DIMENSIONS[dim][0].lower()}"]
        L += table([DIMENSIONS[dim][0], *RATE_HEADERS], [rate_line(r) for r in shown])
    if m:
        L += ["", "Calibration of the model on the test period (equal-count bins)"]
        L += table(CAL_HEADERS, cal_lines(m))
    if an.plans:
        L += ["", f"Overbooking plan on the test period (expected overflow at most "
                  f"{an.policy.overbook_threshold:g} patients per session)"]
        L += table(["Clinic", *CLINIC_HEADERS],
                   [clinic_plan_line(c) for c in an.clinic_plans]
                   + ([clinic_plan_line(an.plan_total)] if an.plan_total else []))
    if an.groups:
        L += ["", "Fairness: calibration and error rates by group", f"  {fr.NOTE}"]
        for dim, (label, _, _) in fr.GROUPS.items():
            L += ["", f"  {label}"]
            L += table([label, *GROUP_HEADERS], [group_line(g) for g in an.groups if g.dim == dim])
        L += ["", "Share of each group's appointments in sessions the plan books past capacity"]
        for dim, (label, _, _) in fr.GROUPS.items():
            L += table([label, *EXPOSURE_HEADERS],
                       [exposure_line(e) for e in an.exposure if e.dim == dim])
    L += ["", f"Flags ({len(an.flags)})", flags_text(an.flags, limit).rstrip("\n")]
    return "\n".join(L) + "\n"


def _csv(headers: list[str], rows: list[list[object]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue()


def _f(x: float | None, nd: int = 4) -> str:
    return "" if x is None else no_neg_zero(f"{x:.{nd}f}")


def rates_csv(an: Analysis, dims: list[str] | None = None) -> str:
    rows: list[list[object]] = []
    for dim in dims or list(DIMENSIONS):
        for r in an.rates[dim]:
            rows.append([dim, r.key, r.n, r.no_shows, _f(r.rate), _f(r.lo), _f(r.hi),
                         _f(r.share), _f(r.lift)])
    return _csv(["dimension", "key", "appointments", "no_shows", "rate", "ci_low", "ci_high",
                 "share", "lift"], rows)


def calibration_csv(m: ModelResult | None) -> str:
    rows = [[b.bin, b.n, _f(b.mean_pred), _f(b.observed), _f(b.gap)]
            for b in (m.calibration if m else [])]
    return _csv(["bin", "appointments", "mean_predicted", "observed", "gap"], rows)


def coefficients_csv(m: ModelResult | None) -> str:
    rows = [[n, _f(b, 5), _f(o, 4)] for n, b, o in (coefficients(m) if m else [])]
    return _csv(["feature", "coefficient", "odds_ratio"], rows)


def scores_csv(m: ModelResult | None) -> str:
    rows = [[s.visit.appointment_id, s.visit.clinic, iso(s.visit.day), s.visit.status,
             s.visit.prior, _f(s.p)] for s in (m.scored if m else [])]
    return _csv(["appointment_id", "clinic", "appointment_date", "status", "prior_history",
                 "predicted_no_show"], rows)


def overbook_sessions_csv(plans: list[ob.Plan]) -> str:
    rows = [[p.clinic, iso(p.day), p.half, p.slots, p.booked, _f(p.mean_show), p.extra,
             _f(p.idle0, 3), _f(p.over0, 3), _f(p.p_over0), _f(p.idle, 3), _f(p.over, 3),
             _f(p.p_over), p.actual_shows] for p in plans]
    return _csv(["clinic", "date", "half", "slots", "booked", "mean_show_prob", "extra",
                 "idle_now", "overflow_now", "p_overflow_now", "idle_plan", "overflow_plan",
                 "p_overflow_plan", "actual_shows"], rows)


def overbook_clinics_csv(an: Analysis) -> str:
    rows = [[c.clinic, c.sessions, c.booked, c.slots, c.extra, _f(c.idle0, 2), _f(c.idle, 2),
             _f(c.over0, 2), _f(c.over, 2), c.sessions_with_extra, c.sessions_overbooked,
             c.actual_idle, c.actual_over]
            for c in [*an.clinic_plans, *([an.plan_total] if an.plan_total else [])]]
    return _csv(["clinic", "sessions", "booked", "slots", "extra", "idle_now", "idle_plan",
                 "overflow_now", "overflow_plan", "sessions_with_extra", "sessions_overbooked",
                 "actual_idle",
                 "actual_overflow"], rows)


def fairness_csv(an: Analysis) -> str:
    rows = [[g.dim, g.key, g.n, g.no_shows, _f(g.observed), _f(g.mean_pred), _f(g.gap),
             _f(g.flagged), _f(g.fpr), _f(g.fnr), "yes" if g.small else "no",
             "; ".join(g.review)] for g in an.groups]
    return _csv(["group", "key", "appointments", "no_shows", "observed", "mean_predicted",
                 "gap", "flagged_share", "false_positive_rate", "false_negative_rate",
                 "too_small", "review"], rows)


def exposure_csv(an: Analysis) -> str:
    rows = [[e.dim, e.key, e.n, e.in_overbooked, _f(e.share), _f(e.ratio, 3)]
            for e in an.exposure]
    return _csv(["group", "key", "appointments", "in_overbooked_sessions", "share", "ratio"],
                rows)


def flag_dict(f: Flag) -> dict[str, object]:
    return {"id": f.id, "rule": f.rule, "severity": f.severity, "source": f.source,
            "row": f.row, "subject": f.subject, "message": f.message}


def flags_csv(flags: list[Flag]) -> str:
    return _csv(["id", "rule", "severity", "source", "row", "subject", "message"],
                [[f.id, f.rule, f.severity, f.source, f.row, f.subject, f.message]
                 for f in flags])


def _row_dict(r: Row) -> dict[str, object]:
    return {"key": r.key, "appointments": r.n, "no_shows": r.no_shows, "rate": r.rate,
            "ci_low": r.lo, "ci_high": r.hi, "share": r.share, "lift": r.lift}


def to_json(an: Analysis) -> str:
    m = an.model
    out: dict[str, object] = {
        "tool": f"no-show {__version__}", "org": an.org, "as_of": iso(an.as_of),
        "synthetic": True, "note": NOTE, "totals": an.totals, "overall": _row_dict(an.overall),
        "rates": {d: [_row_dict(r) for r in rows] for d, rows in an.rates.items()},
        "model": None if m is None else {
            "split": iso(m.split), "n_train": m.n_train, "n_test": m.n_test,
            "base_rate_train": m.base_train, "base_rate_test": m.base_test,
            "auc_train": m.auc_train, "auc_test": m.auc_test, "brier_test": m.brier_test,
            "brier_reference": m.brier_reference, "brier_skill": m.skill,
            "iterations": m.iterations, "converged": m.converged,
            "calibration": [{"bin": b.bin, "n": b.n, "mean_predicted": b.mean_pred,
                             "observed": b.observed} for b in m.calibration],
            "coefficients": [{"feature": n, "coefficient": b, "odds_ratio": o}
                             for n, b, o in coefficients(m)]},
        "overbooking": {
            "threshold": an.policy.overbook_threshold, "max_extra": an.policy.max_extra,
            "clinics": [_clinic_dict(c) for c in an.clinic_plans],
            "total": _clinic_dict(an.plan_total) if an.plan_total else None},
        "fairness": {
            "note": fr.NOTE, "outreach_threshold": an.policy.outreach_threshold,
            "groups": [{"group": g.dim, "key": g.key, "n": g.n, "observed": g.observed,
                        "mean_predicted": g.mean_pred, "gap": g.gap, "fpr": g.fpr,
                        "fnr": g.fnr, "too_small": g.small, "review": list(g.review)}
                       for g in an.groups],
            "overbooking_exposure": [{"group": e.dim, "key": e.key, "n": e.n,
                                      "in_overbooked": e.in_overbooked, "share": e.share,
                                      "ratio": e.ratio} for e in an.exposure]},
        "rules": {k: {"title": v[0], "severity": v[1],
                      "count": sum(1 for f in an.flags if f.rule == k)}
                  for k, v in RULES.items()},
        "flags": [flag_dict(f) for f in an.flags],
    }
    return json.dumps(tidy(out), indent=2) + "\n"


JSON_DECIMALS = 10


def tidy(x: object) -> object:
    """Round every float to JSON_DECIMALS places and turn -0.0 into 0.0.

    The digits past the tenth place are float noise, and they are where Python versions and
    platforms disagree, so the JSON stops before them.
    """
    if isinstance(x, float):
        return round(x, JSON_DECIMALS) + 0.0
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [tidy(v) for v in x]
    return x


def _clinic_dict(c: ob.ClinicPlan) -> dict[str, object]:
    return {"clinic": c.clinic, "sessions": c.sessions, "booked": c.booked, "slots": c.slots,
            "extra_bookings": c.extra, "expected_idle_now": c.idle0, "expected_idle_plan": c.idle,
            "expected_overflow_now": c.over0, "expected_overflow_plan": c.over,
            "sessions_with_extra": c.sessions_with_extra,
            "sessions_overbooked": c.sessions_overbooked, "actual_idle": c.actual_idle,
            "actual_overflow": c.actual_over}
