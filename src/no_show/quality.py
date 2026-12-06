"""Data-quality rules NS001 to NS014. A flag says "review this", not "this is wrong"."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from no_show.model import UNKNOWN, Appt, Clinic, Dataset, Flag, Visit

RULES = {
    "NS001": ("Duplicate appointment id", "warning"),
    "NS002": ("Status missing", "error"),
    "NS003": ("Status not an allowed value", "error"),
    "NS004": ("Appointment date before booking date", "error"),
    "NS005": ("Clinic not in the clinic table", "error"),
    "NS006": ("Session booked over its slot capacity", "warning"),
    "NS007": ("Visit outcome recorded for a date after the as-of date", "error"),
    "NS008": ("Value could not be read", "error"),
    "NS009": ("Patient key missing", "warning"),
    "NS010": ("Cancelled appointment marked as no-show", "error"),
    "NS011": ("Clinic table row unusable", "error"),
    "NS012": ("Duplicate clinic in the clinic table", "warning"),
    "NS013": ("Payer unknown", "warning"),
    "NS014": ("Age outside the plausible range", "warning"),
}
LEFT_OUT_RULES = frozenset({"NS001", "NS002", "NS003", "NS004", "NS005", "NS007", "NS008",
                            "NS010", "NS011", "NS012"})
NO_EFFECT_RULES = frozenset({"NS006", "NS009", "NS013", "NS014"})
ALLOWED_STATUSES = ("completed", "no_show", "cancelled")


@dataclass(frozen=True)
class Checked:
    flags: list[Flag]
    clinics: dict[str, Clinic]  # usable clinic-table rows by code
    visits: list[Visit]  # counted appointments (completed or no-show), before history
    left_out: dict[int, str]  # appointment row -> rule that left it out
    cancelled: int  # appointments with a cancelled status that were kept


def check(ds: Dataset, as_of: date) -> Checked:
    pol = ds.policy
    raw: list[tuple[str, str, int, str, str]] = []

    def add(rule: str, source: str, row: int, subject: str, msg: str) -> None:
        raw.append((rule, source, row, subject, msg))

    table: dict[str, Clinic] = {}
    for c in ds.clinics:
        if c.bad:
            add("NS011", "clinics", c.row, c.clinic,
                "slots missing, unreadable or not positive; row left out")
            continue
        if c.clinic in table:
            add("NS012", "clinics", c.row, c.clinic, "second row for this clinic; row left out")
            continue
        table[c.clinic] = c

    left_out: dict[int, str] = {}
    seen_ids: set[str] = set()
    kept: list[Appt] = []
    cancelled = 0
    cols = ds.columns

    def drop(rule: str, a: Appt, msg: str) -> None:
        left_out[a.row] = rule
        add(rule, "appointments", a.row, a.appointment_id, msg)

    for a in ds.appts:
        if a.appointment_id and a.appointment_id in seen_ids:
            drop("NS001", a, "appointment id already used by an earlier row")
            continue
        if a.appointment_id:
            seen_ids.add(a.appointment_id)
        if a.bad:
            drop("NS008", a, "could not read: " + ", ".join(a.bad))
            continue
        if not a.status:
            drop("NS002", a, "status is blank")
            continue
        if a.status not in ALLOWED_STATUSES:
            drop("NS003", a, f"status {a.status!r} is not one of "
                 + ", ".join(ALLOWED_STATUSES))
            continue
        if a.clinic not in table:
            drop("NS005", a, f"clinic {a.clinic or '(blank)'!r} is not in the clinic table")
            continue
        assert a.day is not None
        if a.booked is not None and a.day < a.booked:
            drop("NS004", a, f"appointment {a.day} is before booking {a.booked}")
            continue
        if a.status in ("completed", "no_show") and a.day > as_of:
            drop("NS007", a, f"{a.status} recorded for {a.day}, after {as_of}")
            continue
        if a.status == "no_show" and a.cancel_date is not None:
            drop("NS010", a, f"marked no_show but cancelled on {a.cancel_date}")
            continue
        kept.append(a)
        if "patient_key" in cols and not a.patient_key:
            add("NS009", "appointments", a.row, a.appointment_id, "patient key is blank")
        if "payer" in cols and a.payer == UNKNOWN:
            add("NS013", "appointments", a.row, a.appointment_id,
                "payer blank or not recognized; counted as Unknown")
        if "age" in cols and a.age is not None and not 0 <= a.age <= pol.max_age:
            add("NS014", "appointments", a.row, a.appointment_id,
                f"age {a.age} is outside 0 to {pol.max_age}; counted as Unknown")

    visits: list[Visit] = []
    for a in kept:
        if a.status == "cancelled":
            cancelled += 1
            continue
        assert a.day is not None
        age = a.age if a.age is not None and 0 <= a.age <= pol.max_age else None
        lead = (a.day - a.booked).days if a.booked is not None else None
        visits.append(Visit(
            row=a.row, appointment_id=a.appointment_id, patient=a.patient_key,
            clinic=a.clinic, provider=a.provider or UNKNOWN, visit_type=a.visit_type,
            payer=a.payer, language=a.language, age=age, day=a.day, hour=a.hour, lead=lead,
            status=a.status))

    sessions: dict[tuple[str, date, str], list[Visit]] = defaultdict(list)
    for v in visits:
        sessions[v.session].append(v)
    for key in sorted(sessions, key=lambda k: (k[1], k[0], k[2])):
        vs = sorted(sessions[key], key=lambda v: v.row)
        slots = table[key[0]].slots or 0
        if len(vs) > slots:
            over = vs[slots]
            add("NS006", "appointments", over.row, f"{key[0]} {key[1]} {key[2]}",
                f"{len(vs)} booked in {slots} slots; first over capacity is {over.appointment_id}")

    counters: dict[str, int] = defaultdict(int)
    flags = []
    for rule, source, row, subject, msg in sorted(raw, key=lambda r: r[0]):
        counters[rule] += 1
        flags.append(Flag(rule, RULES[rule][1], source, row, subject, msg,
                          f"{rule}-{counters[rule]:03d}"))
    return Checked(flags, table, visits, left_out, cancelled)

