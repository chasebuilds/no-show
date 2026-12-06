"""Small hand-built datasets for tests. Everything is synthetic."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

from no_show.analysis import Analysis, analyze
from no_show.model import Appt, Clinic, Dataset, Policy, Visit

AS_OF = date(2026, 12, 1)
BOOKED = date(2026, 1, 5)
DAY = date(2026, 1, 12)
ALL_COLUMNS = frozenset({"appointment_id", "patient_key", "clinic", "provider", "visit_type",
                         "payer", "language", "age", "booked_date", "appointment_date",
                         "appointment_time", "status", "cancel_date"})

CLINICS = [
    Clinic(2, "C1", "Clinic One", "Primary care", 3),
    Clinic(3, "C2", "Clinic Two", "Cardiology", 2),
]


def policy(**kw) -> Policy:
    return replace(Policy(), **kw)


def appt(aid: str, *, patient: str = "P1", clinic: str = "C1", provider: str = "PRV1",
         visit_type: str = "Follow-up", payer: str = "Medicare", language: str = "English",
         age: int | None = 40, booked: date | None = BOOKED, day: date | None = DAY,
         hour: int | None = 9, status: str = "completed", cancel: date | None = None,
         row: int = 2, bad: tuple[str, ...] = ()) -> Appt:
    return Appt(row=row, appointment_id=aid, patient_key=patient, clinic=clinic,
                provider=provider, visit_type=visit_type, payer=payer, language=language,
                age=age, booked=booked, day=day, hour=hour, status=status, cancel_date=cancel,
                bad=bad)


def dataset(appts: list[Appt], clinics: list[Clinic] | None = None, pol: Policy | None = None,
            cols: frozenset[str] = ALL_COLUMNS) -> Dataset:
    rows = [replace(a, row=i + 2) for i, a in enumerate(appts)]
    return Dataset(list(CLINICS if clinics is None else clinics), rows, pol or Policy(), cols)


def run(appts: list[Appt], clinics: list[Clinic] | None = None, pol: Policy | None = None,
        as_of: date = AS_OF, cols: frozenset[str] = ALL_COLUMNS) -> Analysis:
    return analyze(dataset(appts, clinics, pol, cols), as_of)


def rules(an: Analysis) -> list[str]:
    return [f.rule for f in an.flags]


def visit(vid: str = "V", *, patient: str = "P1", clinic: str = "C1", day: date = DAY,
          hour: int | None = 9, lead: int | None = 5, status: str = "completed",
          visit_type: str = "Follow-up", payer: str = "Medicare", language: str = "English",
          age: int | None = 40, prior: str = "New patient", row: int = 2) -> Visit:
    return Visit(row=row, appointment_id=vid, patient=patient, clinic=clinic,
                 provider="PRV1", visit_type=visit_type, payer=payer, language=language,
                 age=age, day=day, hour=hour, lead=lead, status=status, prior=prior)
