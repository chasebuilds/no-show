"""Dataclasses and constants shared by every module."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

PAYERS = ("Medicare", "Medicaid", "Commercial", "Self-pay", "Other")
UNKNOWN = "Unknown"
LANGUAGES = ("English", "Spanish", "Other")
AGE_BANDS = ("0-17", "18-39", "40-64", "65+")
STATUSES = ("completed", "no_show", "cancelled")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
HOUR_BANDS = ("Before 9", "9-11", "12-13", "14 or later", UNKNOWN)
LEAD_BANDS = ("0-3 days", "4-7 days", "8-14 days", "15-30 days", "31+ days", UNKNOWN)
PRIOR_BANDS = ("New patient", "No prior no-shows", "1 prior no-show", "2+ prior no-shows")


class InputError(Exception):
    """Bad input file or option; the CLI prints it and exits 2."""


def age_band(age: int | None) -> str:
    if age is None or age < 0 or age > 120:
        return UNKNOWN
    return AGE_BANDS[0] if age < 18 else AGE_BANDS[1] if age < 40 else \
        AGE_BANDS[2] if age < 65 else AGE_BANDS[3]


def hour_band(hour: int | None) -> str:
    if hour is None:
        return UNKNOWN
    return HOUR_BANDS[0] if hour < 9 else HOUR_BANDS[1] if hour < 12 else \
        HOUR_BANDS[2] if hour < 14 else HOUR_BANDS[3]


def lead_band(lead: int | None) -> str:
    if lead is None:
        return UNKNOWN
    return LEAD_BANDS[0] if lead <= 3 else LEAD_BANDS[1] if lead <= 7 else \
        LEAD_BANDS[2] if lead <= 14 else LEAD_BANDS[3] if lead <= 30 else LEAD_BANDS[4]


def prior_band(visits: int, no_shows: int) -> str:
    if visits <= 0:
        return PRIOR_BANDS[0]
    return PRIOR_BANDS[1] if no_shows == 0 else PRIOR_BANDS[2] if no_shows == 1 else PRIOR_BANDS[3]


def half_day(hour: int | None) -> str:
    return "ALL" if hour is None else "AM" if hour < 12 else "PM"


@dataclass(frozen=True)
class Clinic:
    row: int
    clinic: str
    name: str
    specialty: str
    slots: int | None
    bad: tuple[str, ...] = ()


@dataclass(frozen=True)
class Appt:
    row: int
    appointment_id: str
    patient_key: str
    clinic: str
    provider: str
    visit_type: str
    payer: str
    language: str
    age: int | None
    booked: date | None
    day: date | None
    hour: int | None
    status: str
    cancel_date: date | None
    bad: tuple[str, ...] = ()


@dataclass(frozen=True)
class Policy:
    org_name: str = "Synthetic Community Clinics (fictional)"
    as_of: date | None = None
    max_age: int = 110
    test_start: date | None = None
    test_months: int = 3
    ridge: float = 1.0
    overbook_threshold: float = 0.25
    max_extra: int = 3
    outreach_threshold: float = 0.20
    min_group: int = 100
    calibration_tolerance: float = 0.03
    error_rate_tolerance: float = 0.10


@dataclass(frozen=True)
class Dataset:
    clinics: list[Clinic]
    appts: list[Appt]
    policy: Policy
    columns: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Flag:
    rule: str
    severity: str
    source: str
    row: int
    subject: str
    message: str
    id: str = ""


@dataclass(frozen=True)
class Visit:
    """A counted appointment: status completed or no_show, row passed every blocking rule."""

    row: int
    appointment_id: str
    patient: str
    clinic: str
    provider: str
    visit_type: str
    payer: str
    language: str
    age: int | None
    day: date
    hour: int | None
    lead: int | None
    status: str
    prior: str = PRIOR_BANDS[0]

    @property
    def no_show(self) -> bool:
        return self.status == "no_show"

    @property
    def y(self) -> int:
        return 1 if self.status == "no_show" else 0

    @property
    def weekday(self) -> str:
        return WEEKDAYS[self.day.weekday()]

    @property
    def hour_band(self) -> str:
        return hour_band(self.hour)

    @property
    def lead_band(self) -> str:
        return lead_band(self.lead)

    @property
    def age_band(self) -> str:
        return age_band(self.age)

    @property
    def month(self) -> str:
        return f"{self.day:%Y-%m}"

    @property
    def session(self) -> tuple[str, date, str]:
        return (self.clinic, self.day, half_day(self.hour))
