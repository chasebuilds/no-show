"""Read the input folder: clinics.csv, appointments.csv and an optional policy.toml."""

from __future__ import annotations

import csv
import re
import tomllib
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

from no_show.model import (
    PAYERS,
    UNKNOWN,
    Appt,
    Clinic,
    Dataset,
    InputError,
    Policy,
)

__all__ = ["InputError", "load_appointments", "load_clinics", "load_dataset", "load_policy"]

CLINICS_FILE = "clinics.csv"
APPOINTMENTS_FILE = "appointments.csv"
POLICY_FILE = "policy.toml"
CLINIC_REQUIRED = ("clinic", "slots")
CLINIC_KNOWN = ("clinic", "name", "specialty", "slots")
CLINIC_ALIASES = {
    "clinic_id": "clinic", "site": "clinic", "clinic_code": "clinic", "clinic_name": "name",
    "dept": "specialty", "department": "specialty", "capacity": "slots",
    "session_slots": "slots", "slots_per_session": "slots",
}
APPT_REQUIRED = ("appointment_id", "clinic", "appointment_date", "status")
APPT_KNOWN = ("appointment_id", "patient_key", "clinic", "provider", "visit_type", "payer",
              "language", "age", "booked_date", "appointment_date", "appointment_time",
              "status", "cancel_date")
APPT_ALIASES = {
    "id": "appointment_id", "appt_id": "appointment_id", "appointment": "appointment_id",
    "patient": "patient_key", "patient_id": "patient_key", "pt_key": "patient_key",
    "clinic_id": "clinic", "site": "clinic", "clinic_code": "clinic",
    "provider_id": "provider", "physician": "provider", "type": "visit_type",
    "appointment_type": "visit_type", "visit": "visit_type", "payer_class": "payer",
    "financial_class": "payer", "insurance": "payer", "preferred_language": "language",
    "age_years": "age", "booking_date": "booked_date", "booked": "booked_date",
    "date_booked": "booked_date", "scheduled_on": "booked_date", "appt_date": "appointment_date",
    "date": "appointment_date", "visit_date": "appointment_date", "time": "appointment_time",
    "appt_time": "appointment_time", "start_time": "appointment_time",
    "appointment_status": "status", "outcome": "status", "cancelled_on": "cancel_date",
    "cancellation_date": "cancel_date",
}
STATUS_WORDS = {
    "completed": "completed", "complete": "completed", "attended": "completed",
    "seen": "completed", "arrived": "completed", "checked_out": "completed",
    "no_show": "no_show", "noshow": "no_show", "no_show_": "no_show", "dna": "no_show",
    "did_not_attend": "no_show", "missed": "no_show", "fta": "no_show",
    "cancelled": "cancelled", "canceled": "cancelled", "cancel": "cancelled",
    "cxl": "cancelled",
}
PAYER_WORDS = {
    "mcare": "Medicare", "medicare_ffs": "Medicare", "mcaid": "Medicaid",
    "commercial_ins": "Commercial", "private": "Commercial", "self_pay": "Self-pay",
    "selfpay": "Self-pay", "self": "Self-pay", "other_gov": "Other",
}
LANGUAGE_WORDS = {"en": "English", "eng": "English", "es": "Spanish", "spa": "Spanish",
                  "spanish": "Spanish", "english": "English", "other": "Other"}
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
MONTH_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")

POLICY_KEYS = {
    "": {"org_name", "as_of"},
    "quality": {"max_age"},
    "model": {"test_start", "test_months", "ridge"},
    "overbooking": {"threshold", "max_extra"},
    "fairness": {"outreach_threshold", "min_group", "calibration_tolerance",
                 "error_rate_tolerance"},
}


def normalize_header(raw: str, aliases: dict[str, str]) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    return aliases.get(key, key)


def clean(value: object) -> str:
    return " ".join(str(value or "").split())


def parse_date(raw: str | None) -> date | None:
    """YYYY-MM-DD. Blank gives None; anything else raises ValueError."""
    text = (raw or "").strip()
    if not text:
        return None
    if len(text) != 10:
        raise ValueError(f"not a date: {text!r}")
    return date.fromisoformat(text)


def parse_hour(raw: str | None) -> int | None:
    """HH:MM (or H:MM, HH:MM:SS) as the hour. Blank gives None; else raises ValueError."""
    text = (raw or "").strip()
    if not text:
        return None
    m = TIME_RE.match(text)
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59 or int(m.group(3) or 0) > 59:
        raise ValueError(f"not a time: {text!r}")
    return int(m.group(1))


def parse_int(raw: str | None) -> int | None:
    """A whole number. Blank gives None; anything else raises ValueError."""
    text = (raw or "").strip().replace(",", "")
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        value = float(text)
        if not value.is_integer():
            raise ValueError(f"not a whole number: {text!r}") from None
        return int(value)


def parse_month(raw: str | None) -> date | None:
    """YYYY-MM (or any YYYY-MM-DD in the month) as the first day of that month."""
    text = (raw or "").strip()
    if not text:
        return None
    m = MONTH_RE.match(text)
    if not m:
        raise ValueError(f"not a month: {text!r}")
    if m.group(3):
        d = date.fromisoformat(text)
        return d.replace(day=1)
    return date(int(m.group(1)), int(m.group(2)), 1)


def _key(raw: str | None) -> str:
    return re.sub(r"[^a-z]+", "_", (raw or "").strip().lower()).strip("_")


def normalize_payer(raw: str | None) -> str:
    """The canonical payer name, or "Unknown" when blank or not recognized."""
    key = _key(raw)
    if not key:
        return UNKNOWN
    for p in PAYERS:
        if key == _key(p):
            return p
    return PAYER_WORDS.get(key, UNKNOWN)


def normalize_language(raw: str | None) -> str:
    key = _key(raw)
    return LANGUAGE_WORDS.get(key, UNKNOWN) if key else UNKNOWN


def normalize_status(raw: str | None) -> str:
    """completed, no_show, cancelled; "" for a blank; the cleaned text if not recognized."""
    key = _key(raw)
    if not key:
        return ""
    return STATUS_WORDS.get(key, clean(raw))


def _read(path: Path, known: tuple[str, ...], aliases: dict[str, str],
          required: tuple[str, ...]):
    """Yield (lineno, record, columns) after checking the header."""
    if not path.is_file():
        raise InputError(f"{path.name}: file not found")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise InputError(f"{path.name}: file is empty")
        names = [normalize_header(h, aliases) for h in header]
        seen: set[str] = set()
        for n in names:
            if n in seen and n in known:
                raise InputError(f"{path.name}: column {n!r} appears twice (after aliases)")
            seen.add(n)
        missing = [c for c in required if c not in seen]
        if missing:
            raise InputError(f"{path.name}: missing required column(s): {', '.join(missing)}")
        cols = frozenset(seen & set(known))
        for lineno, cells in enumerate(reader, start=2):
            if any(c.strip() for c in cells):
                yield lineno, dict(zip(names, cells, strict=False)), cols


def load_clinics(path: str | Path) -> list[Clinic]:
    path = Path(path)
    out = []
    for lineno, rec, _ in _read(path, CLINIC_KNOWN, CLINIC_ALIASES, CLINIC_REQUIRED):
        code = clean(rec.get("clinic")).upper()
        if not code:
            raise InputError(f"{path.name} line {lineno}: blank clinic")
        bad: list[str] = []
        slots: int | None
        try:
            slots = parse_int(rec.get("slots"))
        except ValueError:
            slots = None
        if slots is None or slots <= 0:
            slots = None
            bad.append("slots")
        out.append(Clinic(lineno, code, clean(rec.get("name")), clean(rec.get("specialty")),
                          slots, tuple(bad)))
    return out


def load_appointments(path: str | Path) -> tuple[list[Appt], frozenset[str]]:
    path = Path(path)
    out: list[Appt] = []
    cols: frozenset[str] = frozenset()
    for lineno, rec, found in _read(path, APPT_KNOWN, APPT_ALIASES, APPT_REQUIRED):
        cols = found
        bad: list[str] = []
        aid = clean(rec.get("appointment_id"))
        if not aid:
            bad.append("appointment_id")
        dates: dict[str, date | None] = {}
        for col in ("booked_date", "appointment_date", "cancel_date"):
            try:
                dates[col] = parse_date(rec.get(col))
            except ValueError:
                dates[col] = None
                bad.append(col)
        hour: int | None = None
        try:
            hour = parse_hour(rec.get("appointment_time"))
        except ValueError:
            bad.append("appointment_time")
        age: int | None = None
        try:
            age = parse_int(rec.get("age"))
        except ValueError:
            bad.append("age")
        if "appointment_date" not in bad and dates["appointment_date"] is None:
            bad.append("appointment_date")
        out.append(Appt(
            row=lineno, appointment_id=aid, patient_key=clean(rec.get("patient_key")),
            clinic=clean(rec.get("clinic")).upper(), provider=clean(rec.get("provider")),
            visit_type=clean(rec.get("visit_type")) or UNKNOWN,
            payer=normalize_payer(rec.get("payer")),
            language=normalize_language(rec.get("language")), age=age,
            booked=dates["booked_date"], day=dates["appointment_date"], hour=hour,
            status=normalize_status(rec.get("status")), cancel_date=dates["cancel_date"],
            bad=tuple(bad)))
    return out, cols


def _date_value(raw: object, what: str) -> date:
    if isinstance(raw, datetime):
        raise InputError(f"{what}: expected a date, got a date-time")
    if isinstance(raw, date):
        return raw
    try:
        parsed = parse_date(str(raw))
    except ValueError:
        parsed = None
    if parsed is None:
        raise InputError(f"{what}: {str(raw).strip()!r} is not a date (use YYYY-MM-DD)")
    return parsed


def parse_date_strict(raw: object, what: str) -> date:
    return _date_value(raw, what)


def parse_test_start(raw: object, what: str) -> date:
    """YYYY-MM or YYYY-MM-DD, as a date."""
    if isinstance(raw, datetime):
        raise InputError(f"{what}: expected a date, got a date-time")
    if isinstance(raw, date):
        return raw
    try:
        parsed = parse_month(str(raw))
    except ValueError:
        parsed = None
    if parsed is None:
        raise InputError(f"{what}: {str(raw).strip()!r} is not a date (use YYYY-MM-DD)")
    text = str(raw).strip()
    return date.fromisoformat(text) if len(text) == 10 else parsed


def _number(raw: object, what: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise InputError(f"{what}: expected a number")
    if not lo <= raw <= hi:
        raise InputError(f"{what}: must be between {lo:g} and {hi:g}")
    return float(raw)


def load_policy(path: str | Path | None) -> Policy:
    """Read policy.toml; a missing default file gives the default policy."""
    if path is None or not Path(path).is_file():
        return Policy()
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"{path.name}: {exc}") from exc
    for key, val in raw.items():
        if key in POLICY_KEYS and key:
            if not isinstance(val, dict):
                raise InputError(f"{path.name}: [{key}] must be a table")
            extra = [k for k in val if k not in POLICY_KEYS[key]]
            if extra:
                raise InputError(f"{path.name}: unknown key [{key}] {extra[0]}")
        elif key not in POLICY_KEYS[""]:
            raise InputError(f"{path.name}: unknown key {key}")
    kw: dict[str, object] = {}
    if "org_name" in raw:
        kw["org_name"] = clean(raw["org_name"]) or Policy().org_name
    if "as_of" in raw:
        kw["as_of"] = _date_value(raw["as_of"], "as_of")
    q, m, o, f = (raw.get(k, {}) for k in ("quality", "model", "overbooking", "fairness"))
    if "max_age" in q:
        kw["max_age"] = int(_number(q["max_age"], "[quality] max_age", 18, 150))
    if "test_start" in m:
        kw["test_start"] = parse_test_start(m["test_start"], "[model] test_start")
    if "test_months" in m:
        kw["test_months"] = int(_number(m["test_months"], "[model] test_months", 1, 120))
    if "ridge" in m:
        kw["ridge"] = _number(m["ridge"], "[model] ridge", 0.0001, 1000.0)
    if "threshold" in o:
        kw["overbook_threshold"] = _number(o["threshold"], "[overbooking] threshold", 0.0, 10.0)
    if "max_extra" in o:
        kw["max_extra"] = int(_number(o["max_extra"], "[overbooking] max_extra", 0, 20))
    if "outreach_threshold" in f:
        kw["outreach_threshold"] = _number(f["outreach_threshold"],
                                           "[fairness] outreach_threshold", 0.01, 0.99)
    if "min_group" in f:
        kw["min_group"] = int(_number(f["min_group"], "[fairness] min_group", 1, 1_000_000))
    if "calibration_tolerance" in f:
        kw["calibration_tolerance"] = _number(f["calibration_tolerance"],
                                              "[fairness] calibration_tolerance", 0.001, 1.0)
    if "error_rate_tolerance" in f:
        kw["error_rate_tolerance"] = _number(f["error_rate_tolerance"],
                                             "[fairness] error_rate_tolerance", 0.001, 1.0)
    return replace(Policy(), **kw)  # type: ignore[arg-type]


def load_dataset(data: str | Path, policy_path: str | Path | None = None) -> Dataset:
    """`data` is a folder holding clinics.csv and appointments.csv (policy.toml optional)."""
    data = Path(data)
    if not data.is_dir():
        raise InputError(f"{data}: not a folder (expected a folder with {CLINICS_FILE} and "
                         f"{APPOINTMENTS_FILE})")
    clinics = load_clinics(data / CLINICS_FILE)
    appts, cols = load_appointments(data / APPOINTMENTS_FILE)
    policy_file = Path(policy_path) if policy_path else data / POLICY_FILE
    if policy_path and not policy_file.is_file():
        raise InputError(f"{policy_file.name}: file not found")
    return Dataset(clinics, appts, load_policy(policy_file), cols)
