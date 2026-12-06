"""Seeded synthetic generator: clinics, appointments and a policy, with planted defects."""

from __future__ import annotations

import csv
import io
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

SEED = 20261210
AS_OF = date(2026, 12, 1)
FIRST = date(2025, 12, 1)
LAST = date(2026, 11, 30)
BASE_LOGIT = -3.0

# code, name, specialty, slots per session, logit shift, visit-type weights, providers, sessions
# (weekday 0=Mon, half) per week.
VISIT_TYPES = ("New patient", "Follow-up", "Annual exam", "Procedure", "Telehealth")
CLINICS = (
    ("C01", "Primary Care North (fictional)", "Primary care", 12, 0.0,
     (0.15, 0.45, 0.25, 0.05, 0.10), ("PRV1A", "PRV1B", "PRV1C"),
     ((0, "AM"), (1, "PM"), (2, "AM"), (2, "PM"), (3, "AM"), (4, "PM"))),
    ("C02", "Primary Care South (fictional)", "Primary care", 12, 0.10,
     (0.15, 0.45, 0.25, 0.05, 0.10), ("PRV2A", "PRV2B", "PRV2C"),
     ((0, "PM"), (1, "AM"), (2, "PM"), (3, "AM"), (3, "PM"), (4, "AM"))),
    ("C03", "Pediatrics (fictional)", "Pediatrics", 10, -0.20,
     (0.10, 0.30, 0.50, 0.02, 0.08), ("PRV3A", "PRV3B"),
     ((0, "AM"), (1, "AM"), (2, "PM"), (3, "PM"), (4, "AM"), (4, "PM"))),
    ("C04", "Cardiology (fictional)", "Cardiology", 8, -0.35,
     (0.20, 0.50, 0.0, 0.20, 0.10), ("PRV4A", "PRV4B"),
     ((0, "PM"), (1, "AM"), (2, "AM"), (3, "PM"), (4, "AM"), (4, "PM"))),
    ("C05", "Orthopedics (fictional)", "Orthopedics", 8, -0.20,
     (0.25, 0.45, 0.0, 0.25, 0.05), ("PRV5A", "PRV5B", "PRV5C"),
     ((0, "AM"), (0, "PM"), (1, "PM"), (2, "AM"), (3, "AM"), (4, "PM"))),
    ("C06", "Behavioral Health (fictional)", "Behavioral health", 6, 0.55,
     (0.15, 0.60, 0.0, 0.0, 0.25), ("PRV6A", "PRV6B"),
     ((0, "AM"), (1, "PM"), (2, "AM"), (2, "PM"), (3, "AM"), (4, "AM"))),
)
WEEKDAY_EFFECT = (0.20, 0.0, 0.0, 0.05, 0.30, 0.0, 0.0)
HOUR_EFFECT = {"Before 9": 0.20, "9-11": 0.0, "12-13": 0.10, "14 or later": 0.30}
LEAD_EFFECT = {"0-3 days": -0.70, "4-7 days": -0.20, "8-14 days": 0.25, "15-30 days": 0.80,
               "31+ days": 1.40}
VISIT_EFFECT = {"New patient": 0.30, "Follow-up": 0.0, "Annual exam": -0.10, "Procedure": -0.40,
                "Telehealth": 0.20}
LEAD_MU = {"New patient": math.log(16), "Follow-up": math.log(10), "Annual exam": math.log(24),
           "Procedure": math.log(14), "Telehealth": math.log(4)}
PAYER_EFFECT = {"Medicare": -0.20, "Medicaid": 0.45, "Commercial": -0.15, "Self-pay": 0.50,
                "Other": 0.0}
AGE_EFFECT = {"0-17": 0.0, "18-39": 0.30, "40-64": 0.0, "65+": -0.30}
LANGUAGE_EFFECT = {"English": 0.0, "Spanish": 0.15, "Other": 0.15}
PATIENT_SD = 1.25
N_KIDS, N_ADULTS = 700, 1900

# Defects planted on purpose; the demo must fire each rule exactly this many times.
PLANTED = {
    "NS001": 5, "NS002": 4, "NS003": 4, "NS004": 4, "NS005": 3, "NS006": 6, "NS007": 4,
    "NS008": 6, "NS009": 8, "NS010": 4, "NS011": 2, "NS012": 1, "NS013": 7, "NS014": 4,
}

POLICY_TOML = """org_name = "Synthetic Community Clinics (fictional)"
as_of = 2026-12-01             # no-show or completed visits dated after this are flagged (NS007)

[quality]
max_age = 110                  # ages above this, or negative, are flagged (NS014)

[model]
test_start = "2026-09-01"      # fit on earlier days, score on this day and later
ridge = 1.0                    # penalty on every coefficient except the intercept

[overbooking]
threshold = 0.10               # most expected overflow patients per session the policy accepts
max_extra = 4                  # most extra bookings the simulator will recommend per session

[fairness]
outreach_threshold = 0.20      # predicted no-show risk at or above this is flagged for outreach
min_group = 100                # groups smaller than this are shown but not judged
calibration_tolerance = 0.03   # review a group whose mean prediction is off by more than this
error_rate_tolerance = 0.10    # review a group whose false positive or negative rate differs
"""
CLINIC_COLUMNS = ["clinic", "name", "specialty", "slots"]
APPT_COLUMNS = ["appointment_id", "patient_key", "clinic", "provider", "visit_type", "payer",
                "language", "age", "booked_date", "appointment_date", "appointment_time",
                "status", "cancel_date"]


@dataclass
class Rec:
    serial: int
    day: date
    clinic: str
    slots: int
    half: str
    provider: str
    patient: str
    visit_type: str
    payer: str
    language: str
    age: str
    booked: str
    day_s: str
    time: str
    status: str
    cancel: str
    tag: str = ""
    eid: str = ""

    def cells(self) -> list[object]:
        return [self.eid, self.patient, self.clinic, self.provider, self.visit_type, self.payer,
                self.language, self.age, self.booked, self.day_s, self.time, self.status,
                self.cancel]


@dataclass(frozen=True)
class Truth:
    flags: dict[str, list[str]]


@dataclass
class Patient:
    key: str
    payer: str
    language: str
    age: int
    u: float


def _band(age: int) -> str:
    return "0-17" if age < 18 else "18-39" if age < 40 else "40-64" if age < 65 else "65+"


def _pick(rng: random.Random, items: tuple[str, ...], weights: tuple[float, ...]) -> str:
    return rng.choices(items, weights=weights, k=1)[0]


def make_patients(rng: random.Random) -> tuple[list[Patient], list[Patient]]:
    langs = ("English", "Spanish", "Other")
    lw = (0.78, 0.14, 0.08)
    payers = ("Medicare", "Medicaid", "Commercial", "Self-pay", "Other")
    kids, adults = [], []
    n = 0
    for _ in range(N_KIDS):
        n += 1
        kids.append(Patient(f"PT{n:05d}", _pick(rng, payers, (0.0, 0.45, 0.45, 0.06, 0.04)),
                            _pick(rng, langs, lw), rng.randint(0, 17), rng.gauss(0, PATIENT_SD)))
    for _ in range(N_ADULTS):
        n += 1
        r = rng.random()
        age = rng.randint(18, 39) if r < 0.35 else rng.randint(40, 64) if r < 0.75 \
            else rng.randint(65, 92)
        pw = (0.80, 0.05, 0.12, 0.0, 0.03) if age >= 65 else (0.03, 0.25, 0.50, 0.15, 0.07)
        adults.append(Patient(f"PT{n:05d}", _pick(rng, payers, pw), _pick(rng, langs, lw), age,
                              rng.gauss(0, PATIENT_SD)))
    return kids, adults


def _cum(pts: list[Patient], rng: random.Random) -> list[float]:
    total, out = 0.0, []
    for _ in pts:
        total += rng.lognormvariate(0, 0.8)
        out.append(total)
    return out


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def _hour_band(h: int) -> str:
    return "Before 9" if h < 9 else "9-11" if h < 12 else "12-13" if h < 14 else "14 or later"


def _lead_band(d: int) -> str:
    return "0-3 days" if d <= 3 else "4-7 days" if d <= 7 else "8-14 days" if d <= 14 \
        else "15-30 days" if d <= 30 else "31+ days"


def simulate(rng: random.Random) -> list[Rec]:
    kids, adults = make_patients(rng)
    cum_k, cum_a = _cum(kids, rng), _cum(adults, rng)
    prov_eff = {p: rng.uniform(-0.15, 0.15) for c in CLINICS for p in c[6]}
    by_dow: dict[int, list[tuple[tuple, str]]] = {i: [] for i in range(5)}
    for c in CLINICS:
        for wd, half in c[7]:
            by_dow[wd].append((c, half))
    recs: list[Rec] = []
    day = FIRST
    while day <= LAST:
        for c, half in by_dow.get(day.weekday(), []):
            code, _, _, slots, shift, vw, provs, _ = c
            k = slots if rng.random() < 0.45 else slots - rng.randint(1, 3)
            prov = rng.choice(provs)
            pool, cum = (kids, cum_k) if code == "C03" else (adults, cum_a)
            base = 8 if half == "AM" else 13
            for i in range(k):
                pt = rng.choices(pool, cum_weights=cum, k=1)[0]
                vt = _pick(rng, VISIT_TYPES, vw)
                lead = min(90, max(1, round(rng.lognormvariate(LEAD_MU[vt], 0.7))))
                hour = base + i * 4 // slots
                z = (BASE_LOGIT + shift + WEEKDAY_EFFECT[day.weekday()]
                     + HOUR_EFFECT[_hour_band(hour)] + LEAD_EFFECT[_lead_band(lead)]
                     + VISIT_EFFECT[vt] + PAYER_EFFECT[pt.payer] + AGE_EFFECT[_band(pt.age)]
                     + LANGUAGE_EFFECT[pt.language] + prov_eff[prov] + pt.u)
                booked = day - timedelta(days=lead)
                cancel = ""
                if rng.random() < 0.06 + 0.0008 * lead:
                    status = "cancelled"
                    cancel = (booked + timedelta(days=rng.randint(0, lead - 1))).isoformat()
                else:
                    status = "no_show" if rng.random() < _sigmoid(z) else "completed"
                recs.append(Rec(
                    len(recs), day, code, slots, half, prov, pt.key, vt, pt.payer, pt.language,
                    str(pt.age), booked.isoformat(), day.isoformat(),
                    f"{hour:02d}:{(i * 15) % 60:02d}", status, cancel))
        day += timedelta(days=1)
    return recs


def _take(rng: random.Random, recs: list[Rec], n: int, tag: str, pred=None) -> list[Rec]:
    free = [r for r in recs if not r.tag and (pred is None or pred(r))]
    if len(free) < n:
        raise AssertionError(f"not enough rows to plant {n} {tag} defects ({len(free)} left)")
    out = rng.sample(free, n)
    for r in out:
        r.tag = tag
    return out


KEPT_TAGS = {"", "NS009", "NS013", "NS014"}


def plant(rng: random.Random, recs: list[Rec]) -> None:
    """Damage a known number of rows, then add the over-capacity sessions."""
    for r in _take(rng, recs, PLANTED["NS002"], "NS002"):
        r.status = ""
    for r, v in zip(_take(rng, recs, PLANTED["NS003"], "NS003"),
                    ("scheduled", "pending", "rescheduled", "tbd"), strict=True):
        r.status = v
    for r, k in zip(_take(rng, recs, PLANTED["NS004"], "NS004"), (1, 2, 5, 9), strict=True):
        r.booked = (r.day + timedelta(days=k)).isoformat()
    for r, v in zip(_take(rng, recs, PLANTED["NS005"], "NS005"), ("C99", "C77", "ZZ"),
                    strict=True):
        r.clinic = v
    for r, d in zip(_take(rng, recs, PLANTED["NS007"], "NS007", lambda x: x.status == "completed"),
                    (date(2026, 12, 3), date(2026, 12, 18), date(2027, 1, 12),
                     date(2027, 2, 9)), strict=True):
        r.day_s = d.isoformat()
    bad = _take(rng, recs, PLANTED["NS008"], "NS008")
    bad[0].booked = "2026-02-30"
    bad[1].day_s = "14-Mar-2026"
    bad[2].time = "9am"
    bad[3].age = "forty"
    bad[4].time = "25:70"
    bad[5].booked = "yesterday"
    for r in _take(rng, recs, PLANTED["NS009"], "NS009"):
        r.patient = ""
    for r in _take(rng, recs, PLANTED["NS010"], "NS010", lambda x: x.status == "cancelled"):
        r.status = "no_show"
    for r, v in zip(_take(rng, recs, PLANTED["NS013"], "NS013"),
                    ("", "", "", "Unknown", "Unknown", "UNK-7", "???"), strict=True):
        r.payer = v
    for r, v in zip(_take(rng, recs, PLANTED["NS014"], "NS014"), ("-3", "130", "211", "999"),
                    strict=True):
        r.age = v
    counted: dict[tuple[str, date, str], int] = {}
    for r in recs:
        if r.tag in KEPT_TAGS and r.status in ("completed", "no_show"):
            counted[(r.clinic, r.day, r.half)] = counted.get((r.clinic, r.day, r.half), 0) + 1
    full = sorted(k for k, n in counted.items()
                  if n == next(c[3] for c in CLINICS if c[0] == k[0]))
    for key in rng.sample(full, PLANTED["NS006"]):
        src = next(r for r in recs if (r.clinic, r.day, r.half) == key and not r.tag
                   and r.status in ("completed", "no_show"))
        extra = Rec(len(recs), src.day, src.clinic, src.slots, src.half, src.provider,
                    src.patient, src.visit_type, src.payer, src.language, src.age, src.booked,
                    src.day_s, "16:45" if src.half == "PM" else "11:45", "completed", "",
                    "NS006")
        recs.append(extra)


def build(seed: int = SEED) -> tuple[dict[str, str], Truth]:
    rng = random.Random(seed)
    recs = simulate(rng)
    plant(rng, recs)
    ordered = sorted(recs, key=lambda r: (r.day, r.serial))
    for i, r in enumerate(ordered, start=1):
        r.eid = f"APT{i:06d}"
    rows = [r.cells() for r in ordered]
    dup_ids = []
    for r in _take(rng, ordered, PLANTED["NS001"], "dup-original"):
        rows.append(r.cells())
        dup_ids.append(r.eid)
    crows: list[list[object]] = [[c[0], c[1], c[2], c[3]] for c in CLINICS]
    crows.append(["C97", "Retired clinic, no slots (fictional)", "Primary care", 0])
    crows.append(["C98", "Retired clinic, bad slots (fictional)", "Primary care", "n/a"])
    crows.append(list(crows[2]))
    flags: dict[str, list[str]] = {
        rule: [r.eid for r in ordered if r.tag == rule]
        for rule in PLANTED if rule not in ("NS001", "NS006", "NS011", "NS012")}
    flags["NS001"] = dup_ids
    flags["NS006"] = [f"{r.clinic} {r.day.isoformat()} {r.half}" for r in ordered
                      if r.tag == "NS006"]
    flags["NS011"] = ["C97", "C98"]
    flags["NS012"] = ["C03"]
    files = {
        "clinics.csv": _csv(CLINIC_COLUMNS, crows),
        "appointments.csv": _csv(APPT_COLUMNS, rows),
        "policy.toml": POLICY_TOML,
    }
    return files, Truth(flags)


def _csv(header: list[str], rows: list[list[object]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def generate(seed: int = SEED) -> dict[str, str]:
    return build(seed)[0]


def write_demo(out_dir: str | Path, seed: int = SEED) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for rel, text in generate(seed).items():
        p = out / rel
        p.write_bytes(text.encode("utf-8"))
        paths.append(p)
    return paths
