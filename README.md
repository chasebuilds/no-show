# no-show

[![ci](https://github.com/chasebuilds/no-show/actions/workflows/ci.yml/badge.svg)](https://github.com/chasebuilds/no-show/actions) ![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![license MIT](https://img.shields.io/badge/license-MIT-green)

A no-show analytics tool for outpatient clinic managers and scheduling analysts. Feed it a table of
clinics (slots per session) and a file of appointments (patient key, clinic, provider, visit
type, payer, language, age, booking date, appointment date and time, status). It reports the
no-show rate by clinic, provider, weekday, hour, lead time, visit type, payer and prior no-show
history, each with a 95% interval; fits a logistic regression (stdlib only, fit by IRLS) on the
days before a split date and scores it on the days after, with AUC, Brier score, a calibration
table and a reliability chart; simulates overbooking for every clinic session with the exact
Poisson-binomial distribution of arrivals and recommends the extra bookings that keep expected
overflow under a policy threshold; checks calibration and false positive and negative rates by
age band, payer and language; and flags records that look wrong so you can review them before you
trust a number.

**Who it's for:** clinic operations managers, scheduling and access analysts, and quality teams
who need to turn an appointment extract into no-show drivers, a risk score for outreach, an
overbooking plan with its trade-off, and a list of records to check first.

**All data in this repository is synthetic.** The demo files come from a seeded generator in the
repo. They describe no real patient, clinic or date of care, and no protected health information
(PHI) is used, stored or needed. Clinic codes such as "C01" are fictional, patient keys such as
"PT00123" and appointment ids such as "APT000123" are placeholders, and every rate is invented by
the generator. Do not put real patient data into the demo folders, an issue or a pull request.

**Responsible use.** The model is there to support outreach: reminder calls, transport help,
easier rescheduling. It must never be used to deny, delay or double-book care for a person or a
group. Overbooking by group is a known equity risk, because the patients rated as likely
no-shows are the ones placed in crowded sessions. Read the fairness tab before switching any
overbooking on, and review who sits in the sessions booked past capacity.

![Overview of the no-show report, light theme](docs/overview-light.png)

![Overbooking plan, dark theme](docs/overbooking-dark.png)

[Live example report](https://chasebuilds.github.io/no-show/example-report.html) (the committed demo, rendered from synthetic data).

## What it answers

Numbers below are from the committed synthetic demo.

- What is the no-show rate and what drives it? 16.3% of 14,446 counted appointments (2,355 no-shows). Lead time is the clearest driver: 9.1% at 0-3 days, 26.6% at 31+ days. Patients with 2+ prior no-shows miss 29.2% of visits against 10.0% for patients with prior visits and no no-shows. Medicaid is 21.6% against 10.3% for Medicare, and Behavioral Health (C06) is 22.2% against 12.8% in Cardiology (C04).
- How well can a model predict it? Fit on 10,859 appointments before 2026-09-01, scored on 3,587 from that date: AUC 0.716 (0.695 on the training rows) and Brier score 0.1263 against 0.1388 for always predicting the base rate. The signal is real but modest, and the deciles lean high: the model predicts 25.7% in the eighth decile where 19.5% no-showed.
- How many extra bookings can the clinics add? 952 extra bookings across 397 of 468 test sessions, at most 4 per session and at most 0.10 expected overflow patients per session. Most of them fill slots left open; 173 sessions end up booked past capacity. Expected idle slots fall from 1,462 to 678 and expected overflow rises from 0.1 to 10.8 patients over the three test months.
- Is the model fair across groups? It never sees payer, age or language, and it over-predicts for patients 65 and older (+5.3 points) and Medicare patients (+4.8 points); Self-pay patients get a false positive rate of 43.6%, flagged for review. These groups are reviewed for outreach fairness, not used to decide who gets care.
- Which records need review first? 15,586 appointments were read, 14,446 counted, 34 left out and 1,106 cancelled (not counted); 62 flags (31 error, 31 warning) cover every rule.

- Stdlib only at runtime (Python 3.11+). No numpy, no pandas, no scikit-learn.
- Outputs: text, JSON, CSV, and a self-contained HTML report with inline SVG charts (no CDN,
  no external assets, no chart library).
- Rules are labelled `NS001` to `NS014` so a flag can be cited, filtered and tracked.
- Everything is deterministic: the data generator is seeded, the logistic fit has no randomness,
  and the overbooking simulator is exact arithmetic, not Monte Carlo.
- Related: [case-mix](https://github.com/chasebuilds/case-mix), a hospital case mix analyzer,
  [hai-rates](https://github.com/chasebuilds/hai-rates), an infection surveillance tool,
  [ed-flow](https://github.com/chasebuilds/ed-flow), an ED throughput analyzer, and
  [bed-census](https://github.com/chasebuilds/bed-census), an inpatient census analyzer, all built
  the same way.

## Quickstart

```sh
git clone https://github.com/chasebuilds/no-show
cd no-show
python -m pip install .

no-show demo demo-data                         # writes synthetic inputs + every report
no-show report demo-data                       # text report to stdout
no-show report demo-data --format html -o report.html
no-show report demo-data --format json -o report.json
no-show rates demo-data --by lead              # no-show rate with 95% intervals as CSV
no-show model demo-data --show calibration     # decile calibration table as CSV
no-show model demo-data --show coefficients    # coefficients and odds ratios as CSV
no-show overbook demo-data --by session        # one plan row per clinic session
no-show overbook demo-data --threshold 0.05 --max-extra 2
no-show fairness demo-data                     # calibration and error rates by group
no-show fairness demo-data --exposure          # who sits in sessions booked past capacity
no-show flags demo-data --rule NS006           # data-quality flags, one rule
no-show scores demo-data -o scores.csv         # predicted risk for every test appointment
```

`--as-of YYYY-MM-DD` sets the date after which a recorded outcome counts as future (default:
`as_of` in the policy file, else today). `--policy PATH` points at another policy file.
`--test-start` (`YYYY-MM-DD` or `YYYY-MM`), `--threshold`, `--max-extra` and
`--outreach-threshold` override the policy for one run. Exit code 2 means bad input, and the
message names the file and line.

The committed demo lives in [examples/demo](examples/demo) (inputs) and
[examples/demo/out](examples/demo/out) (every report). The HTML report is
[docs/example-report.html](docs/example-report.html).

## Input

One folder per dataset.

| File | Columns | Notes |
|---|---|---|
| `clinics.csv` | `clinic, name, specialty, slots` | Required. `clinic` and `slots` must exist as columns. `slots` is the number of appointment slots in one session (a clinic, a day and a half-day). |
| `appointments.csv` | `appointment_id, patient_key, clinic, provider, visit_type, payer, language, age, booked_date, appointment_date, appointment_time, status, cancel_date` | Required: `appointment_id`, `clinic`, `appointment_date`, `status`. The rest are optional; a missing optional column is simply not checked. |
| `policy.toml` | see below | Optional; defaults shown below. |

Dates are `YYYY-MM-DD`, times are `HH:MM`. Header matching ignores case and punctuation, and
common names are accepted (`appt_date`, `outcome`, `site`, `financial_class`, ...). Status is
`completed`, `no_show` or `cancelled` (also read: `attended`, `dna`, `canceled`, ...); anything
else is flagged. Payers are read as Medicare, Medicaid, Commercial, Self-pay or Other; anything
else, or blank, is counted as Unknown. A session is a clinic, a date and AM (before 12:00) or
PM.

A bad value in a row never stops the run: it becomes a flag and the row is left out (or, for an
implausible age or an unknown payer, kept and read as Unknown). Only a missing file, a missing
required column, a blank `clinic` in the clinic table, or a bad policy file raises an error.

## Policy file

```toml
org_name = "Synthetic Community Clinics (fictional)"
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
```

Unknown keys are errors, so a typo does not silently do nothing. Without `test_start` the test
period is the last 3 months of the data. Defaults when a key is absent: `threshold` 0.25,
`max_extra` 3.

## How the measures are built

1. **Counting appointments.** An appointment counts when its status is `completed` or `no_show`,
   its clinic is in the clinic table, its dates are readable and in order, its id has not been
   seen before and it is not dated after the as-of date. Cancelled appointments are kept but not
   counted: a cancelled slot was never a chance to attend.
2. **No-show rate.** No-shows over counted appointments, for the clinic and for any group, with a
   95% Wilson score interval. Lift is a group's rate over the overall rate.
3. **Prior history.** For each appointment, the patient's earlier counted visits on strictly
   earlier days: no prior visits, prior visits with no no-shows, 1 prior no-show, or 2 or more.
   Later outcomes never leak into an earlier row. A blank patient key counts as a new patient.
4. **Model.** Logistic regression on binary features: weekday, hour band, lead time band, clinic,
   visit type and prior history, each with its most common level as the reference. Payer, age and
   language are left out on purpose so they can be checked for fairness. It is fit by Newton
   steps (IRLS) with a small ridge penalty, trained on days before the split date and scored on
   the rest. Nothing in the fit is random, so every run gives the same coefficients.
5. **Scores.** AUC by average ranks (ties count half), Brier score as the mean squared error of
   the predicted probability, and a calibration table that sorts the test rows by predicted risk
   and cuts them into ten equal-count bins. The reliability chart plots each bin's mean
   prediction against what happened.
6. **Overbooking.** For one session, each booked patient has a show probability (one minus the
   predicted no-show risk). The number who arrive follows the exact Poisson-binomial
   distribution, built by dynamic programming (no Monte Carlo). With `s` arrivals and `C` slots,
   idle slots are max(0, C - s) and overflow patients are max(0, s - C). The recommendation is
   the largest number of extra bookings, up to `max_extra`, whose expected overflow stays at or
   under `threshold`. Extra patients are assumed to show at their clinic's training-period rate.
   Expected overflow never falls as bookings are added, so the scan stops at the first miss.
   An extra booking in a session booked below capacity first fills an open slot; a session
   counts as overbooked only when booked plus extra exceeds its slots.
7. **Fairness.** For age band, payer and language, on the test rows: observed against mean
   predicted no-show rate (the calibration gap), the share flagged for outreach at or above
   `outreach_threshold`, the false positive rate (flagged among patients who came) and the false
   negative rate (not flagged among patients who no-showed). A group is marked for review when
   its calibration gap or an error rate differs by more than the tolerance; groups under
   `min_group` appointments are shown but not judged. A separate table shows the share of each
   group's appointments that sit in sessions the plan books past capacity.

## Flags

| Rule | Flag | Severity | Row left out? |
|---|---|---|---|
| NS001 | Duplicate appointment id | warning | yes |
| NS002 | Status missing | error | yes |
| NS003 | Status not an allowed value | error | yes |
| NS004 | Appointment date before booking date | error | yes |
| NS005 | Clinic not in the clinic table | error | yes |
| NS006 | Session booked over its slot capacity | warning | no |
| NS007 | Visit outcome recorded for a date after the as-of date | error | yes |
| NS008 | Value could not be read | error | yes |
| NS009 | Patient key missing | warning | no |
| NS010 | Cancelled appointment marked as no-show | error | yes |
| NS011 | Clinic table row unusable | error | yes |
| NS012 | Duplicate clinic in the clinic table | warning | yes |
| NS013 | Payer unknown | warning | no |
| NS014 | Age outside the plausible range | warning | no |

A flag says "review this". It does not say the data is wrong. Each flag has an id such as
`NS006-002`, the source file and line, the appointment id (or session, or clinic) and a message.
A duplicate row is left out and gets only NS001. A blank appointment id counts as unreadable
(NS008). NS006 fires once per session, on the first appointment over capacity. NS010 means a
row says `no_show` but also carries a cancel date. A clinic-table row that is unusable (NS011)
also makes its appointments NS005, because the clinic has no usable slot count. NS009, NS013 and
NS014 are only checked when the file has that column.

## Hand-worked examples

These are asserted by `tests/test_readme.py`.

**AUC.** Scores 0.1, 0.4, 0.35, 0.8 with outcomes 0, 0, 1, 1: three of the four
no-show/show pairs are ranked correctly, so the AUC is 3 / 4 = **0.75**.

**Brier score.** Predictions 0.2 and 0.8 for two no-shows: (0.64 + 0.04) / 2 = **0.34**.

**Poisson-binomial.** Three patients who each show with probability 0.5 give arrivals of 0, 1,
2 or 3 with probabilities 0.125, 0.375, 0.375, 0.125. With 2 slots the expected idle slots are
2 x 0.125 + 1 x 0.375 = **0.625**, the expected overflow is 1 x 0.125 = **0.125**, and the
chance of any overflow patient is **0.125**.

**Extra bookings.** Ten booked patients who each show with probability 0.85, 10 slots, an
overflow threshold of 0.25 and extras who also show at 0.85: the largest number of extra
bookings that keeps expected overflow at or under 0.25 is **1** (expected overflow 0.167, expected
idle slots 0.817); a second extra booking would push expected overflow to 0.586.

**Idle minus overflow.** For any session, expected idle slots minus expected overflow equals
slots minus expected arrivals: 3 patients at 0.5 in 2 slots gives 0.625 - 0.125 = 2 - 1.5 =
**0.5**.

**Wilson interval.** 50 no-shows in 100 appointments: the 95% interval is **40.4% to 59.6%**.

**Prior history.** A patient who completed one visit, then no-showed, then no-showed again has
prior bands New patient, No prior no-shows, 1 prior no-show for those three appointments, and
a fourth appointment is in the 2+ prior no-shows band.

**Demo totals.** The no-show rate is **16.3%**, the AUC **0.716**, the Brier score
**0.1263**, and the plan adds **952** extra bookings. 62 flags, with every rule firing its
planted number of times.

## Sample output

`no-show report examples/demo` (first lines):

<!-- sample-start -->
```text
no-show report: Synthetic Community Clinics (fictional)
As of 2026-12-01. Synthetic data only. Rates describe the appointments in the file, not any real clinic. The model is for outreach (reminder calls, transport help, easier rescheduling), never for denying care. Overbooking by group is an equity risk. Flags are for review.

Summary
  Period / clinics             2025-12 to 2026-11, 6 clinics
  Appointments read / counted  15,586 / 14,446 (34 left out, 1,106 cancelled not counted)
  No-show rate                 16.3% (2,355 of 14,446, 95% interval 15.7% to 16.9%)
  Patients / sessions          2,390 / 1,879
  Model train / test           10,859 before 2026-09-01 / 3,587 from 2026-09-01
  AUC test (train)             0.716 (0.695)
  Brier test / constant rate   0.1263 / 0.1388
  Overbooking plan             952 extra bookings in 397 of 468 sessions (173 past capacity)
  Flags                        62 (31 error, 31 warning)
```
<!-- sample-end -->

## Development

```sh
python -m pip install -e ".[dev]"
ruff check .
python -m pytest
```

The suite has 859 tests (`tests/test_readme.py` asserts the README never claims more than the
suite holds). The demo is deterministic (`random.Random(20261210)`); a test regenerates it and
compares every file byte for byte with `examples/` and `docs/example-report.html`. The generator
simulates 12 months of sessions across 6 clinics and about 2,400 patients with a latent
no-show tendency, applies weekday, hour, lead time, visit type, clinic, payer, age and language
effects, then damages a known number of records on purpose so every flag rule has something to
find. The rest of the data is clean, so the flags a run reports equal the plan. The signal is
modest on purpose, giving an AUC around 0.72 rather than a perfect model.

## Honest limits

- **Synthetic data only.** Every appointment, patient and number here is invented. The generator
  plants known defects and a known signal, so the demo results show that the pipeline can find
  them, not anything about a real clinic.
- **A risk score is not a verdict on a person.** Use it to offer reminders, transport help and
  flexible scheduling. Never use it to deny, delay or double-book care.
- **Overbooking by group is an equity risk.** The plan targets sessions, not people, but the
  patients rated as likely no-shows sit in the crowded sessions. Check the exposure table, set a
  low threshold, and treat overflow patients (people who came and found no slot) as the cost.
- **The overbooking numbers are expectations, not guarantees.** They assume the predicted show
  probabilities are right and that patients show independently of each other, and that extra
  bookings show at the clinic's training-period rate. A real session can differ.
- **The model leaves out payer, age and language on purpose.** That makes the fairness check
  informative, and it also means the model is miscalibrated for the groups it cannot see.
  Adding those features would be a policy decision, not a free improvement.
- **Small groups are fragile.** Rates and error rates on a handful of appointments move a lot;
  groups under `min_group` are shown but not judged.
- **Prediction is not causation.** A high lead-time rate does not mean shortening lead time
  would remove no-shows.
- **Not a reporting or compliance tool.** Nothing here submits data or says a clinic meets or
  misses a requirement. Flags are prompts for review.
- **Data you bring is your responsibility.** If you run this on real data, handle it under your
  organization's privacy rules; the tool does not de-identify anything.
- Not affiliated with any health system.
- Not medical, legal or compliance advice.

## License

MIT. See [LICENSE](LICENSE).
