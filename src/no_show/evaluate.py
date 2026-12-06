"""Split by date, fit the logistic model, and score it: AUC, Brier, calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from no_show import logit
from no_show.features import Encoder, active, fit_encoder
from no_show.model import Policy, Visit
from no_show.stats import CalBin, auc, brier, calibration_bins


@dataclass(frozen=True)
class Scored:
    visit: Visit
    p: float  # predicted probability of a no-show

    @property
    def y(self) -> int:
        return self.visit.y


@dataclass(frozen=True)
class ModelResult:
    split: date
    n_train: int
    n_test: int
    base_train: float
    base_test: float
    auc_train: float | None
    auc_test: float | None
    brier_test: float | None
    brier_reference: float | None  # Brier of always predicting the training base rate
    skill: float | None  # 1 - brier / brier_reference
    calibration: list[CalBin]
    encoder: Encoder
    beta: tuple[float, ...]
    iterations: int
    converged: bool
    scored: list[Scored]  # the test rows


def split_date(visits: list[Visit], pol: Policy) -> date | None:
    """First day of the test period, or None when the data cannot be split."""
    if pol.test_start is not None:
        return pol.test_start
    months = sorted({v.month for v in visits})
    if len(months) < 2:
        return None
    k = min(pol.test_months, len(months) - 1)
    y, m = months[-k].split("-")
    return date(int(y), int(m), 1)


def fit_model(visits: list[Visit], pol: Policy) -> ModelResult | None:
    """Train on days before the split date, test on the rest. None if either side is empty."""
    cut = split_date(visits, pol)
    if cut is None:
        return None
    train = [v for v in visits if v.day < cut]
    test = [v for v in visits if v.day >= cut]
    if not train or not test:
        return None
    enc = fit_encoder(train)
    f = logit.fit([(active(enc, v), v.y) for v in train], len(enc.names), pol.ridge)

    def score(rows: list[Visit]) -> list[Scored]:
        return [Scored(v, logit.predict(f.beta, active(enc, v))) for v in rows]

    tr, te = score(train), score(test)
    base_tr = sum(v.y for v in train) / len(train)
    ys = [s.y for s in te]
    ps = [s.p for s in te]
    b = brier(ps, ys)
    ref = brier([base_tr] * len(te), ys)
    return ModelResult(
        split=cut, n_train=len(train), n_test=len(test), base_train=base_tr,
        base_test=sum(ys) / len(ys), auc_train=auc([s.p for s in tr], [s.y for s in tr]),
        auc_test=auc(ps, ys), brier_test=b, brier_reference=ref,
        skill=None if b is None or not ref else 1 - b / ref,
        calibration=calibration_bins(ps, ys, 10), encoder=enc, beta=f.beta,
        iterations=f.iterations, converged=f.converged, scored=te)


def coefficients(m: ModelResult) -> list[tuple[str, float, float | None]]:
    """(feature, coefficient, odds ratio against the reference level)."""
    out = []
    for name, b in zip(m.encoder.names, m.beta, strict=True):
        out.append((name, b, None if name == "intercept" else _exp(b)))
    return out


def _exp(x: float) -> float:
    return math.exp(max(min(x, 50.0), -50.0))
