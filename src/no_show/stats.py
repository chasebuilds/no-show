"""Statistics helpers: rates, Wilson interval, AUC, Brier, calibration, Poisson-binomial."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def mean(xs: Sequence[float]) -> float | None:
    return math.fsum(xs) / len(xs) if xs else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Area under the ROC curve by average ranks (ties count half). None if one class."""
    n1 = sum(1 for y in labels if y)
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    pos = sum(ranks[i] for i, y in enumerate(labels) if y)
    return (pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def brier(probs: Sequence[float], labels: Sequence[int]) -> float | None:
    if not probs:
        return None
    return math.fsum((p - y) * (p - y) for p, y in zip(probs, labels, strict=True)) / len(probs)


@dataclass(frozen=True)
class CalBin:
    bin: int
    n: int
    mean_pred: float
    observed: float

    @property
    def gap(self) -> float:
        return self.mean_pred - self.observed


def calibration_bins(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> list[CalBin]:
    """Equal-count bins by predicted probability (ties broken by position)."""
    if bins < 1:
        raise ValueError("bins must be at least 1")
    n = len(probs)
    order = sorted(range(n), key=lambda i: (probs[i], i))
    out: list[CalBin] = []
    for b in range(bins):
        idx = order[b * n // bins:(b + 1) * n // bins]
        if not idx:
            continue
        out.append(CalBin(len(out) + 1, len(idx), math.fsum(probs[i] for i in idx) / len(idx),
                          sum(labels[i] for i in idx) / len(idx)))
    return out


def pb_pmf(probs: Sequence[float]) -> list[float]:
    """Exact Poisson-binomial pmf: P(S = s) for s = 0..len(probs), by dynamic programming."""
    pmf = [1.0]
    for p in probs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of range: {p}")
        nxt = [0.0] * (len(pmf) + 1)
        for s, mass in enumerate(pmf):
            nxt[s] += mass * (1 - p)
            nxt[s + 1] += mass * p
        pmf = nxt
    return pmf


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            raise ValueError("singular matrix")
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - math.fsum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x
