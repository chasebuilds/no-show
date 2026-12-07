"""Logistic regression by IRLS (Newton steps) on binary features, with a ridge penalty.

There is no randomness: the same rows always give the same coefficients.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from no_show.stats import solve

_LN2_HI = 6.93147180369123816490e-01  # ln 2 split in two (fdlibm): k * _LN2_HI is exact
_LN2_LO = 1.90821492927058770002e-10
_INV_LN2 = 1.44269504088896338700e+00


def exp(x: float) -> float:
    """e**x from + - * / and ldexp only, so every platform returns the same bits.

    math.exp comes from the C library and differs in the last bit between Windows and Linux,
    which moved the model's coefficients and the overbooking plan. This is within 2 ulp of the
    true value for |x| <= 700, which is all the model uses.
    """
    if x > 709.0:
        return math.inf
    if x < -745.0:
        return 0.0
    k = round(x * _INV_LN2)
    r = (x - k * _LN2_HI) - k * _LN2_LO  # |r| <= 0.35
    p = 1.0
    for n in range(18, 0, -1):  # Taylor series by Horner; the 18th term is below 1e-20
        p = 1.0 + r * p / n
    return math.ldexp(p, k)


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + exp(-min(z, 700.0)))
    e = exp(max(z, -700.0))
    return e / (1.0 + e)


@dataclass(frozen=True)
class Fit:
    beta: tuple[float, ...]
    iterations: int
    converged: bool
    log_loss: float


def predict(beta: Sequence[float], idx: Sequence[int]) -> float:
    return sigmoid(math.fsum(beta[i] for i in idx))


def fit(rows: Sequence[tuple[Sequence[int], int]], p: int, ridge: float = 1.0,
        max_iter: int = 50, tol: float = 1e-8) -> Fit:
    """Fit P(y=1) = sigmoid(sum of beta over the active indices). Index 0 is not penalized."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(lambda: [0, 0])
    for idx, y in rows:
        g = groups[tuple(idx)]
        g[0] += 1
        g[1] += 1 if y else 0
    beta = [0.0] * p
    converged = False
    it = 0
    while it < max_iter:
        it += 1
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)]
        for idx, (n, k) in groups.items():
            pr = predict(beta, idx)
            w = max(n * pr * (1 - pr), 1e-12)
            r = k - n * pr
            for i in idx:
                grad[i] += r
                hi = hess[i]
                for j in idx:
                    hi[j] += w
        for i in range(1, p):
            grad[i] -= ridge * beta[i]
            hess[i][i] += ridge
        hess[0][0] += 1e-9
        step = solve(hess, grad)
        for i in range(p):
            beta[i] += step[i]
        if max(abs(s) for s in step) < tol:
            converged = True
            break
    loss = 0.0
    total = 0
    for idx, (n, k) in groups.items():
        pr = min(max(predict(beta, idx), 1e-15), 1 - 1e-15)
        loss -= k * math.log(pr) + (n - k) * math.log(1 - pr)
        total += n
    return Fit(tuple(beta), it, converged, loss / total if total else 0.0)
