"""Logistic regression by IRLS (Newton steps) on binary features, with a ridge penalty.

There is no randomness: the same rows always give the same coefficients.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from no_show.stats import solve


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 700.0)))
    e = math.exp(max(z, -700.0))
    return e / (1.0 + e)


@dataclass(frozen=True)
class Fit:
    beta: tuple[float, ...]
    iterations: int
    converged: bool
    log_loss: float


def predict(beta: Sequence[float], idx: Sequence[int]) -> float:
    return sigmoid(sum(beta[i] for i in idx))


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
