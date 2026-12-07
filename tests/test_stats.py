import math
import random

import pytest

from no_show.stats import (
    auc,
    brier,
    calibration_bins,
    mean,
    pb_pmf,
    safe_div,
    solve,
    wilson,
)


def test_safe_div_and_mean():
    assert safe_div(1, 4) == 0.25 and safe_div(1, 0) is None
    assert mean([1, 2, 3]) == 2 and mean([]) is None


def test_wilson_empty():
    assert wilson(0, 0) == (None, None)


def test_wilson_symmetric_at_half():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert lo + hi == pytest.approx(1.0)


@pytest.mark.parametrize("k,n", [(0, 10), (10, 10), (3, 50), (1, 1), (0, 1), (250, 1000)])
def test_wilson_contains_rate_and_stays_in_unit(k, n):
    lo, hi = wilson(k, n)
    assert 0 <= lo <= k / n <= hi <= 1


def test_wilson_narrows_with_n():
    a, b = wilson(10, 100), wilson(100, 1000)
    assert (b[1] - b[0]) < (a[1] - a[0])


def test_auc_perfect_reversed_and_tied():
    assert auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5


def test_auc_hand_worked():
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75


def test_auc_one_class_is_none():
    assert auc([0.1, 0.2], [1, 1]) is None and auc([0.1, 0.2], [0, 0]) is None


def test_auc_matches_pairwise_count():
    rng = random.Random(7)
    s = [round(rng.random(), 1) for _ in range(60)]
    y = [1 if rng.random() < 0.4 else 0 for _ in s]
    pos = [a for a, b in zip(s, y, strict=True) if b]
    neg = [a for a, b in zip(s, y, strict=True) if not b]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    assert auc(s, y) == pytest.approx(wins / (len(pos) * len(neg)))


def test_sums_are_exact_on_every_python():
    # Left-to-right float addition (Python 3.11's sum()) gives 0.23000000000000004 and
    # 0.9999999999999999 / 4 here; 3.12+ compensates. fsum is correctly rounded everywhere.
    probs = [0.1, 0.1, 0.1, 0.7]
    assert brier(probs, [0, 1, 0, 1]) == 0.23
    assert mean([0.1, 0.7, 0.1, 0.1]) == 0.25
    assert calibration_bins([0.1, 0.7, 0.1, 0.1], [0, 1, 0, 0], 1)[0].mean_pred == 0.25


def test_brier():
    assert brier([], []) is None
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == 0.25
    assert brier([0.2, 0.8], [1, 1]) == pytest.approx((0.64 + 0.04) / 2)


def test_calibration_bins_equal_counts_and_order():
    p = [i / 100 for i in range(100)]
    y = [1 if i >= 50 else 0 for i in range(100)]
    bins = calibration_bins(p, y, 10)
    assert [b.n for b in bins] == [10] * 10
    assert [b.bin for b in bins] == list(range(1, 11))
    assert all(a.mean_pred < b.mean_pred for a, b in zip(bins, bins[1:], strict=False))
    assert bins[0].observed == 0.0 and bins[-1].observed == 1.0


def test_calibration_gap_is_pred_minus_observed():
    b = calibration_bins([0.3, 0.3, 0.3, 0.3], [1, 0, 0, 0], 1)[0]
    assert b.gap == pytest.approx(0.05)


def test_calibration_bins_fewer_rows_than_bins():
    bins = calibration_bins([0.1, 0.9], [0, 1], 10)
    assert sum(b.n for b in bins) == 2 and len(bins) == 2


def test_calibration_bins_rejects_zero():
    with pytest.raises(ValueError):
        calibration_bins([0.1], [0], 0)


def test_pb_pmf_known_values():
    assert pb_pmf([]) == [1.0]
    assert pb_pmf([0.5, 0.5]) == pytest.approx([0.25, 0.5, 0.25])
    assert pb_pmf([1.0, 1.0, 0.0]) == pytest.approx([0, 0, 1, 0])
    assert pb_pmf([0.2, 0.7]) == pytest.approx([0.24, 0.62, 0.14])


@pytest.mark.parametrize("seed", range(8))
def test_pb_pmf_sums_to_one_and_has_right_mean(seed):
    rng = random.Random(seed)
    ps = [rng.random() for _ in range(rng.randint(1, 25))]
    pmf = pb_pmf(ps)
    assert len(pmf) == len(ps) + 1
    assert sum(pmf) == pytest.approx(1.0)
    assert sum(s * m for s, m in enumerate(pmf)) == pytest.approx(sum(ps))
    var = sum(p * (1 - p) for p in ps)
    mu = sum(ps)
    assert sum((s - mu) ** 2 * m for s, m in enumerate(pmf)) == pytest.approx(var)


def test_pb_pmf_matches_binomial_when_equal():
    n, p = 6, 0.3
    pmf = pb_pmf([p] * n)
    for k in range(n + 1):
        assert pmf[k] == pytest.approx(math.comb(n, k) * p**k * (1 - p) ** (n - k))


@pytest.mark.parametrize("bad", [-0.1, 1.1, 2.0])
def test_pb_pmf_rejects_bad_probability(bad):
    with pytest.raises(ValueError):
        pb_pmf([0.5, bad])


def test_solve_known_system():
    assert solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0]) == pytest.approx([1.0, 3.0])


def test_solve_needs_pivoting():
    assert solve([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0]) == pytest.approx([3.0, 2.0])


def test_solve_singular_raises():
    with pytest.raises(ValueError):
        solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


@pytest.mark.parametrize("seed", range(5))
def test_solve_random_roundtrip(seed):
    rng = random.Random(seed)
    n = 6
    a = [[rng.uniform(-1, 1) + (5 if i == j else 0) for j in range(n)] for i in range(n)]
    x = [rng.uniform(-3, 3) for _ in range(n)]
    b = [sum(a[i][j] * x[j] for j in range(n)) for i in range(n)]
    assert solve(a, b) == pytest.approx(x)
