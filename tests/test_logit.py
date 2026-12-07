import math

import pytest

from no_show import logit


@pytest.mark.parametrize("x,bits", [
    (0.5, "0x1.a61298e1e069cp+0"), (-3.25, "0x1.3da368521902dp-5"),
    (10.0, "0x1.5829dcf950560p+14"), (-700.0, "0x1.14f2b0fb9307fp-1010"),
    (700.0, "0x1.d945df4f8ec8ep+1009"), (1.0, "0x1.5bf0a8b14576ap+1")])
def test_exp_gives_the_same_bits_on_every_platform(x, bits):
    # math.exp comes from the C library and differs in the last bit between Windows and Linux.
    assert logit.exp(x).hex() == bits


def test_exp_is_within_one_ulp_of_math_exp():
    xs = [i / 7 for i in range(-4900, 4901)] + [-700.0, 700.0, 0.0, 1e-300, -1e-300]
    for x in xs:
        assert abs(logit.exp(x) - math.exp(x)) <= math.ulp(math.exp(x)), x
    assert logit.exp(0.0) == 1.0 and logit.exp(800.0) == math.inf and logit.exp(-800.0) == 0.0


def test_sigmoid_bits_are_fixed():
    assert logit.sigmoid(0.3).hex() == "0x1.261d545e46a8bp-1"
    assert logit.sigmoid(0.0) == 0.5


def two_groups(rate_a=0.2, rate_b=0.5, n=1000):
    rows = []
    for g, rate in ((0, rate_a), (1, rate_b)):
        k = round(n * rate)
        idx = (0, 1) if g else (0,)
        rows += [(idx, 1)] * k + [(idx, 0)] * (n - k)
    return rows


@pytest.mark.parametrize("z", [-800, -30, -1, 0, 1, 30, 800])
def test_sigmoid_is_stable_and_bounded(z):
    assert 0.0 <= logit.sigmoid(z) <= 1.0


def test_sigmoid_known_values():
    assert logit.sigmoid(0) == 0.5
    assert logit.sigmoid(2) + logit.sigmoid(-2) == pytest.approx(1.0)
    assert logit.sigmoid(math.log(3)) == pytest.approx(0.75)


def test_fit_recovers_known_log_odds():
    f = logit.fit(two_groups(), 2, ridge=1e-6)
    assert f.converged
    assert f.beta[0] == pytest.approx(math.log(0.2 / 0.8), abs=1e-3)
    assert f.beta[1] == pytest.approx(math.log(1.0) - math.log(0.2 / 0.8), abs=1e-3)


def test_intercept_only_predicts_the_base_rate():
    rows = [((0,), 1)] * 30 + [((0,), 0)] * 70
    f = logit.fit(rows, 1)
    assert logit.predict(f.beta, (0,)) == pytest.approx(0.3, abs=1e-6)


def test_fit_is_deterministic():
    a = logit.fit(two_groups(), 2)
    b = logit.fit(two_groups(), 2)
    assert a == b


def test_row_order_does_not_matter():
    rows = two_groups(n=40)
    assert logit.fit(rows, 2).beta == pytest.approx(logit.fit(rows[::-1], 2).beta)


def test_ridge_shrinks_a_coefficient():
    weak = logit.fit(two_groups(), 2, ridge=0.001).beta[1]
    strong = logit.fit(two_groups(), 2, ridge=50.0).beta[1]
    assert abs(strong) < abs(weak)


def test_intercept_is_not_penalized():
    rows = [((0,), 1)] * 30 + [((0,), 0)] * 70
    for ridge in (0.1, 10.0, 1000.0):
        f = logit.fit(rows, 1, ridge=ridge)
        assert logit.predict(f.beta, (0,)) == pytest.approx(0.3, abs=1e-6)


def test_perfect_separation_stays_finite_with_ridge():
    rows = [((0, 1), 1)] * 50 + [((0,), 0)] * 50
    f = logit.fit(rows, 2, ridge=1.0)
    assert all(abs(b) < 20 for b in f.beta)
    assert f.converged


def test_predictions_follow_the_data_direction():
    f = logit.fit(two_groups(), 2)
    assert logit.predict(f.beta, (0, 1)) > logit.predict(f.beta, (0,))


def test_log_loss_is_below_chance_for_informative_feature():
    f = logit.fit(two_groups(), 2)
    assert 0 < f.log_loss < math.log(2)


def test_empty_rows_do_not_crash_on_intercept_only():
    f = logit.fit([], 1)
    assert f.log_loss == 0.0


@pytest.mark.parametrize("max_iter", [1, 2])
def test_max_iter_is_respected(max_iter):
    f = logit.fit(two_groups(), 2, max_iter=max_iter, tol=1e-30)
    assert f.iterations == max_iter and not f.converged


def test_three_feature_recovery():
    # cells: (a, b) each with a different exact rate
    cells = {(0,): 0.1, (0, 1): 0.25, (0, 2): 0.4, (0, 1, 2): 0.6}
    rows = []
    for idx, r in cells.items():
        rows += [(idx, 1)] * round(2000 * r) + [(idx, 0)] * round(2000 * (1 - r))
    f = logit.fit(rows, 3, ridge=1e-6)
    for idx, r in cells.items():
        assert logit.predict(f.beta, idx) == pytest.approx(r, abs=0.04)
