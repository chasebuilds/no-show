from datetime import date

import pytest

from no_show.util import iso, num, pct, signed


@pytest.mark.parametrize("fn,arg", [(num, None), (pct, None), (signed, None)])
def test_none_is_a_dash(fn, arg):
    assert fn(arg) == "-"


def test_num():
    assert num(1234.567) == "1,234.57" and num(1234.567, 0) == "1,235"


def test_pct():
    assert pct(0.1634) == "16.3%" and pct(0.1634, 0) == "16%" and pct(0) == "0.0%"


def test_signed():
    assert signed(0.02) == "+0.020" and signed(-0.5, 1) == "-0.5"


@pytest.mark.parametrize("fn,x,out", [
    (num, -1e-17, "0.00"), (pct, -1e-9, "0.0%"), (signed, -1e-9, "+0.000"),
    (signed, -0.0, "+0.000"), (num, -0.006, "-0.01"), (signed, -0.0006, "-0.001")])
def test_no_negative_zero(fn, x, out):
    assert fn(x) == out


def test_iso():
    assert iso(date(2026, 3, 4)) == "2026-03-04" and iso(None) == ""
