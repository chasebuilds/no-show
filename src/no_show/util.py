"""Small formatting helpers."""

from __future__ import annotations

from datetime import date


def no_neg_zero(text: str, sign: str = "") -> str:
    """Replace the minus on a formatted number whose digits are all zero ("-0.0" is "0.0")."""
    if text.startswith("-") and not any(c in "123456789" for c in text):
        return sign + text[1:]
    return text


def num(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else no_neg_zero(f"{x:,.{nd}f}")


def pct(x: float | None, nd: int = 1) -> str:
    return "-" if x is None else no_neg_zero(f"{100 * x:.{nd}f}") + "%"


def signed(x: float | None, nd: int = 3) -> str:
    return "-" if x is None else no_neg_zero(f"{x:+,.{nd}f}", "+")


def iso(d: date | None) -> str:
    return "" if d is None else d.isoformat()
