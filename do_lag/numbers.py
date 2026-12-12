"""Exact fixed-point parsing helpers.

Every incoming value is interpreted as an exact rational of the form
``mantissa * 10 ** exponent``.  No binary floating point is used anywhere in
the analysis path, which is what lets the service survive the ``1e7``-scale DC
baseline of the dissolved-oxygen probe without losing the sub-unit signal.
"""

from __future__ import annotations

import math
from decimal import Decimal

__all__ = ["parse_decimal", "compare_scaled", "POW10_CACHE"]


POW10_CACHE: dict[int, int] = {0: 1}


def _pow10(k: int) -> int:
    p = POW10_CACHE.get(k)
    if p is None:
        p = 10 ** k
        POW10_CACHE[k] = p
    return p


def parse_decimal(value) -> tuple[int, int]:
    """Return ``(mantissa, exponent)`` with ``value == mantissa * 10**exponent``.

    Accepts ``int``, ``float``, :class:`decimal.Decimal` and strings.  Floats
    are expanded through their shortest round-tripping decimal representation
    so that, for example, ``0.1`` becomes ``(1, -1)`` rather than the binary
    noise inside the float.  Trailing zeros are normalised away.
    """

    if value.__class__ is str:
        return _parse_str(value.strip())
    if isinstance(value, bool):  # bool is an int subclass; reject ambiguity
        raise TypeError("boolean is not a numeric sample value")
    if isinstance(value, int):
        return _normalise(value, 0)
    if isinstance(value, Decimal):
        sign, digits, exp = value.as_tuple()
        if not isinstance(exp, int):
            # NaN / Infinity
            raise ValueError(f"non-finite decimal sample value: {value!r}")
        m = 0
        for d in digits:
            m = m * 10 + d
        if sign:
            m = -m
        return _normalise(m, exp)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"non-finite sample value: {value!r}")
        return _parse_str(repr(value))

    return _parse_str(str(value))


def _parse_str(s: str) -> tuple[int, int]:
    if not s:
        raise ValueError("invalid sample value: empty string")

    # Fast path: plain decimal (optional sign, one optional dot, digits only).
    # This covers the overwhelming majority of time-series samples.
    sign = 1
    first = s[0]
    if first == "-":
        sign = -1
        body = s[1:]
    elif first == "+":
        body = s[1:]
    else:
        body = s
    dot = body.find(".")
    if dot >= 0:
        if body.find(".", dot + 1) < 0:
            ip = body[:dot]
            fp = body[dot + 1:]
            if ip.isdigit() and (fp == "" or fp.isdigit()):
                digits = ip + fp
                if not digits:
                    return 0, 0
                return _normalise(sign * int(digits), -len(fp))
    elif body.isdigit():
        return _normalise(sign * int(body), 0)

    low = s.lower()
    if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"):
        raise ValueError(f"invalid sample value: {s!r}")

    exp = 0
    if "e" in low:
        mantissa, e = low.split("e", 1)
        exp = int(e)
        s = mantissa

    sign = 1
    if s and s[0] in "+-":
        if s[0] == "-":
            sign = -1
        s = s[1:]

    if "." in s:
        ip, fp = s.split(".", 1)
        exp -= len(fp)
        s = ip + fp
    if s == "":
        s = "0"
    return _normalise(sign * int(s), exp)


def _normalise(mantissa: int, exp: int) -> tuple[int, int]:
    if mantissa == 0:
        return 0, 0
    while mantissa % 10 == 0:
        mantissa //= 10
        exp += 1
    return mantissa, exp


def compare_scaled(m1: int, e1: int, m2: int, e2: int) -> int:
    """Compare ``m1*10**e1`` against ``m2*10**e2`` exactly.

    Returns ``-1``, ``0`` or ``1``.
    """

    if m1 == 0 and m2 == 0:
        return 0
    if m1 == 0:
        return -1 if m2 > 0 else 1
    if m2 == 0:
        return 1 if m1 > 0 else -1

    # Align to the smaller exponent so both sides stay integral.
    e = min(e1, e2)
    a = m1 * _pow10(e1 - e)
    b = m2 * _pow10(e2 - e)
    if a < b:
        return -1
    if a > b:
        return 1
    return 0
