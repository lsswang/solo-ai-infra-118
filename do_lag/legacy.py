"""Reproduction of the legacy single-pass numerical failure.

The old monitoring program evaluated a single-pass (one-shot) Pearson formula on
the raw dissolved-oxygen voltage, which carries a several-million-unit constant
DC pedestal, and it aligned the two channels at zero lag.  Two independent
faults follow:

* **Catastrophic cancellation.**  The textbook one-pass form computes
  ``n*sxy - sx*sy`` with ``float``.  When ``x`` and ``y`` are both offset by a
  ``~1e7`` baseline, the two huge products nearly cancel and the surviving
  difference is dominated by rounding error.  The resulting "coefficient" drifts
  far outside ``[-1, 1]`` -- normal, tightly synchronised fermenters are scored
  above ``+1`` and even flip sign to large negatives.
* **Zero-lag misalignment.**  Because the feed line introduces several steps of
  physical delay, aligning the channels at lag ``0`` never finds the true
  coupling peak, so the reported linkage is weak even when the true delay is
  large and the coupling is strong.

This module exposes :func:`legacy_single_pass` (the broken computation) and
:func:`high_precision_reference` (an exact, deliberately naive reference used
only for verification), so the failure and the cure can be demonstrated side by
side.
"""

from __future__ import annotations

import math
import struct

_FLOAT32 = struct.Struct("<f")

__all__ = [
    "legacy_single_pass",
    "high_precision_reference",
    "lagged_reference_curve",
]


def legacy_single_pass(xs, ys):
    """The old one-pass zero-lag Pearson estimate on raw values.

    The embedded monitor accumulated in single precision (the float32 kernel
    built into its DSP), so this reproduces that accumulator width explicitly.
    Returns the (grossly unstable) coefficient; it is deliberately uncentred and
    unguarded so the cancellation blow-up is visible.
    """

    n = len(xs)
    if n < 2:
        return 0.0
    # Accumulate in single precision, exactly like the old DSP kernel.
    f32 = _as_float32
    sx = sy = sxx = syy = sxy = 0.0
    for x, y in zip(xs, ys):
        xf = f32(x)
        yf = f32(y)
        sx = f32(sx + xf)
        sy = f32(sy + yf)
        sxx = f32(sxx + f32(xf * xf))
        syy = f32(syy + f32(yf * yf))
        sxy = f32(sxy + f32(xf * yf))
    nf = f32(n)
    num = f32(f32(nf * sxy) - f32(sx * sy))
    dx = f32(f32(nf * sxx) - f32(sx * sx))
    dy = f32(f32(nf * syy) - f32(sy * sy))
    den = f32(dx * dy)
    if den <= 0.0:
        return float("nan")
    return num / math.sqrt(den)


def _as_float32(value):
    """Round a Python float to IEEE-754 single precision."""
    return _FLOAT32.unpack(_FLOAT32.pack(float(value)))[0]


def lagged_reference_curve(xs, ys, max_lag):
    """Return ``{lag: coefficient}`` computed with exact centred sums."""

    n = len(xs)
    curve = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a = xs[:n - lag] if lag else xs
            b = ys[lag:]
        else:
            a = xs[-lag:]
            b = ys[:n + lag] if lag else ys
        curve[lag] = _exact_pearson(a, b)
    return curve


def high_precision_reference(xs, ys, max_lag):
    """Return ``(best_lag, coefficient, curve)`` using exact centred statistics."""

    curve = lagged_reference_curve(xs, ys, max_lag)
    best_lag = 0
    best_abs = -1.0
    for lag in range(-max_lag, max_lag + 1):
        value = curve[lag]
        mag = abs(value)
        if mag > best_abs or (mag == best_abs and abs(lag) < abs(best_lag)):
            best_abs = mag
            best_lag = lag
    return best_lag, curve[best_lag], curve


def _exact_pearson(a, b):
    n = len(a)
    if n < 2:
        return 0.0
    # Centre on the first sample: exact in the reals, stable in float, and the
    # remaining magnitudes are tiny relative to the pedestal.
    ax = [v - a[0] for v in a]
    by = [v - b[0] for v in b]
    sa = sb = saa = sbb = sab = 0.0
    for u, v in zip(ax, by):
        sa += u
        sb += v
        saa += u * u
        sbb += v * v
        sab += u * v
    num = n * sab - sa * sb
    dx = n * saa - sa * sa
    dy = n * sbb - sb * sb
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    r = num / math.sqrt(dx * dy)
    return max(-1.0, min(1.0, r))
