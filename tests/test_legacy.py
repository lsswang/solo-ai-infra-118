import math
import random

import pytest

from do_lag.engine import DelayLinkService
from do_lag.legacy import (
    legacy_single_pass,
    high_precision_reference,
    lagged_reference_curve,
)


def _delayed_with_noise(n, lag, base, sigma, seed):
    """y[i] copies x[i-lag]; both channels carry the same huge DC pedestal."""
    rnd = random.Random(seed)
    signal = [rnd.gauss(0, sigma) for _ in range(n)]
    xs = []
    ys = []
    for i in range(n):
        xs.append(base + signal[i])
        j = i - lag
        w = signal[j] if 0 <= j < n else 0.0
        ys.append(base + w + 0.05 * rnd.gauss(0, sigma))
    return xs, ys


def _legacy_trap(n=500, base=5.0e7, sigma=3.0, seed=16):
    """Two channels of independent noise on a huge pedestal.

    The true correlation is near zero, but single-precision cancellation in the
    legacy one-pass kernel manufactures a value with magnitude above one.
    """
    rnd = random.Random(seed)
    xs = [base + rnd.gauss(0, sigma) for _ in range(n)]
    ys = [base + rnd.gauss(0, sigma) for _ in range(n)]
    return xs, ys


def test_legacy_single_pass_escapes_unit_interval():
    """The legacy single-precision one-pass kernel blows past +/-1."""
    xs, ys = _legacy_trap()
    r = legacy_single_pass(xs, ys)
    assert abs(r) > 1.0, f"legacy kernel should escape [-1,1], got {r!r}"


def test_legacy_zero_lag_misses_delay_peak():
    """Zero-lag alignment under-reads a strongly delayed, well-coupled pair."""
    xs, ys = _delayed_with_noise(400, 5, base=0.0, sigma=1.0, seed=9)
    curve = lagged_reference_curve(xs, ys, 10)
    best_lag, best, _ = high_precision_reference(xs, ys, 10)
    assert best_lag != 0
    assert best - curve[0] > 0.3, "zero-lag should clearly under-read the peak"


def test_new_engine_recovers_peak_that_legacy_misses():
    xs, ys = _delayed_with_noise(400, 5, base=1.0e7, sigma=1.0, seed=9)
    svc = DelayLinkService(max_lag=10)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"s{i}", 0, "T", i, repr(x), repr(y))
    r = svc.result("T")
    assert r.delay == 5
    assert r.coefficient > 0.9
    assert -1.0 <= r.coefficient <= 1.0


def test_new_engine_never_escapes_unit_interval_on_legacy_trap():
    xs, ys = _legacy_trap()
    # The legacy kernel fails here; the exact engine must stay bounded.
    assert abs(legacy_single_pass(xs, ys)) > 1.0
    svc = DelayLinkService(max_lag=10)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"s{i}", 0, "T", i, repr(x), repr(y))
    r = svc.result("T")
    assert -1.0 <= r.coefficient <= 1.0
    for value in r.curve.values():
        assert -1.0 <= value <= 1.0
