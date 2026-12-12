import math
import random
import time

import pytest

from do_lag.engine import DelayLinkService


def _delayed(n, lag, seed=0, base=1e7):
    rnd = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        v = math.sin(i * 0.09) + 0.1 * rnd.random()
        xs.append(base + v)
        j = i - lag
        ys.append(base + (math.sin(j * 0.09) + 0.1 * rnd.random() if 0 <= j < n else 0.0))
    return xs, ys


def test_non_contiguous_steps_match_contiguous():
    # Steps with gaps still pair correctly at each lag.
    xs, ys = _delayed(80, 3, seed=1)
    svc = DelayLinkService(max_lag=8)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"s{i}", 0, "T", i * 2, f"{x:.6f}", f"{y:.6f}")
    r = svc.result("T")
    # delay in *step units* doubles when the axis is doubled
    assert r.delay == 6


def test_batched_matches_single():
    xs, ys = _delayed(200, 3, seed=2)
    recs = [(f"s{i}", 0, "T", i, f"{xs[i]:.6f}", f"{ys[i]:.6f}") for i in range(200)]
    for i in range(0, 200, 7):
        recs.append((f"r{i}", 2, "T", i, f"{xs[i] + 0.01:.6f}", f"{ys[i]:.6f}"))
    a = DelayLinkService(max_lag=8)
    a.ingest_many(recs)
    b = DelayLinkService(max_lag=8)
    rnd = random.Random(3)
    sh = recs[:]
    rnd.shuffle(sh)
    for k in range(0, len(sh), 17):
        b.ingest_many(sh[k:k + 17])
    ra, rb = a.result("T"), b.result("T")
    assert ra.delay == rb.delay
    assert ra.coefficient == rb.coefficient
    assert a._tanks["T"].statistics() == b._tanks["T"].statistics()


def test_incremental_equals_bulk_with_mixed_precision():
    # Single-sample upserts across mixed decimal precisions must produce the
    # exact same statistics as a bulk load of the same records.
    import random as _random
    for trial in range(20):
        rnd = _random.Random(500 + trial)
        n = rnd.randint(20, 70)
        recs = []
        for i in range(n):
            x = 1e7 + math.sin(i * 0.2) + rnd.random()
            y = 2e7 + math.cos(i * 0.2) + rnd.random()
            recs.append((f"s{i}", rnd.randint(0, 2), "T", i,
                         f"{x:.{rnd.randint(1, 8)}f}", f"{y:.{rnd.randint(1, 8)}f}"))
            if rnd.random() < 0.3:
                recs.append((f"d{i}", rnd.randint(0, 3), "T", i,
                             f"{x + 0.01:.{rnd.randint(1, 8)}f}", f"{y + 0.02:.6f}"))
        a = DelayLinkService(max_lag=6)
        for r in recs:
            a.ingest(*r)
        b = DelayLinkService(max_lag=6)
        b.ingest_many(recs)
        assert a._tanks["T"].statistics() == b._tanks["T"].statistics()
        ra, rb = a.result("T"), b.result("T")
        assert ra.delay == rb.delay
        assert ra.coefficient == rb.coefficient


def test_single_vs_batched_order_independent():
    import random as _random
    for trial in range(15):
        rnd = _random.Random(900 + trial)
        n = rnd.randint(30, 100)
        lag = rnd.randint(-4, 4)
        recs = []
        for i in range(n):
            x = math.sin(i * 0.2) + rnd.random()
            j = i - lag
            y = math.sin(j * 0.2) + rnd.random() if 0 <= j < n else 0.0
            recs.append((f"s{i}", rnd.randint(0, 2), "T", i, f"{x:.6f}", f"{y:.6f}"))
        a = DelayLinkService(max_lag=8)
        a.ingest_many(recs)
        b = DelayLinkService(max_lag=8)
        sh = recs[:]
        rnd.shuffle(sh)
        k = 0
        while k < len(sh):
            sz = rnd.randint(1, 12)
            b.ingest_many(sh[k:k + sz])
            k += sz
        ra, rb = a.result("T"), b.result("T")
        assert ra.delay == rb.delay
        assert ra.coefficient == rb.coefficient
        assert a._tanks["T"].statistics() == b._tanks["T"].statistics()


def test_decimal_reference_agreement():
    from decimal import Decimal

    from do_lag.numbers import parse_decimal
    # The service must agree with a high-precision Decimal reference on the
    # winning lag and coefficient to well within 1e-9.
    xs, ys = _delayed(250, 4, seed=5)
    svc = DelayLinkService(max_lag=8)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"s{i}", 0, "T", i, repr(x), repr(y))
    r = svc.result("T")

    dx = [parse_decimal(repr(v)) for v in xs]
    dy = [parse_decimal(repr(v)) for v in ys]

    def to_dec(mt):
        # Build the exact rational from (mantissa, exponent) without any
        # negative-power rounding.
        return Decimal(mt[0]).scaleb(mt[1])

    ddx = [to_dec(v) for v in dx]
    ddy = [to_dec(v) for v in dy]

    def pearson(lag):
        n = len(xs)
        if lag >= 0:
            idx = range(n - lag)
        else:
            idx = range(-lag, n)
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec = 120
            pairs = [(ddx[i], ddy[i + lag]) for i in idx]
            m = len(pairs)
            sx = sum(a for a, b in pairs)
            sy = sum(b for a, b in pairs)
            sxx = sum(a * a for a, b in pairs)
            syy = sum(b * b for a, b in pairs)
            sxy = sum(a * b for a, b in pairs)
            num = m * sxy - sx * sy
            denx = m * sxx - sx * sx
            deny = m * syy - sy * sy
            if denx <= 0 or deny <= 0:
                return 0.0
            val = num / (denx * deny).sqrt()
        return float(val)

    ref_curve = {lag: pearson(lag) for lag in range(-8, 9)}
    ref_best = max(range(-8, 9), key=lambda L: (abs(ref_curve[L]), -abs(L)))
    assert r.delay == ref_best
    assert abs(r.coefficient - ref_curve[ref_best]) < 1e-9


def test_performance_targets():
    """150k points computed in < 2s (memory checked by benchmarks/)."""
    r2 = random.Random(1)
    records = []
    for t in range(10):
        for s in range(15000):
            v = math.sin(s * 0.05) + 0.3 * r2.random()
            records.append((f"t{t}-{s}", r2.randint(0, 3), f"t{t}", s,
                            f"{1e7 + v:.6f}", f"{2e7 + v:.6f}"))

    svc = DelayLinkService(max_lag=12)
    t0 = time.perf_counter()
    svc.ingest_many(records)
    svc.analyze()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"full compute took {elapsed:.3f}s"
    assert sum(len(s.data) for s in svc._tanks.values()) == 150000
