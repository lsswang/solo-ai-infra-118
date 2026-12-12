import math
import random

import pytest

from do_lag.engine import DelayLinkService, TankState, _build_acc


def make_delayed_series(n, lag, seed=0, base_x=0.0, base_y=0.0, scale=1.0):
    """Build two channels where y is a delayed copy of x (plus small noise)."""
    rnd = random.Random(seed)
    xs = []
    ys = []
    for i in range(n):
        v = math.sin(i * 0.09) + 0.15 * rnd.random()
        xs.append(base_x + scale * v)
        j = i - lag
        if 0 <= j < n:
            w = math.sin(j * 0.09) + 0.15 * rnd.random()
        else:
            w = 0.0
        ys.append(base_y + scale * w)
    return xs, ys


def ingest_all(svc, tank, xs, ys, revision=0, batch=None, dec=6):
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"{tank}-{i}", revision, tank, i, f"{x:.{dec}f}", f"{y:.{dec}f}", batch)


def test_recovers_true_delay():
    svc = DelayLinkService(max_lag=12)
    xs, ys = make_delayed_series(400, 5)
    ingest_all(svc, "T1", xs, ys)
    r = svc.result("T1")
    assert r.delay == 5
    assert r.coefficient > 0.9


def test_negative_delay_recovered():
    svc = DelayLinkService(max_lag=12)
    xs, ys = make_delayed_series(400, -4)
    ingest_all(svc, "T1", xs, ys)
    r = svc.result("T1")
    assert r.delay == -4


def test_bounded_curve():
    svc = DelayLinkService(max_lag=15)
    xs, ys = make_delayed_series(300, 3)
    ingest_all(svc, "T1", xs, ys)
    r = svc.result("T1")
    for lag, value in r.curve.items():
        assert -1.0 <= value <= 1.0


def test_huge_baseline_shift_invariant():
    from decimal import Decimal

    svc_a = DelayLinkService(max_lag=10)
    svc_b = DelayLinkService(max_lag=10)
    xs, ys = make_delayed_series(300, 4, seed=3)
    # Use exact decimal values so the transform is precisely representable.
    dx = [Decimal(f"{v:.6f}") for v in xs]
    dy = [Decimal(f"{v:.6f}") for v in ys]
    ingest_all(svc_a, "T1", dx, dy)
    # shift by 1e7 and scale by a positive constant, both channels
    bx = Decimal("10000000")
    by = Decimal("30000000")
    k = Decimal("37")
    xs2 = [bx + k * v for v in dx]
    ys2 = [by + k * v for v in dy]
    ingest_all(svc_b, "T1", xs2, ys2)
    ra = svc_a.result("T1")
    rb = svc_b.result("T1")
    assert ra.delay == rb.delay
    assert ra.coefficient == rb.coefficient


def test_single_channel_negation_flips_sign():
    svc_a = DelayLinkService(max_lag=10)
    svc_b = DelayLinkService(max_lag=10)
    xs, ys = make_delayed_series(300, 3, seed=7)
    ingest_all(svc_a, "T1", xs, ys)
    ingest_all(svc_b, "T1", xs, [-v for v in ys])
    ra = svc_a.result("T1")
    rb = svc_b.result("T1")
    assert ra.delay == rb.delay
    assert rb.coefficient == pytest.approx(-ra.coefficient, abs=1e-12)


def test_channel_swap_negates_delay_preserves_magnitude():
    svc_a = DelayLinkService(max_lag=10)
    svc_b = DelayLinkService(max_lag=10)
    xs, ys = make_delayed_series(300, 4, seed=2)
    ingest_all(svc_a, "T1", xs, ys)
    ingest_all(svc_b, "T1", ys, xs)
    ra = svc_a.result("T1")
    rb = svc_b.result("T1")
    assert rb.delay == -ra.delay
    assert abs(rb.coefficient) == pytest.approx(abs(ra.coefficient), abs=1e-12)


def test_constant_channel_returns_zero():
    svc = DelayLinkService(max_lag=10)
    for i in range(100):
        svc.ingest(f"s{i}", 0, "T1", i, "7.0", "7.0")
    r = svc.result("T1")
    assert r.coefficient == 0.0
    assert all(v == 0.0 for v in r.curve.values())


def test_duplicate_and_stale_revision_ignored():
    svc = DelayLinkService(max_lag=8)
    xs, ys = make_delayed_series(150, 2)
    ingest_all(svc, "T1", xs, ys, revision=0)
    r0 = svc.result("T1")
    # stale revision must not change anything
    svc.ingest("t", 0, "T1", 10, "0.0", "0.0")
    r1 = svc.result("T1")
    assert r0.delay == r1.delay and r0.coefficient == r1.coefficient
    # duplicate same revision is idempotent
    svc.ingest("t2", 5, "T1", 10, f"{xs[10]:.6f}", f"{ys[10]:.6f}")
    r2 = svc.result("T1")
    assert r2.delay == r0.delay


def test_higher_revision_applied():
    svc = DelayLinkService(max_lag=8)
    xs, ys = make_delayed_series(150, 2)
    ingest_all(svc, "T1", xs, ys)
    before = svc.result("T1").coefficient
    # wildly change one sample with a higher revision
    svc.ingest("corr", 9, "T1", 5, "1000000.0", "-1000000.0")
    after = svc.result("T1").coefficient
    assert after != before


def test_order_independence():
    rnd = random.Random(4)
    xs, ys = make_delayed_series(120, 3)
    recs = []
    for i in range(120):
        recs.append((f"s{i}", 0, "T", i, f"{xs[i]:.6f}", f"{ys[i]:.6f}"))
        if rnd.random() < 0.3:
            recs.append((f"s{i}b", 1, "T", i, f"{xs[i] + 0.01:.6f}", f"{ys[i]:.6f}"))
    a = DelayLinkService(max_lag=10)
    for r in recs:
        a.ingest(*r)
    b = DelayLinkService(max_lag=10)
    rnd.shuffle(recs)
    b.ingest_many(recs)
    ra, rb = a.result("T"), b.result("T")
    assert ra.delay == rb.delay
    assert ra.coefficient == rb.coefficient


def test_batch_filtering_keeps_old_batch_stuck():
    svc = DelayLinkService(max_lag=8)
    xs, ys = make_delayed_series(100, 2)
    ingest_all(svc, "T1", xs, ys, batch="B1")
    # switch active batch; samples for a mismatched batch are rejected
    svc.ingest("new", 0, "T1", 50, "1.0", "1.0", batch="B2")
    r = svc.result("T1")
    assert r.batch == "B1"


def test_incremental_matches_rebuild_after_corrections():
    rnd = random.Random(11)
    svc = DelayLinkService(max_lag=8)
    n = 80
    for i in range(n):
        x = 1e7 + math.sin(i * 0.1) * 2 + rnd.random()
        y = 2e7 + math.sin((i - 3) * 0.1) * 2 + rnd.random()
        svc.ingest(f"s{i}", 0, "T", i, f"{x:.6f}", f"{y:.6f}")
    for _ in range(30):
        i = rnd.randrange(n)
        x = 1e7 + math.sin(i * 0.1) * 2 + rnd.random()
        y = 2e7 + rnd.random()
        svc.ingest(f"s{i}", 5, "T", i, f"{x:.9f}", f"{y:.9f}")
    st = svc._tanks["T"]
    steps = sorted(st.data)
    xs = [st.data[s][1] for s in steps]
    ys = [st.data[s][2] for s in steps]
    rebuilt = _build_acc(steps, xs, ys, 8)
    assert st.acc == rebuilt


def test_high_precision_reference_agreement():
    from do_lag.legacy import high_precision_reference
    svc = DelayLinkService(max_lag=10)
    xs = [1e7 + math.sin(i * 0.1) * 2.5 for i in range(300)]
    ys = [1e7 + (math.sin((i - 4) * 0.1) * 2.5 if i >= 4 else 0.0) for i in range(300)]
    ingest_all(svc, "T", xs, ys)
    r = svc.result("T")
    bl, br, curve = high_precision_reference(xs, ys, 10)
    assert r.delay == bl
    assert abs(r.coefficient - br) < 1e-9


def test_single_channel_affine_invariance():
    from decimal import Decimal

    # A positive affine transform (huge offset + positive gain) applied to only
    # one channel must leave the delay and coefficient untouched.
    base = DelayLinkService(max_lag=10)
    tx = DelayLinkService(max_lag=10)
    ty = DelayLinkService(max_lag=10)
    xs, ys = make_delayed_series(250, 3, seed=8)
    dx = [Decimal(f"{v:.6f}") for v in xs]
    dy = [Decimal(f"{v:.6f}") for v in ys]
    ingest_all(base, "T", dx, dy)
    big = Decimal("10000000")
    gain = Decimal("13")
    ingest_all(tx, "T", [big + gain * v for v in dx], dy)
    ingest_all(ty, "T", dx, [big + gain * v for v in dy])
    rb = base.result("T")
    rx = tx.result("T")
    ry = ty.result("T")
    assert (rx.delay, rx.coefficient) == (rb.delay, rb.coefficient)
    assert (ry.delay, ry.coefficient) == (rb.delay, rb.coefficient)


def test_one_constant_channel_returns_zero():
    svc = DelayLinkService(max_lag=10)
    for i in range(120):
        svc.ingest(f"x{i}", 0, "T", i, f"{math.sin(i * 0.1):.6f}", "42.0")
    r = svc.result("T")
    assert r.coefficient == 0.0
    assert all(v == 0.0 for v in r.curve.values())


def test_duplicate_delivery_is_idempotent_and_stale_ignored():
    svc = DelayLinkService(max_lag=6)
    xs, ys = make_delayed_series(100, 2)
    ingest_all(svc, "T", xs, ys, revision=0)
    before = svc.result("T").coefficient
    acc_before = [list(a) for a in svc._tanks["T"].acc]
    # Re-send the identical samples at the same revision: pure repeat, no-op.
    for i in range(100):
        svc.ingest(f"dup{i}", 0, "T", i, f"{xs[i]:.6f}", f"{ys[i]:.6f}")
    assert svc.result("T").coefficient == before
    assert svc._tanks["T"].acc == acc_before
    # A strictly lower revision carrying garbage must be ignored.
    for i in range(100):
        svc.ingest(f"stale{i}", -1, "T", i, "0.0", "0.0")
    assert svc.result("T").coefficient == before
    # A higher revision is applied.
    svc.ingest("hi", 99, "T", 5, "1234567.0", "-7654321.0")
    assert svc.result("T").coefficient != before


def test_single_sample_tank_safe():
    svc = DelayLinkService(max_lag=5)
    svc.ingest("only", 0, "T", 0, "1.5", "2.5")
    r = svc.result("T")
    assert r.coefficient == 0.0
    assert not math.isnan(r.coefficient)


def test_deterministic_tie_break_prefers_smaller_abs_lag():
    svc = DelayLinkService(max_lag=5)
    # perfectly periodic antisymmetric data creates tied |r| at symmetric lags
    for i in range(40):
        svc.ingest(f"s{i}", 0, "T", i, str(i % 2), str(i % 2))
    r = svc.result("T")
    assert r.delay == 0
