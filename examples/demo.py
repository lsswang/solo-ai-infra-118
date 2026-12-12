"""End-to-end demonstration: legacy failure vs. new service + interlock.

Run with::

    python -m examples.demo
"""

from __future__ import annotations

import math
import random
from decimal import Decimal

from do_lag.engine import DelayLinkService
from do_lag.interlock import FermentationInterlock
from do_lag.legacy import legacy_single_pass


def build(n, lag, base, seed, noise=0.15):
    rnd = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        v = math.sin(i * 0.09) + noise * rnd.random()
        xs.append(base + v)
        j = i - lag
        ys.append(base + (math.sin(j * 0.09) + noise * rnd.random() if 0 <= j < n else 0.0))
    return xs, ys


def main():
    n, true_lag, base = 500, 4, 1.0e7
    xs, ys = build(n, true_lag, base, seed=21, noise=0.02)

    # A second pair of channels carries independent noise on the same huge
    # pedestal: the true coupling is near zero, yet the single-precision
    # one-pass kernel manufactures a coefficient with magnitude above one.
    rnd = random.Random(16)
    trap_base = 5.0e7
    trap_x = [trap_base + rnd.gauss(0, 3.0) for _ in range(n)]
    trap_y = [trap_base + rnd.gauss(0, 3.0) for _ in range(n)]

    print("=== Legacy single-pass, zero-lag, single precision ===")
    legacy_a = legacy_single_pass(xs, ys)
    legacy_b = legacy_single_pass(trap_x, trap_y)
    print(f"  delayed pair          : {legacy_a:+.4f} (misses the delay)")
    print(f"  uncorrelated pair     : {legacy_b:+.4f}")
    print(f"  escaped [-1, 1]       : {abs(legacy_b) > 1}")

    print()
    print("=== New service ===")
    svc = DelayLinkService(max_lag=12)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"s{i}", 0, "FERM-1", i, f"{x:.6f}", f"{y:.6f}", batch="LOT-77")
    r = svc.result("FERM-1")
    print(f"  winning delay         : {r.delay} (true {true_lag})")
    print(f"  peak coefficient      : {r.coefficient:+.6f}")
    print(f"  bounded in [-1, 1]    : {-1.0 <= r.coefficient <= 1.0}")

    # exact invariance under a huge DC pedestal + positive gain
    svc2 = DelayLinkService(max_lag=12)
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc2.ingest(f"s{i}", 0, "FERM-1", i,
                    str(Decimal("50000000") + 17 * Decimal(f"{x:.6f}")),
                    str(Decimal("90000000") + 17 * Decimal(f"{y:.6f}")))
    r2 = svc2.result("FERM-1")
    print(f"  shift/scale invariant : "
          f"{(r2.delay, r2.coefficient) == (r.delay, r.coefficient)}")

    # a correction that breaks the coupling, then rule
    print()
    print("=== Interlock ===")
    ic = FermentationInterlock()
    healthy = ic.evaluate(r, sterilization_engaged=False, air_pressure=0.6)
    print(f"  healthy               : {healthy.action}")

    for i in range(0, n, 2):
        svc.ingest(f"c{i}", 9, "FERM-1", i,
                   f"{xs[i] + 9 * math.sin(i * 1.7):.6f}", f"{ys[i]:.6f}")
    broken = svc.result("FERM-1")
    print(f"  after correction coef : {broken.coefficient:+.4f}")
    d1 = ic.evaluate(broken, sterilization_engaged=False, air_pressure=0.6)
    d2 = ic.evaluate(broken, sterilization_engaged=True, air_pressure=0.6)
    d3 = ic.evaluate(broken, sterilization_engaged=False, air_pressure=0.2)
    print(f"  abnormal, good air    : {d1.action}")
    print(f"  abnormal + sterilization: {d2.action}")
    print(f"  abnormal + low air    : {d3.action}")
    print(f"  history records       : {len(ic.history('FERM-1'))}")
    snap = ic.history("FERM-1")[0]
    print(f"  first snapshot        : coef={snap['coefficient']:+.4f} "
          f"action={snap['action']} batch={snap['batch']}")


if __name__ == "__main__":
    main()
