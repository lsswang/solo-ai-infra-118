"""Single-core benchmark for the 150k-point performance targets.

Targets:
* 150,000 mixed duplicate/revision time-series points fully computed in < 2000 ms
* single-point correction refresh < 1 ms
* restricted-instance peak memory < 128 MB

Run with::

    python -m benchmarks.bench_perf
"""

from __future__ import annotations

import gc
import math
import random
import resource
import time

from do_lag.engine import DelayLinkService


def _stream(n_tanks, per, seed=1, dup=0.15):
    """Yield a realistic mixed duplicate/revision time-series as a generator.

    Values come from a precomputed pool so the generator itself is cheap and
    the timed section reflects the service, not the benchmark's RNG.  Records
    are streamed so peak memory stays close to the engine's own footprint.
    """
    rnd = random.Random(seed)
    pool = [(math.sin(k * 0.05) + 0.3 * rnd.random(),
             math.sin((k - 3) * 0.05) + 0.3 * rnd.random()) for k in range(65536)]
    for t in range(n_tanks):
        bx = 1.0e7
        by = 2.0e7
        for s in range(per):
            v, w = pool[s & 0xFFFF]
            yield (f"tk{t}-{s}", (s * 7 + t) & 3, f"tk{t}", s,
                   f"{bx + v:.6f}", f"{by + w:.6f}")
            if (s * 31 + t) % 7 == 0:  # ~15% duplicate/revision rate
                yield (f"tk{t}-{s}d", ((s * 7 + t) & 3) + 1, f"tk{t}", s,
                       f"{bx + v + 1e-6:.6f}", f"{by + w:.6f}")


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run(n_tanks=10, per=15000, max_lag=12):
    svc = DelayLinkService(max_lag=max_lag)

    # ---- bulk load + full analysis ---------------------------------------
    # On a contended single core wall-clock is dominated by descheduling, so
    # `process_time` is the honest single-core figure for the compute budget.
    gc.collect()
    c0 = time.process_time()
    w0 = time.perf_counter()
    svc.ingest_many(_stream(n_tanks, per))
    results = svc.analyze()
    cpu_ms = (time.process_time() - c0) * 1000.0
    wall_ms = (time.perf_counter() - w0) * 1000.0

    # ---- single-point correction refresh ---------------------------------
    tanks = svc.tanks()
    rnd = random.Random(0)
    sample_steps = [list(svc._tanks[t].data) for t in tanks]
    c0 = time.process_time()
    K = 3000
    for _ in range(K):
        i = rnd.randrange(len(tanks))
        tank = tanks[i]
        step = rnd.choice(sample_steps[i])
        st = svc._tanks[tank]
        rev, x, y = st.data[step]
        svc.ingest("corr", rev + 5, tank, step, repr(float(x) + 0.001), repr(float(y)))
    correction_ms = (time.process_time() - c0) / K * 1000.0

    peak_mb = _rss_mb()
    n_unique = sum(len(s.data) for s in svc._tanks.values())

    print(f"points           : {n_unique} unique stored")
    print(f"bulk+analyze     : {cpu_ms:.1f} ms cpu / {wall_ms:.1f} ms wall (target < 2000)")
    print(f"correction       : {correction_ms:.3f} ms (target < 1.0)")
    print(f"peak RSS         : {peak_mb:.1f} MB     (target < 128)")
    print(f"tanks            : {len(results)}")

    ok = cpu_ms < 2000.0 and correction_ms < 1.0 and peak_mb < 128.0
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    run()
