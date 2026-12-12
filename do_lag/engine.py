"""Exact lag-correlation engine.

The engine keeps, for every fermenter, an exact integer running state for each
candidate lag ``L`` in ``[-max_lag, max_lag]``.  A lag ``L`` pairs the feed-flow
sample at step ``i`` with the dissolved-oxygen sample at step ``i + L`` and the
per-lag state stores

    n, sum(x), sum(y), sum(x*x), sum(y*y), sum(x*y)

over precisely those pairs.  All sums are Python integers, so they are exact.
Because the Pearson coefficient is invariant under translation of either
channel, each channel is centred on a fixed per-fermenter origin which keeps
the integers small even when the raw dissolved-oxygen probe carries a
``1e7``-scale DC pedestal.

Adding, replacing or revising a single sample only touches the ``O(max_lag)``
pairs that involve that step, which is what makes a correction refresh
sub-millisecond regardless of the fermenter history length.
"""

from __future__ import annotations

import gc
import math
from decimal import Decimal, localcontext
from operator import mul

from .numbers import parse_decimal

__all__ = ["TankState", "DelayLinkService", "TankResult", "select_best"]

_POW10 = {}


def _pow10(k: int) -> int:
    p = _POW10.get(k)
    if p is None:
        p = 10 ** k
        _POW10[k] = p
    return p


def _scaled_gt(m1: int, e1: int, m2: int, e2: int) -> bool:
    """Return True iff ``m1*10**e1 > m2*10**e2`` exactly."""
    if e1 == e2:
        return m1 > m2
    if e1 > e2:
        return m1 * _pow10(e1 - e2) > m2
    return m1 > m2 * _pow10(e2 - e1)


def _row_better(rev1, x1m, x1e, y1m, y1e, rev2, x2m, x2e, y2m, y2e) -> bool:
    """Deterministic winner test between two samples for the same step.

    A strictly higher revision always wins.  Equal revisions are resolved to
    the numerically larger feed value and then the larger dissolved-oxygen
    value, which makes the outcome independent of arrival order while making
    a byte-identical repeat a no-op.
    """
    if rev1 != rev2:
        return rev1 > rev2
    if x1m != x2m or x1e != x2e:
        return _scaled_gt(x1m, x1e, x2m, x2e)
    return _scaled_gt(y1m, y1e, y2m, y2e)


class TankResult:
    """Outcome of analysing one fermenter."""

    __slots__ = ("tank", "delay", "coefficient", "count", "batch", "curve", "n_steps")

    def __init__(self, tank, delay, coefficient, count, batch, curve, n_steps):
        self.tank = tank
        self.delay = delay
        self.coefficient = coefficient
        self.count = count          # number of ordered pairs at the winning lag
        self.batch = batch
        self.curve = curve          # {lag: coefficient}
        self.n_steps = n_steps

    def as_dict(self):
        return {
            "tank": self.tank,
            "delay": self.delay,
            "coefficient": self.coefficient,
            "count": self.count,
            "batch": self.batch,
            "n_steps": self.n_steps,
            "curve": dict(self.curve),
        }

    def __repr__(self):  # pragma: no cover - debugging aid
        return (
            f"TankResult(tank={self.tank!r}, delay={self.delay}, "
            f"coefficient={self.coefficient!r}, n_steps={self.n_steps})"
        )


class TankState:
    """Exact per-fermenter lag accumulator."""

    __slots__ = ("tank", "exp", "pivot", "data", "acc", "max_lag", "batch", "version")

    def __init__(self, tank, max_lag):
        self.tank = tank
        self.exp = None            # common power-of-ten exponent, or None
        self.pivot = None          # (pivot_x, pivot_y) centred origin
        self.data = {}             # step -> (revision, x_centred, y_centred)
        self.max_lag = max_lag
        self.acc = [[0, 0, 0, 0, 0, 0] for _ in range(2 * max_lag + 1)]
        self.batch = None
        self.version = 0

    # ------------------------------------------------------------------ scale
    def _rescale(self, k: int) -> None:
        """Multiply every stored integer by ``10**k`` (``k > 0``)."""
        f = _pow10(k)
        f2 = f * f
        px, py = self.pivot
        self.pivot = (px * f, py * f)
        if f != 1:
            for step, (rev, x, y) in self.data.items():
                self.data[step] = (rev, x * f, y * f)
            for a in self.acc:
                a[1] *= f
                a[2] *= f
                a[3] *= f2
                a[4] *= f2
                a[5] *= f2
        self.exp -= k

    def _attach(self, step: int, x: int, y: int) -> None:
        """Add all pairs that involve ``step`` to the accumulators."""
        data = self.data
        acc = self.acc
        W = self.max_lag
        # self pair at lag 0
        a = acc[W]
        a[0] += 1
        a[1] += x
        a[2] += y
        a[3] += x * x
        a[4] += y * y
        a[5] += x * y
        # pairs where ``step`` is the x side
        for L in range(-W, W + 1):
            if L == 0:
                continue
            other = data.get(step + L)
            if other is None:
                continue
            yy = other[2]
            a = acc[L + W]
            a[0] += 1
            a[1] += x
            a[2] += yy
            a[3] += x * x
            a[4] += yy * yy
            a[5] += x * yy
        # pairs where ``step`` is the y side
        for L in range(-W, W + 1):
            if L == 0:
                continue
            other = data.get(step - L)
            if other is None:
                continue
            xx = other[1]
            a = acc[L + W]
            a[0] += 1
            a[1] += xx
            a[2] += y
            a[3] += xx * xx
            a[4] += y * y
            a[5] += xx * y

    def _detach(self, step: int, x: int, y: int) -> None:
        """Remove all pairs that involve ``step`` from the accumulators."""
        data = self.data
        acc = self.acc
        W = self.max_lag
        a = acc[W]
        a[0] -= 1
        a[1] -= x
        a[2] -= y
        a[3] -= x * x
        a[4] -= y * y
        a[5] -= x * y
        for L in range(-W, W + 1):
            if L == 0:
                continue
            other = data.get(step + L)
            if other is None:
                continue
            yy = other[2]
            a = acc[L + W]
            a[0] -= 1
            a[1] -= x
            a[2] -= yy
            a[3] -= x * x
            a[4] -= yy * yy
            a[5] -= x * yy
        for L in range(-W, W + 1):
            if L == 0:
                continue
            other = data.get(step - L)
            if other is None:
                continue
            xx = other[1]
            a = acc[L + W]
            a[0] -= 1
            a[1] -= xx
            a[2] -= y
            a[3] -= xx * xx
            a[4] -= y * y
            a[5] -= xx * y

    # ----------------------------------------------------------------- upsert
    def upsert(self, step: int, revision: int, xm: int, xe: int,
               ym: int, ye: int) -> bool:
        """Insert or revise one sample.

        Returns ``True`` when the effective state changed.  Older revisions and
        equal-revision duplicates that are not lexicographically larger are
        rejected, which makes ingestion order-independent.
        """
        if self.exp is None:
            self.exp = min(xe, ye)
            scale_x = _pow10(xe - self.exp)
            scale_y = _pow10(ye - self.exp)
            raw_x = xm * scale_x
            raw_y = ym * scale_y
            self.pivot = (raw_x, raw_y)
            x, y = 0, 0
        else:
            # Align the common exponent *before* converting either channel, so a
            # rescale triggered by one channel cannot invalidate the other.
            target = min(xe, ye)
            if target < self.exp:
                self._rescale(self.exp - target)
            px, py = self.pivot
            x = xm * _pow10(xe - self.exp) - px
            y = ym * _pow10(ye - self.exp) - py

        existing = self.data.get(step)
        if existing is not None:
            rev_old = existing[0]
            if revision < rev_old:
                return False
            if revision == rev_old:
                # Same revision: a deterministic value-based winner keeps the
                # result independent of arrival order, and an identical repeat
                # is a no-op.  Both sides share the tank exponent, so centred
                # comparison is equivalent to raw-value comparison.
                ox, oy = existing[1], existing[2]
                if not (x > ox or (x == ox and y > oy)):
                    return False
            self._detach(step, existing[1], existing[2])
        self.data[step] = (revision, x, y)
        self._attach(step, x, y)
        self.version += 1
        return True

    def bulk_load(self, rows) -> None:
        """Load many ``(step, revision, xm, xe, ym, ye)`` rows efficiently.

        ``rows`` may contain duplicates; the highest revision wins and ties are
        broken deterministically.  Accumulators are rebuilt with C-level slice
        sums, which is much faster than per-row Python mutation.
        """
        if not rows:
            return
        mapping = {}
        for step, revision, xm, xe, ym, ye in rows:
            cur = mapping.get(step)
            if cur is None:
                mapping[step] = [revision, xm, xe, ym, ye]
                continue
            if _row_better(revision, xm, xe, ym, ye,
                           cur[0], cur[1], cur[2], cur[3], cur[4]):
                mapping[step] = [revision, xm, xe, ym, ye]
        self.bulk_load_map(mapping)

    def bulk_load_map(self, mapping: dict) -> None:
        """Merge a ``step -> [revision, xm, xe, ym, ye]`` mapping into the tank.

        Loading is *additive*: previously ingested steps are retained and only
        strictly higher revisions (with deterministic tie-breaks) replace an
        existing step.  This makes batched imports equivalent to one streamed
        import regardless of how the batches are split or ordered.
        """
        if not mapping:
            return

        # Common exponent across the incoming batch and anything already stored.
        exp = self.exp
        for rec in mapping.values():
            e = rec[2] if rec[2] < rec[4] else rec[4]
            if exp is None or e < exp:
                exp = e
        if self.exp is None:
            steps = sorted(mapping)
            first = mapping[steps[0]]
            px = first[1] * _pow10(first[2] - exp)
            py = first[3] * _pow10(first[4] - exp)
            self.pivot = (px, py)
        else:
            if exp < self.exp:
                self._rescale(self.exp - exp)
            px, py = self.pivot
        self.exp = exp

        cache = {}

        def _fx(k):
            v = cache.get(("x", k))
            if v is None:
                v = _pow10(k - exp)
                cache[("x", k)] = v
            return v

        def _fy(k):
            v = cache.get(("y", k))
            if v is None:
                v = _pow10(k - exp)
                cache[("y", k)] = v
            return v

        data = self.data
        if not data:
            # Fresh tank: adopt the incoming mapping in place to avoid holding
            # two full-size dictionaries at once.
            for s, rec in mapping.items():
                revision, xm, xe, ym, ye = rec
                mapping[s] = (revision, xm * _fx(xe) - px, ym * _fy(ye) - py)
            self.data = mapping
            data = mapping
        else:
            for s, rec in mapping.items():
                revision, xm, xe, ym, ye = rec
                x = xm * _fx(xe) - px
                y = ym * _fy(ye) - py
                old = data.get(s)
                if old is not None:
                    rev0 = old[0]
                    if revision < rev0:
                        continue
                    if revision == rev0 and (
                        x < old[1] or (x == old[1] and y <= old[2])
                    ):
                        continue
                data[s] = (revision, x, y)

        steps = sorted(data)
        xs = [data[s][1] for s in steps]
        ys = [data[s][2] for s in steps]
        self.acc = _build_acc(steps, xs, ys, self.max_lag)
        self.version += 1

    # --------------------------------------------------------------- analysis
    def statistics(self):
        """Return ``[(lag, n, num, dx, dy), ...]`` with exact integers."""
        W = self.max_lag
        out = []
        for idx, a in enumerate(self.acc):
            n, sx, sy, sxx, syy, sxy = a
            L = idx - W
            if n < 2:
                out.append((L, n, 0, 1, 1))
                continue
            num = n * sxy - sx * sy
            dx = n * sxx - sx * sx
            dy = n * syy - sy * sy
            out.append((L, n, num, dx, dy))
        return out


def _build_acc(steps, xs, ys, W):
    n = len(xs)
    contiguous = all(steps[i] == steps[0] + i for i in range(1, n))
    acc = [[0, 0, 0, 0, 0, 0] for _ in range(2 * W + 1)]
    if contiguous:
        prefx = [0] * (n + 1)
        prefx2 = [0] * (n + 1)
        prefy = [0] * (n + 1)
        prefy2 = [0] * (n + 1)
        sx = sx2 = 0
        for i in range(n):
            v = xs[i]
            sx += v
            sx2 += v * v
            prefx[i + 1] = sx
            prefx2[i + 1] = sx2
        sy = sy2 = 0
        for i in range(n):
            v = ys[i]
            sy += v
            sy2 += v * v
            prefy[i + 1] = sy
            prefy2[i + 1] = sy2
        for idx in range(2 * W + 1):
            L = idx - W
            if L >= 0:
                m = n - L
                if m <= 0:
                    continue
                Sx = prefx[m]
                Sxx = prefx2[m]
                Sy = prefy[n] - prefy[L]
                Syy = prefy2[n] - prefy2[L]
                Sxy = sum(map(mul, xs[:m], ys[L:]))
            else:
                m = n + L
                if m <= 0:
                    continue
                Sx = prefx[n] - prefx[-L]
                Sxx = prefx2[n] - prefx2[-L]
                Sy = prefy[m]
                Syy = prefy2[m]
                Sxy = sum(map(mul, xs[-L:], ys[:m]))
            acc[idx] = [m, Sx, Sy, Sxx, Syy, Sxy]
        return acc

    # Sparse fallback: explicit pair enumeration.
    pos = {s: i for i, s in enumerate(steps)}
    for idx in range(2 * W + 1):
        L = idx - W
        cnt = sx = sy = sxx = syy = sxy = 0
        for i, s in enumerate(steps):
            j = pos.get(s + L)
            if j is None:
                continue
            x = xs[i]
            y = ys[j]
            cnt += 1
            sx += x
            sy += y
            sxx += x * x
            syy += y * y
            sxy += x * y
        acc[idx] = [cnt, sx, sy, sxx, syy, sxy]
    return acc


def _compare_candidate(cand, best):
    """Return True when ``cand`` should replace ``best``.

    Candidates are ``(L, num, dx, dy, r)``.  Preference order: larger |r|,
    then smaller |L|, then larger signed r, then smaller L.
    """

    if best is None:
        return True
    L1, num1, dx1, dy1, _ = cand
    L2, num2, dx2, dy2, _ = best
    c_abs = num1 * num1 * dy2 * dx2 if num1 else 0
    b_abs = num2 * num2 * dy1 * dx1 if num2 else 0
    if c_abs != b_abs:
        return c_abs > b_abs
    aL1 = -L1 if L1 < 0 else L1
    aL2 = -L2 if L2 < 0 else L2
    if aL1 != aL2:
        return aL1 < aL2
    if num1 != num2:
        return num1 > num2
    return L1 < L2


def _exact_coefficient(num, dx, dy):
    """Compute ``num / sqrt(dx*dy)`` to high precision and clamp to [-1, 1]."""
    if num == 0:
        return 0.0, Decimal(0)
    if dx <= 0 or dy <= 0:
        return 0.0, Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 60
        den = (Decimal(dx) * Decimal(dy)).sqrt()
        val = Decimal(num) / den
        if val > 1:
            val = Decimal(1)
        elif val < -1:
            val = Decimal(-1)
        return float(val), val


def select_best(stats):
    """Pick the winning lag from exact statistics.

    ``stats`` is ``[(lag, n, num, dx, dy), ...]``.  Returns
    ``(best_lag, coefficient, best_count, curve)``.
    """

    best = None
    best_n = 0
    curve = {}
    for L, n, num, dx, dy in stats:
        r, _ = _exact_coefficient(num, dx, dy)
        curve[L] = r
        cand = (L, num, dx, dy, r)
        if _compare_candidate(cand, best):
            best = cand
            best_n = n
    if best is None:
        return 0, 0.0, 0, curve
    L, num, dx, dy, _ = best
    r, _ = _exact_coefficient(num, dx, dy)
    return L, r, best_n, curve


class DelayLinkService:
    """Multi-fermenter dissolved-oxygen lag and correlation service."""

    def __init__(self, max_lag: int = 12):
        if max_lag < 0:
            raise ValueError("max_lag must be non-negative")
        self.max_lag = int(max_lag)
        self._tanks: dict[object, TankState] = {}
        self._active_batch: dict[object, object] = {}
        self._rejected = 0
        self._accepted = 0

    # --------------------------------------------------------------- ingestion
    def _state(self, tank) -> TankState:
        st = self._tanks.get(tank)
        if st is None:
            st = TankState(tank, self.max_lag)
            self._tanks[tank] = st
        return st

    def set_active_batch(self, tank, batch) -> None:
        self._active_batch[tank] = batch

    def active_batch(self, tank):
        return self._active_batch.get(tank)

    def _batch_ok(self, tank, batch) -> bool:
        if batch is None:
            return True
        active = self._active_batch.get(tank)
        if active is None:
            self._active_batch[tank] = batch
            return True
        return batch == active

    def ingest(self, sample_id, revision, tank, step, feed_flow,
               dissolved_oxygen, batch=None) -> bool:
        """Ingest a single time-series sample.

        ``sample_id`` identifies the acquisition point, ``revision`` is the
        correction order, ``step`` is the sampling step.  Returns whether the
        effective state changed.
        """
        if not self._batch_ok(tank, batch):
            self._rejected += 1
            return False
        xm, xe = parse_decimal(feed_flow)
        ym, ye = parse_decimal(dissolved_oxygen)
        st = self._state(tank)
        changed = st.upsert(int(step), int(revision), xm, xe, ym, ye)
        if changed:
            st.batch = batch if batch is not None else st.batch
            self._accepted += 1
        return changed

    def ingest_record(self, record) -> bool:
        if isinstance(record, dict):
            return self.ingest(
                record.get("sample_id"),
                record.get("revision", 0),
                record["tank"],
                record["step"],
                record["feed_flow"],
                record["dissolved_oxygen"],
                record.get("batch"),
            )
        return self.ingest(*record)

    def ingest_many(self, records) -> int:
        """Bulk ingest; returns number of accepted rows that changed state.

        Duplicates and stale revisions are collapsed per fermenter while
        streaming, so peak memory stays close to the final stored size rather
        than holding every incoming row.  Cyclic garbage collection is paused
        for the duration (bulk ingest builds no reference cycles), which keeps
        the hot path fast and jitter-free on a single core.
        """
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        try:
            return self._ingest_many_inner(records)
        finally:
            if gc_was_enabled:
                gc.enable()

    def _ingest_many_inner(self, records) -> int:
        groups: dict[object, dict] = {}
        accepted = 0
        for rec in records:
            if isinstance(rec, dict):
                tank = rec["tank"]
                batch = rec.get("batch")
                if not self._batch_ok(tank, batch):
                    self._rejected += 1
                    continue
                xm, xe = parse_decimal(rec["feed_flow"])
                ym, ye = parse_decimal(rec["dissolved_oxygen"])
                step = int(rec["step"])
                revision = int(rec.get("revision", 0))
            else:
                if len(rec) == 6:
                    sample_id, revision, tank, step, ff, do = rec
                    batch = None
                else:
                    sample_id, revision, tank, step, ff, do, batch = rec
                if not self._batch_ok(tank, batch):
                    self._rejected += 1
                    continue
                xm, xe = parse_decimal(ff)
                ym, ye = parse_decimal(do)
                step = int(step)
                revision = int(revision)
            mapping = groups.get(tank)
            if mapping is None:
                mapping = {}
                groups[tank] = mapping
                st = self._state(tank)
                if batch is not None:
                    st.batch = batch
            cur = mapping.get(step)
            if cur is None:
                mapping[step] = [revision, xm, xe, ym, ye]
            elif _row_better(revision, xm, xe, ym, ye,
                             cur[0], cur[1], cur[2], cur[3], cur[4]):
                mapping[step] = [revision, xm, xe, ym, ye]
            accepted += 1
        for tank, mapping in groups.items():
            self._state(tank).bulk_load_map(mapping)
        self._accepted += accepted
        return accepted

    # --------------------------------------------------------------- analysis
    def analyze(self, tank=None, max_lag=None):
        """Analyse one fermenter (or all) and return :class:`TankResult`."""
        if tank is not None:
            st = self._tanks.get(tank)
            if st is None:
                return TankResult(tank, 0, 0.0, 0, None, {}, 0)
            return self._analyze_state(st, max_lag)
        return {t: self._analyze_state(st, max_lag)
                for t, st in sorted(self._tanks.items(), key=lambda kv: repr(kv[0]))}

    def _analyze_state(self, st, max_lag=None):
        if max_lag is None or max_lag == st.max_lag:
            stats = st.statistics()
        else:
            stats = self._statistics_window(st, max_lag)
        L, r, count, curve = select_best(stats)
        return TankResult(st.tank, L, r, count, st.batch, curve, len(st.data))

    def _statistics_window(self, st, max_lag):
        steps = sorted(st.data)
        xs = [st.data[s][1] for s in steps]
        ys = [st.data[s][2] for s in steps]
        acc = _build_acc(steps, xs, ys, max_lag)
        out = []
        for idx, a in enumerate(acc):
            n, sx, sy, sxx, syy, sxy = a
            L = idx - max_lag
            if n < 2:
                out.append((L, n, 0, 1, 1))
                continue
            out.append((L, n, n * sxy - sx * sy,
                        n * sxx - sx * sx, n * syy - sy * sy))
        return out

    def result(self, tank) -> TankResult:
        return self.analyze(tank)

    def tanks(self):
        return list(self._tanks)

    @property
    def accepted(self):
        return self._accepted

    @property
    def rejected(self):
        return self._rejected
