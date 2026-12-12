import math
import random

import pytest

from do_lag.engine import DelayLinkService
from do_lag.interlock import (
    FermentationInterlock,
    NORMAL_OXYGEN,
    BACKUP_AIR,
    STERILIZATION_HOLD,
    AIR_PRESSURE_HOLD,
)
from do_lag.legacy import legacy_single_pass


def _series(n, lag, base=1e7, seed=0):
    rnd = random.Random(seed)
    xs, ys = [], []
    for i in range(n):
        v = math.sin(i * 0.09) + 0.1 * rnd.random()
        xs.append(base + v)
        j = i - lag
        ys.append(base + (math.sin(j * 0.09) + 0.1 * rnd.random() if 0 <= j < n else 0.0))
    return xs, ys


def _load(svc, tank, xs, ys, batch=None):
    for i, (x, y) in enumerate(zip(xs, ys)):
        svc.ingest(f"{tank}-{i}", 0, tank, i, f"{x:.6f}", f"{y:.6f}", batch)


def test_end_to_end_abnormal_switches_backup():
    xs, ys = _series(300, 2, seed=1)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs, ys, batch="BATCH-A")
    # a correction that destroys the coupling
    for i in range(0, 300, 3):
        svc.ingest(f"T1-{i}c", 5, "T1", i, f"{xs[i] + 5 * math.sin(i):.6f}",
                   f"{ys[i]:.6f}", "BATCH-A")
    r = svc.result("T1")
    ic = FermentationInterlock()
    d = ic.evaluate(r, sterilization_engaged=False, air_pressure=0.6)
    assert r.coefficient < 0.75
    assert d.action == BACKUP_AIR


def test_end_to_end_sterilization_blocks():
    xs, ys = _series(300, 2, seed=2)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs, ys)
    for i in range(0, 300, 3):
        svc.ingest(f"c{i}", 5, "T1", i, f"{xs[i] + 5 * math.sin(i):.6f}", f"{ys[i]:.6f}")
    r = svc.result("T1")
    ic = FermentationInterlock()
    assert ic.evaluate(r, sterilization_engaged=True, air_pressure=0.6).action == STERILIZATION_HOLD


def test_end_to_end_low_pressure_blocks():
    xs, ys = _series(300, 2, seed=3)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs, ys)
    for i in range(0, 300, 3):
        svc.ingest(f"c{i}", 5, "T1", i, f"{xs[i] + 5 * math.sin(i):.6f}", f"{ys[i]:.6f}")
    r = svc.result("T1")
    ic = FermentationInterlock()
    assert ic.evaluate(r, sterilization_engaged=False, air_pressure=0.2).action == AIR_PRESSURE_HOLD


def test_neighbour_switches_while_abnormal_isolated():
    # Both fermenters are abnormal; the target is blocked by its sterilization
    # interlock while a neighbour with ample pressure still switches to backup.
    xs1, ys1 = _series(300, 2, seed=4)
    xs2, ys2 = _series(300, 2, seed=5)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs1, ys1)
    _load(svc, "T2", xs2, ys2)
    for i in range(0, 300, 3):
        svc.ingest(f"c1-{i}", 5, "T1", i, f"{xs1[i] + 5 * math.sin(i):.6f}", f"{ys1[i]:.6f}")
        svc.ingest(f"c2-{i}", 5, "T2", i, f"{xs2[i] + 5 * math.cos(i):.6f}", f"{ys2[i]:.6f}")
    results = svc.analyze()
    ic = FermentationInterlock()
    decisions = ic.evaluate_many(
        results,
        {
            "T1": {"sterilization_engaged": True, "air_pressure": 0.6},
            "T2": {"sterilization_engaged": False, "air_pressure": 0.6},
        },
    )
    assert decisions["T1"].action == STERILIZATION_HOLD
    assert decisions["T2"].action == BACKUP_AIR


def test_history_snapshot_preserved():
    xs, ys = _series(200, 2, seed=6)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs, ys, batch="B-1")
    r = svc.result("T1")
    ic = FermentationInterlock()
    d1 = ic.evaluate(r, sterilization_engaged=False, air_pressure=0.6)
    # now break it
    for i in range(0, 200, 2):
        svc.ingest(f"c{i}", 9, "T1", i, f"{xs[i] + 9 * math.sin(i * 1.7):.6f}", f"{ys[i]:.6f}")
    r2 = svc.result("T1")
    d2 = ic.evaluate(r2, sterilization_engaged=False, air_pressure=0.6)
    hist = ic.history("T1")
    assert len(hist) == 2
    # first snapshot keeps its issuance-time coefficient and ruling
    assert hist[0]["coefficient"] == d1.coefficient
    assert hist[0]["action"] == d1.action
    assert hist[1]["action"] == d2.action
    assert hist[0]["batch"] == "B-1"


def test_stale_batch_binding_stays_normal():
    xs, ys = _series(200, 2, seed=7)
    svc = DelayLinkService(max_lag=10)
    _load(svc, "T1", xs, ys, batch="B-NEW")
    for i in range(0, 200, 2):
        svc.ingest(f"c{i}", 9, "T1", i, f"{xs[i] + 9 * math.sin(i * 1.7):.6f}", f"{ys[i]:.6f}")
    r = svc.result("T1")
    assert r.coefficient < 0.75
    ic = FermentationInterlock()
    d = ic.evaluate(r, sterilization_engaged=False, air_pressure=0.6, batch="B-OLD")
    assert d.action == NORMAL_OXYGEN
    assert d.reason == "stale_batch"
