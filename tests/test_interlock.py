import pytest

from do_lag.engine import TankResult
from do_lag.interlock import (
    FermentationInterlock,
    NORMAL_OXYGEN,
    BACKUP_AIR,
    STERILIZATION_HOLD,
    AIR_PRESSURE_HOLD,
)


def result(tank="T1", delay=2, coefficient=0.9, batch="B1"):
    return TankResult(
        tank=tank, delay=delay, coefficient=coefficient, count=100,
        batch=batch, curve={}, n_steps=100,
    )


def test_healthy_stays_normal():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.9, delay=2),
                    sterilization_engaged=False, air_pressure=0.6)
    assert d.action == NORMAL_OXYGEN


def test_low_coefficient_switches_backup_air():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=False, air_pressure=0.6)
    assert d.abnormal
    assert d.action == BACKUP_AIR


def test_delay_beyond_redline_switches_backup_air():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.95, delay=7),
                    sterilization_engaged=False, air_pressure=0.6)
    assert d.abnormal
    assert d.action == BACKUP_AIR


def test_delay_redline_is_inclusive_boundary():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.95, delay=6),
                    sterilization_engaged=False, air_pressure=0.6)
    assert not d.abnormal
    assert d.action == NORMAL_OXYGEN


def test_coefficient_redline_is_inclusive_boundary():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.75, delay=2),
                    sterilization_engaged=False, air_pressure=0.6)
    assert not d.abnormal
    assert d.action == NORMAL_OXYGEN


def test_sterilization_blocks_backup():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=True, air_pressure=0.6)
    assert d.action == STERILIZATION_HOLD


def test_low_pressure_blocks_backup():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=False, air_pressure=0.3)
    assert d.action == AIR_PRESSURE_HOLD


def test_pressure_redline_boundary_is_inclusive():
    ic = FermentationInterlock()
    # at exactly 0.35 MPa the receiver is still adequate
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=False, air_pressure=0.35)
    assert d.action == BACKUP_AIR
    d2 = ic.evaluate(result(coefficient=0.5, delay=2),
                     sterilization_engaged=False, air_pressure=0.349)
    assert d2.action == AIR_PRESSURE_HOLD


def test_sterilization_takes_priority_over_pressure():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=True, air_pressure=0.1)
    assert d.action == STERILIZATION_HOLD


def test_stale_batch_stays_normal():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2, batch="OLD"),
                    sterilization_engaged=False, air_pressure=0.6,
                    batch="NEW")
    # evaluate keeps the supplied (mismatched) batch label but the console must
    # not switch a fermenter whose published batch is stale relative to the one
    # requested: the ruling records the mismatch and stays on normal oxygen.
    assert d.batch == "NEW"
    assert d.action == NORMAL_OXYGEN
    assert d.reason == "stale_batch"


def test_neighbour_unaffected_by_abnormal_tank():
    ic = FermentationInterlock()
    abnormal = ic.evaluate(result("T1", coefficient=0.4, delay=2),
                           sterilization_engaged=False, air_pressure=0.6)
    neighbour = ic.evaluate(result("T2", coefficient=0.95, delay=2),
                            sterilization_engaged=False, air_pressure=0.6)
    assert abnormal.action == BACKUP_AIR
    assert neighbour.action == NORMAL_OXYGEN


def test_history_snapshot_readonly():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=0.5, delay=2),
                    sterilization_engaged=False, air_pressure=0.6)
    hist = ic.history("T1")
    assert len(hist) == 1
    snap = hist[0]
    assert snap["coefficient"] == 0.5
    assert snap["action"] == BACKUP_AIR
    # mutating a returned snapshot must not touch stored history
    snap["action"] = "TAMPERED"
    assert ic.history("T1")[0]["action"] == BACKUP_AIR


def test_negative_coupling_is_abnormal_and_switches():
    ic = FermentationInterlock()
    d = ic.evaluate(result(coefficient=-0.9, delay=2),
                    sterilization_engaged=False, air_pressure=0.6)
    # A negative peak coefficient is below the 0.75 red line: abnormal.
    assert d.abnormal
    assert d.action == BACKUP_AIR
