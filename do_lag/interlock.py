"""Fermentation interlock console.

The console subscribes to the decision published by the lag/correlation service
and, together with its two co-located safety inputs (the in-place sterilization
interlock switch and the sterile compressed-air receiver pressure), emits a
valve-switching command for the fermenter.

Decision order for an abnormal fermenter (peak |coefficient| below ``0.75`` or
winning delay beyond ``6`` steps):

1. sterilization interlock engaged            -> ``STERILIZATION_HOLD``
2. sterile air receiver pressure below ``0.35`` -> ``AIR_PRESSURE_HOLD``
3. otherwise                                  -> ``BACKUP_AIR``

A healthy fermenter with abundant pressure and no sterilization hold switches
to the backup-air interlock; healthy neighbours are unaffected by an abnormal
one.  If the published peak coefficient is still ``>= 0.75`` the fermenter
remains on ``NORMAL_OXYGEN`` even when the delay alone exceeds the red line
(the warning does not escalate on its own).
"""

from __future__ import annotations

import copy
import threading

__all__ = [
    "FermentationInterlock",
    "Decision",
    "NORMAL_OXYGEN",
    "BACKUP_AIR",
    "STERILIZATION_HOLD",
    "AIR_PRESSURE_HOLD",
]

NORMAL_OXYGEN = "NORMAL_OXYGEN"
BACKUP_AIR = "BACKUP_AIR"
STERILIZATION_HOLD = "STERILIZATION_HOLD"
AIR_PRESSURE_HOLD = "AIR_PRESSURE_HOLD"

COEFFICIENT_REDLINE = 0.75
DELAY_REDLINE = 6
PRESSURE_REDLINE_MPA = 0.35


class Decision:
    """Immutable snapshot of one interlock ruling."""

    __slots__ = (
        "tank", "batch", "delay", "coefficient", "action", "reason",
        "sterilization_engaged", "air_pressure", "abnormal",
    )

    def __init__(self, tank, batch, delay, coefficient, action, reason,
                 sterilization_engaged, air_pressure, abnormal):
        self.tank = tank
        self.batch = batch
        self.delay = delay
        self.coefficient = coefficient
        self.action = action
        self.reason = reason
        self.sterilization_engaged = sterilization_engaged
        self.air_pressure = air_pressure
        self.abnormal = abnormal

    def as_dict(self):
        return {
            "tank": self.tank,
            "batch": self.batch,
            "delay": self.delay,
            "coefficient": self.coefficient,
            "action": self.action,
            "reason": self.reason,
            "sterilization_engaged": self.sterilization_engaged,
            "air_pressure": self.air_pressure,
            "abnormal": self.abnormal,
        }

    def snapshot(self) -> dict:
        return copy.deepcopy(self.as_dict())

    def __repr__(self):  # pragma: no cover - debugging aid
        return (
            f"Decision(tank={self.tank!r}, batch={self.batch!r}, "
            f"delay={self.delay}, coefficient={self.coefficient!r}, "
            f"action={self.action!r})"
        )


class FermentationInterlock:
    """Valve-switching console for one or more fermenters."""

    def __init__(self, coefficient_redline: float = COEFFICIENT_REDLINE,
                 delay_redline: int = DELAY_REDLINE,
                 pressure_redline: float = PRESSURE_REDLINE_MPA):
        self.coefficient_redline = float(coefficient_redline)
        self.delay_redline = int(delay_redline)
        self.pressure_redline = float(pressure_redline)
        self._history: dict[object, list[Decision]] = {}
        self._lock = threading.RLock()
        self._seq = 0

    # ------------------------------------------------------------ judgement
    def _judge(self, tank, batch, delay, coefficient,
               sterilization_engaged, air_pressure, stale_batch=False):
        # A stale published batch must not trigger a valve switch: the ruling
        # is held on normal oxygen until a current batch reading arrives.
        if stale_batch:
            return Decision(
                tank=tank,
                batch=batch,
                delay=delay,
                coefficient=coefficient,
                action=NORMAL_OXYGEN,
                reason="stale_batch",
                sterilization_engaged=bool(sterilization_engaged),
                air_pressure=air_pressure,
                abnormal=False,
            )

        # The service reports the *signed* peak linkage coefficient at the
        # winning lag (a single negated channel flips its sign).  A normal,
        # tightly synchronised fermenter has a high positive coefficient; the
        # alarm fires when the peak coefficient falls below the red line, which
        # also catches the "inverted to negative" failure the old program
        # produced, and when the winning delay exceeds the red line.
        abnormal = coefficient < self.coefficient_redline or abs(delay) > self.delay_redline

        if not abnormal:
            action, reason = NORMAL_OXYGEN, "within_limits"
        elif sterilization_engaged:
            action, reason = STERILIZATION_HOLD, "sterilization_interlock"
        elif air_pressure < self.pressure_redline:
            action, reason = AIR_PRESSURE_HOLD, "air_pressure_low"
        else:
            action, reason = BACKUP_AIR, "backup_air_switch"

        return Decision(
            tank=tank,
            batch=batch,
            delay=delay,
            coefficient=coefficient,
            action=action,
            reason=reason,
            sterilization_engaged=bool(sterilization_engaged),
            air_pressure=air_pressure,
            abnormal=abnormal,
        )

    # -------------------------------------------------------------- dispatch
    def evaluate(self, result, sterilization_engaged: bool,
                 air_pressure: float, batch=None) -> Decision:
        """Rule on one published :class:`TankResult` (or mapping)."""

        if hasattr(result, "delay"):
            delay = result.delay
            coefficient = result.coefficient
            tank = result.tank
            result_batch = result.batch
        else:
            delay = result["delay"]
            coefficient = result["coefficient"]
            tank = result["tank"]
            result_batch = result.get("batch")

        effective_batch = batch if batch is not None else result_batch
        # A stale batch is one where the console was asked to rule on a batch
        # that differs from the fermenter's published reading.
        stale = (
            batch is not None
            and result_batch is not None
            and batch != result_batch
        )
        decision = self._judge(
            tank, effective_batch, delay, coefficient,
            sterilization_engaged, float(air_pressure), stale_batch=stale,
        )
        with self._lock:
            self._seq += 1
            # Each record keeps the values that were live at issuance time.
            decision_snapshot = decision
            self._history.setdefault(tank, []).append(decision_snapshot)
        return decision

    def evaluate_many(self, results, inputs: dict) -> dict:
        """Rule on many fermenters.

        ``inputs`` maps ``tank -> {"sterilization_engaged": bool,
        "air_pressure": float}``; missing entries default to a disengaged
        switch and a receiver that is genuinely full (``float('inf')`` is not
        desirable, so an abundant default pressure is used).
        """

        out = {}
        if isinstance(results, dict):
            iterable = results.items()
        else:
            iterable = ((r.tank, r) for r in results)
        for tank, result in iterable:
            cfg = inputs.get(tank, {}) if inputs else {}
            out[tank] = self.evaluate(
                result,
                sterilization_engaged=cfg.get("sterilization_engaged", False),
                air_pressure=cfg.get("air_pressure", 1.0),
                batch=cfg.get("batch"),
            )
        return out

    # --------------------------------------------------------------- history
    def history(self, tank=None) -> list[dict]:
        with self._lock:
            if tank is not None:
                return [d.snapshot() for d in self._history.get(tank, [])]
            merged = []
            for tank_decisions in self._history.values():
                merged.extend(d.snapshot() for d in tank_decisions)
            return merged

    def records(self, tank) -> list[Decision]:
        """Read-only view of the stored decisions for ``tank``."""
        with self._lock:
            return list(self._history.get(tank, []))

    def clear_history(self, tank=None) -> None:
        with self._lock:
            if tank is None:
                self._history.clear()
            else:
                self._history.pop(tank, None)
