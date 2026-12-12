"""Multi-fermenter dissolved-oxygen lag and correlation service.

Public API
----------
* :class:`do_lag.engine.DelayLinkService` -- exact, robust lag/coefficient
  analysis with order-independent ingestion, duplicate suppression and
  revision handling.
* :class:`do_lag.engine.TankResult` -- per-fermenter decision payload
  (best delay, peak coefficient, batch, full curve).
* :class:`do_lag.interlock.FermentationInterlock` -- downstream valve-switching
  console driven by the service.
* :mod:`do_lag.legacy` -- reproductions of the old numerical failures.
"""

from __future__ import annotations

from .engine import DelayLinkService, TankResult, select_best
from .interlock import (
    FermentationInterlock,
    Decision,
    NORMAL_OXYGEN,
    BACKUP_AIR,
    STERILIZATION_HOLD,
    AIR_PRESSURE_HOLD,
)
from .numbers import parse_decimal

__all__ = [
    "DelayLinkService",
    "TankResult",
    "select_best",
    "FermentationInterlock",
    "Decision",
    "NORMAL_OXYGEN",
    "BACKUP_AIR",
    "STERILIZATION_HOLD",
    "AIR_PRESSURE_HOLD",
    "parse_decimal",
]

__version__ = "1.0.0"
