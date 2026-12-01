"""subcad.hardware: ISO/DIN fasteners, holes, bearings, and gears (F09, F14)."""

from __future__ import annotations

from .bearings import bearing, bearing_pocket
from .fasteners import bolt, nut, screw, washer
from .gears import helical_gear, rack_gear, spur_gear, worm_gear
from .holes import clearance_hole, counterbore_hole, countersink_hole, tap_hole
from .specs import (
    BEARING_SPECS,
    METRIC_SPECS,
    normalize_bearing_designation,
    normalize_fit,
    normalize_metric_size,
)

__all__ = [
    "BEARING_SPECS",
    "METRIC_SPECS",
    "bearing",
    "bearing_pocket",
    "bolt",
    "clearance_hole",
    "counterbore_hole",
    "countersink_hole",
    "helical_gear",
    "normalize_bearing_designation",
    "normalize_fit",
    "normalize_metric_size",
    "nut",
    "rack_gear",
    "screw",
    "spur_gear",
    "tap_hole",
    "washer",
    "worm_gear",
]
