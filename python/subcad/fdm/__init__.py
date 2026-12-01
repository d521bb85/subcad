"""subcad.fdm: Parametric FDM 3D-printing primitives (F08, F10-F13)."""

from __future__ import annotations

from .hinge import print_in_place_hinge
from .inserts import (
    INSERT_SPECS,
    heat_set_boss,
    heat_set_insert,
    heat_set_nut,
    normalize_insert_size,
)
from .snap_fit import cantilever_clip, snap_fit, snap_fit_catch
from .teardrop import teardrop_hole
from .threads import thread, trapezoidal_thread

__all__ = [
    "INSERT_SPECS",
    "cantilever_clip",
    "heat_set_boss",
    "heat_set_insert",
    "heat_set_nut",
    "normalize_insert_size",
    "print_in_place_hinge",
    "snap_fit",
    "snap_fit_catch",
    "teardrop_hole",
    "thread",
    "trapezoidal_thread",
]
