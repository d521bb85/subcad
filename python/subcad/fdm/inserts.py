"""F08: Parametric heat-set insert pockets, bosses, and reference hardware (M2-M5)."""

from __future__ import annotations

import math
from typing import Any

import build123d as b3d
from bd_warehouse.fastener import HeatSetNut

from .._context import PartMetadata, attach_part_metadata
from ..profiles import printer
from ._validation import validate_non_negative_float, validate_positive_float

# Voron / Ruthex / CNC Kitchen / McMaster-Carr M2-M5 tapered heat-set insert specs (mm)
INSERT_SPECS: dict[str, dict[str, Any]] = {
    "M2": {
        "thread_d": 2.0,
        "bottom_d": 3.0,
        "top_d": 3.2,
        "chamfer_d": 3.6,
        "relief_d": 2.4,
        "default_depth": 4.0,
        "bdw_size": "M2-0.4-Standard",
        "bdw_type": "McMaster-Carr",
    },
    "M2.5": {
        "thread_d": 2.5,
        "bottom_d": 3.4,
        "top_d": 3.6,
        "chamfer_d": 4.1,
        "relief_d": 2.9,
        "default_depth": 4.5,
        "bdw_size": "M2.5-0.45-4",
        "bdw_type": "CNCKitchen",
    },
    "M3": {
        "thread_d": 3.0,
        "bottom_d": 3.8,
        "top_d": 4.0,
        "chamfer_d": 4.6,
        "relief_d": 3.4,
        "default_depth": 5.0,
        "bdw_size": "M3-0.5-Standard",
        "bdw_type": "McMaster-Carr",
    },
    "M4": {
        "thread_d": 4.0,
        "bottom_d": 5.4,
        "top_d": 5.6,
        "chamfer_d": 6.2,
        "relief_d": 4.5,
        "default_depth": 6.5,
        "bdw_size": "M4-0.7-Standard",
        "bdw_type": "McMaster-Carr",
    },
    "M5": {
        "thread_d": 5.0,
        "bottom_d": 6.2,
        "top_d": 6.4,
        "chamfer_d": 7.0,
        "relief_d": 5.5,
        "default_depth": 8.0,
        "bdw_size": "M5-0.8-Standard",
        "bdw_type": "McMaster-Carr",
    },
}


def normalize_insert_size(size: Any) -> tuple[str, dict[str, Any]]:
    """Normalize a heat-set insert size string ('M2'..'M5') to canonical key and spec."""
    if not isinstance(size, str) or not size.strip():
        raise ValueError(
            f"Unsupported heat-set insert size {size!r}; expected a non-empty string in M2..M5"
        )
    norm = size.strip().upper()
    if norm not in INSERT_SPECS:
        raise ValueError(
            f"Unsupported heat-set insert size {size!r}; expected one of M2, M2.5, M3, M4, M5"
        )
    return norm, dict(INSERT_SPECS[norm])


def _revolve_axis_z_profile(pts_rz: list[tuple[float, float]]) -> b3d.Solid:
    """Revolve an (r >= 0, z) closed profile cleanly around the Z axis."""
    vecs = [b3d.Vector(r, 0.0, z) for r, z in pts_rz]
    wire = b3d.Wire.make_polygon(vecs)
    face = b3d.Face(wire)
    return b3d.Solid.revolve(face, 360.0, b3d.Axis.Z)


class heat_set_insert(b3d.BasePartObject):
    """Parametric tapered heat-set insert pocket cutter (M2-M5), extending downward along -Z."""

    def __init__(
        self,
        size: str,
        depth: float | None = None,
        *,
        chamfer: bool = True,
        clearance: float = 0.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        canonical, spec = normalize_insert_size(size)
        resolved_depth = (
            float(spec["default_depth"])
            if depth is None
            else validate_positive_float(depth, "depth")
        )
        clr = validate_non_negative_float(clearance, "clearance")

        r_bot = spec["bottom_d"] / 2.0 + clr / 2.0
        r_top = spec["top_d"] / 2.0 + clr / 2.0
        r_cham = spec["chamfer_d"] / 2.0 + clr / 2.0
        r_relief = min(r_bot, spec["relief_d"] / 2.0 + clr / 2.0)

        needed_cham_h = max(0.0, r_cham - r_top) / math.tan(math.radians(43.0))
        cham_h = (
            needed_cham_h
            if chamfer and needed_cham_h <= resolved_depth * 0.35
            else 0.0
        )
        relief_h = min(resolved_depth * 0.2, 1.0) if resolved_depth > 1.5 else 0.0
        taper_end = resolved_depth - relief_h
        needed_step_h = max(0.0, r_bot - r_relief) / math.tan(math.radians(43.0))

        top_margin = 0.05
        pts: list[tuple[float, float]] = []
        if chamfer and cham_h > 1e-4:
            pts.append((0.0, top_margin))
            pts.append((r_cham, top_margin))
            pts.append((r_cham, 0.0))
            pts.append((r_top, -cham_h))
        else:
            pts.append((0.0, top_margin))
            pts.append((r_top, top_margin))
            pts.append((r_top, 0.0))

        if (
            relief_h > 1e-4
            and taper_end > cham_h + 1e-4
            and needed_step_h <= relief_h * 0.85
        ):
            pts.append((r_bot, -taper_end))
            # <=43 deg conical step down to screw/melt relief cavity (safe even if bottom-entry)
            step_h = min(relief_h * 0.85, max(needed_step_h, relief_h * 0.55))
            pts.append((r_relief, -(taper_end + step_h)))
            pts.append((r_relief, -resolved_depth))
        else:
            pts.append((r_bot, -resolved_depth))

        pts.append((0.0, -resolved_depth))

        solid = _revolve_axis_z_profile(pts)
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.insert_size = canonical
        self.insert_depth = resolved_depth


class heat_set_boss(b3d.BasePartObject):
    """Printable standoff/boss cylinder sized around a heat-set insert and printer.min_wall."""

    def __init__(
        self,
        size: str,
        height: float | None = None,
        *,
        wall: float | None = None,
        depth: float | None = None,
        chamfer: bool = True,
        clearance: float = 0.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.ADD,
    ) -> None:
        canonical, spec = normalize_insert_size(size)
        min_wall_cfg = float(printer.min_wall)
        resolved_wall = (
            max(min_wall_cfg * 1.5, 1.2)
            if wall is None
            else validate_positive_float(wall, "wall")
        )
        clr = validate_non_negative_float(clearance, "clearance")
        insert_depth = (
            float(spec["default_depth"])
            if depth is None
            else validate_positive_float(depth, "depth")
        )
        resolved_height = (
            insert_depth + max(min_wall_cfg, 1.2)
            if height is None
            else validate_positive_float(height, "height")
        )
        outer_r = spec["top_d"] / 2.0 + clr / 2.0 + resolved_wall
        boss_cyl = b3d.Solid.make_cylinder(outer_r, resolved_height)

        # Build pocket cutter directly and subtract from top of boss (z = resolved_height)
        pocket = heat_set_insert(
            canonical,
            depth=min(insert_depth, resolved_height - 0.1) if resolved_height > 0.2 else insert_depth,
            chamfer=chamfer,
            clearance=clr,
            mode=b3d.Mode.PRIVATE,
        ).moved(b3d.Location((0.0, 0.0, resolved_height)))
        boss_part = b3d.Part(boss_cyl.wrapped) - pocket
        super().__init__(part=boss_part, rotation=rotation, align=align, mode=mode)
        self.insert_size = canonical
        self.boss_radius = outer_r
        self.boss_height = resolved_height


def heat_set_nut(
    size: str,
    *,
    fastener_type: str | None = None,
    simple: bool = True,
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = (
        b3d.Align.CENTER,
        b3d.Align.CENTER,
        b3d.Align.MIN,
    ),
    rotation: b3d.RotationLike = (0, 0, 0),
    mode: b3d.Mode = b3d.Mode.ADD,
) -> b3d.Part:
    """Return a non-printable bd_warehouse HeatSetNut reference model."""
    canonical, spec = normalize_insert_size(size)
    ftype = spec["bdw_type"] if fastener_type is None else str(fastener_type)
    nut_obj = HeatSetNut(
        size=spec["bdw_size"],
        fastener_type=ftype,
        simple=simple,
        rotation=rotation,
        align=align,
        mode=mode,
    )
    attach_part_metadata(
        nut_obj,
        PartMetadata(
            name=f"heat_set_nut_{canonical}",
            material="Brass",
            color="#D69E2E",
            printable=False,
        ),
    )
    return nut_obj
