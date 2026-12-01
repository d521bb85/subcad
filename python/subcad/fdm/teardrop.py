"""F10: Support-free teardrop horizontal hole cutters."""

from __future__ import annotations

import math

import build123d as b3d

from ._validation import validate_positive_float


class teardrop_hole(b3d.BasePartObject):
    """Support-free horizontal hole cutter with <=45 deg peak along local +Y.

    Extruded symmetrically along local Z in [-depth/2, +depth/2] so placing
    at the wall center with Euler(90, 0, 0) or Euler(0, 90, 90) orients the
    teardrop peak straight up along world +Z.
    """

    def __init__(
        self,
        radius: float,
        depth: float | None = None,
        *,
        flat_top: bool = False,
        overhang_angle: float = 43.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        r = validate_positive_float(radius, "teardrop_hole radius")

        if depth is None:
            bp = self._get_builder_context()
            if bp is not None and bp.part_local is not None:
                part_origin = bp.part_local.bounding_box().center()
                locs = self._get_object_locations()
                origin_distance = max(
                    ((part_origin - loc.position).length for loc in locs),
                    default=0.0,
                )
                resolved_depth = max(
                    10.0,
                    float(bp.max_dimension) + 2.0 * origin_distance + 4.0,
                )
            else:
                resolved_depth = 20.0
        else:
            resolved_depth = validate_positive_float(depth, "teardrop_hole depth")

        ang_deg = validate_positive_float(overhang_angle, "overhang_angle")
        if ang_deg >= 89.0:
            raise ValueError(f"overhang_angle must be < 89 deg, got {overhang_angle!r}")

        phi = math.radians(ang_deg)
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        x_t = r * cos_p
        y_t = r * sin_p
        y_peak = r / sin_p

        with b3d.BuildSketch(mode=b3d.Mode.PRIVATE) as sk:
            with b3d.BuildLine():
                b3d.ThreePointArc((x_t, y_t), (0.0, -r), (-x_t, y_t))
                if flat_top:
                    # Truncate crown horizontally with bridge span <= 4.0 mm (always <= 5.0 mm limit)
                    x_flat = min(x_t * 0.65, r * 0.30, 1.8)
                    y_flat = y_peak - x_flat * (cos_p / sin_p)
                    if y_flat <= y_t + 1e-4:
                        y_flat = y_t + 0.1 * r
                        x_flat = max(0.05, (y_peak - y_flat) * (sin_p / cos_p))
                    b3d.Polyline(
                        (-x_t, y_t),
                        (-x_flat, y_flat),
                        (x_flat, y_flat),
                        (x_t, y_t),
                    )
                else:
                    b3d.Polyline((-x_t, y_t), (0.0, y_peak), (x_t, y_t))
            b3d.make_face()

        face = sk.face()
        solid = b3d.Solid.extrude(face, (0.0, 0.0, resolved_depth)).moved(
            b3d.Location((0.0, 0.0, -resolved_depth / 2.0))
        )
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.hole_radius = r
        self.hole_depth = resolved_depth
