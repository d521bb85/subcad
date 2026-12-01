"""F09: ISO/DIN metric clearance, counterbore, countersink, and tap hole cutters."""

from __future__ import annotations

import math

import build123d as b3d

from ..fdm._validation import validate_positive_float
from .specs import normalize_fit, normalize_metric_size


def _resolve_hole_depth(depth: float | None, caller: b3d.BasePartObject | None = None) -> float:
    if depth is not None:
        return validate_positive_float(depth, "hole depth")
    bp = (
        caller._get_builder_context()
        if caller is not None
        else b3d.BuildPart._get_context(log=False)
    )
    if bp is not None and bp.part_local is not None:
        part_origin = bp.part_local.bounding_box().center()
        locs = caller._get_object_locations() if caller is not None else []
        origin_distance = max(
            ((part_origin - loc.position).length for loc in locs),
            default=0.0,
        )
        return max(10.0, float(bp.max_dimension) + origin_distance + 2.0)
    return 20.0


def _revolve_axis_z_profile(pts_rz: list[tuple[float, float]]) -> b3d.Solid:
    vecs = [b3d.Vector(r, 0.0, z) for r, z in pts_rz]
    wire = b3d.Wire.make_polygon(vecs)
    face = b3d.Face(wire)
    return b3d.Solid.revolve(face, 360.0, b3d.Axis.Z)


class clearance_hole(b3d.BasePartObject):
    """ISO/DIN metric clearance hole cutter extending downward along -Z."""

    def __init__(
        self,
        size: str,
        depth: float | None = None,
        fit: str = "slip",
        through: bool = True,
        *,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        canonical, spec = normalize_metric_size(size)
        norm_fit = normalize_fit(fit)
        resolved_depth = _resolve_hole_depth(depth, self)
        hole_d = float(spec["clearance"][norm_fit])
        r = hole_d / 2.0
        top_margin = 0.05
        solid = b3d.Solid.make_cylinder(r, resolved_depth + top_margin).moved(
            b3d.Location((0.0, 0.0, -resolved_depth))
        )
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.fastener_size = canonical
        self.hole_diameter = hole_d
        self.hole_depth = resolved_depth
        self.through = bool(through)


class counterbore_hole(b3d.BasePartObject):
    """ISO/DIN metric socket-head counterbore hole cutter extending downward along -Z."""

    def __init__(
        self,
        size: str,
        depth: float | None = None,
        fit: str = "slip",
        through: bool = True,
        *,
        counterbore_diameter: float | None = None,
        counterbore_depth: float | None = None,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        canonical, spec = normalize_metric_size(size)
        norm_fit = normalize_fit(fit)
        resolved_depth = _resolve_hole_depth(depth, self)
        bore_d = float(spec["clearance"][norm_fit])
        cb_d = (
            float(spec["cb_d"])
            if counterbore_diameter is None
            else validate_positive_float(counterbore_diameter, "counterbore_diameter")
        )
        cb_depth_req = (
            float(spec["cb_depth"])
            if counterbore_depth is None
            else validate_positive_float(counterbore_depth, "counterbore_depth")
        )
        cb_depth = min(cb_depth_req, resolved_depth * 0.75)

        r_bore = bore_d / 2.0
        r_cb = max(r_bore + 0.1, cb_d / 2.0)
        top_margin = 0.05
        pts = [
            (0.0, top_margin),
            (r_cb, top_margin),
            (r_cb, -cb_depth),
            (r_bore, -cb_depth),
            (r_bore, -resolved_depth),
            (0.0, -resolved_depth),
        ]
        solid = _revolve_axis_z_profile(pts)
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.fastener_size = canonical
        self.hole_diameter = bore_d
        self.counterbore_diameter = cb_d
        self.counterbore_depth = cb_depth
        self.hole_depth = resolved_depth
        self.through = bool(through)


class countersink_hole(b3d.BasePartObject):
    """ISO/DIN metric countersink hole cutter extending downward along -Z."""

    def __init__(
        self,
        size: str,
        depth: float | None = None,
        fit: str = "slip",
        angle: float = 90.0,
        through: bool = True,
        *,
        countersink_diameter: float | None = None,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        canonical, spec = normalize_metric_size(size)
        norm_fit = normalize_fit(fit)
        resolved_depth = _resolve_hole_depth(depth, self)
        ang = validate_positive_float(angle, "countersink angle")
        if ang >= 179.0:
            raise ValueError(f"countersink angle must be < 180 deg, got {angle!r}")

        bore_d = float(spec["clearance"][norm_fit])
        cs_d = (
            float(spec["cs_d"])
            if countersink_diameter is None
            else validate_positive_float(countersink_diameter, "countersink_diameter")
        )
        r_bore = bore_d / 2.0
        r_top = max(r_bore + 0.2, cs_d / 2.0)

        # Keep half-angle <= 44 deg for 90 deg ISO countersinks to avoid >45 deg floating-point overhang
        half_ang = min(ang / 2.0, 44.0) if ang <= 90.5 else ang / 2.0
        cone_h = (r_top - r_bore) / math.tan(math.radians(half_ang))
        if cone_h >= resolved_depth * 0.85:
            cone_h = resolved_depth * 0.85

        top_margin = 0.05
        pts = [
            (0.0, top_margin),
            (r_top, top_margin),
            (r_top, 0.0),
            (r_bore, -cone_h),
            (r_bore, -resolved_depth),
            (0.0, -resolved_depth),
        ]
        solid = _revolve_axis_z_profile(pts)
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.fastener_size = canonical
        self.hole_diameter = bore_d
        self.countersink_diameter = cs_d
        self.hole_depth = resolved_depth
        self.through = bool(through)


class tap_hole(b3d.BasePartObject):
    """ISO/DIN metric tap/pilot hole cutter extending downward along -Z."""

    def __init__(
        self,
        size: str,
        depth: float | None = None,
        material: str = "PLA",
        through: bool = True,
        *,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        canonical, spec = normalize_metric_size(size)
        resolved_depth = _resolve_hole_depth(depth, self)
        tap_d = float(spec["tap_d"])
        r = tap_d / 2.0
        top_margin = 0.05
        solid = b3d.Solid.make_cylinder(r, resolved_depth + top_margin).moved(
            b3d.Location((0.0, 0.0, -resolved_depth))
        )
        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.fastener_size = canonical
        self.hole_diameter = tap_d
        self.hole_depth = resolved_depth
        self.tap_material = str(material)
        self.through = bool(through)
