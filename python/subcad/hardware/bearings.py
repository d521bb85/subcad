"""F14: Rolling bearings and press-fit bearing pockets backed by bd_warehouse."""

from __future__ import annotations

import math

import build123d as b3d
from bd_warehouse.bearing import SingleRowCappedDeepGrooveBallBearing

from .._context import PartMetadata, attach_part_metadata
from ..fdm._validation import validate_non_negative_float, validate_positive_float
from ..profiles import tol
from .specs import normalize_bearing_designation


def _make_manifold_ball(radius: float) -> b3d.Solid:
    """Revolve a pole-truncated circular arc 360 deg so OCCT has no degenerate pole edges."""
    eps_r = max(1e-3, radius * 0.02)
    z_cap = math.sqrt(max(1e-6, radius * radius - eps_r * eps_r))
    e_arc = b3d.Edge.make_three_point_arc(
        (eps_r, 0.0, -z_cap), (radius, 0.0, 0.0), (eps_r, 0.0, z_cap)
    )
    e_top = b3d.Edge.make_line((eps_r, 0.0, z_cap), (0.0, 0.0, z_cap))
    e_axis = b3d.Edge.make_line((0.0, 0.0, z_cap), (0.0, 0.0, -z_cap))
    e_bot = b3d.Edge.make_line((0.0, 0.0, -z_cap), (eps_r, 0.0, -z_cap))
    face = b3d.Face(b3d.Wire([e_bot, e_arc, e_top, e_axis]))
    return b3d.Solid.revolve(face, 360.0, b3d.Axis.Z)


def _build_occt_ball_bearing(
    bid: float, bod: float, width: float, *, capped: bool = True
) -> b3d.Compound:
    """Construct a manifold watertight deep-groove ball bearing (races + balls [+ caps]) in Z in [0, width]."""
    r_in = bid / 2.0
    r_out = bod / 2.0
    radial_span = r_out - r_in
    r_mid = (r_in + r_out) / 2.0
    ring_t = min(radial_span * 0.28, max(0.45, radial_span * 0.25))

    inner_race = (
        b3d.Solid.make_cylinder(r_in + ring_t, width)
        - b3d.Solid.make_cylinder(r_in, width)
    )
    outer_race = (
        b3d.Solid.make_cylinder(r_out, width)
        - b3d.Solid.make_cylinder(r_out - ring_t, width)
    )

    ball_r = min(width * 0.30, (radial_span - 2.0 * ring_t) * 0.46)
    n_balls = max(6, int(round((2.0 * math.pi * r_mid) / max(ball_r * 3.2, 0.5))))
    balls: list[b3d.Shape] = []
    if ball_r > 0.15:
        proto_ball = _make_manifold_ball(ball_r)
        for i in range(n_balls):
            theta = (2.0 * math.pi * i) / n_balls
            bx = r_mid * math.cos(theta)
            by = r_mid * math.sin(theta)
            balls.append(
                proto_ball.moved(b3d.Location((bx, by, width / 2.0)))
            )
    children: list[b3d.Shape] = [inner_race, outer_race, *balls]
    if capped and (r_out - ring_t) - (r_in + ring_t) > 0.1:
        cap_r_in = r_in + ring_t + 0.02
        cap_r_out = r_out - ring_t - 0.02
        if cap_r_out > cap_r_in + 0.05:
            cap_h = width * 0.08
            bot_cap = (
                b3d.Solid.make_cylinder(cap_r_out, cap_h)
                - b3d.Solid.make_cylinder(cap_r_in, cap_h)
            ).moved(b3d.Location((0.0, 0.0, width * 0.05)))
            top_cap = (
                b3d.Solid.make_cylinder(cap_r_out, cap_h)
                - b3d.Solid.make_cylinder(cap_r_in, cap_h)
            ).moved(b3d.Location((0.0, 0.0, width * 0.95 - cap_h)))
            children.extend([bot_cap, top_cap])
    return b3d.Compound(children=children)


class bearing(b3d.BasePartObject):
    """Non-printable rolling ball bearing (Z in [0, width], centered in X/Y).

    Supports standard designations ('608', '625', '6001', etc.) and
    'M<id>-<od>-<width>' aliases (e.g. 'M8-22-7').
    """

    def __init__(
        self,
        designation: str,
        bearing_type: str = "SKT",
        *,
        capped: bool = True,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.ADD,
    ) -> None:
        code, spec = normalize_bearing_designation(designation)
        bdw_size = spec.get("bdw_size")

        raw_shape: b3d.Compound | None = None
        if capped and bdw_size is not None:
            try:
                with b3d.BuildPart(mode=b3d.Mode.PRIVATE):
                    if bdw_size in SingleRowCappedDeepGrooveBallBearing.sizes(
                        bearing_type
                    ):
                        raw_shape = SingleRowCappedDeepGrooveBallBearing(
                            size=bdw_size, bearing_type=bearing_type
                        )
            except ValueError:
                raw_shape = None

        if raw_shape is None:
            raw_shape = _build_occt_ball_bearing(
                float(spec["id"]),
                float(spec["od"]),
                float(spec["width"]),
                capped=bool(capped),
            )
        else:
            solids = list(raw_shape.solids())
            raw_shape = b3d.Compound(children=solids) if solids else raw_shape
            raw_bb = raw_shape.bounding_box()
            if abs(raw_bb.min.Z) > 1e-5:
                dz = -float(raw_bb.min.Z)
                raw_shape = b3d.Compound(
                    children=[s.moved(b3d.Location((0.0, 0.0, dz))) for s in raw_shape.solids()]
                )

        super().__init__(part=raw_shape, rotation=rotation, align=align, mode=mode)
        self.designation = code
        self.inner_diameter = float(spec["id"])
        self.outer_diameter = float(spec["od"])
        self.bearing_width = float(spec["width"])
        attach_part_metadata(
            self,
            PartMetadata(
                name=f"bearing_{code}",
                material="Steel",
                color="#CBD5E0",
                printable=False,
            ),
        )


class bearing_pocket(b3d.BasePartObject):
    """Press-fit bearing pocket cutter extending downward along -Z using tol.tight."""

    def __init__(
        self,
        designation: str,
        clearance: float | None = None,
        depth: float | None = None,
        *,
        include_shaft_bore: bool = False,
        shaft_depth: float | None = None,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.SUBTRACT,
    ) -> None:
        code, spec = normalize_bearing_designation(designation)
        clr = (
            float(tol.tight)
            if clearance is None
            else validate_non_negative_float(clearance, "clearance")
        )
        pocket_depth = (
            float(spec["width"])
            if depth is None
            else validate_positive_float(depth, "depth")
        )
        pocket_r = float(spec["od"]) / 2.0 + clr
        top_margin = 0.05
        pocket = b3d.Solid.make_cylinder(pocket_r, pocket_depth + top_margin).moved(
            b3d.Location((0.0, 0.0, -pocket_depth))
        )

        if include_shaft_bore:
            s_depth = (
                pocket_depth + 4.0
                if shaft_depth is None
                else validate_positive_float(shaft_depth, "shaft_depth")
            )
            shaft_r = float(spec["id"]) / 2.0 + float(tol.slip)
            shaft_cyl = b3d.Solid.make_cylinder(shaft_r, s_depth + top_margin).moved(
                b3d.Location((0.0, 0.0, -s_depth))
            )
            pocket = pocket.fuse(shaft_cyl)

        super().__init__(part=pocket, rotation=rotation, align=align, mode=mode)
        self.designation = code
        self.pocket_radius = pocket_r
        self.pocket_depth = pocket_depth
