"""F13: Print-in-place captive barrel and cone hinges with dynamic clearances."""

from __future__ import annotations

import math

import build123d as b3d

from ..profiles import tol
from ._validation import (
    validate_int_min,
    validate_non_negative_float,
    validate_positive_float,
)


class print_in_place_hinge(b3d.BasePartObject):
    """Parametric print-in-place hinge centered in X with axis along +X.

    Axis sits at (y=0, z=max(4.0, pin_diameter/2 + 2.0)) -> Axis((0,0,4), (1,0,0))
    for pin_diameter=4.0. Zero >45 deg overhangs for both captive_cone=False and
    captive_cone=True.
    """

    def __init__(
        self,
        length: float,
        pin_diameter: float = 4.0,
        knuckles: int = 3,
        *,
        clearance: float | None = None,
        captive_cone: bool = False,
        leaf: str | None = None,
        leaf_width: float | None = None,
        leaf_thickness: float | None = None,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.ADD,
    ) -> None:
        ln = validate_positive_float(length, "hinge length")
        pin_d = validate_positive_float(pin_diameter, "pin_diameter")
        k_count = validate_int_min(knuckles, "knuckles", 2)
        clr = (
            float(tol.loose)
            if clearance is None
            else validate_non_negative_float(clearance, "clearance")
        )

        if leaf is None:
            norm_leaf: str | None = None
        elif isinstance(leaf, str) and leaf.strip().lower() in ("a", "b"):
            norm_leaf = leaf.strip().lower()
        else:
            raise ValueError(
                f"Unsupported hinge leaf {leaf!r}; expected None, 'a', or 'b'"
            )

        min_knuckle_len = max(1.5, pin_d * 0.5)
        min_total_len = k_count * min_knuckle_len + (k_count - 1) * clr
        if ln < min_total_len:
            raise ValueError(
                f"hinge length ({ln}) is too short for {k_count} knuckles and clearance {clr}"
            )

        axis_z = max(4.0, pin_d / 2.0 + 2.0)
        r_barrel = axis_z
        r_pin = pin_d / 2.0
        r_bore = r_pin + clr
        if r_bore >= r_barrel - 0.8:
            r_barrel = r_bore + 1.2
            axis_z = r_barrel

        lw = (
            max(8.0, r_barrel * 2.5)
            if leaf_width is None
            else validate_positive_float(leaf_width, "leaf_width")
        )
        lt = (
            max(2.0, min(axis_z - 0.5, 3.5))
            if leaf_thickness is None
            else validate_positive_float(leaf_thickness, "leaf_thickness")
        )

        total_gaps = (k_count - 1) * clr
        k_len = (ln - total_gaps) / k_count
        intervals: list[tuple[int, float, float]] = []
        x_cur = -ln / 2.0
        for idx in range(k_count):
            intervals.append((idx, x_cur, x_cur + k_len))
            x_cur += k_len + clr

        def _on_yz(yz_x: float, face: b3d.Face) -> b3d.Face:
            plane = b3d.Plane(
                origin=(yz_x, 0.0, 0.0),
                x_dir=(0.0, 1.0, 0.0),
                z_dir=(1.0, 0.0, 0.0),
            )
            return face.moved(plane.location)

        def _barrel_face(yz_x: float) -> b3d.Face:
            y_bot = max(0.3, r_barrel - axis_z * math.tan(math.radians(41.0)))
            with b3d.BuildSketch(mode=b3d.Mode.PRIVATE) as sk:
                with b3d.BuildLine():
                    b3d.Polyline(
                        (-r_barrel, axis_z),
                        (-y_bot, 0.0),
                        (y_bot, 0.0),
                        (r_barrel, axis_z),
                    )
                    b3d.ThreePointArc(
                        (r_barrel, axis_z),
                        (0.0, axis_z + r_barrel),
                        (-r_barrel, axis_z),
                    )
                b3d.make_face()
            return _on_yz(yz_x, sk.face())

        def _teardrop_bore_face(yz_x: float, rad: float) -> b3d.Face:
            ang = math.radians(42.0)
            dx = rad * math.cos(ang)
            dz = rad * math.sin(ang)
            z_peak = axis_z + rad / math.sin(ang)
            with b3d.BuildSketch(mode=b3d.Mode.PRIVATE) as sk:
                with b3d.BuildLine():
                    b3d.ThreePointArc(
                        (dx, axis_z + dz), (0.0, axis_z - rad), (-dx, axis_z + dz)
                    )
                    b3d.Polyline((-dx, axis_z + dz), (0.0, z_peak), (dx, axis_z + dz))
                b3d.make_face()
            return _on_yz(yz_x, sk.face())

        def _pin_face(yz_x: float, rad: float) -> b3d.Face:
            ang = math.radians(41.0)
            dz_v = 0.96 * rad
            y_j = dz_v * math.tan(ang)
            z_j = axis_z - rad + dz_v
            with b3d.BuildSketch(mode=b3d.Mode.PRIVATE) as sk:
                with b3d.BuildLine():
                    b3d.ThreePointArc((y_j, z_j), (0.0, axis_z + rad), (-y_j, z_j))
                    b3d.Polyline((-y_j, z_j), (0.0, axis_z - rad), (y_j, z_j))
                b3d.make_face()
            return _on_yz(yz_x, sk.face())

        def _fuse_solids(items: list[b3d.Shape]) -> b3d.Part:
            res = b3d.Part(items[0].wrapped)
            for item in items[1:]:
                res = res + item
            return res

        cone_half_ang = math.radians(48.0)
        tan_cone = math.tan(cone_half_ang)
        max_cone_d = max(0.5, (k_len - 1.0) * 0.45)
        c_r_sock = min(r_pin + clr, r_barrel - 1.2, max_cone_d * tan_cone)
        c_d_sock = c_r_sock / tan_cone
        c_r_male = max(0.4, c_r_sock - clr * math.sqrt(2.0))
        c_d_male = c_r_male / tan_cone

        a_solids: list[b3d.Shape] = []
        b_solids: list[b3d.Shape] = []

        if norm_leaf in (None, "a"):
            a_flap = b3d.Solid.make_box(ln, lw, lt).moved(
                b3d.Location((-ln / 2.0, -(r_barrel + clr + lw), 0.0))
            )
            a_solids.append(a_flap)

        if norm_leaf in (None, "b"):
            b_flap = b3d.Solid.make_box(ln, lw, lt).moved(
                b3d.Location((-ln / 2.0, r_barrel + clr, 0.0))
            )
            b_solids.append(b_flap)

        for idx, x0, x1 in intervals:
            w = x1 - x0
            if idx % 2 == 0:
                if norm_leaf in (None, "a"):
                    barrel = b3d.Solid.extrude(_barrel_face(x0), (w, 0.0, 0.0))
                    bridge = b3d.Solid.make_box(w, r_barrel + clr + 0.5, lt).moved(
                        b3d.Location((x0, -(r_barrel + clr + 0.25), 0.0))
                    )
                    knuckle = b3d.Part(barrel.wrapped) + bridge
                    if not captive_cone:
                        bore = b3d.Solid.extrude(
                            _teardrop_bore_face(x0 - 0.1, r_bore), (w + 0.2, 0.0, 0.0)
                        )
                        knuckle = knuckle - bore
                    else:
                        if idx > 0:
                            cone_l = b3d.Solid.make_cone(
                                c_r_sock + 0.2 * tan_cone,
                                0.001,
                                c_d_sock + 0.2,
                            ).moved(
                                b3d.Location((x0 - 0.2, 0.0, axis_z), (0.0, 90.0, 0.0))
                            )
                            knuckle = knuckle - cone_l
                        if idx < k_count - 1:
                            cone_r = b3d.Solid.make_cone(
                                c_r_sock + 0.2 * tan_cone,
                                0.001,
                                c_d_sock + 0.2,
                            ).moved(
                                b3d.Location((x1 + 0.2, 0.0, axis_z), (0.0, -90.0, 0.0))
                            )
                            knuckle = knuckle - cone_r
                    a_solids.append(knuckle)
            else:
                if norm_leaf in (None, "b"):
                    barrel = b3d.Solid.extrude(_barrel_face(x0), (w, 0.0, 0.0))
                    bridge = b3d.Solid.make_box(w, r_barrel + clr + 0.5, lt).moved(
                        b3d.Location((x0, -0.25, 0.0))
                    )
                    knuckle = b3d.Part(barrel.wrapped) + bridge
                    if captive_cone:
                        r_base = c_r_male + clr * 0.5 * tan_cone
                        if idx > 0:
                            cone_l = b3d.Solid.make_cone(
                                r_base, 0.001, c_d_male + clr * 0.5
                            ).moved(
                                b3d.Location(
                                    (x0 + clr * 0.5, 0.0, axis_z), (0.0, -90.0, 0.0)
                                )
                            )
                            knuckle = knuckle + cone_l
                        if idx < k_count - 1:
                            cone_r = b3d.Solid.make_cone(
                                r_base, 0.001, c_d_male + clr * 0.5
                            ).moved(
                                b3d.Location(
                                    (x1 - clr * 0.5, 0.0, axis_z), (0.0, 90.0, 0.0)
                                )
                            )
                            knuckle = knuckle + cone_r
                    b_solids.append(knuckle)

        if not captive_cone and norm_leaf in (None, "b"):
            b_indices = [i for i, _, _ in intervals if i % 2 == 1]
            x_pin_start = (
                intervals[0][1] + 0.5 if 0 not in b_indices else intervals[0][1]
            )
            x_pin_end = (
                intervals[-1][2] - 0.5
                if (k_count - 1) not in b_indices
                else intervals[-1][2]
            )
            pin_sol = b3d.Solid.extrude(
                _pin_face(x_pin_start, r_pin), (x_pin_end - x_pin_start, 0.0, 0.0)
            )
            b_solids.append(pin_sol)

        if norm_leaf == "a":
            result_part: b3d.Part | b3d.Compound = _fuse_solids(a_solids)
        elif norm_leaf == "b":
            result_part = _fuse_solids(b_solids)
        else:
            leaf_a_part = _fuse_solids(a_solids)
            leaf_b_part = _fuse_solids(b_solids)
            result_part = b3d.Compound(children=[leaf_a_part, leaf_b_part])

        super().__init__(part=result_part, rotation=rotation, align=align, mode=mode)
        self.hinge_axis = b3d.Axis((0.0, 0.0, axis_z), (1.0, 0.0, 0.0))
        self.hinge_clearance = clr
        self.hinge_knuckles = k_count
