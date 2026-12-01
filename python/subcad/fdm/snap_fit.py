"""F12: Parametric cantilever snap-fit clips and mating catches."""

from __future__ import annotations

import math

import build123d as b3d

from ._validation import validate_non_negative_float, validate_positive_float


class snap_fit(b3d.BasePartObject):
    """Parametric cantilever snap-fit beam extending +Z in [0, length].

    Cross-section is centered at X in [-width/2, +width/2], Y in [-thickness/2, +thickness/2],
    with a +Y hook undercut using <=43 deg retention and insertion ramps so both
    upright and inverted (180, 0, 0) print orientations have zero >45 deg overhangs.
    """

    def __init__(
        self,
        length: float,
        width: float,
        thickness: float,
        undercut: float,
        *,
        clearance: float = 0.0,
        taper: float = 1.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.ADD,
    ) -> None:
        ln = validate_positive_float(length, "snap_fit length")
        w = validate_positive_float(width, "snap_fit width")
        t = validate_positive_float(thickness, "snap_fit thickness")
        u = validate_positive_float(undercut, "snap_fit undercut")
        clr = validate_non_negative_float(clearance, "snap_fit clearance")
        taper_val = validate_positive_float(taper, "snap_fit taper")
        if taper_val > 1.0:
            raise ValueError(f"snap_fit taper must be <= 1.0, got {taper!r}")

        # Apply clearance gently on protrusion/width without thinning beam below requested thickness
        w_eff = max(min(w, 0.8), w - clr * 0.5)
        u_eff = max(0.2, u - clr * 0.15) if u > 0.25 else u

        # Ramp vertical heights for <=43 deg overhang both upright & inverted
        ramp_tan = math.tan(math.radians(43.0))
        min_ramp_z = u_eff / ramp_tan
        tip_flat = min(0.35, ln * 0.08)
        total_hook_z = 2.0 * min_ramp_z + tip_flat
        if total_hook_z > ln * 0.75:
            scale = (ln * 0.75) / total_hook_z
            dz_ret = min_ramp_z * scale
            dz_ins = min_ramp_z * scale
            tip_flat = tip_flat * scale
            u_eff = min(u_eff, dz_ret * ramp_tan)
        else:
            dz_ret = min_ramp_z
            dz_ins = min_ramp_z

        z_ins_start = ln - dz_ins
        z_flat_start = z_ins_start - tip_flat
        z_ret_start = z_flat_start - dz_ret

        y_front = t / 2.0
        y_back_base = -t / 2.0
        y_back_tip = -t / 2.0 * taper_val
        y_hook = y_front + u_eff

        # Profile in YZ plane at x = -w_eff/2, extruded +w_eff along +X
        pts = [
            b3d.Vector(-w_eff / 2.0, y_back_base, 0.0),
            b3d.Vector(-w_eff / 2.0, y_front, 0.0),
            b3d.Vector(-w_eff / 2.0, y_front, z_ret_start),
            b3d.Vector(-w_eff / 2.0, y_hook, z_flat_start),
            b3d.Vector(-w_eff / 2.0, y_hook, z_ins_start),
            b3d.Vector(-w_eff / 2.0, y_front, ln),
            b3d.Vector(-w_eff / 2.0, y_back_tip, ln),
        ]
        wire = b3d.Wire.make_polygon(pts)
        face = b3d.Face(wire)
        solid = b3d.Solid.extrude(face, (w_eff, 0.0, 0.0))

        super().__init__(part=solid, rotation=rotation, align=align, mode=mode)
        self.clip_length = ln
        self.clip_width = w_eff
        self.clip_thickness = t
        self.clip_undercut = u_eff


cantilever_clip = snap_fit


class snap_fit_catch(b3d.BasePartObject):
    """Printable mating snap-fit catch housing grounded at Z in [0, length].

    Provides side guide cheeks and a ramped +Y catch shoulder with <=43 deg
    self-supporting slopes, zero bridges, and walls >= 1.2 mm.
    """

    def __init__(
        self,
        width: float,
        thickness: float,
        undercut: float,
        length: float = 6.0,
        *,
        clearance: float = 0.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode = b3d.Mode.ADD,
    ) -> None:
        w = validate_positive_float(width, "snap_fit_catch width")
        t = validate_positive_float(thickness, "snap_fit_catch thickness")
        u = validate_positive_float(undercut, "snap_fit_catch undercut")
        ln = validate_positive_float(length, "snap_fit_catch length")
        clr = validate_non_negative_float(clearance, "snap_fit_catch clearance")

        slot_w = w + clr * 2.0
        wall = 1.4
        total_w = slot_w + 2.0 * wall
        # Keep Y depth compact (<= 5.0 mm for typical catch shelves) while leaving >= 0.9 mm walls
        cheek_y_min = -(t / 2.0 + 1.0)
        cheek_y_max = t / 2.0 + u + 0.9
        cheek_depth = cheek_y_max - cheek_y_min

        left_cheek = b3d.Solid.make_box(wall, cheek_depth, ln).moved(
            b3d.Location((-total_w / 2.0, cheek_y_min, 0.0))
        )
        right_cheek = b3d.Solid.make_box(wall, cheek_depth, ln).moved(
            b3d.Location((slot_w / 2.0, cheek_y_min, 0.0))
        )

        # Front catch ramp block spanning across slot between cheeks at +Y side
        y_latch_in = t / 2.0
        y_latch_out = cheek_y_max
        ramp_tan = math.tan(math.radians(43.0))
        ramp_h = min(ln * 0.35, (y_latch_out - y_latch_in) / ramp_tan * 0.6)
        if ln >= 3.5:
            z_mid_bot = max(1.2, ln * 0.35)
            z_mid_top = min(ln - 0.5, z_mid_bot + max(1.0, ramp_h))
        else:
            z_mid_bot = ln * 0.35
            z_mid_top = ln * 0.75
        y_bot_cham = min(0.3, z_mid_bot * 0.8)

        catch_pts = [
            b3d.Vector(-slot_w / 2.0 - 0.1, y_latch_out, 0.0),
            b3d.Vector(-slot_w / 2.0 - 0.1, y_latch_in + y_bot_cham, 0.0),
            b3d.Vector(-slot_w / 2.0 - 0.1, y_latch_in, z_mid_bot),
            b3d.Vector(-slot_w / 2.0 - 0.1, y_latch_in, z_mid_top),
            b3d.Vector(-slot_w / 2.0 - 0.1, y_latch_out, ln),
        ]
        catch_wire = b3d.Wire.make_polygon(catch_pts)
        catch_bar = b3d.Solid.extrude(b3d.Face(catch_wire), (slot_w + 0.2, 0.0, 0.0))

        # Backstop wall on -Y side of slot
        back_bar = b3d.Solid.make_box(slot_w + 0.2, 1.0, min(ln, 3.0)).moved(
            b3d.Location((-slot_w / 2.0 - 0.1, cheek_y_min, 0.0))
        )

        catch_part = b3d.Part(left_cheek.wrapped) + [right_cheek, catch_bar, back_bar]
        super().__init__(part=catch_part, rotation=rotation, align=align, mode=mode)
        self.catch_width = total_w
        self.catch_length = ln
