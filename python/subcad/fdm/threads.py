"""F11: Print-friendly trapezoidal FDM threads with dynamic tol.* clearances."""

from __future__ import annotations

import math

import build123d as b3d

from ._validation import validate_non_negative_float, validate_positive_float


class trapezoidal_thread(b3d.BasePartObject):
    """Single-solid watertight FDM trapezoidal thread spanning Z in [0, length].

    Flank angles stay <= 44 deg from vertical (default 38 deg) so both external
    and internal threads print without >45 deg overhangs.
    """

    def __init__(
        self,
        diameter: float,
        pitch: float,
        length: float,
        external: bool = True,
        *,
        clearance: float = 0.0,
        flank_angle: float = 38.0,
        rotation: b3d.RotationLike = (0, 0, 0),
        align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = None,
        mode: b3d.Mode | None = None,
    ) -> None:
        d = validate_positive_float(diameter, "thread diameter")
        p = validate_positive_float(pitch, "thread pitch")
        if p >= d:
            raise ValueError(
                f"thread pitch ({p}) must be smaller than diameter ({d})"
            )
        ln = validate_positive_float(length, "thread length")
        clr = validate_non_negative_float(clearance, "thread clearance")
        overhang_deg = validate_positive_float(flank_angle, "flank_angle")
        if overhang_deg >= 45.0:
            overhang_deg = 43.0

        resolved_mode = (
            mode if mode is not None else (b3d.Mode.ADD if external else b3d.Mode.SUBTRACT)
        )

        tan_a = math.tan(math.radians(overhang_deg))
        crest_w = 0.14 * p
        valley_w = 0.22 * p
        flank_z = (p - crest_w - valley_w) / 2.0
        h = min(flank_z * tan_a, d * 0.12)
        r_major = d / 2.0
        r_minor = r_major - h

        if external:
            c_rad = 0.0
            c_ax = 0.0
        else:
            c_rad = clr
            max_c_ax = max(0.0, (0.94 * p - (crest_w + 2.0 * flank_z)) / 2.0)
            c_ax = min(clr * 0.5, max_c_ax)

        r_bore = r_minor + c_rad
        r_outer = r_major + c_rad
        slope_z_per_r = flank_z / h
        half_top = crest_w / 2.0 + c_ax
        half_at_bore = half_top + (r_outer - r_bore) * slope_z_per_r
        max_half_in = p * 0.48
        d_in = min(
            0.20,
            r_bore * 0.25,
            max(0.02, (max_half_in - half_at_bore) / slope_z_per_r),
        )
        r_in = max(0.05, r_bore - d_in)
        half_at_in = min(max_half_in, half_at_bore + (r_bore - r_in) * slope_z_per_r)

        def _make_turn(turns: float) -> b3d.Solid:
            n_sec = max(16, int(round(32 * turns)))
            wires: list[b3d.Wire] = []
            for i in range(n_sec + 1):
                u = i / n_sec
                theta = 2.0 * math.pi * turns * u
                z_c = (theta / (2.0 * math.pi)) * p
                ct, st = math.cos(theta), math.sin(theta)
                pts_3d = [
                    b3d.Vector(r_in * ct, r_in * st, z_c - half_at_in),
                    b3d.Vector(r_outer * ct, r_outer * st, z_c - half_top),
                    b3d.Vector(r_outer * ct, r_outer * st, z_c + half_top),
                    b3d.Vector(r_in * ct, r_in * st, z_c + half_at_in),
                ]
                wires.append(b3d.Wire.make_polygon(pts_3d))
            return b3d.Solid.make_loft(wires, ruled=True)

        z_start = -p
        total_turns = (ln + 2.0 * p) / p
        full_turn = _make_turn(1.0)
        n_full = int(math.floor(total_turns))
        rem = total_turns - n_full
        turns_list = [
            full_turn.moved(b3d.Location((0.0, 0.0, z_start + k * p)))
            for k in range(n_full)
        ]
        if rem > 1e-4:
            turns_list.append(
                _make_turn(rem).moved(b3d.Location((0.0, 0.0, z_start + n_full * p)))
            )

        core = b3d.Solid.make_cylinder(r_bore, ln)
        combined = b3d.Part(core.wrapped) + turns_list
        clip_cyl = b3d.Solid.make_cylinder(r_outer + 0.5, ln)
        thread_part = combined & clip_cyl

        super().__init__(
            part=thread_part,
            rotation=rotation,
            align=align,
            mode=resolved_mode,
        )
        self.thread_diameter = d
        self.thread_pitch = p
        self.thread_length = ln
        self.external = bool(external)


thread = trapezoidal_thread
