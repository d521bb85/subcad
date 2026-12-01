"""F14: Parametric involute gears backed by bd_warehouse.gear."""

from __future__ import annotations

import build123d as b3d
from bd_warehouse.gear import HelicalGear, RackGear, SpurGear, WormGear

from ..fdm._validation import validate_int_min, validate_positive_float


def spur_gear(
    module: float,
    tooth_count: int,
    thickness: float,
    pressure_angle: float = 20.0,
    *,
    root_fillet: float | None = None,
    rotation: b3d.RotationLike = (0, 0, 0),
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] = b3d.Align.CENTER,
    mode: b3d.Mode = b3d.Mode.ADD,
) -> SpurGear:
    """Create a parametric involute spur gear via bd_warehouse."""
    m = validate_positive_float(module, "gear module")
    tc = validate_int_min(tooth_count, "tooth_count", 4)
    th = validate_positive_float(thickness, "gear thickness")
    pa = validate_positive_float(pressure_angle, "pressure_angle")
    return SpurGear(
        module=m,
        tooth_count=tc,
        pressure_angle=pa,
        thickness=th,
        root_fillet=root_fillet,
        rotation=rotation,
        align=align,
        mode=mode,
    )


def helical_gear(
    module: float,
    tooth_count: int,
    helix_angle: float,
    thickness: float,
    pressure_angle: float = 20.0,
    *,
    root_fillet: float | None = None,
    rotation: b3d.RotationLike = (0, 0, 0),
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] = b3d.Align.CENTER,
    mode: b3d.Mode = b3d.Mode.ADD,
) -> HelicalGear:
    """Create a parametric helical gear via bd_warehouse."""
    m = validate_positive_float(module, "gear module")
    tc = validate_int_min(tooth_count, "tooth_count", 4)
    th = validate_positive_float(thickness, "gear thickness")
    pa = validate_positive_float(pressure_angle, "pressure_angle")
    return HelicalGear(
        module=m,
        tooth_count=tc,
        pressure_angle=pa,
        helix_angle=float(helix_angle),
        thickness=th,
        root_fillet=root_fillet,
        rotation=rotation,
        align=align,
        mode=mode,
    )


def rack_gear(
    module: float,
    tooth_count: int,
    thickness: float,
    pressure_angle: float = 20.0,
    *,
    helix_angle: float = 0.0,
    base_height: float | None = None,
    rotation: b3d.RotationLike = (0, 0, 0),
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] = b3d.Align.NONE,
    mode: b3d.Mode = b3d.Mode.ADD,
) -> RackGear:
    """Create a parametric rack gear via bd_warehouse."""
    m = validate_positive_float(module, "gear module")
    tc = validate_int_min(tooth_count, "tooth_count", 1)
    th = validate_positive_float(thickness, "gear thickness")
    pa = validate_positive_float(pressure_angle, "pressure_angle")
    return RackGear(
        module=m,
        tooth_count=tc,
        pressure_angle=pa,
        thickness=th,
        helix_angle=float(helix_angle),
        base_height=base_height,
        rotation=rotation,
        align=align,
        mode=mode,
    )


def worm_gear(
    module: float,
    starts: int,
    diametral_quotient: float,
    tooth_count: int,
    worm_length: float,
    wheel_thickness: float,
    pressure_angle: float = 20.0,
) -> WormGear:
    """Create a matched worm and worm-wheel gear assembly via bd_warehouse."""
    m = validate_positive_float(module, "gear module")
    st = validate_int_min(starts, "starts", 1)
    dq = validate_positive_float(diametral_quotient, "diametral_quotient")
    tc = validate_int_min(tooth_count, "tooth_count", 6)
    wl = validate_positive_float(worm_length, "worm_length")
    wt = validate_positive_float(wheel_thickness, "wheel_thickness")
    pa = validate_positive_float(pressure_angle, "pressure_angle")
    return WormGear(
        module=m,
        starts=st,
        diametral_quotient=dq,
        tooth_count=tc,
        worm_length=wl,
        wheel_thickness=wt,
        pressure_angle=pa,
    )
