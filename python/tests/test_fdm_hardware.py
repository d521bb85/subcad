"""Comprehensive unit and DFM integration tests for subcad.fdm and subcad.hardware (F08-F14)."""

from __future__ import annotations

import math

import build123d as b3d
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

import subcad
from subcad import fdm, hardware, part, printer, tol
from subcad._context import get_part_metadata, reset_context


def _intersection_volume(shape_a: b3d.Shape, shape_b: b3d.Shape) -> float:
    common = BRepAlgoAPI_Common(shape_a.wrapped, shape_b.wrapped)
    common.Build()
    if not common.IsDone():
        return 0.0
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(common.Shape(), props)
    return float(props.Mass())


def _count_overhang_triangles(
    shape: b3d.Shape,
    *,
    nz_threshold: float = -0.70710678,
    bed_tol: float = 0.1,
    allow_bridge_max_span: float = 0.0,
) -> tuple[int, float]:
    """Return (overhang_triangle_count, min_nz) excluding bed-contact faces near z_min."""
    verts, tris = shape.tessellate(0.05)
    bmin_z = shape.bounding_box().min.Z
    overhangs = 0
    min_nz = 0.0
    bridge_tris: list[tuple[b3d.Vector, b3d.Vector, b3d.Vector]] = []
    for i0, i1, i2 in tris:
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        ux, uy, uz = p1.X - p0.X, p1.Y - p0.Y, p1.Z - p0.Z
        vx, vy, vz = p2.X - p0.X, p2.Y - p0.Y, p2.Z - p0.Z
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if norm < 1e-12:
            continue
        nz /= norm
        if max(p0.Z, p1.Z, p2.Z) <= bmin_z + bed_tol:
            continue
        if nz < min_nz:
            min_nz = nz
        if nz < nz_threshold:
            if allow_bridge_max_span > 0.0 and nz < -0.99:
                bridge_tris.append((p0, p1, p2))
            else:
                overhangs += 1
    if bridge_tris:
        xs = [p.X for tri in bridge_tris for p in tri]
        ys = [p.Y for tri in bridge_tris for p in tri]
        span_xy = min(max(xs) - min(xs), max(ys) - min(ys))
        if span_xy > allow_bridge_max_span:
            overhangs += len(bridge_tris)
    return overhangs, min_nz


@pytest.fixture(autouse=True)
def _fresh_sdk_context():
    reset_context()
    yield
    reset_context()


# ---------------------------------------------------------------------------
# Lazy exports & M1.3a preservation
# ---------------------------------------------------------------------------


def test_subcad_exports_fdm_and_hardware_without_clobbering():
    assert "fdm" in subcad.__all__
    assert "hardware" in subcad.__all__
    assert subcad.import_step is not b3d.import_step
    assert subcad.fdm is fdm
    assert subcad.hardware is hardware


# ---------------------------------------------------------------------------
# F08: Heat-Set Inserts (M2-M5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", ["M2", "M2.5", "M3", "M4", "M5", "m3"])
def test_f08_heat_set_insert_all_sizes_and_buildpart_subtraction(size: str):
    with b3d.BuildPart() as p:
        b3d.Box(28.0, 28.0, 14.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 14.0)):
            fdm.heat_set_insert(size, mode=b3d.Mode.SUBTRACT)

    part_obj = p.part
    assert part_obj.is_valid
    assert part_obj.is_manifold
    bb = part_obj.bounding_box()
    assert bb.size.X == pytest.approx(28.0, abs=0.05)
    assert bb.size.Y == pytest.approx(28.0, abs=0.05)
    assert bb.size.Z == pytest.approx(14.0, abs=0.05)
    assert 9000.0 < part_obj.volume < (28.0 * 28.0 * 14.0 - 10.0)
    overhangs, _ = _count_overhang_triangles(part_obj)
    assert overhangs == 0


def test_f08_heat_set_insert_exact_depth_and_wall_geometry():
    # Standalone invocation outside BuildPart
    cutter = fdm.heat_set_insert("M3", depth=5.0)
    assert cutter.is_valid
    assert cutter.bounding_box().min.Z == pytest.approx(-5.0, abs=1e-4)

    # 5.3 mm plate with 5.0 mm insert pocket leaves 0.3 mm floor (< 0.8 mm min_wall)
    with b3d.BuildPart() as p_floor:
        b3d.Box(24.0, 24.0, 5.3, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 5.3)):
            fdm.heat_set_insert("M3", depth=5.0, mode=b3d.Mode.SUBTRACT)
    assert p_floor.part.is_valid
    # Check remaining solid floor thickness under center (0, 0)
    probe = b3d.Solid.make_box(0.5, 0.5, 1.0).moved(b3d.Location((-0.25, -0.25, 0.0)))
    assert _intersection_volume(p_floor.part, probe) == pytest.approx(0.5 * 0.5 * 0.3, abs=0.01)

    # M4 insert in r=5.2 mm boss passes (>= 2 mm radial wall)
    with b3d.BuildPart() as p_boss:
        b3d.Cylinder(radius=5.2, height=8.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 8.0)):
            fdm.heat_set_insert("M4", depth=7.0, mode=b3d.Mode.SUBTRACT)
    assert p_boss.part.is_valid
    assert p_boss.part.is_manifold


def test_f08_heat_set_boss_dynamic_min_wall_and_reference_nut():
    boss_default = fdm.heat_set_boss("M3")
    assert boss_default.is_valid
    r_default = boss_default.boss_radius

    reset_context(cad_toml={"printer": {"min_wall": 1.6}})
    assert printer.min_wall == pytest.approx(1.6)
    boss_thick = fdm.heat_set_boss("M3")
    assert boss_thick.boss_radius > r_default

    ref_nut = fdm.heat_set_nut("M3")
    assert ref_nut.is_valid
    meta = get_part_metadata(ref_nut)
    assert meta is not None and meta.printable is False


@pytest.mark.parametrize(
    ("kwargs", "substrs"),
    [
        ({"size": "M1"}, ("M2", "M5", "insert size")),
        ({"size": "M12"}, ("M2", "M5", "insert size")),
        ({"size": ""}, ("insert size", "non-empty")),
        ({"size": 123}, ("insert size", "non-empty")),
        ({"size": "M3", "depth": 0.0}, ("depth", "> 0")),
        ({"size": "M3", "depth": -2.0}, ("depth", "> 0")),
        ({"size": "M3", "clearance": -0.1}, ("clearance", ">= 0")),
    ],
)
def test_f08_heat_set_insert_validation_errors(kwargs: dict, substrs: tuple[str, ...]):
    with pytest.raises(ValueError) as exc:
        fdm.heat_set_insert(**kwargs)
    msg = str(exc.value).lower()
    assert any(s.lower() in msg for s in substrs), f"Unexpected error message: {exc.value!r}"


# ---------------------------------------------------------------------------
# F09: ISO/DIN Metric Fasteners & Holes
# ---------------------------------------------------------------------------


def test_f09_clearance_hole_fits_and_sizes():
    vols: dict[str, float] = {}
    for fit in ("tight", "slip", "loose"):
        with b3d.BuildPart() as p:
            b3d.Box(20.0, 20.0, 8.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            with b3d.Locations((0.0, 0.0, 8.0)):
                hardware.clearance_hole("M3", depth=8.0, fit=fit, mode=b3d.Mode.SUBTRACT)
        assert p.part.is_valid
        assert p.part.is_manifold
        vols[fit] = p.part.volume
    assert vols["loose"] < vols["slip"] < vols["tight"]

    # Pitch-suffixed metric string accepted
    c_suff = hardware.clearance_hole("M4-0.7", depth=6.0, fit="normal")
    assert c_suff.fastener_size == "M4"
    assert c_suff.hole_diameter == pytest.approx(4.5)


def test_f09_counterbore_and_seated_shcs_screw_zero_collision():
    with b3d.BuildPart() as p:
        b3d.Box(24.0, 24.0, 12.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 12.0)):
            hardware.counterbore_hole("M3", depth=12.0, mode=b3d.Mode.SUBTRACT)
    plate = p.part
    assert plate.is_valid

    screw_obj = hardware.screw("M3", length=10.0)
    assert screw_obj.is_valid
    meta = get_part_metadata(screw_obj)
    assert meta is not None and meta.printable is False
    assert _intersection_volume(plate, screw_obj) < 1e-3

    # Embedded screw collides with undrilled block
    undrilled = b3d.Box(20.0, 20.0, 12.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    embedded = hardware.screw("M3", length=10.0).located(b3d.Location((0.0, 0.0, 1.0)))
    assert _intersection_volume(undrilled, embedded) > 10.0

    # @part wrapper overrides metadata when user sets printable=True
    @part(name="wrapped_screw", printable=False)
    def make_s():
        return hardware.screw("M4", length=8.0)

    ws = make_s()
    assert get_part_metadata(ws).printable is False


def test_f09_countersink_tap_bolt_nut_washer():
    with b3d.BuildPart() as p_cs:
        b3d.Box(24.0, 24.0, 10.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 10.0)):
            hardware.countersink_hole("M4", depth=10.0, mode=b3d.Mode.SUBTRACT)
    assert p_cs.part.is_valid
    overhangs, _ = _count_overhang_triangles(p_cs.part)
    assert overhangs == 0

    tap = hardware.tap_hole("M3", depth=10.0)
    assert tap.hole_diameter == pytest.approx(2.5)
    assert tap.bounding_box().min.Z == pytest.approx(-10.0, abs=1e-4)

    for hw_obj in (
        hardware.bolt("M4", length=12.0),
        hardware.nut("M3"),
        hardware.washer("M3"),
    ):
        assert hw_obj.is_valid
        meta = get_part_metadata(hw_obj)
        assert meta is not None and meta.printable is False


@pytest.mark.parametrize(
    ("fn", "kwargs", "substrs"),
    [
        (hardware.screw, {"size": "M99", "length": 10.0}, ("fastener size", "unsupported")),
        (hardware.screw, {"size": "M3", "length": -5.0}, ("length", "> 0")),
        (hardware.counterbore_hole, {"size": "M3", "depth": -2.0}, ("depth", "> 0")),
        (hardware.countersink_hole, {"size": "M3", "depth": 0.0}, ("depth", "> 0")),
        (hardware.tap_hole, {"size": "", "depth": 5.0}, ("fastener size",)),
        (hardware.clearance_hole, {"size": "M3", "depth": 5.0, "fit": "ultra"}, ("fit",)),
    ],
)
def test_f09_validation_errors(fn, kwargs: dict, substrs: tuple[str, ...]):
    with pytest.raises(ValueError) as exc:
        fn(**kwargs)
    msg = str(exc.value).lower()
    assert any(s.lower() in msg for s in substrs)


# ---------------------------------------------------------------------------
# F10: Teardrop Horizontal Holes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("euler", [(0.0, 90.0, 90.0), (90.0, 0.0, 0.0)])
@pytest.mark.parametrize("flat_top", [False, True])
def test_f10_teardrop_horizontal_hole_zero_overhang(euler: tuple[float, float, float], flat_top: bool):
    with b3d.BuildPart() as p:
        b3d.Box(24.0, 24.0, 20.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, 0.0, 10.0), euler)):
            fdm.teardrop_hole(radius=4.0, depth=26.0, flat_top=flat_top, mode=b3d.Mode.SUBTRACT)

    part_obj = p.part
    assert part_obj.is_valid
    assert part_obj.is_manifold
    overhangs, min_nz = _count_overhang_triangles(
        part_obj, allow_bridge_max_span=5.0 if flat_top else 0.0
    )
    assert overhangs == 0, f"Unexpected overhangs ({overhangs}, min_nz={min_nz}) for euler={euler}, flat_top={flat_top}"


def test_f10_teardrop_centered_depth_and_validation():
    # Blind pocket: depth=10 centered at y=+10 cuts 5 mm into wall
    with b3d.BuildPart() as p:
        b3d.Box(30.0, 20.0, 20.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, 10.0, 10.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=3.0, depth=10.0, mode=b3d.Mode.SUBTRACT)
    assert 10500.0 < p.part.volume < 30.0 * 20.0 * 20.0 - 100.0
    overhangs, _ = _count_overhang_triangles(p.part)
    assert overhangs == 0

    with pytest.raises(ValueError, match="radius"):
        fdm.teardrop_hole(radius=0.0, depth=10.0)
    with pytest.raises(ValueError, match="depth"):
        fdm.teardrop_hole(radius=3.0, depth=-1.0)


# ---------------------------------------------------------------------------
# F11: FDM / Trapezoidal Threads
# ---------------------------------------------------------------------------


def test_f11_mating_threads_zero_overhang_zero_collision_and_material_clearance():
    with b3d.BuildPart() as p_male:
        b3d.Cylinder(radius=10.0, height=3.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=10.0, external=True)
    male = p_male.part
    assert male.is_valid and male.is_manifold
    assert len(male.solids()) == 1
    assert male.bounding_box().max.Z == pytest.approx(13.0, abs=0.05)
    assert _count_overhang_triangles(male)[0] == 0

    # PLA (tol.slip=0.20) vs PETG (tol.slip=0.25) — phase-aligned at z=5.0 (delta_z = 1 * pitch = 2.0)
    reset_context(cad_toml={"material": {"default": "PLA"}})
    with b3d.BuildPart() as p_pla:
        with b3d.Locations((0.0, 0.0, 5.0)):
            b3d.Cylinder(radius=14.0, height=8.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            fdm.thread(diameter=12.0, pitch=2.0, length=8.0, external=False, clearance=tol.slip, mode=b3d.Mode.SUBTRACT)
    nut_pla = p_pla.part
    assert nut_pla.is_valid and nut_pla.is_manifold
    assert _count_overhang_triangles(nut_pla)[0] == 0
    assert _intersection_volume(male, nut_pla) < 1e-4

    reset_context(cad_toml={"material": {"default": "PETG"}})
    with b3d.BuildPart() as p_petg:
        with b3d.Locations((0.0, 0.0, 5.0)):
            b3d.Cylinder(radius=14.0, height=8.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
            fdm.thread(diameter=12.0, pitch=2.0, length=8.0, external=False, clearance=tol.slip, mode=b3d.Mode.SUBTRACT)
    nut_petg = p_petg.part
    assert nut_petg.volume < nut_pla.volume

    # Hollow jar neck cut
    with b3d.BuildPart() as p_jar:
        fdm.trapezoidal_thread(diameter=48.0, pitch=3.0, length=10.0, external=True)
        b3d.Cylinder(radius=20.0, height=12.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN), mode=b3d.Mode.SUBTRACT)
    assert p_jar.part.is_valid and p_jar.part.is_manifold
    assert len(p_jar.part.solids()) == 1


@pytest.mark.parametrize(
    ("kwargs", "substrs"),
    [
        ({"diameter": 12.0, "pitch": 0.0, "length": 10.0}, ("pitch", "> 0")),
        ({"diameter": 4.0, "pitch": 5.0, "length": 10.0}, ("pitch", "diameter")),
        ({"diameter": 12.0, "pitch": 2.0, "length": 0.0}, ("length", "> 0")),
        ({"diameter": 12.0, "pitch": 2.0, "length": 10.0, "clearance": -0.25}, ("clearance", ">= 0")),
        ({"diameter": 0.0, "pitch": 2.0, "length": 10.0}, ("diameter", "> 0")),
    ],
)
def test_f11_thread_validation_errors(kwargs: dict, substrs: tuple[str, ...]):
    with pytest.raises(ValueError) as exc:
        fdm.trapezoidal_thread(**kwargs)
    msg = str(exc.value).lower()
    assert any(s.lower() in msg for s in substrs)


# ---------------------------------------------------------------------------
# F12: Snap-Fits & Cantilever Clips
# ---------------------------------------------------------------------------


def test_f12_snap_fit_upright_inverted_and_catch_dfm():
    with b3d.BuildPart() as p_up:
        b3d.Box(20.0, 20.0, 3.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length=12.0, width=6.0, thickness=1.4, undercut=0.9)
    assert p_up.part.is_valid and p_up.part.is_manifold
    assert p_up.part.bounding_box().max.Z == pytest.approx(15.0, abs=0.05)
    assert _count_overhang_triangles(p_up.part)[0] == 0

    # Inverted opposed clips printed upside-down (print_orientation=(180, 0, 0))
    with b3d.BuildPart() as p_inv:
        with b3d.Locations((0.0, 0.0, 14.0)):
            b3d.Box(40.0, 30.0, 3.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, -13.0, 14.0), (180.0, 0.0, 0.0))):
            fdm.cantilever_clip(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
        with b3d.Locations(b3d.Location((0.0, 13.0, 14.0), (180.0, 0.0, 180.0))):
            fdm.cantilever_clip(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
    oriented = p_inv.part.rotate(b3d.Axis.X, 180.0)
    assert _count_overhang_triangles(oriented)[0] == 0

    # Catch resting on 14 x 5 mm shelf
    with b3d.BuildPart() as p_catch:
        b3d.Box(14.0, 5.0, 3.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit_catch(width=6.0 + tol.slip * 2.0, thickness=1.4 + tol.slip, undercut=0.8)
    assert p_catch.part.is_valid and p_catch.part.is_manifold
    assert p_catch.part.bounding_box().size.X <= 14.0
    assert p_catch.part.bounding_box().size.Y <= 5.0
    assert _count_overhang_triangles(p_catch.part)[0] == 0


def test_f12_snap_fit_validation_errors():
    with pytest.raises(ValueError, match="length"):
        fdm.snap_fit(length=-5.0, width=6.0, thickness=1.4, undercut=0.8)
    with pytest.raises(ValueError, match="width"):
        fdm.snap_fit(length=10.0, width=0.0, thickness=1.4, undercut=0.8)
    with pytest.raises(ValueError, match="thickness"):
        fdm.snap_fit(length=10.0, width=6.0, thickness=-1.0, undercut=0.8)
    with pytest.raises(ValueError, match="undercut"):
        fdm.snap_fit(length=10.0, width=6.0, thickness=1.4, undercut=0.0)
    with pytest.raises(ValueError, match="clearance"):
        fdm.snap_fit_catch(width=6.0, thickness=1.4, undercut=0.8, clearance=-0.1)


# ---------------------------------------------------------------------------
# F13: Print-in-Place Hinges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("captive_cone", [False, True])
def test_f13_print_in_place_hinge_zero_overhang_and_revolute_sweep(captive_cone: bool):
    hinge = fdm.print_in_place_hinge(
        length=32.0, pin_diameter=4.0, knuckles=5, captive_cone=captive_cone
    )
    assert hinge.is_valid
    assert len(hinge.solids()) == 2
    assert hinge.bounding_box().size.X == pytest.approx(32.0, abs=0.2)
    assert hinge.volume > 200.0
    assert _count_overhang_triangles(hinge)[0] == 0

    leaf_a = fdm.print_in_place_hinge(
        length=30.0, pin_diameter=4.0, knuckles=3, captive_cone=captive_cone, leaf="a"
    )
    leaf_b = fdm.print_in_place_hinge(
        length=30.0, pin_diameter=4.0, knuckles=3, captive_cone=captive_cone, leaf="b"
    )
    assert leaf_a.is_valid and leaf_b.is_valid
    assert _count_overhang_triangles(leaf_a)[0] == 0
    assert _count_overhang_triangles(leaf_b)[0] == 0

    axis = b3d.Axis((0.0, 0.0, 4.0), (1.0, 0.0, 0.0))
    flat_zmax = leaf_b.bounding_box().max.Z
    for angle in (0.0, 30.0, 60.0, 90.0, 120.0):
        b_rot = leaf_b.rotate(axis, angle)
        assert _intersection_volume(leaf_a, b_rot) < 1e-4
    assert leaf_b.rotate(axis, 90.0).bounding_box().max.Z > flat_zmax + 3.0


def test_f13_hinge_dynamic_clearance_and_validation_errors():
    reset_context(cad_toml={"material": {"default": "ABS"}})
    h_abs = fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3)
    assert h_abs.hinge_clearance == pytest.approx(0.40)

    with pytest.raises(ValueError, match="clearance"):
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, clearance=-0.1)
    with pytest.raises(ValueError, match="diameter"):
        fdm.print_in_place_hinge(length=30.0, pin_diameter=-2.0, knuckles=3)
    with pytest.raises(ValueError, match="too short"):
        fdm.print_in_place_hinge(length=2.0, pin_diameter=4.0, knuckles=7)
    with pytest.raises(ValueError, match="knuckles"):
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=1)
    with pytest.raises(ValueError, match="leaf"):
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, leaf="c")


# ---------------------------------------------------------------------------
# F14: Bearings & bd_warehouse Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected_od", "expected_w"),
    [
        ("608", 22.0, 7.0),
        ("M8-22-7", 22.0, 7.0),
        ("608ZZ", 22.0, 7.0),
        ("625", 16.0, 5.0),
        ("6001", 28.0, 8.0),
    ],
)
def test_f14_bearing_catalog_and_non_printable_metadata(code: str, expected_od: float, expected_w: float):
    brg = hardware.bearing(code)
    assert brg.is_valid
    bb = brg.bounding_box()
    assert bb.size.X == pytest.approx(expected_od, abs=0.2)
    assert bb.size.Y == pytest.approx(expected_od, abs=0.2)
    assert bb.size.Z == pytest.approx(expected_w, abs=0.2)
    assert bb.min.Z == pytest.approx(0.0, abs=0.1)
    meta = get_part_metadata(brg)
    assert meta is not None and meta.printable is False


def test_f14_bearing_pocket_and_gears_and_validation():
    with b3d.BuildPart() as p:
        b3d.Cylinder(radius=14.0, height=9.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 9.0)):
            hardware.bearing_pocket("608", mode=b3d.Mode.SUBTRACT)
    housing = p.part
    assert housing.is_valid
    b608 = hardware.bearing("608").located(b3d.Location((0.0, 0.0, 2.0)))
    assert _intersection_volume(housing, b608) < 1e-3

    # Dynamic tol.tight
    reset_context(cad_toml={"material": {"default": "PETG"}})
    pkt_petg = hardware.bearing_pocket("608")
    assert pkt_petg.pocket_radius == pytest.approx(11.0 + 0.15)

    # Gears
    sg = hardware.spur_gear(module=1.0, tooth_count=16, thickness=5.0)
    assert sg.is_valid
    hg = hardware.helical_gear(module=1.0, tooth_count=16, helix_angle=15.0, thickness=5.0)
    assert hg.is_valid
    rg = hardware.rack_gear(module=1.0, tooth_count=8, thickness=5.0)
    assert rg.is_valid
    wg = hardware.worm_gear(
        module=1.0, starts=1, diametral_quotient=10.0, tooth_count=16, worm_length=16.0, wheel_thickness=6.0
    )
    assert wg.is_valid

    with pytest.raises(ValueError, match="bearing"):
        hardware.bearing("99999_UNKNOWN")
    with pytest.raises(ValueError, match="tooth_count"):
        hardware.spur_gear(module=1.0, tooth_count=2, thickness=5.0)


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (Through-holes, Manifold Bearings, Edge Cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hole_fn",
    [
        hardware.clearance_hole,
        hardware.counterbore_hole,
        hardware.countersink_hole,
        hardware.tap_hole,
    ],
)
def test_regression_through_holes_depth_none_cuts_30mm_block(hole_fn):
    with b3d.BuildPart() as bp:
        b3d.Box(24.0, 24.0, 30.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations((0.0, 0.0, 30.0)):
            h = hole_fn("M4", mode=b3d.Mode.SUBTRACT)

    assert bp.part.is_valid and bp.part.is_manifold
    assert h.hole_depth >= 30.0
    center_probe = b3d.Solid.make_cylinder(0.5, 30.0)
    assert _intersection_volume(bp.part, center_probe) < 1e-6

    # Standalone outside BuildPart still falls back to 20.0 mm
    standalone = hole_fn("M4")
    assert standalone.hole_depth == pytest.approx(20.0)


def test_regression_teardrop_depth_none_cuts_30mm_block():
    with b3d.BuildPart() as bp:
        b3d.Box(30.0, 30.0, 30.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, 0.0, 15.0), (90.0, 0.0, 0.0))):
            td = fdm.teardrop_hole(radius=4.0, mode=b3d.Mode.SUBTRACT)

    assert bp.part.is_valid and bp.part.is_manifold
    assert td.hole_depth >= 30.0
    center_probe = b3d.Solid.make_box(1.0, 30.0, 1.0).moved(
        b3d.Location((-0.5, -15.0, 14.5))
    )
    assert _intersection_volume(bp.part, center_probe) < 1e-6
    assert _count_overhang_triangles(bp.part)[0] == 0

    # Standalone outside BuildPart still falls back to 20.0 mm
    assert fdm.teardrop_hole(radius=4.0).hole_depth == pytest.approx(20.0)


@pytest.mark.parametrize("capped", [True, False])
def test_regression_all_bearing_specs_valid_manifold_and_non_overlapping(capped: bool):
    for code, spec in hardware.BEARING_SPECS.items():
        brg = hardware.bearing(code, capped=capped)
        assert brg.is_valid, f"{code} (capped={capped}) is not valid"
        assert brg.is_manifold, f"{code} (capped={capped}) is not manifold"
        bb = brg.bounding_box()
        assert bb.min.Z == pytest.approx(0.0, abs=1e-4)
        assert bb.max.Z == pytest.approx(float(spec["width"]), abs=1e-4)
        assert bb.size.X == pytest.approx(float(spec["od"]), abs=0.05)
        assert bb.size.Y == pytest.approx(float(spec["od"]), abs=0.05)

        bore_probe = b3d.Solid.make_cylinder(float(spec["id"]) / 2.0 - 0.05, float(spec["width"]))
        assert _intersection_volume(brg, bore_probe) < 1e-6

        solids = list(brg.solids())
        for idx, solid_a in enumerate(solids):
            assert solid_a.is_manifold, f"{code} solid[{idx}] (capped={capped}) not manifold"
        # Check no ball overlaps inner/outer race
        for solid_x in solids[2:]:
            assert _intersection_volume(solid_x, solids[0]) < 1e-6
            assert _intersection_volume(solid_x, solids[1]) < 1e-6

        meta = get_part_metadata(brg)
        assert meta is not None and meta.printable is False


def test_regression_bottom_entry_m4_insert_and_short_snap_fits():
    # Bottom-entry M4 insert (through 6.5 mm plate -> 0 total overhang tris; blind -> 0 sloped overhang tris)
    with b3d.BuildPart() as bp_through:
        b3d.Box(24.0, 24.0, 6.5, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, 0.0, 0.0), (180.0, 0.0, 0.0))):
            fdm.heat_set_insert("M4", depth=6.5, mode=b3d.Mode.SUBTRACT)
    assert bp_through.part.is_valid and bp_through.part.is_manifold
    assert _count_overhang_triangles(bp_through.part)[0] == 0

    with b3d.BuildPart() as bp_blind:
        b3d.Box(24.0, 24.0, 12.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
        with b3d.Locations(b3d.Location((0.0, 0.0, 0.0), (180.0, 0.0, 0.0))):
            fdm.heat_set_insert("M4", mode=b3d.Mode.SUBTRACT)
    verts, tris = bp_blind.part.tessellate(0.02)
    bmin_z = bp_blind.part.bounding_box().min.Z
    sloped_oh = 0
    for i0, i1, i2 in tris:
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        ux, uy, uz = p1.X - p0.X, p1.Y - p0.Y, p1.Z - p0.Z
        vx, vy, vz = p2.X - p0.X, p2.Y - p0.Y, p2.Z - p0.Z
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if norm < 1e-12:
            continue
        nz /= norm
        if max(p0.Z, p1.Z, p2.Z) <= bmin_z + 0.1:
            continue
        if -0.99 < nz < -0.70710678:
            sloped_oh += 1
    assert sloped_oh == 0

    # Stubby snap_fit (length=3.0, undercut=1.5)
    sf = fdm.snap_fit(3.0, 6.0, 1.4, 1.5)
    assert sf.is_valid and sf.is_manifold
    assert _count_overhang_triangles(sf)[0] == 0
    assert _count_overhang_triangles(sf.rotate(b3d.Axis.X, 180.0))[0] == 0

    # Short snap_fit_catch (length=0.5)
    sc = fdm.snap_fit_catch(6.0, 1.4, 0.8, length=0.5)
    assert sc.is_valid and sc.is_manifold
    assert _count_overhang_triangles(sc)[0] == 0
