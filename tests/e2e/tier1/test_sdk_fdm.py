"""Tier 1 category-partition happy-path E2E tests for Python SDK & FDM library (F01-F15).

Strictly opaque-box: executes ``subcad`` via ``SubcadCli`` against isolated
temporary projects created by ``ProjectFactory`` and validates JSON envelopes,
``scene.json``, ``SCMB`` binary meshes, and DFM/inspection results without ever
importing ``subcad``, ``subcad_worker``, or ``build123d`` in the pytest process.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from harness import (
    EXIT_OK,
    ProjectFactory,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    validate_scene_json,
    validate_scmb_mesh,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# Local Opaque-Box Helpers
# ---------------------------------------------------------------------------


def _build_and_validate_scene(
    cli: SubcadCli,
    proj: Path,
    *,
    config: str | None = None,
    require_dfm_flags: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``subcad build --json``, validate envelope, scene.json, and SCMB meshes."""
    args = ["build", "--json"]
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="build", ok=True)

    scene_path = proj / ".cad" / "build_cache" / "scene.json"
    scene = validate_scene_json(scene_path, check_meshes=True)
    for part in scene["parts"]:
        mesh_path = (scene_path.parent / part["mesh_bin"]).resolve()
        validate_scmb_mesh(mesh_path, require_dfm_flags=require_dfm_flags)
    return env, scene


def _run_check_pass(
    cli: SubcadCli,
    proj: Path,
    *,
    config: str | None = None,
    sweep_joints: bool = False,
    sweep_steps: int | None = None,
) -> dict[str, Any]:
    """Run ``subcad check --json`` and verify EXIT_OK and clean DFM/collision status."""
    args = ["check", "--json"]
    if sweep_joints:
        args.append("--sweep-joints")
    if sweep_steps is not None:
        args.extend(["--sweep-steps", str(sweep_steps)])
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    data = env["data"]
    assert isinstance(data, dict)
    assert data.get("passed") is True, f"check did not pass: {data!r}"
    dfm_summary = data.get("dfm_summary")
    assert isinstance(dfm_summary, dict), f"check missing dfm_summary: {data!r}"
    assert dfm_summary.get("passed") is True, f"check dfm_summary failed: {dfm_summary!r}"
    assert data.get("collisions") == [], f"check reported collisions: {data.get('collisions')!r}"
    return env


def _run_inspect_ok(
    cli: SubcadCli,
    proj: Path,
    target: str | None = None,
    *,
    config: str | None = None,
) -> dict[str, Any]:
    """Run ``subcad inspect [target] --json`` and verify EXIT_OK and non-empty geometry stats."""
    args = ["inspect"]
    if target is not None:
        args.append(target)
    if config is not None:
        args.extend(["--config", config])
    args.append("--json")
    res = cli.run(args, cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="inspect", ok=True)
    assert isinstance(env["data"], dict)
    insp_parts = _extract_inspect_parts(env["data"])
    assert len(insp_parts) >= 1, f"inspect returned no parts: {env['data']!r}"
    for ip in insp_parts:
        vol = ip.get("volume_mm3")
        assert isinstance(vol, (int, float)) and not isinstance(vol, bool) and vol > 0.0, (
            f"inspect part missing positive volume_mm3: {ip!r}"
        )
        assert isinstance(ip.get("is_watertight"), bool), (
            f"inspect part missing bool is_watertight: {ip!r}"
        )
    return env


def _extract_inspect_parts(inspect_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize single-part vs multi-part inspect payloads into a list of part dicts."""
    if isinstance(inspect_data.get("parts"), list):
        return [p for p in inspect_data["parts"] if isinstance(p, dict)]
    if isinstance(inspect_data.get("part"), dict):
        return [inspect_data["part"]]
    return [inspect_data]


def _find_part(scene: dict[str, Any], name_or_id: str) -> dict[str, Any]:
    for p in scene["parts"]:
        if p["name"] == name_or_id or p["id"] == name_or_id:
            return p
    raise AssertionError(
        f"Part {name_or_id!r} not found in scene parts {[p['name'] for p in scene['parts']]}"
    )


def _asset_bytes(fixtures_dir: Path, filename: str) -> bytes:
    path = (fixtures_dir / "assets" / filename).resolve()
    assert path.is_file(), f"Missing fixture asset: {path}"
    return path.read_bytes()


# ===========================================================================
# F01: build123d B-Rep Core Pass-Through (5 tests)
# ===========================================================================


def test_f01_passthrough_box_cylinder_cut_build_inspect_check(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """import subcad
from subcad import Align, Box, BuildPart, Cylinder, Mode, part

@part(name="drilled_block", material="PLA", color="#2B6CB0", printable=True)
def build_block():
    with BuildPart() as p:
        Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=4.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f01_box_cyl", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 1
    p = scene["parts"][0]
    expected_vol = 20.0 * 20.0 * 10.0 - math.pi * (4.0**2) * 10.0
    assert p["volume_mm3"] == pytest.approx(expected_vol, rel=0.02)
    assert p["bbox"]["min"][2] == pytest.approx(0.0, abs=0.1)
    assert p["bbox"]["max"][2] == pytest.approx(10.0, abs=0.1)

    insp = _run_inspect_ok(cli, proj)
    insp_parts = _extract_inspect_parts(insp["data"])
    assert len(insp_parts) >= 1
    ip = insp_parts[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(expected_vol, rel=0.02)
    holes = ip.get("holes")
    assert isinstance(holes, list) and len(holes) >= 1, f"Expected holes in inspect output: {ip!r}"
    diameters = [h["diameter_mm"] for h in holes]
    assert any(abs(d - 8.0) < 0.25 for d in diameters)

    _run_check_pass(cli, proj)


def test_f01_b3d_namespace_and_import_step_not_clobbered(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """import subcad
from subcad import *

assert hasattr(subcad, "b3d")
assert subcad.import_step is not subcad.b3d.import_step
assert import_step is subcad.import_step

@part(name="b3d_box", printable=True)
def build_b3d_box():
    return subcad.b3d.Box(
        15.0,
        15.0,
        8.0,
        align=(subcad.b3d.Align.CENTER, subcad.b3d.Align.CENTER, subcad.b3d.Align.MIN),
    )
"""
    proj = project_factory.create_project("f01_ns", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["volume_mm3"] == pytest.approx(1800.0, rel=0.01)


@pytest.mark.parametrize("mode_kind", ["loft_and_fillet", "revolve_and_chamfer"])
def test_f01_advanced_ops(
    cli: SubcadCli, project_factory: ProjectFactory, mode_kind: str
) -> None:
    if mode_kind == "loft_and_fillet":
        main_py = """from subcad import Axis, BuildPart, BuildSketch, Plane, Rectangle, fillet, loft, part

@part(name="lofted_pad", printable=True)
def build_lofted():
    with BuildPart() as p:
        with BuildSketch(Plane.XY):
            Rectangle(24.0, 24.0)
        with BuildSketch(Plane.XY.offset(12.0)):
            Rectangle(16.0, 16.0)
        loft()
        fillet(p.edges().sort_by(Axis.Z)[-4:], radius=1.0)
    return p.part
"""
    else:
        main_py = """from subcad import Axis, BuildLine, BuildPart, BuildSketch, Plane, Polyline, chamfer, make_face, part, revolve

@part(name="revolved_cone", printable=True)
def build_revolved():
    with BuildPart() as p:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((0.0, 0.0), (12.0, 0.0), (8.0, 10.0), (0.0, 10.0), close=True)
            make_face()
        revolve(axis=Axis.Z)
        chamfer(p.edges().sort_by(Axis.Z)[-1], length=0.8)
    return p.part
"""
    proj = project_factory.create_project(f"f01_{mode_kind}", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    part_meta = scene["parts"][0]
    assert part_meta["bbox"]["min"][2] == pytest.approx(0.0, abs=0.1)
    if mode_kind == "loft_and_fillet":
        assert part_meta["bbox"]["max"][2] == pytest.approx(12.0, abs=0.2)
    else:
        assert part_meta["volume_mm3"] > 2000.0
    _run_check_pass(cli, proj)


def test_f01_top_level_build_fn_without_assembly_decorator(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box

def build():
    return Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    proj = project_factory.create_project("f01_plain_build", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 1
    assert scene["parts"][0]["volume_mm3"] == pytest.approx(864.0, rel=0.02)
    _run_inspect_ok(cli, proj)


# ===========================================================================
# F02: @part Decorator (5 tests)
# ===========================================================================


def test_f02_part_bare_decorator_defaults(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import part

@part
def bracket():
    return Box(20.0, 10.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    proj = project_factory.create_project("f02_bare", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "bracket")
    assert p["material"] == "PLA"
    assert p["color"].upper() == "#2B6CB0"
    assert p["printable"] is True
    assert p["print_orientation"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_f02_part_explicit_metadata_and_rgba_hex(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import part

@part(name="seal_ring", material="TPU", color="#FF6600CC", print_orientation=(0, 0, 0), printable=True)
def make_ring():
    with BuildPart() as p:
        Cylinder(radius=12.0, height=5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=9.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f02_rgba", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "seal_ring")
    assert p["material"] == "TPU"
    assert p["color"].upper() == "#FF6600CC"
    assert p["printable"] is True
    _run_inspect_ok(cli, proj, target="seal_ring")


def test_f02_part_print_orientation_rotates_part_onto_bed(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import part

@part(name="t_bracket", material="PLA", color="#3182CE", print_orientation=(180, 0, 0), printable=True)
def make_t_bracket():
    with BuildPart() as p:
        # Stem [z=0..15] is narrow 8x8; flange [z=15..20] is wide 30x30.
        # Under print_orientation=(180, 0, 0), flange sits flat on z=0 bed with zero overhang.
        Box(8.0, 8.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 15.0)):
            Box(30.0, 30.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
"""
    proj = project_factory.create_project("f02_orient", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "t_bracket")
    assert p["print_orientation"] == pytest.approx([180.0, 0.0, 0.0], abs=1e-4)
    _run_check_pass(cli, proj)


def test_f02_part_non_printable_reference_hardware(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part

@part(name="plate", material="PLA", printable=True)
def make_plate():
    return Box(40.0, 40.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@part(name="ref_sensor", material="FR4", color="#2F855A", printable=False)
def make_sensor():
    return Box(15.0, 15.0, 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 0.0, 12.0)))

@assembly(name="sensor_rig")
def make_asm():
    return Compound(children=[make_plate(), make_sensor()])
"""
    proj = project_factory.create_project("f02_nonprint", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    plate = _find_part(scene, "plate")
    sensor = _find_part(scene, "ref_sensor")
    assert plate["printable"] is True
    assert sensor["printable"] is False
    assert sensor["material"] == "FR4"
    _run_check_pass(cli, proj)


def test_f02_multiple_top_level_parts_collected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Location
from subcad import part

@part(name="part_a", material="PLA", color="#2B6CB0")
def build_a():
    return Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 0.0, 0.0)))

@part(name="part_b", material="PETG", color="#48BB78")
def build_b():
    return Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((25.0, 0.0, 0.0)))

@part(name="part_c", material="ABS", color="#ED8936")
def build_c():
    return Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((50.0, 0.0, 0.0)))
"""
    proj = project_factory.create_project("f02_multi", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 3
    assert _find_part(scene, "part_a")["material"] == "PLA"
    assert _find_part(scene, "part_b")["material"] == "PETG"
    assert _find_part(scene, "part_c")["material"] == "ABS"
    _run_check_pass(cli, proj)


# ===========================================================================
# F03: @assembly Decorator (5 tests)
# ===========================================================================


def test_f03_assembly_collects_compound_children_metadata(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part

@part(name="left_pod", material="PLA", color="#1A365D")
def build_left():
    return Box(14.0, 14.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 0.0, 0.0)))

@part(name="right_pod", material="PETG", color="#C53030")
def build_right():
    return Box(14.0, 14.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((24.0, 0.0, 0.0)))

@assembly(name="ctrl_asm")
def build_asm():
    return Compound(label="ctrl_asm", children=[build_left(), build_right()])
"""
    proj = project_factory.create_project("f03_compound", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 2
    assert _find_part(scene, "left_pod")["color"].upper() == "#1A365D"
    assert _find_part(scene, "right_pod")["material"] == "PETG"
    _run_check_pass(cli, proj)


def test_f03_assembly_preserves_child_locations_and_transforms(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part

@part(name="origin_cube")
def make_origin():
    return Box(10.0, 10.0, 10.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((0.0, 0.0, 0.0)))

@part(name="shifted_cube")
def make_shifted():
    return Box(10.0, 10.0, 10.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((30.0, 0.0, 0.0)))

@assembly(name="spaced_cubes")
def make_asm():
    return Compound(children=[make_origin(), make_shifted()])
"""
    proj = project_factory.create_project("f03_locs", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    p0 = _find_part(scene, "origin_cube")
    p1 = _find_part(scene, "shifted_cube")
    assert p0["bbox"]["min"][0] == pytest.approx(0.0, abs=0.2)
    assert p1["bbox"]["min"][0] == pytest.approx(30.0, abs=0.2)
    assert p1["bbox"]["max"][0] == pytest.approx(40.0, abs=0.2)
    _run_inspect_ok(cli, proj)


def test_f03_assembly_nested_subassemblies(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part

@part(name="sub_a")
def make_sub_a():
    return Box(10.0, 10.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 0.0, 0.0)))

@part(name="sub_b")
def make_sub_b():
    return Box(10.0, 10.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((20.0, 0.0, 0.0)))

@part(name="main_base")
def make_main_base():
    return Box(16.0, 16.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 25.0, 0.0)))

@assembly(name="nested_root")
def make_root():
    sub = Compound(label="sub_group", children=[make_sub_a(), make_sub_b()])
    return Compound(label="nested_root", children=[make_main_base(), sub])
"""
    proj = project_factory.create_project("f03_nested", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 3
    ids = {p["id"] for p in scene["parts"]}
    assert len(ids) == 3
    _run_check_pass(cli, proj)


def test_f03_assembly_modular_parts_subdirectory_import(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    housing_py = """from build123d import Align, Box
from subcad import part

@part(name="modular_housing", material="PETG", color="#38A169")
def build_housing():
    return Box(24.0, 18.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    main_py = """from build123d import Compound
from subcad import assembly
from parts.housing import build_housing

@assembly(name="modular_asm")
def build_asm():
    return Compound(children=[build_housing()])
"""
    proj = project_factory.create_project(
        "f03_modular",
        main_py=main_py,
        extra_files={"parts/__init__.py": "", "parts/housing.py": housing_py},
    )
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "modular_housing")
    assert p["material"] == "PETG"
    assert p["volume_mm3"] == pytest.approx(24.0 * 18.0 * 10.0, rel=0.02)
    _run_check_pass(cli, proj)


def test_f03_assembly_articulated_enclosure_fixture_build_and_check(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 6
    printable = [p for p in scene["parts"] if p["printable"]]
    non_printable = [p for p in scene["parts"] if not p["printable"]]
    assert len(printable) == 3
    assert len(non_printable) == 3
    assert len(scene["joints"]) == 5
    _run_check_pass(cli, proj, sweep_joints=True)


# ===========================================================================
# F04: @config Decorator (5 tests)
# ===========================================================================


def test_f04_config_lists_registered_configs_and_uses_cad_toml_default(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    assert {"default", "open", "closed"}.issubset(set(scene["configs"]))


def test_f04_config_switch_changes_joint_pose_and_bbox(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _, closed_scene = _build_and_validate_scene(cli, proj, config="closed")
    assert closed_scene["active_config"] == "closed"
    closed_hinge = next(j for j in closed_scene["joints"] if j["id"] == "lid_hinge")
    assert closed_hinge["value"] == pytest.approx(0.0, abs=1e-4)
    closed_lid_max_z = _find_part(closed_scene, "lid")["bbox"]["max"][2]

    _, open_scene = _build_and_validate_scene(cli, proj, config="open")
    assert open_scene["active_config"] == "open"
    open_hinge = next(j for j in open_scene["joints"] if j["id"] == "lid_hinge")
    assert open_hinge["value"] == pytest.approx(95.0, abs=1e-4)
    open_lid_max_z = _find_part(open_scene, "lid")["bbox"]["max"][2]
    assert open_lid_max_z != pytest.approx(closed_lid_max_z, abs=1.0)


def test_f04_config_cad_toml_default_selects_non_default_named_config(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import config, part

@part(name="pillar")
def make_pillar(h: float = 10.0):
    return Box(16.0, 16.0, h, align=(Align.CENTER, Align.CENTER, Align.MIN))

@config("compact", description="Short 10 mm")
def cfg_compact():
    return make_pillar(10.0)

@config("tall", description="Tall 25 mm")
def cfg_tall():
    return make_pillar(25.0)
"""
    proj = project_factory.create_project(
        "f04_toml_cfg",
        cad_toml={"default_config": "tall"},
        main_py=main_py,
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "tall"
    assert scene["parts"][0]["bbox"]["max"][2] == pytest.approx(25.0, abs=0.2)
    assert scene["parts"][0]["volume_mm3"] == pytest.approx(16.0 * 16.0 * 25.0, rel=0.02)


def test_f04_config_parametric_geometry_variant_volume_delta(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Cylinder, Mode
from subcad import config, part

@part(name="plate")
def make_plate(with_hole: bool):
    with BuildPart() as p:
        Box(40.0, 40.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        if with_hole:
            Cylinder(radius=5.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part

@config("v1")
def cfg_v1():
    return make_plate(False)

@config("v2")
def cfg_v2():
    return make_plate(True)
"""
    proj = project_factory.create_project("f04_vol_delta", main_py=main_py)
    _, s1 = _build_and_validate_scene(cli, proj, config="v1")
    _, s2 = _build_and_validate_scene(cli, proj, config="v2")
    vol_delta = s1["parts"][0]["volume_mm3"] - s2["parts"][0]["volume_mm3"]
    assert vol_delta == pytest.approx(math.pi * 25.0 * 10.0, rel=0.05)


def test_f04_config_inspect_and_check_respect_config_flag(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_validate_scene(cli, proj, config="open")
    insp = _run_inspect_ok(cli, proj, config="open")
    assert insp["data"].get("active_config") == "open"
    _run_check_pass(cli, proj, config="open")


# ===========================================================================
# F05: Semantic Tagging / TNP Mitigation (5 tests)
# ===========================================================================


def test_f05_tag_face_and_tag_edge_inside_buildpart(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart
from subcad import part, tag_edge, tag_face

@part(name="tagged_box")
def make_tagged():
    with BuildPart() as p:
        Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "top_face")
        tag_face(p.faces().sort_by(Axis.Z)[0], "bottom_face")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "top_edge")
    return p.part
"""
    proj = project_factory.create_project("f05_inside", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    tags = scene["parts"][0]["semantic_tags"]
    by_name = {t["name"]: t for t in tags}
    assert {"top_face", "bottom_face", "top_edge"}.issubset(by_name.keys())
    assert by_name["top_face"]["kind"] == "face"
    assert by_name["top_face"]["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)
    assert by_name["bottom_face"]["normal"] == pytest.approx([0.0, 0.0, -1.0], abs=1e-3)
    assert by_name["top_edge"]["kind"] == "edge"
    _run_inspect_ok(cli, proj)


def test_f05_tag_face_outside_buildpart_and_multi_face_selector(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box
from subcad import part, tag_edge, tag_face

@part(name="multi_tag_box")
def make_multi():
    p = Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tag_face(p.faces().filter_by(Axis.Z), "z_faces", target=p)
    tag_edge(p.edges().sort_by(Axis.Z)[-1], "rim", target=p)
    return p
"""
    proj = project_factory.create_project("f05_outside", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    tags = scene["parts"][0]["semantic_tags"]
    z_tags = [t for t in tags if t["name"] == "z_faces"]
    assert len(z_tags) == 2
    normals_z = sorted(t["normal"][2] for t in z_tags)
    assert normals_z == pytest.approx([-1.0, 1.0], abs=1e-3)
    assert any(t["name"] == "rim" and t["kind"] == "edge" for t in tags)


def test_f05_interface_datums_plane_location_axis_face(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Location, Plane
from subcad import interface, part

@part(name="datum_block")
def make_datums():
    with BuildPart() as p:
        Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        interface("mount_plane", Plane.XY.offset(10.0))
        interface("port_loc", Location((15.0, 0.0, 5.0)))
        interface("hinge_ax", Axis((0.0, 10.0, 10.0), (1.0, 0.0, 0.0)))
        interface("top_face", p.faces().sort_by(Axis.Z)[-1])
    return p.part
"""
    proj = project_factory.create_project("f05_iface", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    datum_part = _find_part(scene, "datum_block")
    ifaces = [t for t in datum_part["semantic_tags"] if t["kind"] == "interface"]
    by_name = {t["name"]: t for t in ifaces}
    assert {"mount_plane", "port_loc", "hinge_ax", "top_face"}.issubset(by_name.keys())
    assert by_name["top_face"]["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)
    assert by_name["top_face"]["center"][2] == pytest.approx(10.0, abs=0.1)
    _run_inspect_ok(cli, proj)


def test_f05_tnp_resilience_after_boolean_cut_and_fillet(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Cylinder, Mode, fillet
from subcad import part, tag_face

@part(name="tnp_resilient")
def make_tnp():
    with BuildPart() as p:
        Box(30.0, 30.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "mounting_top")
        Cylinder(radius=4.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        fillet(p.edges().filter_by(Axis.Z), radius=2.0)
    return p.part
"""
    proj = project_factory.create_project("f05_tnp", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    tags = scene["parts"][0]["semantic_tags"]
    top_tags = [t for t in tags if t["name"] == "mounting_top"]
    assert len(top_tags) >= 1
    assert top_tags[0]["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-2)
    assert top_tags[0]["center"][2] == pytest.approx(10.0, abs=0.2)
    _run_inspect_ok(cli, proj)


def test_f05_semantic_tags_transformed_in_assembly_world_coords(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Location
from subcad import assembly, part, tag_face

@part(name="shifted_tagged")
def make_shifted():
    with BuildPart() as p:
        Box(10.0, 10.0, 10.0, align=(Align.MIN, Align.MIN, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "top")
    return p.part.located(Location((50.0, 20.0, 0.0)))

@assembly(name="world_tag_asm")
def make_asm():
    return Compound(children=[make_shifted()])
"""
    proj = project_factory.create_project("f05_world", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    tags = _find_part(scene, "shifted_tagged")["semantic_tags"]
    top = next(t for t in tags if t["name"] == "top")
    assert top["center"] == pytest.approx([55.0, 25.0, 10.0], abs=0.5)
    assert top["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-3)


# ===========================================================================
# F06: Kinematic Joints (5 tests)
# ===========================================================================


def test_f06_revolute_joint_serialization_and_sweep_pass(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Locations, RevoluteJoint, RigidJoint
from subcad import assembly, part

@part(name="base_post")
def make_base():
    with BuildPart() as p:
        Box(40.0, 40.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("pivot", axis=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 90.0))
    return p.part

@part(name="swing_arm")
def make_arm():
    with BuildPart() as p:
        with Locations((10.0, 0.0, 8.0)):
            Box(20.0, 8.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("pivot", joint_location=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)).location)
    return p.part

@assembly(name="rev_asm")
def make_asm():
    b = make_base()
    a = make_arm()
    b.joints["pivot"].connect_to(a.joints["pivot"], angle=30.0)
    return Compound(children=[b, a])
"""
    proj = project_factory.create_project("f06_rev", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["joints"]) == 1
    j = scene["joints"][0]
    assert j["kind"] == "revolute"
    assert j["range"] == pytest.approx([0.0, 90.0], abs=1e-6)
    assert j["value"] == pytest.approx(30.0, abs=1e-4)
    assert j["axis_dir"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-4)
    _run_check_pass(cli, proj, sweep_joints=True)


def test_f06_linear_joint_serialization_and_sweep_pass(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, LinearJoint, Location, Locations, RigidJoint
from subcad import assembly, part

@part(name="rail")
def make_rail():
    with BuildPart() as p:
        Box(60.0, 20.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        LinearJoint("slide", axis=Axis((0.0, 0.0, 10.0), (1.0, 0.0, 0.0)), linear_range=(0.0, 30.0))
    return p.part

@part(name="carriage")
def make_carriage():
    with BuildPart() as p:
        with Locations((-15.0, 0.0, 10.0)):
            Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("slide", joint_location=Location((0.0, 0.0, 10.0)))
    return p.part

@assembly(name="lin_asm")
def make_asm():
    r = make_rail()
    c = make_carriage()
    r.joints["slide"].connect_to(c.joints["slide"], position=12.0)
    return Compound(children=[r, c])
"""
    proj = project_factory.create_project("f06_lin", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["joints"]) == 1
    j = scene["joints"][0]
    assert j["kind"] == "linear"
    assert j["range"] == pytest.approx([0.0, 30.0], abs=1e-6)
    assert j["value"] == pytest.approx(12.0, abs=1e-4)
    assert j["axis_dir"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-4)
    _run_check_pass(cli, proj, sweep_joints=True)


def test_f06_cylindrical_joint_dual_dof_serialization(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, BuildPart, Compound, Cylinder, CylindricalJoint, Locations, RigidJoint
from subcad import assembly, part

@part(name="shaft_base")
def make_shaft():
    with BuildPart() as p:
        Cylinder(radius=12.0, height=4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=3.5, height=30.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        CylindricalJoint(
            "sleeve",
            axis=Axis((0.0, 0.0, 6.0), (0.0, 0.0, 1.0)),
            angular_range=(0.0, 180.0),
            linear_range=(0.0, 20.0),
        )
    return p.part

@part(name="collar")
def make_collar():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 6.0)):
            Cylinder(radius=8.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Cylinder(radius=4.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=subcad_mode())
        RigidJoint("sleeve", joint_location=Axis((0.0, 0.0, 6.0), (0.0, 0.0, 1.0)).location)
    return p.part

def subcad_mode():
    from build123d import Mode
    return Mode.SUBTRACT

@assembly(name="cyl_asm")
def make_asm():
    s = make_shaft()
    c = make_collar()
    s.joints["sleeve"].connect_to(c.joints["sleeve"], angle=45.0, position=5.0)
    return Compound(children=[s, c])
"""
    proj = project_factory.create_project("f06_cyl", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["joints"]) == 1
    j = scene["joints"][0]
    assert j["kind"] == "cylindrical"
    assert j["range"] == pytest.approx([0.0, 180.0], abs=1e-6)
    assert j["value"] == pytest.approx(45.0, abs=1e-4)
    assert j["linear_range"] == pytest.approx([0.0, 20.0], abs=1e-6)
    assert j["linear_value"] == pytest.approx(5.0, abs=1e-4)
    _run_check_pass(cli, proj, sweep_joints=True)


def test_f06_rigid_joint_attachment_and_transform(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations, RigidJoint
from subcad import assembly, part

@part(name="pedestal")
def make_pedestal():
    with BuildPart() as p:
        Box(24.0, 24.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("cap_mount", joint_location=Location((0.0, 0.0, 10.0)))
    return p.part

@part(name="cap")
def make_cap():
    with BuildPart() as p:
        Box(16.0, 16.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("cap_mount", joint_location=Location((0.0, 0.0, 0.0)))
    return p.part

@assembly(name="rigid_asm")
def make_asm():
    ped = make_pedestal()
    cap = make_cap()
    ped.joints["cap_mount"].connect_to(cap.joints["cap_mount"])
    return Compound(children=[ped, cap])
"""
    proj = project_factory.create_project("f06_rigid", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["joints"]) == 1
    j = scene["joints"][0]
    assert j["kind"] == "rigid"
    assert j["range"] == [0.0, 0.0]
    assert j["value"] == 0.0
    cap_meta = _find_part(scene, "cap")
    assert cap_meta["bbox"]["min"][2] >= 9.9
    _run_check_pass(cli, proj)


def test_f06_chained_multi_joint_kinematic_tree(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Locations, RevoluteJoint, RigidJoint
from subcad import assembly, part

@part(name="base")
def make_base():
    with BuildPart() as p:
        Box(40.0, 40.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("j1", axis=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 90.0))
    return p.part

@part(name="arm1")
def make_arm1():
    with BuildPart() as p:
        with Locations((10.0, 0.0, 8.0)):
            Box(24.0, 8.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("j1", joint_location=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)).location)
        RevoluteJoint("j2", axis=Axis((20.0, 0.0, 15.0), (0.0, 0.0, 1.0)), angular_range=(-45.0, 45.0))
    return p.part

@part(name="arm2")
def make_arm2():
    with BuildPart() as p:
        with Locations((28.0, 0.0, 15.0)):
            Box(18.0, 6.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("j2", joint_location=Axis((20.0, 0.0, 15.0), (0.0, 0.0, 1.0)).location)
    return p.part

@assembly(name="chain_asm")
def make_asm():
    b = make_base()
    a1 = make_arm1()
    a2 = make_arm2()
    b.joints["j1"].connect_to(a1.joints["j1"], angle=20.0)
    a1.joints["j2"].connect_to(a2.joints["j2"], angle=15.0)
    return Compound(children=[b, a1, a2])
"""
    proj = project_factory.create_project("f06_chain", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["joints"]) == 2
    assert len({j["id"] for j in scene["joints"]}) == 2
    _run_check_pass(cli, proj, sweep_joints=True, sweep_steps=8)


# ===========================================================================
# F07: Profile Injection (printer, tol, env) (5 tests)
# ===========================================================================


def test_f07_printer_constants_drive_geometry_and_scene_metadata(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import part, printer

@part(name="profile_box")
def make_box():
    wall = printer.min_wall * 2.0  # 2.4 mm for min_wall=1.2
    with BuildPart() as p:
        Box(24.0, 24.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, wall)):
            Box(24.0 - 2.0 * wall, 24.0 - 2.0 * wall, 10.0 - wall + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project(
        "f07_printer",
        cad_toml={
            "printer_name": "prusa_mk4",
            "bed": (250.0, 210.0, 220.0),
            "nozzle": 0.6,
            "min_wall": 1.2,
        },
        main_py=main_py,
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["printer"]["name"] == "prusa_mk4"
    assert scene["printer"]["bed"] == pytest.approx([250.0, 210.0, 220.0])
    assert scene["printer"]["nozzle"] == pytest.approx(0.6)
    assert scene["printer"]["min_wall"] == pytest.approx(1.2)
    _run_check_pass(cli, proj)


def test_f07_tol_clearances_match_active_material_pla_vs_petg(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import part, tol

@part(name="socket_ring")
def make_socket():
    with BuildPart() as p:
        Cylinder(radius=10.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=4.0 + tol.slip, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj_pla = project_factory.create_project(
        "f07_pla", cad_toml={"default_material": "PLA"}, main_py=main_py
    )
    proj_petg = project_factory.create_project(
        "f07_petg", cad_toml={"default_material": "PETG"}, main_py=main_py
    )
    _, scene_pla = _build_and_validate_scene(cli, proj_pla)
    _, scene_petg = _build_and_validate_scene(cli, proj_petg)
    # PETG tol.slip (0.25) > PLA tol.slip (0.20) -> larger cutout -> smaller solid volume
    assert scene_petg["parts"][0]["volume_mm3"] < scene_pla["parts"][0]["volume_mm3"]
    _run_check_pass(cli, proj_pla)
    _run_check_pass(cli, proj_petg)


def test_f07_tol_for_material_cross_material_lookup(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import part, tol

@part(name="cross_mat_part")
def make_cross():
    tpu_wall = tol.for_material("TPU").min_wall  # 1.2 mm
    petg_gap = tol.for_material("PETG").loose    # 0.40 mm
    with BuildPart() as p:
        Box(20.0, 20.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, tpu_wall)):
            Box(10.0 + petg_gap, 10.0 + petg_gap, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project(
        "f07_cross_mat",
        cad_toml={
            "default_material": "PLA",
            "material_profiles": {
                "PLA": {"tight": 0.10, "slip": 0.20, "loose": 0.35, "min_wall": 0.8},
                "PETG": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
                "TPU": {"tight": 0.10, "slip": 0.25, "loose": 0.45, "min_wall": 1.2},
            },
        },
        main_py=main_py,
    )
    _, scene = _build_and_validate_scene(cli, proj)
    expected_vol = (20.0 * 20.0 * 8.0) - (10.4 * 10.4 * (8.0 - 1.2))
    assert scene["parts"][0]["volume_mm3"] == pytest.approx(expected_vol, rel=0.02)
    _run_check_pass(cli, proj)


def test_f07_tolerances_section_overrides_material_defaults(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import part, tol

@part(name="override_ring")
def make_override():
    with BuildPart() as p:
        Cylinder(radius=10.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=5.0 + tol.tight, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project(
        "f07_override",
        cad_toml={"extra_toml": "[tolerances]\ntight = 0.05\nslip = 0.12\nloose = 0.22\n"},
        main_py=main_py,
    )
    _, scene = _build_and_validate_scene(cli, proj)
    expected_vol = math.pi * (10.0**2 - 5.05**2) * 8.0
    assert scene["parts"][0]["volume_mm3"] == pytest.approx(expected_vol, rel=0.02)
    _run_inspect_ok(cli, proj)


def test_f07_env_proxy_exposes_project_name_and_active_config(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import config, env, part

@part(name="env_block")
def make_block():
    assert env.project_name == "env_proj"
    h = 15.0 if env.active_config == "beta" else 10.0
    return Box(12.0, 12.0, h, align=(Align.CENTER, Align.CENTER, Align.MIN))

@config("alpha")
def cfg_alpha():
    return make_block()

@config("beta")
def cfg_beta():
    return make_block()
"""
    proj = project_factory.create_project("env_proj", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj, config="beta")
    assert scene["project_name"] == "env_proj"
    assert scene["active_config"] == "beta"
    assert scene["parts"][0]["bbox"]["max"][2] == pytest.approx(15.0, abs=0.2)


# ===========================================================================
# F08: Heat-Set Inserts (M2-M5) (5 tests)
# ===========================================================================


@pytest.mark.parametrize("insert_size", ["M2", "M2.5", "M3", "M4", "M5"])
def test_f08_heat_set_insert_sizes(
    cli: SubcadCli, project_factory: ProjectFactory, insert_size: str
) -> None:
    main_py = f"""from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import fdm, part

@part(name="insert_boss_{insert_size.replace('.', '_')}", material="PLA", printable=True)
def make_boss():
    with BuildPart() as p:
        Box(28.0, 28.0, 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 14.0)):
            fdm.heat_set_insert({insert_size!r}, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project(
        f"f08_{insert_size.replace('.', '_')}", main_py=main_py
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    part_name = f"insert_boss_{insert_size.replace('.', '_')}"
    p = _find_part(scene, part_name)
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([28.0, 28.0, 14.0], abs=0.2)
    block_vol = 28.0 * 28.0 * 14.0
    assert 9000.0 < p["volume_mm3"] < block_vol - 10.0
    insp = _run_inspect_ok(cli, proj)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(p["volume_mm3"], rel=0.05)
    _run_check_pass(cli, proj)


# ===========================================================================
# F09: ISO/DIN Metric Fasteners & Holes (5 tests)
# ===========================================================================


def test_f09_iso_clearance_hole_fits(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import hardware, part

@part(name="clearance_plate", material="PLA", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(30.0, 20.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((-7.0, 0.0, 8.0)):
            hardware.clearance_hole("M3", depth=8.0, fit="slip", mode=Mode.SUBTRACT)
        with Locations((7.0, 0.0, 8.0)):
            hardware.clearance_hole("M3", depth=8.0, fit="loose", mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f09_clearance", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "clearance_plate")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([30.0, 20.0, 8.0], abs=0.2)
    block_vol = 30.0 * 20.0 * 8.0
    assert 4000.0 < p["volume_mm3"] < block_vol - 50.0
    insp = _run_inspect_ok(cli, proj)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(p["volume_mm3"], rel=0.05)
    holes = ip.get("holes")
    assert isinstance(holes, list) and len(holes) >= 2, f"Expected >=2 holes in inspect output: {ip!r}"
    diams = sorted(h["diameter_mm"] for h in holes)
    assert diams[0] > 3.0
    assert diams[-1] > diams[0]
    _run_check_pass(cli, proj)


def test_f09_iso_counterbore_hole_and_seated_shcs_screw(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Locations, Mode
from subcad import assembly, hardware, part

@part(name="cb_plate", material="PLA", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(24.0, 24.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 12.0)):
            hardware.counterbore_hole("M3", depth=12.0, mode=Mode.SUBTRACT)
    return p.part

@part(name="m3_shcs", material="Steel", color="#A0AEC0", printable=False)
def make_screw():
    return hardware.screw("M3", length=10.0)

@assembly(name="cb_asm")
def make_asm():
    return Compound(children=[make_plate(), make_screw()])
"""
    proj = project_factory.create_project("f09_cb", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    screw = _find_part(scene, "m3_shcs")
    assert screw["printable"] is False
    _run_check_pass(cli, proj)


def test_f09_iso_countersink_hole_for_flathead_screw(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import hardware, part

@part(name="cs_plate", material="PLA", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(24.0, 24.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 10.0)):
            hardware.countersink_hole("M4", depth=10.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f09_cs", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "cs_plate")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([24.0, 24.0, 10.0], abs=0.2)
    block_vol = 24.0 * 24.0 * 10.0
    assert 4500.0 < p["volume_mm3"] < block_vol - 50.0
    insp = _run_inspect_ok(cli, proj)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(p["volume_mm3"], rel=0.05)
    _run_check_pass(cli, proj)


def test_f09_iso_tap_hole_and_hex_nut_pocket(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Locations, Mode
from subcad import assembly, hardware, part

@part(name="tap_plate", material="PLA", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(24.0, 24.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 10.0)):
            hardware.tap_hole("M3", depth=10.0, mode=Mode.SUBTRACT)
    return p.part

@part(name="m3_nut", material="Steel", color="#A0AEC0", printable=False)
def make_nut():
    return hardware.nut("M3").located(__import__("build123d").Location((0.0, 0.0, 12.0)))

@assembly(name="tap_asm")
def make_asm():
    return Compound(children=[make_plate(), make_nut()])
"""
    proj = project_factory.create_project("f09_tap", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert _find_part(scene, "m3_nut")["printable"] is False
    tap_plate = _find_part(scene, "tap_plate")
    insp = _run_inspect_ok(cli, proj, target="tap_plate")
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(tap_plate["volume_mm3"], rel=0.05)
    holes = ip.get("holes")
    assert isinstance(holes, list) and len(holes) >= 1, f"Expected tap hole in inspect output: {ip!r}"
    assert any(h["diameter_mm"] < 3.0 for h in holes)
    _run_check_pass(cli, proj)


def test_f09_fastener_hardware_set_multiple_metric_sizes(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations, Mode
from subcad import assembly, hardware, part

SIZES = [("M2", -24.0), ("M3", -8.0), ("M4", 8.0), ("M5", 24.0)]

@part(name="multi_hole_plate", material="PLA", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(72.0, 24.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for sz, xpos in SIZES:
            with Locations((xpos, 0.0, 8.0)):
                hardware.clearance_hole(sz, depth=8.0, mode=Mode.SUBTRACT)
    return p.part

def make_screw_part(sz: str, xpos: float):
    @part(name=f"screw_{sz}", material="Steel", color="#A0AEC0", printable=False)
    def _s():
        return hardware.screw(sz, length=8.0).located(Location((xpos, 0.0, 12.0)))
    return _s()

@assembly(name="fastener_set")
def make_asm():
    children = [make_plate()] + [make_screw_part(sz, xpos) for sz, xpos in SIZES]
    return Compound(children=children)
"""
    proj = project_factory.create_project("f09_set", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 5
    assert _find_part(scene, "multi_hole_plate")["printable"] is True
    for sz in ("M2", "M3", "M4", "M5"):
        assert _find_part(scene, f"screw_{sz}")["printable"] is False
    _run_inspect_ok(cli, proj, target="multi_hole_plate")
    _run_check_pass(cli, proj)


# ===========================================================================
# F10: Teardrop Horizontal Holes (5 tests)
# ===========================================================================


def test_f10_teardrop_horizontal_hole_x_axis_passes_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="td_x_wall", material="PLA", printable=True)
def make_wall():
    with BuildPart() as p:
        Box(24.0, 24.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Euler (0, 90, 90) maps local +Y -> +Z (teardrop peak up) and local +Z -> +X
        with Locations(Location((0.0, 0.0, 10.0), (0.0, 90.0, 90.0))):
            fdm.teardrop_hole(radius=4.0, depth=26.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_x", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "td_x_wall")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([24.0, 24.0, 20.0], abs=0.2)
    block_vol = 24.0 * 24.0 * 20.0
    assert 8500.0 < p["volume_mm3"] < block_vol - 500.0
    _run_check_pass(cli, proj)


def test_f10_teardrop_horizontal_hole_y_axis_passes_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="td_y_wall", material="PLA", printable=True)
def make_wall():
    with BuildPart() as p:
        Box(24.0, 24.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 10.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=3.5, depth=26.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_y", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "td_y_wall")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([24.0, 24.0, 20.0], abs=0.2)
    block_vol = 24.0 * 24.0 * 20.0
    assert 9000.0 < p["volume_mm3"] < block_vol - 400.0
    _run_check_pass(cli, proj)


def test_f10_teardrop_hole_size_sweep(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="td_sweep_block", material="PLA", printable=True)
def make_block():
    with BuildPart() as p:
        Box(40.0, 24.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((-10.0, 0.0, 12.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=2.0, depth=26.0, mode=Mode.SUBTRACT)
        with Locations(Location((8.0, 0.0, 12.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=6.0, depth=26.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_sweep", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "td_sweep_block")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([40.0, 24.0, 24.0], abs=0.2)
    block_vol = 40.0 * 24.0 * 24.0
    assert 15000.0 < p["volume_mm3"] < block_vol - 1000.0
    insp = _run_inspect_ok(cli, proj)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(p["volume_mm3"], rel=0.05)
    _run_check_pass(cli, proj)


def test_f10_teardrop_blind_pocket_in_vertical_wall(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="td_blind", material="PLA", printable=True)
def make_blind():
    with BuildPart() as p:
        Box(30.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Euler (90, 0, 0) maps local +Y -> +Z (teardrop peak up) and local +Z -> -Y (into wall from y=+10)
        with Locations(Location((0.0, 10.0, 10.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=3.0, depth=10.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_blind", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "td_blind")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([30.0, 20.0, 20.0], abs=0.2)
    block_vol = 30.0 * 20.0 * 20.0
    assert 10500.0 < p["volume_mm3"] < block_vol - 100.0
    _run_check_pass(cli, proj)


def test_f10_teardrop_flattened_crown_passes_bridge_and_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="td_flat_crown", material="PLA", printable=True)
def make_crown():
    with BuildPart() as p:
        Box(24.0, 24.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 10.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=4.0, depth=26.0, flat_top=True, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_crown", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "td_flat_crown")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([24.0, 24.0, 20.0], abs=0.2)
    block_vol = 24.0 * 24.0 * 20.0
    assert 8500.0 < p["volume_mm3"] < block_vol - 500.0
    _run_check_pass(cli, proj)


# ===========================================================================
# F11: FDM / Trapezoidal Threads (5 tests)
# ===========================================================================


def test_f11_external_fdm_thread_shaft_passes_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Locations
from subcad import fdm, part

@part(name="threaded_shaft", material="PLA", printable=True)
def make_shaft():
    with BuildPart() as p:
        Cylinder(radius=12.0, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=12.0, external=True)
    return p.part
"""
    proj = project_factory.create_project("f11_ext", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["bbox"]["max"][2] == pytest.approx(15.0, abs=0.3)
    _run_check_pass(cli, proj)


def test_f11_internal_fdm_thread_nut_passes_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import fdm, part, tol

@part(name="threaded_nut", material="PLA", printable=True)
def make_nut():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fdm.thread(diameter=12.0, pitch=2.0, length=10.0, external=False, clearance=tol.slip, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f11_int", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    p = _find_part(scene, "threaded_nut")
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([28.0, 28.0, 10.0], abs=0.4)
    cyl_vol = math.pi * (14.0**2) * 10.0
    assert 4000.0 < p["volume_mm3"] < cyl_vol - 400.0
    _run_check_pass(cli, proj)


def test_f11_mating_male_and_female_threads_zero_collision(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Locations, Mode
from subcad import assembly, fdm, part, tol

@part(name="male_bolt", material="PLA", printable=True)
def make_male():
    with BuildPart() as p:
        Cylinder(radius=10.0, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=10.0, external=True)
    return p.part

@part(name="female_nut", material="PLA", printable=True)
def make_female():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 4.0)):
            Cylinder(radius=14.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=8.0, external=False, clearance=tol.slip, mode=Mode.SUBTRACT)
    return p.part

@assembly(name="mating_threads")
def make_asm():
    return Compound(children=[make_male(), make_female()])
"""
    proj = project_factory.create_project("f11_mate", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 2
    _run_check_pass(cli, proj)


def test_f11_trapezoidal_thread_custom_pitch_and_diameter(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Locations
from subcad import fdm, part

@part(name="jar_neck", material="PLA", printable=True)
def make_neck():
    with BuildPart() as p:
        Cylinder(radius=15.0, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=24.0, pitch=3.0, length=16.0, external=True)
    return p.part
"""
    proj = project_factory.create_project("f11_custom", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    p = scene["parts"][0]
    assert p["bbox"]["max"][2] == pytest.approx(19.0, abs=0.3)
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f11_thread_respects_petg_vs_pla_clearance(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import fdm, part, tol

@part(name="nut_clear", printable=True)
def make_nut():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fdm.thread(diameter=12.0, pitch=2.0, length=10.0, external=False, clearance=tol.slip, mode=Mode.SUBTRACT)
    return p.part
"""
    proj_pla = project_factory.create_project(
        "f11_pla", cad_toml={"default_material": "PLA"}, main_py=main_py
    )
    proj_petg = project_factory.create_project(
        "f11_petg", cad_toml={"default_material": "PETG"}, main_py=main_py
    )
    _, s_pla = _build_and_validate_scene(cli, proj_pla)
    _, s_petg = _build_and_validate_scene(cli, proj_petg)
    assert s_petg["parts"][0]["volume_mm3"] < s_pla["parts"][0]["volume_mm3"]
    _run_inspect_ok(cli, proj_petg)


# ===========================================================================
# F12: Snap-Fits & Cantilever Clips (5 tests)
# ===========================================================================


def test_f12_cantilever_snap_fit_clip_passes_dfm(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import fdm, part

@part(name="cantilever_clip_part", material="PLA", printable=True)
def make_clip():
    with BuildPart() as p:
        Box(20.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length=12.0, width=6.0, thickness=1.4, undercut=0.9)
    return p.part
"""
    proj = project_factory.create_project("f12_clip", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["bbox"]["max"][2] >= 14.5
    _run_check_pass(cli, proj)


def test_f12_mating_snap_fit_clip_and_catch_assembly_no_collision(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations
from subcad import assembly, fdm, part, tol

@part(name="clip_half", material="PLA", printable=True)
def make_clip():
    with BuildPart() as p:
        Box(20.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.cantilever_clip(length=12.0, width=6.0, thickness=1.4, undercut=0.9)
    return p.part

@part(name="catch_half", material="PLA", printable=True)
def make_catch():
    with BuildPart() as p:
        Box(24.0, 24.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit_catch(width=6.0 + tol.slip * 2, thickness=1.4 + tol.slip, undercut=0.9)
    return p.part.located(Location((35.0, 0.0, 0.0)))

@assembly(name="snap_pair")
def make_asm():
    return Compound(children=[make_clip(), make_catch()])
"""
    proj = project_factory.create_project("f12_pair", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert len(scene["parts"]) == 2
    _run_check_pass(cli, proj)


def test_f12_snap_fit_parameterized_beam_and_undercut(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import fdm, part

@part(name="dual_snap_clips", material="PLA", printable=True)
def make_clips():
    with BuildPart() as p:
        Box(30.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((-8.0, 0.0, 3.0)):
            fdm.snap_fit(length=10.0, width=5.0, thickness=1.2, undercut=0.8)
        with Locations((8.0, 0.0, 3.0)):
            fdm.snap_fit(length=16.0, width=5.0, thickness=1.6, undercut=1.2)
    return p.part
"""
    proj = project_factory.create_project("f12_param", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["bbox"]["max"][2] == pytest.approx(19.0, abs=1.5)
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f12_snap_fit_dual_opposed_clips_on_enclosure_lid(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations
from subcad import fdm, part

@part(name="snap_lid", material="PLA", print_orientation=(180, 0, 0), printable=True)
def make_lid():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 14.0)):
            Box(40.0, 30.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, -13.0, 14.0), (180.0, 0.0, 0.0))):
            fdm.snap_fit(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
        with Locations(Location((0.0, 13.0, 14.0), (180.0, 0.0, 180.0))):
            fdm.snap_fit(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
    return p.part
"""
    proj = project_factory.create_project("f12_opposed", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["print_orientation"] == pytest.approx([180.0, 0.0, 0.0])
    _run_check_pass(cli, proj)


def test_f12_snap_fit_petg_profile_clearance(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import fdm, part, tol

@part(name="petg_clip", material="PETG", printable=True)
def make_clip():
    with BuildPart() as p:
        Box(24.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length=12.0, width=6.0, thickness=1.4, undercut=0.9, clearance=tol.slip)
    return p.part
"""
    proj = project_factory.create_project(
        "f12_petg", cad_toml={"default_material": "PETG"}, main_py=main_py
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["material"] == "PETG"
    _run_check_pass(cli, proj)


# ===========================================================================
# F13: Print-in-Place Hinges (5 tests)
# ===========================================================================


def test_f13_print_in_place_hinge_builds_two_leaves_no_collision(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="pip_hinge", material="PLA", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3)
"""
    proj = project_factory.create_project("f13_basic", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    hinge_parts = [
        p for p in scene["parts"] if p["name"] == "pip_hinge" or p["name"].startswith("pip_hinge")
    ]
    assert len(hinge_parts) >= 1, f"Expected pip_hinge part(s), got {[p['name'] for p in scene['parts']]}"
    bmin = [min(p["bbox"]["min"][i] for p in hinge_parts) for i in range(3)]
    bmax = [max(p["bbox"]["max"][i] for p in hinge_parts) for i in range(3)]
    spans = [bmax[i] - bmin[i] for i in range(3)]
    assert max(spans) == pytest.approx(30.0, abs=1.5)
    assert sum(p["volume_mm3"] for p in hinge_parts) > 200.0
    _run_check_pass(cli, proj)


def test_f13_print_in_place_hinge_cone_captive_pin_no_overhang(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="cone_hinge", material="PLA", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=32.0, pin_diameter=4.0, knuckles=5, captive_cone=True)
"""
    proj = project_factory.create_project("f13_cone", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["active_config"] == "default"
    hinge_parts = [
        p for p in scene["parts"] if p["name"] == "cone_hinge" or p["name"].startswith("cone_hinge")
    ]
    assert len(hinge_parts) >= 1, f"Expected cone_hinge part(s), got {[p['name'] for p in scene['parts']]}"
    bmin = [min(p["bbox"]["min"][i] for p in hinge_parts) for i in range(3)]
    bmax = [max(p["bbox"]["max"][i] for p in hinge_parts) for i in range(3)]
    spans = [bmax[i] - bmin[i] for i in range(3)]
    assert max(spans) == pytest.approx(32.0, abs=1.5)
    assert sum(p["volume_mm3"] for p in hinge_parts) > 200.0
    scene_dir = proj / ".cad" / "build_cache"
    for p in hinge_parts:
        info = validate_scmb_mesh((scene_dir / p["mesh_bin"]).resolve(), require_dfm_flags=True)
        assert info.dfm_counts["overhang"] == 0
    _run_check_pass(cli, proj)


def test_f13_print_in_place_hinge_parameterized_knuckles_and_length(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="long_hinge", material="PLA", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=40.0, pin_diameter=4.0, knuckles=5)
"""
    proj = project_factory.create_project("f13_param", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    bmin = [min(p["bbox"]["min"][i] for p in scene["parts"]) for i in range(3)]
    bmax = [max(p["bbox"]["max"][i] for p in scene["parts"]) for i in range(3)]
    spans = [bmax[i] - bmin[i] for i in range(3)]
    assert max(spans) >= 39.5
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f13_print_in_place_hinge_revolute_sweep_check(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Location, Locations, RevoluteJoint, RigidJoint
from subcad import assembly, fdm, part

@part(name="hinge_leaf_a", material="PLA", printable=True)
def make_leaf_a():
    with BuildPart() as p:
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, leaf="a")
        RevoluteJoint("pip_hinge", axis=Axis((0.0, 0.0, 4.0), (1.0, 0.0, 0.0)), angular_range=(0.0, 90.0))
    return p.part

@part(name="hinge_leaf_b", material="PLA", printable=True)
def make_leaf_b():
    with BuildPart() as p:
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, leaf="b")
        RigidJoint("pip_hinge", joint_location=Axis((0.0, 0.0, 4.0), (1.0, 0.0, 0.0)).location)
    return p.part

@assembly(name="pip_sweep_asm")
def make_asm():
    a = make_leaf_a()
    b = make_leaf_b()
    a.joints["pip_hinge"].connect_to(b.joints["pip_hinge"], angle=0.0)
    return Compound(children=[a, b])
"""
    proj = project_factory.create_project("f13_sweep", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert any(j["kind"] == "revolute" for j in scene["joints"])
    _run_check_pass(cli, proj, sweep_joints=True)


def test_f13_print_in_place_hinge_respects_abs_loose_clearance(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part, tol

@part(name="abs_hinge", material="ABS", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, clearance=tol.loose)
"""
    proj = project_factory.create_project(
        "f13_abs", cad_toml={"default_material": "ABS"}, main_py=main_py
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert scene["parts"][0]["material"] == "ABS"
    _run_check_pass(cli, proj)


# ===========================================================================
# F14: Bearings & bd_warehouse Integration (5 tests)
# ===========================================================================


def test_f14_bearing_608_and_m8_22_7_alias_non_printable(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Locations, Mode
from subcad import assembly, hardware, part, tol

@part(name="bearing_housing", material="PLA", printable=True)
def make_housing():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Cylinder(radius=11.0 + tol.tight, height=7.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part

@part(name="b608", material="Steel", color="#CBD5E0", printable=False)
def make_bearing():
    return hardware.bearing("608").located(__import__("build123d").Location((0.0, 0.0, 2.0)))

@assembly(name="bearing_608_asm")
def make_asm():
    return Compound(children=[make_housing(), make_bearing()])
"""
    proj = project_factory.create_project("f14_608", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    b = _find_part(scene, "b608")
    assert b["printable"] is False
    bmin, bmax = b["bbox"]["min"], b["bbox"]["max"]
    assert (bmax[0] - bmin[0]) == pytest.approx(22.0, abs=0.4)
    assert (bmax[1] - bmin[1]) == pytest.approx(22.0, abs=0.4)
    assert (bmax[2] - bmin[2]) == pytest.approx(7.0, abs=0.4)
    _run_inspect_ok(cli, proj, target="b608")
    _run_check_pass(cli, proj)


def test_f14_bearing_multiple_standard_sizes(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, hardware, part

@part(name="display_tray", material="PLA", printable=True)
def make_tray():
    return Box(80.0, 40.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@part(name="bearing_625", material="Steel", color="#CBD5E0", printable=False)
def make_625():
    return hardware.bearing("625").located(Location((-20.0, 0.0, 3.0)))

@part(name="bearing_6001", material="Steel", color="#CBD5E0", printable=False)
def make_6001():
    return hardware.bearing("6001").located(Location((20.0, 0.0, 3.0)))

@assembly(name="bearing_rack")
def make_asm():
    return Compound(children=[make_tray(), make_625(), make_6001()])
"""
    proj = project_factory.create_project("f14_multi", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    b625 = _find_part(scene, "bearing_625")
    b6001 = _find_part(scene, "bearing_6001")
    assert (b625["bbox"]["max"][0] - b625["bbox"]["min"][0]) == pytest.approx(16.0, abs=0.4)
    assert (b6001["bbox"]["max"][0] - b6001["bbox"]["min"][0]) == pytest.approx(28.0, abs=0.4)
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f14_bd_warehouse_socket_head_cap_screw_direct_import(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from bd_warehouse.fastener import SocketHeadCapScrew
from build123d import Align, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, part

@part(name="cb_block", material="PLA", printable=True)
def make_block():
    with BuildPart() as p:
        Box(24.0, 24.0, 16.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=2.2, height=18.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with Locations((0.0, 0.0, 11.8)):
            Cylinder(radius=3.9, height=5.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part

@part(name="bdw_m4_shcs", material="Steel", color="#A0AEC0", printable=False)
def make_screw():
    return SocketHeadCapScrew(
        size="M4-0.7",
        length=12.0,
        fastener_type="iso4762",
        simple=True,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((0.0, 0.0, 0.0)))

@assembly(name="bdw_screw_asm")
def make_asm():
    return Compound(children=[make_block(), make_screw()])
"""
    proj = project_factory.create_project("f14_bdw_shcs", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    s = _find_part(scene, "bdw_m4_shcs")
    assert s["printable"] is False
    assert s["volume_mm3"] > 0.0
    _run_check_pass(cli, proj)


def test_f14_bd_warehouse_hex_nut_and_washer_stack(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from bd_warehouse.fastener import HexNut, PlainWasher
from build123d import Align, Box, Compound, Location
from subcad import assembly, part, tol

@part(name="base_pad", material="PLA", printable=True)
def make_pad():
    return Box(30.0, 30.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@part(name="m4_washer", material="Steel", color="#A0AEC0", printable=False)
def make_washer():
    return PlainWasher(
        size="M4",
        fastener_type="iso7089",
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((0.0, 0.0, 4.0 + tol.slip)))

@part(name="m4_nut", material="Steel", color="#718096", printable=False)
def make_nut():
    return HexNut(
        size="M4-0.7",
        fastener_type="iso4032",
        simple=True,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((0.0, 0.0, 6.0)))

@assembly(name="nut_washer_stack")
def make_asm():
    return Compound(children=[make_pad(), make_washer(), make_nut()])
"""
    proj = project_factory.create_project("f14_nut_washer", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    assert _find_part(scene, "m4_washer")["printable"] is False
    assert _find_part(scene, "m4_nut")["printable"] is False
    _run_check_pass(cli, proj)


def test_f14_bd_warehouse_bearing_and_thread_passthrough(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from bd_warehouse.bearing import SingleRowDeepGrooveBallBearing
from bd_warehouse.thread import IsoThread
from build123d import Align, Box, Compound, Cylinder, Location
from subcad import assembly, part

@part(name="carrier_plate", material="PLA", printable=True)
def make_carrier():
    return Box(60.0, 30.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@part(name="skt_608", material="Steel", color="#CBD5E0", printable=False)
def make_bearing():
    return SingleRowDeepGrooveBallBearing(size="M8-22-7", bearing_type="SKT").located(
        Location((-15.0, 0.0, 6.5))
    )

@part(name="iso_thread_stud", material="Steel", color="#A0AEC0", printable=False)
def make_stud():
    thr = IsoThread(
        major_diameter=12.0,
        pitch=1.75,
        length=10.0,
        external=True,
        simple=False,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
    core = Cylinder(radius=thr.min_radius + 0.05, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return (core + thr).located(Location((15.0, 0.0, 3.0)))

@assembly(name="bdw_bearing_thread")
def make_asm():
    return Compound(children=[make_carrier(), make_bearing(), make_stud()])
"""
    proj = project_factory.create_project("f14_bdw_brg_thr", main_py=main_py)
    _, scene = _build_and_validate_scene(cli, proj)
    carrier = _find_part(scene, "carrier_plate")
    assert carrier["printable"] is True
    brg = _find_part(scene, "skt_608")
    assert brg["printable"] is False
    assert (brg["bbox"]["max"][0] - brg["bbox"]["min"][0]) == pytest.approx(22.0, abs=0.4)
    stud = _find_part(scene, "iso_thread_stud")
    assert stud["printable"] is False
    assert stud["bbox"]["min"][2] == pytest.approx(3.0, abs=0.2)
    assert stud["volume_mm3"] > 500.0
    _run_check_pass(cli, proj)


# ===========================================================================
# F15: External Asset Import (import_step, import_mesh) (5+ tests)
# ===========================================================================


def test_f15_import_step_valid_box_build_and_inspect(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from subcad import import_step, part

@part(name="step_box", material="PLA", printable=True)
def make_step():
    return import_step("assets/valid_box.step")
"""
    proj = project_factory.create_project(
        "f15_step",
        main_py=main_py,
        extra_files={"assets/valid_box.step": _asset_bytes(fixtures_dir, "valid_box.step")},
    )
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "step_box")
    assert p["volume_mm3"] == pytest.approx(3000.0, rel=0.02)
    assert p["bbox"]["min"] == pytest.approx([0.0, 0.0, 0.0], abs=0.2)
    assert p["bbox"]["max"] == pytest.approx([20.0, 15.0, 10.0], abs=0.2)
    insp = _run_inspect_ok(cli, proj)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["is_watertight"] is True
    assert ip["volume_mm3"] == pytest.approx(3000.0, rel=0.02)
    _run_check_pass(cli, proj)


def test_f15_import_mesh_stl_ascii_and_binary(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from build123d import Compound, Location
from subcad import assembly, import_mesh, part

@part(name="stl_ascii", material="PLA", printable=True)
def make_ascii():
    return import_mesh("assets/a.stl")

@part(name="stl_binary", material="PETG", printable=True)
def make_binary():
    return import_mesh("assets/b.stl").located(Location((20.0, 0.0, 0.0)))

@assembly(name="stl_asm")
def make_asm():
    return Compound(children=[make_ascii(), make_binary()])
"""
    proj = project_factory.create_project(
        "f15_stl",
        main_py=main_py,
        extra_files={
            "assets/a.stl": _asset_bytes(fixtures_dir, "valid_box_ascii.stl"),
            "assets/b.stl": _asset_bytes(fixtures_dir, "valid_box_binary.stl"),
        },
    )
    _, scene = _build_and_validate_scene(cli, proj)
    for name in ("stl_ascii", "stl_binary"):
        p = _find_part(scene, name)
        assert p["volume_mm3"] == pytest.approx(1000.0, rel=0.05)
        span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
        assert span == pytest.approx([10.0, 10.0, 10.0], abs=0.3)
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f15_import_mesh_3mf_valid_box(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from subcad import import_mesh, part

@part(name="threemf_box", material="PLA", printable=True)
def make_3mf():
    return import_mesh("assets/box.3mf")
"""
    proj = project_factory.create_project(
        "f15_3mf",
        main_py=main_py,
        extra_files={"assets/box.3mf": _asset_bytes(fixtures_dir, "valid_box.3mf")},
    )
    _, scene = _build_and_validate_scene(cli, proj)
    p = _find_part(scene, "threemf_box")
    assert p["volume_mm3"] == pytest.approx(1000.0, rel=0.05)
    span = [p["bbox"]["max"][i] - p["bbox"]["min"][i] for i in range(3)]
    assert span == pytest.approx([10.0, 10.0, 10.0], abs=0.3)
    _run_inspect_ok(cli, proj)
    _run_check_pass(cli, proj)


def test_f15_import_step_boolean_cut_and_reference_assembly(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, import_step, part

@part(name="motor_cradle", material="PLA", printable=True)
def make_cradle():
    outer = Box(28.0, 23.0, 12.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((-4.0, -4.0, 0.0)))
    pocket = Box(21.0, 16.0, 11.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((-0.5, -0.5, 2.0)))
    return outer - pocket

@part(name="ref_motor", material="Aluminum", color="#A0AEC0", printable=False)
def make_motor():
    return import_step("assets/motor.step").located(Location((0.0, 0.0, 2.5)))

@assembly(name="cradle_asm")
def make_asm():
    return Compound(children=[make_cradle(), make_motor()])
"""
    proj = project_factory.create_project(
        "f15_ref_asm",
        main_py=main_py,
        extra_files={"assets/motor.step": _asset_bytes(fixtures_dir, "valid_box.step")},
    )
    _, scene = _build_and_validate_scene(cli, proj)
    assert _find_part(scene, "motor_cradle")["printable"] is True
    assert _find_part(scene, "ref_motor")["printable"] is False
    _run_check_pass(cli, proj)


@pytest.mark.parametrize(
    ("asset_name", "expected_vol"),
    [
        ("valid_box.step", 3000.0),
        ("valid_box_binary.stl", 1000.0),
        ("valid_box.3mf", 1000.0),
    ],
)
def test_f15_inspect_direct_external_assets(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
    asset_name: str,
    expected_vol: float,
) -> None:
    rel_path = f"assets/{asset_name}"
    proj = project_factory.create_project(
        f"f15_inspect_{asset_name.replace('.', '_')}",
        extra_files={rel_path: _asset_bytes(fixtures_dir, asset_name)},
    )
    insp = _run_inspect_ok(cli, proj, target=rel_path)
    ip = _extract_inspect_parts(insp["data"])[0]
    assert ip["volume_mm3"] == pytest.approx(expected_vol, rel=0.05)
    assert ip["is_watertight"] is True
