"""Tier 2 boundary-value and negative E2E tests for Python SDK & FDM library (F01-F15).

Strictly opaque-box: executes ``subcad`` via ``SubcadCli`` against isolated
temporary projects created by ``ProjectFactory`` without ever importing
``subcad``, ``subcad_worker``, or ``build123d`` in the pytest process.

Anti-stub discipline: EVERY negative test calls ``assert_real_failure`` which
rejects ``NOT_IMPLEMENTED`` stubs and asserts specific error codes, source
locations, error messages, DFM issue kinds, or collision reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from harness import (
    EXIT_FAIL,
    EXIT_OK,
    EXIT_SANDBOX,
    EXIT_USAGE,
    CliResult,
    ProjectFactory,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    validate_scene_json,
)

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# Strict Anti-Stub Failure Assertion Helpers
# ---------------------------------------------------------------------------


def _stripped_error_text(err: dict[str, Any]) -> str:
    """Return error message + traceback with 4-space source/caret lines and File "..." frame headers stripped."""
    tb_lines = [
        ln
        for ln in (err.get("traceback") or "").splitlines()
        if not ln.startswith("    ") and not ln.lstrip().startswith('File "')
    ]
    return f"{err.get('message', '')}\n" + "\n".join(tb_lines)


def assert_real_failure(
    res: CliResult,
    expected_cmd: str,
    *,
    expected_exits: Sequence[int] = (EXIT_FAIL, EXIT_USAGE, EXIT_SANDBOX),
    expected_codes: Sequence[str] | None = None,
    msg_substrings: Sequence[str] = (),
) -> dict[str, Any]:
    """Assert a genuine CLI failure (never a NOT_IMPLEMENTED stub)."""
    assert_exit_code(res, expected_exits)
    env = assert_envelope(res, command=expected_cmd, ok=False)
    err = env["error"]
    assert err["code"] != "NOT_IMPLEMENTED", (
        f"Received unimplemented stub for {expected_cmd!r}: {err!r}"
    )
    raw_msg = (err.get("message") or "").lower()
    raw_tb = (err.get("traceback") or "").lower()
    combined = _stripped_error_text(err).lower()
    assert (
        "notimplementederror" not in combined
        and "notimplementederror" not in raw_msg
        and "notimplementederror" not in raw_tb
    ), f"Received NotImplementedError stub for {expected_cmd!r}: {err!r}"
    if expected_codes is not None:
        assert err["code"] in expected_codes, (
            f"Expected error.code in {expected_codes!r}, got {err['code']!r}: {err!r}"
        )
    if msg_substrings:
        assert any(sub.lower() in combined for sub in msg_substrings), (
            f"Expected one of {msg_substrings!r} in error {err!r}"
        )
    return env


def _build_ok(cli: SubcadCli, proj: Path, *, config: str | None = None) -> dict[str, Any]:
    args = ["build", "--json"]
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj)
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="build", ok=True)
    scene_path = proj / ".cad" / "build_cache" / "scene.json"
    return validate_scene_json(scene_path, check_meshes=True)


def _assert_check_defect(
    cli: SubcadCli,
    proj: Path,
    *,
    issue_kinds: Sequence[str] = (),
    msg_keywords: Sequence[str] = (),
    expect_collision: bool = False,
    expect_sweep_collision: bool = False,
    sweep_joints: bool = False,
    config: str | None = None,
) -> dict[str, Any]:
    """Run ``subcad check --json`` and assert a specific DFM or collision failure."""
    args = ["check", "--json"]
    if sweep_joints:
        args.append("--sweep-joints")
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj)
    env = assert_real_failure(res, "check", expected_exits=(EXIT_FAIL,))
    err = env["error"]
    combined_err = _stripped_error_text(err).lower()

    scene_path = proj / ".cad" / "build_cache" / "scene.json"
    scene: dict[str, Any] = {}
    if scene_path.is_file():
        scene = json.loads(scene_path.read_text(encoding="utf-8"))

    if expect_collision or expect_sweep_collision:
        collisions = scene.get("collisions", []) if isinstance(scene, dict) else []
        if expect_sweep_collision:
            has_sweep_scene = any(
                isinstance(c, dict) and c.get("is_sweep") is True for c in collisions
            )
            has_col_msg = any(
                k in combined_err for k in ("collis", "interfer", "overlap")
            )
            assert has_sweep_scene or has_col_msg, (
                f"Expected sweep collision report, got scene={collisions!r}, err={err!r}"
            )
        else:
            has_col_scene = len(collisions) > 0
            has_col_msg = any(
                k in combined_err for k in ("collis", "interfer", "overlap")
            )
            assert has_col_scene or has_col_msg, (
                f"Expected collision report, got scene={collisions!r}, err={err!r}"
            )

    if issue_kinds or msg_keywords:
        issues = (
            scene.get("dfm_summary", {}).get("issues", [])
            if isinstance(scene, dict)
            else []
        )
        found_kinds = {
            iss.get("kind") for iss in issues if isinstance(iss, dict)
        }
        kind_match = bool(issue_kinds and (found_kinds & set(issue_kinds)))
        msg_match = bool(msg_keywords and any(kw.lower() in combined_err for kw in msg_keywords))
        assert kind_match or msg_match, (
            f"Expected DFM kinds {issue_kinds!r} or keywords {msg_keywords!r}; "
            f"got scene_issues={issues!r}, err={err!r}"
        )

    return env


def _asset_bytes(fixtures_dir: Path, filename: str) -> bytes:
    path = (fixtures_dir / "assets" / filename).resolve()
    assert path.is_file(), f"Missing fixture asset: {path}"
    return path.read_bytes()


# ===========================================================================
# F01: build123d B-Rep Core Pass-Through Boundaries (5 tests)
# ===========================================================================


def test_f01_zero_dimension_primitive_fails_with_file_line(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part

@part(name="zero_box")
def make_zero():
    return Box(0.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f01_zero_dim", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    env = assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "standard_failure",
            "standard_",
            "brep",
            "positive dimension",
            "zero dimension",
            "must be positive",
            "> 0",
        ),
    )
    err = env["error"]
    assert err.get("file") is not None and err["file"].endswith("main.py")
    assert err.get("line") is not None and err["line"] >= 1
    assert err.get("traceback")


def test_f01_impossible_fillet_radius_occt_failure(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, fillet
from subcad import part

@part(name="bad_fillet")
def make_bad_fillet():
    b = Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return fillet(b.edges(), radius=6.0)
"""
    proj = project_factory.create_project("f01_bad_fillet", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    env = assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        expected_codes=("BUILD_ERROR", "WORKER_ERROR"),
        msg_substrings=("with radius", "fillet radius", "max_fillet"),
    )
    err = env["error"]
    assert err.get("file") is not None and "main.py" in err["file"]
    assert err.get("line") is not None and err["line"] >= 6


def test_f01_python_syntax_error_reports_exact_line(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = (
        "from build123d import Box\n"
        "from subcad import part\n"
        "\n"
        "def broken(:\n"
        "    return Box(10, 10, 10)\n"
    )
    proj = project_factory.create_project("f01_syntax", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    env = assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("syntaxerror", "invalid syntax"),
    )
    err = env["error"]
    assert err.get("file") is not None and "main.py" in err["file"]
    assert err.get("line") == 4


def test_f01_empty_main_py_no_parts_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.create_project("f01_empty_mod", main_py="X = 42\n")
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("no parts", "no @part", "no @assembly", "no build", "not define any", "no valid parts"),
    )


def test_f01_boolean_cut_consuming_entire_solid_empty_geometry(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import part

@part(name="vanished")
def make_vanished():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN)) - Box(
        20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
"""
    proj = project_factory.create_project("f01_empty_bool", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "no solid",
            "zero volume",
            "empty geometry",
            "empty shape",
            "empty solid",
            "empty compound",
            "null shape",
            "no geometry",
            "volume <= 0",
            "volume == 0",
        ),
    )


# ===========================================================================
# F02: @part Decorator Boundaries (5 tests)
# ===========================================================================


@pytest.mark.parametrize("bad_color", ["red", "#12345", "#GGGGGG"])
def test_f02_invalid_hex_color_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, bad_color: str
) -> None:
    main_py = f"""from build123d import Box
from subcad import part

@part(name="bad_color", color={bad_color!r})
def make_p():
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f02_bad_color", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("@part color", "color must", "hex color", "invalid color", "#rrggbb"),
    )


def test_f02_whitespace_part_name_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part

@part(name="   ")
def make_p():
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f02_ws_name", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("@part name", "part name", "non-empty"),
    )


@pytest.mark.parametrize(
    "bad_orient_expr",
    ['(0.0, float("nan"), 0.0)', "(0.0, 90.0)"],
)
def test_f02_invalid_print_orientation_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, bad_orient_expr: str
) -> None:
    main_py = f"""from build123d import Box
from subcad import part

@part(name="bad_orient", print_orientation={bad_orient_expr})
def make_p():
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f02_bad_orient", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("print_orientation",),
    )


def test_f02_part_returning_none_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import part

@part(name="none_part")
def make_none():
    return None
"""
    proj = project_factory.create_project("f02_none", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("returned None", "must not be None", "cannot return None", "must return a"),
    )


def test_f02_empty_material_string_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part

@part(name="empty_mat", material="  ")
def make_p():
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f02_empty_mat", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("@part material", "material must", "non-empty string", "empty material"),
    )


# ===========================================================================
# F03: @assembly Decorator Boundaries (5 tests)
# ===========================================================================


def test_f03_assembly_returning_none_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import assembly

@assembly(name="none_asm")
def make_asm():
    return None
"""
    proj = project_factory.create_project("f03_none", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("returned None", "must not be None", "cannot return None", "must return a"),
    )


def test_f03_assembly_empty_name_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box, Compound
from subcad import assembly

@assembly(name="")
def make_asm():
    return Compound(children=[Box(10.0, 10.0, 10.0)])
"""
    proj = project_factory.create_project("f03_empty_name", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("@assembly name", "assembly name", "non-empty"),
    )


def test_f03_assembly_empty_compound_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Compound
from subcad import assembly

@assembly(name="empty_asm")
def make_asm():
    return Compound(children=[])
"""
    proj = project_factory.create_project("f03_empty_cmp", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "empty compound",
            "empty assembly",
            "empty geometry",
            "empty children",
            "no solids",
            "no parts",
            "no geometry",
            "zero solids",
            "zero parts",
        ),
    )


def test_f03_assembly_child_runtime_error_reports_module_line(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    bad_child_py = (
        "def make_bad():\n"
        "    x = 1\n"
        "    raise RuntimeError('child boom')\n"
    )
    main_py = """from build123d import Compound
from subcad import assembly
from parts.bad_child import make_bad

@assembly(name="boom_asm")
def make_asm():
    return Compound(children=[make_bad()])
"""
    proj = project_factory.create_project(
        "f03_child_boom",
        main_py=main_py,
        extra_files={"parts/__init__.py": "", "parts/bad_child.py": bad_child_py},
    )
    res = cli.run(["build", "--json"], cwd=proj)
    env = assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("child boom",),
    )
    err = env["error"]
    raw_tb = f"{err.get('file') or ''}\n{err.get('message') or ''}\n{err.get('traceback') or ''}"
    assert "bad_child.py" in raw_tb


def test_f03_assembly_static_overlap_caught_by_check(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/static_collision", dest_name="f03_static_ovl")
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        expect_collision=True,
        msg_keywords=("collis", "interfer", "part_a", "part_b"),
    )


# ===========================================================================
# F04: @config Decorator Boundaries (5 tests)
# ===========================================================================


def test_f04_unknown_cli_config_name_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    res = cli.run(["build", "--config", "does_not_exist", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL, EXIT_USAGE),
        msg_substrings=(
            "does_not_exist",
            "unknown config",
            "config not found",
            "no such config",
            "missing config",
            "invalid config",
        ),
    )


def test_f04_config_empty_name_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import config

@config("   ")
def cfg_bad():
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f04_empty_name", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("@config name", "config name", "non-empty"),
    )


def test_f04_config_returning_none_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import config

@config("broken")
def cfg_broken():
    return None
"""
    proj = project_factory.create_project("f04_none_cfg", main_py=main_py)
    res = cli.run(["build", "--config", "broken", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("returned None", "must not be None", "cannot return None", "must return a"),
    )


def test_f04_cad_toml_nonexistent_default_config_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import config, part

@part(name="box")
def make_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@config("open")
def cfg_open():
    return make_box()
"""
    proj = project_factory.create_project(
        "f04_missing_default",
        cad_toml={"default_config": "missing_cfg"},
        main_py=main_py,
    )
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL, EXIT_USAGE),
        msg_substrings=(
            "missing_cfg",
            "default_config",
            "unknown config",
            "config not found",
            "no such config",
            "missing config",
        ),
    )


def test_f04_config_specific_out_of_range_joint_error(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Locations, RevoluteJoint, RigidJoint
from subcad import config, part

@part(name="base")
def make_base():
    with BuildPart() as p:
        Box(30.0, 30.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("hinge", axis=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 90.0))
    return p.part

@part(name="arm")
def make_arm():
    with BuildPart() as p:
        with Locations((8.0, 0.0, 8.0)):
            Box(16.0, 6.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("hinge", joint_location=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)).location)
    return p.part

def _asm(angle: float):
    b = make_base()
    a = make_arm()
    b.joints["hinge"].connect_to(a.joints["hinge"], angle=angle)
    return Compound(children=[b, a])

@config("valid")
def cfg_valid():
    return _asm(10.0)

@config("overrotated")
def cfg_over():
    return _asm(135.0)
"""
    proj = project_factory.create_project("f04_joint_oor", main_py=main_py)
    _build_ok(cli, proj, config="valid")
    res = cli.run(["build", "--config", "overrotated", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("in range", "outside range", "out of range", "angular_range", "135.0", "angle ("),
    )


# ===========================================================================
# F05: Semantic Tagging Boundaries (5 tests)
# ===========================================================================


def test_f05_empty_tag_name_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, tag_face

@part(name="p")
def make_p():
    b = Box(10.0, 10.0, 10.0)
    tag_face(b.faces()[0], "")
    return b
"""
    proj = project_factory.create_project("f05_empty_tag", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("tag name", "non-empty"),
    )


def test_f05_empty_selector_iterable_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, tag_face

@part(name="p")
def make_p():
    b = Box(10.0, 10.0, 10.0)
    tag_face([], "empty_sel")
    return b
"""
    proj = project_factory.create_project("f05_empty_sel", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("empty selection", "empty selector", "no faces"),
    )


def test_f05_tag_face_wrong_shape_type_edge_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, tag_face

@part(name="p")
def make_p():
    b = Box(10.0, 10.0, 10.0)
    tag_face(b.edges()[0], "wrong_kind")
    return b
"""
    proj = project_factory.create_project("f05_wrong_face", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("expected face", "got edge"),
    )


def test_f05_tag_edge_wrong_shape_type_face_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, tag_edge

@part(name="p")
def make_p():
    b = Box(10.0, 10.0, 10.0)
    tag_edge(b.faces()[0], "wrong_kind")
    return b
"""
    proj = project_factory.create_project("f05_wrong_edge", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("expected edge", "got face"),
    )


def test_f05_interface_invalid_object_none_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import interface, part

@part(name="p")
def make_p():
    interface("bad_iface", None)
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f05_bad_iface", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("plane, location, axis, or face", "interface requires", "expected plane"),
    )


# ===========================================================================
# F06: Kinematic Joint Boundaries (5 tests)
# ===========================================================================


def test_f06_joint_sweep_detects_mid_stroke_collision(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/joint_sweep_collision", dest_name="f06_sweep_ovl")
    _build_ok(cli, proj)
    static_res = cli.run(["check", "--json"], cwd=proj)
    assert_exit_code(static_res, EXIT_OK)
    assert_envelope(static_res, command="check", ok=True)

    _assert_check_defect(
        cli,
        proj,
        sweep_joints=True,
        expect_sweep_collision=True,
        msg_keywords=("sweep collis", "collis", "interfer", "base_block", "'arm'"),
    )


def test_f06_inverted_revolute_range_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, RevoluteJoint, RigidJoint
from subcad import assembly, part

@part(name="a")
def make_a():
    with BuildPart() as p:
        Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("bad", axis=Axis((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)), angular_range=(100.0, 10.0))
    return p.part

@part(name="b")
def make_b():
    with BuildPart() as p:
        Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("bad", joint_location=Axis((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)).location)
    return p.part

@assembly(name="inv_rev")
def make_asm():
    pa, pb = make_a(), make_b()
    pa.joints["bad"].connect_to(pb.joints["bad"], angle=20.0)
    return Compound(children=[pa, pb])
"""
    proj = project_factory.create_project("f06_inv_rev", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("in range", "outside range", "lower bound", "upper bound", "angular_range"),
    )


def test_f06_linear_joint_position_out_of_range_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, LinearJoint, Location, RigidJoint
from subcad import assembly, part

@part(name="a")
def make_a():
    with BuildPart() as p:
        Box(20.0, 10.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        LinearJoint("bad_lin", axis=Axis((0.0, 0.0, 6.0), (1.0, 0.0, 0.0)), linear_range=(0.0, 10.0))
    return p.part

@part(name="b")
def make_b():
    with BuildPart() as p:
        Box(10.0, 10.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("bad_lin", joint_location=Location((0.0, 0.0, 6.0)))
    return p.part

@assembly(name="oor_lin")
def make_asm():
    pa, pb = make_a(), make_b()
    pa.joints["bad_lin"].connect_to(pb.joints["bad_lin"], position=25.0)
    return Compound(children=[pa, pb])
"""
    proj = project_factory.create_project("f06_oor_lin", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("outside range", "in range", "out of range", "25.0"),
    )


def test_f06_self_joint_on_same_part_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Axis, Box, BuildPart, Location, RevoluteJoint, RigidJoint
from subcad import part

@part(name="self_j")
def make_self():
    with BuildPart() as p:
        Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("a", axis=Axis.Z, angular_range=(0.0, 90.0))
        RigidJoint("b", joint_location=Location())
    p.part.joints["a"].connect_to(p.part.joints["b"], angle=10.0)
    return p.part
"""
    proj = project_factory.create_project("f06_self_joint", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("self-joint", "same part", "self joint"),
    )


def test_f06_zero_sweep_steps_cli_usage_error(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_ok(cli, proj)
    res = cli.run(
        ["check", "--sweep-joints", "--sweep-steps", "0", "--json"], cwd=proj
    )
    assert_real_failure(
        res,
        "check",
        expected_exits=(EXIT_FAIL, EXIT_USAGE),
        msg_substrings=("sweep-steps", ">= 1", "at least 1", "must be positive"),
    )


# ===========================================================================
# F07: Profile Injection Boundaries (5 tests)
# ===========================================================================


def test_f07_unknown_default_material_in_cad_toml_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box
from subcad import part, tol

@part(name="p")
def make_p():
    _ = tol.slip
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    proj = project_factory.create_project(
        "f07_unk_mat",
        cad_toml={"default_material": "UNOBTANIUM"},
        main_py=main_py,
    )
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL, EXIT_USAGE),
        msg_substrings=("UNOBTANIUM", "unknown material", "material profile"),
    )


def test_f07_tol_for_material_unknown_fails(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, tol

@part(name="p")
def make_p():
    _ = tol.for_material("GLASS_XY")
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f07_unk_lookup", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("GLASS_XY", "unknown material"),
    )


def test_f07_readonly_proxy_and_tol_mutation_blocked(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Box
from subcad import part, printer

@part(name="p")
def make_p():
    printer.nozzle = 1.0
    return Box(10.0, 10.0, 10.0)
"""
    proj = project_factory.create_project("f07_readonly", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    env = assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "no setter",
            "read-only",
            "immutable",
            "frozen",
            "cannot assign",
            "can't set",
            "cannot set",
        ),
    )
    err = env["error"]
    combined = _stripped_error_text(err).lower()
    assert "nozzle" in combined or "printerproxy" in combined, (
        f"Expected PrinterProxy/nozzle read-only context in error {err!r}"
    )


def test_f07_invalid_zero_or_negative_printer_config_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.create_project(
        "f07_neg_cfg",
        cad_toml={"nozzle": -0.4, "min_wall": 0.0},
    )
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL, EXIT_USAGE),
        expected_codes=("CONFIG_ERROR", "CLI_USAGE_ERROR"),
        msg_substrings=("nozzle", "min_wall", "must be positive", "> 0"),
    )


def test_f07_narrow_wall_below_printer_min_wall_flagged_by_check(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/thin_wall", dest_name="f07_narrow_proj")
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall"),
    )


# ===========================================================================
# F08: Heat-Set Insert Boundaries (5 tests)
# ===========================================================================


@pytest.mark.parametrize("bad_size", ["M1", "M12"])
def test_f08_unsupported_insert_size_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, bad_size: str
) -> None:
    main_py = f"""from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import fdm, part

@part(name="bad_insert")
def make_p():
    with BuildPart() as p:
        Box(24.0, 24.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 12.0)):
            fdm.heat_set_insert({bad_size!r}, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project(f"f08_bad_{bad_size}", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("M2", "M5", "insert size", "unsupported insert", "unsupported size"),
    )


def test_f08_empty_or_nonstring_insert_size_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="empty_insert")
def make_p():
    return fdm.heat_set_insert("")
"""
    proj = project_factory.create_project("f08_empty_sz", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("insert size", "unsupported insert", "unsupported size", "non-empty", "M2", "M5"),
    )


def test_f08_insert_boss_narrow_wall_below_min_wall_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import fdm, part

@part(name="thin_boss", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        # 4.6 mm wide block with M3 insert (~4.0 mm bore) leaves ~0.3 mm radial walls (< 0.8 mm)
        Box(4.6, 20.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 12.0)):
            fdm.heat_set_insert("M3", mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f08_narrow_boss", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


def test_f08_insert_nonpositive_depth_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="bad_depth")
def make_p():
    return fdm.heat_set_insert("M3", depth=0.0)
"""
    proj = project_factory.create_project("f08_zero_depth", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("depth must", "positive depth", "invalid depth", "depth > 0", "must be positive", "> 0"),
    )


def test_f08_insert_pocket_punches_thin_floor_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import fdm, part

@part(name="thin_floor_insert", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        # 5.3 mm plate with 5.0 mm insert pocket leaves 0.3 mm floor (< 0.8 mm min_wall)
        Box(24.0, 24.0, 5.3, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 5.3)):
            fdm.heat_set_insert("M3", depth=5.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f08_thin_floor", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


# ===========================================================================
# F09: ISO/DIN Metric Fastener & Hole Boundaries (5 tests)
# ===========================================================================


def test_f09_unsupported_metric_fastener_size_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import hardware, part

@part(name="bad_screw", printable=False)
def make_p():
    return hardware.screw("M99", length=10.0)
"""
    proj = project_factory.create_project("f09_m99", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("fastener size", "screw size", "unsupported size", "unsupported fastener"),
    )


def test_f09_non_printable_screw_colliding_with_undrilled_wall_caught(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, hardware, part

@part(name="undrilled_block", material="PLA", printable=True)
def make_block():
    return Box(20.0, 20.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

@part(name="embedded_m3", material="Steel", printable=False)
def make_screw():
    return hardware.screw("M3", length=10.0).located(Location((0.0, 0.0, 1.0)))

@assembly(name="screw_clash")
def make_asm():
    return Compound(children=[make_block(), make_screw()])
"""
    proj = project_factory.create_project("f09_clash", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        expect_collision=True,
        msg_keywords=("collis", "interfer", "embedded_m3", "undrilled_block"),
    )


def test_f09_counterbore_zero_or_negative_depth_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import hardware, part

@part(name="bad_cb")
def make_p():
    return hardware.counterbore_hole("M3", depth=-2.0)
"""
    proj = project_factory.create_project("f09_neg_cb", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("depth must", "positive depth", "invalid depth", "depth > 0", "must be positive", "> 0"),
    )


def test_f09_counterbore_leaving_sub_min_wall_floor_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations, Mode
from subcad import hardware, part

@part(name="thin_cb_plate", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        # 6.0 mm plate with 5.6 mm blind counterbore leaves 0.4 mm floor (< 0.8 mm min_wall)
        Box(24.0, 24.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 6.0)):
            hardware.counterbore_hole("M3", depth=5.6, through=False, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f09_thin_cb", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


def test_f09_negative_screw_length_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import hardware, part

@part(name="neg_screw", printable=False)
def make_p():
    return hardware.screw("M3", length=-5.0)
"""
    proj = project_factory.create_project("f09_neg_len", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("length must", "positive length", "invalid length", "length > 0", "must be positive", "> 0"),
    )


# ===========================================================================
# F10: Teardrop Horizontal Hole Boundaries (5 tests)
# ===========================================================================


def test_f10_plain_round_horizontal_hole_baseline_fails_overhang_unlike_teardrop(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Cylinder, Location, Locations, Mode
from subcad import part

@part(name="round_horiz_hole", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        Box(24.0, 24.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Large 12 mm diameter horizontal cylinder creates >45 deg upper overhang (> 5 mm bridge span)
        with Locations(Location((0.0, 0.0, 12.0), (90.0, 0.0, 0.0))):
            Cylinder(radius=6.0, height=26.0, align=(Align.CENTER, Align.CENTER, Align.CENTER), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_round_fail", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("overhang",),
        msg_keywords=("overhang", "45 deg", "45°", "> 45"),
    )


def test_f10_teardrop_zero_or_negative_radius_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="zero_td")
def make_p():
    return fdm.teardrop_hole(radius=0.0, depth=10.0)
"""
    proj = project_factory.create_project("f10_zero_r", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("radius must", "positive radius", "invalid radius", "radius > 0", "must be positive", "> 0"),
    )


def test_f10_teardrop_zero_or_negative_depth_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="neg_td")
def make_p():
    return fdm.teardrop_hole(radius=3.0, depth=-1.0)
"""
    proj = project_factory.create_project("f10_neg_d", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("depth must", "positive depth", "invalid depth", "depth > 0", "must be positive", "> 0"),
    )


def test_f10_teardrop_peak_near_top_face_causes_thin_wall(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part

@part(name="thin_td_roof", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        # Teardrop r=4 at z=6 has peak around z=11.66, leaving ~0.34 mm skin below z=12 (< 0.8 mm)
        Box(20.0, 20.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 6.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=4.0, depth=22.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f10_thin_roof", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


def test_f10_teardrop_steep_gt45_fixture_dfm_failure(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/overhang_gt45", dest_name="f10_steep_gt45")
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("overhang",),
        msg_keywords=("overhang", "45 deg", "45°", "> 45"),
    )


# ===========================================================================
# F11: FDM / Trapezoidal Thread Boundaries (5 tests)
# ===========================================================================


def test_f11_thread_zero_or_negative_pitch_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="bad_pitch")
def make_p():
    return fdm.trapezoidal_thread(diameter=12.0, pitch=0.0, length=10.0)
"""
    proj = project_factory.create_project("f11_zero_pitch", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("pitch must", "positive pitch", "invalid pitch", "pitch > 0", "must be positive", "> 0"),
    )


def test_f11_thread_pitch_exceeds_diameter_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="bad_geom")
def make_p():
    return fdm.trapezoidal_thread(diameter=4.0, pitch=5.0, length=10.0)
"""
    proj = project_factory.create_project("f11_pitch_gt_d", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "pitch must",
            "exceed diameter",
            "exceeds diameter",
            "smaller than diameter",
            "less than diameter",
            "pitch >= diameter",
            "pitch < diameter",
            "pitch too large",
        ),
    )


def test_f11_thread_zero_length_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="zero_len")
def make_p():
    return fdm.thread(diameter=12.0, pitch=2.0, length=0.0)
"""
    proj = project_factory.create_project("f11_zero_len", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("length must", "positive length", "invalid length", "length > 0", "must be positive", "> 0"),
    )


def test_f11_mating_threads_zero_or_negative_clearance_collision(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Locations, Mode
from subcad import assembly, fdm, part

@part(name="male_thread", material="PLA", printable=True)
def make_male():
    with BuildPart() as p:
        Cylinder(radius=10.0, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=10.0, external=True)
    return p.part

@part(name="female_tight_clash", material="PLA", printable=True)
def make_female():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 4.0)):
            Cylinder(radius=14.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.0, length=8.0, external=False, clearance=-0.25, mode=Mode.SUBTRACT)
    return p.part

@assembly(name="thread_clash")
def make_asm():
    return Compound(children=[make_male(), make_female()])
"""
    proj = project_factory.create_project("f11_clash", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    if res.exit_code != EXIT_OK:
        assert_real_failure(
            res,
            "build",
            expected_exits=(EXIT_FAIL,),
            msg_substrings=("clearance must", "invalid clearance", "clearance >", "clearance >=", "must be positive", "> 0", "non-negative"),
        )
    else:
        assert_envelope(res, command="build", ok=True)
        _assert_check_defect(
            cli,
            proj,
            expect_collision=True,
            msg_keywords=("collis", "interfer", "male_thread", "female_tight_clash"),
        )


def test_f11_thin_threaded_wall_below_min_wall_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Mode
from subcad import fdm, part

@part(name="paper_nut", material="PLA", printable=True)
def make_nut():
    with BuildPart() as p:
        # Outer radius 6.4 mm with 12 mm internal thread leaves ~0.4 mm wall (< 0.8 mm min_wall)
        Cylinder(radius=6.4, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fdm.thread(diameter=12.0, pitch=2.0, length=10.0, external=False, clearance=0.2, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f11_thin_nut", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


# ===========================================================================
# F12: Snap-Fit & Cantilever Clip Boundaries (5 tests)
# ===========================================================================


def test_f12_snap_fit_beam_thinner_than_min_wall_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import fdm, part

@part(name="thin_clip", material="PLA", printable=True)
def make_clip():
    with BuildPart() as p:
        Box(20.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length=12.0, width=6.0, thickness=0.4, undercut=0.8)
    return p.part
"""
    proj = project_factory.create_project("f12_thin_clip", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


def test_f12_snap_fit_negative_beam_length_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="neg_clip")
def make_p():
    return fdm.snap_fit(length=-5.0, width=6.0, thickness=1.4, undercut=0.8)
"""
    proj = project_factory.create_project("f12_neg_len", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("length must", "positive length", "invalid length", "length > 0", "must be positive", "> 0"),
    )


def test_f12_snap_fit_90deg_horizontal_hook_fails_overhang(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import part

@part(name="bad_hook_90", material="PLA", printable=True)
def make_hook():
    with BuildPart() as p:
        Box(20.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            Box(6.0, 2.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Unchamfered 90 deg horizontal shelf (7 mm > 5 mm bridge limit)
        with Locations((0.0, 3.5, 13.0)):
            Box(6.0, 7.0, 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
"""
    proj = project_factory.create_project("f12_steep_hook", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("overhang",),
        msg_keywords=("overhang", "45 deg", "45°", "> 45"),
    )


def test_f12_snap_fit_hook_interfering_with_catch_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, fdm, part

@part(name="clip_a", material="PLA", printable=True)
def make_clip():
    with BuildPart() as p:
        Box(20.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length=12.0, width=6.0, thickness=1.4, undercut=1.0)
    return p.part

@part(name="interfering_catch", material="PLA", printable=True)
def make_catch():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 10.0)):
            Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part

@assembly(name="snap_clash")
def make_asm():
    return Compound(children=[make_clip(), make_catch()])
"""
    proj = project_factory.create_project("f12_clash", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        expect_collision=True,
        msg_keywords=("collis", "interfer", "clip_a", "interfering_catch"),
    )


def test_f12_unanchored_disconnected_clip_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/floating_region", dest_name="f12_unanchored")
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("floating_region",),
        msg_keywords=("floating_region", "floating", "no support", "unsupported region"),
    )


# ===========================================================================
# F13: Print-in-Place Hinge Boundaries (5 tests)
# ===========================================================================


def test_f13_hinge_zero_or_negative_clearance_fuses_or_collides(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="fused_hinge", material="PLA", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, clearance=-0.1)
"""
    proj = project_factory.create_project("f13_neg_clear", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    if res.exit_code != EXIT_OK:
        assert_real_failure(
            res,
            "build",
            expected_exits=(EXIT_FAIL,),
            msg_substrings=("clearance must", "invalid clearance", "clearance >", "clearance >=", "must be positive", "> 0", "non-negative"),
        )
    else:
        assert_envelope(res, command="build", ok=True)
        _assert_check_defect(
            cli,
            proj,
            expect_collision=True,
            issue_kinds=("clearance",),
            msg_keywords=("collis", "interfer", "hinge clearance", "insufficient clearance"),
        )


def test_f13_hinge_negative_pin_diameter_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="neg_pin")
def make_p():
    return fdm.print_in_place_hinge(length=30.0, pin_diameter=-2.0, knuckles=3)
"""
    proj = project_factory.create_project("f13_neg_pin", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("diameter must", "positive diameter", "invalid diameter", "must be positive", "> 0"),
    )


def test_f13_hinge_length_too_short_for_knuckles_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import fdm, part

@part(name="short_hinge")
def make_p():
    return fdm.print_in_place_hinge(length=2.0, pin_diameter=4.0, knuckles=7)
"""
    proj = project_factory.create_project("f13_short_len", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("length must", "too short", "insufficient length", "knuckle count", "knuckle width", "knuckle length"),
    )


def test_f13_hinge_thin_knuckle_barrel_wall_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, Box, BuildPart, Cylinder, Location, Locations, Mode
from subcad import part

@part(name="thin_knuckle", material="PLA", printable=True)
def make_p():
    with BuildPart() as p:
        Box(24.0, 12.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Barrel with outer radius 3.4 mm and inner bore 3.0 mm -> 0.4 mm wall (< 0.8 mm min_wall)
        with Locations(Location((0.0, 6.0, 4.0), (0.0, 90.0, 0.0))):
            Cylinder(radius=3.4, height=16.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
            Cylinder(radius=3.0, height=18.0, align=(Align.CENTER, Align.CENTER, Align.CENTER), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f13_thin_barrel", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


@pytest.mark.parametrize(
    ("fixture_name", "dest_name", "expected_kind", "keywords"),
    [
        ("dfm_bad/insufficient_bed_contact", "f13_bad_base", "bed_contact", ("bed_contact", "bed contact", "adhesion", "bed area")),
        ("dfm_bad/build_volume_overflow", "f13_bad_size", "build_volume", ("build_volume", "build volume", "bed size", "exceeds bed", "overflow")),
    ],
)
def test_f13_hinge_exceeding_bed_or_insufficient_bed_contact_flagged(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixture_name: str,
    dest_name: str,
    expected_kind: str,
    keywords: tuple[str, ...],
) -> None:
    proj = project_factory.copy_fixture(fixture_name, dest_name=dest_name)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=(expected_kind,),
        msg_keywords=keywords,
    )


# ===========================================================================
# F14: Bearings & bd_warehouse Integration Boundaries (5 tests)
# ===========================================================================


def test_f14_unknown_bearing_designation_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import hardware, part

@part(name="bad_bearing", printable=False)
def make_p():
    return hardware.bearing("99999_UNKNOWN")
"""
    proj = project_factory.create_project("f14_unk_brg", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("unknown bearing", "unsupported bearing", "bearing designation"),
    )


def test_f14_bearing_undersized_pocket_collision_caught(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, hardware, part

@part(name="undersized_housing", material="PLA", printable=True)
def make_housing():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Undersized pocket r=10.2 mm for 608 bearing (OD 22 mm -> r=11.0 mm)
        with Locations((0.0, 0.0, 2.0)):
            Cylinder(radius=10.2, height=7.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part

@part(name="ref_608", material="Steel", printable=False)
def make_bearing():
    return hardware.bearing("608").located(Location((0.0, 0.0, 2.0)))

@assembly(name="bearing_clash")
def make_asm():
    return Compound(children=[make_housing(), make_bearing()])
"""
    proj = project_factory.create_project("f14_clash", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        expect_collision=True,
        msg_keywords=("collis", "interfer", "ref_608", "undersized_housing"),
    )


def test_f14_bd_warehouse_invalid_fastener_size_rejected(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from bd_warehouse.fastener import SocketHeadCapScrew
from subcad import part

@part(name="bad_bdw_screw", printable=False)
def make_p():
    return SocketHeadCapScrew(size="M999-1.0", length=10.0, fastener_type="iso4762")
"""
    proj = project_factory.create_project("f14_bad_bdw", main_py=main_py)
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=("must be one of", "fastener size"),
    )


def test_f14_bearing_housing_wall_too_thin_flagged(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from build123d import Align, BuildPart, Cylinder, Locations, Mode
from subcad import part

@part(name="thin_bearing_cup", material="PLA", printable=True)
def make_cup():
    with BuildPart() as p:
        # Outer r=11.5 mm, inner pocket r=11.1 mm -> 0.4 mm radial wall (< 0.8 mm min_wall)
        Cylinder(radius=11.5, height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Cylinder(radius=11.1, height=7.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("f14_thin_cup", main_py=main_py)
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("thin_wall",),
        msg_keywords=("thin_wall", "thin wall", "min_wall", "wall thickness"),
    )


def test_f14_printable_oversized_bearing_exceeds_bed_volume(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    main_py = """from subcad import hardware, part

@part(name="printable_608", material="PLA", printable=True)
def make_p():
    return hardware.bearing("608")
"""
    proj = project_factory.create_project(
        "f14_oversized",
        cad_toml={"bed": (20.0, 20.0, 20.0)},
        main_py=main_py,
    )
    _build_ok(cli, proj)
    _assert_check_defect(
        cli,
        proj,
        issue_kinds=("build_volume",),
        msg_keywords=("build_volume", "build volume", "bed size", "exceeds bed", "overflow"),
    )


# ===========================================================================
# F15: External Asset Import Boundaries (5+ tests)
# ===========================================================================


def test_f15_corrupt_step_rejected_on_build_and_inspect(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from subcad import import_step, part

@part(name="bad_step")
def make_p():
    return import_step("assets/corrupt.step")
"""
    proj = project_factory.create_project(
        "f15_corrupt_step",
        main_py=main_py,
        extra_files={"assets/corrupt.step": _asset_bytes(fixtures_dir, "corrupt.step")},
    )
    res_build = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res_build,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt step",
            "invalid step",
            "failed to import step",
            "failed to load",
            "failed to parse step",
            "imported geometry is empty",
            "empty step",
            "no shapes",
            "step parse",
        ),
    )
    res_insp = cli.run(["inspect", "assets/corrupt.step", "--json"], cwd=proj)
    assert_real_failure(
        res_insp,
        "inspect",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt step",
            "invalid step",
            "failed to import step",
            "failed to load",
            "failed to parse step",
            "imported geometry is empty",
            "empty step",
            "no shapes",
            "step parse",
        ),
    )


def test_f15_corrupt_stl_rejected_on_build_and_inspect(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path
) -> None:
    main_py = """from subcad import import_mesh, part

@part(name="bad_stl")
def make_p():
    return import_mesh("assets/corrupt.stl")
"""
    proj = project_factory.create_project(
        "f15_corrupt_stl",
        main_py=main_py,
        extra_files={"assets/corrupt.stl": _asset_bytes(fixtures_dir, "corrupt.stl")},
    )
    res_build = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res_build,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt stl",
            "invalid stl",
            "failed to load",
            "failed to import mesh",
            "empty scene",
            "empty mesh",
            "empty stl",
            "empty geometry",
            "stl parse",
        ),
    )
    res_insp = cli.run(["inspect", "assets/corrupt.stl", "--json"], cwd=proj)
    assert_real_failure(
        res_insp,
        "inspect",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt stl",
            "invalid stl",
            "failed to load",
            "failed to import mesh",
            "empty scene",
            "empty mesh",
            "empty stl",
            "empty geometry",
            "stl parse",
        ),
    )


@pytest.mark.parametrize("bad_3mf", ["corrupt.3mf", "corrupt_schema.3mf"])
def test_f15_corrupt_and_bad_schema_3mf_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path, bad_3mf: str
) -> None:
    main_py = f"""from subcad import import_mesh, part

@part(name="bad_3mf")
def make_p():
    return import_mesh("assets/{bad_3mf}")
"""
    proj = project_factory.create_project(
        f"f15_{bad_3mf.replace('.', '_')}",
        main_py=main_py,
        extra_files={f"assets/{bad_3mf}": _asset_bytes(fixtures_dir, bad_3mf)},
    )
    res_build = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res_build,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt 3mf",
            "invalid 3mf",
            "invalid zip",
            "invalid xml",
            "failed to import 3mf",
            "could not read zip",
            "content types",
            "relationship",
            "relatioship",
            "empty 3mf",
            "empty mesh",
            "empty scene",
            "missing 3dmodel",
            "3d/3dmodel.model",
            "3mf schema",
        ),
    )
    res_insp = cli.run(["inspect", f"assets/{bad_3mf}", "--json"], cwd=proj)
    assert_real_failure(
        res_insp,
        "inspect",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=(
            "corrupt 3mf",
            "invalid 3mf",
            "invalid zip",
            "invalid xml",
            "failed to import 3mf",
            "could not read zip",
            "content types",
            "relationship",
            "relatioship",
            "empty 3mf",
            "empty mesh",
            "empty scene",
            "missing 3dmodel",
            "3d/3dmodel.model",
            "3mf schema",
        ),
    )


@pytest.mark.parametrize(
    ("call_expr", "msg_kw"),
    [
        ('import_step("assets/missing.step")', ("asset file not found", "not found")),
        ('import_mesh("assets/bad.txt")', ("unsupported mesh", "unsupported extension", "unsupported format")),
    ],
)
def test_f15_missing_asset_and_unsupported_extension_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, call_expr: str, msg_kw: tuple[str, ...]
) -> None:
    main_py = f"""from subcad import import_mesh, import_step, part

@part(name="bad_asset")
def make_p():
    return {call_expr}
"""
    proj = project_factory.create_project(
        "f15_missing_or_ext",
        main_py=main_py,
        extra_files={"assets/bad.txt": "not a 3d mesh"},
    )
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL,),
        msg_substrings=msg_kw,
    )


@pytest.mark.sandbox
def test_f15_path_traversal_outside_project_blocked(
    cli: SubcadCli, project_factory: ProjectFactory, fixtures_dir: Path, tmp_path: Path
) -> None:
    outside_step = (tmp_path / "outside_secret.step").resolve()
    outside_step.write_bytes(_asset_bytes(fixtures_dir, "valid_box.step"))

    main_py = """from subcad import import_step, part

@part(name="escaped_step")
def make_p():
    return import_step("../outside_secret.step")
"""
    proj = project_factory.create_project("f15_escape", main_py=main_py)
    assert outside_step.is_file()
    res = cli.run(["build", "--json"], cwd=proj)
    assert_real_failure(
        res,
        "build",
        expected_exits=(EXIT_FAIL, EXIT_SANDBOX),
        msg_substrings=(
            "sandbox violation",
            "permission denied",
            "operation not permitted",
            "outside project",
            "outside the project",
            "path traversal",
            "escapes project",
            "asset file not found",
            "not found",
        ),
    )
