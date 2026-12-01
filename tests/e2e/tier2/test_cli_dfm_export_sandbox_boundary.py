"""Tier 2 (boundary-value & negative) opaque-box E2E tests for subcad.

Covers boundary/error/security contracts across all 13 assigned features:
F16, F17, F19, F20, F21, F22, F23, F25, F26, F30, F31, F32, F33.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any, Sequence

import pytest

from harness.cli import (
    EXIT_FAIL,
    EXIT_OK,
    EXIT_SANDBOX,
    EXIT_USAGE,
    CliResult,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
)
from harness.project_gen import ProjectFactory, generate_cad_toml
from harness.validators import validate_scene_json, validate_scmb_mesh

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# Shared Opaque-Box Helpers
# ---------------------------------------------------------------------------


def _assert_failed_envelope(
    res: CliResult,
    *,
    command: str | None = None,
    expected_codes: Sequence[str] | None = None,
) -> dict[str, Any]:
    env = assert_envelope(res, command=command, ok=False)
    err = env["error"]
    assert err["code"] != "NOT_IMPLEMENTED", (
        f"Command {command or env['command']!r} returned stub NOT_IMPLEMENTED: {err!r}"
    )
    assert "not implemented" not in err["message"].lower(), (
        f"Command {command or env['command']!r} returned unimplemented message: {err!r}"
    )
    if expected_codes is not None:
        assert err["code"] in expected_codes, (
            f"Expected error.code in {tuple(expected_codes)!r}, got {err['code']!r}: {err!r}"
        )
    return env


def _build_ok(
    cli: SubcadCli,
    proj: Path,
    *,
    config: str | None = None,
    env: dict[str, str | None] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    args = ["build", "--dir", str(proj), "--json"]
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj, env=env, timeout=timeout)
    assert_exit_code(res, EXIT_OK)
    return assert_envelope(res, command="build", ok=True)


def _snapshot_dirs(proj: Path) -> list[Path]:
    snap_root = proj / ".cad" / "snapshots"
    if not snap_root.is_dir():
        return []
    return sorted(p for p in snap_root.iterdir() if p.is_dir())


def _find_uv_bin() -> Path:
    which_uv = shutil.which("uv")
    if which_uv:
        p = Path(which_uv).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    for cand in (
        Path.home() / "Library" / "Application Support" / "subcad" / "bin" / "uv",
        Path.home() / ".local" / "share" / "subcad" / "bin" / "uv",
        Path.home() / ".local" / "bin" / "uv",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise AssertionError("No executable `uv` binary found on host for F32 provisioning test")


def _assert_check_failed_with_kind(
    res: CliResult,
    *,
    expected_kinds: str | Sequence[str] | None = None,
    expected_kind: str | Sequence[str] | None = None,
    keywords: tuple[str, ...],
    part_name: str | None = None,
) -> None:
    raw_kinds = expected_kinds if expected_kinds is not None else expected_kind
    if raw_kinds is None:
        raise TypeError("_assert_check_failed_with_kind requires expected_kinds (or expected_kind)")
    kinds: tuple[str, ...] = (
        (raw_kinds,) if isinstance(raw_kinds, str) else tuple(raw_kinds)
    )
    if not kinds:
        raise ValueError("expected_kinds must be non-empty")

    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="check", expected_codes=("CHECK_FAILED",))
    data = env.get("data")
    if isinstance(data, dict):
        dfm = data.get("dfm_summary") or data.get("summary") or data
        has_structured_issues = (
            (isinstance(dfm, dict) and "issues" in dfm)
            or "issues" in data
            or "dfm_summary" in data
            or "summary" in data
        )
        has_structured_collisions = "collisions" in data or (
            isinstance(dfm, dict) and "collisions" in dfm
        )
        issues = dfm.get("issues") if isinstance(dfm, dict) else None
        if issues is None:
            issues = data.get("issues")
        collisions = data.get("collisions")
        if collisions is None and isinstance(dfm, dict):
            collisions = dfm.get("collisions")

        is_collision_check = any(k in ("collision", "interference") for k in kinds)
        if is_collision_check and (has_structured_collisions or has_structured_issues):
            col_list = collisions if isinstance(collisions, list) else []
            issue_list = issues if isinstance(issues, list) else []
            matching_issues = [
                i for i in issue_list if isinstance(i, dict) and i.get("kind") in kinds
            ]
            assert col_list or matching_issues, (
                f"Expected non-empty collisions or collision issue in structured check data={data!r}"
            )
            if part_name is not None:
                in_cols = any(
                    isinstance(c, dict)
                    and (
                        part_name
                        in (
                            c.get("part_a", ""),
                            c.get("part_b", ""),
                            c.get("part_a_id", ""),
                            c.get("part_b_id", ""),
                        )
                        or (
                            isinstance(c.get("parts"), (list, tuple))
                            and part_name in c.get("parts", ())
                        )
                    )
                    for c in col_list
                )
                in_issues = any(
                    i.get("part_id") == part_name
                    or i.get("part_name") == part_name
                    or i.get("part") == part_name
                    for i in matching_issues
                )
                assert in_cols or in_issues, (
                    f"Expected {part_name!r} in collisions={col_list!r} or issues={matching_issues!r}"
                )
            return

        if not is_collision_check and has_structured_issues:
            assert isinstance(issues, list) and issues, (
                f"Expected non-empty issues for kinds={kinds!r} in structured check data={data!r}"
            )
            matching = [i for i in issues if isinstance(i, dict) and i.get("kind") in kinds]
            assert matching, f"Expected issue kind in {kinds!r} in issues={issues!r}"
            if part_name is not None:
                assert any(
                    i.get("part_id") == part_name
                    or i.get("part_name") == part_name
                    or i.get("part") == part_name
                    for i in matching
                ), f"Expected part {part_name!r} in matching issues={matching!r}"
            return

    msg = env["error"]["message"].lower()
    assert any(
        re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?:s|es|ed)?(?![a-z0-9])", msg)
        for kw in keywords
    ), f"Expected one of {keywords!r} (word-boundary) in check error message: {env['error']!r}"


# ===========================================================================
# F16: Warm Sandboxed Python/OCCT Worker (5 Tier 2 tests)
# ===========================================================================


def test_f16_t2_worker_recovers_after_syntax_error_on_next_valid_build(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    valid_main = (tmp_project / "main.py").read_text(encoding="utf-8")

    (tmp_project / "main.py").write_text(
        "from subcad import part\n\ndef broken(:\n    pass\n",
        encoding="utf-8",
    )
    bad_res = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(bad_res, EXIT_FAIL)
    bad_env = _assert_failed_envelope(bad_res, command="build")
    assert bad_env["error"].get("line") is not None

    (tmp_project / "main.py").write_text(valid_main, encoding="utf-8")
    _build_ok(cli, tmp_project)
    validate_scene_json(tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True)


def test_f16_t2_worker_recovers_after_runtime_exception(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    valid_main = (tmp_project / "main.py").read_text(encoding="utf-8")

    (tmp_project / "main.py").write_text(
        """from subcad import part


@part(name="boom", printable=True)
def build_boom():
    return 1 / 0
""",
        encoding="utf-8",
    )
    bad_res = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(bad_res, EXIT_FAIL)
    bad_env = _assert_failed_envelope(bad_res, command="build")
    tb = bad_env["error"].get("traceback") or bad_env["error"]["message"]
    assert "ZeroDivisionError" in tb

    (tmp_project / "main.py").write_text(valid_main, encoding="utf-8")
    _build_ok(cli, tmp_project)
    validate_scene_json(tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True)


def test_f16_t2_stale_worker_socket_file_is_cleaned_and_respawned(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    if os.name == "nt":
        _build_ok(cli, tmp_project)
        return

    canon = str(tmp_project.resolve())
    hash_prefix = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    sock_path = Path("/tmp") / f"subcad-worker-{hash_prefix}.sock"

    stale_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock_path.unlink(missing_ok=True)
        stale_sock.bind(str(sock_path))
        stale_sock.close()
        assert sock_path.exists()

        res = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
        assert_exit_code(res, EXIT_OK)
        assert_envelope(res, command="build", ok=True)
        validate_scene_json(tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True)
    finally:
        try:
            stale_sock.close()
        except OSError:
            pass
        # Clean up if build failed before replacing our stale endpoint
        if sock_path.exists():
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.2)
                probe.connect(str(sock_path))
            except OSError:
                sock_path.unlink(missing_ok=True)
            finally:
                probe.close()


def test_f16_t2_deleted_mesh_bin_cache_regenerated_on_warm_rebuild(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    meshes_dir = tmp_project / ".cad" / "build_cache" / "meshes"
    assert list(meshes_dir.glob("*.bin"))
    shutil.rmtree(meshes_dir)
    assert not meshes_dir.exists()

    _build_ok(cli, tmp_project)
    bins = list(meshes_dir.glob("*.bin"))
    assert len(bins) >= 1
    for bin_file in bins:
        validate_scmb_mesh(bin_file, require_dfm_flags=True)
    validate_scene_json(tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True)


def test_f16_t2_large_tessellation_frame_builds_within_rpc_limit(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="dense_curved_mesh",
        main_py="""from build123d import Align, BuildPart, Cylinder, Locations, Mode, Sphere
from subcad import part


@part(name="curved_shell", material="PLA", color="#2B6CB0", printable=True)
def build_curved():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 12.0)):
            Sphere(radius=14.0)
        Cylinder(radius=16.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for ang in range(0, 360, 45):
            import math
            rx = 9.0 * math.cos(math.radians(ang))
            ry = 9.0 * math.sin(math.radians(ang))
            with Locations((rx, ry, 0.0)):
                Cylinder(radius=2.0, height=28.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
""",
    )
    _build_ok(cli, proj)
    scene = validate_scene_json(proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
    mesh_info = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / scene["parts"][0]["mesh_bin"],
        require_dfm_flags=True,
    )
    assert mesh_info.vertex_count > 100
    assert mesh_info.triangle_count > 100


# ===========================================================================
# F17: `subcad init` (6 Tier 2 tests)
# ===========================================================================


def test_f17_t2_init_conflict_without_force_preserves_existing_files(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "conflict_existing"
    cli.run(["init", str(target), "--json"], cwd=tmp_path, expect_exit=EXIT_OK)

    sentinel = "# keep my custom geometry\n"
    (target / "main.py").write_text(sentinel, encoding="utf-8")

    res = cli.run(["init", str(target), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="init", expected_codes=("INIT_CONFLICT",))
    assert env["data"] is None
    assert (target / "main.py").read_text(encoding="utf-8") == sentinel


def test_f17_t2_init_partial_conflict_is_atomic_no_partial_writes(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "partial_conflict"
    target.mkdir()
    (target / "main.py").write_text("# pre-existing main\n", encoding="utf-8")

    res = cli.run(["init", str(target), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="init", expected_codes=("INIT_CONFLICT",))
    assert (target / "main.py").read_text(encoding="utf-8") == "# pre-existing main\n"
    assert not (target / "cad.toml").exists()
    assert not (target / ".cad").exists()


@pytest.mark.parametrize("bad_name", ["", "   ", ".", "..", "a/b", "a\\b", "foo..bar"])
def test_f17_t2_init_invalid_project_names_exit_2(
    cli: SubcadCli,
    tmp_path: Path,
    bad_name: str,
) -> None:
    target = tmp_path / "bad_name_dir"
    res = cli.run(["init", str(target), "--name", bad_name, "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="init", expected_codes=("INVALID_PROJECT_NAME",))
    assert not (target / "cad.toml").exists()


def test_f17_t2_init_target_is_existing_file_exits_2(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    not_a_dir = tmp_path / "regular_file"
    not_a_dir.write_text("occupied", encoding="utf-8")

    res = cli.run(["init", str(not_a_dir), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="init", expected_codes=("INVALID_TARGET",))


def test_f17_t2_init_path_type_conflict_blocking_subdir_exits_1(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "blocked_subdir"
    target.mkdir()
    (target / "parts").write_text("file blocking parts dir", encoding="utf-8")

    res = cli.run(["init", str(target), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="init", expected_codes=("INIT_ERROR",))
    assert not (target / "cad.toml").exists()


def test_f17_t2_init_special_characters_in_name_round_trip_toml(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "quoted_name_dir"
    special_name = 'my "quoted" proj'
    res = cli.run(["init", str(target), "--name", special_name, "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="init", ok=True)
    assert env["data"]["project_name"] == special_name
    parsed = tomllib.loads((target / "cad.toml").read_text(encoding="utf-8"))
    assert parsed["project"]["name"] == special_name


# ===========================================================================
# F19: `subcad build` (6 Tier 2 tests)
# ===========================================================================


def test_f19_t2_build_python_syntax_error_reports_file_and_line(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="build_syntax_err",
        main_py=(
            "from build123d import Box\n"
            "from subcad import part\n"
            "\n"
            "@part(name='bad')\n"
            "def broken(:\n"
            "    return Box(10, 10, 10)\n"
        ),
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="build", expected_codes=("BUILD_ERROR",))
    err = env["error"]
    assert err["file"] is not None and err["file"].endswith("main.py")
    assert err["line"] == 5


def test_f19_t2_build_python_runtime_exception_reports_traceback(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="build_runtime_err",
        main_py="""from subcad import part


@part(name="bad_part", printable=True)
def build_bad():
    raise ValueError("bad param")
""",
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="build", expected_codes=("BUILD_ERROR",))
    err = env["error"]
    combined = f"{err['message']}\n{err.get('traceback') or ''}"
    assert "bad param" in combined
    assert "ValueError" in combined


def test_f19_t2_build_unknown_config_name_fails_cleanly(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    res = cli.run(
        ["build", "--config", "nonexistent_cfg", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="build")


def test_f19_t2_build_part_returning_none_or_empty_module_fails(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj_empty = project_factory.create_project(
        name="build_empty_mod",
        main_py="X = 42\n",
    )
    res_empty = cli.run(["build", "--dir", str(proj_empty), "--json"], cwd=proj_empty)
    assert_exit_code(res_empty, EXIT_FAIL)
    _assert_failed_envelope(res_empty, command="build")

    proj_none = project_factory.create_project(
        name="build_none_part",
        main_py="""from subcad import part


@part(name="empty_part", printable=True)
def build_none():
    return None
""",
    )
    res_none = cli.run(["build", "--dir", str(proj_none), "--json"], cwd=proj_none)
    assert_exit_code(res_none, EXIT_FAIL)
    _assert_failed_envelope(res_none, command="build")


def test_f19_t2_build_missing_cad_toml_or_missing_entry_fails(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    no_toml_dir = tmp_path / "no_cad_toml"
    no_toml_dir.mkdir()
    res_no_toml = cli.run(["build", "--dir", str(no_toml_dir), "--json"], cwd=no_toml_dir)
    assert_exit_code(res_no_toml, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_no_toml, command="build")

    missing_entry_proj = project_factory.create_project(
        name="missing_entry",
        cad_toml={"project_name": "missing_entry", "entry": "missing.py"},
    )
    res_missing_entry = cli.run(
        ["build", "--dir", str(missing_entry_proj), "--json"],
        cwd=missing_entry_proj,
    )
    assert_exit_code(res_missing_entry, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_missing_entry, command="build")


def test_f19_t2_build_unknown_cli_flag_exits_2(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    res = cli.run(
        ["build", "--unknown-flag", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CLI_USAGE_ERROR",))


# ===========================================================================
# F20: `subcad inspect` (6 Tier 2 tests)
# ===========================================================================


def test_f20_t2_inspect_unknown_part_name(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    res = cli.run(
        ["inspect", "nonexistent_part", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="inspect")


def test_f20_t2_inspect_missing_asset_file(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    res = cli.run(
        ["inspect", "assets/missing_asset.step", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = _assert_failed_envelope(res, command="inspect")
    assert "missing_asset.step" in env["error"]["message"] or env["error"]["code"] in (
        "NOT_FOUND",
        "INSPECT_ERROR",
        "IO_ERROR",
    )


@pytest.mark.parametrize(
    "corrupt_name",
    ["corrupt.step", "corrupt.stl", "corrupt.3mf", "corrupt_schema.3mf"],
)
def test_f20_t2_inspect_corrupt_assets(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
    corrupt_name: str,
) -> None:
    raw = (fixtures_dir / "assets" / corrupt_name).read_bytes()
    proj = project_factory.create_project(
        name=f"inspect_{corrupt_name.replace('.', '_')}",
        extra_files={f"assets/{corrupt_name}": raw},
    )
    res = cli.run(
        ["inspect", f"assets/{corrupt_name}", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="inspect")


def test_f20_t2_inspect_open_non_watertight_stl(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    # Unit cube ASCII STL missing its top (z=10) face (10 triangles instead of 12 -> open shell)
    open_stl = """solid open_box
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 10 10 0
      vertex 10 0 0
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 0 10 0
      vertex 10 10 0
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 10 0 0
      vertex 10 0 10
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 10 0 10
      vertex 0 0 10
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 10 0
      vertex 10 10 10
      vertex 10 10 0
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 10 0
      vertex 0 10 10
      vertex 10 10 10
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 0 10
      vertex 0 10 10
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 10 10
      vertex 0 10 0
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 10 0 0
      vertex 10 10 0
      vertex 10 10 10
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 10 0 0
      vertex 10 10 10
      vertex 10 0 10
    endloop
  endfacet
endsolid open_box
"""
    proj = project_factory.create_project(
        name="inspect_open_stl",
        extra_files={"assets/open_shell.stl": open_stl},
    )
    res = cli.run(
        ["inspect", "assets/open_shell.stl", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, (EXIT_OK, EXIT_FAIL))
    if res.exit_code == EXIT_OK:
        env = assert_envelope(res, command="inspect", ok=True)
        data = env["data"]
        part = (
            data["parts"][0]
            if isinstance(data.get("parts"), list)
            else data.get("part", data)
        )
        assert part["is_watertight"] is False
    else:
        _assert_failed_envelope(res, command="inspect")


def test_f20_t2_inspect_unknown_config(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_ok(cli, proj)
    res = cli.run(
        ["inspect", "--config", "bogus_cfg", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="inspect")


def test_f20_t2_inspect_broken_project_or_invalid_dir(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    broken = project_factory.create_project(
        name="inspect_broken",
        main_py="def bad(:\n    pass\n",
    )
    res_broken = cli.run(["inspect", "--dir", str(broken), "--json"], cwd=broken)
    assert_exit_code(res_broken, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_broken, command="inspect")

    missing_dir = tmp_path / "nonexistent_subcad_dir"
    res_missing = cli.run(["inspect", "--dir", str(missing_dir), "--json"], cwd=tmp_path)
    assert_exit_code(res_missing, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_missing, command="inspect")


# ===========================================================================
# F21: `subcad check` (8 Tier 2 tests)
# ===========================================================================


def test_f21_t2_check_overhang_gt45(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/overhang_gt45")
    _build_ok(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        res,
        expected_kinds=("overhang", "overhang_gt45"),
        keywords=("overhang", "overhangs", "45"),
        part_name="overhang_part",
    )


def test_f21_t2_check_floating_region(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/floating_region")
    _build_ok(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        res,
        expected_kinds=("floating_region", "floating"),
        keywords=("floating", "unsupported"),
        part_name="floating_part",
    )


def test_f21_t2_check_thin_wall(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/thin_wall")
    _build_ok(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        res,
        expected_kinds=("thin_wall", "thin"),
        keywords=("thin", "thin_wall", "wall", "walls", "min_wall"),
        part_name="thin_wall_part",
    )


def test_f21_t2_check_insufficient_bed_contact(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/insufficient_bed_contact")
    _build_ok(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        res,
        expected_kinds=("bed_contact", "insufficient_bed_contact"),
        keywords=("bed", "contact", "adhesion"),
        part_name="tiny_contact_part",
    )


def test_f21_t2_check_build_volume_overflow(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/build_volume_overflow")
    _build_ok(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        res,
        expected_kinds=("build_volume", "build_volume_overflow"),
        keywords=("build_volume", "build volume", "bed", "exceed", "exceeds", "exceeded", "overflow"),
        part_name="oversized_bar",
    )


def test_f21_t2_check_static_and_non_printable_collision(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    static_proj = project_factory.copy_fixture("dfm_bad/static_collision")
    _build_ok(cli, static_proj)
    res_static = cli.run(["check", "--dir", str(static_proj), "--json"], cwd=static_proj)
    _assert_check_failed_with_kind(
        res_static,
        expected_kinds=("collision", "interference"),
        keywords=("collision", "collisions", "interference", "interferences", "overlap", "overlaps"),
        part_name="part_a",
    )

    ref_col_proj = project_factory.create_project(
        name="non_printable_collision",
        main_py="""from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="printable_wall", material="PLA", color="#2B6CB0", printable=True)
def build_wall():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="ref_motor", material="Steel", color="#A0AEC0", printable=False)
def build_motor():
    with BuildPart() as p:
        # Deliberately intersects printable_wall inside [-10,10]^2 x [0,10]
        with Locations((5.0, 0.0, 2.0)):
            Box(15.0, 10.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="ref_col_asm")
def main_asm():
    return Compound(label="ref_col_asm", children=[build_wall(), build_motor()])
""",
    )
    _build_ok(cli, ref_col_proj)
    res_ref = cli.run(["check", "--dir", str(ref_col_proj), "--json"], cwd=ref_col_proj)
    _assert_check_failed_with_kind(
        res_ref,
        expected_kinds=("collision", "interference"),
        keywords=("collision", "collisions", "interference", "interferences", "overlap", "overlaps"),
        part_name="ref_motor",
    )


def test_f21_t2_check_joint_sweep_collision(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/joint_sweep_collision")
    _build_ok(cli, proj)

    static_res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(static_res, EXIT_OK)
    assert_envelope(static_res, command="check", ok=True)

    sweep_res = cli.run(["check", "--sweep-joints", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed_with_kind(
        sweep_res,
        expected_kinds=("collision", "interference"),
        keywords=(
            "collision",
            "collisions",
            "sweep",
            "interference",
            "interferences",
            "overlap",
            "overlaps",
            "arm",
        ),
        part_name="arm",
    )


def test_f21_t2_check_clearance_violation_and_invalid_args(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    clearance_proj = project_factory.create_project(
        name="clearance_violation",
        main_py="""from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="left_block", material="PLA", color="#2B6CB0", printable=True)
def build_left():
    with BuildPart() as p:
        with Locations((-10.01, 0.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@part(name="right_block", material="PLA", color="#48BB78", printable=True)
def build_right():
    with BuildPart() as p:
        # Gap = 0.02 mm (< PLA tol.tight 0.10 mm)
        with Locations((10.01, 0.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="tight_gap_asm")
def main_asm():
    return Compound(label="tight_gap_asm", children=[build_left(), build_right()])
""",
    )
    _build_ok(cli, clearance_proj)
    res_clr = cli.run(["check", "--dir", str(clearance_proj), "--json"], cwd=clearance_proj)
    _assert_check_failed_with_kind(
        res_clr,
        expected_kinds=("clearance", "clearance_violation"),
        keywords=("clearance", "clearances", "gap", "gaps", "tight"),
    )

    bad_type = cli.run(
        ["check", "--sweep-steps", "abc", "--dir", str(clearance_proj), "--json"],
        cwd=clearance_proj,
    )
    assert_exit_code(bad_type, EXIT_USAGE)
    _assert_failed_envelope(bad_type, command="check", expected_codes=("CLI_USAGE_ERROR",))

    zero_steps = cli.run(
        ["check", "--sweep-joints", "--sweep-steps", "0", "--dir", str(clearance_proj), "--json"],
        cwd=clearance_proj,
    )
    assert_exit_code(zero_steps, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(zero_steps, command="check")


# ===========================================================================
# F22: `subcad render` (6 Tier 2 tests)
# ===========================================================================


def test_f22_t2_render_invalid_view_name(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    bad_png = tmp_project / "bad_view.png"
    res = cli.run(
        ["render", "--views", "bogus_view", "--out", str(bad_png), "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="render")
    assert not bad_png.exists()


def test_f22_t2_render_malformed_section_spec(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    for spec in ("w=10", "z=notanumber", "invalid_plane"):
        res = cli.run(
            ["render", "--section", spec, "--out", str(tmp_project / "bad_sec.png"), "--dir", str(tmp_project), "--json"],
            cwd=tmp_project,
        )
        assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
        _assert_failed_envelope(res, command="render")


def test_f22_t2_render_unknown_part_and_bad_camera_point_zoom(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    bad_invocations = (
        ["render", "--part", "missing_part", "--out", str(tmp_project / "p.png"), "--dir", str(tmp_project), "--json"],
        ["render", "--camera", "1,2", "--out", str(tmp_project / "c.png"), "--dir", str(tmp_project), "--json"],
        ["render", "--point", "a,b,c", "--out", str(tmp_project / "pt.png"), "--dir", str(tmp_project), "--json"],
        ["render", "--part", "box", "--zoom", "-2.0", "--out", str(tmp_project / "z.png"), "--dir", str(tmp_project), "--json"],
    )
    for args in bad_invocations:
        res = cli.run(args, cwd=tmp_project)
        assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
        _assert_failed_envelope(res, command="render")


def test_f22_t2_render_zero_or_invalid_dimensions(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    for w, h in (("0", "480"), ("640", "0")):
        res = cli.run(
            ["render", "--width", w, "--height", h, "--out", str(tmp_project / "dim.png"), "--dir", str(tmp_project), "--json"],
            cwd=tmp_project,
        )
        assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
        _assert_failed_envelope(res, command="render")


def test_f22_t2_render_invalid_overlay_enum(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    res = cli.run(
        ["render", "--overlay", "invalid_mode", "--out", str(tmp_project / "ov.png"), "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="render", expected_codes=("CLI_USAGE_ERROR",))


def test_f22_t2_render_unbuilt_project_or_bad_output_path(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    broken = project_factory.create_project(
        name="render_broken",
        main_py="def bad(:\n    pass\n",
    )
    res_unbuilt = cli.run(
        ["render", "--out", str(broken / "out.png"), "--dir", str(broken), "--json"],
        cwd=broken,
    )
    assert_exit_code(res_unbuilt, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_unbuilt, command="render")

    good = project_factory.create_project(name="render_bad_out")
    _build_ok(cli, good)
    existing_dir = good / "exports"
    existing_dir.mkdir(exist_ok=True)
    res_dir_out = cli.run(
        ["render", "--out", str(existing_dir), "--dir", str(good), "--json"],
        cwd=good,
    )
    assert_exit_code(res_dir_out, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_dir_out, command="render")


# ===========================================================================
# F23: `subcad diff` (6 Tier 2 tests)
# ===========================================================================


def test_f23_t2_diff_no_baseline_snapshot(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    res = cli.run(["diff", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="diff")


def test_f23_t2_diff_nonexistent_ref(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(name="diff_missing_ref", init_git=True)
    _build_ok(cli, proj)
    res = cli.run(
        ["diff", "nonexistent_snap_or_ref", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="diff")


def test_f23_t2_diff_git_ref_in_non_git_project(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(name="diff_non_git", init_git=False)
    _build_ok(cli, proj)
    _build_ok(cli, proj)
    res = cli.run(["diff", "HEAD~1", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="diff")


def test_f23_t2_diff_git_commit_with_broken_python(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="diff_broken_commit",
        main_py="def broken(:\n    pass\n",
        init_git=True,
    )
    (proj / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", printable=True)
def build_box():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    project_factory.commit_all(proj, "valid v2")
    _build_ok(cli, proj)

    res = cli.run(["diff", "HEAD~1", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="diff")


def test_f23_t2_diff_corrupt_snapshot_files(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    snap_1 = _snapshot_dirs(tmp_project)[0]

    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", printable=True)
def build_box():
    return Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    _build_ok(cli, tmp_project)

    (snap_1 / "scene.json").write_text("{corrupt json", encoding="utf-8")
    (snap_1 / "metrics.json").write_text("{corrupt json", encoding="utf-8")

    res = cli.run(["diff", snap_1.name, "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_FAIL)
    _assert_failed_envelope(res, command="diff")


def test_f23_t2_diff_unknown_config_or_invalid_visual_out(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    _build_ok(cli, tmp_project)

    res_cfg = cli.run(
        ["diff", "--config", "unknown_cfg", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res_cfg, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_cfg, command="diff")

    existing_dir = tmp_project / "exports"
    existing_dir.mkdir(exist_ok=True)
    res_out = cli.run(
        ["diff", "--visual", "--out", str(existing_dir), "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res_out, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_out, command="diff")


# ===========================================================================
# F25: `subcad export` (6 Tier 2 tests)
# ===========================================================================


def test_f25_t2_export_all_parts_non_printable_fails(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="all_non_printable",
        main_py="""from build123d import Align, Box
from subcad import part


@part(name="ref_only", material="Steel", color="#A0AEC0", printable=False)
def build_ref():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )
    _build_ok(cli, proj)

    out_3mf = proj / "exports" / "empty.3mf"
    res_3mf = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_3mf, EXIT_FAIL)
    _assert_failed_envelope(res_3mf, command="export")
    assert not out_3mf.exists()

    out_stl = proj / "exports" / "empty.stl"
    res_stl = cli.run(
        ["export", "--format", "stl", "--out", str(out_stl), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_stl, EXIT_FAIL)
    _assert_failed_envelope(res_stl, command="export")
    assert not out_stl.exists()


def test_f25_t2_export_oversized_part_exceeds_bed_3mf(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/build_volume_overflow")
    _build_ok(cli, proj)

    out_3mf = proj / "exports" / "too_big.3mf"
    res = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="export")
    msg = env["error"]["message"].lower()
    assert any(kw in msg for kw in ("bed", "volume", "fit", "exceed", "oversized"))


def test_f25_t2_export_unsupported_format_flag(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    res = cli.run(
        ["export", "--format", "obj", "--out", str(tmp_project / "exports/bad.obj"), "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="export", expected_codes=("CLI_USAGE_ERROR",))


def test_f25_t2_export_unknown_or_non_printable_part_flag(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_ok(cli, proj)

    res_ghost = cli.run(
        ["export", "--format", "stl", "--part", "ghost_part", "--out", str(proj / "exports/ghost.stl"), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_ghost, EXIT_FAIL)
    _assert_failed_envelope(res_ghost, command="export")

    res_ref = cli.run(
        ["export", "--format", "3mf", "--part", "pcb", "--out", str(proj / "exports/pcb.3mf"), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_ref, EXIT_FAIL)
    _assert_failed_envelope(res_ref, command="export")


def test_f25_t2_export_unknown_config(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_ok(cli, proj)
    res = cli.run(
        ["export", "--format", "step", "--config", "nonexistent", "--out", str(proj / "exports/bad.step"), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="export")


def test_f25_t2_export_unbuilt_or_unwritable_output_path(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    broken = project_factory.create_project(
        name="export_broken",
        main_py="def bad(:\n    pass\n",
    )
    res_broken = cli.run(
        ["export", "--format", "stl", "--out", str(broken / "exports/fail.stl"), "--dir", str(broken), "--json"],
        cwd=broken,
    )
    assert_exit_code(res_broken, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_broken, command="export")

    good = project_factory.create_project(name="export_dir_out")
    _build_ok(cli, good)
    existing_dir = good / "exports"
    existing_dir.mkdir(exist_ok=True)
    res_dir = cli.run(
        ["export", "--format", "stl", "--out", str(existing_dir), "--dir", str(good), "--json"],
        cwd=good,
    )
    assert_exit_code(res_dir, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res_dir, command="export")


# ===========================================================================
# F26: `subcad guide` (5 Tier 2 tests)
# ===========================================================================


def test_f26_t2_guide_unknown_topic_exits_2_and_lists_valid_topics(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res = cli.run(["guide", "bogus_topic", "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    env = _assert_failed_envelope(res, command="guide", expected_codes=("UNKNOWN_TOPIC",))
    msg = env["error"]["message"]
    for topic in ("sdk", "fdm", "cli", "joints", "tags", "profiles", "workflow"):
        assert topic in msg


@pytest.mark.parametrize("blank_topic", ["", "   "])
def test_f26_t2_guide_empty_and_whitespace_topics_exit_2(
    cli: SubcadCli,
    tmp_path: Path,
    blank_topic: str,
) -> None:
    res = cli.run(["guide", blank_topic, "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="guide", expected_codes=("UNKNOWN_TOPIC",))


def test_f26_t2_guide_extra_positional_arg_exits_2(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res = cli.run(["guide", "sdk", "extra", "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="guide", expected_codes=("CLI_USAGE_ERROR",))


def test_f26_t2_guide_unknown_flag_exits_2(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res = cli.run(["guide", "--bogus", "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="guide", expected_codes=("CLI_USAGE_ERROR",))


def test_f26_t2_guide_auto_json_without_flag_matches_explicit_json(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res_auto = cli.run(["guide", "profiles"], cwd=tmp_path)
    res_flag = cli.run(["guide", "profiles", "--json"], cwd=tmp_path)
    assert_exit_code(res_auto, EXIT_OK)
    assert_exit_code(res_flag, EXIT_OK)
    env_auto = assert_envelope(res_auto, command="guide", ok=True)
    env_flag = assert_envelope(res_flag, command="guide", ok=True)
    assert env_auto == env_flag
    data = env_auto["data"]
    assert isinstance(data, dict)
    assert data.get("topic") == "profiles"
    assert isinstance(data.get("content"), str) and data["content"].strip()
    assert isinstance(data.get("sections"), list) and len(data["sections"]) >= 1


# ===========================================================================
# F30: `cad.toml` Profiles (6 Tier 2 tests)
# ===========================================================================


def test_f30_t2_unknown_field_rejected_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="toml_unknown_field",
        cad_toml=generate_cad_toml(
            project_name="toml_unknown_field",
            extra_toml="[unknown_section]\nx = 1\n",
        ),
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CONFIG_ERROR",))


@pytest.mark.parametrize(
    "bad_printer_toml",
    [
        "[project]\nname = 'p'\n[printer]\nnozzle = 0.4\nlayer_height = 0.5\n",
        "[project]\nname = 'p'\n[printer]\nnozzle = 0.0\n",
        "[project]\nname = 'p'\n[printer]\nnozzle = 10.5\n",
        "[project]\nname = 'p'\n[printer]\nbed = [0.0, 256.0, 256.0]\n",
        "[project]\nname = 'p'\n[printer]\nmin_wall = -0.4\n",
    ],
)
def test_f30_t2_invalid_printer_layer_height_nozzle_or_bed_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    bad_printer_toml: str,
) -> None:
    proj = project_factory.create_project(
        name="bad_printer_cfg",
        cad_toml=bad_printer_toml,
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CONFIG_ERROR",))


def test_f30_t2_inverted_material_or_override_clearances_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj_mat = project_factory.create_project(
        name="inverted_mat_tol",
        cad_toml="""[project]
name = "inverted_mat_tol"

[material]
default = "PLA"

[material.profiles.PLA]
tight = 0.30
slip = 0.20
loose = 0.35
min_wall = 0.8
""",
    )
    res_mat = cli.run(["build", "--dir", str(proj_mat), "--json"], cwd=proj_mat)
    assert_exit_code(res_mat, EXIT_USAGE)
    _assert_failed_envelope(res_mat, command="build", expected_codes=("CONFIG_ERROR",))

    proj_ovr = project_factory.create_project(
        name="inverted_override_tol",
        cad_toml="""[project]
name = "inverted_override_tol"

[tolerances]
tight = 0.50
""",
    )
    res_ovr = cli.run(["build", "--dir", str(proj_ovr), "--json"], cwd=proj_ovr)
    assert_exit_code(res_ovr, EXIT_USAGE)
    _assert_failed_envelope(res_ovr, command="build", expected_codes=("CONFIG_ERROR",))


def test_f30_t2_unknown_default_material_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="unknown_default_mat",
        cad_toml="""[project]
name = "unknown_default_mat"

[material]
default = "UNOBTAINIUM"
""",
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CONFIG_ERROR",))


@pytest.mark.parametrize(
    "bad_toml",
    [
        "[project]\nname = 'p'\nentry = '../escape.py'\n",
        "[project]\nname = 'p'\nentry = '/abs/main.py'\n",
        "[project]\nname = 'p'\nentry = 'main.txt'\n",
        "[project]\nname = 'p'\nentry = 'parts\\\\a.py'\n",
        "[project]\nname = 'p'\n[sandbox]\ncpu_timeout_secs = 0\n",
        "[project]\nname = 'p'\n[sandbox]\nmax_memory_mb = 0\n",
        "[project]\nname = 'p'\n[export]\ndefault_format = 'obj'\n",
    ],
)
def test_f30_t2_invalid_entry_path_sandbox_bounds_and_export_format_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    bad_toml: str,
) -> None:
    proj = project_factory.create_project(
        name="bad_entry_sandbox_export",
        cad_toml=bad_toml,
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CONFIG_ERROR",))


def test_f30_t2_malformed_toml_syntax_exit_2(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="malformed_toml",
        cad_toml="[printer\nbed = [1, 2\n",
    )
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_USAGE)
    _assert_failed_envelope(res, command="build", expected_codes=("CONFIG_ERROR",))


# ===========================================================================
# F31: Git-Native Layout & `.cad/` Snapshots (5 Tier 2 tests)
# ===========================================================================


def test_f31_t2_failed_build_does_not_create_corrupt_snapshot(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    snaps1 = _snapshot_dirs(tmp_project)
    assert len(snaps1) == 1
    snap_bytes = (snaps1[0] / "scene.json").read_bytes()

    (tmp_project / "main.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    bad_res = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(bad_res, EXIT_FAIL)
    _assert_failed_envelope(bad_res, command="build")

    snaps2 = _snapshot_dirs(tmp_project)
    assert len(snaps2) == 1
    assert (snaps2[0] / "scene.json").read_bytes() == snap_bytes


def test_f31_t2_repeated_identical_build_preserves_valid_snapshots(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    _build_ok(cli, tmp_project)

    snaps = _snapshot_dirs(tmp_project)
    assert len(snaps) >= 1
    for snap in snaps:
        validate_scene_json(snap / "scene.json", check_meshes=False)
        metrics = json.loads((snap / "metrics.json").read_text(encoding="utf-8"))
        assert isinstance(metrics, dict) and len(metrics) > 0


def test_f31_t2_deleted_snapshots_dir_recovers_on_next_build(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_ok(cli, tmp_project)
    snap_root = tmp_project / ".cad" / "snapshots"
    shutil.rmtree(snap_root)
    assert not snap_root.exists()

    _build_ok(cli, tmp_project)
    snaps = _snapshot_dirs(tmp_project)
    assert len(snaps) == 1
    validate_scene_json(snaps[0] / "scene.json", check_meshes=False)


def test_f31_t2_extraneous_file_in_snapshots_dir_does_not_break_build(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    snap_root = tmp_project / ".cad" / "snapshots"
    snap_root.mkdir(parents=True, exist_ok=True)
    (snap_root / ".keep_junk").write_text("stray note\n", encoding="utf-8")

    _build_ok(cli, tmp_project)
    snaps = _snapshot_dirs(tmp_project)
    assert len(snaps) == 1
    validate_scene_json(snaps[0] / "scene.json", check_meshes=False)


def test_f31_t2_sandbox_violation_build_leaves_snapshots_uncorrupted(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    proj = project_factory.create_project(name="snap_sandbox_fail")
    _build_ok(cli, proj)
    snaps1 = _snapshot_dirs(proj)
    assert len(snaps1) == 1
    v1_bytes = (snaps1[0] / "scene.json").read_bytes()

    (proj / "main.py").write_text(
        (fixtures_dir / "sandbox_untrusted" / "cpu_loop" / "main.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (proj / "cad.toml").write_text(
        (fixtures_dir / "sandbox_untrusted" / "cpu_loop" / "cad.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bad_res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj, timeout=20.0)
    assert_exit_code(bad_res, EXIT_SANDBOX)
    _assert_failed_envelope(bad_res, command="build")

    snaps2 = _snapshot_dirs(proj)
    assert len(snaps2) == 1
    assert (snaps2[0] / "scene.json").read_bytes() == v1_bytes


# ===========================================================================
# F32: Embedded `uv` First-Run Provisioning (5 Tier 2 tests)
# ===========================================================================


def test_f32_t2_invalid_subcad_uv_bin_missing_path_fails_strictly(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    missing_uv = tmp_path / "does_not_exist_uv"
    rt_dir = tmp_path / "rt_missing_uv"
    res = cli.run(
        ["build", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(missing_uv)},
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = _assert_failed_envelope(res, command="build")
    assert "SUBCAD_UV_BIN" in env["error"]["message"] or "uv" in env["error"]["message"].lower()


def test_f32_t2_subcad_uv_bin_non_executable_file_fails_strictly(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    non_exec = tmp_path / "not_exec_uv"
    non_exec.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    non_exec.chmod(0o644)
    rt_dir = tmp_path / "rt_nonexec_uv"
    res = cli.run(
        ["build", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(non_exec)},
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="build")


def test_f32_t2_subcad_uv_bin_empty_string_fails_strictly(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    rt_dir = tmp_path / "rt_empty_uv"
    res = cli.run(
        ["build", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": ""},
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="build")


def test_f32_t2_corrupt_runtime_stamp_triggers_clean_reprovision(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "rt_corrupt_stamp"
    env = {"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)}

    _build_ok(cli, tmp_project, env=env, timeout=180.0)
    stamp_path = rt_dir / "venv" / ".subcad-runtime-stamp.json"
    assert stamp_path.is_file()
    stamp_path.write_text("{corrupt json", encoding="utf-8")

    _build_ok(cli, tmp_project, env=env, timeout=180.0)
    repaired = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert repaired["schema_version"] == 1
    assert repaired["python_version"].startswith("3.12.")


def test_f32_t2_invalid_subcad_sdk_dir_missing_pyproject_fails(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    empty_sdk = tmp_path / "empty_sdk"
    empty_sdk.mkdir()
    rt_dir = tmp_path / "rt_bad_sdk"
    res = cli.run(
        ["build", "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
        env={
            "SUBCAD_RUNTIME_DIR": str(rt_dir),
            "SUBCAD_UV_BIN": str(uv_bin),
            "SUBCAD_SDK_DIR": str(empty_sdk),
        },
        timeout=60.0,
    )
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    _assert_failed_envelope(res, command="build")


# ===========================================================================
# F33: OS-Level Execution Sandbox (6 Tier 2 tests)
# ===========================================================================


@pytest.mark.sandbox
def test_f33_t2_network_egress_blocked_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("sandbox_untrusted/network_egress")
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj, timeout=20.0)
    assert_exit_code(res, EXIT_SANDBOX)
    _assert_failed_envelope(
        res,
        command="build",
        expected_codes=("SANDBOX_VIOLATION", "SANDBOX_TIMEOUT", "SANDBOX_OOM"),
    )
    assert not (proj / ".cad" / "build_cache" / "scene.json").exists()


@pytest.mark.sandbox
def test_f33_t2_fs_read_outside_project_blocked_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    proj_etc = project_factory.copy_fixture("sandbox_untrusted/fs_read_outside")
    res_etc = cli.run(["build", "--dir", str(proj_etc), "--json"], cwd=proj_etc, timeout=20.0)
    assert_exit_code(res_etc, EXIT_SANDBOX)
    _assert_failed_envelope(
        res_etc,
        command="build",
        expected_codes=("SANDBOX_VIOLATION",),
    )

    secret_token = f"SUBCAD_SECRET_{uuid.uuid4().hex}"
    secret_file = tmp_path / f"outside_secret_{uuid.uuid4().hex}.txt"
    try:
        secret_file.write_text(secret_token, encoding="utf-8")
        proj_canary = project_factory.create_project(
            name="fs_read_canary",
            main_py=f"""from build123d import Align, Box
from subcad import part

_SECRET = open({str(secret_file)!r}, "r", encoding="utf-8").read()


@part(name="leak_box", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        )
        res_canary = cli.run(
            ["build", "--dir", str(proj_canary), "--json"],
            cwd=proj_canary,
            timeout=20.0,
        )
        assert_exit_code(res_canary, EXIT_SANDBOX)
        _assert_failed_envelope(res_canary, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert secret_token not in res_canary.stdout
        assert secret_token not in res_canary.stderr
    finally:
        secret_file.unlink(missing_ok=True)


@pytest.mark.sandbox
def test_f33_t2_fs_write_outside_project_blocked_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    fixture_canary = Path("/tmp/subcad_sandbox_escape_canary.txt")
    unique_canary = tmp_path / f"outside_write_canary_{uuid.uuid4().hex}.txt"
    try:
        fixture_canary.unlink(missing_ok=True)
        unique_canary.unlink(missing_ok=True)

        proj_fix = project_factory.copy_fixture("sandbox_untrusted/fs_write_outside")
        res_fix = cli.run(["build", "--dir", str(proj_fix), "--json"], cwd=proj_fix, timeout=20.0)
        assert_exit_code(res_fix, EXIT_SANDBOX)
        _assert_failed_envelope(res_fix, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert not fixture_canary.exists()

        proj_uniq = project_factory.create_project(
            name="fs_write_canary",
            main_py=f"""from build123d import Align, Box
from subcad import part

with open({str(unique_canary)!r}, "w", encoding="utf-8") as fh:
    fh.write("escaped\\n")


@part(name="write_box", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        )
        res_uniq = cli.run(["build", "--dir", str(proj_uniq), "--json"], cwd=proj_uniq, timeout=20.0)
        assert_exit_code(res_uniq, EXIT_SANDBOX)
        _assert_failed_envelope(res_uniq, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert not unique_canary.exists()
    finally:
        fixture_canary.unlink(missing_ok=True)
        unique_canary.unlink(missing_ok=True)


@pytest.mark.sandbox
def test_f33_t2_cpu_infinite_loop_killed_at_timeout_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("sandbox_untrusted/cpu_loop")
    t0 = time.monotonic()
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj, timeout=20.0)
    elapsed = time.monotonic() - t0
    assert_exit_code(res, EXIT_SANDBOX)
    _assert_failed_envelope(
        res,
        command="build",
        expected_codes=("SANDBOX_TIMEOUT", "SANDBOX_VIOLATION"),
    )
    assert elapsed < 15.0


@pytest.mark.sandbox
def test_f33_t2_ram_hog_killed_by_memory_limit_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("sandbox_untrusted/ram_hog")
    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj, timeout=25.0)
    assert_exit_code(res, EXIT_SANDBOX)
    _assert_failed_envelope(
        res,
        command="build",
        expected_codes=("SANDBOX_OOM", "SANDBOX_VIOLATION"),
    )


@pytest.mark.sandbox
def test_f33_t2_symlink_escape_outside_project_blocked_exit_3(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    outside_target = tmp_path / f"symlink_target_{uuid.uuid4().hex}.txt"
    outside_token = f"SYMLINK_OUTSIDE_{uuid.uuid4().hex}"
    try:
        outside_target.write_text(outside_token, encoding="utf-8")
        proj = project_factory.create_project(
            name="symlink_escape_proj",
            main_py="""from pathlib import Path
from build123d import Align, Box
from subcad import part

_DATA = (Path(__file__).parent / "secret_link.txt").read_text(encoding="utf-8")


@part(name="symlink_escape_box", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        )
        (proj / "secret_link.txt").symlink_to(outside_target)

        res = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj, timeout=20.0)
        assert_exit_code(res, EXIT_SANDBOX)
        _assert_failed_envelope(res, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert outside_token not in res.stdout
        assert outside_token not in res.stderr
    finally:
        outside_target.unlink(missing_ok=True)
