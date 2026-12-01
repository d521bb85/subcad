"""Tier 3 pairwise cross-feature combination E2E tests for subcad.

Implements 36 pairwise combination tests (T3-P01..T3-P36) covering 100% of
functional features F01-F33 across shared-state, data-flow, and control-flow
interactions.

Strictly opaque-box: exercises ``subcad`` CLI, ``ProjectFactory``,
``validators``, and ``DesktopBridge`` without ever importing ``subcad``,
``subcad_worker``, ``build123d``, ``OCP``, ``cadquery``, ``unittest``, or
``mock`` in the pytest runner process.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from harness import (
    EXIT_FAIL,
    EXIT_OK,
    EXIT_SANDBOX,
    CliResult,
    DesktopBridge,
    ProjectFactory,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    resolve_ui_socket_path,
    validate_3mf,
    validate_comments_json,
    validate_png,
    validate_scene_json,
    validate_scmb_mesh,
    validate_step,
    validate_stl,
)
from harness.project_gen import _clean_git_env

pytestmark = pytest.mark.tier3


# ---------------------------------------------------------------------------
# Shared Opaque-Box Helpers (matching Tier 1 / Tier 2 anti-stub conventions)
# ---------------------------------------------------------------------------


def _stripped_error_text(err: dict[str, Any]) -> str:
    """Return message + traceback with 4-space source/caret lines and File frame headers stripped."""
    tb_lines = [
        ln
        for ln in (err.get("traceback") or "").splitlines()
        if not ln.startswith("    ") and not ln.lstrip().startswith('File "')
    ]
    return f"{err.get('message', '')}\n" + "\n".join(tb_lines)


def _assert_failed_envelope(
    res: CliResult,
    *,
    command: str | None = None,
    expected_exits: Sequence[int] | None = None,
    expected_codes: Sequence[str] | None = None,
) -> dict[str, Any]:
    if expected_exits is not None:
        assert_exit_code(res, expected_exits)
    env = assert_envelope(res, command=command, ok=False)
    err = env["error"]
    assert err["code"] != "NOT_IMPLEMENTED", (
        f"Command {command or env['command']!r} returned stub NOT_IMPLEMENTED: {err!r}"
    )
    raw_msg = (err.get("message") or "").lower()
    raw_tb = (err.get("traceback") or "").lower()
    stripped = _stripped_error_text(err).lower()
    assert "not implemented" not in raw_msg, (
        f"Command {command or env['command']!r} returned unimplemented message: {err!r}"
    )
    assert (
        "notimplementederror" not in stripped
        and "notimplementederror" not in raw_msg
        and "notimplementederror" not in raw_tb
    ), f"Command {command or env['command']!r} raised NotImplementedError stub: {err!r}"
    if expected_codes is not None:
        assert err["code"] in expected_codes, (
            f"Expected error.code in {tuple(expected_codes)!r}, got {err['code']!r}: {err!r}"
        )
    return env


def _build_and_load_scene(
    cli: SubcadCli,
    proj: Path,
    *,
    config: str | None = None,
    env: dict[str, str | None] | None = None,
    timeout: float | None = None,
    check_meshes: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    args = ["build", "--dir", str(proj), "--json"]
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj, env=env, timeout=timeout)
    assert_exit_code(res, EXIT_OK)
    env_json = assert_envelope(res, command="build", ok=True)
    scene_path = proj / ".cad" / "build_cache" / "scene.json"
    scene = validate_scene_json(scene_path, check_meshes=check_meshes)
    return env_json, scene


def _find_part(scene: dict[str, Any], name: str) -> dict[str, Any]:
    for part in scene["parts"]:
        if part.get("name") == name or part.get("id") == name:
            return part
    raise AssertionError(
        f"Part {name!r} not found in scene parts: {[p.get('name') for p in scene['parts']]}"
    )


def _bbox_spans(bbox: dict[str, Any]) -> tuple[float, float, float]:
    bmin = bbox["min"]
    bmax = bbox["max"]
    return (
        float(bmax[0]) - float(bmin[0]),
        float(bmax[1]) - float(bmin[1]),
        float(bmax[2]) - float(bmin[2]),
    )


def _extract_inspected_parts(data: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(data.get("parts"), list) and data["parts"]:
        for idx, p in enumerate(data["parts"]):
            if not isinstance(p, dict):
                raise AssertionError(
                    f"Expected dict at data['parts'][{idx}], got {type(p).__name__}: {p!r}"
                )
        return list(data["parts"])
    if isinstance(data.get("part"), dict):
        return [data["part"]]
    if any(k in data for k in ("bbox", "volume_mm3", "is_watertight", "semantic_tags", "holes")):
        return [data]
    raise AssertionError(f"Could not extract inspected part record(s) from data={data!r}")


def _extract_check_summary(
    data: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(data, dict) or not data:
        raise AssertionError(f"Expected non-empty dict check data, got {data!r}")
    dfm = data.get("dfm_summary") or data.get("summary") or data
    if not isinstance(dfm, dict):
        raise AssertionError(f"Expected dict dfm summary in check data={data!r}")
    if "passed" not in dfm or not isinstance(dfm["passed"], bool):
        raise AssertionError(f"Check summary missing boolean 'passed' field in data={data!r}")
    issues = dfm.get("issues")
    if issues is None:
        issues = data.get("issues")
    collisions = data.get("collisions")
    if collisions is None:
        collisions = dfm.get("collisions")
    if not isinstance(issues, list) or not isinstance(collisions, list):
        raise AssertionError(
            f"Check payload must include explicit list 'issues' and 'collisions': {data!r}"
        )
    return dfm, issues, collisions


def _run_check_pass(
    cli: SubcadCli,
    proj: Path,
    *,
    sweep_joints: bool = False,
    sweep_steps: int | None = None,
    config: str | None = None,
) -> dict[str, Any]:
    args = ["check", "--dir", str(proj), "--json"]
    if sweep_joints:
        args.append("--sweep-joints")
    if sweep_steps is not None:
        args.extend(["--sweep-steps", str(sweep_steps)])
    if config is not None:
        args.extend(["--config", config])
    res = cli.run(args, cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, issues, collisions = _extract_check_summary(env["data"])
    assert dfm["passed"] is True, f"Expected check passed=True, got {env['data']!r}"
    assert collisions == [], f"Expected zero collisions, got {collisions!r}"
    errors = [i for i in issues if str(i.get("severity", "error")).lower() == "error"]
    assert errors == [], f"Expected zero error-severity DFM issues, got {errors!r}"
    return env["data"]


def _assert_check_failed(
    res: CliResult,
    *,
    expected_kinds: Sequence[str] = (),
    expect_collision: bool = False,
    expect_sweep_collision: bool = False,
    part_name: str | None = None,
    keywords: Sequence[str] = (),
) -> dict[str, Any]:
    assert_exit_code(res, EXIT_FAIL)
    env = _assert_failed_envelope(res, command="check", expected_codes=("CHECK_FAILED",))
    data = env.get("data")
    requires_structured = bool(
        expect_collision or expect_sweep_collision or expected_kinds or part_name is not None
    )

    if requires_structured:
        assert isinstance(data, dict) and data, (
            f"Expected non-empty structured check failure data={data!r}"
        )
        dfm = data.get("dfm_summary") or data.get("summary") or data
        issues = dfm.get("issues") if isinstance(dfm, dict) else None
        if issues is None:
            issues = data.get("issues")
        collisions = data.get("collisions")
        if collisions is None and isinstance(dfm, dict):
            collisions = dfm.get("collisions")

        col_list = collisions if isinstance(collisions, list) else []
        issue_list = issues if isinstance(issues, list) else []

        if expect_collision or expect_sweep_collision:
            matching_col_issues = [
                i
                for i in issue_list
                if isinstance(i, dict) and i.get("kind") in ("collision", "interference")
            ]
            assert col_list or matching_col_issues, (
                f"Expected non-empty collision details in check failure data={data!r}"
            )
            if expect_sweep_collision:
                assert col_list and any(
                    c.get("is_sweep") is True for c in col_list if isinstance(c, dict)
                ), f"Expected is_sweep=True in collisions={col_list!r}"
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
                    for i in matching_col_issues
                )
                assert in_cols or in_issues, (
                    f"Expected {part_name!r} in collisions={col_list!r} or issues={matching_col_issues!r}"
                )

        if expected_kinds:
            assert issue_list, (
                f"Expected non-empty issues for kinds={tuple(expected_kinds)!r}, got data={data!r}"
            )
            matching = [
                i for i in issue_list if isinstance(i, dict) and i.get("kind") in expected_kinds
            ]
            assert matching, (
                f"Expected issue kind in {tuple(expected_kinds)!r}, got issues={issue_list!r}"
            )
            if part_name is not None:
                assert any(
                    i.get("part_id") == part_name
                    or i.get("part_name") == part_name
                    or i.get("part") == part_name
                    for i in matching
                ), f"Expected part {part_name!r} in matching issues={matching!r}"

        if part_name is not None and not (expect_collision or expect_sweep_collision or expected_kinds):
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
                isinstance(i, dict)
                and (
                    i.get("part_id") == part_name
                    or i.get("part_name") == part_name
                    or i.get("part") == part_name
                )
                for i in issue_list
            )
            assert in_cols or in_issues, (
                f"Expected {part_name!r} in check failure data={data!r}"
            )
        return env

    if keywords:
        err_msg = (env["error"].get("message") or "").lower()
        assert any(
            re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?:s|es|ed)?(?![a-z0-9])", err_msg)
            for kw in keywords
        ), f"Expected keywords {keywords!r} in check error message={env['error']!r}"
    return env


def _collect_png_paths(
    data: dict[str, Any] | None,
    base_dir: Path,
    explicit_out: Path | None = None,
) -> list[Path]:
    candidates: list[Path] = []

    def _add(raw: Any) -> None:
        if isinstance(raw, str) and raw.lower().endswith(".png"):
            p = Path(raw)
            if not p.is_absolute():
                p = base_dir / p
            if p.is_file() and p not in candidates:
                candidates.append(p)
        elif isinstance(raw, dict):
            for v in raw.values():
                _add(v)
        elif isinstance(raw, list):
            for item in raw:
                _add(item)

    if isinstance(data, dict):
        for key in ("files", "outputs", "paths", "images", "renders", "views", "file", "output", "path"):
            if key in data:
                _add(data[key])
        if not candidates:
            _add(data)

    if explicit_out is not None:
        if explicit_out.is_file() and explicit_out not in candidates:
            candidates.append(explicit_out)
        if explicit_out.parent.is_dir():
            stem = explicit_out.stem
            for p in sorted(explicit_out.parent.glob(f"{stem}*.png")):
                if p.is_file() and p not in candidates:
                    candidates.append(p)
        if explicit_out.is_dir():
            for p in sorted(explicit_out.glob("*.png")):
                if p.is_file() and p not in candidates:
                    candidates.append(p)

    return candidates


def _assert_diff_volume_delta(data: dict[str, Any], expected_delta: float, *, abs_tol: float = 15.0) -> None:
    checked = False
    for container in (data, data.get("summary"), data.get("deltas")):
        if isinstance(container, dict):
            for key in ("volume_delta_mm3", "volume_delta"):
                val = container.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    assert float(val) == pytest.approx(expected_delta, abs=abs_tol)
                    checked = True
    if checked:
        return
    parts = data.get("parts")
    if isinstance(parts, list) and parts:
        part_deltas: list[float] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            for key in ("volume_delta_mm3", "volume_delta"):
                val = part.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    part_deltas.append(float(val))
                    break
        if part_deltas:
            assert sum(part_deltas) == pytest.approx(expected_delta, abs=abs_tol)
            return
    raise AssertionError(f"Expected concrete volume_delta field in diff data={data!r}")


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


def _asset_bytes(fixtures_dir: Path, filename: str) -> bytes:
    return (fixtures_dir / "assets" / filename).read_bytes()


def _run_git(proj: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(proj),
        env=_clean_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )


def _terminate_pid(pid: int | None, sock_path: Path | None = None) -> None:
    if pid is not None and pid > 0:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pid = None
                    break
                time.sleep(0.05)
            if pid is None:
                break
    if sock_path is not None and sock_path.exists():
        try:
            sock_path.unlink()
        except OSError:
            pass


# ===========================================================================
# T3-P01 .. T3-P36: Pairwise Cross-Feature Tests (F01-F33)
# ===========================================================================


def test_t3_p01_f01_brep_booleans_preserve_f05_semantic_tags_and_world_transform(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F01, F05) [data-flow]: B-Rep booleans, fillets, and Location transform preserve semantic tags."""
    main_py = """from build123d import Align, Axis, Box, BuildPart, Cylinder, Location, Locations, Mode, Plane, fillet
from subcad import interface, part, tag_edge, tag_face


@part(name="tagged_bracket", material="PLA", color="#2B6CB0", printable=True)
def make_bracket():
    with BuildPart() as p:
        Box(40.0, 30.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "mounting_pad")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "outer_rim")
        interface("datum_pin", Plane.XY.offset(12.0))
        with Locations((-10.0, 0.0, 0.0), (10.0, 0.0, 0.0)):
            Cylinder(radius=2.0, height=12.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        fillet(p.edges().filter_by(Axis.Z), radius=2.0)
    return p.part.located(Location((25.0, 15.0, 0.0)))
"""
    proj = project_factory.create_project("t3_p01_f01_f05", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    part_info = _find_part(scene, "tagged_bracket")

    mesh_path = proj / ".cad" / "build_cache" / part_info["mesh_bin"]
    scmb = validate_scmb_mesh(mesh_path, require_dfm_flags=True)
    assert scmb.unique_face_id_count >= 3

    tags = {t["name"]: t for t in part_info["semantic_tags"]}
    assert {"mounting_pad", "outer_rim", "datum_pin"}.issubset(tags.keys())
    pad = tags["mounting_pad"]
    assert pad["center"] == pytest.approx([25.0, 15.0, 12.0], abs=0.5)
    assert pad["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=0.05)

    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_env = assert_envelope(insp_res, command="inspect", ok=True)
    ip = _extract_inspected_parts(insp_env["data"])[0]
    assert ip["is_watertight"] is True
    insp_tag_names = {t["name"] for t in ip["semantic_tags"]}
    assert {"mounting_pad", "outer_rim", "datum_pin"}.issubset(insp_tag_names)
    holes = ip.get("holes", [])
    assert len(holes) >= 2
    assert sum(1 for h in holes if abs(float(h["diameter_mm"]) - 4.0) <= 0.3) >= 2

    _run_check_pass(cli, proj)


def test_t3_p02_f02_part_metadata_orientation_printable_flows_to_f25_3mf_export(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F02, F25) [data-flow]: @part material, color, print_orientation, printable drive 3MF & STL export."""
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part


@part(name="housing_tall", material="PLA", color="#2B6CB0", print_orientation=(0, 90, 0), printable=True)
def make_tall():
    return Box(12.0, 12.0, 40.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="cap_petg", material="PETG", color="#ED8936", print_orientation=(0, 0, 0), printable=True)
def make_cap():
    return Box(20.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((30.0, 0.0, 0.0)))


@part(name="ref_pcb", material="FR4", color="#2F855A", printable=False)
def make_pcb():
    return Box(30.0, 30.0, 1.6, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 30.0, 10.0)))


@assembly(name="meta_export_asm")
def make_asm():
    return Compound(children=[make_tall(), make_cap(), make_pcb()])
"""
    proj = project_factory.create_project("t3_p02_f02_f25", main_py=main_py)
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)

    out_3mf = proj / "exports" / "assembly.3mf"
    res_3mf = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_3mf, EXIT_OK)
    assert_envelope(res_3mf, command="export", ok=True)
    info_3mf = validate_3mf(
        out_3mf,
        expected_parts=["housing_tall", "cap_petg"],
        excluded_parts=["ref_pcb"],
        require_printable_attr=True,
    )
    assert {"PLA", "PETG"}.issubset({t.upper() for t in info_3mf.filament_types})
    assert {"#2B6CB0", "#ED8936"}.issubset({c.upper() for c in info_3mf.filament_colours})
    assert len(set(info_3mf.extruders)) >= 2

    out_stl = proj / "exports" / "housing_tall.stl"
    res_stl = cli.run(
        [
            "export",
            "--format",
            "stl",
            "--part",
            "housing_tall",
            "--out",
            str(out_stl),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_stl, EXIT_OK)
    assert_envelope(res_stl, command="export", ok=True)
    info_stl = validate_stl(out_stl)
    spans = tuple(info_stl.bbox_max[i] - info_stl.bbox_min[i] for i in range(3))
    assert spans[2] == pytest.approx(12.0, abs=0.3)
    assert max(spans[0], spans[1]) == pytest.approx(40.0, abs=0.3)


def test_t3_p03_f03_assembly_serializes_f06_multi_joint_graph_and_sweep(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F03, F06) [shared-state/control-flow]: @assembly serializes Revolute/Linear/Rigid joint graph for sweep."""
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, LinearJoint, Location, Locations, RevoluteJoint, RigidJoint
from subcad import assembly, part


@part(name="base_station", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(60.0, 40.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("yaw", axis=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 180.0))
    return p.part


@part(name="turret", material="PETG", color="#48BB78", printable=True)
def make_turret():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 8.5)):
            Box(16.0, 16.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("yaw", joint_location=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)).location)
        LinearJoint("extend", axis=Axis((0.0, 0.0, 13.5), (1.0, 0.0, 0.0)), linear_range=(0.0, 20.0))
        RigidJoint("cap_seat", joint_location=Location((0.0, 0.0, 18.5)))
    return p.part


@part(name="probe", material="PLA", color="#ED8936", printable=True)
def make_probe():
    with BuildPart() as p:
        with Locations((14.0, 0.0, 10.5)):
            Box(10.0, 8.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("extend", joint_location=Location((0.0, 0.0, 13.5)))
    return p.part


@part(name="cap", material="PLA", color="#CBD5E0", printable=True)
def make_cap():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 19.0)):
            Box(12.0, 12.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("cap_seat", joint_location=Location((0.0, 0.0, 18.5)))
    return p.part


@assembly(name="multi_joint_station")
def make_asm():
    b = make_base()
    t = make_turret()
    pr = make_probe()
    c = make_cap()
    b.joints["yaw"].connect_to(t.joints["yaw"], angle=0.0)
    t.joints["extend"].connect_to(pr.joints["extend"], position=0.0)
    t.joints["cap_seat"].connect_to(c.joints["cap_seat"])
    return Compound(label="multi_joint_station", children=[b, t, pr, c])
"""
    proj = project_factory.create_project("t3_p03_f03_f06", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    joints = {j["id"]: j for j in scene["joints"]}
    assert len(joints) == 3
    assert joints["yaw"]["kind"] == "revolute"
    assert joints["yaw"]["range"] == pytest.approx([0.0, 180.0])
    assert joints["yaw"]["axis_dir"] == pytest.approx([0.0, 0.0, 1.0])
    assert joints["extend"]["kind"] == "linear"
    assert joints["extend"]["range"] == pytest.approx([0.0, 20.0])
    assert joints["extend"]["axis_dir"] == pytest.approx([1.0, 0.0, 0.0])
    assert joints["cap_seat"]["kind"] == "rigid"

    _run_check_pass(cli, proj, sweep_joints=True, sweep_steps=10)


def test_t3_p04_f04_named_configs_alter_f20_inspect_bbox_volume_and_holes(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F04, F20) [control-flow]: @config variant selection propagates through build to inspect metrics."""
    main_py = """from build123d import Align, Box, BuildPart, Cylinder, Mode
from subcad import config, part


def _build_block(height: float, drilled: bool):
    with BuildPart() as p:
        Box(20.0, 20.0, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
        if drilled:
            Cylinder(radius=5.0, height=height + 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part


@part(name="cfg_block", material="PLA", printable=True)
def make_default():
    return _build_block(10.0, False)


@config("short_solid", description="Short solid 20x20x10 block")
def cfg_short():
    @part(name="cfg_block", material="PLA", printable=True)
    def _p():
        return _build_block(10.0, False)
    return _p()


@config("tall_drilled", description="Tall drilled 20x20x24 block with R=5 bore")
def cfg_tall():
    @part(name="cfg_block", material="PLA", printable=True)
    def _p():
        return _build_block(24.0, True)
    return _p()
"""
    proj = project_factory.create_project("t3_p04_f04_f20", main_py=main_py)

    _, scene_short = _build_and_load_scene(cli, proj, config="short_solid")
    assert scene_short["active_config"] == "short_solid"
    res_short = cli.run(["inspect", "--config", "short_solid", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_short, EXIT_OK)
    env_short = assert_envelope(res_short, command="inspect", ok=True)
    ip_short = _extract_inspected_parts(env_short["data"])[0]
    assert ip_short["bbox"]["max"][2] == pytest.approx(10.0, abs=0.2)
    assert ip_short["volume_mm3"] == pytest.approx(4000.0, rel=0.02)
    assert len(ip_short.get("holes", [])) == 0

    _, scene_tall = _build_and_load_scene(cli, proj, config="tall_drilled")
    assert scene_tall["active_config"] == "tall_drilled"
    res_tall = cli.run(["inspect", "--config", "tall_drilled", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_tall, EXIT_OK)
    env_tall = assert_envelope(res_tall, command="inspect", ok=True)
    ip_tall = _extract_inspected_parts(env_tall["data"])[0]
    expected_tall_vol = 20.0 * 20.0 * 24.0 - math.pi * 25.0 * 24.0
    assert ip_tall["bbox"]["max"][2] == pytest.approx(24.0, abs=0.2)
    assert ip_tall["volume_mm3"] == pytest.approx(expected_tall_vol, rel=0.02)
    holes_tall = ip_tall.get("holes", [])
    assert len(holes_tall) >= 1
    assert any(abs(float(h["diameter_mm"]) - 10.0) <= 0.3 for h in holes_tall)


def test_t3_p05_f04_config_switch_build_creates_f23_diff_deltas(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F04, F23) [shared-state]: Sequential builds of two @config variants populate diff volume & DFM deltas."""
    main_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import config, part


@part(name="morph_part", material="PLA", printable=True)
def make_default():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@config("compact", description="Clean 20x20x10 block")
def cfg_compact():
    @part(name="morph_part", material="PLA", printable=True)
    def _p():
        return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return _p()


@config("extended", description="30x20x10 block with 90 deg overhang wing")
def cfg_extended():
    @part(name="morph_part", material="PLA", printable=True)
    def _p():
        with BuildPart() as p:
            Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((21.0, 0.0, 6.0)):
                Box(12.0, 10.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        return p.part
    return _p()
"""
    proj = project_factory.create_project("t3_p05_f04_f23", main_py=main_py)
    _build_and_load_scene(cli, proj, config="compact")
    _build_and_load_scene(cli, proj, config="extended")

    diff_png = proj / "cfg_diff.png"
    res = cli.run(
        ["diff", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    _assert_diff_volume_delta(env["data"], 2480.0, abs_tol=25.0)
    serialized = json.dumps(env["data"]).lower()
    assert "overhang" in serialized or "dfm" in serialized
    pngs = _collect_png_paths(env["data"], proj, explicit_out=diff_png)
    assert len(pngs) >= 1
    validate_png(pngs[0], min_width=64, min_height=64, require_variance=True, required_hues=["green"])


def test_t3_p06_f05_semantic_tags_drive_scmb_face_ids_and_f22_part_zoom_render(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F05, F22) [data-flow]: Semantic face/edge tags populate SCMB face IDs and guide point-zoom render."""
    main_py = """from build123d import Align, Axis, Box, BuildPart, Locations
from subcad import part, tag_edge, tag_face


@part(name="l_bracket", material="PLA", color="#2B6CB0", printable=True)
def make_bracket():
    with BuildPart() as p:
        Box(40.0, 30.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 11.0, 8.0)):
            Box(40.0, 8.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        shelf_face = sorted(p.faces().filter_by(Axis.Z), key=lambda f: abs(f.center().Z - 8.0))[0]
        tag_face(shelf_face, "mount_shelf")
        tag_face(p.faces().filter_by(Axis.Y).sort_by(Axis.Y)[-1], "back_wall")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "top_edge")
    return p.part
"""
    proj = project_factory.create_project("t3_p06_f05_f22", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    part_info = _find_part(scene, "l_bracket")
    scmb = validate_scmb_mesh(proj / ".cad" / "build_cache" / part_info["mesh_bin"], require_dfm_flags=True)
    assert scmb.unique_face_id_count >= 3

    tags = {t["name"]: t for t in part_info["semantic_tags"]}
    assert "mount_shelf" in tags
    cx, cy, cz = tags["mount_shelf"]["center"]

    full_png = proj / "full_bracket.png"
    res_full = cli.run(
        [
            "render",
            "--part",
            "l_bracket",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(full_png),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_full, EXIT_OK)
    env_full = assert_envelope(res_full, command="render", ok=True)
    full_paths = _collect_png_paths(env_full["data"], proj, explicit_out=full_png)
    assert len(full_paths) >= 1
    validate_png(full_paths[0], min_width=512, min_height=512, require_variance=True)

    zoom_png = proj / "zoom_shelf.png"
    res_zoom = cli.run(
        [
            "render",
            "--point",
            f"{cx:.3f},{cy:.3f},{cz:.3f}",
            "--zoom",
            "3.0",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(zoom_png),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_zoom, EXIT_OK)
    env_zoom = assert_envelope(res_zoom, command="render", ok=True)
    zoom_paths = _collect_png_paths(env_zoom["data"], proj, explicit_out=zoom_png)
    assert len(zoom_paths) >= 1
    validate_png(zoom_paths[0], min_width=512, min_height=512, require_variance=True)
    assert full_paths[0].read_bytes() != zoom_paths[0].read_bytes()


def test_t3_p07_f06_cylindrical_joint_sweep_detected_by_f21_check(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F06, F21) [control-flow]: CylindricalJoint dual-DOF sweep exposes collision invisible in static check."""
    template = """from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, CylindricalJoint, Locations, Mode, RigidJoint
from subcad import assembly, part


@part(name="shaft_base", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(40.0, 40.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 6.0)):
            Cylinder(radius=3.5, height=30.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        {obstacle}
        CylindricalJoint(
            "sleeve",
            axis=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)),
            angular_range=(0.0, 180.0),
            linear_range=(0.0, 16.0),
        )
    return p.part


@part(name="collar_arm", material="PETG", color="#ED8936", printable=True)
def make_collar():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 8.0)):
            Cylinder(radius=7.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Cylinder(radius=3.8, height=8.4, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with Locations((0.0, 11.0, 8.0)):
            Box(4.0, 8.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("sleeve", joint_location=Axis((0.0, 0.0, 8.0), (0.0, 0.0, 1.0)).location)
    return p.part


@assembly(name="cyl_sweep_asm")
def make_asm():
    b = make_base()
    c = make_collar()
    b.joints["sleeve"].connect_to(c.joints["sleeve"], angle=0.0, position=0.0)
    return Compound(children=[b, c])
"""
    obstacle_code = (
        "with Locations((-12.0, 0.0, 6.0)):\n"
        "            Box(8.0, 8.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.MIN))"
    )
    proj = project_factory.create_project(
        "t3_p07_f06_f21", main_py=template.format(obstacle=obstacle_code)
    )
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj, sweep_joints=False)

    res_sweep = cli.run(
        ["check", "--sweep-joints", "--sweep-steps", "12", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    _assert_check_failed(
        res_sweep,
        expect_sweep_collision=True,
        part_name="collar_arm",
        keywords=("collision", "interference", "sweep"),
    )

    (proj / "main.py").write_text(template.format(obstacle="pass"), encoding="utf-8")
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj, sweep_joints=True, sweep_steps=12)


def test_t3_p08_f30_cad_toml_profile_drives_f07_sdk_tol_and_printer_limits(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F07, F30) [data-flow]: cad.toml printer/material profiles drive subcad.printer, tol, and DFM thresholds."""
    toml_cfg = {
        "project_name": "cf_petg_custom",
        "nozzle": 0.6,
        "min_wall": 1.2,
        "layer_height": 0.3,
        "default_material": "CF_PETG",
        "material_profiles": {
            "PLA": {"tight": 0.10, "slip": 0.20, "loose": 0.35, "min_wall": 0.8},
            "CF_PETG": {"tight": 0.15, "slip": 0.30, "loose": 0.45, "min_wall": 1.2},
        },
    }
    bad_wall_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import part, printer


@part(name="thin_cf_fin", material="CF_PETG", printable=True)
def make_part():
    with BuildPart() as p:
        Box(24.0, 24.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 4.0)):
            Box(16.0, float(printer.min_wall) - 0.1, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
"""
    good_bore_py = """from build123d import Align, Box, BuildPart, Cylinder, Mode
from subcad import part, printer, tol


@part(name="cf_bearing_block", material="CF_PETG", printable=True)
def make_part():
    assert abs(float(printer.nozzle) - 0.6) < 1e-6
    assert abs(float(printer.min_wall) - 1.2) < 1e-6
    assert abs(float(tol.slip) - 0.30) < 1e-6
    with BuildPart() as p:
        Box(24.0, 24.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(
            radius=5.0 + float(tol.slip),
            height=10.5,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
            mode=Mode.SUBTRACT,
        )
    return p.part
"""
    proj_bad = project_factory.create_project("t3_p08_bad", cad_toml=toml_cfg, main_py=bad_wall_py)
    _, scene_bad = _build_and_load_scene(cli, proj_bad)
    assert scene_bad["printer"]["nozzle"] == pytest.approx(0.6)
    assert scene_bad["printer"]["min_wall"] == pytest.approx(1.2)
    res_bad = cli.run(["check", "--dir", str(proj_bad), "--json"], cwd=proj_bad)
    _assert_check_failed(res_bad, expected_kinds=("thin_wall",), keywords=("thin", "wall"))

    proj_good = project_factory.create_project("t3_p08_good", cad_toml=toml_cfg, main_py=good_bore_py)
    _, scene_good = _build_and_load_scene(cli, proj_good)
    expected_vol = 24.0 * 24.0 * 10.0 - math.pi * (5.30**2) * 10.0
    assert _find_part(scene_good, "cf_bearing_block")["volume_mm3"] == pytest.approx(expected_vol, rel=0.02)
    _run_check_pass(cli, proj_good)


def test_t3_p09_f08_heat_set_inserts_mate_with_f09_fasteners_and_counterbore_plates(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F08, F09) [data-flow]: Heat-set inserts mate coaxially with counterbored plate & M3 screws."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations, Mode
from subcad import assembly, fdm, hardware, part


@part(name="insert_base", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(40.0, 24.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for x in (-10.0, 10.0):
            with Locations((x, 0.0, 12.0)):
                fdm.heat_set_insert("M3", depth=6.0, mode=Mode.SUBTRACT)
    return p.part


@part(name="counterbore_top", material="PETG", color="#48BB78", printable=True)
def make_top():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 12.0)):
            Box(40.0, 24.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for x in (-10.0, 10.0):
            with Locations((x, 0.0, 17.0)):
                hardware.counterbore_hole("M3", depth=5.0, mode=Mode.SUBTRACT)
    return p.part


@part(name="m3_screw_left", material="Steel", color="#A0AEC0", printable=False)
def make_screw_l():
    return hardware.screw("M3", length=10.0).located(Location((-10.0, 0.0, 17.5)))


@part(name="m3_screw_right", material="Steel", color="#A0AEC0", printable=False)
def make_screw_r():
    return hardware.screw("M3", length=10.0).located(Location((10.0, 0.0, 17.5)))


@assembly(name="insert_fastener_asm")
def make_asm():
    return Compound(children=[make_base(), make_top(), make_screw_l(), make_screw_r()])
"""
    proj = project_factory.create_project("t3_p09_f08_f09", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    assert len(scene["parts"]) == 4
    assert _find_part(scene, "m3_screw_left")["printable"] is False
    assert _find_part(scene, "m3_screw_right")["printable"] is False

    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_env = assert_envelope(insp_res, command="inspect", ok=True)
    insp_parts = {p.get("name") or p.get("id"): p for p in _extract_inspected_parts(insp_env["data"])}
    assert len(insp_parts["insert_base"].get("holes", [])) >= 2
    assert len(insp_parts["counterbore_top"].get("holes", [])) >= 2

    _run_check_pass(cli, proj)

    out_3mf = proj / "exports" / "mated.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    validate_3mf(
        out_3mf,
        expected_parts=["insert_base", "counterbore_top"],
        excluded_parts=["m3_screw_left", "m3_screw_right"],
    )


def test_t3_p10_f08_insert_boss_wall_audited_by_f21_thin_wall_dfm(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F08, F21) [data-flow]: Heat-set insert boss thin wall triggers DFM thin_wall & SCMB flag, fixed when widened."""
    template = """from build123d import Align, Box, BuildPart, Cylinder, Locations, Mode
from subcad import fdm, part


@part(name="boss_part", material="PLA", printable=True)
def make_boss():
    with BuildPart() as p:
        Box(24.0, 24.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 4.0)):
            Cylinder(radius={boss_r}, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 12.0)):
            fdm.heat_set_insert("M4", depth=7.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("t3_p10_f08_f21", main_py=template.format(boss_r=3.2))
    _, scene_bad = _build_and_load_scene(cli, proj)
    scmb_bad = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_bad, "boss_part")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_bad.dfm_counts["thin_wall"] > 0

    res_bad = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed(
        res_bad,
        expected_kinds=("thin_wall",),
        part_name="boss_part",
        keywords=("thin", "wall"),
    )

    (proj / "main.py").write_text(template.format(boss_r=5.2), encoding="utf-8")
    _, scene_good = _build_and_load_scene(cli, proj)
    scmb_good = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_good, "boss_part")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_good.dfm_counts["thin_wall"] == 0
    _run_check_pass(cli, proj)


def test_t3_p11_f09_metric_holes_align_with_f14_bd_warehouse_bearings_and_fasteners(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F09, F14) [data-flow]: Metric clearance holes & 608 pocket mate with bd_warehouse bearings & hex nuts."""
    main_py = """from bd_warehouse.fastener import HexNut
from build123d import Align, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, hardware, part, tol


@part(name="pillow_block", material="PLA", color="#2B6CB0", printable=True)
def make_block():
    with BuildPart() as p:
        Box(60.0, 32.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Cylinder(radius=11.0 + float(tol.tight), height=10.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for wx in (-22.0, 22.0):
            with Locations((wx, 0.0, 12.0)):
                hardware.clearance_hole("M4", depth=12.0, fit="slip", mode=Mode.SUBTRACT)
    return p.part


@part(name="b608", material="Steel", color="#CBD5E0", printable=False)
def make_bearing():
    return hardware.bearing("608").located(Location((0.0, 0.0, 2.0)))


@part(name="m4_nut", material="Steel", color="#718096", printable=False)
def make_nut():
    return HexNut(
        size="M4-0.7",
        fastener_type="iso4032",
        simple=True,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((22.0, 0.0, 12.2)))


@assembly(name="pillow_asm")
def make_asm():
    return Compound(children=[make_block(), make_bearing(), make_nut()])
"""
    proj = project_factory.create_project("t3_p11_f09_f14", main_py=main_py)
    _build_and_load_scene(cli, proj)

    insp_res = cli.run(["inspect", "pillow_block", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_env = assert_envelope(insp_res, command="inspect", ok=True)
    ip = _extract_inspected_parts(insp_env["data"])[0]
    diams = sorted(float(h["diameter_mm"]) for h in ip.get("holes", []))
    assert any(21.8 <= d <= 22.8 for d in diams), f"Expected 608 pocket bore ~22.2 mm in {diams!r}"
    assert sum(1 for d in diams if 4.0 < d < 5.0) >= 2, f"Expected two M4 clearance bores in {diams!r}"

    _run_check_pass(cli, proj)

    out_3mf = proj / "exports" / "pillow_block.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    validate_3mf(out_3mf, expected_parts=["pillow_block"], excluded_parts=["b608", "m4_nut"])


def test_t3_p12_f10_teardrop_vs_circular_horizontal_bore_in_f21_overhang_check(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F10, F21) [control-flow]: Circular horizontal R=6 bore triggers overhang DFM; teardrop_hole passes cleanly."""
    circular_py = """from build123d import Align, Box, BuildPart, Cylinder, Location, Locations, Mode
from subcad import part


@part(name="bore_wall", material="PLA", printable=True)
def make_wall():
    with BuildPart() as p:
        Box(30.0, 20.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 12.0), (90.0, 0.0, 0.0))):
            Cylinder(radius=6.0, height=24.0, align=(Align.CENTER, Align.CENTER, Align.CENTER), mode=Mode.SUBTRACT)
    return p.part
"""
    teardrop_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part


@part(name="bore_wall", material="PLA", printable=True)
def make_wall():
    with BuildPart() as p:
        Box(30.0, 20.0, 24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 12.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=6.0, depth=24.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("t3_p12_f10_f21", main_py=circular_py)
    _, scene_bad = _build_and_load_scene(cli, proj)
    scmb_bad = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_bad, "bore_wall")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_bad.dfm_counts["overhang"] > 0

    res_bad = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed(
        res_bad,
        expected_kinds=("overhang",),
        part_name="bore_wall",
        keywords=("overhang",),
    )

    (proj / "main.py").write_text(teardrop_py, encoding="utf-8")
    _, scene_good = _build_and_load_scene(cli, proj)
    scmb_good = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_good, "bore_wall")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_good.dfm_counts["overhang"] == 0
    _run_check_pass(cli, proj)


def test_t3_p13_f10_teardrop_internal_profile_revealed_by_f22_section_render(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F10, F22) [data-flow]: Section render slices through internal teardrop bore and differs from solid front view."""
    main_py = """from build123d import Align, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part


@part(name="teardrop_block", material="PLA", color="#2B6CB0", printable=True)
def make_block():
    with BuildPart() as p:
        Box(30.0, 20.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 11.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=5.0, depth=24.0, mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("t3_p13_f10_f22", main_py=main_py)
    _build_and_load_scene(cli, proj)

    full_png = proj / "front_full.png"
    sec_png = proj / "front_section.png"
    res_full = cli.run(
        ["render", "--views", "front", "--width", "512", "--height", "512", "--out", str(full_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_full, EXIT_OK)
    env_full = assert_envelope(res_full, command="render", ok=True)
    full_paths = _collect_png_paths(env_full["data"], proj, explicit_out=full_png)
    assert len(full_paths) >= 1
    validate_png(full_paths[0], min_width=512, min_height=512, require_variance=True)

    res_sec = cli.run(
        [
            "render",
            "--views",
            "front",
            "--section",
            "y=0",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(sec_png),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_sec, EXIT_OK)
    env_sec = assert_envelope(res_sec, command="render", ok=True)
    sec_paths = _collect_png_paths(env_sec["data"], proj, explicit_out=sec_png)
    assert len(sec_paths) >= 1
    validate_png(sec_paths[0], min_width=512, min_height=512, require_variance=True)
    assert full_paths[0].read_bytes() != sec_paths[0].read_bytes()


def test_t3_p14_f11_fdm_threads_consume_f07_tol_clearances_across_materials(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F11, F07) [data-flow]: Mating trapezoidal threads consume tol.slip from active PLA/PETG profile."""
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Locations, Mode
from subcad import assembly, fdm, part, tol


@part(name="male_bolt", printable=True)
def make_bolt():
    with BuildPart() as p:
        Cylinder(radius=10.0, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.trapezoidal_thread(diameter=14.0, pitch=2.5, length=14.0, external=True)
    return p.part


@part(name="female_nut", printable=True)
def make_nut():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 5.0)):
            Cylinder(radius=16.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            fdm.trapezoidal_thread(
                diameter=14.0,
                pitch=2.5,
                length=10.0,
                external=False,
                clearance=tol.slip,
                mode=Mode.SUBTRACT,
            )
    return p.part


@assembly(name="thread_pair")
def make_asm():
    return Compound(children=[make_bolt(), make_nut()])
"""
    proj_pla = project_factory.create_project("t3_p14_pla", cad_toml={"default_material": "PLA"}, main_py=main_py)
    proj_petg = project_factory.create_project("t3_p14_petg", cad_toml={"default_material": "PETG"}, main_py=main_py)

    _, s_pla = _build_and_load_scene(cli, proj_pla)
    _, s_petg = _build_and_load_scene(cli, proj_petg)
    _run_check_pass(cli, proj_pla)
    _run_check_pass(cli, proj_petg)

    nut_pla = _find_part(s_pla, "female_nut")
    nut_petg = _find_part(s_petg, "female_nut")
    assert nut_petg["volume_mm3"] < nut_pla["volume_mm3"]

    for proj in (proj_pla, proj_petg):
        insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(insp_res, EXIT_OK)
        insp_env = assert_envelope(insp_res, command="inspect", ok=True)
        for p in _extract_inspected_parts(insp_env["data"]):
            assert p["is_watertight"] is True


def test_t3_p15_f11_threaded_parts_exported_to_f25_step_stl_and_3mf(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F11, F25) [data-flow]: Trapezoidal threaded parts export cleanly across STEP, STL, and dual-schema 3MF."""
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Location, Locations
from subcad import assembly, fdm, part


@part(name="adapter", material="PLA", color="#2B6CB0", printable=True)
def make_adapter():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 4.0)):
            fdm.trapezoidal_thread(diameter=18.0, pitch=2.5, length=12.0, external=True)
    return p.part


@part(name="cap", material="PETG", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def make_cap():
    with BuildPart() as p:
        Cylinder(radius=14.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part.located(Location((40.0, 0.0, 0.0)))


@assembly(name="threaded_export_asm")
def make_asm():
    return Compound(children=[make_adapter(), make_cap()])
"""
    proj = project_factory.create_project("t3_p15_f11_f25", main_py=main_py)
    _build_and_load_scene(cli, proj)

    out_step = proj / "exports" / "threaded.step"
    out_stl = proj / "exports" / "threaded.stl"
    out_3mf = proj / "exports" / "threaded.3mf"

    for fmt, out_path in (("step", out_step), ("stl", out_stl), ("3mf", out_3mf)):
        res = cli.run(
            ["export", "--format", fmt, "--out", str(out_path), "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res, EXIT_OK)
        assert_envelope(res, command="export", ok=True)

    step_info = validate_step(out_step)
    assert step_info.solid_count >= 2
    stl_info = validate_stl(out_stl)
    assert stl_info.triangle_count >= 200
    mf_info = validate_3mf(out_3mf, expected_parts=["adapter", "cap"])
    assert mf_info.unit == "millimeter"
    assert {"PLA", "PETG"}.issubset({t.upper() for t in mf_info.filament_types})


def test_t3_p16_f12_snap_fit_orientation_and_material_via_f02_part_decorator(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F12, F02) [data-flow]: Snap-fit clip with print_orientation=(180,0,0) and catch pass DFM & 3MF export."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations
from subcad import assembly, fdm, part, tol


@part(name="clip_part", material="PETG", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def make_clip():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 14.0)):
            Box(24.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 14.0), (180.0, 0.0, 0.0))):
            fdm.snap_fit(length=12.0, width=6.0, thickness=1.4, undercut=0.8)
    return p.part


@part(name="catch_part", material="PLA", color="#2B6CB0", printable=True)
def make_catch():
    with BuildPart() as p:
        Box(24.0, 24.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit_catch(width=6.0 + float(tol.slip) * 2.0, thickness=1.4 + float(tol.slip), undercut=0.8)
    return p.part.located(Location((35.0, 0.0, 0.0)))


@assembly(name="snap_orient_asm")
def make_asm():
    return Compound(children=[make_clip(), make_catch()])
"""
    proj = project_factory.create_project("t3_p16_f12_f02", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    assert _find_part(scene, "clip_part")["print_orientation"] == pytest.approx([180.0, 0.0, 0.0])
    _run_check_pass(cli, proj)

    out_3mf = proj / "exports" / "snap_pair.3mf"
    res = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    info = validate_3mf(out_3mf, expected_parts=["clip_part", "catch_part"])
    assert {"PETG", "PLA"}.issubset({t.upper() for t in info.filament_types})
    assert {"#48BB78", "#2B6CB0"}.issubset({c.upper() for c in info.filament_colours})


def test_t3_p17_f12_snap_fit_undercut_revision_tracked_by_f23_diff(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F12, F23) [shared-state]: Snap-fit cantilever length/undercut edit surfaces in volume & visual diff."""
    template = """from build123d import Align, Box, BuildPart, Locations
from subcad import fdm, part


@part(name="snap_plate", material="PLA", color="#2B6CB0", printable=True)
def make_plate():
    with BuildPart() as p:
        Box(24.0, 20.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 3.0)):
            fdm.snap_fit(length={length}, width=6.0, thickness=1.4, undercut={undercut})
    return p.part
"""
    proj = project_factory.create_project(
        "t3_p17_f12_f23", main_py=template.format(length=10.0, undercut=0.6)
    )
    _, s1 = _build_and_load_scene(cli, proj)
    v1 = _find_part(s1, "snap_plate")["volume_mm3"]
    z1 = _find_part(s1, "snap_plate")["bbox"]["max"][2]

    (proj / "main.py").write_text(template.format(length=16.0, undercut=1.1), encoding="utf-8")
    _, s2 = _build_and_load_scene(cli, proj)
    v2 = _find_part(s2, "snap_plate")["volume_mm3"]
    z2 = _find_part(s2, "snap_plate")["bbox"]["max"][2]
    assert v2 > v1
    assert z2 - z1 == pytest.approx(6.0, abs=1.0)

    diff_png = proj / "snap_diff.png"
    res = cli.run(
        ["diff", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    _assert_diff_volume_delta(env["data"], v2 - v1, abs_tol=5.0)
    pngs = _collect_png_paths(env["data"], proj, explicit_out=diff_png)
    assert len(pngs) >= 1
    validate_png(pngs[0], min_width=64, min_height=64, require_variance=True, required_hues=["green"])


def test_t3_p18_f13_print_in_place_hinge_with_f04_open_closed_configs(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F13, F04) [control-flow]: Print-in-place hinge combined with RevoluteJoint & flat_print/folded configs."""
    main_py = """from build123d import Axis, BuildPart, Compound, RevoluteJoint, RigidJoint
from subcad import assembly, config, fdm, part


@part(name="leaf_a", material="PLA", color="#2B6CB0", printable=True)
def make_leaf_a():
    with BuildPart() as p:
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, captive_cone=True, leaf="a")
        RevoluteJoint("pip_hinge", axis=Axis((0.0, 0.0, 4.0), (1.0, 0.0, 0.0)), angular_range=(0.0, 120.0))
    return p.part


@part(name="leaf_b", material="PLA", color="#48BB78", printable=True)
def make_leaf_b():
    with BuildPart() as p:
        fdm.print_in_place_hinge(length=30.0, pin_diameter=4.0, knuckles=3, captive_cone=True, leaf="b")
        RigidJoint("pip_hinge", joint_location=Axis((0.0, 0.0, 4.0), (1.0, 0.0, 0.0)).location)
    return p.part


def _assemble(angle: float):
    a = make_leaf_a()
    b = make_leaf_b()
    a.joints["pip_hinge"].connect_to(b.joints["pip_hinge"], angle=angle)
    return Compound(children=[a, b])


@assembly(name="pip_hinge_cfg_asm")
def make_default():
    return _assemble(0.0)


@config("flat_print", description="Flat 0 deg print-in-place orientation")
def cfg_flat():
    return _assemble(0.0)


@config("folded", description="Folded 90 deg articulated pose")
def cfg_folded():
    return _assemble(90.0)
"""
    proj = project_factory.create_project("t3_p18_f13_f04", main_py=main_py)

    _, scene_flat = _build_and_load_scene(cli, proj, config="flat_print")
    flat_zmax = _find_part(scene_flat, "leaf_b")["bbox"]["max"][2]
    _run_check_pass(cli, proj, sweep_joints=True, config="flat_print")

    _, scene_folded = _build_and_load_scene(cli, proj, config="folded")
    folded_zmax = _find_part(scene_folded, "leaf_b")["bbox"]["max"][2]
    assert folded_zmax > flat_zmax + 3.0

    out_3mf = proj / "exports" / "pip_flat.3mf"
    res_exp = cli.run(
        [
            "export",
            "--format",
            "3mf",
            "--config",
            "flat_print",
            "--out",
            str(out_3mf),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    validate_3mf(out_3mf, expected_parts=["leaf_a", "leaf_b"])


def test_t3_p19_f13_print_in_place_hinge_inspected_by_f20_inspect(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F13, F20) [data-flow]: Print-in-place captive-cone hinge reports watertight valid geometry in inspect."""
    main_py = """from subcad import fdm, part


@part(name="pip_hinge_unit", material="PLA", printable=True)
def make_hinge():
    return fdm.print_in_place_hinge(length=32.0, pin_diameter=4.0, knuckles=5, captive_cone=True)
"""
    proj = project_factory.create_project("t3_p19_f13_f20", main_py=main_py)
    _build_and_load_scene(cli, proj)

    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_env = assert_envelope(insp_res, command="inspect", ok=True)
    parts = _extract_inspected_parts(insp_env["data"])
    assert len(parts) >= 1
    assert all(p["is_watertight"] is True for p in parts)
    total_vol = sum(float(p["volume_mm3"]) for p in parts)
    assert total_vol > 200.0
    bmin = [min(float(p["bbox"]["min"][i]) for p in parts) for i in range(3)]
    bmax = [max(float(p["bbox"]["max"][i]) for p in parts) for i in range(3)]
    assert max(bmax[i] - bmin[i] for i in range(3)) == pytest.approx(32.0, abs=1.5)

    _run_check_pass(cli, proj)


def test_t3_p20_f14_bd_warehouse_gears_and_bearings_in_f03_assembly_joints(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F14, F03) [data-flow]: bd_warehouse gears & 608 bearing compose inside @assembly with RevoluteJoint."""
    main_py = """from bd_warehouse.gear import SpurGear
from build123d import Align, Axis, Box, BuildPart, Compound, Location, Locations, RevoluteJoint, RigidJoint
from subcad import assembly, hardware, part


@part(name="carrier_plate", material="PLA", color="#2B6CB0", printable=True)
def make_carrier():
    with BuildPart() as p:
        Box(76.0, 34.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("pointer_spin", axis=Axis((0.0, 0.0, 15.5), (0.0, 0.0, 1.0)), angular_range=(0.0, 360.0))
    return p.part


@part(name="sun_gear", material="PETG", color="#48BB78", printable=True)
def make_sun():
    return SpurGear(
        module=1.5,
        tooth_count=12,
        pressure_angle=20.0,
        thickness=6.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((0.0, 0.0, 6.5)))


@part(name="planet_gear", material="PETG", color="#ED8936", printable=True)
def make_planet():
    return SpurGear(
        module=1.5,
        tooth_count=12,
        pressure_angle=20.0,
        thickness=6.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).located(Location((18.0, 0.0, 6.5), (0.0, 0.0, 15.0)))


@part(name="bearing_608", material="Steel", color="#CBD5E0", printable=False)
def make_bearing():
    return hardware.bearing("608").located(Location((-25.0, 0.0, 6.5)))


@part(name="output_pointer", material="PLA", color="#ECC94B", printable=True)
def make_pointer():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 15.5)):
            Box(24.0, 6.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("pointer_spin", joint_location=Axis((0.0, 0.0, 15.5), (0.0, 0.0, 1.0)).location)
    return p.part


@assembly(name="gear_bearing_asm")
def make_asm():
    c = make_carrier()
    p = make_pointer()
    c.joints["pointer_spin"].connect_to(p.joints["pointer_spin"], angle=0.0)
    return Compound(children=[c, make_sun(), make_planet(), make_bearing(), p])
"""
    proj = project_factory.create_project("t3_p20_f14_f03", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)
    assert len(scene["parts"]) == 5
    assert _find_part(scene, "bearing_608")["printable"] is False
    assert any(j["id"] == "pointer_spin" and j["kind"] == "revolute" for j in scene["joints"])
    _run_check_pass(cli, proj, sweep_joints=True)


def test_t3_p21_f15_imported_step_stl_3mf_analyzed_by_f20_inspect(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    """Pair (F15, F20) [data-flow]: Imported STEP, binary STL, and 3MF assets match direct inspect geometry."""
    main_py = """from build123d import Compound, Location
from subcad import assembly, import_mesh, import_step, part


@part(name="step_part", material="PLA", printable=True)
def make_step():
    return import_step("assets/valid_box.step")


@part(name="stl_part", material="PETG", printable=True)
def make_stl():
    return import_mesh("assets/valid_box_binary.stl").located(Location((30.0, 0.0, 0.0)))


@part(name="threemf_part", material="PLA", printable=True)
def make_3mf():
    return import_mesh("assets/valid_box.3mf").located(Location((60.0, 0.0, 0.0)))


@assembly(name="imported_assets_asm")
def make_asm():
    return Compound(children=[make_step(), make_stl(), make_3mf()])
"""
    proj = project_factory.create_project(
        "t3_p21_f15_f20",
        main_py=main_py,
        extra_files={
            "assets/valid_box.step": _asset_bytes(fixtures_dir, "valid_box.step"),
            "assets/valid_box_binary.stl": _asset_bytes(fixtures_dir, "valid_box_binary.stl"),
            "assets/valid_box.3mf": _asset_bytes(fixtures_dir, "valid_box.3mf"),
        },
    )

    for rel, expected_vol in (
        ("assets/valid_box.step", 3000.0),
        ("assets/valid_box_binary.stl", 1000.0),
        ("assets/valid_box.3mf", 1000.0),
    ):
        res_asset = cli.run(["inspect", rel, "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(res_asset, EXIT_OK)
        env_asset = assert_envelope(res_asset, command="inspect", ok=True)
        ip = _extract_inspected_parts(env_asset["data"])[0]
        assert ip["is_watertight"] is True
        assert ip["volume_mm3"] == pytest.approx(expected_vol, rel=0.05)

    _build_and_load_scene(cli, proj)
    res_asm = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_asm, EXIT_OK)
    env_asm = assert_envelope(res_asm, command="inspect", ok=True)
    parts = {p.get("name") or p.get("id"): p for p in _extract_inspected_parts(env_asm["data"])}
    assert {"step_part", "stl_part", "threemf_part"}.issubset(parts.keys())
    assert parts["step_part"]["volume_mm3"] == pytest.approx(3000.0, rel=0.05)
    assert parts["stl_part"]["volume_mm3"] == pytest.approx(1000.0, rel=0.05)
    assert parts["threemf_part"]["volume_mm3"] == pytest.approx(1000.0, rel=0.05)


def test_t3_p22_f15_imported_reference_step_checked_for_collision_by_f21_check(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    """Pair (F15, F21) [control-flow]: Non-printable imported STEP skips DFM while participating in check collision."""
    template = """from build123d import Align, Box, Compound, Location
from subcad import assembly, import_step, part


@part(name="cradle", material="PLA", printable=True)
def make_cradle():
    outer = Box(28.0, 23.0, 12.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((-4.0, -4.0, 0.0)))
    pocket = Box(21.0, 16.0, 11.0, align=(Align.MIN, Align.MIN, Align.MIN)).located(Location((-0.5, -0.5, 2.0)))
    return outer - pocket


@part(name="ref_motor", material="Aluminum", color="#A0AEC0", printable=False)
def make_motor():
    return import_step("assets/motor.step").located(Location(({x_off}, 0.0, 2.5)))


@assembly(name="cradle_step_asm")
def make_asm():
    return Compound(children=[make_cradle(), make_motor()])
"""
    proj = project_factory.create_project(
        "t3_p22_f15_f21",
        main_py=template.format(x_off=0.0),
        extra_files={"assets/motor.step": _asset_bytes(fixtures_dir, "valid_box.step")},
    )
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)

    (proj / "main.py").write_text(template.format(x_off=-2.0), encoding="utf-8")
    _build_and_load_scene(cli, proj)
    res_bad = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed(
        res_bad,
        expect_collision=True,
        part_name="ref_motor",
        keywords=("collision", "interference", "overlap"),
    )


def test_t3_p23_f16_warm_worker_recovers_after_error_and_rebuilds_f19_cache(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F16, F19) [control-flow]: Warm worker recovers from exception in submodule and rebuilds .cad/build_cache."""
    main_py = """from subcad import part
from parts.sub import make_sub_box


@part(name="mod_box", material="PLA", printable=True)
def build_mod():
    return make_sub_box()
"""
    sub_v1 = """from build123d import Align, Box


def make_sub_box():
    return Box(12.0, 10.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    sub_err = """def make_sub_box():
    return 1 / 0
"""
    sub_v2 = """from build123d import Align, Box


def make_sub_box():
    return Box(22.0, 10.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
"""
    proj = project_factory.create_project(
        "t3_p23_f16_f19",
        main_py=main_py,
        extra_files={"parts/__init__.py": "", "parts/sub.py": sub_v1},
    )
    _, s1 = _build_and_load_scene(cli, proj)
    assert _find_part(s1, "mod_box")["volume_mm3"] == pytest.approx(600.0, abs=1.0)

    (proj / "parts" / "sub.py").write_text(sub_err, encoding="utf-8")
    res_err = cli.run(["build", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_err, EXIT_FAIL)
    env_err = _assert_failed_envelope(res_err, command="build")
    assert env_err["error"].get("line") is not None
    assert "ZeroDivisionError" in (
        (env_err["error"].get("traceback") or "") + env_err["error"]["message"]
    )

    (proj / "parts" / "sub.py").write_text(sub_v2, encoding="utf-8")
    t0 = time.monotonic()
    _, s2 = _build_and_load_scene(cli, proj, timeout=30.0)
    assert (time.monotonic() - t0) < 15.0
    p2 = _find_part(s2, "mod_box")
    assert p2["volume_mm3"] == pytest.approx(1100.0, abs=1.0)
    scmb = validate_scmb_mesh(proj / ".cad" / "build_cache" / p2["mesh_bin"], require_dfm_flags=True)
    assert scmb.bbox_max[0] - scmb.bbox_min[0] == pytest.approx(22.0, abs=0.2)


@pytest.mark.sandbox
def test_t3_p24_f16_warm_worker_enforces_f33_sandbox_and_survives_violation(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_project: Path,
) -> None:
    """Pair (F16, F33) [control-flow]: Sandbox violation kills untrusted build cleanly without breaking valid worker builds."""
    untrusted = project_factory.copy_fixture("sandbox_untrusted/network_egress")
    res_bad = cli.run(["build", "--dir", str(untrusted), "--json"], cwd=untrusted, timeout=20.0)
    assert_exit_code(res_bad, EXIT_SANDBOX)
    _assert_failed_envelope(
        res_bad,
        command="build",
        expected_codes=("SANDBOX_VIOLATION", "SANDBOX_TIMEOUT", "SANDBOX_OOM"),
    )
    assert not (untrusted / ".cad" / "build_cache" / "scene.json").exists()

    _, scene_ok = _build_and_load_scene(cli, tmp_project)
    assert len(scene_ok["parts"]) >= 1


def test_t3_p25_f17_init_project_workflow_matches_f26_guide_and_builds(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    """Pair (F17, F26) [data-flow]: subcad init scaffold matches subcad guide workflow/sdk and passes build/check/export."""
    proj = tmp_path / "guided_init_proj"
    res_init = cli.run(["init", str(proj), "--json"], cwd=tmp_path)
    assert_exit_code(res_init, EXIT_OK)
    assert_envelope(res_init, command="init", ok=True)
    assert (proj / "AGENTS.md").read_text(encoding="utf-8") == (proj / "CLAUDE.md").read_text(
        encoding="utf-8"
    )
    assert (proj / ".cad" / "snapshots").is_dir()

    for topic in ("workflow", "sdk"):
        res_g = cli.run(["guide", topic, "--json"], cwd=proj)
        assert_exit_code(res_g, EXIT_OK)
        env_g = assert_envelope(res_g, command="guide", ok=True)
        assert env_g["data"]["topic"] == topic
        assert isinstance(env_g["data"]["content"], str) and len(env_g["data"]["content"]) > 40

    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)
    out_3mf = proj / "exports" / "starter.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    validate_3mf(out_3mf)


def test_t3_p26_f17_init_gitignore_keeps_f31_cad_snapshots_clean_under_git(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    """Pair (F17, F31) [shared-state]: subcad init .gitignore keeps .cad/snapshots untracked while Git diff works."""
    proj = tmp_path / "git_init_snaps"
    res_init = cli.run(["init", str(proj), "--json"], cwd=tmp_path)
    assert_exit_code(res_init, EXIT_OK)
    assert ".cad/" in (proj / ".gitignore").read_text(encoding="utf-8")

    project_factory.init_git(proj, message="init commit")
    _, s1 = _build_and_load_scene(cli, proj)
    v1 = sum(p["volume_mm3"] for p in s1["parts"])
    assert _run_git(proj, ["status", "--porcelain"]).stdout.strip() == ""

    (proj / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="base_plate", material="PLA", color="#2B6CB0", printable=True)
def build_plate():
    return Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    project_factory.commit_all(proj, "v2 resize")
    _, s2 = _build_and_load_scene(cli, proj)
    v2 = sum(p["volume_mm3"] for p in s2["parts"])
    assert _run_git(proj, ["status", "--porcelain"]).stdout.strip() == ""
    assert len(_snapshot_dirs(proj)) == 2

    res_diff = cli.run(["diff", "HEAD~1", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_diff, EXIT_OK)
    env_diff = assert_envelope(res_diff, command="diff", ok=True)
    _assert_diff_volume_delta(env_diff["data"], v2 - v1, abs_tol=10.0)


@pytest.mark.desktop
def test_t3_p27_f18_open_launches_and_focuses_f27_desktop_viewer_modes(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
    tmp_path: Path,
) -> None:
    """Pair (F18, F27) [control-flow]: subcad open launches/focuses single window and DesktopBridge exercises 4 modes."""
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    pid: int | None = None
    try:
        r1 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r1, EXIT_OK)
        e1 = assert_envelope(r1, command="open", ok=True)
        assert e1["data"]["action"] == "launched"
        pid = e1["data"]["pid"]
        assert isinstance(pid, int) and pid > 0
        assert sock_path.exists()

        r2 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r2, EXIT_OK)
        e2 = assert_envelope(r2, command="open", ok=True)
        assert e2["data"]["action"] == "focused"
        assert e2["data"]["pid"] == pid
    finally:
        _terminate_pid(pid, sock_path)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        shots: list[bytes] = []
        for mode in ("assembled", "exploded", "solo", "print_plate"):
            if mode == "exploded":
                bridge.set_mode(mode, explode_factor=1.5, via_hotkey=True)
            elif mode == "solo":
                bridge.set_mode(mode, solo_part="lid", via_hotkey=True)
            else:
                bridge.set_mode(mode, via_hotkey=True)
            st = bridge.get_state()
            assert st["mode"] == mode
            shot = bridge.screenshot(tmp_path / f"t3_p27_{mode}.png")
            validate_png(shot, min_width=128, min_height=128, require_variance=True)
            shots.append(shot.read_bytes())
        assert len(set(shots)) == 4


def test_t3_p28_f19_build_populates_f31_immutable_snapshots_and_metrics(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    """Pair (F19, F31) [shared-state]: Successful builds write immutable snapshots; failed builds never corrupt history."""
    _build_and_load_scene(cli, tmp_project)
    snaps1 = _snapshot_dirs(tmp_project)
    assert len(snaps1) == 1
    snap1_dir = snaps1[0]
    snap1_scene = (snap1_dir / "scene.json").read_bytes()
    snap1_metrics_path = snap1_dir / "metrics.json"
    assert snap1_metrics_path.is_file()
    snap1_metrics = snap1_metrics_path.read_bytes()

    (tmp_project / "main.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    res_bad = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res_bad, EXIT_FAIL)
    _assert_failed_envelope(res_bad, command="build")
    assert _snapshot_dirs(tmp_project) == snaps1
    assert (snap1_dir / "scene.json").read_bytes() == snap1_scene
    assert snap1_metrics_path.read_bytes() == snap1_metrics

    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    _build_and_load_scene(cli, tmp_project)
    snaps2 = _snapshot_dirs(tmp_project)
    assert len(snaps2) == 2
    assert (snap1_dir / "scene.json").read_bytes() == snap1_scene
    assert snap1_metrics_path.read_bytes() == snap1_metrics
    newest = next(s for s in snaps2 if s != snap1_dir)
    assert (newest / "metrics.json").is_file()
    assert (newest / "metrics.json").read_bytes() != snap1_metrics


def test_t3_p29_f21_dfm_and_collision_flags_rendered_by_f22_overlays(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F21, F22) [shared-state]: DFM overhang and static collision flags flow via SCMB into render overlays."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="overhang_base", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((17.5, 0.0, 14.0)):
            Box(15.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@part(name="collider", material="PETG", color="#48BB78", printable=True)
def make_collider():
    with BuildPart() as p:
        with Locations((5.0, 0.0, 0.0)):
            Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="dfm_col_overlay_asm")
def make_asm():
    return Compound(children=[make_base(), make_collider()])
"""
    proj = project_factory.create_project("t3_p29_f21_f22", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj)

    res_chk = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed(
        res_chk,
        expected_kinds=("overhang",),
        expect_collision=True,
        keywords=("overhang", "collision"),
    )

    base_scmb = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene, "overhang_base")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert base_scmb.dfm_counts["overhang"] > 0
    assert base_scmb.dfm_counts["collision"] > 0

    plain_iso_png = proj / "plain_iso.png"
    plain_bottom_png = proj / "plain_bottom.png"
    dfm_png = proj / "dfm_overlay.png"
    col_png = proj / "col_overlay.png"

    rendered_paths: dict[str, Path] = {}
    for label, args, target_png, req_hues in (
        ("plain_iso", ["render", "--views", "iso", "--overlay", "none", "--out", str(plain_iso_png)], plain_iso_png, None),
        ("plain_bottom", ["render", "--views", "bottom", "--overlay", "none", "--out", str(plain_bottom_png)], plain_bottom_png, None),
        ("dfm", ["render", "--views", "bottom", "--overlay", "dfm", "--out", str(dfm_png)], dfm_png, ["red"]),
        ("col", ["render", "--views", "iso", "--overlay", "collision", "--out", str(col_png)], col_png, ["red"]),
    ):
        r = cli.run([*args, "--width", "512", "--height", "512", "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(r, EXIT_OK)
        e = assert_envelope(r, command="render", ok=True)
        paths = _collect_png_paths(e["data"], proj, explicit_out=target_png)
        assert len(paths) >= 1
        validate_png(paths[0], min_width=512, min_height=512, require_variance=True, required_hues=req_hues)
        rendered_paths[label] = paths[0]

    assert rendered_paths["dfm"].read_bytes() != rendered_paths["plain_bottom"].read_bytes()
    assert rendered_paths["col"].read_bytes() != rendered_paths["plain_iso"].read_bytes()


def test_t3_p30_f22_render_views_and_f23_visual_diff_highlight_geometry_edits(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F22, F23) [data-flow]: Geometry shift + bore cut changes render PNG and renders red/green visual diff."""
    v1_py = """from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="block", material="PLA", color="#2B6CB0", printable=True)
def make_block():
    with BuildPart() as p:
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
"""
    v2_py = """from build123d import Align, Box, BuildPart, Cylinder, Locations, Mode
from subcad import part


@part(name="block", material="PLA", color="#2B6CB0", printable=True)
def make_block():
    with BuildPart() as p:
        with Locations((17.5, 10.0, 0.0)):
            Box(25.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Cylinder(radius=3.0, height=10.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
"""
    proj = project_factory.create_project("t3_p30_f22_f23", main_py=v1_py)
    _build_and_load_scene(cli, proj)
    v1_png = proj / "render_v1.png"
    r1 = cli.run(
        ["render", "--views", "iso", "--width", "512", "--height", "512", "--out", str(v1_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(r1, EXIT_OK)
    p1 = _collect_png_paths(assert_envelope(r1, command="render", ok=True)["data"], proj, explicit_out=v1_png)
    assert len(p1) >= 1
    validate_png(p1[0], min_width=512, min_height=512, require_variance=True)

    (proj / "main.py").write_text(v2_py, encoding="utf-8")
    _build_and_load_scene(cli, proj)
    v2_png = proj / "render_v2.png"
    r2 = cli.run(
        ["render", "--views", "iso", "--width", "512", "--height", "512", "--out", str(v2_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(r2, EXIT_OK)
    p2 = _collect_png_paths(assert_envelope(r2, command="render", ok=True)["data"], proj, explicit_out=v2_png)
    assert len(p2) >= 1
    validate_png(p2[0], min_width=512, min_height=512, require_variance=True)
    assert p1[0].read_bytes() != p2[0].read_bytes()

    diff_png = proj / "diff_v1_v2.png"
    rd = cli.run(
        ["diff", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(rd, EXIT_OK)
    env_d = assert_envelope(rd, command="diff", ok=True)
    expected_delta = (25.0 * 20.0 * 10.0 - math.pi * 9.0 * 10.0) - 4000.0
    _assert_diff_volume_delta(env_d["data"], expected_delta, abs_tol=15.0)
    dp = _collect_png_paths(env_d["data"], proj, explicit_out=diff_png)
    assert len(dp) >= 1
    validate_png(dp[0], min_width=64, min_height=64, require_variance=True, required_hues=["red", "green"])


@pytest.mark.desktop
def test_t3_p31_f29_viewer_spatial_comments_roundtrip_with_f24_cli_list_resolve(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
) -> None:
    """Pair (F24, F29) [shared-state]: Viewer spatial comments sync via .cad/comments.json with CLI list/resolve."""
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "base",
            [-20.0, -30.0, 11.0],
            [0.0, -1.0, 0.0],
            "Reinforce USB wall",
            semantic_face_tag="usb_wall",
        )
        bridge.create_comment(
            "lid",
            [0.0, 0.0, 25.0],
            [0.0, 0.0, 1.0],
            "Increase lid rib stiffness",
            semantic_face_tag="lid_top",
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        assert len(parsed["comments"]) == 2

        prompt = bridge.copy_prompt()
        assert ".cad/comments.json" in prompt
        assert "subcad comments list" in prompt
        assert "usb_wall" in prompt
        assert "lid_top" in prompt

        bridge.set_camera([115.0, -85.0, 68.0], [0.0, 0.0, 12.0])
        cam_before = bridge.get_camera()
        prev_reloads = bridge.get_state()["reload_count"]

        res_list = cli.run(["comments", "list", "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(res_list, EXIT_OK)
        env_list = assert_envelope(res_list, command="comments list", ok=True)
        assert env_list["data"]["open_count"] == 2
        assert [c["id"] for c in env_list["data"]["comments"]] == [1, 2]

        res_resolve = cli.run(
            ["comments", "resolve", "1", "--note", "Fixed wall thickness", "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res_resolve, EXIT_OK)
        assert_envelope(res_resolve, command="comments resolve", ok=True)

        reloaded = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        assert reloaded["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)
        assert reloaded["camera"]["target"] == pytest.approx(cam_before["target"], abs=1e-3)
        open_in_viewer = [c for c in reloaded["comments"] if c["status"] == "open"]
        assert len(open_in_viewer) == 1

        res_resolved = cli.run(
            ["comments", "list", "--status", "resolved", "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res_resolved, EXIT_OK)
        env_resolved = assert_envelope(res_resolved, command="comments list", ok=True)
        assert [c["id"] for c in env_resolved["data"]["comments"]] == [1]


def test_t3_p32_f30_cad_toml_export_bed_and_spacing_drive_f25_multiplate_3mf(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Pair (F25, F30) [data-flow]: cad.toml bed, part_spacing, plate_gap, and default_format drive multi-plate 3MF."""
    main_py = """from build123d import Align, Box, Compound, Location
from subcad import assembly, part


def _block(name: str, x: float, y: float):
    @part(name=name, material="PLA", color="#2B6CB0", printable=True)
    def _p():
        return Box(58.0, 58.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((x, y, 0.0)))
    return _p()


@assembly(name="multiplate_blocks")
def make_asm():
    return Compound(children=[
        _block("p1", -70.0, -70.0),
        _block("p2", 70.0, -70.0),
        _block("p3", -70.0, 70.0),
        _block("p4", 70.0, 70.0),
    ])
"""
    proj = project_factory.create_project(
        "t3_p32_f25_f30",
        cad_toml={
            "project_name": "small_bed_pack",
            "bed": [120.0, 120.0, 150.0],
            "part_spacing": 10.0,
            "plate_gap": 6.0,
            "default_format": "3mf",
        },
        main_py=main_py,
    )
    _build_and_load_scene(cli, proj)

    out_3mf = proj / "exports" / "packed.3mf"
    # Omit --format to verify export.default_format from cad.toml is honored
    res = cli.run(["export", "--out", str(out_3mf), "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="export", ok=True)
    info = validate_3mf(out_3mf, expected_parts=["p1", "p2", "p3", "p4"])
    assert info.plate_count >= 2


@pytest.mark.desktop
def test_t3_p33_f27_modes_and_configs_compose_with_f28_hotbar_section_and_joints(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
    tmp_path: Path,
) -> None:
    """Pair (F27, F28) [shared-state]: Viewing modes & named configs compose with hotbar section, X-ray, and joints."""
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_config("open")
        bridge.toggle_hotbar(via_hotkey=True)
        bridge.set_section(True, axis="z", offset=12.0, via_hotkey=True)
        bridge.set_xray(True, via_hotkey=True)
        bridge.set_joint("lid_hinge", 45.0)

        st1 = bridge.get_state()
        assert st1["active_config"] == "open"
        assert st1["hotbar_visible"] is True
        assert st1["section"]["enabled"] is True
        assert st1["xray"]["enabled"] is True
        assert st1["joints"]["lid_hinge"] == pytest.approx(45.0)
        assert st1["collisions"] == []

        shot1 = bridge.screenshot(tmp_path / "t3_p33_composed.png")
        validate_png(shot1, min_width=128, min_height=128, require_variance=True)

        bridge.set_mode("print_plate", via_hotkey=True)
        st2 = bridge.get_state()
        assert st2["mode"] == "print_plate"
        shot2 = bridge.screenshot(tmp_path / "t3_p33_plate.png")
        validate_png(shot2, min_width=128, min_height=128, require_variance=True)
        assert shot1.read_bytes() != shot2.read_bytes()


@pytest.mark.desktop
def test_t3_p34_f28_measurement_and_joint_pose_captured_by_f29_spatial_pin(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
) -> None:
    """Pair (F28, F29) [data-flow]: Interactive joint poses and hole measurement precede spatial comment pin capture."""
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("lid_hinge", 60.0)
        bridge.set_joint("latch_slide", 4.0)
        meas = bridge.measure_hole("base", hole_index=0)
        st_m = meas["state"] if isinstance(meas.get("state"), dict) else bridge.get_state()
        diam = st_m.get("measure", {}).get("hole_diameter_mm")
        assert isinstance(diam, (int, float)) and diam > 0.0

        bridge.create_comment(
            "lid",
            [0.0, 0.0, 25.0],
            [0.0, 0.0, 1.0],
            "Clearance checked at 60 deg hinge & 4 mm latch",
            semantic_face_tag="lid_top",
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        c0 = parsed["comments"][0]
        assert c0["joint_values"]["lid_hinge"] == pytest.approx(60.0, abs=0.5)
        assert c0["joint_values"]["latch_slide"] == pytest.approx(4.0, abs=0.5)
        assert c0["camera_state"]["fov"] > 0.0


@pytest.mark.sandbox
def test_t3_p35_f32_fresh_uv_provisioning_outside_sandbox_enforces_f33_sandbox_on_build(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    """Pair (F32, F33) [control-flow]: Fresh uv provisioning succeeds outside sandbox while script runs jailed inside."""
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "fresh_rt_sandbox"
    env = {"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)}

    untrusted = project_factory.copy_fixture("sandbox_untrusted/fs_read_outside")
    res_bad = cli.run(["build", "--dir", str(untrusted), "--json"], cwd=untrusted, env=env, timeout=180.0)
    assert_exit_code(res_bad, EXIT_SANDBOX)
    _assert_failed_envelope(res_bad, command="build", expected_codes=("SANDBOX_VIOLATION",))

    stamp_path = rt_dir / "venv" / ".subcad-runtime-stamp.json"
    assert stamp_path.is_file()
    stamp1 = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert stamp1["python_version"].startswith("3.12.")
    assert {"build123d", "bd_warehouse"}.issubset({p.lower() for p in stamp1["packages"]})

    _, scene = _build_and_load_scene(cli, tmp_project, env=env, timeout=60.0)
    assert len(scene["parts"]) >= 1
    stamp2 = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert stamp2["provisioned_at"] == stamp1["provisioned_at"]


def test_t3_p36_f26_offline_guide_independent_of_f32_runtime_provisioning(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    """Pair (F26, F32) [control-flow]: Offline subcad guide runs without uv/runtime; subsequent build provisions."""
    rt_dir = tmp_path / "deferred_rt"
    bad_uv = tmp_path / "nonexistent_uv"
    guide_res = cli.run(
        ["guide", "fdm", "--json"],
        cwd=tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(bad_uv)},
    )
    assert_exit_code(guide_res, EXIT_OK)
    guide_env = assert_envelope(guide_res, command="guide", ok=True)
    assert guide_env["data"]["topic"] == "fdm"
    assert not rt_dir.exists()

    uv_bin = _find_uv_bin()
    _build_and_load_scene(
        cli,
        tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)},
        timeout=180.0,
    )
    assert (rt_dir / "venv" / ".subcad-runtime-stamp.json").is_file()
