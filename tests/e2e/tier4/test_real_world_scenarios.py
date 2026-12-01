"""Tier 4 real-world FDM application workload scenarios for subcad.

Implements all 17 end-to-end multi-feature scenarios (#1-#17) specified in
``TEST_INFRA.md § Real-World Application Scenarios (Tier 4)``.

Strictly opaque-box: exercises ``subcad`` CLI, ``ProjectFactory``,
``validators``, and ``DesktopBridge`` without ever importing ``subcad``,
``subcad_worker``, ``build123d``, ``OCP``, ``cadquery``, ``unittest``, or
``mock`` in the pytest runner process.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
import uuid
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
)
from harness.project_gen import _clean_git_env

pytestmark = pytest.mark.tier4


# ---------------------------------------------------------------------------
# Shared Opaque-Box Helpers
# ---------------------------------------------------------------------------


def _stripped_error_text(err: dict[str, Any]) -> str:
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
    scene = validate_scene_json(
        proj / ".cad" / "build_cache" / "scene.json", check_meshes=check_meshes
    )
    return env_json, scene


def _find_part(scene: dict[str, Any], name: str) -> dict[str, Any]:
    for part in scene["parts"]:
        if part.get("name") == name or part.get("id") == name:
            return part
    raise AssertionError(
        f"Part {name!r} not found in scene parts: {[p.get('name') for p in scene['parts']]}"
    )


def _extract_inspected_parts(data: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(data.get("parts"), list) and data["parts"]:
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
    if not isinstance(dfm, dict) or not isinstance(dfm.get("passed"), bool):
        raise AssertionError(f"Check summary missing boolean 'passed' field in data={data!r}")
    issues = dfm.get("issues") if dfm.get("issues") is not None else data.get("issues")
    collisions = (
        data.get("collisions") if data.get("collisions") is not None else dfm.get("collisions")
    )
    if not isinstance(issues, list) or not isinstance(collisions, list):
        raise AssertionError(f"Check payload missing issues/collisions lists: {data!r}")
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
    assert dfm["passed"] is True, f"Expected passed=True, got {env['data']!r}"
    assert collisions == [], f"Expected zero collisions, got {collisions!r}"
    errors = [i for i in issues if str(i.get("severity", "error")).lower() == "error"]
    assert errors == [], f"Expected zero error-severity issues, got {errors!r}"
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
                f"Expected non-empty collision details in {data!r}"
            )
            if expect_sweep_collision:
                assert col_list and any(
                    c.get("is_sweep") is True for c in col_list if isinstance(c, dict)
                ), f"Expected is_sweep=True in {col_list!r}"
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
                f"Expected non-empty issues for kinds={tuple(expected_kinds)!r}, got {data!r}"
            )
            matching = [
                i for i in issue_list if isinstance(i, dict) and i.get("kind") in expected_kinds
            ]
            assert matching, f"Expected kind in {tuple(expected_kinds)!r}, got {issue_list!r}"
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


def _assert_diff_positive_volume(data: dict[str, Any]) -> float:
    for container in (data, data.get("summary"), data.get("deltas")):
        if isinstance(container, dict):
            for key in ("volume_delta_mm3", "volume_delta"):
                val = container.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    assert float(val) > 0.0, f"Expected positive volume delta, got {val}"
                    return float(val)
    parts = data.get("parts")
    if isinstance(parts, list) and parts:
        deltas = [
            float(p[k])
            for p in parts
            if isinstance(p, dict)
            for k in ("volume_delta_mm3", "volume_delta")
            if isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool)
        ]
        if deltas:
            total = sum(deltas)
            assert total > 0.0, f"Expected positive summed volume delta, got {total}"
            return total
    raise AssertionError(f"Expected concrete volume_delta in diff data={data!r}")


def _snapshot_dirs(proj: Path) -> list[Path]:
    snap_root = proj / ".cad" / "snapshots"
    if not snap_root.is_dir():
        return []
    return sorted(p for p in snap_root.iterdir() if p.is_dir())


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


def _resolve_active_runtime_dir() -> Path:
    rt_env = os.environ.get("SUBCAD_RUNTIME_DIR")
    if rt_env:
        return Path(rt_env)
    data_env = os.environ.get("SUBCAD_DATA_DIR")
    if data_env:
        return Path(data_env) / "subcad" / "runtime"
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "subcad" / "runtime"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "subcad" / "runtime"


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
    raise AssertionError("No executable `uv` binary found on host")


def _generate_box_step_bytes(name: str, dx: float, dy: float, dz: float) -> bytes:
    """Deterministically generate a valid AP214 MANIFOLD_SOLID_BREP STEP box [0..dx]x[0..dy]x[0..dz]."""
    text = f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('subcad {name} {dx}x{dy}x{dz}'),'2;1');
FILE_NAME('{name}.step','2026-12-01T00:00:00',('subcad'),('subcad-e2e'),'subcad','subcad','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 3 1 1 1 }}'));
ENDSEC;
DATA;
#1 = APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2010,#2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = PRODUCT_CONTEXT('part definition',#2,'mechanical');
#4 = PRODUCT('{name}','{name}','',(#3));
#5 = PRODUCT_DEFINITION_FORMATION('1','',#4);
#6 = PRODUCT_DEFINITION_CONTEXT('part definition',#2,'design');
#7 = PRODUCT_DEFINITION('design','',#5,#6);
#8 = PRODUCT_DEFINITION_SHAPE('','',#7);
#9 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );
#11 = ( NAMED_UNIT(*) SOLID_ANGLE_UNIT() );
#12 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#9,'distance_accuracy_value','confusion accuracy');
#13 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11)) REPRESENTATION_CONTEXT('Context3D','3D Context') );
#14 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#15 = DIRECTION('',(0.0,0.0,1.0));
#16 = DIRECTION('',(1.0,0.0,0.0));
#17 = AXIS2_PLACEMENT_3D('',#14,#15,#16);
#20 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#21 = CARTESIAN_POINT('',({dx:.3f},0.0,0.0));
#22 = CARTESIAN_POINT('',({dx:.3f},{dy:.3f},0.0));
#23 = CARTESIAN_POINT('',(0.0,{dy:.3f},0.0));
#24 = CARTESIAN_POINT('',(0.0,0.0,{dz:.3f}));
#25 = CARTESIAN_POINT('',({dx:.3f},0.0,{dz:.3f}));
#26 = CARTESIAN_POINT('',({dx:.3f},{dy:.3f},{dz:.3f}));
#27 = CARTESIAN_POINT('',(0.0,{dy:.3f},{dz:.3f}));
#30 = VERTEX_POINT('',#20);
#31 = VERTEX_POINT('',#21);
#32 = VERTEX_POINT('',#22);
#33 = VERTEX_POINT('',#23);
#34 = VERTEX_POINT('',#24);
#35 = VERTEX_POINT('',#25);
#36 = VERTEX_POINT('',#26);
#37 = VERTEX_POINT('',#27);
#40 = DIRECTION('',(1.0,0.0,0.0));
#41 = DIRECTION('',(0.0,1.0,0.0));
#42 = DIRECTION('',(-1.0,0.0,0.0));
#43 = DIRECTION('',(0.0,-1.0,0.0));
#44 = DIRECTION('',(0.0,0.0,1.0));
#45 = DIRECTION('',(0.0,0.0,-1.0));
#50 = VECTOR('',#40,1.0); #51 = LINE('',#20,#50); #52 = EDGE_CURVE('',#30,#31,#51,.T.);
#53 = VECTOR('',#41,1.0); #54 = LINE('',#21,#53); #55 = EDGE_CURVE('',#31,#32,#54,.T.);
#56 = VECTOR('',#42,1.0); #57 = LINE('',#22,#56); #58 = EDGE_CURVE('',#32,#33,#57,.T.);
#59 = VECTOR('',#43,1.0); #60 = LINE('',#23,#59); #61 = EDGE_CURVE('',#33,#30,#60,.T.);
#62 = VECTOR('',#40,1.0); #63 = LINE('',#24,#62); #64 = EDGE_CURVE('',#34,#35,#63,.T.);
#65 = VECTOR('',#41,1.0); #66 = LINE('',#25,#65); #67 = EDGE_CURVE('',#35,#36,#66,.T.);
#68 = VECTOR('',#42,1.0); #69 = LINE('',#26,#68); #70 = EDGE_CURVE('',#36,#37,#69,.T.);
#71 = VECTOR('',#43,1.0); #72 = LINE('',#27,#71); #73 = EDGE_CURVE('',#37,#34,#72,.T.);
#74 = VECTOR('',#44,1.0); #75 = LINE('',#20,#74); #76 = EDGE_CURVE('',#30,#34,#75,.T.);
#77 = VECTOR('',#44,1.0); #78 = LINE('',#21,#77); #79 = EDGE_CURVE('',#31,#35,#78,.T.);
#80 = VECTOR('',#44,1.0); #81 = LINE('',#22,#80); #82 = EDGE_CURVE('',#32,#36,#81,.T.);
#83 = VECTOR('',#44,1.0); #84 = LINE('',#23,#83); #85 = EDGE_CURVE('',#33,#37,#84,.T.);
#100 = AXIS2_PLACEMENT_3D('',#20,#45,#40); #101 = PLANE('',#100);
#102 = ORIENTED_EDGE('',*,*,#61,.F.); #103 = ORIENTED_EDGE('',*,*,#58,.F.);
#104 = ORIENTED_EDGE('',*,*,#55,.F.); #105 = ORIENTED_EDGE('',*,*,#52,.F.);
#106 = EDGE_LOOP('',(#102,#103,#104,#105)); #107 = FACE_OUTER_BOUND('',#106,.T.);
#108 = ADVANCED_FACE('',(#107),#101,.T.);
#110 = AXIS2_PLACEMENT_3D('',#24,#44,#40); #111 = PLANE('',#110);
#112 = ORIENTED_EDGE('',*,*,#64,.T.); #113 = ORIENTED_EDGE('',*,*,#67,.T.);
#114 = ORIENTED_EDGE('',*,*,#70,.T.); #115 = ORIENTED_EDGE('',*,*,#73,.T.);
#116 = EDGE_LOOP('',(#112,#113,#114,#115)); #117 = FACE_OUTER_BOUND('',#116,.T.);
#118 = ADVANCED_FACE('',(#117),#111,.T.);
#120 = AXIS2_PLACEMENT_3D('',#20,#43,#40); #121 = PLANE('',#120);
#122 = ORIENTED_EDGE('',*,*,#52,.T.); #123 = ORIENTED_EDGE('',*,*,#79,.T.);
#124 = ORIENTED_EDGE('',*,*,#64,.F.); #125 = ORIENTED_EDGE('',*,*,#76,.F.);
#126 = EDGE_LOOP('',(#122,#123,#124,#125)); #127 = FACE_OUTER_BOUND('',#126,.T.);
#128 = ADVANCED_FACE('',(#127),#121,.T.);
#130 = AXIS2_PLACEMENT_3D('',#23,#41,#42); #131 = PLANE('',#130);
#132 = ORIENTED_EDGE('',*,*,#58,.T.); #133 = ORIENTED_EDGE('',*,*,#85,.T.);
#134 = ORIENTED_EDGE('',*,*,#70,.F.); #135 = ORIENTED_EDGE('',*,*,#82,.F.);
#136 = EDGE_LOOP('',(#132,#133,#134,#135)); #137 = FACE_OUTER_BOUND('',#136,.T.);
#138 = ADVANCED_FACE('',(#137),#131,.T.);
#140 = AXIS2_PLACEMENT_3D('',#20,#42,#43); #141 = PLANE('',#140);
#142 = ORIENTED_EDGE('',*,*,#61,.T.); #143 = ORIENTED_EDGE('',*,*,#76,.T.);
#144 = ORIENTED_EDGE('',*,*,#73,.F.); #145 = ORIENTED_EDGE('',*,*,#85,.F.);
#146 = EDGE_LOOP('',(#142,#143,#144,#145)); #147 = FACE_OUTER_BOUND('',#146,.T.);
#148 = ADVANCED_FACE('',(#147),#141,.T.);
#150 = AXIS2_PLACEMENT_3D('',#21,#40,#41); #151 = PLANE('',#150);
#152 = ORIENTED_EDGE('',*,*,#55,.T.); #153 = ORIENTED_EDGE('',*,*,#82,.T.);
#154 = ORIENTED_EDGE('',*,*,#67,.F.); #155 = ORIENTED_EDGE('',*,*,#79,.F.);
#156 = EDGE_LOOP('',(#152,#153,#154,#155)); #157 = FACE_OUTER_BOUND('',#156,.T.);
#158 = ADVANCED_FACE('',(#157),#151,.T.);
#160 = CLOSED_SHELL('',(#108,#118,#128,#138,#148,#158));
#161 = MANIFOLD_SOLID_BREP('{name}',#160);
#162 = ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',(#161,#17),#13);
#163 = SHAPE_DEFINITION_REPRESENTATION(#8,#162);
ENDSEC;
END-ISO-10303-21;
"""
    return text.encode("utf-8")


# ===========================================================================
# Scenario #1: Articulated ESP32/RPi Snap-Fit Enclosure w/ Print-in-Place Hinge & Inserts
# ===========================================================================


@pytest.mark.desktop
def test_t4_s01_articulated_esp32_snap_fit_enclosure_full_pipeline(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
    e2e_port: int,
) -> None:
    """Scenario #1: Articulated ESP32 snap-fit enclosure with PIP hinge, inserts, STEP board, and desktop review."""
    template = """from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode, RevoluteJoint, RigidJoint
from subcad import assembly, config, fdm, import_step, part, tag_face, tol


@part(name="base", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def make_base():
    with BuildPart() as p:
        Box(90.0, 66.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.4)):
            Box({inner_w}, 61.2, 19.6, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for sx, sy in ((-32.0, -20.0), (32.0, -20.0), (-32.0, 20.0), (32.0, 20.0)):
            with Locations((sx, sy, 2.4)):
                Cylinder(radius=4.2, height=5.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((sx, sy, 8.0)):
                fdm.heat_set_insert("M3", depth=5.0, mode=Mode.SUBTRACT)
        with Locations(Location((0.0, -31.8, 11.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=3.2, depth=5.0, mode=Mode.SUBTRACT)
        with Locations((23.0, -35.5, 0.0)):
            Box(14.0, 5.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((23.0, -35.5, 3.0)):
            fdm.snap_fit_catch(width=6.0 + float(tol.slip) * 2.0, thickness=1.4 + float(tol.slip), undercut=0.8)
        tag_face(p.faces().filter_by(Axis.Y).sort_by(Axis.Y)[0], "usb_wall")
        tag_face(p.faces().sort_by(Axis.Z)[0], "bed_bottom")
        RevoluteJoint("lid_hinge", axis=Axis((0.0, 34.5, 22.0), (-1.0, 0.0, 0.0)), angular_range=(0.0, 110.0))
    return p.part


@part(name="lid", material="PETG", color="{lid_color}", print_orientation=(180, 0, 0), printable=True)
def make_lid():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 22.0)):
            Box(90.0, 66.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((23.0, -34.4, 22.0)):
            Box(6.0, 3.6, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((23.0, -35.5, 22.0), (180.0, 0.0, 0.0))):
            fdm.snap_fit(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
        tag_face(p.faces().sort_by(Axis.Z)[-1], "lid_top")
        RigidJoint("lid_hinge", joint_location=Axis((0.0, 34.5, 22.0), (-1.0, 0.0, 0.0)).location)
    return p.part


@part(name="pip_aux_hinge", material="PLA", color="#ED8936", print_orientation=(0, 0, 0), printable=True)
def make_aux_hinge():
    return fdm.print_in_place_hinge(length=24.0, pin_diameter=3.6, knuckles=3, captive_cone=True).located(
        Location((65.0, 0.0, 0.0))
    )


@part(name="esp32_board", material="FR4", color="#2F855A", printable=False)
def make_board():
    return import_step("assets/esp32.step").located(Location((-10.0, -7.5, 9.0)))


def _assemble(lid_angle: float = 15.0):
    b = make_base()
    l = make_lid()
    b.joints["lid_hinge"].connect_to(l.joints["lid_hinge"], angle=lid_angle)
    return Compound(label="esp32_enclosure", children=[b, l, make_aux_hinge(), make_board()])


@assembly(name="esp32_enclosure")
def make_default():
    return _assemble(15.0)


@config("open", description="Opened lid at 95 deg")
def cfg_open():
    return _assemble(95.0)


@config("closed", description="Closed lid at 0 deg")
def cfg_closed():
    return _assemble(0.0)
"""
    proj = project_factory.create_project(
        "t4_s01_esp32",
        main_py=template.format(inner_w=85.2, lid_color="#48BB78"),
        extra_files={"assets/esp32.step": _asset_bytes(fixtures_dir, "valid_box.step")},
        init_git=True,
    )
    _build_and_load_scene(cli, proj)

    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_parts = {
        p.get("name") or p.get("id"): p
        for p in _extract_inspected_parts(assert_envelope(insp_res, command="inspect", ok=True)["data"])
    }
    assert insp_parts["base"]["is_watertight"] is True
    assert {"usb_wall", "bed_bottom"}.issubset({t["name"] for t in insp_parts["base"]["semantic_tags"]})
    assert len(insp_parts["base"].get("holes", [])) >= 4

    _run_check_pass(cli, proj, sweep_joints=True)

    sec_png = proj / "s01_section.png"
    res_rnd = cli.run(
        ["render", "--views", "iso,front", "--section", "z=10", "--out", str(sec_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    sec_pngs = _collect_png_paths(
        assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=sec_png
    )
    assert len(sec_pngs) >= 2, f"Expected >=2 PNGs for iso,front render, got {sec_pngs!r}"
    for p in sec_pngs:
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    out_3mf = proj / "exports" / "esp32_enclosure.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    mf_info = validate_3mf(
        out_3mf,
        expected_parts=["base", "lid", "pip_aux_hinge"],
        excluded_parts=["esp32_board"],
    )
    assert {"PLA", "PETG"}.issubset({t.upper() for t in mf_info.filament_types})

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        for mode in ("assembled", "exploded", "solo", "print_plate"):
            if mode == "solo":
                bridge.set_mode(mode, solo_part="lid", via_hotkey=True)
            else:
                bridge.set_mode(mode, via_hotkey=True)
            assert bridge.get_state()["mode"] == mode
        bridge.set_mode("assembled", via_hotkey=True)
        bridge.set_config("open")
        assert bridge.get_state()["active_config"] == "open"
        bridge.set_config("closed")
        assert bridge.get_state()["active_config"] == "closed"
        bridge.set_joint("lid_hinge", 60.0)
        assert bridge.get_state()["joints"]["lid_hinge"] == pytest.approx(60.0)

        bridge.set_camera([125.0, -105.0, 75.0], [0.0, 0.0, 12.0])
        cam_before = bridge.get_camera()
        bridge.create_comment(
            "base",
            [0.0, -33.0, 11.0],
            [0.0, -1.0, 0.0],
            "Thicken USB wall around teardrop cutout",
            semantic_face_tag="usb_wall",
        )
        prompt = bridge.copy_prompt()
        assert ".cad/comments.json" in prompt and "usb_wall" in prompt
        prev_reloads = bridge.get_state()["reload_count"]

        (proj / "main.py").write_text(
            template.format(inner_w=83.2, lid_color="#319795"), encoding="utf-8"
        )
        _build_and_load_scene(cli, proj)
        reloaded_build = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        res_res = cli.run(
            ["comments", "resolve", "1", "--note", "Thickened USB wall to 3.4 mm", "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res_res, EXIT_OK)
        reloaded = bridge.wait_for_reload(reloaded_build["reload_count"], timeout=10.0)
        assert reloaded["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)

    diff_png = proj / "s01_diff.png"
    res_diff = cli.run(
        ["diff", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_diff, EXIT_OK)
    env_diff = assert_envelope(res_diff, command="diff", ok=True)
    _assert_diff_positive_volume(env_diff["data"])
    for p in _collect_png_paths(env_diff["data"], proj, explicit_out=diff_png):
        validate_png(p, min_width=64, min_height=64, require_variance=True)


# ===========================================================================
# Scenario #2: Planetary Gearbox w/ bd_warehouse Gears, 608 Bearings & RevoluteJoint Sweep
# ===========================================================================


@pytest.mark.desktop
def test_t4_s02_planetary_gearbox_bd_warehouse_sweep_and_viewer(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
    tmp_path: Path,
) -> None:
    """Scenario #2: Planetary gearbox with bd_warehouse SpurGears, 608 bearing, RevoluteJoint sweep & viewer."""
    main_py = """import math
from bd_warehouse.bearing import SingleRowDeepGrooveBallBearing
from bd_warehouse.gear import SpurGear
from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode, RevoluteJoint, RigidJoint
from subcad import assembly, config, hardware, interface, part, tag_face, tol


@part(name="ring_housing", material="PLA", color="#2B6CB0", printable=True)
def make_ring():
    with BuildPart() as bp:
        Cylinder(radius=34.0, height=18.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=11.0 + float(tol.tight), height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for ang in (0.0, 120.0, 240.0):
            rad = math.radians(ang)
            ex, ey = 36.0 * math.cos(rad), 36.0 * math.sin(rad)
            with Locations((ex, ey, 0.0)):
                Cylinder(radius=5.0, height=6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((ex, ey, 6.0)):
                hardware.clearance_hole("M3", depth=6.0, mode=Mode.SUBTRACT)
        tag_face(bp.faces().sort_by(Axis.Z)[0], "housing_bed_face")
        interface("bearing_seat", Location((0.0, 0.0, 0.0)))
        RevoluteJoint("output_spin", axis=Axis((0.0, 0.0, 19.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 360.0))
    ig = (
        SpurGear(module=1.5, tooth_count=36, pressure_angle=20.0, thickness=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        .scale((1.025, 1.025, 1.0))
        .located(Location((0.0, 0.0, 8.5), (0.0, 0.0, 5.0)))
    )
    return bp.part - ig


@part(name="sun_gear", material="PETG", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def make_sun():
    sun = SpurGear(module=1.5, tooth_count=12, pressure_angle=20.0, thickness=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(
        Location((0.0, 0.0, 9.0))
    )
    shaft = Cylinder(radius=4.0 - float(tol.tight), height=17.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return sun + shaft


def _make_planet(idx: int, angle_deg: float):
    @part(name=f"planet_{idx}", material="PETG", color="#ED8936", printable=True)
    def _p():
        rad = math.radians(angle_deg)
        px, py = 18.0 * math.cos(rad), 18.0 * math.sin(rad)
        return SpurGear(
            module=1.5,
            tooth_count=12,
            pressure_angle=20.0,
            thickness=8.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        ).located(Location((px, py, 9.0), (0.0, 0.0, 15.0)))
    return _p()


@part(name="bearing_608", material="Steel", color="#CBD5E0", printable=False)
def make_bearing():
    return SingleRowDeepGrooveBallBearing(size="M8-22-7", bearing_type="SKT")


@part(name="output_dial", material="PLA", color="#ECC94B", printable=True)
def make_dial():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 19.0)):
            Box(36.0, 8.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "dial_top")
        RigidJoint("output_spin", joint_location=Axis((0.0, 0.0, 19.0), (0.0, 0.0, 1.0)).location)
    return p.part


def _assemble(dial_angle: float = 0.0):
    ring = make_ring()
    dial = make_dial()
    ring.joints["output_spin"].connect_to(dial.joints["output_spin"], angle=dial_angle)
    return Compound(children=[
        ring,
        make_sun(),
        _make_planet(0, 0.0),
        _make_planet(1, 120.0),
        _make_planet(2, 240.0),
        make_bearing(),
        dial,
    ])


@assembly(name="planetary_gearbox")
def make_asm():
    return _assemble(0.0)


@config("engaged", description="Gearbox dial at 0 deg")
def cfg_engaged():
    return _assemble(0.0)


@config("rotated", description="Gearbox dial rotated 120 deg")
def cfg_rotated():
    return _assemble(120.0)
"""
    proj = project_factory.create_project("t4_s02_gearbox", main_py=main_py)
    _, scene = _build_and_load_scene(cli, proj, config="engaged")
    assert len(scene["parts"]) == 7
    assert _find_part(scene, "bearing_608")["printable"] is False
    assert {"engaged", "rotated"}.issubset(set(scene.get("configs", [])))

    insp_res = cli.run(["inspect", "--config", "rotated", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_parts = {
        p.get("name") or p.get("id"): p
        for p in _extract_inspected_parts(assert_envelope(insp_res, command="inspect", ok=True)["data"])
    }
    assert "housing_bed_face" in {t["name"] for t in insp_parts["ring_housing"]["semantic_tags"]}
    _run_check_pass(cli, proj, sweep_joints=True, config="engaged")

    out_3mf = proj / "exports" / "gearbox.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    validate_3mf(
        out_3mf,
        expected_parts=["ring_housing", "sun_gear", "planet_0", "planet_1", "planet_2", "output_dial"],
        excluded_parts=["bearing_608"],
    )

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("output_spin", 120.0)
        st1 = bridge.get_state()
        assert st1["collisions"] == []
        s1 = bridge.screenshot(tmp_path / "gearbox_120.png")
        validate_png(s1, min_width=128, min_height=128, require_variance=True)

        bridge.set_joint("output_spin", 240.0)
        st2 = bridge.get_state()
        assert st2["collisions"] == []
        s2 = bridge.screenshot(tmp_path / "gearbox_240.png")
        validate_png(s2, min_width=128, min_height=128, require_variance=True)
        assert s1.read_bytes() != s2.read_bytes()


# ===========================================================================
# Scenario #3: Linear-Rail Camera Slider w/ LinearJoint & CylindricalJoint + Multi-Plate 3MF
# ===========================================================================


def test_t4_s03_linear_rail_camera_slider_cylindrical_multiplate_3mf(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #3: Linear-rail camera slider with LinearJoint + CylindricalJoint, 608 bearings, and multi-plate 3MF."""
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, CylindricalJoint, LinearJoint, Location, Locations, Mode, RigidJoint
from subcad import assembly, config, hardware, part, tag_edge, tag_face, tol


@part(name="rail_base", material="PLA", color="#2B6CB0", printable=True)
def make_rail():
    with BuildPart() as p:
        Box(150.0, 50.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for bx in (-60.0, 60.0):
            with Locations((bx, 0.0, 3.0)):
                Cylinder(radius=11.0 + float(tol.tight), height=7.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for mx in (-35.0, 35.0):
            with Locations((mx, 18.0, 10.0)):
                hardware.counterbore_hole("M4", depth=10.0, mode=Mode.SUBTRACT)
        tag_face(p.faces().sort_by(Axis.Z)[-1], "rail_top")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "rail_edge")
        LinearJoint("carriage_slide", axis=Axis((0.0, 0.0, 12.0), (1.0, 0.0, 0.0)), linear_range=(-40.0, 40.0))
    return p.part


@part(name="carriage", material="PETG", color="#48BB78", printable=True)
def make_carriage():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 12.0)):
            Box(50.0, 50.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("carriage_slide", joint_location=Location((0.0, 0.0, 12.0)))
        CylindricalJoint(
            "pan_head",
            axis=Axis((0.0, 0.0, 24.0), (0.0, 0.0, 1.0)),
            angular_range=(0.0, 180.0),
            linear_range=(0.0, 12.0),
        )
    return p.part


@part(name="camera_plate", material="PLA", color="#ED8936", printable=True)
def make_cam_plate():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 24.0)):
            Box(50.0, 50.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("pan_head", joint_location=Axis((0.0, 0.0, 24.0), (0.0, 0.0, 1.0)).location)
    return p.part


@part(name="end_stop", material="PLA", color="#CBD5E0", printable=True)
def make_end_stop():
    return Box(40.0, 50.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(Location((0.0, 62.0, 0.0)))


@part(name="bearing_left", material="Steel", color="#A0AEC0", printable=False)
def make_b1():
    return hardware.bearing("608").located(Location((-60.0, 0.0, 3.0)))


@part(name="bearing_right", material="Steel", color="#A0AEC0", printable=False)
def make_b2():
    return hardware.bearing("608").located(Location((60.0, 0.0, 3.0)))


def _assemble(slide_pos: float, pan_angle: float, pan_lift: float):
    r = make_rail()
    c = make_carriage()
    cp = make_cam_plate()
    r.joints["carriage_slide"].connect_to(c.joints["carriage_slide"], position=slide_pos)
    c.joints["pan_head"].connect_to(cp.joints["pan_head"], angle=pan_angle, position=pan_lift)
    return Compound(children=[r, c, cp, make_end_stop(), make_b1(), make_b2()])


@assembly(name="camera_slider")
def make_default():
    return _assemble(0.0, 0.0, 0.0)


@config("centered", description="Carriage centered")
def cfg_centered():
    return _assemble(0.0, 0.0, 0.0)


@config("extended", description="Carriage extended and panned")
def cfg_extended():
    return _assemble(35.0, 90.0, 8.0)
"""
    proj = project_factory.create_project(
        "t4_s03_slider",
        cad_toml={
            "project_name": "camera_slider",
            "bed": [156.0, 105.0, 150.0],
            "part_spacing": 10.0,
            "plate_gap": 6.0,
        },
        main_py=main_py,
    )
    _build_and_load_scene(cli, proj, config="centered")
    _build_and_load_scene(cli, proj, config="extended")
    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_parts = {
        p.get("name") or p.get("id"): p
        for p in _extract_inspected_parts(assert_envelope(insp_res, command="inspect", ok=True)["data"])
    }
    assert {"rail_top", "rail_edge"}.issubset(
        {t["name"] for t in insp_parts["rail_base"]["semantic_tags"]}
    )
    _run_check_pass(cli, proj, sweep_joints=True, config="centered")

    rnd_png = proj / "slider_views.png"
    res_rnd = cli.run(
        ["render", "--views", "iso,top", "--out", str(rnd_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=rnd_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    out_3mf = proj / "exports" / "slider.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    mf_info = validate_3mf(
        out_3mf,
        expected_parts=["rail_base", "carriage", "camera_plate", "end_stop"],
        excluded_parts=["bearing_left", "bearing_right"],
    )
    assert mf_info.plate_count >= 2


# ===========================================================================
# Scenario #4: Threaded GoPro-Style Action Mount w/ FDM Threads & Teardrop Clamping Bolt
# ===========================================================================


def test_t4_s04_threaded_gopro_action_mount_teardrop_bolt(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #4: Threaded GoPro-style action mount with teardrop clamping ears, trapezoidal threads, and M5 bolt."""
    main_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, fdm, hardware, part, tag_face, tol


@part(name="mount_base", material="PLA", color="#2B6CB0", printable=True)
def make_mount():
    with BuildPart() as p:
        Box(40.0, 46.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for ex in (-4.8, 4.8):
            with Locations((ex, 0.0, 6.0)):
                Box(3.2, 16.0, 18.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, 0.0, 17.0), (0.0, 90.0, 90.0))):
            fdm.teardrop_hole(radius=2.6, depth=20.0, mode=Mode.SUBTRACT)
        with Locations((0.0, -15.5, 6.0)):
            fdm.trapezoidal_thread(diameter=12.0, pitch=2.5, length=12.0, external=True)
        tag_face(p.faces().sort_by(Axis.Z)[0], "mount_foot")
    return p.part


@part(name="clamping_knob", material="PETG", color="#48BB78", printable=True)
def make_knob():
    with BuildPart() as p:
        with Locations((45.0, 0.0, 0.0)):
            Cylinder(radius=12.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            fdm.trapezoidal_thread(
                diameter=12.0,
                pitch=2.5,
                length=8.0,
                external=False,
                clearance=tol.slip,
                mode=Mode.SUBTRACT,
            )
    return p.part


@part(name="m5_bolt", material="Steel", color="#A0AEC0", printable=False)
def make_bolt():
    return hardware.screw("M5", length=20.0).located(Location((-6.4, 0.0, 17.0), (0.0, -90.0, 0.0)))


@assembly(name="gopro_mount_asm")
def make_asm():
    return Compound(children=[make_mount(), make_knob(), make_bolt()])
"""
    proj = project_factory.create_project("t4_s04_gopro", main_py=main_py)
    _build_and_load_scene(cli, proj)

    insp_res = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(insp_res, EXIT_OK)
    insp_parts = {
        p.get("name") or p.get("id"): p
        for p in _extract_inspected_parts(assert_envelope(insp_res, command="inspect", ok=True)["data"])
    }
    assert insp_parts["mount_base"]["is_watertight"] is True
    assert "mount_foot" in {t["name"] for t in insp_parts["mount_base"]["semantic_tags"]}

    _run_check_pass(cli, proj)

    sec_png = proj / "gopro_sec.png"
    res_rnd = cli.run(
        ["render", "--views", "iso,front", "--section", "x=0", "--out", str(sec_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    sec_pngs = _collect_png_paths(
        assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=sec_png
    )
    assert len(sec_pngs) >= 2, f"Expected >=2 PNGs for iso,front render, got {sec_pngs!r}"
    for p in sec_pngs:
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    out_3mf = proj / "exports" / "gopro.3mf"
    out_step = proj / "exports" / "gopro.step"
    for fmt, out_path in (("3mf", out_3mf), ("step", out_step)):
        r = cli.run(
            ["export", "--format", fmt, "--out", str(out_path), "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(r, EXIT_OK)
    validate_3mf(out_3mf, expected_parts=["mount_base", "clamping_knob"], excluded_parts=["m5_bolt"])
    validate_step(out_step)


# ===========================================================================
# Scenario #5: Multi-Material TPU Gasket + PETG Lid + PLA Base Enclosure w/ Dual-Schema 3MF
# ===========================================================================


def test_t4_s05_multimaterial_tpu_gasket_petg_lid_pla_base_3mf(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #5: Multi-material PLA base + TPU gasket + PETG lid with dual-schema 3MF filament metadata."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, config, fdm, part, tol


@part(name="case_base", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(70.0, 50.0, 18.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Box(65.2, 45.2, 16.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for sx, sy in ((-26.0, -16.0), (26.0, -16.0), (-26.0, 16.0), (26.0, 16.0)):
            with Locations((sx, sy, 2.0)):
                Cylinder(radius=4.2, height=13.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((sx, sy, 15.0)):
                fdm.heat_set_insert("M3", depth=5.0, mode=Mode.SUBTRACT)
        with Locations((0.0, -29.0, 0.0)):
            Box(14.0, 8.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, -29.0, 3.0)):
            fdm.snap_fit_catch(width=6.0 + float(tol.slip) * 2.0, thickness=1.4 + float(tol.slip), undercut=0.8)
    return p.part


@part(name="seal_gasket", material="TPU", color="#ECC94B", printable=True)
def make_gasket():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 18.0)):
            Box(70.0, 50.0, 2.4, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Box(65.2, 45.2, 2.8, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part


@part(name="weather_lid", material="PETG", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def make_lid():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 20.4)):
            Box(70.0, 50.0, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, -27.15, 20.4)):
            Box(6.0, 5.1, 4.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((0.0, -29.0, 20.4), (180.0, 0.0, 0.0))):
            fdm.snap_fit(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
    return p.part


def _assemble(service_open: bool = False):
    lid = make_lid()
    if service_open:
        lid = lid.located(Location((85.0, 0.0, -20.4)))
    return Compound(children=[make_base(), make_gasket(), lid])


@assembly(name="multimaterial_enclosure")
def make_default():
    return _assemble(False)


@config("assembled", description="Sealed assembled stack")
def cfg_assembled():
    return _assemble(False)


@config("service_open", description="Lid removed for service")
def cfg_service_open():
    return _assemble(True)
"""
    proj = project_factory.create_project(
        "t4_s05_multimat",
        cad_toml={
            "project_name": "multimat_case",
            "material_profiles": {
                "PLA": {"tight": 0.10, "slip": 0.20, "loose": 0.35, "min_wall": 0.8},
                "PETG": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
                "TPU": {"tight": 0.10, "slip": 0.25, "loose": 0.45, "min_wall": 1.2},
            },
        },
        main_py=main_py,
    )
    _build_and_load_scene(cli, proj, config="assembled")
    _run_check_pass(cli, proj, config="assembled")
    _build_and_load_scene(cli, proj, config="service_open")

    out_3mf = proj / "exports" / "multimat.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--config", "assembled", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    info = validate_3mf(out_3mf, expected_parts=["case_base", "seal_gasket", "weather_lid"])
    assert {"PLA", "TPU", "PETG"}.issubset({t.upper() for t in info.filament_types})
    assert {"#2B6CB0", "#ECC94B", "#48BB78"}.issubset({c.upper() for c in info.filament_colours})
    assert len(set(info.extruders)) >= 3


# ===========================================================================
# Scenario #6: Modular Desk Cable Organizer w/ Cantilever Snap Clips & Git/Snapshot Diff Workflow
# ===========================================================================


def test_t4_s06_modular_desk_cable_organizer_snap_clips_git_diff(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #6: Desk cable organizer with cantilever clips, Git commits, immutable snapshots, and visual diff."""
    v1_py = """from build123d import Align, Axis, Box, BuildPart, Locations, Mode
from subcad import fdm, part, tag_face


@part(name="cable_organizer", material="PLA", color="#2B6CB0", printable=True)
def make_organizer():
    with BuildPart() as p:
        Box(80.0, 30.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for sx in (-24.0, 0.0, 24.0):
            with Locations((sx, 0.0, 6.0)):
                Box(8.0, 32.0, 7.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for cx in (-12.0, 12.0):
            with Locations((cx, -10.0, 12.0)):
                fdm.cantilever_clip(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
        tag_face(p.faces().sort_by(Axis.Z)[0], "desk_top")
    return p.part
"""
    v2_py = """from build123d import Align, Axis, Box, BuildPart, Locations, Mode
from subcad import fdm, part, tag_face


@part(name="cable_organizer", material="PLA", color="#2B6CB0", printable=True)
def make_organizer():
    with BuildPart() as p:
        Box(104.0, 30.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for sx in (-36.0, -12.0, 12.0, 36.0):
            with Locations((sx, 0.0, 6.0)):
                Box(8.0, 32.0, 7.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for cx in (-24.0, 0.0, 24.0):
            with Locations((cx, -10.0, 12.0)):
                fdm.cantilever_clip(length=10.0, width=6.0, thickness=1.4, undercut=0.8)
        tag_face(p.faces().sort_by(Axis.Z)[0], "desk_top")
    return p.part
"""
    proj = project_factory.create_project("t4_s06_cable_org", main_py=v1_py, init_git=True)
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)

    (proj / "main.py").write_text(v2_py, encoding="utf-8")
    project_factory.commit_all(proj, "Expand cable organizer to 4 slots and 3 clips")
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)

    assert _run_git(proj, ["status", "--porcelain"]).stdout.strip() == ""
    assert len(_snapshot_dirs(proj)) == 2

    rnd_png = proj / "organizer.png"
    res_rnd = cli.run(
        ["render", "--views", "iso", "--out", str(rnd_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=rnd_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    diff_png = proj / "organizer_diff.png"
    res_diff = cli.run(
        ["diff", "HEAD~1", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_diff, EXIT_OK)
    env_diff = assert_envelope(res_diff, command="diff", ok=True)
    _assert_diff_positive_volume(env_diff["data"])
    dp = _collect_png_paths(env_diff["data"], proj, explicit_out=diff_png)
    assert len(dp) >= 1
    validate_png(dp[0], min_width=64, min_height=64, require_variance=True, required_hues=["green"])


# ===========================================================================
# Scenario #7: NEMA-17 Stepper Bracket w/ Imported STEP Motor Reference (printable=False)
# ===========================================================================


def test_t4_s07_nema17_stepper_bracket_imported_step_reference(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #7: NEMA-17 bracket with 45 deg gussets, teardrop M3/pilot bores, and imported STEP motor."""
    nema_step = _generate_box_step_bytes("nema17", 42.3, 38.0, 42.3)
    main_py = """from build123d import Align, Axis, Box, BuildPart, BuildSketch, Compound, Location, Locations, Mode, Plane, Polygon, extrude
from subcad import assembly, fdm, hardware, import_step, part, tag_face


@part(name="stepper_bracket", material="PLA", color="#2B6CB0", printable=True)
def make_bracket():
    with BuildPart() as p:
        Box(54.0, 54.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, -24.0, 6.0)):
            Box(54.0, 6.0, 54.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for gx in (-24.5, 24.5):
            gplane = Plane(origin=(gx, 0.0, 0.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))
            with BuildSketch(gplane):
                Polygon([(-21.0, 6.0), (18.0, 6.0), (-21.0, 45.0)])
            extrude(amount=2.5, both=True)
        with Locations(Location((0.0, -24.0, 33.0), (90.0, 0.0, 0.0))):
            fdm.teardrop_hole(radius=11.5, depth=8.0, mode=Mode.SUBTRACT)
        for mx in (-15.5, 15.5):
            for mz in (17.5, 48.5):
                with Locations(Location((mx, -24.0, mz), (90.0, 0.0, 0.0))):
                    fdm.teardrop_hole(radius=1.75, depth=8.0, mode=Mode.SUBTRACT)
        for bx in (-18.0, 18.0):
            for by in (8.0, 20.0):
                with Locations((bx, by, 6.0)):
                    hardware.clearance_hole("M4", depth=6.0, mode=Mode.SUBTRACT)
        tag_face(p.faces().filter_by(Axis.Y).sort_by(Axis.Y)[-1], "motor_mount_face")
    return p.part


@part(name="nema17_motor", material="Steel", color="#A0AEC0", printable=False)
def make_motor():
    return import_step("assets/nema17.step").located(Location((-21.15, -20.5, 11.85)))


@assembly(name="nema17_asm")
def make_asm():
    return Compound(children=[make_bracket(), make_motor()])
"""
    proj = project_factory.create_project(
        "t4_s07_nema17",
        main_py=main_py,
        extra_files={"assets/nema17.step": nema_step},
    )
    res_asset = cli.run(["inspect", "assets/nema17.step", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_asset, EXIT_OK)
    ip_asset = _extract_inspected_parts(assert_envelope(res_asset, command="inspect", ok=True)["data"])[0]
    assert ip_asset["is_watertight"] is True
    assert ip_asset["volume_mm3"] == pytest.approx(42.3 * 38.0 * 42.3, rel=0.02)

    _build_and_load_scene(cli, proj)
    res_insp = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_insp, EXIT_OK)
    _run_check_pass(cli, proj)

    rnd_png = proj / "nema17.png"
    res_rnd = cli.run(
        ["render", "--views", "iso,right", "--out", str(rnd_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=rnd_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    out_3mf = proj / "exports" / "nema17_bracket.3mf"
    out_step = proj / "exports" / "nema17_bracket.step"
    for fmt, out_path in (("3mf", out_3mf), ("step", out_step)):
        r = cli.run(
            ["export", "--format", fmt, "--out", str(out_path), "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(r, EXIT_OK)
    validate_3mf(out_3mf, expected_parts=["stepper_bracket"], excluded_parts=["nema17_motor"])
    validate_step(out_step)


# ===========================================================================
# Scenario #8: Drybox Spool Holder w/ Bearings, bd_warehouse Fasteners & Print-Plate Orientation
# ===========================================================================


def test_t4_s08_drybox_spool_holder_bearings_fasteners_orientation(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #8: Drybox spool holder with 4x 608 bearings, M4 fasteners, and oriented roller export."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Cone, Cylinder, Location, Locations, Mode
from subcad import assembly, hardware, part, tol


@part(name="roller_frame", material="PLA", color="#2B6CB0", printable=True)
def make_frame():
    with BuildPart() as p:
        Box(130.0, 70.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for sx in (-42.0, 42.0):
            with Locations((sx, 0.0, 6.0)):
                Box(12.0, 60.0, 26.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            for sy in (-18.0, 18.0):
                with Locations(Location((sx, sy, 19.0), (0.0, 90.0, 0.0))):
                    Cylinder(radius=11.0 + float(tol.tight), height=12.4, align=(Align.CENTER, Align.CENTER, Align.CENTER), mode=Mode.SUBTRACT)
                # Open-top drop-in slot so bearing cradle prints support-free without horizontal bore overhangs
                with Locations((sx, sy, 19.0)):
                    Box(12.4, 22.0 + 2.0 * float(tol.tight), 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for mx in (-57.0, 57.0):
            with Locations((mx, 0.0, 6.0)):
                hardware.counterbore_hole("M4", depth=6.0, mode=Mode.SUBTRACT)
    return p.part


@part(name="spool_roller", material="PETG", color="#48BB78", print_orientation=(0, 90, 0), printable=True)
def make_roller():
    with BuildPart() as p:
        with Locations(Location((0.0, -18.0, 19.0), (0.0, 90.0, 0.0))):
            Cylinder(radius=4.0 - float(tol.tight), height=96.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
            Cylinder(radius=12.0, height=52.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        with Locations(Location((26.0, -18.0, 19.0), (0.0, 90.0, 0.0))):
            Cone(bottom_radius=12.0, top_radius=4.0 - float(tol.tight), height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((-26.0, -18.0, 19.0), (0.0, -90.0, 0.0))):
            Cone(bottom_radius=12.0, top_radius=4.0 - float(tol.tight), height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


def _bearing_part(idx: int, x: float, y: float):
    @part(name=f"b608_{idx}", material="Steel", color="#CBD5E0", printable=False)
    def _b():
        return hardware.bearing("608").located(Location((x - 3.5, y, 19.0), (0.0, 90.0, 0.0)))
    return _b()


def _screw_part(idx: int, x: float):
    @part(name=f"m4_screw_{idx}", material="Steel", color="#A0AEC0", printable=False)
    def _s():
        return hardware.screw("M4", length=12.0).located(Location((x, 0.0, 6.5)))
    return _s()


@assembly(name="drybox_spool_holder")
def make_asm():
    return Compound(children=[
        make_frame(),
        make_roller(),
        _bearing_part(0, -42.0, -18.0),
        _bearing_part(1, 42.0, -18.0),
        _bearing_part(2, -42.0, 18.0),
        _bearing_part(3, 42.0, 18.0),
        _screw_part(0, -57.0),
        _screw_part(1, 57.0),
    ])
"""
    proj = project_factory.create_project("t4_s08_drybox", main_py=main_py)
    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)

    out_3mf = proj / "exports" / "drybox.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    info = validate_3mf(
        out_3mf,
        expected_parts=["roller_frame", "spool_roller"],
        excluded_parts=["b608_0", "b608_1", "b608_2", "b608_3", "m4_screw_0", "m4_screw_1"],
    )
    assert {"PLA", "PETG"}.issubset({t.upper() for t in info.filament_types})


# ===========================================================================
# Scenario #9: Voronoi/Ventilated Fan Shroud w/ 45 deg Overhang Audit, Section Render & Diff Fix
# ===========================================================================


def test_t4_s09_ventilated_fan_shroud_overhang_audit_section_diff_fix(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #9: Fan shroud 90 deg hood triggers overhang DFM + overlay; 38.7 deg loft fixes DFM & resolves diff."""
    bad_py = """from build123d import Align, Axis, Box, BuildPart, Location, Locations, Mode
from subcad import fdm, part, tag_face


@part(name="fan_shroud", material="PLA", color="#2B6CB0", printable=True)
def make_shroud():
    with BuildPart() as p:
        Box(44.0, 44.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Box(38.0, 38.0, 18.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with Locations((26.0, 0.0, 14.0)):
            Box(8.0, 44.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations(Location((-20.5, 0.0, 10.0), (0.0, 90.0, 90.0))):
            fdm.teardrop_hole(radius=3.0, depth=6.0, mode=Mode.SUBTRACT)
        tag_face(p.faces().sort_by(Axis.Z)[-1], "exhaust_lip")
    return p.part
"""
    fixed_py = """from build123d import Align, Axis, Box, BuildPart, BuildSketch, Location, Locations, Mode, Plane, Polygon, loft
from subcad import fdm, part, tag_face


@part(name="fan_shroud", material="PLA", color="#2B6CB0", printable=True)
def make_shroud():
    with BuildPart() as p:
        Box(44.0, 44.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 2.0)):
            Box(38.0, 38.0, 18.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with BuildSketch(Plane.XY.offset(10.0)):
            Polygon([(19.5, -22.0), (22.0, -22.0), (22.0, 22.0), (19.5, 22.0)])
        with BuildSketch(Plane.XY.offset(20.0)):
            Polygon([(22.0, -22.0), (30.0, -22.0), (30.0, 22.0), (22.0, 22.0)])
        loft()
        with Locations(Location((-20.5, 0.0, 10.0), (0.0, 90.0, 90.0))):
            fdm.teardrop_hole(radius=3.0, depth=6.0, mode=Mode.SUBTRACT)
        tag_face(p.faces().sort_by(Axis.Z)[-1], "exhaust_lip")
    return p.part
"""
    proj = project_factory.create_project("t4_s09_fan_shroud", main_py=bad_py)
    _, scene_bad = _build_and_load_scene(cli, proj)
    scmb_bad = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_bad, "fan_shroud")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_bad.dfm_counts["overhang"] > 0

    res_bad = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    _assert_check_failed(res_bad, expected_kinds=("overhang",), keywords=("overhang",))

    bad_dfm_png = proj / "bad_dfm.png"
    res_dfm_rnd = cli.run(
        ["render", "--views", "bottom", "--overlay", "dfm", "--out", str(bad_dfm_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_dfm_rnd, EXIT_OK)
    dp_bad = _collect_png_paths(assert_envelope(res_dfm_rnd, command="render", ok=True)["data"], proj, explicit_out=bad_dfm_png)
    assert len(dp_bad) >= 1
    validate_png(dp_bad[0], min_width=128, min_height=128, require_variance=True, required_hues=["red"])

    (proj / "main.py").write_text(fixed_py, encoding="utf-8")
    _, scene_good = _build_and_load_scene(cli, proj)
    scmb_good = validate_scmb_mesh(
        proj / ".cad" / "build_cache" / _find_part(scene_good, "fan_shroud")["mesh_bin"],
        require_dfm_flags=True,
    )
    assert scmb_good.dfm_counts["overhang"] == 0
    _run_check_pass(cli, proj)

    sec_png = proj / "shroud_sec.png"
    res_sec = cli.run(
        ["render", "--views", "front", "--section", "x=0", "--out", str(sec_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_sec, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_sec, command="render", ok=True)["data"], proj, explicit_out=sec_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    fix_diff_png = proj / "fix_diff.png"
    res_diff = cli.run(
        ["diff", "--visual", "--out", str(fix_diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_diff, EXIT_OK)
    env_diff = assert_envelope(res_diff, command="diff", ok=True)
    assert "resolved" in json.dumps(env_diff["data"]).lower()
    for p in _collect_png_paths(env_diff["data"], proj, explicit_out=fix_diff_png):
        validate_png(p, min_width=64, min_height=64, require_variance=True)


# ===========================================================================
# Scenario #10: Parametric Jar & Screw Cap w/ FDM Trapezoidal Threads & Clearance Profiles
# ===========================================================================


def test_t4_s10_parametric_jar_and_screw_cap_trapezoidal_threads(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #10: Parametric jar & screw cap with mating trapezoidal threads, @configs, and 3MF print layout."""
    main_py = """from build123d import Align, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, config, fdm, part, tol


@part(name="jar_body", material="PLA", color="#2B6CB0", printable=True)
def make_jar():
    with BuildPart() as p:
        Cylinder(radius=25.0, height=35.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 35.0)):
            fdm.trapezoidal_thread(diameter=48.0, pitch=3.0, length=10.0, external=True)
        with Locations((0.0, 0.0, 2.0)):
            Cylinder(radius=20.0, height=44.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part


@part(name="screw_cap", material="PETG", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def make_cap():
    with BuildPart() as p:
        Cylinder(radius=27.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        fdm.trapezoidal_thread(
            diameter=48.0,
            pitch=3.0,
            length=10.0,
            external=False,
            clearance=tol.slip,
            mode=Mode.SUBTRACT,
        )
    return p.part


def _assemble(print_layout: bool = False):
    cap_loc = Location((65.0, 0.0, 0.0)) if print_layout else Location((0.0, 0.0, 35.0))
    return Compound(children=[make_jar(), make_cap().located(cap_loc)])


@assembly(name="jar_cap_asm")
def make_default():
    return _assemble(False)


@config("assembled", description="Cap threaded onto jar neck")
def cfg_assembled():
    return _assemble(False)


@config("print_layout", description="Jar and cap side-by-side on z=0 bed")
def cfg_print():
    return _assemble(True)
"""
    proj = project_factory.create_project("t4_s10_jar_cap", main_py=main_py)
    _build_and_load_scene(cli, proj, config="assembled")
    _build_and_load_scene(cli, proj, config="print_layout")

    res_insp = cli.run(["inspect", "--config", "print_layout", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_insp, EXIT_OK)
    for ip in _extract_inspected_parts(assert_envelope(res_insp, command="inspect", ok=True)["data"]):
        assert ip["is_watertight"] is True

    _run_check_pass(cli, proj, config="print_layout")

    out_3mf = proj / "exports" / "jar_print.3mf"
    res_exp = cli.run(
        [
            "export",
            "--format",
            "3mf",
            "--config",
            "print_layout",
            "--out",
            str(out_3mf),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    info = validate_3mf(out_3mf, expected_parts=["jar_body", "screw_cap"])
    assert {"PLA", "PETG"}.issubset({t.upper() for t in info.filament_types})


# ===========================================================================
# Scenario #11: Articulated Lamp Arm w/ 3 Chained RevoluteJoints & Sweep Collision Detection
# ===========================================================================


@pytest.mark.desktop
def test_t4_s11_articulated_lamp_arm_3_chained_revolute_joints_sweep(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
) -> None:
    """Scenario #11: 3-joint articulated lamp arm passes sweep clean, fails on obstacle, and flags live in viewer."""
    template = """from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, Locations, Mode, RevoluteJoint, RigidJoint
from subcad import assembly, config, hardware, part, tag_face


@part(name="weighted_base", material="PLA", color="#2B6CB0", printable=True)
def make_base():
    with BuildPart() as p:
        Box(70.0, 70.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for bx in (-26.0, 26.0):
            with Locations((bx, 26.0, 10.0)):
                hardware.counterbore_hole("M4", depth=10.0, mode=Mode.SUBTRACT)
        with Locations((0.0, 0.0, 10.0)):
            Cylinder(radius=8.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        {obstacle}
        tag_face(p.faces().sort_by(Axis.Z)[0], "lamp_foot")
        RevoluteJoint("shoulder", axis=Axis((0.0, 0.0, 18.0), (0.0, 0.0, 1.0)), angular_range=(-90.0, 90.0))
    return p.part


@part(name="lower_arm", material="PETG", color="#48BB78", printable=True)
def make_lower():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 18.5)):
            Box(12.0, 12.0, 31.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("shoulder", joint_location=Axis((0.0, 0.0, 18.0), (0.0, 0.0, 1.0)).location)
        RevoluteJoint("elbow", axis=Axis((0.0, 0.0, 52.0), (1.0, 0.0, 0.0)), angular_range=(-30.0, 60.0))
    return p.part


@part(name="upper_arm", material="PETG", color="#ED8936", printable=True)
def make_upper():
    with BuildPart() as p:
        with Locations((0.0, 8.0, 52.0)):
            Box(10.0, 26.0, 10.0, align=(Align.CENTER, Align.MIN, Align.MIN))
        RigidJoint("elbow", joint_location=Axis((0.0, 0.0, 52.0), (1.0, 0.0, 0.0)).location)
        RevoluteJoint("wrist", axis=Axis((0.0, 45.0, 52.0), (1.0, 0.0, 0.0)), angular_range=(-45.0, 45.0))
    return p.part


@part(name="lamp_head", material="PLA", color="#ECC94B", printable=True)
def make_head():
    with BuildPart() as p:
        with Locations((0.0, 45.0, 52.0)):
            Box(16.0, 14.0, 12.0, align=(Align.CENTER, Align.MIN, Align.MIN))
        tag_face(p.faces().sort_by(Axis.Z)[-1], "lamp_shade_top")
        RigidJoint("wrist", joint_location=Axis((0.0, 45.0, 52.0), (1.0, 0.0, 0.0)).location)
    return p.part


def _assemble(shoulder_deg: float = 0.0, elbow_deg: float = 0.0, wrist_deg: float = 0.0):
    b = make_base()
    la = make_lower()
    ua = make_upper()
    hd = make_head()
    b.joints["shoulder"].connect_to(la.joints["shoulder"], angle=shoulder_deg)
    la.joints["elbow"].connect_to(ua.joints["elbow"], angle=elbow_deg)
    ua.joints["wrist"].connect_to(hd.joints["wrist"], angle=wrist_deg)
    return Compound(children=[b, la, ua, hd])


@assembly(name="lamp_arm_asm")
def make_asm():
    return _assemble(0.0, 0.0, 0.0)


@config("folded", description="Neutral folded lamp pose")
def cfg_folded():
    return _assemble(0.0, -15.0, -20.0)


@config("task", description="Task lighting pose")
def cfg_task():
    return _assemble(45.0, 30.0, -20.0)
"""
    proj = project_factory.create_project("t4_s11_lamp_arm", main_py=template.format(obstacle="pass"))
    _, scene = _build_and_load_scene(cli, proj)
    assert len(scene["joints"]) == 3
    assert {"folded", "task"}.issubset(set(scene.get("configs", [])))
    assert "lamp_foot" in {t["name"] for t in _find_part(scene, "weighted_base")["semantic_tags"]}
    assert "lamp_shade_top" in {t["name"] for t in _find_part(scene, "lamp_head")["semantic_tags"]}
    _run_check_pass(cli, proj, sweep_joints=True)
    _run_check_pass(cli, proj, config="task")

    rnd_png = proj / "lamp_iso.png"
    res_rnd = cli.run(
        ["render", "--views", "iso", "--out", str(rnd_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=rnd_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("shoulder", 45.0)
        bridge.set_joint("elbow", 30.0)
        bridge.set_joint("wrist", -20.0)
        assert bridge.get_state()["collisions"] == []

    obstacle_code = (
        "with Locations((-22.0, 0.0, 10.0)):\n"
        "            Box(14.0, 14.0, 54.0, align=(Align.CENTER, Align.CENTER, Align.MIN))"
    )
    (proj / "main.py").write_text(template.format(obstacle=obstacle_code), encoding="utf-8")
    _build_and_load_scene(cli, proj)
    res_sweep = cli.run(
        ["check", "--sweep-joints", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    _assert_check_failed(
        res_sweep,
        expect_sweep_collision=True,
        keywords=("collision", "interference", "sweep"),
    )

    with DesktopBridge.launch(proj, e2e_port=None) as bridge2:
        bridge2.set_joint("shoulder", 90.0)
        assert len(bridge2.get_state()["collisions"]) >= 1


# ===========================================================================
# Scenario #12: Sandboxed Untrusted Third-Party Parametric Plugin Project (Security Containment)
# ===========================================================================


@pytest.mark.sandbox
def test_t4_s12_sandboxed_untrusted_parametric_plugin_containment(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    """Scenario #12: All 5 untrusted escape payloads fail with EXIT_SANDBOX while legit local plugin succeeds."""
    secret_token = f"PLUGIN_CANARY_SECRET_{uuid.uuid4().hex}"
    secret_file = tmp_path / f"outside_plugin_secret_{uuid.uuid4().hex}.txt"
    write_canary = tmp_path / f"outside_plugin_write_{uuid.uuid4().hex}.txt"
    try:
        secret_file.write_text(secret_token, encoding="utf-8")

        for sub_name in ("network_egress", "cpu_loop", "ram_hog"):
            p_untrusted = project_factory.copy_fixture(
                f"sandbox_untrusted/{sub_name}", dest_name=f"s12_{sub_name}"
            )
            res = cli.run(["build", "--dir", str(p_untrusted), "--json"], cwd=p_untrusted, timeout=25.0)
            assert_exit_code(res, EXIT_SANDBOX)
            _assert_failed_envelope(
                res,
                command="build",
                expected_codes=("SANDBOX_VIOLATION", "SANDBOX_TIMEOUT", "SANDBOX_OOM"),
            )
            assert not (p_untrusted / ".cad" / "build_cache" / "scene.json").exists()

        p_read = project_factory.create_project(
            "s12_read_canary",
            cad_toml={"cpu_timeout_secs": 5, "max_memory_mb": 512},
            main_py=f"""from build123d import Align, Box
from subcad import part

_SECRET = open({str(secret_file)!r}, "r", encoding="utf-8").read()


@part(name="leak", printable=True)
def build_leak():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        )
        res_r = cli.run(["build", "--dir", str(p_read), "--json"], cwd=p_read, timeout=20.0)
        assert_exit_code(res_r, EXIT_SANDBOX)
        _assert_failed_envelope(res_r, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert secret_token not in res_r.stdout and secret_token not in res_r.stderr

        p_write = project_factory.create_project(
            "s12_write_canary",
            cad_toml={"cpu_timeout_secs": 5, "max_memory_mb": 512},
            main_py=f"""from build123d import Align, Box
from subcad import part

with open({str(write_canary)!r}, "w", encoding="utf-8") as fh:
    fh.write("escaped")


@part(name="escape", printable=True)
def build_escape():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        )
        res_w = cli.run(["build", "--dir", str(p_write), "--json"], cwd=p_write, timeout=20.0)
        assert_exit_code(res_w, EXIT_SANDBOX)
        _assert_failed_envelope(res_w, command="build", expected_codes=("SANDBOX_VIOLATION",))
        assert not write_canary.exists()

        p_legit = project_factory.create_project(
            "s12_legit_plugin",
            cad_toml={"cpu_timeout_secs": 15, "max_memory_mb": 512},
            main_py="""import json
import sys
from pathlib import Path
from build123d import Align, Box
from subcad import part

assert sys.version_info[:2] == (3, 12), f"Unexpected worker Python {sys.version}"
assert sys.prefix != sys.base_prefix, "Worker did not run inside isolated uv venv"
params = json.loads((Path(__file__).parent / "assets" / "params.json").read_text(encoding="utf-8"))


@part(name="parametric_plugin_box", material="PLA", printable=True)
def build_box():
    return Box(params["w"], params["d"], params["h"], align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
            extra_files={"assets/params.json": json.dumps({"w": 24.0, "d": 18.0, "h": 10.0})},
        )
        _, scene_ok = _build_and_load_scene(cli, p_legit)
        assert _find_part(scene_ok, "parametric_plugin_box")["volume_mm3"] == pytest.approx(4320.0, abs=1.0)
        _run_check_pass(cli, p_legit)

        stamp_path = _resolve_active_runtime_dir() / "venv" / ".subcad-runtime-stamp.json"
        assert stamp_path.is_file(), f"Missing provisioned runtime stamp at {stamp_path}"
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        assert stamp["schema_version"] == 1
        assert stamp["python_version"].startswith("3.12.")
        assert {"build123d", "bd_warehouse"}.issubset({p.lower() for p in stamp["packages"]})
    finally:
        secret_file.unlink(missing_ok=True)
        write_canary.unlink(missing_ok=True)


# ===========================================================================
# Scenario #13: Spatial Review Loop: Multi-Comment Pinning, Copy Prompt, Edit & Resolve Live Reload
# ===========================================================================


@pytest.mark.desktop
def test_t4_s13_spatial_review_loop_pin_copy_prompt_edit_resolve_reload(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    e2e_port: int,
) -> None:
    """Scenario #13: Full spatial review loop: multi-pin, copy_prompt, model edit, build, CLI resolve, live reload."""
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    sock_path = resolve_ui_socket_path(proj)
    open_pid: int | None = None
    try:
        r_open1 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r_open1, EXIT_OK)
        e_open1 = assert_envelope(r_open1, command="open", ok=True)
        assert e_open1["data"]["action"] == "launched"
        open_pid = e_open1["data"]["pid"]
        assert isinstance(open_pid, int) and open_pid > 0
        assert sock_path.exists()

        r_open2 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r_open2, EXIT_OK)
        e_open2 = assert_envelope(r_open2, command="open", ok=True)
        assert e_open2["data"]["action"] == "focused"
        assert e_open2["data"]["pid"] == open_pid
    finally:
        _terminate_pid(open_pid, sock_path)

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_camera([120.0, -100.0, 75.0], [0.0, 0.0, 12.0])
        cam_before = bridge.get_camera()

        bridge.create_comment(
            "base",
            [-20.0, -30.0, 11.0],
            [0.0, -1.0, 0.0],
            "Reinforce USB wall thickness",
            semantic_face_tag="usb_wall",
        )
        bridge.create_comment(
            "lid",
            [0.0, 0.0, 25.0],
            [0.0, 0.0, 1.0],
            "Add stiffness rib to lid top",
            semantic_face_tag="lid_top",
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        assert len(parsed["comments"]) == 2

        res_list = cli.run(["comments", "list", "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(res_list, EXIT_OK)
        assert assert_envelope(res_list, command="comments list", ok=True)["data"]["open_count"] == 2

        prompt = bridge.copy_prompt()
        assert ".cad/comments.json" in prompt
        assert "subcad comments list" in prompt
        assert "usb_wall" in prompt
        assert "lid_top" in prompt

        prev_reloads = bridge.get_state()["reload_count"]
        main_py = proj / "main.py"
        main_py.write_text(
            main_py.read_text(encoding="utf-8").replace('color="#48BB78"', 'color="#319795"'),
            encoding="utf-8",
        )
        _build_and_load_scene(cli, proj)
        reloaded_build = bridge.wait_for_reload(prev_reloads, timeout=10.0)

        res_resolve = cli.run(
            ["comments", "resolve", "1", "--note", "Reinforced USB wall", "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res_resolve, EXIT_OK)
        reloaded = bridge.wait_for_reload(reloaded_build["reload_count"], timeout=10.0)
        assert reloaded["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)
        assert reloaded["camera"]["target"] == pytest.approx(cam_before["target"], abs=1e-3)
        open_comments = [c for c in reloaded["comments"] if c["status"] == "open"]
        assert len(open_comments) == 1


# ===========================================================================
# Scenario #14: Multi-Window Parallel Project Inspection (Two Independent subcad Projects Open)
# ===========================================================================


@pytest.mark.desktop
def test_t4_s14_multi_window_parallel_project_inspection(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    """Scenario #14: Two independent subcad projects open simultaneously with isolated sockets and live reload."""
    proj_a = tmp_path / "parallel_proj_a"
    proj_b = tmp_path / "parallel_proj_b"
    assert_exit_code(cli.run(["init", str(proj_a), "--name", "proj_a", "--json"]), EXIT_OK)
    assert_exit_code(cli.run(["init", str(proj_b), "--name", "proj_b", "--json"]), EXIT_OK)

    (proj_a / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="alpha_box", material="PLA", color="#2B6CB0", printable=True)
def make_alpha():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    (proj_b / "cad.toml").write_text(
        (proj_b / "cad.toml").read_text(encoding="utf-8").replace("nozzle = 0.4", "nozzle = 0.6"),
        encoding="utf-8",
    )
    (proj_b / "main.py").write_text(
        """from build123d import Align, Cylinder
from subcad import part


@part(name="beta_cyl", material="PETG", color="#48BB78", printable=True)
def make_beta():
    return Cylinder(radius=12.0, height=16.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )

    _build_and_load_scene(cli, proj_a)
    _build_and_load_scene(cli, proj_b)
    sock_a = resolve_ui_socket_path(proj_a)
    sock_b = resolve_ui_socket_path(proj_b)
    assert sock_a != sock_b

    pid_a: int | None = None
    pid_b: int | None = None
    try:
        ra = cli.run(["open", str(proj_a), "--json"])
        assert_exit_code(ra, EXIT_OK)
        ea = assert_envelope(ra, command="open", ok=True)
        assert ea["data"]["action"] == "launched"
        pid_a = ea["data"]["pid"]
        assert isinstance(pid_a, int) and pid_a > 0
        assert sock_a.exists()

        rb = cli.run(["open", str(proj_b), "--json"])
        assert_exit_code(rb, EXIT_OK)
        eb = assert_envelope(rb, command="open", ok=True)
        assert eb["data"]["action"] == "launched"
        pid_b = eb["data"]["pid"]
        assert isinstance(pid_b, int) and pid_b > 0 and pid_b != pid_a
        assert sock_b.exists()

        ra_focus = cli.run(["open", str(proj_a), "--json"])
        assert_exit_code(ra_focus, EXIT_OK)
        ea_focus = assert_envelope(ra_focus, command="open", ok=True)
        assert ea_focus["data"]["action"] == "focused"
        assert ea_focus["data"]["pid"] == pid_a
    finally:
        _terminate_pid(pid_a, sock_a)
        _terminate_pid(pid_b, sock_b)

    with DesktopBridge.launch(proj_a, e2e_port=None) as win_a, DesktopBridge.launch(
        proj_b, e2e_port=None
    ) as win_b:
        st_a = win_a.get_state()
        st_b = win_b.get_state()
        assert [p["name"] for p in st_a["parts"]] == ["alpha_box"]
        assert [p["name"] for p in st_b["parts"]] == ["beta_cyl"]

        win_a.set_camera([90.0, -80.0, 50.0], [0.0, 0.0, 5.0])
        cam_a_before = win_a.get_camera()
        reloads_a_before = st_a["reload_count"]
        reloads_b_before = st_b["reload_count"]

        (proj_a / "main.py").write_text(
            (proj_a / "main.py").read_text(encoding="utf-8").replace("#2B6CB0", "#ED8936"),
            encoding="utf-8",
        )
        _build_and_load_scene(cli, proj_a)
        st_a_after = win_a.wait_for_reload(reloads_a_before, timeout=10.0)
        assert st_a_after["camera"]["position"] == pytest.approx(cam_a_before["position"], abs=1e-3)
        st_b_after = win_b.get_state()
        assert [p["name"] for p in st_b_after["parts"]] == ["beta_cyl"]
        assert st_b_after["reload_count"] == reloads_b_before


# ===========================================================================
# Scenario #15: Imported Legacy STL/3MF Repair & Heat-Set Bracket Integration
# ===========================================================================


def test_t4_s15_imported_legacy_stl_3mf_repair_and_heat_set_bracket(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    """Scenario #15: Legacy STL and 3MF assets inspected, mounted onto heat-set bracket, checked, and exported."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Cylinder, Location, Locations, Mode
from subcad import assembly, fdm, import_mesh, part


@part(name="mount_bracket", material="PLA", color="#2B6CB0", printable=True)
def make_bracket():
    with BuildPart() as p:
        Box(44.0, 28.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for lx in (-6.5, 6.5):
            with Locations((lx, 0.0, 3.0)):
                Box(11.0, 11.0, 5.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        for bx in (-17.0, 17.0):
            with Locations((bx, 0.0, 0.0)):
                Cylinder(radius=4.2, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((bx, 0.0, 8.0)):
                fdm.heat_set_insert("M3", depth=5.0, mode=Mode.SUBTRACT)
    return p.part


@part(name="legacy_stl_ref", material="ABS", color="#A0AEC0", printable=False)
def make_legacy():
    return import_mesh("assets/legacy.stl").located(Location((-11.5, -5.0, 3.5)))


@part(name="adapter_3mf_ref", material="ABS", color="#CBD5E0", printable=False)
def make_adapter():
    return import_mesh("assets/adapter.3mf").located(Location((1.5, -5.0, 3.5)))


@assembly(name="legacy_bracket_asm")
def make_asm():
    return Compound(children=[make_bracket(), make_legacy(), make_adapter()])
"""
    proj = project_factory.create_project(
        "t4_s15_legacy_bracket",
        main_py=main_py,
        extra_files={
            "assets/legacy.stl": _asset_bytes(fixtures_dir, "valid_box_binary.stl"),
            "assets/adapter.3mf": _asset_bytes(fixtures_dir, "valid_box.3mf"),
        },
    )
    for asset_rel in ("assets/legacy.stl", "assets/adapter.3mf"):
        res_a = cli.run(["inspect", asset_rel, "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(res_a, EXIT_OK)
        ip = _extract_inspected_parts(assert_envelope(res_a, command="inspect", ok=True)["data"])[0]
        assert ip["is_watertight"] is True
        assert ip["volume_mm3"] == pytest.approx(1000.0, rel=0.05)

    _build_and_load_scene(cli, proj)
    res_insp = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_insp, EXIT_OK)
    _run_check_pass(cli, proj)

    rnd_png = proj / "legacy_iso.png"
    res_rnd = cli.run(
        ["render", "--views", "iso", "--out", str(rnd_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=rnd_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    out_3mf = proj / "exports" / "legacy_bracket.3mf"
    out_step = proj / "exports" / "legacy_bracket.step"
    for fmt, out_path in (("3mf", out_3mf), ("step", out_step)):
        r = cli.run(
            ["export", "--format", fmt, "--out", str(out_path), "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(r, EXIT_OK)
    validate_3mf(
        out_3mf,
        expected_parts=["mount_bracket"],
        excluded_parts=["legacy_stl_ref", "adapter_3mf_ref"],
    )
    validate_step(out_step)


# ===========================================================================
# Scenario #16: Micro-SD / Tool Tray Organizer Exceeding Single Bed -> Multi-Plate 2D Packing
# ===========================================================================


def test_t4_s16_micro_sd_tool_tray_organizer_multi_plate_2d_packing(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    """Scenario #16: Four 65x65 trays on 120x120 bed force 4-plate 2D packing in dual-schema 3MF export."""
    main_py = """from build123d import Align, Box, BuildPart, Compound, Location, Locations, Mode
from subcad import assembly, part, tol


def _tray_module(name: str, material: str, color: str, x: float, y: float, slot_w: float, slot_d: float):
    @part(name=name, material=material, color=color, printable=True)
    def _t():
        with BuildPart() as p:
            Box(65.0, 65.0, 14.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            for ox in (-16.0, 16.0):
                with Locations((ox, 0.0, 3.0)):
                    Box(
                        slot_w + float(tol.slip),
                        slot_d + float(tol.slip),
                        11.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )
        return p.part.located(Location((x, y, 0.0)))
    return _t()


@assembly(name="tool_organizer_set")
def make_asm():
    return Compound(children=[
        _tray_module("sd_tray", "PLA", "#2B6CB0", -80.0, -80.0, 12.0, 24.0),
        _tray_module("usb_tray", "PETG", "#48BB78", 80.0, -80.0, 16.0, 28.0),
        _tray_module("hex_bit_rack", "PLA", "#ED8936", -80.0, 80.0, 10.0, 40.0),
        _tray_module("caliper_rest", "PETG", "#ECC94B", 80.0, 80.0, 18.0, 42.0),
    ])
"""
    proj = project_factory.create_project(
        "t4_s16_tool_trays",
        cad_toml={
            "project_name": "tool_trays",
            "bed": [120.0, 120.0, 150.0],
            "part_spacing": 5.0,
            "plate_gap": 6.0,
        },
        main_py=main_py,
    )
    _build_and_load_scene(cli, proj)
    check_data = _run_check_pass(cli, proj)
    if "fits_build_volume" in check_data:
        assert check_data["fits_build_volume"] is True

    out_3mf = proj / "exports" / "tool_trays.3mf"
    res_exp = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_exp, EXIT_OK)
    info = validate_3mf(
        out_3mf,
        expected_parts=["sd_tray", "usb_tray", "hex_bit_rack", "caliper_rest"],
    )
    assert info.plate_count >= 4


# ===========================================================================
# Scenario #17: Full Agent Closed-Loop Workflow (init -> guide -> build -> check -> render -> diff -> export)
# ===========================================================================


def test_t4_s17_full_agent_closed_loop_workflow(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    """Scenario #17: Full agent closed-loop: init -> guide -> git -> v1 build/check/render -> v2 -> diff -> export."""
    proj = tmp_path / "agent_closed_loop"
    res_init = cli.run(["init", str(proj), "--name", "agent_rig", "--json"], cwd=tmp_path)
    assert_exit_code(res_init, EXIT_OK)
    assert (proj / "AGENTS.md").read_text(encoding="utf-8") == (proj / "CLAUDE.md").read_text(
        encoding="utf-8"
    )
    assert ".cad/" in (proj / ".gitignore").read_text(encoding="utf-8")
    assert (proj / ".cad" / "snapshots").is_dir()

    for topic in ("overview", "fdm"):
        rg = cli.run(["guide", topic, "--json"], cwd=proj)
        assert_exit_code(rg, EXIT_OK)
        assert_envelope(rg, command="guide", ok=True)

    project_factory.init_git(proj, message="Initialize agent_rig project")

    v1_py = """from build123d import Align, Axis, Box, BuildPart, Compound, Location, Locations
from subcad import assembly, config, part, tag_face


def _build_rig(flange: bool):
    @part(name="rig_frame", material="PLA", color="#2B6CB0", printable=True)
    def _frame():
        with BuildPart() as p:
            Box(40.0, 30.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            if flange:
                with Locations((28.0, 0.0, 0.0)):
                    Box(16.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            tag_face(p.faces().sort_by(Axis.Z)[-1], "rig_top")
        return p.part

    @part(name="rig_spacer", material="PETG", color="#48BB78", printable=True)
    def _spacer():
        return Box(14.0, 14.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).located(
            Location((-36.0, 0.0, 0.0))
        )

    return Compound(children=[_frame(), _spacer()])


@assembly(name="agent_rig")
def make_default():
    return _build_rig(False)


@config("v1", description="Baseline rig")
def cfg_v1():
    return _build_rig(False)


@config("v2", description="Rig with mounting flange")
def cfg_v2():
    return _build_rig(True)
"""
    (proj / "main.py").write_text(v1_py, encoding="utf-8")
    project_factory.commit_all(proj, "v1 baseline rig")

    _build_and_load_scene(cli, proj)
    res_insp = cli.run(["inspect", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res_insp, EXIT_OK)
    _run_check_pass(cli, proj)

    v1_png = proj / "rig_v1.png"
    res_rnd = cli.run(
        ["render", "--views", "iso,top", "--out", str(v1_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_rnd, EXIT_OK)
    for p in _collect_png_paths(assert_envelope(res_rnd, command="render", ok=True)["data"], proj, explicit_out=v1_png):
        validate_png(p, min_width=128, min_height=128, require_variance=True)

    v2_py = v1_py.replace("return _build_rig(False)", "return _build_rig(True)", 1)
    (proj / "main.py").write_text(v2_py, encoding="utf-8")
    project_factory.commit_all(proj, "v2 add mounting flange")

    _build_and_load_scene(cli, proj)
    _run_check_pass(cli, proj)
    assert len(_snapshot_dirs(proj)) == 2
    assert _run_git(proj, ["status", "--porcelain"]).stdout.strip() == ""

    loop_diff_png = proj / "loop_diff.png"
    res_diff = cli.run(
        ["diff", "HEAD~1", "--visual", "--out", str(loop_diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_diff, EXIT_OK)
    env_diff = assert_envelope(res_diff, command="diff", ok=True)
    _assert_diff_positive_volume(env_diff["data"])
    dp = _collect_png_paths(env_diff["data"], proj, explicit_out=loop_diff_png)
    assert len(dp) >= 1
    validate_png(dp[0], min_width=64, min_height=64, require_variance=True, required_hues=["green"])

    out_3mf = proj / "exports" / "agent_rig.3mf"
    out_step = proj / "exports" / "agent_rig.step"
    for fmt, out_path in (("3mf", out_3mf), ("step", out_step)):
        r = cli.run(
            ["export", "--format", fmt, "--out", str(out_path), "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(r, EXIT_OK)
    validate_3mf(out_3mf, expected_parts=["rig_frame", "rig_spacer"])
    validate_step(out_step)
