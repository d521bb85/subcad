"""Tier 1 (category-partition happy-path) opaque-box E2E tests for subcad.

Covers 13 CLI, DFM, renderer, diff, export, profile, snapshot, provisioning,
and sandbox features (F16, F17, F19, F20, F21, F22, F23, F25, F26, F30, F31, F32, F33).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest

from harness.cli import (
    EXIT_OK,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
)
from harness.project_gen import ProjectFactory, _clean_git_env, generate_cad_toml
from harness.validators import (
    validate_3mf,
    validate_comments_json,
    validate_png,
    validate_scene_json,
    validate_scmb_mesh,
    validate_step,
    validate_stl,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# Shared Opaque-Box Helpers
# ---------------------------------------------------------------------------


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


def _extract_check_summary(data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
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


def _assert_diff_volume_delta(data: dict[str, Any], expected_delta: float) -> None:
    checked = False
    for container in (data, data.get("summary"), data.get("deltas")):
        if isinstance(container, dict):
            for key in ("volume_delta_mm3", "volume_delta"):
                val = container.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    assert float(val) == pytest.approx(expected_delta, abs=5.0)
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
            assert sum(part_deltas) == pytest.approx(expected_delta, abs=5.0)
            return
    expected_int = int(round(expected_delta))
    serialized = json.dumps(data)
    assert re.search(rf"(?<!\d){expected_int}(?:\.\d+)?(?!\d)", serialized)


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


def _run_git(proj: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(proj),
        env=_clean_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )


# ===========================================================================
# F16: Warm Sandboxed Python/OCCT Worker (5 Tier 1 tests)
# ===========================================================================


def test_f16_t1_consecutive_builds_reuse_warm_worker_and_create_scmb(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _, scene1 = _build_and_load_scene(cli, tmp_project)
    mesh_path = tmp_project / ".cad" / "build_cache" / scene1["parts"][0]["mesh_bin"]
    mesh_info1 = validate_scmb_mesh(mesh_path, require_dfm_flags=True)
    assert mesh_info1.vertex_count > 0
    assert mesh_info1.triangle_count >= 12

    res2 = cli.run(["build", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res2, EXIT_OK)
    assert_envelope(res2, command="build", ok=True)
    scene2 = validate_scene_json(
        tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True
    )
    mesh_info2 = validate_scmb_mesh(mesh_path, require_dfm_flags=True)
    assert len(scene2["parts"]) == len(scene1["parts"])
    assert mesh_info2.triangle_count == mesh_info1.triangle_count
    assert res2.duration_secs < 30.0


def test_f16_t1_warm_worker_reflects_main_py_edits_without_stale_cache(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _, scene1 = _build_and_load_scene(cli, tmp_project)
    p1 = _find_part(scene1, "box")
    assert p1["volume_mm3"] == pytest.approx(4000.0, abs=1.0)
    assert _bbox_spans(p1["bbox"]) == pytest.approx((20.0, 20.0, 10.0), abs=0.1)

    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_box():
    return Box(40.0, 30.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )

    _, scene2 = _build_and_load_scene(cli, tmp_project)
    p2 = _find_part(scene2, "box")
    assert p2["volume_mm3"] == pytest.approx(18000.0, abs=1.0)
    assert _bbox_spans(p2["bbox"]) == pytest.approx((40.0, 30.0, 15.0), abs=0.1)


def test_f16_t1_warm_worker_reloads_imported_parts_submodules(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="warm_submodule",
        main_py="""from subcad import part
from parts.bracket import make_bracket


@part(name="bracket", material="PLA", color="#2B6CB0", printable=True)
def build_bracket():
    return make_bracket()
""",
        extra_files={
            "parts/__init__.py": "",
            "parts/bracket.py": """from build123d import Align, Box


def make_bracket():
    return Box(10.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        },
    )

    _, scene1 = _build_and_load_scene(cli, proj)
    assert _find_part(scene1, "bracket")["volume_mm3"] == pytest.approx(2000.0, abs=1.0)

    (proj / "parts" / "bracket.py").write_text(
        """from build123d import Align, Box


def make_bracket():
    return Box(30.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )

    _, scene2 = _build_and_load_scene(cli, proj)
    p2 = _find_part(scene2, "bracket")
    assert p2["volume_mm3"] == pytest.approx(6000.0, abs=1.0)
    assert _bbox_spans(p2["bbox"]) == pytest.approx((30.0, 20.0, 10.0), abs=0.1)


def test_f16_t1_two_independent_projects_isolate_worker_caches(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj_a = project_factory.create_project(
        name="worker_proj_a",
        main_py="""from build123d import Align, Box
from subcad import part


@part(name="alpha_box", material="PLA", color="#2B6CB0", printable=True)
def build_alpha():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )
    proj_b = project_factory.create_project(
        name="worker_proj_b",
        main_py="""from build123d import Align, Cylinder
from subcad import part


@part(name="beta_cyl", material="PETG", color="#48BB78", printable=True)
def build_beta():
    return Cylinder(radius=15.0, height=20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )

    _, scene_a1 = _build_and_load_scene(cli, proj_a)
    _, scene_b1 = _build_and_load_scene(cli, proj_b)
    _, scene_a2 = _build_and_load_scene(cli, proj_a)

    assert [p["name"] for p in scene_a1["parts"]] == ["alpha_box"]
    assert [p["name"] for p in scene_b1["parts"]] == ["beta_cyl"]
    assert [p["name"] for p in scene_a2["parts"]] == ["alpha_box"]
    assert _find_part(scene_a2, "alpha_box")["volume_mm3"] == pytest.approx(1000.0, abs=1.0)
    assert _find_part(scene_b1, "beta_cyl")["volume_mm3"] == pytest.approx(
        math.pi * 15.0 * 15.0 * 20.0, abs=150.0
    )


def test_f16_t1_symlinked_project_path_canonicalizes_to_same_worker(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    real_proj = project_factory.create_project(name="canon_real_proj")
    link_proj = tmp_path / "canon_link_proj"
    link_proj.symlink_to(real_proj, target_is_directory=True)

    _, scene1 = _build_and_load_scene(cli, real_proj)
    assert _find_part(scene1, "box")["volume_mm3"] == pytest.approx(4000.0, abs=1.0)

    (real_proj / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(25.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )

    res2 = cli.run(["build", "--dir", str(link_proj), "--json"], cwd=tmp_path)
    assert_exit_code(res2, EXIT_OK)
    assert_envelope(res2, command="build", ok=True)
    scene2 = validate_scene_json(
        real_proj / ".cad" / "build_cache" / "scene.json", check_meshes=True
    )
    assert _find_part(scene2, "box")["volume_mm3"] == pytest.approx(5000.0, abs=1.0)


# ===========================================================================
# F17: `subcad init` (6 Tier 1 tests)
# ===========================================================================


def test_f17_t1_init_new_directory_scaffolds_full_layout_and_json(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "fresh_enclosure"
    res = cli.run(["init", str(target), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="init", ok=True)
    data = env["data"]
    assert isinstance(data, dict)
    assert data["project_name"] == "fresh_enclosure"
    assert data["overwritten"] is False
    assert Path(data["project_dir"]).resolve() == target.resolve()

    required_dirs = (
        "parts",
        "assets",
        "exports",
        ".cad",
        ".cad/build_cache",
        ".cad/build_cache/meshes",
        ".cad/snapshots",
        ".cad/comment_shots",
    )
    for rel in required_dirs:
        assert (target / rel).is_dir(), f"Missing required directory: {rel}"

    managed_files = (
        "cad.toml",
        "main.py",
        "AGENTS.md",
        "CLAUDE.md",
        ".gitignore",
        ".cad/comments.json",
    )
    for rel in managed_files:
        assert (target / rel).is_file(), f"Missing managed file: {rel}"


def test_f17_t1_init_default_cwd_derives_name_and_auto_json(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    proj = tmp_path / "my_cwd_part"
    proj.mkdir()
    res = cli.run(["init"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="init", ok=True)
    assert env["data"]["project_name"] == "my_cwd_part"
    assert (proj / "cad.toml").is_file()
    assert (proj / "main.py").is_file()


def test_f17_t1_init_explicit_name_overrides_dir_name(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "dir_name_ignored"
    res = cli.run(["init", str(target), "--name", "custom_enclosure", "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="init", ok=True)
    assert env["data"]["project_name"] == "custom_enclosure"
    parsed_toml = tomllib.loads((target / "cad.toml").read_text(encoding="utf-8"))
    assert parsed_toml["project"]["name"] == "custom_enclosure"


def test_f17_t1_init_agents_claude_sync_and_comments_gitignore_valid(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "synced_templates"
    res = cli.run(["init", str(target), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="init", ok=True)

    agents_bytes = (target / "AGENTS.md").read_bytes()
    claude_bytes = (target / "CLAUDE.md").read_bytes()
    assert len(agents_bytes) > 100
    assert agents_bytes == claude_bytes
    agents_text = agents_bytes.decode("utf-8")
    assert "subcad" in agents_text
    assert "cad_sdk" not in agents_text

    gitignore_lines = [
        line.strip() for line in (target / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert ".cad/" in gitignore_lines

    comments = validate_comments_json(target / ".cad" / "comments.json")
    assert comments["schema_version"] == 1
    assert comments["comments"] == []


def test_f17_t1_init_force_overwrites_managed_files(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "force_reinit"
    cli.run(["init", str(target), "--json"], cwd=tmp_path, expect_exit=EXIT_OK)

    (target / "main.py").write_text("# sentinel custom code\n", encoding="utf-8")
    (target / "cad.toml").write_text("# sentinel toml\n", encoding="utf-8")

    res = cli.run(
        ["init", str(target), "--name", "forced_name", "--force", "--json"],
        cwd=tmp_path,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="init", ok=True)
    assert env["data"]["overwritten"] is True
    assert env["data"]["project_name"] == "forced_name"

    restored_main = (target / "main.py").read_text(encoding="utf-8")
    assert "# sentinel custom code" not in restored_main
    assert "base_plate" in restored_main
    parsed_toml = tomllib.loads((target / "cad.toml").read_text(encoding="utf-8"))
    assert parsed_toml["project"]["name"] == "forced_name"


def test_f17_t1_init_scaffolded_starter_project_builds_cleanly(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    target = tmp_path / "starter_build"
    cli.run(["init", str(target), "--json"], cwd=tmp_path, expect_exit=EXIT_OK)

    _, scene = _build_and_load_scene(cli, target)
    part = _find_part(scene, "base_plate")
    assert _bbox_spans(part["bbox"]) == pytest.approx((60.0, 40.0, 6.0), abs=0.1)
    assert part["volume_mm3"] == pytest.approx(14400.0, abs=5.0)
    tag_names = {t["name"] for t in part.get("semantic_tags", [])}
    assert {"top_mount", "bed_bottom"}.issubset(tag_names)


# ===========================================================================
# F19: `subcad build` (6 Tier 1 tests)
# ===========================================================================


def test_f19_t1_build_basic_part_emits_json_and_cache(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    env_json, scene = _build_and_load_scene(cli, tmp_project)
    assert isinstance(env_json["data"], dict)
    assert scene["schema_version"] == 1
    part = _find_part(scene, "box")
    assert part["printable"] is True
    assert part["material"] == "PLA"
    mesh_info = validate_scmb_mesh(
        tmp_project / ".cad" / "build_cache" / part["mesh_bin"],
        require_dfm_flags=True,
    )
    assert mesh_info.triangle_count >= 12


def test_f19_t1_build_articulated_enclosure_populates_parts_joints_tags(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _, scene = _build_and_load_scene(cli, proj)

    parts_by_name = {p["name"]: p for p in scene["parts"]}
    assert set(parts_by_name) == {
        "base",
        "lid",
        "latch",
        "pcb",
        "m3_screws",
        "bearing_608",
    }
    assert parts_by_name["base"]["printable"] is True
    assert parts_by_name["lid"]["printable"] is True
    assert parts_by_name["latch"]["printable"] is True
    assert parts_by_name["pcb"]["printable"] is False
    assert parts_by_name["m3_screws"]["printable"] is False
    assert parts_by_name["bearing_608"]["printable"] is False

    joints_by_id = {j["id"]: j for j in scene["joints"]}
    assert "lid_hinge" in joints_by_id
    assert joints_by_id["lid_hinge"]["kind"] == "revolute"
    assert "latch_slide" in joints_by_id
    assert joints_by_id["latch_slide"]["kind"] == "linear"
    assert {"pcb_seat", "screws_seat", "bearing_seat"}.issubset(joints_by_id.keys())

    base_tags = {t["name"] for t in parts_by_name["base"]["semantic_tags"]}
    assert {"bed_bottom", "enclosure_rim", "usb_wall", "rim_outer_edge", "pcb_mount", "lid_hinge_axis"}.issubset(
        base_tags
    )
    lid_tags = {t["name"] for t in parts_by_name["lid"]["semantic_tags"]}
    assert {"lid_top", "lid_perimeter"}.issubset(lid_tags)


def test_f19_t1_build_named_configs_open_vs_closed(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")

    _, scene_closed = _build_and_load_scene(cli, proj, config="closed")
    assert scene_closed["active_config"] == "closed"
    assert set(scene_closed["configs"]) >= {"default", "open", "closed"}
    lid_closed = _find_part(scene_closed, "lid")

    _, scene_open = _build_and_load_scene(cli, proj, config="open")
    assert scene_open["active_config"] == "open"
    lid_open = _find_part(scene_open, "lid")

    assert lid_open["bbox"]["max"][2] > lid_closed["bbox"]["max"][2] + 20.0


def test_f19_t1_build_with_explicit_dir_from_external_cwd(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    proj = project_factory.create_project(name="external_cwd_proj")
    outside_cwd = tmp_path / "elsewhere"
    outside_cwd.mkdir()

    res = cli.run(["build", "--dir", str(proj), "--json"], cwd=outside_cwd)
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="build", ok=True)
    assert (proj / ".cad" / "build_cache" / "scene.json").is_file()
    validate_scene_json(proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
    assert not (outside_cwd / ".cad").exists()


def test_f19_t1_build_custom_entrypoint_and_parts_module(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="custom_entry_proj",
        cad_toml={"project_name": "custom_entry_proj", "entry": "src/asm.py"},
        main_py="# unused default\n",
        extra_files={
            "src/asm.py": """from subcad import part
from parts.subpart import make_block


@part(name="custom_part", material="PLA", color="#48BB78", printable=True)
def build_custom():
    return make_block()
""",
            "parts/__init__.py": "",
            "parts/subpart.py": """from build123d import Align, Box


def make_block():
    return Box(15.0, 12.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        },
    )

    _, scene = _build_and_load_scene(cli, proj)
    part = _find_part(scene, "custom_part")
    assert part["volume_mm3"] == pytest.approx(15.0 * 12.0 * 8.0, abs=1.0)


def test_f19_t1_build_non_tty_auto_json_without_flag(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    res = cli.run(["build", "--dir", str(tmp_project)], cwd=tmp_project)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="build", ok=True)
    assert isinstance(env["data"], dict) and len(env["data"]) > 0
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    validate_scene_json(tmp_project / ".cad" / "build_cache" / "scene.json", check_meshes=True)


# ===========================================================================
# F20: `subcad inspect` (6 Tier 1 tests)
# ===========================================================================


def test_f20_t1_inspect_python_single_part(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)

    for args in (
        ["inspect", "--dir", str(tmp_project), "--json"],
        ["inspect", "box", "--dir", str(tmp_project), "--json"],
    ):
        res = cli.run(args, cwd=tmp_project)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="inspect", ok=True)
        parts = _extract_inspected_parts(env["data"])
        assert len(parts) >= 1
        p = parts[0]
        assert _bbox_spans(p["bbox"]) == pytest.approx((20.0, 20.0, 10.0), abs=0.1)
        assert p["volume_mm3"] == pytest.approx(4000.0, abs=1.0)
        assert p["is_watertight"] is True
        assert p.get("is_manifold", True) is True
        assert p.get("is_valid", True) is True


def test_f20_t1_inspect_semantic_tags_and_holes(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    res = cli.run(["inspect", "base", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="inspect", ok=True)
    parts = _extract_inspected_parts(env["data"])
    base = next((p for p in parts if p.get("name", "base") == "base"), parts[0])

    tags = base.get("semantic_tags", [])
    tag_map = {t["name"]: t for t in tags}
    assert {"bed_bottom", "enclosure_rim", "usb_wall", "rim_outer_edge", "pcb_mount", "lid_hinge_axis"}.issubset(
        tag_map.keys()
    )
    assert tag_map["bed_bottom"]["kind"] == "face"
    assert tag_map["rim_outer_edge"]["kind"] == "edge"
    assert tag_map["pcb_mount"]["kind"] == "interface"
    for t in tags:
        assert len(t["center"]) == 3 and all(math.isfinite(float(x)) for x in t["center"])

    holes = base.get("holes", [])
    assert isinstance(holes, list) and len(holes) >= 1
    for h in holes:
        assert len(h["center"]) == 3
        axis = h["axis"]
        norm = math.sqrt(sum(float(a) ** 2 for a in axis))
        assert norm == pytest.approx(1.0, abs=1e-3)
        assert float(h["diameter_mm"]) > 0.0
    # 608 bearing bore diameter is 2 * (11.0 + tol.tight=0.10) = 22.2 mm
    assert any(abs(float(h["diameter_mm"]) - 22.2) <= 0.5 for h in holes)


def test_f20_t1_inspect_named_config_pose_delta(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj, config="closed")
    res_closed = cli.run(
        ["inspect", "lid", "--config", "closed", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_closed, EXIT_OK)
    env_closed = assert_envelope(res_closed, command="inspect", ok=True)
    lid_closed = _extract_inspected_parts(env_closed["data"])[0]

    _build_and_load_scene(cli, proj, config="open")
    res_open = cli.run(
        ["inspect", "lid", "--config", "open", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_open, EXIT_OK)
    env_open = assert_envelope(res_open, command="inspect", ok=True)
    lid_open = _extract_inspected_parts(env_open["data"])[0]

    assert lid_open["bbox"]["max"][2] > lid_closed["bbox"]["max"][2] + 20.0


def test_f20_t1_inspect_external_step_asset(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    step_bytes = (fixtures_dir / "assets" / "valid_box.step").read_bytes()
    proj = project_factory.create_project(
        name="inspect_step",
        extra_files={"assets/valid_box.step": step_bytes},
    )
    res = cli.run(
        ["inspect", "assets/valid_box.step", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="inspect", ok=True)
    part = _extract_inspected_parts(env["data"])[0]
    assert _bbox_spans(part["bbox"]) == pytest.approx((20.0, 15.0, 10.0), abs=0.2)
    assert part["volume_mm3"] == pytest.approx(3000.0, abs=5.0)
    assert part["is_watertight"] is True


def test_f20_t1_inspect_external_stl_ascii_and_binary(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    proj = project_factory.create_project(
        name="inspect_stl",
        extra_files={
            "assets/valid_box_ascii.stl": (fixtures_dir / "assets" / "valid_box_ascii.stl").read_bytes(),
            "assets/valid_box_binary.stl": (fixtures_dir / "assets" / "valid_box_binary.stl").read_bytes(),
        },
    )
    for rel in ("assets/valid_box_ascii.stl", "assets/valid_box_binary.stl"):
        res = cli.run(["inspect", rel, "--dir", str(proj), "--json"], cwd=proj)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="inspect", ok=True)
        part = _extract_inspected_parts(env["data"])[0]
        assert _bbox_spans(part["bbox"]) == pytest.approx((10.0, 10.0, 10.0), abs=0.1)
        assert part["volume_mm3"] == pytest.approx(1000.0, abs=5.0)
        assert part["is_watertight"] is True


def test_f20_t1_inspect_external_3mf_asset(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    fixtures_dir: Path,
) -> None:
    proj = project_factory.create_project(
        name="inspect_3mf",
        extra_files={
            "assets/valid_box.3mf": (fixtures_dir / "assets" / "valid_box.3mf").read_bytes(),
        },
    )
    res = cli.run(["inspect", "assets/valid_box.3mf", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="inspect", ok=True)
    part = _extract_inspected_parts(env["data"])[0]
    assert _bbox_spans(part["bbox"]) == pytest.approx((10.0, 10.0, 10.0), abs=0.1)
    assert part["volume_mm3"] == pytest.approx(1000.0, abs=5.0)
    assert part["is_watertight"] is True


# ===========================================================================
# F21: `subcad check` (6 Tier 1 tests)
# ===========================================================================


def test_f21_t1_check_valid_box_passes(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
    res = cli.run(["check", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, issues, collisions = _extract_check_summary(env["data"])
    assert "passed" in dfm and dfm["passed"] is True
    assert collisions == []
    assert [i for i in issues if i.get("severity") == "error"] == []
    if dfm.get("bed_contact_area_mm2") is not None:
        assert float(dfm["bed_contact_area_mm2"]) == pytest.approx(400.0, abs=5.0)
    if dfm.get("fits_build_volume") is not None:
        assert dfm["fits_build_volume"] is True


def test_f21_t1_check_articulated_enclosure_all_configs_and_sweep(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    for cfg in ("default", "open", "closed"):
        res = cli.run(
            ["check", "--sweep-joints", "--config", cfg, "--dir", str(proj), "--json"],
            cwd=proj,
        )
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="check", ok=True)
        dfm, _, collisions = _extract_check_summary(env["data"])
        assert "passed" in dfm and dfm["passed"] is True
        assert collisions == []


def test_f21_t1_check_45deg_chamfer_and_short_bridge_pass(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="safe_chamfer_and_bridge",
        main_py="""from build123d import Align, Box, BuildPart, BuildSketch, Locations, Plane, Polygon, extrude, loft
from subcad import part


@part(name="chamfer_bridge_part", material="PLA", color="#2B6CB0", printable=True)
def build_part():
    with BuildPart() as p:
        # Left and right grounded piers with a 4.0 mm span horizontal bridge (<= 5.0 mm)
        with Locations((-5.0, 0.0, 0.0)):
            Box(6.0, 12.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((5.0, 0.0, 0.0)):
            Box(6.0, 12.0, 12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 9.0)):
            Box(4.0, 12.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # 43 deg flared overhang on +X side (< 45 deg limit)
        with BuildSketch(Plane.XY.offset(6.0)):
            Polygon([(5.0, -6.0), (8.0, -6.0), (8.0, 6.0), (5.0, 6.0)])
        with BuildSketch(Plane.XY.offset(12.0)):
            Polygon([(5.0, -6.0), (13.6, -6.0), (13.6, 6.0), (5.0, 6.0)])
        loft()
        # Vertical section (>= 2.0 mm) above z=12.0 so the flare ends in an obtuse 137 deg edge, not an acute tip
        with Locations((9.3, 0.0, 12.0)):
            Box(8.6, 12.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
""",
    )
    _build_and_load_scene(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, issues, collisions = _extract_check_summary(env["data"])
    assert "passed" in dfm and dfm["passed"] is True
    assert collisions == []
    overhang_errors = [
        i for i in issues if i.get("kind") == "overhang" and i.get("severity") == "error"
    ]
    assert overhang_errors == []


def test_f21_t1_check_print_orientation_resolves_overhang_and_bed(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="oriented_print_part",
        cad_toml={"project_name": "oriented_print_part", "bed": (100.0, 100.0, 25.0)},
        main_py="""from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(
    name="reoriented_t_bar",
    material="PLA",
    color="#2B6CB0",
    print_orientation=(180, 0, 0),
    printable=True,
)
def build_reoriented():
    with BuildPart() as p:
        # In assembly pose: tiny bottom foot + wide top plate at z=15..20 (inverted T).
        # Flipped 180 deg around X for printing: 24x24 plate sits flat on the z=0 bed!
        with Locations((0.0, 0.0, 0.0)):
            Box(6.0, 6.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 15.0)):
            Box(24.0, 24.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
""",
    )
    _build_and_load_scene(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, _, collisions = _extract_check_summary(env["data"])
    assert "passed" in dfm and dfm["passed"] is True
    assert collisions == []
    if dfm.get("fits_build_volume") is not None:
        assert dfm["fits_build_volume"] is True
    if dfm.get("bed_contact_area_mm2") is not None:
        assert float(dfm["bed_contact_area_mm2"]) >= 4.0


def test_f21_t1_check_non_printable_ref_part_skips_dfm(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="non_printable_ref_dfm",
        main_py="""from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="base_tray", material="PLA", color="#2B6CB0", printable=True)
def build_base():
    return Box(40.0, 40.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="floating_ref_pcb", material="FR4", color="#2F855A", printable=False)
def build_ref_pcb():
    # Floating at z=15 with thin 0.3 mm thickness and huge X=400 span, but printable=False
    with BuildPart() as p:
        with Locations((0.0, 0.0, 15.0)):
            Box(300.0, 20.0, 0.3, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="ref_asm")
def main_assembly():
    return Compound(label="ref_asm", children=[build_base(), build_ref_pcb()])
""",
    )
    _build_and_load_scene(cli, proj)
    res = cli.run(["check", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, _, collisions = _extract_check_summary(env["data"])
    assert "passed" in dfm and dfm["passed"] is True
    assert collisions == []


def test_f21_t1_check_custom_sweep_steps(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    res = cli.run(
        ["check", "--sweep-joints", "--sweep-steps", "6", "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="check", ok=True)
    dfm, _, collisions = _extract_check_summary(env["data"])
    assert "passed" in dfm and dfm["passed"] is True
    assert collisions == []


# ===========================================================================
# F22: `subcad render` (6 Tier 1 tests)
# ===========================================================================


def test_f22_t1_render_default_iso_png(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    out_png = proj / "exports" / "iso.png"
    res = cli.run(
        ["render", "--out", str(out_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="render", ok=True)
    pngs = _collect_png_paths(env["data"], proj, explicit_out=out_png)
    assert len(pngs) >= 1
    info = validate_png(pngs[0], min_width=1280, min_height=960, require_variance=True)
    assert info.width == 1280 and info.height == 960


def test_f22_t1_render_multiview_ortho_and_iso(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    views_dir = proj / "exports" / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = views_dir / "render.png"
    res = cli.run(
        [
            "render",
            "--views",
            "iso,front,back,left,right,top,bottom",
            "--width",
            "640",
            "--height",
            "480",
            "--out",
            str(out_prefix),
            "--dir",
            str(proj),
            "--json",
        ],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="render", ok=True)
    pngs = _collect_png_paths(env["data"], proj, explicit_out=out_prefix)
    assert len(pngs) >= 7
    for p in pngs:
        info = validate_png(p, min_width=640, min_height=480, require_variance=True)
        assert info.width == 640 and info.height == 480

    front_png = next((p for p in pngs if "front" in p.name.lower()), pngs[0])
    top_png = next((p for p in pngs if "top" in p.name.lower()), pngs[1])
    assert front_png.read_bytes() != top_png.read_bytes()


def test_f22_t1_render_custom_camera_part_point_zoom(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    cam_png = proj / "cam.png"
    part_png = proj / "part.png"
    pt_png = proj / "pt.png"

    invocations = (
        ["render", "--camera", "110,-110,80", "--target", "0,0,15", "--width", "512", "--height", "512", "--out", str(cam_png), "--dir", str(proj), "--json"],
        ["render", "--part", "latch", "--zoom", "2.0", "--width", "512", "--height", "512", "--out", str(part_png), "--dir", str(proj), "--json"],
        ["render", "--point", "0,32.5,22", "--zoom", "3.0", "--width", "512", "--height", "512", "--out", str(pt_png), "--dir", str(proj), "--json"],
    )
    rendered: list[Path] = []
    for args, target_p in zip(invocations, (cam_png, part_png, pt_png)):
        res = cli.run(args, cwd=proj)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="render", ok=True)
        pngs = _collect_png_paths(env["data"], proj, explicit_out=target_p)
        assert len(pngs) >= 1
        validate_png(pngs[0], min_width=512, min_height=512, require_variance=True)
        rendered.append(pngs[0])

    assert len({p.read_bytes() for p in rendered}) == 3


def test_f22_t1_render_section_plane_with_cap(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    full_png = proj / "full.png"
    sec_z_png = proj / "sec_z.png"
    sec_x_png = proj / "sec_x.png"

    for args, target_p in (
        (["render", "--views", "iso", "--width", "512", "--height", "512", "--out", str(full_png), "--dir", str(proj), "--json"], full_png),
        (["render", "--views", "iso", "--section", "z=12", "--width", "512", "--height", "512", "--out", str(sec_z_png), "--dir", str(proj), "--json"], sec_z_png),
        (["render", "--views", "iso", "--section", "x=0", "--width", "512", "--height", "512", "--out", str(sec_x_png), "--dir", str(proj), "--json"], sec_x_png),
    ):
        res = cli.run(args, cwd=proj)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="render", ok=True)
        pngs = _collect_png_paths(env["data"], proj, explicit_out=target_p)
        assert len(pngs) >= 1
        validate_png(pngs[0], min_width=512, min_height=512, require_variance=True)

    full_bytes = _collect_png_paths(None, proj, explicit_out=full_png)[0].read_bytes()
    sec_z_bytes = _collect_png_paths(None, proj, explicit_out=sec_z_png)[0].read_bytes()
    sec_x_bytes = _collect_png_paths(None, proj, explicit_out=sec_x_png)[0].read_bytes()
    assert sec_z_bytes != full_bytes
    assert sec_x_bytes != full_bytes


def test_f22_t1_render_xray_and_config_switch(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    opaque_png = proj / "opaque.png"
    xray_png = proj / "xray.png"
    open_png = proj / "open_cfg.png"

    for args, target_p in (
        (["render", "--views", "iso", "--width", "512", "--height", "512", "--out", str(opaque_png), "--dir", str(proj), "--json"], opaque_png),
        (["render", "--views", "iso", "--xray", "--width", "512", "--height", "512", "--out", str(xray_png), "--dir", str(proj), "--json"], xray_png),
        (["render", "--views", "iso", "--config", "open", "--width", "512", "--height", "512", "--out", str(open_png), "--dir", str(proj), "--json"], open_png),
    ):
        res = cli.run(args, cwd=proj)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="render", ok=True)
        pngs = _collect_png_paths(env["data"], proj, explicit_out=target_p)
        assert len(pngs) >= 1
        validate_png(pngs[0], min_width=512, min_height=512, require_variance=True)

    assert _collect_png_paths(None, proj, explicit_out=xray_png)[0].read_bytes() != _collect_png_paths(None, proj, explicit_out=opaque_png)[0].read_bytes()
    assert _collect_png_paths(None, proj, explicit_out=open_png)[0].read_bytes() != _collect_png_paths(None, proj, explicit_out=opaque_png)[0].read_bytes()


def test_f22_t1_render_dfm_and_collision_overlays(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    dfm_proj = project_factory.create_project(
        name="render_dfm_overlay",
        main_py="""from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="blue_overhang_part", material="PLA", color="#2B6CB0", printable=True)
def build_overhang():
    with BuildPart() as p:
        # Grounded pillar: [-10,10] x [-10,10] x [0,20]
        Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # 90 deg downward overhang wing (normal (0, 0, -1) at z=14, directly visible from bottom view)
        with Locations((17.5, 0.0, 14.0)):
            Box(15.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
""",
    )
    _build_and_load_scene(cli, dfm_proj)
    plain_dfm_png = dfm_proj / "dfm_plain.png"
    dfm_png = dfm_proj / "dfm_overlay.png"

    res_plain_dfm = cli.run(
        [
            "render",
            "--views",
            "bottom",
            "--overlay",
            "none",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(plain_dfm_png),
            "--dir",
            str(dfm_proj),
            "--json",
        ],
        cwd=dfm_proj,
    )
    assert_exit_code(res_plain_dfm, EXIT_OK)
    env_plain_dfm = assert_envelope(res_plain_dfm, command="render", ok=True)
    plain_dfm_paths = _collect_png_paths(env_plain_dfm["data"], dfm_proj, explicit_out=plain_dfm_png)
    assert len(plain_dfm_paths) >= 1
    plain_dfm_info = validate_png(
        plain_dfm_paths[0], min_width=512, min_height=512, require_variance=True
    )
    assert plain_dfm_info.hue_fractions.get("red", 0.0) < 0.0005
    assert plain_dfm_info.hue_fractions.get("amber", 0.0) < 0.0005

    res_dfm = cli.run(
        [
            "render",
            "--views",
            "bottom",
            "--overlay",
            "dfm",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(dfm_png),
            "--dir",
            str(dfm_proj),
            "--json",
        ],
        cwd=dfm_proj,
    )
    assert_exit_code(res_dfm, EXIT_OK)
    env_dfm = assert_envelope(res_dfm, command="render", ok=True)
    dfm_paths = _collect_png_paths(env_dfm["data"], dfm_proj, explicit_out=dfm_png)
    assert len(dfm_paths) >= 1
    dfm_info = validate_png(dfm_paths[0], min_width=512, min_height=512, require_variance=True)
    assert dfm_paths[0].read_bytes() != plain_dfm_paths[0].read_bytes()
    assert (
        dfm_info.hue_fractions.get("red", 0.0) >= 0.0005
        or dfm_info.hue_fractions.get("amber", 0.0) >= 0.0005
    )

    col_proj = project_factory.create_project(
        name="render_collision_overlay",
        main_py="""from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="part_a", material="PLA", color="#2B6CB0", printable=True)
def build_part_a():
    with BuildPart() as p:
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@part(name="part_b", material="PLA", color="#48BB78", printable=True)
def build_part_b():
    with BuildPart() as p:
        # Overlaps part_a in x in [15, 20], y in [0, 20], z in [0, 10] -> 1000 mm^3
        with Locations((25.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="blue_green_collision_asm")
def main_assembly():
    return Compound(label="blue_green_collision_asm", children=[build_part_a(), build_part_b()])
""",
    )
    _build_and_load_scene(cli, col_proj)
    plain_col_png = col_proj / "col_plain.png"
    col_png = col_proj / "col_overlay.png"

    res_plain_col = cli.run(
        [
            "render",
            "--views",
            "iso",
            "--overlay",
            "none",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(plain_col_png),
            "--dir",
            str(col_proj),
            "--json",
        ],
        cwd=col_proj,
    )
    assert_exit_code(res_plain_col, EXIT_OK)
    env_plain_col = assert_envelope(res_plain_col, command="render", ok=True)
    plain_col_paths = _collect_png_paths(env_plain_col["data"], col_proj, explicit_out=plain_col_png)
    assert len(plain_col_paths) >= 1
    plain_col_info = validate_png(
        plain_col_paths[0], min_width=512, min_height=512, require_variance=True
    )
    assert plain_col_info.hue_fractions.get("red", 0.0) < 0.0005

    res_col = cli.run(
        [
            "render",
            "--views",
            "iso",
            "--overlay",
            "collision",
            "--width",
            "512",
            "--height",
            "512",
            "--out",
            str(col_png),
            "--dir",
            str(col_proj),
            "--json",
        ],
        cwd=col_proj,
    )
    assert_exit_code(res_col, EXIT_OK)
    env_col = assert_envelope(res_col, command="render", ok=True)
    col_paths = _collect_png_paths(env_col["data"], col_proj, explicit_out=col_png)
    assert len(col_paths) >= 1
    assert col_paths[0].read_bytes() != plain_col_paths[0].read_bytes()
    validate_png(
        col_paths[0],
        min_width=512,
        min_height=512,
        require_variance=True,
        required_hues=["red"],
    )


# ===========================================================================
# F23: `subcad diff` (6 Tier 1 tests)
# ===========================================================================


def test_f23_t1_diff_latest_snapshot_volume_and_bbox(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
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

    res = cli.run(["diff", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    _assert_diff_volume_delta(env["data"], 2000.0)


def test_f23_t1_diff_explicit_snapshot_id(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)  # 20x20x10 = 4000
    snaps_v1 = _snapshot_dirs(tmp_project)
    assert len(snaps_v1) == 1
    snap_1 = snaps_v1[0].name

    for width in (25.0, 35.0):
        (tmp_project / "main.py").write_text(
            f"""from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box({width}, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
            encoding="utf-8",
        )
        _build_and_load_scene(cli, tmp_project)

    res = cli.run(["diff", snap_1, "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    # v3 (7000) - v1 (4000) = +3000 mm^3, +15 mm X
    _assert_diff_volume_delta(env["data"], 3000.0)


def test_f23_t1_diff_against_git_commit_ref(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(name="diff_git_ref", init_git=True)
    _build_and_load_scene(cli, proj)
    project_factory.commit_all(proj, "v1")

    (proj / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    project_factory.commit_all(proj, "v2")
    _build_and_load_scene(cli, proj)

    res = cli.run(["diff", "HEAD~1", "--dir", str(proj), "--json"], cwd=proj)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    _assert_diff_volume_delta(env["data"], 4000.0)


def test_f23_t1_diff_new_and_resolved_dfm_and_collisions(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)

    # Introduce 90 deg overhang + collision
    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="part_a", material="PLA", color="#2B6CB0", printable=True)
def build_a():
    with BuildPart() as p:
        Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((17.5, 0.0, 14.0)):
            Box(15.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@part(name="part_b", material="PLA", color="#E53E3E", printable=True)
def build_b():
    with BuildPart() as p:
        with Locations((5.0, 0.0, 0.0)):
            Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="regressed")
def main_asm():
    return Compound(label="regressed", children=[build_a(), build_b()])
""",
        encoding="utf-8",
    )
    _build_and_load_scene(cli, tmp_project)
    res_reg = cli.run(["diff", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res_reg, EXIT_OK)
    env_reg = assert_envelope(res_reg, command="diff", ok=True)
    reg_text = json.dumps(env_reg["data"]).lower()
    assert "overhang" in reg_text or "dfm" in reg_text
    assert "collision" in reg_text

    # Fix back to clean single box
    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="part_a", material="PLA", color="#2B6CB0", printable=True)
def build_a():
    return Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    _build_and_load_scene(cli, tmp_project)
    res_fix = cli.run(["diff", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res_fix, EXIT_OK)
    env_fix = assert_envelope(res_fix, command="diff", ok=True)
    fix_text = json.dumps(env_fix["data"]).lower()
    assert "resolved" in fix_text


def test_f23_t1_diff_visual_png_hues(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="diff_visual",
        main_py="""from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    with BuildPart() as p:
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
""",
    )
    _build_and_load_scene(cli, proj)

    (proj / "main.py").write_text(
        """from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    with BuildPart() as p:
        # Shifted so [0,5] is removed (red), [20,30] is added (green), [5,20] unchanged
        with Locations((17.5, 10.0, 0.0)):
            Box(25.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
""",
        encoding="utf-8",
    )
    _build_and_load_scene(cli, proj)

    diff_png = proj / "diff.png"
    res = cli.run(
        ["diff", "--visual", "--out", str(diff_png), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    pngs = _collect_png_paths(env["data"], proj, explicit_out=diff_png)
    assert len(pngs) >= 1
    validate_png(
        pngs[0],
        min_width=64,
        min_height=64,
        require_variance=True,
        required_hues=["green", "red"],
    )


def test_f23_t1_diff_identical_builds_zero_delta(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
    _build_and_load_scene(cli, tmp_project)

    res = cli.run(["diff", "--dir", str(tmp_project), "--json"], cwd=tmp_project)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="diff", ok=True)
    data = env["data"]
    assert isinstance(data, dict) and len(data) > 0
    metric_keys = (
        "volume_delta_mm3",
        "volume_delta",
        "deltas",
        "parts",
        "summary",
        "dfm_delta",
        "new_issues",
        "new_dfm_issues",
        "new_collisions",
    )
    assert any(k in data for k in metric_keys), (
        f"Expected concrete diff metric key in {metric_keys!r}, got data={data!r}"
    )
    if "volume_delta_mm3" in data:
        assert float(data["volume_delta_mm3"]) == pytest.approx(0.0, abs=1e-3)
    if "volume_delta" in data:
        assert float(data["volume_delta"]) == pytest.approx(0.0, abs=1e-3)
    if isinstance(data.get("deltas"), dict) and "volume_delta_mm3" in data["deltas"]:
        assert float(data["deltas"]["volume_delta_mm3"]) == pytest.approx(0.0, abs=1e-3)
    if isinstance(data.get("summary"), dict) and "volume_delta_mm3" in data["summary"]:
        assert float(data["summary"]["volume_delta_mm3"]) == pytest.approx(0.0, abs=1e-3)
    if isinstance(data.get("parts"), list):
        for p in data["parts"]:
            if isinstance(p, dict) and "volume_delta_mm3" in p:
                assert float(p["volume_delta_mm3"]) == pytest.approx(0.0, abs=1e-3)
    for k in (
        "new_dfm_issues",
        "resolved_dfm_issues",
        "new_collisions",
        "resolved_collisions",
        "new_issues",
        "resolved_issues",
    ):
        if k in data:
            assert data[k] == [] or data[k] == 0


# ===========================================================================
# F25: `subcad export` (6 Tier 1 tests)
# ===========================================================================


def test_f25_t1_export_step_assembly(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    out_step = proj / "exports" / "asm.step"
    res = cli.run(
        ["export", "--format", "step", "--out", str(out_step), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="export", ok=True)
    info = validate_step(out_step)
    assert info.solid_count >= 1
    assert info.face_count >= 6


def test_f25_t1_export_stl_mesh(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
    out_stl = tmp_project / "exports" / "box.stl"
    res = cli.run(
        ["export", "--format", "stl", "--out", str(out_stl), "--dir", str(tmp_project), "--json"],
        cwd=tmp_project,
    )
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="export", ok=True)
    info = validate_stl(out_stl)
    assert info.triangle_count >= 12
    spans = tuple(info.bbox_max[i] - info.bbox_min[i] for i in range(3))
    assert spans == pytest.approx((20.0, 20.0, 10.0), abs=0.1)


def test_f25_t1_export_3mf_dual_schema_excludes_non_printable(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    out_3mf = proj / "exports" / "enclosure.3mf"
    res = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="export", ok=True)
    info = validate_3mf(
        out_3mf,
        expected_parts=["base", "lid", "latch"],
        excluded_parts=["pcb", "m3_screws", "bearing_608"],
        require_printable_attr=True,
    )
    assert info.unit == "millimeter"
    assert info.has_production_uuids is True
    assert {"PLA", "PETG"}.issubset({t.upper() for t in info.filament_types})
    cols_upper = {c.upper() for c in info.filament_colours}
    assert {"#2B6CB0", "#48BB78", "#ED8936"}.issubset(cols_upper)


def test_f25_t1_export_applies_print_orientation(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="export_oriented",
        main_py="""from build123d import Align, Box
from subcad import part


@part(
    name="tall_bar",
    material="PLA",
    color="#2B6CB0",
    print_orientation=(0, 90, 0),
    printable=True,
)
def build_tall_bar():
    return Box(10.0, 10.0, 40.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )
    _build_and_load_scene(cli, proj)

    out_stl = proj / "exports" / "bar.stl"
    res_stl = cli.run(
        ["export", "--format", "stl", "--out", str(out_stl), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_stl, EXIT_OK)
    assert_envelope(res_stl, command="export", ok=True)
    stl_info = validate_stl(out_stl)
    spans = tuple(stl_info.bbox_max[i] - stl_info.bbox_min[i] for i in range(3))
    assert spans[2] == pytest.approx(10.0, abs=0.2)
    assert max(spans[0], spans[1]) == pytest.approx(40.0, abs=0.2)

    out_3mf = proj / "exports" / "bar.3mf"
    res_3mf = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_3mf, EXIT_OK)
    assert_envelope(res_3mf, command="export", ok=True)
    validate_3mf(out_3mf, expected_parts=["tall_bar"])


def test_f25_t1_export_multi_plate_2d_packing(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="multi_plate_pack",
        cad_toml={"project_name": "multi_plate_pack", "bed": (100.0, 100.0, 100.0)},
        main_py="""from build123d import Align, Box, Compound
from subcad import assembly, part


@part(name="p1", material="PLA", color="#2B6CB0", printable=True)
def build_p1():
    return Box(60.0, 60.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="p2", material="PLA", color="#48BB78", printable=True)
def build_p2():
    return Box(60.0, 60.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="p3", material="PLA", color="#ED8936", printable=True)
def build_p3():
    return Box(60.0, 60.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@part(name="p4", material="PLA", color="#9F7AEA", printable=True)
def build_p4():
    return Box(60.0, 60.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))


@assembly(name="multi_plate_asm")
def main_asm():
    return Compound(label="multi_plate_asm", children=[build_p1(), build_p2(), build_p3(), build_p4()])
""",
    )
    _build_and_load_scene(cli, proj)

    out_3mf = proj / "exports" / "packed.3mf"
    res = cli.run(
        ["export", "--format", "3mf", "--out", str(out_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="export", ok=True)
    info = validate_3mf(out_3mf, expected_parts=["p1", "p2", "p3", "p4"])
    assert info.plate_count >= 2


def test_f25_t1_export_single_part_config_and_default_format(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    lid_stl = proj / "exports" / "lid.stl"
    res_lid = cli.run(
        ["export", "--format", "stl", "--part", "lid", "--out", str(lid_stl), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_lid, EXIT_OK)
    assert_envelope(res_lid, command="export", ok=True)
    lid_info = validate_stl(lid_stl)
    lid_spans = tuple(lid_info.bbox_max[i] - lid_info.bbox_min[i] for i in range(3))
    assert lid_spans[0] == pytest.approx(80.0, abs=0.5)

    open_step = proj / "exports" / "open.step"
    closed_step = proj / "exports" / "closed.step"
    cli.run(
        ["export", "--format", "step", "--config", "open", "--out", str(open_step), "--dir", str(proj), "--json"],
        cwd=proj,
        expect_exit=EXIT_OK,
    )
    cli.run(
        ["export", "--format", "step", "--config", "closed", "--out", str(closed_step), "--dir", str(proj), "--json"],
        cwd=proj,
        expect_exit=EXIT_OK,
    )
    validate_step(open_step)
    validate_step(closed_step)
    assert open_step.read_bytes() != closed_step.read_bytes()

    def_3mf = proj / "exports" / "default_fmt.3mf"
    res_def = cli.run(
        ["export", "--out", str(def_3mf), "--dir", str(proj), "--json"],
        cwd=proj,
    )
    assert_exit_code(res_def, EXIT_OK)
    assert_envelope(res_def, command="export", ok=True)
    validate_3mf(def_3mf, expected_parts=["base", "lid", "latch"], excluded_parts=["pcb"])


# ===========================================================================
# F26: `subcad guide` (5 Tier 1 tests)
# ===========================================================================


def test_f26_t1_guide_default_overview_lists_all_seven_topics(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res = cli.run(["guide", "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="guide", ok=True)
    data = env["data"]
    assert data["topic"] == "overview"
    topics = {item["name"] for item in data["available_topics"]}
    assert topics == {"sdk", "fdm", "cli", "joints", "tags", "profiles", "workflow"}
    assert len(data["sections"]) >= 1
    assert len(data["content"].strip()) > 50


@pytest.mark.parametrize(
    "topic",
    ["overview", "sdk", "fdm", "cli", "joints", "tags", "profiles", "workflow"],
)
def test_f26_t1_guide_all_canonical_topics_and_overview(
    cli: SubcadCli,
    tmp_path: Path,
    topic: str,
) -> None:
    res = cli.run(["guide", topic, "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="guide", ok=True)
    data = env["data"]
    assert data["topic"] == topic
    assert isinstance(data["title"], str) and data["title"].strip()
    assert isinstance(data["summary"], str) and data["summary"].strip()
    assert isinstance(data["sections"], list) and len(data["sections"]) >= 1
    assert isinstance(data["content"], str) and data["content"].strip()


def test_f26_t1_guide_case_insensitive_and_trimmed_lookup(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    res_sdk = cli.run(["guide", "  SDK ", "--json"], cwd=tmp_path)
    assert_exit_code(res_sdk, EXIT_OK)
    assert assert_envelope(res_sdk, command="guide", ok=True)["data"]["topic"] == "sdk"

    res_ov = cli.run(["guide", "OVERVIEW", "--json"], cwd=tmp_path)
    assert_exit_code(res_ov, EXIT_OK)
    assert assert_envelope(res_ov, command="guide", ok=True)["data"]["topic"] == "overview"


def test_f26_t1_guide_works_offline_without_project_dir(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "no_project_here"
    empty_dir.mkdir()
    isolated_home = tmp_path / "isolated_home"
    isolated_home.mkdir()
    res = cli.run(
        ["guide", "fdm", "--json"],
        cwd=empty_dir,
        env={
            "HOME": str(isolated_home),
            "SUBCAD_DATA_DIR": str(isolated_home / "data"),
            "SUBCAD_RUNTIME_DIR": str(isolated_home / "rt"),
        },
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="guide", ok=True)
    assert env["data"]["topic"] == "fdm"
    assert env["data"]["sections"]


def test_f26_t1_guide_topic_contents_match_v1_contracts(
    cli: SubcadCli,
    tmp_path: Path,
) -> None:
    by_topic: dict[str, str] = {}
    for topic in ("cli", "fdm", "profiles", "joints", "sdk", "tags", "workflow", "overview"):
        res = cli.run(["guide", topic, "--json"], cwd=tmp_path)
        assert_exit_code(res, EXIT_OK)
        content = assert_envelope(res, command="guide", ok=True)["data"]["content"]
        assert "cad_sdk" not in content
        by_topic[topic] = content

    for code in ("0", "1", "2", "3", "--json"):
        assert code in by_topic["cli"]
    for kw in ("teardrop_hole", "heat_set_insert", "45"):
        assert kw in by_topic["fdm"]
    for mat in ("PLA", "PETG", "ABS", "TPU"):
        assert mat in by_topic["profiles"]
    for jkind in ("RevoluteJoint", "LinearJoint"):
        assert jkind in by_topic["joints"]


# ===========================================================================
# F30: `cad.toml` Profiles (5 Tier 1 tests)
# ===========================================================================


def test_f30_t1_minimal_cad_toml_applies_all_builtin_defaults(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="minimal_toml",
        cad_toml='[project]\nname = "minimal_toml"\n',
        main_py="""from build123d import Align, Box
from subcad import part, printer, tol


@part(name="defaults_box", material="PLA", color="#2B6CB0", printable=True)
def build_defaults():
    return Box(
        printer.bed[0] * 0.1,
        printer.nozzle * 10.0,
        tol.loose * 10.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    assert scene["printer"]["bed"] == pytest.approx([256.0, 256.0, 256.0], abs=1e-3)
    assert scene["printer"]["nozzle"] == pytest.approx(0.4, abs=1e-6)
    assert scene["printer"]["min_wall"] == pytest.approx(0.8, abs=1e-6)
    p = _find_part(scene, "defaults_box")
    assert _bbox_spans(p["bbox"]) == pytest.approx((25.6, 4.0, 3.5), abs=0.1)


def test_f30_t1_custom_printer_profile_propagates_to_scene_and_sdk(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="custom_printer",
        cad_toml={
            "project_name": "custom_printer",
            "printer_name": "prusa_mini",
            "bed": (180.0, 180.0, 180.0),
            "nozzle": 0.6,
            "min_wall": 1.2,
            "layer_height": 0.3,
        },
        main_py="""from build123d import Align, Box
from subcad import part, printer


@part(name="printer_box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(
        printer.bed[0] * 0.1,
        printer.nozzle * 10.0,
        printer.min_wall * 10.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    assert scene["printer"]["name"] == "prusa_mini"
    assert scene["printer"]["bed"] == pytest.approx([180.0, 180.0, 180.0], abs=1e-3)
    assert scene["printer"]["nozzle"] == pytest.approx(0.6, abs=1e-6)
    assert scene["printer"]["min_wall"] == pytest.approx(1.2, abs=1e-6)
    p = _find_part(scene, "printer_box")
    assert _bbox_spans(p["bbox"]) == pytest.approx((18.0, 6.0, 12.0), abs=0.1)


@pytest.mark.parametrize(
    ("material", "expected_dims"),
    [
        ("PLA", (10.0, 20.0, 35.0)),
        ("PETG", (15.0, 25.0, 40.0)),
        ("ABS", (15.0, 25.0, 40.0)),
        ("TPU", (10.0, 25.0, 45.0)),
    ],
)
def test_f30_t1_builtin_material_profiles_pla_petg_abs_tpu(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    material: str,
    expected_dims: tuple[float, float, float],
) -> None:
    proj = project_factory.create_project(
        name=f"mat_{material.lower()}",
        cad_toml=f"""[project]
name = "mat_{material.lower()}"

[material]
default = "{material}"
""",
        main_py="""from build123d import Align, Box
from subcad import part, tol


@part(name="tol_box", printable=True)
def build_tol_box():
    return Box(
        tol.tight * 100.0,
        tol.slip * 100.0,
        tol.loose * 100.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    p = _find_part(scene, "tol_box")
    assert _bbox_spans(p["bbox"]) == pytest.approx(expected_dims, abs=0.1)


def test_f30_t1_tolerance_overrides_and_custom_material_profile(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="tol_override_asa",
        cad_toml=generate_cad_toml(
            project_name="tol_override_asa",
            default_material="ASA",
            material_profiles={
                "ASA": {"tight": 0.14, "slip": 0.24, "loose": 0.42, "min_wall": 0.9},
            },
            extra_toml="[tolerances]\nslip = 0.28\n",
        ),
        main_py="""from build123d import Align, Box
from subcad import part, tol


@part(name="asa_box", material="ASA", printable=True)
def build_asa():
    return Box(
        tol.tight * 100.0,
        tol.slip * 100.0,
        tol.loose * 100.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    p = _find_part(scene, "asa_box")
    assert _bbox_spans(p["bbox"]) == pytest.approx((14.0, 28.0, 42.0), abs=0.1)


def test_f30_t1_export_configs_and_sandbox_profile_sections(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="all_sections_toml",
        cad_toml={
            "project_name": "all_sections_toml",
            "default_config": "alt",
            "default_format": "STEP",
            "plate_gap": 8.0,
            "part_spacing": 6.0,
            "cpu_timeout_secs": 25,
            "max_memory_mb": 1024,
        },
        main_py="""from build123d import Align, Box
from subcad import config, part


def make_cfg_box(width: float):
    @part(name="cfg_box", printable=True)
    def _build():
        return Box(width, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return _build()


@config("default", description="Default profile config")
def cfg_default():
    return make_cfg_box(10.0)


@config("alt", description="Alternate profile config")
def cfg_alt():
    return make_cfg_box(25.0)
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    assert scene["active_config"] == "alt"
    assert "alt" in scene["configs"]


# ===========================================================================
# F31: Git-Native Layout & `.cad/` Snapshots (5 Tier 1 tests)
# ===========================================================================


def test_f31_t1_gitignore_keeps_cad_artifacts_untracked_after_build(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    proj = tmp_path / "git_ignored_proj"
    cli.run(["init", str(proj), "--json"], cwd=tmp_path, expect_exit=EXIT_OK)
    project_factory.init_git(proj, message="Initial init")

    _build_and_load_scene(cli, proj)
    status = _run_git(proj, ["status", "--porcelain"]).stdout.strip()
    assert status == ""


def test_f31_t1_first_build_creates_snapshot_with_scene_and_metrics(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
    snaps = _snapshot_dirs(tmp_project)
    assert len(snaps) == 1
    snap = snaps[0]
    assert "_" in snap.name
    scene_file = snap / "scene.json"
    metrics_file = snap / "metrics.json"
    assert scene_file.is_file()
    assert metrics_file.is_file()
    validate_scene_json(scene_file, check_meshes=False)
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert isinstance(metrics, dict) and len(metrics) > 0


def test_f31_t1_second_build_creates_new_immutable_snapshot(
    cli: SubcadCli,
    tmp_project: Path,
) -> None:
    _build_and_load_scene(cli, tmp_project)
    snaps1 = _snapshot_dirs(tmp_project)
    assert len(snaps1) == 1
    snap1_dir = snaps1[0]
    snap1_scene_bytes = (snap1_dir / "scene.json").read_bytes()
    snap1_metrics_bytes = (snap1_dir / "metrics.json").read_bytes()

    (tmp_project / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(30.0, 30.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    _build_and_load_scene(cli, tmp_project)

    snaps2 = _snapshot_dirs(tmp_project)
    assert len(snaps2) == 2
    assert (snap1_dir / "scene.json").read_bytes() == snap1_scene_bytes
    assert (snap1_dir / "metrics.json").read_bytes() == snap1_metrics_bytes

    newest = next(s for s in snaps2 if s != snap1_dir)
    newest_scene = validate_scene_json(newest / "scene.json", check_meshes=False)
    assert _find_part(newest_scene, "box")["volume_mm3"] == pytest.approx(9000.0, abs=1.0)


def test_f31_t1_git_commits_and_snapshots_coexist_cleanly(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(name="git_plus_snaps", init_git=True)
    _build_and_load_scene(cli, proj)

    (proj / "main.py").write_text(
        """from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", printable=True)
def build_box():
    return Box(24.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        encoding="utf-8",
    )
    project_factory.commit_all(proj, "v2 resize")
    _build_and_load_scene(cli, proj)

    assert _run_git(proj, ["status", "--porcelain"]).stdout.strip() == ""
    assert len(_snapshot_dirs(proj)) == 2


def test_f31_t1_snapshot_captures_multi_part_metrics_accurately(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_and_load_scene(cli, proj)

    snaps = _snapshot_dirs(proj)
    assert len(snaps) == 1
    snap_scene = validate_scene_json(snaps[0] / "scene.json", check_meshes=False)
    assert len(snap_scene["parts"]) == 6
    printable = [p for p in snap_scene["parts"] if p["printable"]]
    non_printable = [p for p in snap_scene["parts"] if not p["printable"]]
    assert len(printable) == 3
    assert len(non_printable) == 3
    metrics = json.loads((snaps[0] / "metrics.json").read_text(encoding="utf-8"))
    assert isinstance(metrics, dict) and len(metrics) > 0


# ===========================================================================
# F32: Embedded `uv` First-Run Provisioning (5 Tier 1 tests)
# ===========================================================================


def test_f32_t1_fresh_runtime_dir_provisions_python_312_and_stamp(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "fresh_runtime"
    env = {"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)}

    _build_and_load_scene(cli, tmp_project, env=env, timeout=180.0)

    venv_dir = rt_dir / "venv"
    assert (venv_dir / "pyvenv.cfg").is_file()
    py_bin = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    assert py_bin.is_file() and os.access(py_bin, os.X_OK)

    stamp_path = venv_dir / ".subcad-runtime-stamp.json"
    assert stamp_path.is_file()
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert stamp["schema_version"] == 1
    assert stamp["python_version"].startswith("3.12.")
    pkgs = {p.lower() for p in stamp["packages"]}
    assert {"build123d", "bd_warehouse"}.issubset(pkgs)


def test_f32_t1_second_build_reuses_stamp_cache_without_reprovisioning(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "cached_runtime"
    env = {"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)}

    _build_and_load_scene(cli, tmp_project, env=env, timeout=180.0)
    stamp_path = rt_dir / "venv" / ".subcad-runtime-stamp.json"
    first_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))

    _build_and_load_scene(cli, tmp_project, env=env, timeout=60.0)
    second_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert second_stamp["provisioned_at"] == first_stamp["provisioned_at"]


def test_f32_t1_worker_runs_in_isolated_venv_with_bd_warehouse(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "iso_venv_rt"
    proj = project_factory.create_project(
        name="bd_warehouse_probe",
        main_py="""import sys
import bd_warehouse
from build123d import Align, Box
from subcad import part

assert sys.version_info[:2] == (3, 12), f"Unexpected Python {sys.version}"
assert sys.prefix != sys.base_prefix, "Worker did not run inside isolated venv"


@part(name="bdw_box", material="PLA", color="#2B6CB0", printable=True)
def build_bdw():
    return Box(12.0, 12.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )
    _, scene = _build_and_load_scene(
        cli,
        proj,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)},
        timeout=180.0,
    )
    assert _find_part(scene, "bdw_box")["volume_mm3"] == pytest.approx(864.0, abs=1.0)


def test_f32_t1_subcad_data_dir_isolates_runtime_without_touching_host_appdata(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    data_dir = tmp_path / "isolated_appdata"
    env = {
        "SUBCAD_DATA_DIR": str(data_dir),
        "SUBCAD_RUNTIME_DIR": None,
        "SUBCAD_UV_BIN": str(uv_bin),
    }
    _build_and_load_scene(cli, tmp_project, env=env, timeout=180.0)
    assert (data_dir / "subcad" / "runtime" / "venv" / ".subcad-runtime-stamp.json").is_file()


def test_f32_t1_subcad_uv_bin_valid_override_used(
    cli: SubcadCli,
    tmp_project: Path,
    tmp_path: Path,
) -> None:
    uv_bin = _find_uv_bin()
    rt_dir = tmp_path / "uv_override_rt"
    _build_and_load_scene(
        cli,
        tmp_project,
        env={"SUBCAD_RUNTIME_DIR": str(rt_dir), "SUBCAD_UV_BIN": str(uv_bin)},
        timeout=180.0,
    )
    stamp = json.loads(
        (rt_dir / "venv" / ".subcad-runtime-stamp.json").read_text(encoding="utf-8")
    )
    assert isinstance(stamp.get("uv_version"), str) and stamp["uv_version"].strip()


# ===========================================================================
# F33: OS-Level Execution Sandbox (5 Tier 1 tests)
# ===========================================================================


@pytest.mark.sandbox
def test_f33_t1_legit_project_local_read_succeeds_in_sandbox(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="sandbox_local_read",
        main_py="""import json
from pathlib import Path
from build123d import Align, Box
from subcad import part

dims = json.loads((Path(__file__).parent / "assets" / "dims.json").read_text(encoding="utf-8"))


@part(name="local_read_box", printable=True)
def build_box():
    return Box(dims["x"], dims["y"], dims["z"], align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        extra_files={"assets/dims.json": json.dumps({"x": 16.0, "y": 14.0, "z": 8.0})},
    )
    _, scene = _build_and_load_scene(cli, proj)
    p = _find_part(scene, "local_read_box")
    assert _bbox_spans(p["bbox"]) == pytest.approx((16.0, 14.0, 8.0), abs=0.1)


@pytest.mark.sandbox
def test_f33_t1_legit_parts_submodule_import_succeeds_in_sandbox(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="sandbox_submodule_import",
        main_py="""from subcad import part
from parts.helper import make_helper_box


@part(name="helper_box", printable=True)
def build_box():
    return make_helper_box()
""",
        extra_files={
            "parts/__init__.py": "",
            "parts/helper.py": """from build123d import Align, Box


def make_helper_box():
    return Box(12.0, 10.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
        },
    )
    _, scene = _build_and_load_scene(cli, proj)
    assert _find_part(scene, "helper_box")["volume_mm3"] == pytest.approx(600.0, abs=1.0)


@pytest.mark.sandbox
def test_f33_t1_legit_build_within_tight_cpu_and_ram_budget_succeeds(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="sandbox_tight_budget",
        cad_toml={
            "project_name": "sandbox_tight_budget",
            "cpu_timeout_secs": 15,
            "max_memory_mb": 512,
        },
        main_py="""from build123d import Align, Box, BuildPart, Cylinder, Mode
from subcad import part


@part(name="budget_plate", printable=True)
def build_plate():
    with BuildPart() as p:
        Box(30.0, 30.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=4.0, height=8.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part
""",
    )
    _, scene = _build_and_load_scene(cli, proj, timeout=30.0)
    p = _find_part(scene, "budget_plate")
    expected_v = 30.0 * 30.0 * 8.0 - math.pi * 16.0 * 8.0
    assert p["volume_mm3"] == pytest.approx(expected_v, abs=20.0)


@pytest.mark.sandbox
def test_f33_t1_whitelisted_runtime_packages_accessible_in_sandbox(
    cli: SubcadCli,
    project_factory: ProjectFactory,
) -> None:
    proj = project_factory.create_project(
        name="sandbox_whitelisted_pkgs",
        main_py="""import bd_warehouse
import build123d
import numpy as np
import subcad
from build123d import Align, Box
from subcad import part


@part(name="np_box", printable=True)
def build_np_box():
    dims = np.array([10.0, 12.0, 5.0])
    return Box(float(dims[0]), float(dims[1]), float(dims[2]), align=(Align.CENTER, Align.CENTER, Align.MIN))
""",
    )
    _, scene = _build_and_load_scene(cli, proj)
    assert _find_part(scene, "np_box")["volume_mm3"] == pytest.approx(600.0, abs=1.0)


@pytest.mark.sandbox
def test_f33_t1_symlinked_project_dir_canonicalized_for_sandbox_rw(
    cli: SubcadCli,
    project_factory: ProjectFactory,
    tmp_path: Path,
) -> None:
    real_proj = project_factory.create_project(name="sandbox_symlink_real")
    link_proj = tmp_path / "sandbox_symlink_alias"
    link_proj.symlink_to(real_proj, target_is_directory=True)

    res = cli.run(["build", "--dir", str(link_proj), "--json"], cwd=tmp_path)
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="build", ok=True)
    validate_scene_json(real_proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
