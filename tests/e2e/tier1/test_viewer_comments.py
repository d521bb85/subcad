"""Tier 1 category-partition happy-path E2E tests for F18, F24, F27, F28, and F29."""

from __future__ import annotations

import json
import os
import signal
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import pytest

from harness import (
    EXIT_OK,
    DesktopBridge,
    DesktopBridgeError,
    ProjectFactory,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    resolve_ui_socket_path,
    validate_comments_json,
    validate_png,
)

pytestmark = pytest.mark.tier1


@pytest.fixture(scope="module")
def desktop_enabled(pytestconfig: pytest.Config) -> bool:
    return bool(pytestconfig.getoption("desktop"))


def _make_marker_png_bytes(width: int = 96, height: int = 96) -> bytes:
    """Create a valid non-uniform PNG with a bright red/orange spatial marker center."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    cx, cy = width // 2, height // 2
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            dist_sq = (x - cx) ** 2 + (y - cy) ** 2
            if dist_sq <= 100:
                rows.extend((240, 48, 32))
            elif (x // 8 + y // 8) % 2 == 0:
                rows.extend((45, 95, 175))
            else:
                rows.extend((210, 215, 225))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _seed_comments(project_dir: Path, comments: list[dict[str, Any]]) -> Path:
    cad_dir = project_dir / ".cad"
    shots_dir = cad_dir / "comment_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    png_bytes = _make_marker_png_bytes()
    for item in comments:
        shot_rel = item["screenshot_path"]
        shot_path = project_dir / shot_rel
        shot_path.parent.mkdir(parents=True, exist_ok=True)
        shot_path.write_bytes(png_bytes)
    comments_file = cad_dir / "comments.json"
    comments_file.write_text(
        json.dumps({"schema_version": 1, "comments": comments}, indent=2),
        encoding="utf-8",
    )
    return comments_file


def _sample_comment(
    cid: int,
    *,
    status: str = "open",
    part_name: str = "base",
    semantic_face_tag: str | None = "usb_wall",
    text: str = "Increase wall thickness around USB cutout",
    config_name: str = "default",
    resolution_note: str | None = None,
    resolved_at: str | None = None,
) -> dict[str, Any]:
    effective_resolved_at = (
        resolved_at
        if resolved_at is not None
        else ("2026-12-01T09:00:00Z" if status == "resolved" else None)
    )
    return {
        "id": cid,
        "status": status,
        "text": text,
        "resolution_note": resolution_note,
        "part_name": part_name,
        "semantic_face_tag": semantic_face_tag,
        "point_xyz": [-20.0, -30.0, 11.0],
        "normal_xyz": [0.0, -1.0, 0.0],
        "camera_state": {
            "position": [60.0, -60.0, 45.0],
            "target": [-20.0, -30.0, 11.0],
            "up": [0.0, 0.0, 1.0],
            "fov": 45.0,
        },
        "config_name": config_name,
        "joint_values": {"lid_hinge": 15.0, "latch_slide": 10.0},
        "screenshot_path": f".cad/comment_shots/comment_{cid}.png",
        "created_at": "2026-12-01T08:00:00Z",
        "resolved_at": effective_resolved_at,
    }


def _terminate_pid(pid: int | None, sock_path: Path | None = None) -> None:
    if pid is not None and pid > 0:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                break
            except PermissionError:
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


def _build_fixture(cli: SubcadCli, proj: Path) -> None:
    res = cli.run(["build", "--dir", str(proj), "--json"])
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="build", ok=True)


def _create_cylindrical_joint_project(project_factory: ProjectFactory) -> Path:
    main_py = '''from build123d import Align, Axis, Box, BuildPart, Compound, Cylinder, CylindricalJoint, Locations, Mode, RigidJoint
from subcad import assembly, part


@part(name="guide_base", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_guide_base():
    with BuildPart() as p:
        Box(40.0, 40.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0.0, 0.0, 6.0)):
            Cylinder(radius=5.0, height=24.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        CylindricalJoint(
            "cyl_pin",
            axis=Axis((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)),
            angular_range=(0.0, 180.0),
            linear_range=(0.0, 15.0),
        )
    return p.part


@part(name="collar", material="PETG", color="#ED8936", print_orientation=(0, 0, 0), printable=True)
def build_collar():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 10.0)):
            Cylinder(radius=10.0, height=8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Cylinder(radius=5.2, height=8.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        with Locations((11.0, 0.0, 10.0)):
            Box(8.0, 4.0, 8.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("cyl_pin", joint_location=Axis((0.0, 0.0, 10.0), (0.0, 0.0, 1.0)).location)
    return p.part


@assembly(name="cylindrical_slider")
def main_assembly():
    b = build_guide_base()
    c = build_collar()
    b.joints["cyl_pin"].connect_to(c.joints["cyl_pin"], angle=0.0, position=0.0)
    return Compound(label="cylindrical_slider", children=[b, c])
'''
    return project_factory.create_project(name="cylindrical_proj", main_py=main_py)


# ===========================================================================
# F18 — `subcad open` (5 Tier 1 tests, @pytest.mark.desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f18_open_launches_desktop_window_for_built_project(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    pid: int | None = None
    try:
        res = cli.run(["open", str(proj), "--json"])
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="open", ok=True)
        data = env["data"]
        assert Path(data["project_dir"]).resolve() == proj.resolve()
        assert data["action"] == "launched"
        pid = data.get("pid")
        assert isinstance(pid, int) and pid > 0
        assert Path(data.get("socket_path", sock_path)) == sock_path
        assert sock_path.exists()
    finally:
        _terminate_pid(pid, sock_path)


@pytest.mark.desktop
def test_f18_open_default_cwd_without_explicit_dir(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    pid: int | None = None
    try:
        res = cli.run(["open", "--json"], cwd=proj)
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="open", ok=True)
        data = env["data"]
        assert Path(data["project_dir"]).resolve() == proj.resolve()
        assert data["action"] == "launched"
        pid = data.get("pid")
        assert isinstance(pid, int) and pid > 0
    finally:
        _terminate_pid(pid, sock_path)


@pytest.mark.desktop
def test_f18_open_second_invocation_focuses_existing_window(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    pid1: int | None = None
    try:
        r1 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r1, EXIT_OK)
        e1 = assert_envelope(r1, command="open", ok=True)
        pid1 = e1["data"]["pid"]
        assert e1["data"]["action"] == "launched"

        r2 = cli.run(["open", str(proj), "--json"])
        assert_exit_code(r2, EXIT_OK)
        e2 = assert_envelope(r2, command="open", ok=True)
        assert e2["data"]["action"] == "focused"
        assert e2["data"]["pid"] == pid1
    finally:
        _terminate_pid(pid1, sock_path)


@pytest.mark.desktop
def test_f18_open_with_named_config_flag(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    pid: int | None = None
    try:
        res = cli.run(["open", str(proj), "--config", "open", "--json"])
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="open", ok=True)
        assert env["data"]["config"] == "open"
        pid = env["data"].get("pid")
        assert isinstance(pid, int) and pid > 0
    finally:
        _terminate_pid(pid, sock_path)


@pytest.mark.desktop
def test_f18_open_multiple_independent_projects_simultaneously(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj_a = project_factory.copy_fixture("articulated_enclosure", dest_name="proj_a")
    proj_b = project_factory.create_project(name="box_b")
    _build_fixture(cli, proj_a)
    _build_fixture(cli, proj_b)
    sock_a = resolve_ui_socket_path(proj_a)
    sock_b = resolve_ui_socket_path(proj_b)
    pid_a: int | None = None
    pid_b: int | None = None
    try:
        ra = cli.run(["open", str(proj_a), "--json"])
        assert_exit_code(ra, EXIT_OK)
        ea = assert_envelope(ra, command="open", ok=True)
        pid_a = ea["data"]["pid"]

        rb = cli.run(["open", str(proj_b), "--json"])
        assert_exit_code(rb, EXIT_OK)
        eb = assert_envelope(rb, command="open", ok=True)
        pid_b = eb["data"]["pid"]

        assert pid_a != pid_b
        assert sock_a != sock_b
        assert sock_a.exists() and sock_b.exists()
    finally:
        _terminate_pid(pid_a, sock_a)
        _terminate_pid(pid_b, sock_b)


# ===========================================================================
# F24 — `subcad comments list` & `resolve` (6 Tier 1 tests, CLI-only)
# ===========================================================================


def test_f24_comments_list_empty_initialized_project(
    cli: SubcadCli, tmp_path: Path
) -> None:
    proj = tmp_path / "fresh_init"
    init_res = cli.run(["init", str(proj), "--json"])
    assert_exit_code(init_res, EXIT_OK)
    assert_envelope(init_res, command="init", ok=True)

    res = cli.run(["comments", "list", "--dir", str(proj), "--json"])
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments list", ok=True)
    data = env["data"]
    assert data["comments"] == []
    assert data["total_count"] == 0
    assert data["open_count"] == 0
    assert data["resolved_count"] == 0


def test_f24_comments_list_default_open_filter_excludes_resolved(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(
        tmp_project,
        [
            _sample_comment(1, status="open", part_name="base"),
            _sample_comment(
                2,
                status="resolved",
                part_name="lid",
                resolution_note="Fixed rib",
                resolved_at="2026-12-01T09:00:00Z",
            ),
            _sample_comment(3, status="open", part_name="latch", semantic_face_tag="latch_grip"),
        ],
    )

    res = cli.run(["comments", "list", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments list", ok=True)
    data = env["data"]
    assert data["status_filter"] == "open"
    assert [c["id"] for c in data["comments"]] == [1, 3]
    assert data["total_count"] == 3
    assert data["open_count"] == 2
    assert data["resolved_count"] == 1


def test_f24_comments_list_status_resolved_and_all_filters(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(
        tmp_project,
        [
            _sample_comment(1, status="open", part_name="base"),
            _sample_comment(
                2,
                status="resolved",
                part_name="lid",
                resolution_note="Widened boss",
                resolved_at="2026-12-01T09:10:00Z",
            ),
        ],
    )

    res_resolved = cli.run(
        ["comments", "list", "--status", "resolved", "--dir", str(tmp_project), "--json"]
    )
    assert_exit_code(res_resolved, EXIT_OK)
    env_resolved = assert_envelope(res_resolved, command="comments list", ok=True)
    assert [c["id"] for c in env_resolved["data"]["comments"]] == [2]

    res_all = cli.run(
        ["comments", "list", "--status", "all", "--dir", str(tmp_project), "--json"]
    )
    assert_exit_code(res_all, EXIT_OK)
    env_all = assert_envelope(res_all, command="comments list", ok=True)
    assert [c["id"] for c in env_all["data"]["comments"]] == [1, 2]


def test_f24_comments_list_part_filter(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(
        tmp_project,
        [
            _sample_comment(1, status="open", part_name="base"),
            _sample_comment(2, status="open", part_name="lid", semantic_face_tag="lid_top"),
            _sample_comment(3, status="open", part_name="base", semantic_face_tag="enclosure_rim"),
        ],
    )

    res = cli.run(
        ["comments", "list", "--status", "all", "--part", "base", "--dir", str(tmp_project), "--json"]
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments list", ok=True)
    assert env["data"]["part_filter"] == "base"
    assert [c["id"] for c in env["data"]["comments"]] == [1, 3]
    assert all(c["part_name"] == "base" for c in env["data"]["comments"])


def test_f24_comments_resolve_with_note_updates_disk_and_json(
    cli: SubcadCli, tmp_project: Path
) -> None:
    comments_file = _seed_comments(
        tmp_project,
        [_sample_comment(1, status="open", part_name="base")],
    )

    res = cli.run(
        [
            "comments",
            "resolve",
            "1",
            "--note",
            "Increased wall thickness to 2.4 mm",
            "--dir",
            str(tmp_project),
            "--json",
        ]
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments resolve", ok=True)
    cmt = env["data"]["comment"]
    assert cmt["id"] == 1
    assert cmt["status"] == "resolved"
    assert cmt["resolution_note"] == "Increased wall thickness to 2.4 mm"
    assert isinstance(cmt["resolved_at"], str) and cmt["resolved_at"]

    parsed = validate_comments_json(comments_file, check_screenshots=True)
    assert parsed["comments"][0]["status"] == "resolved"
    assert parsed["comments"][0]["resolution_note"] == "Increased wall thickness to 2.4 mm"


def test_f24_comments_resolve_without_note_optional(
    cli: SubcadCli, tmp_project: Path
) -> None:
    comments_file = _seed_comments(
        tmp_project,
        [_sample_comment(1, status="open", part_name="lid", semantic_face_tag="lid_top")],
    )

    res = cli.run(["comments", "resolve", "1", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments resolve", ok=True)
    cmt = env["data"]["comment"]
    assert cmt["status"] == "resolved"
    assert cmt["resolution_note"] is None
    assert isinstance(cmt["resolved_at"], str) and cmt["resolved_at"]

    parsed = validate_comments_json(comments_file, check_screenshots=True)
    assert parsed["comments"][0]["status"] == "resolved"
    assert parsed["comments"][0]["resolution_note"] is None


# ===========================================================================
# F27 — Desktop Viewer Viewport, 4 Modes & Live Reload (5 Tier 1 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f27_zero_editing_ui_and_initial_assembled_mode(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        state = bridge.get_state()
        assert state["ready"] is True
        assert state["mode"] == "assembled"
        assert state["hotbar_visible"] is False

        ui_labels = bridge.eval_js(
            "() => Array.from(document.querySelectorAll('button, [role=\"button\"], input, select')).map(el => (el.textContent || el.getAttribute('aria-label') || '').toLowerCase())"
        )
        forbidden_edit_terms = ("extrude", "sketch", "fillet", "chamfer", "boolean", "pocket")
        assert not any(
            term in label for label in (ui_labels or []) for term in forbidden_edit_terms
        ), f"Unexpected CAD-editing controls present in viewer UI: {ui_labels!r}"

        shot = bridge.screenshot(tmp_path / "initial_assembled.png")
        validate_png(shot, min_width=128, min_height=128, require_variance=True)


@pytest.mark.desktop
def test_f27_four_viewing_modes_assembled_exploded_solo_print_plate(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        s_asm = bridge.screenshot(tmp_path / "mode_assembled.png")
        validate_png(s_asm, min_width=128, min_height=128)

        bridge.set_mode("exploded", explode_factor=1.5, via_hotkey=True)
        st_exp = bridge.get_state()
        assert st_exp["mode"] == "exploded"
        assert st_exp["explode_factor"] >= 1.0
        s_exp = bridge.screenshot(tmp_path / "mode_exploded.png")
        validate_png(s_exp, min_width=128, min_height=128)
        assert s_exp.read_bytes() != s_asm.read_bytes()

        bridge.set_mode("solo", solo_part="lid", via_hotkey=True)
        st_solo = bridge.get_state()
        assert st_solo["mode"] == "solo"
        assert st_solo["solo_part"] == "lid"
        s_solo = bridge.screenshot(tmp_path / "mode_solo.png")
        validate_png(s_solo, min_width=128, min_height=128)
        assert s_solo.read_bytes() != s_asm.read_bytes()

        bridge.set_mode("print_plate", via_hotkey=True)
        st_plate = bridge.get_state()
        assert st_plate["mode"] == "print_plate"
        parts = st_plate.get("parts")
        assert isinstance(parts, list) and len(parts) >= 4
        parts_by_name = {p["name"]: p for p in parts}
        assert parts_by_name["base"]["visible"] is True
        assert parts_by_name["lid"]["visible"] is True
        assert parts_by_name["latch"]["visible"] is True
        assert parts_by_name["pcb"]["visible"] is False
        s_plate = bridge.screenshot(tmp_path / "mode_print_plate.png")
        validate_png(s_plate, min_width=128, min_height=128)
        assert s_plate.read_bytes() != s_asm.read_bytes()

        bridge.set_mode("assembled", via_hotkey=True)
        assert bridge.get_state()["mode"] == "assembled"


@pytest.mark.desktop
def test_f27_named_config_switching_updates_joint_poses(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        st_def = bridge.get_state()
        assert st_def["active_config"] == "default"
        assert set(["default", "open", "closed"]).issubset(set(st_def["configs"]))

        bridge.set_config("open")
        st_open = bridge.get_state()
        assert st_open["active_config"] == "open"
        assert st_open["joints"]["lid_hinge"] == pytest.approx(95.0, abs=0.5)
        s_open = bridge.screenshot(tmp_path / "cfg_open.png")
        validate_png(s_open, min_width=128, min_height=128)

        bridge.set_config("closed")
        st_closed = bridge.get_state()
        assert st_closed["active_config"] == "closed"
        assert st_closed["joints"]["lid_hinge"] == pytest.approx(0.0, abs=0.5)
        assert st_closed["joints"]["latch_slide"] == pytest.approx(0.0, abs=0.5)
        s_closed = bridge.screenshot(tmp_path / "cfg_closed.png")
        validate_png(s_closed, min_width=128, min_height=128)
        assert s_open.read_bytes() != s_closed.read_bytes()


@pytest.mark.desktop
def test_f27_live_reload_on_py_edit_preserves_camera(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    custom_pos = [135.0, -95.0, 72.0]
    custom_target = [4.0, 2.0, 12.0]

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_camera(custom_pos, custom_target, up=[0.0, 0.0, 1.0], fov=42.0)
        cam_before = bridge.get_camera()
        prev_reloads = bridge.get_state()["reload_count"]

        main_py = proj / "main.py"
        src = main_py.read_text(encoding="utf-8")
        assert 'color="#48BB78"' in src
        main_py.write_text(src.replace('color="#48BB78"', 'color="#ECC94B"'), encoding="utf-8")
        _build_fixture(cli, proj)

        new_state = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        cam_after = new_state["camera"]
        assert cam_after["position"] == pytest.approx(cam_before["position"], abs=1e-3)
        assert cam_after["target"] == pytest.approx(cam_before["target"], abs=1e-3)
        assert cam_after["fov"] == pytest.approx(cam_before["fov"], abs=1e-3)


@pytest.mark.desktop
def test_f27_live_reload_on_cad_toml_and_comments_change_preserves_camera(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_camera([92.0, -88.0, 64.0], [0.0, 0.0, 10.0])
        cam_before = bridge.get_camera()
        prev_reloads = bridge.get_state()["reload_count"]

        toml_path = proj / "cad.toml"
        toml_text = toml_path.read_text(encoding="utf-8")
        toml_path.write_text(toml_text.replace("min_wall = 0.8", "min_wall = 1.0"), encoding="utf-8")
        reloaded_toml = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        assert reloaded_toml["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)

        prev_reloads = reloaded_toml["reload_count"]
        _seed_comments(proj, [_sample_comment(1, status="open")])
        reloaded_cmt = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        assert reloaded_cmt["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)
        assert len(reloaded_cmt["comments"]) == 1


# ===========================================================================
# F28 — Hidden Hotbar & Interactive Kinematics (6 Tier 1 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f28_hidden_hotbar_default_collapsed_and_toggled_by_h(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        assert bridge.get_state()["hotbar_visible"] is False
        bridge.toggle_hotbar(via_hotkey=True)
        assert bridge.get_state()["hotbar_visible"] is True
        bridge.toggle_hotbar(via_hotkey=True)
        assert bridge.get_state()["hotbar_visible"] is False


@pytest.mark.desktop
def test_f28_section_plane_with_cap_fill_hotkey_s(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        s_off = bridge.screenshot(tmp_path / "section_off.png")
        validate_png(s_off, min_width=128, min_height=128)

        bridge.set_section(True, axis="z", offset=11.0, via_hotkey=True)
        st = bridge.get_state()
        assert st["section"]["enabled"] is True
        assert st["section"]["axis"] == "z"
        assert st["section"]["offset"] == pytest.approx(11.0)
        s_on = bridge.screenshot(tmp_path / "section_on.png")
        validate_png(s_on, min_width=128, min_height=128)
        assert s_on.read_bytes() != s_off.read_bytes()

        bridge.set_section(False, axis="z", offset=11.0)
        assert bridge.get_state()["section"]["enabled"] is False


@pytest.mark.desktop
def test_f28_measure_tool_point_distance_and_hole_diameter_hotkey_m(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.press_hotkey("m")
        m_pts = bridge.measure([-40.0, 0.0, 0.0], [40.0, 0.0, 0.0])
        st_pts = m_pts["state"] if isinstance(m_pts.get("state"), dict) else bridge.get_state()
        dist = st_pts.get("measure", {}).get("distance_mm")
        assert dist == pytest.approx(80.0, abs=0.1)

        m_hole = bridge.measure_hole("base", hole_index=0)
        st_hole = m_hole["state"] if isinstance(m_hole.get("state"), dict) else bridge.get_state()
        diam = st_hole.get("measure", {}).get("hole_diameter_mm")
        assert isinstance(diam, (int, float)) and diam > 0.0


@pytest.mark.desktop
def test_f28_xray_and_dfm_collision_overlays_hotkeys_x_d_c(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("dfm_bad/overhang_gt45")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        s_base = bridge.screenshot(tmp_path / "overlay_none.png")
        validate_png(s_base, min_width=128, min_height=128)

        bridge.set_xray(True, via_hotkey=True)
        assert bridge.get_state()["xray"]["enabled"] is True
        s_xray = bridge.screenshot(tmp_path / "overlay_xray.png")
        validate_png(s_xray, min_width=128, min_height=128)
        assert s_xray.read_bytes() != s_base.read_bytes()
        bridge.set_xray(False, via_hotkey=True)

        bridge.set_overlay("dfm", via_hotkey=True)
        assert bridge.get_state()["overlay"] == "dfm"
        s_dfm = bridge.screenshot(tmp_path / "overlay_dfm.png")
        validate_png(s_dfm, min_width=128, min_height=128, required_hues={"red"})
        assert s_dfm.read_bytes() != s_base.read_bytes()

    col_proj = project_factory.copy_fixture("dfm_bad/static_collision")
    _build_fixture(cli, col_proj)
    with DesktopBridge.launch(col_proj, e2e_port=None) as bridge2:
        bridge2.set_overlay("collision", via_hotkey=True)
        assert bridge2.get_state()["overlay"] == "collision"
        s_col = bridge2.screenshot(tmp_path / "overlay_collision.png")
        validate_png(s_col, min_width=128, min_height=128, required_hues={"red"})


@pytest.mark.desktop
def test_f28_interactive_revolute_and_linear_joints_with_live_collision_feedback(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("lid_hinge", 90.0)
        bridge.set_joint("latch_slide", 5.0)
        st = bridge.get_state()
        assert st["joints"]["lid_hinge"] == pytest.approx(90.0)
        assert st["joints"]["latch_slide"] == pytest.approx(5.0)
        assert st["collisions"] == []

    sweep_proj = project_factory.copy_fixture("dfm_bad/joint_sweep_collision")
    _build_fixture(cli, sweep_proj)
    with DesktopBridge.launch(sweep_proj, e2e_port=None) as bridge2:
        assert bridge2.get_state()["collisions"] == []
        bridge2.set_joint("swing", 90.0)
        st_hit = bridge2.get_state()
        assert len(st_hit["collisions"]) >= 1


@pytest.mark.desktop
def test_f28_interactive_cylindrical_joint_dual_dof(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = _create_cylindrical_joint_project(project_factory)
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("cyl_pin", 90.0, linear_value=8.0)
        st = bridge.get_state()
        assert st["joints"]["cyl_pin"] == pytest.approx(90.0)
        assert "joint_linear" in st and "cyl_pin" in st["joint_linear"]
        assert st["joint_linear"]["cyl_pin"] == pytest.approx(8.0)


# ===========================================================================
# F29 — 3D Spatial Comments & "Copy prompt" (5 Tier 1 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f29_create_pin_on_tagged_face_writes_comments_json_and_png(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "base",
            [-20.0, -30.0, 11.0],
            [0.0, -1.0, 0.0],
            "Reinforce wall near teardrop cable slot",
            semantic_face_tag="usb_wall",
        )
        comments_file = proj / ".cad" / "comments.json"
        parsed = validate_comments_json(comments_file, check_screenshots=True)
        assert len(parsed["comments"]) == 1
        c0 = parsed["comments"][0]
        assert c0["part_name"] == "base"
        assert c0["semantic_face_tag"] == "usb_wall"
        assert c0["status"] == "open"
        validate_png(proj / c0["screenshot_path"], min_width=64, min_height=64, require_variance=True)


@pytest.mark.desktop
def test_f29_pin_captures_active_config_and_joint_values(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_config("open")
        bridge.set_joint("lid_hinge", 75.0)
        bridge.create_comment(
            "lid",
            [0.0, 0.0, 25.0],
            [0.0, 0.0, 1.0],
            "Check lid clearance at 75 deg",
            semantic_face_tag="lid_top",
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        c0 = parsed["comments"][0]
        assert c0["config_name"] == "open"
        assert c0["joint_values"]["lid_hinge"] == pytest.approx(75.0, abs=0.5)


@pytest.mark.desktop
def test_f29_pin_on_untagged_face_records_null_semantic_tag(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "pcb",
            [0.0, 0.0, 9.6],
            [0.0, 0.0, 1.0],
            "Verify tall capacitor keepout above PCB",
            semantic_face_tag=None,
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        assert parsed["comments"][0]["part_name"] == "pcb"
        assert parsed["comments"][0]["semantic_face_tag"] is None


@pytest.mark.desktop
def test_f29_open_badge_count_and_copy_prompt_content(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "base",
            [-20.0, -30.0, 11.0],
            [0.0, -1.0, 0.0],
            "Thicken USB wall",
            semantic_face_tag="usb_wall",
        )
        bridge.create_comment(
            "latch",
            [10.0, -35.5, 15.5],
            [0.0, -1.0, 0.0],
            "Add knurling to latch grip",
            semantic_face_tag="latch_grip",
        )
        state = bridge.get_state()
        open_comments = [c for c in state["comments"] if c["status"] == "open"]
        assert len(open_comments) == 2

        prompt = bridge.copy_prompt()
        assert ".cad/comments.json" in prompt
        assert "subcad comments list" in prompt
        assert "usb_wall" in prompt
        assert "latch_grip" in prompt


@pytest.mark.desktop
def test_f29_cli_resolve_reloads_viewer_without_camera_reset(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "base",
            [-20.0, -30.0, 11.0],
            [0.0, -1.0, 0.0],
            "Check wall",
            semantic_face_tag="usb_wall",
        )
        bridge.set_camera([110.0, -90.0, 65.0], [2.0, -5.0, 10.0])
        cam_before = bridge.get_camera()
        prev_reloads = bridge.get_state()["reload_count"]

        res = cli.run(
            ["comments", "resolve", "1", "--note", "Resolved in CAD", "--dir", str(proj), "--json"]
        )
        assert_exit_code(res, EXIT_OK)
        assert_envelope(res, command="comments resolve", ok=True)

        reloaded = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        assert reloaded["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)
        assert reloaded["camera"]["target"] == pytest.approx(cam_before["target"], abs=1e-3)
        open_after = [c for c in reloaded["comments"] if c["status"] == "open"]
        assert open_after == []
