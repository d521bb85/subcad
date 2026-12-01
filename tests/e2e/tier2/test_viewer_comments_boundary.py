"""Tier 2 boundary-value and negative E2E tests for F18, F24, F27, F28, and F29."""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import pytest

from harness import (
    EXIT_FAIL,
    EXIT_OK,
    EXIT_USAGE,
    DesktopBridge,
    DesktopBridgeError,
    ProjectFactory,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    resolve_ui_socket_path,
    validate_comments_json,
)

pytestmark = pytest.mark.tier2


@pytest.fixture(scope="module")
def desktop_enabled(pytestconfig: pytest.Config) -> bool:
    return bool(pytestconfig.getoption("desktop"))


def _make_marker_png_bytes(width: int = 96, height: int = 96) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    cx, cy = width // 2, height // 2
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            if (x - cx) ** 2 + (y - cy) ** 2 <= 100:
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
        shot_path = project_dir / item["screenshot_path"]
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
        "text": "Boundary test spatial comment",
        "resolution_note": None,
        "part_name": part_name,
        "semantic_face_tag": "usb_wall",
        "point_xyz": [-20.0, -30.0, 11.0],
        "normal_xyz": [0.0, -1.0, 0.0],
        "camera_state": {
            "position": [60.0, -60.0, 45.0],
            "target": [-20.0, -30.0, 11.0],
            "up": [0.0, 0.0, 1.0],
            "fov": 45.0,
        },
        "config_name": "default",
        "joint_values": {"lid_hinge": 15.0},
        "screenshot_path": f".cad/comment_shots/comment_{cid}.png",
        "created_at": "2026-12-01T08:00:00Z",
        "resolved_at": effective_resolved_at,
    }


def _build_fixture(cli: SubcadCli, proj: Path) -> None:
    res = cli.run(["build", "--dir", str(proj), "--json"])
    assert_exit_code(res, EXIT_OK)
    assert_envelope(res, command="build", ok=True)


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
# F18 — `subcad open` Boundary & Negative (7 Tier 2 tests: 6 CLI-only + 1 @desktop)
# ===========================================================================


def test_f18_boundary_open_nonexistent_directory(cli: SubcadCli, tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    res = cli.run(["open", str(missing), "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = assert_envelope(res, command="open", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f18_boundary_open_file_instead_of_directory(cli: SubcadCli, tmp_path: Path) -> None:
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hello", encoding="utf-8")
    res = cli.run(["open", str(not_a_dir), "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = assert_envelope(res, command="open", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f18_boundary_open_dir_without_cad_toml(cli: SubcadCli, tmp_path: Path) -> None:
    empty_dir = tmp_path / "no_cad_toml"
    empty_dir.mkdir()
    res = cli.run(["open", str(empty_dir), "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = assert_envelope(res, command="open", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f18_boundary_open_unknown_config_name(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    res = cli.run(["open", str(proj), "--config", "nonexistent_cfg_999", "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = assert_envelope(res, command="open", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f18_boundary_open_invalid_cli_flag(cli: SubcadCli, tmp_project: Path) -> None:
    res = cli.run(["open", str(tmp_project), "--bogus-flag", "--json"])
    assert_exit_code(res, EXIT_USAGE)


def test_f18_boundary_open_missing_desktop_binary_fails_cleanly(
    cli: SubcadCli, tmp_project: Path, tmp_path: Path
) -> None:
    _build_fixture(cli, tmp_project)
    missing_bin = tmp_path / "no_such_subcad_desktop"
    res = cli.run(
        ["open", str(tmp_project), "--json"],
        env={"SUBCAD_DESKTOP_BIN": str(missing_bin), "PATH": "/usr/bin:/bin"},
    )
    assert_exit_code(res, EXIT_FAIL)
    env = assert_envelope(res, command="open", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


@pytest.mark.desktop
def test_f18_boundary_open_recovers_from_stale_ui_socket(
    cli: SubcadCli, project_factory: ProjectFactory
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    sock_path = resolve_ui_socket_path(proj)
    sock_path.unlink(missing_ok=True)
    # Create a dead/unbound AF_UNIX socket file at the deterministic path
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.bind(str(sock_path))
    finally:
        s.close()
    assert sock_path.exists()

    pid: int | None = None
    try:
        res = cli.run(["open", str(proj), "--json"])
        assert_exit_code(res, EXIT_OK)
        env = assert_envelope(res, command="open", ok=True)
        assert env["data"]["action"] == "launched"
        pid = env["data"].get("pid")
        assert isinstance(pid, int) and pid > 0
    finally:
        _terminate_pid(pid, sock_path)


# ===========================================================================
# F24 — `subcad comments list/resolve` Boundary & Negative (8 Tier 2 tests, CLI-only)
# ===========================================================================


def test_f24_boundary_resolve_nonexistent_comment_id(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(tmp_project, [_sample_comment(1)])
    res = cli.run(["comments", "resolve", "999", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, EXIT_FAIL)
    env = assert_envelope(res, command="comments resolve", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f24_boundary_resolve_zero_comment_id(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(tmp_project, [_sample_comment(1)])
    res = cli.run(["comments", "resolve", "0", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    if isinstance(res.json_data, dict):
        env = assert_envelope(res, command="comments resolve", ok=False)
        assert env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f24_boundary_resolve_non_numeric_id_rejected(
    cli: SubcadCli, tmp_project: Path
) -> None:
    res = cli.run(["comments", "resolve", "not_a_number", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, EXIT_USAGE)


def test_f24_boundary_resolve_long_unicode_note_roundtrip(
    cli: SubcadCli, tmp_project: Path
) -> None:
    comments_file = _seed_comments(tmp_project, [_sample_comment(1)])
    long_note = "Исправлено: увеличена толщина стенки — 2.4 мм ✓ " + ("Δ" * 240)
    res = cli.run(
        ["comments", "resolve", "1", "--note", long_note, "--dir", str(tmp_project), "--json"]
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments resolve", ok=True)
    assert env["data"]["comment"]["resolution_note"] == long_note
    parsed = validate_comments_json(comments_file, check_screenshots=True)
    assert parsed["comments"][0]["resolution_note"] == long_note


def test_f24_boundary_list_invalid_status_enum(
    cli: SubcadCli, tmp_project: Path
) -> None:
    res = cli.run(
        ["comments", "list", "--status", "bogus_status", "--dir", str(tmp_project), "--json"]
    )
    assert_exit_code(res, EXIT_USAGE)


def test_f24_boundary_corrupt_comments_json_fails_cleanly(
    cli: SubcadCli, tmp_project: Path
) -> None:
    cad_dir = tmp_project / ".cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    (cad_dir / "comments.json").write_text("{corrupt_json:", encoding="utf-8")

    res = cli.run(["comments", "list", "--dir", str(tmp_project), "--json"])
    assert_exit_code(res, EXIT_FAIL)
    env = assert_envelope(res, command="comments list", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f24_boundary_list_nonexistent_dir_fails_cleanly(
    cli: SubcadCli, tmp_path: Path
) -> None:
    missing = tmp_path / "missing_proj"
    res = cli.run(["comments", "list", "--dir", str(missing), "--json"])
    assert_exit_code(res, (EXIT_FAIL, EXIT_USAGE))
    env = assert_envelope(res, command="comments list", ok=False)
    assert env["error"]["code"] and env["error"]["code"] != "NOT_IMPLEMENTED"


def test_f24_boundary_list_unknown_part_returns_empty(
    cli: SubcadCli, tmp_project: Path
) -> None:
    _seed_comments(tmp_project, [_sample_comment(1, part_name="base")])
    res = cli.run(
        [
            "comments",
            "list",
            "--status",
            "all",
            "--part",
            "nonexistent_part_xyz",
            "--dir",
            str(tmp_project),
            "--json",
        ]
    )
    assert_exit_code(res, EXIT_OK)
    env = assert_envelope(res, command="comments list", ok=True)
    assert env["data"]["comments"] == []


# ===========================================================================
# F27 — Viewport, 4 Modes & Live Reload Boundary (5 Tier 2 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f27_boundary_live_reload_after_broken_py_edit_recovers_on_fix(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    main_py = proj / "main.py"
    original_src = main_py.read_text(encoding="utf-8")

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_camera([105.0, -95.0, 70.0], [0.0, 0.0, 10.0])
        cam_before = bridge.get_camera()
        prev_reloads = bridge.get_state()["reload_count"]

        main_py.write_text("def broken_syntax(:\n    pass\n", encoding="utf-8")
        time.sleep(0.4)
        # Viewer remains alive and retains previous scene & camera
        st_during = bridge.get_state()
        assert st_during["ready"] is True
        assert st_during["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)

        main_py.write_text(original_src, encoding="utf-8")
        _build_fixture(cli, proj)
        recovered = bridge.wait_for_reload(prev_reloads, timeout=10.0)
        assert recovered["camera"]["position"] == pytest.approx(cam_before["position"], abs=1e-3)


@pytest.mark.desktop
def test_f27_boundary_solo_mode_without_selection_or_unknown_part(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        with pytest.raises(DesktopBridgeError):
            bridge.set_mode("solo", solo_part="nonexistent_part_999")
        assert bridge.get_state()["ready"] is True


@pytest.mark.desktop
def test_f27_boundary_exploded_factor_extrema_zero_and_clamped_max(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_mode("exploded", explode_factor=0.0)
        assert bridge.get_state()["explode_factor"] == pytest.approx(0.0)

        bridge.set_mode("exploded", explode_factor=-2.0)
        assert bridge.get_state()["explode_factor"] >= 0.0

        bridge.set_mode("exploded", explode_factor=999.0)
        assert bridge.get_state()["explode_factor"] <= 10.0


@pytest.mark.desktop
def test_f27_boundary_switch_to_unknown_config_rejected_without_corrupting_scene(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        before_cfg = bridge.get_state()["active_config"]
        with pytest.raises(DesktopBridgeError):
            bridge.set_config("does_not_exist_cfg")
        after_state = bridge.get_state()
        assert after_state["active_config"] == before_cfg
        assert after_state["ready"] is True


@pytest.mark.desktop
def test_f27_boundary_reset_camera_hotkey_r_after_orbit(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        default_cam = bridge.get_camera()
        bridge.set_camera([250.0, 220.0, 180.0], [15.0, -10.0, 5.0])
        orbited = bridge.get_camera()
        assert orbited["position"] != pytest.approx(default_cam["position"], abs=1e-2)

        bridge.reset_camera(via_hotkey=True)
        restored = bridge.get_camera()
        assert restored["position"] == pytest.approx(default_cam["position"], abs=1e-2)
        assert restored["target"] == pytest.approx(default_cam["target"], abs=1e-2)


# ===========================================================================
# F28 — Hidden Hotbar & Interactive Kinematics Boundary (5 Tier 2 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f28_boundary_joint_value_clamped_to_range_min_max(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_joint("lid_hinge", -45.0)
        assert bridge.get_state()["joints"]["lid_hinge"] == pytest.approx(0.0, abs=1e-4)

        bridge.set_joint("lid_hinge", 999.0)
        assert bridge.get_state()["joints"]["lid_hinge"] == pytest.approx(110.0, abs=1e-4)

        bridge.set_joint("latch_slide", -5.0)
        assert bridge.get_state()["joints"]["latch_slide"] == pytest.approx(0.0, abs=1e-4)

        bridge.set_joint("latch_slide", 50.0)
        assert bridge.get_state()["joints"]["latch_slide"] == pytest.approx(10.0, abs=1e-4)


@pytest.mark.desktop
def test_f28_boundary_rigid_joint_not_draggable_as_dof(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        with pytest.raises(DesktopBridgeError):
            bridge.set_joint("pcb_seat", 25.0)
        assert bridge.get_state()["joints"].get("pcb_seat", 0.0) == pytest.approx(0.0)


@pytest.mark.desktop
def test_f28_boundary_section_plane_outside_model_bbox(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int, tmp_path: Path
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.set_section(True, axis="z", offset=1000.0)
        st = bridge.get_state()
        assert st["ready"] is True
        assert st["section"]["enabled"] is True
        shot = bridge.screenshot(tmp_path / "section_outside_bbox.png")
        assert shot.is_file() and shot.stat().st_size > 0


@pytest.mark.desktop
def test_f28_boundary_measure_incomplete_cancel_with_escape(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.press_hotkey("m")
        bridge.press_hotkey("Escape")
        st = bridge.get_state()
        assert st["measure"]["active"] is False
        assert st["measure"]["points"] == []


@pytest.mark.desktop
def test_f28_boundary_overlays_on_clean_model_and_rapid_toggles(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        for mode in ("dfm", "collision", "none", "dfm", "collision", "none"):
            bridge.set_overlay(mode)
        assert bridge.get_state()["overlay"] == "none"
        assert bridge.get_state()["collisions"] == []


# ===========================================================================
# F29 — 3D Spatial Comments & "Copy prompt" Boundary (6 Tier 2 tests, @desktop)
# ===========================================================================


@pytest.mark.desktop
def test_f29_boundary_empty_or_whitespace_comment_rejected(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        for bad_text in ("", "   \n\t  "):
            with pytest.raises(DesktopBridgeError):
                bridge.create_comment("base", [-20.0, -30.0, 11.0], [0.0, -1.0, 0.0], bad_text)
        assert bridge.get_state()["comments"] == []


@pytest.mark.desktop
def test_f29_boundary_click_empty_background_creates_no_pin(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        with pytest.raises(DesktopBridgeError):
            bridge.create_comment(
                "",
                [500.0, 500.0, 500.0],
                [0.0, 0.0, 1.0],
                "Clicked empty viewport space",
            )
        assert bridge.get_state()["comments"] == []


@pytest.mark.desktop
def test_f29_boundary_copy_prompt_when_zero_open_comments(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        prompt = bridge.copy_prompt()
        assert isinstance(prompt, str)
        assert len(prompt.strip()) > 0
        assert "0" in prompt or "no open" in prompt.lower()


@pytest.mark.desktop
def test_f29_boundary_cancel_pin_mode_with_escape(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.press_hotkey("p")
        bridge.press_hotkey("Escape")
        assert bridge.get_state()["comments"] == []


@pytest.mark.desktop
def test_f29_boundary_corrupt_comments_json_on_disk_handled_gracefully(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    cad_dir = proj / ".cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    (cad_dir / "comments.json").write_text("{invalid_json", encoding="utf-8")

    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        st = bridge.get_state()
        assert st["ready"] is True
        assert st["mode"] == "assembled"


@pytest.mark.desktop
def test_f29_boundary_long_unicode_comment_text_roundtrip(
    cli: SubcadCli, project_factory: ProjectFactory, e2e_port: int
) -> None:
    proj = project_factory.copy_fixture("articulated_enclosure")
    _build_fixture(cli, proj)
    unicode_text = "Увеличить зазор под защёлку (PETG ≥ 0.40 мм) 🔧 " + ("αβγ" * 120)
    with DesktopBridge.launch(proj, e2e_port=e2e_port) as bridge:
        bridge.create_comment(
            "latch",
            [10.0, -35.5, 15.5],
            [0.0, -1.0, 0.0],
            unicode_text,
            semantic_face_tag="latch_grip",
        )
        parsed = validate_comments_json(proj / ".cad" / "comments.json", check_screenshots=True)
        assert parsed["comments"][0]["text"] == unicode_text
