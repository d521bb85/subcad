"""Offline unit/contract tests for tests/e2e/harness/desktop_bridge.py."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import socket
import struct
import sys
import threading
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from harness import (
    DesktopBridge,
    DesktopBridgeError,
    DesktopBridgeTimeoutError,
    DesktopProcessExitedError,
    PlaywrightWebKitBridge,
    is_playwright_available,
    resolve_subcad_desktop_bin,
    resolve_ui_socket_path,
    validate_png,
)

pytestmark = pytest.mark.self_test

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _encode_png(width: int, height: int) -> bytes:
    """Build a valid non-uniform RGB PNG using stdlib zlib/struct."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # Filter type 0
        for x in range(width):
            if (x + y) % 2 == 0:
                raw_rows.extend((40, 110, 210))
            else:
                raw_rows.extend((230, 140, 45))

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _initial_viewer_state(project_name: str = "articulated_enclosure") -> dict[str, Any]:
    return {
        "ready": True,
        "project_name": project_name,
        "mode": "assembled",
        "explode_factor": 0.0,
        "solo_part": None,
        "active_config": "default",
        "configs": ["default", "open", "closed"],
        "hotbar_visible": False,
        "camera": {
            "position": [100.0, -100.0, 80.0],
            "target": [0.0, 0.0, 10.0],
            "up": [0.0, 0.0, 1.0],
            "fov": 45.0,
        },
        "joints": {"lid_hinge": 15.0, "latch_slide": 10.0, "cyl_pin": 0.0},
        "joint_linear": {"cyl_pin": 0.0},
        "collisions": [],
        "section": {"enabled": False, "axis": "z", "offset": 0.0},
        "measure": {"active": False, "points": [], "distance_mm": None, "hole_diameter_mm": None},
        "xray": {"enabled": False, "parts": []},
        "overlay": "none",
        "comments": [],
        "last_copied_prompt": None,
        "reload_count": 1,
    }


@contextmanager
def _run_mock_bridge_server(
    *,
    project_name: str = "articulated_enclosure",
    png_bytes: bytes | None = None,
) -> Iterator[tuple[int, dict[str, Any], threading.Lock]]:
    state = _initial_viewer_state(project_name)
    state_lock = threading.Lock()
    png_payload = png_bytes or _encode_png(64, 64)
    png_b64 = base64.b64encode(png_payload).decode("ascii")
    poll_counter = {"count": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                with state_lock:
                    poll_counter["count"] += 1
                    ready = state["ready"]
                self._send_json(
                    200,
                    {"ok": True, "ready": ready, "pid": os.getpid(), "renderer_ready": True},
                )
            elif self.path == "/state":
                with state_lock:
                    snap = json.loads(json.dumps(state))
                self._send_json(200, {"ok": True, "state": snap})
            elif self.path == "/http_error":
                self._send_json(500, {"ok": False, "error": "simulated server failure"})
            elif self.path == "/malformed":
                raw = b'{"ok": true, "broken": '
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            if self.path == "/eval":
                script = str(body.get("script", ""))
                if "throw" in script:
                    self._send_json(200, {"ok": False, "error": "ReferenceError: boom"})
                    return
                if "poll_transition" in script:
                    with state_lock:
                        state["reload_count"] += 1
                        val = state["reload_count"]
                    self._send_json(200, {"ok": True, "result": val})
                    return
                self._send_json(200, {"ok": True, "result": {"script_len": len(script), "echo": script}})
            elif self.path == "/action":
                act = body.get("action")
                params = body.get("params") or {}
                result: Any = True
                with state_lock:
                    if act == "pressHotkey":
                        key = str(params["key"]).lower()
                        key_modes = {"1": "assembled", "2": "exploded", "3": "solo", "4": "print_plate"}
                        if key in key_modes:
                            state["mode"] = key_modes[key]
                        elif key == "h":
                            state["hotbar_visible"] = not state["hotbar_visible"]
                        elif key == "r":
                            state["camera"] = _initial_viewer_state()["camera"]
                        elif key == "s":
                            state["section"]["enabled"] = not state["section"]["enabled"]
                        elif key == "x":
                            state["xray"]["enabled"] = not state["xray"]["enabled"]
                        elif key == "d":
                            state["overlay"] = "none" if state["overlay"] == "dfm" else "dfm"
                        elif key == "c":
                            state["overlay"] = "none" if state["overlay"] == "collision" else "collision"
                    elif act == "setMode":
                        state["mode"] = params["mode"]
                        if "explodeFactor" in params:
                            state["explode_factor"] = float(params["explodeFactor"])
                        if "soloPart" in params:
                            state["solo_part"] = params["soloPart"]
                    elif act == "setConfig":
                        state["active_config"] = params["name"]
                    elif act == "setJoint":
                        jid = params["jointId"]
                        state["joints"][jid] = float(params["value"])
                        if "linearValue" in params:
                            state["joint_linear"][jid] = float(params["linearValue"])
                    elif act == "setCamera":
                        cam = dict(state["camera"])
                        cam["position"] = params["position"]
                        cam["target"] = params["target"]
                        if "up" in params:
                            cam["up"] = params["up"]
                        if "fov" in params:
                            cam["fov"] = params["fov"]
                        state["camera"] = cam
                    elif act == "resetCamera":
                        state["camera"] = _initial_viewer_state()["camera"]
                    elif act == "toggleHotbar":
                        state["hotbar_visible"] = (
                            bool(params["visible"])
                            if "visible" in params
                            else not state["hotbar_visible"]
                        )
                    elif act == "setSection":
                        state["section"] = {
                            "enabled": bool(params["enabled"]),
                            "axis": params.get("axis", "z"),
                            "offset": float(params.get("offset", 0.0)),
                        }
                    elif act == "setXray":
                        state["xray"] = {
                            "enabled": bool(params["enabled"]),
                            "parts": [params["part"]] if params.get("part") else [],
                        }
                    elif act == "setOverlay":
                        state["overlay"] = params["overlay"]
                    elif act == "measurePoints":
                        p1, p2 = params["p1"], params["p2"]
                        dist = sum((a - b) ** 2 for a, b in zip(p1, p2)) ** 0.5
                        state["measure"] = {
                            "active": True,
                            "points": [p1, p2],
                            "distance_mm": dist,
                            "hole_diameter_mm": None,
                        }
                        result = dist
                    elif act == "measureHole":
                        state["measure"] = {
                            "active": True,
                            "points": [],
                            "distance_mm": None,
                            "hole_diameter_mm": 6.0,
                        }
                        result = 6.0
                    elif act == "createComment":
                        cid = len(state["comments"]) + 1
                        cmt = {
                            "id": cid,
                            "status": "open",
                            "text": params["text"],
                            "part_name": params["partName"],
                            "semantic_face_tag": params.get("semanticFaceTag"),
                            "point_xyz": params["pointXyz"],
                            "normal_xyz": params["normalXyz"],
                        }
                        state["comments"].append(cmt)
                        result = cmt
                    elif act == "copyPrompt":
                        ids = [str(c["id"]) for c in state["comments"] if c["status"] == "open"]
                        prompt = f"Check .cad/comments.json via subcad comments list (open: {','.join(ids)})"
                        state["last_copied_prompt"] = prompt
                        result = prompt
                    snap = json.loads(json.dumps(state))
                self._send_json(200, {"ok": True, "state": snap, "result": result})
            elif self.path == "/screenshot":
                self._send_json(
                    200,
                    {"ok": True, "width": 64, "height": 64, "png_base64": png_b64},
                )
            elif self.path == "/shutdown":
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown path {self.path}"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield port, state, state_lock
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _write_mock_desktop_executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _mock_server_script_source() -> str:
    return '''import argparse, http.server, json, os, signal, sys, threading

parser = argparse.ArgumentParser()
parser.add_argument("project_dir")
parser.add_argument("--config", default="default")
parser.add_argument("--e2e-port", type=int, required=True)
args = parser.parse_args()

STATE = {
    "ready": True,
    "project_dir": os.path.realpath(args.project_dir),
    "active_config": args.config,
    "mode": "assembled",
    "reload_count": 1,
    "camera": {"position": [100.0, -100.0, 80.0], "target": [0.0, 0.0, 10.0], "up": [0.0, 0.0, 1.0], "fov": 45.0},
}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        return
    def _json(self, code, data):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"ok": True, "ready": True, "pid": os.getpid(), "project_dir": STATE["project_dir"]})
        elif self.path == "/state":
            self._json(200, {"ok": True, "state": STATE})
        else:
            self._json(404, {"ok": False, "error": "not found"})
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(ln) if ln else b"{}"
        if self.path == "/shutdown":
            self._json(200, {"ok": True})
            threading.Thread(target=srv.shutdown, daemon=True).start()
        else:
            self._json(200, {"ok": True, "state": STATE})

srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.e2e_port), H)
signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
srv.serve_forever(poll_interval=0.05)
srv.server_close()
'''


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_mock_http_bridge_health_and_state(tmp_path: Path) -> None:
    proj = tmp_path / "proj_symlink_target"
    proj.mkdir()
    alias = tmp_path / "proj_link"
    alias.symlink_to(proj)

    expected_hash = hashlib.sha256(os.path.realpath(proj).encode("utf-8")).hexdigest()[:16]
    assert resolve_ui_socket_path(alias) == Path(f"/tmp/subcad-ui-{expected_hash}.sock")

    with _run_mock_bridge_server() as (port, _, _):
        with DesktopBridge.connect(e2e_port=port, project_dir=alias) as bridge:
            health = bridge.health()
            assert health["ok"] is True
            assert health["ready"] is True
            state = bridge.get_state()
            assert state["mode"] == "assembled"
            assert state["active_config"] == "default"
            assert bridge.ui_socket_path == Path(f"/tmp/subcad-ui-{expected_hash}.sock")


def test_eval_js_success_and_error_propagation() -> None:
    with _run_mock_bridge_server() as (port, _, _):
        with DesktopBridge.connect(e2e_port=port) as bridge:
            res = bridge.eval_js("window.__SUBCAD_VIEWER__.getState()")
            assert res["echo"] == "window.__SUBCAD_VIEWER__.getState()"
            assert res["script_len"] > 0

            with pytest.raises(DesktopBridgeError, match="ReferenceError: boom"):
                bridge.eval_js("throw new Error('boom')")


def test_screenshot_capture_and_png_validation(tmp_path: Path) -> None:
    with _run_mock_bridge_server() as (port, _, _):
        with DesktopBridge.connect(e2e_port=port) as bridge:
            out_png = tmp_path / "nested" / "shot.png"
            written = bridge.screenshot(out_png)
            assert written == out_png.resolve()
            info = validate_png(written, min_width=64, min_height=64, require_variance=True)
            assert info.width == 64
            assert info.height == 64

            temp_shot = bridge.screenshot()
            assert temp_shot.is_file()
            validate_png(temp_shot, min_width=64, min_height=64)
        assert not temp_shot.exists()


def test_websocket_rfc6455_roundtrip() -> None:
    received_frames: list[dict[str, Any]] = []
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    srv_sock.settimeout(5.0)
    port = int(srv_sock.getsockname()[1])

    def _ws_server() -> None:
        conn, _ = srv_sock.accept()
        with conn:
            conn.settimeout(5.0)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            sep = buf.index(b"\r\n\r\n")
            hdrs = bytes(buf[:sep]).decode("ascii")
            del buf[: sep + 4]

            ws_key = ""
            for line in hdrs.split("\r\n")[1:]:
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )

            # Read client masked frame
            while len(buf) < 2:
                buf.extend(conn.recv(4096))
            b0, b1 = buf[0], buf[1]
            del buf[:2]
            assert (b0 & 0x0F) == 0x1  # text opcode
            assert bool(b1 & 0x80) is True  # client MUST mask
            length = b1 & 0x7F
            if length == 126:
                while len(buf) < 2:
                    buf.extend(conn.recv(4096))
                (length,) = struct.unpack("!H", bytes(buf[:2]))
                del buf[:2]
            while len(buf) < 4 + length:
                buf.extend(conn.recv(4096))
            mask_key = bytes(buf[:4])
            payload = bytes(buf[4 + i] ^ mask_key[i % 4] for i in range(length))
            del buf[: 4 + length]
            req = json.loads(payload.decode("utf-8"))
            received_frames.append(req)

            # Send unsolicited WS Ping (0x9) first to verify client answers Pong & continues
            conn.sendall(bytes([0x89, 2]) + b"hi")
            while len(buf) < 8:
                buf.extend(conn.recv(4096))
            assert (buf[0] & 0x0F) == 0xA  # client pong
            pong_mask = bytes(buf[2:6])
            pong_data = bytes(buf[6 + i] ^ pong_mask[i % 4] for i in range(2))
            assert pong_data == b"hi"
            del buf[:8]

            # Send fragmented response (FIN=0 text + FIN=1 continuation)
            resp_bytes = json.dumps({"ok": True, "id": req["id"], "pong": req["echo"]}).encode("utf-8")
            mid = len(resp_bytes) // 2
            part1, part2 = resp_bytes[:mid], resp_bytes[mid:]
            conn.sendall(bytes([0x01, len(part1)]) + part1)
            conn.sendall(bytes([0x80, len(part2)]) + part2)

    t = threading.Thread(target=_ws_server, daemon=True)
    t.start()
    try:
        bridge = DesktopBridge.connect(e2e_port=port, wait=False)
        reply = bridge.ws_roundtrip({"id": 7, "op": "ping", "echo": "hello_ws"}, timeout=5.0)
        assert reply == {"ok": True, "id": 7, "pong": "hello_ws"}
        assert received_frames == [{"id": 7, "op": "ping", "echo": "hello_ws"}]
    finally:
        srv_sock.close()
        t.join(timeout=3.0)


def test_launch_mock_executable_and_context_manager_cleanup(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    mock_bin = _write_mock_desktop_executable(tmp_path / "subcad-desktop", _mock_server_script_source())

    captured_pid: int | None = None
    with pytest.raises(RuntimeError, match="boom_inside_with"):
        with DesktopBridge.launch(
            proj,
            bin_path=mock_bin,
            config="open",
            startup_timeout=10.0,
        ) as bridge:
            captured_pid = bridge.pid
            assert captured_pid is not None
            assert _pid_exists(captured_pid)
            state = bridge.get_state()
            assert state["active_config"] == "open"
            assert state["project_dir"] == os.path.realpath(proj)
            raise RuntimeError("boom_inside_with")

    assert captured_pid is not None
    assert not _pid_exists(captured_pid)


def test_early_process_exit_fails_fast(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-crash",
        'import sys\nsys.stderr.write("FATAL: gpu init failed\\n")\nsys.exit(42)\n',
    )

    t0 = time.monotonic()
    with pytest.raises(DesktopProcessExitedError) as exc_info:
        DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0)
    elapsed = time.monotonic() - t0
    assert isinstance(exc_info.value, DesktopBridgeError)
    assert elapsed < 5.0
    assert "42" in str(exc_info.value)
    assert "gpu init failed" in str(exc_info.value)


def test_readiness_timeout_kills_hung_process(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    pid_file = tmp_path / "hung.pid"
    tmp_pid_file = tmp_path / "hung.pid.tmp"
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-hang",
        (
            "import os, time\n"
            f"with open({str(tmp_pid_file)!r}, 'w', encoding='utf-8') as f:\n"
            "    f.write(str(os.getpid()))\n"
            f"os.replace({str(tmp_pid_file)!r}, {str(pid_file)!r})\n"
            "time.sleep(30)\n"
        ),
    )

    hung_pid: int | None = None
    try:
        with pytest.raises(DesktopBridgeTimeoutError) as exc_info:
            DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=2.5)
        assert isinstance(exc_info.value, TimeoutError)
        assert isinstance(exc_info.value, DesktopBridgeError)

        assert pid_file.is_file()
        hung_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_exists(hung_pid):
            time.sleep(0.02)
        assert not _pid_exists(hung_pid)
    finally:
        if os.name == "posix" and hung_pid is not None and _pid_exists(hung_pid):
            try:
                os.kill(hung_pid, 9)
            except OSError:
                pass


def test_http_error_and_malformed_json_handling() -> None:
    with _run_mock_bridge_server() as (port, _, _):
        bridge = DesktopBridge.connect(e2e_port=port)
        with pytest.raises(DesktopBridgeError, match="HTTP 500"):
            bridge._http_json("GET", "/http_error")
        with pytest.raises(DesktopBridgeError, match="Malformed JSON"):
            bridge._http_json("GET", "/malformed")


def test_wait_until_polling_helper() -> None:
    with _run_mock_bridge_server() as (port, state, lock):
        bridge = DesktopBridge.connect(e2e_port=port)

        def _bump() -> None:
            time.sleep(0.15)
            with lock:
                state["reload_count"] = 5

        t = threading.Thread(target=_bump, daemon=True)
        t.start()
        try:
            res = bridge.wait_for_reload(prev_reload_count=1, timeout=2.0, interval=0.03)
            assert res["reload_count"] == 5
        finally:
            t.join(timeout=2.0)

        with pytest.raises(DesktopBridgeTimeoutError):
            bridge.wait_until(lambda: False, timeout=0.15, interval=0.03, description="never_true")


def test_high_level_viewer_helpers_over_mock_bridge() -> None:
    with _run_mock_bridge_server() as (port, state, lock):
        with DesktopBridge.connect(e2e_port=port) as bridge:
            bridge.set_mode("exploded", explode_factor=1.5)
            assert bridge.get_state()["mode"] == "exploded"
            assert bridge.get_state()["explode_factor"] == pytest.approx(1.5)

            bridge.set_mode("solo", solo_part="lid", via_hotkey=True)
            assert bridge.get_state()["mode"] == "solo"
            assert bridge.get_state()["solo_part"] == "lid"

            bridge.set_config("closed")
            assert bridge.get_state()["active_config"] == "closed"

            bridge.set_joint("lid_hinge", 90.0)
            bridge.set_joint("cyl_pin", 45.0, linear_value=6.5)
            st = bridge.get_state()
            assert st["joints"]["lid_hinge"] == pytest.approx(90.0)
            assert st["joints"]["cyl_pin"] == pytest.approx(45.0)
            assert st["joint_linear"]["cyl_pin"] == pytest.approx(6.5)

            bridge.set_camera([10.0, 20.0, 30.0], [1.0, 2.0, 3.0], up=[0.0, 0.0, 1.0], fov=55.0)
            cam = bridge.get_camera()
            assert cam["position"] == [10.0, 20.0, 30.0]
            assert cam["fov"] == pytest.approx(55.0)
            bridge.reset_camera(via_hotkey=True)
            assert bridge.get_camera()["position"] == [100.0, -100.0, 80.0]

            bridge.toggle_hotbar(via_hotkey=True)
            assert bridge.get_state()["hotbar_visible"] is True
            bridge.toggle_hotbar(False)
            assert bridge.get_state()["hotbar_visible"] is False

            bridge.set_section(True, axis="y", offset=4.5, via_hotkey=True)
            assert bridge.get_state()["section"] == {"enabled": True, "axis": "y", "offset": 4.5}

            bridge.set_xray(True, part="base")
            assert bridge.get_state()["xray"] == {"enabled": True, "parts": ["base"]}

            bridge.set_overlay("dfm", via_hotkey=True)
            assert bridge.get_state()["overlay"] == "dfm"

            m1 = bridge.measure([0.0, 0.0, 0.0], [3.0, 4.0, 0.0])
            assert m1["result"] == pytest.approx(5.0)
            m2 = bridge.measure_hole("base", hole_index=0)
            assert m2["result"] == pytest.approx(6.0)

            bridge.create_comment(
                "base",
                [0.0, -30.0, 11.0],
                [0.0, -1.0, 0.0],
                "Check wall thickness",
                semantic_face_tag="usb_wall",
            )
            prompt = bridge.copy_prompt()
            assert ".cad/comments.json" in prompt
            assert "1" in prompt

            with lock:
                state["reload_count"] += 1
            reloaded = bridge.wait_for_reload(1, timeout=1.0)
            assert reloaded["reload_count"] == 2


def test_multi_window_independent_ports(tmp_path: Path) -> None:
    proj_a = (tmp_path / "proj_a").resolve()
    proj_b = (tmp_path / "proj_b").resolve()
    proj_a.mkdir()
    proj_b.mkdir()
    mock_bin = _write_mock_desktop_executable(tmp_path / "subcad-desktop", _mock_server_script_source())

    pids: list[int] = []
    with (
        DesktopBridge.launch(proj_a, bin_path=mock_bin, config="open", startup_timeout=10.0) as b1,
        DesktopBridge.launch(proj_b, bin_path=mock_bin, config="closed", startup_timeout=10.0) as b2,
    ):
        assert b1.e2e_port != b2.e2e_port
        assert b1.pid is not None and b2.pid is not None and b1.pid != b2.pid
        pids.extend([b1.pid, b2.pid])
        assert b1.get_state()["project_dir"] == os.path.realpath(proj_a)
        assert b2.get_state()["project_dir"] == os.path.realpath(proj_b)
        assert b1.get_state()["active_config"] == "open"
        assert b2.get_state()["active_config"] == "closed"

    for pid in pids:
        assert not _pid_exists(pid)


def test_playwright_fallback_guard_when_not_installed() -> None:
    avail = is_playwright_available()
    assert isinstance(avail, bool)
    if not avail:
        with pytest.raises(DesktopBridgeError, match="[Pp]laywright"):
            PlaywrightWebKitBridge("http://127.0.0.1:5173").start()


def test_resolve_subcad_desktop_bin_override_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _write_mock_desktop_executable(tmp_path / "custom-desktop", "import sys; sys.exit(0)\n")
    assert resolve_subcad_desktop_bin(fake_bin) == fake_bin.resolve()

    monkeypatch.setenv("SUBCAD_DESKTOP_BIN", str(fake_bin))
    assert resolve_subcad_desktop_bin() == fake_bin.resolve()

    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        resolve_subcad_desktop_bin(missing)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group isolation test")
def test_grandchild_inheriting_pipes_on_early_exit_fails_fast_and_kills_orphan(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    gc_pid_file = tmp_path / "grandchild_early.pid"
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-gc-early",
        f"""import subprocess, sys
from pathlib import Path

gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
Path({str(gc_pid_file)!r}).write_text(str(gc.pid), encoding="utf-8")
sys.stderr.write("FATAL: parent crashed before bind\\n")
sys.stderr.flush()
sys.exit(17)
""",
    )

    gc_pid: int | None = None
    try:
        t0 = time.monotonic()
        with pytest.raises(DesktopProcessExitedError) as exc_info:
            DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0)
        elapsed = time.monotonic() - t0
        assert isinstance(exc_info.value, DesktopBridgeError)
        assert elapsed < 5.0
        assert "17" in str(exc_info.value)
        assert "parent crashed before bind" in str(exc_info.value)

        assert gc_pid_file.is_file()
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_exists(gc_pid):
            time.sleep(0.02)
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)
    finally:
        if gc_pid is not None and _pid_exists(gc_pid):
            try:
                os.kill(gc_pid, 9)
            except OSError:
                pass


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group killpg test")
def test_grandchild_surviving_sigterm_trap_killed_by_process_group_sigkill(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    parent_pid_file = tmp_path / "parent_trap.pid"
    parent_tmp_file = tmp_path / "parent_trap.pid.tmp"
    gc_pid_file = tmp_path / "grandchild_trap.pid"
    gc_tmp_file = tmp_path / "grandchild_trap.pid.tmp"
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-gc-trap",
        f"""import argparse, http.server, json, os, signal, subprocess, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("project_dir")
parser.add_argument("--config", default="default")
parser.add_argument("--e2e-port", type=int, required=True)
args = parser.parse_args()

signal.signal(signal.SIGTERM, signal.SIG_IGN)
gc_code = (
    "import os, signal, time\\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
    f"with open({str(gc_tmp_file)!r}, 'w', encoding='utf-8') as f:\\n"
    "    f.write(str(os.getpid()))\\n"
    f"os.replace({str(gc_tmp_file)!r}, {str(gc_pid_file)!r})\\n"
    "time.sleep(30)\\n"
)
subprocess.Popen([sys.executable, "-c", gc_code])
with open({str(parent_tmp_file)!r}, "w", encoding="utf-8") as f:
    f.write(str(os.getpid()))
os.replace({str(parent_tmp_file)!r}, {str(parent_pid_file)!r})

while not os.path.isfile({str(gc_pid_file)!r}):
    time.sleep(0.01)

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        return
    def _send(self, code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            self._send(200, {{"ok": True, "ready": True, "pid": os.getpid()}})
        else:
            self._send(404, {{"ok": False, "error": "not found"}})
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(ln) if ln else b"{{}}"
        if self.path == "/shutdown":
            self._send(500, {{"ok": False, "error": "refusing shutdown"}})
        else:
            self._send(404, {{"ok": False, "error": "not found"}})

srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.e2e_port), H)
srv.serve_forever(poll_interval=0.05)
""",
    )

    parent_pid: int | None = None
    gc_pid: int | None = None
    t_close_start: float | None = None
    try:
        with DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0):
            assert parent_pid_file.is_file()
            assert gc_pid_file.is_file()
            parent_pid = int(parent_pid_file.read_text(encoding="utf-8").strip())
            gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
            assert _pid_exists(parent_pid)
            assert _pid_exists(gc_pid)
            t_close_start = time.monotonic()

        assert t_close_start is not None
        close_elapsed = time.monotonic() - t_close_start
        assert close_elapsed >= 2.8

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (_pid_exists(parent_pid) or _pid_exists(gc_pid)):
            time.sleep(0.02)
        with pytest.raises(ProcessLookupError):
            os.kill(parent_pid, 0)
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)
    finally:
        for pid in (gc_pid, parent_pid):
            if pid is not None and _pid_exists(pid):
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass


def test_strict_http_envelope_validation_rejects_missing_ok_result_or_state() -> None:
    state_payload: dict[str, Any] = {"ok": True, "unexpected": 123}

    class StrictHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"ok": True, "ready": True})
            elif self.path == "/missing_ok":
                self._send(200, {"ready": True, "foo": 1})
            elif self.path == "/ok_none":
                self._send(200, {"ok": None})
            elif self.path == "/ok_int":
                self._send(200, {"ok": 1})
            elif self.path == "/state":
                self._send(200, state_payload)
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            if self.path == "/eval":
                self._send(200, {"ok": True, "value": 42})
            else:
                self._send(404, {"ok": False, "error": "not found"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StrictHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        with DesktopBridge.connect(e2e_port=port) as bridge:
            with pytest.raises(DesktopBridgeError, match="ok=None"):
                bridge._http_json("GET", "/missing_ok")
            with pytest.raises(DesktopBridgeError, match="ok=None"):
                bridge._http_json("GET", "/ok_none")
            with pytest.raises(DesktopBridgeError, match="ok=1"):
                bridge._http_json("GET", "/ok_int")
            with pytest.raises(DesktopBridgeError, match="result"):
                bridge.eval_js("1 + 1")
            with pytest.raises(DesktopBridgeError, match="state"):
                bridge.get_state()
            state_payload.clear()
            state_payload.update({"ok": True, "state": ["bad"]})
            with pytest.raises(DesktopBridgeError, match="state"):
                bridge.get_state()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def test_ws_envelope_validation_rejects_non_true_ok() -> None:
    payloads: list[dict[str, Any]] = [
        {"id": 7, "pong": "missing_ok"},
        {"id": 7, "ok": None},
        {"id": 7, "ok": 1},
        {"id": 7, "ok": False, "error": "ws boom"},
    ]
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(len(payloads))
    srv_sock.settimeout(5.0)
    port = int(srv_sock.getsockname()[1])

    def _serve_all() -> None:
        for resp_obj in payloads:
            conn, _ = srv_sock.accept()
            with conn:
                conn.settimeout(5.0)
                buf = bytearray()
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    buf.extend(chunk)
                sep = buf.index(b"\r\n\r\n")
                hdrs = bytes(buf[:sep]).decode("ascii")
                del buf[: sep + 4]
                ws_key = ""
                for line in hdrs.split("\r\n")[1:]:
                    if line.lower().startswith("sec-websocket-key:"):
                        ws_key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
                ).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                while len(buf) < 2:
                    buf.extend(conn.recv(4096))
                b1 = buf[1]
                length = b1 & 0x7F
                del buf[:2]
                while len(buf) < 4 + length:
                    buf.extend(conn.recv(4096))
                del buf[: 4 + length]
                resp_bytes = json.dumps(resp_obj).encode("utf-8")
                conn.sendall(bytes([0x81, len(resp_bytes)]) + resp_bytes)

    t = threading.Thread(target=_serve_all, daemon=True)
    t.start()
    try:
        bridge = DesktopBridge.connect(e2e_port=port, wait=False)
        with pytest.raises(DesktopBridgeError, match="ok=None"):
            bridge.ws_request({"id": 7}, timeout=5.0)
        with pytest.raises(DesktopBridgeError, match="ok=None"):
            bridge.ws_request({"id": 7}, timeout=5.0)
        with pytest.raises(DesktopBridgeError, match="ok=1"):
            bridge.ws_request({"id": 7}, timeout=5.0)
        with pytest.raises(DesktopBridgeError, match="ws boom"):
            bridge.ws_request({"id": 7}, timeout=5.0)
    finally:
        srv_sock.close()
        t.join(timeout=3.0)


def test_wait_ready_surfaces_exit_error_on_mid_health_connection_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    proj = tmp_path / "proj"
    proj.mkdir()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            'import sys, time; time.sleep(0.05); sys.stderr.write("FATAL: mid-health crash\\n"); sys.stderr.flush(); sys.exit(23)',
        ],
        cwd=str(proj),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    bridge = DesktopBridge(
        project_dir=proj,
        startup_timeout=10.0,
        _proc=proc,
        _owns_process=True,
    )
    try:
        def _health_mid_crash(*, timeout: float | None = None) -> dict[str, Any]:
            proc.wait(timeout=5.0)
            raise DesktopBridgeError(
                f"HTTP GET /health failed on 127.0.0.1:{bridge.e2e_port}: [Errno 61] Connection refused"
            )

        monkeypatch.setattr(bridge, "health", _health_mid_crash)

        with pytest.raises(DesktopProcessExitedError) as exc_info:
            bridge.wait_ready(timeout=5.0)
        assert "23" in str(exc_info.value)
        assert "mid-health crash" in str(exc_info.value)
        assert "Connection refused" not in str(exc_info.value)

        # Verify cached stderr remains intact on subsequent _check_child_alive() calls.
        with pytest.raises(DesktopProcessExitedError) as exc_info_2:
            bridge._check_child_alive()
        assert "23" in str(exc_info_2.value)
        assert "mid-health crash" in str(exc_info_2.value)
    finally:
        bridge.close()


def test_ws_intra_frame_byte_trickle_timeout() -> None:
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    srv_sock.settimeout(5.0)
    port = int(srv_sock.getsockname()[1])
    stop_event = threading.Event()

    def _ws_trickle_server() -> None:
        conn, _ = srv_sock.accept()
        with conn:
            conn.settimeout(5.0)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            sep = buf.index(b"\r\n\r\n")
            hdrs = bytes(buf[:sep]).decode("ascii")
            del buf[: sep + 4]

            ws_key = ""
            for line in hdrs.split("\r\n")[1:]:
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )

            while len(buf) < 2:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            length = buf[1] & 0x7F
            while len(buf) < 2 + 4 + length:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)

            payload = b'{"id": 1, "ok": true}'
            assert len(payload) == 0x15
            try:
                conn.sendall(b"\x81\x15")
                for i in range(len(payload)):
                    if stop_event.wait(0.06):
                        return
                    conn.sendall(payload[i : i + 1])
            except OSError:
                return

    t = threading.Thread(target=_ws_trickle_server, daemon=True)
    t.start()
    try:
        bridge = DesktopBridge.connect(e2e_port=port, wait=False)
        t0 = time.monotonic()
        with pytest.raises(DesktopBridgeTimeoutError):
            bridge.ws_request({"id": 1}, timeout=0.35)
        elapsed = time.monotonic() - t0
        assert 0.25 <= elapsed < 0.8
    finally:
        stop_event.set()
        srv_sock.close()
        t.join(timeout=3.0)


def test_http_json_mid_state_crash_raises_process_exited(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-state-crash",
        """import argparse, http.server, json, os, sys

parser = argparse.ArgumentParser()
parser.add_argument("project_dir")
parser.add_argument("--config", default="default")
parser.add_argument("--e2e-port", type=int, required=True)
args = parser.parse_args()

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        return
    def do_GET(self):
        if self.path == "/health":
            raw = json.dumps({"ok": True, "ready": True, "pid": os.getpid()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/state":
            sys.stderr.write("FATAL: crash during /state\\n")
            sys.stderr.flush()
            os._exit(51)
        else:
            self.send_response(404)
            self.end_headers()

srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.e2e_port), H)
srv.serve_forever(poll_interval=0.05)
""",
    )

    with DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0) as bridge:
        with pytest.raises(DesktopProcessExitedError) as exc_info:
            bridge.get_state()
        msg = str(exc_info.value)
        assert "51" in msg
        assert "FATAL: crash during /state" in msg


def test_ws_request_socket_close_before_exit_raises_process_exited(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-ws-close-race",
        """import argparse, base64, hashlib, json, os, socket, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("project_dir")
parser.add_argument("--config", default="default")
parser.add_argument("--e2e-port", type=int, required=True)
args = parser.parse_args()

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.e2e_port))
srv.listen(8)

while True:
    conn, _ = srv.accept()
    buf = bytearray()
    while b"\\r\\n\\r\\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    if b"\\r\\n\\r\\n" not in buf:
        conn.close()
        continue
    sep = buf.index(b"\\r\\n\\r\\n")
    hdrs = bytes(buf[:sep]).decode("iso-8859-1")
    del buf[: sep + 4]
    first_line = hdrs.split("\\r\\n")[0]

    if first_line.startswith("GET /health "):
        body = json.dumps({"ok": True, "ready": True, "pid": os.getpid()}).encode("utf-8")
        resp = (
            "HTTP/1.1 200 OK\\r\\n"
            "Content-Type: application/json\\r\\n"
            f"Content-Length: {len(body)}\\r\\n"
            "Connection: close\\r\\n\\r\\n"
        ).encode("ascii") + body
        conn.sendall(resp)
        conn.close()
    elif first_line.startswith("GET /ws "):
        ws_key = ""
        for line in hdrs.split("\\r\\n")[1:]:
            if line.lower().startswith("sec-websocket-key:"):
                ws_key = line.split(":", 1)[1].strip()
        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        conn.sendall(
            (
                "HTTP/1.1 101 Switching Protocols\\r\\n"
                "Upgrade: websocket\\r\\n"
                "Connection: Upgrade\\r\\n"
                f"Sec-WebSocket-Accept: {accept}\\r\\n\\r\\n"
            ).encode("ascii")
        )
        while len(buf) < 2:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) >= 2:
            length = buf[1] & 0x7F
            while len(buf) < 2 + 4 + length:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
        conn.close()
        time.sleep(0.01)
        sys.stderr.write("FATAL: ws close before exit\\n")
        sys.stderr.flush()
        os._exit(55)
    else:
        conn.close()
""",
    )

    with DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0) as bridge:
        with pytest.raises(DesktopProcessExitedError) as exc_info:
            bridge.ws_request({"id": 1}, timeout=2.0)
        msg = str(exc_info.value)
        assert "55" in msg
        assert "FATAL: ws close before exit" in msg


def test_wait_until_socket_close_before_exit_raises_process_exited(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    mock_bin = _write_mock_desktop_executable(
        tmp_path / "subcad-desktop-state-close-race",
        """import argparse, json, os, socket, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("project_dir")
parser.add_argument("--config", default="default")
parser.add_argument("--e2e-port", type=int, required=True)
args = parser.parse_args()

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.e2e_port))
srv.listen(8)

state_calls = 0
while True:
    conn, _ = srv.accept()
    buf = bytearray()
    while b"\\r\\n\\r\\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    if b"\\r\\n\\r\\n" not in buf:
        conn.close()
        continue
    first_line = bytes(buf).decode("iso-8859-1").split("\\r\\n")[0]
    if first_line.startswith("GET /health "):
        body = json.dumps({"ok": True, "ready": True, "pid": os.getpid()}).encode("utf-8")
        conn.sendall(
            (
                "HTTP/1.1 200 OK\\r\\n"
                "Content-Type: application/json\\r\\n"
                f"Content-Length: {len(body)}\\r\\n"
                "Connection: close\\r\\n\\r\\n"
            ).encode("ascii") + body
        )
        conn.close()
    elif first_line.startswith("GET /state "):
        state_calls += 1
        if state_calls == 1:
            body = json.dumps({"ok": True, "state": {"reload_count": 1}}).encode("utf-8")
            conn.sendall(
                (
                    "HTTP/1.1 200 OK\\r\\n"
                    "Content-Type: application/json\\r\\n"
                    f"Content-Length: {len(body)}\\r\\n"
                    "Connection: close\\r\\n\\r\\n"
                ).encode("ascii") + body
            )
            conn.close()
        else:
            conn.close()
            time.sleep(0.01)
            sys.stderr.write("FATAL: state close before exit\\n")
            sys.stderr.flush()
            os._exit(67)
    else:
        conn.close()
""",
    )

    with DesktopBridge.launch(proj, bin_path=mock_bin, startup_timeout=10.0) as bridge:
        with pytest.raises(DesktopProcessExitedError) as exc_info:
            bridge.wait_for_reload(prev_reload_count=1, timeout=2.0, interval=0.02)
        msg = str(exc_info.value)
        assert "67" in msg
        assert "FATAL: state close before exit" in msg
