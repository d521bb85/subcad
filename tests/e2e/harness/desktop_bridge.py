"""Stdlib-only desktop E2E bridge for subcad-desktop (--e2e-port) and optional WebKit fallback."""

from __future__ import annotations

import base64
import hashlib
import http.client
import importlib.util
import json
import os
import selectors
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

from .cli import resolve_subcad_bin

_T = TypeVar("_T")
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class DesktopBridgeError(RuntimeError):
    """Raised when communication with or lifecycle of subcad-desktop fails."""


class DesktopBridgeTimeoutError(TimeoutError, DesktopBridgeError):
    """Raised when subcad-desktop readiness or an awaited viewer condition times out."""


class DesktopProcessExitedError(DesktopBridgeError):
    """Raised when subcad-desktop exits prematurely before or during bridge requests."""


def is_playwright_available() -> bool:
    """Return True if the optional `playwright` package is importable without importing it."""
    return importlib.util.find_spec("playwright") is not None


def resolve_subcad_desktop_bin(bin_override: str | Path | None = None) -> Path:
    """Resolve the subcad-desktop executable strictly without silent fallbacks on overrides."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    checked: list[str] = []

    def _validate_candidate(raw: str | Path, *, source: str) -> Path:
        raw_str = str(raw)
        candidate = Path(raw_str).expanduser()
        if (
            candidate.parent == Path(".")
            and os.sep not in raw_str
            and (os.altsep is None or os.altsep not in raw_str)
        ):
            found = shutil.which(raw_str)
            if found:
                return Path(found).resolve()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise FileNotFoundError(
            f"subcad-desktop binary from {source} is missing or not executable: {raw_str}"
        )

    if bin_override is not None:
        return _validate_candidate(bin_override, source="bin_override")

    env_bin = os.environ.get("SUBCAD_DESKTOP_BIN", "").strip()
    if env_bin:
        return _validate_candidate(env_bin, source="SUBCAD_DESKTOP_BIN")

    try:
        cli_bin = resolve_subcad_bin()
        sibling = cli_bin.parent / f"subcad-desktop{exe_suffix}"
        checked.append(str(sibling))
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return sibling.resolve()
    except FileNotFoundError:
        pass

    candidates = [
        Path.home() / ".local" / "bin" / f"subcad-desktop{exe_suffix}",
        Path.home() / ".cargo" / "bin" / f"subcad-desktop{exe_suffix}",
    ]
    for cand in candidates:
        checked.append(str(cand))
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    which_bin = shutil.which("subcad-desktop")
    checked.append("PATH(subcad-desktop)")
    if which_bin:
        resolved = Path(which_bin).resolve()
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved

    raise FileNotFoundError(
        "Could not locate executable `subcad-desktop` binary. Checked: "
        + ", ".join(checked)
        + ". Set SUBCAD_DESKTOP_BIN or install `subcad-desktop` to ~/.local/bin or ~/.cargo/bin."
    )


def resolve_ui_socket_path(project_dir: str | Path) -> Path:
    """Compute the deterministic per-project UI IPC socket path matching daemon.rs."""
    canon = os.path.realpath(str(project_dir))
    hash16 = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    if os.name == "nt":
        return Path(f"\\\\.\\pipe\\subcad-ui-{hash16}")
    return Path("/tmp") / f"subcad-ui-{hash16}.sock"


def _allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _recv_exact(
    sock: socket.socket,
    buf: bytearray,
    n: int,
    *,
    deadline: float | None = None,
) -> bytes:
    while len(buf) < n:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("WebSocket frame timed out")
            sock.settimeout(remaining)
        chunk = sock.recv(max(4096, n - len(buf)))
        if not chunk:
            raise DesktopBridgeError("WebSocket connection closed unexpectedly while reading frame")
        buf.extend(chunk)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _encode_ws_frame(opcode: int, payload: bytes, *, mask: bool = True) -> bytes:
    fin_opcode = 0x80 | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00

    header = bytearray([fin_opcode])
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if mask:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return bytes(header) + masked
    return bytes(header) + payload


def _read_ws_frame(
    sock: socket.socket,
    buf: bytearray,
    *,
    deadline: float | None = None,
) -> tuple[bool, int, bytes]:
    b0, b1 = _recv_exact(sock, buf, 2, deadline=deadline)
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F

    if length == 126:
        (length,) = struct.unpack("!H", _recv_exact(sock, buf, 2, deadline=deadline))
    elif length == 127:
        (length,) = struct.unpack("!Q", _recv_exact(sock, buf, 8, deadline=deadline))

    mask_key = _recv_exact(sock, buf, 4, deadline=deadline) if masked else b""
    payload = _recv_exact(sock, buf, length, deadline=deadline) if length else b""
    if masked:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return fin, opcode, payload


def _read_ws_message(
    sock: socket.socket,
    buf: bytearray,
    *,
    deadline: float | None = None,
) -> tuple[int, bytes]:
    """Read a complete WebSocket message, handling fragmentation and ping/close control frames."""
    fragments: list[bytes] = []
    msg_opcode: int | None = None

    while True:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DesktopBridgeTimeoutError("WebSocket message read timed out")
            sock.settimeout(remaining)
        fin, opcode, payload = _read_ws_frame(sock, buf, deadline=deadline)
        if opcode == 0x8:  # Close
            try:
                sock.sendall(_encode_ws_frame(0x8, payload[:2], mask=True))
            except OSError:
                pass
            raise DesktopBridgeError("WebSocket closed by peer")
        if opcode == 0x9:  # Ping -> automatic Pong
            sock.sendall(_encode_ws_frame(0xA, payload, mask=True))
            continue
        if opcode == 0xA:  # Pong
            continue

        if opcode == 0x0:
            if msg_opcode is None:
                raise DesktopBridgeError("Received WebSocket continuation frame without initial frame")
            fragments.append(payload)
        else:
            msg_opcode = opcode
            fragments = [payload]

        if fin:
            assert msg_opcode is not None
            return msg_opcode, b"".join(fragments)


class _ViewerActionMixin:
    """Shared F27-F29 high-level viewer helpers backed by action/get_state/wait_until."""

    def action(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def get_state(self, *, timeout: float | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def wait_until(
        self,
        predicate: Callable[[], _T],
        *,
        timeout: float = 10.0,
        interval: float = 0.05,
        description: str = "condition",
    ) -> _T:
        raise NotImplementedError

    def press_hotkey(self, key: str) -> dict[str, Any]:
        return self.action("pressHotkey", {"key": str(key)})

    def set_mode(
        self,
        mode: str,
        *,
        explode_factor: float | None = None,
        solo_part: str | None = None,
        via_hotkey: bool = False,
    ) -> dict[str, Any]:
        if via_hotkey:
            hotkey_map = {
                "assembled": "1",
                "exploded": "2",
                "solo": "3",
                "print_plate": "4",
            }
            if mode not in hotkey_map:
                raise ValueError(f"Unsupported viewer mode for hotkey: {mode!r}")
            res = self.press_hotkey(hotkey_map[mode])
            if explode_factor is not None or solo_part is not None:
                params: dict[str, Any] = {"mode": mode}
                if explode_factor is not None:
                    params["explodeFactor"] = float(explode_factor)
                if solo_part is not None:
                    params["soloPart"] = solo_part
                return self.action("setMode", params)
            return res

        params = {"mode": mode}
        if explode_factor is not None:
            params["explodeFactor"] = float(explode_factor)
        if solo_part is not None:
            params["soloPart"] = solo_part
        return self.action("setMode", params)

    def set_config(self, name: str) -> dict[str, Any]:
        return self.action("setConfig", {"name": name})

    def set_joint(
        self,
        joint_id: str,
        value: float,
        *,
        linear_value: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"jointId": joint_id, "value": float(value)}
        if linear_value is not None:
            params["linearValue"] = float(linear_value)
        return self.action("setJoint", params)

    def get_camera(self) -> dict[str, Any]:
        state = self.get_state()
        cam = state.get("camera")
        if not isinstance(cam, dict):
            raise DesktopBridgeError(f"Viewer state missing 'camera' dict: {state!r}")
        return cam

    def set_camera(
        self,
        position: Sequence[float],
        target: Sequence[float],
        up: Sequence[float] | None = None,
        fov: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "position": [float(v) for v in position],
            "target": [float(v) for v in target],
        }
        if up is not None:
            params["up"] = [float(v) for v in up]
        if fov is not None:
            params["fov"] = float(fov)
        return self.action("setCamera", params)

    def reset_camera(self, *, via_hotkey: bool = False) -> dict[str, Any]:
        if via_hotkey:
            return self.press_hotkey("r")
        return self.action("resetCamera", {})

    def toggle_hotbar(
        self,
        visible: bool | None = None,
        *,
        via_hotkey: bool = False,
    ) -> dict[str, Any]:
        if via_hotkey and visible is None:
            return self.press_hotkey("h")
        params: dict[str, Any] = {}
        if visible is not None:
            params["visible"] = bool(visible)
        return self.action("toggleHotbar", params)

    def set_section(
        self,
        enabled: bool,
        *,
        axis: str = "z",
        offset: float = 0.0,
        via_hotkey: bool = False,
    ) -> dict[str, Any]:
        if via_hotkey:
            self.press_hotkey("s")
        return self.action(
            "setSection",
            {"enabled": bool(enabled), "axis": axis, "offset": float(offset)},
        )

    def set_xray(
        self,
        enabled: bool,
        *,
        part: str | None = None,
        via_hotkey: bool = False,
    ) -> dict[str, Any]:
        if via_hotkey and part is None:
            return self.press_hotkey("x")
        params: dict[str, Any] = {"enabled": bool(enabled)}
        if part is not None:
            params["part"] = part
        return self.action("setXray", params)

    def set_overlay(self, overlay: str, *, via_hotkey: bool = False) -> dict[str, Any]:
        if via_hotkey:
            if overlay == "dfm":
                return self.press_hotkey("d")
            if overlay == "collision":
                return self.press_hotkey("c")
        return self.action("setOverlay", {"overlay": overlay})

    def measure(self, p1: Sequence[float], p2: Sequence[float]) -> dict[str, Any]:
        return self.action(
            "measurePoints",
            {
                "p1": [float(v) for v in p1],
                "p2": [float(v) for v in p2],
            },
        )

    def measure_hole(self, part_name: str, hole_index: int = 0) -> dict[str, Any]:
        return self.action(
            "measureHole",
            {"partName": part_name, "holeIndex": int(hole_index)},
        )

    def create_comment(
        self,
        part_name: str,
        point_xyz: Sequence[float],
        normal_xyz: Sequence[float],
        text: str,
        *,
        semantic_face_tag: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "partName": part_name,
            "pointXyz": [float(v) for v in point_xyz],
            "normalXyz": [float(v) for v in normal_xyz],
            "text": text,
        }
        if semantic_face_tag is not None:
            params["semanticFaceTag"] = semantic_face_tag
        return self.action("createComment", params)

    def copy_prompt(self) -> str:
        res = self.action("copyPrompt", {})
        prompt = res.get("result")
        if not isinstance(prompt, str):
            state = res.get("state")
            if isinstance(state, dict):
                prompt = state.get("last_copied_prompt")
        if not isinstance(prompt, str):
            raise DesktopBridgeError(
                f"copyPrompt action did not return a prompt string: {res!r}"
            )
        return prompt

    def wait_for_reload(
        self,
        prev_reload_count: int,
        *,
        timeout: float = 10.0,
        interval: float = 0.05,
    ) -> dict[str, Any]:
        def _reloaded() -> dict[str, Any] | None:
            state = self.get_state()
            count = state.get("reload_count", 0)
            if isinstance(count, int) and count > prev_reload_count:
                return state
            return None

        return self.wait_until(
            _reloaded,
            timeout=timeout,
            interval=interval,
            description=f"reload_count > {prev_reload_count}",
        )


class DesktopBridge(_ViewerActionMixin):
    """Stdlib HTTP/1.1 + RFC-6455 WebSocket bridge driving subcad-desktop --e2e-port."""

    def __init__(
        self,
        project_dir: Path | str | None = None,
        *,
        host: str = "127.0.0.1",
        e2e_port: int | None = None,
        bin_path: str | Path | None = None,
        config: str | None = None,
        startup_timeout: float = 30.0,
        request_timeout: float = 10.0,
        extra_args: Sequence[str] | None = None,
        env: Mapping[str, str | None] | None = None,
        _proc: subprocess.Popen[str] | None = None,
        _owns_process: bool = False,
    ) -> None:
        self.project_dir = Path(project_dir).resolve() if project_dir is not None else None
        self.host = host
        self._auto_port = e2e_port is None
        self.e2e_port = int(e2e_port) if e2e_port is not None else _allocate_loopback_port()
        self.bin_path = bin_path
        self.config = config
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.extra_args = tuple(str(a) for a in extra_args) if extra_args else ()
        self.env = dict(env) if env else None
        self._proc: subprocess.Popen[str] | None = _proc
        self._owns_process = _owns_process
        self._started_new_session = False
        self._closed = False
        self._cached_process_output: tuple[str, str] | None = None
        self._temp_shots: list[Path] = []

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def process(self) -> subprocess.Popen[str] | None:
        return self._proc

    @property
    def ui_socket_path(self) -> Path | None:
        if self.project_dir is None:
            return None
        return resolve_ui_socket_path(self.project_dir)

    @classmethod
    def launch(
        cls,
        project_dir: Path | str,
        *,
        bin_path: str | Path | None = None,
        e2e_port: int | None = None,
        config: str | None = None,
        startup_timeout: float = 30.0,
        request_timeout: float = 10.0,
        extra_args: Sequence[str] | None = None,
        env: Mapping[str, str | None] | None = None,
    ) -> DesktopBridge:
        bridge = cls(
            project_dir=project_dir,
            e2e_port=e2e_port,
            bin_path=bin_path,
            config=config,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
            extra_args=extra_args,
            env=env,
        )
        bridge.start()
        return bridge

    @classmethod
    def connect(
        cls,
        *,
        host: str = "127.0.0.1",
        e2e_port: int,
        project_dir: Path | str | None = None,
        startup_timeout: float = 10.0,
        request_timeout: float = 10.0,
        wait: bool = True,
    ) -> DesktopBridge:
        bridge = cls(
            project_dir=project_dir,
            host=host,
            e2e_port=e2e_port,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
            _owns_process=False,
        )
        if wait:
            bridge.wait_ready(timeout=startup_timeout)
        return bridge

    def start(self) -> DesktopBridge:
        if self._proc is not None:
            return self
        if self.project_dir is None:
            raise DesktopBridgeError("project_dir is required to launch subcad-desktop")

        resolved_bin = resolve_subcad_desktop_bin(self.bin_path)
        if self._auto_port:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
                    probe_sock.bind((self.host, self.e2e_port))
            except OSError:
                self.e2e_port = _allocate_loopback_port()
        cmd = [str(resolved_bin), str(self.project_dir)]
        if self.config is not None:
            cmd.extend(["--config", self.config])
        cmd.extend(["--e2e-port", str(self.e2e_port)])
        cmd.extend(self.extra_args)

        merged_env = os.environ.copy()
        if self.env:
            for k, v in self.env.items():
                if v is None:
                    merged_env.pop(k, None)
                else:
                    merged_env[k] = v

        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.project_dir),
            "env": merged_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        started_new_session = os.name == "posix"
        if started_new_session:
            popen_kwargs["start_new_session"] = True

        self._closed = False
        self._cached_process_output = None
        self._started_new_session = started_new_session
        self._proc = subprocess.Popen(cmd, **popen_kwargs)
        self._owns_process = True

        try:
            self.wait_ready(timeout=self.startup_timeout)
        except Exception:
            self._terminate_process()
            raise
        return self

    def __enter__(self) -> DesktopBridge:
        if self._proc is None and self._owns_process:
            self.start()
        elif self._proc is None and self.project_dir is not None and self.bin_path is not None:
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _decode_partial(chunk: bytes | str | None) -> str:
        if chunk is None:
            return ""
        if isinstance(chunk, bytes):
            return chunk.decode("utf-8", errors="replace")
        return chunk

    def _drain_pipes_nonblocking(
        self,
        proc: subprocess.Popen[str],
        *,
        max_wait: float = 0.05,
        max_bytes: int = 65536,
    ) -> tuple[str, str]:
        chunks: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
        streams: list[tuple[str, Any, int]] = []
        for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr)):
            if stream is None or getattr(stream, "closed", False):
                continue
            try:
                fd = stream.fileno()
                streams.append((name, stream, fd))
            except (OSError, ValueError):
                continue

        if not streams:
            return "", ""

        selector: selectors.BaseSelector | None = None
        orig_blocking: dict[int, bool] = {}
        try:
            selector = selectors.DefaultSelector()
            for name, _stream, fd in streams:
                try:
                    orig_blocking[fd] = os.get_blocking(fd)
                    os.set_blocking(fd, False)
                    selector.register(fd, selectors.EVENT_READ, data=name)
                except (OSError, ValueError, AttributeError):
                    pass

            deadline = time.monotonic() + max_wait
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                events = selector.select(timeout=remaining)
                if not events:
                    break
                for key, _ in events:
                    name = key.data
                    fd = key.fd
                    buf = chunks[name]
                    if len(buf) >= max_bytes:
                        try:
                            selector.unregister(fd)
                        except (KeyError, ValueError):
                            pass
                        continue
                    try:
                        data = os.read(fd, min(4096, max_bytes - len(buf)))
                    except BlockingIOError:
                        continue
                    except OSError:
                        try:
                            selector.unregister(fd)
                        except (KeyError, ValueError):
                            pass
                        continue
                    if not data:
                        try:
                            selector.unregister(fd)
                        except (KeyError, ValueError):
                            pass
                        continue
                    buf.extend(data)
        finally:
            if selector is not None:
                try:
                    selector.close()
                except Exception:
                    pass
            for _name, stream, fd in streams:
                if fd in orig_blocking:
                    try:
                        os.set_blocking(fd, orig_blocking[fd])
                    except OSError:
                        pass
                try:
                    stream.close()
                except OSError:
                    pass

        return (
            chunks["stdout"].decode("utf-8", errors="replace"),
            chunks["stderr"].decode("utf-8", errors="replace"),
        )

    def _read_process_output(self) -> tuple[str, str]:
        if self._cached_process_output is not None:
            return self._cached_process_output
        proc = self._proc
        if proc is None:
            return "", ""
        try:
            out, err = proc.communicate(timeout=0.25)
            result = (out or "", err or "")
        except subprocess.TimeoutExpired as exc:
            out_prefix = self._decode_partial(exc.stdout)
            err_prefix = self._decode_partial(exc.stderr)
            out_tail, err_tail = self._drain_pipes_nonblocking(proc)
            result = (out_prefix + out_tail, err_prefix + err_tail)
        except Exception:
            out_tail, err_tail = self._drain_pipes_nonblocking(proc)
            result = (out_tail, err_tail)
        self._cached_process_output = result
        return result

    def _terminate_process(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if os.name == "posix" and self._started_new_session and proc.pid and proc.pid > 0:
                pgid = proc.pid
                if proc.poll() is None:
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        except PermissionError:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            pass
                # Ensure no surviving grandchild in the session/process group remains orphaned.
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            else:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not getattr(stream, "closed", False):
                    try:
                        stream.close()
                    except OSError:
                        pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_process and self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self.shutdown(timeout=1.0)
                except Exception:
                    pass
            self._terminate_process()
        for shot in self._temp_shots:
            try:
                shot.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_shots.clear()

    def stop(self) -> None:
        self.close()

    def _check_child_alive(self, *, grace_timeout: float = 0.0) -> None:
        proc = self._proc
        if proc is None:
            return
        rc = proc.poll()
        if rc is None and grace_timeout > 0.0:
            try:
                rc = proc.wait(timeout=grace_timeout)
            except subprocess.TimeoutExpired:
                rc = proc.poll()
        if rc is not None:
            out, err = self._read_process_output()
            detail = err.strip() or out.strip() or "(no stderr/stdout)"
            raise DesktopProcessExitedError(
                f"subcad-desktop exited prematurely with code {rc}: {detail}"
            )

    def wait_ready(self, *, timeout: float | None = None) -> dict[str, Any]:
        budget = self.startup_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + budget
        last_err: Exception | None = None

        while time.monotonic() < deadline:
            self._check_child_alive()
            try:
                remaining = max(0.1, min(0.5, deadline - time.monotonic()))
                data = self.health(timeout=remaining)
                if data.get("ok") is True and data.get("ready", True) is True:
                    return data
            except DesktopProcessExitedError:
                raise
            except DesktopBridgeError as exc:
                self._check_child_alive(grace_timeout=0.02)
                last_err = exc
            except OSError as exc:
                self._check_child_alive(grace_timeout=0.02)
                last_err = exc

            self._check_child_alive()
            time.sleep(min(0.03, max(0.0, deadline - time.monotonic())))

        self._check_child_alive()
        raise DesktopBridgeTimeoutError(
            f"Timed out after {budget:.2f}s waiting for subcad-desktop bridge on "
            f"{self.host}:{self.e2e_port} (last error: {last_err!r})"
        )

    def _http_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self._check_child_alive()
        effective_timeout = self.request_timeout if timeout is None else float(timeout)
        headers: dict[str, str] = {"Accept": "application/json"}
        payload_bytes: bytes | None = None
        if body is not None:
            payload_bytes = json.dumps(dict(body)).encode("utf-8")
            headers["Content-Type"] = "application/json"

        conn = http.client.HTTPConnection(self.host, self.e2e_port, timeout=effective_timeout)
        try:
            conn.request(method, path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
        except TimeoutError as exc:
            self._check_child_alive(grace_timeout=0.05)
            raise DesktopBridgeTimeoutError(
                f"HTTP {method} {path} timed out after {effective_timeout}s"
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            self._check_child_alive(grace_timeout=0.05)
            raise DesktopBridgeError(
                f"HTTP {method} {path} failed on {self.host}:{self.e2e_port}: {exc}"
            ) from exc
        finally:
            conn.close()

        text = raw.decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise DesktopBridgeError(
                f"HTTP {resp.status} from {method} {path}: {text}"
            )

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DesktopBridgeError(
                f"Malformed JSON from {method} {path}: {exc}; body={text[:400]!r}"
            ) from exc

        if not isinstance(parsed, dict):
            raise DesktopBridgeError(
                f"Expected JSON object from {method} {path}, got {type(parsed).__name__}"
            )
        if parsed.get("ok") is not True:
            err_msg = parsed.get("error") or (
                f"Bridge returned ok={parsed.get('ok')!r} on {method} {path}"
            )
            raise DesktopBridgeError(str(err_msg))
        return parsed

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        return self._http_json("GET", "/health", timeout=timeout)

    def eval_js(self, script: str, *, timeout: float | None = None) -> Any:
        effective_timeout = self.request_timeout if timeout is None else float(timeout)
        res = self._http_json(
            "POST",
            "/eval",
            {"script": script, "timeout_ms": int(effective_timeout * 1000)},
            timeout=effective_timeout,
        )
        if "result" not in res:
            raise DesktopBridgeError(
                f"Bridge response from POST /eval missing 'result' key: {res!r}"
            )
        return res["result"]

    def get_state(self, *, timeout: float | None = None) -> dict[str, Any]:
        res = self._http_json("GET", "/state", timeout=timeout)
        state = res.get("state")
        if not isinstance(state, dict):
            raise DesktopBridgeError(
                f"Bridge response from GET /state missing 'state' dict: {res!r}"
            )
        return state

    def action(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self._http_json(
            "POST",
            "/action",
            {"action": name, "params": dict(params or {})},
            timeout=timeout,
        )

    def screenshot(
        self,
        out_path: str | Path | None = None,
        *,
        timeout: float | None = None,
    ) -> Path:
        body: dict[str, Any] = {}
        target = Path(out_path).resolve() if out_path is not None else None
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            body["out"] = str(target)

        res = self._http_json("POST", "/screenshot", body, timeout=timeout)
        b64 = res.get("png_base64")

        if target is not None:
            if isinstance(b64, str) and b64:
                try:
                    raw_png = base64.b64decode(b64, validate=True)
                except Exception as exc:
                    raise DesktopBridgeError(
                        f"Invalid png_base64 returned by /screenshot: {exc}"
                    ) from exc
                target.write_bytes(raw_png)
                return target
            if target.is_file() and target.stat().st_size > 0:
                return target
            resp_path = res.get("path")
            if isinstance(resp_path, str) and resp_path:
                src = Path(resp_path)
                if src.is_file():
                    shutil.copyfile(src, target)
                    return target
            raise DesktopBridgeError(
                f"/screenshot did not write {target} or return valid png_base64: {res!r}"
            )

        resp_path = res.get("path")
        if isinstance(resp_path, str) and resp_path:
            p = Path(resp_path)
            if p.is_file():
                return p
        if isinstance(b64, str) and b64:
            try:
                raw_png = base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise DesktopBridgeError(
                    f"Invalid png_base64 returned by /screenshot: {exc}"
                ) from exc
            fd, tmp_name = tempfile.mkstemp(prefix="subcad_shot_", suffix=".png")
            os.close(fd)
            tmp_path = Path(tmp_name)
            tmp_path.write_bytes(raw_png)
            self._temp_shots.append(tmp_path)
            return tmp_path
        raise DesktopBridgeError(f"/screenshot returned neither path nor png_base64: {res!r}")

    capture_screenshot = screenshot

    def shutdown(self, *, timeout: float = 3.0) -> dict[str, Any] | None:
        try:
            return self._http_json("POST", "/shutdown", {}, timeout=timeout)
        except DesktopBridgeError:
            if self._proc is not None and self._proc.poll() is not None:
                return None
            raise

    def ws_request(
        self,
        payload: Mapping[str, Any],
        *,
        path: str = "/ws",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a JSON request/response roundtrip over stdlib RFC-6455 WebSocket."""
        self._check_child_alive()
        effective_timeout = self.request_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + effective_timeout
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")

        def _remaining_timeout() -> float:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise DesktopBridgeTimeoutError(
                    f"WebSocket request timed out after {effective_timeout}s"
                )
            return rem

        sock: socket.socket | None = None
        try:
            sock = socket.create_connection(
                (self.host, self.e2e_port), timeout=_remaining_timeout()
            )
            sock.settimeout(_remaining_timeout())
            req_headers = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {self.host}:{self.e2e_port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(req_headers)

            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                sock.settimeout(_remaining_timeout())
                chunk = sock.recv(4096)
                if not chunk:
                    raise DesktopBridgeError("WebSocket handshake closed before HTTP headers")
                buf.extend(chunk)
                if len(buf) > 65536:
                    raise DesktopBridgeError("WebSocket handshake headers exceeded 64 KiB")

            sep = buf.index(b"\r\n\r\n")
            raw_hdrs = bytes(buf[:sep]).decode("iso-8859-1", errors="replace")
            del buf[: sep + 4]

            lines = raw_hdrs.split("\r\n")
            if not lines or " 101 " not in lines[0]:
                raise DesktopBridgeError(f"WebSocket upgrade rejected: {lines[0] if lines else ''!r}")
            hdr_map: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    hdr_map[k.strip().lower()] = v.strip()
            if hdr_map.get("sec-websocket-accept") != expected_accept:
                raise DesktopBridgeError(
                    f"WebSocket Sec-WebSocket-Accept mismatch: got {hdr_map.get('sec-websocket-accept')!r}"
                )

            req_id = payload.get("id")
            raw_msg = json.dumps(dict(payload)).encode("utf-8")
            sock.settimeout(_remaining_timeout())
            sock.sendall(_encode_ws_frame(0x1, raw_msg, mask=True))

            while True:
                sock.settimeout(_remaining_timeout())
                opcode, msg_bytes = _read_ws_message(sock, buf, deadline=deadline)
                if opcode != 0x1:
                    continue
                try:
                    parsed = json.loads(msg_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise DesktopBridgeError(f"Malformed JSON over WebSocket: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise DesktopBridgeError(
                        f"Expected JSON object over WebSocket, got {type(parsed).__name__}"
                    )
                if req_id is not None and "id" in parsed and parsed["id"] != req_id:
                    continue
                try:
                    sock.sendall(_encode_ws_frame(0x8, struct.pack("!H", 1000), mask=True))
                except OSError:
                    pass
                if parsed.get("ok") is not True:
                    raise DesktopBridgeError(
                        str(
                            parsed.get("error")
                            or f"WebSocket request returned ok={parsed.get('ok')!r}"
                        )
                    )
                return parsed
        except DesktopProcessExitedError:
            raise
        except TimeoutError as exc:
            self._check_child_alive(grace_timeout=0.05)
            raise DesktopBridgeTimeoutError(
                f"WebSocket request timed out after {effective_timeout}s"
            ) from exc
        except DesktopBridgeError:
            self._check_child_alive(grace_timeout=0.05)
            raise
        except OSError as exc:
            self._check_child_alive(grace_timeout=0.05)
            raise DesktopBridgeError(
                f"WebSocket communication failed on {self.host}:{self.e2e_port}: {exc}"
            ) from exc
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    ws_roundtrip = ws_request

    def wait_until(
        self,
        predicate: Callable[[], _T],
        *,
        timeout: float = 10.0,
        interval: float = 0.05,
        description: str = "condition",
    ) -> _T:
        deadline = time.monotonic() + float(timeout)
        while True:
            self._check_child_alive()
            try:
                result = predicate()
            except DesktopProcessExitedError:
                raise
            except DesktopBridgeError:
                self._check_child_alive(grace_timeout=0.05)
                raise
            if result:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DesktopBridgeTimeoutError(
                    f"Timed out after {timeout}s waiting for {description}"
                )
            time.sleep(min(float(interval), remaining))


class PlaywrightWebKitBridge(_ViewerActionMixin):
    """Optional Playwright WebKit fallback driver (lazy-imported only on start())."""

    def __init__(
        self,
        viewer_url: str,
        *,
        project_dir: Path | str | None = None,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        startup_timeout: float = 30.0,
        request_timeout: float = 10.0,
    ) -> None:
        self.viewer_url = viewer_url
        self.project_dir = Path(project_dir).resolve() if project_dir is not None else None
        self.viewport_width = int(viewport_width)
        self.viewport_height = int(viewport_height)
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._temp_shots: list[Path] = []

    def start(self) -> PlaywrightWebKitBridge:
        if self._page is not None:
            return self
        if not is_playwright_available():
            raise DesktopBridgeError(
                "Playwright is not installed; install `playwright` and WebKit browser binaries "
                "to use PlaywrightWebKitBridge."
            )
        from playwright.sync_api import sync_playwright  # noqa: PLC0415

        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.webkit.launch(headless=True)
            self._page = self._browser.new_page(
                viewport={"width": self.viewport_width, "height": self.viewport_height}
            )
            self._page.goto(self.viewer_url, timeout=int(self.startup_timeout * 1000))
            self.wait_until(
                lambda: bool(
                    self._page.evaluate(
                        "() => Boolean(window.__SUBCAD_VIEWER__ && window.__SUBCAD_VIEWER__.getState().ready)"
                    )
                ),
                timeout=self.startup_timeout,
                description="window.__SUBCAD_VIEWER__ ready",
            )
        except Exception:
            self.close()
            raise
        return self

    def __enter__(self) -> PlaywrightWebKitBridge:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        for obj, method in (
            (self._page, "close"),
            (self._browser, "close"),
            (self._pw, "stop"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._page = None
        self._browser = None
        self._pw = None
        for shot in self._temp_shots:
            try:
                shot.unlink(missing_ok=True)
            except OSError:
                pass
        self._temp_shots.clear()

    def _require_page(self) -> Any:
        if self._page is None:
            raise DesktopBridgeError("PlaywrightWebKitBridge has not been started")
        return self._page

    def eval_js(self, script: str, *, timeout: float | None = None) -> Any:
        page = self._require_page()
        return page.evaluate(script)

    def get_state(self, *, timeout: float | None = None) -> dict[str, Any]:
        page = self._require_page()
        state = page.evaluate("() => window.__SUBCAD_VIEWER__.getState()")
        if not isinstance(state, dict):
            raise DesktopBridgeError(f"Expected dict from getState(), got {state!r}")
        return state

    def action(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        page = self._require_page()
        res = page.evaluate(
            "([act, prm]) => window.__SUBCAD_VIEWER__.dispatch(act, prm)",
            [name, dict(params or {})],
        )
        if isinstance(res, dict):
            if "ok" in res and res.get("ok") is not True:
                raise DesktopBridgeError(
                    str(
                        res.get("error")
                        or f"Viewer action {name!r} returned ok={res.get('ok')!r}"
                    )
                )
            return res
        return {"ok": True, "result": res, "state": self.get_state()}

    def screenshot(
        self,
        out_path: str | Path | None = None,
        *,
        timeout: float | None = None,
    ) -> Path:
        page = self._require_page()
        if out_path is not None:
            target = Path(out_path).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            fd, tmp_name = tempfile.mkstemp(prefix="subcad_webkit_", suffix=".png")
            os.close(fd)
            target = Path(tmp_name)
            self._temp_shots.append(target)
        page.screenshot(path=str(target))
        return target

    capture_screenshot = screenshot

    def wait_until(
        self,
        predicate: Callable[[], _T],
        *,
        timeout: float = 10.0,
        interval: float = 0.05,
        description: str = "condition",
    ) -> _T:
        deadline = time.monotonic() + float(timeout)
        while True:
            result = predicate()
            if result:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DesktopBridgeTimeoutError(
                    f"Timed out after {timeout}s waiting for {description}"
                )
            time.sleep(min(float(interval), remaining))


__all__ = [
    "DesktopBridge",
    "DesktopBridgeError",
    "DesktopBridgeTimeoutError",
    "DesktopProcessExitedError",
    "PlaywrightWebKitBridge",
    "is_playwright_available",
    "resolve_subcad_desktop_bin",
    "resolve_ui_socket_path",
]
