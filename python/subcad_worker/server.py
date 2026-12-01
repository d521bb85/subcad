"""Warm JSON-RPC 2.0 worker daemon for subcad.

Supports POSIX Unix domain sockets (--socket), Windows named pipes (--pipe),
auto-detected endpoints (--endpoint), and stdio (--stdio). Keeps a single Python
process warm across consecutive client connections so build123d/OCCT is imported
only once per project worker lifecycle.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import signal
import socket
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JSONRPC_VERSION = "2.0"
MAX_RPC_FRAME_BYTES = 32 * 1024 * 1024  # 32 MiB

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
BUILD_FAILED = -32001

_BUILD123D_VERSION: str | None = None


def _get_build123d_version() -> str:
    """Imports build123d once (warming OCCT) and caches its version string."""
    global _BUILD123D_VERSION
    if _BUILD123D_VERSION is not None:
        return _BUILD123D_VERSION

    require_b3d = os.environ.get("SUBCAD_WORKER_REQUIRE_B3D", "") == "1"
    try:
        import build123d  # type: ignore[import-not-found]

        version = getattr(build123d, "__version__", None)
        if not version:
            try:
                version = importlib.metadata.version("build123d")
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
        _BUILD123D_VERSION = str(version)
    except ImportError:
        if require_b3d:
            raise
        _BUILD123D_VERSION = "unavailable"
    return _BUILD123D_VERSION


@dataclass
class WorkerState:
    project_dir: Path
    idle_timeout: float
    last_activity: float = field(default_factory=time.monotonic)
    shutdown_requested: bool = False
    stop_requested: bool = False

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def idle_expired(self) -> bool:
        if self.idle_timeout <= 0:
            return False
        return (time.monotonic() - self.last_activity) >= self.idle_timeout

    def should_stop(self) -> bool:
        return self.shutdown_requested or self.stop_requested or self.idle_expired()


def _cli_error_data(
    code: str,
    message: str,
    file: str | None = None,
    line: int | None = None,
    traceback_text: str | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "file": file,
        "line": line,
        "traceback": traceback_text,
    }


def _make_error_response(
    req_id: Any,
    rpc_code: int,
    message: str,
    cli_code: str,
    file: str | None = None,
    line: int | None = None,
    traceback_text: str | None = None,
) -> str:
    payload = {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "error": {
            "code": rpc_code,
            "message": message,
            "data": _cli_error_data(
                code=cli_code,
                message=message,
                file=file,
                line=line,
                traceback_text=traceback_text,
            ),
        },
    }
    return json.dumps(payload, separators=(",", ":"))


def _make_result_response(req_id: Any, result: dict[str, Any]) -> str:
    payload = {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "result": result,
    }
    return json.dumps(payload, separators=(",", ":"))


def handle_request(raw_line: str, state: WorkerState) -> str | None:
    """Parses and dispatches one newline-delimited JSON-RPC 2.0 request."""
    try:
        req = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        return _make_error_response(
            None,
            PARSE_ERROR,
            f"Parse error: {exc.msg}",
            "PARSE_ERROR",
        )

    if not isinstance(req, dict):
        return _make_error_response(
            None,
            INVALID_REQUEST,
            "Invalid Request: expected JSON object",
            "INVALID_REQUEST",
        )

    has_id = "id" in req
    req_id = req.get("id")
    if (has_id and req_id is not None and not isinstance(req_id, (int, str))) or isinstance(req_id, bool):
        return _make_error_response(
            None,
            INVALID_REQUEST,
            "Invalid Request: 'id' must be a string, integer, or null",
            "INVALID_REQUEST",
        )

    if req.get("jsonrpc") != JSONRPC_VERSION:
        return _make_error_response(
            req_id if has_id else None,
            INVALID_REQUEST,
            "Invalid Request: 'jsonrpc' must be '2.0'",
            "INVALID_REQUEST",
        )

    method = req.get("method")
    if not isinstance(method, str) or not method:
        return _make_error_response(
            req_id if has_id else None,
            INVALID_REQUEST,
            "Invalid Request: 'method' must be a non-empty string",
            "INVALID_REQUEST",
        )

    params = req.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        if not has_id:
            return None
        return _make_error_response(
            req_id,
            INVALID_PARAMS,
            "Invalid params: expected JSON object or null",
            "INVALID_PARAMS",
        )

    state.touch()

    if method == "ping":
        result = {
            "status": "ok",
            "pid": os.getpid(),
            "python": platform.python_version(),
            "build123d_version": _get_build123d_version(),
        }
        return _make_result_response(req_id, result) if has_id else None

    if method == "shutdown":
        state.shutdown_requested = True
        return _make_result_response(req_id, {"status": "shutting_down"}) if has_id else None

    if method == "build":
        if not has_id:
            return None
        return _handle_build_request(req_id, params, state)

    if not has_id:
        return None
    return _make_error_response(
        req_id,
        METHOD_NOT_FOUND,
        f"Method not found: {method}",
        "METHOD_NOT_FOUND",
    )


def _handle_build_request(req_id: Any, params: dict[str, Any], state: WorkerState) -> str:
    raw_project_dir = params.get("project_dir")
    if raw_project_dir is not None and not isinstance(raw_project_dir, str):
        return _make_error_response(
            req_id,
            INVALID_PARAMS,
            "Invalid params: 'project_dir' must be a string",
            "INVALID_PARAMS",
        )

    config = params.get("config")
    if config is not None and not isinstance(config, str):
        return _make_error_response(
            req_id,
            INVALID_PARAMS,
            "Invalid params: 'config' must be a string or null",
            "INVALID_PARAMS",
        )

    cad_toml = params.get("cad_toml")
    if cad_toml is not None and not isinstance(cad_toml, dict):
        return _make_error_response(
            req_id,
            INVALID_PARAMS,
            "Invalid params: 'cad_toml' must be an object or null",
            "INVALID_PARAMS",
        )

    target_dir = raw_project_dir if raw_project_dir else state.project_dir

    try:
        from .build_engine import BuildFailure, build_project
    except Exception as exc:
        return _make_error_response(
            req_id,
            BUILD_FAILED,
            f"Failed to import build_engine: {exc}",
            "BUILD_ERROR",
            traceback_text=traceback.format_exc(),
        )

    try:
        result = build_project(
            project_dir=target_dir,
            config=config,
            cad_toml=cad_toml,
        )
    except BuildFailure as exc:
        return _make_error_response(
            req_id,
            BUILD_FAILED,
            exc.message,
            exc.code,
            file=exc.file,
            line=exc.line,
            traceback_text=exc.traceback_text,
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        return _make_error_response(
            req_id,
            BUILD_FAILED,
            msg,
            "BUILD_ERROR",
            traceback_text=traceback.format_exc(),
        )

    return _make_result_response(req_id, result)


def _install_signal_handlers(state: WorkerState) -> None:
    def _on_signal(_signum: int, _frame: Any) -> None:
        state.stop_requested = True

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass


def _probe_existing_unix_socket(socket_path: Path) -> bool:
    """Returns True if an active listener is already accepting connections."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(str(socket_path))
        return True
    except (ConnectionRefusedError, FileNotFoundError, OSError):
        return False
    finally:
        probe.close()


def _serve_unix_connection(conn: socket.socket, state: WorkerState) -> None:
    conn.settimeout(0.5)
    buf = bytearray()
    while not state.stop_requested and not state.shutdown_requested:
        try:
            chunk = conn.recv(65536)
        except TimeoutError:
            if state.should_stop():
                break
            continue
        except OSError:
            break

        if not chunk:
            trailing = bytes(buf).strip()
            if trailing:
                _process_frame_bytes(trailing, conn, state)
            break

        buf.extend(chunk)
        if len(buf) > MAX_RPC_FRAME_BYTES and b"\n" not in buf:
            err = _make_error_response(
                None,
                INVALID_REQUEST,
                f"Request frame exceeds {MAX_RPC_FRAME_BYTES} bytes",
                "INVALID_REQUEST",
            )
            try:
                conn.sendall(err.encode("utf-8") + b"\n")
            except OSError:
                pass
            break

        while True:
            nl_idx = buf.find(b"\n")
            if nl_idx == -1:
                break
            line_bytes = bytes(buf[:nl_idx])
            del buf[: nl_idx + 1]
            if line_bytes.endswith(b"\r"):
                line_bytes = line_bytes[:-1]
            if not line_bytes.strip():
                continue
            _process_frame_bytes(line_bytes, conn, state)
            if state.shutdown_requested or state.stop_requested:
                break


def _process_frame_bytes(line_bytes: bytes, conn: socket.socket, state: WorkerState) -> None:
    if len(line_bytes) > MAX_RPC_FRAME_BYTES:
        resp = _make_error_response(
            None,
            INVALID_REQUEST,
            f"Request frame exceeds {MAX_RPC_FRAME_BYTES} bytes",
            "INVALID_REQUEST",
        )
    else:
        try:
            raw_line = line_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            resp = _make_error_response(
                None,
                PARSE_ERROR,
                f"Invalid UTF-8 in request: {exc}",
                "PARSE_ERROR",
            )
        else:
            resp = handle_request(raw_line, state)

    if resp is not None:
        try:
            conn.sendall(resp.encode("utf-8") + b"\n")
        except OSError:
            pass


def serve_unix_socket(socket_path_str: str, state: WorkerState) -> int:
    if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
        print("Unix domain sockets are not supported on this platform; use --pipe.", file=sys.stderr)
        return 2

    socket_path = Path(socket_path_str)
    socket_path.parent.mkdir(parents=True, exist_ok=True)

    if socket_path.exists():
        if _probe_existing_unix_socket(socket_path):
            print(f"Worker socket already active: {socket_path}", file=sys.stderr)
            return 1
        socket_path.unlink(missing_ok=True)

    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server_sock.bind(str(socket_path))
        try:
            os.chmod(socket_path, 0o600)
        except OSError:
            pass
        server_sock.listen(16)
        server_sock.settimeout(0.5)

        while not state.should_stop():
            try:
                conn, _ = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                if state.should_stop():
                    break
                raise

            with conn:
                _serve_unix_connection(conn, state)
    finally:
        try:
            server_sock.close()
        finally:
            socket_path.unlink(missing_ok=True)

    return 0


def serve_named_pipe(pipe_name: str, state: WorkerState) -> int:
    """Serves newline-delimited JSON-RPC 2.0 over a Win32 overlapped named pipe."""
    if os.name != "nt":
        print("--pipe is only supported on Windows; use --socket on POSIX.", file=sys.stderr)
        return 2

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    PIPE_ACCESS_DUPLEX = 0x00000003
    FILE_FLAG_OVERLAPPED = 0x40000000
    PIPE_TYPE_BYTE = 0x00000000
    PIPE_READMODE_BYTE = 0x00000000
    PIPE_WAIT = 0x00000000
    PIPE_UNLIMITED_INSTANCES = 255
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    ERROR_IO_PENDING = 997
    ERROR_PIPE_CONNECTED = 535
    ERROR_BROKEN_PIPE = 109
    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102
    INFINITE = 0xFFFFFFFF

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
    ]
    kernel32.CreateNamedPipeW.restype = wintypes.HANDLE
    kernel32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.ResetEvent.argtypes = [wintypes.HANDLE]
    kernel32.ResetEvent.restype = wintypes.BOOL
    kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED)]
    kernel32.ConnectNamedPipe.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    kernel32.GetOverlappedResult.restype = wintypes.BOOL
    kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED)]
    kernel32.CancelIoEx.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(OVERLAPPED),
    ]
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(OVERLAPPED),
    ]
    kernel32.WriteFile.restype = wintypes.BOOL
    kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
    kernel32.FlushFileBuffers.restype = wintypes.BOOL
    kernel32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
    kernel32.DisconnectNamedPipe.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    def _pipe_write_all(pipe_handle: wintypes.HANDLE, data: bytes, event_handle: wintypes.HANDLE) -> bool:
        view = memoryview(data)
        offset = 0
        while offset < len(data):
            chunk = bytes(view[offset:])
            kernel32.ResetEvent(event_handle)
            ov = OVERLAPPED(hEvent=event_handle)
            written = wintypes.DWORD(0)
            ok = kernel32.WriteFile(pipe_handle, chunk, len(chunk), ctypes.byref(written), ctypes.byref(ov))
            if not ok:
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    return False
                if kernel32.WaitForSingleObject(event_handle, INFINITE) != WAIT_OBJECT_0:
                    kernel32.CancelIoEx(pipe_handle, ctypes.byref(ov))
                    kernel32.GetOverlappedResult(pipe_handle, ctypes.byref(ov), ctypes.byref(written), True)
                    return False
                if not kernel32.GetOverlappedResult(pipe_handle, ctypes.byref(ov), ctypes.byref(written), False):
                    return False
            offset += written.value
        kernel32.FlushFileBuffers(pipe_handle)
        return True

    pipe_handle = kernel32.CreateNamedPipeW(
        pipe_name,
        PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        PIPE_UNLIMITED_INSTANCES,
        65536,
        65536,
        0,
        None,
    )
    if pipe_handle == INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        print(f"CreateNamedPipeW failed for {pipe_name}: winerror={err}", file=sys.stderr)
        return 1

    event_handle = kernel32.CreateEventW(None, True, False, None)
    if not event_handle:
        kernel32.CloseHandle(pipe_handle)
        print("CreateEventW failed", file=sys.stderr)
        return 1

    try:
        while not state.should_stop():
            kernel32.ResetEvent(event_handle)
            ov = OVERLAPPED(hEvent=event_handle)
            connected = kernel32.ConnectNamedPipe(pipe_handle, ctypes.byref(ov))
            if not connected:
                err = ctypes.get_last_error()
                if err == ERROR_PIPE_CONNECTED:
                    pass
                elif err == ERROR_IO_PENDING:
                    while not state.should_stop():
                        wait_rc = kernel32.WaitForSingleObject(event_handle, 500)
                        if wait_rc == WAIT_OBJECT_0:
                            dummy = wintypes.DWORD(0)
                            if not kernel32.GetOverlappedResult(
                                pipe_handle, ctypes.byref(ov), ctypes.byref(dummy), False
                            ):
                                connected = False
                            else:
                                connected = True
                            break
                        if wait_rc != WAIT_TIMEOUT:
                            kernel32.CancelIoEx(pipe_handle, ctypes.byref(ov))
                            dummy = wintypes.DWORD(0)
                            kernel32.GetOverlappedResult(
                                pipe_handle, ctypes.byref(ov), ctypes.byref(dummy), True
                            )
                            connected = False
                            break
                    else:
                        kernel32.CancelIoEx(pipe_handle, ctypes.byref(ov))
                        dummy = wintypes.DWORD(0)
                        kernel32.GetOverlappedResult(
                            pipe_handle, ctypes.byref(ov), ctypes.byref(dummy), True
                        )
                        break
                    if not connected:
                        continue
                else:
                    time.sleep(0.05)
                    continue

            buf = bytearray()
            raw_buf = ctypes.create_string_buffer(65536)
            while not state.stop_requested and not state.shutdown_requested:
                kernel32.ResetEvent(event_handle)
                read_ov = OVERLAPPED(hEvent=event_handle)
                bytes_read = wintypes.DWORD(0)
                ok = kernel32.ReadFile(
                    pipe_handle,
                    raw_buf,
                    65536,
                    ctypes.byref(bytes_read),
                    ctypes.byref(read_ov),
                )
                if not ok:
                    err = ctypes.get_last_error()
                    if err == ERROR_IO_PENDING:
                        while not state.should_stop():
                            wait_rc = kernel32.WaitForSingleObject(event_handle, 500)
                            if wait_rc == WAIT_OBJECT_0:
                                ok = kernel32.GetOverlappedResult(
                                    pipe_handle, ctypes.byref(read_ov), ctypes.byref(bytes_read), False
                                )
                                break
                            if wait_rc != WAIT_TIMEOUT:
                                kernel32.CancelIoEx(pipe_handle, ctypes.byref(read_ov))
                                drained = wintypes.DWORD(0)
                                kernel32.GetOverlappedResult(
                                    pipe_handle, ctypes.byref(read_ov), ctypes.byref(drained), True
                                )
                                ok = False
                                break
                        else:
                            kernel32.CancelIoEx(pipe_handle, ctypes.byref(read_ov))
                            drained = wintypes.DWORD(0)
                            kernel32.GetOverlappedResult(
                                pipe_handle, ctypes.byref(read_ov), ctypes.byref(drained), True
                            )
                            break
                    elif err == ERROR_BROKEN_PIPE:
                        ok = False
                    else:
                        ok = False

                if not ok or bytes_read.value == 0:
                    trailing = bytes(buf).strip()
                    if trailing:
                        try:
                            resp = handle_request(trailing.decode("utf-8"), state)
                        except UnicodeDecodeError as exc:
                            resp = _make_error_response(
                                None, PARSE_ERROR, f"Invalid UTF-8 in request: {exc}", "PARSE_ERROR"
                            )
                        if resp is not None:
                            _pipe_write_all(pipe_handle, resp.encode("utf-8") + b"\n", event_handle)
                    break

                buf.extend(raw_buf.raw[: bytes_read.value])
                if len(buf) > MAX_RPC_FRAME_BYTES and b"\n" not in buf:
                    err_resp = _make_error_response(
                        None,
                        INVALID_REQUEST,
                        f"Request frame exceeds {MAX_RPC_FRAME_BYTES} bytes",
                        "INVALID_REQUEST",
                    )
                    _pipe_write_all(pipe_handle, err_resp.encode("utf-8") + b"\n", event_handle)
                    break

                while True:
                    nl_idx = buf.find(b"\n")
                    if nl_idx == -1:
                        break
                    line_bytes = bytes(buf[:nl_idx])
                    del buf[: nl_idx + 1]
                    if line_bytes.endswith(b"\r"):
                        line_bytes = line_bytes[:-1]
                    if not line_bytes.strip():
                        continue
                    if len(line_bytes) > MAX_RPC_FRAME_BYTES:
                        resp = _make_error_response(
                            None,
                            INVALID_REQUEST,
                            f"Request frame exceeds {MAX_RPC_FRAME_BYTES} bytes",
                            "INVALID_REQUEST",
                        )
                    else:
                        try:
                            resp = handle_request(line_bytes.decode("utf-8"), state)
                        except UnicodeDecodeError as exc:
                            resp = _make_error_response(
                                None, PARSE_ERROR, f"Invalid UTF-8 in request: {exc}", "PARSE_ERROR"
                            )
                    if resp is not None:
                        if not _pipe_write_all(pipe_handle, resp.encode("utf-8") + b"\n", event_handle):
                            break
                    if state.shutdown_requested or state.stop_requested:
                        break

            kernel32.DisconnectNamedPipe(pipe_handle)
    finally:
        kernel32.CloseHandle(event_handle)
        kernel32.CloseHandle(pipe_handle)

    return 0


def serve_stdio(state: WorkerState) -> int:
    stdin_buf = sys.stdin.buffer
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    stdout_buf = os.fdopen(rpc_fd, "wb")
    try:
        while not state.should_stop():
            raw = stdin_buf.readline(MAX_RPC_FRAME_BYTES + 1)
            if not raw:
                break
            oversized = len(raw) > MAX_RPC_FRAME_BYTES and not raw.endswith(b"\n")
            if oversized:
                while True:
                    rest = stdin_buf.readline(65536)
                    if not rest or rest.endswith(b"\n"):
                        break
            line_bytes = raw.rstrip(b"\r\n")
            if not line_bytes.strip():
                continue
            if oversized or len(line_bytes) > MAX_RPC_FRAME_BYTES:
                resp = _make_error_response(
                    None,
                    INVALID_REQUEST,
                    f"Request frame exceeds {MAX_RPC_FRAME_BYTES} bytes",
                    "INVALID_REQUEST",
                )
            else:
                try:
                    raw_line = line_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    resp = _make_error_response(
                        None,
                        PARSE_ERROR,
                        f"Invalid UTF-8 in request: {exc}",
                        "PARSE_ERROR",
                    )
                else:
                    resp = handle_request(raw_line, state)
            if resp is not None:
                stdout_buf.write(resp.encode("utf-8") + b"\n")
                stdout_buf.flush()
    finally:
        stdout_buf.close()
    return 0


def _is_windows_pipe_endpoint(endpoint: str) -> bool:
    lowered = endpoint.lower()
    return lowered.startswith("\\\\.\\pipe\\") or lowered.startswith("//./pipe/")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="subcad warm JSON-RPC 2.0 OCCT worker")
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--socket", help="POSIX Unix domain socket path")
    transport.add_argument("--pipe", help="Windows named pipe path (\\\\.\\pipe\\...)")
    transport.add_argument("--endpoint", help="Auto-detected socket path or Windows named pipe")
    transport.add_argument("--stdio", action="store_true", help="Serve JSON-RPC 2.0 over stdin/stdout")
    parser.add_argument("--project-dir", default=".", help="Canonical project directory")
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=900.0,
        help="Idle timeout in seconds (0 disables idle shutdown; default 900.0)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.idle_timeout < 0:
        parser.error("--idle-timeout must be >= 0")

    project_dir = Path(os.path.realpath(args.project_dir))
    state = WorkerState(project_dir=project_dir, idle_timeout=float(args.idle_timeout))
    _install_signal_handlers(state)

    if args.stdio:
        return serve_stdio(state)
    if args.pipe:
        return serve_named_pipe(args.pipe, state)
    if args.socket:
        return serve_unix_socket(args.socket, state)
    assert args.endpoint is not None
    if _is_windows_pipe_endpoint(args.endpoint):
        return serve_named_pipe(args.endpoint, state)
    return serve_unix_socket(args.endpoint, state)


if __name__ == "__main__":
    raise SystemExit(main())
