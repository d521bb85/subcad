"""Subprocess wrapper and JSON envelope assertions for the subcad CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_SANDBOX = 3


def resolve_subcad_bin(bin_override: str | Path | None = None) -> Path:
    """Resolve the subcad CLI binary strictly without silent fallbacks on explicit overrides."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    checked: list[str] = []

    def _validate_candidate(raw: str | Path, *, source: str) -> Path:
        raw_str = str(raw)
        candidate = Path(raw_str).expanduser()
        if candidate.parent == Path(".") and os.sep not in raw_str and (
            os.altsep is None or os.altsep not in raw_str
        ):
            found = shutil.which(raw_str)
            if found:
                return Path(found).resolve()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise FileNotFoundError(
            f"subcad binary from {source} is missing or not executable: {raw_str}"
        )

    if bin_override is not None:
        return _validate_candidate(bin_override, source="bin_override")

    env_bin = os.environ.get("SUBCAD_BIN", "").strip()
    if env_bin:
        return _validate_candidate(env_bin, source="SUBCAD_BIN")

    candidates = [
        Path.home() / ".local" / "bin" / f"subcad{exe_suffix}",
        Path.home() / ".cargo" / "bin" / f"subcad{exe_suffix}",
    ]
    for cand in candidates:
        checked.append(str(cand))
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    which_bin = shutil.which("subcad")
    checked.append("PATH(subcad)")
    if which_bin:
        p = Path(which_bin).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p

    raise FileNotFoundError(
        "Could not locate executable `subcad` CLI binary. Checked: "
        + ", ".join(checked)
        + ". Set SUBCAD_BIN or install `subcad` to ~/.local/bin or ~/.cargo/bin."
    )


@dataclass(frozen=True)
class CliResult:
    exit_code: int
    stdout: str
    stderr: str
    json_data: dict[str, Any] | list[Any] | None = None
    command: list[str] = field(default_factory=list)
    duration_secs: float = 0.0


def assert_exit_code(result: CliResult, expected: int | Sequence[int]) -> None:
    """Assert that a CLI invocation exited with one of the expected exit codes."""
    expected_codes = (expected,) if isinstance(expected, int) else tuple(expected)
    if result.exit_code not in expected_codes:
        raise AssertionError(
            f"Expected exit code {expected_codes}, got {result.exit_code} "
            f"for command {result.command!r}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )


def assert_envelope(
    result: CliResult,
    command: str | None = None,
    ok: bool | None = True,
) -> dict[str, Any]:
    """Validate canonical subcad JSON stdout envelope and return the parsed dict."""
    if not isinstance(result.json_data, dict):
        raise AssertionError(
            f"Expected JSON object envelope on stdout, got {type(result.json_data).__name__}\n"
            f"Command: {result.command!r} (exit={result.exit_code})\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )

    env = result.json_data
    required_keys = {"ok", "command", "data", "error"}
    missing = required_keys - set(env.keys())
    if missing:
        raise AssertionError(
            f"JSON envelope missing required keys {sorted(missing)}: {env!r}"
        )

    if not isinstance(env["ok"], bool):
        raise AssertionError(f"Envelope 'ok' must be bool, got {env['ok']!r}")

    if not isinstance(env["command"], str) or not env["command"].strip():
        raise AssertionError(
            f"Envelope 'command' must be a non-empty str, got {env['command']!r}"
        )

    if command is not None and env["command"] != command:
        raise AssertionError(
            f"Envelope 'command' mismatch: expected {command!r}, got {env['command']!r}"
        )

    if ok is not None and env["ok"] is not ok:
        raise AssertionError(
            f"Envelope 'ok' mismatch: expected {ok!r}, got {env['ok']!r}; "
            f"error={env['error']!r}, data={env['data']!r}"
        )

    if env["ok"] is True:
        if env["error"] is not None:
            raise AssertionError(
                f"Successful envelope (ok=True) must have error=None, got {env['error']!r}"
            )
    else:
        err = env["error"]
        if not isinstance(err, dict):
            raise AssertionError(
                f"Failed envelope (ok=False) must have dict 'error', got {err!r}"
            )
        code = err.get("code")
        msg = err.get("message")
        if not isinstance(code, str) or not code.strip():
            raise AssertionError(f"Envelope error.code must be non-empty str, got {err!r}")
        if not isinstance(msg, str) or not msg.strip():
            raise AssertionError(
                f"Envelope error.message must be non-empty str, got {err!r}"
            )
        if "file" in err and err["file"] is not None and not isinstance(err["file"], str):
            raise AssertionError(
                f"Envelope error.file must be str or None, got {err['file']!r}"
            )
        if "line" in err and err["line"] is not None and (
            not isinstance(err["line"], int) or isinstance(err["line"], bool)
        ):
            raise AssertionError(
                f"Envelope error.line must be int or None, got {err['line']!r}"
            )
        if (
            "traceback" in err
            and err["traceback"] is not None
            and not isinstance(err["traceback"], str)
        ):
            raise AssertionError(
                f"Envelope error.traceback must be str or None, got {err['traceback']!r}"
            )

    return env


def _parse_json_stdout(stdout: str) -> dict[str, Any] | list[Any] | None:
    stripped = stdout.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _decode_partial(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


class SubcadCli:
    """Wrapper for invoking the `subcad` CLI binary and checking JSON envelopes."""

    assert_envelope = staticmethod(assert_envelope)
    assert_exit_code = staticmethod(assert_exit_code)

    def __init__(
        self,
        bin_path: str | Path | None = None,
        default_env: Mapping[str, str] | None = None,
        default_timeout: float = 120.0,
    ) -> None:
        self.bin_path = resolve_subcad_bin(bin_path)
        self.default_env = dict(default_env) if default_env else {}
        self.default_timeout = float(default_timeout)

    def run(
        self,
        args: Sequence[str],
        cwd: str | Path | None = None,
        env: Mapping[str, str | None] | None = None,
        timeout: float | None = None,
        expect_exit: int | Sequence[int] | None = None,
    ) -> CliResult:
        cmd = [str(self.bin_path), *(str(a) for a in args)]
        merged_env = os.environ.copy()
        merged_env.update(self.default_env)
        if env:
            for k, v in env.items():
                if v is None:
                    merged_env.pop(k, None)
                else:
                    merged_env[k] = v

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        workdir = str(Path(cwd).resolve()) if cwd is not None else None

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=merged_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            out = _decode_partial(exc.stdout)
            err = _decode_partial(exc.stderr)
            raise TimeoutError(
                f"Command {cmd!r} timed out after {effective_timeout}s\n"
                f"--- partial stdout ---\n{out}\n"
                f"--- partial stderr ---\n{err}"
            ) from exc

        elapsed = time.monotonic() - start
        result = CliResult(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            json_data=_parse_json_stdout(proc.stdout),
            command=cmd,
            duration_secs=elapsed,
        )
        if expect_exit is not None:
            assert_exit_code(result, expect_exit)
        return result
