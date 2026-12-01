#!/usr/bin/env python3
"""Unified E2E runner for subcad (Python 3.9-parse-safe bootstrap -> >=3.11 + pytest)."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_E2E_DIR = Path(__file__).resolve().parent
_REEXEC_ENV = "_SUBCAD_E2E_REEXEC"
_NODEID_RE = re.compile(r"^[^\s:]+\.py::.+$")


def _find_uv() -> Optional[str]:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _python_has_pytest_and_311(py_path: str) -> bool:
    try:
        proc = subprocess.run(
            [
                py_path,
                "-c",
                "import sys, pytest; sys.exit(0 if sys.version_info >= (3, 11) else 1)",
            ],
            capture_output=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _maybe_reexec() -> None:
    if os.environ.get(_REEXEC_ENV) == "1":
        return

    venv_dir = _E2E_DIR / ".venv"
    venv_py = (
        venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        if Path(sys.prefix).resolve() != venv_dir.resolve():
            os.environ[_REEXEC_ENV] = "1"
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])

    need_upgrade = sys.version_info < (3, 11) or importlib.util.find_spec("pytest") is None
    if not need_upgrade:
        return

    mise_pattern = str(
        Path.home() / ".local" / "share" / "mise" / "installs" / "python" / "*" / "bin" / "python3"
    )
    for cand in sorted(glob.glob(mise_pattern), reverse=True):
        if os.path.realpath(cand) != os.path.realpath(sys.executable) and _python_has_pytest_and_311(cand):
            os.environ[_REEXEC_ENV] = "1"
            os.execv(cand, [cand, str(Path(__file__).resolve()), *sys.argv[1:]])

    uv_bin = _find_uv()
    if uv_bin:
        os.environ[_REEXEC_ENV] = "1"
        os.execv(
            uv_bin,
            [
                uv_bin,
                "run",
                "--no-project",
                "--python",
                ">=3.11",
                "--with",
                "pytest",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ],
        )


def check_python_and_pytest(
    version_info: Optional[Tuple[int, ...]] = None,
    has_pytest: Optional[bool] = None,
) -> Optional[str]:
    """Return error message if Python <3.11 or pytest is missing, else None."""
    ver = tuple(version_info if version_info is not None else sys.version_info)
    if ver < (3, 11):
        return (
            f"subcad E2E runner requires Python >=3.11 (found {ver[0]}.{ver[1]}.{ver[2]}). "
            f"Create tests/e2e/.venv with Python >=3.11 and pytest, e.g.:\n"
            f"  python3.12 -m venv {_E2E_DIR / '.venv'} && "
            f"{_E2E_DIR / '.venv' / 'bin' / 'pip'} install pytest"
        )
    pytest_ok = (importlib.util.find_spec("pytest") is not None) if has_pytest is None else has_pytest
    if not pytest_ok:
        return (
            "pytest is not installed in the active Python environment. "
            f"Install it into {_E2E_DIR / '.venv'} (pip install pytest)."
        )
    return None


def _emit_error(message: str, *, json_mode: bool, exit_code: int = 2) -> int:
    if json_mode:
        payload = {
            "ok": False,
            "exit_code": exit_code,
            "error": message,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stderr.write(message.rstrip() + "\n")
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e2e.py",
        description="Unified opaque-box E2E test runner for subcad",
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default=None,
        help="Run a specific tier (1..4) or all tiers (default when --self-test is omitted).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        default=False,
        help="Run offline harness self-tests under self_test/.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        default=False,
        help="Collect and list matching test node IDs without executing them.",
    )
    parser.add_argument(
        "--desktop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or skip @pytest.mark.desktop tests (default: --no-desktop).",
    )
    parser.add_argument(
        "--e2e-port",
        type=int,
        default=None,
        help="Explicit TCP port for subcad-desktop --e2e-port.",
    )
    parser.add_argument(
        "--junit",
        type=str,
        default=None,
        help="Write JUnit XML report to the specified path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON summary on stdout.",
    )
    return parser


def _resolve_targets(self_test: bool, tier: Optional[str]) -> Tuple[List[str], Optional[str]]:
    if self_test and tier is not None:
        return [], "Cannot combine --self-test with --tier"

    if self_test:
        st_dir = _E2E_DIR / "self_test"
        if not st_dir.is_dir():
            return [], f"Missing self_test directory: {st_dir}"
        return ["self_test"], None

    effective_tier = tier or "all"
    if effective_tier == "all":
        present = [
            name for name in ("tier1", "tier2", "tier3", "tier4") if (_E2E_DIR / name).is_dir()
        ]
        if not present:
            return [], (
                "No tier1..tier4 directories exist yet under tests/e2e/. "
                "Use --self-test for offline harness verification."
            )
        return present, None

    tname = f"tier{effective_tier}"
    if not (_E2E_DIR / tname).is_dir():
        return [], f"Target tier directory does not exist: {_E2E_DIR / tname}"
    return [tname], None


def _parse_junit_report(junit_path: Path, duration_secs: float) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else root.findall(".//testsuite")

    total = 0
    failed = 0
    errors = 0
    skipped = 0
    tests: List[Dict[str, object]] = []

    for suite in suites:
        for tc in suite.findall("testcase"):
            total += 1
            cls = tc.attrib.get("classname", "")
            name = tc.attrib.get("name", "")
            nodeid = f"{cls}::{name}" if cls else name
            tc_time = float(tc.attrib.get("time", "0") or 0.0)
            failure_el = tc.find("failure")
            error_el = tc.find("error")
            skip_el = tc.find("skipped")
            if failure_el is not None:
                failed += 1
                status = "failed"
                detail = failure_el.attrib.get("message") or (failure_el.text or "").strip()
            elif error_el is not None:
                errors += 1
                status = "error"
                detail = error_el.attrib.get("message") or (error_el.text or "").strip()
            elif skip_el is not None:
                skipped += 1
                status = "skipped"
                detail = skip_el.attrib.get("message") or ""
            else:
                status = "passed"
                detail = ""
            tests.append(
                {
                    "nodeid": nodeid,
                    "status": status,
                    "duration_secs": tc_time,
                    "message": detail,
                }
            )

    passed = max(0, total - failed - errors - skipped)
    summary = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "duration_secs": round(duration_secs, 4),
    }
    return summary, tests


def _extract_nodeids(stdout: str) -> List[str]:
    nodeids: List[str] = []
    for ln in stdout.splitlines():
        stripped = ln.strip()
        if not stripped:
            continue
        if stripped.startswith("="):
            break
        if _NODEID_RE.match(stripped):
            nodeids.append(stripped)
    return nodeids


def main(argv: Optional[Sequence[str]] = None) -> int:
    _maybe_reexec()

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    json_hint = "--json" in raw_argv

    env_err = check_python_and_pytest()
    if env_err is not None:
        return _emit_error(env_err, json_mode=json_hint, exit_code=2)

    parser = _build_parser()
    args, extra_pytest = parser.parse_known_args(raw_argv)

    targets, target_err = _resolve_targets(args.self_test, args.tier)
    if target_err is not None:
        return _emit_error(target_err, json_mode=args.json, exit_code=2)

    pytest_args: List[str] = ["-c", str(_E2E_DIR / "pyproject.toml"), *targets]
    if args.desktop:
        pytest_args.append("--desktop")
    else:
        pytest_args.append("--no-desktop")
    if args.e2e_port is not None:
        pytest_args.extend(["--e2e-port", str(args.e2e_port)])
    pytest_args.extend(extra_pytest)

    if args.list:
        cmd = [sys.executable, "-m", "pytest", *pytest_args, "--collect-only", "-q"]
        proc = subprocess.run(
            cmd,
            cwd=str(_E2E_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        nodeids = _extract_nodeids(proc.stdout)
        exit_code = 0 if proc.returncode == 0 and len(nodeids) > 0 else (1 if proc.returncode == 1 else 2)
        if args.json:
            payload = {
                "ok": exit_code == 0,
                "mode": "list",
                "count": len(nodeids),
                "tests": nodeids,
                "output": (proc.stdout + "\n" + proc.stderr).strip(),
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        else:
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
        return exit_code

    temp_junit: Optional[Path] = None
    junit_path: Optional[Path] = None
    if args.junit:
        junit_path = Path(args.junit).expanduser().resolve()
        junit_path.parent.mkdir(parents=True, exist_ok=True)
    elif args.json:
        fd, tmp_name = tempfile.mkstemp(prefix="subcad_e2e_junit_", suffix=".xml")
        os.close(fd)
        temp_junit = Path(tmp_name)
        junit_path = temp_junit

    if junit_path is not None:
        pytest_args.append(f"--junitxml={junit_path}")

    cmd = [sys.executable, "-m", "pytest", *pytest_args]
    t0 = time.monotonic()
    try:
        if args.json:
            proc = subprocess.run(
                cmd,
                cwd=str(_E2E_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            elapsed = time.monotonic() - t0
            if proc.returncode == 0:
                exit_code = 0
            elif proc.returncode == 1:
                exit_code = 1
            else:
                exit_code = 2

            summary: Dict[str, object] = {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "duration_secs": round(elapsed, 4),
            }
            tests: List[Dict[str, object]] = []
            if junit_path is not None and junit_path.is_file() and junit_path.stat().st_size > 0:
                summary, tests = _parse_junit_report(junit_path, elapsed)
            if summary["total"] == 0 and exit_code == 0:
                exit_code = 2

            payload = {
                "ok": exit_code == 0,
                "exit_code": exit_code,
                "summary": summary,
                "tests": tests,
                "output": (proc.stdout + "\n" + proc.stderr).strip(),
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return exit_code
        else:
            proc = subprocess.run(cmd, cwd=str(_E2E_DIR))
            if proc.returncode == 0:
                return 0
            if proc.returncode == 1:
                return 1
            return 2
    finally:
        if temp_junit is not None and temp_junit.exists():
            temp_junit.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
