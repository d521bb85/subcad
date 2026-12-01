"""Isolated temporary project factory for subcad E2E tests."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping

DEFAULT_MAIN_PY = '''from build123d import Align, Box
from subcad import part


@part(name="box", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_box():
    return Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
'''


_TOML_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_GIT_LOCAL_ENV_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_GRAFT_FILE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_REPLACE_REF_BASE",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_CONFIG",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_NAMESPACE",
    }
)


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GIT_LOCAL_ENV_VARS}


def _toml_quote(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        else:
            code = ord(ch)
            if code < 0x20 or code == 0x7F:
                out.append(f"\\u{code:04X}")
            else:
                out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_key_segment(name: str) -> str:
    if _TOML_BARE_KEY_RE.match(name):
        return name
    return _toml_quote(name)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _toml_quote(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def generate_cad_toml(
    *,
    project_name: str = "test_proj",
    version: str = "0.1.0",
    entry: str = "main.py",
    printer_name: str = "bambu_p1s",
    bed: tuple[float, float, float] | list[float] = (256.0, 256.0, 256.0),
    nozzle: float = 0.4,
    min_wall: float = 0.8,
    layer_height: float = 0.2,
    default_material: str = "PLA",
    default_config: str = "default",
    default_format: str = "3mf",
    plate_gap: float = 5.0,
    part_spacing: float = 4.0,
    cpu_timeout_secs: int = 30,
    max_memory_mb: int = 2048,
    material_profiles: Mapping[str, Mapping[str, float]] | None = None,
    extra_toml: str = "",
) -> str:
    """Generate a valid cad.toml conforming to PROJECT.md G8/F30."""
    profiles = (
        dict(material_profiles)
        if material_profiles is not None
        else {
            "PLA": {"tight": 0.10, "slip": 0.20, "loose": 0.35, "min_wall": 0.8},
            "PETG": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
            "ABS": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
        }
    )

    lines = [
        "[project]",
        f"name = {_toml_value(project_name)}",
        f"version = {_toml_value(version)}",
        f"entry = {_toml_value(entry)}",
        "",
        "[printer]",
        f"name = {_toml_value(printer_name)}",
        f"bed = {_toml_value([float(x) for x in bed])}",
        f"nozzle = {_toml_value(float(nozzle))}",
        f"min_wall = {_toml_value(float(min_wall))}",
        f"layer_height = {_toml_value(float(layer_height))}",
        "",
        "[material]",
        f"default = {_toml_value(default_material)}",
        "",
    ]

    for mat_name, mat_cfg in profiles.items():
        lines.append(f"[material.profiles.{_toml_key_segment(mat_name)}]")
        for k, v in mat_cfg.items():
            lines.append(f"{_toml_key_segment(k)} = {_toml_value(float(v))}")
        lines.append("")

    lines.extend(
        [
            "[configs]",
            f"default = {_toml_value(default_config)}",
            "",
            "[export]",
            f"default_format = {_toml_value(default_format)}",
            f"plate_gap = {_toml_value(float(plate_gap))}",
            f"part_spacing = {_toml_value(float(part_spacing))}",
            "",
            "[sandbox]",
            f"cpu_timeout_secs = {_toml_value(int(cpu_timeout_secs))}",
            f"max_memory_mb = {_toml_value(int(max_memory_mb))}",
            "",
        ]
    )

    if extra_toml.strip():
        lines.append(extra_toml.strip())
        lines.append("")

    return "\n".join(lines)


class ProjectFactory:
    """Creates isolated temporary subcad projects with canonicalized paths."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        fixtures_dir: Path | str | None = None,
    ) -> None:
        if base_dir is None:
            self._owns_base_dir = True
            self.base_dir = Path(tempfile.mkdtemp(prefix="subcad_e2e_")).resolve()
        else:
            self._owns_base_dir = False
            resolved = Path(base_dir).resolve()
            resolved.mkdir(parents=True, exist_ok=True)
            self.base_dir = resolved

        if fixtures_dir is None:
            self.fixtures_dir = (
                Path(__file__).resolve().parent.parent / "fixtures"
            ).resolve()
        else:
            self.fixtures_dir = Path(fixtures_dir).resolve()

    def _allocate_dir(self, base_name: str) -> Path:
        clean = base_name.strip().replace("\\", "/")
        if not clean or "/" in clean or clean in {".", ".."}:
            raise ValueError(f"Invalid project directory name: {base_name!r}")
        candidate = self.base_dir / clean
        if not candidate.exists():
            return candidate
        idx = 2
        while True:
            cand = self.base_dir / f"{clean}_{idx}"
            if not cand.exists():
                return cand
            idx += 1

    def create_project(
        self,
        name: str = "test_proj",
        cad_toml: str | dict[str, Any] | None = None,
        main_py: str | None = None,
        extra_files: Mapping[str, str | bytes] | None = None,
        init_git: bool = False,
    ) -> Path:
        """Create an isolated subcad project under base_dir and return its resolved Path."""
        proj_dir = self._allocate_dir(name)
        proj_dir.mkdir(parents=True, exist_ok=False)
        proj_resolved = proj_dir.resolve()

        if cad_toml is None:
            toml_text = generate_cad_toml(project_name=name)
        elif isinstance(cad_toml, dict):
            toml_text = generate_cad_toml(**cad_toml)
        elif isinstance(cad_toml, str):
            toml_text = cad_toml
        else:
            raise TypeError(f"cad_toml must be str, dict, or None, got {type(cad_toml).__name__}")

        (proj_resolved / "cad.toml").write_text(toml_text, encoding="utf-8")

        py_text = DEFAULT_MAIN_PY if main_py is None else main_py
        (proj_resolved / "main.py").write_text(py_text, encoding="utf-8")

        if extra_files:
            for rel_path, content in extra_files.items():
                rel = Path(rel_path)
                if rel.is_absolute():
                    raise ValueError(f"extra_files path must be relative: {rel_path!r}")
                target = (proj_resolved / rel).resolve()
                if not target.is_relative_to(proj_resolved):
                    raise ValueError(
                        f"extra_files path escapes project directory: {rel_path!r}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    target.write_bytes(content)
                elif isinstance(content, str):
                    target.write_text(content, encoding="utf-8")
                else:
                    raise TypeError(
                        f"extra_files content must be str or bytes, got {type(content).__name__}"
                    )

        if init_git:
            self.init_git(proj_resolved)

        return proj_resolved

    def init_git(self, project_dir: Path, message: str = "Initial commit") -> Path:
        """Initialize a local git repository with non-interactive identity and no GPG signing."""
        proj = Path(project_dir).resolve()
        git_env = _clean_git_env()
        gitignore = proj / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(
                ".cad/\n__pycache__/\n*.py[cod]\n",
                encoding="utf-8",
            )

        res = subprocess.run(
            ["git", "init", "-b", "main"],
            cwd=str(proj),
            env=git_env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            subprocess.run(
                ["git", "init"],
                cwd=str(proj),
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )

        for key, val in (
            ("user.name", "Subcad E2E"),
            ("user.email", "e2e@subcad.invalid"),
            ("commit.gpgsign", "false"),
        ):
            subprocess.run(
                ["git", "config", "--local", key, val],
                cwd=str(proj),
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )

        self.commit_all(proj, message=message)
        return proj

    def commit_all(self, project_dir: Path, message: str = "Update") -> str:
        """Stage all files and commit, returning the resulting commit SHA."""
        proj = Path(project_dir).resolve()
        git_env = _clean_git_env()
        subprocess.run(
            ["git", "add", "-A"],
            cwd=str(proj),
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", message],
            cwd=str(proj),
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
        )
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(proj),
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
        )
        return sha_proc.stdout.strip()

    def copy_fixture(
        self,
        fixture_name: str,
        dest_name: str | None = None,
        init_git: bool = False,
    ) -> Path:
        """Copy a fixture directory (including nested paths like 'dfm_bad/overhang_gt45') into an isolated temp dir."""
        rel = Path(fixture_name)
        if rel.is_absolute():
            raise ValueError(f"fixture_name must be relative: {fixture_name!r}")
        src = (self.fixtures_dir / rel).resolve()
        if not src.is_relative_to(self.fixtures_dir):
            raise ValueError(f"fixture_name escapes fixtures_dir: {fixture_name!r}")
        if not src.is_dir():
            raise FileNotFoundError(f"Fixture directory does not exist: {src}")

        default_dest = fixture_name.strip("/").replace("\\", "/").replace("/", "__")
        dest_dir = self._allocate_dir(dest_name or default_dest)
        shutil.copytree(
            src,
            dest_dir,
            ignore=shutil.ignore_patterns(".cad", "__pycache__", "*.pyc", "*.pyo", ".venv"),
        )
        resolved_dest = dest_dir.resolve()
        if init_git:
            self.init_git(resolved_dest)
        return resolved_dest

    def cleanup(self) -> None:
        """Remove base_dir if it was created internally via tempfile.mkdtemp."""
        if self._owns_base_dir and self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)
