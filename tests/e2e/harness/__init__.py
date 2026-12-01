"""Shared E2E harness exports (CLI wrapper, project factory, and validators)."""

from __future__ import annotations

from .cli import (
    EXIT_FAIL,
    EXIT_OK,
    EXIT_SANDBOX,
    EXIT_USAGE,
    CliResult,
    SubcadCli,
    assert_envelope,
    assert_exit_code,
    resolve_subcad_bin,
)
from .project_gen import ProjectFactory, generate_cad_toml
from .validators import (
    PngInfo,
    ScmbMeshInfo,
    StepInfo,
    StlInfo,
    ThreeMfInfo,
    ValidationError,
    validate_3mf,
    validate_comments_json,
    validate_png,
    validate_scene_json,
    validate_scmb_mesh,
    validate_step,
    validate_stl,
)

__all__ = [
    "EXIT_OK",
    "EXIT_FAIL",
    "EXIT_USAGE",
    "EXIT_SANDBOX",
    "CliResult",
    "SubcadCli",
    "assert_envelope",
    "assert_exit_code",
    "resolve_subcad_bin",
    "ProjectFactory",
    "generate_cad_toml",
    "ValidationError",
    "ScmbMeshInfo",
    "PngInfo",
    "ThreeMfInfo",
    "StepInfo",
    "StlInfo",
    "validate_scmb_mesh",
    "validate_scene_json",
    "validate_png",
    "validate_3mf",
    "validate_step",
    "validate_stl",
    "validate_comments_json",
]
