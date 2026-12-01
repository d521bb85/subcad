"""Dynamic profile proxies (printer, tol, env) backed by the active BuildContext."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._context import get_active_context


@dataclass(frozen=True)
class ResolvedTolerances:
    """Resolved FDM clearances and min_wall for a specific material profile."""

    material: str
    tight: float
    slip: float
    loose: float
    min_wall: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "tight": self.tight,
            "slip": self.slip,
            "loose": self.loose,
            "min_wall": self.min_wall,
        }


class PrinterProxy:
    """Dynamic read-only proxy for [printer] settings in cad.toml."""

    def _cfg(self) -> dict[str, Any]:
        return get_active_context().cad_toml["printer"]

    @property
    def name(self) -> str:
        return str(self._cfg()["name"])

    @property
    def bed(self) -> tuple[float, float, float]:
        raw = self._cfg()["bed"]
        return (float(raw[0]), float(raw[1]), float(raw[2]))

    @property
    def bed_x(self) -> float:
        return self.bed[0]

    @property
    def bed_y(self) -> float:
        return self.bed[1]

    @property
    def bed_z(self) -> float:
        return self.bed[2]

    @property
    def nozzle(self) -> float:
        return float(self._cfg()["nozzle"])

    @property
    def min_wall(self) -> float:
        return float(self._cfg()["min_wall"])

    @property
    def layer_height(self) -> float:
        return float(self._cfg()["layer_height"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bed": list(self.bed),
            "nozzle": self.nozzle,
            "min_wall": self.min_wall,
            "layer_height": self.layer_height,
        }

    def __repr__(self) -> str:
        return (
            f"PrinterProxy(name={self.name!r}, bed={self.bed!r}, "
            f"nozzle={self.nozzle!r}, min_wall={self.min_wall!r}, "
            f"layer_height={self.layer_height!r})"
        )


class ToleranceProxy:
    """Dynamic read-only proxy for resolved FDM clearances in cad.toml."""

    def _resolve(self, material_override: str | None = None) -> ResolvedTolerances:
        cad = get_active_context().cad_toml
        mat_section = cad["material"]
        mat_name = str(
            material_override if material_override is not None else mat_section["default"]
        )
        profiles = mat_section["profiles"]
        prof = profiles.get(mat_name)
        if prof is None:
            raise KeyError(f"Unknown material profile: {mat_name!r}")

        overrides = cad.get("tolerances") or {}
        tight = (
            float(overrides["tight"])
            if overrides.get("tight") is not None
            else float(prof["tight"])
        )
        slip = (
            float(overrides["slip"])
            if overrides.get("slip") is not None
            else float(prof["slip"])
        )
        loose = (
            float(overrides["loose"])
            if overrides.get("loose") is not None
            else float(prof["loose"])
        )
        min_wall = float(prof.get("min_wall", 0.8))
        return ResolvedTolerances(
            material=mat_name,
            tight=tight,
            slip=slip,
            loose=loose,
            min_wall=min_wall,
        )

    @property
    def material(self) -> str:
        return self._resolve().material

    @property
    def tight(self) -> float:
        return self._resolve().tight

    @property
    def slip(self) -> float:
        return self._resolve().slip

    @property
    def loose(self) -> float:
        return self._resolve().loose

    @property
    def min_wall(self) -> float:
        return self._resolve().min_wall

    @property
    def profiles(self) -> dict[str, dict[str, float]]:
        return copy.deepcopy(get_active_context().cad_toml["material"]["profiles"])

    def for_material(self, material: str) -> ResolvedTolerances:
        return self._resolve(material_override=material)

    def to_dict(self) -> dict[str, Any]:
        return self._resolve().to_dict()

    def __repr__(self) -> str:
        r = self._resolve()
        return (
            f"ToleranceProxy(material={r.material!r}, tight={r.tight!r}, "
            f"slip={r.slip!r}, loose={r.loose!r}, min_wall={r.min_wall!r})"
        )


class ExportProxy:
    """Dynamic read-only proxy for [export] settings in cad.toml."""

    def _cfg(self) -> dict[str, Any]:
        return get_active_context().cad_toml["export"]

    @property
    def default_format(self) -> str:
        return str(self._cfg()["default_format"])

    @property
    def plate_gap(self) -> float:
        return float(self._cfg()["plate_gap"])

    @property
    def part_spacing(self) -> float:
        return float(self._cfg()["part_spacing"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_format": self.default_format,
            "plate_gap": self.plate_gap,
            "part_spacing": self.part_spacing,
        }


class SandboxProxy:
    """Dynamic read-only proxy for [sandbox] settings in cad.toml."""

    def _cfg(self) -> dict[str, Any]:
        return get_active_context().cad_toml["sandbox"]

    @property
    def cpu_timeout_secs(self) -> int:
        return int(self._cfg()["cpu_timeout_secs"])

    @property
    def max_memory_mb(self) -> int:
        return int(self._cfg()["max_memory_mb"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_timeout_secs": self.cpu_timeout_secs,
            "max_memory_mb": self.max_memory_mb,
        }


class EnvProxy:
    """Dynamic read-only proxy exposing build environment & cad.toml settings."""

    @property
    def printer(self) -> PrinterProxy:
        return printer

    @property
    def tol(self) -> ToleranceProxy:
        return tol

    @property
    def project_dir(self) -> Path:
        ctx = get_active_context()
        return ctx.project_dir if ctx.project_dir is not None else Path.cwd()

    @property
    def project_name(self) -> str:
        return str(get_active_context().cad_toml["project"]["name"])

    @property
    def active_config(self) -> str:
        return get_active_context().active_config

    @property
    def config(self) -> str:
        return self.active_config

    @property
    def material(self) -> str:
        return str(get_active_context().cad_toml["material"]["default"])

    @property
    def export(self) -> ExportProxy:
        return ExportProxy()

    @property
    def sandbox(self) -> SandboxProxy:
        return SandboxProxy()

    @property
    def cad_toml(self) -> dict[str, Any]:
        return copy.deepcopy(get_active_context().cad_toml)

    def __repr__(self) -> str:
        return (
            f"EnvProxy(project_name={self.project_name!r}, "
            f"active_config={self.active_config!r}, material={self.material!r})"
        )


printer = PrinterProxy()
tol = ToleranceProxy()
env = EnvProxy()
