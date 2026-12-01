"""subcad Python SDK: code-first FDM CAD built on build123d."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import build123d as b3d

__version__ = "0.1.0"

_SUBCAD_OWN_EXPORTS = {
    "__version__",
    "b3d",
    "part",
    "assembly",
    "config",
    "tag_face",
    "tag_edge",
    "interface",
    "resolve_tags",
    "get_tags",
    "extract_joints",
    "serialize_joint",
    "printer",
    "tol",
    "env",
    "import_step",
    "import_mesh",
    "fdm",
    "hardware",
}

_b3d_reexports: list[str] = []
for _sym in getattr(b3d, "__all__", ()):
    if _sym in _SUBCAD_OWN_EXPORTS:
        continue
    globals()[_sym] = getattr(b3d, _sym)
    _b3d_reexports.append(_sym)

if hasattr(b3d, "Shape") and "Shape" not in globals():
    Shape = b3d.Shape  # type: ignore[misc]
    _b3d_reexports.append("Shape")

# Bind subcad's own exports AFTER build123d so subcad.import_step is never clobbered.
from .decorators import assembly, config, part  # noqa: E402
from .imports import import_mesh, import_step  # noqa: E402
from .joints import extract_joints, serialize_joint  # noqa: E402
from .profiles import env, printer, tol  # noqa: E402
from .tagging import get_tags, interface, resolve_tags, tag_edge, tag_face  # noqa: E402

_LAZY_SUBMODULES = ("fdm", "hardware")


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        spec = importlib.util.find_spec(f"{__name__}.{name}")
        if spec is None:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r} "
                "(FDM/hardware library submodule is not installed)"
            )
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    available_lazy = [
        name
        for name in _LAZY_SUBMODULES
        if importlib.util.find_spec(f"{__name__}.{name}") is not None
    ]
    return sorted(set(globals().keys()) | set(available_lazy))


_core_exports = [
    "__version__",
    "b3d",
    "part",
    "assembly",
    "config",
    "tag_face",
    "tag_edge",
    "interface",
    "resolve_tags",
    "get_tags",
    "extract_joints",
    "serialize_joint",
    "printer",
    "tol",
    "env",
    "import_step",
    "import_mesh",
]
for _lazy in _LAZY_SUBMODULES:
    if importlib.util.find_spec(f"{__name__}.{_lazy}") is not None:
        _core_exports.append(_lazy)

__all__ = _core_exports + _b3d_reexports
