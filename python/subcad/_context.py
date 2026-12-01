"""Per-build context, configuration normalization, and metadata registries for subcad."""

from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

BUILTIN_MATERIAL_PROFILES: dict[str, dict[str, float]] = {
    "PLA": {"tight": 0.10, "slip": 0.20, "loose": 0.35, "min_wall": 0.8},
    "PETG": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
    "ABS": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
    "TPU": {"tight": 0.10, "slip": 0.25, "loose": 0.45, "min_wall": 1.2},
}

DEFAULT_CAD_TOML: dict[str, Any] = {
    "project": {
        "name": "default",
        "version": "0.1.0",
        "entry": "main.py",
        "description": None,
    },
    "printer": {
        "name": "default",
        "bed": [256.0, 256.0, 256.0],
        "nozzle": 0.4,
        "min_wall": 0.8,
        "layer_height": 0.2,
    },
    "material": {
        "default": "PLA",
        "profiles": copy.deepcopy(BUILTIN_MATERIAL_PROFILES),
    },
    "tolerances": {
        "tight": None,
        "slip": None,
        "loose": None,
    },
    "configs": {
        "default": "default",
        "available": [],
    },
    "export": {
        "default_format": "3mf",
        "plate_gap": 5.0,
        "part_spacing": 4.0,
    },
    "sandbox": {
        "cpu_timeout_secs": 30,
        "max_memory_mb": 2048,
    },
}


def normalize_cad_toml(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a normalized cad.toml dict with all defaults and built-in material profiles."""
    normalized = copy.deepcopy(DEFAULT_CAD_TOML)
    if raw is None:
        return normalized

    for section in ("project", "printer", "tolerances", "configs", "export", "sandbox"):
        sec_val = raw.get(section)
        if isinstance(sec_val, Mapping):
            for key, value in sec_val.items():
                if isinstance(value, list):
                    normalized[section][key] = list(value)
                elif isinstance(value, tuple):
                    normalized[section][key] = list(value)
                else:
                    normalized[section][key] = copy.deepcopy(value)

    mat_val = raw.get("material")
    if isinstance(mat_val, Mapping):
        if "default" in mat_val and mat_val["default"] is not None:
            normalized["material"]["default"] = str(mat_val["default"])
        profiles_val = mat_val.get("profiles")
        if isinstance(profiles_val, Mapping):
            for prof_name, prof_data in profiles_val.items():
                if not isinstance(prof_data, Mapping):
                    continue
                key_name = str(prof_name)
                existing = dict(normalized["material"]["profiles"].get(key_name, {}))
                for pkey, pval in prof_data.items():
                    if pval is not None:
                        existing[str(pkey)] = float(pval)
                existing.setdefault("min_wall", 0.8)
                normalized["material"]["profiles"][key_name] = existing

    cfg_default = normalized["configs"].get("default")
    if cfg_default is None or not str(cfg_default).strip():
        normalized["configs"]["default"] = "default"
    else:
        normalized["configs"]["default"] = str(cfg_default).strip()

    return normalized


@dataclass
class PartMetadata:
    """Metadata attached to a CAD shape produced by @part."""

    name: str
    material: str = "PLA"
    color: str = "#2B6CB0"
    print_orientation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    printable: bool = True
    source_fn: str | None = None
    semantic_tags: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PartDefinition:
    """Registered @part builder definition."""

    name: str
    fn: Callable[..., Any]
    material: str = "PLA"
    color: str = "#2B6CB0"
    print_orientation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    printable: bool = True


@dataclass
class AssemblyDefinition:
    """Registered @assembly builder definition."""

    name: str
    fn: Callable[..., Any]


@dataclass
class ConfigDefinition:
    """Registered @config builder definition."""

    name: str
    description: str
    fn: Callable[..., Any]


@dataclass
class BuildContext:
    """Isolated per-build state for subcad SDK decorators, tagging, and profiles."""

    project_dir: Path | None = None
    cad_toml: dict[str, Any] = field(default_factory=lambda: normalize_cad_toml(None))
    active_config: str = "default"
    part_defs: dict[str, PartDefinition] = field(default_factory=dict)
    assembly_defs: dict[str, AssemblyDefinition] = field(default_factory=dict)
    config_defs: dict[str, ConfigDefinition] = field(default_factory=dict)
    built_parts: list[tuple[Any, PartMetadata]] = field(default_factory=list)
    built_assemblies: list[tuple[Any, AssemblyDefinition]] = field(default_factory=list)
    tag_scopes: list[list[Any]] = field(default_factory=list)
    scoped_owners: dict[int, weakref.ref[Any]] = field(default_factory=dict)
    scoped_sibling_groups: list[list[Any]] = field(default_factory=list)
    history_tags: dict[int, list[Any]] = field(default_factory=dict)
    bp_internal_depth: int = 0
    object_tags: dict[int, list[Any]] = field(default_factory=dict)
    object_refs: dict[int, Any] = field(default_factory=dict)
    partner_tags: list[tuple[Any, list[Any]]] = field(default_factory=list)
    part_metadata_registry: WeakKeyDictionary[Any, PartMetadata] = field(
        default_factory=WeakKeyDictionary
    )

    def push_tag_scope(self) -> None:
        self.tag_scopes.append([])

    def pop_tag_scope(self) -> list[Any]:
        if not self.tag_scopes:
            return []
        popped = self.tag_scopes.pop()
        if not self.tag_scopes:
            self.scoped_owners.clear()
            self.scoped_sibling_groups.clear()
            self.history_tags.clear()
            self.bp_internal_depth = 0
        return popped

    def register_sibling_pair(self, a_wrapped: Any, b_wrapped: Any) -> None:
        if a_wrapped is None or b_wrapped is None or not self.tag_scopes:
            return
        try:
            if a_wrapped is b_wrapped or a_wrapped.IsSame(b_wrapped):
                return
        except Exception:
            return
        for group in self.scoped_sibling_groups:
            in_a = any(self._is_same_wrapped(w, a_wrapped) for w in group)
            in_b = any(self._is_same_wrapped(w, b_wrapped) for w in group)
            if in_a and not in_b:
                group.append(b_wrapped)
                return
            if in_b and not in_a:
                group.append(a_wrapped)
                return
            if in_a and in_b:
                return
        self.scoped_sibling_groups.append([a_wrapped, b_wrapped])

    @staticmethod
    def _is_same_wrapped(a: Any, b: Any) -> bool:
        try:
            return bool(a is b or a.IsSame(b))
        except Exception:
            return False

    def is_tracked_sibling(self, a_wrapped: Any, b_wrapped: Any) -> bool:
        if a_wrapped is None or b_wrapped is None:
            return False
        if self._is_same_wrapped(a_wrapped, b_wrapped):
            return False
        for group in self.scoped_sibling_groups:
            in_a = any(self._is_same_wrapped(w, a_wrapped) for w in group)
            if not in_a:
                continue
            if any(self._is_same_wrapped(w, b_wrapped) for w in group):
                return True
        return False

    def has_active_tag_scope(self) -> bool:
        return bool(self.tag_scopes)

    def set_scoped_owner(self, record_id: int | None, owner: Any | None) -> None:
        if record_id is None or owner is None or not self.tag_scopes:
            return
        try:
            self.scoped_owners[record_id] = weakref.ref(owner)
        except TypeError:
            pass

    def get_scoped_owner(self, record_id: int | None) -> Any | None:
        if record_id is None:
            return None
        ref = self.scoped_owners.get(record_id)
        return ref() if ref is not None else None

    def record_tag(self, tag_record: Any, target_obj: Any | None = None) -> None:
        if self.tag_scopes:
            self.tag_scopes[-1].append(tag_record)
            if target_obj is not None:
                self.set_scoped_owner(getattr(tag_record, "record_id", None), target_obj)
        if target_obj is not None:
            obj_id = id(target_obj)
            bucket = self.object_tags.setdefault(obj_id, [])
            bucket.append(tag_record)
            self.object_refs[obj_id] = target_obj

    def pop_object_tags(self, obj: Any) -> list[Any]:
        obj_id = id(obj)
        self.object_refs.pop(obj_id, None)
        return self.object_tags.pop(obj_id, [])

    def register_partner_tags(self, wrapped: Any, tags: list[Any]) -> None:
        if wrapped is None or not tags:
            return
        for existing_wrapped, existing_tags in self.partner_tags:
            try:
                if wrapped is existing_wrapped or wrapped.IsSame(existing_wrapped):
                    existing_ids = {
                        getattr(et, "record_id", None)
                        for et in existing_tags
                        if getattr(et, "record_id", None) is not None
                    }
                    for t in tags:
                        rid = getattr(t, "record_id", None)
                        if rid is not None:
                            if rid in existing_ids:
                                continue
                            existing_ids.add(rid)
                            existing_tags.append(t)
                        elif t not in existing_tags:
                            existing_tags.append(t)
                    return
            except Exception:
                continue
        deduped: list[Any] = []
        seen_ids: set[int] = set()
        for t in tags:
            rid = getattr(t, "record_id", None)
            if rid is not None:
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                deduped.append(t)
            elif t not in deduped:
                deduped.append(t)
        self.partner_tags.append((wrapped, deduped))

    def update_scoped_tag(self, updated_rec: Any) -> None:
        rid = getattr(updated_rec, "record_id", None)
        if rid is None or not self.tag_scopes:
            return
        for scope in reversed(self.tag_scopes):
            for idx, existing in enumerate(scope):
                if getattr(existing, "record_id", None) == rid:
                    scope[idx] = updated_rec
                    return

    def remove_scoped_tags(self, record_ids: set[int]) -> None:
        if not record_ids or not self.tag_scopes:
            return
        for scope in self.tag_scopes:
            scope[:] = [
                rec
                for rec in scope
                if getattr(rec, "record_id", None) not in record_ids
            ]
        for rid in record_ids:
            self.scoped_owners.pop(rid, None)

    def find_same_tags(self, wrapped: Any) -> list[Any]:
        if wrapped is None:
            return []
        matched: list[Any] = []
        for owner_wrapped, tags in self.partner_tags:
            try:
                if wrapped is owner_wrapped or wrapped.IsSame(owner_wrapped):
                    matched.extend(tags)
            except Exception:
                continue
        return matched

    def find_partner_tags(self, wrapped: Any) -> list[Any]:
        if wrapped is None:
            return []
        same_matched = self.find_same_tags(wrapped)
        if same_matched:
            return same_matched
        partner_matched: list[Any] = []
        for owner_wrapped, tags in self.partner_tags:
            try:
                if wrapped.IsPartner(owner_wrapped):
                    partner_matched.extend(tags)
            except Exception:
                continue
        return partner_matched


_ACTIVE_CONTEXT: ContextVar[BuildContext | None] = ContextVar(
    "_subcad_build_context", default=None
)
_FALLBACK_CONTEXT: BuildContext | None = None


def get_active_context() -> BuildContext:
    """Return the active BuildContext, creating a lazy standalone context if needed."""
    global _FALLBACK_CONTEXT
    ctx = _ACTIVE_CONTEXT.get()
    if ctx is not None:
        return ctx
    if _FALLBACK_CONTEXT is None:
        _FALLBACK_CONTEXT = BuildContext()
    return _FALLBACK_CONTEXT


def set_active_context(ctx: BuildContext) -> Token[BuildContext | None]:
    """Activate *ctx* in the current ContextVar scope and fallback pointer."""
    global _FALLBACK_CONTEXT
    _FALLBACK_CONTEXT = ctx
    return _ACTIVE_CONTEXT.set(ctx)


def reset_context(
    project_dir: str | Path | None = None,
    cad_toml: Mapping[str, Any] | None = None,
    active_config: str | None = None,
) -> BuildContext:
    """Create and activate a fresh BuildContext."""
    norm_toml = normalize_cad_toml(cad_toml)
    raw_cfg = active_config if active_config is not None else norm_toml["configs"].get("default")
    resolved_config = (
        str(raw_cfg).strip()
        if raw_cfg is not None and str(raw_cfg).strip()
        else "default"
    )
    resolved_dir = Path(project_dir).resolve() if project_dir is not None else None
    ctx = BuildContext(
        project_dir=resolved_dir,
        cad_toml=norm_toml,
        active_config=resolved_config,
    )
    set_active_context(ctx)
    return ctx


@contextmanager
def use_context(ctx: BuildContext) -> Iterator[BuildContext]:
    """Temporarily activate *ctx* and restore the previous context on exit."""
    global _FALLBACK_CONTEXT
    prev_fallback = _FALLBACK_CONTEXT
    token = set_active_context(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_CONTEXT.reset(token)
        _FALLBACK_CONTEXT = prev_fallback


def attach_part_metadata(
    obj: Any, meta: PartMetadata, ctx: BuildContext | None = None
) -> None:
    """Attach PartMetadata directly to *obj* and register in the WeakKeyDictionary."""
    try:
        setattr(obj, "_subcad_part_meta", meta)
    except AttributeError:
        pass
    target_ctx = ctx if ctx is not None else get_active_context()
    try:
        target_ctx.part_metadata_registry[obj] = meta
    except TypeError:
        pass


def get_part_metadata(
    obj: Any, ctx: BuildContext | None = None
) -> PartMetadata | None:
    """Retrieve PartMetadata attached to *obj*, if any."""
    direct = getattr(obj, "_subcad_part_meta", None)
    if isinstance(direct, PartMetadata):
        return direct
    target_ctx = ctx if ctx is not None else get_active_context()
    try:
        return target_ctx.part_metadata_registry.get(obj)
    except TypeError:
        return None


def push_tag_scope() -> None:
    get_active_context().push_tag_scope()


def pop_tag_scope() -> list[Any]:
    return get_active_context().pop_tag_scope()


def record_context_tag(tag_record: Any, target_obj: Any | None = None) -> None:
    get_active_context().record_tag(tag_record, target_obj=target_obj)
