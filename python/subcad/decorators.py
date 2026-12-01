"""@part, @assembly, and @config decorators for subcad."""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from ._context import (
    AssemblyDefinition,
    ConfigDefinition,
    PartDefinition,
    PartMetadata,
    attach_part_metadata,
    get_active_context,
)
from .tagging import (
    TagRecord,
    _collect_compound_local_records,
    _is_identity_location,
    _record_dedup_key,
    _safe_location,
    _safe_wrapped,
    _transform_dir,
    _transform_point,
    refresh_scoped_tags,
    resolve_tags,
    scoped_shape_transform_hooks,
)

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")


def _validate_name(raw_name: Any, fallback: str, kind: str) -> str:
    resolved = raw_name if raw_name is not None else fallback
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(f"@{kind} name must be a non-empty string, got {resolved!r}")
    return resolved.strip()


def _validate_color(color: Any) -> str:
    if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
        raise ValueError(
            f"@part color must be #RRGGBB or #RRGGBBAA hex string, got {color!r}"
        )
    return color


def _validate_orientation(orient: Any) -> tuple[float, float, float]:
    if isinstance(orient, (str, bytes)) or not isinstance(orient, Iterable):
        raise ValueError(
            f"@part print_orientation must be a 3-number tuple/list, got {orient!r}"
        )
    vals = list(orient)
    if len(vals) != 3:
        raise ValueError(
            f"@part print_orientation must have exactly 3 elements, got {len(vals)}"
        )
    out: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                f"@part print_orientation elements must be numbers, got {v!r}"
            )
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(
                f"@part print_orientation elements must be finite, got {v!r}"
            )
        out.append(fv)
    return (out[0], out[1], out[2])


def _is_same_shape(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    try:
        return bool(a is b or a.IsSame(b))
    except Exception:
        return False


def _is_partner_shape(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    try:
        return bool(a is b or a.IsSame(b) or a.IsPartner(b))
    except Exception:
        return False


def _merge_tag_records(result: Any, scoped_tags: list[Any], obj_tags: list[Any]) -> list[TagRecord]:
    merged: list[TagRecord] = []
    seen_ids: set[int] = set()
    seen_dedup: set[tuple[Any, ...]] = set()
    active_ctx = get_active_context()
    result_own_tags = list(getattr(result, "_subcad_tags", []) or [])
    compound_child_tags = _collect_compound_local_records(result)
    result_own_ids: set[int] = {
        item.record_id
        for item in (*result_own_tags, *compound_child_tags)
        if isinstance(item, TagRecord)
    }
    result_origin_ids: set[int] = set(result_own_ids)
    for item in (*result_own_tags, *compound_child_tags, *obj_tags):
        if isinstance(item, TagRecord):
            result_origin_ids.add(item.record_id)
            if item.origin_record_id is not None:
                result_origin_ids.add(item.origin_record_id)
    is_boolean_result = bool(getattr(result, "_subcad_from_boolean", False))
    result_wrapped = _safe_wrapped(result)
    result_loc = _safe_location(result)
    result_identity = _is_identity_location(result_loc)

    def _push(items: Iterable[Any], *, promote_from_scope: bool) -> None:
        for item in items:
            if not isinstance(item, TagRecord):
                continue
            if promote_from_scope:
                if item.record_id in seen_ids:
                    continue
                if (
                    item.record_id in result_origin_ids
                    or (
                        item.origin_record_id is not None
                        and item.origin_record_id in result_origin_ids
                    )
                ):
                    continue
            elif item.recorded_in_world and item.record_id in seen_ids:
                continue
            seen_ids.add(item.record_id)
            if promote_from_scope and item.record_id not in result_own_ids and item.recorded_in_world:
                w_center = item.world_center if item.world_center is not None else item.center
                w_normal = item.world_normal if item.world_normal is not None else item.normal
                w_dir = item.world_direction if item.world_direction is not None else item.direction
                if result_identity:
                    l_center, l_normal, l_dir = w_center, w_normal, w_dir
                else:
                    inv = result_loc.inverse()
                    l_center = _transform_point(w_center, inv)
                    l_normal = _transform_dir(w_normal, inv) if w_normal is not None else None
                    l_dir = _transform_dir(w_dir, inv) if w_dir is not None else None
                item = replace(
                    item,
                    center=l_center,
                    normal=l_normal,
                    direction=l_dir,
                    world_center=w_center,
                    world_normal=w_normal,
                    world_direction=w_dir,
                    recorded_in_world=False,
                    owner_wrapped=result_wrapped,
                )
            elif promote_from_scope and item.record_id not in result_own_ids:
                if is_boolean_result:
                    continue
                if (
                    item.owner_wrapped is None
                    or result_wrapped is None
                    or not _is_same_shape(result_wrapped, item.owner_wrapped)
                ):
                    continue
                if (
                    item.world_center is not None
                    and not _is_partner_shape(result_wrapped, item.owner_wrapped)
                ):
                    item = replace(
                        item,
                        center=item.world_center,
                        normal=item.world_normal if item.world_normal is not None else item.normal,
                        direction=item.world_direction if item.world_direction is not None else item.direction,
                        owner_wrapped=result_wrapped,
                    )
            if not item.recorded_in_world:
                dk = _record_dedup_key(item, item.center, item.normal, item.direction)
                if dk in seen_dedup:
                    continue
                seen_dedup.add(dk)
            merged.append(item)

    _push(result_own_tags, promote_from_scope=False)
    _push(compound_child_tags, promote_from_scope=False)
    _push(obj_tags, promote_from_scope=False)
    _push(scoped_tags, promote_from_scope=True)

    if merged:
        try:
            setattr(result, "_subcad_tags", list(merged))
        except AttributeError:
            pass
        if result_wrapped is not None:
            active_ctx.register_partner_tags(result_wrapped, merged)

    return merged


def part(
    name: str | Callable[..., Any] | None = None,
    *,
    material: str = "PLA",
    color: str = "#2B6CB0",
    print_orientation: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
    printable: bool = True,
) -> Any:
    """Decorate a function returning a build123d Part/Solid/Compound with FDM metadata."""
    bare_fn: Callable[..., Any] | None = None
    if callable(name):
        bare_fn = name
        explicit_name: str | None = None
    else:
        explicit_name = name

    valid_color = _validate_color(color)
    valid_orient = _validate_orientation(print_orientation)
    if not isinstance(material, str) or not material.strip():
        raise ValueError(f"@part material must be a non-empty string, got {material!r}")
    valid_material = material.strip()
    valid_printable = bool(printable)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = _validate_name(explicit_name, fn.__name__, "part")
        ctx = get_active_context()

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            active_ctx = get_active_context()
            active_ctx.push_tag_scope()
            try:
                with scoped_shape_transform_hooks():
                    result = fn(*args, **kwargs)
                if result is None:
                    raise ValueError(f"@part {resolved_name!r} returned None")
                if active_ctx.tag_scopes:
                    active_ctx.tag_scopes[-1] = refresh_scoped_tags(
                        active_ctx.tag_scopes[-1], active_ctx
                    )
                obj_tags = active_ctx.pop_object_tags(result)
                scoped_tags = active_ctx.tag_scopes[-1] if active_ctx.tag_scopes else []
                _merge_tag_records(result, scoped_tags, obj_tags)
            finally:
                active_ctx.pop_tag_scope()

            semantic_tags = resolve_tags(result)

            meta = PartMetadata(
                name=resolved_name,
                material=valid_material,
                color=valid_color,
                print_orientation=valid_orient,
                printable=valid_printable,
                source_fn=fn.__name__,
                semantic_tags=semantic_tags,
            )
            attach_part_metadata(result, meta, ctx=active_ctx)

            try:
                if hasattr(result, "label") and not getattr(result, "label", ""):
                    result.label = resolved_name
            except AttributeError:
                pass

            active_ctx.built_parts.append((result, meta))
            return result

        part_def = PartDefinition(
            name=resolved_name,
            fn=_wrapper,
            material=valid_material,
            color=valid_color,
            print_orientation=valid_orient,
            printable=valid_printable,
        )
        ctx.part_defs[resolved_name] = part_def
        _wrapper._subcad_kind = "part"  # type: ignore[attr-defined]
        _wrapper._subcad_part_def = part_def  # type: ignore[attr-defined]
        return _wrapper

    if bare_fn is not None:
        return _decorator(bare_fn)
    return _decorator


def assembly(name: str | Callable[..., Any] | None = None) -> Any:
    """Decorate an assembly builder function returning a Compound or collection of parts."""
    bare_fn: Callable[..., Any] | None = None
    if callable(name):
        bare_fn = name
        explicit_name: str | None = None
    else:
        explicit_name = name

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = _validate_name(explicit_name, fn.__name__, "assembly")
        ctx = get_active_context()

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            active_ctx = get_active_context()
            result = fn(*args, **kwargs)
            if result is None:
                raise ValueError(f"@assembly {resolved_name!r} returned None")
            try:
                if hasattr(result, "label") and not getattr(result, "label", ""):
                    result.label = resolved_name
            except AttributeError:
                pass
            try:
                setattr(result, "_subcad_assembly_name", resolved_name)
            except AttributeError:
                pass
            active_ctx.built_assemblies.append((result, asm_def))
            return result

        asm_def = AssemblyDefinition(name=resolved_name, fn=_wrapper)
        ctx.assembly_defs[resolved_name] = asm_def
        _wrapper._subcad_kind = "assembly"  # type: ignore[attr-defined]
        _wrapper._subcad_assembly_def = asm_def  # type: ignore[attr-defined]
        return _wrapper

    if bare_fn is not None:
        return _decorator(bare_fn)
    return _decorator


def config(
    name: str | Callable[..., Any] | None = None,
    description: str = "",
) -> Any:
    """Decorate a named configuration builder (e.g. 'default', 'open', 'closed')."""
    bare_fn: Callable[..., Any] | None = None
    if callable(name):
        bare_fn = name
        explicit_name: str | None = None
    else:
        explicit_name = name

    desc_str = str(description)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = _validate_name(explicit_name, fn.__name__, "config")
        ctx = get_active_context()

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            if result is None:
                raise ValueError(f"@config {resolved_name!r} returned None")
            try:
                setattr(result, "_subcad_config_name", resolved_name)
            except AttributeError:
                pass
            return result

        cfg_def = ConfigDefinition(name=resolved_name, description=desc_str, fn=_wrapper)
        ctx.config_defs[resolved_name] = cfg_def
        _wrapper._subcad_kind = "config"  # type: ignore[attr-defined]
        _wrapper._subcad_config_def = cfg_def  # type: ignore[attr-defined]
        return _wrapper

    if bare_fn is not None:
        return _decorator(bare_fn)
    return _decorator
