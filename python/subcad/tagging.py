"""Semantic face, edge, and interface tagging with TNP-resilient geometric fingerprints."""

from __future__ import annotations

import itertools
import math
import sys
import threading
import weakref
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import build123d as b3d
import build123d.operations_generic as _b3d_ops_generic
import build123d.operations_part as _b3d_ops_part
import build123d.operations_sketch as _b3d_ops_sketch
from build123d.topology import one_d as _b3d_one_d
from build123d.topology import three_d as _b3d_three_d
from build123d.topology import two_d as _b3d_two_d
from OCP.BRep import BRep_Tool
from OCP.gp import gp_Dir, gp_Pnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer

from ._context import get_active_context

_TAG_RECORD_COUNTER = itertools.count(1)


def _next_record_id() -> int:
    return next(_TAG_RECORD_COUNTER)


@dataclass
class TagRecord:
    """Captured geometric fingerprint and optional OCCT shape reference."""

    kind: Literal["face", "edge", "interface"]
    name: str
    center: tuple[float, float, float]
    normal: tuple[float, float, float] | None = None
    direction: tuple[float, float, float] | None = None
    area: float | None = None
    length: float | None = None
    geom_type: str | None = None
    source_shape: Any | None = None
    recorded_in_world: bool = False
    world_center: tuple[float, float, float] | None = None
    world_normal: tuple[float, float, float] | None = None
    world_direction: tuple[float, float, float] | None = None
    owner_wrapped: Any | None = None
    record_id: int = field(default_factory=_next_record_id)
    origin_record_id: int | None = None
    from_algebra_owner: bool = False


def _vec3(val: Any) -> tuple[float, float, float]:
    if hasattr(val, "X") and hasattr(val, "Y") and hasattr(val, "Z"):
        return (float(val.X), float(val.Y), float(val.Z))
    return (float(val[0]), float(val[1]), float(val[2]))


def _unit_vec3(v: tuple[float, float, float], fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if not math.isfinite(mag) or mag <= 1e-12:
        return fallback
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _transform_point(
    pt: tuple[float, float, float], loc: b3d.Location
) -> tuple[float, float, float]:
    tr = loc.wrapped.Transformation()
    p = gp_Pnt(pt[0], pt[1], pt[2]).Transformed(tr)
    return (float(p.X()), float(p.Y()), float(p.Z()))


def _transform_dir(
    d: tuple[float, float, float], loc: b3d.Location
) -> tuple[float, float, float]:
    tr = loc.wrapped.Transformation()
    gd = gp_Dir(d[0], d[1], d[2]).Transformed(tr)
    return _unit_vec3((float(gd.X()), float(gd.Y()), float(gd.Z())), d)


def _has_surface(face: b3d.Face) -> bool:
    try:
        wrapped = _safe_wrapped(face)
        if wrapped is None:
            return False
        return BRep_Tool.Surface_s(wrapped) is not None
    except Exception:
        return False


def _safe_face_normal(face: b3d.Face) -> tuple[float, float, float]:
    if not _has_surface(face):
        return (0.0, 0.0, 1.0)
    try:
        return _unit_vec3(_vec3(face.normal_at()), (0.0, 0.0, 1.0))
    except Exception:
        return (0.0, 0.0, 1.0)


def _safe_face_center(face: b3d.Face) -> tuple[float, float, float]:
    if not _has_surface(face):
        try:
            return _vec3(face.center(b3d.CenterOf.BOUNDING_BOX))
        except Exception:
            try:
                return _vec3(face.bounding_box().center())
            except Exception:
                return (0.0, 0.0, 0.0)
    try:
        return _vec3(face.center())
    except Exception:
        try:
            return _vec3(face.center(b3d.CenterOf.BOUNDING_BOX))
        except Exception:
            return (0.0, 0.0, 0.0)


def _safe_face_area(face: b3d.Face) -> float:
    try:
        return float(face.area)
    except Exception:
        return 0.0


def _safe_face_geom_type(face: b3d.Face) -> str | None:
    if not _has_surface(face):
        return "POLY_TRIANGULATION"
    try:
        gt = face.geom_type
        return str(gt.name if hasattr(gt, "name") else gt)
    except Exception:
        return None


def _safe_edge_direction(edge: b3d.Edge) -> tuple[float, float, float]:
    try:
        return _unit_vec3(_vec3(edge.tangent_at(0.5)), (1.0, 0.0, 0.0))
    except Exception:
        return (1.0, 0.0, 0.0)


def _safe_geom_type(shape: Any) -> str | None:
    if isinstance(shape, b3d.Face):
        return _safe_face_geom_type(shape)
    try:
        gt = shape.geom_type
        return str(gt.name if hasattr(gt, "name") else gt)
    except Exception:
        return None


def _validate_tag_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Tag name must be a non-empty string, got {name!r}")
    return name.strip()


def _safe_wrapped(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "_wrapped"):
        return getattr(obj, "_wrapped", None)
    try:
        return getattr(obj, "wrapped", None)
    except Exception:
        return None


def _safe_location(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "_wrapped") and getattr(obj, "_wrapped", None) is None:
        return None
    try:
        return getattr(obj, "location", None)
    except Exception:
        return None


def _is_identity_location(loc: Any) -> bool:
    if loc is None:
        return True
    try:
        return bool(loc == b3d.Location())
    except Exception:
        return False


def _append_unique_record(bucket: list[TagRecord], rec: TagRecord) -> None:
    for existing in bucket:
        if existing is rec or existing.record_id == rec.record_id:
            return
    bucket.append(rec)


def _quantize_vec3(
    v: tuple[float, float, float] | None, decimals: int = 6
) -> tuple[float, float, float] | None:
    if v is None:
        return None
    q0 = round(float(v[0]), decimals)
    q1 = round(float(v[1]), decimals)
    q2 = round(float(v[2]), decimals)
    return (
        0.0 if q0 == 0.0 else q0,
        0.0 if q1 == 0.0 else q1,
        0.0 if q2 == 0.0 else q2,
    )


def _record_dedup_key(
    rec: TagRecord,
    w_c: tuple[float, float, float] | None = None,
    w_n: tuple[float, float, float] | None = None,
    w_d: tuple[float, float, float] | None = None,
) -> tuple[Any, ...]:
    origin_key = rec.origin_record_id if rec.origin_record_id is not None else rec.record_id
    c = w_c if w_c is not None else (rec.world_center if rec.world_center is not None else rec.center)
    n = w_n if w_n is not None else (rec.world_normal if rec.world_normal is not None else rec.normal)
    d = w_d if w_d is not None else (rec.world_direction if rec.world_direction is not None else rec.direction)
    return (
        origin_key,
        _quantize_vec3(c),
        _quantize_vec3(n),
        _quantize_vec3(d),
    )


def _sync_tags_to_shape(target_part: Any, tags: list[TagRecord]) -> None:
    if target_part is None or not tags:
        return
    try:
        existing = getattr(target_part, "_subcad_tags", None)
        if existing is None:
            existing = []
            setattr(target_part, "_subcad_tags", existing)
        for rec in tags:
            _append_unique_record(existing, rec)
        wrapped = _safe_wrapped(target_part)
        if wrapped is not None:
            get_active_context().register_partner_tags(wrapped, existing)
    except AttributeError:
        pass


def _build_synced_tags(
    tags: list[TagRecord],
    placed_loc: Any,
    placed_wrapped: Any,
) -> list[TagRecord]:
    if not _is_identity_location(placed_loc):
        return [
            replace(
                rec,
                world_center=_transform_point(rec.center, placed_loc),
                world_normal=(
                    _transform_dir(rec.normal, placed_loc)
                    if rec.normal is not None
                    else None
                ),
                world_direction=(
                    _transform_dir(rec.direction, placed_loc)
                    if rec.direction is not None
                    else None
                ),
                owner_wrapped=placed_wrapped,
            )
            for rec in tags
        ]
    return [
        replace(rec, owner_wrapped=placed_wrapped)
        if placed_wrapped is not None
        else rec
        for rec in tags
    ]


def _get_build_placement_locs() -> list[b3d.Location]:
    try:
        from build123d.build_common import _get_build_scope

        scope = _get_build_scope()
        if scope is None:
            return []
        return [
            pub * out
            for pub in scope.publication_locations
            for out in scope.output_placements
        ]
    except Exception:
        return []


def _build_multi_location_tags(
    tags: list[TagRecord],
    placement_locs: list[b3d.Location],
    placed_wrapped: Any,
    rid_map: dict[tuple[int, int], int] | None = None,
) -> list[TagRecord]:
    replicated: list[TagRecord] = []
    for loc_idx, loc in enumerate(placement_locs):
        non_id = not _is_identity_location(loc)
        for rec in tags:
            c = _transform_point(rec.center, loc) if non_id else rec.center
            n = (
                (_transform_dir(rec.normal, loc) if non_id else rec.normal)
                if rec.normal is not None
                else None
            )
            d = (
                (_transform_dir(rec.direction, loc) if non_id else rec.direction)
                if rec.direction is not None
                else None
            )
            if rid_map is not None:
                key = (rec.record_id, loc_idx)
                new_rid = rid_map.get(key)
                if new_rid is None:
                    new_rid = _next_record_id()
                    rid_map[key] = new_rid
            else:
                new_rid = _next_record_id()
            replicated.append(
                replace(
                    rec,
                    center=c,
                    normal=n,
                    direction=d,
                    world_center=c,
                    world_normal=n,
                    world_direction=d,
                    owner_wrapped=placed_wrapped,
                    record_id=new_rid,
                    origin_record_id=(
                        rec.origin_record_id
                        if rec.origin_record_id is not None
                        else rec.record_id
                    ),
                )
            )
    return replicated


def _hook_buildpart_exit(bp: b3d.BuildPart) -> None:
    if getattr(bp, "_subcad_exit_hooked", False):
        return
    orig_exit = bp._exit_extras
    orig_output_obj = bp._output_obj

    def _get_multi_rid_map() -> dict[tuple[int, int], int]:
        rid_map = getattr(bp, "_subcad_multi_rid_map", None)
        if rid_map is None:
            rid_map = {}
            try:
                setattr(bp, "_subcad_multi_rid_map", rid_map)
            except AttributeError:
                pass
        return rid_map

    def _sync_placed_shape(
        placed: Any,
        tags: list[TagRecord],
        *,
        update_scope: bool,
    ) -> list[TagRecord]:
        placed_loc = _safe_location(placed)
        placed_wrapped = _safe_wrapped(placed)
        ctx = get_active_context()
        replicated_attr = getattr(bp, "_subcad_replicated_tags", None)
        if replicated_attr is not None:
            synced_tags = [
                replace(rec, owner_wrapped=placed_wrapped)
                if placed_wrapped is not None
                else rec
                for rec in replicated_attr
            ]
        else:
            placement_locs = _get_build_placement_locs()
            if len(placement_locs) > 1 and _is_identity_location(placed_loc):
                synced_tags = _build_multi_location_tags(
                    tags, placement_locs, placed_wrapped, rid_map=_get_multi_rid_map()
                )
            else:
                synced_tags = _build_synced_tags(tags, placed_loc, placed_wrapped)
        if update_scope:
            for s_rec in synced_tags:
                ctx.update_scoped_tag(s_rec)
                ctx.set_scoped_owner(s_rec.record_id, placed)
        _sync_tags_to_shape(placed, synced_tags)
        try:
            setattr(placed, "_subcad_tags_synced", True)
        except AttributeError:
            pass
        return synced_tags

    def _wrapped_exit_extras() -> None:
        orig_exit()
        tags: list[TagRecord] = list(getattr(bp, "_subcad_tags", []))
        if not tags:
            return
        part_local = getattr(bp, "part_local", None)
        _sync_tags_to_shape(part_local, tags)

        placed = orig_output_obj()
        if placed is None:
            return
        placed_loc = _safe_location(placed)
        placed_wrapped = _safe_wrapped(placed)
        placement_locs = _get_build_placement_locs()
        bp_mode = getattr(bp, "mode", b3d.Mode.ADD)
        is_excluded_mode = bp_mode in (
            b3d.Mode.PRIVATE,
            b3d.Mode.SUBTRACT,
            b3d.Mode.INTERSECT,
        )
        parent = getattr(bp, "builder_parent", None)
        ctx = get_active_context()

        if len(placement_locs) > 1:
            synced_tags = _build_multi_location_tags(
                tags, placement_locs, placed_wrapped, rid_map=_get_multi_rid_map()
            )
            try:
                setattr(bp, "_subcad_replicated_tags", list(synced_tags))
            except AttributeError:
                pass
            ctx.remove_scoped_tags({rec.record_id for rec in tags})
            if not is_excluded_mode and ctx.has_active_tag_scope():
                for s_rec in synced_tags:
                    ctx.tag_scopes[-1].append(s_rec)
                    ctx.set_scoped_owner(s_rec.record_id, placed)
            _sync_tags_to_shape(placed, synced_tags)
            try:
                setattr(placed, "_subcad_tags_synced", True)
            except AttributeError:
                pass
        else:
            synced_tags = _sync_placed_shape(placed, tags, update_scope=True)

        for early in getattr(bp, "_subcad_early_outputs", []) or []:
            if early is not None and early is not placed:
                early_wrapped = _safe_wrapped(early)
                early_tags = (
                    [replace(s_rec, owner_wrapped=early_wrapped) for s_rec in synced_tags]
                    if early_wrapped is not None
                    else synced_tags
                )
                _sync_tags_to_shape(early, early_tags)
                try:
                    setattr(early, "_subcad_tags_synced", True)
                except AttributeError:
                    pass

        if is_excluded_mode:
            ctx.remove_scoped_tags({rec.record_id for rec in tags})
            ctx.remove_scoped_tags({rec.record_id for rec in synced_tags})
        elif isinstance(parent, b3d.BuildPart):
            parent_tags = getattr(parent, "_subcad_tags", None)
            if parent_tags is None:
                parent_tags = []
                setattr(parent, "_subcad_tags", parent_tags)
            if len(placement_locs) > 1:
                for s_rec in synced_tags:
                    _append_unique_record(
                        parent_tags, replace(s_rec, owner_wrapped=None)
                    )
            else:
                non_id = not _is_identity_location(placed_loc)
                for rec in tags:
                    if non_id:
                        c = _transform_point(rec.center, placed_loc)
                        n = (
                            _transform_dir(rec.normal, placed_loc)
                            if rec.normal is not None
                            else None
                        )
                        d = (
                            _transform_dir(rec.direction, placed_loc)
                            if rec.direction is not None
                            else None
                        )
                        parent_rec = replace(
                            rec,
                            center=c,
                            normal=n,
                            direction=d,
                            world_center=c,
                            world_normal=n,
                            world_direction=d,
                            owner_wrapped=None,
                        )
                    else:
                        parent_rec = replace(rec, owner_wrapped=None)
                    _append_unique_record(parent_tags, parent_rec)
            _hook_buildpart_exit(parent)
            try:
                setattr(bp, "_subcad_propagated_to_parent", True)
            except AttributeError:
                pass

    def _wrapped_output_obj() -> Any:
        placed = orig_output_obj()
        if placed is None:
            return None
        if getattr(bp, "_placed_obj", None) is None:
            early_list = getattr(bp, "_subcad_early_outputs", None)
            if early_list is None:
                early_list = []
                try:
                    setattr(bp, "_subcad_early_outputs", early_list)
                except AttributeError:
                    early_list = None
            if early_list is not None and all(e is not placed for e in early_list):
                early_list.append(placed)
        tags: list[TagRecord] = list(getattr(bp, "_subcad_tags", []))
        replicated = getattr(bp, "_subcad_replicated_tags", None)
        if (tags or replicated) and not getattr(placed, "_subcad_tags_synced", False):
            bp_mode = getattr(bp, "mode", b3d.Mode.ADD)
            is_excluded = bp_mode in (
                b3d.Mode.PRIVATE,
                b3d.Mode.SUBTRACT,
                b3d.Mode.INTERSECT,
            )
            update_scope = (
                not is_excluded
                and not getattr(bp, "_subcad_propagated_to_parent", False)
            )
            _sync_placed_shape(placed, tags, update_scope=update_scope)
        return placed

    bp._exit_extras = _wrapped_exit_extras  # type: ignore[method-assign]
    bp._output_obj = _wrapped_output_obj  # type: ignore[method-assign]
    bp._subcad_exit_hooked = True


_SHAPE_HOOK_LOCK = threading.RLock()
_SHAPE_HOOK_DEPTH = 0
_SAVED_HOOK_ENTRIES: list[tuple[Any, str, Any]] = []


def _compose_locations(parent_loc: Any, child_loc: Any) -> Any:
    if _is_identity_location(parent_loc):
        return child_loc
    if _is_identity_location(child_loc):
        return parent_loc
    return parent_loc * child_loc


def _collect_compound_local_records(comp: Any) -> list[TagRecord]:
    """Gather child TagRecords rebased into *comp*'s local coordinate frame."""
    if not isinstance(comp, b3d.Compound) or not getattr(comp, "children", None):
        return []
    ctx = get_active_context()
    comp_wrapped = _safe_wrapped(comp)
    comp_loc = _safe_location(comp)
    out: list[TagRecord] = []
    seen_dedup: set[tuple[Any, ...]] = set()

    def _walk(node: Any, local_cum_loc: Any, world_cum_loc: Any) -> None:
        for child in getattr(node, "children", None) or ():
            c_loc = _safe_location(child)
            child_local_loc = _compose_locations(local_cum_loc, c_loc)
            child_world_loc = _compose_locations(world_cum_loc, c_loc)
            local_non_id = not _is_identity_location(child_local_loc)
            world_non_id = not _is_identity_location(child_world_loc)
            child_tags = getattr(child, "_subcad_tags", None)
            if not child_tags:
                child_wrapped = _safe_wrapped(child)
                if child_wrapped is not None:
                    child_tags = ctx.find_same_tags(child_wrapped)
            for rec in child_tags or ():
                if not isinstance(rec, TagRecord) or rec.recorded_in_world:
                    continue
                l_c = _transform_point(rec.center, child_local_loc) if local_non_id else rec.center
                l_n = (
                    (_transform_dir(rec.normal, child_local_loc) if local_non_id else rec.normal)
                    if rec.normal is not None
                    else None
                )
                l_d = (
                    (_transform_dir(rec.direction, child_local_loc) if local_non_id else rec.direction)
                    if rec.direction is not None
                    else None
                )
                dk = _record_dedup_key(rec, l_c, l_n, l_d)
                if dk in seen_dedup:
                    continue
                seen_dedup.add(dk)
                w_c = _transform_point(rec.center, child_world_loc) if world_non_id else rec.center
                w_n = (
                    (_transform_dir(rec.normal, child_world_loc) if world_non_id else rec.normal)
                    if rec.normal is not None
                    else None
                )
                w_d = (
                    (_transform_dir(rec.direction, child_world_loc) if world_non_id else rec.direction)
                    if rec.direction is not None
                    else None
                )
                out.append(
                    replace(
                        rec,
                        center=l_c,
                        normal=l_n,
                        direction=l_d,
                        world_center=w_c,
                        world_normal=w_n,
                        world_direction=w_d,
                        owner_wrapped=comp_wrapped,
                    )
                )
            _walk(child, child_local_loc, child_world_loc)

    _walk(comp, b3d.Location(), comp_loc)
    return out


def _update_compound_children_scoped_tags(
    top_shape: Any,
    node: Any,
    local_cumulative_loc: Any,
    world_cumulative_loc: Any,
    ctx: Any,
    *,
    is_copy: bool,
    rid_map: dict[int, int],
    top_updated_tags: list[Any],
    source_node: Any = None,
) -> None:
    children = getattr(node, "children", None) or ()
    source_children = getattr(source_node, "children", None) or () if source_node is not None else ()
    top_wrapped = _safe_wrapped(top_shape)
    existing_top_ids = {
        rec.record_id for rec in top_updated_tags if isinstance(rec, TagRecord)
    }
    existing_top_dedup = {
        _record_dedup_key(rec, rec.center, rec.normal, rec.direction)
        for rec in top_updated_tags
        if isinstance(rec, TagRecord) and not rec.recorded_in_world
    }

    for idx, child in enumerate(children):
        c_loc = _safe_location(child)
        child_local_loc = _compose_locations(local_cumulative_loc, c_loc)
        child_world_loc = _compose_locations(world_cumulative_loc, c_loc)
        child_wrapped = _safe_wrapped(child)
        source_child = source_children[idx] if idx < len(source_children) else None
        child_tags = getattr(child, "_subcad_tags", None)
        if not child_tags and child_wrapped is not None:
            child_tags = ctx.find_same_tags(child_wrapped)
        if not child_tags and source_child is not None:
            child_tags = getattr(source_child, "_subcad_tags", None)
            if not child_tags:
                sc_wrapped = _safe_wrapped(source_child)
                if sc_wrapped is not None:
                    child_tags = ctx.find_same_tags(sc_wrapped)
        if child_tags:
            local_non_id = not _is_identity_location(child_local_loc)
            world_non_id = not _is_identity_location(child_world_loc)
            new_child_tags: list[Any] = []
            for rec in child_tags:
                if not isinstance(rec, TagRecord):
                    new_child_tags.append(rec)
                    continue
                if rec.recorded_in_world:
                    new_child_tags.append(rec)
                    continue
                old_rid = rec.record_id
                already_on_top = old_rid in rid_map or old_rid in existing_top_ids
                if is_copy:
                    new_rid = rid_map.get(old_rid)
                    if new_rid is None:
                        new_rid = _next_record_id()
                        rid_map[old_rid] = new_rid
                    origin_rid = (
                        rec.origin_record_id
                        if rec.origin_record_id is not None
                        else old_rid
                    )
                else:
                    new_rid = old_rid
                    origin_rid = rec.origin_record_id

                w_c = (
                    _transform_point(rec.center, child_world_loc)
                    if world_non_id
                    else rec.center
                )
                w_n = (
                    (
                        _transform_dir(rec.normal, child_world_loc)
                        if world_non_id
                        else rec.normal
                    )
                    if rec.normal is not None
                    else None
                )
                w_d = (
                    (
                        _transform_dir(rec.direction, child_world_loc)
                        if world_non_id
                        else rec.direction
                    )
                    if rec.direction is not None
                    else None
                )

                child_rec = replace(
                    rec,
                    record_id=new_rid,
                    origin_record_id=origin_rid,
                    world_center=w_c,
                    world_normal=w_n,
                    world_direction=w_d,
                    owner_wrapped=child_wrapped if child_wrapped is not None else rec.owner_wrapped,
                )
                new_child_tags.append(child_rec)

                if not already_on_top and new_rid not in existing_top_ids:
                    l_c = (
                        _transform_point(rec.center, child_local_loc)
                        if local_non_id
                        else rec.center
                    )
                    l_n = (
                        (
                            _transform_dir(rec.normal, child_local_loc)
                            if local_non_id
                            else rec.normal
                        )
                        if rec.normal is not None
                        else None
                    )
                    l_d = (
                        (
                            _transform_dir(rec.direction, child_local_loc)
                            if local_non_id
                            else rec.direction
                        )
                        if rec.direction is not None
                        else None
                    )
                    dk = _record_dedup_key(rec, l_c, l_n, l_d)
                    if dk not in existing_top_dedup:
                        existing_top_dedup.add(dk)
                        top_rec = replace(
                            rec,
                            record_id=new_rid,
                            origin_record_id=origin_rid,
                            center=l_c,
                            normal=l_n,
                            direction=l_d,
                            world_center=w_c,
                            world_normal=w_n,
                            world_direction=w_d,
                            owner_wrapped=top_wrapped,
                        )
                        top_updated_tags.append(top_rec)
                        existing_top_ids.add(new_rid)
                        if not is_copy:
                            ctx.update_scoped_tag(top_rec)
                        ctx.set_scoped_owner(top_rec.record_id, top_shape)

            try:
                setattr(child, "_subcad_tags", new_child_tags)
            except AttributeError:
                pass
            if child_wrapped is not None:
                ctx.register_partner_tags(child_wrapped, new_child_tags)

        _update_compound_children_scoped_tags(
            top_shape,
            child,
            child_local_loc,
            child_world_loc,
            ctx,
            is_copy=is_copy,
            rid_map=rid_map,
            top_updated_tags=top_updated_tags,
            source_node=source_child,
        )


def _sync_tags_after_shape_transform(
    shape: Any, ctx: Any, *, is_copy: bool = False, source: Any = None
) -> None:
    if shape is None:
        return
    tags = getattr(shape, "_subcad_tags", None)
    shape_wrapped = _safe_wrapped(shape)
    if not tags and shape_wrapped is not None:
        tags = ctx.find_same_tags(shape_wrapped)
    if not tags and source is not None:
        tags = getattr(source, "_subcad_tags", None)
        if not tags:
            src_wrapped = _safe_wrapped(source)
            if src_wrapped is not None:
                tags = ctx.find_same_tags(src_wrapped)
    shape_loc = _safe_location(shape)
    non_id = not _is_identity_location(shape_loc)

    updated_tags: list[Any] = []
    rid_map: dict[int, int] = {}

    if tags:
        for rec in tags:
            if not isinstance(rec, TagRecord):
                updated_tags.append(rec)
                continue
            old_rid = rec.record_id
            if is_copy:
                new_rid = _next_record_id()
                rid_map[old_rid] = new_rid
                origin_rid = (
                    rec.origin_record_id
                    if rec.origin_record_id is not None
                    else old_rid
                )
            else:
                new_rid = old_rid
                rid_map[old_rid] = old_rid
                origin_rid = rec.origin_record_id

            if rec.recorded_in_world:
                u_rec = replace(
                    rec,
                    record_id=new_rid,
                    origin_record_id=origin_rid,
                    owner_wrapped=(
                        shape_wrapped
                        if shape_wrapped is not None and rec.owner_wrapped is not None
                        else rec.owner_wrapped
                    ),
                )
                updated_tags.append(u_rec)
                continue

            u_rec = replace(
                rec,
                record_id=new_rid,
                origin_record_id=origin_rid,
                world_center=(
                    _transform_point(rec.center, shape_loc) if non_id else rec.center
                ),
                world_normal=(
                    (_transform_dir(rec.normal, shape_loc) if non_id else rec.normal)
                    if rec.normal is not None
                    else None
                ),
                world_direction=(
                    (
                        _transform_dir(rec.direction, shape_loc)
                        if non_id
                        else rec.direction
                    )
                    if rec.direction is not None
                    else None
                ),
                owner_wrapped=shape_wrapped,
            )
            updated_tags.append(u_rec)

    if isinstance(shape, b3d.Compound) and getattr(shape, "children", None):
        _update_compound_children_scoped_tags(
            shape,
            shape,
            b3d.Location(),
            shape_loc,
            ctx,
            is_copy=is_copy,
            rid_map=rid_map,
            top_updated_tags=updated_tags,
            source_node=source,
        )

    if not updated_tags:
        return

    try:
        setattr(shape, "_subcad_tags", updated_tags)
    except AttributeError:
        pass
    if shape_wrapped is not None:
        ctx.register_partner_tags(shape_wrapped, updated_tags)
    for u_rec in updated_tags:
        if isinstance(u_rec, TagRecord):
            if not is_copy:
                ctx.update_scoped_tag(u_rec)
            ctx.set_scoped_owner(u_rec.record_id, shape)


def _flatten_operands(operands: Iterable[Any]) -> list[Any]:
    flat: list[Any] = []
    for op in operands:
        if op is None:
            continue
        if isinstance(op, b3d.Shape):
            flat.append(op)
        elif isinstance(op, Iterable) and not isinstance(op, (str, bytes)):
            flat.extend(_flatten_operands(op))
    return flat


def _collect_operand_records_world(
    op: Any,
    ctx: Any,
    parent_loc: Any = None,
) -> list[
    tuple[
        TagRecord,
        tuple[float, float, float],
        tuple[float, float, float] | None,
        tuple[float, float, float] | None,
    ]
]:
    out: list[
        tuple[
            TagRecord,
            tuple[float, float, float],
            tuple[float, float, float] | None,
            tuple[float, float, float] | None,
        ]
    ] = []
    seen_ids: set[int] = set()

    def _walk(node: Any, cum_parent_loc: Any) -> None:
        node_loc = _compose_locations(cum_parent_loc, _safe_location(node))
        non_id = not _is_identity_location(node_loc)
        node_tags = getattr(node, "_subcad_tags", None)
        if not node_tags:
            node_wrapped = _safe_wrapped(node)
            if node_wrapped is not None:
                node_tags = ctx.find_same_tags(node_wrapped)
        for rec in node_tags or ():
            if not isinstance(rec, TagRecord) or rec.recorded_in_world:
                continue
            if rec.record_id in seen_ids:
                continue
            seen_ids.add(rec.record_id)
            w_c = _transform_point(rec.center, node_loc) if non_id else rec.center
            w_n = (
                (_transform_dir(rec.normal, node_loc) if non_id else rec.normal)
                if rec.normal is not None
                else None
            )
            w_d = (
                (_transform_dir(rec.direction, node_loc) if non_id else rec.direction)
                if rec.direction is not None
                else None
            )
            out.append((rec, w_c, w_n, w_d))
        if isinstance(node, b3d.Compound) and getattr(node, "children", None):
            for child in node.children:
                _walk(child, node_loc)

    _walk(op, parent_loc)
    return out


def _flatten_shapes(obj: Any) -> list[Any]:
    out: list[Any] = []
    if obj is None:
        return out
    if isinstance(obj, b3d.Shape):
        if _safe_wrapped(obj) is not None:
            out.append(obj)
        return out
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
        for item in obj:
            out.extend(_flatten_shapes(item))
    return out


def _propagate_boolean_tags(res: Any, pos_operands: Iterable[Any], ctx: Any) -> None:
    flat_ops = _flatten_operands(pos_operands)
    if not flat_ops:
        return

    targets: list[Any] = []
    if isinstance(res, b3d.Shape) and getattr(res, "_wrapped", None) is not None:
        if any(res is op for op in flat_ops):
            return
        targets.append(res)
    elif isinstance(res, list) and len(res) == 1 and isinstance(res[0], b3d.Shape):
        if getattr(res[0], "_wrapped", None) is None or any(res[0] is op for op in flat_ops):
            return
        targets.append(res[0])
    else:
        return

    collected: list[
        tuple[
            TagRecord,
            tuple[float, float, float],
            tuple[float, float, float] | None,
            tuple[float, float, float] | None,
        ]
    ] = []
    seen_ids: set[int] = set()
    seen_dedup: set[tuple[Any, ...]] = set()
    for op in flat_ops:
        for item in _collect_operand_records_world(op, ctx):
            rec, w_c, w_n, w_d = item
            if rec.record_id in seen_ids:
                continue
            dk = _record_dedup_key(rec, w_c, w_n, w_d)
            if dk in seen_dedup:
                continue
            seen_ids.add(rec.record_id)
            seen_dedup.add(dk)
            collected.append(item)

    for target in targets:
        try:
            setattr(target, "_subcad_from_boolean", True)
        except AttributeError:
            pass
        if not collected:
            continue
        existing_tags = list(getattr(target, "_subcad_tags", None) or ())
        target_loc = _safe_location(target)
        target_wrapped = _safe_wrapped(target)
        non_id = not _is_identity_location(target_loc)
        inv = target_loc.inverse() if non_id else None

        target_seen_dedup: set[tuple[Any, ...]] = set()
        for er in existing_tags:
            if isinstance(er, TagRecord) and not er.recorded_in_world:
                target_seen_dedup.add(_record_dedup_key(er))

        new_records: list[TagRecord] = []
        for rec, w_c, w_n, w_d in collected:
            dk = _record_dedup_key(rec, w_c, w_n, w_d)
            if dk in target_seen_dedup:
                continue
            target_seen_dedup.add(dk)
            l_c = _transform_point(w_c, inv) if inv is not None else w_c
            l_n = (
                (_transform_dir(w_n, inv) if inv is not None else w_n)
                if w_n is not None
                else None
            )
            l_d = (
                (_transform_dir(w_d, inv) if inv is not None else w_d)
                if w_d is not None
                else None
            )
            new_rec = replace(
                rec,
                center=l_c,
                normal=l_n,
                direction=l_d,
                world_center=w_c,
                world_normal=w_n,
                world_direction=w_d,
                recorded_in_world=False,
                owner_wrapped=target_wrapped,
            )
            new_records.append(new_rec)

        if not new_records:
            continue
        for nr in new_records:
            _append_unique_record(existing_tags, nr)
        try:
            setattr(target, "_subcad_tags", existing_tags)
        except AttributeError:
            pass
        if target_wrapped is not None:
            ctx.register_partner_tags(target_wrapped, existing_tags)
        for nr in new_records:
            ctx.update_scoped_tag(nr)
            ctx.set_scoped_owner(nr.record_id, target)


def _propagate_derived_tags(
    res: Any,
    source_operands: Iterable[Any],
    ctx: Any,
    *,
    exclude_record_ids: set[int] | None = None,
    include_record_ids: set[int] | None = None,
) -> None:
    """Propagate tags from *source_operands* onto derived B-Rep result(s) with fresh record_ids."""
    flat_ops = _flatten_operands(source_operands)
    if not flat_ops:
        return
    targets = [t for t in _flatten_shapes(res) if all(t is not op for op in flat_ops)]
    if not targets:
        return

    collected: list[
        tuple[
            TagRecord,
            tuple[float, float, float],
            tuple[float, float, float] | None,
            tuple[float, float, float] | None,
        ]
    ] = []
    seen_ids: set[int] = set()
    seen_dedup: set[tuple[Any, ...]] = set()
    for op in flat_ops:
        for item in _collect_operand_records_world(op, ctx):
            rec, w_c, w_n, w_d = item
            if include_record_ids is not None and rec.record_id not in include_record_ids:
                continue
            if exclude_record_ids and (
                rec.record_id in exclude_record_ids
                or (
                    rec.origin_record_id is not None
                    and rec.origin_record_id in exclude_record_ids
                )
            ):
                continue
            if rec.record_id in seen_ids:
                continue
            dk = _record_dedup_key(rec, w_c, w_n, w_d)
            if dk in seen_dedup:
                continue
            seen_ids.add(rec.record_id)
            seen_dedup.add(dk)
            collected.append(item)
    if not collected:
        return

    for target in targets:
        existing_tags = list(getattr(target, "_subcad_tags", None) or ())
        prop_from_ids: set[int] = set(
            getattr(target, "_subcad_propagated_from_ids", None) or ()
        )
        target_loc = _safe_location(target)
        target_wrapped = _safe_wrapped(target)
        non_id = not _is_identity_location(target_loc)
        inv = target_loc.inverse() if non_id else None

        target_seen_dedup: set[tuple[Any, ...]] = set()
        for er in existing_tags:
            if isinstance(er, TagRecord) and not er.recorded_in_world:
                target_seen_dedup.add(_record_dedup_key(er))

        new_records: list[TagRecord] = []
        for rec, w_c, w_n, w_d in collected:
            if rec.record_id in prop_from_ids:
                continue
            prop_from_ids.add(rec.record_id)
            dk = _record_dedup_key(rec, w_c, w_n, w_d)
            if dk in target_seen_dedup:
                continue
            target_seen_dedup.add(dk)
            l_c = _transform_point(w_c, inv) if inv is not None else w_c
            l_n = (
                (_transform_dir(w_n, inv) if inv is not None else w_n)
                if w_n is not None
                else None
            )
            l_d = (
                (_transform_dir(w_d, inv) if inv is not None else w_d)
                if w_d is not None
                else None
            )
            origin_rid = (
                rec.origin_record_id
                if rec.origin_record_id is not None
                else rec.record_id
            )
            new_rec = replace(
                rec,
                record_id=_next_record_id(),
                origin_record_id=origin_rid,
                center=l_c,
                normal=l_n,
                direction=l_d,
                world_center=w_c,
                world_normal=w_n,
                world_direction=w_d,
                recorded_in_world=False,
                owner_wrapped=target_wrapped,
            )
            new_records.append(new_rec)

        if not new_records:
            continue
        for nr in new_records:
            _append_unique_record(existing_tags, nr)
        try:
            setattr(target, "_subcad_tags", existing_tags)
            setattr(target, "_subcad_propagated_from_ids", prop_from_ids)
        except AttributeError:
            pass
        if target_wrapped is not None:
            ctx.register_partner_tags(target_wrapped, existing_tags)


def _propagate_wrapped_tags(
    target: Any, source_wrapped: Any, ctx: Any, records_override: list[TagRecord] | None = None
) -> None:
    """Propagate tags registered for *source_wrapped* onto *target* with fresh record_ids."""
    if target is None or _safe_wrapped(target) is None:
        return
    records = records_override if records_override is not None else ctx.find_same_tags(source_wrapped)
    if not records:
        return

    src_loc: Any = None
    if source_wrapped is not None:
        try:
            src_loc = b3d.Location(source_wrapped.Location())
        except Exception:
            src_loc = None
    src_non_id = src_loc is not None and not _is_identity_location(src_loc)

    target_loc = _safe_location(target)
    target_wrapped = _safe_wrapped(target)
    target_non_id = not _is_identity_location(target_loc)
    inv = target_loc.inverse() if target_non_id else None

    existing_tags = list(getattr(target, "_subcad_tags", None) or ())
    prop_from_ids: set[int] = set(
        getattr(target, "_subcad_propagated_from_ids", None) or ()
    )
    new_records: list[TagRecord] = []
    for rec in records:
        if not isinstance(rec, TagRecord) or rec.recorded_in_world:
            continue
        if rec.record_id in prop_from_ids:
            continue
        prop_from_ids.add(rec.record_id)
        if src_loc is not None:
            w_c = _transform_point(rec.center, src_loc) if src_non_id else rec.center
            w_n = (
                (_transform_dir(rec.normal, src_loc) if src_non_id else rec.normal)
                if rec.normal is not None
                else None
            )
            w_d = (
                (_transform_dir(rec.direction, src_loc) if src_non_id else rec.direction)
                if rec.direction is not None
                else None
            )
        else:
            w_c = rec.world_center if rec.world_center is not None else rec.center
            w_n = rec.world_normal if rec.world_normal is not None else rec.normal
            w_d = rec.world_direction if rec.world_direction is not None else rec.direction
        l_c = _transform_point(w_c, inv) if inv is not None else w_c
        l_n = (
            (_transform_dir(w_n, inv) if inv is not None else w_n)
            if w_n is not None
            else None
        )
        l_d = (
            (_transform_dir(w_d, inv) if inv is not None else w_d)
            if w_d is not None
            else None
        )
        origin_rid = (
            rec.origin_record_id if rec.origin_record_id is not None else rec.record_id
        )
        same_wrapped = False
        if source_wrapped is not None and target_wrapped is not None:
            try:
                same_wrapped = bool(
                    target_wrapped is source_wrapped
                    or target_wrapped.IsSame(source_wrapped)
                )
            except Exception:
                same_wrapped = False
        new_records.append(
            replace(
                rec,
                record_id=rec.record_id if same_wrapped else _next_record_id(),
                origin_record_id=rec.origin_record_id if same_wrapped else origin_rid,
                center=l_c,
                normal=l_n,
                direction=l_d,
                world_center=w_c,
                world_normal=w_n,
                world_direction=w_d,
                recorded_in_world=False,
                owner_wrapped=target_wrapped,
            )
        )
    if not new_records:
        return
    for nr in new_records:
        _append_unique_record(existing_tags, nr)
    try:
        setattr(target, "_subcad_tags", existing_tags)
        setattr(target, "_subcad_propagated_from_ids", prop_from_ids)
    except AttributeError:
        pass
    if target_wrapped is not None:
        ctx.register_partner_tags(target_wrapped, existing_tags)


def refresh_scoped_tags(scoped_tags: list[Any], ctx: Any) -> list[Any]:
    """Refresh scoped TagRecords whose tracked owner was transformed in-place."""
    if not scoped_tags:
        return scoped_tags
    refreshed: list[Any] = []
    for rec in scoped_tags:
        if not isinstance(rec, TagRecord) or rec.recorded_in_world:
            refreshed.append(rec)
            continue
        owner = ctx.get_scoped_owner(rec.record_id)
        if owner is None:
            refreshed.append(rec)
            continue
        owner_loc = _safe_location(owner)
        owner_wrapped = _safe_wrapped(owner)
        non_id = not _is_identity_location(owner_loc)
        w_center = _transform_point(rec.center, owner_loc) if non_id else rec.center
        w_normal = (
            (_transform_dir(rec.normal, owner_loc) if non_id else rec.normal)
            if rec.normal is not None
            else None
        )
        w_dir = (
            (_transform_dir(rec.direction, owner_loc) if non_id else rec.direction)
            if rec.direction is not None
            else None
        )
        if (
            w_center != rec.world_center
            or w_normal != rec.world_normal
            or w_dir != rec.world_direction
            or (owner_wrapped is not None and owner_wrapped is not rec.owner_wrapped)
        ):
            rec = replace(
                rec,
                world_center=w_center,
                world_normal=w_normal,
                world_direction=w_dir,
                owner_wrapped=owner_wrapped if owner_wrapped is not None else rec.owner_wrapped,
            )
        refreshed.append(rec)
    return refreshed


_TOP_OP_PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "fillet": ("objects",),
    "chamfer": ("objects",),
    "extrude": ("to_extrude",),
    "offset": ("objects",),
    "split": ("objects", "to_split"),
    "draft": ("faces",),
    "revolve": ("profiles", "sections"),
    "sweep": ("sections",),
    "loft": ("sections",),
    "make_face": ("edges",),
}


def _has_own_or_same_tags(shape: Any, ctx: Any) -> bool:
    if getattr(shape, "_subcad_tags", None):
        return True
    wrapped = _safe_wrapped(shape)
    return wrapped is not None and bool(ctx.find_same_tags(wrapped))


def _extract_primary_arg(
    args: tuple[Any, ...], kwargs: dict[str, Any], primary_keys: tuple[str, ...]
) -> Any:
    if args:
        return args[0]
    for key in primary_keys:
        val = kwargs.get(key)
        if val is not None:
            return val
    return None


def _shape_center(shape: Any) -> tuple[float, float, float]:
    if isinstance(shape, b3d.Face):
        return _safe_face_center(shape)
    try:
        return _vec3(shape.center())
    except Exception:
        try:
            return _vec3(shape.bounding_box().center())
        except Exception:
            return (0.0, 0.0, 0.0)


def _shape_measure(shape: Any) -> float:
    try:
        if isinstance(shape, b3d.Solid):
            return float(shape.volume)
        if isinstance(shape, b3d.Face):
            return float(shape.area)
        if isinstance(shape, (b3d.Wire, b3d.Edge)):
            return float(shape.length)
    except Exception:
        pass
    return 0.0


def _transformed_bbox_bounds(
    shape: Any, world_loc: Any = None
) -> tuple[float, float, float, float, float, float] | None:
    try:
        bb = shape.bounding_box()
        x0, x1 = float(bb.min.X), float(bb.max.X)
        y0, y1 = float(bb.min.Y), float(bb.max.Y)
        z0, z1 = float(bb.min.Z), float(bb.max.Z)
    except Exception:
        return None
    if _is_identity_location(world_loc):
        return (x0, y0, z0, x1, y1, z1)
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for cx in (x0, x1):
        for cy in (y0, y1):
            for cz in (z0, z1):
                px, py, pz = _transform_point((cx, cy, cz), world_loc)
                xs.append(px)
                ys.append(py)
                zs.append(pz)
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _bbox_point_dist(
    bounds: tuple[float, float, float, float, float, float],
    pt: tuple[float, float, float],
) -> float:
    dx = max(bounds[0] - pt[0], 0.0, pt[0] - bounds[3])
    dy = max(bounds[1] - pt[1], 0.0, pt[1] - bounds[4])
    dz = max(bounds[2] - pt[2], 0.0, pt[2] - bounds[5])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _has_loose_non_solids(shape: Any) -> bool:
    w = _safe_wrapped(shape)
    if w is None:
        return False
    try:
        if TopExp_Explorer(w, TopAbs_FACE, TopAbs_SOLID).More():
            return True
        if TopExp_Explorer(w, TopAbs_WIRE, TopAbs_SOLID).More():
            return True
        if TopExp_Explorer(w, TopAbs_EDGE, TopAbs_SOLID).More():
            return True
    except Exception:
        return False
    return False


def _face_matches_record(
    face: b3d.Face,
    rec: TagRecord,
    w_c: tuple[float, float, float],
    w_n: tuple[float, float, float] | None,
) -> bool:
    src_w = _safe_wrapped(rec.source_shape)
    f_w = _safe_wrapped(face)
    f_c = _safe_face_center(face)
    if src_w is not None and f_w is not None:
        try:
            if f_w.IsSame(src_w):
                return True
            if f_w.IsPartner(src_w) and _dist(f_c, w_c) <= 1e-3:
                return True
        except Exception:
            pass
    if _dist(f_c, w_c) > 1e-3:
        return False
    if w_n is not None and _dot(_safe_face_normal(face), w_n) < 0.99:
        return False
    if rec.area is not None and rec.area > 1e-9:
        f_area = _safe_face_area(face)
        if abs(f_area - rec.area) / max(rec.area, f_area, 1e-9) > 0.05:
            return False
    return True


def _edge_matches_record(
    edge: b3d.Edge,
    rec: TagRecord,
    w_c: tuple[float, float, float],
    w_d: tuple[float, float, float] | None,
) -> bool:
    src_w = _safe_wrapped(rec.source_shape)
    e_w = _safe_wrapped(edge)
    e_c = _vec3(edge.center())
    if src_w is not None and e_w is not None:
        try:
            if e_w.IsSame(src_w):
                return True
            if e_w.IsPartner(src_w) and _dist(e_c, w_c) <= 1e-3:
                return True
        except Exception:
            pass
    if _dist(e_c, w_c) > 1e-3:
        return False
    if w_d is not None and abs(_dot(_safe_edge_direction(edge), w_d)) < 0.99:
        return False
    if rec.length is not None and rec.length > 1e-9:
        e_len = float(edge.length)
        if abs(e_len - rec.length) / max(rec.length, e_len, 1e-9) > 0.05:
            return False
    return True


def _record_matches_extracted_shape(
    rec: TagRecord,
    w_c: tuple[float, float, float],
    w_n: tuple[float, float, float] | None,
    w_d: tuple[float, float, float] | None,
    res_item: Any,
    *,
    target_type: Any,
    res_faces: list[b3d.Face] | None = None,
    res_edges: list[b3d.Edge] | None = None,
    all_bounds: list[tuple[float, float, float, float, float, float] | None] | None = None,
    res_idx: int = 0,
    total_results: int = 1,
    allow_solid_fallback: bool = False,
) -> bool:
    if target_type is b3d.Solid:
        faces = res_faces if res_faces is not None else list(res_item.faces())
        edges = res_edges if res_edges is not None else list(res_item.edges())
        if rec.kind == "face" or (rec.kind == "interface" and rec.source_shape is not None):
            if any(_face_matches_record(rf, rec, w_c, w_n) for rf in faces):
                return True
            if allow_solid_fallback and all_bounds and res_idx < len(all_bounds):
                my_bounds = all_bounds[res_idx]
                if my_bounds is not None:
                    my_dist = _bbox_point_dist(my_bounds, w_c)
                    if my_dist <= 1e-2:
                        dists = [
                            _bbox_point_dist(b, w_c) if b is not None else float("inf")
                            for b in all_bounds
                        ]
                        return my_dist <= min(dists) + 1e-6
            return False
        if rec.kind == "edge":
            if any(_edge_matches_record(re, rec, w_c, w_d) for re in edges):
                return True
            if allow_solid_fallback and all_bounds and res_idx < len(all_bounds):
                my_bounds = all_bounds[res_idx]
                if my_bounds is not None:
                    my_dist = _bbox_point_dist(my_bounds, w_c)
                    if my_dist <= 1e-2:
                        dists = [
                            _bbox_point_dist(b, w_c) if b is not None else float("inf")
                            for b in all_bounds
                        ]
                        return my_dist <= min(dists) + 1e-6
            return False
        # interface with source_shape is None
        if total_results == 1 and allow_solid_fallback:
            return True
        if allow_solid_fallback and all_bounds and res_idx < len(all_bounds):
            my_bounds = all_bounds[res_idx]
            if my_bounds is not None:
                my_dist = _bbox_point_dist(my_bounds, w_c)
                if my_dist <= 1e-2:
                    dists = [
                        _bbox_point_dist(b, w_c) if b is not None else float("inf")
                        for b in all_bounds
                    ]
                    return my_dist <= min(dists) + 1e-6
        return False

    if target_type is b3d.Face:
        if rec.kind == "face" or (rec.kind == "interface" and rec.source_shape is not None):
            return _face_matches_record(res_item, rec, w_c, w_n)
        if rec.kind == "edge":
            edges = res_edges if res_edges is not None else list(res_item.edges())
            return any(_edge_matches_record(re, rec, w_c, w_d) for re in edges)
        return False

    if target_type is b3d.Wire:
        if rec.kind == "edge":
            edges = res_edges if res_edges is not None else list(res_item.edges())
            return any(_edge_matches_record(re, rec, w_c, w_d) for re in edges)
        return False

    return False


def _propagate_records_onto_target(
    target: Any,
    world_records: list[
        tuple[
            TagRecord,
            tuple[float, float, float],
            tuple[float, float, float] | None,
            tuple[float, float, float] | None,
        ]
    ],
    ctx: Any,
) -> None:
    if target is None or not world_records:
        return
    existing_tags = list(getattr(target, "_subcad_tags", None) or ())
    prop_from_ids: set[int] = set(
        getattr(target, "_subcad_propagated_from_ids", None) or ()
    )
    target_loc = _safe_location(target)
    target_wrapped = _safe_wrapped(target)
    non_id = not _is_identity_location(target_loc)
    inv = target_loc.inverse() if non_id else None

    target_seen_dedup: set[tuple[Any, ...]] = {
        _record_dedup_key(er)
        for er in existing_tags
        if isinstance(er, TagRecord) and not er.recorded_in_world
    }

    new_records: list[TagRecord] = []
    for rec, w_c, w_n, w_d in world_records:
        if rec.record_id in prop_from_ids:
            continue
        prop_from_ids.add(rec.record_id)
        dk = _record_dedup_key(rec, w_c, w_n, w_d)
        if dk in target_seen_dedup:
            continue
        target_seen_dedup.add(dk)
        l_c = _transform_point(w_c, inv) if inv is not None else w_c
        l_n = (
            (_transform_dir(w_n, inv) if inv is not None else w_n)
            if w_n is not None
            else None
        )
        l_d = (
            (_transform_dir(w_d, inv) if inv is not None else w_d)
            if w_d is not None
            else None
        )
        origin_rid = (
            rec.origin_record_id if rec.origin_record_id is not None else rec.record_id
        )
        new_records.append(
            replace(
                rec,
                record_id=_next_record_id(),
                origin_record_id=origin_rid,
                center=l_c,
                normal=l_n,
                direction=l_d,
                world_center=w_c,
                world_normal=w_n,
                world_direction=w_d,
                recorded_in_world=False,
                owner_wrapped=target_wrapped,
            )
        )

    if not new_records:
        return
    for nr in new_records:
        _append_unique_record(existing_tags, nr)
    try:
        setattr(target, "_subcad_tags", existing_tags)
        setattr(target, "_subcad_propagated_from_ids", prop_from_ids)
    except AttributeError:
        pass
    if target_wrapped is not None:
        ctx.register_partner_tags(target_wrapped, existing_tags)


def _node_or_descendants_have_tags(node: Any, ctx: Any) -> bool:
    if _has_own_or_same_tags(node, ctx):
        return True
    for ch in getattr(node, "children", None) or ():
        if _node_or_descendants_have_tags(ch, ctx):
            return True
    return False


def _propagate_extracted_subshapes(
    parent_obj: Any,
    results: list[Any],
    target_type: Any,
    ctx: Any,
    *,
    orig_get_type_fn: Any = None,
    orig_solids_fn: Any = None,
    extra_source: Any = None,
) -> None:
    if not results or parent_obj is None:
        return
    has_extra = bool(extra_source is not None and getattr(extra_source, "_subcad_tags", None))
    if not has_extra and not _node_or_descendants_have_tags(parent_obj, ctx):
        return

    children = getattr(parent_obj, "children", None)
    if isinstance(parent_obj, b3d.Compound) and children:
        # Collect candidate sub-shapes from the child tree
        candidates: list[dict[str, Any]] = []
        child_record_ids: set[int] = set()

        def _record_node_ids(n: Any) -> None:
            for rec, _, _, _ in _collect_operand_records_world(n, ctx):
                child_record_ids.add(rec.record_id)
                if rec.origin_record_id is not None:
                    child_record_ids.add(rec.origin_record_id)

        def _walk_candidates(node: Any, parent_chain_loc: Any) -> None:
            for ch in getattr(node, "children", None) or ():
                ch_children = getattr(ch, "children", None)
                if isinstance(ch, b3d.Compound) and ch_children:
                    _record_node_ids(ch)
                    _walk_candidates(
                        ch, _compose_locations(parent_chain_loc, _safe_location(ch))
                    )
                    continue

                sub_items: list[Any] = []
                if target_type is b3d.Solid:
                    if isinstance(ch, b3d.Solid):
                        sub_items = [ch]
                    elif isinstance(ch, b3d.Compound):
                        sub_items = (
                            list(orig_solids_fn(ch))
                            if orig_solids_fn is not None
                            else list(b3d.Shape.get_shape_list(ch, "Solid"))
                        )
                elif target_type in (b3d.Face, b3d.Wire):
                    if isinstance(ch, target_type):
                        sub_items = [ch]
                    elif isinstance(ch, b3d.Compound) and orig_get_type_fn is not None:
                        try:
                            sub_items = list(orig_get_type_fn(ch, target_type))
                        except Exception:
                            sub_items = []

                _record_node_ids(ch)
                if not sub_items:
                    continue
                is_multi_sub = len(sub_items) > 1
                non_id_chain = not _is_identity_location(parent_chain_loc)
                for si in sub_items:
                    si_center = _shape_center(si)
                    w_center = (
                        _transform_point(si_center, parent_chain_loc)
                        if non_id_chain
                        else si_center
                    )
                    candidates.append(
                        {
                            "owner": ch,
                            "ref_world_loc": parent_chain_loc,
                            "sub_wrapped": _safe_wrapped(si),
                            "world_center": w_center,
                            "measure": _shape_measure(si),
                            "bounds": _transformed_bbox_bounds(si, parent_chain_loc),
                            "is_multi_sub": is_multi_sub,
                            "loose": _has_loose_non_solids(ch) if is_multi_sub else False,
                        }
                    )

        _walk_candidates(parent_obj, _safe_location(parent_obj))

        # Extra tags attached directly to parent_obj (not originating from children)
        parent_extra_records = [
            item
            for item in _collect_operand_records_world(parent_obj, ctx)
            if item[0].record_id not in child_record_ids
            and (
                item[0].origin_record_id is None
                or item[0].origin_record_id not in child_record_ids
            )
        ]

        res_faces_cache: list[list[b3d.Face] | None] = [None] * len(results)
        res_edges_cache: list[list[b3d.Edge] | None] = [None] * len(results)
        res_bounds = [_transformed_bbox_bounds(r, None) for r in results]
        used_cands: set[int] = set()

        for r_idx, res_item in enumerate(results):
            res_w = _safe_wrapped(res_item)
            res_center = _shape_center(res_item)
            res_measure = _shape_measure(res_item)
            r_b = res_bounds[r_idx]

            best_c_idx: int | None = None
            best_score: tuple[int, float, int] | None = None
            for c_idx, cand in enumerate(candidates):
                if c_idx in used_cands and len(used_cands) < len(candidates):
                    continue
                c_dist = _dist(res_center, cand["world_center"])
                partner_match = False
                cw = cand["sub_wrapped"]
                if res_w is not None and cw is not None:
                    try:
                        if res_w.IsPartner(cw) and c_dist <= 1e-3:
                            partner_match = True
                    except Exception:
                        pass
                m_diff = abs(res_measure - cand["measure"]) / max(
                    res_measure, cand["measure"], 1e-9
                )
                b_diff = 0.0
                c_b = cand["bounds"]
                if r_b is not None and c_b is not None:
                    b_diff = sum(abs(a - b) for a, b in zip(r_b, c_b))
                score = (
                    0 if partner_match else 1,
                    c_dist + b_diff + m_diff,
                    abs(r_idx - c_idx),
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_c_idx = c_idx

            matched_world_recs: list[
                tuple[
                    TagRecord,
                    tuple[float, float, float],
                    tuple[float, float, float] | None,
                    tuple[float, float, float] | None,
                ]
            ] = []

            if best_c_idx is not None:
                used_cands.add(best_c_idx)
                cand = candidates[best_c_idx]
                owner_recs = _collect_operand_records_world(
                    cand["owner"], ctx, parent_loc=cand["ref_world_loc"]
                )
                if not cand["is_multi_sub"]:
                    matched_world_recs.extend(owner_recs)
                else:
                    if target_type is b3d.Solid:
                        if res_faces_cache[r_idx] is None:
                            res_faces_cache[r_idx] = list(res_item.faces())
                        if res_edges_cache[r_idx] is None:
                            res_edges_cache[r_idx] = list(res_item.edges())
                    elif target_type in (b3d.Face, b3d.Wire):
                        if res_edges_cache[r_idx] is None:
                            res_edges_cache[r_idx] = list(res_item.edges())
                    for rec, w_c, w_n, w_d in owner_recs:
                        if _record_matches_extracted_shape(
                            rec,
                            w_c,
                            w_n,
                            w_d,
                            res_item,
                            target_type=target_type,
                            res_faces=res_faces_cache[r_idx],
                            res_edges=res_edges_cache[r_idx],
                            all_bounds=res_bounds,
                            res_idx=r_idx,
                            total_results=len(results),
                            allow_solid_fallback=(
                                target_type is b3d.Solid and not cand["loose"]
                            ),
                        ):
                            matched_world_recs.append((rec, w_c, w_n, w_d))

            if parent_extra_records:
                if target_type is b3d.Solid:
                    if res_faces_cache[r_idx] is None:
                        res_faces_cache[r_idx] = list(res_item.faces())
                    if res_edges_cache[r_idx] is None:
                        res_edges_cache[r_idx] = list(res_item.edges())
                elif target_type in (b3d.Face, b3d.Wire):
                    if res_edges_cache[r_idx] is None:
                        res_edges_cache[r_idx] = list(res_item.edges())
                parent_loose = _has_loose_non_solids(parent_obj)
                for rec, w_c, w_n, w_d in parent_extra_records:
                    if _record_matches_extracted_shape(
                        rec,
                        w_c,
                        w_n,
                        w_d,
                        res_item,
                        target_type=target_type,
                        res_faces=res_faces_cache[r_idx],
                        res_edges=res_edges_cache[r_idx],
                        all_bounds=res_bounds,
                        res_idx=r_idx,
                        total_results=len(results),
                        allow_solid_fallback=(
                            target_type is b3d.Solid and not parent_loose
                        ),
                    ):
                        matched_world_recs.append((rec, w_c, w_n, w_d))

            if matched_world_recs:
                _propagate_records_onto_target(res_item, matched_world_recs, ctx)
        return

    # Flat parent (no .children): BuildPart._obj, Part, Box, Solid, or positional Compound([s1, s2])
    world_records = _collect_operand_records_world(parent_obj, ctx)
    if extra_source is not None:
        seen_rids = {rec.record_id for rec, _, _, _ in world_records}
        parent_loc = _safe_location(parent_obj)
        parent_non_id = not _is_identity_location(parent_loc)
        for rec in getattr(extra_source, "_subcad_tags", None) or ():
            if (
                not isinstance(rec, TagRecord)
                or rec.recorded_in_world
                or rec.record_id in seen_rids
            ):
                continue
            seen_rids.add(rec.record_id)
            w_c = _transform_point(rec.center, parent_loc) if parent_non_id else rec.center
            w_n = (
                (_transform_dir(rec.normal, parent_loc) if parent_non_id else rec.normal)
                if rec.normal is not None
                else None
            )
            w_d = (
                (_transform_dir(rec.direction, parent_loc) if parent_non_id else rec.direction)
                if rec.direction is not None
                else None
            )
            world_records.append((rec, w_c, w_n, w_d))

    if not world_records:
        return

    has_loose = _has_loose_non_solids(parent_obj)
    if target_type is b3d.Solid and len(results) == 1 and not has_loose:
        _propagate_records_onto_target(results[0], world_records, ctx)
        return

    res_bounds = [_transformed_bbox_bounds(r, None) for r in results]
    for r_idx, res_item in enumerate(results):
        res_faces = list(res_item.faces()) if target_type is b3d.Solid else None
        res_edges = (
            list(res_item.edges())
            if target_type in (b3d.Solid, b3d.Face, b3d.Wire)
            else None
        )
        matched = [
            (rec, w_c, w_n, w_d)
            for rec, w_c, w_n, w_d in world_records
            if _record_matches_extracted_shape(
                rec,
                w_c,
                w_n,
                w_d,
                res_item,
                target_type=target_type,
                res_faces=res_faces,
                res_edges=res_edges,
                all_bounds=res_bounds,
                res_idx=r_idx,
                total_results=len(results),
                allow_solid_fallback=(target_type is b3d.Solid and not has_loose),
            )
        ]
        if matched:
            _propagate_records_onto_target(res_item, matched, ctx)


def _match_tp_edge_record_ids(edge_item: b3d.Edge, tp: Any, ctx: Any) -> set[int]:
    """Return record_ids of edge TagRecords on *tp* matching *edge_item*."""
    tp_records = _collect_operand_records_world(tp, ctx)
    if not tp_records:
        return set()
    edge_w = _safe_wrapped(edge_item)
    edge_c = _vec3(edge_item.center())
    edge_d = _safe_edge_direction(edge_item)
    edge_len = float(edge_item.length)

    matched: set[int] = set()
    for rec, w_c, _w_n, w_d in tp_records:
        if rec.kind != "edge":
            continue
        src_w = _safe_wrapped(rec.source_shape)
        is_match = False
        if src_w is not None and edge_w is not None:
            try:
                if edge_w.IsSame(src_w):
                    is_match = True
                elif edge_w.IsPartner(src_w) and _dist(edge_c, w_c) <= 1e-3:
                    is_match = True
            except Exception:
                pass
        if not is_match and _dist(edge_c, w_c) <= 1e-3:
            dir_ok = w_d is None or abs(_dot(edge_d, w_d)) >= 0.99
            len_ok = (
                rec.length is None
                or rec.length <= 1e-9
                or abs(edge_len - rec.length) <= 1e-3 * max(1.0, rec.length, edge_len)
            )
            if dir_ok and len_ok:
                is_match = True
        if is_match:
            matched.add(rec.record_id)
    return matched


@contextmanager
def scoped_shape_transform_hooks() -> Iterator[None]:
    """Activate pass-through-safe Shape transform, boolean, and B-Rep op tracking for @part scopes."""
    global _SHAPE_HOOK_DEPTH

    with _SHAPE_HOOK_LOCK:
        if _SHAPE_HOOK_DEPTH == 0:
            _SAVED_HOOK_ENTRIES.clear()

            def _install(target_obj: Any, attr_name: str, factory: Any) -> None:
                if target_obj is None:
                    return
                if isinstance(target_obj, type):
                    if attr_name not in target_obj.__dict__:
                        return
                    orig_raw = target_obj.__dict__[attr_name]
                    _SAVED_HOOK_ENTRIES.append((target_obj, attr_name, orig_raw))
                    if isinstance(orig_raw, classmethod):
                        orig_fn = orig_raw.__func__
                        setattr(target_obj, attr_name, classmethod(factory(orig_fn)))
                    elif isinstance(orig_raw, staticmethod):
                        orig_fn = orig_raw.__func__
                        setattr(target_obj, attr_name, staticmethod(factory(orig_fn)))
                    else:
                        setattr(target_obj, attr_name, factory(orig_raw))
                else:
                    if not hasattr(target_obj, attr_name):
                        return
                    orig_raw = getattr(target_obj, attr_name)
                    _SAVED_HOOK_ENTRIES.append((target_obj, attr_name, orig_raw))
                    setattr(target_obj, attr_name, factory(orig_raw))

            def _mk_moved(orig_moved: Any) -> Any:
                def _hooked_moved(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_moved(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope():
                        ctx.register_sibling_pair(_safe_wrapped(self), _safe_wrapped(res))
                        _sync_tags_after_shape_transform(
                            res, ctx, is_copy=True, source=self
                        )
                    return res

                return _hooked_moved

            def _mk_located(orig_located: Any) -> Any:
                def _hooked_located(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_located(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope():
                        ctx.register_sibling_pair(_safe_wrapped(self), _safe_wrapped(res))
                        _sync_tags_after_shape_transform(
                            res, ctx, is_copy=True, source=self
                        )
                    return res

                return _hooked_located

            def _mk_locate(orig_locate: Any) -> Any:
                def _hooked_locate(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_locate(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope():
                        _sync_tags_after_shape_transform(self, ctx, is_copy=False)
                    return res

                return _hooked_locate

            def _mk_move(orig_move: Any) -> Any:
                def _hooked_move(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_move(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope():
                        _sync_tags_after_shape_transform(self, ctx, is_copy=False)
                    return res

                return _hooked_move

            def _mk_add(orig_add: Any) -> Any:
                def _hooked_add(self: Any, other: Any) -> Any:
                    res = orig_add(self, other)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self, other), ctx)
                    return res

                return _hooked_add

            def _mk_sub(orig_sub: Any) -> Any:
                def _hooked_sub(self: Any, other: Any) -> Any:
                    res = orig_sub(self, other)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self,), ctx)
                    return res

                return _hooked_sub

            def _mk_and(orig_and: Any) -> Any:
                def _hooked_and(self: Any, other: Any) -> Any:
                    res = orig_and(self, other)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self, other), ctx)
                    return res

                return _hooked_and

            def _mk_fuse(orig_fuse: Any) -> Any:
                def _hooked_fuse(self: Any, *to_fuse: Any, **kwargs: Any) -> Any:
                    res = orig_fuse(self, *to_fuse, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self, *to_fuse), ctx)
                    return res

                return _hooked_fuse

            def _mk_cut(orig_cut: Any) -> Any:
                def _hooked_cut(self: Any, *to_cut: Any) -> Any:
                    res = orig_cut(self, *to_cut)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self,), ctx)
                    return res

                return _hooked_cut

            def _mk_intersect(orig_intersect: Any) -> Any:
                def _hooked_intersect(self: Any, *to_intersect: Any, **kwargs: Any) -> Any:
                    res = orig_intersect(self, *to_intersect, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_boolean_tags(res, (self, *to_intersect), ctx)
                    return res

                return _hooked_intersect

            def _mk_mixin_fillet_chamfer(orig_fn: Any, edge_arg_idx: int) -> Any:
                def _hooked_op(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        edge_arg = (
                            args[edge_arg_idx]
                            if len(args) > edge_arg_idx
                            else kwargs.get("edge_list")
                        )
                        sources: list[Any] = [self]
                        self_has_tags = _has_own_or_same_tags(self, ctx)
                        if edge_arg is not None:
                            for e in _flatten_operands([edge_arg]):
                                sources.append(e)
                                if not self_has_tags and not _has_own_or_same_tags(e, ctx):
                                    tp = getattr(e, "topo_parent", None)
                                    if tp is not None:
                                        sources.append(tp)
                        _propagate_derived_tags(res, sources, ctx)
                        hist = getattr(res, "_history", None)
                        tags = getattr(res, "_subcad_tags", None)
                        if hist is not None and tags:
                            ctx.history_tags[id(hist)] = list(tags)
                    return res

                return _hooked_op

            def _mk_solid_draft(orig_draft: Any) -> Any:
                def _hooked_draft(self: Any, faces: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_draft(self, faces, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        sources: list[Any] = [self]
                        self_has_tags = bool(getattr(self, "_subcad_tags", None))
                        for f in _flatten_operands([faces]):
                            sources.append(f)
                            if not self_has_tags:
                                tp = getattr(f, "topo_parent", None)
                                if tp is not None:
                                    sources.append(tp)
                        _propagate_derived_tags(res, sources, ctx)
                        hist = getattr(res, "_history", None)
                        tags = getattr(res, "_subcad_tags", None)
                        if hist is not None and tags:
                            ctx.history_tags[id(hist)] = list(tags)
                    return res

                return _hooked_draft

            def _mk_self_derived(orig_fn: Any, *, record_history: bool = False) -> Any:
                def _hooked_self_op(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(self, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        _propagate_derived_tags(res, (self,), ctx)
                        if record_history:
                            hist = getattr(res, "_history", None)
                            tags = getattr(res, "_subcad_tags", None)
                            if hist is not None and tags:
                                ctx.history_tags[id(hist)] = list(tags)
                    return res

                return _hooked_self_op

            def _mk_classmethod_derived(
                orig_fn: Any,
                *,
                primary_keys: tuple[str, ...] = (),
                record_history: bool = False,
            ) -> Any:
                def _hooked_cls_op(cls_arg: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(cls_arg, *args, **kwargs)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        primary_arg = _extract_primary_arg(args, kwargs, primary_keys)
                        sources: list[Any] = []
                        if primary_arg is not None:
                            for s in _flatten_operands([primary_arg]):
                                sources.append(s)
                                if not _has_own_or_same_tags(s, ctx):
                                    tp = getattr(s, "topo_parent", None)
                                    if tp is not None:
                                        sources.append(tp)
                        if sources:
                            _propagate_derived_tags(res, sources, ctx)
                            if record_history:
                                hist = getattr(res, "_history", None)
                                tags = getattr(res, "_subcad_tags", None)
                                if hist is not None and tags:
                                    ctx.history_tags[id(hist)] = list(tags)
                    return res

                return _hooked_cls_op

            def _mk_made_by(orig_made_by: Any) -> Any:
                def _hooked_made_by(self: Any, history: Any) -> Any:
                    res = orig_made_by(self, history)
                    ctx = get_active_context()
                    if (
                        ctx.has_active_tag_scope()
                        and ctx.bp_internal_depth == 0
                        and history is not None
                    ):
                        if not getattr(res, "_subcad_tags", None):
                            hist_tags = ctx.history_tags.get(id(history))
                            if hist_tags:
                                _propagate_wrapped_tags(
                                    res, None, ctx, records_override=hist_tags
                                )
                            elif not getattr(history, "brought", None) and getattr(
                                history, "before", None
                            ):
                                for bw in history.before:
                                    _propagate_wrapped_tags(res, bw, ctx)
                    return res

                return _hooked_made_by

            def _mk_fix(orig_fix: Any) -> Any:
                def _hooked_fix(self: Any) -> Any:
                    res = orig_fix(self)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        if res is not self:
                            _propagate_derived_tags(res, (self,), ctx)
                        else:
                            tags = getattr(res, "_subcad_tags", None)
                            rw = _safe_wrapped(res)
                            if tags and rw is not None:
                                ctx.register_partner_tags(rw, tags)
                    return res

                return _hooked_fix

            def _mk_clean(orig_clean: Any) -> Any:
                def _hooked_clean(self: Any) -> Any:
                    res = orig_clean(self)
                    ctx = get_active_context()
                    if ctx.has_active_tag_scope() and ctx.bp_internal_depth == 0:
                        tags = getattr(res, "_subcad_tags", None)
                        rw = _safe_wrapped(res)
                        if tags and rw is not None:
                            for idx, rec in enumerate(tags):
                                if isinstance(rec, TagRecord) and not rec.recorded_in_world:
                                    tags[idx] = replace(rec, owner_wrapped=rw)
                            ctx.register_partner_tags(rw, tags)
                    return res

                return _hooked_clean

            def _mk_get_type(orig_get_type: Any) -> Any:
                def _hooked_get_type(self: Any, obj_type: Any) -> Any:
                    results = orig_get_type(self, obj_type)
                    ctx = get_active_context()
                    if (
                        ctx.has_active_tag_scope()
                        and ctx.bp_internal_depth == 0
                        and obj_type in (b3d.Solid, b3d.Face, b3d.Wire)
                        and results
                    ):
                        _propagate_extracted_subshapes(
                            self,
                            results,
                            obj_type,
                            ctx,
                            orig_get_type_fn=orig_get_type,
                        )
                    return results

                return _hooked_get_type

            def _mk_shape_solid(orig_solid: Any) -> Any:
                def _hooked_shape_solid(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_solid(self, *args, **kwargs)
                    ctx = get_active_context()
                    if (
                        ctx.has_active_tag_scope()
                        and ctx.bp_internal_depth == 0
                        and res is not None
                    ):
                        _propagate_extracted_subshapes(self, [res], b3d.Solid, ctx)
                    return res

                return _hooked_shape_solid

            def _mk_shape_solids(orig_solids: Any) -> Any:
                def _hooked_shape_solids(self: Any, *args: Any, **kwargs: Any) -> Any:
                    results = orig_solids(self, *args, **kwargs)
                    ctx = get_active_context()
                    if (
                        ctx.has_active_tag_scope()
                        and ctx.bp_internal_depth == 0
                        and results
                    ):
                        _propagate_extracted_subshapes(
                            self,
                            results,
                            b3d.Solid,
                            ctx,
                            orig_solids_fn=orig_solids,
                        )
                    return results

                return _hooked_shape_solids

            def _mk_builder_solids(orig_solids: Any) -> Any:
                def _hooked_builder_solids(self: Any, *args: Any, **kwargs: Any) -> Any:
                    results = orig_solids(self, *args, **kwargs)
                    ctx = get_active_context()
                    if (
                        isinstance(self, b3d.BuildPart)
                        and ctx.has_active_tag_scope()
                        and ctx.bp_internal_depth == 0
                        and results
                    ):
                        bp_obj = getattr(self, "_obj", None)
                        if bp_obj is not None:
                            _propagate_extracted_subshapes(
                                bp_obj,
                                results,
                                b3d.Solid,
                                ctx,
                                extra_source=self,
                            )
                    return results

                return _hooked_builder_solids

            def _mk_solid_init(orig_init: Any) -> Any:
                def _hooked_solid_init(self: Any, *args: Any, **kwargs: Any) -> None:
                    orig_init(self, *args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope() or ctx.bp_internal_depth > 0:
                        return
                    obj = args[0] if args else kwargs.get("obj")
                    if obj is None:
                        return
                    if isinstance(obj, b3d.Shape):
                        if getattr(obj, "_subcad_from_boolean", False):
                            _propagate_boolean_tags(self, (obj,), ctx)
                        else:
                            _propagate_derived_tags(self, (obj,), ctx)
                    elif not getattr(self, "_subcad_tags", None):
                        _propagate_wrapped_tags(self, obj, ctx)

                return _hooked_solid_init

            def _mk_composite_init(orig_init: Any) -> Any:
                def _hooked_init(self: Any, *args: Any, **kwargs: Any) -> None:
                    orig_init(self, *args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope() or ctx.bp_internal_depth > 0:
                        return
                    obj = args[0] if args else kwargs.get("obj")
                    children = kwargs.get("children")
                    if obj is not None:
                        if isinstance(obj, b3d.Shape):
                            if getattr(obj, "_subcad_from_boolean", False):
                                _propagate_boolean_tags(self, (obj,), ctx)
                            else:
                                _propagate_derived_tags(self, (obj,), ctx)
                        elif isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
                            items = _flatten_operands([obj])
                            if items and any(
                                getattr(it, "_subcad_from_boolean", False) for it in items
                            ):
                                _propagate_boolean_tags(self, items, ctx)
                            else:
                                _propagate_derived_tags(self, items, ctx)
                        else:
                            _propagate_wrapped_tags(self, obj, ctx)
                    if children is not None and isinstance(self, b3d.Compound):
                        for ch in getattr(self, "children", None) or ():
                            if not getattr(ch, "_subcad_tags", None):
                                ch_w = _safe_wrapped(ch)
                                if ch_w is not None:
                                    _propagate_wrapped_tags(ch, ch_w, ctx)
                        child_records = _collect_compound_local_records(self)
                        if child_records:
                            existing = list(getattr(self, "_subcad_tags", None) or ())
                            seen_dedup = {
                                _record_dedup_key(r)
                                for r in existing
                                if isinstance(r, TagRecord) and not r.recorded_in_world
                            }
                            for cr in child_records:
                                dk = _record_dedup_key(cr)
                                if dk in seen_dedup:
                                    continue
                                seen_dedup.add(dk)
                                _append_unique_record(existing, cr)
                            try:
                                setattr(self, "_subcad_tags", existing)
                            except AttributeError:
                                pass
                            self_wrapped = _safe_wrapped(self)
                            if self_wrapped is not None:
                                ctx.register_partner_tags(self_wrapped, existing)

                return _hooked_init

            def _mk_face_init(orig_init: Any) -> Any:
                def _hooked_face_init(self: Any, *args: Any, **kwargs: Any) -> None:
                    orig_init(self, *args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope() or ctx.bp_internal_depth > 0:
                        return
                    first_is_wire = bool(args and isinstance(args[0], b3d.Wire))
                    outer_wire = args[0] if first_is_wire else None
                    inner_wires = args[1] if (first_is_wire and len(args) > 1) else None
                    outer_wire = kwargs.get("outer_wire", outer_wire)
                    inner_wires = kwargs.get("inner_wires", inner_wires)
                    if isinstance(outer_wire, b3d.Wire):
                        sources: list[Any] = [outer_wire]
                        if inner_wires is not None:
                            sources.extend(_flatten_operands([inner_wires]))
                        _propagate_derived_tags(self, sources, ctx)
                        return
                    obj = args[0] if args else kwargs.get("obj")
                    if isinstance(obj, b3d.Shape):
                        if not isinstance(obj, b3d.Plane):
                            _propagate_derived_tags(self, (obj,), ctx)
                    elif obj is not None and not isinstance(obj, b3d.Plane):
                        _propagate_wrapped_tags(self, obj, ctx)

                return _hooked_face_init

            def _mk_wire_init(orig_init: Any) -> Any:
                def _hooked_wire_init(self: Any, *args: Any, **kwargs: Any) -> None:
                    orig_init(self, *args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope() or ctx.bp_internal_depth > 0:
                        return
                    src_sources: list[Any] = []
                    tp_matched_rids: dict[int, tuple[Any, set[int]]] = {}

                    def _collect_edge_tp(item: Any) -> None:
                        if not _has_own_or_same_tags(item, ctx):
                            tp = getattr(item, "topo_parent", None)
                            if isinstance(tp, (b3d.Wire, b3d.Curve)):
                                rids = _match_tp_edge_record_ids(item, tp, ctx)
                                if rids:
                                    entry = tp_matched_rids.get(id(tp))
                                    if entry is None:
                                        tp_matched_rids[id(tp)] = (tp, set(rids))
                                    else:
                                        entry[1].update(rids)

                    first = args[0] if args else None
                    for cand in (
                        first if isinstance(first, (b3d.Edge, b3d.Wire, b3d.Compound)) else None,
                        kwargs.get("wire"),
                        kwargs.get("edge"),
                        kwargs.get("curve"),
                    ):
                        if cand is not None:
                            src_sources.append(cand)
                            if isinstance(cand, b3d.Edge):
                                _collect_edge_tp(cand)
                    edges_arg = (
                        first
                        if (
                            first is not None
                            and not isinstance(first, b3d.Shape)
                            and isinstance(first, Iterable)
                            and not isinstance(first, (str, bytes))
                        )
                        else kwargs.get("edges")
                    )
                    if edges_arg is not None:
                        for item in _flatten_operands([edges_arg]):
                            src_sources.append(item)
                            if isinstance(item, b3d.Edge):
                                _collect_edge_tp(item)
                    if src_sources:
                        _propagate_derived_tags(self, src_sources, ctx)
                    for tp_obj, rids in tp_matched_rids.values():
                        _propagate_derived_tags(
                            self, (tp_obj,), ctx, include_record_ids=rids
                        )
                    if not src_sources and not tp_matched_rids and (
                        first is not None or kwargs.get("obj") is not None
                    ):
                        obj = kwargs.get("obj", first)
                        if obj is not None and not isinstance(obj, (b3d.Shape, Iterable)):
                            _propagate_wrapped_tags(self, obj, ctx)

                return _hooked_wire_init

            def _mk_bp_internal_depth(orig_fn: Any) -> Any:
                def _hooked_bp_internal_depth(self: Any, *args: Any, **kwargs: Any) -> Any:
                    ctx = get_active_context()
                    ctx.bp_internal_depth += 1
                    try:
                        return orig_fn(self, *args, **kwargs)
                    finally:
                        ctx.bp_internal_depth = max(0, ctx.bp_internal_depth - 1)

                return _hooked_bp_internal_depth

            def _mk_bp_place_output(orig_fn: Any) -> Any:
                def _hooked_bp_place_output(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(self, *args, **kwargs)
                    if isinstance(self, b3d.BuildPart) and res is not None:
                        placed_refs = getattr(self, "_subcad_placed_refs", None)
                        if placed_refs is None:
                            placed_refs = []
                            try:
                                setattr(self, "_subcad_placed_refs", placed_refs)
                            except AttributeError:
                                placed_refs = None
                        if placed_refs is not None:
                            try:
                                placed_refs.append(weakref.ref(res))
                            except TypeError:
                                pass
                    return res

                return _hooked_bp_place_output

            def _mk_bp_add_to_context(orig_fn: Any) -> Any:
                def _hooked_bp_add_to_context(self: Any, *args: Any, **kwargs: Any) -> Any:
                    ctx = get_active_context()
                    ctx.bp_internal_depth += 1
                    try:
                        res = orig_fn(self, *args, **kwargs)
                    finally:
                        ctx.bp_internal_depth = max(0, ctx.bp_internal_depth - 1)

                    if isinstance(self, b3d.BuildPart) and ctx.has_active_tag_scope():
                        mode = kwargs.get("mode", b3d.Mode.ADD)
                        if mode in (b3d.Mode.ADD, b3d.Mode.REPLACE):
                            added_refs = getattr(self, "_subcad_added_obj_refs", None)
                            if added_refs is None:
                                added_refs = []
                                try:
                                    setattr(self, "_subcad_added_obj_refs", added_refs)
                                except AttributeError:
                                    added_refs = None
                            added_solids = getattr(self, "_subcad_added_solid_wrapped", None)
                            if added_solids is None:
                                added_solids = []
                                try:
                                    setattr(self, "_subcad_added_solid_wrapped", added_solids)
                                except AttributeError:
                                    added_solids = None
                            bp_tags = getattr(self, "_subcad_tags", None)
                            seen_dedup: set[tuple[Any, ...]] = set()
                            if bp_tags:
                                for er in bp_tags:
                                    if isinstance(er, TagRecord) and not er.recorded_in_world:
                                        seen_dedup.add(_record_dedup_key(er))
                            added_any_tag = False
                            for obj in args:
                                if obj is None:
                                    continue
                                if added_refs is not None:
                                    try:
                                        added_refs.append(weakref.ref(obj))
                                    except TypeError:
                                        pass
                                if added_solids is not None:
                                    if isinstance(obj, b3d.Solid):
                                        w = _safe_wrapped(obj)
                                        if w is not None:
                                            added_solids.append(w)
                                    elif isinstance(obj, b3d.Compound):
                                        for s in obj.solids():
                                            w = _safe_wrapped(s)
                                            if w is not None:
                                                added_solids.append(w)
                                if isinstance(obj, b3d.Shape):
                                    for rec, w_c, w_n, w_d in _collect_operand_records_world(
                                        obj, ctx
                                    ):
                                        dk = _record_dedup_key(rec, w_c, w_n, w_d)
                                        if dk in seen_dedup:
                                            continue
                                        seen_dedup.add(dk)
                                        origin_rid = (
                                            rec.origin_record_id
                                            if rec.origin_record_id is not None
                                            else rec.record_id
                                        )
                                        new_rec = replace(
                                            rec,
                                            record_id=_next_record_id(),
                                            origin_record_id=origin_rid,
                                            center=w_c,
                                            normal=w_n,
                                            direction=w_d,
                                            world_center=w_c,
                                            world_normal=w_n,
                                            world_direction=w_d,
                                            recorded_in_world=False,
                                            owner_wrapped=None,
                                            from_algebra_owner=False,
                                        )
                                        if bp_tags is None:
                                            bp_tags = []
                                            try:
                                                setattr(self, "_subcad_tags", bp_tags)
                                            except AttributeError:
                                                bp_tags = None
                                                break
                                        _append_unique_record(bp_tags, new_rec)
                                        ctx.record_tag(new_rec, target_obj=None)
                                        added_any_tag = True
                            if added_any_tag:
                                _hook_buildpart_exit(self)
                        else:
                            excluded_refs = getattr(self, "_subcad_excluded_obj_refs", None)
                            if excluded_refs is None:
                                excluded_refs = []
                                try:
                                    setattr(self, "_subcad_excluded_obj_refs", excluded_refs)
                                except AttributeError:
                                    excluded_refs = None
                            excluded_solids = getattr(
                                self, "_subcad_excluded_solid_wrapped", None
                            )
                            if excluded_solids is None:
                                excluded_solids = []
                                try:
                                    setattr(
                                        self,
                                        "_subcad_excluded_solid_wrapped",
                                        excluded_solids,
                                    )
                                except AttributeError:
                                    excluded_solids = None
                            for obj in args:
                                if obj is None:
                                    continue
                                if excluded_refs is not None:
                                    try:
                                        excluded_refs.append(weakref.ref(obj))
                                    except TypeError:
                                        pass
                                if excluded_solids is not None:
                                    if isinstance(obj, b3d.Solid):
                                        w = _safe_wrapped(obj)
                                        if w is not None:
                                            excluded_solids.append(w)
                                    elif isinstance(obj, b3d.Compound):
                                        for s in obj.solids():
                                            w = _safe_wrapped(s)
                                            if w is not None:
                                                excluded_solids.append(w)
                    return res

                return _hooked_bp_add_to_context

            def _mk_insert(orig_fn: Any) -> Any:
                def _hooked_insert(*args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(*args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope() or ctx.bp_internal_depth > 0:
                        return res

                    objects_arg = args[0] if args else kwargs.get("objects")
                    if objects_arg is None:
                        return res
                    rotation_arg = args[1] if len(args) > 1 else kwargs.get("rotation")
                    mode_arg = (
                        args[3] if len(args) > 3 else kwargs.get("mode", b3d.Mode.ADD)
                    )
                    if mode_arg not in (b3d.Mode.ADD, b3d.Mode.REPLACE):
                        return res

                    active_builder = b3d.Builder._get_context(log=False)
                    if not isinstance(active_builder, b3d.BuildPart):
                        return res

                    if isinstance(rotation_arg, tuple):
                        rot_loc = b3d.Location(b3d.Rotation(*rotation_arg))
                    elif rotation_arg is not None:
                        rot_loc = b3d.Location(rotation_arg)
                    else:
                        rot_loc = b3d.Location()

                    loc_ctx = b3d.LocationList._get_context()
                    place_locs = (
                        list(loc_ctx.locations)
                        if loc_ctx is not None
                        else [b3d.Location()]
                    )

                    if isinstance(objects_arg, Iterable) and not isinstance(
                        objects_arg, (b3d.Compound, str, bytes)
                    ):
                        obj_list = list(objects_arg)
                    else:
                        obj_list = [objects_arg]

                    collected_local: list[
                        tuple[
                            TagRecord,
                            tuple[float, float, float],
                            tuple[float, float, float] | None,
                            tuple[float, float, float] | None,
                        ]
                    ] = []
                    for obj in obj_list:
                        if isinstance(obj, b3d.BuildPart):
                            bp_src_tags = list(getattr(obj, "_subcad_tags", None) or ())
                            if not bp_src_tags and getattr(obj, "_obj", None) is not None:
                                bp_src_tags = list(
                                    getattr(obj._obj, "_subcad_tags", None) or ()
                                )
                            for rec in bp_src_tags:
                                if isinstance(rec, TagRecord) and not rec.recorded_in_world:
                                    collected_local.append(
                                        (rec, rec.center, rec.normal, rec.direction)
                                    )
                        elif isinstance(obj, b3d.Solid) or (
                            isinstance(obj, b3d.Compound) and bool(obj.solids())
                        ):
                            collected_local.extend(
                                _collect_operand_records_world(obj, ctx)
                            )

                    if not collected_local:
                        return res

                    bp_tags = getattr(active_builder, "_subcad_tags", None)
                    seen_dedup: set[tuple[Any, ...]] = set()
                    if bp_tags:
                        for er in bp_tags:
                            if isinstance(er, TagRecord) and not er.recorded_in_world:
                                seen_dedup.add(_record_dedup_key(er))

                    res_wrapped = _safe_wrapped(res)
                    res_loc = _safe_location(res)
                    res_inv = (
                        res_loc.inverse()
                        if not _is_identity_location(res_loc)
                        else None
                    )
                    res_tags: list[TagRecord] = []
                    added_any = False

                    for loc in place_locs:
                        total_loc = loc * rot_loc
                        non_id = not _is_identity_location(total_loc)
                        for rec, base_c, base_n, base_d in collected_local:
                            w_c = (
                                _transform_point(base_c, total_loc)
                                if non_id
                                else base_c
                            )
                            w_n = (
                                (
                                    _transform_dir(base_n, total_loc)
                                    if non_id
                                    else base_n
                                )
                                if base_n is not None
                                else None
                            )
                            w_d = (
                                (
                                    _transform_dir(base_d, total_loc)
                                    if non_id
                                    else base_d
                                )
                                if base_d is not None
                                else None
                            )
                            origin_rid = (
                                rec.origin_record_id
                                if rec.origin_record_id is not None
                                else rec.record_id
                            )
                            dk = _record_dedup_key(rec, w_c, w_n, w_d)
                            if dk not in seen_dedup:
                                seen_dedup.add(dk)
                                bp_rec = replace(
                                    rec,
                                    record_id=_next_record_id(),
                                    origin_record_id=origin_rid,
                                    center=w_c,
                                    normal=w_n,
                                    direction=w_d,
                                    world_center=w_c,
                                    world_normal=w_n,
                                    world_direction=w_d,
                                    recorded_in_world=False,
                                    owner_wrapped=None,
                                    from_algebra_owner=False,
                                )
                                if bp_tags is None:
                                    bp_tags = []
                                    try:
                                        setattr(active_builder, "_subcad_tags", bp_tags)
                                    except AttributeError:
                                        bp_tags = None
                                        break
                                _append_unique_record(bp_tags, bp_rec)
                                ctx.record_tag(bp_rec, target_obj=None)
                                added_any = True

                            if res is not None:
                                l_c = (
                                    _transform_point(w_c, res_inv)
                                    if res_inv is not None
                                    else w_c
                                )
                                l_n = (
                                    (
                                        _transform_dir(w_n, res_inv)
                                        if res_inv is not None
                                        else w_n
                                    )
                                    if w_n is not None
                                    else None
                                )
                                l_d = (
                                    (
                                        _transform_dir(w_d, res_inv)
                                        if res_inv is not None
                                        else w_d
                                    )
                                    if w_d is not None
                                    else None
                                )
                                res_tags.append(
                                    replace(
                                        rec,
                                        record_id=_next_record_id(),
                                        origin_record_id=origin_rid,
                                        center=l_c,
                                        normal=l_n,
                                        direction=l_d,
                                        world_center=w_c,
                                        world_normal=w_n,
                                        world_direction=w_d,
                                        recorded_in_world=False,
                                        owner_wrapped=res_wrapped,
                                        from_algebra_owner=False,
                                    )
                                )

                    if added_any:
                        _hook_buildpart_exit(active_builder)
                    if res is not None and res_tags:
                        existing_res_dedup = {
                            _record_dedup_key(er)
                            for er in (getattr(res, "_subcad_tags", None) or ())
                            if isinstance(er, TagRecord) and not er.recorded_in_world
                        }
                        filtered_res_tags: list[TagRecord] = []
                        for rt in res_tags:
                            dk = _record_dedup_key(rt)
                            if dk in existing_res_dedup:
                                continue
                            existing_res_dedup.add(dk)
                            filtered_res_tags.append(rt)
                        _sync_tags_to_shape(res, filtered_res_tags)
                    return res

                return _hooked_insert

            def _mk_top_op(orig_fn: Any, op_name: str) -> Any:
                primary_keys = _TOP_OP_PRIMARY_KEYS.get(op_name, ())

                def _hooked_top_op(*args: Any, **kwargs: Any) -> Any:
                    res = orig_fn(*args, **kwargs)
                    ctx = get_active_context()
                    if not ctx.has_active_tag_scope():
                        return res
                    primary_arg = _extract_primary_arg(args, kwargs, primary_keys)
                    sources: list[Any] = []
                    if primary_arg is not None:
                        for s in _flatten_operands([primary_arg]):
                            sources.append(s)
                            if not _has_own_or_same_tags(s, ctx):
                                tp = getattr(s, "topo_parent", None)
                                if tp is not None:
                                    sources.append(tp)
                    if sources:
                        _propagate_derived_tags(res, sources, ctx)
                    return res

                return _hooked_top_op

            # 1. Shape & Compound transform / boolean methods
            _install(b3d.Shape, "moved", _mk_moved)
            _install(b3d.Shape, "located", _mk_located)
            _install(b3d.Shape, "locate", _mk_locate)
            _install(b3d.Shape, "move", _mk_move)
            _install(b3d.Shape, "__add__", _mk_add)
            _install(b3d.Shape, "__sub__", _mk_sub)
            _install(b3d.Shape, "__and__", _mk_and)
            _install(b3d.Shape, "fuse", _mk_fuse)
            _install(b3d.Shape, "cut", _mk_cut)
            _install(b3d.Shape, "intersect", _mk_intersect)
            _install(b3d.Compound, "__add__", _mk_add)
            _install(b3d.Compound, "__sub__", _mk_sub)
            _install(b3d.Compound, "__and__", _mk_and)

            # 2. Non-boolean B-Rep methods
            _install(_b3d_three_d.Mixin3D, "fillet", lambda fn: _mk_mixin_fillet_chamfer(fn, 1))
            _install(_b3d_three_d.Mixin3D, "chamfer", lambda fn: _mk_mixin_fillet_chamfer(fn, 2))
            _install(_b3d_three_d.Mixin3D, "offset_3d", _mk_self_derived)
            _install(_b3d_three_d.Mixin3D, "hollow", _mk_self_derived)
            _install(_b3d_one_d.Mixin1D, "offset_2d", _mk_self_derived)
            _install(_b3d_two_d.Mixin2D, "__neg__", _mk_self_derived)
            _install(b3d.Shape, "split", _mk_self_derived)
            _install(b3d.Shape, "_made_by", _mk_made_by)
            _install(b3d.Shape, "fix", _mk_fix)
            _install(b3d.Shape, "clean", _mk_clean)
            _install(b3d.Solid, "draft", _mk_solid_draft)
            _install(b3d.Solid, "extrude", lambda fn: _mk_classmethod_derived(fn, primary_keys=("obj",)))
            _install(b3d.Solid, "extrude_taper", lambda fn: _mk_classmethod_derived(fn, primary_keys=("profile",)))
            _install(b3d.Solid, "extrude_until", lambda fn: _mk_classmethod_derived(fn, primary_keys=("profile",)))
            _install(b3d.Solid, "revolve", lambda fn: _mk_classmethod_derived(fn, primary_keys=("section",)))
            _install(b3d.Solid, "sweep", lambda fn: _mk_classmethod_derived(fn, primary_keys=("section",)))
            _install(b3d.Solid, "sweep_multi", lambda fn: _mk_classmethod_derived(fn, primary_keys=("profiles",)))
            _install(b3d.Solid, "make_loft", lambda fn: _mk_classmethod_derived(fn, primary_keys=("objs",), record_history=True))
            for _cls in (b3d.Face, b3d.Wire):
                _install(_cls, "extrude", lambda fn: _mk_classmethod_derived(fn, primary_keys=("obj",)))
                _install(_cls, "fillet_2d", lambda fn: _mk_self_derived(fn, record_history=True))
                _install(_cls, "chamfer_2d", lambda fn: _mk_self_derived(fn, record_history=True))
            _install(b3d.Face, "outer_wire", _mk_self_derived)
            _install(b3d.Face, "inner_wires", _mk_self_derived)
            _install(b3d.Face, "__init__", _mk_face_init)
            _install(b3d.Wire, "__init__", _mk_wire_init)
            _install(b3d.Wire, "fix_degenerate_edges", _mk_self_derived)
            for _cls in (b3d.Edge, b3d.Vertex, b3d.Shell):
                _install(_cls, "extrude", lambda fn: _mk_classmethod_derived(fn, primary_keys=("obj",)))
            _install(b3d.Compound, "get_type", _mk_get_type)
            _install(b3d.Shape, "solid", _mk_shape_solid)
            _install(b3d.Shape, "solids", _mk_shape_solids)
            _install(b3d.Builder, "solids", _mk_builder_solids)
            _install(b3d.Solid, "__init__", _mk_solid_init)
            _install(b3d.Curve, "wires", _mk_self_derived)
            _install(b3d.Compound, "__init__", _mk_composite_init)
            _install(b3d.Part, "__init__", _mk_composite_init)
            _install(b3d.Builder, "_add_to_context", _mk_bp_add_to_context)
            _install(b3d.Builder, "__exit__", _mk_bp_internal_depth)
            _install(b3d.Builder, "_place_output", _mk_bp_place_output)

            # 3. Top-level B-Rep operation functions on build123d & subcad
            subcad_mod = sys.modules.get(__package__) if __package__ else None
            for _op_name in (
                "fillet",
                "chamfer",
                "extrude",
                "offset",
                "split",
                "draft",
                "revolve",
                "sweep",
                "loft",
                "make_face",
            ):
                orig_b3d_fn = getattr(b3d, _op_name, None)
                if orig_b3d_fn is None:
                    continue
                _top_factory = lambda fn, _n=_op_name: _mk_top_op(fn, _n)
                _install(b3d, _op_name, _top_factory)
                if getattr(_b3d_ops_generic, _op_name, None) is orig_b3d_fn:
                    _install(_b3d_ops_generic, _op_name, _top_factory)
                if getattr(_b3d_ops_part, _op_name, None) is orig_b3d_fn:
                    _install(_b3d_ops_part, _op_name, _top_factory)
                if getattr(_b3d_ops_sketch, _op_name, None) is orig_b3d_fn:
                    _install(_b3d_ops_sketch, _op_name, _top_factory)
                if subcad_mod is not None and getattr(subcad_mod, _op_name, None) is orig_b3d_fn:
                    _install(subcad_mod, _op_name, _top_factory)

            orig_insert_fn = getattr(b3d, "insert", None)
            if orig_insert_fn is not None:
                _install(b3d, "insert", _mk_insert)
                if getattr(_b3d_ops_generic, "insert", None) is orig_insert_fn:
                    _install(_b3d_ops_generic, "insert", _mk_insert)
                if subcad_mod is not None and getattr(subcad_mod, "insert", None) is orig_insert_fn:
                    _install(subcad_mod, "insert", _mk_insert)

        _SHAPE_HOOK_DEPTH += 1

    try:
        yield
    finally:
        with _SHAPE_HOOK_LOCK:
            _SHAPE_HOOK_DEPTH -= 1
            if _SHAPE_HOOK_DEPTH == 0:
                for target_obj, attr_name, orig_raw in reversed(_SAVED_HOOK_ENTRIES):
                    setattr(target_obj, attr_name, orig_raw)
                _SAVED_HOOK_ENTRIES.clear()


def _attach_tag_record(rec: TagRecord, owner: Any | None, *, inside_buildpart: bool) -> None:
    ctx = get_active_context()
    if inside_buildpart:
        bp = b3d.BuildPart._get_context(log=False)
        if bp is not None:
            bp_tags = getattr(bp, "_subcad_tags", None)
            if bp_tags is None:
                bp_tags = []
                setattr(bp, "_subcad_tags", bp_tags)
            _append_unique_record(bp_tags, rec)
            _hook_buildpart_exit(bp)
            ctx.record_tag(rec, target_obj=None)
            return

    if owner is not None:
        try:
            owner_tags = getattr(owner, "_subcad_tags", None)
            if owner_tags is None:
                owner_tags = []
                setattr(owner, "_subcad_tags", owner_tags)
            _append_unique_record(owner_tags, rec)
            wrapped = _safe_wrapped(owner)
            if wrapped is not None:
                ctx.register_partner_tags(wrapped, owner_tags)
        except AttributeError:
            pass
    ctx.record_tag(rec, target_obj=owner)


def _iter_shapes(shape_or_selector: Any, expected_cls: type[Any], fn_name: str) -> list[Any]:
    if isinstance(shape_or_selector, expected_cls):
        return [shape_or_selector]
    if isinstance(shape_or_selector, (str, bytes)):
        raise TypeError(f"{fn_name} expected {expected_cls.__name__} or iterable, got {type(shape_or_selector).__name__}")
    if isinstance(shape_or_selector, Iterable):
        items = list(shape_or_selector)
        if not items:
            raise ValueError(f"{fn_name} received an empty selection")
        for item in items:
            if not isinstance(item, expected_cls):
                raise TypeError(
                    f"{fn_name} expected {expected_cls.__name__} items, got {type(item).__name__}"
                )
        return items
    raise TypeError(
        f"{fn_name} expected {expected_cls.__name__} or iterable, got {type(shape_or_selector).__name__}"
    )


def _resolve_buildpart_membership(
    shape: Any, bp: b3d.BuildPart | None
) -> tuple[bool, Any | None]:
    if bp is None:
        return (False, None)
    tp = getattr(shape, "topo_parent", None)
    if tp is None:
        return (False, None)
    if getattr(tp, "mode", None) in (
        b3d.Mode.PRIVATE,
        b3d.Mode.SUBTRACT,
        b3d.Mode.INTERSECT,
    ):
        return (False, None)
    bp_obj = getattr(bp, "_obj", None)
    bp_local = getattr(bp, "part_local", None)
    if (bp_obj is not None and tp is bp_obj) or (
        bp_local is not None and tp is bp_local
    ):
        return (True, None)

    placed_refs = getattr(bp, "_subcad_placed_refs", None)
    if placed_refs and any(r() is tp for r in placed_refs):
        bp_w = _safe_wrapped(bp_obj)
        tp_w = _safe_wrapped(tp)
        if bp_w is not None and tp_w is not None:
            try:
                if tp_w.IsPartner(bp_w):
                    return (True, _safe_location(tp))
            except Exception:
                pass

    def _matches_solid_wrapped(target_obj: Any, wrapped_list: list[Any]) -> bool:
        if not wrapped_list or not isinstance(target_obj, (b3d.Solid, b3d.Compound)):
            return False
        tp_solids = (
            [target_obj]
            if isinstance(target_obj, b3d.Solid)
            else list(target_obj.solids())
        )
        for s in tp_solids:
            sw = _safe_wrapped(s)
            if sw is None:
                continue
            for w in wrapped_list:
                try:
                    if sw is w or sw.IsSame(w):
                        return True
                except Exception:
                    continue
        return False

    excluded_refs = getattr(bp, "_subcad_excluded_obj_refs", None)
    if excluded_refs and any(r() is tp for r in excluded_refs):
        return (False, None)
    excluded_solids = getattr(bp, "_subcad_excluded_solid_wrapped", None)
    if excluded_solids and _matches_solid_wrapped(tp, excluded_solids):
        return (False, None)

    added_refs = getattr(bp, "_subcad_added_obj_refs", None)
    if added_refs is not None:
        if any(r() is tp for r in added_refs):
            return (True, None)
        added_solids = getattr(bp, "_subcad_added_solid_wrapped", None)
        if added_solids and _matches_solid_wrapped(tp, added_solids):
            return (True, None)
        return (False, None)

    if bp_obj is not None and isinstance(tp, (b3d.Solid, b3d.Compound)):
        bp_solids = [
            w for w in (_safe_wrapped(s) for s in bp_obj.solids()) if w is not None
        ]
        if bp_solids and _matches_solid_wrapped(tp, bp_solids):
            return (True, None)
    return (False, None)


def _belongs_to_buildpart(shape: Any, bp: b3d.BuildPart | None) -> bool:
    return _resolve_buildpart_membership(shape, bp)[0]


def tag_face(
    face_or_selector: b3d.Face | Iterable[b3d.Face],
    tag: str,
    *,
    target: Any | None = None,
) -> Any:
    """Attach a semantic face tag with a TNP-resilient geometric fingerprint."""
    clean_name = _validate_tag_name(tag)
    faces = _iter_shapes(face_or_selector, b3d.Face, "tag_face")
    bp = b3d.BuildPart._get_context(log=False) if target is None else None

    for face in faces:
        inside_bp, bp_placed_loc = _resolve_buildpart_membership(face, bp)
        world_center = _safe_face_center(face)
        world_normal = _safe_face_normal(face)
        center = world_center
        normal = world_normal
        area = _safe_face_area(face)
        geom_type = _safe_face_geom_type(face)

        owner = target if target is not None else (None if inside_bp else getattr(face, "topo_parent", None))
        if owner is None and not inside_bp:
            owner = face
        owner_wrapped = _safe_wrapped(owner) if (not inside_bp and owner is not None) else None
        if inside_bp and bp_placed_loc is not None and not _is_identity_location(bp_placed_loc):
            inv = bp_placed_loc.inverse()
            center = _transform_point(center, inv)
            normal = _transform_dir(normal, inv)
            world_center = center
            world_normal = normal
        elif not inside_bp and owner is not None:
            owner_loc = _safe_location(owner)
            if not _is_identity_location(owner_loc):
                inv = owner_loc.inverse()
                center = _transform_point(center, inv)
                normal = _transform_dir(normal, inv)

        rec = TagRecord(
            kind="face",
            name=clean_name,
            center=center,
            normal=normal,
            area=area,
            geom_type=geom_type,
            source_shape=face,
            recorded_in_world=False,
            world_center=world_center,
            world_normal=world_normal,
            owner_wrapped=owner_wrapped,
            from_algebra_owner=(not inside_bp and owner is not None),
        )
        _attach_tag_record(rec, owner, inside_buildpart=inside_bp)

    return face_or_selector


def tag_edge(
    edge_or_selector: b3d.Edge | Iterable[b3d.Edge],
    tag: str,
    *,
    target: Any | None = None,
) -> Any:
    """Attach a semantic edge tag with a TNP-resilient geometric fingerprint."""
    clean_name = _validate_tag_name(tag)
    edges = _iter_shapes(edge_or_selector, b3d.Edge, "tag_edge")
    bp = b3d.BuildPart._get_context(log=False) if target is None else None

    for edge in edges:
        inside_bp, bp_placed_loc = _resolve_buildpart_membership(edge, bp)
        world_center = _vec3(edge.center())
        world_direction = _safe_edge_direction(edge)
        center = world_center
        direction = world_direction
        length = float(edge.length)
        geom_type = _safe_geom_type(edge)

        owner = target if target is not None else (None if inside_bp else getattr(edge, "topo_parent", None))
        if owner is None and not inside_bp:
            owner = edge
        owner_wrapped = _safe_wrapped(owner) if (not inside_bp and owner is not None) else None
        if inside_bp and bp_placed_loc is not None and not _is_identity_location(bp_placed_loc):
            inv = bp_placed_loc.inverse()
            center = _transform_point(center, inv)
            direction = _transform_dir(direction, inv)
            world_center = center
            world_direction = direction
        elif not inside_bp and owner is not None:
            owner_loc = _safe_location(owner)
            if not _is_identity_location(owner_loc):
                inv = owner_loc.inverse()
                center = _transform_point(center, inv)
                direction = _transform_dir(direction, inv)

        rec = TagRecord(
            kind="edge",
            name=clean_name,
            center=center,
            direction=direction,
            length=length,
            geom_type=geom_type,
            source_shape=edge,
            recorded_in_world=False,
            world_center=world_center,
            world_direction=world_direction,
            owner_wrapped=owner_wrapped,
            from_algebra_owner=(not inside_bp and owner is not None),
        )
        _attach_tag_record(rec, owner, inside_buildpart=inside_bp)

    return edge_or_selector


def interface(
    name: str,
    plane_or_loc: b3d.Plane | b3d.Location | b3d.Axis | b3d.Face | None = None,
    *,
    plane: b3d.Plane | None = None,
    location: b3d.Location | None = None,
    target: Any | None = None,
) -> Any:
    """Record a semantic mechanical/mating interface datum on a part or build scope."""
    clean_name = _validate_tag_name(name)
    obj = plane_or_loc if plane_or_loc is not None else (plane if plane is not None else location)
    if obj is None:
        raise ValueError("interface requires a Plane, Location, Axis, or Face")

    bp = b3d.BuildPart._get_context(log=False) if target is None else None
    bp_placed_loc: Any | None = None
    if isinstance(obj, (b3d.Face, b3d.Edge)):
        inside_bp, bp_placed_loc = _resolve_buildpart_membership(obj, bp)
    else:
        inside_bp = bp is not None
    owner: Any | None = target

    if isinstance(obj, b3d.Plane):
        center = _vec3(obj.origin)
        normal = _unit_vec3(_vec3(obj.z_dir), (0.0, 0.0, 1.0))
        direction = _unit_vec3(_vec3(obj.x_dir), (1.0, 0.0, 0.0))
        geom_type = "PLANE"
        src = None
    elif isinstance(obj, b3d.Location):
        center = _vec3(obj.position)
        normal = _unit_vec3(_vec3(obj.z_axis.direction), (0.0, 0.0, 1.0))
        direction = _unit_vec3(_vec3(obj.x_axis.direction), (1.0, 0.0, 0.0))
        geom_type = "LOCATION"
        src = None
    elif isinstance(obj, b3d.Axis):
        center = _vec3(obj.position)
        axis_dir = _unit_vec3(_vec3(obj.direction), (0.0, 0.0, 1.0))
        normal = axis_dir
        direction = axis_dir
        geom_type = "AXIS"
        src = None
    elif isinstance(obj, b3d.Face):
        center = _safe_face_center(obj)
        normal = _safe_face_normal(obj)
        direction = None
        geom_type = _safe_face_geom_type(obj)
        src = obj
        if owner is None and not inside_bp:
            owner = getattr(obj, "topo_parent", None)
            if owner is None:
                owner = obj
    else:
        raise TypeError(
            f"interface expected Plane, Location, Axis, or Face, got {type(obj).__name__}"
        )

    world_center = center
    world_normal = normal
    world_direction = direction
    owner_wrapped = _safe_wrapped(owner) if (not inside_bp and owner is not None) else None

    recorded_in_world = False
    if inside_bp:
        if bp_placed_loc is not None and not _is_identity_location(bp_placed_loc):
            inv = bp_placed_loc.inverse()
            center = _transform_point(center, inv)
            if normal is not None:
                normal = _transform_dir(normal, inv)
            if direction is not None:
                direction = _transform_dir(direction, inv)
            world_center = center
            world_normal = normal
            world_direction = direction
    else:
        if owner is not None:
            owner_loc = _safe_location(owner)
            if not _is_identity_location(owner_loc):
                inv = owner_loc.inverse()
                center = _transform_point(center, inv)
                if normal is not None:
                    normal = _transform_dir(normal, inv)
                if direction is not None:
                    direction = _transform_dir(direction, inv)
        else:
            recorded_in_world = True

    rec = TagRecord(
        kind="interface",
        name=clean_name,
        center=center,
        normal=normal,
        direction=direction,
        geom_type=geom_type,
        source_shape=src,
        recorded_in_world=recorded_in_world,
        world_center=world_center,
        world_normal=world_normal,
        world_direction=world_direction,
        owner_wrapped=owner_wrapped,
        from_algebra_owner=(not inside_bp and owner is not None),
    )
    _attach_tag_record(rec, owner, inside_buildpart=inside_bp)
    return obj


def _collect_part_tag_records(part_obj: Any) -> list[TagRecord]:
    ctx = get_active_context()
    records: list[TagRecord] = []
    seen_ids: set[int] = set()
    seen_dedup: set[tuple[Any, ...]] = set()

    def _add(rec: TagRecord) -> None:
        if not rec.recorded_in_world:
            dk = _record_dedup_key(rec, rec.center, rec.normal, rec.direction)
            if dk in seen_dedup:
                return
            seen_dedup.add(dk)
        elif rec.record_id in seen_ids:
            return
        seen_ids.add(rec.record_id)
        records.append(rec)

    for rec in getattr(part_obj, "_subcad_tags", []) or []:
        if isinstance(rec, TagRecord):
            _add(rec)

    wrapped = _safe_wrapped(part_obj)
    if wrapped is not None:
        same_tags = ctx.find_same_tags(wrapped)
        if same_tags:
            for rec in same_tags:
                if isinstance(rec, TagRecord):
                    _add(rec)

    return records


def _part_diag(local_part: Any) -> float:
    try:
        bb = local_part.bounding_box()
        sz = bb.size
        diag = math.sqrt(float(sz.X) ** 2 + float(sz.Y) ** 2 + float(sz.Z) ** 2)
        return diag if math.isfinite(diag) and diag > 1e-6 else 1.0
    except Exception:
        return 1.0


def _match_face_index(
    rec: TagRecord, local_faces: list[b3d.Face], diag: float
) -> int | None:
    if not local_faces:
        return None

    # Tier 1: exact OCCT IsSame pass, then IsPartner fallback
    src = rec.source_shape
    src_w = _safe_wrapped(src)
    if src_w is not None:
        for idx, lf in enumerate(local_faces):
            try:
                if lf.wrapped.IsSame(src_w):
                    return idx
            except Exception:
                continue
        partner_indices: list[int] = []
        for idx, lf in enumerate(local_faces):
            try:
                if lf.wrapped.IsPartner(src_w):
                    partner_indices.append(idx)
            except Exception:
                continue
        if len(partner_indices) == 1:
            return partner_indices[0]
        if len(partner_indices) > 1:
            return min(
                partner_indices,
                key=lambda i: _dist(_safe_face_center(local_faces[i]), rec.center),
            )

    # Tier 2: geometric fingerprint scoring
    n_tag = rec.normal or (0.0, 0.0, 1.0)
    best_idx: int | None = None
    best_score = float("inf")

    for idx, lf in enumerate(local_faces):
        if not _has_surface(lf) and rec.geom_type not in {"POLY_TRIANGULATION", "OTHER"}:
            continue
        n_cand = _safe_face_normal(lf)
        dot = _dot(n_cand, n_tag)
        if dot < 0.5:
            continue
        c_cand = _safe_face_center(lf)
        delta = (
            c_cand[0] - rec.center[0],
            c_cand[1] - rec.center[1],
            c_cand[2] - rec.center[2],
        )
        plane_offset = abs(_dot(delta, n_tag))
        dist = _dist(c_cand, rec.center)
        g_cand = _safe_face_geom_type(lf)
        geom_pen = 0.0 if (rec.geom_type is None or g_cand == rec.geom_type) else 2.0

        rel_area_diff = 0.0
        if rec.area is not None and rec.area > 1e-9:
            cand_area = _safe_face_area(lf)
            rel_area_diff = abs(cand_area - rec.area) / max(rec.area, cand_area, 1e-9)

        score = (
            geom_pen
            + 5.0 * (plane_offset / diag)
            + 2.0 * (dist / diag)
            + 1.5 * (1.0 - dot)
            + 0.5 * rel_area_diff
        )
        if score < best_score:
            best_score = score
            best_idx = idx

    return best_idx


def _match_edge_index(
    rec: TagRecord, local_edges: list[b3d.Edge], diag: float
) -> int | None:
    if not local_edges:
        return None

    src = rec.source_shape
    src_w = _safe_wrapped(src)
    if src_w is not None:
        for idx, le in enumerate(local_edges):
            try:
                if le.wrapped.IsSame(src_w):
                    return idx
            except Exception:
                continue
        partner_indices: list[int] = []
        for idx, le in enumerate(local_edges):
            try:
                if le.wrapped.IsPartner(src_w):
                    partner_indices.append(idx)
            except Exception:
                continue
        if len(partner_indices) == 1:
            return partner_indices[0]
        if len(partner_indices) > 1:
            return min(
                partner_indices,
                key=lambda i: _dist(_vec3(local_edges[i].center()), rec.center),
            )

    d_tag = rec.direction or (1.0, 0.0, 0.0)
    best_idx: int | None = None
    best_score = float("inf")

    for idx, le in enumerate(local_edges):
        d_cand = _safe_edge_direction(le)
        abs_dot = abs(_dot(d_cand, d_tag))
        c_cand = _vec3(le.center())
        dist = _dist(c_cand, rec.center)
        g_cand = _safe_geom_type(le)
        geom_pen = 0.0 if (rec.geom_type is None or g_cand == rec.geom_type) else 2.0

        rel_len_diff = 0.0
        if rec.length is not None and rec.length > 1e-9:
            rel_len_diff = abs(float(le.length) - rec.length) / max(
                rec.length, float(le.length), 1e-9
            )

        score = (
            geom_pen
            + 3.0 * (dist / diag)
            + 1.5 * (1.0 - abs_dot)
            + 0.5 * rel_len_diff
        )
        if score < best_score:
            best_score = score
            best_idx = idx

    return best_idx


def resolve_tags(part_obj: Any) -> list[dict[str, Any]]:
    """Resolve TagRecords on *part_obj* into SemanticTag dicts in world coordinates."""
    records = _collect_part_tag_records(part_obj)
    if not records:
        return []

    if _safe_wrapped(part_obj) is None and isinstance(part_obj, b3d.Shape):
        part_loc = None
        local_faces: list[b3d.Face] = []
        world_faces: list[b3d.Face] = []
        local_edges: list[b3d.Edge] = []
        world_edges: list[b3d.Edge] = []
        diag = 1.0
    else:
        part_loc = _safe_location(part_obj)
        if _is_identity_location(part_loc):
            local_part = part_obj
        else:
            local_part = part_obj.located(b3d.Location())

        local_faces = list(local_part.faces()) if hasattr(local_part, "faces") else []
        world_faces = list(part_obj.faces()) if hasattr(part_obj, "faces") else []
        local_edges = list(local_part.edges()) if hasattr(local_part, "edges") else []
        world_edges = list(part_obj.edges()) if hasattr(part_obj, "edges") else []
        diag = _part_diag(local_part)

    resolved: list[dict[str, Any]] = []
    for rec in records:
        if rec.kind == "face":
            idx = _match_face_index(rec, local_faces, diag)
            if idx is not None and idx < len(world_faces):
                wf = world_faces[idx]
                c = _safe_face_center(wf)
                n = _safe_face_normal(wf)
                entry: dict[str, Any] = {
                    "kind": "face",
                    "name": rec.name,
                    "center": [c[0], c[1], c[2]],
                    "normal": [n[0], n[1], n[2]],
                    "face_id": idx,
                    "area": _safe_face_area(wf),
                }
                gt = _safe_face_geom_type(wf)
                if gt is not None:
                    entry["geom_type"] = gt
                resolved.append(entry)
            else:
                c = rec.center if (rec.recorded_in_world or _is_identity_location(part_loc)) else _transform_point(rec.center, part_loc)
                n = rec.normal or (0.0, 0.0, 1.0)
                if not rec.recorded_in_world and not _is_identity_location(part_loc):
                    n = _transform_dir(n, part_loc)
                entry = {
                    "kind": "face",
                    "name": rec.name,
                    "center": [c[0], c[1], c[2]],
                    "normal": [n[0], n[1], n[2]],
                }
                if rec.area is not None:
                    entry["area"] = rec.area
                if rec.geom_type is not None:
                    entry["geom_type"] = rec.geom_type
                resolved.append(entry)

        elif rec.kind == "edge":
            idx = _match_edge_index(rec, local_edges, diag)
            if idx is not None and idx < len(world_edges):
                we = world_edges[idx]
                c = _vec3(we.center())
                d = _safe_edge_direction(we)
                entry = {
                    "kind": "edge",
                    "name": rec.name,
                    "center": [c[0], c[1], c[2]],
                    "direction": [d[0], d[1], d[2]],
                    "length": float(we.length),
                }
                gt = _safe_geom_type(we)
                if gt is not None:
                    entry["geom_type"] = gt
                resolved.append(entry)
            else:
                c = rec.center if (rec.recorded_in_world or _is_identity_location(part_loc)) else _transform_point(rec.center, part_loc)
                d = rec.direction or (1.0, 0.0, 0.0)
                if not rec.recorded_in_world and not _is_identity_location(part_loc):
                    d = _transform_dir(d, part_loc)
                entry = {
                    "kind": "edge",
                    "name": rec.name,
                    "center": [c[0], c[1], c[2]],
                    "direction": [d[0], d[1], d[2]],
                }
                if rec.length is not None:
                    entry["length"] = rec.length
                if rec.geom_type is not None:
                    entry["geom_type"] = rec.geom_type
                resolved.append(entry)

        elif rec.kind == "interface":
            c = rec.center
            n = rec.normal
            d = rec.direction
            if not rec.recorded_in_world and not _is_identity_location(part_loc):
                c = _transform_point(c, part_loc)
                if n is not None:
                    n = _transform_dir(n, part_loc)
                if d is not None:
                    d = _transform_dir(d, part_loc)
            entry = {
                "kind": "interface",
                "name": rec.name,
                "center": [c[0], c[1], c[2]],
            }
            if n is not None:
                entry["normal"] = [n[0], n[1], n[2]]
            if d is not None:
                entry["direction"] = [d[0], d[1], d[2]]
            if rec.geom_type is not None:
                entry["geom_type"] = rec.geom_type
            resolved.append(entry)

    return resolved


def get_tags(part_obj: Any) -> list[dict[str, Any]]:
    """Return resolved SemanticTag dicts for *part_obj*."""
    return resolve_tags(part_obj)
