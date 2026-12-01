"""Kinematic joint extraction and JointMeta serialization for build123d joints."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import build123d as b3d


def _vec3(val: Any) -> list[float]:
    if hasattr(val, "X") and hasattr(val, "Y") and hasattr(val, "Z"):
        coords = [float(val.X), float(val.Y), float(val.Z)]
    else:
        coords = [float(val[0]), float(val[1]), float(val[2])]
    for c in coords:
        if not math.isfinite(c):
            raise ValueError(f"Non-finite vector component in joint geometry: {coords!r}")
    return coords


def _unit_vec3(val: Any, context: str = "axis_dir") -> list[float]:
    coords = _vec3(val)
    mag_sq = coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2]
    if not math.isfinite(mag_sq) or mag_sq <= 1e-12:
        raise ValueError(f"Joint {context} must have non-zero direction, got {coords!r}")
    mag = math.sqrt(mag_sq)
    return [coords[0] / mag, coords[1] / mag, coords[2] / mag]


def _validate_range(lo: float, hi: float, name: str) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"Joint {name} must be finite, got [{lo!r}, {hi!r}]")
    if lo > hi:
        raise ValueError(f"Joint {name} lower bound {lo} > upper bound {hi}")
    return [float(lo), float(hi)]


def _validate_value_in_range(val: float, lo: float, hi: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Joint {name} must be finite, got {val!r}")
    if fval < lo - 1e-6 or fval > hi + 1e-6:
        raise ValueError(f"Joint {name} {fval} outside range [{lo}, {hi}]")
    return fval


def serialize_joint(
    joint: b3d.Joint,
    parent_part_id: str,
    child_part_id: str,
    *,
    joint_id: str | None = None,
    world_offset: b3d.Location | None = None,
) -> dict[str, Any]:
    """Serialize a connected build123d Joint into a JointMeta-compatible dict."""
    if not parent_part_id or not child_part_id:
        raise ValueError("parent_part_id and child_part_id must be non-empty strings")
    if parent_part_id == child_part_id:
        raise ValueError(f"Self-joint on part {parent_part_id!r} is not allowed")

    child_joint = getattr(joint, "connected_to", None)
    if (
        isinstance(joint, b3d.RigidJoint)
        and child_joint is not None
        and not isinstance(child_joint, b3d.RigidJoint)
    ):
        active_joint = child_joint
    else:
        active_joint = joint

    offset = world_offset if world_offset is not None else b3d.Location()
    resolved_id = (joint_id or getattr(joint, "label", "") or "joint").strip()
    if not resolved_id:
        resolved_id = "joint"

    if isinstance(active_joint, b3d.RigidJoint):
        loc = offset * active_joint.location
        return {
            "id": resolved_id,
            "kind": "rigid",
            "parent_part": parent_part_id,
            "child_part": child_part_id,
            "axis_origin": _vec3(loc.position),
            "axis_dir": _unit_vec3(loc.z_axis.direction, "RigidJoint z_axis"),
            "range": [0.0, 0.0],
            "value": 0.0,
        }

    if isinstance(active_joint, b3d.RevoluteJoint):
        parent_loc = getattr(active_joint.parent, "location", None) or b3d.Location()
        ax = active_joint.relative_axis.located(offset * parent_loc)
        lo, hi = _validate_range(
            float(active_joint.angular_range[0]),
            float(active_joint.angular_range[1]),
            f"{resolved_id}.angular_range",
        )
        raw_val = getattr(active_joint, "angle", None)
        if raw_val is None:
            raw_val = getattr(active_joint, "_angle", None)
        val = _validate_value_in_range(
            float(raw_val) if raw_val is not None else lo,
            lo,
            hi,
            f"{resolved_id}.value",
        )
        return {
            "id": resolved_id,
            "kind": "revolute",
            "parent_part": parent_part_id,
            "child_part": child_part_id,
            "axis_origin": _vec3(ax.position),
            "axis_dir": _unit_vec3(ax.direction, f"{resolved_id}.axis_dir"),
            "range": [lo, hi],
            "value": val,
        }

    if isinstance(active_joint, b3d.LinearJoint):
        parent_loc = getattr(active_joint.parent, "location", None) or b3d.Location()
        ax = active_joint.relative_axis.located(offset * parent_loc)
        if active_joint is child_joint and isinstance(joint, b3d.RigidJoint):
            joint_loc = offset * joint.location
            axis_origin = _vec3(joint_loc.position)
        else:
            axis_origin = _vec3(ax.position)
        lo, hi = _validate_range(
            float(active_joint.linear_range[0]),
            float(active_joint.linear_range[1]),
            f"{resolved_id}.linear_range",
        )
        raw_val = getattr(active_joint, "position", None)
        if raw_val is None:
            raw_val = getattr(active_joint, "_position", None)
        val = _validate_value_in_range(
            float(raw_val) if raw_val is not None else lo,
            lo,
            hi,
            f"{resolved_id}.value",
        )
        return {
            "id": resolved_id,
            "kind": "linear",
            "parent_part": parent_part_id,
            "child_part": child_part_id,
            "axis_origin": axis_origin,
            "axis_dir": _unit_vec3(ax.direction, f"{resolved_id}.axis_dir"),
            "range": [lo, hi],
            "value": val,
        }

    if isinstance(active_joint, b3d.CylindricalJoint):
        parent_loc = getattr(active_joint.parent, "location", None) or b3d.Location()
        ax = active_joint.relative_axis.located(offset * parent_loc)
        if active_joint is child_joint and isinstance(joint, b3d.RigidJoint):
            joint_loc = offset * joint.location
            axis_origin = _vec3(joint_loc.position)
        else:
            axis_origin = _vec3(ax.position)
        a_lo, a_hi = _validate_range(
            float(active_joint.angular_range[0]),
            float(active_joint.angular_range[1]),
            f"{resolved_id}.angular_range",
        )
        l_lo, l_hi = _validate_range(
            float(active_joint.linear_range[0]),
            float(active_joint.linear_range[1]),
            f"{resolved_id}.linear_range",
        )
        raw_angle = getattr(active_joint, "angle", None)
        if raw_angle is None:
            raw_angle = getattr(active_joint, "_angle", None)
        a_val = _validate_value_in_range(
            float(raw_angle) if raw_angle is not None else a_lo,
            a_lo,
            a_hi,
            f"{resolved_id}.value",
        )
        raw_pos = getattr(active_joint, "position", None)
        if raw_pos is None:
            raw_pos = getattr(active_joint, "_position", None)
        l_val = _validate_value_in_range(
            float(raw_pos) if raw_pos is not None else l_lo,
            l_lo,
            l_hi,
            f"{resolved_id}.linear_value",
        )
        return {
            "id": resolved_id,
            "kind": "cylindrical",
            "parent_part": parent_part_id,
            "child_part": child_part_id,
            "axis_origin": axis_origin,
            "axis_dir": _unit_vec3(ax.direction, f"{resolved_id}.axis_dir"),
            "range": [a_lo, a_hi],
            "value": a_val,
            "linear_range": [l_lo, l_hi],
            "linear_value": l_val,
        }

    raise TypeError(f"Unsupported build123d joint type: {type(active_joint).__name__}")


def _safe_wrapped(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "_wrapped"):
        return getattr(obj, "_wrapped", None)
    try:
        return getattr(obj, "wrapped", None)
    except Exception:
        return None


def _resolve_part_id(
    target_part: Any,
    id_by_py_id: dict[int, str],
    parts_list: Sequence[tuple[str, Any]],
) -> str | None:
    if target_part is None:
        return None
    direct = id_by_py_id.get(id(target_part))
    if direct is not None:
        return direct
    target_wrapped = _safe_wrapped(target_part)
    if target_wrapped is not None:
        for pid, p_obj in parts_list:
            pw = _safe_wrapped(p_obj)
            if pw is not None:
                try:
                    if target_wrapped.IsSame(pw):
                        return pid
                except Exception:
                    continue
    return None


def _deduplicate_joint_id(base_id: str, parent_id: str, seen_ids: set[str]) -> str:
    candidate = base_id.strip() or "joint"
    if candidate not in seen_ids:
        seen_ids.add(candidate)
        return candidate
    prefixed = f"{parent_id}_{candidate}"
    if prefixed not in seen_ids:
        seen_ids.add(prefixed)
        return prefixed
    idx = 2
    while f"{prefixed}_{idx}" in seen_ids:
        idx += 1
    unique = f"{prefixed}_{idx}"
    seen_ids.add(unique)
    return unique


def extract_joints(
    parts: Sequence[tuple[str, Any]],
    *,
    world_offsets: dict[str, b3d.Location] | None = None,
) -> list[dict[str, Any]]:
    """Extract and serialize all connected joints across a sequence of (part_id, part_obj)."""
    parts_list = list(parts)
    id_by_py_id: dict[int, str] = {id(obj): pid for pid, obj in parts_list}
    offsets = world_offsets or {}

    seen_ids: set[str] = set()
    serialized: list[dict[str, Any]] = []

    for parent_id, part_obj in parts_list:
        joints_map = getattr(part_obj, "joints", None)
        if not isinstance(joints_map, dict) or not joints_map:
            continue
        for label, joint in joints_map.items():
            child_joint = getattr(joint, "connected_to", None)
            if child_joint is None:
                continue
            child_parent = getattr(child_joint, "parent", None)
            child_id = _resolve_part_id(child_parent, id_by_py_id, parts_list)
            if child_id is None or child_id == parent_id:
                continue

            raw_label = getattr(joint, "label", "") or str(label)
            joint_id = _deduplicate_joint_id(str(raw_label), parent_id, seen_ids)
            offset = offsets.get(parent_id)
            serialized.append(
                serialize_joint(
                    joint,
                    parent_id,
                    child_id,
                    joint_id=joint_id,
                    world_offset=offset,
                )
            )

    return serialized
