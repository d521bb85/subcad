"""Stdlib-only validators for subcad binary meshes, scenes, renders, exports, and comments."""

from __future__ import annotations

import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


class ValidationError(AssertionError):
    """Raised when an artifact fails structural, schema, or semantic validation."""


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_VALID_PNG_DEPTHS: dict[int, set[int]] = {
    0: {1, 2, 4, 8, 16},
    2: {8, 16},
    3: {1, 2, 4, 8},
    4: {8, 16},
    6: {8, 16},
}
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)
_HUE_NAMES = ("red", "amber", "green", "cyan", "blue", "magenta", "neutral")

_NS_3MF_CORE_CANDIDATES = (
    "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
    "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel",
)
_NS_3MF_REL_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_NS_3MF_PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"

_STEP_ENTITY_RE = re.compile(r"#(\d+)\s*=\s*([A-Z0-9_]+|\([^;]+\))")
_STEP_SCHEMA_RE = re.compile(r"\bFILE_SCHEMA\s*\(\s*\(\s*'((?:[^']|'')+)'", re.IGNORECASE)
_STEP_PRODUCT_RE = re.compile(r"\bPRODUCT\s*\(\s*'((?:[^']|'')*)'", re.IGNORECASE)


def _strip_step_comments(text: str) -> str:
    """Strip STEP /* ... */ comments while preserving '...' string literals (with '' escapes)."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                in_str = False
            i += 1
        else:
            if ch == "'":
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                if end == -1:
                    raise ValidationError("Unclosed STEP /* ... */ block comment")
                out.append(" ")
                i = end + 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _mask_step_strings(text: str) -> str:
    """Mask contents of STEP '...' string literals (respecting '' escapes) with spaces of equal length."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    out.append("  ")
                    i += 2
                    continue
                out.append("'")
                in_str = False
            elif ch in ("\n", "\r"):
                out.append(ch)
            else:
                out.append(" ")
            i += 1
        else:
            if ch == "'":
                in_str = True
            out.append(ch)
            i += 1
    return "".join(out)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_vec3(v: Any, label: str, *, nonzero: bool = False) -> tuple[float, float, float]:
    if not isinstance(v, list) or len(v) != 3:
        raise ValidationError(f"{label} must be a 3-element list, got {v!r}")
    for i, item in enumerate(v):
        if not _is_finite_number(item):
            raise ValidationError(f"{label}[{i}] must be finite number, got {item!r}")
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if nonzero and (x * x + y * y + z * z) <= 1e-12:
        raise ValidationError(f"{label} must be non-zero, got {v!r}")
    return (x, y, z)


def _check_nonempty_str(v: Any, label: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValidationError(f"{label} must be a non-empty string, got {v!r}")
    return v


# ---------------------------------------------------------------------------
# 1. SCMB Binary Mesh Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScmbMeshInfo:
    path: Path
    version: int
    vertex_count: int
    index_count: int
    triangle_count: int
    has_dfm_flags: bool
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    unique_face_id_count: int
    dfm_counts: dict[str, int]


def _parse_scmb_mesh(
    path: Path,
    *,
    require_dfm_flags: bool = False,
    allow_empty: bool = False,
) -> tuple[ScmbMeshInfo, tuple[float, ...]]:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"SCMB mesh file does not exist: {p}")
    data = p.read_bytes()
    if len(data) < 24:
        raise ValidationError(f"SCMB file too short ({len(data)} < 24 bytes): {p}")

    magic, version, vertex_count, index_count, has_dfm_raw, reserved = struct.unpack_from(
        "<4sIIIII", data, 0
    )
    if magic != b"SCMB":
        raise ValidationError(f"Invalid SCMB magic {magic!r} in {p}")
    if version != 1:
        raise ValidationError(f"Unsupported SCMB version {version} in {p}")
    if has_dfm_raw not in (0, 1):
        raise ValidationError(f"Invalid SCMB has_dfm_flags value {has_dfm_raw} in {p}")
    if require_dfm_flags and has_dfm_raw != 1:
        raise ValidationError(f"SCMB requires has_dfm_flags=1, got {has_dfm_raw} in {p}")
    if reserved != 0:
        raise ValidationError(f"SCMB reserved field must be 0, got {reserved} in {p}")
    if index_count % 3 != 0:
        raise ValidationError(
            f"SCMB index_count ({index_count}) must be divisible by 3 in {p}"
        )
    if not allow_empty and (vertex_count == 0 or index_count < 3):
        raise ValidationError(
            f"SCMB mesh must be non-empty (vertices={vertex_count}, indices={index_count}) in {p}"
        )
    if allow_empty and vertex_count > 0 and index_count == 0:
        raise ValidationError(
            f"SCMB mesh has orphaned vertices (vertices={vertex_count}, indices=0) in {p}"
        )

    tri_count = index_count // 3
    has_dfm_flags = has_dfm_raw == 1
    expected_size = (
        24
        + vertex_count * 3 * 4
        + vertex_count * 3 * 4
        + index_count * 4
        + tri_count * 4
        + (tri_count * 4 if has_dfm_flags else 0)
    )
    if len(data) != expected_size:
        raise ValidationError(
            f"SCMB byte size mismatch in {p}: expected {expected_size}, got {len(data)}"
        )

    offset = 24
    pos_floats = struct.unpack_from(f"<{vertex_count * 3}f", data, offset)
    offset += vertex_count * 3 * 4
    norm_floats = struct.unpack_from(f"<{vertex_count * 3}f", data, offset)
    offset += vertex_count * 3 * 4
    indices = struct.unpack_from(f"<{index_count}I", data, offset)
    offset += index_count * 4
    face_ids = struct.unpack_from(f"<{tri_count}I", data, offset)
    offset += tri_count * 4
    dfm_flags = (
        struct.unpack_from(f"<{tri_count}I", data, offset) if has_dfm_flags else ()
    )

    if vertex_count == 0:
        bbox_min = (0.0, 0.0, 0.0)
        bbox_max = (0.0, 0.0, 0.0)
    else:
        min_x = min_y = min_z = math.inf
        max_x = max_y = max_z = -math.inf
        for i in range(0, len(pos_floats), 3):
            x, y, z = pos_floats[i], pos_floats[i + 1], pos_floats[i + 2]
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValidationError(f"Non-finite vertex position in {p} at vertex {i // 3}")
            if x < min_x:
                min_x = x
            if y < min_y:
                min_y = y
            if z < min_z:
                min_z = z
            if x > max_x:
                max_x = x
            if y > max_y:
                max_y = y
            if z > max_z:
                max_z = z
        bbox_min = (min_x, min_y, min_z)
        bbox_max = (max_x, max_y, max_z)

    for i, val in enumerate(norm_floats):
        if not math.isfinite(val):
            raise ValidationError(f"Non-finite normal component in {p} at float {i}")

    for i, idx in enumerate(indices):
        if idx >= vertex_count:
            raise ValidationError(
                f"SCMB index out of bounds in {p}: indices[{i}]={idx} >= {vertex_count}"
            )

    dfm_counts = {
        "overhang": 0,
        "thin_wall": 0,
        "floating": 0,
        "collision": 0,
        "flagged_triangles": 0,
    }
    for tri_i, flag in enumerate(dfm_flags):
        if flag & ~0x0F:
            raise ValidationError(
                f"Invalid SCMB DFM flag bits {flag:#x} at triangle {tri_i} in {p}"
            )
        if flag:
            dfm_counts["flagged_triangles"] += 1
            if flag & 0x01:
                dfm_counts["overhang"] += 1
            if flag & 0x02:
                dfm_counts["thin_wall"] += 1
            if flag & 0x04:
                dfm_counts["floating"] += 1
            if flag & 0x08:
                dfm_counts["collision"] += 1

    info = ScmbMeshInfo(
        path=p,
        version=version,
        vertex_count=vertex_count,
        index_count=index_count,
        triangle_count=tri_count,
        has_dfm_flags=has_dfm_flags,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        unique_face_id_count=len(set(face_ids)),
        dfm_counts=dfm_counts,
    )
    return info, pos_floats


def validate_scmb_mesh(
    path: Path,
    *,
    require_dfm_flags: bool = False,
    allow_empty: bool = False,
) -> ScmbMeshInfo:
    info, _ = _parse_scmb_mesh(
        path,
        require_dfm_flags=require_dfm_flags,
        allow_empty=allow_empty,
    )
    return info


# ---------------------------------------------------------------------------
# 2. scene.json Validator
# ---------------------------------------------------------------------------

_IDENTITY_4X4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _is_identity_matrix(mat: list[Any]) -> bool:
    return len(mat) == 16 and all(
        abs(float(a) - b) <= 1e-6 for a, b in zip(mat, _IDENTITY_4X4)
    )


def _transform_positions_bbox(
    pos_floats: tuple[float, ...],
    mf: list[float],
    *,
    row_major: bool,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15 = mf
    if row_major:
        for i in range(0, len(pos_floats), 3):
            x, y, z = pos_floats[i], pos_floats[i + 1], pos_floats[i + 2]
            nx = m0 * x + m1 * y + m2 * z + m3
            ny = m4 * x + m5 * y + m6 * z + m7
            nz = m8 * x + m9 * y + m10 * z + m11
            nw = m12 * x + m13 * y + m14 * z + m15
            if abs(nw) <= 1e-12:
                raise ValidationError(
                    f"Singular transform produced zero homogeneous weight w={nw} at vertex {i // 3}"
                )
            if abs(nw - 1.0) > 1e-6:
                nx /= nw
                ny /= nw
                nz /= nw
            if nx < min_x:
                min_x = nx
            if ny < min_y:
                min_y = ny
            if nz < min_z:
                min_z = nz
            if nx > max_x:
                max_x = nx
            if ny > max_y:
                max_y = ny
            if nz > max_z:
                max_z = nz
    else:
        for i in range(0, len(pos_floats), 3):
            x, y, z = pos_floats[i], pos_floats[i + 1], pos_floats[i + 2]
            nx = m0 * x + m4 * y + m8 * z + m12
            ny = m1 * x + m5 * y + m9 * z + m13
            nz = m2 * x + m6 * y + m10 * z + m14
            nw = m3 * x + m7 * y + m11 * z + m15
            if abs(nw) <= 1e-12:
                raise ValidationError(
                    f"Singular transform produced zero homogeneous weight w={nw} at vertex {i // 3}"
                )
            if abs(nw - 1.0) > 1e-6:
                nx /= nw
                ny /= nw
                nz /= nw
            if nx < min_x:
                min_x = nx
            if ny < min_y:
                min_y = ny
            if nz < min_z:
                min_z = nz
            if nx > max_x:
                max_x = nx
            if ny > max_y:
                max_y = ny
            if nz > max_z:
                max_z = nz
    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def _bbox_matches(
    exp_min: tuple[float, float, float],
    exp_max: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    tol: float,
) -> bool:
    return all(
        abs(exp_min[k] - bmin[k]) <= tol and abs(exp_max[k] - bmax[k]) <= tol
        for k in range(3)
    )


def validate_scene_json(
    path: Path,
    check_meshes: bool = True,
    *,
    allow_empty_parts: bool = False,
) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"scene.json file does not exist: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Failed to parse scene.json {p}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"scene.json root must be a JSON object in {p}")

    req_top = {
        "schema_version",
        "project_name",
        "active_config",
        "configs",
        "printer",
        "parts",
        "joints",
        "dfm_summary",
        "collisions",
    }
    missing_top = req_top - set(data.keys())
    if missing_top:
        raise ValidationError(f"scene.json missing top-level keys {sorted(missing_top)} in {p}")

    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValidationError(
            f"scene.json schema_version must be int 1, got {data['schema_version']!r}"
        )

    _check_nonempty_str(data["project_name"], "scene.project_name")
    active_cfg = _check_nonempty_str(data["active_config"], "scene.active_config")

    configs = data["configs"]
    if not isinstance(configs, list) or not configs or not all(
        isinstance(c, str) and c.strip() for c in configs
    ):
        raise ValidationError(f"scene.configs must be non-empty list[str], got {configs!r}")
    if active_cfg not in configs:
        raise ValidationError(
            f"scene.active_config {active_cfg!r} not in configs {configs!r}"
        )

    printer = data["printer"]
    if not isinstance(printer, dict):
        raise ValidationError(f"scene.printer must be dict, got {printer!r}")
    _check_nonempty_str(printer.get("name"), "scene.printer.name")
    bed = _check_vec3(printer.get("bed"), "scene.printer.bed")
    if any(b <= 0.0 for b in bed):
        raise ValidationError(f"scene.printer.bed dimensions must be > 0, got {bed!r}")
    for key in ("nozzle", "min_wall"):
        val = printer.get(key)
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValidationError(f"scene.printer.{key} must be > 0, got {val!r}")

    parts = data["parts"]
    if not isinstance(parts, list):
        raise ValidationError(f"scene.parts must be list, got {type(parts).__name__}")
    if not allow_empty_parts and len(parts) < 1:
        raise ValidationError("scene.parts must contain at least 1 part")

    req_part_keys = {
        "id",
        "name",
        "material",
        "color",
        "printable",
        "print_orientation",
        "transform",
        "bbox",
        "volume_mm3",
        "mesh_bin",
        "semantic_tags",
    }
    part_ids: set[str] = set()
    name_to_ids: dict[str, list[str]] = {}
    scene_dir = p.parent.resolve()

    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ValidationError(f"scene.parts[{idx}] must be dict")
        missing_pk = req_part_keys - set(part.keys())
        if missing_pk:
            raise ValidationError(
                f"scene.parts[{idx}] missing keys {sorted(missing_pk)}"
            )
        pid = _check_nonempty_str(part["id"], f"scene.parts[{idx}].id")
        if pid in part_ids:
            raise ValidationError(f"Duplicate part id {pid!r} in scene.json")
        part_ids.add(pid)
        pname = _check_nonempty_str(part["name"], f"scene.parts[{idx}].name")
        name_to_ids.setdefault(pname, []).append(pid)
        _check_nonempty_str(part["material"], f"scene.parts[{idx}].material")

        color = part["color"]
        if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
            raise ValidationError(
                f"scene.parts[{idx}].color invalid hex {color!r}"
            )
        if not isinstance(part["printable"], bool):
            raise ValidationError(
                f"scene.parts[{idx}].printable must be bool, got {part['printable']!r}"
            )
        _check_vec3(part["print_orientation"], f"scene.parts[{idx}].print_orientation")

        transform = part["transform"]
        if (
            not isinstance(transform, list)
            or len(transform) != 16
            or not all(_is_finite_number(x) for x in transform)
        ):
            raise ValidationError(
                f"scene.parts[{idx}].transform must be 16 finite numbers"
            )
        mf = [float(x) for x in transform]
        if abs(mf[15]) <= 1e-12:
            raise ValidationError(
                f"scene.parts[{idx}].transform has singular homogeneous scale m[15]={mf[15]!r}"
            )
        col_major_zero_w = (
            abs(mf[3]) <= 1e-6 and abs(mf[7]) <= 1e-6 and abs(mf[11]) <= 1e-6
        )
        row_major_zero_w = (
            abs(mf[12]) <= 1e-6 and abs(mf[13]) <= 1e-6 and abs(mf[14]) <= 1e-6
        )
        if not col_major_zero_w and not row_major_zero_w:
            raise ValidationError(
                f"scene.parts[{idx}].transform must be affine (non-zero perspective terms in both row and column)"
            )

        bbox = part["bbox"]
        if not isinstance(bbox, dict):
            raise ValidationError(f"scene.parts[{idx}].bbox must be dict")
        bmin = _check_vec3(bbox.get("min"), f"scene.parts[{idx}].bbox.min")
        bmax = _check_vec3(bbox.get("max"), f"scene.parts[{idx}].bbox.max")
        for axis_i in range(3):
            if bmin[axis_i] > bmax[axis_i]:
                raise ValidationError(
                    f"scene.parts[{idx}].bbox min[{axis_i}]={bmin[axis_i]} > max={bmax[axis_i]}"
                )

        vol = part["volume_mm3"]
        if not _is_finite_number(vol) or float(vol) < 0.0:
            raise ValidationError(
                f"scene.parts[{idx}].volume_mm3 must be >= 0, got {vol!r}"
            )

        mesh_bin = _check_nonempty_str(part["mesh_bin"], f"scene.parts[{idx}].mesh_bin")
        mesh_rel = Path(mesh_bin)
        if mesh_rel.is_absolute():
            raise ValidationError(
                f"scene.parts[{idx}].mesh_bin must be relative, got {mesh_bin!r}"
            )
        mesh_path = (scene_dir / mesh_rel).resolve()
        if not mesh_path.is_relative_to(scene_dir):
            raise ValidationError(
                f"scene.parts[{idx}].mesh_bin escapes scene directory: {mesh_bin!r}"
            )

        tags = part["semantic_tags"]
        if not isinstance(tags, list):
            raise ValidationError(f"scene.parts[{idx}].semantic_tags must be list")
        for t_i, tag in enumerate(tags):
            if not isinstance(tag, dict):
                raise ValidationError(
                    f"scene.parts[{idx}].semantic_tags[{t_i}] must be dict"
                )
            kind = tag.get("kind")
            if kind not in {"face", "edge", "interface"}:
                raise ValidationError(
                    f"scene.parts[{idx}].semantic_tags[{t_i}].kind invalid: {kind!r}"
                )
            _check_nonempty_str(
                tag.get("name"), f"scene.parts[{idx}].semantic_tags[{t_i}].name"
            )
            _check_vec3(
                tag.get("center"), f"scene.parts[{idx}].semantic_tags[{t_i}].center"
            )
            if tag.get("normal") is not None:
                _check_vec3(
                    tag["normal"],
                    f"scene.parts[{idx}].semantic_tags[{t_i}].normal",
                    nonzero=True,
                )

        if check_meshes:
            mesh_info, pos_floats = _parse_scmb_mesh(mesh_path)
            max_extent = max(bmax[k] - bmin[k] for k in range(3))
            tol = max(1.0, 0.05 * max_extent)
            if _is_identity_matrix(transform):
                exp_min, exp_max = mesh_info.bbox_min, mesh_info.bbox_max
                if not _bbox_matches(exp_min, exp_max, bmin, bmax, tol):
                    raise ValidationError(
                        f"Part {pid!r} mesh bbox {exp_min}..{exp_max} "
                        f"disagrees with scene bbox {bmin}..{bmax} (tol={tol})"
                    )
            elif col_major_zero_w and row_major_zero_w:
                col_min, col_max = _transform_positions_bbox(
                    pos_floats, mf, row_major=False
                )
                if not _bbox_matches(col_min, col_max, bmin, bmax, tol):
                    row_min, row_max = _transform_positions_bbox(
                        pos_floats, mf, row_major=True
                    )
                    if not _bbox_matches(row_min, row_max, bmin, bmax, tol):
                        raise ValidationError(
                            f"Part {pid!r} mesh bbox {col_min}..{col_max} "
                            f"(or row-major {row_min}..{row_max}) "
                            f"disagrees with scene bbox {bmin}..{bmax} (tol={tol})"
                        )
            elif not col_major_zero_w and row_major_zero_w:
                exp_min, exp_max = _transform_positions_bbox(
                    pos_floats, mf, row_major=True
                )
                if not _bbox_matches(exp_min, exp_max, bmin, bmax, tol):
                    raise ValidationError(
                        f"Part {pid!r} mesh bbox {exp_min}..{exp_max} "
                        f"disagrees with scene bbox {bmin}..{bmax} (tol={tol})"
                    )
            else:
                exp_min, exp_max = _transform_positions_bbox(
                    pos_floats, mf, row_major=False
                )
                if not _bbox_matches(exp_min, exp_max, bmin, bmax, tol):
                    raise ValidationError(
                        f"Part {pid!r} mesh bbox {exp_min}..{exp_max} "
                        f"disagrees with scene bbox {bmin}..{bmax} (tol={tol})"
                    )

    joints = data["joints"]
    if not isinstance(joints, list):
        raise ValidationError("scene.joints must be list")
    req_joint_keys = {
        "id",
        "kind",
        "parent_part",
        "child_part",
        "axis_origin",
        "axis_dir",
        "range",
        "value",
    }
    joint_ids: set[str] = set()
    for idx, joint in enumerate(joints):
        if not isinstance(joint, dict):
            raise ValidationError(f"scene.joints[{idx}] must be dict")
        missing_jk = req_joint_keys - set(joint.keys())
        if missing_jk:
            raise ValidationError(
                f"scene.joints[{idx}] missing keys {sorted(missing_jk)}"
            )
        jid = _check_nonempty_str(joint["id"], f"scene.joints[{idx}].id")
        if jid in joint_ids:
            raise ValidationError(f"Duplicate joint id {jid!r} in scene.json")
        joint_ids.add(jid)
        if joint["kind"] not in {"rigid", "revolute", "linear", "cylindrical"}:
            raise ValidationError(
                f"scene.joints[{idx}].kind invalid: {joint['kind']!r}"
            )
        parent_p = _check_nonempty_str(
            joint["parent_part"], f"scene.joints[{idx}].parent_part"
        )
        child_p = _check_nonempty_str(
            joint["child_part"], f"scene.joints[{idx}].child_part"
        )

        def _resolve_joint_part(ref: str, role: str) -> str:
            if ref in part_ids:
                return ref
            if ref in name_to_ids:
                matches = name_to_ids[ref]
                if len(matches) > 1:
                    raise ValidationError(
                        f"scene.joints[{idx}].{role} {ref!r} is ambiguous across part ids {matches}"
                    )
                return matches[0]
            raise ValidationError(f"scene.joints[{idx}].{role} {ref!r} unknown")

        resolved_parent = _resolve_joint_part(parent_p, "parent_part")
        resolved_child = _resolve_joint_part(child_p, "child_part")
        if resolved_parent == resolved_child:
            raise ValidationError(
                f"scene.joints[{idx}] parent_part and child_part resolve to same part id "
                f"{resolved_parent!r} ({parent_p!r} vs {child_p!r})"
            )
        _check_vec3(joint["axis_origin"], f"scene.joints[{idx}].axis_origin")
        _check_vec3(joint["axis_dir"], f"scene.joints[{idx}].axis_dir", nonzero=True)
        jrange = joint["range"]
        if (
            not isinstance(jrange, list)
            or len(jrange) != 2
            or not _is_finite_number(jrange[0])
            or not _is_finite_number(jrange[1])
        ):
            raise ValidationError(f"scene.joints[{idx}].range must be [lo, hi]")
        lo, hi = float(jrange[0]), float(jrange[1])
        if lo > hi:
            raise ValidationError(f"scene.joints[{idx}].range lo ({lo}) > hi ({hi})")
        val = joint["value"]
        if not _is_finite_number(val) or not (lo - 1e-6 <= float(val) <= hi + 1e-6):
            raise ValidationError(
                f"scene.joints[{idx}].value {val!r} outside range [{lo}, {hi}]"
            )

    dfm_summary = data["dfm_summary"]
    if not isinstance(dfm_summary, dict):
        raise ValidationError("scene.dfm_summary must be dict")
    if not isinstance(dfm_summary.get("passed"), bool):
        raise ValidationError("scene.dfm_summary.passed must be bool")
    if not isinstance(dfm_summary.get("issues"), list):
        raise ValidationError("scene.dfm_summary.issues must be list")

    if not isinstance(data["collisions"], list):
        raise ValidationError("scene.collisions must be list")

    return data


# ---------------------------------------------------------------------------
# 3. PNG Validator (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PngInfo:
    path: Path
    width: int
    height: int
    bit_depth: int
    color_type: int
    interlace_method: int
    pixel_count: int
    luma_mean: float
    luma_std_dev: float
    channel_std_devs: tuple[float, float, float]
    distinct_colors: int
    hue_counts: dict[str, int]
    hue_fractions: dict[str, float]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(
    raw: bytes,
    offset: int,
    sub_w: int,
    sub_h: int,
    channels: int,
    bit_depth: int,
) -> tuple[list[bytes], int]:
    row_bytes = (sub_w * channels * bit_depth + 7) // 8
    bpp = max(1, (channels * bit_depth) // 8)
    needed = sub_h * (1 + row_bytes)
    if offset + needed > len(raw):
        raise ValidationError(
            f"Decompressed PNG stream truncated: need {offset + needed}, got {len(raw)}"
        )

    rows: list[bytes] = []
    prev = bytearray(row_bytes)
    for _ in range(sub_h):
        ftype = raw[offset]
        offset += 1
        scan = raw[offset : offset + row_bytes]
        offset += row_bytes
        recon = bytearray(row_bytes)
        if ftype == 0:
            recon[:] = scan
        elif ftype == 1:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(row_bytes):
                recon[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev[i]
                recon[i] = (scan[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValidationError(f"Invalid PNG filter type {ftype}")
        rows.append(bytes(recon))
        prev = recon

    return rows, offset


def _decode_row_rgb(
    row: bytes,
    width: int,
    color_type: int,
    bit_depth: int,
    palette: list[tuple[int, int, int]] | None,
) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    if color_type == 3:
        assert palette is not None
        num_pal = len(palette)
        mask = (1 << bit_depth) - 1
        per_byte = 8 // bit_depth
        for x in range(width):
            byte_i = x // per_byte
            shift = 8 - bit_depth * ((x % per_byte) + 1)
            idx = (row[byte_i] >> shift) & mask
            if idx >= num_pal:
                raise ValidationError(
                    f"PNG palette index {idx} out of range (len={num_pal})"
                )
            out.append(palette[idx])
        return out

    if color_type == 0:
        if bit_depth == 16:
            for x in range(width):
                g = row[2 * x]
                out.append((g, g, g))
        elif bit_depth == 8:
            for x in range(width):
                g = row[x]
                out.append((g, g, g))
        else:
            mask = (1 << bit_depth) - 1
            per_byte = 8 // bit_depth
            scale = 255 // mask
            for x in range(width):
                byte_i = x // per_byte
                shift = 8 - bit_depth * ((x % per_byte) + 1)
                g = ((row[byte_i] >> shift) & mask) * scale
                out.append((g, g, g))
        return out

    if color_type == 4:
        step = 2 if bit_depth == 8 else 4
        for x in range(width):
            g = row[x * step]
            out.append((g, g, g))
        return out

    if color_type == 2:
        if bit_depth == 8:
            for x in range(width):
                i = x * 3
                out.append((row[i], row[i + 1], row[i + 2]))
        else:
            for x in range(width):
                i = x * 6
                out.append((row[i], row[i + 2], row[i + 4]))
        return out

    if color_type == 6:
        if bit_depth == 8:
            for x in range(width):
                i = x * 4
                out.append((row[i], row[i + 1], row[i + 2]))
        else:
            for x in range(width):
                i = x * 8
                out.append((row[i], row[i + 2], row[i + 4]))
        return out

    raise ValidationError(f"Unsupported PNG color_type={color_type}")


def _classify_hue(r: int, g: int, b: int) -> str:
    mx = max(r, g, b)
    mn = min(r, g, b)
    chroma = mx - mn
    if chroma < 35 or mx < 40:
        return "neutral"
    if mx == r:
        hue_deg = (60.0 * ((g - b) / chroma)) % 360.0
    elif mx == g:
        hue_deg = 60.0 * (((b - r) / chroma) + 2.0)
    else:
        hue_deg = 60.0 * (((r - g) / chroma) + 4.0)

    if hue_deg < 22.0 or hue_deg >= 338.0:
        return "red"
    if hue_deg < 70.0:
        return "amber"
    if hue_deg < 165.0:
        return "green"
    if hue_deg < 200.0:
        return "cyan"
    if hue_deg < 265.0:
        return "blue"
    return "magenta"


def validate_png(
    path: Path,
    min_width: int = 64,
    min_height: int = 64,
    require_variance: bool = True,
    *,
    min_std_dev: float = 1.0,
    required_hues: list[str] | tuple[str, ...] | None = None,
    min_hue_fraction: float = 0.0005,
) -> PngInfo:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"PNG file does not exist: {p}")
    data = p.read_bytes()
    if len(data) < 8 or data[:8] != _PNG_SIG:
        raise ValidationError(f"Invalid PNG signature in {p}")

    pos = 8
    ihdr_parsed = False
    saw_iend = False
    saw_plte = False
    saw_trns = False
    width = height = bit_depth = color_type = interlace = 0
    palette: list[tuple[int, int, int]] | None = None
    idat_chunks: list[bytes] = []
    idat_finished = False

    while pos < len(data):
        if pos + 12 > len(data):
            raise ValidationError(f"Truncated PNG chunk header at offset {pos} in {p}")
        length, ctype = struct.unpack_from(">I4s", data, pos)
        pos += 8
        if pos + length + 4 > len(data):
            raise ValidationError(
                f"Truncated PNG chunk {ctype!r} payload at offset {pos} in {p}"
            )
        cdata = data[pos : pos + length]
        pos += length
        expected_crc = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        actual_crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValidationError(
                f"PNG CRC mismatch on chunk {ctype!r} in {p}: "
                f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )

        if not ihdr_parsed:
            if ctype != b"IHDR" or length != 13:
                raise ValidationError(f"First PNG chunk must be 13-byte IHDR, got {ctype!r}")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", cdata
            )
            if width <= 0 or height <= 0:
                raise ValidationError(f"Invalid PNG dimensions {width}x{height} in {p}")
            if width < min_width or height < min_height:
                raise ValidationError(
                    f"PNG dimensions {width}x{height} below minimum {min_width}x{min_height} in {p}"
                )
            if comp != 0 or flt != 0 or interlace not in (0, 1):
                raise ValidationError(
                    f"Unsupported PNG IHDR flags comp={comp}, flt={flt}, interlace={interlace}"
                )
            if color_type not in _VALID_PNG_DEPTHS or bit_depth not in _VALID_PNG_DEPTHS[color_type]:
                raise ValidationError(
                    f"Invalid PNG (color_type={color_type}, bit_depth={bit_depth}) in {p}"
                )
            ihdr_parsed = True
        elif ctype == b"IHDR":
            raise ValidationError(f"Duplicate PNG IHDR chunk in {p}")
        elif ctype == b"PLTE":
            if color_type in (0, 4):
                raise ValidationError(
                    f"PNG PLTE chunk is forbidden for color_type={color_type} in {p}"
                )
            if saw_plte:
                raise ValidationError(f"Duplicate PNG PLTE chunk in {p}")
            if idat_chunks:
                raise ValidationError(f"PNG PLTE chunk appears after IDAT in {p}")
            if saw_trns and color_type == 3:
                raise ValidationError(f"PNG PLTE chunk appears after tRNS in {p}")
            if length == 0 or length > 768 or length % 3 != 0:
                raise ValidationError(f"Invalid PNG PLTE length {length} in {p}")
            palette = [
                (cdata[i], cdata[i + 1], cdata[i + 2]) for i in range(0, length, 3)
            ]
            saw_plte = True
        elif ctype == b"tRNS":
            if saw_trns:
                raise ValidationError(f"Duplicate PNG tRNS chunk in {p}")
            if idat_chunks:
                raise ValidationError(f"PNG tRNS chunk appears after IDAT in {p}")
            if color_type in (4, 6):
                raise ValidationError(
                    f"PNG tRNS chunk is forbidden for color_type={color_type} in {p}"
                )
            if color_type == 3:
                if not saw_plte or palette is None:
                    raise ValidationError(
                        f"PNG tRNS chunk appears before PLTE in indexed PNG {p}"
                    )
                if length > len(palette):
                    raise ValidationError(
                        f"PNG tRNS length {length} exceeds PLTE entries ({len(palette)}) in {p}"
                    )
            saw_trns = True
        elif ctype == b"IDAT":
            if idat_finished:
                raise ValidationError(f"Non-consecutive PNG IDAT chunk in {p}")
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            if idat_chunks:
                idat_finished = True
            if length != 0:
                raise ValidationError(f"PNG IEND must have length 0, got {length}")
            saw_iend = True
            if pos != len(data):
                raise ValidationError(
                    f"PNG has {len(data) - pos} trailing byte(s) after IEND in {p}"
                )
            break
        else:
            if idat_chunks:
                idat_finished = True

    if not ihdr_parsed or not saw_iend:
        raise ValidationError(f"PNG missing IHDR or IEND in {p}")
    if not idat_chunks:
        raise ValidationError(f"PNG contains no IDAT chunks in {p}")
    if color_type == 3 and palette is None:
        raise ValidationError(f"Indexed PNG (color_type=3) missing PLTE chunk in {p}")

    try:
        raw = zlib.decompress(b"".join(idat_chunks))
    except zlib.error as exc:
        raise ValidationError(f"Corrupt PNG zlib IDAT stream in {p}: {exc}") from exc

    channels = _PNG_CHANNELS[color_type]
    if interlace == 0:
        row_bytes = (width * channels * bit_depth + 7) // 8
        expected_raw_len = height * (1 + row_bytes)
    else:
        expected_raw_len = 0
        for x0, y0, xstep, ystep in _ADAM7_PASSES:
            sub_w = (width - x0 + xstep - 1) // xstep if width > x0 else 0
            sub_h = (height - y0 + ystep - 1) // ystep if height > y0 else 0
            if sub_w > 0 and sub_h > 0:
                row_bytes = (sub_w * channels * bit_depth + 7) // 8
                expected_raw_len += sub_h * (1 + row_bytes)
    if len(raw) != expected_raw_len:
        raise ValidationError(
            f"Decompressed PNG stream size mismatch in {p}: "
            f"expected {expected_raw_len} bytes for {width}x{height}, got {len(raw)}"
        )

    pixels: list[tuple[int, int, int]] = [(0, 0, 0)] * (width * height)

    if interlace == 0:
        rows, used = _unfilter_scanlines(raw, 0, width, height, channels, bit_depth)
        if used != len(raw):
            raise ValidationError(
                f"Trailing decompressed bytes in PNG {p}: used {used}, total {len(raw)}"
            )
        for y, row in enumerate(rows):
            row_rgb = _decode_row_rgb(row, width, color_type, bit_depth, palette)
            start = y * width
            pixels[start : start + width] = row_rgb
    else:
        offset = 0
        for x0, y0, xstep, ystep in _ADAM7_PASSES:
            sub_w = (width - x0 + xstep - 1) // xstep if width > x0 else 0
            sub_h = (height - y0 + ystep - 1) // ystep if height > y0 else 0
            if sub_w <= 0 or sub_h <= 0:
                continue
            rows, offset = _unfilter_scanlines(raw, offset, sub_w, sub_h, channels, bit_depth)
            for sy, row in enumerate(rows):
                row_rgb = _decode_row_rgb(row, sub_w, color_type, bit_depth, palette)
                py = y0 + sy * ystep
                row_base = py * width
                for sx, rgb in enumerate(row_rgb):
                    pixels[row_base + x0 + sx * xstep] = rgb
        if offset != len(raw):
            raise ValidationError(
                f"Trailing decompressed bytes in interlaced PNG {p}: used {offset}, total {len(raw)}"
            )

    n = len(pixels)
    sum_r = sum_g = sum_b = 0.0
    sum_r2 = sum_g2 = sum_b2 = 0.0
    sum_l = sum_l2 = 0.0
    distinct_set: set[tuple[int, int, int]] = set()
    hue_counts: dict[str, int] = {h: 0 for h in _HUE_NAMES}

    for r, g, b in pixels:
        distinct_set.add((r, g, b))
        sum_r += r
        sum_g += g
        sum_b += b
        sum_r2 += r * r
        sum_g2 += g * g
        sum_b2 += b * b
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        sum_l += luma
        sum_l2 += luma * luma
        hue_counts[_classify_hue(r, g, b)] += 1

    mean_r = sum_r / n
    mean_g = sum_g / n
    mean_b = sum_b / n
    luma_mean = sum_l / n
    std_r = math.sqrt(max(0.0, (sum_r2 / n) - mean_r * mean_r))
    std_g = math.sqrt(max(0.0, (sum_g2 / n) - mean_g * mean_g))
    std_b = math.sqrt(max(0.0, (sum_b2 / n) - mean_b * mean_b))
    luma_std = math.sqrt(max(0.0, (sum_l2 / n) - luma_mean * luma_mean))
    distinct_colors = len(distinct_set)
    hue_fractions = {h: cnt / n for h, cnt in hue_counts.items()}

    if require_variance and (
        max(luma_std, std_r, std_g, std_b) < min_std_dev or distinct_colors < 2
    ):
        raise ValidationError(
            f"PNG image lacks visual variance in {p}: luma_std={luma_std:.3f}, "
            f"channel_std=({std_r:.3f}, {std_g:.3f}, {std_b:.3f}), "
            f"distinct_colors={distinct_colors}"
        )

    if required_hues:
        for hue in required_hues:
            if hue not in hue_counts:
                raise ValidationError(f"Unknown required hue {hue!r}")
            if hue_counts[hue] < 1 or hue_fractions[hue] < min_hue_fraction:
                raise ValidationError(
                    f"PNG {p} missing required hue {hue!r}: "
                    f"count={hue_counts[hue]}, frac={hue_fractions[hue]:.6f} < {min_hue_fraction}"
                )

    return PngInfo(
        path=p,
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        interlace_method=interlace,
        pixel_count=n,
        luma_mean=luma_mean,
        luma_std_dev=luma_std,
        channel_std_devs=(std_r, std_g, std_b),
        distinct_colors=distinct_colors,
        hue_counts=hue_counts,
        hue_fractions=hue_fractions,
    )


# ---------------------------------------------------------------------------
# 4. Dual-Schema 3MF Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThreeMfInfo:
    path: Path
    unit: str
    has_production_uuids: bool
    build_item_count: int
    plate_count: int
    object_count: int
    total_vertices: int
    total_triangles: int
    model_part_names: list[str]
    orca_part_names: list[str]
    prusa_part_names: list[str]
    extruders: list[int]
    filament_colours: list[str]
    filament_types: list[str]
    archive_entries: list[str]


def _normalize_part_name(raw: str) -> str:
    s = raw.strip().lower()
    for ext in (".stl", ".3mf"):
        if s.endswith(ext):
            s = s[: -len(ext)]
            break
    return s


def _split_xml_tag(tag: str) -> tuple[str, str]:
    if tag.startswith("{") and "}" in tag:
        ns, local = tag[1:].split("}", 1)
        return ns, local
    return "", tag


def _parse_model_objects(
    xml_bytes: bytes,
    label: str,
) -> tuple[str, ET.Element, dict[str, dict[str, Any]], list[str]]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValidationError(f"Malformed 3MF model XML in {label}: {exc}") from exc

    ns_core, local_root = _split_xml_tag(root.tag)
    if local_root != "model" or ns_core not in _NS_3MF_CORE_CANDIDATES:
        raise ValidationError(
            f"3MF {label} root must be <model> in core 3MF namespace, got {root.tag!r}"
        )

    resources = root.find(f"{{{ns_core}}}resources")
    if resources is None:
        raise ValidationError(f"3MF {label} missing <resources>")

    objects: dict[str, dict[str, Any]] = {}
    names: list[str] = []

    for obj in resources.findall(f"{{{ns_core}}}object"):
        oid = obj.attrib.get("id", "").strip()
        if not oid:
            raise ValidationError(f"3MF object missing id attribute in {label}")
        if oid in objects:
            raise ValidationError(f"Duplicate 3MF object id {oid!r} in {label}")
        obj_uuid = obj.attrib.get(f"{{{_NS_3MF_PROD}}}UUID", "").strip()
        if not obj_uuid:
            raise ValidationError(
                f"3MF <object id={oid!r}> missing p:UUID in {label}"
            )

        obj_name = obj.attrib.get("name", "").strip()
        if not obj_name:
            for meta in obj.findall(f"{{{ns_core}}}metadata"):
                if meta.attrib.get("name") == "Title" and (meta.text or "").strip():
                    obj_name = (meta.text or "").strip()
                    break
        if obj_name:
            names.append(obj_name)

        mesh_el = obj.find(f"{{{ns_core}}}mesh")
        comps_el = obj.find(f"{{{ns_core}}}components")
        v_count = 0
        t_count = 0
        comp_refs: list[tuple[str, str | None]] = []

        if mesh_el is not None and comps_el is not None:
            raise ValidationError(
                f"3MF object {oid!r} in {label} must not contain both <mesh> and <components>"
            )

        if mesh_el is not None:
            verts_el = mesh_el.find(f"{{{ns_core}}}vertices")
            tris_el = mesh_el.find(f"{{{ns_core}}}triangles")
            if verts_el is None or tris_el is None:
                raise ValidationError(
                    f"3MF mesh object {oid!r} missing <vertices> or <triangles> in {label}"
                )
            verts = verts_el.findall(f"{{{ns_core}}}vertex")
            tris = tris_el.findall(f"{{{ns_core}}}triangle")
            v_count = len(verts)
            t_count = len(tris)
            if v_count == 0 or t_count == 0:
                raise ValidationError(
                    f"3MF mesh object {oid!r} has empty vertices/triangles in {label}"
                )
            for v_el in verts:
                for coord in ("x", "y", "z"):
                    try:
                        val = float(v_el.attrib[coord])
                    except (KeyError, ValueError) as exc:
                        raise ValidationError(
                            f"Invalid 3MF vertex coord {coord!r} in object {oid!r}"
                        ) from exc
                    if not math.isfinite(val):
                        raise ValidationError(
                            f"Non-finite 3MF vertex coord in object {oid!r}"
                        )
            for t_el in tris:
                for vkey in ("v1", "v2", "v3"):
                    try:
                        vi = int(t_el.attrib[vkey])
                    except (KeyError, ValueError) as exc:
                        raise ValidationError(
                            f"Invalid 3MF triangle index {vkey!r} in object {oid!r}"
                        ) from exc
                    if vi < 0 or vi >= v_count:
                        raise ValidationError(
                            f"3MF triangle index {vi} out of bounds [0, {v_count}) in object {oid!r}"
                        )
        elif comps_el is not None:
            comps = comps_el.findall(f"{{{ns_core}}}component")
            if not comps:
                raise ValidationError(
                    f"3MF object {oid!r} has empty <components> in {label}"
                )
            for comp in comps:
                ref_id = comp.attrib.get("objectid", "").strip()
                if not ref_id:
                    raise ValidationError(
                        f"3MF <component> missing objectid in object {oid!r}"
                    )
                comp_uuid = comp.attrib.get(f"{{{_NS_3MF_PROD}}}UUID", "").strip()
                if not comp_uuid:
                    raise ValidationError(
                        f"3MF <component objectid={ref_id!r}> missing p:UUID in object {oid!r} ({label})"
                    )
                ext_path = comp.attrib.get(f"{{{_NS_3MF_PROD}}}path")
                comp_refs.append((ref_id, ext_path))
        else:
            raise ValidationError(
                f"3MF object {oid!r} in {label} must contain <mesh> or <components>"
            )

        objects[oid] = {
            "name": obj_name,
            "vertices": v_count,
            "triangles": t_count,
            "components": comp_refs,
            "uuid": obj_uuid,
        }

    return ns_core, root, objects, names


def validate_3mf(
    path: Path,
    expected_parts: list[str] | None = None,
    excluded_parts: list[str] | None = None,
    *,
    require_printable_attr: bool = True,
) -> ThreeMfInfo:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"3MF file does not exist: {p}")

    try:
        zf = zipfile.ZipFile(p, "r")
    except zipfile.BadZipFile as exc:
        raise ValidationError(f"Invalid 3MF ZIP archive {p}: {exc}") from exc

    with zf:
        bad_entry = zf.testzip()
        if bad_entry is not None:
            raise ValidationError(f"3MF ZIP CRC error at entry {bad_entry!r} in {p}")

        entries = zf.namelist()
        entry_set = set(entries)
        required_entries = (
            "[Content_Types].xml",
            "_rels/.rels",
            "3D/3dmodel.model",
            "Metadata/model_settings.config",
            "Metadata/project_settings.config",
            "Metadata/Slic3r_PE_model.config",
        )
        for req in required_entries:
            if req not in entry_set:
                raise ValidationError(f"3MF archive {p} missing required entry {req!r}")

        # 1. [Content_Types].xml
        try:
            ct_root = ET.fromstring(zf.read("[Content_Types].xml"))
        except ET.ParseError as exc:
            raise ValidationError(f"Malformed [Content_Types].xml in {p}: {exc}") from exc
        ct_blobs = " ".join(
            " ".join(el.attrib.values()).lower() for el in ct_root.iter()
        )
        if "3dmodel" not in ct_blobs and "model" not in ct_blobs:
            raise ValidationError(f"[Content_Types].xml missing .model content type in {p}")
        if "relationships" not in ct_blobs and "rels" not in ct_blobs:
            raise ValidationError(f"[Content_Types].xml missing .rels content type in {p}")

        # 2. _rels/.rels
        try:
            rels_root = ET.fromstring(zf.read("_rels/.rels"))
        except ET.ParseError as exc:
            raise ValidationError(f"Malformed _rels/.rels in {p}: {exc}") from exc
        found_model_rel = False
        for rel in rels_root:
            if _split_xml_tag(rel.tag)[1] != "Relationship":
                continue
            target = rel.attrib.get("Target", "").lstrip("/")
            rtype = rel.attrib.get("Type", "")
            if target == "3D/3dmodel.model" and rtype == _NS_3MF_REL_TYPE:
                found_model_rel = True
                break
        if not found_model_rel:
            raise ValidationError(
                f"_rels/.rels missing 3dmodel relationship to 3D/3dmodel.model in {p}"
            )

        # 3. 3D/3dmodel.model
        ns_core, model_root, root_objects, model_part_names = _parse_model_objects(
            zf.read("3D/3dmodel.model"), "3D/3dmodel.model"
        )
        unit = model_root.attrib.get("unit", "")
        if unit != "millimeter":
            raise ValidationError(
                f"3MF unit must be 'millimeter', got {unit!r} in {p}"
            )

        models_by_path: dict[str, dict[str, dict[str, Any]]] = {
            "3D/3dmodel.model": root_objects
        }
        total_vertices = sum(o["vertices"] for o in root_objects.values())
        total_triangles = sum(o["triangles"] for o in root_objects.values())

        tri_memo: dict[tuple[str, str], int] = {}

        def _resolve_object_triangles(
            model_path: str,
            oid: str,
            visiting: set[tuple[str, str]],
        ) -> int:
            nonlocal total_vertices, total_triangles
            node = (model_path, oid)
            if node in tri_memo:
                return tri_memo[node]
            if node in visiting:
                raise ValidationError(
                    f"3MF component reference cycle detected at {model_path} object {oid!r} in {p}"
                )
            objs = models_by_path[model_path]
            if oid not in objs:
                raise ValidationError(
                    f"3MF unknown objectid {oid!r} in {model_path}"
                )
            visiting.add(node)
            oinfo = objs[oid]
            tri_sum = int(oinfo["triangles"])
            for ref_id, ext_path in oinfo["components"]:
                if ext_path is None:
                    target_model = model_path
                else:
                    target_model = ext_path.lstrip("/")
                    if target_model not in entry_set:
                        raise ValidationError(
                            f"3MF component references missing sub-model {ext_path!r}"
                        )
                    if target_model not in models_by_path:
                        _, sub_root, sub_objs, sub_names = _parse_model_objects(
                            zf.read(target_model), target_model
                        )
                        sub_unit = sub_root.attrib.get("unit", "")
                        if sub_unit != "millimeter":
                            raise ValidationError(
                                f"3MF sub-model {target_model} unit must be 'millimeter', "
                                f"got {sub_unit!r} in {p}"
                            )
                        models_by_path[target_model] = sub_objs
                        model_part_names.extend(sub_names)
                        total_vertices += sum(o["vertices"] for o in sub_objs.values())
                        total_triangles += sum(o["triangles"] for o in sub_objs.values())
                if ref_id not in models_by_path[target_model]:
                    raise ValidationError(
                        f"3MF component references unknown objectid {ref_id!r} in {target_model}"
                    )
                tri_sum += _resolve_object_triangles(target_model, ref_id, visiting)
            visiting.remove(node)
            tri_memo[node] = tri_sum
            return tri_sum

        for oid in root_objects:
            _resolve_object_triangles("3D/3dmodel.model", oid, set())

        if total_vertices <= 0 or total_triangles <= 0:
            raise ValidationError(
                f"3MF {p} contains no mesh geometry (vertices={total_vertices}, triangles={total_triangles})"
            )

        build_el = model_root.find(f"{{{ns_core}}}build")
        if build_el is None:
            raise ValidationError(f"3MF 3D/3dmodel.model missing <build> in {p}")
        build_uuid = build_el.attrib.get(f"{{{_NS_3MF_PROD}}}UUID", "").strip()
        if not build_uuid:
            raise ValidationError(f"3MF <build> missing p:UUID in {p}")

        items = build_el.findall(f"{{{ns_core}}}item")
        if not items:
            raise ValidationError(f"3MF <build> contains no <item> elements in {p}")
        has_prod_uuids = bool(build_uuid)
        for item in items:
            ref_oid = item.attrib.get("objectid", "").strip()
            if ref_oid not in root_objects:
                raise ValidationError(
                    f"3MF <item> references unknown objectid {ref_oid!r} in {p}"
                )
            resolved_tris = _resolve_object_triangles("3D/3dmodel.model", ref_oid, set())
            if resolved_tris <= 0:
                raise ValidationError(
                    f"3MF <item objectid={ref_oid!r}> resolves to 0 mesh triangles in {p}"
                )
            item_uuid = item.attrib.get(f"{{{_NS_3MF_PROD}}}UUID", "").strip()
            if not item_uuid:
                raise ValidationError(
                    f"3MF <item objectid={ref_oid!r}> missing p:UUID in {p}"
                )
            printable_attr = item.attrib.get("printable")
            if require_printable_attr and printable_attr != "1":
                raise ValidationError(
                    f"3MF <item objectid={ref_oid!r}> must have printable='1', got {printable_attr!r}"
                )
            elif printable_attr is not None and printable_attr != "1":
                raise ValidationError(
                    f"3MF <item objectid={ref_oid!r}> has printable={printable_attr!r} != '1'"
                )

        # 4. Metadata/model_settings.config (OrcaSlicer / Bambu Studio)
        try:
            orca_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
        except ET.ParseError as exc:
            raise ValidationError(
                f"Malformed Metadata/model_settings.config XML in {p}: {exc}"
            ) from exc
        if _split_xml_tag(orca_root.tag)[1] != "config":
            raise ValidationError(
                f"Metadata/model_settings.config root must be <config>, got {orca_root.tag!r}"
            )

        orca_objects = orca_root.findall("object")
        if not orca_objects:
            raise ValidationError(
                f"Metadata/model_settings.config missing <object> elements in {p}"
            )
        orca_part_names: list[str] = []
        extruders: list[int] = []
        raw_orca_names: list[str] = []
        found_normal_part = False

        for obj in orca_objects:
            if "name" in obj.attrib:
                raw_orca_names.append(obj.attrib["name"])
            for meta in obj.findall("metadata"):
                if meta.attrib.get("key") == "name" and "value" in meta.attrib:
                    orca_part_names.append(meta.attrib["value"])
                    raw_orca_names.append(meta.attrib["value"])
                elif meta.attrib.get("key") == "extruder" and "value" in meta.attrib:
                    try:
                        ex = int(meta.attrib["value"])
                    except ValueError as exc:
                        raise ValidationError(
                            f"Invalid Orca extruder {meta.attrib['value']!r} in {p}"
                        ) from exc
                    if ex < 1:
                        raise ValidationError(f"Orca extruder must be >= 1, got {ex}")
                    extruders.append(ex)

            for part_el in obj.findall("part"):
                if part_el.attrib.get("subtype") == "normal_part":
                    found_normal_part = True
                if "name" in part_el.attrib:
                    raw_orca_names.append(part_el.attrib["name"])
                for meta in part_el.findall("metadata"):
                    if meta.attrib.get("key") == "name" and "value" in meta.attrib:
                        orca_part_names.append(meta.attrib["value"])
                        raw_orca_names.append(meta.attrib["value"])
                    elif meta.attrib.get("key") == "extruder" and "value" in meta.attrib:
                        try:
                            ex = int(meta.attrib["value"])
                        except ValueError as exc:
                            raise ValidationError(
                                f"Invalid Orca part extruder {meta.attrib['value']!r} in {p}"
                            ) from exc
                        if ex < 1:
                            raise ValidationError(
                                f"Orca part extruder must be >= 1, got {ex}"
                            )
                        extruders.append(ex)

        if not found_normal_part:
            raise ValidationError(
                f"Metadata/model_settings.config missing <part subtype='normal_part'> in {p}"
            )
        if not extruders:
            raise ValidationError(
                f"Metadata/model_settings.config missing valid 1-based extruder metadata in {p}"
            )

        plates = orca_root.findall("plate")
        has_plate_index = any(
            m.attrib.get("key") == "plater_id" or m.attrib.get("key") == "plate_index"
            for m in orca_root.findall(".//metadata")
        )
        plate_count = max(len(plates), 1 if has_plate_index else 0)
        if plate_count < 1:
            raise ValidationError(
                f"Metadata/model_settings.config missing <plate> metadata in {p}"
            )

        # 5. Metadata/project_settings.config
        try:
            proj_cfg = json.loads(
                zf.read("Metadata/project_settings.config").decode("utf-8")
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(
                f"Invalid Metadata/project_settings.config JSON in {p}: {exc}"
            ) from exc
        if not isinstance(proj_cfg, dict):
            raise ValidationError(
                f"Metadata/project_settings.config must be JSON object in {p}"
            )
        f_cols = proj_cfg.get("filament_colour")
        f_types = proj_cfg.get("filament_type")
        if (
            not isinstance(f_cols, list)
            or not f_cols
            or not all(isinstance(c, str) and _HEX_COLOR_RE.match(c) for c in f_cols)
        ):
            raise ValidationError(
                f"project_settings.config filament_colour invalid: {f_cols!r}"
            )
        if (
            not isinstance(f_types, list)
            or not f_types
            or not all(isinstance(t, str) and t.strip() for t in f_types)
        ):
            raise ValidationError(
                f"project_settings.config filament_type invalid: {f_types!r}"
            )
        if len(f_cols) != len(f_types):
            raise ValidationError(
                f"project_settings.config filament_colour ({len(f_cols)}) != "
                f"filament_type ({len(f_types)}) length"
            )
        num_filaments = len(f_cols)
        for ex in extruders:
            if ex < 1 or ex > num_filaments:
                raise ValidationError(
                    f"Orca extruder {ex} out of bounds [1, {num_filaments}] in {p}"
                )

        # 6. Metadata/Slic3r_PE_model.config (PrusaSlicer)
        try:
            prusa_root = ET.fromstring(zf.read("Metadata/Slic3r_PE_model.config"))
        except ET.ParseError as exc:
            raise ValidationError(
                f"Malformed Metadata/Slic3r_PE_model.config XML in {p}: {exc}"
            ) from exc
        if _split_xml_tag(prusa_root.tag)[1] not in {"config", "model_config"}:
            raise ValidationError(
                f"Metadata/Slic3r_PE_model.config root must be <config> or <model_config>, "
                f"got {prusa_root.tag!r} in {p}"
            )
        prusa_objects = prusa_root.findall("object")
        if not prusa_objects:
            raise ValidationError(
                f"Metadata/Slic3r_PE_model.config missing <object> elements in {p}"
            )
        prusa_part_names: list[str] = []
        raw_prusa_names: list[str] = []

        for obj in prusa_objects:
            if "name" in obj.attrib:
                raw_prusa_names.append(obj.attrib["name"])
            for meta in obj.findall("metadata"):
                if meta.attrib.get("key") == "name" and "value" in meta.attrib:
                    prusa_part_names.append(meta.attrib["value"])
                    raw_prusa_names.append(meta.attrib["value"])

            volumes = obj.findall("volume")
            if not volumes:
                raise ValidationError(
                    f"PrusaSlicer <object> missing <volume> element in {p}"
                )
            for vol in volumes:
                try:
                    fid = int(vol.attrib["firstid"])
                    lid = int(vol.attrib["lastid"])
                except (KeyError, ValueError) as exc:
                    raise ValidationError(
                        f"PrusaSlicer <volume> missing/invalid firstid/lastid in {p}"
                    ) from exc
                if not (0 <= fid <= lid < total_triangles):
                    raise ValidationError(
                        f"PrusaSlicer <volume> invalid range {fid}..{lid} "
                        f"(total_triangles={total_triangles}) in {p}"
                    )
                has_ex = False
                has_matrix = False
                for meta in vol.findall("metadata"):
                    key = meta.attrib.get("key")
                    val = meta.attrib.get("value", "")
                    if key == "name" and val:
                        prusa_part_names.append(val)
                        raw_prusa_names.append(val)
                    elif key == "extruder":
                        try:
                            ex = int(val)
                        except ValueError as exc:
                            raise ValidationError(
                                f"PrusaSlicer invalid extruder {val!r} in {p}"
                            ) from exc
                        if ex < 1 or ex > num_filaments:
                            raise ValidationError(
                                f"PrusaSlicer extruder {ex} out of bounds [1, {num_filaments}] in {p}"
                            )
                        has_ex = True
                    elif key == "matrix":
                        m_tokens = val.strip().split()
                        if len(m_tokens) != 16:
                            raise ValidationError(
                                f"PrusaSlicer <volume> matrix must have 16 floats, got {len(m_tokens)} in {p}"
                            )
                        for m_tok in m_tokens:
                            try:
                                m_val = float(m_tok)
                            except ValueError as exc:
                                raise ValidationError(
                                    f"PrusaSlicer <volume> matrix non-numeric value {m_tok!r} in {p}"
                                ) from exc
                            if not math.isfinite(m_val):
                                raise ValidationError(
                                    f"PrusaSlicer <volume> matrix non-finite value {m_tok!r} in {p}"
                                )
                        has_matrix = True
                if not has_ex:
                    raise ValidationError(
                        f"PrusaSlicer <volume> missing extruder metadata in {p}"
                    )
                if not has_matrix:
                    raise ValidationError(
                        f"PrusaSlicer <volume> missing matrix metadata in {p}"
                    )

        norm_model = {_normalize_part_name(n) for n in model_part_names if n.strip()}
        norm_orca = {_normalize_part_name(n) for n in orca_part_names if n.strip()}
        norm_prusa = {_normalize_part_name(n) for n in prusa_part_names if n.strip()}
        raw_all_names = {
            _normalize_part_name(n)
            for n in [*model_part_names, *raw_orca_names, *raw_prusa_names]
            if n.strip()
        }

        if expected_parts:
            for exp in expected_parts:
                ne = _normalize_part_name(exp)
                if ne not in norm_model:
                    raise ValidationError(
                        f"Expected part {exp!r} missing from 3D/3dmodel.model ({sorted(norm_model)})"
                    )
                if ne not in norm_orca:
                    raise ValidationError(
                        f"Expected part {exp!r} missing from model_settings.config ({sorted(norm_orca)})"
                    )
                if ne not in norm_prusa:
                    raise ValidationError(
                        f"Expected part {exp!r} missing from Slic3r_PE_model.config ({sorted(norm_prusa)})"
                    )

        if excluded_parts:
            for excl in excluded_parts:
                nx = _normalize_part_name(excl)
                if nx in norm_model or nx in norm_orca or nx in norm_prusa or nx in raw_all_names:
                    raise ValidationError(
                        f"Excluded non-printable part {excl!r} leaked into 3MF archive {p}"
                    )

        return ThreeMfInfo(
            path=p,
            unit=unit,
            has_production_uuids=has_prod_uuids,
            build_item_count=len(items),
            plate_count=plate_count,
            object_count=len(root_objects),
            total_vertices=total_vertices,
            total_triangles=total_triangles,
            model_part_names=model_part_names,
            orca_part_names=orca_part_names,
            prusa_part_names=prusa_part_names,
            extruders=extruders,
            filament_colours=f_cols,
            filament_types=f_types,
            archive_entries=entries,
        )


# ---------------------------------------------------------------------------
# 5. STEP Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepInfo:
    path: Path
    schema: str
    application_protocol: str
    entity_count: int
    solid_count: int
    face_count: int
    cartesian_point_count: int
    product_names: list[str]


def validate_step(path: Path) -> StepInfo:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"STEP file does not exist: {p}")
    try:
        text = p.read_text(encoding="utf-8", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise ValidationError(f"STEP file {p} is not valid UTF-8/ASCII: {exc}") from exc

    if not text.startswith("ISO-10303-21;") or not text.endswith("END-ISO-10303-21;"):
        raise ValidationError(
            f"STEP file {p} must start with 'ISO-10303-21;' and end with 'END-ISO-10303-21;'"
        )

    stripped_text = _strip_step_comments(text)
    masked_text = _mask_step_strings(stripped_text)

    header_m = re.search(r"\bHEADER;(.*?)\bENDSEC;", masked_text, re.DOTALL)
    if header_m is None:
        raise ValidationError(f"STEP file {p} missing HEADER; ... ENDSEC; section")
    header_body = stripped_text[header_m.start(1) : header_m.end(1)]
    masked_header = masked_text[header_m.start(1) : header_m.end(1)]

    data_m = re.compile(r"\bDATA;(.*?)\bENDSEC;", re.DOTALL).search(
        masked_text, header_m.end()
    )
    if data_m is None:
        raise ValidationError(
            f"STEP file {p} missing DATA; ... ENDSEC; section after HEADER"
        )
    data_body = stripped_text[data_m.start(1) : data_m.end(1)]
    masked_data = masked_text[data_m.start(1) : data_m.end(1)]

    for required_hdr in ("FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA"):
        if required_hdr not in masked_header:
            raise ValidationError(f"STEP header missing {required_hdr} in {p}")

    schema_m = _STEP_SCHEMA_RE.search(masked_header)
    if schema_m is None:
        raise ValidationError(f"STEP FILE_SCHEMA missing or malformed in {p}")
    schema = header_body[schema_m.start(1) : schema_m.end(1)].replace("''", "'").strip()
    schema_upper = schema.upper()
    if schema_upper.startswith("AUTOMOTIVE_DESIGN") or "AP214" in schema_upper:
        protocol = "AP214"
    elif schema_upper.startswith("CONFIG_CONTROL_DESIGN") or "AP203" in schema_upper:
        protocol = "AP203"
    elif schema_upper.startswith("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING") or "AP242" in schema_upper:
        protocol = "AP242"
    elif "STEP" in schema_upper:
        protocol = "OTHER"
    else:
        raise ValidationError(f"Unrecognized STEP FILE_SCHEMA {schema!r} in {p}")

    entities = _STEP_ENTITY_RE.findall(masked_data)
    entity_count = len(entities)
    if entity_count == 0:
        raise ValidationError(f"STEP DATA section contains zero entities in {p}")

    solid_types = {
        "MANIFOLD_SOLID_BREP",
        "BREP_WITH_VOIDS",
        "FACETED_BREP",
        "SHELL_BASED_SURFACE_MODEL",
        "CLOSED_SHELL",
        "OPEN_SHELL",
    }
    face_types = {"ADVANCED_FACE", "FACE_SURFACE"}
    solid_count = 0
    face_count = 0
    cartesian_point_count = 0

    for _, etype in entities:
        eu = etype.upper()
        if eu in solid_types:
            solid_count += 1
        elif eu in face_types:
            face_count += 1
        elif eu == "CARTESIAN_POINT":
            cartesian_point_count += 1

    if cartesian_point_count == 0 or (solid_count + face_count) == 0:
        raise ValidationError(
            f"STEP file {p} lacks B-Rep geometry "
            f"(points={cartesian_point_count}, solids={solid_count}, faces={face_count})"
        )

    product_names = [
        data_body[m.start(1) : m.end(1)].replace("''", "'")
        for m in _STEP_PRODUCT_RE.finditer(masked_data)
    ]
    return StepInfo(
        path=p,
        schema=schema,
        application_protocol=protocol,
        entity_count=entity_count,
        solid_count=solid_count,
        face_count=face_count,
        cartesian_point_count=cartesian_point_count,
        product_names=product_names,
    )


# ---------------------------------------------------------------------------
# 6. STL Validator (ASCII + Binary with solid-header disambiguation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StlInfo:
    path: Path
    format: str
    triangle_count: int
    solid_name: str
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]


def _parse_binary_stl(p: Path, data: bytes) -> StlInfo:
    if len(data) < 84:
        raise ValidationError(f"Binary STL too short ({len(data)} < 84 bytes): {p}")
    tri_count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + tri_count * 50
    if len(data) != expected:
        raise ValidationError(
            f"Binary STL size mismatch in {p}: expected {expected} for {tri_count} tris, got {len(data)}"
        )
    if tri_count == 0:
        raise ValidationError(f"Binary STL contains 0 triangles: {p}")

    header_raw = data[:80].split(b"\x00", 1)[0]
    solid_name = header_raw.decode("ascii", errors="replace").strip()

    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    for i in range(tri_count):
        vals = struct.unpack_from("<12fH", data, 84 + i * 50)
        floats = vals[:12]
        if not all(math.isfinite(f) for f in floats):
            raise ValidationError(f"Non-finite float in binary STL {p} triangle {i}")
        for vi in range(3, 12, 3):
            x, y, z = floats[vi], floats[vi + 1], floats[vi + 2]
            if x < min_x:
                min_x = x
            if y < min_y:
                min_y = y
            if z < min_z:
                min_z = z
            if x > max_x:
                max_x = x
            if y > max_y:
                max_y = y
            if z > max_z:
                max_z = z

    return StlInfo(
        path=p,
        format="binary",
        triangle_count=tri_count,
        solid_name=solid_name,
        bbox_min=(min_x, min_y, min_z),
        bbox_max=(max_x, max_y, max_z),
    )


def _parse_ascii_stl(p: Path, data: bytes) -> StlInfo:
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"ASCII STL {p} is not valid UTF-8: {exc}") from exc

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValidationError(f"ASCII STL {p} is empty")
    first_tokens = lines[0].split()
    if not first_tokens or first_tokens[0].lower() != "solid":
        raise ValidationError(f"ASCII STL {p} must start with 'solid'")

    solid_name = lines[0][5:].strip()
    solid_count = 0
    tri_count = 0
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf

    state = "BEFORE_SOLID"
    verts_in_loop = 0

    for line in lines:
        tokens = line.split()
        low_tokens = [t.lower() for t in tokens]
        if state == "BEFORE_SOLID":
            if low_tokens[0] == "solid":
                solid_count += 1
                state = "IN_SOLID"
            else:
                raise ValidationError(
                    f"Unexpected trailing STL line after endsolid: {line!r}"
                )
        elif state == "IN_SOLID":
            if len(low_tokens) >= 2 and low_tokens[0] == "facet" and low_tokens[1] == "normal":
                if len(tokens) != 5:
                    raise ValidationError(f"Malformed STL facet normal: {line!r}")
                for num_s in tokens[2:]:
                    try:
                        val = float(num_s)
                    except ValueError as exc:
                        raise ValidationError(f"Invalid normal float in STL: {line!r}") from exc
                    if not math.isfinite(val):
                        raise ValidationError(f"Non-finite normal in STL: {line!r}")
                state = "IN_FACET"
            elif low_tokens[0] == "endsolid":
                state = "BEFORE_SOLID"
            else:
                raise ValidationError(f"Unexpected STL line in solid: {line!r}")
        elif state == "IN_FACET":
            if low_tokens == ["outer", "loop"]:
                verts_in_loop = 0
                state = "IN_LOOP"
            else:
                raise ValidationError(f"Expected 'outer loop', got {line!r}")
        elif state == "IN_LOOP":
            if low_tokens[0] == "vertex":
                if len(tokens) != 4:
                    raise ValidationError(f"Malformed STL vertex: {line!r}")
                try:
                    x, y, z = float(tokens[1]), float(tokens[2]), float(tokens[3])
                except ValueError as exc:
                    raise ValidationError(f"Invalid vertex float in STL: {line!r}") from exc
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise ValidationError(f"Non-finite vertex in STL: {line!r}")
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if z < min_z:
                    min_z = z
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
                if z > max_z:
                    max_z = z
                verts_in_loop += 1
            elif low_tokens == ["endloop"]:
                if verts_in_loop != 3:
                    raise ValidationError(
                        f"ASCII STL facet loop has {verts_in_loop} vertices (expected 3)"
                    )
                state = "AFTER_LOOP"
            else:
                raise ValidationError(f"Unexpected STL line in loop: {line!r}")
        elif state == "AFTER_LOOP":
            if low_tokens == ["endfacet"]:
                tri_count += 1
                state = "IN_SOLID"
            else:
                raise ValidationError(f"Expected 'endfacet', got {line!r}")

    if solid_count < 1 or state != "BEFORE_SOLID":
        raise ValidationError(f"ASCII STL {p} missing closing 'endsolid' (state={state})")
    if tri_count == 0:
        raise ValidationError(f"ASCII STL {p} contains 0 triangles")

    return StlInfo(
        path=p,
        format="ascii",
        triangle_count=tri_count,
        solid_name=solid_name,
        bbox_min=(min_x, min_y, min_z),
        bbox_max=(max_x, max_y, max_z),
    )


def validate_stl(path: Path) -> StlInfo:
    p = Path(path)
    if not p.is_file():
        raise ValidationError(f"STL file does not exist: {p}")
    data = p.read_bytes()
    if not data:
        raise ValidationError(f"STL file is empty: {p}")

    is_bin_size = len(data) >= 84 and len(data) == 84 + struct.unpack_from("<I", data, 80)[0] * 50
    stripped = data.lstrip()
    looks_ascii = (
        b"\x00" not in data
        and stripped.lower().startswith(b"solid")
        and b"endsolid" in data.lower()
        and b"facet" in data.lower()
    )

    if is_bin_size and not looks_ascii:
        return _parse_binary_stl(p, data)
    if looks_ascii or stripped.lower().startswith(b"solid"):
        return _parse_ascii_stl(p, data)
    return _parse_binary_stl(p, data)


# ---------------------------------------------------------------------------
# 7. comments.json Validator
# ---------------------------------------------------------------------------


def validate_comments_json(
    path: Path,
    *,
    check_screenshots: bool = False,
) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise ValidationError(f"comments.json file does not exist: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Failed to parse comments.json {p}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"comments.json root must be dict in {p}")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValidationError(
            f"comments.json schema_version must be int 1, got {data.get('schema_version')!r}"
        )
    comments = data.get("comments")
    if not isinstance(comments, list):
        raise ValidationError("comments.json 'comments' must be list")

    req_keys = {
        "id",
        "status",
        "text",
        "resolution_note",
        "part_name",
        "semantic_face_tag",
        "point_xyz",
        "normal_xyz",
        "camera_state",
        "config_name",
        "joint_values",
        "screenshot_path",
        "created_at",
        "resolved_at",
    }
    seen_ids: set[int] = set()
    proj_root = p.parent.parent if p.parent.name == ".cad" else p.parent

    for idx, item in enumerate(comments):
        if not isinstance(item, dict):
            raise ValidationError(f"comments[{idx}] must be dict")
        missing = req_keys - set(item.keys())
        if missing:
            raise ValidationError(
                f"comments[{idx}] missing required keys {sorted(missing)}"
            )

        cid = item["id"]
        if type(cid) is not int or cid < 1:
            raise ValidationError(f"comments[{idx}].id must be int >= 1, got {cid!r}")
        if cid in seen_ids:
            raise ValidationError(f"Duplicate comment id {cid}")
        seen_ids.add(cid)

        status = item["status"]
        if status not in {"open", "resolved"}:
            raise ValidationError(f"comments[{idx}].status invalid: {status!r}")

        _check_nonempty_str(item["text"], f"comments[{idx}].text")
        _check_nonempty_str(item["part_name"], f"comments[{idx}].part_name")
        _check_nonempty_str(item["config_name"], f"comments[{idx}].config_name")

        ftag = item["semantic_face_tag"]
        if ftag is not None and (not isinstance(ftag, str) or not ftag.strip()):
            raise ValidationError(
                f"comments[{idx}].semantic_face_tag must be non-empty str or None, got {ftag!r}"
            )

        _check_vec3(item["point_xyz"], f"comments[{idx}].point_xyz")
        _check_vec3(item["normal_xyz"], f"comments[{idx}].normal_xyz", nonzero=True)

        cam = item["camera_state"]
        if not isinstance(cam, dict):
            raise ValidationError(f"comments[{idx}].camera_state must be dict")
        _check_vec3(cam.get("position"), f"comments[{idx}].camera_state.position")
        _check_vec3(cam.get("target"), f"comments[{idx}].camera_state.target")
        _check_vec3(cam.get("up"), f"comments[{idx}].camera_state.up", nonzero=True)
        fov = cam.get("fov")
        if not _is_finite_number(fov) or not (0.0 < float(fov) < 180.0):
            raise ValidationError(
                f"comments[{idx}].camera_state.fov must be in (0, 180), got {fov!r}"
            )

        jvals = item["joint_values"]
        if not isinstance(jvals, dict) or not all(
            isinstance(k, str) and _is_finite_number(v) for k, v in jvals.items()
        ):
            raise ValidationError(
                f"comments[{idx}].joint_values must be dict[str, float], got {jvals!r}"
            )

        spath = _check_nonempty_str(
            item["screenshot_path"], f"comments[{idx}].screenshot_path"
        )
        if not spath.lower().endswith(".png"):
            raise ValidationError(
                f"comments[{idx}].screenshot_path must end with '.png', got {spath!r}"
            )
        spath_rel = Path(spath)
        if spath_rel.is_absolute():
            raise ValidationError(
                f"comments[{idx}].screenshot_path must be relative, got {spath!r}"
            )
        proj_root_resolved = proj_root.resolve()
        shot_file = (proj_root_resolved / spath_rel).resolve()
        if not shot_file.is_relative_to(proj_root_resolved):
            raise ValidationError(
                f"comments[{idx}].screenshot_path escapes project root: {spath!r}"
            )
        if check_screenshots:
            validate_png(shot_file)

        created_at = _check_nonempty_str(
            item["created_at"], f"comments[{idx}].created_at"
        )
        try:
            datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValidationError(
                f"comments[{idx}].created_at invalid ISO-8601 {created_at!r}: {exc}"
            ) from exc

        res_note = item["resolution_note"]
        if res_note is not None and not isinstance(res_note, str):
            raise ValidationError(
                f"comments[{idx}].resolution_note must be str or None"
            )

        resolved_at = item["resolved_at"]
        if status == "open":
            if res_note is not None:
                raise ValidationError(
                    f"Open comment {cid} must have resolution_note=None, got {res_note!r}"
                )
            if resolved_at is not None:
                raise ValidationError(
                    f"Open comment {cid} must have resolved_at=None, got {resolved_at!r}"
                )
        else:
            if not isinstance(resolved_at, str) or not resolved_at.strip():
                raise ValidationError(
                    f"Resolved comment {cid} must have non-empty resolved_at"
                )
            try:
                datetime.fromisoformat(resolved_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValidationError(
                    f"comments[{idx}].resolved_at invalid ISO-8601 {resolved_at!r}: {exc}"
                ) from exc

    return data
