"""Offline self-tests verifying E2E harness validators, CLI wrapper, project factory, runner, and fixtures."""

from __future__ import annotations

import ast
import json
import math
import os
import stat
import struct
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from harness.cli import (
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
from harness.project_gen import ProjectFactory, generate_cad_toml
from harness.validators import (
    ValidationError,
    _transform_positions_bbox,
    validate_3mf,
    validate_comments_json,
    validate_png,
    validate_scene_json,
    validate_scmb_mesh,
    validate_step,
    validate_stl,
)
import run_e2e

pytestmark = pytest.mark.self_test

_E2E_ROOT = Path(__file__).resolve().parent.parent
_FIXTURES_DIR = _E2E_ROOT / "fixtures"


# ---------------------------------------------------------------------------
# Helpers for synthetic payloads
# ---------------------------------------------------------------------------


def _build_scmb_bytes(
    *,
    magic: bytes = b"SCMB",
    version: int = 1,
    positions: list[tuple[float, float, float]] | None = None,
    normals: list[tuple[float, float, float]] | None = None,
    indices: list[int] | None = None,
    face_ids: list[int] | None = None,
    dfm_flags: list[int] | None = None,
    has_dfm_flags: int = 1,
    reserved: int = 0,
    index_count_override: int | None = None,
    vertex_count_override: int | None = None,
) -> bytes:
    if positions is None:
        positions = [
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 10.0, 0.0),
            (0.0, 0.0, 10.0),
        ]
    if normals is None:
        normals = [(0.0, 0.0, 1.0)] * len(positions)
    if indices is None:
        indices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]
    if face_ids is None:
        face_ids = [1, 2, 3, 4]
    if dfm_flags is None:
        dfm_flags = [0, 1, 2, 12]

    vc = len(positions) if vertex_count_override is None else vertex_count_override
    ic = len(indices) if index_count_override is None else index_count_override

    chunks = [struct.pack("<4sIIIII", magic, version, vc, ic, has_dfm_flags, reserved)]
    for x, y, z in positions:
        chunks.append(struct.pack("<3f", x, y, z))
    for nx, ny, nz in normals:
        chunks.append(struct.pack("<3f", nx, ny, nz))
    chunks.append(struct.pack(f"<{len(indices)}I", *indices))
    chunks.append(struct.pack(f"<{len(face_ids)}I", *face_ids))
    if has_dfm_flags == 1:
        chunks.append(struct.pack(f"<{len(dfm_flags)}I", *dfm_flags))
    return b"".join(chunks)


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _encode_png(
    width: int,
    height: int,
    pixels: list[tuple[int, ...]],
    *,
    color_type: int = 2,
    bit_depth: int = 8,
    filter_type: int = 0,
    interlace: int = 0,
    palette: list[tuple[int, int, int]] | None = None,
    trns: bytes | None = None,
) -> bytes:
    def _filter_row(row: bytes, prev: bytes, ftype: int, bpp: int) -> bytes:
        out = bytearray(1 + len(row))
        out[0] = ftype
        for i, val in enumerate(row):
            left = row[i - bpp] if i >= bpp else 0
            up = prev[i]
            up_left = prev[i - bpp] if i >= bpp else 0
            if ftype == 0:
                pred = 0
            elif ftype == 1:
                pred = left
            elif ftype == 2:
                pred = up
            elif ftype == 3:
                pred = (left + up) >> 1
            elif ftype == 4:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
            else:
                pred = 0
            out[1 + i] = (val - pred) & 0xFF
        return bytes(out)

    def _pack_row(row_pixels: list[tuple[int, ...]]) -> bytes:
        if color_type == 0:
            if bit_depth == 16:
                return b"".join(struct.pack(">H", p[0]) for p in row_pixels)
            if bit_depth == 8:
                return bytes(p[0] for p in row_pixels)
            per_byte = 8 // bit_depth
            buf = bytearray()
            for i in range(0, len(row_pixels), per_byte):
                bval = 0
                for j in range(per_byte):
                    if i + j < len(row_pixels):
                        shift = 8 - bit_depth * (j + 1)
                        bval |= (row_pixels[i + j][0] & ((1 << bit_depth) - 1)) << shift
                buf.append(bval)
            return bytes(buf)
        if color_type == 3:
            per_byte = 8 // bit_depth
            buf = bytearray()
            for i in range(0, len(row_pixels), per_byte):
                bval = 0
                for j in range(per_byte):
                    if i + j < len(row_pixels):
                        shift = 8 - bit_depth * (j + 1)
                        bval |= (row_pixels[i + j][0] & ((1 << bit_depth) - 1)) << shift
                buf.append(bval)
            return bytes(buf)
        if color_type == 4:
            fmt = ">HH" if bit_depth == 16 else "BB"
            return b"".join(struct.pack(fmt, p[0], p[1]) for p in row_pixels)
        if color_type == 2:
            fmt = ">HHH" if bit_depth == 16 else "BBB"
            return b"".join(struct.pack(fmt, p[0], p[1], p[2]) for p in row_pixels)
        if color_type == 6:
            fmt = ">HHHH" if bit_depth == 16 else "BBBB"
            return b"".join(struct.pack(fmt, p[0], p[1], p[2], p[3]) for p in row_pixels)
        raise ValueError(f"Unsupported color_type {color_type}")

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bpp = max(1, (channels * bit_depth) // 8)
    raw_lines: list[bytes] = []

    if interlace == 0:
        row_bytes = (width * channels * bit_depth + 7) // 8
        prev = b"\x00" * row_bytes
        for y in range(height):
            row = _pack_row(pixels[y * width : (y + 1) * width])
            raw_lines.append(_filter_row(row, prev, filter_type, bpp))
            prev = row
    else:
        passes = (
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        )
        for x0, y0, xstep, ystep in passes:
            sub_w = (width - x0 + xstep - 1) // xstep if width > x0 else 0
            sub_h = (height - y0 + ystep - 1) // ystep if height > y0 else 0
            if sub_w <= 0 or sub_h <= 0:
                continue
            row_bytes = (sub_w * channels * bit_depth + 7) // 8
            prev = b"\x00" * row_bytes
            for sy in range(sub_h):
                py = y0 + sy * ystep
                sub_row_px = [pixels[py * width + (x0 + sx * xstep)] for sx in range(sub_w)]
                row = _pack_row(sub_row_px)
                raw_lines.append(_filter_row(row, prev, filter_type, bpp))
                prev = row

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace)
    chunks = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if palette is not None:
        chunks.append(_png_chunk(b"PLTE", b"".join(struct.pack("BBB", *c) for c in palette)))
    if trns is not None:
        chunks.append(_png_chunk(b"tRNS", trns))
    chunks.append(_png_chunk(b"IDAT", zlib.compress(b"".join(raw_lines))))
    chunks.append(_png_chunk(b"IEND", b""))
    return b"".join(chunks)


def _write_synthetic_3mf(
    out_path: Path,
    *,
    core_ns: str = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
    unit: str = "millimeter",
    include_build_uuid: bool = True,
    include_item_uuid: bool = True,
    printable_attr: str | None = "1",
    model_part_name: str = "part_a",
    orca_part_name: str = "part_a",
    prusa_part_name: str = "part_a",
    missing_entry: str | None = None,
    malformed_model_xml: bool = False,
    malformed_project_json: bool = False,
) -> None:
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '<Default Extension="config" ContentType="text/plain"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    if malformed_model_xml:
        model_xml = "<model><unclosed>"
    else:
        bu = 'p:UUID="00000000-0000-4000-8000-000000000001"' if include_build_uuid else ""
        iu = 'p:UUID="22222222-2222-4222-8222-222222222222"' if include_item_uuid else ""
        pa = f'printable="{printable_attr}"' if printable_attr is not None else ""
        model_xml = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<model unit="{unit}" xmlns="{core_ns}" '
            f'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            f"<resources>"
            f'<object id="1" type="model" name="{model_part_name}" p:UUID="11111111-1111-4111-8111-111111111111">'
            f"<mesh><vertices>"
            f'<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            f'<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            f"</vertices><triangles>"
            f'<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            f'<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            f"</triangles></mesh></object></resources>"
            f"<build {bu}><item objectid=\"1\" {iu} {pa}/></build>"
            f"</model>"
        )

    orca_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<config><object id="1"><metadata key="name" value="{orca_part_name}"/>'
        f'<part id="1" subtype="normal_part"><metadata key="name" value="{orca_part_name}"/>'
        '<metadata key="extruder" value="1"/></part></object>'
        '<plate><metadata key="plater_id" value="1"/></plate></config>'
    )
    proj_json = (
        "{bad json"
        if malformed_project_json
        else json.dumps({"filament_colour": ["#2B6CB0"], "filament_type": ["PLA"]})
    )
    prusa_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<model_config><object id="1" instances_count="1">'
        f'<metadata type="object" key="name" value="{prusa_part_name}"/>'
        f'<volume firstid="0" lastid="3">'
        f'<metadata type="volume" key="name" value="{prusa_part_name}"/>'
        f'<metadata type="volume" key="extruder" value="1"/>'
        f'<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
        f"</volume></object></model_config>"
    )

    files = {
        "[Content_Types].xml": content_types,
        "_rels/.rels": rels,
        "3D/3dmodel.model": model_xml,
        "Metadata/model_settings.config": orca_xml,
        "Metadata/project_settings.config": proj_json,
        "Metadata/Slic3r_PE_model.config": prusa_xml,
    }
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            if name != missing_entry:
                zf.writestr(name, content)


def _valid_scene_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "project_name": "demo_proj",
        "active_config": "default",
        "configs": ["default", "open"],
        "printer": {
            "name": "bambu_p1s",
            "bed": [256.0, 256.0, 256.0],
            "nozzle": 0.4,
            "min_wall": 0.8,
        },
        "parts": [
            {
                "id": "base",
                "name": "base",
                "material": "PLA",
                "color": "#2B6CB0",
                "printable": True,
                "print_orientation": [0.0, 0.0, 0.0],
                "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                "bbox": {"min": [0.0, 0.0, 0.0], "max": [10.0, 10.0, 10.0]},
                "volume_mm3": 166.67,
                "mesh_bin": "meshes/base.bin",
                "semantic_tags": [
                    {
                        "kind": "face",
                        "name": "bed_bottom",
                        "center": [5.0, 5.0, 0.0],
                        "normal": [0.0, 0.0, -1.0],
                    }
                ],
            },
            {
                "id": "ref_screw",
                "name": "ref_screw",
                "material": "Steel",
                "color": "#A0AEC0",
                "printable": False,
                "print_orientation": [0.0, 0.0, 0.0],
                "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                "bbox": {"min": [0.0, 0.0, 0.0], "max": [10.0, 10.0, 10.0]},
                "volume_mm3": 100.0,
                "mesh_bin": "meshes/ref_screw.bin",
                "semantic_tags": [],
            },
        ],
        "joints": [
            {
                "id": "hinge",
                "kind": "revolute",
                "parent_part": "base",
                "child_part": "ref_screw",
                "axis_origin": [0.0, 10.0, 10.0],
                "axis_dir": [1.0, 0.0, 0.0],
                "range": [0.0, 90.0],
                "value": 15.0,
            }
        ],
        "dfm_summary": {"passed": True, "issues": []},
        "collisions": [],
    }


def _valid_comments_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "comments": [
            {
                "id": 1,
                "status": "open",
                "text": "Wall too thin near port",
                "resolution_note": None,
                "part_name": "base",
                "semantic_face_tag": "usb_wall",
                "point_xyz": [1.0, 2.0, 3.0],
                "normal_xyz": [0.0, -1.0, 0.0],
                "camera_state": {
                    "position": [50.0, -50.0, 40.0],
                    "target": [1.0, 2.0, 3.0],
                    "up": [0.0, 0.0, 1.0],
                    "fov": 45.0,
                },
                "config_name": "default",
                "joint_values": {"hinge": 15.0},
                "screenshot_path": ".cad/comment_shots/comment_1.png",
                "created_at": "2026-12-01T08:00:00Z",
                "resolved_at": None,
            },
            {
                "id": 2,
                "status": "resolved",
                "text": "Check clearance",
                "resolution_note": "Widened by 0.2mm",
                "part_name": "lid",
                "semantic_face_tag": None,
                "point_xyz": [0.0, 0.0, 22.0],
                "normal_xyz": [0.0, 0.0, 1.0],
                "camera_state": {
                    "position": [60.0, 60.0, 60.0],
                    "target": [0.0, 0.0, 22.0],
                    "up": [0.0, 0.0, 1.0],
                    "fov": 45.0,
                },
                "config_name": "closed",
                "joint_values": {"hinge": 0.0},
                "screenshot_path": ".cad/comment_shots/comment_2.png",
                "created_at": "2026-12-01T08:05:00Z",
                "resolved_at": "2026-12-01T08:15:00Z",
            },
        ],
    }


# ---------------------------------------------------------------------------
# 1. Validators — Valid & Corrupt/Boundary Payloads
# ---------------------------------------------------------------------------


def test_scmb_valid_with_and_without_dfm_flags(tmp_path: Path) -> None:
    with_dfm = tmp_path / "with_dfm.bin"
    with_dfm.write_bytes(_build_scmb_bytes(has_dfm_flags=1, dfm_flags=[0, 1, 2, 12]))
    info = validate_scmb_mesh(with_dfm, require_dfm_flags=True)
    assert info.vertex_count == 4
    assert info.index_count == 12
    assert info.triangle_count == 4
    assert info.has_dfm_flags is True
    assert info.bbox_min == (0.0, 0.0, 0.0)
    assert info.bbox_max == (10.0, 10.0, 10.0)
    assert info.unique_face_id_count == 4
    assert info.dfm_counts == {
        "overhang": 1,
        "thin_wall": 1,
        "floating": 1,
        "collision": 1,
        "flagged_triangles": 3,
    }

    no_dfm = tmp_path / "no_dfm.bin"
    no_dfm.write_bytes(_build_scmb_bytes(has_dfm_flags=0))
    info2 = validate_scmb_mesh(no_dfm, require_dfm_flags=False)
    assert info2.has_dfm_flags is False
    with pytest.raises(ValidationError):
        validate_scmb_mesh(no_dfm, require_dfm_flags=True)


@pytest.mark.parametrize(
    "case_name,payload",
    [
        ("empty_file", b""),
        ("truncated_header", b"SCMB\x01\x00\x00\x00"),
        ("bad_magic", _build_scmb_bytes(magic=b"NOPE")),
        ("bad_version", _build_scmb_bytes(version=2)),
        ("nonzero_reserved", _build_scmb_bytes(reserved=1)),
        ("bad_index_mod3", _build_scmb_bytes(indices=[0, 1], face_ids=[0], dfm_flags=[0])),
        ("zero_vertices", _build_scmb_bytes(positions=[], normals=[], indices=[], face_ids=[], dfm_flags=[])),
        ("trailing_byte", _build_scmb_bytes() + b"\x00"),
        ("truncated_payload", _build_scmb_bytes()[:-1]),
        (
            "nan_position",
            _build_scmb_bytes(
                positions=[(float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
            ),
        ),
        (
            "inf_normal",
            _build_scmb_bytes(
                normals=[(float("inf"), 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
            ),
        ),
        ("index_oob", _build_scmb_bytes(indices=[0, 2, 99, 0, 1, 3, 1, 2, 3, 2, 0, 3])),
        ("invalid_dfm_bit", _build_scmb_bytes(dfm_flags=[0, 0x10, 0, 0])),
    ],
)
def test_scmb_invalid_cases(tmp_path: Path, case_name: str, payload: bytes) -> None:
    p = tmp_path / f"{case_name}.bin"
    p.write_bytes(payload)
    with pytest.raises(ValidationError):
        validate_scmb_mesh(p)


def test_scene_json_valid_with_meshes(tmp_path: Path) -> None:
    meshes_dir = tmp_path / "meshes"
    meshes_dir.mkdir()
    raw_bin = _build_scmb_bytes()
    (meshes_dir / "base.bin").write_bytes(raw_bin)
    (meshes_dir / "ref_screw.bin").write_bytes(raw_bin)
    scene_file = tmp_path / "scene.json"
    scene_file.write_text(json.dumps(_valid_scene_dict()), encoding="utf-8")

    parsed = validate_scene_json(scene_file, check_meshes=True)
    assert parsed["project_name"] == "demo_proj"
    assert len(parsed["parts"]) == 2


def _mutate_scene(mutator: Any) -> dict[str, Any]:
    d = _valid_scene_dict()
    mutator(d)
    return d


@pytest.mark.parametrize(
    "case_name,mutator",
    [
        ("schema_v2", lambda d: d.__setitem__("schema_version", 2)),
        ("schema_bool", lambda d: d.__setitem__("schema_version", True)),
        ("missing_key", lambda d: d.pop("collisions")),
        ("bad_active_cfg", lambda d: d.__setitem__("active_config", "missing")),
        ("dup_part_id", lambda d: d["parts"][1].__setitem__("id", "base")),
        ("bad_color", lambda d: d["parts"][0].__setitem__("color", "blue")),
        (
            "bad_bbox",
            lambda d: d["parts"][0].__setitem__("bbox", {"min": [10, 0, 0], "max": [5, 10, 10]}),
        ),
        ("neg_vol", lambda d: d["parts"][0].__setitem__("volume_mm3", -1.0)),
        ("unknown_joint_part", lambda d: d["joints"][0].__setitem__("child_part", "ghost")),
        ("self_joint", lambda d: d["joints"][0].__setitem__("child_part", "base")),
        ("zero_axis", lambda d: d["joints"][0].__setitem__("axis_dir", [0.0, 0.0, 0.0])),
        ("joint_oob", lambda d: d["joints"][0].__setitem__("value", 120.0)),
    ],
)
def test_scene_json_invalid_cases(tmp_path: Path, case_name: str, mutator: Any) -> None:
    scene_file = tmp_path / f"{case_name}.json"
    scene_file.write_text(json.dumps(_mutate_scene(mutator)), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(scene_file, check_meshes=False)


def test_scene_json_missing_mesh_bin(tmp_path: Path) -> None:
    scene_file = tmp_path / "scene.json"
    scene_file.write_text(json.dumps(_valid_scene_dict()), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(scene_file, check_meshes=True)


@pytest.mark.parametrize(
    "color_type,bit_depth,filter_type,interlace",
    [
        (2, 8, 0, 0),
        (2, 8, 1, 0),
        (2, 8, 2, 0),
        (2, 8, 3, 0),
        (2, 8, 4, 0),
        (6, 8, 4, 0),
        (6, 16, 1, 0),
        (0, 8, 0, 0),
        (0, 16, 2, 0),
        (4, 8, 0, 0),
        (3, 8, 0, 0),
        (2, 8, 4, 1),  # Adam7 interlaced
    ],
)
def test_png_valid_formats_and_filters(
    tmp_path: Path,
    color_type: int,
    bit_depth: int,
    filter_type: int,
    interlace: int,
) -> None:
    w, h = 64, 64
    palette = None
    trns = None
    pixels: list[tuple[int, ...]] = []
    for y in range(h):
        for x in range(w):
            is_hi = (x + y) % 2 == 0
            if color_type == 0:
                val = 60000 if (is_hi and bit_depth == 16) else (1000 if bit_depth == 16 else (220 if is_hi else 30))
                pixels.append((val,))
            elif color_type == 4:
                pixels.append((220 if is_hi else 30, 255))
            elif color_type == 3:
                pixels.append((0 if is_hi else 1,))
            elif color_type == 2:
                v = 60000 if (is_hi and bit_depth == 16) else (2000 if bit_depth == 16 else (220 if is_hi else 25))
                pixels.append((v, 20, 20))
            elif color_type == 6:
                v = 60000 if (is_hi and bit_depth == 16) else (2000 if bit_depth == 16 else (220 if is_hi else 25))
                pixels.append((v, 20, 20, 255))
    if color_type == 3:
        palette = [(220, 40, 40), (30, 180, 70)]
        trns = b"\xff\xff"

    png_file = tmp_path / f"ct{color_type}_bd{bit_depth}_f{filter_type}_i{interlace}.png"
    png_file.write_bytes(
        _encode_png(
            w,
            h,
            pixels,
            color_type=color_type,
            bit_depth=bit_depth,
            filter_type=filter_type,
            interlace=interlace,
            palette=palette,
            trns=trns,
        )
    )
    info = validate_png(png_file)
    assert info.width == 64
    assert info.height == 64
    assert info.distinct_colors >= 2
    assert info.luma_std_dev >= 1.0


def test_png_overlay_and_diff_hues(tmp_path: Path) -> None:
    w, h = 64, 64
    pixels: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            if y < 16:
                pixels.append((220, 20, 20))  # red
            elif y < 32:
                pixels.append((230, 170, 20))  # amber
            elif y < 48:
                pixels.append((30, 200, 60))  # green
            else:
                pixels.append((200, 200, 200))  # neutral

    p = tmp_path / "diff_overlay.png"
    p.write_bytes(_encode_png(w, h, pixels, color_type=2, bit_depth=8))
    info = validate_png(p, required_hues=["red", "amber", "green"])
    assert info.hue_fractions["red"] > 0.2
    assert info.hue_fractions["amber"] > 0.2
    assert info.hue_fractions["green"] > 0.2

    with pytest.raises(ValidationError):
        validate_png(p, required_hues=["blue"])


def test_png_invalid_cases(tmp_path: Path) -> None:
    w, h = 64, 64
    valid_bytes = _encode_png(
        w,
        h,
        [((220, 20, 20) if (i % 2 == 0) else (20, 20, 220)) for i in range(w * h)],
    )

    bad_magic = tmp_path / "bad_magic.png"
    bad_magic.write_bytes(b"NOTPNG" + valid_bytes[6:])
    with pytest.raises(ValidationError):
        validate_png(bad_magic)

    bad_crc = tmp_path / "bad_crc.png"
    ba = bytearray(valid_bytes)
    ba[29] ^= 0xFF  # corrupt IHDR CRC
    bad_crc.write_bytes(bytes(ba))
    with pytest.raises(ValidationError):
        validate_png(bad_crc)

    too_small = tmp_path / "small.png"
    too_small.write_bytes(_encode_png(32, 32, [(0, 0, 0) if i % 2 else (255, 255, 255) for i in range(32 * 32)]))
    with pytest.raises(ValidationError):
        validate_png(too_small, min_width=64, min_height=64)

    uniform = tmp_path / "uniform.png"
    uniform.write_bytes(_encode_png(64, 64, [(128, 128, 128)] * (64 * 64)))
    with pytest.raises(ValidationError):
        validate_png(uniform, require_variance=True)
    info_u = validate_png(uniform, require_variance=False)
    assert info_u.distinct_colors == 1


@pytest.mark.parametrize(
    "core_ns",
    [
        "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
        "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel",
    ],
)
def test_3mf_valid_dual_schema_both_core_namespaces(tmp_path: Path, core_ns: str) -> None:
    p = tmp_path / "valid.3mf"
    _write_synthetic_3mf(p, core_ns=core_ns)
    info = validate_3mf(p, expected_parts=["part_a"], excluded_parts=["pcb"])
    assert info.unit == "millimeter"
    assert info.has_production_uuids is True
    assert info.build_item_count == 1
    assert info.plate_count == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"missing_entry": "Metadata/Slic3r_PE_model.config"},
        {"missing_entry": "Metadata/model_settings.config"},
        {"missing_entry": "Metadata/project_settings.config"},
        {"unit": "inch"},
        {"include_build_uuid": False},
        {"include_item_uuid": False},
        {"printable_attr": "0"},
        {"printable_attr": None},
        {"malformed_model_xml": True},
        {"malformed_project_json": True},
        {"prusa_part_name": "wrong_name"},
        {"orca_part_name": "pcb"},
    ],
)
def test_3mf_invalid_cases(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    p = tmp_path / "bad.3mf"
    _write_synthetic_3mf(p, **kwargs)
    with pytest.raises(ValidationError):
        validate_3mf(p, expected_parts=["part_a"], excluded_parts=["pcb"])


def test_step_valid_protocols_and_invalid(tmp_path: Path) -> None:
    base_step = (_FIXTURES_DIR / "assets" / "valid_box.step").read_text(encoding="utf-8")
    for proto, schema in (
        ("AP214", "AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 1 }"),
        ("AP203", "CONFIG_CONTROL_DESIGN"),
        ("AP242", "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF"),
    ):
        p = tmp_path / f"{proto}.step"
        p.write_text(
            base_step.replace("AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 1 }", schema),
            encoding="utf-8",
        )
        info = validate_step(p)
        assert info.application_protocol == proto
        assert info.face_count == 6
        assert info.solid_count >= 1

    no_geom = tmp_path / "no_geom.step"
    no_geom.write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('x'),'2;1');\n"
        "FILE_NAME('x','','','','','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\n"
        "DATA;\n#1 = PRODUCT('x','x','',());\nENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        validate_step(no_geom)


def test_stl_valid_and_solid_header_binary_and_invalid(tmp_path: Path) -> None:
    ascii_info = validate_stl(_FIXTURES_DIR / "assets" / "valid_box_ascii.stl")
    assert ascii_info.format == "ascii"
    assert ascii_info.triangle_count == 12

    bin_bytes = (_FIXTURES_DIR / "assets" / "valid_box_binary.stl").read_bytes()
    solid_hdr_bin = tmp_path / "solid_hdr.stl"
    # Binary STL whose 80-byte header starts with b"solid" must still parse cleanly as binary
    solid_hdr_bin.write_bytes(b"solid binary_mesh".ljust(80, b"\x00") + bin_bytes[80:])
    info = validate_stl(solid_hdr_bin)
    assert info.format == "binary"
    assert info.triangle_count == 12

    empty_stl = tmp_path / "empty.stl"
    empty_stl.write_bytes(b"")
    with pytest.raises(ValidationError):
        validate_stl(empty_stl)

    bad_ascii = tmp_path / "bad_ascii.stl"
    bad_ascii.write_text("solid x\n  facet normal 0 0 1\n    outer loop\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_stl(bad_ascii)


def test_comments_json_valid_and_invalid(tmp_path: Path) -> None:
    cad_dir = tmp_path / ".cad"
    shots_dir = cad_dir / "comment_shots"
    shots_dir.mkdir(parents=True)

    px = [((220, 20, 20) if i % 2 else (40, 40, 200)) for i in range(64 * 64)]
    png_bytes = _encode_png(64, 64, px)
    (shots_dir / "comment_1.png").write_bytes(png_bytes)
    (shots_dir / "comment_2.png").write_bytes(png_bytes)

    cfile = cad_dir / "comments.json"
    cfile.write_text(json.dumps(_valid_comments_dict()), encoding="utf-8")
    parsed = validate_comments_json(cfile, check_screenshots=True)
    assert len(parsed["comments"]) == 2

    # Open comment with resolved_at set must fail
    bad_open = _valid_comments_dict()
    bad_open["comments"][0]["resolved_at"] = "2026-12-01T09:00:00Z"
    cfile.write_text(json.dumps(bad_open), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile)

    # Resolved comment missing resolved_at must fail
    bad_res = _valid_comments_dict()
    bad_res["comments"][1]["resolved_at"] = None
    cfile.write_text(json.dumps(bad_res), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile)

    # Bool disguised as number in point_xyz must fail
    bad_bool = _valid_comments_dict()
    bad_bool["comments"][0]["point_xyz"] = [True, 0.0, 0.0]
    cfile.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile)


# ---------------------------------------------------------------------------
# 2. CliResult / SubcadCli / assert_envelope
# ---------------------------------------------------------------------------


def test_assert_envelope_module_and_staticmethod() -> None:
    ok_res = CliResult(
        exit_code=EXIT_OK,
        stdout='{"ok": true, "command": "build", "data": {"parts": 3}, "error": null}',
        stderr="",
        json_data={"ok": True, "command": "build", "data": {"parts": 3}, "error": None},
        command=["subcad", "build", "--json"],
    )
    env1 = assert_envelope(ok_res, command="build", ok=True)
    env2 = SubcadCli.assert_envelope(ok_res, command="build", ok=True)
    assert env1 == env2

    err_res = CliResult(
        exit_code=EXIT_SANDBOX,
        stdout="",
        stderr="",
        json_data={
            "ok": False,
            "command": "build",
            "data": None,
            "error": {
                "code": "SANDBOX_TIMEOUT",
                "message": "CPU timeout exceeded",
                "file": "main.py",
                "line": 10,
                "traceback": None,
            },
        },
    )
    assert_envelope(err_res, command="build", ok=False)
    assert_exit_code(err_res, (EXIT_FAIL, EXIT_SANDBOX))

    # Negative envelope assertions
    with pytest.raises(AssertionError):
        assert_envelope(CliResult(0, "plain text", "", None))
    with pytest.raises(AssertionError):
        assert_envelope(ok_res, command="check")
    with pytest.raises(AssertionError):
        assert_envelope(ok_res, ok=False)
    with pytest.raises(AssertionError):
        assert_envelope(
            CliResult(
                0,
                "",
                "",
                {"ok": True, "command": "build", "data": None, "error": {"code": "X", "message": "Y"}},
            )
        )


def test_subcad_cli_mock_binary_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mock_bin = tmp_path / "mock_subcad"
    mock_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, time\n"
        "cmd = sys.argv[1] if len(sys.argv) > 1 else 'help'\n"
        "if cmd == 'sleep':\n"
        "    time.sleep(5)\n"
        "elif cmd == 'fail':\n"
        "    print(json.dumps({'ok': False, 'command': 'check', 'data': None, "
        "'error': {'code': 'DFM_FAIL', 'message': 'overhang', 'file': None, 'line': None, 'traceback': None}}))\n"
        "    sys.exit(1)\n"
        "else:\n"
        "    print(json.dumps({'ok': True, 'command': cmd, 'data': {'cwd': sys.argv[-1]}, 'error': None}))\n",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setenv("SUBCAD_BIN", str(mock_bin))
    assert resolve_subcad_bin() == mock_bin.resolve()

    cli = SubcadCli()
    res_ok = cli.run(["build", "--json"], cwd=tmp_path, expect_exit=EXIT_OK)
    assert_envelope(res_ok, command="build", ok=True)

    res_fail = cli.run(["fail"], cwd=tmp_path, expect_exit=EXIT_FAIL)
    assert_envelope(res_fail, command="check", ok=False)

    with pytest.raises(TimeoutError):
        cli.run(["sleep"], cwd=tmp_path, timeout=0.2)

    monkeypatch.setenv("SUBCAD_BIN", str(tmp_path / "nonexistent_subcad"))
    with pytest.raises(FileNotFoundError):
        resolve_subcad_bin()


# ---------------------------------------------------------------------------
# 3. ProjectFactory
# ---------------------------------------------------------------------------


def test_project_factory_create_copy_and_git(tmp_path: Path) -> None:
    factory = ProjectFactory(base_dir=tmp_path, fixtures_dir=_FIXTURES_DIR)
    assert factory.base_dir == tmp_path.resolve()

    proj = factory.create_project(
        name="my_part",
        extra_files={"parts/helper.py": "VALUE = 42\n"},
        init_git=True,
    )
    assert (proj / ".git").is_dir()
    parsed_toml = tomllib.loads((proj / "cad.toml").read_text(encoding="utf-8"))
    assert parsed_toml["project"]["name"] == "my_part"
    ast.parse((proj / "main.py").read_text(encoding="utf-8"))
    assert (proj / "parts" / "helper.py").read_text(encoding="utf-8") == "VALUE = 42\n"

    (proj / "parts" / "helper.py").write_text("VALUE = 99\n", encoding="utf-8")
    sha = factory.commit_all(proj, message="Bump value")
    assert len(sha) == 40

    # Nested fixture copy & isolation
    dfm_copy = factory.copy_fixture("dfm_bad/overhang_gt45")
    assert (dfm_copy / "main.py").is_file()
    (dfm_copy / "main.py").write_text("# mutated copy\n", encoding="utf-8")
    assert "build_overhang_part" in (
        _FIXTURES_DIR / "dfm_bad" / "overhang_gt45" / "main.py"
    ).read_text(encoding="utf-8")

    sb_copy = factory.copy_fixture("sandbox_untrusted/cpu_loop")
    assert (sb_copy / "cad.toml").is_file()

    # Path traversal protection
    with pytest.raises(ValueError):
        factory.create_project(name="escape_test", extra_files={"../outside.txt": "bad"})
    with pytest.raises(ValueError):
        factory.copy_fixture("../self_test")

    # generate_cad_toml round-trip
    cfg = tomllib.loads(generate_cad_toml(project_name="x", cpu_timeout_secs=5))
    assert cfg["sandbox"]["cpu_timeout_secs"] == 5


# ---------------------------------------------------------------------------
# 4. run_e2e.py CLI Flags & Python >=3.11 Guard
# ---------------------------------------------------------------------------


def test_run_e2e_cli_and_python_guard() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(_E2E_ROOT / "run_e2e.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0
    for flag in ("--tier", "--self-test", "--list", "--desktop", "--no-desktop", "--junit", "--json"):
        assert flag in help_proc.stdout

    list_proc = subprocess.run(
        [sys.executable, str(_E2E_ROOT / "run_e2e.py"), "--self-test", "--list", "--json"],
        capture_output=True,
        text=True,
    )
    assert list_proc.returncode == 0, list_proc.stderr
    listed = json.loads(list_proc.stdout)
    assert listed["ok"] is True
    assert listed["mode"] == "list"
    assert listed["count"] >= 10

    bad_tier = subprocess.run(
        [sys.executable, str(_E2E_ROOT / "run_e2e.py"), "--tier", "99"],
        capture_output=True,
        text=True,
    )
    assert bad_tier.returncode == EXIT_USAGE

    # Unit test version guard helper
    msg_39 = run_e2e.check_python_and_pytest(version_info=(3, 9, 6), has_pytest=True)
    assert msg_39 is not None and ">=3.11" in msg_39
    msg_310 = run_e2e.check_python_and_pytest(version_info=(3, 10, 0), has_pytest=True)
    assert msg_310 is not None and ">=3.11" in msg_310
    msg_nop = run_e2e.check_python_and_pytest(version_info=(3, 12, 0), has_pytest=False)
    assert msg_nop is not None and "pytest" in msg_nop
    assert run_e2e.check_python_and_pytest(version_info=(3, 12, 0), has_pytest=True) is None

    # Live /usr/bin/python3 guard test with re-exec disabled
    sys_py = Path("/usr/bin/python3")
    if sys_py.exists():
        env = os.environ.copy()
        env["_SUBCAD_E2E_REEXEC"] = "1"
        guard_proc = subprocess.run(
            [str(sys_py), str(_E2E_ROOT / "run_e2e.py"), "--self-test"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert guard_proc.returncode == EXIT_USAGE
        assert ">=3.11" in guard_proc.stderr


# ---------------------------------------------------------------------------
# 5. Fixture Completeness, Syntax, TOML & Static Asset Validation
# ---------------------------------------------------------------------------


def test_fixtures_completeness_syntax_and_assets() -> None:
    expected_dfm = {
        "overhang_gt45",
        "floating_region",
        "thin_wall",
        "insufficient_bed_contact",
        "build_volume_overflow",
        "static_collision",
        "joint_sweep_collision",
    }
    expected_sandbox = {
        "network_egress",
        "fs_read_outside",
        "fs_write_outside",
        "cpu_loop",
        "ram_hog",
    }

    assert (_FIXTURES_DIR / "articulated_enclosure" / "cad.toml").is_file()
    assert (_FIXTURES_DIR / "articulated_enclosure" / "main.py").is_file()
    assert (_FIXTURES_DIR / "assets" / "generate_assets.py").is_file()

    actual_dfm = {p.name for p in (_FIXTURES_DIR / "dfm_bad").iterdir() if p.is_dir()}
    assert expected_dfm <= actual_dfm

    actual_sb = {p.name for p in (_FIXTURES_DIR / "sandbox_untrusted").iterdir() if p.is_dir()}
    assert expected_sandbox <= actual_sb

    # Every .py across fixtures/ must parse cleanly
    py_files = sorted(_FIXTURES_DIR.rglob("*.py"))
    assert len(py_files) >= 14
    for pyf in py_files:
        ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))

    # Every cad.toml across fixtures/ must parse and include required tables
    toml_files = sorted(_FIXTURES_DIR.rglob("cad.toml"))
    assert len(toml_files) == 13
    for tf in toml_files:
        parsed = tomllib.loads(tf.read_text(encoding="utf-8"))
        for table in ("project", "printer", "material", "sandbox"):
            assert table in parsed, f"{tf} missing [{table}]"

    # Static assets in fixtures/assets/
    assets = _FIXTURES_DIR / "assets"
    step_info = validate_step(assets / "valid_box.step")
    assert step_info.application_protocol == "AP214"
    assert step_info.face_count == 6

    ascii_stl = validate_stl(assets / "valid_box_ascii.stl")
    assert ascii_stl.format == "ascii"
    assert ascii_stl.triangle_count == 12
    assert ascii_stl.bbox_min == (0.0, 0.0, 0.0)
    assert ascii_stl.bbox_max == (10.0, 10.0, 10.0)

    bin_stl = validate_stl(assets / "valid_box_binary.stl")
    assert bin_stl.format == "binary"
    assert bin_stl.triangle_count == 12
    assert (assets / "valid_box_binary.stl").stat().st_size == 684

    mf_info = validate_3mf(assets / "valid_box.3mf", expected_parts=["valid_box"])
    assert mf_info.unit == "millimeter"
    assert mf_info.total_triangles == 12

    for bad_fn, validator in (
        ("corrupt.step", validate_step),
        ("corrupt.stl", validate_stl),
        ("corrupt.3mf", validate_3mf),
        ("corrupt_schema.3mf", validate_3mf),
    ):
        with pytest.raises(ValidationError):
            validator(assets / bad_fn)

    # Pure-AST static check: verify RigidJoint child pairing on .connect_to(...) calls
    joint_classes = {"RigidJoint", "RevoluteJoint", "LinearJoint", "CylindricalJoint"}
    checked_connects = 0

    def _extract_joint_subscript(node: ast.AST) -> tuple[str, str] | None:
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "joints"
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            return node.value.value.id, node.slice.value
        return None

    for pyf in py_files:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        func_joints: dict[str, dict[str, tuple[str, ast.Call]]] = {}
        func_defs: list[ast.FunctionDef] = [
            n for n in tree.body if isinstance(n, ast.FunctionDef)
        ]
        for fn in func_defs:
            jmap: dict[str, tuple[str, ast.Call]] = {}
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in joint_classes
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    jmap[node.args[0].value] = (node.func.id, node)
            func_joints[fn.name] = jmap

        for fn in func_defs:
            var_to_fn: dict[str, str] = {}
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                ):
                    var_to_fn[node.targets[0].id] = node.value.func.id

            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "connect_to"
                ):
                    parent_ref = _extract_joint_subscript(node.func.value)
                    assert parent_ref is not None, (
                        f"{pyf}:{node.lineno}: unexpected .connect_to receiver"
                    )
                    assert node.args, f"{pyf}:{node.lineno}: .connect_to missing child joint arg"
                    child_ref = _extract_joint_subscript(node.args[0])
                    assert child_ref is not None, (
                        f"{pyf}:{node.lineno}: unexpected .connect_to child arg"
                    )

                    parent_var, parent_jname = parent_ref
                    child_var, child_jname = child_ref
                    assert parent_var in var_to_fn and child_var in var_to_fn, (
                        f"{pyf}:{node.lineno}: unresolved part var in .connect_to"
                    )
                    parent_fn = var_to_fn[parent_var]
                    child_fn = var_to_fn[child_var]
                    assert parent_jname in func_joints.get(parent_fn, {}), (
                        f"{pyf}:{node.lineno}: {parent_fn} missing joint {parent_jname!r}"
                    )
                    assert child_jname in func_joints.get(child_fn, {}), (
                        f"{pyf}:{node.lineno}: {child_fn} missing joint {child_jname!r}"
                    )

                    parent_kind, _ = func_joints[parent_fn][parent_jname]
                    child_kind, child_call = func_joints[child_fn][child_jname]
                    assert child_kind == "RigidJoint", (
                        f"{pyf}:{node.lineno}: child joint {child_fn}.{child_jname!r} "
                        f"must be RigidJoint for build123d connect_to(), got {child_kind}"
                    )
                    if parent_kind == "LinearJoint":
                        for kw in child_call.keywords:
                            if kw.arg == "joint_location":
                                assert not (
                                    isinstance(kw.value, ast.Attribute)
                                    and kw.value.attr == "location"
                                ), (
                                    f"{pyf}:{child_call.lineno}: LinearJoint child RigidJoint "
                                    "must use identity-rotation Location(...), not Axis(...).location"
                                )
                    checked_connects += 1

    assert checked_connects >= 6


# ---------------------------------------------------------------------------
# 6. Regression Tests (Challenger Verification Findings)
# ---------------------------------------------------------------------------


def _write_custom_3mf(
    out_path: Path,
    *,
    model_xml: str | None = None,
    orca_xml: str | None = None,
    project_json: str | None = None,
    prusa_xml: str | None = None,
) -> None:
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '<Default Extension="config" ContentType="text/plain"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    if model_xml is None:
        model_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a" p:UUID="11111111-1111-4111-8111-111111111111">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh></object></resources>"
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        )
    if orca_xml is None:
        orca_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<config><object id="1"><metadata key="name" value="part_a"/>'
            '<part id="1" subtype="normal_part"><metadata key="name" value="part_a"/>'
            '<metadata key="extruder" value="1"/></part></object>'
            '<plate><metadata key="plater_id" value="1"/></plate></config>'
        )
    if project_json is None:
        project_json = json.dumps({"filament_colour": ["#2B6CB0"], "filament_type": ["PLA"]})
    if prusa_xml is None:
        prusa_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model_config><object id="1" instances_count="1">'
            '<metadata type="object" key="name" value="part_a"/>'
            '<volume firstid="0" lastid="3">'
            '<metadata type="volume" key="name" value="part_a"/>'
            '<metadata type="volume" key="extruder" value="1"/>'
            '<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
            "</volume></object></model_config>"
        )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", orca_xml)
        zf.writestr("Metadata/project_settings.config", project_json)
        zf.writestr("Metadata/Slic3r_PE_model.config", prusa_xml)


def test_3mf_regressions(tmp_path: Path) -> None:
    # 1. Case-insensitive excluded_parts
    p_case = tmp_path / "case_leak.3mf"
    _write_synthetic_3mf(p_case, orca_part_name="PCB")
    with pytest.raises(ValidationError):
        validate_3mf(p_case, expected_parts=["part_a"], excluded_parts=["pcb"])

    # 2. Missing <object p:UUID>
    p_no_obj_uuid = tmp_path / "no_obj_uuid.3mf"
    _write_custom_3mf(
        p_no_obj_uuid,
        model_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh></object></resources>"
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_no_obj_uuid)

    # 3. Missing <component p:UUID>
    p_no_comp_uuid = tmp_path / "no_comp_uuid.3mf"
    _write_custom_3mf(
        p_no_comp_uuid,
        model_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a" p:UUID="11111111-1111-4111-8111-111111111111">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh></object>"
            '<object id="2" type="model" name="asm" p:UUID="33333333-3333-4333-8333-333333333333">'
            '<components><component objectid="1"/></components></object></resources>'
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="2" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_no_comp_uuid)

    # 4. Component reference self-cycle & 2-node cycle
    p_cycle = tmp_path / "comp_cycle.3mf"
    _write_custom_3mf(
        p_cycle,
        model_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a" p:UUID="11111111-1111-4111-8111-111111111111">'
            '<components><component objectid="1" p:UUID="44444444-4444-4444-8444-444444444444"/></components></object>'
            '<object id="2" type="model" name="unused" p:UUID="55555555-5555-4555-8555-555555555555">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh></object></resources>"
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_cycle)

    # 5. PrusaSlicer bad root tag, non-numeric matrix, lastid OOB
    p_prusa_root = tmp_path / "prusa_bad_root.3mf"
    _write_custom_3mf(
        p_prusa_root,
        prusa_xml=(
            '<wrong_root><object id="1"><volume firstid="0" lastid="3">'
            '<metadata type="volume" key="extruder" value="1"/>'
            '<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
            "</volume></object></wrong_root>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_prusa_root)

    p_prusa_matrix = tmp_path / "prusa_bad_matrix.3mf"
    _write_custom_3mf(
        p_prusa_matrix,
        prusa_xml=(
            '<model_config><object id="1"><volume firstid="0" lastid="3">'
            '<metadata type="volume" key="name" value="part_a"/>'
            '<metadata type="volume" key="extruder" value="1"/>'
            '<metadata type="volume" key="matrix" value="not a matrix"/>'
            "</volume></object></model_config>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_prusa_matrix)

    p_prusa_lastid = tmp_path / "prusa_lastid_oob.3mf"
    _write_custom_3mf(
        p_prusa_lastid,
        prusa_xml=(
            '<model_config><object id="1"><volume firstid="0" lastid="999">'
            '<metadata type="volume" key="name" value="part_a"/>'
            '<metadata type="volume" key="extruder" value="1"/>'
            '<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
            "</volume></object></model_config>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_prusa_lastid)

    # 6. Extruder bounds against project_settings.config (Orca & Prusa)
    p_orca_ex = tmp_path / "orca_extruder_oob.3mf"
    _write_custom_3mf(
        p_orca_ex,
        orca_xml=(
            '<config><object id="1"><metadata key="name" value="part_a"/>'
            '<part id="1" subtype="normal_part"><metadata key="name" value="part_a"/>'
            '<metadata key="extruder" value="2"/></part></object>'
            '<plate><metadata key="plater_id" value="1"/></plate></config>'
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_orca_ex)

    p_prusa_ex = tmp_path / "prusa_extruder_oob.3mf"
    _write_custom_3mf(
        p_prusa_ex,
        prusa_xml=(
            '<model_config><object id="1"><volume firstid="0" lastid="3">'
            '<metadata type="volume" key="name" value="part_a"/>'
            '<metadata type="volume" key="extruder" value="2"/>'
            '<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
            "</volume></object></model_config>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_prusa_ex)

    # 7. <object> containing BOTH <mesh> and <components> forbidden by 3MF Core Spec §4.1
    p_both = tmp_path / "both_mesh_and_components.3mf"
    _write_custom_3mf(
        p_both,
        model_xml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a" p:UUID="11111111-1111-4111-8111-111111111111">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh>"
            '<components><component objectid="1" p:UUID="44444444-4444-4444-8444-444444444444"/></components>'
            "</object></resources>"
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        ),
    )
    with pytest.raises(ValidationError):
        validate_3mf(p_both)

    # 8. External sub-model (p:path) unit enforcement
    def _write_submodel_3mf(out_path: Path, sub_unit: str) -> None:
        content_types = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Default Extension="config" ContentType="text/plain"/>'
            "</Types>"
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel-1" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
            "</Relationships>"
        )
        root_model = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="asm" p:UUID="11111111-1111-4111-8111-111111111111">'
            "<components>"
            '<component objectid="1" p:path="/3D/Objects/sub.model" p:UUID="44444444-4444-4444-8444-444444444444"/>'
            "</components></object></resources>"
            '<build p:UUID="00000000-0000-4000-8000-000000000001">'
            '<item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>'
            "</build></model>"
        )
        sub_model = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<model unit="{sub_unit}" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">'
            "<resources>"
            '<object id="1" type="model" name="part_a" p:UUID="55555555-5555-4555-8555-555555555555">'
            "<mesh><vertices>"
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles>"
            '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>'
            '<triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/>'
            "</triangles></mesh></object></resources>"
            '<build p:UUID="66666666-6666-4666-8666-666666666666"/>'
            "</model>"
        )
        orca_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<config><object id="1"><metadata key="name" value="part_a"/>'
            '<part id="1" subtype="normal_part"><metadata key="name" value="part_a"/>'
            '<metadata key="extruder" value="1"/></part></object>'
            '<plate><metadata key="plater_id" value="1"/></plate></config>'
        )
        project_json = json.dumps({"filament_colour": ["#2B6CB0"], "filament_type": ["PLA"]})
        prusa_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model_config><object id="1" instances_count="1">'
            '<metadata type="object" key="name" value="part_a"/>'
            '<volume firstid="0" lastid="3">'
            '<metadata type="volume" key="name" value="part_a"/>'
            '<metadata type="volume" key="extruder" value="1"/>'
            '<metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
            "</volume></object></model_config>"
        )
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("3D/3dmodel.model", root_model)
            zf.writestr("3D/Objects/sub.model", sub_model)
            zf.writestr("Metadata/model_settings.config", orca_xml)
            zf.writestr("Metadata/project_settings.config", project_json)
            zf.writestr("Metadata/Slic3r_PE_model.config", prusa_xml)

    p_sub_ok = tmp_path / "submodel_mm.3mf"
    _write_submodel_3mf(p_sub_ok, "millimeter")
    sub_info = validate_3mf(p_sub_ok, expected_parts=["part_a"])
    assert sub_info.unit == "millimeter"
    assert sub_info.total_triangles == 4

    p_sub_inch = tmp_path / "submodel_inch.3mf"
    _write_submodel_3mf(p_sub_inch, "inch")
    with pytest.raises(ValidationError):
        validate_3mf(p_sub_inch)


def test_scene_json_regressions(tmp_path: Path) -> None:
    meshes_dir = tmp_path / "meshes"
    meshes_dir.mkdir()
    raw_bin = _build_scmb_bytes()
    (meshes_dir / "base.bin").write_bytes(raw_bin)
    (meshes_dir / "ref_screw.bin").write_bytes(raw_bin)

    # 1. Column-major non-identity transform: valid shifted bbox passes, bogus fails
    d_col = _valid_scene_dict()
    d_col["parts"][0]["transform"] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1]
    d_col["parts"][0]["bbox"] = {"min": [10.0, 0.0, 0.0], "max": [20.0, 10.0, 10.0]}
    f_col = tmp_path / "scene_col_ok.json"
    f_col.write_text(json.dumps(d_col), encoding="utf-8")
    validate_scene_json(f_col, check_meshes=True)

    d_col_bad = _valid_scene_dict()
    d_col_bad["parts"][0]["transform"] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1]
    d_col_bad["parts"][0]["bbox"] = {"min": [500.0, 500.0, 500.0], "max": [600.0, 600.0, 600.0]}
    f_col_bad = tmp_path / "scene_col_bad.json"
    f_col_bad.write_text(json.dumps(d_col_bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_col_bad, check_meshes=True)

    # 2. Row-major non-identity transform: valid shifted bbox passes, bogus fails
    d_row = _valid_scene_dict()
    d_row["parts"][0]["transform"] = [1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    d_row["parts"][0]["bbox"] = {"min": [10.0, 0.0, 0.0], "max": [20.0, 10.0, 10.0]}
    f_row = tmp_path / "scene_row_ok.json"
    f_row.write_text(json.dumps(d_row), encoding="utf-8")
    validate_scene_json(f_row, check_meshes=True)

    d_row_bad = _valid_scene_dict()
    d_row_bad["parts"][0]["transform"] = [1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    f_row_bad = tmp_path / "scene_row_bad.json"
    f_row_bad.write_text(json.dumps(d_row_bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_row_bad, check_meshes=True)

    # 3. Self-joint via id vs name
    d_self = _valid_scene_dict()
    d_self["parts"][0]["name"] = "base_display"
    d_self["joints"][0]["parent_part"] = "base"
    d_self["joints"][0]["child_part"] = "base_display"
    f_self = tmp_path / "scene_self_id_name.json"
    f_self.write_text(json.dumps(d_self), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_self, check_meshes=False)

    # 4. Ambiguous duplicate name reference in joint
    d_amb = _valid_scene_dict()
    d_amb["parts"][0]["name"] = "shared_name"
    d_amb["parts"][1]["name"] = "shared_name"
    d_amb["joints"][0]["child_part"] = "shared_name"
    f_amb = tmp_path / "scene_ambig_name.json"
    f_amb.write_text(json.dumps(d_amb), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_amb, check_meshes=False)

    # 5. 45-deg rotated cylinder mesh uses actual vertices (not 8 local AABB corners)
    cyl_positions: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, 20.0)]
    n_seg = 64
    r_cyl = 10.0
    for seg_i in range(n_seg):
        ang = 2.0 * math.pi * seg_i / n_seg
        cx, cy = r_cyl * math.cos(ang), r_cyl * math.sin(ang)
        cyl_positions.append((cx, cy, 0.0))
        cyl_positions.append((cx, cy, 20.0))
    cyl_indices: list[int] = []
    for seg_i in range(n_seg):
        nxt = (seg_i + 1) % n_seg
        b0, t0 = 2 + 2 * seg_i, 3 + 2 * seg_i
        b1, t1 = 2 + 2 * nxt, 3 + 2 * nxt
        cyl_indices.extend([0, b1, b0, 1, t0, t1, b0, b1, t1, b0, t1, t0])
    cyl_bin = _build_scmb_bytes(
        positions=cyl_positions,
        normals=[(0.0, 0.0, 1.0)] * len(cyl_positions),
        indices=cyl_indices,
        face_ids=[1] * (len(cyl_indices) // 3),
        dfm_flags=[0] * (len(cyl_indices) // 3),
    )
    (meshes_dir / "cyl.bin").write_bytes(cyl_bin)

    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    d_cyl = _valid_scene_dict()
    d_cyl["parts"][0]["mesh_bin"] = "meshes/cyl.bin"
    d_cyl["parts"][0]["transform"] = [
        c45, s45, 0.0, 0.0,
        -s45, c45, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        50.0, 0.0, 0.0, 1.0,
    ]
    d_cyl["parts"][0]["bbox"] = {"min": [40.0, -10.0, 0.0], "max": [60.0, 10.0, 20.0]}
    f_cyl_ok = tmp_path / "scene_cyl_45deg_ok.json"
    f_cyl_ok.write_text(json.dumps(d_cyl), encoding="utf-8")
    validate_scene_json(f_cyl_ok, check_meshes=True)

    # Corner-inflated AABB (~35.86..64.14) must be rejected for the cylinder
    d_cyl_bad = _valid_scene_dict()
    d_cyl_bad["parts"][0]["mesh_bin"] = "meshes/cyl.bin"
    d_cyl_bad["parts"][0]["transform"] = d_cyl["parts"][0]["transform"]
    d_cyl_bad["parts"][0]["bbox"] = {
        "min": [50.0 - 10.0 * math.sqrt(2.0), -10.0 * math.sqrt(2.0), 0.0],
        "max": [50.0 + 10.0 * math.sqrt(2.0), 10.0 * math.sqrt(2.0), 20.0],
    }
    f_cyl_bad = tmp_path / "scene_cyl_45deg_bad.json"
    f_cyl_bad.write_text(json.dumps(d_cyl_bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_cyl_bad, check_meshes=True)

    # 6. Zero-translation pure 90-deg rotations (both row-major and column-major)
    asym_positions = [
        (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 5.0, 0.0), (0.0, 5.0, 0.0),
        (0.0, 0.0, 2.0), (10.0, 0.0, 2.0), (10.0, 5.0, 2.0), (0.0, 5.0, 2.0),
    ]
    asym_bin = _build_scmb_bytes(
        positions=asym_positions,
        normals=[(0.0, 0.0, 1.0)] * 8,
        indices=[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
        face_ids=[1, 1, 2, 2],
        dfm_flags=[0, 0, 0, 0],
    )
    (meshes_dir / "asym.bin").write_bytes(asym_bin)

    # Row-major +90 deg Z: [0,-1,0,0, 1,0,0,0, 0,0,1,0, 0,0,0,1] -> [-5,0,0]..[0,10,2]
    d_pure_row = _valid_scene_dict()
    d_pure_row["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_pure_row["parts"][0]["transform"] = [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    d_pure_row["parts"][0]["bbox"] = {"min": [-5.0, 0.0, 0.0], "max": [0.0, 10.0, 2.0]}
    f_pure_row = tmp_path / "scene_pure_rot90_row.json"
    f_pure_row.write_text(json.dumps(d_pure_row), encoding="utf-8")
    validate_scene_json(f_pure_row, check_meshes=True)

    # Column-major +90 deg Z: [0,1,0,0, -1,0,0,0, 0,0,1,0, 0,0,0,1] -> [-5,0,0]..[0,10,2]
    d_pure_col = _valid_scene_dict()
    d_pure_col["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_pure_col["parts"][0]["transform"] = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    d_pure_col["parts"][0]["bbox"] = {"min": [-5.0, 0.0, 0.0], "max": [0.0, 10.0, 2.0]}
    f_pure_col = tmp_path / "scene_pure_rot90_col.json"
    f_pure_col.write_text(json.dumps(d_pure_col), encoding="utf-8")
    validate_scene_json(f_pure_col, check_meshes=True)

    # Zero-translation pure rotation with mismatched bbox must fail loudly
    d_pure_bad = _valid_scene_dict()
    d_pure_bad["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_pure_bad["parts"][0]["transform"] = [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    d_pure_bad["parts"][0]["bbox"] = {"min": [0.0, 0.0, 0.0], "max": [10.0, 5.0, 2.0]}
    f_pure_bad = tmp_path / "scene_pure_rot90_bad.json"
    f_pure_bad.write_text(json.dumps(d_pure_bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_pure_bad, check_meshes=True)

    # 7. Singular m[15] == 0.0 must be rejected (not silently treated as identity)
    d_w0 = _valid_scene_dict()
    d_w0["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_w0["parts"][0]["transform"] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    d_w0["parts"][0]["bbox"] = {"min": [0.0, 0.0, 0.0], "max": [10.0, 5.0, 2.0]}
    f_w0 = tmp_path / "scene_singular_w0.json"
    f_w0.write_text(json.dumps(d_w0), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_w0, check_meshes=True)
    with pytest.raises(ValidationError):
        validate_scene_json(f_w0, check_meshes=False)

    # 8. Non-affine projective matrix & per-vertex nw == 0 singularity must be rejected
    d_proj = _valid_scene_dict()
    d_proj["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_proj["parts"][0]["transform"] = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0, 0.0, 1.0]
    d_proj["parts"][0]["bbox"] = {"min": [5.5, 0.0, 0.0], "max": [9.0, 1.0, 1.0]}
    f_proj = tmp_path / "scene_non_affine_proj.json"
    f_proj.write_text(json.dumps(d_proj), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_proj, check_meshes=True)
    with pytest.raises(ValidationError):
        _transform_positions_bbox(
            (-1.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0, 0.0, 1.0],
            row_major=False,
        )

    # 9. Homogeneous row-major transform with m[15] = 2.0 scales translation & positions cleanly
    d_rm_w2 = _valid_scene_dict()
    d_rm_w2["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_rm_w2["parts"][0]["transform"] = [1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 1.0, 30.0, 0.0, 0.0, 0.0, 2.0]
    d_rm_w2["parts"][0]["bbox"] = {"min": [5.0, 10.0, 15.0], "max": [10.0, 12.5, 16.0]}
    f_rm_w2 = tmp_path / "scene_rm_w2.json"
    f_rm_w2.write_text(json.dumps(d_rm_w2), encoding="utf-8")
    validate_scene_json(f_rm_w2, check_meshes=True)

    # 10. Row-major transform with f32-level 2e-9 residual in m[12] classifies as row-major
    d_rm_noisy = _valid_scene_dict()
    d_rm_noisy["parts"][0]["mesh_bin"] = "meshes/asym.bin"
    d_rm_noisy["parts"][0]["transform"] = [1.0, 0.0, 0.0, 50.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2e-9, 0.0, 0.0, 1.0]
    d_rm_noisy["parts"][0]["bbox"] = {"min": [50.0, 0.0, 0.0], "max": [60.0, 5.0, 2.0]}
    f_rm_noisy = tmp_path / "scene_rm_noisy.json"
    f_rm_noisy.write_text(json.dumps(d_rm_noisy), encoding="utf-8")
    validate_scene_json(f_rm_noisy, check_meshes=True)

    # 11. Zero normal in semantic_tags must be rejected
    d_zero_norm = _valid_scene_dict()
    d_zero_norm["parts"][0]["semantic_tags"][0]["normal"] = [0.0, 0.0, 0.0]
    f_zero_norm = tmp_path / "scene_zero_tag_normal.json"
    f_zero_norm.write_text(json.dumps(d_zero_norm), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_scene_json(f_zero_norm, check_meshes=False)


def test_png_regressions(tmp_path: Path) -> None:
    w, h = 64, 64
    base_px = [((220, 20, 20) if i % 2 else (20, 20, 220)) for i in range(w * h)]
    valid_bytes = _encode_png(w, h, base_px)

    # 1. Trailing bytes after IEND
    p_trail = tmp_path / "trailing.png"
    p_trail.write_bytes(valid_bytes + b"GARBAGE_AFTER_IEND")
    with pytest.raises(ValidationError):
        validate_png(p_trail)

    # 2. Duplicate IHDR
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat_payload = zlib.compress(
        b"".join(b"\x00" + b"".join(struct.pack("BBB", *px) for px in base_px[y * w : (y + 1) * w]) for y in range(h))
    )
    p_dup_ihdr = tmp_path / "dup_ihdr.png"
    p_dup_ihdr.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat_payload)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_dup_ihdr)

    # 3. PLTE after IDAT
    ihdr_idx = struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)
    idat_idx = zlib.compress(b"".join(b"\x00" + (b"\x00\x01" * (w // 2)) for _ in range(h)))
    plte_data = b"\xff\x00\x00\x00\xff\x00"
    p_plte_late = tmp_path / "plte_after_idat.png"
    p_plte_late.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_idx)
        + _png_chunk(b"IDAT", idat_idx)
        + _png_chunk(b"PLTE", plte_data)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_plte_late)

    # 4. tRNS before PLTE and tRNS longer than PLTE for color_type=3
    p_trns_early = tmp_path / "trns_before_plte.png"
    p_trns_early.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_idx)
        + _png_chunk(b"tRNS", b"\xff\x80")
        + _png_chunk(b"PLTE", plte_data)
        + _png_chunk(b"IDAT", idat_idx)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_trns_early)

    p_trns_long = tmp_path / "trns_too_long.png"
    p_trns_long.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_idx)
        + _png_chunk(b"PLTE", plte_data)
        + _png_chunk(b"tRNS", b"\xff\x80\x40\x20")
        + _png_chunk(b"IDAT", idat_idx)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_trns_long)

    # 5. Equiluminant contrasting colors pass require_variance=True
    equi_px = [((255, 0, 0) if ((x + y) % 2 == 0) else (0, 75, 8)) for y in range(h) for x in range(w)]
    p_equi = tmp_path / "equiluminant.png"
    p_equi.write_bytes(_encode_png(w, h, equi_px, color_type=2, bit_depth=8))
    info_eq = validate_png(p_equi, require_variance=True)
    assert info_eq.luma_std_dev < 0.05
    assert max(info_eq.channel_std_devs) > 30.0
    assert info_eq.distinct_colors == 2

    # 6. tRNS forbidden for color_type in (4, 6)
    ihdr_rgba = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat_rgba = zlib.compress(b"".join(b"\x00" + (b"\xff\x00\x00\xff\x00\x00\xff\xff" * (w // 2)) for _ in range(h)))
    p_rgba_trns = tmp_path / "rgba_trns.png"
    p_rgba_trns.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_rgba)
        + _png_chunk(b"tRNS", b"\x00\x00")
        + _png_chunk(b"IDAT", idat_rgba)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_rgba_trns)

    ihdr_ga = struct.pack(">IIBBBBB", w, h, 8, 4, 0, 0, 0)
    idat_ga = zlib.compress(b"".join(b"\x00" + (b"\xff\xff\x10\xff" * (w // 2)) for _ in range(h)))
    p_ga_trns = tmp_path / "ga_trns.png"
    p_ga_trns.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_ga)
        + _png_chunk(b"tRNS", b"\x00\x00")
        + _png_chunk(b"IDAT", idat_ga)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_ga_trns)

    # 7. Non-consecutive IDAT chunks rejected, consecutive IDAT chunks accepted
    raw_rgb = b"".join(
        b"\x00" + b"".join(struct.pack("BBB", *px) for px in base_px[y * w : (y + 1) * w])
        for y in range(h)
    )
    comp_rgb = zlib.compress(raw_rgb)
    mid = len(comp_rgb) // 2
    p_nonconsec_idat = tmp_path / "nonconsec_idat.png"
    p_nonconsec_idat.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", comp_rgb[:mid])
        + _png_chunk(b"tEXt", b"Comment\x00split")
        + _png_chunk(b"IDAT", comp_rgb[mid:])
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_nonconsec_idat)

    p_consec_idat = tmp_path / "consec_idat.png"
    p_consec_idat.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", comp_rgb[:mid])
        + _png_chunk(b"IDAT", comp_rgb[mid:])
        + _png_chunk(b"tEXt", b"Comment\x00after")
        + _png_chunk(b"IEND", b"")
    )
    assert validate_png(p_consec_idat).width == w

    # 8. Forged huge IHDR dimensions with tiny IDAT must fail fast without OOM (interlace=0 & 1)
    tiny_idat = zlib.compress(b"\x00\x00\x00\x00")
    for interlace_mode in (0, 1):
        forged_ihdr = struct.pack(">IIBBBBB", 100000, 100000, 8, 2, 0, 0, interlace_mode)
        p_forged = tmp_path / f"forged_ihdr_i{interlace_mode}.png"
        p_forged.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", forged_ihdr)
            + _png_chunk(b"IDAT", tiny_idat)
            + _png_chunk(b"IEND", b"")
        )
        t_start = time.monotonic()
        with pytest.raises(ValidationError):
            validate_png(p_forged)
        assert time.monotonic() - t_start < 0.5

    # 9. PLTE chunk forbidden for color_type in (0, 4)
    ihdr_g = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat_g = zlib.compress(b"".join(b"\x00" + (b"\x20\xe0" * (w // 2)) for _ in range(h)))
    p_g_plte = tmp_path / "gray_plte.png"
    p_g_plte.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_g)
        + _png_chunk(b"PLTE", plte_data)
        + _png_chunk(b"IDAT", idat_g)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_g_plte)

    p_ga_plte = tmp_path / "ga_plte.png"
    p_ga_plte.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr_ga)
        + _png_chunk(b"PLTE", plte_data)
        + _png_chunk(b"IDAT", idat_ga)
        + _png_chunk(b"IEND", b"")
    )
    with pytest.raises(ValidationError):
        validate_png(p_ga_plte)


def test_step_stl_comments_scmb_and_asset_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. STEP string literals containing /* and */
    step_str = tmp_path / "str_comments.step"
    step_str.write_text(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('ok'),'2;1');\n"
        "FILE_NAME('x','','','','','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\nDATA;\n"
        "#1 = PRODUCT('part /* v1','x','',());\n"
        "#2 = CARTESIAN_POINT('',(0.0,0.0,0.0));\n"
        "#3 = ADVANCED_FACE('',(),#4,.T.);\n"
        "#4 = PRODUCT('part */ end','x','',());\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    s_info = validate_step(step_str)
    assert s_info.cartesian_point_count == 1
    assert s_info.face_count == 1

    # 1b. STEP string literals containing ENDSEC; must not truncate HEADER; or DATA;
    step_endsec = tmp_path / "endsec_in_str.step"
    step_endsec.write_text(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('contains ENDSEC; in ''header'''),'2;1');\n"
        "FILE_NAME('x','','','','','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\nDATA;\n"
        "#1 = PRODUCT('contains ENDSEC; inside string','x','',());\n"
        "#2 = CARTESIAN_POINT('',(0.0,0.0,0.0));\n"
        "#3 = ADVANCED_FACE('',(),#2,.T.);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    s_endsec = validate_step(step_endsec)
    assert s_endsec.cartesian_point_count == 1
    assert s_endsec.face_count == 1
    assert s_endsec.product_names == ["contains ENDSEC; inside string"]

    # 2. STEP FILE_SCHEMA only inside header comment must fail
    step_hdr_cmt = tmp_path / "hdr_comment.step"
    step_hdr_cmt.write_text(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('ok'),'2;1');\n"
        "FILE_NAME('x','','','','','','');\n"
        "/* FILE_SCHEMA(('AUTOMOTIVE_DESIGN')); */\n"
        "ENDSEC;\nDATA;\n"
        "#1 = CARTESIAN_POINT('',(0.0,0.0,0.0));\n"
        "#2 = ADVANCED_FACE('',(),#1,.T.);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        validate_step(step_hdr_cmt)

    # 2b. Unclosed /* block comment anywhere (even after DATA ENDSEC) must fail
    step_unclosed_cmt = tmp_path / "unclosed_comment.step"
    step_unclosed_cmt.write_text(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('ok'),'2;1');\n"
        "FILE_NAME('t.stp','2026-01-01T00:00:00',(''),(''),'','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\nDATA;\n"
        "#2 = CARTESIAN_POINT('',(0.,0.,0.));\n"
        "#3 = ADVANCED_FACE('',(#2),#2,.T.);\n"
        "ENDSEC;\n"
        "/* unclosed comment before END-ISO\n"
        "END-ISO-10303-21;\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        validate_step(step_unclosed_cmt)

    # 2c. STEP PRODUCT('') escaped quotes and phantom PRODUCT(...) inside other string literals
    step_prod = tmp_path / "product_escaped.step"
    step_prod.write_text(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('contains FILE_SCHEMA((''CONFIG_CONTROL_DESIGN''))'),'2;1');\n"
        "FILE_NAME('x','','','','','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\nDATA;\n"
        "#1 = PRODUCT('Bracket ''v2''','desc','',());\n"
        "#2 = CARTESIAN_POINT('note: PRODUCT(''fake'')',(0.0,0.0,0.0));\n"
        "#3 = ADVANCED_FACE('',(),#2,.T.);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    s_prod = validate_step(step_prod)
    assert s_prod.application_protocol == "AP214"
    assert s_prod.product_names == ["Bracket 'v2'"]

    # 3. Tab-separated & multi-solid ASCII STL
    tab_multi_stl = tmp_path / "tab_multi.stl"
    tab_multi_stl.write_text(
        "solid part1\n"
        "\tfacet\tnormal\t0\t0\t1\n"
        "\t\touter\tloop\n"
        "\t\t\tvertex\t0\t0\t0\n"
        "\t\t\tvertex\t1\t0\t0\n"
        "\t\t\tvertex\t0\t1\t0\n"
        "\t\tendloop\n"
        "\tendfacet\n"
        "endsolid part1\n"
        "solid part2\n"
        "  facet\tnormal 0 0 -1\n"
        "    outer   loop\n"
        "      vertex\t0 0 2\n"
        "      vertex\t1 0 2\n"
        "      vertex\t0 1 2\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid part2\n",
        encoding="utf-8",
    )
    stl_info = validate_stl(tab_multi_stl)
    assert stl_info.format == "ascii"
    assert stl_info.triangle_count == 2
    assert stl_info.bbox_max == (1.0, 1.0, 2.0)

    # 4. comments.json traversal with check_screenshots=False & open with resolution_note
    cad_dir = tmp_path / ".cad"
    cad_dir.mkdir()
    cfile = cad_dir / "comments.json"

    bad_trav = _valid_comments_dict()
    bad_trav["comments"][0]["screenshot_path"] = "../../etc/evil.png"
    cfile.write_text(json.dumps(bad_trav), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile, check_screenshots=False)

    bad_abs = _valid_comments_dict()
    bad_abs["comments"][0]["screenshot_path"] = "/tmp/evil.png"
    cfile.write_text(json.dumps(bad_abs), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile, check_screenshots=False)

    bad_note = _valid_comments_dict()
    bad_note["comments"][0]["resolution_note"] = "should be null while open"
    cfile.write_text(json.dumps(bad_note), encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_comments_json(cfile, check_screenshots=False)

    # Relative Path("comments.json") from inside .cad/ must resolve proj_root to tmp_path
    shots_dir = cad_dir / "comment_shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    px = [((220, 20, 20) if i % 2 else (40, 40, 200)) for i in range(64 * 64)]
    png_bytes = _encode_png(64, 64, px)
    (shots_dir / "comment_1.png").write_bytes(png_bytes)
    (shots_dir / "comment_2.png").write_bytes(png_bytes)
    cfile.write_text(json.dumps(_valid_comments_dict()), encoding="utf-8")
    monkeypatch.chdir(cad_dir)
    rel_parsed = validate_comments_json(Path("comments.json"), check_screenshots=True)
    assert len(rel_parsed["comments"]) == 2

    # 5. SCMB allow_empty=True rejects orphaned vertices, accepts 0 vertices + 0 indices
    orphan_scmb = tmp_path / "orphan.bin"
    orphan_scmb.write_bytes(_build_scmb_bytes(indices=[], face_ids=[], dfm_flags=[]))
    with pytest.raises(ValidationError):
        validate_scmb_mesh(orphan_scmb, allow_empty=True)

    empty_scmb = tmp_path / "truly_empty.bin"
    empty_scmb.write_bytes(_build_scmb_bytes(positions=[], normals=[], indices=[], face_ids=[], dfm_flags=[]))
    empty_info = validate_scmb_mesh(empty_scmb, allow_empty=True)
    assert empty_info.vertex_count == 0
    assert empty_info.triangle_count == 0

    # 6. generate_assets.py deterministic 3MF archive bytes matching on-disk assets
    from fixtures.assets.generate_assets import generate_all

    gen_a = tmp_path / "gen_a"
    gen_b = tmp_path / "gen_b"
    generate_all(gen_a)
    generate_all(gen_b)
    for fn in ("valid_box.3mf", "corrupt_schema.3mf", "valid_box.step", "valid_box_ascii.stl", "valid_box_binary.stl"):
        b_a = (gen_a / fn).read_bytes()
        b_b = (gen_b / fn).read_bytes()
        b_disk = (_FIXTURES_DIR / "assets" / fn).read_bytes()
        assert b_a == b_b == b_disk, f"Non-deterministic asset bytes for {fn}"


def test_run_e2e_regressions(tmp_path: Path) -> None:
    # 1. Offline .venv re-exec from base interpreter with UV_OFFLINE=1 and empty UV_CACHE_DIR
    base_dir = Path(sys.base_prefix)
    if os.name == "nt":
        base_py = base_dir / "Scripts" / "python.exe"
    else:
        base_py = base_dir / "bin" / "python3"
        if not base_py.exists():
            base_py = base_dir / "bin" / "python"
    assert base_py.is_file(), f"Missing base interpreter at {base_py}"

    env = os.environ.copy()
    env.pop("_SUBCAD_E2E_REEXEC", None)
    env["UV_OFFLINE"] = "1"
    env["UV_CACHE_DIR"] = str(tmp_path / "empty_uv_cache")
    proc = subprocess.run(
        [str(base_py), str(_E2E_ROOT / "run_e2e.py"), "--self-test", "--list", "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    listed = json.loads(proc.stdout)
    assert listed["ok"] is True
    assert listed["count"] >= 68

    # 2. _extract_nodeids excludes pytest warning lines containing '::' and stops at '=' summary
    synthetic_stdout = (
        "self_test/test_harness_contracts.py:10: UserWarning: std::vector note\n"
        "self_test/test_x.py:10: UserWarning: see foo.py::bar for details\n"
        "self_test/test_harness_contracts.py::test_alpha\n"
        "self_test/test_harness_contracts.py::test_param[a::b 1]\n"
        "\n"
        "=== warnings summary ===\n"
        "self_test/test_fake.py::should_not_appear\n"
        "2 tests collected in 0.01s\n"
    )
    extracted = run_e2e._extract_nodeids(synthetic_stdout)
    assert extracted == [
        "self_test/test_harness_contracts.py::test_alpha",
        "self_test/test_harness_contracts.py::test_param[a::b 1]",
    ]


def test_project_factory_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Control characters and quotes in generate_cad_toml values
    weird_name = 'proj\n\r\t\b\f\x00\x1f\x7f"\\'
    toml_ctrl = generate_cad_toml(project_name=weird_name)
    parsed_ctrl = tomllib.loads(toml_ctrl)
    assert parsed_ctrl["project"]["name"] == weird_name

    # 2. Non-bare material profile names & keys
    toml_prof = generate_cad_toml(
        material_profiles={
            "Bambu PLA+": {"tight": 0.12, "slip": 0.22, "loose": 0.36, "min.wall": 0.8},
            "PETG.CF": {"tight": 0.15, "slip": 0.25, "loose": 0.40, "min_wall": 0.8},
        }
    )
    parsed_prof = tomllib.loads(toml_prof)
    assert parsed_prof["material"]["profiles"]["Bambu PLA+"]["min.wall"] == pytest.approx(0.8)
    assert parsed_prof["material"]["profiles"]["PETG.CF"]["tight"] == pytest.approx(0.15)

    # 3. Git env isolation in init_git and commit_all
    ext_git_dir = tmp_path / "external_repo.git"
    ext_work_tree = tmp_path / "external_work_tree"
    ext_index = tmp_path / "external_index"
    monkeypatch.setenv("GIT_DIR", str(ext_git_dir))
    monkeypatch.setenv("GIT_WORK_TREE", str(ext_work_tree))
    monkeypatch.setenv("GIT_INDEX_FILE", str(ext_index))

    factory = ProjectFactory(base_dir=tmp_path / "projects", fixtures_dir=_FIXTURES_DIR)
    proj = factory.create_project(name="isolated_git", init_git=True)
    assert (proj / ".git").is_dir()
    assert not ext_git_dir.exists()
    assert not ext_work_tree.exists()
    assert not ext_index.exists()

    (proj / "main.py").write_text("# updated\n", encoding="utf-8")
    sha = factory.commit_all(proj, message="Second commit")
    assert len(sha) == 40
    assert not ext_git_dir.exists()
    assert not ext_index.exists()
