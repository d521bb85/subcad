"""OCCT per-face tessellation, SCMB v1 binary mesh codec, and atomic cache writers."""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import build123d as b3d
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

SCMB_MAGIC = b"SCMB"
SCMB_VERSION = 1
SCMB_HEADER_STRUCT = struct.Struct("<4sIIIII")

DEFAULT_LINEAR_DEFLECTION = 0.05
DEFAULT_ANGULAR_DEFLECTION = 0.5


@dataclass(frozen=True)
class TessellationResult:
    """In-memory local-space tessellation ready for SCMB v1 encoding."""

    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M * 3,) uint32
    triangle_face_ids: np.ndarray  # (M,) uint32
    triangle_dfm_flags: np.ndarray  # (M,) uint32

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def index_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.triangle_face_ids.shape[0])


def _normalize_vec3(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
    if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)):
        return (0.0, 0.0, 1.0)
    mag_sq = nx * nx + ny * ny + nz * nz
    if not math.isfinite(mag_sq) or mag_sq <= 1e-24:
        return (0.0, 0.0, 1.0)
    inv_mag = 1.0 / math.sqrt(mag_sq)
    rx, ry, rz = nx * inv_mag, ny * inv_mag, nz * inv_mag
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)):
        return (0.0, 0.0, 1.0)
    return (rx, ry, rz)


def _compute_vertex_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex normals from (N, 3) positions and (M, 3) triangle indices."""
    n_verts = positions.shape[0]
    accum = np.zeros((n_verts, 3), dtype=np.float64)
    if len(tris) > 0:
        pos64 = positions.astype(np.float64, copy=False)
        v0 = pos64[tris[:, 0]]
        v1 = pos64[tris[:, 1]]
        v2 = pos64[tris[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        face_normals = np.where(np.isfinite(face_normals), face_normals, 0.0)
        np.add.at(accum, tris[:, 0], face_normals)
        np.add.at(accum, tris[:, 1], face_normals)
        np.add.at(accum, tris[:, 2], face_normals)

    norms = np.linalg.norm(accum, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12) & np.all(np.isfinite(accum), axis=1)
    out = np.zeros((n_verts, 3), dtype=np.float32)
    out[valid] = (accum[valid] / norms[valid, None]).astype(np.float32)
    out[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return out


def tessellate_shape(
    local_shape: b3d.Shape,
    *,
    linear_deflection: float = DEFAULT_LINEAR_DEFLECTION,
    angular_deflection: float = DEFAULT_ANGULAR_DEFLECTION,
) -> TessellationResult:
    """Tessellate *local_shape* per-face via OCCT preserving 0-based face_id indices."""
    if getattr(local_shape, "_wrapped", None) is None:
        raise ValueError("Cannot tessellate empty shape without OCCT wrapped geometry")
    wrapped = getattr(local_shape, "wrapped", None)
    if wrapped is None:
        raise ValueError("Cannot tessellate empty shape without OCCT wrapped geometry")

    BRepMesh_IncrementalMesh(
        wrapped,
        float(linear_deflection),
        False,
        float(angular_deflection),
        True,
    )
    try:
        BRepLib.EnsureNormalConsistency_s(wrapped)
    except Exception:
        pass

    pos_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    fid_chunks: list[np.ndarray] = []
    base_vertex = 0

    faces = list(local_shape.faces()) if hasattr(local_shape, "faces") else []
    for face_id, face in enumerate(faces):
        tloc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face.wrapped, tloc)
        if tri is None:
            continue
        n_nodes = int(tri.NbNodes())
        n_tris = int(tri.NbTriangles())
        if n_nodes <= 0 or n_tris <= 0:
            continue

        trsf = tloc.Transformation()
        is_reversed = face.wrapped.Orientation() == TopAbs_REVERSED

        face_pos = np.empty((n_nodes, 3), dtype=np.float32)
        for k in range(1, n_nodes + 1):
            pt = tri.Node(k).Transformed(trsf)
            x, y, z = float(pt.X()), float(pt.Y()), float(pt.Z())
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"Non-finite vertex position in face {face_id} node {k}")
            face_pos[k - 1, 0] = x
            face_pos[k - 1, 1] = y
            face_pos[k - 1, 2] = z

        tri_rows: list[tuple[int, int, int]] = []
        for t_idx in range(1, n_tris + 1):
            i1, i2, i3 = tri.Triangle(t_idx).Get()
            if is_reversed:
                i2, i3 = i3, i2
            a, b, c = int(i1) - 1, int(i2) - 1, int(i3) - 1
            if not (0 <= a < n_nodes and 0 <= b < n_nodes and 0 <= c < n_nodes):
                continue
            tri_rows.append((a, b, c))

        if not tri_rows:
            continue

        face_tris = np.asarray(tri_rows, dtype=np.uint32)

        if tri.HasNormals():
            face_norms = np.empty((n_nodes, 3), dtype=np.float32)
            for k in range(1, n_nodes + 1):
                n = tri.Normal(k)
                nx, ny, nz = _normalize_vec3(float(n.X()), float(n.Y()), float(n.Z()))
                face_norms[k - 1, 0] = nx
                face_norms[k - 1, 1] = ny
                face_norms[k - 1, 2] = nz
        else:
            face_norms = _compute_vertex_normals(face_pos, face_tris)

        pos_chunks.append(face_pos)
        norm_chunks.append(face_norms)
        idx_chunks.append((face_tris + np.uint32(base_vertex)).reshape(-1))
        fid_chunks.append(np.full(len(tri_rows), face_id, dtype=np.uint32))
        base_vertex += n_nodes

    if not idx_chunks:
        # Fallback if faces() yielded 0 triangles
        try:
            verts, tris = local_shape.tessellate(float(linear_deflection))
        except Exception as exc:
            raise ValueError(f"Shape tessellation failed: {exc}") from exc

        if verts and tris:
            fb_pos = np.asarray(
                [(float(v.X), float(v.Y), float(v.Z)) for v in verts],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(fb_pos)):
                raise ValueError("Non-finite vertex position in fallback tessellation")
            fb_tris = np.asarray(tris, dtype=np.uint32)
            if fb_tris.ndim != 2 or fb_tris.shape[1] != 3 or len(fb_tris) == 0:
                raise ValueError("Fallback tessellation produced invalid triangles")
            fb_norms = _compute_vertex_normals(fb_pos, fb_tris)
            pos_chunks.append(fb_pos)
            norm_chunks.append(fb_norms)
            idx_chunks.append(fb_tris.reshape(-1))
            fid_chunks.append(np.zeros(len(fb_tris), dtype=np.uint32))

    if not pos_chunks or not idx_chunks:
        raise ValueError("Tessellation produced an empty mesh (0 vertices or 0 triangles)")

    positions = np.ascontiguousarray(np.vstack(pos_chunks), dtype="<f4")
    normals = np.ascontiguousarray(np.vstack(norm_chunks), dtype="<f4")
    indices = np.ascontiguousarray(np.concatenate(idx_chunks), dtype="<u4")
    triangle_face_ids = np.ascontiguousarray(np.concatenate(fid_chunks), dtype="<u4")

    if positions.shape[0] == 0 or indices.shape[0] == 0 or indices.shape[0] % 3 != 0:
        raise ValueError(
            f"Invalid tessellation counts: vertices={positions.shape[0]}, indices={indices.shape[0]}"
        )

    tri_count = indices.shape[0] // 3
    triangle_dfm_flags = np.zeros(tri_count, dtype="<u4")

    return TessellationResult(
        positions=positions,
        normals=normals,
        indices=indices,
        triangle_face_ids=triangle_face_ids,
        triangle_dfm_flags=triangle_dfm_flags,
    )


def encode_scmb(mesh: TessellationResult) -> bytes:
    """Serialize a TessellationResult into SCMB v1 little-endian binary bytes."""
    vc = mesh.vertex_count
    ic = mesh.index_count
    if vc == 0 or ic == 0 or ic % 3 != 0:
        raise ValueError(f"SCMB requires non-empty valid triangles (vc={vc}, ic={ic})")

    tri_count = ic // 3
    pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
    norm = np.ascontiguousarray(mesh.normals, dtype="<f4")
    idx = np.ascontiguousarray(mesh.indices, dtype="<u4")
    fids = np.ascontiguousarray(mesh.triangle_face_ids, dtype="<u4")
    dfm = np.ascontiguousarray(mesh.triangle_dfm_flags, dtype="<u4")

    if pos.shape != (vc, 3) or norm.shape != (vc, 3):
        raise ValueError(f"Invalid positions/normals shape: {pos.shape}, {norm.shape}")
    if idx.shape != (ic,) or fids.shape != (tri_count,) or dfm.shape != (tri_count,):
        raise ValueError("Invalid index/face_id/dfm_flags buffer lengths")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(norm))):
        raise ValueError("Non-finite float values in SCMB vertex buffers")
    if int(idx.max()) >= vc:
        raise ValueError(f"SCMB index out of bounds: max={int(idx.max())} >= {vc}")

    header = SCMB_HEADER_STRUCT.pack(SCMB_MAGIC, SCMB_VERSION, vc, ic, 1, 0)
    return b"".join(
        (
            header,
            pos.tobytes(),
            norm.tobytes(),
            idx.tobytes(),
            fids.tobytes(),
            dfm.tobytes(),
        )
    )


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Atomically write *data* to *path* via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically serialize *payload* as UTF-8 JSON to *path*."""
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    write_bytes_atomic(path, text.encode("utf-8"))
