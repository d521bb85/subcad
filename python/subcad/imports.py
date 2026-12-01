"""External STEP and mesh (STL/3MF/OBJ/PLY) asset import with trimesh metadata fallback."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import build123d as b3d
import trimesh
from build123d.build_enums import Unit
from build123d.topology.shape_core import downcast
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.Poly import Poly_Triangle, Poly_Triangulation
from OCP.TopAbs import TopAbs_ShapeEnum
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Face, TopoDS_Shell

from ._context import get_active_context

_UNIT_TO_MM: dict[Unit, float] = {
    Unit.MC: 0.001,
    Unit.MM: 1.0,
    Unit.CM: 10.0,
    Unit.M: 1000.0,
    Unit.IN: 25.4,
    Unit.FT: 304.8,
}

_SUPPORTED_MESH_EXTS = {".stl", ".3mf", ".obj", ".ply"}


@dataclass(frozen=True)
class ImportedAssetMeta:
    """Metadata attached to imported STEP and mesh assets."""

    source_path: str
    format: str
    volume_mm3: float
    is_watertight: bool
    is_winding_consistent: bool | None = None
    triangle_count: int | None = None
    vertex_count: int | None = None
    unit: str = "mm"


def get_import_meta(shape: Any) -> ImportedAssetMeta | None:
    """Return ImportedAssetMeta attached to *shape*, if present."""
    meta = getattr(shape, "_subcad_mesh_meta", None)
    return meta if isinstance(meta, ImportedAssetMeta) else None


def _resolve_asset_path(path: str | os.PathLike[str]) -> Path:
    raw = Path(path)
    if not raw.is_absolute():
        ctx = get_active_context()
        base = ctx.project_dir if ctx.project_dir is not None else Path.cwd()
        resolved = (base / raw).resolve()
    else:
        resolved = raw.resolve()

    if not resolved.is_file():
        raise FileNotFoundError(f"Asset file not found: {resolved}")
    return resolved


def _ensure_nonempty_shape(shape: Any, resolved: Path) -> None:
    has_topo = any(
        len(getattr(shape, getter)()) > 0
        for getter in ("solids", "shells", "faces", "edges", "vertices")
        if hasattr(shape, getter)
    )
    if not has_topo:
        raise ValueError(f"Imported geometry is empty: {resolved}")


def _trimesh_to_occt_sewed(tm: trimesh.Trimesh) -> b3d.Shape:
    verts = tm.vertices
    faces = tm.faces
    gp_pnts = [gp_Pnt(float(v[0]), float(v[1]), float(v[2])) for v in verts]

    sewer = BRepBuilderAPI_Sewing()
    added_faces = 0
    for tri in faces:
        p0 = gp_pnts[int(tri[0])]
        p1 = gp_pnts[int(tri[1])]
        p2 = gp_pnts[int(tri[2])]
        if (
            p0.IsEqual(p1, 1e-9)
            or p1.IsEqual(p2, 1e-9)
            or p2.IsEqual(p0, 1e-9)
        ):
            continue
        poly = BRepBuilderAPI_MakePolygon(p0, p1, p2, Close=True)
        if not poly.IsDone():
            continue
        face_builder = BRepBuilderAPI_MakeFace(poly.Wire())
        if not face_builder.IsDone():
            continue
        facet = face_builder.Face()
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(facet, props)
        if props.Mass() > 1e-12:
            sewer.Add(facet)
            added_faces += 1

    if added_faces == 0:
        raise ValueError("Mesh contains no non-degenerate triangles")

    sewer.Perform()
    occ_sewed = downcast(sewer.SewedShape())

    bd_shells: list[b3d.Shell] = []
    if isinstance(occ_sewed, TopoDS_Compound):
        explorer = TopExp_Explorer(occ_sewed, TopAbs_ShapeEnum.TopAbs_SHELL)
        while explorer.More():
            bd_shells.append(b3d.Shell(TopoDS.Shell(explorer.Current())))
            explorer.Next()
        if not bd_shells:
            # Sewed compound may contain unsewed faces
            face_exp = TopExp_Explorer(occ_sewed, TopAbs_ShapeEnum.TopAbs_FACE)
            unsewed_faces: list[b3d.Face] = []
            while face_exp.More():
                unsewed_faces.append(b3d.Face(TopoDS.Face(face_exp.Current())))
                face_exp.Next()
            if unsewed_faces:
                return (
                    unsewed_faces[0]
                    if len(unsewed_faces) == 1
                    else b3d.Compound(children=unsewed_faces)
                )
    elif isinstance(occ_sewed, TopoDS_Shell):
        bd_shells = [b3d.Shell(occ_sewed)]
    elif isinstance(occ_sewed, TopoDS_Face):
        return b3d.Face(occ_sewed)

    if not bd_shells:
        raise ValueError("Sewing produced no OCCT shells")

    outer_shell = max(bd_shells, key=lambda s: math.prod(s.bounding_box().size))
    inner_shells = [s for s in bd_shells if s is not outer_shell]

    if not outer_shell.is_manifold:
        return outer_shell if len(bd_shells) == 1 else b3d.Compound(children=bd_shells)

    solid_builder = BRepBuilderAPI_MakeSolid(outer_shell.wrapped)
    for inner in inner_shells:
        if inner.is_manifold:
            solid_builder.Add(inner.wrapped)
    if not solid_builder.IsDone():
        return outer_shell
    return b3d.Solid(solid_builder.Solid())


def _trimesh_to_poly_face(tm: trimesh.Trimesh) -> b3d.Face:
    verts = tm.vertices
    faces = tm.faces
    tri = Poly_Triangulation(len(verts), len(faces), False)
    for idx, v in enumerate(verts, start=1):
        tri.SetNode(idx, gp_Pnt(float(v[0]), float(v[1]), float(v[2])))
    for idx, f in enumerate(faces, start=1):
        tri.SetTriangle(idx, Poly_Triangle(int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1))

    topo_face = TopoDS_Face()
    BRep_Builder().MakeFace(topo_face, tri)
    return b3d.Face.cast(topo_face)


def import_step(path: str | os.PathLike[str]) -> b3d.Shape:
    """Import a STEP (.step / .stp) file and attach ImportedAssetMeta."""
    resolved = _resolve_asset_path(path)
    try:
        shape = b3d.import_step(str(resolved))
    except Exception as exc:
        raise ValueError(f"Failed to import STEP file {resolved}: {exc}") from exc

    _ensure_nonempty_shape(shape, resolved)

    raw_vol = float(getattr(shape, "volume", 0.0) or 0.0)
    vol = raw_vol if (math.isfinite(raw_vol) and raw_vol >= 0.0) else 0.0
    solids = list(shape.solids()) if hasattr(shape, "solids") else []
    all_faces = list(shape.faces()) if hasattr(shape, "faces") else []
    all_shells = list(shape.shells()) if hasattr(shape, "shells") else []
    is_wt = bool(
        solids
        and getattr(shape, "is_valid", True)
        and all(getattr(s, "is_valid", True) for s in solids)
        and sum(len(s.faces()) for s in solids) == len(all_faces)
        and sum(len(s.shells()) for s in solids) == len(all_shells)
    )

    meta = ImportedAssetMeta(
        source_path=str(resolved),
        format="step",
        volume_mm3=vol,
        is_watertight=is_wt,
    )
    try:
        setattr(shape, "_subcad_mesh_meta", meta)
    except AttributeError:
        pass
    return shape


def _compute_3mf_component_stats(shape: b3d.Shape) -> tuple[float, bool, int, int]:
    verts, tris = shape.tessellate(0.05)
    if not verts or not tris:
        return 0.0, False, 0, 0
    v_arr = [(float(v.X), float(v.Y), float(v.Z)) for v in verts]
    tm = trimesh.Trimesh(vertices=v_arr, faces=tris, process=True)
    is_wt = bool(tm.is_watertight)
    vol = abs(float(tm.volume)) if is_wt else 0.0
    if not math.isfinite(vol):
        vol = 0.0
    return vol, is_wt, len(v_arr), len(tris)


def _import_3mf(resolved: Path) -> tuple[b3d.Shape, ImportedAssetMeta]:
    try:
        mesher = b3d.Mesher()
        shapes = mesher.read(str(resolved))
    except Exception as exc:
        raise ValueError(f"Failed to import 3MF file {resolved}: {exc}") from exc

    if not shapes:
        raise ValueError(f"3MF file contains no geometry: {resolved}")

    unit = getattr(mesher, "unit", Unit.MM)
    scale = _UNIT_TO_MM.get(unit, 1.0)
    if scale != 1.0:
        shapes = [s.scale(scale) for s in shapes]

    total_vol = 0.0
    all_wt = True
    total_verts = 0
    total_tris = 0
    for s in shapes:
        _ensure_nonempty_shape(s, resolved)
        vol, is_wt, n_v, n_t = _compute_3mf_component_stats(s)
        total_vol += vol
        all_wt = all_wt and is_wt
        total_verts += n_v
        total_tris += n_t

    result: b3d.Shape = shapes[0] if len(shapes) == 1 else b3d.Compound(children=shapes)
    meta = ImportedAssetMeta(
        source_path=str(resolved),
        format="3mf",
        volume_mm3=total_vol,
        is_watertight=all_wt,
        triangle_count=total_tris,
        vertex_count=total_verts,
        unit="mm",
    )
    return result, meta


def _extract_trimesh_components(loaded: Any, resolved: Path) -> list[trimesh.Trimesh]:
    if isinstance(loaded, trimesh.Trimesh):
        if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
            raise ValueError(f"Mesh file contains empty geometry: {resolved}")
        return [loaded]

    if isinstance(loaded, trimesh.Scene):
        if loaded.is_empty or not loaded.geometry:
            raise ValueError(f"Mesh file contains empty scene: {resolved}")
        dumped = loaded.dump()
        meshes = [
            m
            for m in dumped
            if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0 and len(m.faces) > 0
        ]
        if not meshes:
            raise ValueError(f"Mesh scene has no non-empty triangle meshes: {resolved}")
        return meshes

    raise ValueError(f"Unsupported loaded mesh type {type(loaded).__name__} for {resolved}")


def import_mesh(
    path: str | os.PathLike[str],
    *,
    sew_max_triangles: int = 10_000,
) -> b3d.Shape:
    """Import an STL, 3MF, OBJ, or PLY mesh into build123d with trimesh metadata."""
    resolved = _resolve_asset_path(path)
    ext = resolved.suffix.lower()
    if ext not in _SUPPORTED_MESH_EXTS:
        raise ValueError(
            f"Unsupported mesh extension {ext!r} for {resolved}; "
            f"expected one of {sorted(_SUPPORTED_MESH_EXTS)}"
        )

    if ext == ".3mf":
        result, meta = _import_3mf(resolved)
        try:
            setattr(result, "_subcad_mesh_meta", meta)
        except AttributeError:
            pass
        return result

    try:
        loaded = trimesh.load(str(resolved), process=True)
    except Exception as exc:
        raise ValueError(f"Failed to load mesh {resolved}: {exc}") from exc

    components = _extract_trimesh_components(loaded, resolved)
    occt_shapes: list[b3d.Shape] = []
    total_vol = 0.0
    all_wt = True
    all_winding = True
    total_verts = 0
    total_tris = 0

    for tm in components:
        is_wt = bool(tm.is_watertight)
        is_winding = bool(tm.is_winding_consistent)
        vol = abs(float(tm.volume)) if is_wt else 0.0
        if not math.isfinite(vol):
            vol = 0.0

        total_vol += vol
        all_wt = all_wt and is_wt
        all_winding = all_winding and is_winding
        total_verts += len(tm.vertices)
        total_tris += len(tm.faces)

        if len(tm.faces) <= sew_max_triangles:
            try:
                shape = _trimesh_to_occt_sewed(tm)
            except Exception:
                shape = _trimesh_to_poly_face(tm)
        else:
            shape = _trimesh_to_poly_face(tm)
        occt_shapes.append(shape)

    result = occt_shapes[0] if len(occt_shapes) == 1 else b3d.Compound(children=occt_shapes)
    meta = ImportedAssetMeta(
        source_path=str(resolved),
        format=ext.lstrip("."),
        volume_mm3=total_vol,
        is_watertight=all_wt,
        is_winding_consistent=all_winding,
        triangle_count=total_tris,
        vertex_count=total_verts,
        unit="mm",
    )
    try:
        setattr(result, "_subcad_mesh_meta", meta)
    except AttributeError:
        pass
    return result
