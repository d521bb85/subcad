"""Build execution engine for subcad warm OCCT worker."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import math
import os
import re
import sys
import time
import traceback
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import build123d as b3d

from subcad._context import PartMetadata, get_part_metadata, normalize_cad_toml, reset_context
from subcad.imports import get_import_meta
from subcad.joints import extract_joints
from subcad.tagging import _is_identity_location, resolve_tags

from . import scmb

_SANITIZE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_ENTRY_MODULE_NAME = "__subcad_entry__"


class BuildFailure(Exception):
    """Structured build error surfaced as JSON-RPC -32001 (BUILD_FAILED)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "BUILD_ERROR",
        file: str | None = None,
        line: int | None = None,
        traceback_text: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.file = file
        self.line = line
        self.traceback_text = traceback_text


def _is_subpath(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def _format_error_file(raw_file: str | None, project_dir: Path) -> str | None:
    if not raw_file:
        return None
    if raw_file.startswith("<") and raw_file.endswith(">"):
        return None
    try:
        resolved = Path(os.path.realpath(raw_file))
    except OSError:
        return raw_file
    if _is_subpath(resolved, project_dir):
        return resolved.relative_to(project_dir).as_posix()
    return raw_file


def _extract_tb_location(
    exc: BaseException,
    project_dir: Path,
    entry_path: Path,
) -> tuple[str | None, int | None]:
    frames = traceback.extract_tb(exc.__traceback__)
    chosen: traceback.FrameSummary | None = None
    for frame in reversed(frames):
        fname = frame.filename
        if not fname or (fname.startswith("<") and fname.endswith(">")):
            continue
        try:
            resolved = Path(os.path.realpath(fname))
        except OSError:
            continue
        if _is_subpath(resolved, project_dir):
            chosen = frame
            break

    if chosen is None and frames:
        for frame in reversed(frames):
            fname = frame.filename
            if fname and not (fname.startswith("<") and fname.endswith(">")):
                chosen = frame
                break

    if chosen is None:
        return _format_error_file(str(entry_path), project_dir), None

    rel_file = _format_error_file(chosen.filename, project_dir)
    lineno = int(chosen.lineno) if chosen.lineno and chosen.lineno > 0 else None
    return rel_file, lineno


def _protected_roots() -> list[Path]:
    roots: list[Path] = []
    worker_pkg_dir = Path(os.path.realpath(__file__)).parent
    roots.append(worker_pkg_dir)
    try:
        import subcad as _subcad_pkg

        if getattr(_subcad_pkg, "__file__", None):
            roots.append(Path(os.path.realpath(_subcad_pkg.__file__)).parent)
    except Exception:
        pass
    for prefix in {sys.prefix, sys.exec_prefix, getattr(sys, "base_prefix", sys.prefix)}:
        if prefix:
            roots.append(Path(os.path.realpath(prefix)))
    return roots


def _is_protected_module(name: str, mod: Any, protected_roots: list[Path]) -> bool:
    if name in sys.builtin_module_names:
        return True
    top = name.split(".", 1)[0]
    if top in {"subcad", "subcad_worker"}:
        return True

    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str) and mod_file:
        try:
            resolved = Path(os.path.realpath(mod_file))
        except OSError:
            return False
        if any(_is_subpath(resolved, root) for root in protected_roots):
            return True
    return False


def _evict_project_modules(project_dir: Path, extra_names: Iterable[str] = ()) -> None:
    protected = _protected_roots()
    extra_set = set(extra_names)
    to_delete: list[str] = []

    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name in extra_set:
            to_delete.append(name)
            continue
        if _is_protected_module(name, mod, protected):
            continue

        matched = False
        mod_file = getattr(mod, "__file__", None)
        if isinstance(mod_file, str) and mod_file:
            try:
                if _is_subpath(Path(os.path.realpath(mod_file)), project_dir):
                    matched = True
            except OSError:
                pass

        if not matched:
            mod_path = getattr(mod, "__path__", None)
            if mod_path is not None:
                try:
                    for entry in mod_path:
                        if isinstance(entry, str) and _is_subpath(
                            Path(os.path.realpath(entry)), project_dir
                        ):
                            matched = True
                            break
                except TypeError:
                    pass

        if matched:
            to_delete.append(name)

    for name in to_delete:
        sys.modules.pop(name, None)

    for cache_dir in project_dir.rglob("__pycache__"):
        if not cache_dir.is_dir():
            continue
        if any(part in {".venv", "venv", "site-packages"} for part in cache_dir.parts):
            continue
        for pyc in cache_dir.glob("*.pyc"):
            try:
                pyc.unlink(missing_ok=True)
            except OSError:
                pass

    importlib.invalidate_caches()


def _location_to_row_major_4x4(loc: b3d.Location) -> list[float]:
    trsf = loc.wrapped.Transformation()
    mat = [
        float(trsf.Value(1, 1)),
        float(trsf.Value(1, 2)),
        float(trsf.Value(1, 3)),
        float(trsf.Value(1, 4)),
        float(trsf.Value(2, 1)),
        float(trsf.Value(2, 2)),
        float(trsf.Value(2, 3)),
        float(trsf.Value(2, 4)),
        float(trsf.Value(3, 1)),
        float(trsf.Value(3, 2)),
        float(trsf.Value(3, 3)),
        float(trsf.Value(3, 4)),
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    for val in mat:
        if not math.isfinite(val):
            raise BuildFailure("Part transform contains non-finite value")
    return mat


def _bbox_dict(shape: b3d.Shape, part_name: str) -> dict[str, list[float]]:
    bb = shape.bounding_box()
    bmin = [float(bb.min.X), float(bb.min.Y), float(bb.min.Z)]
    bmax = [float(bb.max.X), float(bb.max.Y), float(bb.max.Z)]
    for i in range(3):
        if not (math.isfinite(bmin[i]) and math.isfinite(bmax[i])) or bmin[i] > bmax[i]:
            raise BuildFailure(f"Part {part_name!r} has invalid bounding box: {bmin}..{bmax}")
    return {"min": bmin, "max": bmax}


def _alloc_part_id(raw_name: str, used_ids: set[str]) -> str:
    base = _SANITIZE_ID_RE.sub("_", raw_name).strip("_") or "part"
    if base not in used_ids:
        used_ids.add(base)
        return base
    idx = 2
    while f"{base}_{idx}" in used_ids:
        idx += 1
    candidate = f"{base}_{idx}"
    used_ids.add(candidate)
    return candidate


def _collect_parts_tree(
    root: Any,
    ctx: Any,
    default_material: str,
) -> list[tuple[str, Any, PartMetadata, b3d.Location]]:
    collected: list[tuple[str, Any, PartMetadata, b3d.Location]] = []
    used_ids: set[str] = set()

    def _emit_leaf(obj: Any, meta: PartMetadata, ancestor_loc: b3d.Location) -> None:
        pid = _alloc_part_id(meta.name, used_ids)
        collected.append((pid, obj, meta, ancestor_loc))

    def _walk(node: Any, ancestor_loc: b3d.Location) -> None:
        if node is None:
            raise BuildFailure("Build produced None geometry")

        if isinstance(node, (list, tuple)):
            if len(node) == 0:
                raise BuildFailure("Build returned an empty collection")
            for item in node:
                _walk(item, ancestor_loc)
            return

        meta = get_part_metadata(node, ctx)
        if meta is not None:
            _emit_leaf(node, meta, ancestor_loc)
            return

        if isinstance(node, b3d.Compound):
            children = list(getattr(node, "children", ()) or ())
            if getattr(node, "_wrapped", None) is None:
                if not children:
                    raise BuildFailure("Empty compound has no geometry")
                for child in children:
                    _walk(child, ancestor_loc)
                return

            node_loc = getattr(node, "location", None)
            if node_loc is None:
                node_loc = b3d.Location()
            next_loc = ancestor_loc * node_loc
            if children:
                for child in children:
                    _walk(child, next_loc)
                return

            has_direct = bool(node.solids() or node.faces() or node.shells())
            if not has_direct:
                raise BuildFailure("Empty compound has no geometry")
            label = (getattr(node, "label", "") or "").strip() or "part"
            _emit_leaf(node, PartMetadata(name=label, material=default_material), ancestor_loc)
            return

        if isinstance(node, b3d.Shape):
            if getattr(node, "_wrapped", None) is None:
                raise BuildFailure("Empty shape has no geometry")
            label = (getattr(node, "label", "") or "").strip() or "part"
            _emit_leaf(node, PartMetadata(name=label, material=default_material), ancestor_loc)
            return

        raise BuildFailure(f"Unsupported build output type: {type(node).__name__}")

    _walk(root, b3d.Location())
    if not collected:
        raise BuildFailure("Build produced no parts")
    return collected


def _printer_dict(norm_toml: dict[str, Any]) -> dict[str, Any]:
    printer_cfg = norm_toml["printer"]
    out: dict[str, Any] = {
        "name": str(printer_cfg["name"]),
        "bed": [float(x) for x in printer_cfg["bed"]],
        "nozzle": float(printer_cfg["nozzle"]),
        "min_wall": float(printer_cfg["min_wall"]),
    }
    if printer_cfg.get("layer_height") is not None:
        out["layer_height"] = float(printer_cfg["layer_height"])
    return out


def build_project(
    *,
    project_dir: str | Path,
    config: str | None = None,
    cad_toml: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a subcad project's entry script and emit .cad/build_cache/ artifacts."""
    t_start = time.perf_counter()

    canon_project_dir = Path(os.path.realpath(project_dir))
    if not canon_project_dir.is_dir():
        raise BuildFailure(f"Project directory does not exist: {canon_project_dir}")

    norm_toml = normalize_cad_toml(cad_toml)
    entry_rel = str(norm_toml["project"]["entry"])
    entry_path = Path(os.path.realpath(canon_project_dir / entry_rel))
    if not _is_subpath(entry_path, canon_project_dir):
        raise BuildFailure(
            f"Project entry '{entry_rel}' escapes project directory",
            file=entry_rel,
        )
    if not entry_path.is_file():
        raise BuildFailure(
            f"Project entry file '{entry_rel}' not found",
            file=entry_rel,
        )

    if config is not None:
        cfg_stripped = str(config).strip()
        if not cfg_stripped:
            raise BuildFailure("Config name must be a non-empty string")
        effective_config = cfg_stripped
    else:
        raw_default = norm_toml["configs"].get("default")
        effective_config = (
            str(raw_default).strip()
            if raw_default is not None and str(raw_default).strip()
            else "default"
        )

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)
    orig_dont_write_bytecode = sys.dont_write_bytecode
    captured_stdout = io.StringIO()

    try:
        sys.dont_write_bytecode = True
        ctx = reset_context(
            project_dir=canon_project_dir,
            cad_toml=norm_toml,
            active_config=effective_config,
        )

        _evict_project_modules(canon_project_dir, extra_names=(_ENTRY_MODULE_NAME,))

        proj_str = str(canon_project_dir)
        entry_parent_str = str(entry_path.parent)
        cleaned_path = [p for p in sys.path if p not in {proj_str, entry_parent_str}]
        if entry_parent_str != proj_str:
            sys.path[:] = [proj_str, entry_parent_str, *cleaned_path]
        else:
            sys.path[:] = [proj_str, *cleaned_path]

        os.chdir(canon_project_dir)

        try:
            spec = importlib.util.spec_from_file_location(_ENTRY_MODULE_NAME, entry_path)
            if spec is None or spec.loader is None:
                raise BuildFailure(
                    f"Could not create import spec for '{entry_rel}'",
                    file=entry_rel,
                )
            entry_module = importlib.util.module_from_spec(spec)
            sys.modules[_ENTRY_MODULE_NAME] = entry_module

            with contextlib.redirect_stdout(captured_stdout):
                spec.loader.exec_module(entry_module)

                if ctx.config_defs:
                    available_cfgs = list(ctx.config_defs.keys())
                    if effective_config not in ctx.config_defs:
                        raise BuildFailure(
                            f"Unknown config {effective_config!r}; available configs: {available_cfgs}"
                        )
                    root_obj = ctx.config_defs[effective_config].fn()
                    configs_list = available_cfgs
                else:
                    default_cfg_toml = (
                        str(norm_toml["configs"].get("default") or "default").strip() or "default"
                    )
                    if config is not None or default_cfg_toml != "default":
                        raise BuildFailure(
                            f"Unknown config {effective_config!r}; entry module defines no @config builders"
                        )
                    configs_list = [effective_config]
                    if ctx.assembly_defs:
                        if ctx.built_assemblies:
                            root_obj = ctx.built_assemblies[-1][0]
                        else:
                            asm_def = list(ctx.assembly_defs.values())[-1]
                            root_obj = asm_def.fn()
                    elif callable(getattr(entry_module, "build", None)):
                        root_obj = entry_module.build()
                    elif ctx.part_defs:
                        if ctx.built_parts:
                            root_obj = [obj for obj, _meta in ctx.built_parts]
                        else:
                            root_obj = [pdef.fn() for pdef in ctx.part_defs.values()]
                    else:
                        raise BuildFailure(
                            "Entry module did not define any @part, @assembly, @config, or build()"
                        )
        except BuildFailure:
            raise
        except SyntaxError as exc:
            tb_text = traceback.format_exc()
            err_file = _format_error_file(exc.filename, canon_project_dir) or _format_error_file(
                str(entry_path), canon_project_dir
            )
            err_line = int(exc.lineno) if exc.lineno and exc.lineno > 0 else None
            msg = f"SyntaxError: {exc.msg}" if exc.msg else f"SyntaxError: {exc}"
            raise BuildFailure(
                msg,
                code="BUILD_ERROR",
                file=err_file,
                line=err_line,
                traceback_text=tb_text,
            ) from exc
        except Exception as exc:
            tb_text = traceback.format_exc()
            err_file, err_line = _extract_tb_location(exc, canon_project_dir, entry_path)
            msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            raise BuildFailure(
                msg,
                code="BUILD_ERROR",
                file=err_file,
                line=err_line,
                traceback_text=tb_text,
            ) from exc

        if root_obj is None:
            raise BuildFailure("Build entry returned None")

        default_mat = str(norm_toml["material"].get("default") or "PLA")
        collected = _collect_parts_tree(root_obj, ctx, default_mat)

        cache_dir = canon_project_dir / ".cad" / "build_cache"
        meshes_dir = cache_dir / "meshes"
        meshes_dir.mkdir(parents=True, exist_ok=True)

        parts_json: list[dict[str, Any]] = []
        expected_bins: set[str] = set()
        world_offsets: dict[str, b3d.Location] = {}

        for part_id, orig_obj, meta, ancestor_loc in collected:
            own_loc = getattr(orig_obj, "location", None)
            if own_loc is None:
                own_loc = b3d.Location()
            world_loc = ancestor_loc * own_loc
            is_anc_ident = _is_identity_location(ancestor_loc)
            if not is_anc_ident:
                world_offsets[part_id] = ancestor_loc
            world_obj = orig_obj if is_anc_ident else orig_obj.moved(ancestor_loc)

            solids = list(world_obj.solids()) if hasattr(world_obj, "solids") else []
            faces = list(world_obj.faces()) if hasattr(world_obj, "faces") else []
            shells = list(world_obj.shells()) if hasattr(world_obj, "shells") else []
            if not solids and not faces and not shells:
                raise BuildFailure(f"Part {meta.name!r} has empty geometry (0 solids/faces)")

            import_meta = get_import_meta(orig_obj) or get_import_meta(world_obj)
            raw_vol = float(getattr(world_obj, "volume", 0.0) or 0.0)
            if solids and import_meta is None and (not math.isfinite(raw_vol) or raw_vol <= 1e-9):
                raise BuildFailure(f"Part {meta.name!r} has empty solid / zero volume ({raw_vol})")
            volume_mm3 = raw_vol if (math.isfinite(raw_vol) and raw_vol > 0.0) else 0.0
            if volume_mm3 <= 0.0 and import_meta is not None:
                volume_mm3 = max(0.0, float(import_meta.volume_mm3))

            local_shape = orig_obj.located(b3d.Location())
            try:
                mesh_res = scmb.tessellate_shape(local_shape)
                scmb_bytes = scmb.encode_scmb(mesh_res)
            except Exception as exc:
                raise BuildFailure(f"Failed to tessellate part {meta.name!r}: {exc}") from exc

            bin_name = f"{part_id}.bin"
            expected_bins.add(bin_name)
            scmb.write_bytes_atomic(meshes_dir / bin_name, scmb_bytes)

            tags = resolve_tags(world_obj)
            if not tags and meta.semantic_tags:
                tags = list(meta.semantic_tags)

            parts_json.append(
                {
                    "id": part_id,
                    "name": meta.name,
                    "material": meta.material,
                    "color": meta.color,
                    "printable": bool(meta.printable),
                    "print_orientation": [float(x) for x in meta.print_orientation],
                    "transform": _location_to_row_major_4x4(world_loc),
                    "bbox": _bbox_dict(world_obj, meta.name),
                    "volume_mm3": volume_mm3,
                    "mesh_bin": f"meshes/{bin_name}",
                    "semantic_tags": tags,
                }
            )

        for existing_bin in meshes_dir.glob("*.bin"):
            if existing_bin.name not in expected_bins:
                try:
                    existing_bin.unlink(missing_ok=True)
                except OSError:
                    pass

        joints_json = extract_joints(
            [(pid, orig_obj) for pid, orig_obj, _m, _a in collected],
            world_offsets=world_offsets or None,
        )

        scene_dict: dict[str, Any] = {
            "schema_version": 1,
            "project_name": str(norm_toml["project"]["name"]),
            "active_config": effective_config,
            "configs": configs_list,
            "printer": _printer_dict(norm_toml),
            "parts": parts_json,
            "joints": joints_json,
            "dfm_summary": {"passed": True, "issues": []},
            "collisions": [],
        }

        scmb.write_json_atomic(cache_dir / "scene.json", scene_dict)

        duration_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "scene": scene_dict,
            "duration_ms": duration_ms,
            "part_count": len(parts_json),
            "configs": configs_list,
        }
    finally:
        out_text = captured_stdout.getvalue()
        if out_text:
            try:
                sys.stderr.write(out_text)
                if not out_text.endswith("\n"):
                    sys.stderr.write("\n")
                sys.stderr.flush()
            except Exception:
                pass
        _evict_project_modules(canon_project_dir, extra_names=(_ENTRY_MODULE_NAME,))
        sys.dont_write_bytecode = orig_dont_write_bytecode
        sys.path[:] = orig_sys_path
        try:
            os.chdir(orig_cwd)
        except OSError:
            pass
