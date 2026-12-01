"""Unit and integration tests for subcad_worker (scmb, build_engine, server)."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import build123d as b3d
import numpy as np
import pytest
import trimesh

from subcad_worker import scmb
from subcad_worker.build_engine import BuildFailure, build_project

REPO_ROOT = Path(__file__).resolve().parents[2]


def _unpack_scmb(data: bytes) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    magic, version, vc, ic, has_dfm, reserved = struct.unpack_from("<4sIIIII", data, 0)
    assert magic == b"SCMB"
    assert version == 1
    assert has_dfm == 1
    assert reserved == 0
    assert ic % 3 == 0
    tri_count = ic // 3

    off = 24
    pos = np.frombuffer(data, dtype="<f4", count=vc * 3, offset=off).reshape(vc, 3)
    off += vc * 12
    norm = np.frombuffer(data, dtype="<f4", count=vc * 3, offset=off).reshape(vc, 3)
    off += vc * 12
    idx = np.frombuffer(data, dtype="<u4", count=ic, offset=off)
    off += ic * 4
    fids = np.frombuffer(data, dtype="<u4", count=tri_count, offset=off)
    off += tri_count * 4
    dfm = np.frombuffer(data, dtype="<u4", count=tri_count, offset=off)
    off += tri_count * 4
    assert off == len(data)
    return (vc, ic, has_dfm, reserved), pos, norm, idx, fids, dfm


def _apply_row_major_4x4(mat16: list[float], pts: np.ndarray) -> np.ndarray:
    m = np.asarray(mat16, dtype=np.float64).reshape(4, 4)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts.astype(np.float64), ones])
    return (hom @ m.T)[:, :3]


def test_scmb_tessellate_normals_outward_and_winding_consistent() -> None:
    shapes = [
        b3d.Box(12.0, 18.0, 24.0),
        b3d.Cylinder(radius=8.0, height=20.0),
        b3d.Sphere(radius=10.0),
    ]
    for shape in shapes:
        mesh = scmb.tessellate_shape(shape)
        raw = scmb.encode_scmb(mesh)
        _, pos, norm, idx, fids, dfm = _unpack_scmb(raw)

        assert np.all(np.isfinite(pos))
        assert np.all(np.isfinite(norm))
        assert np.all(dfm == 0)
        assert len(set(fids.tolist())) == len(shape.faces())

        # Every non-degenerate triangle's geometric winding cross-product must agree with
        # vertex normals and point outward from the convex shape centroid.
        tris = idx.reshape(-1, 3)
        centroid = pos.mean(axis=0)
        for vi in range(len(pos)):
            assert float(np.dot(norm[vi], pos[vi] - centroid)) > 0.0
        for a, b, c in tris:
            v0, v1, v2 = pos[a], pos[b], pos[c]
            cross = np.cross((v1 - v0).astype(np.float64), (v2 - v0).astype(np.float64))
            if float(np.linalg.norm(cross)) <= 1e-6:
                continue
            tri_center = (v0 + v1 + v2) / 3.0
            assert float(np.dot(cross, tri_center - centroid)) > 0.0
            for vi in (a, b, c):
                assert float(np.dot(cross, norm[vi])) > 0.0


def test_scmb_poly_triangulation_fallback_and_atomic_write(tmp_path: Path) -> None:
    stl_path = tmp_path / "cube.stl"
    trimesh.creation.box(extents=[10.0, 10.0, 10.0]).export(stl_path)

    from subcad.imports import get_import_meta, import_mesh

    poly_shape = import_mesh(stl_path, sew_max_triangles=1)
    assert get_import_meta(poly_shape) is not None

    mesh = scmb.tessellate_shape(poly_shape)
    raw = scmb.encode_scmb(mesh)
    (vc, ic, _, _), pos, norm, _, _, _ = _unpack_scmb(raw)
    assert vc >= 8
    assert ic >= 36
    assert np.all(np.isfinite(pos))
    assert np.all(np.isfinite(norm))
    lengths = np.linalg.norm(norm, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-4)

    out_bin = tmp_path / "nested" / "part.bin"
    scmb.write_bytes_atomic(out_bin, raw)
    assert out_bin.read_bytes() == raw
    assert list(out_bin.parent.glob("*.tmp")) == []


def test_scmb_rejects_empty_shape() -> None:
    empty_comp = b3d.Compound()
    with pytest.raises(ValueError, match="empty"):
        scmb.tessellate_shape(empty_comp)


def test_build_engine_local_scmb_transform_matches_world_bbox_and_face_ids(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "cad.toml").write_text(
        '[project]\nname = "xform_proj"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    (proj / "main.py").write_text(
        """from build123d import Align, Axis, Box, Compound, Location
from subcad import assembly, part, tag_face

@part(name="shifted", material="PETG", color="#ED8936", print_orientation=(90, 0, 0), printable=True)
def make_shifted():
    b = Box(10.0, 20.0, 30.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tag_face(b.faces().sort_by(Axis.Z)[-1], "top_face", target=b)
    return b.located(Location((40.0, -15.0, 5.0), (0.0, 0.0, 90.0)))

@assembly(name="asm")
def make_asm():
    return Compound(children=[make_shifted()]).located(Location((0.0, 100.0, 0.0)))
""",
        encoding="utf-8",
    )

    with open(proj / "cad.toml", "rb") as f:
        cad_toml = tomllib.load(f)

    res = build_project(project_dir=proj, cad_toml=cad_toml)
    assert res["part_count"] == 1
    part = res["scene"]["parts"][0]
    assert part["material"] == "PETG"
    assert part["color"] == "#ED8936"
    assert part["print_orientation"] == [90.0, 0.0, 0.0]

    # Verify SCMB is local-space and transform @ local_positions matches world bbox.
    raw = (proj / ".cad" / "build_cache" / part["mesh_bin"]).read_bytes()
    _, local_pos, _, _, fids, _ = _unpack_scmb(raw)
    assert local_pos[:, 0].min() == pytest.approx(-5.0, abs=0.05)
    assert local_pos[:, 0].max() == pytest.approx(5.0, abs=0.05)
    assert local_pos[:, 2].min() == pytest.approx(0.0, abs=0.05)
    assert local_pos[:, 2].max() == pytest.approx(30.0, abs=0.05)

    world_pts = _apply_row_major_4x4(part["transform"], local_pos)
    assert world_pts.min(axis=0).tolist() == pytest.approx(part["bbox"]["min"], abs=0.2)
    assert world_pts.max(axis=0).tolist() == pytest.approx(part["bbox"]["max"], abs=0.2)

    top_tag = next(t for t in part["semantic_tags"] if t["name"] == "top_face")
    assert top_tag["face_id"] in set(fids.tolist())
    assert top_tag["center"] == pytest.approx([40.0, 85.0, 35.0], abs=0.2)


def test_build_engine_resolution_order_hardware_and_stale_cache_cleanup(tmp_path: Path) -> None:
    proj = tmp_path / "order_proj"
    proj.mkdir()
    (proj / "cad.toml").write_text(
        '[project]\nname = "order_proj"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    with open(proj / "cad.toml", "rb") as f:
        cad_toml = tomllib.load(f)

    # 1. Plain def build() + non-printable hardware
    (proj / "main.py").write_text(
        """from build123d import Box, Compound, Location
from subcad import hardware

def build():
    b = Box(10, 10, 10)
    brg = hardware.bearing("608").located(Location((30, 0, 0)))
    return Compound(children=[b, brg])
""",
        encoding="utf-8",
    )
    res1 = build_project(project_dir=proj, cad_toml=cad_toml)
    assert res1["part_count"] == 2
    by_name = {p["name"]: p for p in res1["scene"]["parts"]}
    assert by_name["part"]["printable"] is True
    assert by_name["bearing_608"]["printable"] is False
    meshes_dir = proj / ".cad" / "build_cache" / "meshes"
    assert len(list(meshes_dir.glob("*.bin"))) == 2

    # 2. Switch to single @part -> stale bearing_608.bin must be removed
    (proj / "main.py").write_text(
        """from build123d import Box
from subcad import part

@part(name="solo")
def make_solo():
    return Box(12, 12, 12)
""",
        encoding="utf-8",
    )
    res2 = build_project(project_dir=proj, cad_toml=cad_toml)
    assert res2["part_count"] == 1
    assert [p.name for p in meshes_dir.glob("*.bin")] == ["solo.bin"]


def test_build_engine_warm_submodule_reload_and_error_attribution(tmp_path: Path) -> None:
    proj = tmp_path / "reload_proj"
    (proj / "parts").mkdir(parents=True)
    (proj / "cad.toml").write_text(
        '[project]\nname = "reload_proj"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    (proj / "parts" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "parts" / "child.py").write_text(
        "from build123d import Box\n\ndef make_child():\n    return Box(10, 10, 10)\n",
        encoding="utf-8",
    )
    (proj / "main.py").write_text(
        """from subcad import part
from parts.child import make_child

@part(name="p")
def build_p():
    return make_child()
""",
        encoding="utf-8",
    )
    with open(proj / "cad.toml", "rb") as f:
        cad_toml = tomllib.load(f)

    res1 = build_project(project_dir=proj, cad_toml=cad_toml)
    assert res1["scene"]["parts"][0]["volume_mm3"] == pytest.approx(1000.0, abs=0.5)

    # Edit submodule only -> must evict and reload without restarting Python
    (proj / "parts" / "child.py").write_text(
        "from build123d import Box\n\ndef make_child():\n    return Box(20, 10, 10)\n",
        encoding="utf-8",
    )
    res2 = build_project(project_dir=proj, cad_toml=cad_toml)
    assert res2["scene"]["parts"][0]["volume_mm3"] == pytest.approx(2000.0, abs=0.5)

    # Runtime error inside submodule attributes exact file & line
    (proj / "parts" / "child.py").write_text(
        "def make_child():\n    x = 1\n    raise ZeroDivisionError('child zero')\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildFailure) as exc_info:
        build_project(project_dir=proj, cad_toml=cad_toml)
    err = exc_info.value
    assert err.code == "BUILD_ERROR"
    assert err.file == "parts/child.py"
    assert err.line == 3
    assert err.traceback_text and "ZeroDivisionError" in err.traceback_text

    # SyntaxError in main.py attributes exact line
    (proj / "main.py").write_text(
        "from subcad import part\n\n@part(name='bad')\ndef f(:\n    pass\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildFailure) as syn_info:
        build_project(project_dir=proj, cad_toml=cad_toml)
    assert syn_info.value.file == "main.py"
    assert syn_info.value.line == 4


def test_build_engine_rejects_empty_and_unknown_configs(tmp_path: Path) -> None:
    proj = tmp_path / "neg_proj"
    proj.mkdir()
    (proj / "cad.toml").write_text(
        '[project]\nname = "neg_proj"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    with open(proj / "cad.toml", "rb") as f:
        cad_toml = tomllib.load(f)

    (proj / "main.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(BuildFailure, match="Entry module did not define"):
        build_project(project_dir=proj, cad_toml=cad_toml)

    (proj / "main.py").write_text(
        "from build123d import Compound\nfrom subcad import assembly\n\n@assembly\ndef a():\n    return Compound()\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildFailure, match="Empty compound"):
        build_project(project_dir=proj, cad_toml=cad_toml)

    (proj / "main.py").write_text(
        "from build123d import Box\nfrom subcad import part\n\n@part\ndef p():\n    return Box(10, 10, 10)\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildFailure, match="Unknown config"):
        build_project(project_dir=proj, config="nonexistent", cad_toml=cad_toml)


def test_server_stdio_isolates_user_stdout_to_stderr(tmp_path: Path) -> None:
    proj = tmp_path / "stdio_proj"
    proj.mkdir()
    (proj / "cad.toml").write_text(
        '[project]\nname = "stdio_proj"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    (proj / "main.py").write_text(
        """import sys
from build123d import Box
from subcad import part

print("USER_PRINT_TO_STDOUT_FD")
sys.stdout.write("RAW_SYS_STDOUT\\n")

@part(name="noisy_box")
def make_box():
    print("INSIDE_PART_PRINT")
    return Box(10, 10, 10)
""",
        encoding="utf-8",
    )
    with open(proj / "cad.toml", "rb") as f:
        cad_toml = tomllib.load(f)

    reqs = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "build",
                    "params": {
                        "project_dir": str(proj),
                        "config": None,
                        "cad_toml": cad_toml,
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": {}}),
        ]
    ) + "\n"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "subcad_worker.server",
            "--stdio",
            "--project-dir",
            str(proj),
        ],
        input=reqs,
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3, f"stdout corrupted: {proc.stdout!r}"
    r1, r2, r3 = (json.loads(ln) for ln in lines)
    assert r1["result"]["status"] == "ok"
    assert r2["result"]["part_count"] == 1
    assert r3["result"]["status"] == "shutting_down"
    assert "USER_PRINT_TO_STDOUT_FD" in proc.stderr
    assert "INSIDE_PART_PRINT" in proc.stderr
