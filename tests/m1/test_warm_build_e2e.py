"""Milestone M1 end-to-end tests for `subcad build` & warm worker lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from tests.e2e.harness.validators import validate_scmb_mesh, validate_scene_json

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTICULATED_FIXTURE = REPO_ROOT / "tests" / "e2e" / "fixtures" / "articulated_enclosure"


def _subcad_bin() -> str:
    release_bin = REPO_ROOT / "target" / "release" / "subcad"
    if release_bin.is_file():
        return str(release_bin)
    debug_bin = REPO_ROOT / "target" / "debug" / "subcad"
    if debug_bin.is_file():
        return str(debug_bin)
    found = shutil.which("subcad")
    if found:
        return found
    pytest.fail("No subcad binary built or installed in PATH")


def _run_cli(args: list[str], *, cwd: Path | None = None) -> tuple[int, dict, str]:
    proc = subprocess.run(
        [_subcad_bin(), *args],
        cwd=cwd or REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single-line JSON, got stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    return proc.returncode, json.loads(lines[0]), proc.stderr


def _shutdown_temp_worker(project_dir: Path) -> None:
    if os.name == "nt":
        return
    canon = str(project_dir.resolve())
    prefix = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    sock_path = Path("/tmp") / f"subcad-worker-{prefix}.sock"
    if not sock_path.exists():
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2.0)
            s.connect(str(sock_path))
            s.sendall(b'{"jsonrpc":"2.0","id":999,"method":"shutdown","params":{}}\n')
            s.recv(4096)
    except OSError:
        pass


def test_m1_init_and_build_round_trip(tmp_path: Path) -> None:
    proj = tmp_path / "starter_m1"
    try:
        rc, env_init, _ = _run_cli(["init", str(proj), "--json"], cwd=tmp_path)
        assert rc == 0
        assert env_init["ok"] is True
        assert env_init["command"] == "init"

        rc, env_build, stderr = _run_cli(["build", "--dir", str(proj), "--json"], cwd=tmp_path)
        assert rc == 0, stderr
        assert env_build["ok"] is True
        assert env_build["command"] == "build"
        assert env_build["data"]["part_count"] == 1
        assert env_build["data"]["scene_path"] == ".cad/build_cache/scene.json"

        scene = validate_scene_json(proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
        assert scene["parts"][0]["name"] == "base_plate"
        validate_scmb_mesh(
            proj / ".cad" / "build_cache" / scene["parts"][0]["mesh_bin"],
            require_dfm_flags=True,
        )
    finally:
        _shutdown_temp_worker(proj)


def test_m1_articulated_enclosure_configs_parts_joints_and_tags(tmp_path: Path) -> None:
    proj = tmp_path / "enc_copy"
    shutil.copytree(ARTICULATED_FIXTURE, proj)
    try:
        scenes = {}
        for cfg in ("default", "open", "closed"):
            rc, env, stderr = _run_cli(
                ["build", "--dir", str(proj), "--config", cfg, "--json"],
                cwd=tmp_path,
            )
            assert rc == 0, stderr
            assert env["ok"] is True
            assert env["data"]["active_config"] == cfg
            assert set(env["data"]["configs"]) >= {"default", "open", "closed"}
            scenes[cfg] = validate_scene_json(
                proj / ".cad" / "build_cache" / "scene.json",
                check_meshes=True,
            )

        by_name = {p["name"]: p for p in scenes["default"]["parts"]}
        assert set(by_name) == {"base", "lid", "latch", "pcb", "m3_screws", "bearing_608"}
        assert by_name["base"]["printable"] is True
        assert by_name["pcb"]["printable"] is False
        assert by_name["m3_screws"]["printable"] is False
        assert by_name["bearing_608"]["printable"] is False

        joints = {j["id"]: j for j in scenes["default"]["joints"]}
        assert joints["lid_hinge"]["kind"] == "revolute"
        assert joints["latch_slide"]["kind"] == "linear"
        assert {"pcb_seat", "screws_seat", "bearing_seat"}.issubset(joints.keys())

        lid_closed = next(p for p in scenes["closed"]["parts"] if p["name"] == "lid")
        lid_open = next(p for p in scenes["open"]["parts"] if p["name"] == "lid")
        assert lid_open["bbox"]["max"][2] > lid_closed["bbox"]["max"][2] + 20.0
    finally:
        _shutdown_temp_worker(proj)


def test_m1_warm_worker_reload_submodules_and_error_recovery(tmp_path: Path) -> None:
    proj = tmp_path / "warm_m1"
    (proj / "parts").mkdir(parents=True)
    (proj / "cad.toml").write_text(
        '[project]\nname = "warm_m1"\nentry = "main.py"\n',
        encoding="utf-8",
    )
    (proj / "parts" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "parts" / "block.py").write_text(
        "from build123d import Align, Box\n\ndef make_block():\n    return Box(10, 10, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))\n",
        encoding="utf-8",
    )
    valid_main = """from subcad import part
from parts.block import make_block

@part(name="main_block")
def build_main():
    return make_block()
"""
    (proj / "main.py").write_text(valid_main, encoding="utf-8")

    try:
        rc, _, stderr = _run_cli(["build", "--dir", str(proj), "--json"], cwd=tmp_path)
        assert rc == 0, stderr
        s1 = validate_scene_json(proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
        assert s1["parts"][0]["volume_mm3"] == pytest.approx(1000.0, abs=1.0)

        # Edit submodule
        (proj / "parts" / "block.py").write_text(
            "from build123d import Align, Box\n\ndef make_block():\n    return Box(20, 15, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))\n",
            encoding="utf-8",
        )
        rc, _, stderr = _run_cli(["build", "--dir", str(proj), "--json"], cwd=tmp_path)
        assert rc == 0, stderr
        s2 = validate_scene_json(proj / ".cad" / "build_cache" / "scene.json", check_meshes=True)
        assert s2["parts"][0]["volume_mm3"] == pytest.approx(3000.0, abs=1.0)

        # Syntax error in main.py
        (proj / "main.py").write_text(
            "from subcad import part\n\n@part(name='bad')\ndef broken(:\n    pass\n",
            encoding="utf-8",
        )
        rc, env_err, _ = _run_cli(["build", "--dir", str(proj), "--json"], cwd=tmp_path)
        assert rc == 1
        assert env_err["ok"] is False
        assert env_err["error"]["code"] == "BUILD_ERROR"
        assert env_err["error"]["file"] == "main.py"
        assert env_err["error"]["line"] == 4
        assert env_err["error"]["traceback"]

        # Recover cleanly on same warm worker
        (proj / "main.py").write_text(valid_main, encoding="utf-8")
        rc, env_ok, stderr = _run_cli(["build", "--dir", str(proj), "--json"], cwd=tmp_path)
        assert rc == 0, stderr
        assert env_ok["ok"] is True
        assert env_ok["data"]["part_count"] == 1
    finally:
        _shutdown_temp_worker(proj)
